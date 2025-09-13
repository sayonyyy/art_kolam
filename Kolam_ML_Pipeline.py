"""
Kolam_ML_Pipeline.py

Purpose:
- Full end-to-end pipeline to *identify design principles behind Kolam images* and *recreate kolams*.
- Contains: classical dot-detection, synthetic data generator (rule-based) for training, a U-Net image-to-image model (dots -> kolam strokes), training loop, inference, postprocessing (skeletonize + vectorize to SVG).

Quick start (local machine):
1) Install dependencies (recommended inside a venv):
   pip install torch torchvision opencv-python scikit-image svgwrite matplotlib tqdm numpy pillow

2) If you have a folder of real images, structure it as:
   data/
     dots/        <-- input dot images (binary or colored)
     kolam/       <-- target kolam stroke images (same filenames as in dots/)
   (The dataset class below expects images to match by filename.)

3) Or run synthetic data generator to create training data automatically.

4) Run training / inference from command line. See __main__ at bottom for examples.

Notes:
- This file is intentionally standalone and educational: many parts (hyperparameters, detectors) need tuning for your specific images. Use the provided debug flags and visualizations.
- If you have only a few hand-labelled examples, you can pre-train on synthetic data then fine-tune on real data.

"""

# -----------------------------
# Environment Auto-Setup
# -----------------------------
import importlib, subprocess, sys

required_packages = [
    "torch", "torchvision", "torchaudio",
    "opencv-python", "scikit-image", "svgwrite",
    "matplotlib", "tqdm", "numpy", "pillow"
]

for pkg in required_packages:
    try:
        importlib.import_module(pkg)
    except ImportError:
        print(f"📦 Installing missing package: {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])


# -----------------------------
# Imports
# -----------------------------
import os
import math
import random
import glob
from typing import List, Tuple

import numpy as np
import cv2
from PIL import Image

# PyTorch for model/training
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# Utilities for postprocessing
from skimage.morphology import skeletonize
from skimage import img_as_ubyte
from skimage.measure import label, regionprops

# SVG writing
import svgwrite

# Progress
from tqdm import tqdm

# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def imread_rgb(path: str) -> np.ndarray:
    """Read image as RGB uint8."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def imsave_gray(path: str, img: np.ndarray):
    """Save a single-channel image (0-255)."""
    cv2.imwrite(path, img)

# -----------------------------
# 1) Dot detection (classical methods)
# -----------------------------

import cv2
import numpy as np

def detect_dots_blob(img, debug=False):
    """
    Detect dots in a classical kolam image using OpenCV blob detection.
    img: RGB or grayscale image
    Returns: list of (x, y) coordinates
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim==3 else img.copy()
    
    # Invert colors if necessary (dots are dark on light background)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    
    # Blob detector parameters
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 5   # Reduce for small dots
    params.maxArea = 500 # Increase if dots are big
    params.filterByCircularity = True
    params.minCircularity = 0.6
    params.filterByInertia = True
    params.minInertiaRatio = 0.3
    params.filterByConvexity = True
    params.minConvexity = 0.5
    
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(thresh)
    
    dots = [(int(k.pt[0]), int(k.pt[1])) for k in keypoints]
    
    if debug:
        debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for x, y in dots:
            cv2.circle(debug_img, (x, y), 5, (0, 255, 0), 2)
        cv2.imshow("Detected Dots", debug_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return dots


def create_dot_image_from_centers(centers: List[Tuple[int, int]], shape: Tuple[int, int], radius: int = 3) -> np.ndarray:
    """Create a binary image (0/255) with dots drawn at centers."""
    h, w = shape
    img = np.zeros((h, w), dtype=np.uint8)
    for (x, y) in centers:
        cv2.circle(img, (int(x), int(y)), radius, 255, -1)
    return img

# -----------------------------
# 2) Arrange / grid inference
# -----------------------------

def grid_from_centers(centers: List[Tuple[int, int]], y_tol: int = 12) -> List[List[Tuple[int,int]]]:
    """
    Group centers into rows by clustering y-coordinates with tolerance y_tol, then sort each row by x.
    Returns a list of rows (each a list of centers), ordered top->bottom.
    This is a heuristic grid arrangement useful for indexing dot positions.
    """
    if not centers:
        return []
    centers_sorted = sorted(centers, key=lambda p: p[1])
    rows = []
    current_row = [centers_sorted[0]]
    for p in centers_sorted[1:]:
        if abs(p[1] - np.mean([q[1] for q in current_row])) <= y_tol:
            current_row.append(p)
        else:
            rows.append(sorted(current_row, key=lambda q: q[0]))
            current_row = [p]
    rows.append(sorted(current_row, key=lambda q: q[0]))
    return rows

# -----------------------------
# 3) Stroke extraction from kolam image
# -----------------------------

def extract_strokes(img_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(th) > 127:
        th = 255 - th
    bw = (th > 127).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    bw = cv2.morphologyEx(bw*255, cv2.MORPH_OPEN, kernel, iterations=1)
    bw = (bw > 127).astype(np.uint8)
    sk = skeletonize(bw.astype(bool))
    sk_u8 = img_as_ubyte(sk)
    return sk_u8

# -----------------------------
# 4) Synthetic dataset generator (rule-based) - helpful when labeled data is scarce
# -----------------------------

def bezier_curve(points: List[Tuple[float,float]], n_points: int = 100) -> List[Tuple[int,int]]:
    """Compute a cubic Bezier curve through control points (supports any degree) by simple polynomial blending."""
    # De Casteljau algorithm via parameter t
    pts = np.array(points)
    t_vals = np.linspace(0, 1, n_points)
    result = []
    for t in t_vals:
        b = pts.copy()
        m = len(b)
        while m > 1:
            b = b[:-1] * (1 - t) + b[1:] * t
            m -= 1
        result.append((int(b[0,0]), int(b[0,1])))
    # Deduplicate close points
    out = []
    for p in result:
        if not out or math.hypot(p[0]-out[-1][0], p[1]-out[-1][1])>1:
            out.append(p)
    return out


def generate_synthetic_sample(img_size=(256,256), grid=(5,5), dot_radius=3, symmetry=4) -> Tuple[np.ndarray,np.ndarray]:
    """
    Create a synthetic (dot_image, kolam_image) pair.
    - grid: number of rows, cols
    - symmetry: 1,2,4 (rotational symmetry)
    Returns dot_img (uint8 0/255) and kolam_img (RGB uint8)
    """
    h, w = img_size
    rows, cols = grid
    margin = 20
    # build grid centers
    xs = np.linspace(margin, w - margin, cols).astype(int)
    ys = np.linspace(margin, h - margin, rows).astype(int)
    centers = []
    for y in ys:
        for x in xs:
            # add a small jitter so grids aren't perfect
            jitter_x = int(np.random.uniform(-4, 4))
            jitter_y = int(np.random.uniform(-4, 4))
            centers.append((int(x + jitter_x), int(y + jitter_y)))

    # Create dot image
    dot_img = np.zeros((h, w), dtype=np.uint8)
    for (x, y) in centers:
        cv2.circle(dot_img, (x,y), dot_radius, 255, -1)

    # Create kolam image on RGB canvas (white bg)
    kolam = np.ones((h, w, 3), dtype=np.uint8) * 255

    # Choose a few seed paths and apply symmetric copies
    n_paths = random.randint(2, 6)
    for _ in range(n_paths):
        # pick a subset of grid points to connect
        k = random.randint(3, min(8, len(centers)))
        pts = random.sample(centers, k)
        # Create a smooth path via Bezier-like segments
        path = []
        for i in range(len(pts)-1):
            p0 = pts[i]
            p3 = pts[i+1]
            # control points placed roughly in between with jitter
            mid = ((p0[0]+p3[0])//2 + random.randint(-10,10), (p0[1]+p3[1])//2 + random.randint(-10,10))
            curve = bezier_curve([p0, mid, p3], n_points=40)
            path.extend(curve)
        # draw path
        thickness = random.randint(2,4)
        for i in range(len(path)-1):
            cv2.line(kolam, path[i], path[i+1], (0,0,0), thickness)
        # apply symmetry by rotating around center
        cx, cy = w//2, h//2
        for s in range(1, symmetry):
            angle = 360.0 * s / symmetry
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            kolam = cv2.warpAffine(kolam, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    
    # optionally add small noise / smoothing
    kolam_gray = cv2.cvtColor(kolam, cv2.COLOR_RGB2GRAY)
    kolam_gray = cv2.GaussianBlur(kolam_gray, (3,3), 0)
    # return binary kolam stroke as RGB for consistency
    kolam_rgb = cv2.cvtColor(kolam_gray, cv2.COLOR_GRAY2RGB)

    return dot_img, kolam_rgb


def generate_synthetic_dataset(out_dir: str, n_samples: int = 200, img_size=(256,256)):
    """Generate a folder with synthetic dot/kolam pairs for quick prototyping."""
    ensure_dir(out_dir)
    dots_dir = os.path.join(out_dir, 'dots')
    kolam_dir = os.path.join(out_dir, 'kolam')
    ensure_dir(dots_dir); ensure_dir(kolam_dir)
    for i in tqdm(range(n_samples), desc='Generating synthetic data'):
        grid_r = random.randint(3,7)
        grid_c = random.randint(3,7)
        sym = random.choice([1,2,4])
        dot_img, kolam_rgb = generate_synthetic_sample(img_size=img_size, grid=(grid_r, grid_c), symmetry=sym)
        dot_p = os.path.join(dots_dir, f'{i:04d}.png')
        kolam_p = os.path.join(kolam_dir, f'{i:04d}.png')
        cv2.imwrite(dot_p, dot_img)
        cv2.imwrite(kolam_p, cv2.cvtColor(kolam_rgb, cv2.COLOR_RGB2BGR))

# -----------------------------
# 5) Dataset and transforms
# -----------------------------

class KolamDataset(Dataset):
    """PyTorch dataset that yields (dot_tensor, kolam_tensor) pairs.
    If you already have precomputed dot images (binary) and kolam images (grayscale/RGB), place them
    in matching folders and use this dataset.
    """
    def __init__(self, root_dir: str, split: str = 'train', img_size=(256,256), augment: bool = True):
        # root_dir must contain 'dots' and 'kolam' subfolders
        self.dots_dir = os.path.join(root_dir, 'dots')
        self.kolam_dir = os.path.join(root_dir, 'kolam')
        assert os.path.exists(self.dots_dir) and os.path.exists(self.kolam_dir), 'Place images in dots/ and kolam/'
        self.files = sorted(os.listdir(self.dots_dir))
        self.img_size = img_size
        self.augment = augment
        self.to_tensor = T.Compose([
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        dot_path = os.path.join(self.dots_dir, fname)
        kolam_path = os.path.join(self.kolam_dir, fname)
        dot = Image.open(dot_path).convert('L').resize(self.img_size)
        kolam = Image.open(kolam_path).convert('L').resize(self.img_size)

        dot = np.array(dot)
        kolam = np.array(kolam)
        # Normalize binary-ish dot images
        dot = (dot > 127).astype(np.uint8) * 255
        kolam = (kolam > 127).astype(np.uint8) * 255

        # Augmentations (very small): rotate flips
        if self.augment:
            if random.random() < 0.5:
                dot = np.fliplr(dot).copy()
                kolam = np.fliplr(kolam).copy()
            if random.random() < 0.5:
                dot = np.flipud(dot).copy()
                kolam = np.flipud(kolam).copy()

        # Convert to tensors: (C,H,W) float normalized to [0,1]
        dot_t = torch.from_numpy(dot).unsqueeze(0).float() / 255.0
        kolam_t = torch.from_numpy(kolam).unsqueeze(0).float() / 255.0
        return dot_t, kolam_t

# -----------------------------
# 6) U-Net model (lightweight)
# -----------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, features=[32,64,128]):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        ch = in_ch
        for f in features:
            self.downs.append(ConvBlock(ch, f))
            ch = f

        self.bottleneck = ConvBlock(features[-1], features[-1]*2)

        rev = list(reversed(features))
        ch = features[-1]*2
        for f in rev:
            self.ups.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.ups.append(ConvBlock(f*2, f))
            ch = f

        self.final = nn.Conv2d(features[0], out_ch, kernel_size=1)

    def forward(self, x):
        skips = []
        out = x
        for down in self.downs:
            out = down(out)
            skips.append(out)
            out = self.pool(out)
        out = self.bottleneck(out)
        skips = skips[::-1]
        for i in range(0, len(self.ups), 2):
            trans = self.ups[i]
            conv = self.ups[i+1]
            out = trans(out)
            skip = skips[i//2]
            if out.size() != skip.size():
                skip = nn.functional.interpolate(skip, size=out.shape[2:], mode='bilinear', align_corners=False)
            out = torch.cat([skip, out], dim=1)
            out = conv(out)
        out = self.final(out)
        return out


# -----------------------------
# 7) Losses and metrics
# -----------------------------

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        # pred: logits or probabilities? expect probabilities
        pred = pred.contiguous()
        target = target.contiguous()
        intersection = (pred * target).sum(dim=(1,2,3))
        union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
        dice = (2. * intersection + self.eps) / (union + self.eps)
        return 1. - dice.mean()

# -----------------------------
# 8) Training loop
# -----------------------------

def train_model(model, train_loader, val_loader=None, epochs=10, lr=1e-3, device='cpu', save_path='kolam_model.pth'):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    dice = DiceLoss()

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        for x,y in tqdm(train_loader, desc=f'Train Epoch {epoch}/{epochs}'):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            loss = bce(logits, y) + dice(probs, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        print(f'Epoch {epoch} train loss: {avg_loss:.4f}')

        # validation
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                total_iou = 0.0
                count = 0
                for x_val,y_val in val_loader:
                    x_val = x_val.to(device)
                    y_val = y_val.to(device)
                    logits = model(x_val)
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).float()
                    # IoU per image
                    inter = (preds * y_val).sum((1,2,3))
                    union = (preds + y_val - preds*y_val).sum((1,2,3)) + 1e-6
                    iou = (inter / union).mean().item()
                    total_iou += iou
                    count += 1
                print(f'Val IoU: {total_iou / max(1,count):.4f}')

        # save checkpoint each epoch
        torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': opt.state_dict()}, save_path)
    print('Training finished. Model saved to', save_path)

# -----------------------------
# 9) Inference and postprocess
# -----------------------------

def predict_and_postprocess(model, dot_img: np.ndarray, device='cpu', resize=(256,256)) -> Tuple[np.ndarray,np.ndarray]:
    """
    Given an input dot_img (H,W uint8 0/255), run model and return (prob_map (H,W float), skeleton (H,W uint8)).
    """
    model.eval()
    h0, w0 = dot_img.shape[:2]
    dot_small = cv2.resize(dot_img, resize, interpolation=cv2.INTER_NEAREST)
    dot_t = torch.from_numpy((dot_small>127).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(dot_t)
        probs = torch.sigmoid(logits).cpu().squeeze().numpy()
    probs_up = cv2.resize(probs, (w0,h0), interpolation=cv2.INTER_LINEAR)
    # threshold
    bin_mask = (probs_up > 0.5).astype(np.uint8) * 255
    # morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # skeletonize
    sk = skeletonize((bin_mask>127).astype(np.uint8)).astype(np.uint8) * 255
    return probs_up, sk


def skeleton_to_svg(skel_img: np.ndarray, svg_path: str, stroke_width: int = 1):
    """Convert skeleton (H,W uint8) into an SVG polyline approximation for simple vector output.
    This is a heuristic: it traces connected components and writes polylines to an SVG.
    """
    h, w = skel_img.shape
    dwg = svgwrite.Drawing(svg_path, size=(w, h))
    labels = label(skel_img > 0)
    for region in regionprops(labels):
        coords = region.coords  # array of (row, col)
        # sort coords roughly by x to make a polyline
        pts = [(int(c[1]), int(c[0])) for c in coords]
        if len(pts) < 2:
            continue
        # approximate with fewer points
        approx = cv2.approxPolyDP(np.array(pts, dtype=np.int32), epsilon=2.0, closed=False)
        if approx is None or len(approx) == 0:
            continue
        poly = [(int(p[0][0]), int(p[0][1])) for p in approx]
        dwg.add(dwg.polyline(points=poly, fill='none', stroke='black', stroke_width=stroke_width))
    dwg.save()

# -----------------------------
# 10) Example runnable flow
# -----------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Kolam ML Pipeline - train and infer')
    parser.add_argument('--make-synth', type=int, default=0, help='Generate synthetic dataset of N samples')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory with dots/ and kolam/')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--infer', type=str, default='', help='Path to dot image for inference')
    parser.add_argument('--save-model', type=str, default='kolam_model.pth')
    args = parser.parse_args()

    if args.make_synth > 0:
        print('Generating synthetic dataset...')
        generate_synthetic_dataset(args.data_dir, n_samples=args.make_synth, img_size=(256,256))
        print('Synthetic data created at', args.data_dir)

    if args.train:
        # Prepare dataset
        ds = KolamDataset(args.data_dir, img_size=(256,256), augment=True)
        # Simple split
        n = len(ds)
        n_val = max(1, int(0.1 * n))
        train_ds, val_ds = torch.utils.data.random_split(ds, [n - n_val, n_val])
        train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
        # Model
        model = UNet(in_ch=1, out_ch=1, features=[32,64,128])
        train_model(model, train_loader, val_loader=val_loader, epochs=args.epochs, lr=1e-3, device=args.device, save_path=args.save_model)

    if args.infer:
        if not os.path.exists(args.infer):
            print('Inference image not found:', args.infer)
        else:
            # Load model
            model = UNet(in_ch=1, out_ch=1, features=[32,64,128])
            if os.path.exists(args.save_model):
                ckpt = torch.load(args.save_model, map_location='cpu')
                model.load_state_dict(ckpt['model_state'])
            else:
                print('Warning: model checkpoint not found. Inference will run randomly-initialized model.')
            img = imread_rgb(args.infer)
            # detect dots if the file is a full kolam image and you want to extract dots first
            # here we accept an input dot image or full image; convert to grayscale if needed
            if img.shape[2] == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                # if input seems to contain strokes, detect dots separately
                dots = detect_dots_blob(img, debug=True)
                if len(dots) > 0:
                    dot_img = create_dot_image_from_centers(dots, (img.shape[0], img.shape[1]), radius=3)
                else:
                    # fallback: assume the provided image is already a dot image
                    dot_img = gray
            else:
                dot_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

            probs, sk = predict_and_postprocess(model, dot_img, device=args.device)
            out_prob = (probs * 255).astype(np.uint8)
            ensure_dir('outputs')
            cv2.imwrite('outputs/prob_map.png', out_prob)
            cv2.imwrite('outputs/skeleton.png', sk)
            skeleton_to_svg(sk, 'outputs/kolam.svg', stroke_width=1)
            print('Inference outputs written to outputs/')

# End of file
