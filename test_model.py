import os
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from Kolam_ML_Pipeline import UNet, imread_rgb, ensure_dir

# ------------------------------
# Function to run prediction
# ------------------------------
def predict_and_postprocess(model, img, device='cpu', resize=(256, 256)):
    """
    Run model prediction and postprocess.
    Returns probability map and skeleton image.
    """
    # Convert to torch tensor if it's a numpy array
    if isinstance(img, np.ndarray):
        img_tensor = torch.from_numpy(img / 255.0).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    else:
        img_tensor = img

    img_tensor = img_tensor.to(device)

    # Run model
    model.eval()
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).cpu().squeeze().numpy()  # [H, W]

    # Resize for output
    prob_small = cv2.resize(probs, resize, interpolation=cv2.INTER_NEAREST)

    # Skeleton: simple threshold
    skel = (prob_small > 0.5).astype(np.uint8) * 255

    return prob_small, skel

# ------------------------------
# Main script
# ------------------------------
if __name__ == "__main__":
    # Load model
    model = UNet(in_ch=1, out_ch=1)
    
    # Load your dot image
    img_path = 'data/dots/0000.png'  # adjust path
    img = imread_rgb(img_path)

    # Convert to grayscale if RGB
    if img.ndim == 3 and img.shape[2] == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = img

    # Run prediction
    probs, skel = predict_and_postprocess(model, img_gray, device='cpu')

    # Ensure output directory
    ensure_dir('outputs')

    # Save outputs
    cv2.imwrite('outputs/prob_map.png', (probs*255).astype(np.uint8))
    cv2.imwrite('outputs/skeleton.png', skel)

    # Show probability map
    plt.imshow(probs, cmap='gray')
    plt.title("Probability Map")
    plt.axis('off')
    plt.show()

    print("✅ Test run finished. Check 'outputs/' folder.")
