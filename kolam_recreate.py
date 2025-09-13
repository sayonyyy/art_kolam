import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from analyze_design import analyze_design
import os
from scipy.spatial import cKDTree

# ---------------- Advanced Motif Drawing with Colors ----------------
def draw_kolam_curves(img, dots, motif_type="flower"):
    """
    Draws flowery/traditional Kolam curves with colors connecting dots.
    Returns image with drawn Kolam and list of connections.
    """
    if not dots:
        return img, []

    dots = np.array(dots)
    connections = []
    kolam_img = img.copy()
    tree = cKDTree(dots)

    # Color palette
    colors = [(255,0,255), (0,128,255), (0,255,0), (255,128,0), (128,0,255)]
    
    def draw_flower(center, radius=20, layers=2, petals_per_layer=6):
        for l in range(1, layers+1):
            r = radius * l / layers
            color = colors[l % len(colors)]
            for i in range(petals_per_layer):
                theta1 = (2*np.pi/petals_per_layer) * i
                theta2 = theta1 + (np.pi/petals_per_layer)
                x1 = int(center[0] + r*np.cos(theta1))
                y1 = int(center[1] + r*np.sin(theta1))
                x2 = int(center[0] + r*np.cos(theta2))
                y2 = int(center[1] + r*np.sin(theta2))
                # Filled triangle for each petal
                pts = np.array([center, (x1,y1), (x2,y2)], np.int32)
                cv2.fillPoly(kolam_img, [pts], color)
                connections.append(((x1,y1),(x2,y2)))

    def draw_diamond(center, size=20):
        cx, cy = center
        pts = [(cx, cy-size), (cx+size, cy), (cx, cy+size), (cx-size, cy)]
        pts = np.array(pts, np.int32)
        color = colors[0]
        cv2.fillPoly(kolam_img, [pts], color)
        for i in range(len(pts)):
            connections.append((tuple(pts[i]), tuple(pts[(i+1)%len(pts)])))

    def draw_spiral(center, turns=2, radius=20):
        cx, cy = center
        points = []
        for t in np.linspace(0, 2*np.pi*turns, 50):
            r = radius*t/(2*np.pi*turns)
            x = int(cx + r*np.cos(t))
            y = int(cy + r*np.sin(t))
            points.append((x,y))
        color = colors[1]
        for i in range(len(points)-1):
            cv2.line(kolam_img, points[i], points[i+1], color, 2)
            connections.append((points[i], points[i+1]))

    def draw_heart(center, size=20):
        cx, cy = center
        points = []
        for t in np.linspace(0, np.pi, 50):
            x = int(cx + size * 16 * np.sin(t)**3 / 16)
            y = int(cy - size * (13*np.cos(t) - 5*np.cos(2*t) - 2*np.cos(3*t) - np.cos(4*t))/16)
            points.append((x,y))
        color = colors[2]
        for i in range(len(points)-1):
            cv2.line(kolam_img, points[i], points[i+1], color, 2)
            connections.append((points[i], points[i+1]))

    # Draw motifs
    for pt in dots:
        if motif_type=="flower":
            draw_flower(pt, radius=30, layers=3, petals_per_layer=8)
        elif motif_type=="diamond":
            draw_diamond(pt, size=25)
        elif motif_type=="spiral":
            draw_spiral(pt, turns=2, radius=25)
        elif motif_type=="heart":
            draw_heart(pt, size=25)
        else:
            draw_flower(pt, radius=30, layers=3, petals_per_layer=8)

    # Connect dots with semi-transparent curves
    overlay = kolam_img.copy()
    for i, pt in enumerate(dots):
        dists, idxs = tree.query(pt, k=min(3,len(dots)))
        for j in idxs[1:]:
            mid = (pt + dots[j]) / 2
            vec = dots[j] - pt
            perp = np.array([-vec[1], vec[0]]) * 0.3
            control1 = pt + perp
            control2 = dots[j] + perp
            for t in np.linspace(0,1,15):
                x = int((1-t)**3 * pt[0] + 3*(1-t)**2*t*control1[0] + 3*(1-t)*t**2*control2[0] + t**3*dots[j][0])
                y = int((1-t)**3 * pt[1] + 3*(1-t)**2*t*control1[1] + 3*(1-t)*t**2*control2[1] + t**3*dots[j][1])
                cv2.circle(overlay, (x,y), 1, (0,255,255), 1)
            connections.append((tuple(pt), tuple(dots[j])))
    cv2.addWeighted(overlay, 0.5, kolam_img, 0.5, 0, kolam_img)

    return kolam_img, connections

# ---------------- Dot Detection ----------------
def detect_dots_blob(img):
    if img is None:
        print("Error: Image not loaded")
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 3
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dots = []
    debug_img = img.copy()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 3 < area < 500:
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            dots.append((int(x), int(y)))
            cv2.circle(debug_img, (int(x), int(y)), int(radius), (0,0,255), 2)

    if not dots:
        print("No dots detected. Try adjusting area thresholds.")

    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/debug_dots.png", debug_img)
    print(f"Detected {len(dots)} dots. Saved debug image as outputs/debug_dots.png")
    return dots

# ---------------- SVG Saving ----------------
def save_svg(dots, connections, svg_path):
    try:
        with open(svg_path, "w") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg">\n')
            for (x1,y1),(x2,y2) in connections:
                f.write(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="purple" stroke-width="2"/>\n')
            for x,y in dots:
                f.write(f'<circle cx="{x}" cy="{y}" r="3" fill="black"/>\n')
            f.write('</svg>')
        print(f"SVG saved: {svg_path}")
    except Exception as e:
        print("Failed to save SVG:", e)

# ---------------- Main Interactive ----------------
def run_kolam_interactive():
    print("=== Kolam Creator ===")
    Tk().withdraw()
    file_path = askopenfilename(title="Select Kolam Dot Image", filetypes=[("Image files", "*.png *.jpg *.jpeg")])
    if not file_path:
        print("No file selected.")
        return

    img = cv2.imread(file_path)
    dots = detect_dots_blob(img)
    if not dots:
        print("No dots detected.")
        return

    print("Choose motif style: flower / diamond / spiral / heart")
    motif_type = input("Motif type (default flower): ").strip().lower() or "flower"

    kolam_img, connections = draw_kolam_curves(img, dots, motif_type=motif_type)

    # Display Kolam
    plt.figure(figsize=(6,6))
    plt.imshow(cv2.cvtColor(kolam_img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"Generated Colorful Kolam ({motif_type})")
    plt.show()

    # Save outputs
    output_img_path = "outputs/kolam_result.png"
    cv2.imwrite(output_img_path, kolam_img)
    save_svg(dots, connections, "outputs/kolam_result.svg")
    print(f"Kolam saved: {output_img_path} and outputs/kolam_result.svg")

    # Analyze design
    try:
        report = analyze_design(dots, connections)
        print("\n--- Kolam Analysis ---")
        for k, v in report.items():
            print(f"{k}: {v}")
    except Exception as e:
        print("Analyze_design skipped:", e)

if __name__ == "__main__":
    run_kolam_interactive()
