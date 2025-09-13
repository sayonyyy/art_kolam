import cv2
import numpy as np
import matplotlib.pyplot as plt
import svgwrite

# ---------------- Draw Kolam with curves ----------------
def draw_kolam_curves(img, dots):
    img_copy = img.copy()
    connections = []

    dots_sorted = sorted(dots, key=lambda x: (x[1], x[0]))  # simple row-wise sort

    # Connect dots with smooth curves (quadratic Bezier)
    for i, (x1, y1) in enumerate(dots_sorted):
        for j, (x2, y2) in enumerate(dots_sorted):
            if i < j and abs(x1-x2) <= 60 and abs(y1-y2) <= 60:
                connections.append(((x1, y1), (x2, y2)))
                mid = ((x1+x2)//2, (y1+y2)//2 - 10)  # curve upward
                pts = np.array([ [x1,y1], mid, [x2,y2] ], np.int32)
                pts = pts.reshape((-1,1,2))
                cv2.polylines(img_copy,[pts],False,(0,0,255),2)

    return img_copy, connections

# ---------------- Visualize motifs ----------------
def visualize_motifs(dots, connections):
    plt.figure(figsize=(6,6))
    for (x1,y1),(x2,y2) in connections:
        plt.plot([x1,x2],[y1,y2],'r')
    xs, ys = zip(*dots)
    plt.scatter(xs, ys, c='blue')
    plt.axis("off")
    plt.title("Motif & Symmetry Visualization")
    plt.show()

# ---------------- Save as SVG ----------------
def save_svg(dots, connections, path):
    dwg = svgwrite.Drawing(path, profile='tiny')
    for x,y in dots:
        dwg.add(dwg.circle(center=(x,y), r=3, fill='blue'))
    for (x1,y1),(x2,y2) in connections:
        dwg.add(dwg.line(start=(x1,y1), end=(x2,y2), stroke='red', stroke_width=2))
    dwg.save()
