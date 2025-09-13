# arrange_dots.py
import os
import cv2
import numpy as np
from Kolam_ML_Pipeline import detect_dots_blob, create_dot_image_from_centers, ensure_dir

def arrange_dots(centers, y_tol=12):
    """
    Arrange detected dots into rows (top to bottom), and sort each row left to right.
    Returns:
        grid: list of rows, each row is list of (x,y)
        flattened: np.ndarray of all dots row-wise
    """
    if not centers:
        return [], np.array([])

    # Sort centers by y-coordinate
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

    # Flatten row-wise
    flattened = np.vstack([np.array(row) for row in rows]) if rows else np.array([])
    return rows, flattened

# -----------------------
# Main execution
# -----------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Detect and arrange Kolam dots.')
    parser.add_argument('--dot-img', type=str, default='data/dots/0000.png', help='Path to dot image')
    parser.add_argument('--save', type=str, default='outputs/flattened_dots.npy', help='Path to save flattened dots')
    parser.add_argument('--debug', action='store_true', help='Show intermediate image with detected dots')
    args = parser.parse_args()

    if not os.path.exists(args.dot_img):
        raise FileNotFoundError(f"Dot image not found: {args.dot_img}")

    ensure_dir(os.path.dirname(args.save))

    # Read image
    img = cv2.imread(args.dot_img, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {args.dot_img}")

    # Detect dots
    centers = detect_dots_blob(img, debug=args.debug)
    print(f"Detected {len(centers)} dots.")

    # Arrange into grid
    grid, flattened = arrange_dots(centers)
    for i, row in enumerate(grid):
        print(f"Row {i+1}: {row}")

    print("\nFlattened grid:\n", flattened)

    # Save for downstream usage
    np.save(args.save, flattened)
    print(f"Flattened dots saved to: {args.save}")

    # Optional: visualize detected dots
    if args.debug:
        vis = img.copy()
        for (x, y) in flattened:
            cv2.circle(vis, (x, y), 5, (0, 255, 0), 2)
        cv2.imshow("Detected dots", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
