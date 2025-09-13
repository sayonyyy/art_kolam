# draw_kolam.py
import cv2
import numpy as np
import os

def process_image(image_path, output_path="static/output.png"):
    # Read the input image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Detect dots
    detector = cv2.SimpleBlobDetector_create()
    keypoints = detector.detect(255 - blur)

    if not keypoints:
        raise ValueError("No dots detected in the image")

    points = np.array([kp.pt for kp in keypoints], dtype=np.int32)

    # Sort points for drawing order
    points = points[np.lexsort((points[:,0], points[:,1]))]

    # Draw connections between nearby points
    for i, p1 in enumerate(points):
        for j, p2 in enumerate(points):
            if i < j and np.linalg.norm(p1 - p2) < 150:
                cv2.line(img, tuple(p1), tuple(p2), (0,0,255), 2)

    os.makedirs("static", exist_ok=True)
    cv2.imwrite(output_path, img)
    return output_path
