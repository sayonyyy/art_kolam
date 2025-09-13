# kolam_generator.py
import numpy as np
import cv2
from kolam_recreate import draw_kolam

def generate_kolam(grid_rows, grid_cols, spacing=40, symmetry=None, motifs=None, density=0.5):
    """
    Generate a new Kolam based on detected grid, symmetry, motifs, and density.
    
    Args:
        grid_rows (int): Number of rows in the grid.
        grid_cols (int): Number of columns in the grid.
        spacing (int): Distance between dots.
        symmetry (dict): Symmetry options like 
                         {'mirror_horizontal': True, 'mirror_vertical': False, 'rotational_180': True}
        motifs (list): List of motifs like ['triangle', 'diamond'].
        density (float): Fraction of total dots to use for paths (0.0 to 1.0)
    
    Returns:
        tuple: (kolam_img, dots, paths)
            kolam_img (np.ndarray): Generated Kolam image
            dots (list): List of dot (x,y) coordinates
            paths (list): List of paths, each path is a list of (x,y) points
    """
    
    # -----------------------------
    # Generate grid dots
    dots = []
    for i in range(grid_rows):
        for j in range(grid_cols):
            x = j * spacing + spacing // 2
            y = i * spacing + spacing // 2
            dots.append((x, y))
    
    if not dots:
        raise ValueError("No dots generated. Please check grid size values.")

    # -----------------------------
    # Generate random paths based on density
    num_paths = max(1, int(len(dots) * density))
    paths = []

    for _ in range(num_paths):
        start_idx = np.random.randint(0, len(dots))
        start = dots[start_idx]

        # Decide path length based on motifs
        if motifs and 'triangle' in motifs:
            length = 3
        elif motifs and 'diamond' in motifs:
            length = 4
        else:
            length = np.random.randint(3, 6)

        path = [start]
        used = {start_idx}

        for _ in range(length - 1):
            choices = [i for i in range(len(dots)) if i not in used]
            if not choices:
                break
            next_idx = np.random.choice(choices)
            path.append(dots[next_idx])
            used.add(next_idx)

        # Randomly close the path back to start
        if np.random.rand() < 0.7 and path[-1] != start:
            path.append(start)

        paths.append(path)

    # -----------------------------
    # Apply symmetry if specified
    if symmetry:
        img_width = grid_cols * spacing
        img_height = grid_rows * spacing
        mirrored_paths = []

        for path in paths:
            mirrored_paths.append(path)

            if symmetry.get('mirror_horizontal', False):
                mirrored_paths.append([(x, img_height - y) for x, y in path])

            if symmetry.get('mirror_vertical', False):
                mirrored_paths.append([(img_width - x, y) for x, y in path])

            if symmetry.get('rotational_180', False):
                mirrored_paths.append([(img_width - x, img_height - y) for x, y in path])

        paths = mirrored_paths

    # -----------------------------
    # Draw Kolam image
    img_shape = (grid_rows * spacing, grid_cols * spacing)
    kolam_img = draw_kolam(paths, shape=img_shape)

    return kolam_img, dots, paths
