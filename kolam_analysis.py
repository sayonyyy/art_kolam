import numpy as np
from collections import Counter

# -------------------- GRID DETECTION --------------------
def detect_grid(dots):
    dots = np.array(dots, dtype=float)
    if len(dots) == 0:
        return 0, 0, False

    x_unique = np.unique(dots[:, 0])
    y_unique = np.unique(dots[:, 1])

    x_spacing = np.diff(np.sort(x_unique))
    y_spacing = np.diff(np.sort(y_unique))

    uniform_x = (np.std(x_spacing) / (np.mean(x_spacing) + 1e-6) < 0.1) if len(x_spacing) > 0 else False
    uniform_y = (np.std(y_spacing) / (np.mean(y_spacing) + 1e-6) < 0.1) if len(y_spacing) > 0 else False

    return len(y_unique), len(x_unique), (uniform_x and uniform_y)


# -------------------- SYMMETRY DETECTION --------------------
def detect_symmetry(dots, shape):
    h, w = shape
    dots = np.array(dots, dtype=float)
    symmetry = {"mirror_horizontal": False,
                "mirror_vertical": False,
                "rotational_180": False}

    if len(dots) == 0:
        return symmetry

    # Horizontal mirror across vertical center line
    mirrored_h = np.array([[x, h - y - 1] for x, y in dots])
    if all(any(np.allclose(m, d, atol=5) for d in dots) for m in mirrored_h):
        symmetry["mirror_horizontal"] = True

    # Vertical mirror across horizontal center line
    mirrored_v = np.array([[w - x - 1, y] for x, y in dots])
    if all(any(np.allclose(m, d, atol=5) for d in dots) for m in mirrored_v):
        symmetry["mirror_vertical"] = True

    # 180-degree rotational symmetry
    rotated = np.array([[w - x - 1, h - y - 1] for x, y in dots])
    if all(any(np.allclose(r, d, atol=5) for d in dots) for r in rotated):
        symmetry["rotational_180"] = True

    return symmetry


# -------------------- MOTIF DETECTION --------------------
def path_signature(path):
    path = np.array(path, dtype=float)
    if len(path) < 2:
        return None
    min_x, min_y = path.min(axis=0)
    max_x, max_y = path.max(axis=0)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    norm_path = (path - [min_x, min_y]) / [span_x, span_y]
    sig = np.linalg.norm(norm_path - norm_path[0], axis=1)
    return np.round(sig, 2).tolist()


def detect_motifs(paths):
    motif_counter = Counter()
    signatures = []

    for path in paths:
        path = np.array(path, dtype=float)
        if len(path) == 0:
            continue

        sig = path_signature(path)
        if sig is None:
            motif_counter['line'] += 1
            continue

        closed = np.linalg.norm(path[0] - path[-1]) < 5
        n = len(path)

        if closed:
            if n == 3:
                label = 'triangle'
            elif n == 4:
                side_lengths = [np.linalg.norm(path[i] - path[(i+1) % 4]) for i in range(4)]
                avg_side = np.mean(side_lengths)
                diag1 = np.linalg.norm(path[0] - path[2])
                diag2 = np.linalg.norm(path[1] - path[3])
                if abs(diag1 - diag2) < 5 and np.std(side_lengths) < avg_side * 0.2:
                    label = 'square'
                else:
                    label = 'diamond'
            else:
                label = 'loop'
        else:
            label = 'open path'

        # ---- detect repeated motif ----
        repeat_found = False
        for s in signatures:
            if len(sig) == len(s) and np.allclose(sig, s, atol=0.05):
                repeat_found = True
                break

        if repeat_found:
            label += ' (repeated)'

        signatures.append(sig)
        motif_counter[label] += 1

    motifs = [k for k, v in motif_counter.items() if v > 0]
    return motifs


# -------------------- PATH COMPLEXITY --------------------
def path_complexity(paths, dots):
    num_paths = len(paths)
    num_dots = len(dots)
    path_density = num_paths / num_dots if num_dots > 0 else 0
    return num_paths, path_density


# -------------------- MAIN ANALYSIS --------------------
def analyze_kolam(dots, paths, shape):
    grid_rows, grid_cols, uniform_grid = detect_grid(dots)
    symmetry = detect_symmetry(dots, shape)
    motifs = detect_motifs(paths)
    num_paths, path_density = path_complexity(paths, dots)

    analysis = {
        "num_dots": len(dots),
        "grid_size": [grid_rows, grid_cols],
        "uniform_grid": bool(uniform_grid),
        "symmetry": symmetry,
        "num_paths": num_paths,
        "motifs": motifs,
        "path_density": round(path_density, 2)
    }
    return analysis


# -------------------- EXAMPLE TEST --------------------
if __name__ == "__main__":
    dots = [(0,0),(0,50),(50,0),(50,50)]
    paths = [[(0,0),(0,50),(50,50),(50,0),(0,0)]]
    shape = (100,100)
    result = analyze_kolam(dots, paths, shape)
    print(result)
