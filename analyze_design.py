import numpy as np
from math import cos, sin, radians, isclose

def analyze_design(dots, connections, tolerance=5):
    if not dots:
        return {"error": "No dots provided"}

    dots_np = np.array(dots, dtype=float)
    cx, cy = np.mean(dots_np[:,0]), np.mean(dots_np[:,1])
    centered = dots_np - np.array([cx,cy])

    # -------- Grid detection --------
    def cluster_axis(values):
        if len(values) == 0: return []
        sorted_vals = sorted(values)
        clusters = [[sorted_vals[0]]]
        for v in sorted_vals[1:]:
            if abs(v-clusters[-1][-1]) <= tolerance: clusters[-1].append(v)
            else: clusters.append([v])
        return [np.mean(c) for c in clusters]

    x_clusters = cluster_axis(dots_np[:,0])
    y_clusters = cluster_axis(dots_np[:,1])
    grid_size = f"{len(y_clusters)}x{len(x_clusters)}"
    avg_spacing = (np.mean(np.diff(sorted(x_clusters))) + np.mean(np.diff(sorted(y_clusters))))/2 if len(x_clusters)>1 and len(y_clusters)>1 else 0

    # -------- Reflection symmetry --------
    def has_reflection(axis):
        for x,y in centered:
            if axis=="vertical":
                if not any(isclose(-x,xx,abs_tol=tolerance) and isclose(y,yy,abs_tol=tolerance) for xx,yy in centered): return False
            elif axis=="horizontal":
                if not any(isclose(x,xx,abs_tol=tolerance) and isclose(-y,yy,abs_tol=tolerance) for xx,yy in centered): return False
            elif axis=="diagonal":
                if not any(isclose(y,xx,abs_tol=tolerance) and isclose(x,yy,abs_tol=tolerance) for xx,yy in centered): return False
        return True
    reflections = [axis for axis in ["horizontal","vertical","diagonal"] if has_reflection(axis)]

    # -------- Rotational symmetry --------
    def rotate_points(pts, angle_deg):
        theta = radians(angle_deg)
        rot = np.array([[cos(theta),-sin(theta)],[sin(theta),cos(theta)]])
        return np.dot(pts, rot.T)
    rotational_order = 1
    for angle in [90,180,270]:
        rotated = rotate_points(centered, angle)
        if all(any(isclose(x,xx,abs_tol=tolerance) and isclose(y,yy,abs_tol=tolerance) for xx,yy in centered) for x,y in rotated):
            rotational_order += 1

    # -------- Pattern loops --------
    graph = {}
    for a,b in connections:
        graph.setdefault(a,[]).append(b)
        graph.setdefault(b,[]).append(a)

    closed_loops = 0
    def dfs(node,start,visited):
        nonlocal closed_loops
        for neigh in graph.get(node,[]):
            if neigh==start and len(visited)>=3: closed_loops+=1
            elif neigh not in visited: dfs(neigh,start,visited+[neigh])
    for node in graph: dfs(node,node,[node])
    closed_loops//=2

    summary = f"Detected a {grid_size} dot grid with {len(dots)} dots. Avg spacing {avg_spacing:.1f} pixels. Pattern shows {rotational_order}-fold rotational symmetry" + (f" and {', '.join(reflections)} mirror symmetry" if reflections else "") + f". Contains approx {closed_loops} closed loops."

    return {
        "grid_size": grid_size,
        "dot_count": len(dots),
        "avg_spacing": round(avg_spacing,2),
        "rotational_symmetry": f"order {rotational_order}",
        "reflection_symmetry": reflections,
        "closed_loops": closed_loops,
        "summary": summary
    }
