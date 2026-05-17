import numpy as np
import cv2
from itertools import combinations


def _line_intersection(l1, l2):
    """Intersection of two lines in (rho, theta) Hough form. Returns (x, y) or None."""
    rho1, theta1 = l1
    rho2, theta2 = l2
    A = np.array([
        [np.cos(theta1), np.sin(theta1)],
        [np.cos(theta2), np.sin(theta2)]
    ])
    b = np.array([rho1, rho2])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    x, y = np.linalg.solve(A, b)
    return (float(x), float(y))


def _cluster_intersections(intersections, shape, bin_size=50):
    if not intersections:
        return []
    h, w = shape[:2]
    pts = np.array(intersections)
    bins_x = np.arange(-2 * w, 3 * w, bin_size)
    bins_y = np.arange(-2 * h, 3 * h, bin_size)
    hist, xedges, yedges = np.histogram2d(pts[:, 0], pts[:, 1], bins=[bins_x, bins_y])
    threshold = max(3, hist.max() * 0.3)
    vps = []
    for i, j in np.argwhere(hist > threshold):
        vps.append((float((xedges[i] + xedges[i + 1]) / 2),
                    float((yedges[j] + yedges[j + 1]) / 2)))
    return vps


def detect_vanishing_points(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    lines_raw = cv2.HoughLines(edges, 1, np.pi / 180, threshold=80)

    if lines_raw is None:
        return {"lines": [], "vanishing_points": [], "intersections": []}

    lines = [l[0] for l in lines_raw[:30]]
    h, w = image.shape[:2]
    intersections = []
    for l1, l2 in combinations(lines, 2):
        pt = _line_intersection(l1, l2)
        if pt is not None:
            x, y = pt
            if -2 * w < x < 3 * w and -2 * h < y < 3 * h:
                intersections.append(pt)

    vanishing_points = _cluster_intersections(intersections, image.shape)
    return {"lines": lines, "vanishing_points": vanishing_points, "intersections": intersections}


def score_vanishing_points(image: np.ndarray) -> dict:
    result = detect_vanishing_points(image)
    n_lines = len(result["lines"])
    n_vps = len(result["vanishing_points"])

    if n_lines < 5:
        score = 0.5   # not enough structure to analyze — neutral
    elif n_vps == 0:
        score = 0.65  # many lines but no convergence — suspicious geometry
    elif n_vps <= 6:
        # Real scenes can have up to ~6 VP groups (one per set of parallel lines:
        # rails, roof edge, platform, horizon, etc.). This is normal perspective.
        score = 0.2
    else:
        # 7+ VP clusters suggest incoherent geometry — lines don't share structure
        score = 0.6

    return {
        "score": score,
        "lines": result["lines"],
        "vanishing_points": result["vanishing_points"]
    }
