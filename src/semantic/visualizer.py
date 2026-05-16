import numpy as np
import cv2


def draw_vanishing_point_lines(image: np.ndarray, lines: list, vanishing_points: list) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]

    for rho, theta in lines[:20]:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * a)
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * a)
        cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 100), 1, cv2.LINE_AA)

    for vp in vanishing_points:
        x, y = int(vp[0]), int(vp[1])
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
            cv2.circle(vis, (x, y), 12, (255, 255, 255), 2)

    return vis


def draw_shadow_direction(image: np.ndarray, dominant_angle_deg: float, angle_std_deg: float) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2
    arrow_len = min(w, h) // 4

    angle_rad = np.radians(dominant_angle_deg)
    dx = int(arrow_len * np.cos(angle_rad))
    dy = int(arrow_len * np.sin(angle_rad))

    # Green = consistent (real), Red = inconsistent (AI suspect)
    color = (0, 200, 80) if angle_std_deg < 45 else (0, 80, 255)
    cv2.arrowedLine(vis, (cx, cy), (cx + dx, cy + dy), color, 3, tipLength=0.3)
    label = f"Light dir: {dominant_angle_deg:.0f}deg  std: {angle_std_deg:.0f}deg"
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


def draw_srm_residual(residual: np.ndarray) -> np.ndarray:
    vis = (residual * 255).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
