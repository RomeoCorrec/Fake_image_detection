import numpy as np
import cv2


def compute_gradient_directions(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    angles = np.arctan2(gy, gx)

    # Keep only strong gradients (top 20%)
    threshold = np.percentile(magnitude, 80)
    return angles[magnitude >= threshold].flatten()


def score_shadow_consistency(image: np.ndarray) -> dict:
    angles = compute_gradient_directions(image)

    if len(angles) < 10:
        return {"score": 0.5, "dominant_angle": 0.0, "angle_std": 0.0}

    # Circular mean and std (correct for angular wraparound)
    sin_mean = np.mean(np.sin(angles))
    cos_mean = np.mean(np.cos(angles))
    dominant_angle = float(np.arctan2(sin_mean, cos_mean))

    R = np.sqrt(sin_mean ** 2 + cos_mean ** 2)
    # Clamp R to avoid log(0) and log(x > 1), which would cause NaN
    R = np.clip(R, 1e-8, 1.0)
    circular_std = float(np.sqrt(np.maximum(-2 * np.log(R), 0)))

    # High circular std → inconsistent light → more likely AI
    score = float(np.clip(circular_std / np.pi, 0.0, 1.0))

    return {
        "score": score,
        "dominant_angle": float(np.degrees(dominant_angle)),
        "angle_std": float(np.degrees(circular_std))
    }
