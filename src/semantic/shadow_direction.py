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
    R = np.clip(R, 1e-8, 1.0)
    circular_std = float(np.sqrt(np.maximum(-2 * np.log(R), 0)))

    # Scoring rationale:
    # - std < 0.5 rad (29°): single dominant light source → strongly real (0.1)
    # - std < 1.0 rad (57°): somewhat consistent → probably real (0.3)
    # - std 1.0–2.2 rad: complex scene, method can't discriminate → neutral (0.5)
    # - std > 2.2 rad: near-uniform distribution, slightly suspicious (0.6)
    # Complex real images (crowd, forest, cityscape) and complex AI images both
    # land in the neutral zone — we avoid false positives by not over-claiming.
    if circular_std < 0.5:
        score = 0.1
    elif circular_std < 1.0:
        score = 0.3
    elif circular_std < 2.2:
        score = 0.5
    else:
        score = 0.6

    return {
        "score": score,
        "dominant_angle": float(np.degrees(dominant_angle)),
        "angle_std": float(np.degrees(circular_std))
    }
