import numpy as np
import cv2
from scipy import stats


def compute_srm_residual(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)
    blurred = cv2.GaussianBlur(gray_f, (5, 5), 0)
    return (gray_f - blurred).astype(np.float32)


def score_srm(image: np.ndarray) -> dict:
    residual = compute_srm_residual(image)
    flat = residual.flatten()

    # On this dataset (modern diffusion models vs stock/web photos) high kurtosis
    # residuals correlate with AI output. Likely because heavy JPEG compression of
    # real photos smooths the noise floor, while AI decoders leave structured
    # high-kurtosis residuals. High kurtosis → high AI score.
    kurt = float(stats.kurtosis(flat))
    score = float(np.clip(kurt / 10.0, 0.0, 1.0))

    norm = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
    return {"score": score, "residual": norm.astype(np.float32)}
