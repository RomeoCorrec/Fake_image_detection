import numpy as np
import cv2


def compute_radial_spectrum(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    fft = np.fft.fft2(gray.astype(np.float32))
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    cy, cx = h // 2, w // 2
    max_r = min(cx, cy)
    radial = np.zeros(max_r)
    counts = np.zeros(max_r)

    ys, xs = np.ogrid[:h, :w]
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).astype(int)
    mask = dist < max_r
    np.add.at(radial, dist[mask], magnitude[mask])
    np.add.at(counts, dist[mask], 1)

    return radial / np.maximum(counts, 1)


def score_fft(image: np.ndarray) -> dict:
    spectrum = compute_radial_spectrum(image)
    norm = (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min() + 1e-8)

    # GAN upsampling artifacts appear as peaks in low-to-mid frequency bands
    # Focus on detecting high-amplitude peaks (periodic patterns)

    # Look for peaks by computing second derivative (curvature)
    # High curvature = sharp peaks = periodic artifacts
    if len(norm) > 3:
        # Smooth slightly to reduce noise
        smoothed = np.convolve(norm, np.array([0.25, 0.5, 0.25]), mode='same')
        # Compute second derivative (curvature)
        second_deriv = np.diff(smoothed, n=2)
        # Peak detection: sum of squared second derivatives
        curvature = float(np.mean(second_deriv ** 2))
    else:
        curvature = 0.0

    # Empirical range [0, 0.2] → normalized to [0, 1]
    score = float(np.clip(curvature / 0.2, 0.0, 1.0))
    return {"score": score, "spectrum": norm}
