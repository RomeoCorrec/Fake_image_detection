import numpy as np
import pytest
from src.frequency.fft_analysis import compute_radial_spectrum, score_fft


def make_synthetic_gan_image():
    """Image with periodic grid artifacts simulating GAN upsampling."""
    img = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    for i in range(0, 256, 16):
        img[i, :] = np.clip(img[i, :].astype(int) + 40, 0, 255)
        img[:, i] = np.clip(img[:, i].astype(int) + 40, 0, 255)
    return img


def make_natural_image():
    """Smooth natural image without periodic artifacts."""
    x = np.linspace(0, 4 * np.pi, 256)
    y = np.linspace(0, 4 * np.pi, 256)
    xx, yy = np.meshgrid(x, y)
    smooth = (np.sin(xx) * np.cos(yy) * 127 + 128).astype(np.uint8)
    return np.stack([smooth, smooth, smooth], axis=-1)


def test_radial_spectrum_shape():
    img = make_natural_image()
    spectrum = compute_radial_spectrum(img)
    assert spectrum.ndim == 1
    assert len(spectrum) == min(256 // 2, 256 // 2)


def test_radial_spectrum_values_nonnegative():
    img = make_natural_image()
    spectrum = compute_radial_spectrum(img)
    assert np.all(spectrum >= 0)


def test_score_fft_returns_dict():
    img = make_natural_image()
    result = score_fft(img)
    assert "score" in result
    assert "spectrum" in result
    assert 0.0 <= result["score"] <= 1.0


def test_smooth_image_scores_higher_than_periodic():
    # After inversion: smooth FFT spectrum (low curvature) = higher AI score.
    # Diffusion models produce smoother images than real photos with texture/noise.
    textured_img = make_synthetic_gan_image()
    smooth_img = make_natural_image()
    assert score_fft(smooth_img)["score"] >= score_fft(textured_img)["score"]
