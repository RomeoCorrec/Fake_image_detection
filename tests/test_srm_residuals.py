import numpy as np
import pytest
from src.frequency.srm_residuals import compute_srm_residual, score_srm


def make_natural_image():
    return np.random.default_rng(42).integers(100, 200, (256, 256, 3), dtype=np.uint8)


def test_residual_shape():
    img = make_natural_image()
    residual = compute_srm_residual(img)
    assert residual.shape == img.shape[:2]


def test_residual_dtype():
    img = make_natural_image()
    residual = compute_srm_residual(img)
    assert residual.dtype == np.float32


def test_score_srm_returns_dict():
    img = make_natural_image()
    result = score_srm(img)
    assert "score" in result
    assert "residual" in result
    assert 0.0 <= result["score"] <= 1.0
