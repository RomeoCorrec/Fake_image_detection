import numpy as np
import pytest
from src.semantic.shadow_direction import compute_gradient_directions, score_shadow_consistency


def make_consistent_light_image():
    """Uniform horizontal gradient — all gradients point the same direction."""
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    for i in range(128):
        img[:, i] = int(i * 2)
    return img


def make_random_image():
    return np.random.default_rng(7).integers(0, 255, (128, 128, 3), dtype=np.uint8)


def test_gradient_directions_shape():
    img = make_consistent_light_image()
    angles = compute_gradient_directions(img)
    assert angles.ndim == 1
    assert len(angles) > 0


def test_score_returns_dict():
    img = make_consistent_light_image()
    result = score_shadow_consistency(img)
    assert "score" in result
    assert "dominant_angle" in result
    assert "angle_std" in result
    assert 0.0 <= result["score"] <= 1.0


def test_consistent_scores_lower_than_random():
    consistent = make_consistent_light_image()
    random_img = make_random_image()
    assert score_shadow_consistency(consistent)["score"] <= score_shadow_consistency(random_img)["score"]
