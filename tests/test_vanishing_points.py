import numpy as np
import cv2
import pytest
from src.semantic.vanishing_points import detect_vanishing_points, score_vanishing_points


def make_perspective_image():
    """Synthetic image with lines converging to a single vanishing point."""
    img = np.ones((256, 256, 3), dtype=np.uint8) * 200
    vp = (128, 50)
    for x_start in range(0, 256, 30):
        cv2.line(img, (x_start, 256), vp, (50, 50, 50), 2)
    return img


def test_detect_returns_dict():
    img = make_perspective_image()
    result = detect_vanishing_points(img)
    assert "lines" in result
    assert "vanishing_points" in result
    assert "intersections" in result


def test_score_in_range():
    img = make_perspective_image()
    result = score_vanishing_points(img)
    assert "score" in result
    assert 0.0 <= result["score"] <= 1.0


def test_score_includes_lines_and_vps():
    img = make_perspective_image()
    result = score_vanishing_points(img)
    assert "lines" in result
    assert "vanishing_points" in result
