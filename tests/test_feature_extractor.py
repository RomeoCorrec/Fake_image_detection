import numpy as np
import pytest
from src.classifier.feature_extractor import DINOv2Extractor


def test_extractor_loads():
    extractor = DINOv2Extractor()
    assert extractor is not None


def test_features_shape():
    extractor = DINOv2Extractor()
    img = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    features = extractor.extract(img)
    assert features.ndim == 1
    assert features.shape[0] == 384  # DINOv2-small CLS token dimension


def test_features_deterministic():
    extractor = DINOv2Extractor()
    img = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    f1 = extractor.extract(img)
    f2 = extractor.extract(img)
    np.testing.assert_array_equal(f1, f2)


def test_different_images_different_features():
    extractor = DINOv2Extractor()
    rng = np.random.default_rng(0)
    img1 = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    img2 = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert not np.allclose(extractor.extract(img1), extractor.extract(img2))
