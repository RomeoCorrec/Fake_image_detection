import numpy as np
import joblib
from pathlib import Path
from src.classifier.feature_extractor import DINOv2Extractor


class DINOv2Predictor:
    def __init__(self, model_path: str = "models/dinov2_head.pkl"):
        self.extractor = DINOv2Extractor()
        self.clf = joblib.load(model_path)

    def predict(self, image: np.ndarray) -> dict:
        features = self.extractor.extract(image).reshape(1, -1)
        proba = self.clf.predict_proba(features)[0]
        return {
            "score": float(proba[1]),   # P(AI-generated)
            "label": "AI" if proba[1] > 0.5 else "Real"
        }

    @classmethod
    def is_available(cls, model_path: str = "models/dinov2_head.pkl") -> bool:
        return Path(model_path).exists()
