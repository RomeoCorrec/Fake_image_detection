import argparse
import glob
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, f1_score, classification_report

from src.frequency.fft_analysis import score_fft
from src.frequency.srm_residuals import score_srm
from src.semantic.vanishing_points import score_vanishing_points
from src.semantic.shadow_direction import score_shadow_consistency
from src.classifier.predictor import DINOv2Predictor


def load_dataset(real_dir: str, ai_dir: str, max_per_class: int = 500):
    real = glob.glob(f"{real_dir}/**/*.jpg", recursive=True)[:max_per_class]
    ai   = glob.glob(f"{ai_dir}/**/*.jpg",  recursive=True)[:max_per_class]
    return real + ai, [0] * len(real) + [1] * len(ai)


def evaluate_method(paths, labels, score_fn, name: str):
    scores = []
    for p in paths:
        img = cv2.imread(p)
        scores.append(score_fn(img)["score"] if img is not None else 0.5)

    y, s = np.array(labels), np.array(scores)
    auc = roc_auc_score(y, s)
    f1  = f1_score(y, (s > 0.5).astype(int))
    print(f"\n{name}\n  AUC-ROC: {auc:.3f}  |  F1: {f1:.3f}")
    return {"auc": auc, "f1": f1}


def _freq_score(img):
    return {"score": 0.6 * score_fft(img)["score"] + 0.4 * score_srm(img)["score"]}

def _sem_score(img):
    return {"score": 0.5 * score_vanishing_points(img)["score"] + 0.5 * score_shadow_consistency(img)["score"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real",  required=True)
    parser.add_argument("--ai",    required=True)
    parser.add_argument("--max",   type=int, default=500)
    parser.add_argument("--name",  default="Test set")
    args = parser.parse_args()

    paths, labels = load_dataset(args.real, args.ai, args.max)
    print(f"\n=== {args.name} ({len(paths)} images) ===")

    evaluate_method(paths, labels, score_fft,   "FFT only")
    evaluate_method(paths, labels, score_srm,   "SRM only")
    evaluate_method(paths, labels, _freq_score, "Frequency (FFT+SRM)")
    evaluate_method(paths, labels, _sem_score,  "Semantic (VP+Shadow)")

    if DINOv2Predictor.is_available():
        evaluate_method(paths, labels, DINOv2Predictor().predict, "DINOv2")
