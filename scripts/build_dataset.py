"""
Build the training/test dataset for forensic AI image detection.

Source: Parveshiiii/AI-vs-Real (HuggingFace)
  - 13 999 images (actual count, card claims 9999 - known mismatch)
  - ~2.2 GB, no authentication required, MIT license
  - Label distribution: 0=AI (3333), 1=Real (10666) - imbalanced

The script balances the classes automatically using the minority class count.

Output layout:
  data/
    train/
      real/   (80% of minority class)
      ai/     (80% of minority class)
    test/
      real/   (20% of minority class)
      ai/     (20% of minority class)
"""

import os
import sys
import random
from pathlib import Path

DATASET_ID  = "Parveshiiii/AI-vs-Real"
OUTPUT_ROOT = Path(__file__).parent.parent / "data"
TRAIN_RATIO = 0.80
SEED        = 42

# Label convention in this dataset: 0=AI, 1=Real
LABEL_AI   = 0
LABEL_REAL = 1


def install_deps():
    try:
        import datasets  # noqa: F401
    except ImportError:
        print("Installing 'datasets' library...")
        os.system(f"{sys.executable} -m pip install datasets Pillow -q")


def save_images(subset, out_dir: Path, n: int, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = 0
    for ex in subset:
        if saved >= n:
            break
        img = ex["image"]
        if img is None:
            skipped += 1
            continue
        try:
            img.convert("RGB").save(out_dir / f"{prefix}_{saved:05d}.jpg", "JPEG", quality=90)
            saved += 1
        except Exception:
            skipped += 1
        if saved % 500 == 0 and saved > 0:
            print(f"  {saved}/{n} saved...")
    if skipped:
        print(f"  ({skipped} corrupt entries skipped)")
    return saved


def main():
    install_deps()
    from datasets import load_dataset

    print("\n" + "="*60)
    print(f"Building dataset from {DATASET_ID}")
    print("="*60 + "\n")

    print("Loading from HuggingFace cache (or downloading ~2.2 GB)...")
    # verification_mode bypasses metadata mismatch (card says 9999, actual is 13999)
    ds = load_dataset(DATASET_ID, split="train", verification_mode="no_checks")
    ds = ds.shuffle(seed=SEED)

    total = len(ds)
    print(f"Total images: {total}\n")

    # Collect indices per class
    ai_idx   = [i for i in range(total) if ds[i]["binary_label"] == LABEL_AI]
    real_idx = [i for i in range(total) if ds[i]["binary_label"] == LABEL_REAL]

    print(f"  AI images:   {len(ai_idx)}")
    print(f"  Real images: {len(real_idx)}")

    # Balance: use minority class count
    n_per_class = min(len(ai_idx), len(real_idx))
    n_train = int(n_per_class * TRAIN_RATIO)
    n_test  = n_per_class - n_train
    print(f"\n  Using {n_per_class} per class ({n_train} train / {n_test} test)\n")

    random.seed(SEED)
    random.shuffle(ai_idx)
    random.shuffle(real_idx)

    splits = [
        (ds.select(ai_idx[:n_train]),            OUTPUT_ROOT / "train" / "ai",   n_train, "ai_train"),
        (ds.select(real_idx[:n_train]),           OUTPUT_ROOT / "train" / "real", n_train, "real_train"),
        (ds.select(ai_idx[n_train:n_per_class]),  OUTPUT_ROOT / "test"  / "ai",   n_test,  "ai_test"),
        (ds.select(real_idx[n_train:n_per_class]),OUTPUT_ROOT / "test"  / "real", n_test,  "real_test"),
    ]

    for subset, out_dir, n, prefix in splits:
        rel = out_dir.relative_to(OUTPUT_ROOT.parent)
        print(f"Saving {prefix} -> {rel}")
        saved = save_images(subset, out_dir, n, prefix)
        print(f"  Done: {saved} images\n")

    print("="*60)
    print("Dataset ready:")
    for split in ["train", "test"]:
        for cls in ["real", "ai"]:
            d = OUTPUT_ROOT / split / cls
            count = len(list(d.glob("*.jpg"))) if d.exists() else 0
            print(f"  data/{split}/{cls}/  ->  {count} images")
    print("="*60)
    print("\nNext: upload data/train/ to Google Drive, then run")
    print("  notebooks/train_dinov2_colab.ipynb")
    print("\nColab paths to set in notebook Cell 3:")
    print("  REAL_DIR = '/content/drive/MyDrive/fake_detection/train/real'")
    print("  AI_DIR   = '/content/drive/MyDrive/fake_detection/train/ai'")


if __name__ == "__main__":
    main()
