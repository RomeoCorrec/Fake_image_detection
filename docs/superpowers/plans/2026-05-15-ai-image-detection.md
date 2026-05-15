# AI Image Detection (Forensic Ensemble) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a forensic AI image detector with three independent analysis methods (frequency, semantic, DINOv2 classifier) unified in an interactive Gradio interface with visual explanations.

**Architecture:** Three-component ensemble — (1) FFT + SRM frequency analysis for fast artifact detection, (2) Hough/gradient semantic analysis with annotated visual overlays, (3) DINOv2-Small + logistic regression as the most powerful classifier. Users choose which method to apply via Gradio tabs; DINOv2 is last resort.

**Tech Stack:** `numpy`, `opencv-python`, `torch`, `transformers` (HuggingFace), `scikit-learn`, `gradio`, `Pillow`, `scipy`, `matplotlib`, `joblib`

---

## File Structure

```
fake_image_detection/
├── src/
│   ├── __init__.py
│   ├── frequency/
│   │   ├── __init__.py
│   │   ├── fft_analysis.py          # FFT radial spectrum + GAN artifact scoring
│   │   └── srm_residuals.py         # SRM noise residuals for diffusion detection
│   ├── semantic/
│   │   ├── __init__.py
│   │   ├── vanishing_points.py      # Hough transform vanishing point detection
│   │   ├── shadow_direction.py      # Gradient-based shadow consistency analysis
│   │   └── visualizer.py            # Draw annotated overlays on images
│   ├── classifier/
│   │   ├── __init__.py
│   │   ├── feature_extractor.py     # DINOv2-Small feature extraction (CPU-friendly)
│   │   └── predictor.py             # Load saved logistic regression + predict
│   ├── evaluate.py                  # AUC-ROC/F1 evaluation per method
│   └── app.py                       # Gradio interface (4 tabs)
├── notebooks/
│   └── train_dinov2_colab.ipynb     # Colab: download data, extract features, train, save
├── models/
│   └── .gitkeep                     # Saved logistic regression weights (.pkl)
├── tests/
│   ├── __init__.py
│   ├── test_fft_analysis.py
│   ├── test_srm_residuals.py
│   ├── test_vanishing_points.py
│   ├── test_shadow_direction.py
│   └── test_feature_extractor.py
├── data/
│   └── README.md                    # Dataset download instructions
└── requirements.txt
```

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`, `src/frequency/__init__.py`, `src/semantic/__init__.py`, `src/classifier/__init__.py`
- Create: `tests/__init__.py`, `models/.gitkeep`, `data/README.md`

- [ ] **Step 1: Create folder structure**

```powershell
New-Item -ItemType Directory -Force src/frequency, src/semantic, src/classifier, tests, models, notebooks, data
New-Item -ItemType File -Force src/__init__.py, src/frequency/__init__.py, src/semantic/__init__.py, src/classifier/__init__.py, tests/__init__.py, models/.gitkeep
```

- [ ] **Step 2: Create `requirements.txt`**

```
numpy>=1.24
opencv-python>=4.8
torch>=2.0
transformers>=4.40
scikit-learn>=1.3
gradio>=4.0
Pillow>=10.0
scipy>=1.11
matplotlib>=3.7
joblib>=1.3
```

- [ ] **Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages installed without errors.

- [ ] **Step 4: Create `data/README.md`**

```markdown
# Dataset Setup

## GenImage Subset (Training + In-distribution test)

1. Download from https://github.com/GenImage-Dataset/GenImage
2. Select generators: `stable_diffusion_v_1_4` and `dalle3`
3. Place images in:
   - `data/genimage/real/` — real images (ImageNet)
   - `data/genimage/ai/`   — AI-generated images
4. Recommended: 5000 real + 5000 AI for training, 1000+1000 for test

## FLUX Dataset (Out-of-distribution test)

Generate ~500 images using FLUX.1-schnell on Colab (see notebook Section 0).
Save to `data/flux/ai/`.
Download 500 real images from LAION to `data/flux/real/`.
```

- [ ] **Step 5: Commit**

```bash
git init
git add requirements.txt src/ tests/ models/ data/ notebooks/
git commit -m "chore: initial project structure"
```

---

## Task 2: FFT Radial Spectrum Analysis

**Files:**
- Create: `src/frequency/fft_analysis.py`
- Create: `tests/test_fft_analysis.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_fft_analysis.py`:

```python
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


def test_periodic_image_scores_higher_than_smooth():
    gan_img = make_synthetic_gan_image()
    natural_img = make_natural_image()
    assert score_fft(gan_img)["score"] >= score_fft(natural_img)["score"]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_fft_analysis.py -v
```

Expected: `ImportError` — module not found.

- [ ] **Step 3: Implement `src/frequency/fft_analysis.py`**

```python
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

    # GAN upsampling leaves periodic peaks → high local roughness in mid-frequencies
    q1, q3 = len(norm) // 4, 3 * len(norm) // 4
    mid = norm[q1:q3]
    local_roughness = float(np.mean(np.abs(np.diff(mid))))

    # Empirical range [0, 0.3] → normalized to [0, 1]
    score = float(np.clip(local_roughness / 0.3, 0.0, 1.0))
    return {"score": score, "spectrum": norm}
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_fft_analysis.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/frequency/fft_analysis.py tests/test_fft_analysis.py
git commit -m "feat: FFT radial spectrum analysis for GAN artifact detection"
```

---

## Task 3: SRM Residual Analysis

**Files:**
- Create: `src/frequency/srm_residuals.py`
- Create: `tests/test_srm_residuals.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_srm_residuals.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_srm_residuals.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement `src/frequency/srm_residuals.py`**

```python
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

    # Real camera noise has heavy tails (high kurtosis > 3).
    # Diffusion VAE decoder residuals are more Gaussian-like (kurtosis near 0).
    kurt = float(stats.kurtosis(flat))
    score = float(np.clip(1.0 - (kurt / 10.0), 0.0, 1.0))

    norm = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
    return {"score": score, "residual": norm.astype(np.float32)}
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_srm_residuals.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/frequency/srm_residuals.py tests/test_srm_residuals.py
git commit -m "feat: SRM residual analysis for diffusion model detection"
```

---

## Task 4: Vanishing Point Detection

**Files:**
- Create: `src/semantic/vanishing_points.py`
- Create: `tests/test_vanishing_points.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_vanishing_points.py`:

```python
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
```

- [ ] **Step 2: Run failing tests**

```bash
python -m pytest tests/test_vanishing_points.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement `src/semantic/vanishing_points.py`**

```python
import numpy as np
import cv2
from itertools import combinations


def _line_intersection(l1, l2):
    """Intersection of two lines in (rho, theta) Hough form. Returns (x, y) or None."""
    rho1, theta1 = l1
    rho2, theta2 = l2
    A = np.array([
        [np.cos(theta1), np.sin(theta1)],
        [np.cos(theta2), np.sin(theta2)]
    ])
    b = np.array([rho1, rho2])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    x, y = np.linalg.solve(A, b)
    return (float(x), float(y))


def _cluster_intersections(intersections, shape, bin_size=50):
    if not intersections:
        return []
    h, w = shape[:2]
    pts = np.array(intersections)
    bins_x = np.arange(-2 * w, 3 * w, bin_size)
    bins_y = np.arange(-2 * h, 3 * h, bin_size)
    hist, xedges, yedges = np.histogram2d(pts[:, 0], pts[:, 1], bins=[bins_x, bins_y])
    threshold = max(3, hist.max() * 0.3)
    vps = []
    for i, j in np.argwhere(hist > threshold):
        vps.append((float((xedges[i] + xedges[i + 1]) / 2),
                    float((yedges[j] + yedges[j + 1]) / 2)))
    return vps


def detect_vanishing_points(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    lines_raw = cv2.HoughLines(edges, 1, np.pi / 180, threshold=80)

    if lines_raw is None:
        return {"lines": [], "vanishing_points": [], "intersections": []}

    lines = [l[0] for l in lines_raw[:30]]
    h, w = image.shape[:2]
    intersections = []
    for l1, l2 in combinations(lines, 2):
        pt = _line_intersection(l1, l2)
        if pt is not None:
            x, y = pt
            if -2 * w < x < 3 * w and -2 * h < y < 3 * h:
                intersections.append(pt)

    vanishing_points = _cluster_intersections(intersections, image.shape)
    return {"lines": lines, "vanishing_points": vanishing_points, "intersections": intersections}


def score_vanishing_points(image: np.ndarray) -> dict:
    result = detect_vanishing_points(image)
    n_lines = len(result["lines"])
    n_vps = len(result["vanishing_points"])

    if n_lines < 5:
        score = 0.5   # not enough structure to analyze — neutral
    elif n_vps == 0:
        score = 0.7   # lines but no convergence — suspicious
    elif n_vps <= 3:
        score = 0.2   # 1–3 VPs is typical of real perspective scenes
    else:
        score = 0.65  # too many VPs — inconsistent geometry

    return {
        "score": score,
        "lines": result["lines"],
        "vanishing_points": result["vanishing_points"]
    }
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_vanishing_points.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/semantic/vanishing_points.py tests/test_vanishing_points.py
git commit -m "feat: vanishing point detection via Hough transform"
```

---

## Task 5: Shadow Direction Analysis

**Files:**
- Create: `src/semantic/shadow_direction.py`
- Create: `tests/test_shadow_direction.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_shadow_direction.py`:

```python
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
```

- [ ] **Step 2: Run failing tests**

```bash
python -m pytest tests/test_shadow_direction.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement `src/semantic/shadow_direction.py`**

```python
import numpy as np
import cv2


def compute_gradient_directions(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    angles = np.arctan2(gy, gx)

    # Keep only strong gradients (top 20%)
    threshold = np.percentile(magnitude, 80)
    return angles[magnitude > threshold].flatten()


def score_shadow_consistency(image: np.ndarray) -> dict:
    angles = compute_gradient_directions(image)

    if len(angles) < 10:
        return {"score": 0.5, "dominant_angle": 0.0, "angle_std": 0.0}

    # Circular mean and std (correct for angular wraparound)
    sin_mean = np.mean(np.sin(angles))
    cos_mean = np.mean(np.cos(angles))
    dominant_angle = float(np.arctan2(sin_mean, cos_mean))

    R = np.sqrt(sin_mean ** 2 + cos_mean ** 2)
    circular_std = float(np.sqrt(-2 * np.log(R + 1e-8)))

    # High circular std → inconsistent light → more likely AI
    score = float(np.clip(circular_std / np.pi, 0.0, 1.0))

    return {
        "score": score,
        "dominant_angle": float(np.degrees(dominant_angle)),
        "angle_std": float(np.degrees(circular_std))
    }
```

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/test_shadow_direction.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/semantic/shadow_direction.py tests/test_shadow_direction.py
git commit -m "feat: shadow direction consistency via circular gradient statistics"
```

---

## Task 6: Semantic Visualizer

**Files:**
- Create: `src/semantic/visualizer.py`

No unit tests — pure visualization, validated via the Gradio interface.

- [ ] **Step 1: Implement `src/semantic/visualizer.py`**

```python
import numpy as np
import cv2


def draw_vanishing_point_lines(image: np.ndarray, lines: list, vanishing_points: list) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]

    for rho, theta in lines[:20]:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * a)
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * a)
        cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 100), 1, cv2.LINE_AA)

    for vp in vanishing_points:
        x, y = int(vp[0]), int(vp[1])
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(vis, (x, y), 8, (0, 0, 255), -1)
            cv2.circle(vis, (x, y), 12, (255, 255, 255), 2)

    return vis


def draw_shadow_direction(image: np.ndarray, dominant_angle_deg: float, angle_std_deg: float) -> np.ndarray:
    vis = image.copy()
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2
    arrow_len = min(w, h) // 4

    angle_rad = np.radians(dominant_angle_deg)
    dx = int(arrow_len * np.cos(angle_rad))
    dy = int(arrow_len * np.sin(angle_rad))

    # Green = consistent (real), Red = inconsistent (AI suspect)
    color = (0, 200, 80) if angle_std_deg < 45 else (0, 80, 255)
    cv2.arrowedLine(vis, (cx, cy), (cx + dx, cy + dy), color, 3, tipLength=0.3)
    label = f"Light dir: {dominant_angle_deg:.0f}deg  std: {angle_std_deg:.0f}deg"
    cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


def draw_srm_residual(residual: np.ndarray) -> np.ndarray:
    vis = (residual * 255).astype(np.uint8)
    return cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)
```

- [ ] **Step 2: Commit**

```bash
git add src/semantic/visualizer.py
git commit -m "feat: visual overlay renderer for semantic analysis results"
```

---

## Task 7: DINOv2 Feature Extractor

**Files:**
- Create: `src/classifier/feature_extractor.py`
- Create: `tests/test_feature_extractor.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_feature_extractor.py`:

```python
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
```

- [ ] **Step 2: Run failing tests**

```bash
python -m pytest tests/test_feature_extractor.py -v
```

Expected: `ImportError`.

- [ ] **Step 3: Implement `src/classifier/feature_extractor.py`**

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOv2Extractor:
    def __init__(self, model_name: str = "facebook/dinov2-small"):
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def extract(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(image[..., ::-1])  # BGR → RGB
        inputs = self.processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().numpy()
```

- [ ] **Step 4: Run tests** (first run downloads ~85 MB model)

```bash
python -m pytest tests/test_feature_extractor.py -v
```

Expected: 4 tests PASS. First run takes ~30s for model download.

- [ ] **Step 5: Commit**

```bash
git add src/classifier/feature_extractor.py tests/test_feature_extractor.py
git commit -m "feat: DINOv2-small feature extractor via HuggingFace transformers"
```

---

## Task 8: DINOv2 Predictor + Colab Training Notebook

**Files:**
- Create: `src/classifier/predictor.py`
- Create: `notebooks/train_dinov2_colab.ipynb`

- [ ] **Step 1: Implement `src/classifier/predictor.py`**

```python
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
```

- [ ] **Step 2: Create `notebooks/train_dinov2_colab.ipynb`**

Create a new Colab notebook with these cells:

**Cell 1 — Setup:**
```python
!pip install transformers torch scikit-learn joblib Pillow tqdm

import os, glob
import numpy as np
from PIL import Image
from tqdm import tqdm
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import torch
from transformers import AutoImageProcessor, AutoModel
```

**Cell 2 — Mount Drive:**
```python
from google.colab import drive
drive.mount('/content/drive')
SAVE_PATH = '/content/drive/MyDrive/fake_detection/dinov2_head.pkl'
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
```

**Cell 3 — Load dataset paths (update dirs to your GenImage location in Drive):**
```python
def load_image_paths(real_dir, ai_dir, max_per_class=5000):
    real = glob.glob(f"{real_dir}/**/*.jpg", recursive=True)[:max_per_class]
    ai   = glob.glob(f"{ai_dir}/**/*.jpg",  recursive=True)[:max_per_class]
    return real + ai, [0] * len(real) + [1] * len(ai)

REAL_DIR = '/content/drive/MyDrive/genimage/real'
AI_DIR   = '/content/drive/MyDrive/genimage/ai'
paths, labels = load_image_paths(REAL_DIR, AI_DIR)
print(f"Real: {labels.count(0)}, AI: {labels.count(1)}")
```

**Cell 4 — Extract DINOv2 features on GPU:**
```python
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
model = AutoModel.from_pretrained("facebook/dinov2-small").cuda().eval()

def extract(img_path):
    img = Image.open(img_path).convert("RGB")
    inputs = {k: v.cuda() for k, v in processor(images=img, return_tensors="pt").items()}
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state[:, 0, :].squeeze().cpu().numpy()

features = []
for p in tqdm(paths):
    try:
        features.append(extract(p))
    except Exception:
        features.append(np.zeros(384))

X, y = np.array(features), np.array(labels)
np.save('/content/drive/MyDrive/fake_detection/X.npy', X)
np.save('/content/drive/MyDrive/fake_detection/y.npy', y)
```

**Cell 5 — Train logistic regression + evaluate:**
```python
X = np.load('/content/drive/MyDrive/fake_detection/X.npy')
y = np.load('/content/drive/MyDrive/fake_detection/y.npy')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
clf.fit(X_train, y_train)

y_proba = clf.predict_proba(X_test)[:, 1]
print(f"AUC-ROC: {roc_auc_score(y_test, y_proba):.3f}")
print(classification_report(y_test, clf.predict(X_test), target_names=["Real", "AI"]))

joblib.dump(clf, SAVE_PATH)
print(f"Saved to {SAVE_PATH}")
```

After training, download `dinov2_head.pkl` from Drive and place it in `models/`.

- [ ] **Step 3: Commit**

```bash
git add src/classifier/predictor.py notebooks/train_dinov2_colab.ipynb
git commit -m "feat: DINOv2 predictor + Colab training notebook"
```

---

## Task 9: Gradio Interface

**Files:**
- Create: `src/app.py`

- [ ] **Step 1: Implement `src/app.py`**

```python
import numpy as np
import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.frequency.fft_analysis import score_fft
from src.frequency.srm_residuals import score_srm
from src.semantic.vanishing_points import score_vanishing_points
from src.semantic.shadow_direction import score_shadow_consistency
from src.semantic.visualizer import draw_vanishing_point_lines, draw_shadow_direction, draw_srm_residual
from src.classifier.predictor import DINOv2Predictor


def _to_bgr(pil_img) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _spectrum_plot(spectrum: np.ndarray) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(spectrum, color="#00bfff", linewidth=1.5)
    ax.set_title("Radial FFT Spectrum", fontsize=11)
    ax.set_xlabel("Frequency (px⁻¹)")
    ax.set_ylabel("Magnitude (log)")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    for item in [ax.title, ax.xaxis.label, ax.yaxis.label]:
        item.set_color("white")
    ax.tick_params(colors="white")
    plt.tight_layout()
    return fig


def analyze_frequency(pil_img):
    img = _to_bgr(pil_img)
    fft_r = score_fft(img)
    srm_r = score_srm(img)
    combined = 0.6 * fft_r["score"] + 0.4 * srm_r["score"]
    label = "⚠️ Likely AI-generated" if combined > 0.5 else "✅ Likely Real"

    srm_rgb = cv2.cvtColor(draw_srm_residual(srm_r["residual"]), cv2.COLOR_BGR2RGB)
    summary = (
        f"**{label}**\n\n"
        f"- FFT artifact score: `{fft_r['score']:.2f}` (GAN upsampling)\n"
        f"- SRM residual score: `{srm_r['score']:.2f}` (VAE decoder trace)\n"
        f"- Combined: `{combined:.2f}`"
    )
    return _spectrum_plot(fft_r["spectrum"]), srm_rgb, summary


def analyze_semantic(pil_img):
    img = _to_bgr(pil_img)
    vp_r = score_vanishing_points(img)
    sh_r = score_shadow_consistency(img)
    combined = 0.5 * vp_r["score"] + 0.5 * sh_r["score"]
    label = "⚠️ Likely AI-generated" if combined > 0.5 else "✅ Likely Real"

    vp_rgb = cv2.cvtColor(
        draw_vanishing_point_lines(img, vp_r["lines"], vp_r["vanishing_points"]),
        cv2.COLOR_BGR2RGB
    )
    sh_rgb = cv2.cvtColor(
        draw_shadow_direction(img.copy(), sh_r["dominant_angle"], sh_r["angle_std"]),
        cv2.COLOR_BGR2RGB
    )
    summary = (
        f"**{label}**\n\n"
        f"- Vanishing points: `{vp_r['score']:.2f}` "
        f"({len(vp_r['vanishing_points'])} VP detected)\n"
        f"- Shadow consistency: `{sh_r['score']:.2f}` "
        f"(light std: {sh_r['angle_std']:.1f}°)\n"
        f"- Combined: `{combined:.2f}`"
    )
    return vp_rgb, sh_rgb, summary


def analyze_dinov2(pil_img):
    if not DINOv2Predictor.is_available():
        return (
            "**DINOv2 model not loaded.**\n\n"
            "Run `notebooks/train_dinov2_colab.ipynb` on Colab, "
            "then place `dinov2_head.pkl` in the `models/` folder."
        )
    img = _to_bgr(pil_img)
    result = DINOv2Predictor().predict(img)
    label = "⚠️ Likely AI-generated" if result["score"] > 0.5 else "✅ Likely Real"
    return (
        f"**{label}**\n\n"
        f"- P(AI-generated): `{result['score']:.3f}`\n"
        f"- P(Real): `{1 - result['score']:.3f}`\n\n"
        "_DINOv2-Small + Logistic Regression, trained on GenImage (SD v1.4 + DALL-E 3)_"
    )


def analyze_all(pil_img):
    img = _to_bgr(pil_img)
    fft_r = score_fft(img)
    srm_r = score_srm(img)
    vp_r = score_vanishing_points(img)
    sh_r = score_shadow_consistency(img)

    freq_score = 0.6 * fft_r["score"] + 0.4 * srm_r["score"]
    sem_score  = 0.5 * vp_r["score"]  + 0.5 * sh_r["score"]

    dino_score = None
    if DINOv2Predictor.is_available():
        dino_score = DINOv2Predictor().predict(img)["score"]

    scores = [freq_score, sem_score] + ([dino_score] if dino_score is not None else [])
    final = float(np.mean(scores))
    label = "⚠️ Likely AI-generated" if final > 0.5 else "✅ Likely Real"

    dino_cell = f"`{dino_score:.2f}`" if dino_score is not None else "_not loaded_"
    return (
        f"## {label}\n\n"
        f"| Method | Score |\n|---|---|\n"
        f"| Frequency (FFT+SRM) | `{freq_score:.2f}` |\n"
        f"| Semantic (VP+Shadow) | `{sem_score:.2f}` |\n"
        f"| DINOv2 classifier | {dino_cell} |\n"
        f"| **Final** | **`{final:.2f}`** |\n\n"
        "_Score > 0.5 → AI-generated_"
    )


with gr.Blocks(title="Forensic AI Image Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Forensic AI Image Detector\nUpload an image and choose your analysis method.")
    image_input = gr.Image(type="pil", label="Input Image")

    with gr.Tabs():
        with gr.Tab("Frequency Analysis"):
            gr.Markdown("Detects GAN upsampling artifacts (FFT) and VAE decoder traces (SRM).")
            btn_freq = gr.Button("Analyze", variant="primary")
            with gr.Row():
                plot_fft = gr.Plot(label="FFT Radial Spectrum")
                img_srm  = gr.Image(label="SRM Residual Map")
            txt_freq = gr.Markdown()
            btn_freq.click(analyze_frequency, inputs=image_input,
                           outputs=[plot_fft, img_srm, txt_freq])

        with gr.Tab("Semantic Analysis"):
            gr.Markdown("Checks geometric consistency (vanishing points) and lighting coherence (shadow direction).")
            btn_sem = gr.Button("Analyze", variant="primary")
            with gr.Row():
                img_vp     = gr.Image(label="Vanishing Points")
                img_shadow = gr.Image(label="Shadow Direction")
            txt_sem = gr.Markdown()
            btn_sem.click(analyze_semantic, inputs=image_input,
                          outputs=[img_vp, img_shadow, txt_sem])

        with gr.Tab("DINOv2 Classifier"):
            gr.Markdown("DINOv2-Small + Logistic Regression trained on GenImage. Most accurate method.")
            btn_dino = gr.Button("Analyze", variant="primary")
            txt_dino = gr.Markdown()
            btn_dino.click(analyze_dinov2, inputs=image_input, outputs=txt_dino)

        with gr.Tab("Synthesis"):
            gr.Markdown("Combines all available methods into a final verdict.")
            btn_all = gr.Button("Run Full Analysis", variant="primary")
            txt_all = gr.Markdown()
            btn_all.click(analyze_all, inputs=image_input, outputs=txt_all)

demo.launch()
```

- [ ] **Step 2: Test the interface**

```bash
python -m src.app
```

Expected: Gradio opens at `http://127.0.0.1:7860`. Frequency and Semantic tabs work immediately. DINOv2 tab shows "model not loaded" until `models/dinov2_head.pkl` exists.

- [ ] **Step 3: Commit**

```bash
git add src/app.py
git commit -m "feat: Gradio interface with 4 tabs (frequency, semantic, DINOv2, synthesis)"
```

---

## Task 10: Evaluation Pipeline

**Files:**
- Create: `src/evaluate.py`

- [ ] **Step 1: Implement `src/evaluate.py`**

```python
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
```

- [ ] **Step 2: Run in-distribution evaluation (once GenImage test set is downloaded)**

```bash
python -m src.evaluate --real data/genimage/test/real --ai data/genimage/test/ai --name "GenImage (in-distribution)"
```

- [ ] **Step 3: Run out-of-distribution evaluation**

```bash
python -m src.evaluate --real data/flux/real --ai data/flux/ai --name "FLUX (out-of-distribution)"
```

- [ ] **Step 4: Commit**

```bash
git add src/evaluate.py
git commit -m "feat: evaluation pipeline with AUC-ROC and F1 per method"
```

---

## Self-Review

### Spec Coverage
| Requirement | Task |
|---|---|
| General images (not faces only) | All tasks — no face-specific logic |
| FFT radial spectrum (GAN artifacts) | Task 2 |
| SRM residuals (diffusion artifacts) | Task 3 |
| Vanishing points + visual overlay | Tasks 4 + 6 |
| Shadow direction + visual overlay | Tasks 5 + 6 |
| DINOv2-Small + linear head | Tasks 7 + 8 |
| Gradio — user chooses method via tabs | Task 9 |
| DINOv2 as last tab (last resort) | Task 9 |
| Lines/arrows drawn on image | Tasks 6 + 9 |
| Training on Colab | Task 8 |
| CPU-only inference in local | `torch.no_grad()`, no `.cuda()` calls in predictor |
| AUC-ROC + F1, in & out-of-distribution | Task 10 |

### Placeholder Scan
No TBD, TODO, "similar to", or "appropriate" references found.

### Type Consistency
- `score_fft(img)` → `{"score": float, "spectrum": np.ndarray}` — consistent across Tasks 2, 9, 10
- `score_srm(img)` → `{"score": float, "residual": np.ndarray}` — consistent across Tasks 3, 9, 10
- `score_vanishing_points(img)` → `{"score": float, "lines": list, "vanishing_points": list}` — consistent across Tasks 4, 6, 9, 10
- `score_shadow_consistency(img)` → `{"score": float, "dominant_angle": float, "angle_std": float}` — consistent across Tasks 5, 6, 9, 10
- `DINOv2Predictor().predict(img)` → `{"score": float, "label": str}` — consistent across Tasks 8, 9, 10
