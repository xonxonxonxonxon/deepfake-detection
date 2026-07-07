# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

**AI-Powered Deepfake Detection System (v3 Accuracy Edition)** — a Streamlit-based web application that detects deepfakes in uploaded images and videos using a face-first validation pipeline. Built as a Final Year Project at Tunku Abdul Rahman University of Management and Technology.

- **Author**: Syed Raiz Jamallulil
- **Python**: 3.14
- **Framework**: Streamlit (runs on port 8501)

## Commands

```bash
# Run the app (Streamlit UI)
streamlit run app.py

# Run the REST API (separate terminal)
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Docker (single service)
docker build -t deepguard .
docker run -p 8501:8501 deepguard

# Docker (both services)
docker-compose up -d

# Tests
python -m pytest tests/ -v

# Fine-tune the model on your own images
pip install accelerate peft torchvision
# 1. Organise data as: data/train/{real,fake}/ and data/val/{real,fake}/
# 2. Run:
python finetune.py
# 3. Change MODEL_IDS in detector.py to: ["./deepfake-finetuned"]

# Benchmark
python benchmark.py --dir data/val --csv report.csv

# The app will be served at http://localhost:8501
```

## Project Architecture

### File Map

```
.
├── app.py              # Streamlit frontend (7 tabs)
├── api.py              # FastAPI REST API (port 8000)          ★ NEW
├── auth.py             # Password-based authentication         ★ NEW
├── config.py           # Centralised config dataclass          ★ NEW
├── database.py         # SQLite v2 (caching, per-face signals, search)
├── detector.py         # Deepfake detection pipeline (v3)
├── log_config.py       # Rotating-file + console logging       ★ NEW
├── finetune.py         # LoRA fine-tuning script
├── finetune_convnext.py# ConvNeXt fine-tuning script
├── benchmark.py        # Validation-set benchmark
├── requirements.txt    # Pinned dependencies                   ★ NEW
├── Dockerfile          # Multi-stage build                     ★ REWRITTEN
├── docker-compose.yml  # Streamlit + API services              ★ NEW
├── .github/workflows/  # CI/CD (test → build → scan)          ★ NEW
├── tests/
│   ├── test_detector.py    # 28 unit tests                     ★ NEW
│   └── test_database.py    # 6 integration tests               ★ NEW
└── .streamlit/
    ├── secrets.toml            # Auth credentials (gitignored)  ★ NEW
    └── secrets.toml.example    # Template for contributors      ★ NEW
```

### `app.py` — Streamlit Frontend
- Six tabs: Home, Upload & Analyze, History, Video Analysis, Educational Module, About
- Dark glassmorphism theme via inline CSS
- Image uploader accepts JPG/PNG; Video uploader accepts MP4/AVI/MOV/WEBM/MKV
- Displays original image + annotated output side-by-side
- Shows per-face analysis cards with label (Fake/Real/Inconclusive), confidence %, tier, TTA/Aligned badges
- Video analysis: frame sampling (configurable rate), per-face tracking across frames, temporal aggregation, sample annotated frames
- Logs results to SQLite via `database.py`

### `detector.py` — Deepfake Detection Pipeline (v3)

The detection pipeline has these stages:

1. **Face Detection** — MediaPipe BlazeFace (full-range + short-range) is the primary detector. Falls back to OpenCV DNN SSD (`res10_300x300_ssd` caffemodel) if MediaPipe returns nothing. MediaPipe models (`blaze_face_*.tflite`) auto-download on first run.

2. **Image Quality Assessment** — Checks mean brightness (V channel) and Laplacian variance; returns warnings for dark/blurry images.

3. **Face Alignment** — MediaPipe 478-point FaceMesh detects landmarks. Affine warp maps eyes/nose/mouth to canonical positions, removing pose variance. Applied only for faces >= 100px. 20% padded crops give facial context (hairline, ears, neck).

4. **Style Filter** — `prithivMLmods/Multilabel-Portrait-SigLIP2` model filters out non-biometric (cartoon/anime/sketch) faces before deepfake classification.

5. **Single Model Classification** — Uses `king1oo1/deepfake-model` (SigLIP2 architecture).
   - NOTE: `dima806/deepfake_vs_real_image_detection` was tested and found to predict ~99% "Real" for almost every input, destroying ensemble accuracy. It has been permanently removed.
   - Fake probability scored 0-100%; classified as **Fake** if >= 50%, **Real** otherwise.

6. **Test-Time Augmentation (TTA)** — For borderline cases (base confidence 15-85%), averages predictions across 4 variants: original, horizontal flip, ±3° rotation.

7. **Frequency Spectral Analysis** — FFT-based energy distribution analysis calibrated for face crops:
   - **Spectral rolloff**: measures mid-to-high energy ratio. Face crops naturally have abundant HF detail; only extreme deviations (rolloff < 0.5 or > 3.5) trigger.
   - **LF energy concentration**: flags faces with unusually high (> 35%) or low (< 8%) low-frequency energy.
   - **Channel coherence**: checks cross-channel correlation in HF residuals. Real cameras produce correlated noise; synthetic generators often produce uncorrelated channel noise.

8. **Noise Inconsistency Analysis** — Conservative detector for extreme noise patterns (very over-smoothed or unnaturally grainy). Rarely triggers on real photos.

9. **Color Artifact Analysis** — Checks for unnaturally narrow saturation distribution and extreme skin-tone hue over-concentration (> 85%). Conservative — only triggers on extreme cases.

10. **Boundary Artifact Detection** — Compares Laplacian variance at face edge vs. face center to catch blending artifacts common in composite faces.

11. **Model-Dominant Signal Fusion** — Reweighted fusion where the model score is primary:
    - Frequency (spectral rolloff) is the only physical signal used for contradiction.
    - Corrections ONLY pull toward 50% (weaken confidence), never flip a verdict.
    - False-positive guard: if model > 55% Fake but no frequency anomaly, pull toward 50%.
    - False-negative guard: if model < 40% Real but strong frequency anomaly, pull toward 50%.

12. **Confidence Tiers**:
    - >= 80% → **Confident**
    - 65–79% → **Likely**
    - < 65% → **Uncertain**

13. **Video Processing** — Frame sampling at configurable rate, face tracking across frames via IoU matching, temporal aggregation (weighted by track length), per-track majority verdict.

Key design choices:
- Custom NMS deduplicates overlapping face detections (IoU + center-distance)
- Aspect ratio filter (0.4–2.2 MediaPipe, 0.5–2.0 DNN fallback)
- Minimum area filter (0.2% of image for MediaPipe, 0.3% for DNN)
- AVIF/WEBP support via PIL fallback when OpenCV can't decode
- All physical signals are conservative — they never override the model, only reduce confidence

### `database.py` — SQLite Persistence
- Creates `scans` table: id, filename, timestamp, prediction_label, confidence, faces_detected, saved_image_path
- `init_db()` — idempotent table creation
- `log_scan()` — insert a scan record
- `get_scan_history()` — returns all records ordered by latest first

### Model Files (auto-downloaded on first run)
- `blaze_face_short_range.tflite` — MediaPipe BlazeFace short-range detector
- `blaze_face_full_range.tflite` — MediaPipe BlazeFace full-range detector
- `face_landmarker.task` — MediaPipe 478-point face landmark model
- `deploy.prototxt` — OpenCV DNN face detector architecture (fallback)
- `res10_300x300_ssd_iter_140000.caffemodel` — DNN weights (~10 MB, fallback)

### Storage
- Uploaded scans saved to `static/scans/` with annotated versions prefixed `annotated_`
- Video analysis outputs sample annotated frames to `static/scans/{video_name}_frames/`
- SQLite database at `deepfake_history.db`

## Accuracy

Benchmarked on 17 real portraits and 6 AI-generated face images:

| Version | Real Accuracy | AI Accuracy | Overall |
|---------|:------------:|:-----------:|:-------:|
| Original (broken DIMA ensemble) | 29.4% | 50.0% | **34.8%** |
| After fixes (Model 0 only + calibrated fusion) | 64.7% | 83.3% | **69.6%** |
| Fine-tuned v1 (LoRA r=8, 10 epochs, no aug) | 65.0% | 75.2% | **70.7%** |
| **Fine-tuned v2 (LoRA r=16, aug, cosine LR)** | 67.5% | 89.1% | 79.6% |
| **Fine-tuned v3 (+353 FFHQ, aug, cosine LR)** | **89.4%** | **91.1%** | **90.1%** |

## Important Notes

- The model list in `detector.py` currently contains the fine-tuned model: `./deepfake-finetuned/`. The LoRA adapter weights have been merged into the base model so no extra dependencies are needed for loading.
- The per-face `signals` dict now includes: `model`, `dct` (frequency), `boundary`, `noise`, `color`, `disagreement`.
- `detector.py` prints diagnostic messages at module import time (model loading status, version strings).
- The app assumes an internet connection on first run to download MediaPipe models, DNN model files, and Hugging Face weights.

## Fine-Tuning for Better Accuracy

The current model (`./deepfake-finetuned`, LoRA-adapted from king1oo1) achieves **79.6%** on the validation set (80 real + 101 fake images). Data augmentation was the key driver (+8.9% over non-augmented training).

### How it works

**LoRA (Low-Rank Adaptation)** trains small adapter matrices inserted into the model's attention layers — only ~0.1% of parameters. This prevents overfitting with small datasets and runs on a laptop GPU.

### Data requirements

| Set | Real images | Fake/AI images | Total |
|-----|:-----------:|:--------------:|:-----:|
| Minimum viable | 50 | 50 | 100 |
| Recommended | 100+ | 100+ | 200+ |
| Ideal | 500+ | 500+ | 1000+ |

Collect diverse AI images from: ThisPersonDoesNotExist.com, Generated.photos, Stable Diffusion, Midjourney, DALL-E.

### Procedure

1. Organise images into folders:
   ```
   data/
     train/
       real/   (real face photos)
       fake/   (AI-generated faces)
     val/
       real/
       fake/
   ```

2. Run `python finetune.py` — saves model to `./deepfake-finetuned/`

3. In `detector.py`, change MODEL_IDS to use your fine-tuned model:
   ```python
   MODEL_IDS = ["./deepfake-finetuned"]
   ```

### Expected improvement

| Training data | Estimated accuracy |
|:-------------|:------------------:|
| Pre-trained only (original) | ~70% |
| 720 custom images (LoRA, 10 epochs) | **70.7%** |
| + More epochs / data augmentation | ~75-80% |
| + 2000+ diverse custom images | ~85-90% |

## Current Benchmark Results (252-image validation set)

After all upgrades (asymmetric signal fusion + ConvNeXt ensemble):

| Model | Real (151) | Fake (101) | Overall (252) |
|:------|:----------:|:----------:|:-------------:|
| SigLIP2 alone | 90.7% | 79.2% | 86.1% |
| ConvNeXt alone | 80.1% | 83.2% | 81.3% |
| **Ensemble (both)** | **88.1%** | **86.1%** | **87.3%** |
