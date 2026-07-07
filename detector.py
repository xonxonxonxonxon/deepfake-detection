"""
detector.py — Deepfake Detection Pipeline (v3 Accuracy Edition)

Pipeline stages
  1. Face Detection      — MediaPipe BlazeFace (full + short range), DNN fallback
  2. Quality Assessment   — brightness & blur checks
  3. Face Alignment       — MediaPipe 478-pt FaceMesh → affine warp
  4. Style Filter         — SigLIP2 portrait classifier (blocks cartoons)
  5. Ensemble Classifier  — ConvNeXt + SigLIP2, with TTA for borderline cases
  6. Frequency Analysis   — FFT-based rolloff, LF energy, channel coherence
  7. Noise / Color / Boundary checks
  8. Signal Fusion        — model-dominant, conservative physical signals
  9. Video Processing     — frame sampling + IoU tracking + temporal agg.

All tunable constants live in ``config.py`` — edit there, not here.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from config import settings
from database import get_cached_result, set_cached_result

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.info("Loading detector module — v3 accuracy edition (MediaPipe + ensemble + TTA + DCT + boundary + video)")

# ---------------------------------------------------------------------------
# 0.  MediaPipe model file names
# ---------------------------------------------------------------------------
FACE_SHORT  = settings.face_detector_short
FACE_FULL   = settings.face_detector_full
LANDMARKER  = settings.face_landmarker

# ---------------------------------------------------------------------------
# 1.  Download helpers
# ---------------------------------------------------------------------------

def _download(url: str, dst: str) -> None:
    if not os.path.exists(dst):
        logger.info("Downloading %s …", dst)
        urllib.request.urlretrieve(url, dst)


# Always ensure model files are present at import time
_download(settings.face_detector_short_url, FACE_SHORT)
_download(settings.face_detector_full_url, FACE_FULL)
_download(settings.face_landmarker_url, LANDMARKER)

# DNN fallback
_download(settings.dnn_proto_url, settings.dnn_proto)
_download(settings.dnn_model_url, settings.dnn_model)

# ---------------------------------------------------------------------------
# 2.  MediaPipe global instances (lazy-loaded)
# ---------------------------------------------------------------------------
mp_vision = mp.tasks.vision
VisionRunningMode = mp.tasks.vision.RunningMode
BaseOptions = mp.tasks.BaseOptions

_face_detector_full: Any = None
_face_detector_short: Any = None
_face_landmarker: Any = None
_face_dnn: Any = None


def _ensure_mediapipe() -> None:
    global _face_detector_full, _face_detector_short, _face_landmarker
    if _face_detector_full is None:
        _face_detector_full = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=BaseOptions(
                    model_asset_path=FACE_FULL,
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=VisionRunningMode.IMAGE,
                min_detection_confidence=settings.min_detection_confidence,
            )
        )
    if _face_detector_short is None:
        _face_detector_short = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=BaseOptions(
                    model_asset_path=FACE_SHORT,
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=VisionRunningMode.IMAGE,
                min_detection_confidence=settings.min_detection_confidence,
            )
        )
    if _face_landmarker is None:
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=LANDMARKER,
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=VisionRunningMode.IMAGE,
                min_face_detection_confidence=settings.min_detection_confidence,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=5,
            )
        )


def _ensure_dnn() -> None:
    global _face_dnn
    if _face_dnn is None:
        _face_dnn = cv2.dnn.readNetFromCaffe(
            settings.dnn_proto, settings.dnn_model
        )


# ---------------------------------------------------------------------------
# 3.  Face landmark canonical positions
# ---------------------------------------------------------------------------
CANONICAL_LANDMARKS = np.array([
    [58, 90],     # left eye   (landmark 33)
    [166, 90],    # right eye  (landmark 263)
    [112, 130],   # nose tip   (landmark 1)
    [80, 155],    # mouth left (landmark 61)
    [144, 155],   # mouth right(landmark 291)
], dtype=np.float32)

ALIGN_LANDMARK_INDICES = [33, 263, 1, 61, 291]

# ---------------------------------------------------------------------------
# 4.  Ensemble model loading
# ---------------------------------------------------------------------------
processors: List[Any] = []
models: List[Any] = []

for mid in settings.model_ids:
    logger.info("Loading model: %s …", mid)
    try:
        proc = AutoImageProcessor.from_pretrained(mid, use_fast=False)
        mdl = AutoModelForImageClassification.from_pretrained(mid)
        mdl.eval()
        processors.append(proc)
        models.append(mdl)
        logger.info("  [OK] Loaded %s", mid)
    except Exception as exc:
        import traceback
        logger.error("  [ERROR] Failed to load %s", mid)
        traceback.print_exc()
        processors.append(None)
        models.append(None)

# Style model
logger.info("Loading style model: %s …", settings.style_model_id)
try:
    style_processor = AutoImageProcessor.from_pretrained(settings.style_model_id, use_fast=False)
    style_model = AutoModelForImageClassification.from_pretrained(settings.style_model_id)
    style_model.eval()
    logger.info("  [OK] Style model loaded")
except Exception as exc:
    import traceback
    logger.error("  [ERROR] Failed to load style model")
    traceback.print_exc()
    style_processor, style_model = None, None

# ---------------------------------------------------------------------------
# 5.  Image quality assessment
# ---------------------------------------------------------------------------

def _brightness(img_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def _blurriness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_image_quality(img_bgr: np.ndarray) -> List[str]:
    warnings: List[str] = []
    if _brightness(img_bgr) < 60:
        warnings.append("⚠️ Image is very dark — face features may be obscured, lowering detection reliability.")
    if _blurriness(img_bgr) < 80:
        warnings.append("⚠️ Image appears blurry or low-resolution — this can reduce model accuracy.")
    return warnings


# ---------------------------------------------------------------------------
# 6.  Face detection — MediaPipe first, OpenCV DNN fallback
# ---------------------------------------------------------------------------

def _iou(a: Tuple[float, float, float, float],
         b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-Union, (x, y, w, h) format."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    xi1 = max(ax1, bx1)
    yi1 = max(ay1, by1)
    xi2 = min(ax2, bx2)
    yi2 = min(ay2, by2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms(results: List[Tuple], nms_threshold: float = 0.35) -> List[Tuple]:
    """Non-maximum suppression with centre-distance check."""
    if len(results) <= 1:
        return results
    results.sort(key=lambda r: -r[4])
    kept = [results[0]]
    for cand in results[1:]:
        keep = True
        cx1, cy1 = cand[0] + cand[2] // 2, cand[1] + cand[3] // 2
        d1 = math.sqrt(cand[2] ** 2 + cand[3] ** 2)
        for k in kept:
            iou_val = _iou(cand[:4], k[:4])
            cx2, cy2 = k[0] + k[2] // 2, k[1] + k[3] // 2
            cd = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
            d2 = math.sqrt(k[2] ** 2 + k[3] ** 2)
            center_ratio = cd / (0.5 * (d1 + d2))
            if iou_val >= nms_threshold or center_ratio < 0.60:
                keep = False
                break
        if keep:
            kept.append(cand)
    return kept


def _detect_faces_mediapipe(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces via MediaPipe BlazeFace (full-range then short-range)."""
    _ensure_mediapipe()
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = _face_detector_full.detect(mp_img)
    if not result.detections:
        result = _face_detector_short.detect(mp_img)
    if not result.detections:
        return []

    raw: List[Tuple] = []
    img_area = h * w
    for det in result.detections:
        conf = det.categories[0].score
        if conf < settings.min_detection_confidence:
            continue
        bb = det.bounding_box
        x1 = max(0, int(bb.origin_x))
        y1 = max(0, int(bb.origin_y))
        bw = min(int(bb.width), w - x1)
        bh = min(int(bb.height), h - y1)
        if bw <= settings.min_face_size_px or bh <= settings.min_face_size_px:
            continue
        aspect = bw / bh
        if aspect < settings.mediapipe_aspect_min or aspect > settings.mediapipe_aspect_max:
            continue
        if bw * bh < settings.mediapipe_min_area_ratio * img_area:
            continue
        raw.append((x1, y1, bw, bh, float(conf)))

    kept = _nms(raw, nms_threshold=settings.nms_threshold)
    return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in kept]


def _detect_faces_dnn(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Fallback face detector using OpenCV DNN SSD."""
    _ensure_dnn()
    h, w = img_bgr.shape[:2]
    blob_size = 600 if (w > 800 or h > 600) else 300
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img_bgr, (blob_size, blob_size)),
        1.0, (blob_size, blob_size), (104.0, 177.0, 123.0),
    )
    _face_dnn.setInput(blob)
    dets = _face_dnn.forward()
    img_area = h * w
    results: List[Tuple] = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        if conf < settings.min_detection_confidence:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= settings.min_face_size_px or bh <= settings.min_face_size_px:
            continue
        aspect = bw / bh
        if aspect < settings.dnn_aspect_min or aspect > settings.dnn_aspect_max:
            continue
        if bw * bh < settings.dnn_min_area_ratio * img_area:
            continue
        results.append((x1, y1, bw, bh, float(conf)))
    kept = _nms(results, nms_threshold=settings.nms_threshold)
    return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in kept]


def detect_faces(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces — MediaPipe preferred, OpenCV DNN fallback."""
    faces = _detect_faces_mediapipe(img_bgr)
    if not faces:
        faces = _detect_faces_dnn(img_bgr)
    return faces


# ---------------------------------------------------------------------------
# 7.  Face alignment
# ---------------------------------------------------------------------------

def _detect_landmarks(img_bgr: np.ndarray, face_box: Tuple[int, int, int, int]):
    """Detect 478 landmarks for a single face crop via MediaPipe."""
    _ensure_mediapipe()
    x, y, w, h = face_box
    margin = settings.alignment_margin
    ih, iw = img_bgr.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(iw, x + w + mx)
    y2 = min(ih, y + h + my)
    crop = img_bgr[y1:y2, x1:x2]

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _face_landmarker.detect(mp_img)
    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]
    crop_h, crop_w = crop.shape[:2]
    points: List[Tuple[int, int]] = []
    for idx in ALIGN_LANDMARK_INDICES:
        if idx < len(landmarks):
            lx = int(landmarks[idx].x * crop_w) + x1
            ly = int(landmarks[idx].y * crop_h) + y1
            points.append((lx, ly))
        else:
            return None
    return np.array(points, dtype=np.float32)


def _align_face(img_bgr: np.ndarray, landmarks, output_size: int = 224):
    """Affine-warp the face so eyes / nose / mouth map to canonical positions."""
    if landmarks is None or len(landmarks) < 3:
        return None
    src = landmarks[:3]
    dst = CANONICAL_LANDMARKS[:3]
    transform = cv2.getAffineTransform(src, dst)
    aligned = cv2.warpAffine(img_bgr, transform, (output_size, output_size),
                             flags=cv2.INTER_CUBIC)
    return aligned


# ---------------------------------------------------------------------------
# 8.  Image helpers
# ---------------------------------------------------------------------------

def _padded_crop(img_bgr: np.ndarray, x: int, y: int, w: int, h: int, pad: float = 0.20):
    px, py = int(w * pad), int(h * pad)
    ih, iw = img_bgr.shape[:2]
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(iw, x + w + px)
    y2 = min(ih, y + h + py)
    return img_bgr[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# 9.  Style filter (cartoon / anime / sketch rejection)
# ---------------------------------------------------------------------------

def is_non_biometric_face(pil_img: Image.Image) -> bool:
    if style_model is None or style_processor is None:
        return False
    try:
        inputs = style_processor(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = style_model(**inputs).logits
        probs = torch.sigmoid(logits)[0]
        anime_prob = probs[0].item()
        cartoon_prob = probs[1].item()
        sketch_prob = probs[3].item()
        real_prob = probs[2].item()
        non_real_max = max(anime_prob, cartoon_prob, sketch_prob)
        if non_real_max > settings.style_threshold and non_real_max > real_prob * settings.style_ratio:
            return True
        return False
    except Exception as e:
        logger.error("Style model inference error: %s", e)
        return False


# ---------------------------------------------------------------------------
# 10.  Ensemble classification with TTA
# ---------------------------------------------------------------------------

def _fake_prob_single(proc, mdl, pil_img: Image.Image) -> Optional[float]:
    if proc is None or mdl is None:
        return None
    try:
        inputs = proc(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = mdl(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)[0]
        label_map = mdl.config.id2label
        fake_idx = next((k for k, v in label_map.items() if "fake" in v.lower()), 1)
        return float(probs[fake_idx].item())
    except Exception as exc:
        logger.warning("Single model inference error: %s", exc)
        return None


def _tta_augment(pil_img: Image.Image):
    """Yield (augmented_image, name) for TTA variants."""
    yield pil_img, "original"
    yield pil_img.transpose(Image.FLIP_LEFT_RIGHT), "flip"
    yield pil_img.rotate(3, expand=False, fillcolor=(128, 128, 128)), "rot+3"
    yield pil_img.rotate(-3, expand=False, fillcolor=(128, 128, 128)), "rot-3"


def _ensemble_classify_tta(pil_img: Image.Image):
    """
    Ensemble classification with test-time augmentation.

    Returns (label, display_conf_pct, tier, model_fake_prob, tta_enabled,
             per_model_scores, disagreement).
    """
    if is_non_biometric_face(pil_img):
        return ("Inconclusive (Non-Biometric)", 0.0, "Unsuitable",
                0.0, False, [], 0.0)

    base_fake_probs: List[float] = []
    for proc, mdl in zip(processors, models):
        p = _fake_prob_single(proc, mdl, pil_img)
        if p is not None:
            base_fake_probs.append(p)
    if not base_fake_probs:
        return "Error", 0.0, "unavailable", 0.0, False, [], 0.0

    base_avg = sum(base_fake_probs) / len(base_fake_probs)

    tta_used = False
    if settings.tta_lower <= base_avg <= settings.tta_upper:
        tta_used = True
        all_probs = list(base_fake_probs)
        for aug_img, aug_name in _tta_augment(pil_img):
            if aug_name == "original":
                continue
            for proc, mdl in zip(processors, models):
                p = _fake_prob_single(proc, mdl, aug_img)
                if p is not None:
                    all_probs.append(p)
        avg_fake = sum(all_probs) / len(all_probs)
    else:
        avg_fake = base_avg

    model_fake_prob = avg_fake * 100
    per_model_scores = [p * 100 for p in base_fake_probs]

    disagreement = float(np.std(per_model_scores)) if len(per_model_scores) >= 2 else 0.0

    is_fake = avg_fake >= 0.5
    label = "Fake" if is_fake else "Real"
    display_conf = avg_fake * 100 if is_fake else (1 - avg_fake) * 100

    if model_fake_prob >= settings.confident_threshold or (100 - model_fake_prob) >= settings.confident_threshold:
        tier = "Confident"
    elif model_fake_prob >= settings.likely_threshold or (100 - model_fake_prob) >= settings.likely_threshold:
        tier = "Likely"
    else:
        tier = "Uncertain"

    return (label, display_conf, tier, model_fake_prob, tta_used,
            per_model_scores, disagreement)


# ---------------------------------------------------------------------------
# 11.  Multi-method frequency, noise & color analysis
# ---------------------------------------------------------------------------

def _frequency_spectral_analysis(pil_img: Image.Image) -> float:
    """
    Frequency-domain analysis for GAN fingerprint detection.

    Three measures: spectral rolloff, LF energy concentration, and
    channel-correlation in HF residuals.
    Returns 0.0 (natural) to 1.0 (suspicious).
    """
    try:
        img_uint8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if h < 32 or w < 32:
            return 0.0

        gray = cv2.resize(gray, (256, 256))
        h256, w256 = 256, 256

        fft = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(fft)
        mag = np.abs(fshift) + 1e-10
        total = float(mag.sum())

        cy, cx = h256 // 2, w256 // 2
        Y, X = np.ogrid[:h256, :w256]
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        r_max = min(cx, cy)

        bands = {
            "dc": r < 0.03 * r_max,
            "low": (r >= 0.03 * r_max) & (r < 0.10 * r_max),
            "mid": (r >= 0.10 * r_max) & (r < 0.30 * r_max),
            "high": (r >= 0.30 * r_max) & (r < 0.55 * r_max),
            "vhigh": r >= 0.55 * r_max,
        }
        energies = {k: float(mag[bands[k]].sum()) / total for k in bands}

        # ---- Score 1: Abnormal spectral rolloff ----
        if energies["vhigh"] > 1e-6:
            rolloff = energies["mid"] / (energies["high"] + energies["vhigh"])
            if rolloff < 0.50:
                rolloff_score = min(1.0, (0.50 - rolloff) / 0.30)
            elif rolloff > 3.5:
                rolloff_score = min(1.0, (rolloff - 3.5) / 2.0)
            else:
                rolloff_score = 0.0
        else:
            rolloff_score = 0.0

        # ---- Score 2: LF energy ----
        lf_energy = energies["dc"] + energies["low"]
        if lf_energy > 0.35:
            lf_score = min(1.0, (lf_energy - 0.35) / 0.15)
        elif lf_energy < 0.08:
            lf_score = min(1.0, (0.08 - lf_energy) / 0.05)
        else:
            lf_score = 0.0

        # ---- Score 3: Channel correlation in HF residual ----
        r_ch = cv2.resize(img_uint8[:, :, 0].astype(np.float64), (64, 64))
        g_ch = cv2.resize(img_uint8[:, :, 1].astype(np.float64), (64, 64))
        b_ch = cv2.resize(img_uint8[:, :, 2].astype(np.float64), (64, 64))

        kernel = np.ones((5, 5), dtype=np.float64) / 25.0
        blurred_r = cv2.filter2D(r_ch, -1, kernel)
        blurred_g = cv2.filter2D(g_ch, -1, kernel)
        blurred_b = cv2.filter2D(b_ch, -1, kernel)

        res_r = (r_ch - blurred_r).flatten()
        res_g = (g_ch - blurred_g).flatten()
        res_b = (b_ch - blurred_b).flatten()

        rg = abs(np.corrcoef(res_r, res_g)[0, 1])
        rb = abs(np.corrcoef(res_r, res_b)[0, 1])
        gb = abs(np.corrcoef(res_g, res_b)[0, 1])
        mean_ch_corr = (rg + rb + gb) / 3.0

        ch_score = 0.0
        if mean_ch_corr < 0.12:
            ch_score = min(1.0, (0.12 - mean_ch_corr) / 0.08)

        return float(min(1.0, rolloff_score * 0.40 + lf_score * 0.35 + ch_score * 0.25))

    except Exception as e:
        logger.error("[freq_analysis] Error: %s", e)
        return 0.0


def _noise_inconsistency_score(pil_img: Image.Image) -> float:
    """Analyze noise patterns for GAN fingerprints.  Conservative."""
    try:
        gray_uint8 = cv2.cvtColor(
            np.array(pil_img.convert("RGB"), dtype=np.uint8),
            cv2.COLOR_RGB2GRAY,
        )
        gray_uint8 = cv2.resize(gray_uint8, (128, 128))

        kernel = np.ones((5, 5), dtype=np.float64) / 25.0
        blurred = cv2.filter2D(gray_uint8.astype(np.float64), -1, kernel)
        noise_residual = gray_uint8.astype(np.float64) - blurred
        noise_std = float(noise_residual.std())

        if noise_std < 1.2:
            return min(1.0, (1.2 - noise_std) / 0.8 + 0.3)
        elif noise_std > 14.0:
            return min(1.0, (noise_std - 14.0) / 6.0)
        return 0.0

    except Exception as e:
        logger.error("[noise_analysis] Error: %s", e)
        return 0.0


def _color_artifact_score(pil_img: Image.Image) -> float:
    """Conservative colour-artifact detector for AI-generated images."""
    try:
        img_uint8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
        h, w = img_uint8.shape[:2]
        if h * w < 1000:
            return 0.0

        s = hsv[:, :, 1].astype(np.float64)
        s_mean = float(s.mean())
        s_std = float(s.std())
        s_cv = s_std / (s_mean + 1e-10)

        sat_score = 0.0
        if s_mean > 50 and s_cv < 0.35:
            sat_score = min(1.0, (0.35 - s_cv) / 0.15)

        h_ch = hsv[:, :, 0].astype(np.float64).flatten()
        skin_mask = (h_ch >= 0) & (h_ch <= 30)
        skin_ratio = skin_mask.sum() / max(len(h_ch), 1)
        hue_score = 0.0
        if skin_ratio > 0.85:
            hue_score = min(1.0, (skin_ratio - 0.85) / 0.10)

        return float(max(sat_score, hue_score))

    except Exception as e:
        logger.error("[color_analysis] Error: %s", e)
        return 0.0


# ---------------------------------------------------------------------------
# 12.  Boundary artifact detection
# ---------------------------------------------------------------------------

def _boundary_artifact_score(img_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    """
    Check for blending artifacts at the face boundary by comparing
    Laplacian variance at edge vs. centre.
    """
    x, y, w, h = box
    ih, iw = img_bgr.shape[:2]
    if w < 30 or h < 30:
        return 0.0

    # Centre region (inner 50 %)
    cx1 = max(0, x + w // 4)
    cy1 = max(0, y + h // 4)
    cx2 = min(iw, x + 3 * w // 4)
    cy2 = min(ih, y + 3 * h // 4)
    center = img_bgr[cy1:cy2, cx1:cx2]
    if center.size == 0:
        return 0.0
    center_blur = cv2.Laplacian(
        cv2.cvtColor(center, cv2.COLOR_BGR2GRAY), cv2.CV_64F
    ).var()

    # Edge strip (5 px)
    strips: List[np.ndarray] = []
    if y > 0:
        strips.append(img_bgr[max(0, y - 5):y, x:min(iw, x + w)])
    if y + h < ih:
        strips.append(img_bgr[y + h:min(ih, y + h + 5), x:min(iw, x + w)])
    if x > 0:
        strips.append(img_bgr[y:min(ih, y + h), max(0, x - 5):x])
    if x + w < iw:
        strips.append(img_bgr[y:min(ih, y + h), x + w:min(iw, x + w + 5)])

    strips = [s for s in strips if s.size > 0]
    if not strips:
        return 0.0
    edge_img = np.vstack([s.reshape(-1, 3) for s in strips if s.ndim == 3]).reshape(-1, 1, 3)
    if edge_img.size < 100:
        return 0.0
    edge_blur = cv2.Laplacian(
        cv2.cvtColor(edge_img, cv2.COLOR_BGR2GRAY), cv2.CV_64F
    ).var()

    if center_blur < 1.0:
        return 0.0

    ratio = edge_blur / center_blur
    if ratio > 2.5:
        return min(1.0, (ratio - 2.5) / 3.0)
    elif ratio < 0.35:
        return min(1.0, (0.35 - ratio) / 0.35)
    return 0.0


# ---------------------------------------------------------------------------
# 13.  Signal fusion
# ---------------------------------------------------------------------------

def _fuse_signals(model_score: float,
                   dct_score: float,
                   boundary_score: float,
                   noise_score: float = 0.0,
                   color_score: float = 0.0,
                   disagreement: float = 0.0):
    """
    Asymmetric signal fusion: model-dominant with anomaly reinforcement.

    Phase 1 — Contradiction guard:  DCT vs model disagreement pulls toward 50%.
    Phase 2 — Anomaly reinforcement: physical signals only contribute when
              they find anomalies (> 0.5).  Neutral signals are ignored.
    """
    base = model_score / 100.0
    model_says_fake = base >= 0.5
    dct_says_fake = dct_score >= 0.5

    # ── Phase 1: Contradiction guard ─────────────────────────────────
    if dct_says_fake != model_says_fake:
        dct_strength = abs(dct_score - 0.5) * 2
        correction = 0.25 * dct_strength
        base = base * (1.0 - correction) + 0.50 * correction

    # ── Phase 2: Anomaly reinforcement ───────────────────────────────
    weighted_anomaly = 0.0
    total_anomaly_weight = 0.0

    sig_configs: List[Tuple[float, float]] = [
        (dct_score, settings.w_dct),
        (boundary_score, settings.w_boundary),
    ]
    if noise_score > 0.5:
        sig_configs.append((noise_score, settings.w_dct * 0.5))
    if color_score > 0.5:
        sig_configs.append((color_score, settings.w_dct * 0.5))

    for sig, weight in sig_configs:
        if sig > 0.5:
            strength = (sig - 0.5) * 2.0
            weighted_anomaly += strength * weight
            total_anomaly_weight += weight

    if total_anomaly_weight > 0:
        anomaly_strength = weighted_anomaly / total_anomaly_weight
        if model_says_fake:
            base = base + anomaly_strength * 0.12
        else:
            base = 0.50 + (base - 0.50) * (1.0 - anomaly_strength * 0.35)

    # ── FP guard ─────────────────────────────────────────────────────
    if base > 0.55 and dct_score < 0.20:
        base = 0.50 + (base - 0.50) * 0.45

    # ── FN guard ─────────────────────────────────────────────────────
    if model_score / 100.0 < 0.40 and dct_score > 0.45:
        base = 0.50 - (0.50 - base) * 0.45

    base = float(np.clip(base, 0.0, 1.0))

    is_fake = base >= 0.5
    label = "Fake" if is_fake else "Real"
    display_conf = base * 100 if is_fake else (1.0 - base) * 100

    raw_conf = max(base, 1.0 - base) * 100
    if raw_conf >= settings.confident_threshold:
        tier = "Confident"
    elif raw_conf >= settings.likely_threshold:
        tier = "Likely"
    else:
        tier = "Uncertain"

    return label, display_conf, tier


# ---------------------------------------------------------------------------
# 14.  Main per-face analysis
# ---------------------------------------------------------------------------

def _analyze_face(img_bgr: np.ndarray, face_box: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """Run all analyses on one face and return results dict."""
    x, y, w, h = face_box

    crop_bgr = _padded_crop(img_bgr, x, y, w, h, pad=settings.crop_pad)

    aligned_bgr = None
    aligned_flag = False
    if w >= settings.alignment_min_face_px and h >= settings.alignment_min_face_px:
        try:
            landmarks = _detect_landmarks(img_bgr, face_box)
            if landmarks is not None:
                px = int(w * settings.crop_pad)
                py = int(h * settings.crop_pad)
                crop_x = max(0, x - px)
                crop_y = max(0, y - py)
                local_lm = landmarks - np.array([crop_x, crop_y], dtype=np.float32)
                aligned_bgr = _align_face(crop_bgr, local_lm, settings.output_size)
                if aligned_bgr is not None and aligned_bgr.size > 0:
                    aligned_flag = True
        except Exception:
            pass

    if not aligned_flag:
        aligned_bgr = crop_bgr

    face_for_model = aligned_bgr if aligned_flag else crop_bgr
    face_rgb = cv2.cvtColor(face_for_model, cv2.COLOR_BGR2RGB)
    pil_face = Image.fromarray(face_rgb)

    result = _ensemble_classify_tta(pil_face)
    label, conf, tier, model_fake_prob, tta_used = result[:5]
    per_model_scores = result[5] if len(result) > 5 else []
    disagreement = result[6] if len(result) > 6 else 0.0

    if label == "Inconclusive (Non-Biometric)":
        return {
            "box": (x, y, w, h),
            "label": label,
            "confidence": 0.0,
            "tier": "Unsuitable",
            "signals": {"model": 0.0, "dct": 0.0, "boundary": 0.0,
                        "noise": 0.0, "color": 0.0, "disagreement": 0.0},
            "tta_used": False,
            "aligned": False,
        }

    freq_score = _frequency_spectral_analysis(pil_face)
    noise_score = _noise_inconsistency_score(pil_face)
    color_score = _color_artifact_score(pil_face)
    boundary_score = _boundary_artifact_score(img_bgr, (x, y, w, h))

    final_label, final_conf, final_tier = _fuse_signals(
        model_score=model_fake_prob,
        dct_score=freq_score,
        boundary_score=boundary_score,
        noise_score=noise_score,
        color_score=color_score,
        disagreement=disagreement,
    )

    return {
        "box": (x, y, w, h),
        "label": final_label,
        "confidence": final_conf,
        "tier": final_tier,
        "signals": {
            "model": round(model_fake_prob, 1),
            "dct": round(freq_score * 100, 1),
            "boundary": round(boundary_score * 100, 1),
            "noise": round(noise_score * 100, 1),
            "color": round(color_score * 100, 1),
            "disagreement": round(disagreement, 1),
        },
        "per_model_scores": [round(s, 1) for s in per_model_scores],
        "tta_used": tta_used,
        "aligned": aligned_flag,
    }


# ---------------------------------------------------------------------------
# 15.  Image annotation
# ---------------------------------------------------------------------------

def _annotate_face(annotated_img: np.ndarray, res: Dict[str, Any]) -> None:
    """Draw a single face's annotation on the image."""
    x, y, w, h = res["box"]
    label = res["label"]
    conf = res["confidence"]
    tier = res["tier"]

    if label == "Inconclusive (Non-Biometric)":
        box_color = (128, 128, 128)
        display = "Unsuitable: Non-Biometric"
    else:
        box_color = (0, 0, 255) if label == "Fake" else (0, 200, 0)
        display = f"{tier}: {label}  {conf:.1f}%"

    cv2.rectangle(annotated_img, (x, y), (x + w, y + h), box_color, 3)
    (tw, th), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(annotated_img, (x, y - th - 14), (x + tw + 6, y), box_color, -1)
    cv2.putText(annotated_img, display, (x + 3, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


# ---------------------------------------------------------------------------
# 16.  Public API — image
# ---------------------------------------------------------------------------

def _compute_image_hash(image_bytes: bytes) -> str:
    """SHA-256 of raw image bytes → hex string."""
    return hashlib.sha256(image_bytes).hexdigest()


def detect_faces_and_analyze(image_path_or_bytes):
    """
    Full detection pipeline for a single image.

    Returns
    -------
    annotated_img    : np.ndarray (BGR)
    faces_count      : int
    results          : list of per-face dicts
    quality_warnings : list[str]
    metadata         : dict — processing_time_ms, image_hash, model_version
    """
    t_start = time.perf_counter()

    # ── Decode ──────────────────────────────────────────────────────────
    image_hash: Optional[str] = None
    file_bytes: Optional[bytes] = None

    if isinstance(image_path_or_bytes, str):
        with open(image_path_or_bytes, "rb") as f:
            file_bytes = f.read()
        image_hash = _compute_image_hash(file_bytes)
        img = cv2.imread(image_path_or_bytes)
        if img is None:
            try:
                pil_img = Image.open(image_path_or_bytes)
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception:
                raise ValueError("Could not decode image (tried OpenCV + PIL).")
    else:
        file_bytes = bytes(image_path_or_bytes)
        image_hash = _compute_image_hash(file_bytes)
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            try:
                pil_img = Image.open(io.BytesIO(file_bytes))
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception:
                raise ValueError("Could not decode image (tried OpenCV + PIL).")

    # ── Cache check ────────────────────────────────────────────────────
    cached = get_cached_result(image_hash)
    if cached is not None:
        elapsed = (time.perf_counter() - t_start) * 1000
        logger.info("Cache HIT for %s (%.0f ms)", image_hash[:12], elapsed)
        # Reconstruct annotated image from cached boxes
        annotated_img = img.copy()
        for res in cached["results"]:
            _annotate_face(annotated_img, res)
        return (
            annotated_img,
            cached["face_count"],
            cached["results"],
            cached["quality_warnings"],
            {
                "processing_time_ms": round(elapsed, 1),
                "image_hash": image_hash,
                "model_version": settings.model_version,
                "cached": True,
            },
        )

    # ── Actual analysis ────────────────────────────────────────────────
    quality_warnings = assess_image_quality(img)
    faces = detect_faces(img)
    results: List[Dict[str, Any]] = []
    annotated_img = img.copy()

    for face_box in faces:
        res = _analyze_face(img, face_box)
        results.append(res)
        _annotate_face(annotated_img, res)

    elapsed = (time.perf_counter() - t_start) * 1000

    # ── Cache the result ───────────────────────────────────────────────
    try:
        set_cached_result(image_hash, {
            "results": results,
            "face_count": len(faces),
            "quality_warnings": quality_warnings,
        })
    except Exception as exc:
        logger.warning("Failed to cache result: %s", exc)

    return (
        annotated_img,
        len(faces),
        results,
        quality_warnings,
        {
            "processing_time_ms": round(elapsed, 1),
            "image_hash": image_hash,
            "model_version": settings.model_version,
            "cached": False,
        },
    )


# ---------------------------------------------------------------------------
# 17.  Video processing
# ---------------------------------------------------------------------------

def _iou_boxes(a: Tuple, b: Tuple) -> float:
    return _iou(a, b)


def process_video(video_path: str, sample_rate: int = 30, max_frames: int = 300):
    """
    Process a video file by sampling frames.

    Returns dict with keys: video_info, face_tracks, summary,
    annotated_frame_paths.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps if fps > 0 else 0

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = f"static/scans/{video_name}_frames"
    os.makedirs(out_dir, exist_ok=True)

    tracks: List[Dict] = []
    frame_idx = 0
    saved_frame_count = 0
    annotated_frame_paths: List[str] = []

    while saved_frame_count < max(1, max_frames // sample_rate):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_rate != 0:
            frame_idx += 1
            continue

        faces = detect_faces(frame)
        if not faces:
            frame_idx += 1
            continue

        frame_results = []
        for face_box in faces:
            res = _analyze_face(frame, face_box)
            frame_results.append(res)

        # Track matching
        iou_threshold = settings.video_iou_threshold
        for res in frame_results:
            bx, by, bw, bh = res["box"]
            best_track = None
            best_iou = iou_threshold
            for track in tracks:
                last_box = track["last_box"]
                iou_val = _iou_boxes((bx, by, bw, bh), last_box)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_track = track
            if best_track is not None:
                best_track["boxes"].append((bx, by, bw, bh))
                best_track["model_scores"].append(res["signals"]["model"])
                best_track["labels"].append(res["label"])
                best_track["last_frame"] = frame_idx
                best_track["last_box"] = (bx, by, bw, bh)
            else:
                tracks.append({
                    "id": len(tracks),
                    "boxes": [(bx, by, bw, bh)],
                    "model_scores": [res["signals"]["model"]],
                    "labels": [res["label"]],
                    "first_frame": frame_idx,
                    "last_frame": frame_idx,
                    "last_box": (bx, by, bw, bh),
                })

        # Save annotated frames
        if saved_frame_count < settings.video_max_annotated_frames:
            ann_frame = frame.copy()
            for res in frame_results:
                _annotate_face(ann_frame, res)
            out_path = os.path.join(out_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(out_path, ann_frame)
            annotated_frame_paths.append(out_path)
            saved_frame_count += 1

        frame_idx += 1

    cap.release()

    if not tracks:
        return {
            "video_info": {"fps": fps, "total_frames": total_frames, "duration_s": duration_s},
            "face_tracks": [],
            "summary": {
                "verdict": "No Face Detected", "confidence": 0.0,
                "tier": "N/A", "total_tracked_faces": 0,
            },
            "annotated_frame_paths": [],
        }

    for track in tracks:
        scores = track["model_scores"]
        labels = track["labels"]
        avg_score = sum(scores) / len(scores)
        fake_votes = sum(1 for l in labels if l == "Fake")
        real_votes = sum(1 for l in labels if l == "Real")
        track["avg_model_score"] = avg_score
        track["majority_label"] = "Fake" if fake_votes >= real_votes else "Real"
        track["frame_count"] = len(labels)

    total_frames_all = sum(t["frame_count"] for t in tracks)
    weighted_score = (
        sum(t["avg_model_score"] * t["frame_count"] for t in tracks) / total_frames_all
        if total_frames_all > 0 else 0.0
    )

    video_verdict = "Fake" if weighted_score > 50 else "Real"
    video_conf = weighted_score if video_verdict == "Fake" else 100 - weighted_score
    video_tier = (
        "Confident" if video_conf >= settings.confident_threshold else
        "Likely" if video_conf >= settings.likely_threshold else
        "Uncertain"
    )

    return {
        "video_info": {"fps": fps, "total_frames": total_frames, "duration_s": duration_s},
        "face_tracks": tracks,
        "summary": {
            "verdict": video_verdict,
            "confidence": round(video_conf, 1),
            "tier": video_tier,
            "total_tracked_faces": len(tracks),
            "total_frames_analyzed": saved_frame_count * (frame_idx // max(1, sample_rate)),
        },
        "annotated_frame_paths": annotated_frame_paths,
    }
