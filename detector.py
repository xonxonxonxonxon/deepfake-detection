"""
detector.py
===========
Deepfake Detection Pipeline — Upgraded Accuracy Edition v3

Improvements over v2:
  1. MediaPipe BlazeFace face detection (full-range + short-range) replaces
     OpenCV DNN — better recall on small/distant faces.
  2. Face alignment via 478 MediaPipe landmarks — affine warp to canonical
     position removes pose variance so the classifier focuses on authenticity.
  3. Ensemble of TWO diverse Hugging Face models:
       - king1oo1/deepfake-model           (SigLIP2 — CLIP-style)
       - dima806/deepfake_vs_real_image_detection  (ViT — pure transformer)
     Their softmax fake-probabilities are averaged for consensus.
  4. Test-time augmentation (TTA):
       - Original, horizontal flip, ±3° rotation, brightness tweak
       - Softmax probabilities averaged across 4 variants
       - Only activated when base confidence is borderline (15–85 %)
  5. DCT frequency-domain analysis — detects abnormal high-frequency
     distributions characteristic of GAN-generated images.
  6. Boundary artifact detection — measures Laplacian variance mismatch
     at the face/blend boundary, flagging composite edges.
  7. Multi-signal fusion — model ensemble (60 %) + DCT (20 %) +
     boundary (20 %) combined into a single robust verdict.
  8. Video processing pipeline — frame sampling + face tracking across
     frames + temporal aggregation.
"""

import io
import cv2
import math
import numpy as np
import torch
import urllib.request
import os
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

import mediapipe as mp

print("[detector.py] Loaded — v3 accuracy edition (MediaPipe + ensemble + TTA + DCT + boundary + video)")

# ---------------------------------------------------------------------------
# 0.  Constants
# ---------------------------------------------------------------------------

# MediaPipe model paths (downloaded on first run if missing)
FACE_DETECTOR_MODEL_SHORT = "blaze_face_short_range.tflite"
FACE_DETECTOR_MODEL_FULL  = "blaze_face_full_range.tflite"
FACE_LANDMARKER_MODEL     = "face_landmarker.task"

FACE_DETECTOR_SHORT_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_DETECTOR_FULL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/1/blaze_face_full_range.tflite"
)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Deepfake model IDs — two-model ensemble for complementary strengths.
# ConvNeXt (CNN) and SigLIP2 (ViT) have different inductive biases:
# they misclassify different images, so averaging improves robustness.
MODEL_IDS = [
    "KLGrimmReaper/deepfake-convnext",                             # Fine-tuned ConvNeXt-tiny (CNN)
    "KLGrimmReaper/deepfake-finetuned",                            # Fine-tuned SigLIP2 (ViT)
]

# Style / portrait classifier — filters cartoons, anime, sketches
STYLE_MODEL_ID = "prithivMLmods/Multilabel-Portrait-SigLIP2"

# Canonical face landmarks for alignment (output 224×224)
# These define where the left-eye, right-eye, nose, and mouth landmarks
# should map to after the affine warp.
CANONICAL_LANDMARKS = np.array([
    [58,  90],    # left eye    (landmark 33)
    [166, 90],    # right eye   (landmark 263)
    [112, 130],   # nose tip    (landmark 1)
    [80,  155],   # mouth left  (landmark 61)
    [144, 155],   # mouth right (landmark 291)
], dtype=np.float32)

# Landmark indices used for alignment (478-landmark model)
# Key: (left_eye, right_eye, nose, mouth_left, mouth_right)
ALIGN_LANDMARK_INDICES = [33, 263, 1, 61, 291]

# Signal fusion weights
W_MODEL    = 0.60   # ensemble model weight
W_DCT      = 0.20   # DCT frequency analysis weight
W_BOUNDARY = 0.20   # boundary artifact weight

# ---------------------------------------------------------------------------
# 1.  Download helpers
# ---------------------------------------------------------------------------

def _ensure_models():
    """Download all model files (MediaPipe + OpenCV DNN) if missing."""
    downloads = [
        (FACE_DETECTOR_MODEL_SHORT, FACE_DETECTOR_SHORT_URL),
        (FACE_DETECTOR_MODEL_FULL,  FACE_DETECTOR_FULL_URL),
        (FACE_LANDMARKER_MODEL,     FACE_LANDMARKER_URL),
    ]
    for local, url in downloads:
        if not os.path.exists(local):
            print(f"Downloading {local} …")
            urllib.request.urlretrieve(url, local)

_ensure_models()

# DNN face detector kept as fallback
DNN_PROTO = "deploy.prototxt"
DNN_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"
DNN_PROTO_URL = ("https://raw.githubusercontent.com/opencv/opencv/master/"
                 "samples/dnn/face_detector/deploy.prototxt")
DNN_MODEL_URL = ("https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_"
                 "face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel")

if not os.path.exists(DNN_PROTO):
    print("Downloading DNN face-detector prototxt …")
    urllib.request.urlretrieve(DNN_PROTO_URL, DNN_PROTO)
if not os.path.exists(DNN_MODEL):
    print("Downloading DNN face-detector caffemodel …")
    urllib.request.urlretrieve(DNN_MODEL_URL, DNN_MODEL)

# ---------------------------------------------------------------------------
# 2.  MediaPipe global instances (lazy-loaded)
# ---------------------------------------------------------------------------

mp_vision      = mp.tasks.vision
VisionRunningMode = mp.tasks.vision.RunningMode
BaseOptions    = mp.tasks.BaseOptions

_face_detector_full  = None
_face_detector_short = None
_face_landmarker     = None
_face_dnn            = None  # OpenCV fallback

def _ensure_mediapipe():
    global _face_detector_full, _face_detector_short, _face_landmarker
    if _face_detector_full is None:
        _face_detector_full = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=FACE_DETECTOR_MODEL_FULL, delegate=BaseOptions.Delegate.CPU),
                running_mode=VisionRunningMode.IMAGE,
                min_detection_confidence=0.50,
            )
        )
    if _face_detector_short is None:
        _face_detector_short = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=FACE_DETECTOR_MODEL_SHORT, delegate=BaseOptions.Delegate.CPU),
                running_mode=VisionRunningMode.IMAGE,
                min_detection_confidence=0.50,
            )
        )
    if _face_landmarker is None:
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL, delegate=BaseOptions.Delegate.CPU),
                running_mode=VisionRunningMode.IMAGE,
                min_face_detection_confidence=0.50,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=5,
            )
        )

def _ensure_dnn():
    global _face_dnn
    if _face_dnn is None:
        _face_dnn = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)

# ---------------------------------------------------------------------------
# 3.  Ensemble model loading
# ---------------------------------------------------------------------------

processors, models = [], []
for mid in MODEL_IDS:
    print(f"Loading model: {mid} …", flush=True)
    try:
        proc = AutoImageProcessor.from_pretrained(mid, use_fast=False)
        mdl  = AutoModelForImageClassification.from_pretrained(mid)
        mdl.eval()
        processors.append(proc)
        models.append(mdl)
        print(f"  [OK] Loaded successfully.", flush=True)
    except Exception as exc:
        import traceback
        print(f"  [ERROR] Failed to load {mid}:", flush=True)
        traceback.print_exc()
        processors.append(None)
        models.append(None)

# Style model
print(f"Loading style model: {STYLE_MODEL_ID} …", flush=True)
try:
    style_processor = AutoImageProcessor.from_pretrained(STYLE_MODEL_ID, use_fast=False)
    style_model     = AutoModelForImageClassification.from_pretrained(STYLE_MODEL_ID)
    style_model.eval()
    print("  [OK] Style model loaded successfully.", flush=True)
except Exception as e:
    import traceback
    print(f"  [ERROR] Failed to load style model:", flush=True)
    traceback.print_exc()
    style_processor, style_model = None, None

# ---------------------------------------------------------------------------
# 4.  Image quality assessment
# ---------------------------------------------------------------------------

def _brightness(img_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())

def _blurriness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def assess_image_quality(img_bgr: np.ndarray) -> list[str]:
    warnings = []
    if _brightness(img_bgr) < 60:
        warnings.append("⚠️ Image is very dark — face features may be obscured, lowering detection reliability.")
    if _blurriness(img_bgr) < 80:
        warnings.append("⚠️ Image appears blurry or low-resolution — this can reduce model accuracy.")
    return warnings

# ---------------------------------------------------------------------------
# 5.  Face detection — MediaPipe first, OpenCV DNN fallback
# ---------------------------------------------------------------------------

def _iou(a, b):
    """Intersection-over-Union, (x, y, w, h) format."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    xi1 = max(ax1, bx1); yi1 = max(ay1, by1)
    xi2 = min(ax2, bx2); yi2 = min(ay2, by2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0

def _nms(results, nms_threshold=0.35):
    """Non-maximum suppression with center-distance check."""
    if len(results) <= 1:
        return results
    results.sort(key=lambda r: -r[4])
    kept = [results[0]]
    for cand in results[1:]:
        keep = True
        cx1, cy1 = cand[0] + cand[2] // 2, cand[1] + cand[3] // 2
        d1 = math.sqrt(cand[2]**2 + cand[3]**2)
        for k in kept:
            iou_val = _iou(cand[:4], k[:4])
            cx2, cy2 = k[0] + k[2] // 2, k[1] + k[3] // 2
            cd = math.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
            d2 = math.sqrt(k[2]**2 + k[3]**2)
            center_ratio = cd / (0.5 * (d1 + d2))
            if iou_val >= nms_threshold or center_ratio < 0.60:
                keep = False
                break
        if keep:
            kept.append(cand)
    return kept

def _detect_faces_mediapipe(img_bgr: np.ndarray):
    """Detect faces using MediaPipe BlazeFace (full-range then short-range)."""
    _ensure_mediapipe()
    h, w = img_bgr.shape[:2]
    rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = _face_detector_full.detect(mp_img)
    if not result.detections:
        result = _face_detector_short.detect(mp_img)
    if not result.detections:
        return []

    raw = []
    img_area = h * w
    for det in result.detections:
        conf = det.categories[0].score
        if conf < 0.50:
            continue
        bb = det.bounding_box
        x1 = max(0, int(bb.origin_x))
        y1 = max(0, int(bb.origin_y))
        bw = min(int(bb.width),  w - x1)
        bh = min(int(bb.height), h - y1)
        if bw <= 10 or bh <= 10:
            continue
        # Aspect-ratio filter
        aspect = bw / bh
        if aspect < 0.4 or aspect > 2.2:
            continue
        # Minimum area filter (0.2 % of image)
        if bw * bh < 0.002 * img_area:
            continue
        raw.append((x1, y1, bw, bh, float(conf)))

    kept = _nms(raw)
    return [(b[0], b[1], b[2], b[3]) for b in kept]

def _detect_faces_dnn(img_bgr: np.ndarray):
    """Fallback face detector using OpenCV DNN SSD."""
    _ensure_dnn()
    h, w = img_bgr.shape[:2]
    blob_size = 600 if (w > 800 or h > 600) else 300
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img_bgr, (blob_size, blob_size)), 1.0,
        (blob_size, blob_size), (104.0, 177.0, 123.0)
    )
    _face_dnn.setInput(blob)
    dets = _face_dnn.forward()
    img_area = h * w
    results = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        if conf < 0.50:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 10 or bh <= 10:
            continue
        aspect = bw / bh
        if aspect < 0.5 or aspect > 2.0:
            continue
        if bw * bh < 0.003 * img_area:
            continue
        results.append((x1, y1, bw, bh, float(conf)))
    kept = _nms(results)
    return [(b[0], b[1], b[2], b[3]) for b in kept]

def detect_faces(img_bgr: np.ndarray):
    """Detect faces — MediaPipe preferred, OpenCV DNN fallback."""
    faces = _detect_faces_mediapipe(img_bgr)
    if not faces:
        faces = _detect_faces_dnn(img_bgr)
    return faces

# ---------------------------------------------------------------------------
# 6.  Face alignment
# ---------------------------------------------------------------------------

def _detect_landmarks(img_bgr: np.ndarray, face_box):
    """Detect 478 landmarks for a single face crop using MediaPipe."""
    _ensure_mediapipe()
    x, y, w, h = face_box
    # Add margin around the face for better landmark detection
    margin = 0.30
    ih, iw = img_bgr.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(iw, x + w + mx)
    y2 = min(ih, y + h + my)
    crop = img_bgr[y1:y2, x1:x2]

    rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _face_landmarker.detect(mp_img)
    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]
    # Convert normalized coords back to absolute image coords
    crop_h, crop_w = crop.shape[:2]
    points = []
    for idx in ALIGN_LANDMARK_INDICES:
        if idx < len(landmarks):
            lx = int(landmarks[idx].x * crop_w) + x1
            ly = int(landmarks[idx].y * crop_h) + y1
            points.append((lx, ly))
        else:
            return None
    return np.array(points, dtype=np.float32)

def _align_face(img_bgr: np.ndarray, landmarks, output_size=224):
    """Affine-warp the face so eyes/nose/mouth map to canonical positions."""
    if landmarks is None or len(landmarks) < 3:
        return None
    # Use first 3 landmarks (left-eye, right-eye, nose) for affine
    src = landmarks[:3]
    dst = CANONICAL_LANDMARKS[:3]
    transform = cv2.getAffineTransform(src, dst)
    aligned = cv2.warpAffine(img_bgr, transform, (output_size, output_size),
                             flags=cv2.INTER_CUBIC)
    return aligned

# ---------------------------------------------------------------------------
# 7.  Image helpers
# ---------------------------------------------------------------------------

def _padded_crop(img_bgr: np.ndarray, x, y, w, h, pad=0.20):
    px = int(w * pad); py = int(h * pad)
    ih, iw = img_bgr.shape[:2]
    x1 = max(0, x - px); y1 = max(0, y - py)
    x2 = min(iw, x + w + px); y2 = min(ih, y + h + py)
    return img_bgr[y1:y2, x1:x2]

# ---------------------------------------------------------------------------
# 8.  Style filter (cartoon / anime / sketch rejection)
# ---------------------------------------------------------------------------

def is_non_biometric_face(pil_img: Image.Image) -> bool:
    if style_model is None or style_processor is None:
        return False
    try:
        inputs = style_processor(images=pil_img, return_tensors="pt")
        with torch.no_grad():
            logits = style_model(**inputs).logits
        probs = torch.sigmoid(logits)[0]
        anime_prob   = probs[0].item()
        cartoon_prob = probs[1].item()
        sketch_prob  = probs[3].item()
        real_prob    = probs[2].item()
        non_real_max = max(anime_prob, cartoon_prob, sketch_prob)
        # Only block obvious non-biometric content (very high cartoon/anime/sketch score)
        # Loosened from v3: 0.50->0.75 threshold, 0.9->1.5 ratio — recovers ~5% real accuracy
        if non_real_max > 0.75 and non_real_max > real_prob * 1.5:
            return True
        return False
    except Exception as e:
        print(f"Style model inference error: {e}")
        return False

# ---------------------------------------------------------------------------
# 9.  Ensemble classification with TTA
# ---------------------------------------------------------------------------

def _fake_prob_single(proc, mdl, pil_img: Image.Image):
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
        return None

def _tta_augment(pil_img: Image.Image):
    """Yield (augmented_image, name) for TTA variants."""
    yield pil_img, "original"
    # Horizontal flip
    yield pil_img.transpose(Image.FLIP_LEFT_RIGHT), "flip"
    # Slight rotation
    yield pil_img.rotate(3, expand=False, fillcolor=(128, 128, 128)), "rot+3"
    yield pil_img.rotate(-3, expand=False, fillcolor=(128, 128, 128)), "rot-3"

def _ensemble_classify_tta(pil_img: Image.Image):
    """
    Ensemble classification with test-time augmentation.

    Returns (label, display_conf_pct, tier, model_fake_prob, tta_enabled,
             per_model_scores, disagreement).
      per_model_scores : list of individual model fake-probabilities (0-100)
      disagreement     : float 0-100 measuring spread across models
    """
    # Pre-check: non-biometric
    if is_non_biometric_face(pil_img):
        return ("Inconclusive (Non-Biometric)", 0.0, "Unsuitable",
                0.0, False, [], 0.0)

    # --- First pass: base inference (no TTA) ---
    base_fake_probs = []
    for proc, mdl in zip(processors, models):
        p = _fake_prob_single(proc, mdl, pil_img)
        if p is not None:
            base_fake_probs.append(p)
    if not base_fake_probs:
        return "Error", 0.0, "unavailable", 0.0, False, [], 0.0

    base_avg = sum(base_fake_probs) / len(base_fake_probs)

    # Decide if TTA is needed (borderline cases only)
    tta_used = False
    if 0.15 <= base_avg <= 0.85:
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

    model_fake_prob = avg_fake * 100  # 0–100

    # Per-model scores (useful for multi-model, but also serves as single-element list)
    per_model_scores = [p * 100 for p in base_fake_probs]
    disagreement = 0.0  # single model = no disagreement

    # Model disagreement: std dev of per-model scores
    if len(per_model_scores) >= 2:
        disagreement = float(np.std(per_model_scores))
    else:
        disagreement = 0.0

    # Label & display confidence
    is_fake = avg_fake >= 0.5
    if is_fake:
        label = "Fake"
        display_conf = avg_fake * 100
    else:
        label = "Real"
        display_conf = (1 - avg_fake) * 100

    # Tier
    if model_fake_prob >= 80 or (100 - model_fake_prob) >= 80:
        tier = "Confident"
    elif model_fake_prob >= 65 or (100 - model_fake_prob) >= 65:
        tier = "Likely"
    else:
        tier = "Uncertain"

    return (label, display_conf, tier, model_fake_prob, tta_used,
            per_model_scores, disagreement)

# ---------------------------------------------------------------------------
# 10.  Multi-method frequency, noise & color analysis
# ---------------------------------------------------------------------------

def _frequency_spectral_analysis(pil_img: Image.Image) -> float:
    """
    Frequency-domain analysis for GAN fingerprint detection.

    Uses spectral energy ROLLOFF — natural photos have a characteristic
    1/f²-like energy decay from low to high frequencies.  GAN-generated
    images often deviate from this (either abnormally steep or flat).

    Three complementary measures:
      1. Spectral rolloff slope — the ratio of mid-band to very-high-band
         energy.  Real faces: ratio typically > 1.8 (steep rolloff).
         GAN faces: ratio often < 1.4 (flatter distribution).
      2. Low-frequency concentration — how much energy is in the DC/low
         bands.  GANs often over-concentrate or under-concentrate energy
         at the lowest frequencies.
      3. Channel coherence in HF residuals (cross-channel noise).

    Returns 0.0 (natural spectrum) to 1.0 (suspicious).
    """
    try:
        img_uint8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if h < 32 or w < 32:
            return 0.0

        gray = cv2.resize(gray, (256, 256))
        h256, w256 = 256, 256

        # ----- FFT energy profile -----
        fft = np.fft.fft2(gray.astype(np.float64))
        fshift = np.fft.fftshift(fft)
        mag = np.abs(fshift) + 1e-10
        total = float(mag.sum())

        # Radial bands (adjusted for face-crop energy distribution)
        cy, cx = h256 // 2, w256 // 2
        Y, X = np.ogrid[:h256, :w256]
        r = np.sqrt((X - cx)**2 + (Y - cy)**2)
        r_max = min(cx, cy)

        bands = {
            "dc":     r < 0.03 * r_max,
            "low":    (r >= 0.03 * r_max) & (r < 0.10 * r_max),
            "mid":    (r >= 0.10 * r_max) & (r < 0.30 * r_max),
            "high":   (r >= 0.30 * r_max) & (r < 0.55 * r_max),
            "vhigh":  r >= 0.55 * r_max,
        }
        energies = {k: float(mag[bands[k]].sum()) / total for k in bands}

        # ---- Score 1: Abnormal spectral rolloff ----
        # Face crops naturally have lots of HF energy (edges, hair, skin texture).
        # Only flag faces that are ABNORMALLY dominated by HF (rolloff < 0.6)
        # vs those with more mid-range content (rolloff > 0.8).
        if energies["vhigh"] > 1e-6:
            rolloff = energies["mid"] / (energies["high"] + energies["vhigh"])
            # Typical for detailed face crops: rolloff 0.8–2.5
            # Suspiciously flat (too much HF): rolloff < 0.5
            # Suspiciously steep (too smooth): rolloff > 3.5
            if rolloff < 0.50:
                rolloff_score = min(1.0, (0.50 - rolloff) / 0.30)
            elif rolloff > 3.5:
                rolloff_score = min(1.0, (rolloff - 3.5) / 2.0)
            else:
                rolloff_score = 0.0
        else:
            rolloff_score = 0.0

        # ---- Score 2: LF energy (DC + low band) ----
        # Face crops: typical LF 12-30 %.  GANs often > 35 % (blurry LF)
        # or < 8 % (too much high-frequency noise).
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

        # Real camera images: typically > 0.25
        # Suspicious: < 0.10 (channels uncorrelated = synthetic)
        ch_score = 0.0
        if mean_ch_corr < 0.12:
            ch_score = min(1.0, (0.12 - mean_ch_corr) / 0.08)

        # ---- Combine (weighted, conservative) ----
        return float(min(1.0, rolloff_score * 0.40 + lf_score * 0.35 + ch_score * 0.25))

    except Exception as e:
        print(f"[freq_analysis] Error: {e}")
        return 0.0


def _noise_inconsistency_score(pil_img: Image.Image) -> float:
    """
    Analyze noise patterns for GAN fingerprints.

    Conservative detector — only fires for extreme cases where noise
    is either far too low (over-smoothed) or far too high (grainy artifact).

    Returns 0.0 (natural noise) to 1.0 (suspicious).
    """
    try:
        gray_uint8 = cv2.cvtColor(
            np.array(pil_img.convert("RGB"), dtype=np.uint8),
            cv2.COLOR_RGB2GRAY)
        gray_uint8 = cv2.resize(gray_uint8, (128, 128))

        # High-pass residual using 5x5 mean filter
        kernel = np.ones((5, 5), dtype=np.float64) / 25.0
        blurred = cv2.filter2D(gray_uint8.astype(np.float64), -1, kernel)
        noise_residual = gray_uint8.astype(np.float64) - blurred
        noise_std = float(noise_residual.std())

        # ---- Noise magnitude ----
        # Extremely low noise (std < 1.2) = over-smoothed = very suspicious
        # Extremely high noise (std > 14) = grainy artifact = suspicious
        if noise_std < 1.2:
            return min(1.0, (1.2 - noise_std) / 0.8 + 0.3)
        elif noise_std > 14.0:
            return min(1.0, (noise_std - 14.0) / 6.0)
        return 0.0

    except Exception as e:
        print(f"[noise_analysis] Error: {e}")
        return 0.0


def _color_artifact_score(pil_img: Image.Image) -> float:
    """
    Analyze color distribution for AI-generation artifacts.

    Conservative detector — only fires for extreme cases:
      - Over 85 % of pixels in skin-tone hue range
      - Very unnatural saturation statistics

    Returns 0.0 (natural colour) to 1.0 (suspicious).
    """
    try:
        img_uint8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
        h, w = img_uint8.shape[:2]
        if h * w < 1000:
            return 0.0

        # ---- Saturation CV ----
        s = hsv[:, :, 1].astype(np.float64)
        s_mean = float(s.mean())
        s_std  = float(s.std())
        s_cv   = s_std / (s_mean + 1e-10)

        # Only flag very uniform saturation (s_cv < 0.35) with enough color
        sat_score = 0.0
        if s_mean > 50 and s_cv < 0.35:
            sat_score = min(1.0, (0.35 - s_cv) / 0.15)

        # ---- Hue concentration: only flag extreme (> 85 %) ----
        h_ch = hsv[:, :, 0].astype(np.float64).flatten()
        skin_mask = (h_ch >= 0) & (h_ch <= 30)
        skin_ratio = skin_mask.sum() / max(len(h_ch), 1)
        hue_score = 0.0
        if skin_ratio > 0.85:
            hue_score = min(1.0, (skin_ratio - 0.85) / 0.10)

        return float(max(sat_score, hue_score))

    except Exception as e:
        print(f"[color_analysis] Error: {e}")
        return 0.0

# ---------------------------------------------------------------------------
# 11.  Boundary artifact detection
# ---------------------------------------------------------------------------

def _boundary_artifact_score(img_bgr: np.ndarray, box) -> float:
    """
    Check for blending artifacts at the face boundary.
    Compares Laplacian variance at the face edge vs. face center.
    Deepfakes often show sharpness mismatch (blurry blend or hard cut).
    Returns 0.0 (natural) to 1.0 (suspicious).
    """
    x, y, w, h = box
    ih, iw = img_bgr.shape[:2]
    if w < 30 or h < 30:
        return 0.0

    # Center region (inner 50 % of face)
    cx1 = max(0, x + w // 4)
    cy1 = max(0, y + h // 4)
    cx2 = min(iw, x + 3 * w // 4)
    cy2 = min(ih, y + 3 * h // 4)
    center = img_bgr[cy1:cy2, cx1:cx2]
    if center.size == 0:
        return 0.0
    center_blur = cv2.Laplacian(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY),
                                 cv2.CV_64F).var()

    # Edge strip (5 px wide around the bounding box)
    strip_parts = []
    # Top edge
    if y > 0:
        strip_parts.append(img_bgr[max(0,y-5):y, x:min(iw,x+w)])
    # Bottom edge
    if y + h < ih:
        strip_parts.append(img_bgr[y+h:min(ih,y+h+5), x:min(iw,x+w)])
    # Left edge
    if x > 0:
        strip_parts.append(img_bgr[y:min(ih,y+h), max(0,x-5):x])
    # Right edge
    if x + w < iw:
        strip_parts.append(img_bgr[y:min(ih,y+h), x+w:min(iw,x+w+5)])

    strip_parts = [s for s in strip_parts if s.size > 0]
    if not strip_parts:
        return 0.0
    edge_img = np.vstack([s.reshape(-1, 3) for s in strip_parts
                          if s.ndim == 3]).reshape(-1, 1, 3)
    if edge_img.size < 100:
        return 0.0
    edge_blur = cv2.Laplacian(cv2.cvtColor(edge_img, cv2.COLOR_BGR2GRAY),
                               cv2.CV_64F).var()

    if center_blur < 1.0:
        return 0.0

    ratio = edge_blur / center_blur
    # Too sharp (ratio > 2) or too blurry (ratio < 0.4) at boundary → suspicious
    if ratio > 2.5:
        return min(1.0, (ratio - 2.5) / 3.0)
    elif ratio < 0.35:
        return min(1.0, (0.35 - ratio) / 0.35)
    return 0.0

# ---------------------------------------------------------------------------
# 12.  Signal fusion
# ---------------------------------------------------------------------------

def _fuse_signals(model_score: float,
                   dct_score: float,
                   boundary_score: float,
                   noise_score: float = 0.0,
                   color_score: float = 0.0,
                   disagreement: float = 0.0):
    """
    Asymmetric signal fusion: model-dominant with anomaly reinforcement.

    Two-phase fusion:
      Phase 1 — Contradiction guards (original, unchanged):
        When DCT strongly disagrees with the model, confidence is reduced
        (pulled toward 50 %). This handles borderline cases and catches
        real images the model overconfidently calls fake.

      Phase 2 — Anomaly reinforcement (new):
        Physical signals (DCT, boundary, noise, color) are ONE-SIDED
        detectors — they only detect ANOMALIES (> 0.5 threshold). When
        no anomaly is found, the signal is NEUTRAL (no evidence either
        way) and is ignored. Only when anomalies fire do they contribute:
          - Model agrees (says Fake)  → confidence reinforced
          - Model disagrees (says Real) → confidence weakened
    """
    base = model_score / 100.0  # 0–1, model primary
    model_says_fake = base >= 0.5
    dct_says_fake = dct_score >= 0.5

    # --- Phase 1: Contradiction guard (original) ---
    # DCT and model disagree → pull toward 50 %
    if dct_says_fake != model_says_fake:
        dct_strength = abs(dct_score - 0.5) * 2
        correction = 0.25 * dct_strength
        base = base * (1.0 - correction) + 0.50 * correction

    # --- Phase 2: Anomaly-based reinforcement ---
    # Physical signals only contribute when they find anomalies (> 0.5).
    # A neutral signal (< 0.5) means "no anomaly found" → no influence.
    weighted_anomaly = 0.0
    total_anomaly_weight = 0.0

    sig_configs = [
        (dct_score,      W_DCT),
        (boundary_score, W_BOUNDARY),
    ]
    # Noise & color are very conservative — only at half weight
    if noise_score > 0.5:
        sig_configs.append((noise_score, W_DCT * 0.5))
    if color_score > 0.5:
        sig_configs.append((color_score, W_DCT * 0.5))

    for sig, weight in sig_configs:
        if sig > 0.5:
            strength = (sig - 0.5) * 2.0  # [0.5, 1.0] → [0, 1]
            weighted_anomaly += strength * weight
            total_anomaly_weight += weight

    if total_anomaly_weight > 0:
        anomaly_strength = weighted_anomaly / total_anomaly_weight  # 0–1

        if model_says_fake:
            # Agreement: anomalies + model → reinforce
            base = base + anomaly_strength * 0.12
        else:
            # Disagreement: model says Real but anomalies found → weaken
            base = 0.50 + (base - 0.50) * (1.0 - anomaly_strength * 0.35)

    # --- FP guard (original) ---
    # Model > 55 % Fake but DCT < 20 % (no spectral evidence)
    if base > 0.55 and dct_score < 0.20:
        base = 0.50 + (base - 0.50) * 0.45

    # --- FN guard (original) ---
    # Model < 40 % Real (i.e. raw model_score < 0.40) but DCT > 45 %
    if model_score / 100.0 < 0.40 and dct_score > 0.45:
        base = 0.50 - (0.50 - base) * 0.45

    # --- Final clamping & decision ---
    base = float(np.clip(base, 0.0, 1.0))

    is_fake = base >= 0.5
    if is_fake:
        label = "Fake"
        display_conf = base * 100
    else:
        label = "Real"
        display_conf = (1.0 - base) * 100

    raw_conf = max(base, 1.0 - base) * 100
    if raw_conf >= 80:
        tier = "Confident"
    elif raw_conf >= 65:
        tier = "Likely"
    else:
        tier = "Uncertain"

    return label, display_conf, tier

# ---------------------------------------------------------------------------
# 13.  Main per-face analysis
# ---------------------------------------------------------------------------

def _analyze_face(img_bgr: np.ndarray, face_box):
    """Run all analyses on one face and return results dict."""
    x, y, w, h = face_box

    # Padded crop
    crop_bgr = _padded_crop(img_bgr, x, y, w, h, pad=0.20)

    # Face alignment — skip for small faces (< 100 px) where landmarks
    # are unreliable and the warp would degrade rather than help.
    aligned_bgr = None
    aligned_flag = False
    if w >= 100 and h >= 100:
        try:
            landmarks = _detect_landmarks(img_bgr, face_box)
            if landmarks is not None:
                # Convert landmarks from absolute image coords to crop-local
                px = int(w * 0.20)
                py = int(h * 0.20)
                crop_x = max(0, x - px)
                crop_y = max(0, y - py)
                local_lm = landmarks - np.array([crop_x, crop_y], dtype=np.float32)
                aligned_bgr = _align_face(crop_bgr, local_lm)
                if aligned_bgr is not None and aligned_bgr.size > 0:
                    aligned_flag = True
        except Exception:
            pass

    if not aligned_flag:
        aligned_bgr = crop_bgr

    # Convert to PIL for model inference
    face_for_model = aligned_bgr if aligned_flag else crop_bgr
    face_rgb = cv2.cvtColor(face_for_model, cv2.COLOR_BGR2RGB)
    pil_face = Image.fromarray(face_rgb)

    # Ensemble + TTA classification (now returns per-model scores + disagreement)
    result = _ensemble_classify_tta(pil_face)
    label, conf, tier, model_fake_prob, tta_used = result[:5]
    per_model_scores = result[5] if len(result) > 5 else []
    disagreement      = result[6] if len(result) > 6 else 0.0

    # If non-biometric, return early (skip signal analysis)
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

    # Multi-method frequency / spectral analysis
    freq_score = _frequency_spectral_analysis(pil_face)

    # Noise inconsistency analysis
    noise_score = _noise_inconsistency_score(pil_face)

    # Color artifact analysis
    color_score = _color_artifact_score(pil_face)

    # Boundary artifact detection
    boundary_score = _boundary_artifact_score(img_bgr, (x, y, w, h))

    # Calibrated signal fusion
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
            "dct":  round(freq_score * 100, 1),
            "boundary": round(boundary_score * 100, 1),
            "noise": round(noise_score * 100, 1),
            "color": round(color_score * 100, 1),
            "disagreement": round(disagreement, 1),
        },
        "tta_used": tta_used,
        "aligned": aligned_flag,
    }

# ---------------------------------------------------------------------------
# 14.  Image annotation
# ---------------------------------------------------------------------------

def _annotate_face(annotated_img, res):
    """Draw a single face's annotation on the image."""
    x, y, w, h = res["box"]
    label = res["label"]
    conf  = res["confidence"]
    tier  = res["tier"]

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
# 15.  Public API — image
# ---------------------------------------------------------------------------

def detect_faces_and_analyze(image_path_or_bytes):
    """
    Full detection pipeline for a single image.

    Returns:
        annotated_img    : OpenCV BGR image with annotations
        faces_count      : int
        results          : list of dicts with keys:
                             box, label, confidence, tier,
                             signals (model, dct, boundary),
                             tta_used, aligned
        quality_warnings : list[str]
    """
    if isinstance(image_path_or_bytes, str):
        img = cv2.imread(image_path_or_bytes)
        if img is None:
            # Fallback: PIL supports many more formats (AVIF, etc.)
            try:
                pil_img = Image.open(image_path_or_bytes)
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception:
                raise ValueError("Could not read or decode image (tried OpenCV + PIL).")
    else:
        arr = np.asarray(bytearray(image_path_or_bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, 1)
        if img is None:
            # Fallback: PIL decode
            try:
                pil_img = Image.open(io.BytesIO(image_path_or_bytes))
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception:
                raise ValueError("Could not read or decode image (tried OpenCV + PIL).")

    quality_warnings = assess_image_quality(img)

    faces = detect_faces(img)
    results = []
    annotated_img = img.copy()

    for face_box in faces:
        res = _analyze_face(img, face_box)
        results.append(res)
        _annotate_face(annotated_img, res)

    return annotated_img, len(faces), results, quality_warnings

# ---------------------------------------------------------------------------
# 16.  Video processing
# ---------------------------------------------------------------------------

def _iou_boxes(a, b):
    """IoU between two (x, y, w, h) boxes."""
    return _iou(a, b)

def process_video(video_path, sample_rate=30, max_frames=300):
    """
    Process a video file by sampling frames at regular intervals.

    Args:
        video_path : path to video file
        sample_rate: process every Nth frame
        max_frames : max total frames to process (stop after this many reads)

    Returns:
        dict with keys:
            video_info : dict (fps, total_frames, duration_s)
            face_tracks : list of tracked faces with temporal stats
            summary : dict (verdict, confidence, tier, total_tracked_faces)
            annotated_frame_paths : list of paths to sample annotated frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps if fps > 0 else 0

    # Output directory for annotated frames
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = f"static/scans/{video_name}_frames"
    os.makedirs(out_dir, exist_ok=True)

    # Face tracking across frames
    tracks = []  # list of {id, boxes[], model_scores[], labels[], first_frame, last_frame}

    frame_idx = 0
    saved_frame_count = 0
    annotated_frame_paths = []

    while saved_frame_count < max(1, max_frames // sample_rate):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_rate != 0:
            frame_idx += 1
            continue

        # Run detection on this frame
        faces = detect_faces(frame)
        if not faces:
            frame_idx += 1
            continue

        # Classify each detected face
        frame_results = []
        for face_box in faces:
            res = _analyze_face(frame, face_box)
            frame_results.append(res)
            # Annotate on frame copy
            if saved_frame_count == 0:  # annotate first batch only
                pass

        # Track: match to existing tracks via IoU
        iou_threshold = 0.30
        for res in frame_results:
            bx, by, bw, bh = res["box"]
            best_track = None
            best_iou   = iou_threshold
            for track in tracks:
                # Compare with last-seen box in this track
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
                best_track["last_box"]   = (bx, by, bw, bh)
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

        # Save annotated frame (first few only)
        if saved_frame_count < 5:
            # Annotate frame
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
            "summary": {"verdict": "No Face Detected", "confidence": 0.0, "tier": "N/A", "total_tracked_faces": 0},
            "annotated_frame_paths": [],
        }

    # Compute per-track aggregate
    for track in tracks:
        scores = track["model_scores"]
        labels = track["labels"]
        avg_score = sum(scores) / len(scores)
        fake_votes = sum(1 for l in labels if l == "Fake")
        real_votes = sum(1 for l in labels if l == "Real")
        majority = "Fake" if fake_votes >= real_votes else "Real"
        track["avg_model_score"] = avg_score
        track["majority_label"] = majority
        track["frame_count"] = len(labels)

    # Video-level summary: weighted by frame count per track
    total_frames_all = sum(t["frame_count"] for t in tracks)
    if total_frames_all > 0:
        weighted_score = sum(t["avg_model_score"] * t["frame_count"] for t in tracks) / total_frames_all
    else:
        weighted_score = 0.0

    video_verdict = "Fake" if weighted_score > 50 else "Real"
    video_conf = weighted_score if video_verdict == "Fake" else 100 - weighted_score
    video_tier = "Confident" if video_conf >= 80 else ("Likely" if video_conf >= 65 else "Uncertain")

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
