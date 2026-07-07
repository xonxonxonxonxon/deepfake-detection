"""
Centralized Configuration for the Deepfake Detection System.

All tunable constants live here so detector.py, app.py, database.py, and
api.py read from one source of truth.  Environment variables override
their corresponding fields (CASTING IS UP TO YOU — env values are strings).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Helper: resolve a path relative to the project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent


def _proj(*parts: str) -> str:
    return str(_PROJECT_ROOT.joinpath(*parts))


# ---------------------------------------------------------------------------
# Config dataclass — one source of truth for the entire application
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    scans_dir: str = _proj("static", "scans")
    db_path: str = _proj("deepfake_history.db")
    cache_db_path: str = _proj("deepfake_cache.db")          # separate DB for
                                                             # image-hash cache
    # ── Model identifiers ──────────────────────────────────────────────────
    model_ids: List[str] = field(default_factory=lambda: [
        "KLGrimmReaper/deepfake-convnext",                   # Fine-tuned ConvNeXt-tiny
        "KLGrimmReaper/deepfake-finetuned",                  # Fine-tuned SigLIP2
    ])
    style_model_id: str = "prithivMLmods/Multilabel-Portrait-SigLIP2"

    # ── MediaPipe model file names (auto-downloaded) ───────────────────────
    face_detector_short: str = "blaze_face_short_range.tflite"
    face_detector_full: str = "blaze_face_full_range.tflite"
    face_landmarker: str = "face_landmarker.task"

    face_detector_short_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    )
    face_detector_full_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_full_range/float16/1/blaze_face_full_range.tflite"
    )
    face_landmarker_url: str = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )

    # ── OpenCV DNN fallback files (auto-downloaded) ────────────────────────
    dnn_proto: str = "deploy.prototxt"
    dnn_model: str = "res10_300x300_ssd_iter_140000.caffemodel"

    dnn_proto_url: str = (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    )
    dnn_model_url: str = (
        "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_"
        "face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
    )

    # ── Detection thresholds ───────────────────────────────────────────────
    min_detection_confidence: float = 0.50
    min_face_size_px: int = 10
    mediapipe_aspect_min: float = 0.4
    mediapipe_aspect_max: float = 2.2
    mediapipe_min_area_ratio: float = 0.002
    dnn_aspect_min: float = 0.5
    dnn_aspect_max: float = 2.0
    dnn_min_area_ratio: float = 0.003
    nms_threshold: float = 0.35
    nms_center_ratio: float = 0.60

    # ── Face alignment ─────────────────────────────────────────────────────
    alignment_min_face_px: int = 100
    alignment_margin: float = 0.30
    crop_pad: float = 0.20
    output_size: int = 224

    # ── Style filter ───────────────────────────────────────────────────────
    style_threshold: float = 0.75
    style_ratio: float = 1.5

    # ── TTA ────────────────────────────────────────────────────────────────
    tta_lower: float = 0.15
    tta_upper: float = 0.85

    # ── Signal fusion weights ──────────────────────────────────────────────
    w_model: float = 0.60
    w_dct: float = 0.20
    w_boundary: float = 0.20

    # ── Confidence tiers ───────────────────────────────────────────────────
    confident_threshold: float = 80.0
    likely_threshold: float = 65.0

    # ── Upload limits ──────────────────────────────────────────────────────
    max_upload_size_mb: int = 50
    allowed_image_extensions: List[str] = field(default_factory=lambda: [
        ".jpg", ".jpeg", ".png",
    ])
    allowed_video_extensions: List[str] = field(default_factory=lambda: [
        ".mp4", ".avi", ".mov", ".webm", ".mkv",
    ])

    # ── Cleanup / retention ────────────────────────────────────────────────
    max_scan_age_days: int = 90
    auto_cleanup: bool = True

    # ── Server ─────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8501
    debug: bool = False

    # ── Logging ────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = _proj("logs", "detector.log")

    # ── Model version (bump when you fine-tune so cache invalidates) ───────
    model_version: str = "3.0"

    # ── Video processing ───────────────────────────────────────────────────
    video_default_sample_rate: int = 30
    video_max_frames: int = 300
    video_iou_threshold: float = 0.30
    video_max_annotated_frames: int = 5

    # ── Celery / async task queue ──────────────────────────────────────────
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"


# ---------------------------------------------------------------------------
# Singleton instance, loaded once and imported by every module
# ---------------------------------------------------------------------------
settings = Config()

# ── Optional env-var overrides (convenient for Docker / CI) ────────────────
if os.environ.get("DF_DEBUG"):
    settings.debug = True
if os.environ.get("DF_PORT"):
    settings.port = int(os.environ["DF_PORT"])
if os.environ.get("DF_LOG_LEVEL"):
    settings.log_level = os.environ["DF_LOG_LEVEL"].upper()
if os.environ.get("DF_MAX_UPLOAD_MB"):
    settings.max_upload_size_mb = int(os.environ["DF_MAX_UPLOAD_MB"])
if os.environ.get("DF_MODEL_VERSION"):
    settings.model_version = os.environ["DF_MODEL_VERSION"]
if os.environ.get("DF_DB_PATH"):
    settings.db_path = os.environ["DF_DB_PATH"]
if os.environ.get("DF_SCANS_DIR"):
    settings.scans_dir = os.environ["DF_SCANS_DIR"]
if os.environ.get("CELERY_BROKER_URL"):
    settings.celery_broker_url = os.environ["CELERY_BROKER_URL"]
if os.environ.get("CELERY_RESULT_BACKEND"):
    settings.celery_result_backend = os.environ["CELERY_RESULT_BACKEND"]
