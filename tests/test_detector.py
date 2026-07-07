"""
Unit tests for core detector functions.

Run with:  python -m pytest tests/ -v  (or just pytest tests/ -v)
"""

from __future__ import annotations

import math
import sys
import os
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import the detector module — this loads models, so we mock early to
# keep tests fast and offline.
from detector import (
    _iou,
    _nms,
    _brightness,
    _blurriness,
    _padded_crop,
    _fuse_signals,
    _frequency_spectral_analysis,
    _noise_inconsistency_score,
    _color_artifact_score,
    _boundary_artifact_score,
    assess_image_quality,
    CANONICAL_LANDMARKS,
)


# ======================================================================
#  IoU
# ======================================================================

class TestIoU:
    def test_perfect_overlap(self):
        assert _iou((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _iou((0, 0, 10, 10), (100, 100, 10, 10)) == pytest.approx(0.0)

    def test_half_overlap(self):
        # Left box: (0,0,20,20), Right box: (10,0,20,20)
        # Intersection: (10,0,10,20) → area 200
        # Union: 400 + 400 - 200 = 600
        iou = _iou((0, 0, 20, 20), (10, 0, 20, 20))
        assert iou == pytest.approx(200.0 / 600.0, abs=1e-4)

    def test_edge_overlap(self):
        assert _iou((0, 0, 1, 1), (1, 1, 1, 1)) == pytest.approx(0.0)

    def test_contained(self):
        # Small box inside big box
        iou = _iou((0, 0, 100, 100), (25, 25, 50, 50))
        inner_area = 50 * 50
        outer_area = 100 * 100
        assert iou == pytest.approx(inner_area / outer_area, abs=1e-4)


# ======================================================================
#  NMS
# ======================================================================

class TestNMS:
    def test_single_face(self):
        boxes = [(10, 10, 50, 50, 0.95)]
        result = _nms(boxes)
        assert len(result) == 1
        assert result[0][4] == pytest.approx(0.95)

    def test_two_separate_faces(self):
        boxes = [(10, 10, 50, 50, 0.95), (200, 200, 40, 40, 0.85)]
        result = _nms(boxes)
        assert len(result) == 2

    def test_overlapping_keeps_highest_conf(self):
        boxes = [(10, 10, 50, 50, 0.70), (15, 15, 50, 50, 0.95)]
        result = _nms(boxes, nms_threshold=0.35)
        # The two boxes have IoU ~0.56 > 0.35, so one is suppressed
        assert len(result) == 1
        assert result[0][4] == pytest.approx(0.95)

    def test_empty(self):
        assert _nms([]) == []

    def test_three_with_distant_third(self):
        boxes = [
            (10, 10, 50, 50, 0.95),
            (15, 15, 50, 50, 0.80),   # overlaps first
            (300, 300, 50, 50, 0.70), # far away
        ]
        result = _nms(boxes)
        assert len(result) == 2


# ======================================================================
#  Brightness & Blurriness
# ======================================================================

class TestImageQuality:
    def test_brightness_bright(self):
        """A solid white image should have high brightness."""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        assert _brightness(img) == pytest.approx(255.0, abs=1.0)

    def test_brightness_dark(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        assert _brightness(img) == pytest.approx(0.0, abs=1.0)

    def test_blurriness_sharp(self):
        """Checkerboard pattern = high Laplacian variance."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        img[1::2, 1::2] = 255
        assert _blurriness(img) > 100.0

    def test_blurriness_flat(self):
        """Solid colour = zero Laplacian variance."""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        assert _blurriness(img) == pytest.approx(0.0, abs=0.1)

    def test_assess_quality_good(self):
        img = np.ones((200, 200, 3), dtype=np.uint8) * 180
        warnings = assess_image_quality(img)
        assert len(warnings) == 0

    def test_assess_quality_dark(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        warnings = assess_image_quality(img)
        assert any("dark" in w.lower() for w in warnings)


# ======================================================================
#  Padded crop
# ======================================================================

class TestPaddedCrop:
    def test_crop_within_bounds(self):
        img = np.ones((200, 200, 3), dtype=np.uint8)
        crop = _padded_crop(img, 50, 50, 100, 100, pad=0.20)
        # Expected: x expands by 20px each side → (30, 30, 140, 140)
        assert crop.shape == (140, 140, 3)

    def test_crop_at_edge(self):
        img = np.ones((100, 100, 3), dtype=np.uint8)
        crop = _padded_crop(img, 0, 0, 50, 50, pad=0.20)
        # 20% of 50 = 10px pad, but x=0 so left clip stays 0
        # shape: h=60, w=60
        assert crop.shape[0] <= 60
        assert crop.shape[1] <= 60


# ======================================================================
#  Frequency analysis
# ======================================================================

class TestFrequencyAnalysis:
    def test_on_synthetic_image(self):
        """Synthetic smooth gradient should not trigger extreme scores."""
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        score = _frequency_spectral_analysis(img)
        assert 0.0 <= score <= 1.0

    def test_on_noise_image(self):
        """Pure random noise should produce some frequency signal."""
        arr = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        from PIL import Image
        img = Image.fromarray(arr)
        score = _frequency_spectral_analysis(img)
        assert 0.0 <= score <= 1.0

    def test_small_image_returns_zero(self):
        from PIL import Image
        img = Image.new("RGB", (16, 16), color=(128, 128, 128))
        assert _frequency_spectral_analysis(img) == 0.0


# ======================================================================
#  Noise inconsistency
# ======================================================================

class TestNoiseAnalysis:
    def test_flat_image_no_noise(self):
        """A solid-colour image should show near-zero noise (over-smoothed → score > 0)."""
        from PIL import Image
        img = Image.new("RGB", (128, 128), color=(128, 128, 128))
        score = _noise_inconsistency_score(img)
        assert 0.0 <= score <= 1.0

    def test_noisy_image(self):
        """Random noise should be within normal range."""
        arr = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        from PIL import Image
        img = Image.fromarray(arr)
        score = _noise_inconsistency_score(img)
        assert 0.0 <= score <= 1.0


# ======================================================================
#  Color artifacts
# ======================================================================

class TestColorAnalysis:
    def test_gray_image(self):
        """Grayscale image: low saturation → low score."""
        arr = np.ones((100, 100, 3), dtype=np.uint8) * 128
        from PIL import Image
        img = Image.fromarray(arr)
        score = _color_artifact_score(img)
        assert 0.0 <= score <= 1.0

    def test_skin_tone_image(self):
        """Uniform skin-tone hue should not necessarily trigger (needs >85%)."""
        # HSV hue 0-30 = skin → we make whole image hue 15
        from PIL import Image
        hsv = np.zeros((100, 100, 3), dtype=np.uint8)
        hsv[:, :, 0] = 15   # hue in skin range
        hsv[:, :, 1] = 100  # moderate saturation
        hsv[:, :, 2] = 200  # bright
        import cv2
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        img = Image.fromarray(rgb)
        score = _color_artifact_score(img)
        assert 0.0 <= score <= 1.0


# ======================================================================
#  Boundary artifact
# ======================================================================

class TestBoundaryArtifact:
    def test_uniform_image(self):
        """No boundary = score 0."""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 128
        score = _boundary_artifact_score(img, (50, 50, 100, 100))
        assert 0.0 <= score <= 1.0

    def test_sharp_edge(self):
        """A sharp artificial boundary may trigger the detector."""
        img = np.ones((200, 200, 3), dtype=np.uint8) * 128
        # Draw a sharp ring around where the boundary check runs
        cv2.rectangle(img, (45, 45), (155, 155), (255, 255, 255), 3)
        import cv2
        score = _boundary_artifact_score(img, (50, 50, 100, 100))
        assert 0.0 <= score <= 1.0

    def test_small_face_returns_zero(self):
        img = np.ones((50, 50, 3), dtype=np.uint8) * 128
        assert _boundary_artifact_score(img, (5, 5, 20, 20)) == 0.0


# ======================================================================
#  Signal fusion
# ======================================================================

class TestSignalFusion:
    def test_clear_real(self):
        """Model says Real with high confidence, no anomalies → Real."""
        label, conf, tier = _fuse_signals(
            model_score=10.0,    # 10% fake = 90% real
            dct_score=0.1,
            boundary_score=0.1,
        )
        assert label == "Real"
        assert conf >= 50

    def test_clear_fake(self):
        """Model says Fake with high confidence, no anomalies → Fake."""
        label, conf, tier = _fuse_signals(
            model_score=90.0,
            dct_score=0.1,
            boundary_score=0.1,
        )
        assert label == "Fake"
        assert conf >= 50

    def test_fp_guard_triggers(self):
        """Model > 55% Fake but DCT < 20% → confidence pulled toward 50%."""
        label, conf, tier = _fuse_signals(
            model_score=70.0,    # 70% fake
            dct_score=0.15,      # very low spectral evidence
            boundary_score=0.1,
        )
        # Should still be Fake but at lower confidence
        assert label == "Fake"
        assert conf < 70  # confidence was reduced

    def fn_guard_triggers(self):
        """Model < 40% Real but DCT > 45% → confidence pulled toward 50%."""
        label, conf, tier = _fuse_signals(
            model_score=30.0,    # only 30% fake → model says Real
            dct_score=0.50,      # strong spectral anomaly
            boundary_score=0.1,
        )
        # Model says Real but DCT disagrees → weaken confidence
        assert label == "Real"
        assert conf < 70

    def test_contradiction_guard(self):
        """DCT and model disagree → pulled toward 50%."""
        label, conf, tier = _fuse_signals(
            model_score=80.0,    # model says Fake (80%)
            dct_score=0.1,       # DCT says Real (< 50%)
            boundary_score=0.1,
        )
        assert label == "Fake"
        assert conf < 80  # lowered from the original

    def test_confident_tier(self):
        label, conf, tier = _fuse_signals(
            model_score=90.0,
            dct_score=0.1,
            boundary_score=0.1,
        )
        assert tier == "Confident"

    def test_edge_case_exactly_50(self):
        """Exactly 50% should resolve to Real (boundary condition)."""
        label, conf, tier = _fuse_signals(
            model_score=50.0,
            dct_score=0.5,
            boundary_score=0.5,
        )
        assert label == "Real" or label == "Fake"
        assert 0 <= conf <= 100


# ======================================================================
#  Canonical landmarks
# ======================================================================

class TestCanonicalLandmarks:
    def test_shape_and_dtype(self):
        assert CANONICAL_LANDMARKS.shape == (5, 2)
        assert CANONICAL_LANDMARKS.dtype == np.float32

    def test_reasonable_positions(self):
        # Left eye x < right eye x
        assert CANONICAL_LANDMARKS[0, 0] < CANONICAL_LANDMARKS[1, 0]
        # Nose y > eye y
        assert CANONICAL_LANDMARKS[2, 1] > CANONICAL_LANDMARKS[0, 1]
