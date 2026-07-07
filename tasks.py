"""
tasks.py — Celery async task definitions for video processing.

Provides a distributed task queue so video analysis runs in a dedicated
worker process instead of blocking the Streamlit UI or the API server.

Start the worker (once Redis is running):
    celery -A tasks worker --loglevel=info --concurrency=1

Graceful degradation
--------------------
If celery / redis are not installed, ``celery_app`` is ``None`` and
callers should fall back to synchronous or ThreadPoolExecutor processing.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt Celery import — degrade gracefully if not installed
# ---------------------------------------------------------------------------
try:
    from celery import Celery as _Celery
    from celery import Task as _Task

    celery_app: Optional[_Celery] = _Celery(
        "deepguard",
        broker=settings.celery_broker_url,
        backend=settings.celery_result_backend,
    )

    celery_app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_soft_time_limit=1800,  # 30 minutes per video
        task_time_limit=3600,       # 1 hour hard cap
        worker_prefetch_multiplier=1,  # one video at a time
        task_acks_late=True,            # re-queue on worker crash
    )

    logger.info(
        "Celery initialised — broker=%s",
        settings.celery_broker_url,
    )

except ImportError:
    celery_app = None
    logger.info("Celery not available — video processing will be synchronous")

except Exception as exc:
    celery_app = None
    logger.warning("Celery initialisation failed: %s — falling back to sync", exc)


# ======================================================================
# Task: analyze_video
# ======================================================================

def analyze_video_task(video_path: str, sample_rate: int = 30) -> Dict[str, Any]:
    """
    Celery task (or plain function fallback) that runs the full video
    detection pipeline and returns results.

    This is defined as a plain function that can be called directly
    (synchronous) or wrapped by Celery (async).
    """
    from detector import process_video

    logger.info(
        "Video task starting — path=%s sample_rate=%d",
        os.path.basename(video_path), sample_rate,
    )

    try:
        result = process_video(video_path, sample_rate=sample_rate)
        logger.info("Video task completed — verdict=%s confidence=%.1f",
                     result.get("summary", {}).get("verdict", "N/A"),
                     result.get("summary", {}).get("confidence", 0.0))
        return result
    except Exception as exc:
        logger.exception("Video task failed for %s", video_path)
        raise


# ── If Celery is available, wrap the function as a proper task ────────
if celery_app is not None:

    @celery_app.task(
        bind=True,
        max_retries=2,
        default_retry_delay=10,
        name="analyze_video",
        track_started=True,
    )
    def analyze_video_celery(self, video_path: str, sample_rate: int = 30) -> Dict[str, Any]:
        """Celery-wrapped video analysis task with retry support."""
        try:
            return analyze_video_task(video_path, sample_rate)
        except Exception as exc:
            logger.warning("Retrying video task (%s)", exc)
            raise self.retry(exc=exc)

    # Alias so callers can import one name regardless of Celery availability
    video_processing_task = analyze_video_celery
else:
    # Celery not available — expose the plain function
    video_processing_task = analyze_video_task  # type: ignore
