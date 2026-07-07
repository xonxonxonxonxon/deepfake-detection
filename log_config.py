"""
log_config.py — Centralised logging configuration.

Call ``setup_logging()`` once at application startup (app.py) to configure
both file and console handlers.  All modules that ``import logging`` and
create ``logger = logging.getLogger(__name__)`` will inherit these settings.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from config import settings


def setup_logging() -> None:
    """Configure root logger with file + console handlers."""

    # Ensure log directory exists
    log_dir = os.path.dirname(settings.log_file)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)

    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # ── Root logger ─────────────────────────────────────────────────
    root = logging.getLogger()
    root.setLevel(level)

    # Remove any pre-existing handlers (Streamlit may attach its own)
    for h in list(root.handlers):
        root.removeHandler(h)

    # ── Formatters ──────────────────────────────────────────────────
    file_fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_fmt = logging.Formatter(
        "%(levelname)-8s  %(message)s",
    )

    # ── File handler (rotates at 10 MB) ─────────────────────────────
    try:
        from logging.handlers import RotatingFileHandler

        fh = RotatingFileHandler(
            settings.log_file, maxBytes=10_485_760, backupCount=3,
        )
        fh.setLevel(level)
        fh.setFormatter(file_fmt)
        root.addHandler(fh)
    except Exception as exc:
        print(f"[log_config] Could not create file handler: {exc}", file=sys.stderr)

    # ── Console handler ─────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(console_fmt)
    root.addHandler(ch)

    # ── Suppress noisy 3rd-party loggers ────────────────────────────
    for noisy in ("PIL", "urllib3", "matplotlib", "huggingface", "streamlit"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging initialised — level=%s, file=%s",
        settings.log_level, settings.log_file,
    )
