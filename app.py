"""
app.py — Streamlit Frontend for the Deepfake Detection System (v3)

Six tabs:
  1. Home            — landing / awareness
  2. Upload & Analyze — single-image detection
  3. Compare         — side-by-side image comparison    ★ NEW
  4. History         — searchable / filterable / deletable scan log
  5. Video Analysis  — frame-sampled video processing
  6. Educational     — deepfake awareness
  7. About           — project metadata
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from auth import require_auth
from config import settings

# ── Celery — optional, for production async video ───────────────────────
try:
    from tasks import celery_app, video_processing_task
    from celery.result import AsyncResult

    HAS_CELERY = celery_app is not None
    if HAS_CELERY:
        logging.getLogger(__name__).info("Celery detected — using distributed task queue for video")
    else:
        logging.getLogger(__name__).info("Celery unavailable — falling back to ThreadPoolExecutor for video")
except ImportError:
    HAS_CELERY = False
    video_processing_task = None  # type: ignore
    logging.getLogger(__name__).info("Celery not installed — using ThreadPoolExecutor for video")
from database import (
    cleanup_old_scans,
    clear_cache,
    count_scans,
    delete_scan,
    get_cache_stats,
    get_disk_usage,
    get_scan_history,
    get_stats,
    init_db,
    log_scan,
)
from detector import detect_faces_and_analyze, process_video

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DeepGuard AI — Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Initialise DB on every load
# ---------------------------------------------------------------------------
init_db()

# ── Authentication gate ──────────────────────────────────────────────
require_auth()

SCANS_DIR = settings.scans_dir
os.makedirs(SCANS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Custom CSS (dark glassmorphism)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.main { background-color: #0d1117; color: #c9d1d9; }
.stTabs [data-baseweb="tab-list"] { gap: 24px; }
.stTabs [data-baseweb="tab"] {
    height: 50px; white-space: pre-wrap;
    background-color: #161b22; border-radius: 8px;
    color: #8b949e; padding-left: 20px; padding-right: 20px;
    border: 1px solid #30363d;
}
.stTabs [aria-selected="true"] {
    background-color: #21262d; color: #58a6ff; border: 1px solid #58a6ff;
}
.card {
    background: #161b22; padding: 20px; border-radius: 10px;
    border: 1px solid #30363d; margin-bottom: 20px;
}
.card-compact {
    background: #161b22; padding: 12px 16px; border-radius: 8px;
    border: 1px solid #30363d; margin-bottom: 8px;
}
.signal-bar { height: 8px; border-radius: 4px; margin: 4px 0; }
.signal-label { display: inline-block; width: 90px; color: #8b949e; font-size: 0.85em; }
.badge {
    display: inline-block; padding: 2px 8px; border-radius: 10px;
    font-size: 0.75em; font-weight: 600; margin-left: 6px;
}
.badge-green { background: #1a3a2a; color: #3fb950; border: 1px solid #3fb950; }
.badge-blue  { background: #1a2a3a; color: #58a6ff; border: 1px solid #58a6ff; }
.badge-gold  { background: #3a2a1a; color: #d29922; border: 1px solid #d29922; }
.metric-card {
    background: #0d1117; padding: 16px; border-radius: 8px;
    border: 1px solid #21262d; text-align: center;
}
div[data-testid="metric-container"] { background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 12px; }
.stButton button {
    border-radius: 6px; font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# ── Background thread pool for async video processing ────────────────
# ---------------------------------------------------------------------------
_video_executor = ThreadPoolExecutor(max_workers=1)

# Initialise session-state keys for async video
for key in ("video_future", "video_result", "video_job_path", "video_started",
            "video_filename", "video_bytes_len", "video_task_id"):
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------------------------------------------------------------------
# ── SIDEBAR ──────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/security-shield.png", width=80)
    st.title("DeepGuard AI")
    st.write("🛡️ Next-Gen Media Authentication")
    st.markdown("---")

    st.info(f"""
    **v{settings.model_version} Accuracy Edition**
    - Face alignment
    - Dual-model ensemble
    - Test-time augmentation
    - DCT frequency analysis
    - Boundary artifact detection
    - Video support
    """)

    # ── Dashboard stats ──────────────────────────────────────────────
    st.markdown("### 📊 Dashboard")
    try:
        stats = get_stats()
        disk = get_disk_usage()
        cache_stats = get_cache_stats()

        col1, col2 = st.columns(2)
        col1.metric("Total Scans", stats["total_scans"])
        col2.metric("Today", stats["today"])
        col1.metric("Fake", stats["fake"])
        col2.metric("Real", stats["real"])
        if stats["videos"]:
            st.caption(f"🎬 {stats['videos']} video(s) analyzed")

        with st.expander("💾 Disk & Cache", expanded=False):
            st.markdown(f"**Scans:** {disk['scans_dir']}")
            st.markdown(f"**Database:** {disk['database']}")
            st.markdown(f"**Cached images:** {cache_stats['cached_images']}")
            st.markdown(f"**Total cache hits:** {cache_stats['total_cache_hits']}")
            if st.button("🧹 Clear Cache", type="secondary", use_container_width=True):
                n = clear_cache()
                st.toast(f"Cleared {n} cache entr{'y' if n == 1 else 'ies'}", icon="✅")
                st.rerun()
            if st.button("🧹 Cleanup Old Scans", type="secondary", use_container_width=True):
                n = cleanup_old_scans()
                st.toast(f"Removed {n} old scan record{'s' if n != 1 else ''}", icon="✅")
                st.rerun()
    except Exception as exc:
        st.caption(f"Stats unavailable: {exc}")

    # ── Footer ───────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(f"Model v{settings.model_version} · Max upload {settings.max_upload_size_mb} MB")

# ---------------------------------------------------------------------------
# ── HELPER FUNCTIONS ─────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def render_face_card(idx: int, res: Dict[str, Any]) -> None:
    """Render a single face result card."""
    box = res["box"]
    label = res["label"]
    confidence = res["confidence"]
    tier = res["tier"]
    signals = res.get("signals", {})
    tta_used = res.get("tta_used", False)
    aligned = res.get("aligned", False)
    per_model = res.get("per_model_scores", [])

    if label == "Inconclusive (Non-Biometric)":
        color = "#7f8c8d"
        details = (
            f"<p>Confidence: <strong>N/A</strong></p>"
            f"<p>Confidence Tier: ⚙️ <strong>{tier}</strong></p>"
            f"<p style='color:#e67e22;'>⚠️ <em>Non-human face structure detected.</em></p>"
        )
    else:
        color = "#e74c3c" if label == "Fake" else "#2ecc71"
        tier_map = {"Confident": "🟢", "Likely": "🟡", "Uncertain": "🔴"}
        tier_emoji = tier_map.get(tier, "⚪")
        badge_html = ""
        if tta_used or aligned:
            parts = []
            if tta_used:
                parts.append('<span class="badge badge-blue">TTA</span>')
            if aligned:
                parts.append('<span class="badge badge-green">Aligned</span>')
            badge_html = " ".join(parts)

        details = f"<p>AI Model Score: <strong>{signals.get('model', 0):.1f}%</strong></p>"

        if per_model:
            model_labels = settings.model_ids
            for i, sc in enumerate(per_model):
                short = os.path.basename(model_labels[i]) if i < len(model_labels) else f"model_{i}"
                details += f"<p style='font-size:0.8em;color:#8b949e;margin:0;'>{short}: {sc:.1f}%</p>"

        if any(signals.get(k, 0) > 0 for k in ("dct", "boundary", "noise", "color")):
            details += (
                f"<p style='font-size:0.85em; color:#8b949e;'>"
                f"DCT: {signals.get('dct', 0):.1f}% &nbsp;|&nbsp; "
                f"Boundary: {signals.get('boundary', 0):.1f}% &nbsp;|&nbsp; "
                f"Noise: {signals.get('noise', 0):.1f}% &nbsp;|&nbsp; "
                f"Color: {signals.get('color', 0):.1f}%"
                f"</p>"
            )
        if signals.get("disagreement", 0) > 5:
            details += f"<p style='font-size:0.8em;color:#d29922;'>⚠️ Model disagreement: {signals['disagreement']:.1f}%</p>"

        details += f"<p>Confidence Tier: {tier_emoji} <strong>{tier}</strong> {badge_html}</p>"

    st.markdown(f"""
    <div class="card">
        <h5>Face #{idx + 1}</h5>
        <p>Verdict: <strong style='color:{color}; font-size:1.15em;'>{label}</strong></p>
        {details}
        <small style='color:#888;'>Box: {box}</small>
    </div>
    """, unsafe_allow_html=True)


def validate_upload(file) -> Tuple[bool, str]:
    """Check file size and extension.  Returns (ok, error_message)."""
    if file is None:
        return False, "No file provided."
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in settings.allowed_image_extensions + settings.allowed_video_extensions:
        return False, f"Extension '{ext}' is not allowed.  Accepted: {', '.join(settings.allowed_image_extensions + settings.allowed_video_extensions)}"
    file.seek(0, os.SEEK_END)
    size = file.tell()
    file.seek(0)
    if size > settings.max_upload_size_mb * 1024 * 1024:
        return False, f"File is {size / 1024 / 1024:.1f} MB — exceeds the {settings.max_upload_size_mb} MB limit."
    return True, ""


def _display_video_results(result: Dict) -> None:
    """Render video analysis results (used by both sync and async paths)."""
    video_info = result.get("video_info", {})
    summary = result.get("summary", {})
    tracks = result.get("face_tracks", [])
    frame_paths = result.get("annotated_frame_paths", [])

    # ── Summary ─────────────────────────────────────────────────────
    st.markdown("### 📊 Video Analysis Summary")
    verdict = summary.get("verdict", "N/A")
    conf = summary.get("confidence", 0.0)
    tier = summary.get("tier", "N/A")
    v_color = "#e74c3c" if verdict == "Fake" else "#2ecc71"

    sum_cols = st.columns(5)
    sum_cols[0].metric("Verdict", verdict)
    sum_cols[1].metric("Confidence", f"{conf:.1f}%")
    sum_cols[2].metric("Tier", tier)
    sum_cols[3].metric("Faces Tracked", summary.get("total_tracked_faces", 0))
    sum_cols[4].metric("Frames Analyzed", summary.get("total_frames_analyzed", 0))

    st.markdown(f"""
    <div class="card">
        <small>
        FPS: {video_info.get('fps', 0):.0f} &nbsp;|&nbsp;
        Duration: {video_info.get('duration_s', 0):.1f}s &nbsp;|&nbsp;
        Total Frames: {video_info.get('total_frames', 0)}
        </small>
    </div>
    """, unsafe_allow_html=True)

    # ── Per-face tracks ─────────────────────────────────────────────
    if tracks:
        st.markdown("### 👤 Per-Face Tracking")
        for track in tracks:
            tid = track["id"]
            flabel = track.get("majority_label", "N/A")
            avg_sc = track.get("avg_model_score", 0.0)
            cnt = track.get("frame_count", 0)
            ffirst = track.get("first_frame", 0)
            flast = track.get("last_frame", 0)
            fcolor = "#e74c3c" if flabel == "Fake" else "#2ecc71"

            st.markdown(f"""
            <div class="card-compact">
                <strong>Track #{tid + 1}</strong> —
                <span style='color:{fcolor};'>{flabel}</span> ({avg_sc:.1f}%) |
                {cnt} frames | frames {ffirst}–{flast}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("No faces detected in any video frame.")

    # ── Sample annotated frames ─────────────────────────────────────
    if frame_paths:
        st.markdown("### 🖼️ Sample Annotated Frames")
        fcols = st.columns(min(5, len(frame_paths)))
        for i, fpath in enumerate(frame_paths):
            ci = i % len(fcols)
            with fcols[ci]:
                st.image(fpath, use_column_width=True)
                fn = os.path.basename(fpath).replace("frame_", "").replace(".jpg", "")
                st.caption(f"Frame {fn}")


def export_to_csv(results: List[Dict[str, Any]], labels: List[str]) -> str:
    """Return a CSV string of all face results."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Face #", "Label", "Confidence (%)", "Tier",
                      "Model Score", "DCT", "Boundary", "Noise", "Color",
                      "Disagreement", "TTA Used", "Aligned"])
    for i, r in enumerate(results):
        s = r.get("signals", {})
        writer.writerow([
            i + 1, r["label"], f"{r['confidence']:.1f}", r["tier"],
            f"{s.get('model', 0):.1f}", f"{s.get('dct', 0):.1f}",
            f"{s.get('boundary', 0):.1f}", f"{s.get('noise', 0):.1f}",
            f"{s.get('color', 0):.1f}", f"{s.get('disagreement', 0):.1f}",
            "Yes" if r.get("tta_used") else "No",
            "Yes" if r.get("aligned") else "No",
        ])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# ── TITLE BANNER ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
st.title("🛡️ AI-Powered Deepfake Detection System")
st.write("Verifying authenticity of digital media content.")

# ---------------------------------------------------------------------------
# ── TABS ─────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
tab_home, tab_upload, tab_compare, tab_history, tab_video, tab_api_playground, tab_education, tab_about = st.tabs([
    "🏠 Home", "📤 Upload", "⚖️ Compare", "📜 History", "🎬 Video",
    "🔌 API", "📘 Learn", "ℹ️ About",
])

# ======================================================================
# TAB 1 — HOME
# ======================================================================
with tab_home:
    st.markdown("""
    ### Welcome to the Deepfake Detection Hub
    In today's digital age, realistic synthetic faces generated by AI (GANs & Diffusion Models)
    are used to spread misinformation and commit fraud. This application provides a robust
    validation mechanism to authenticate digital media.

    #### Key Capabilities
    1. **Face-First Extraction** — Reduces false positives by only inspecting facial regions.
    2. **Multi-Signal Analysis** — Deep learning ensemble + DCT frequency + boundary artifact detection.
    3. **Face Alignment** — Normalizes pose before classification.
    4. **Test-Time Augmentation** — Averages predictions across flipped/rotated variants.
    5. **Video Support** — Frame sampling with cross-frame face tracking & temporal aggregation.

    #### Confidence Tiers
    - 🟢 **Confident** (≥80%) — High reliability
    - 🟡 **Likely** (65–79%) — Moderate reliability
    - 🔴 **Uncertain** (<65%) — Low reliability, exercise caution

    #### Quick-start
    Use the **📤 Upload** tab to analyze a single image, **⚖️ Compare** to evaluate two
    images side-by-side, or **🎬 Video** to process a video file.
    """)
    st.image("https://img.icons8.com/nolan/256/combo-chart.png", width=150)

# ======================================================================
# TAB 2 — UPLOAD & ANALYZE
# ======================================================================
with tab_upload:
    st.subheader("Upload Digital Media for Validation")

    uploaded_file = st.file_uploader(
        "Choose an image…",
        type=[e.lstrip(".") for e in settings.allowed_image_extensions],
    )

    if uploaded_file is not None:
        valid, err_msg = validate_upload(uploaded_file)
        if not valid:
            st.error(err_msg)
            st.stop()

        file_bytes = uploaded_file.read()
        file_size_mb = len(file_bytes) / 1024 / 1024
        file_path = os.path.join(SCANS_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(file_bytes)

        st.success(f"✅ Uploaded **{uploaded_file.name}** ({file_size_mb:.1f} MB)")

        col1, col2 = st.columns(2)
        with col1:
            st.write("#### Original Media")
            st.image(file_path, use_column_width=True)

        with col2:
            st.write("#### Analysis")
            if st.button("🔍 Run Deepfake Validation", type="primary", use_container_width=True):
                with st.spinner("Running detection pipeline…"):
                    progress_bar = st.progress(0, text="Loading model & detecting faces…")
                    try:
                        t0 = time.time()
                        progress_bar.progress(20, text="Analyzing image…")

                        # Unpack 5 return values (metadata is new)
                        annotated_img, face_count, results, quality_warnings, metadata = \
                            detect_faces_and_analyze(file_bytes)

                        elapsed = time.time() - t0
                        progress_bar.progress(100, text="Done!")
                        progress_bar.empty()

                        for warn in quality_warnings:
                            st.warning(warn)

                        # Metadata row
                        meta_cols = st.columns(3)
                        meta_cols[0].metric("Processing Time", f"{metadata['processing_time_ms']:.0f} ms")
                        meta_cols[1].metric("Model Version", metadata["model_version"])
                        meta_cols[2].metric("Cached", "✅ Yes" if metadata.get("cached") else "❌ No")

                        if face_count == 0:
                            st.warning("⚠️ No human faces detected! Bypassing deepfake analysis to prevent false positives.")
                            log_scan(uploaded_file.name, "No Face Detected", 0.0, 0, file_path,
                                     image_hash=metadata.get("image_hash"),
                                     model_version=metadata["model_version"],
                                     file_size_bytes=len(file_bytes),
                                     processing_time_ms=metadata["processing_time_ms"])
                        else:
                            st.success(f"✅ Detected **{face_count}** face(s) — multi-signal AI analysis complete!")

                            annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                            st.image(annotated_rgb, use_column_width=True,
                                     caption="🔴 Red = Fake  🟢 Green = Real  ⚫ Grey = Non-Biometric")

                            for idx, res in enumerate(results):
                                render_face_card(idx, res)

                            # Save annotated image
                            annotated_path = os.path.join(SCANS_DIR, "annotated_" + uploaded_file.name)
                            cv2.imwrite(annotated_path, annotated_img)

                            # Log to DB
                            primary_label = results[0]["label"]
                            primary_conf = results[0]["confidence"]
                            log_scan(
                                uploaded_file.name, primary_label, primary_conf,
                                face_count, annotated_path,
                                image_hash=metadata.get("image_hash"),
                                model_version=metadata["model_version"],
                                file_size_bytes=len(file_bytes),
                                processing_time_ms=metadata["processing_time_ms"],
                                signals=results,
                            )

                            # ── Export buttons ─────────────────────
                            st.markdown("---")
                            export_cols = st.columns(3)
                            csv_data = export_to_csv(results, [primary_label])
                            export_cols[0].download_button(
                                label="📥 Download CSV",
                                data=csv_data,
                                file_name=f"deepfake_report_{uploaded_file.name.rsplit('.', 1)[0]}.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )
                            json_data = json.dumps({
                                "file": uploaded_file.name,
                                "timestamp": datetime.now().isoformat(),
                                "model_version": metadata["model_version"],
                                "total_faces": face_count,
                                "quality_warnings": quality_warnings,
                                "results": results,
                            }, indent=2)
                            export_cols[1].download_button(
                                label="📥 Download JSON",
                                data=json_data,
                                file_name=f"deepfake_report_{uploaded_file.name.rsplit('.', 1)[0]}.json",
                                mime="application/json",
                                use_container_width=True,
                            )

                    except Exception as e:
                        progress_bar.empty()
                        st.error(f"Error executing analysis: {e}")
                        logger.exception("Analysis failed for %s", uploaded_file.name)

# ======================================================================
# TAB 3 — COMPARE (NEW)
# ======================================================================
with tab_compare:
    st.subheader("⚖️ Side-by-Side Comparison")
    st.markdown("Upload two images to compare their deepfake analysis results.")

    cmp_col1, cmp_col2 = st.columns(2)
    with cmp_col1:
        img_a = st.file_uploader("Image A", type=[e.lstrip(".") for e in settings.allowed_image_extensions], key="cmp_a")
    with cmp_col2:
        img_b = st.file_uploader("Image B", type=[e.lstrip(".") for e in settings.allowed_image_extensions], key="cmp_b")

    if img_a is not None and img_b is not None:
        # Show previews before analysis
        cmp_preview1, cmp_preview2 = st.columns(2)
        with cmp_preview1:
            st.image(img_a, use_column_width=True, caption=f"Image A: {img_a.name}")
        with cmp_preview2:
            st.image(img_b, use_column_width=True, caption=f"Image B: {img_b.name}")

        if st.button("🔍 Compare Both", type="primary", use_container_width=True):
            results_dict: Dict[str, Any] = {}
            for label, fobj in [("A", img_a), ("B", img_b)]:
                with st.spinner(f"Analyzing Image {label}…"):
                    try:
                        fb = fobj.read()
                        annotated_img, fc, res, qw, meta = detect_faces_and_analyze(fb)
                        annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                        results_dict[label] = {
                            "annotated": annotated_rgb,
                            "face_count": fc,
                            "results": res,
                            "quality_warnings": qw,
                            "metadata": meta,
                            "filename": fobj.name,
                        }
                    except Exception as e:
                        st.error(f"Image {label} failed: {e}")

            if results_dict:
                cmp_out1, cmp_out2 = st.columns(2)
                for idx, label in enumerate(["A", "B"]):
                    col = cmp_out1 if idx == 0 else cmp_out2
                    with col:
                        rd = results_dict.get(label)
                        if rd is None:
                            st.error(f"Image {label} could not be processed.")
                            continue
                        st.markdown(f"##### Image {label}: {rd['filename']}")
                        if rd.get("annotated") is not None:
                            st.image(rd["annotated"], use_column_width=True,
                                     caption="🔴 Red = Fake  🟢 Green = Real  ⚫ Grey = Non-Biometric")
                        for w in rd["quality_warnings"]:
                            st.warning(w, icon="⚠️")
                        if rd["face_count"] == 0:
                            st.warning("No faces detected.")
                        else:
                            st.success(f"{rd['face_count']} face(s)")
                            for fi, fr in enumerate(rd["results"]):
                                render_face_card(fi, fr)

# ======================================================================
# TAB 4 — HISTORY (enhanced)
# ======================================================================
with tab_history:
    st.subheader("📜 Detection History")

    # ── Filter bar ───────────────────────────────────────────────────
    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns([2, 1, 1, 1])
    with filter_col1:
        search_query = st.text_input("🔍 Search filename", placeholder="e.g. portrait…", label_visibility="collapsed")
    with filter_col2:
        label_options = ["All", "Fake", "Real", "No Face Detected"]
        label_filter = st.selectbox("Label", label_options, label_visibility="collapsed")
    with filter_col3:
        media_options = ["All", "image", "video"]
        media_filter = st.selectbox("Type", media_options, label_visibility="collapsed")
    with filter_col4:
        days_options = ["All time", "Today", "7 days", "30 days", "90 days"]
        days_map = {"All time": None, "Today": 1, "7 days": 7, "30 days": 30, "90 days": 90}
        days_choice = st.selectbox("Period", days_options, label_visibility="collapsed")

    match_count = count_scans(
        search=search_query or None,
        label_filter=label_filter if label_filter != "All" else None,
        media_type_filter=media_filter if media_filter != "All" else None,
        days_back=days_map[days_choice],
    )
    st.markdown(
        f"<small style='color:#888;'>{match_count} record(s) match</small>",
        unsafe_allow_html=True,
    )

    history = get_scan_history(
        limit=200,
        search=search_query or None,
        label_filter=label_filter if label_filter != "All" else None,
        media_type_filter=media_filter if media_filter != "All" else None,
        days_back=days_map[days_choice],
    )

    if not history:
        st.info("No scans match your filters.  Upload an image to get started!")
    else:
        for item in history:
            scan_id, filename, timestamp, label, confidence, face_count, img_path, \
                image_hash, model_version, file_size, proc_time, signals_json, media_type = item

            color = "red" if label == "Fake" else "green"
            icon = "🎬" if media_type == "video" else "🖼️"

            with st.container():
                col_exp, col_del = st.columns([10, 1])
                with col_exp:
                    with st.expander(f"{icon} **{filename}** — `{label}` ({confidence:.1f}%)  _{timestamp}_"):
                        detail_cols = st.columns(4)
                        detail_cols[0].metric("Confidence", f"{confidence:.1f}%")
                        detail_cols[1].metric("Faces", face_count)
                        detail_cols[2].metric("Model", model_version or "—")
                        detail_cols[3].metric("Time", f"{proc_time:.0f} ms" if proc_time else "—")

                        if signals_json:
                            try:
                                signals_data = json.loads(signals_json)
                                if isinstance(signals_data, list):
                                    for fi, fr in enumerate(signals_data):
                                        render_face_card(fi, fr)
                            except (json.JSONDecodeError, TypeError):
                                pass

                        if img_path and os.path.exists(img_path) and media_type == "image":
                            st.image(img_path, width=300)
                with col_del:
                    if st.button("🗑️", key=f"del_{scan_id}", help="Delete this record"):
                        delete_scan(scan_id)
                        st.toast(f"Deleted scan #{scan_id}", icon="🗑️")
                        st.rerun()

# ======================================================================
# TAB 5 — VIDEO ANALYSIS (async with background thread)
# ======================================================================
with tab_video:
    st.subheader("🎬 Video Deepfake Analysis")
    st.markdown("Upload a video to analyze faces across frames with temporal aggregation.")

    # ── Show cached results if available ────────────────────────────
    if st.session_state.video_result is not None:
        _display_video_results(st.session_state.video_result)
        if st.button("🔄 New Analysis", type="secondary", use_container_width=True):
            st.session_state.video_result = None
            st.session_state.video_future = None
            st.session_state.video_job_path = None
            st.rerun()
        st.markdown("---")

    # ── Poll background job ─────────────────────────────────────────
    # Check both ThreadPoolExecutor future AND Celery task ID
    _poll_future = st.session_state.video_future
    _poll_task_id = st.session_state.video_task_id if HAS_CELERY else None

    if _poll_future is not None or _poll_task_id is not None:
        result = None
        error = None

        # ── Celery task ─────────────────────────────────────────────
        if _poll_task_id is not None:
            try:
                async_result = AsyncResult(_poll_task_id, app=celery_app)
                if async_result.ready():
                    if async_result.successful():
                        result = async_result.get()
                    else:
                        error = str(async_result.result) or "Task failed"
            except Exception as exc:
                error = str(exc)

        # ── ThreadPoolExecutor future (fallback) ────────────────────
        elif _poll_future is not None:
            if _poll_future.done():
                try:
                    result = _poll_future.result()
                except Exception as exc:
                    error = str(exc)

        # ── Result ready? ───────────────────────────────────────────
        if result is not None:
            st.session_state.video_result = result
            st.session_state.video_future = None
            st.session_state.video_task_id = None
            # Log to DB
            summary = result.get("summary", {})
            log_scan(
                st.session_state.video_filename or "video",
                summary.get("verdict", "N/A"),
                summary.get("confidence", 0.0),
                summary.get("total_tracked_faces", 0), "",
                model_version=settings.model_version,
                file_size_bytes=st.session_state.video_bytes_len or 0,
                media_type="video",
            )
            logger.info("Async video job completed")
            st.rerun()

        elif error:
            st.session_state.video_future = None
            st.session_state.video_task_id = None
            st.error(f"Video analysis failed: {error}")

        else:
            # Still running — show progress
            elapsed = time.time() - (st.session_state.video_started or time.time())
            mode = "Celery worker" if _poll_task_id else "background thread"
            st.info(f"⏳ Processing video via {mode}... ({elapsed:.0f}s elapsed)")
            st.markdown("""
            <div class="card" style="text-align:center; padding:30px;">
                <p style="font-size:2em;">⏳</p>
                <p>Your video is being analyzed. This page auto-refreshes.</p>
                <small style="color:#8b949e;">Video processing runs in the background — you won't lose your place.</small>
            </div>
            """, unsafe_allow_html=True)
            time.sleep(2)
            st.rerun()
        st.stop()

    # ── Upload form ─────────────────────────────────────────────────
    video_file = st.file_uploader(
        "Choose a video…",
        type=[e.lstrip(".") for e in settings.allowed_video_extensions],
    )

    if video_file is not None:
        valid, err_msg = validate_upload(video_file)
        if not valid:
            st.error(err_msg)
            st.stop()

        video_bytes = video_file.read()
        video_path = os.path.join(SCANS_DIR, f"_{video_file.name}")
        with open(video_path, "wb") as f:
            f.write(video_bytes)

        st.success(f"✅ Uploaded **{video_file.name}** ({len(video_bytes) / 1024 / 1024:.1f} MB)")

        # ── Video player ────────────────────────────────────────────
        with open(video_path, "rb") as f:
            video_data = f.read()
        st.video(video_data)

        # ── Config ──────────────────────────────────────────────────
        col_rate, _ = st.columns([1, 2])
        with col_rate:
            sample_rate = st.number_input(
                "Frame sample rate (every Nth frame)",
                min_value=1, max_value=120,
                value=settings.video_default_sample_rate,
                help="Lower = more frames analyzed (slower but more accurate)",
            )

        # ── Async launch ────────────────────────────────────────────
        if st.button("🎬 Analyze Video", type="primary", use_container_width=True):
            if HAS_CELERY:
                # Submit to Celery worker (production)
                task = video_processing_task.delay(video_path, sample_rate)
                st.session_state.video_task_id = task.id
                st.session_state.video_future = None
                logger.info("Video job submitted to Celery — task_id=%s", task.id)
            else:
                # Fallback to ThreadPoolExecutor (dev / no Redis)
                def _run():
                    return process_video(video_path, sample_rate=sample_rate)
                st.session_state.video_future = _video_executor.submit(_run)
                st.session_state.video_task_id = None
            st.session_state.video_job_path = video_path
            st.session_state.video_started = time.time()
            st.session_state.video_result = None
            st.session_state.video_filename = video_file.name
            st.session_state.video_bytes_len = len(video_bytes)
            st.rerun()

# ======================================================================
# TAB 6 — API PLAYGROUND
# ======================================================================
with tab_api_playground:
    st.subheader("🔌 API Reference & Playground")

    base_url = "http://localhost:8000"

    st.markdown(f"""
    The FastAPI backend provides a REST interface for programmatic access.
    All endpoints are also documented interactively at
    **[{{base_url}}/docs]({base_url}/docs)** (Swagger UI).

    ---
    ### Endpoints
    """)

    endpoints = [
        ("POST", "/api/analyze", "Upload an image for deepfake analysis",
         """```bash
curl -X POST {base_url}/api/analyze \\
  -F "file=@portrait.jpg"
```"""),
        ("POST", "/api/analyze/video", "Upload a video for frame-by-frame analysis",
         """```bash
curl -X POST {base_url}/api/analyze/video \\
  -F "file=@video.mp4" \\
  -F "sample_rate=30"
```"""),
        ("GET", "/api/history", "Retrieve scan history (paginated)",
         """```bash
curl "{base_url}/api/history?limit=10&offset=0&label=Fake"
```"""),
        ("GET", "/api/stats", "Get aggregate dashboard statistics",
         f"""```bash
curl {base_url}/api/stats
```"""),
        ("GET", "/api/health", "Health check / model status",
         f"""```bash
curl {base_url}/api/health
```"""),
        ("GET", "/api/cache", "Image cache statistics",
         f"""```bash
curl {base_url}/api/cache
```"""),
        ("DELETE", "/api/cache", "Clear the image cache",
         f"""```bash
curl -X DELETE {base_url}/api/cache
```"""),
    ]

    for method, path, desc, example in endpoints:
        color = "#2ea043" if method == "GET" else "#d29922" if method == "POST" else "#e74c3c"
        with st.expander(f"**`{method}`** `{path}` — {desc}"):
            st.markdown(example.format(base_url=base_url))
            st.markdown(f"<small style='color:#8b949e;'>Full response schema available at <a href='{base_url}/docs' target='_blank'>{base_url}/docs</a></small>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ### 🧪 Interactive Tester

    Try the **/api/analyze** endpoint directly from this page.
    """)

    api_file = st.file_uploader(
        "Upload an image to test the API",
        type=[e.lstrip(".") for e in settings.allowed_image_extensions],
        key="api_test_upload",
    )

    if api_file is not None:
        if st.button("🚀 Send Test Request", type="primary"):
            import requests as _req
            try:
                files = {"file": (api_file.name, api_file.getvalue(), "image/jpeg")}
                resp = _req.post(f"{base_url}/api/analyze", files=files, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ API responded with {len(data.get('results', []))} face(s) detected")
                    st.json(data)
                else:
                    st.error(f"API returned HTTP {resp.status_code}")
                    st.json(resp.json())
            except ImportError:
                st.warning("`requests` library not installed — run `pip install requests` to use the interactive tester")
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.info(f"Make sure the API is running at {base_url}")

# ======================================================================
# TAB 7 — EDUCATIONAL
# ======================================================================
with tab_education:
    st.subheader("📘 Deepfake Education & Awareness")
    st.markdown("""
    ### What are Deepfakes?
    A deepfake is synthetic media in which a person in an existing image or video is replaced
    with someone else's likeness, leveraging **GANs** (Generative Adversarial Networks) or
    **Diffusion Models** to construct highly convincing fake media.

    ### Manual Red Flags
    * **Unnatural Blinking** — early deepfakes often failed at replicating natural blink patterns.
    * **Lighting / Shadow Anomalies** — shadows that don't match the light source.
    * **Audio-to-Lip Sync Mismatch** — speech audio misaligned with mouth movement.
    * **Flickering / Blur** — synthetic faces may flicker near the jawline or blur when turning.

    ### How This System Detects Them
    * **🧠 Dual-Model Ensemble** — ConvNeXt (CNN) + SigLIP2 (ViT) with different biases.
    * **🔄 Test-Time Augmentation** — flips, rotations, and brightness tweaks for robust consensus.
    * **📊 Frequency Analysis** — GAN-generated images have abnormal high-frequency distributions.
    * **🔲 Boundary Artifact Detection** — sharpness mismatch at the face-blend boundary.

    ### SDG Alignment
    This project supports **SDG 16 (Peace, Justice and Strong Institutions)** by providing
    accessible open-source tools to combat synthetic-media disinformation and digital fraud.
    """)

# ======================================================================
# TAB 7 — ABOUT (enhanced with config info)
# ======================================================================
with tab_about:
    st.subheader("ℹ️ About the Project")
    st.markdown("""
    * **Project**: AI-Powered Deepfake Detection System
    * **Author**: Syed Raiz Jamallulil
    * **Supervisor**: Ranjini A/P Shanmugam
    * **Institution**: Tunku Abdul Rahman University of Management and Technology
    * **Academic Year**: 2025/26

    ### Technical Stack
    * **Frontend**: Streamlit
    * **Face Detection**: MediaPipe BlazeFace (full-range + short-range)
    * **Face Alignment**: MediaPipe 478-point FaceMesh
    * **Deep Learning**: Hugging Face Transformers (ConvNeXt + SigLIP2)
    * **Computer Vision**: OpenCV
    * **Signal Analysis**: DCT frequency, Laplacian boundary detection, noise/color analysis
    * **Storage**: SQLite (v2 schema with per-face signals + cache)

    ### Configuration
    """)

    # Show key config in a readable table
    config_items = [
        ("Models", ", ".join(os.path.basename(m) for m in settings.model_ids)),
        ("Style Filter", os.path.basename(settings.style_model_id)),
        ("Model Version", settings.model_version),
        ("Confidence Tiers", f"≥{settings.confident_threshold:.0f}% Confident, ≥{settings.likely_threshold:.0f}% Likely"),
        ("TTA Range", f"{settings.tta_lower*100:.0f}% – {settings.tta_upper*100:.0f}%"),
        ("Fusion Weights", f"Model {settings.w_model:.0%}, DCT {settings.w_dct:.0%}, Boundary {settings.w_boundary:.0%}"),
        ("Max Upload", f"{settings.max_upload_size_mb} MB"),
        ("Scan Retention", f"{settings.max_scan_age_days} days"),
        ("Cache DB", os.path.basename(settings.cache_db_path)),
    ]
    for label, value in config_items:
        st.markdown(f"**{label}**: `{value}`")
