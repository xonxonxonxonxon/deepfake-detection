---
title: DeepGuard AI — Deepfake Detection
emoji: 🛡️
colorFrom: indigo
colorTo: red
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# 🛡️ AI-Powered Deepfake Detection System

Detects deepfakes in images and videos using a multi-stage face-first validation pipeline.

**Author:** Syed Raiz Jamallulil — TAR UMT Final Year Project

## Features
- **Upload & Analyze** — single image deepfake detection with signal breakdown
- **Compare** — side-by-side analysis of two images
- **Video Analysis** — frame-by-frame processing with face tracking
- **History** — searchable, filterable scan log with per-face signals
- **REST API** — programmatic access via `/api/analyze`

## Tech Stack
Streamlit · PyTorch · OpenCV · MediaPipe · Hugging Face Transformers · FastAPI · SQLite
