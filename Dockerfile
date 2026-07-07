# =============================================================================
# Dockerfile — Multi-stage build for DeepGuard AI Deepfake Detection
#
# Build:
#   docker build -t deepguard .
#
# Run (Streamlit UI):
#   docker run -p 8501:8501 deepguard
#
# Run (API only):
#   docker run -p 8000:8000 deepguard uvicorn api:app --host 0.0.0.0 --port 8000
#
# Run with docker-compose (both services):
#   docker-compose up
# =============================================================================

# ── Stage 1: System deps ───────────────────────────────────────────────────
FROM python:3.13-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgles2-mesa \
    libegl1 \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Python dependencies ────────────────────────────────────────────
FROM base AS deps

WORKDIR /app
COPY requirements.txt ./

# Install all Python packages (cache this layer for faster rebuilds)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 3: Runtime ───────────────────────────────────────────────────────
FROM deps AS runtime

WORKDIR /app

# Copy application code
COPY . .

# Create directories needed at runtime
RUN mkdir -p static/scans logs

# ── Ports ──────────────────────────────────────────────────────────────────
EXPOSE 8501       # Streamlit UI
EXPOSE 8000       # FastAPI

# ── Default: Streamlit ────────────────────────────────────────────────────
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV DF_LOG_LEVEL=INFO

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]

# ── Health check ──────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
