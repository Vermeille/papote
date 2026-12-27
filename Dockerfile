# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    PAPOTE_DATA_DIR=/data \
    PAPOTE_DTYPE=bf16 \
    PAPOTE_IDLE_UNLOAD_SECONDS=600 \
    PAPOTE_AUTOLOAD=0 \
    PAPOTE_ALLOW_PICKLE=0 \
    PAPOTE_MAX_UPLOAD_MB=2048 \
    PAPOTE_CPU_THREADS=4

WORKDIR /app

# Install CPU-only PyTorch (--index-url guarantees zero CUDA wheels) in its own cached layer
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.14,<3"

# Install lean Inspector runtime deps (no torchelie / trackio / torchvision)
RUN pip install --no-cache-dir \
        numpy \
        safetensors \
        "tokenizers>=0.20,<1" \
        ftfy \
        flask \
        flask-socketio \
        gunicorn \
        tqdm

# Copy application code and lightweight reference leaderboard JSON only (no weights or data assets)
COPY pyproject.toml ./
COPY papote ./papote
COPY model_specs ./model_specs
COPY benchmarks/reference_scores.json ./benchmarks/reference_scores.json

RUN pip install --no-cache-dir --no-deps . \
    && mkdir -p /data/weights /data/assets /data/generations

VOLUME ["/data"]
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=3)" || exit 1

# Single worker keeps model state & RAM strictly bounded; gthread keeps status/health/uploads responsive
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--worker-class", "gthread", "--threads", "8", "--timeout", "0", "--graceful-timeout", "30", "--access-logfile", "-", "papote.server:create_app()"]
