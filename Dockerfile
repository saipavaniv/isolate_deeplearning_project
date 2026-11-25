# Isolate production image. Multi-arch: linux/amd64 and linux/arm64 (Oracle Ampere). CPU only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics YOLO_OFFLINE=1 MPLCONFIGDIR=/tmp/matplotlib TORCH_HOME=/tmp/torch

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/isolate
COPY requirements-server.txt .
# CPU-only PyTorch first (the default PyPI build for x86 pulls ~2 GB of CUDA libraries we do not need)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
    || pip install torch==2.15.0 torchvision==0.29.2
RUN pip install -r requirements-server.txt

COPY app ./app
COPY ml ./ml
COPY runs ./runs
# pristine copy of the models: Kubernetes seeds the runs volume from here on first start
RUN cp -a runs /srv/isolate/runs-baked \
    && python -c "import sys; sys.path.insert(0,'ml'); import colony_count, kb_measure, kb_reasoning; print('imports ok')"

RUN useradd --system --uid 10001 --home-dir /srv/isolate isolate \
    && mkdir -p data && chown -R isolate:isolate data runs
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1
CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header", "--timeout-graceful-shutdown", "20"]
