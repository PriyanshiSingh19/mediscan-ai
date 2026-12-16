# ---------- stage 1: export ONNX models (PyTorch lives only here) ----------
FROM python:3.12-slim AS export
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements.txt requirements-export.txt ./
RUN pip install -r requirements.txt -r requirements-export.txt
COPY app ./app
COPY scripts ./scripts
COPY samples ./samples
RUN python scripts/export_onnx.py

# ---------- stage 2: slim serving image (onnxruntime + numpy, no torch) ----------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000 MEDISCAN_BACKEND=onnx
RUN useradd --create-home --uid 1000 app
ENV HOME=/home/app
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY --chown=app:app app ./app
COPY --chown=app:app frontend ./frontend
COPY --chown=app:app samples ./samples
COPY --chown=app:app --from=export /build/models ./models
RUN mkdir -p /srv/data && chown app:app /srv/data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/v1/ready', timeout=4)"

# One worker: each process holds ~150 MB of weights; concurrency inside the process is bounded by a semaphore.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers"]
