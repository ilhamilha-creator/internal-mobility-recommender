# syntax=docker/dockerfile:1
# All-in-one image for Hugging Face Spaces (Docker SDK):
# builds the React SPA, installs the Python API deps (CPU torch),
# bundles trained artifacts + processed data, serves everything on $PORT.

# ---------- Stage 1: frontend build ----------
FROM node:20-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---------- Stage 2: Python API + static SPA ----------
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch (much smaller than CUDA build)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Runtime deps only (no mlflow/weasyprint/matplotlib/faiss — not needed to serve)
RUN pip install --no-cache-dir \
    numpy pandas scipy scikit-learn \
    fastapi "uvicorn[standard]" pydantic PyYAML httpx

COPY src ./src
COPY config ./config
COPY artifacts ./artifacts
COPY data ./data
COPY experiments ./experiments
COPY --from=web /web/dist ./web/dist

# HF Spaces injects $PORT; default 8000 for local docker runs
ENV API_PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
