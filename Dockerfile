# Stage 1: Build React frontend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python FastAPI + Cellpose-SAM + Hybrid ML backend
FROM python:3.12-slim-bookworm
WORKDIR /app

# Default to CPU-only PyTorch wheels to avoid ~3-4 GB CUDA bloat on CPU hosts;
# pass --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 for GPU builds.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# System libraries for OpenCV & scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY requirements-web.txt ./
RUN uv pip install --system --no-cache --index-url "${TORCH_INDEX}" torch torchvision \
    && uv pip install --system --no-cache -r requirements-web.txt

COPY backend/ ./backend/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Non-root UID 1000 user with writable HOME (compatible with Hugging Face Spaces & standard containers)
RUN useradd -m -u 1000 user \
    && mkdir -p /app/data /app/.cache/cellpose /app/.cache/torch \
    && chown -R user:user /app/data /app/.cache

USER user
ENV HOME=/home/user
ENV OOCYTELAB_DATA_DIR=/app/data
ENV CELLPOSE_LOCAL_MODELS_PATH=/app/.cache/cellpose
ENV TORCH_HOME=/app/.cache/torch
ENV OOCYTELAB_IMPORT_ROOTS=/app/data
ENV PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
