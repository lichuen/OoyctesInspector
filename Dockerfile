# Stage 1: Build React frontend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python FastAPI + Cellpose-SAM + Hybrid ML backend
FROM python:3.12-slim
WORKDIR /app

# System libraries for OpenCV & scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY requirements-web.txt ./
RUN uv pip install --system --no-cache -r requirements-web.txt

COPY backend/ ./backend/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Writable directories for projects, global ML model, and cached Cellpose/torch weights
RUN mkdir -p /app/data /app/.cache/cellpose /app/.cache/torch && chmod -R 777 /app/data /app/.cache
ENV OOCYTELAB_DATA_DIR=/app/data
ENV CELLPOSE_LOCAL_MODELS_PATH=/app/.cache/cellpose
ENV TORCH_HOME=/app/.cache/torch
ENV PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
