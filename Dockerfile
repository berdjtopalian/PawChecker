# ── Stage 1: base image ───────────────────────────────────────────────────────
# Using slim Python image to keep size reasonable
FROM python:3.11-slim

# Prevents Python from writing .pyc files and buffers stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── System deps (Pillow needs libjpeg, libpng) ────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg-dev \
        libpng-dev \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python deps first (layer-cached unless requirements.txt changes) ──
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────────────────
COPY main.py .

# ── Model file (optional at build time — can be mounted at runtime) ───────────
# COPY best_effnetb4.pth .   ← uncomment if you want to bake the model in

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Run ───────────────────────────────────────────────────────────────────────
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
