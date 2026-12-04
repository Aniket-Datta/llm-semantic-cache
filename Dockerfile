# syntax=docker/dockerfile:1

# ---- Base ------------------------------------------------------------------
# Slim Python 3.11 keeps the image small; sentence-transformers + torch are the
# heavy bits, so we install a CPU-only torch explicitly to avoid the ~2 GB
# default CUDA wheel.
FROM python:3.11-slim

# Keep Python output unbuffered and skip .pyc files in the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Bake the embedding model into a known cache dir so container start is
    # fast and fully offline (no Hugging Face download at runtime).
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Install CPU-only torch FIRST (separate layer) so the giant wheel is cached
# independently of the rest of the requirements.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Then the remaining dependencies. requirements.txt pulls torch transitively,
# but pip sees it is already satisfied and keeps the CPU build above.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model at build time into HF_HOME. This step needs
# network, so it must run BEFORE the offline env vars below.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Now force fully-offline model loading at runtime. The weights are already
# baked into HF_HOME above, but newer sentence-transformers still probes the
# Hub for extra metadata (chat templates, tree listings) on load; without this
# an offline/air-gapped container would hang on DNS-retry backoff at startup.
# Set AFTER the download so the build step itself can still reach the Hub.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Application code (copied last so code changes don't bust the dependency /
# model layers above).
COPY app/ ./app/

EXPOSE 8000

# GEMINI_API_KEY is provided at runtime, e.g.
#   docker run --env-file .env -p 8000:8000 llm-semantic-cache
# It is never baked into the image.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
