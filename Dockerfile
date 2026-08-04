# ==============================================================================
# TCR-Epitope Prediction Pipeline - Docker Image
# ==============================================================================
# Multi-stage build for a reproducible bioinformatics environment.
#
# Build:  docker build -t ktao87/tcr-epitope-predict:latest .
# Run:    docker run -v $(pwd)/data:/app/data ktao87/tcr-epitope-predict:latest tcr-predict run-all
# GPU:    docker run --gpus all -v $(pwd)/data:/app/data ktao87/tcr-epitope-predict:latest tcr-predict embed
# ==============================================================================

FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    default-jre-headless \
    git \
    wget \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install Nextflow
RUN curl -s https://get.nextflow.io | bash && \
    mv nextflow /usr/local/bin/

WORKDIR /app

# ---- Python dependencies (cached layer) ----
FROM base AS deps

COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir ".[dev]" 2>/dev/null || true

# Install additional bioinformatics tools
RUN pip install --no-cache-dir \
    stitchr \
    fair-esm \
    pyro-ppl \
    tcrdist3 \
    pwseqdist

# ---- Application ----
FROM deps AS app

# Copy project files
COPY . .

# Install the package
RUN pip install --no-cache-dir -e .

# Create data directories
RUN mkdir -p data/raw data/processed data/results results

# Default entrypoint
ENTRYPOINT ["tcr-predict"]
CMD ["--help"]

# ---- Metadata ----
LABEL maintainer="Kuiting Tao <kuiting.tao@gmail.com>"
LABEL description="Reproducible TCR-epitope binding prediction pipeline"
LABEL version="0.1.0"
