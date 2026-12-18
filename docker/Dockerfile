# Newton and its dependencies from PyPI; run.sh puts the local clone first on PYTHONPATH.

FROM --platform=linux/amd64 python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "newton[examples]" "viser==1.0.26"

ENV WARP_CACHE_PATH=/warp-cache
RUN mkdir -p /warp-cache

EXPOSE 8080

WORKDIR /workspace

RUN pip install --no-cache-dir pytest

RUN pip install --no-cache-dir polyscope

# Plotting
RUN pip install --no-cache-dir matplotlib
