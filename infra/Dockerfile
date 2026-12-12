# Portable CUDA + PyTorch + uv base image for RunPod Custom Templates or GCP Container VMs.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/workspace/.cache/huggingface \
    UV_CACHE_DIR=/workspace/.cache/uv \
    PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl vim tmux htop nvtop openssh-client \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /workspace/llm-lab
COPY pyproject.toml README.md ./
COPY src ./src

RUN uv sync --extra train --extra dev

CMD ["sleep", "infinity"]
