#!/usr/bin/env bash
# Cloud-agnostic GPU bootstrap script for RunPod Pods and GCP GPU VMs.
# Usage:
#   bash infra/bootstrap.sh                 # Standard: core + train + dev
#   bash infra/bootstrap.sh --with-serve    # Also install vLLM + OpenAI client
#   bash infra/bootstrap.sh --with-unsloth  # Also install Unsloth (CUDA)
set -euo pipefail

WITH_SERVE=false
WITH_UNSLOTH=false

for arg in "$@"; do
  case "$arg" in
    --with-serve) WITH_SERVE=true ;;
    --with-unsloth) WITH_UNSLOTH=true ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/6] Detecting cloud storage & cache paths ==="
if [ -d "/workspace" ] && [ -w "/workspace" ]; then
  CLOUD_ENV="runpod"
  DEFAULT_CACHE_ROOT="/workspace/.cache"
elif [ -d "/mnt/disks/data" ] && [ -w "/mnt/disks/data" ]; then
  CLOUD_ENV="gcp-persistent"
  DEFAULT_CACHE_ROOT="/mnt/disks/data/.cache"
else
  CLOUD_ENV="generic-linux"
  DEFAULT_CACHE_ROOT="$HOME/.cache"
fi

export HF_HOME="${HF_HOME:-$DEFAULT_CACHE_ROOT/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DEFAULT_CACHE_ROOT/uv}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
echo "Detected environment: $CLOUD_ENV"
echo "HF_HOME=$HF_HOME"
echo "UV_CACHE_DIR=$UV_CACHE_DIR"

echo "=== [2/6] Installing uv if missing ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo "=== [3/6] Syncing Python dependencies with uv ==="
EXTRAS=(--extra train --extra dev)
if [ "$WITH_SERVE" = true ]; then
  EXTRAS+=(--extra serve)
fi
uv sync "${EXTRAS[@]}"

if [ "$WITH_UNSLOTH" = true ]; then
  echo "Installing Unsloth into active uv environment..."
  uv pip install --no-deps unsloth unsloth_zoo
fi

echo "=== [4/6] Registering Jupyter kernel (llm-lab) for VS Code Remote-SSH ==="
uv run python -m ipykernel install --user --name llm-lab --display-name "Python (llm-lab)"

echo "=== [5/6] Loading .env and authenticating HF / W&B ==="
if [ -f "$REPO_ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
  if [ -n "${HF_TOKEN:-}" ] && [[ "$HF_TOKEN" != hf_xxx* ]]; then
    uv run huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true
  else
    echo "[WARN] HF_TOKEN not configured in .env (gated models like Gemma will require it)."
  fi
  if [ -n "${WANDB_API_KEY:-}" ] && [[ "$WANDB_API_KEY" != xxxx* ]]; then
    uv run wandb login --relogin "$WANDB_API_KEY" || true
  else
    echo "[WARN] WANDB_API_KEY not configured in .env (W&B logging will stay offline)."
  fi
else
  echo "[WARN] .env not found. Copy .env.example to .env and add HF_TOKEN / WANDB_API_KEY."
fi

echo "=== [6/6] Running GPU & stack health check ==="
uv run python - <<'PY'
import torch, transformers, peft, trl
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    dev = torch.cuda.get_device_properties(0)
    print(f"GPU 0: {dev.name} | VRAM: {dev.total_memory / 1024**3:.1f} GB | bf16: {torch.cuda.is_bf16_supported()}")
print(f"transformers: {transformers.__version__} | peft: {peft.__version__} | trl: {trl.__version__}")
PY

echo "=== Bootstrap complete! ==="
echo "Tip: Export HF_HOME in ~/.bashrc if you open new shells:"
echo "  echo 'export HF_HOME=\"$HF_HOME\"' >> ~/.bashrc"
