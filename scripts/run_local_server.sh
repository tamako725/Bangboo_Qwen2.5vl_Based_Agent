#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SERVER_PYTHON="$PROJECT_DIR/.server-venv311/bin/python"
MODEL_PATH="${BOMB_MODEL_PATH:-$PROJECT_DIR/models/Qwen3-VL-4B-Instruct-FP8}"
MIN_FREE_GPU_MIB="${BOMB_MIN_FREE_GPU_MIB:-11000}"

if [[ ! -x "$SERVER_PYTHON" ]]; then
  echo "Missing server environment: $SERVER_PYTHON" >&2
  exit 1
fi

if [[ ! -f "$MODEL_PATH/model.safetensors.index.json" ]]; then
  echo "Missing local model: $MODEL_PATH" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_GPU_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if (( FREE_GPU_MIB < MIN_FREE_GPU_MIB )); then
    echo "Insufficient free GPU memory: ${FREE_GPU_MIB} MiB; need ${MIN_FREE_GPU_MIB} MiB." >&2
    echo "Wait for other GPU jobs to finish, or set BOMB_MIN_FREE_GPU_MIB=0 to override." >&2
    exit 2
  fi
fi

export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# FlashInfer's sampling kernels are JIT-compiled with nvcc. The local runtime
# only ships CUDA libraries, so use vLLM's built-in PyTorch sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export BOMB_MAX_MODEL_LEN="${BOMB_MAX_MODEL_LEN:-8192}"
export BOMB_GPU_MEMORY_UTILIZATION="${BOMB_GPU_MEMORY_UTILIZATION:-0.68}"
export BOMB_SWAP_SPACE_GB="${BOMB_SWAP_SPACE_GB:-4}"
export BOMB_MM_CACHE_GB="${BOMB_MM_CACHE_GB:-0.5}"
export BOMB_DTYPE="${BOMB_DTYPE:-bfloat16}"

exec "$SERVER_PYTHON" "$PROJECT_DIR/server/bomb_server.py" \
  --model-path "$MODEL_PATH" \
  --host "${BOMB_SERVER_HOST:-127.0.0.1}" \
  --port "${BOMB_SERVER_PORT:-6008}"
