#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
CLIENT_PYTHON="$PROJECT_DIR/.client-venv311/bin/python"

if [[ ! -x "$CLIENT_PYTHON" ]]; then
  echo "Missing client environment: $CLIENT_PYTHON" >&2
  exit 1
fi

export BOMB_SERVER_URL="${BOMB_SERVER_URL:-ws://127.0.0.1:6008/ws}"
export BOMB_CLIENT_HOST="${BOMB_CLIENT_HOST:-127.0.0.1}"
export BOMB_CLIENT_PORT="${BOMB_CLIENT_PORT:-7864}"
export BOMB_TACTILE_ENABLED="${BOMB_TACTILE_ENABLED:-0}"
export BOMBU_DECISION_STATE_PATH="${BOMBU_DECISION_STATE_PATH:-$PROJECT_DIR/sim/bombu_decision_state.json}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

DEFAULT_YOLO_MODEL="$PROJECT_DIR/client/model_cache/yolov8n.pt"
SIBLING_YOLO_MODEL="$PROJECT_DIR/../Bangboo_Rule_Based_Agent/yolov8n.pt"
if [[ -z "${BOMB_YOLO_MODEL_PATH:-}" ]]; then
  if [[ -f "$DEFAULT_YOLO_MODEL" ]]; then
    export BOMB_YOLO_MODEL_PATH="$DEFAULT_YOLO_MODEL"
  elif [[ -f "$SIBLING_YOLO_MODEL" ]]; then
    export BOMB_YOLO_MODEL_PATH="$SIBLING_YOLO_MODEL"
  else
    echo "Missing YOLO weight: $DEFAULT_YOLO_MODEL" >&2
    echo "Set BOMB_YOLO_MODEL_PATH to an existing yolov8n.pt file." >&2
    exit 1
  fi
fi
if [[ ! -f "$BOMB_YOLO_MODEL_PATH" ]]; then
  echo "BOMB_YOLO_MODEL_PATH does not exist: $BOMB_YOLO_MODEL_PATH" >&2
  exit 1
fi

exec "$CLIENT_PYTHON" "$PROJECT_DIR/client/bomb_client.py"
