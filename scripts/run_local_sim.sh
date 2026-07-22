#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SIM_PYTHON="${BOMBU_SIM_PYTHON:-$PROJECT_DIR/.client-venv311/bin/python}"
QWEN_URL="${BOMBU_QWEN_URL:-ws://127.0.0.1:6008/ws}"
HEALTH_URL="${BOMBU_QWEN_HEALTH_URL:-http://127.0.0.1:6008/health}"

if [[ ! -x "$SIM_PYTHON" ]]; then
  echo "Missing simulation Python environment: $SIM_PYTHON" >&2
  exit 1
fi

if [[ ! -d "$PROJECT_DIR/sim/robot_viewer/dist" ]]; then
  echo "Missing viewer build. Run: cd sim/robot_viewer && pnpm install && pnpm build" >&2
  exit 1
fi

MODEL_HEALTH="$(curl -fsS --max-time 5 "$HEALTH_URL" 2>/dev/null || true)"
if [[ "$MODEL_HEALTH" != *'"status":"ok"'* ]]; then
  echo "Qwen service is not ready at $HEALTH_URL" >&2
  echo "Start it first with: ./scripts/run_local_server.sh" >&2
  exit 2
fi

export BOMBU_QWEN_URL="$QWEN_URL"
export BOMBU_DECISION_STATE_PATH="${BOMBU_DECISION_STATE_PATH:-$PROJECT_DIR/sim/bombu_decision_state.json}"

ARGS=(
  "$PROJECT_DIR/sim/robot_viewer_server.py"
  --host "${BOMBU_SIM_HOST:-127.0.0.1}"
  --port "${BOMBU_SIM_PORT:-8765}"
  --qwen-url "$QWEN_URL"
)
if [[ "${BOMBU_SIM_NO_BROWSER:-0}" == "1" ]]; then
  ARGS+=(--no-browser)
fi

exec "$SIM_PYTHON" "${ARGS[@]}"
