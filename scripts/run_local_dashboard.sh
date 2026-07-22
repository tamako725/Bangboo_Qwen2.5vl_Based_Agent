#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
DASHBOARD_PYTHON="${BOMBU_DASHBOARD_PYTHON:-$PROJECT_DIR/.client-venv311/bin/python}"

if [[ ! -x "$DASHBOARD_PYTHON" ]]; then
  echo "Missing dashboard Python environment: $DASHBOARD_PYTHON" >&2
  exit 1
fi

ARGS=(
  "$PROJECT_DIR/sim/dashboard_server.py"
  --host "${BOMBU_DASHBOARD_HOST:-127.0.0.1}"
  --port "${BOMBU_DASHBOARD_PORT:-8766}"
  --model-health-url "${BOMBU_QWEN_HEALTH_URL:-http://127.0.0.1:6008/health}"
  --client-url "${BOMBU_CLIENT_URL:-http://127.0.0.1:7864}"
  --simulation-url "${BOMBU_SIM_URL:-http://127.0.0.1:8765}"
)
if [[ "${BOMBU_DASHBOARD_NO_BROWSER:-0}" == "1" ]]; then
  ARGS+=(--no-browser)
fi

exec "$DASHBOARD_PYTHON" "${ARGS[@]}"
