#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SIM_PYTHON="${BOMBU_SIM_PYTHON:-$PROJECT_DIR/.client-venv311/bin/python}"
MODEL_HOST="${BOMB_SERVER_HOST:-127.0.0.1}"
MODEL_PORT="${BOMB_SERVER_PORT:-6008}"
SIM_HOST="${BOMBU_SIM_HOST:-127.0.0.1}"
SIM_PORT="${BOMBU_SIM_PORT:-8765}"
CLIENT_HOST="${BOMB_CLIENT_HOST:-127.0.0.1}"
CLIENT_PORT="${BOMB_CLIENT_PORT:-7864}"
DASHBOARD_HOST="${BOMBU_DASHBOARD_HOST:-127.0.0.1}"
DASHBOARD_PORT="${BOMBU_DASHBOARD_PORT:-8766}"
STARTUP_TIMEOUT="${BOMBU_MODEL_STARTUP_TIMEOUT:-300}"
SIM_STARTUP_TIMEOUT="${BOMBU_SIM_STARTUP_TIMEOUT:-30}"
CLIENT_STARTUP_TIMEOUT="${BOMBU_CLIENT_STARTUP_TIMEOUT:-180}"
DASHBOARD_STARTUP_TIMEOUT="${BOMBU_DASHBOARD_STARTUP_TIMEOUT:-30}"
RUNTIME_LOG_DIR="$PROJECT_DIR/runtime/logs"
MODEL_LOG="$RUNTIME_LOG_DIR/qwen-server.log"
SIM_LOG="$RUNTIME_LOG_DIR/sim-viewer.log"
CLIENT_LOG="$RUNTIME_LOG_DIR/qwen-client.log"
DASHBOARD_LOG="$RUNTIME_LOG_DIR/combined-dashboard.log"
WATCHDOG_LOG="$RUNTIME_LOG_DIR/stack-watchdog.log"
MODEL_PID=""
MODEL_PGID=""
SIM_PID=""
SIM_PGID=""
CLIENT_PID=""
CLIENT_PGID=""
DASHBOARD_PID=""
DASHBOARD_PGID=""
WAIT_PID=""
MODEL_GPU_PIDS=()
MODEL_GPU_MEMORY_BEFORE=""
STACK_START_TICKS="$(awk '{print $22}' "/proc/$$/stat")"

MODEL_CHECK_HOST="$MODEL_HOST"
if [[ "$MODEL_CHECK_HOST" == "0.0.0.0" || "$MODEL_CHECK_HOST" == "::" ]]; then
  MODEL_CHECK_HOST="127.0.0.1"
fi
SIM_BROWSER_HOST="$SIM_HOST"
if [[ "$SIM_BROWSER_HOST" == "0.0.0.0" || "$SIM_BROWSER_HOST" == "::" ]]; then
  SIM_BROWSER_HOST="127.0.0.1"
fi
CLIENT_BROWSER_HOST="$CLIENT_HOST"
if [[ "$CLIENT_BROWSER_HOST" == "0.0.0.0" || "$CLIENT_BROWSER_HOST" == "::" ]]; then
  CLIENT_BROWSER_HOST="127.0.0.1"
fi
DASHBOARD_BROWSER_HOST="$DASHBOARD_HOST"
if [[ "$DASHBOARD_BROWSER_HOST" == "0.0.0.0" || "$DASHBOARD_BROWSER_HOST" == "::" ]]; then
  DASHBOARD_BROWSER_HOST="127.0.0.1"
fi

MODEL_HEALTH_URL="${BOMBU_QWEN_HEALTH_URL:-http://$MODEL_CHECK_HOST:$MODEL_PORT/health}"
QWEN_URL="${BOMBU_QWEN_URL:-ws://$MODEL_CHECK_HOST:$MODEL_PORT/ws}"
SIM_URL="http://$SIM_BROWSER_HOST:$SIM_PORT"
CLIENT_URL="http://$CLIENT_BROWSER_HOST:$CLIENT_PORT"
DASHBOARD_URL="http://$DASHBOARD_BROWSER_HOST:$DASHBOARD_PORT"

usage() {
  echo "Usage: ./scripts/run_local_stack.sh [--no-browser]"
  echo "Starts Qwen inference, the inference UI, simulation, and their combined dashboard."
  echo "Ctrl+C stops only services started by this script and releases their GPU memory."
}

for argument in "$@"; do
  case "$argument" in
    --no-browser)
      export BOMBU_STACK_NO_BROWSER=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $argument" >&2
      usage >&2
      exit 2
      ;;
  esac
done

model_status() {
  curl -fsS --max-time 3 "$MODEL_HEALTH_URL" 2>/dev/null || true
}

model_ready() {
  [[ "$(model_status)" == *'"status":"ok"'* ]]
}

simulation_ready() {
  curl -fsS --max-time 3 "$SIM_URL/api/config" >/dev/null 2>&1
}

client_ready() {
  curl -fsS --max-time 3 "$CLIENT_URL/" >/dev/null 2>&1
}

dashboard_ready() {
  curl -fsS --max-time 3 "$DASHBOARD_URL/api/config" >/dev/null 2>&1
}

open_dashboard_page() {
  if [[ "${BOMBU_STACK_NO_BROWSER:-0}" == "1" ]]; then
    return
  fi
  "$SIM_PYTHON" -m webbrowser "$DASHBOARD_URL" >/dev/null 2>&1 || true
}

interruptible_sleep() {
  local duration="$1"
  sleep "$duration" &
  WAIT_PID=$!
  wait "$WAIT_PID" 2>/dev/null || true
  WAIT_PID=""
}

wait_for_service() {
  local label="$1"
  local timeout="$2"
  local process_id="$3"
  local readiness_function="$4"
  local log_path="$5"
  for ((elapsed = 0; elapsed < timeout; elapsed++)); do
    if "$readiness_function"; then
      return 0
    fi
    if [[ -n "$process_id" ]] && ! kill -0 "$process_id" 2>/dev/null; then
      echo "[stack] ${label}启动失败，最近日志：" >&2
      tail -n 40 "$log_path" >&2 || true
      return 1
    fi
    if (( elapsed % 10 == 0 )); then
      echo "[stack] 等待${label}... ${elapsed}s/${timeout}s"
    fi
    interruptible_sleep 1
  done
  echo "[stack] 等待${label}超时 (${timeout}s)，最近日志：" >&2
  tail -n 40 "$log_path" >&2 || true
  return 1
}

start_watchdog() {
  local label="$1"
  local group_id="$2"
  setsid "$SIM_PYTHON" "$SCRIPT_DIR/stack_cleanup_watchdog.py" \
    --parent-pid "$$" \
    --parent-start "$STACK_START_TICKS" \
    --process-group "$group_id" \
    --label "$label" >>"$WATCHDOG_LOG" 2>&1 &
}

capture_model_gpu_processes() {
  local gpu_pid process_group
  MODEL_GPU_PIDS=()
  if ! command -v nvidia-smi >/dev/null 2>&1 || [[ -z "$MODEL_PGID" ]]; then
    return
  fi
  MODEL_GPU_MEMORY_BEFORE="$(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | head -n 1 | tr -d ' '
  )"
  while IFS= read -r gpu_pid; do
    gpu_pid="${gpu_pid// /}"
    if [[ ! "$gpu_pid" =~ ^[0-9]+$ ]]; then
      continue
    fi
    process_group="$(ps -o pgid= -p "$gpu_pid" 2>/dev/null | tr -d ' ')"
    if [[ "$process_group" == "$MODEL_PGID" ]]; then
      MODEL_GPU_PIDS+=("$gpu_pid")
    fi
  done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
}

wait_for_model_vram_release() {
  local active_pids gpu_pid still_active memory_after released
  if ! command -v nvidia-smi >/dev/null 2>&1 || (( ${#MODEL_GPU_PIDS[@]} == 0 )); then
    return
  fi

  still_active=1
  for _ in {1..150}; do
    active_pids="$(
      nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
        | tr -d ' ' || true
    )"
    still_active=0
    for gpu_pid in "${MODEL_GPU_PIDS[@]}"; do
      if [[ $'\n'"$active_pids"$'\n' == *$'\n'"$gpu_pid"$'\n'* ]]; then
        still_active=1
        break
      fi
    done
    if (( still_active == 0 )); then
      break
    fi
    sleep 0.1
  done

  memory_after="$(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | head -n 1 | tr -d ' '
  )"
  if (( still_active != 0 )); then
    echo "[stack] 警告：模型 CUDA PID 仍可见：${MODEL_GPU_PIDS[*]}" >&2
    return
  fi
  if [[ "$MODEL_GPU_MEMORY_BEFORE" =~ ^[0-9]+$ && "$memory_after" =~ ^[0-9]+$ ]]; then
    released=$((MODEL_GPU_MEMORY_BEFORE - memory_after))
    if (( released < 0 )); then
      released=0
    fi
    echo "[stack] 模型 CUDA 进程已退出；GPU 显存 ${MODEL_GPU_MEMORY_BEFORE} → ${memory_after} MiB（释放约 ${released} MiB）。"
  else
    echo "[stack] 模型 CUDA 进程已退出，显存已交还驱动。"
  fi
}

process_group_alive() {
  local group_id="$1"
  [[ -n "$group_id" ]] || return 1
  ps -eo pgid=,stat= | awk -v target="$group_id" '
    $1 == target && $2 !~ /^Z/ { found = 1 }
    END { exit(found ? 0 : 1) }
  '
}

terminate_owned_group() {
  local label="$1"
  local process_id="$2"
  local group_id="$3"
  if [[ -z "$process_id" || -z "$group_id" ]] || ! process_group_alive "$group_id"; then
    return
  fi

  echo "[stack] 正在关闭本次启动的${label}进程组 (PGID $group_id)..."
  kill -TERM -- "-$group_id" 2>/dev/null || true
  for _ in {1..50}; do
    if ! process_group_alive "$group_id"; then
      break
    fi
    sleep 0.1
  done
  if process_group_alive "$group_id"; then
    echo "[stack] ${label}进程组未及时退出，执行强制清理。" >&2
    kill -KILL -- "-$group_id" 2>/dev/null || true
  fi
  wait "$process_id" 2>/dev/null || true
}

cleanup() {
  local exit_code="${1:-$?}"
  trap - EXIT INT TERM
  if [[ -n "$WAIT_PID" ]] && kill -0 "$WAIT_PID" 2>/dev/null; then
    kill -TERM "$WAIT_PID" 2>/dev/null || true
    wait "$WAIT_PID" 2>/dev/null || true
    WAIT_PID=""
  fi
  if [[ -n "$MODEL_PID" && ${#MODEL_GPU_PIDS[@]} -eq 0 ]]; then
    capture_model_gpu_processes
  fi
  if [[ -n "$DASHBOARD_PID" || -n "$SIM_PID" || -n "$CLIENT_PID" || -n "$MODEL_PID" ]]; then
    echo
  fi
  terminate_owned_group "统一工作台" "$DASHBOARD_PID" "$DASHBOARD_PGID"
  terminate_owned_group "仿真" "$SIM_PID" "$SIM_PGID"
  terminate_owned_group "推理网页" "$CLIENT_PID" "$CLIENT_PGID"
  terminate_owned_group " Qwen" "$MODEL_PID" "$MODEL_PGID"
  wait_for_model_vram_release
  exit "$exit_code"
}

trap 'cleanup $?' EXIT
trap 'cleanup 130' INT
trap 'cleanup 143' TERM

if [[ ! -x "$SIM_PYTHON" ]]; then
  echo "Missing simulation Python environment: $SIM_PYTHON" >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required to check local service health." >&2
  exit 1
fi
if ! command -v setsid >/dev/null 2>&1; then
  echo "setsid is required to isolate and clean up child process groups." >&2
  exit 1
fi
if ! [[ "$STARTUP_TIMEOUT" =~ ^[0-9]+$ ]] || (( STARTUP_TIMEOUT < 1 )); then
  echo "BOMBU_MODEL_STARTUP_TIMEOUT must be a positive integer." >&2
  exit 2
fi
if ! [[ "$SIM_STARTUP_TIMEOUT" =~ ^[0-9]+$ ]] || (( SIM_STARTUP_TIMEOUT < 1 )); then
  echo "BOMBU_SIM_STARTUP_TIMEOUT must be a positive integer." >&2
  exit 2
fi
if ! [[ "$CLIENT_STARTUP_TIMEOUT" =~ ^[0-9]+$ ]] || (( CLIENT_STARTUP_TIMEOUT < 1 )); then
  echo "BOMBU_CLIENT_STARTUP_TIMEOUT must be a positive integer." >&2
  exit 2
fi
if ! [[ "$DASHBOARD_STARTUP_TIMEOUT" =~ ^[0-9]+$ ]] || (( DASHBOARD_STARTUP_TIMEOUT < 1 )); then
  echo "BOMBU_DASHBOARD_STARTUP_TIMEOUT must be a positive integer." >&2
  exit 2
fi
mkdir -p "$RUNTIME_LOG_DIR"

if model_ready; then
  echo "[stack] Qwen 服务已就绪，复用 $MODEL_HEALTH_URL"
  echo "[stack] 该模型不是本脚本启动的，Ctrl+C 不会关闭它，其显存也会保留。"
else
  CURRENT_STATUS="$(model_status)"
  if [[ -n "$CURRENT_STATUS" ]]; then
    echo "[stack] 检测到正在加载的 Qwen 服务，等待其就绪..."
  else
    echo "[stack] 启动 Qwen3-VL 推理服务，日志: $MODEL_LOG"
    setsid "$SCRIPT_DIR/run_local_server.sh" >>"$MODEL_LOG" 2>&1 &
    MODEL_PID=$!
    MODEL_PGID=$MODEL_PID
    start_watchdog "Qwen" "$MODEL_PGID"
  fi

  READY=0
  for ((elapsed = 0; elapsed < STARTUP_TIMEOUT; elapsed++)); do
    if model_ready; then
      READY=1
      break
    fi
    if [[ -n "$MODEL_PID" ]] && ! kill -0 "$MODEL_PID" 2>/dev/null; then
      echo "[stack] Qwen 服务启动失败，最近日志：" >&2
      tail -n 40 "$MODEL_LOG" >&2 || true
      exit 1
    fi
    if (( elapsed % 5 == 0 )); then
      echo "[stack] 等待模型加载... ${elapsed}s/${STARTUP_TIMEOUT}s"
    fi
    interruptible_sleep 1
  done

  if (( READY == 0 )); then
    echo "[stack] 等待 Qwen 服务超时 (${STARTUP_TIMEOUT}s)。" >&2
    if [[ -f "$MODEL_LOG" ]]; then
      tail -n 40 "$MODEL_LOG" >&2 || true
    fi
    exit 1
  fi
  echo "[stack] Qwen 服务已就绪。"
fi
if [[ -n "$MODEL_PID" ]]; then
  capture_model_gpu_processes
fi

export BOMBU_QWEN_URL="$QWEN_URL"
export BOMBU_QWEN_HEALTH_URL="$MODEL_HEALTH_URL"
export BOMB_SERVER_URL="$QWEN_URL"
export BOMB_CLIENT_HOST="$CLIENT_HOST"
export BOMB_CLIENT_PORT="$CLIENT_PORT"
export BOMBU_CLIENT_URL="$CLIENT_URL"
export BOMBU_SIM_URL="$SIM_URL"
export BOMBU_DASHBOARD_HOST="$DASHBOARD_HOST"
export BOMBU_DASHBOARD_PORT="$DASHBOARD_PORT"
export BOMBU_DECISION_STATE_PATH="${BOMBU_DECISION_STATE_PATH:-$PROJECT_DIR/sim/bombu_decision_state.json}"

if client_ready; then
  echo "[stack] 推理网页已运行，复用 $CLIENT_URL"
else
  echo "[stack] 启动推理网页: $CLIENT_URL，日志: $CLIENT_LOG"
  setsid "$SCRIPT_DIR/run_local_client.sh" >>"$CLIENT_LOG" 2>&1 &
  CLIENT_PID=$!
  CLIENT_PGID=$CLIENT_PID
  start_watchdog "推理网页" "$CLIENT_PGID"
  wait_for_service "推理网页" "$CLIENT_STARTUP_TIMEOUT" "$CLIENT_PID" client_ready "$CLIENT_LOG"
fi

if simulation_ready; then
  echo "[stack] 仿真页面已运行，复用 $SIM_URL"
else
  echo "[stack] 启动仿真页面: $SIM_URL，日志: $SIM_LOG"
  BOMBU_SIM_NO_BROWSER=1 setsid "$SCRIPT_DIR/run_local_sim.sh" >>"$SIM_LOG" 2>&1 &
  SIM_PID=$!
  SIM_PGID=$SIM_PID
  start_watchdog "仿真" "$SIM_PGID"
  wait_for_service "仿真页面" "$SIM_STARTUP_TIMEOUT" "$SIM_PID" simulation_ready "$SIM_LOG"
fi

if dashboard_ready; then
  echo "[stack] 统一工作台已运行，复用 $DASHBOARD_URL"
else
  echo "[stack] 启动统一工作台: $DASHBOARD_URL，日志: $DASHBOARD_LOG"
  BOMBU_DASHBOARD_NO_BROWSER=1 setsid "$SCRIPT_DIR/run_local_dashboard.sh" >>"$DASHBOARD_LOG" 2>&1 &
  DASHBOARD_PID=$!
  DASHBOARD_PGID=$DASHBOARD_PID
  start_watchdog "统一工作台" "$DASHBOARD_PGID"
  wait_for_service "统一工作台" "$DASHBOARD_STARTUP_TIMEOUT" "$DASHBOARD_PID" dashboard_ready "$DASHBOARD_LOG"
fi

echo "[stack] 推理与仿真统一页面已就绪: $DASHBOARD_URL"
echo "[stack] 按 Ctrl+C 关闭本脚本启动的服务，并停止受管 Qwen CUDA 进程以释放显存。"
open_dashboard_page

while process_group_alive "$MODEL_PGID" \
  || process_group_alive "$CLIENT_PGID" \
  || process_group_alive "$SIM_PGID" \
  || process_group_alive "$DASHBOARD_PGID"; do
  interruptible_sleep 1
done
