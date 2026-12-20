#!/usr/bin/env bash
set -euo pipefail

# STATUS: BETA — NOT BENCHMARK-TESTED YET (use scripts/start-1214-w4.sh for the latest benchmarked Wave 4 Base release)
# Wave 4 (Phases A-J, BETA) Live :8889/v1 SearchEvo / Parallel K=3 Verified Code / Grace CPU Sidecar Companion Launcher
# Exposes all opt-in virtual models (-searchevo, -code-fast, -r5, -best3, -best4, -deepconf,
# -adaptive pass-through, -auto, -tsi) + /health in front of dsfront (http://127.0.0.1:8888/v1)
# without ever touching default model hot-path traffic or rank-0 pinned RDMA/Engram big cores.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROXY_SCRIPT="${TSI_PROXY_SCRIPT:-$SCRIPT_DIR/tsi_harness/tsi_proxy.py}"

TSI_LISTEN="${TSI_LISTEN:-127.0.0.1:8889}"
TSI_UPSTREAM="${TSI_UPSTREAM:-http://127.0.0.1:8888/v1}"
TSI_PYTHON="${TSI_PYTHON:-python3}"
TSI_PARALLEL_CODE_K="${TSI_PARALLEL_CODE_K:-3}"
TSI_VERIFY_THINK_MATH="${TSI_VERIFY_THINK_MATH:-1}"
TSI_LOW_EFFORT="${TSI_LOW_EFFORT:-low}"
TSI_HIGH_EFFORT="${TSI_HIGH_EFFORT:-high}"
TSI_RESERVED_CORES="${TSI_RESERVED_CORES:-6}"

STATE_DIR="${TSI_STATE_DIR:-$HOME/ds1214/logs}"
mkdir -p "$STATE_DIR" 2>/dev/null || STATE_DIR="/tmp"
PID_FILE="${TSI_PID_FILE:-$STATE_DIR/tsi-companion.pid}"
LOG_FILE="${TSI_LOG_FILE:-$STATE_DIR/tsi-companion.log}"

resolve_key_file() {
  local cand
  for cand in "${DSGB10_KEY_FILE:-$HOME/.ds1214_token}" "$HOME/.ds1214_token" "$HOME/api-key"; do
    if [ -n "$cand" ] && [ -f "$cand" ] && [ -s "$cand" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

detect_cpus() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
  elif command -v getconf >/dev/null 2>&1; then
    getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4
  else
    echo 4
  fi
}

compute_cpu_workers() {
  local nproc_cnt spare cap req
  nproc_cnt="$(detect_cpus)"
  if [ "$nproc_cnt" -ge $((TSI_RESERVED_CORES + 4)) ]; then
    spare=$((nproc_cnt - TSI_RESERVED_CORES))
    cap=8
    if [ "$spare" -lt "$cap" ]; then
      cap="$spare"
    fi
  elif [ "$nproc_cnt" -ge 6 ]; then
    spare=$((nproc_cnt - 2))
    cap=4
    if [ "$spare" -lt "$cap" ]; then
      cap="$spare"
    fi
  else
    spare="$nproc_cnt"
    cap="$nproc_cnt"
  fi

  req="${TSI_CPU_WORKERS:-0}"
  if [ "$req" -le 0 ] 2>/dev/null; then
    req="$cap"
  fi
  if [ "$req" -gt "$spare" ]; then
    req="$spare"
  fi
  if [ "$req" -lt 1 ]; then
    req=1
  fi
  printf '%s\n' "$req"
}

resolve_affinity() {
  local nproc_cnt
  if [ -n "${TSI_CPU_AFFINITY:-}" ]; then
    printf '%s\n' "$TSI_CPU_AFFINITY"
    return 0
  fi
  nproc_cnt="$(detect_cpus)"
  # On 20-core Grace GB10 nodes, leave rank-0 pinned big cores (5-8 RDMA proxies, 9 Engram, 15 engine main) untouched.
  if [ "$nproc_cnt" -eq 20 ] && command -v taskset >/dev/null 2>&1; then
    printf '%s\n' "0-4,10-14,16-19"
    return 0
  fi
  return 1
}

build_cmd() {
  local cpu_workers key_file
  cpu_workers="$(compute_cpu_workers)"
  CMD=()
  if affinity="$(resolve_affinity)"; then
    CMD+=(taskset -c "$affinity")
  fi
  CMD+=(
    "$TSI_PYTHON" "$PROXY_SCRIPT"
    --listen "$TSI_LISTEN"
    --upstream "$TSI_UPSTREAM"
    --low-effort "$TSI_LOW_EFFORT"
    --high-effort "$TSI_HIGH_EFFORT"
    --verify-code
    --parallel-code-k "$TSI_PARALLEL_CODE_K"
    --cpu-workers "$cpu_workers"
  )
  if [ "$TSI_VERIFY_THINK_MATH" = "1" ]; then
    CMD+=(--verify-think-math)
  fi
  if key_file="$(resolve_key_file)"; then
    CMD+=(--api-key-file "$key_file")
  fi
  if [ -n "${TSI_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    local extra=( $TSI_EXTRA_ARGS )
    CMD+=("${extra[@]}")
  fi
}

is_running() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

health_url() {
  local host_port="$TSI_LISTEN"
  local host="${host_port%:*}"
  local port="${host_port##*:}"
  if [ "$host" = "0.0.0.0" ] || [ "$host" = "::" ] || [ "$host" = "[::]" ]; then
    host="127.0.0.1"
  fi
  printf 'http://%s:%s/health\n' "$host" "$port"
}

check_health() {
  local url
  url="$(health_url)"
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "$url" 2>/dev/null
  else
    "$TSI_PYTHON" -c "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=2).read().decode())" "$url" 2>/dev/null
  fi
}

cmd_start() {
  if [ ! -f "$PROXY_SCRIPT" ]; then
    echo "error: tsi_proxy.py not found at $PROXY_SCRIPT" >&2
    exit 1
  fi
  if is_running; then
    echo "tsi-companion already running (pid $(cat "$PID_FILE")) on http://${TSI_LISTEN}/v1"
    return 0
  fi
  build_cmd
  nohup "${CMD[@]}" >>"$LOG_FILE" 2>&1 &
  local pid=$!
  echo "$pid" >"$PID_FILE"

  local i
  for i in $(seq 1 40); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: tsi-companion exited early; tail $LOG_FILE:" >&2
      tail -n 20 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE"
      exit 1
    fi
    if check_health >/dev/null 2>&1; then
      echo "tsi-companion started (pid $pid) -> http://${TSI_LISTEN}/v1 (upstream: ${TSI_UPSTREAM})"
      echo "  virtual models : -searchevo -code-fast -r5 -best3 -best4 -deepconf -adaptive -auto -tsi"
      echo "  health         : $(health_url)"
      echo "  log            : $LOG_FILE"
      return 0
    fi
    sleep 0.25
  done
  echo "error: tsi-companion did not become healthy within 10s (pid $pid); check $LOG_FILE" >&2
  exit 1
}

cmd_stop() {
  if ! is_running; then
    rm -f "$PID_FILE"
    echo "tsi-companion is not running"
    return 0
  fi
  local pid
  pid="$(cat "$PID_FILE")"
  kill -TERM "$pid" 2>/dev/null || true
  local i
  for i in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "tsi-companion stopped (pid $pid)"
      return 0
    fi
    sleep 0.25
  done
  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "tsi-companion force-stopped (pid $pid)"
}

cmd_status() {
  if is_running; then
    local pid health_json
    pid="$(cat "$PID_FILE")"
    echo "tsi-companion: running (pid $pid, listen http://${TSI_LISTEN}/v1, upstream ${TSI_UPSTREAM})"
    if health_json="$(check_health)"; then
      echo "health: $health_json"
      return 0
    else
      echo "health: UNREACHABLE ($(health_url))" >&2
      return 1
    fi
  else
    echo "tsi-companion: stopped"
    return 3
  fi
}

cmd_run() {
  if [ ! -f "$PROXY_SCRIPT" ]; then
    echo "error: tsi_proxy.py not found at $PROXY_SCRIPT" >&2
    exit 1
  fi
  build_cmd
  exec "${CMD[@]}"
}

case "${1:-start}" in
  start)   cmd_start ;;
  stop)    cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status)  cmd_status ;;
  run)     cmd_run ;;
  *)
    echo "Usage: $0 {start|stop|status|restart|run}" >&2
    exit 2
    ;;
esac
