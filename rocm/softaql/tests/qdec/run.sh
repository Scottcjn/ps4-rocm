#!/usr/bin/env bash
# Run qdec on the PS4 Pro, one step per process, stopping at the first failure
# or the first new GPU-trouble line in the kernel log (pattern from
# ../q40/run-q40.sh).
#
#   ./run.sh info                      tensor table + hyperparameters (no GPU)
#   ./run.sh cpu [N]                   CPU reference decode (no GPU)
#   ./run.sh selftest                  every kernel alone on the GPU vs CPU
#   ./run.sh nop [N] [SYNC_EVERY]      launch overhead / queue probe
#   ./run.sh check [N]                 CPU and GPU side by side, N tokens
#   ./run.sh gen [N]                   GPU decode, N tokens
#   ./run.sh ladder                    the README test order, in sequence
#   ./run.sh raw ARGS...               ./qdec ARGS... with the same wrapper
#
# Environment: MODEL (GGUF path), TOKENS (comma-separated prompt token ids from
# llama-tokenize), TIMEOUT (seconds per step, default 1800), QDEC_ARGS (extra
# arguments, e.g. "--sync token").
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

HIP_PREFIX=${HIP_PREFIX:-"$HOME/rocm-hip"}
HSA_PREFIX=${HSA_PREFIX:-"$HOME/rocm-softaql-uswc"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
LOG_DIR=${LOG_DIR:-"$PWD/logs"}
MODEL=${MODEL:-}
TOKENS=${TOKENS:-}
TIMEOUT=${TIMEOUT:-1800}
read -r -a extra_args <<<"${QDEC_ARGS:-}"
mkdir -p "$LOG_DIR"

kernel_log() {
  journalctl -k -b --no-pager 2>/dev/null || dmesg 2>/dev/null || true
}
trouble_count() {
  kernel_log | grep -v 'UFW BLOCK' | \
    grep -ciE 'ring .*timeout|kfd.*(hang|reset|timeout)|preemption time out|Resetting wave|Failed to (evict|quiesce|recover)' || true
}
mem_line() {
  awk '/^MemFree:|^MemAvailable:|^Cached:/ { printf "%s %d MiB  ", $1, $2 / 1024 }' /proc/meminfo
  printf '\n'
}
need_model() {
  [[ -n "$MODEL" && -r "$MODEL" ]] || { printf '%s\n' 'run.sh: set MODEL=/path/to/model.gguf' >&2; exit 2; }
}
need_tokens() {
  [[ "$TOKENS" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    printf '%s\n' 'run.sh: set TOKENS=1,2,3 (prompt token ids from llama-tokenize)' >&2; exit 2; }
}

export LD_LIBRARY_PATH="$HIP_PREFIX/lib:$HSA_PREFIX/lib:$ARCH_ROCM/lib:$ARCH_ROCM/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# run_step NAME uses_gpu ARGS...
run_step() {
  local name=$1 uses_gpu=$2
  shift 2
  local log="$LOG_DIR/$name.log" before after line_before rc
  [[ -x ./qdec ]] || { printf '%s\n' 'qdec is missing; run ./build.sh first' >&2; exit 1; }
  before=$(trouble_count)
  line_before=$(kernel_log | wc -l)
  printf '== %s gpu-trouble before=%s  ' "$name" "$before"
  mem_line
  if [[ $uses_gpu -eq 1 ]]; then
    env HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0 HSAKMT_PS4_USWC=1 \
      timeout -k 5 "$TIMEOUT" ./qdec "$@" "${extra_args[@]}" >"$log" 2>&1
  else
    timeout -k 5 "$TIMEOUT" ./qdec "$@" "${extra_args[@]}" >"$log" 2>&1
  fi
  rc=$?
  after=$(trouble_count)
  printf '== %s rc=%d gpu-trouble after=%s log=%s  ' "$name" "$rc" "$after" "$log"
  mem_line
  # The per-step lines are long; show the head and the result part.
  if [[ $(wc -l <"$log") -gt 120 ]]; then
    head -n 30 "$log"; printf '%s\n' '   [...]'; tail -n 80 "$log"
  else
    cat "$log"
  fi
  printf '%s\n' '-- new kernel lines:'
  kernel_log | tail -n +$((line_before + 1)) | tail -n 30
  if [[ $rc -ne 0 || "$after" -ne "$before" ]]; then
    [[ $rc -eq 124 ]] && printf '%s\n' 'run.sh: rc 124 = watchdog or timeout: the log names the last stage' >&2
    printf 'run.sh: STOP at %s\n' "$name" >&2
    exit 1
  fi
  if pgrep -a -f '/qdec( |$)' 2>/dev/null; then
    printf '%s\n' 'run.sh: qdec survived its timeout' >&2
    exit 1
  fi
}

mode=${1:-}
[[ $# -gt 0 ]] && shift
case "$mode" in
  info)     need_model; run_step info 0 "$MODEL" --info ;;
  cpu)      need_model; need_tokens; run_step "cpu-n${1:-8}" 0 "$MODEL" --tokens "$TOKENS" -n "${1:-8}" --cpu ;;
  selftest) run_step selftest 1 --selftest ;;
  nop)      run_step "nop-${1:-64}-${2:-0}" 1 --nop-bench "${1:-64}" --nop-sync-every "${2:-0}" ;;
  check)    need_model; need_tokens; run_step "check-n${1:-1}" 1 "$MODEL" --tokens "$TOKENS" -n "${1:-1}" --check ;;
  gen)      need_model; need_tokens; run_step "gen-n${1:-64}" 1 "$MODEL" --tokens "$TOKENS" -n "${1:-64}" ;;
  raw)      run_step raw 1 "$@" ;;
  ladder)
    need_model; need_tokens
    run_step info 0 "$MODEL" --info
    run_step cpu-n8 0 "$MODEL" --tokens "$TOKENS" -n 8 --cpu
    run_step selftest 1 --selftest
    run_step nop-64-0 1 --nop-bench 64 --nop-sync-every 0
    run_step check-n1 1 "$MODEL" --tokens "$TOKENS" -n 1 --check
    run_step check-n16 1 "$MODEL" --tokens "$TOKENS" -n 16 --check
    run_step check-n64 1 "$MODEL" --tokens "$TOKENS" -n 64 --check
    run_step gen-n64 1 "$MODEL" --tokens "$TOKENS" -n 64
    ;;
  *)
    sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2 ;;
esac
printf '%s\n' 'run.sh: PASS'
