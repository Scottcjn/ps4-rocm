#!/usr/bin/env bash
# softaql safety ladder: ringfull -> chain -> sigchurn -> (evict, only with EVICT=1).
# Every step runs twice, first without and then with HSAKMT_PS4_USWC=1, each in its own
# process under `timeout -k 5`, with HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0.  The ladder stops at
# the first failing step or the first new GPU-trouble line in the kernel log.
#
#   HSA_PREFIX      ROCr install to run against (default $HOME/rocm-softaql-uswc)
#   EVICT=1         also run the eviction step (off by default)
#   EVICT_ARGS      extra options for ./evict (default: none = its conservative defaults)
#   EVICT_TIMEOUT   seconds allowed for one evict run (default 180)
#   SPIN_ITERS      xorshift rounds for the slow ringfull variant (default 20000; aim for
#                   about 200 us per kernel, the test prints the measured us/dispatch)
#   WATCHDOG_MS     if set, exported as HSA_SOFTAQL_WATCHDOG (off by default); a watchdog
#                   report in a log stops the ladder
#   LOG_DIR         where logs go (default ./logs)
#   ALLOW_NO_KLOG=1 run even if the kernel log cannot be read (trouble lines then go unseen)
#   Arguments: step names to run instead of the full ladder (see `steps` below).
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

HSA_PREFIX=${HSA_PREFIX:-"$HOME/rocm-softaql-uswc"}
LOG_DIR=${LOG_DIR:-"$PWD/logs"}
SPIN_ITERS=${SPIN_ITERS:-20000}
EVICT_TIMEOUT=${EVICT_TIMEOUT:-180}
mkdir -p "$LOG_DIR"

kernel_log() {
  journalctl -k -b --no-pager 2>/dev/null || dmesg 2>/dev/null || true
}
# Same expression as tests/hip-clr/run.sh, plus GPU VM/page faults.
trouble_count() {
  kernel_log | grep -v 'UFW BLOCK' | \
    grep -ciE 'ring .*timeout|kfd.*(hang|reset|timeout)|preemption time out|Resetting wave|Failed to (evict|quiesce|recover)|vm_fault|VM fault|page fault' || true
}
gtt_used_mib() {
  local f
  for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [[ -r "$f" ]] && { echo $(( $(cat "$f") / 1048576 )); return; }
  done
  echo '?'
}

# name | timeout seconds | command
steps=(
  "ringfull|120|./ringfull --rounds 3"
  "ringfull-slow|300|./ringfull --spin-iters $SPIN_ITERS"
  "chain|120|./chain"
  "chain-batch|120|./chain --batch 50"
  "sigchurn|300|./sigchurn"
  "sigchurn-burst|300|./sigchurn --pool 8 --burst-max 7"
)
if [[ "${EVICT:-0}" == 1 ]]; then
  steps+=("evict|$EVICT_TIMEOUT|./evict ${EVICT_ARGS:-}")
fi

if [[ $# -gt 0 ]]; then
  selected=()
  for want in "$@"; do
    found=0
    for step in "${steps[@]}"; do
      [[ "${step%%|*}" == "$want" ]] && { selected+=("$step"); found=1; }
    done
    if [[ $found -eq 0 ]]; then
      printf 'run.sh: unknown step %s (evict needs EVICT=1). Steps:' "$want" >&2
      for step in "${steps[@]}"; do printf ' %s' "${step%%|*}" >&2; done
      printf '\n' >&2
      exit 64
    fi
  done
  steps=("${selected[@]}")
fi

for exe in ringfull chain sigchurn evict; do
  [[ -x "./$exe" ]] || { printf 'run.sh: ./%s is missing; run ./build.sh first\n' "$exe" >&2; exit 1; }
done
[[ -s kernels.co ]] || { printf 'run.sh: kernels.co is missing; run ./build.sh first\n' >&2; exit 1; }
[[ -e "$HSA_PREFIX/lib/libhsa-runtime64.so" ]] || {
  printf 'run.sh: no libhsa-runtime64.so under %s\n' "$HSA_PREFIX" >&2; exit 1; }
if [[ $(kernel_log | wc -l) -eq 0 && "${ALLOW_NO_KLOG:-0}" != 1 ]]; then
  printf 'run.sh: cannot read the kernel log, so new GPU-trouble lines would go unseen.\n' >&2
  printf 'run.sh: fix journalctl/dmesg access or set ALLOW_NO_KLOG=1.\n' >&2
  exit 1
fi

export LD_LIBRARY_PATH="$HSA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
printf 'run.sh: HSA_PREFIX=%s EVICT=%s WATCHDOG_MS=%s gpu-trouble lines at start=%s gtt_used=%s MiB\n' \
  "$HSA_PREFIX" "${EVICT:-0}" "${WATCHDOG_MS:-unset}" "$(trouble_count)" "$(gtt_used_mib)"

stop() {
  printf 'run.sh: STOP at %s: %s\n' "$1" "$2" >&2
  printf 'run.sh: FAIL\n' >&2
  exit 1
}

for step in "${steps[@]}"; do
  IFS='|' read -r name limit command <<<"$step"
  exe=${command%% *}; exe=${exe#./}
  for mode in plain uswc; do
    label="$name-$mode"
    log="$LOG_DIR/$label.log"
    env_args=(-u HSAKMT_PS4_USWC -u HSA_SOFTAQL_WATCHDOG HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0)
    [[ $mode == uswc ]] && env_args+=(HSAKMT_PS4_USWC=1)
    [[ -n "${WATCHDOG_MS:-}" ]] && env_args+=(HSA_SOFTAQL_WATCHDOG="$WATCHDOG_MS")
    before=$(trouble_count)
    line_before=$(kernel_log | wc -l)
    gtt_before=$(gtt_used_mib)
    # $command is a fixed word list from the table above (plus EVICT_ARGS); split on spaces.
    # shellcheck disable=SC2086
    env "${env_args[@]}" timeout -k 5 "$limit" $command >"$log" 2>&1
    rc=$?
    after=$(trouble_count)
    printf '== %s rc=%d gpu-trouble before=%s after=%s gtt_used %s -> %s MiB log=%s\n' \
      "$label" "$rc" "$before" "$after" "$gtt_before" "$(gtt_used_mib)" "$log"
    cat "$log"
    printf '%s\n' '-- new kernel lines:'
    kernel_log | tail -n +$((line_before + 1)) | tail -n 30
    sleep 1
    if pgrep -x "$exe" >/dev/null 2>&1; then
      stop "$label" "a $exe process survived its timeout (do not start anything else on the GPU)"
    fi
    [[ "$after" == "$before" ]] || stop "$label" "new GPU-trouble kernel lines ($before -> $after)"
    [[ $rc -eq 124 || $rc -eq 137 ]] && stop "$label" "timed out after $limit s (rc=$rc)"
    [[ $rc -eq 0 ]] || stop "$label" "exit status $rc"
    grep -q 'softaql: queue error' "$log" && stop "$label" "softaql queue error in the log"
    grep -q 'softaql: watchdog:' "$log" && stop "$label" "softaql watchdog reported a stalled queue"
    grep -q "^RESULT $exe PASS\$" "$log" || stop "$label" "no 'RESULT $exe PASS' line"
  done
done
printf 'run.sh: PASS (%s steps, each plain and USWC)\n' "${#steps[@]}"
