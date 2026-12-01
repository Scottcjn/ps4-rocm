#!/usr/bin/env bash
# Run each HIP gate with a hard timeout and record kernel trouble deltas.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

HIP_PREFIX=${HIP_PREFIX:-"$HOME/rocm-hip"}
HSA_PREFIX=${HSA_PREFIX:-"$HOME/rocm-softaql"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
LOG_DIR=${LOG_DIR:-"$PWD/logs"}
mkdir -p "$LOG_DIR"

kernel_log() {
  journalctl -k -b --no-pager 2>/dev/null || dmesg 2>/dev/null || true
}
trouble_count() {
  kernel_log | grep -v 'UFW BLOCK' | \
    grep -ciE 'ring .*timeout|kfd.*(hang|reset|timeout)|preemption time out|Resetting wave|Failed to (evict|quiesce|recover)' || true
}

export LD_LIBRARY_PATH="$HIP_PREFIX/lib:$HSA_PREFIX/lib:$ARCH_ROCM/lib:$ARCH_ROCM/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ $# -eq 0 ]]; then
  tests=(hello vadd memset:d8 memset:d32 memset:async memset:d2d memset:odd)
else
  tests=("$@")
fi
overall=0
for test_name in "${tests[@]}"; do
  # "memset:d8" runs ./memset d8 (one case per process).
  exe=${test_name%%:*}; arg=
  [[ "$test_name" == *:* ]] && arg=${test_name#*:}
  if [[ "$exe" != hello && "$exe" != vadd && "$exe" != memset ]]; then
    printf 'unknown test: %s (expected hello, vadd or memset:<case>)\n' "$test_name" >&2
    overall=1
    continue
  fi
  if [[ ! -x "./$exe" ]]; then
    printf '%s is missing; run ./build.sh first\n' "$test_name" >&2
    overall=1
    continue
  fi
  log="$LOG_DIR/${test_name//:/-}.log"
  before=$(trouble_count)
  line_before=$(kernel_log | wc -l)
  env HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0 \
    timeout -k 5 60 "./$exe" ${arg:+"$arg"} >"$log" 2>&1
  rc=$?
  after=$(trouble_count)
  printf '== %s rc=%d gpu-trouble before=%s after=%s log=%s\n' \
    "$test_name" "$rc" "$before" "$after" "$log"
  cat "$log"
  printf '%s\n' '-- new kernel lines:'
  kernel_log | tail -n +$((line_before + 1)) | tail -n 30
  if [[ $rc -ne 0 || "$after" -ne "$before" ]]; then
    overall=1
  fi
done

sleep 2
if pgrep -a -f '/(hello|vadd|memset)( |$)' 2>/dev/null; then
  printf '%s\n' 'hip-test/run.sh: a test process survived its timeout' >&2
  overall=1
fi
if [[ $overall -eq 0 ]]; then
  printf '%s\n' 'hip-test/run.sh: PASS'
else
  printf '%s\n' 'hip-test/run.sh: FAIL' >&2
fi
exit "$overall"
