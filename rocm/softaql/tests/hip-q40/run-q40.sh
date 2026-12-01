#!/usr/bin/env bash
# Run one kernel/shape per process, stopping immediately on failure or GPU trouble.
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

[[ -x ./q40mv ]] || { printf '%s\n' 'q40mv is missing; run ./build.sh first' >&2; exit 1; }
export LD_LIBRARY_PATH="$HIP_PREFIX/lib:$HSA_PREFIX/lib:$ARCH_ROCM/lib:$ARCH_ROCM/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Start with the smallest allocation and the simplest kernel.  The 219 MiB LM
# head is deliberately last.  Each entry is isolated so a timeout cannot hide
# which dispatch caused trouble.
tests=(
  k0:k2560_n2560 k1:k2560_n2560 k2:k2560_n2560 k3:k2560_n2560 k4:k2560_n2560 k5:k2560_n2560 k6:k2560_n2560
  k0:k2560_n9728 k1:k2560_n9728 k2:k2560_n9728 k3:k2560_n9728 k4:k2560_n9728 k5:k2560_n9728 k6:k2560_n9728
  k0:k9728_n2560 k1:k9728_n2560 k2:k9728_n2560 k3:k9728_n2560 k4:k9728_n2560 k5:k9728_n2560 k6:k9728_n2560
  k0:k2560_n151936 k1:k2560_n151936 k2:k2560_n151936 k3:k2560_n151936 k4:k2560_n151936 k5:k2560_n151936 k6:k2560_n151936
)
# Ragged shapes first for the rows-per-wave kernels (N % 4 != 0, K/8 % 64 != 0),
# with k0/k2/k5 as references on the same data, then k10/k11 on every shape.
tests=(
  k0:k2560_n1027 k2:k2560_n1027 k5:k2560_n1027 k10:k2560_n1027 k11:k2560_n1027
  k0:k2592_n4097 k2:k2592_n4097 k5:k2592_n4097 k10:k2592_n4097 k11:k2592_n4097
  "${tests[@]}"
  k10:k2560_n2560 k11:k2560_n2560 k10:k2560_n9728 k11:k2560_n9728
  k10:k9728_n2560 k11:k9728_n2560 k10:k14336_n4096 k11:k14336_n4096
  k10:k2560_n151936 k11:k2560_n151936
)
[[ $# -eq 0 ]] || tests=("$@")

for test_name in "${tests[@]}"; do
  kernel=${test_name%%:*}
  shape=${test_name#*:}
  case "$kernel" in k0|k1|k2|k3|k4|k5|k6|k7|k8|k9|k10|k11) ;; *) printf 'bad kernel in %s\n' "$test_name" >&2; exit 2;; esac
  case "$shape" in
    k2560_n2560|k2560_n9728|k9728_n2560|k2560_n151936|k14336_n4096|k2592_n4097|k2560_n1027|k2560_n4096|k2560_n1024|k4096_n2560) ;;
    *) printf 'bad shape in %s\n' "$test_name" >&2; exit 2;;
  esac
  log="$LOG_DIR/${kernel}-${shape}.log"
  before=$(trouble_count)
  line_before=$(kernel_log | wc -l)
  printf '== %s gpu-trouble before=%s\n' "$test_name" "$before"
  env HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0 \
    timeout -k 5 60 ./q40mv "$kernel" "$shape" >"$log" 2>&1
  rc=$?
  after=$(trouble_count)
  printf '== %s rc=%d gpu-trouble after=%s log=%s\n' "$test_name" "$rc" "$after" "$log"
  cat "$log"
  printf '%s\n' '-- new kernel lines:'
  kernel_log | tail -n +$((line_before + 1)) | tail -n 30
  if [[ $rc -ne 0 || "$after" -ne "$before" ]]; then
    printf 'run-q40.sh: STOP at %s\n' "$test_name" >&2
    exit 1
  fi
done

if pgrep -a -f '/q40mv( |$)' 2>/dev/null; then
  printf '%s\n' 'run-q40.sh: q40mv survived its timeout' >&2
  exit 1
fi
printf '%s\n' 'run-q40.sh: PASS'
