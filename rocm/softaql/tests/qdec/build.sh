#!/usr/bin/env bash
# Build qdec for host+gfx701 and audit the exact device code.
# Same flags and audits as ../q40/build.sh, plus: no calls, no LDS/buffer
# atomics, no 128-bit LDS ops, expected kernel count, and the CPU-emulation
# selftest of the same kernel source.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

HIP_PREFIX=${HIP_PREFIX:-"$HOME/rocm-hip"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
HIPAMD_INCLUDE=${HIPAMD_INCLUDE:-}
CLANG=${CLANG:-clang++}
EXPECT_KERNELS=9
local_checkout=0

# The development checkout has headers/device libraries but no HIP runtime;
# use it automatically for the local device-only audit.
if [[ ! -d "$HIP_PREFIX/include/hip" && -d ../hip/include/hip ]]; then
  HIP_PREFIX=../hip
  HIPAMD_INCLUDE=../clr/hipamd/include
  local_checkout=1
fi
if [[ ! -e "$ARCH_ROCM/amdgcn/bitcode/oclc_isa_version_701.bc" && \
      -e ../rocm-arch-pkgs/root/opt/rocm/amdgcn/bitcode/oclc_isa_version_701.bc ]]; then
  ARCH_ROCM=../rocm-arch-pkgs/root/opt/rocm
fi
HIP_PREFIX=$(readlink -f "$HIP_PREFIX")
ARCH_ROCM=$(readlink -f "$ARCH_ROCM")
[[ -z "$HIPAMD_INCLUDE" ]] || HIPAMD_INCLUDE=$(readlink -f "$HIPAMD_INCLUDE")

find_tool() {
  local name=$1 candidate
  for candidate in "$name" "$name-23" "$name-20" "$ARCH_ROCM/bin/$name"; do
    if command -v "$candidate" >/dev/null 2>&1; then
      command -v "$candidate"
      return
    fi
  done
  printf 'qdec/build.sh: required tool not found: %s\n' "$name" >&2
  return 1
}

CLANG=$(find_tool "$CLANG")
BUNDLER=$(find_tool clang-offload-bundler)
OBJCOPY=$(find_tool llvm-objcopy)
[[ -d "$HIP_PREFIX/include/hip" ]] || {
  printf 'qdec/build.sh: HIP headers missing under %s\n' "$HIP_PREFIX" >&2
  exit 1
}
[[ -e "$ARCH_ROCM/amdgcn/bitcode/oclc_isa_version_701.bc" ]] || {
  printf 'qdec/build.sh: gfx701 device libraries missing under %s\n' "$ARCH_ROCM" >&2
  exit 1
}

# 1. Kernel logic on the CPU (no GPU, no HIP): same qdec_kernels.hip, run as
#    fibers with real barrier semantics.  Fails the build on any mismatch.
./build-emu.sh
./qdec-emu --selftest >temps-emu-selftest.log 2>&1 || {
  cat temps-emu-selftest.log >&2
  printf '%s\n' 'qdec/build.sh: FAIL: CPU-emulated kernel selftest failed' >&2
  exit 1
}
tail -n 1 temps-emu-selftest.log
rm -f temps-emu-selftest.log

include_flags=()
[[ -n "$HIPAMD_INCLUDE" ]] && include_flags+=(-I"$HIPAMD_INCLUDE")
local_flags=()
if [[ $local_checkout -eq 1 ]]; then
  # Clang 20 otherwise prefers the machine's newer /usr HIP headers.  The
  # supplied bitcode was produced by a newer LLVM, so this codegen audit uses
  # no device libraries; the kernels call no library function anyway.
  local_flags=(-nogpuinc -nogpulib -I"$($CLANG -print-resource-dir)" -I"$HIP_PREFIX/include")
fi
device_flags=(
  -x hip -std=c++17 -O2 --offload-arch=gfx701 --cuda-device-only
  --gpu-bundle-output -mcode-object-version=5
  --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM"
  --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode"
  # FLAT instructions hang this GPU: global pointers must use buffer (MUBUF) addressing.
  -Xclang -target-feature -Xclang -flat-for-global
  # gfx7 as our kernel driver sets it up does NOT do unaligned buffer loads
  # (silent wrong data, FINDINGS 2p).  LLVM assumes it can; turn that off.
  -Xclang -target-feature -Xclang -unaligned-access-mode
  -Xclang -target-feature -Xclang -enable-ds128
  -include clang23_ocml_compat.h
  "${local_flags[@]}"
  "${include_flags[@]}"
)

extract_gfx701() {
  local bundle=$1 output=$2 target
  target=$("$BUNDLER" --list --type=o --input="$bundle" | \
    grep -E 'amdgcn.*gfx701$' | head -n 1 || true)
  [[ -n "$target" ]] || { printf '%s: no gfx701 bundle entry\n' "$bundle" >&2; return 1; }
  "$BUNDLER" --unbundle --type=o --targets="$target" --input="$bundle" --output="$output"
}

# Clang only warns ("... is not a recognized feature for this target (ignoring
# feature)") and exits 0 when a -target-feature name is misspelled or renamed.
# For -unaligned-access-mode that means silently wrong data on the console, so
# an ignored feature is a build failure.
audit_compile_log() {
  local log=$1
  if grep -nE 'not a recognized feature' "$log" >&2; then
    printf '%s\n' 'qdec/build.sh: FAIL: clang ignored a -target-feature (see lines above); the device code is not what was asked for' >&2
    return 1
  fi
  printf '%s\n' 'qdec audit: clang accepted every -target-feature (no "not a recognized feature")'
}

count() { grep -cE "$1" "$2" || true; }

audit_assembly() {
  local asm=$1
  local flat_count private_bad scratch_count dynamic_count kernel_count private_zero
  local call_count atomic_count ds128_count
  flat_count=$(count '(^|[[:space:]])flat_[[:alnum:]_]+' "$asm")
  private_bad=$(count '\.private_segment_fixed_size:?[[:space:]]+[1-9][0-9]*|\.amdhsa_private_segment_fixed_size:?[[:space:]]+[1-9][0-9]*' "$asm")
  scratch_count=$(count '(^|[[:space:]])scratch_(load|store)|SCRATCH_RSRC|private_segment_wavefront_offset[[:space:]]+1' "$asm")
  # A dynamic stack is scratch whose size the fixed-size field does not show.
  dynamic_count=$(count '\.amdhsa_uses_dynamic_stack[[:space:]]+[1-9]|\.uses_dynamic_stack:[[:space:]]+true' "$asm")
  # Positive proof: every kernel descriptor must state a zero private segment.
  kernel_count=$(count '^[[:space:]]*\.amdhsa_kernel[[:space:]]' "$asm")
  private_zero=$(count '\.amdhsa_private_segment_fixed_size[[:space:]]+0[[:space:]]*$' "$asm")
  # Calls need a stack; a call to a missing library function would also only fail at load.
  call_count=$(count '(^|[[:space:]])s_swappc|(^|[[:space:]])s_call_b64' "$asm")
  # Never run on this GPU: LDS atomics, buffer atomics, 128-bit LDS accesses.
  atomic_count=$(count '(^|[[:space:]])(ds_(add|sub|rsub|inc|dec|min|max|and|or|xor|mskor|cmpst|wrxchg|wrap)[[:alnum:]_]*|buffer_atomic_[[:alnum:]_]+)' "$asm")
  ds128_count=$(count '(^|[[:space:]])ds_(read|write)_b(96|128)' "$asm")
  printf 'qdec audit: FLAT instructions=%s nonzero-private-segments=%s scratch-markers=%s dynamic-stack=%s kernels=%s zero-private-kernels=%s\n' \
    "$flat_count" "$private_bad" "$scratch_count" "$dynamic_count" "$kernel_count" "$private_zero"
  printf 'qdec audit: calls=%s atomics=%s ds-b96/b128=%s\n' "$call_count" "$atomic_count" "$ds128_count"
  if [[ "$flat_count" != 0 ]]; then
    grep -nE '(^|[[:space:]])flat_[[:alnum:]_]+' "$asm" >&2 || true
    printf '%s\n' 'qdec/build.sh: FAIL: FLAT instructions present' >&2
    return 1
  fi
  if [[ "$private_bad" != 0 || "$scratch_count" != 0 ]]; then
    grep -nE '\.private_segment_fixed_size|\.amdhsa_private_segment_fixed_size|scratch_(load|store)|SCRATCH_RSRC|private_segment_wavefront_offset' "$asm" >&2 || true
    printf '%s\n' 'qdec/build.sh: FAIL: a kernel uses scratch (softaql refuses it)' >&2
    return 1
  fi
  if [[ "$dynamic_count" != 0 ]]; then
    grep -nE '\.amdhsa_uses_dynamic_stack|\.uses_dynamic_stack' "$asm" >&2 || true
    printf '%s\n' 'qdec/build.sh: FAIL: a kernel uses a dynamic stack (scratch)' >&2
    return 1
  fi
  if [[ "$kernel_count" != "$EXPECT_KERNELS" || "$kernel_count" != "$private_zero" ]]; then
    printf 'qdec/build.sh: FAIL: %s kernels (expected %s), %s zero private-segment declarations\n' \
      "$kernel_count" "$EXPECT_KERNELS" "$private_zero" >&2
    return 1
  fi
  if [[ "$call_count" != 0 || "$atomic_count" != 0 || "$ds128_count" != 0 ]]; then
    grep -nE '(^|[[:space:]])(s_swappc|s_call_b64|ds_(add|sub|rsub|inc|dec|min|max|and|or|xor|mskor|cmpst|wrxchg|wrap)|buffer_atomic_|ds_(read|write)_b(96|128))' "$asm" >&2 || true
    printf '%s\n' 'qdec/build.sh: FAIL: calls, atomics or 128-bit LDS accesses in device code' >&2
    return 1
  fi
  # An offen buffer store is not itself scratch: global MUBUF stores use it too.
  # A zero private segment and no scratch resource/offset prove those stores global.
  printf 'qdec audit: private segment is zero; any MUBUF offen stores are global\n'
}

# Informational: which memory instructions each kernel uses.  Anything beyond
# what q40's k10 used on the console (buffer_load_dword/ushort/dwordx4 at
# natural alignment, buffer_store_dword, ds_read_b32/ds_read2_b32/ds_write_b32)
# is a first use on this GPU; the on-console --selftest covers every kernel.
# s_load_* lines are kernel-argument loads, except in qd_attn, where the query
# vector (same address in every lane) is also read with a scalar load.
report_memory_ops() {
  local asm=$1
  printf '%s\n' 'qdec audit: memory instructions per kernel (informational):'
  awk '
    /^[[:space:]]*\.amdhsa_kernel[[:space:]]/ { next }
    /^_Z[[:alnum:]_]*:/ { name = $1; sub(/:.*/, "", name); order[++n] = name; next }
    name != "" && match($0, /(buffer_(load|store)_[a-z0-9]+|ds_(read|write)[a-z0-9_]*|s_load_dword[a-z0-9]*)/) {
      op = substr($0, RSTART, RLENGTH); ops[name, op]++; seen[op] = 1
    }
    END {
      for (i = 1; i <= n; i++) {
        line = ""
        for (op in seen) if (ops[order[i], op]) line = line " " op "=" ops[order[i], op]
        if (line != "") printf "  %s:%s\n", order[i], line
      }
    }' "$asm" | sort
}

rm -rf temps-qdec
mkdir -p temps-qdec/tools
# Ubuntu installs version-suffixed LLVM tools; the bundler looks up the
# unversioned objcopy name internally.
ln -s "$OBJCOPY" temps-qdec/tools/llvm-objcopy
export PATH="$PWD/temps-qdec/tools:$PATH"
compile_log=temps-qdec/device-compile.log
compile_rc=0
"$CLANG" "${device_flags[@]}" -save-temps=obj qdec.hip -o temps-qdec/qdec.hipfb 2>"$compile_log" || compile_rc=$?
grep -vE 'Wdeprecated-pragma|__AMDGCN_WAVEFRONT_SIZE|^[[:space:]]*[0-9]* *\||^[[:space:]]*\^|note: macro marked|In file included from|warnings? generated' "$compile_log" >&2 || true
[[ $compile_rc -eq 0 ]] || { cat "$compile_log" >&2; printf 'qdec/build.sh: device compile failed (rc=%s)\n' "$compile_rc" >&2; exit 1; }
audit_compile_log "$compile_log"
mv temps-qdec/qdec.hipfb qdec.hipfb
extract_gfx701 qdec.hipfb qdec.device.co
asm=$(find temps-qdec -maxdepth 1 -name '*gfx701*.s' -print -quit)
[[ -n "$asm" && -s "$asm" ]] || { printf 'qdec/build.sh: no gfx701 assembly\n' >&2; exit 1; }
cp "$asm" qdec.s
audit_assembly qdec.s
report_memory_ops qdec.s

host_flags=(
  -x hip -std=c++17 -O2 -pthread --offload-arch=gfx701 --cuda-host-only
  -include clang23_ocml_compat.h "${include_flags[@]}"
  --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM"
  --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode"
  -Xclang -fcuda-include-gpubinary -Xclang qdec.hipfb
)
# QDEC_HOST_MARCH=native speeds up the CPU reference on the build machine.
[[ -z "${QDEC_HOST_MARCH:-}" ]] || host_flags+=(-march="$QDEC_HOST_MARCH")

if [[ -e "$HIP_PREFIX/lib/libamdhip64.so" ]]; then
  "$CLANG" "${host_flags[@]}" qdec.hip -L"$HIP_PREFIX/lib" -Wl,-rpath,"$HIP_PREFIX/lib" -lamdhip64 -o qdec
  "$OBJCOPY" --dump-section .hip_fatbin=temps-qdec/qdec.extracted.hipfb qdec
  extract_gfx701 temps-qdec/qdec.extracted.hipfb temps-qdec/qdec.embedded.co
  cmp qdec.device.co temps-qdec/qdec.embedded.co || {
    printf '%s\n' 'qdec/build.sh: embedded and audited gfx701 code objects differ' >&2
    exit 1
  }
  printf '%s\n' 'qdec audit: embedded gfx701 code object matches audited device build'
  printf 'qdec/build.sh: PASS (qdec executable built; qdec-emu built)\n'
else
  # No HIP runtime here: compile the host side to an object to prove it parses
  # and type-checks against the HIP headers, without linking.
  host_log=temps-qdec/host-compile.log
  if "$CLANG" "${host_flags[@]}" "${local_flags[@]}" -c qdec.hip -o temps-qdec/qdec.host.o 2>"$host_log"; then
    printf '%s\n' 'qdec audit: host side compiles against the HIP headers (object only, not linked)'
  else
    cat "$host_log" >&2
    printf '%s\n' 'qdec/build.sh: FAIL: host-side compile check failed' >&2
    exit 1
  fi
  printf 'qdec/build.sh: PASS (device-only; libamdhip64.so unavailable, qdec not linked; qdec-emu built)\n'
fi
