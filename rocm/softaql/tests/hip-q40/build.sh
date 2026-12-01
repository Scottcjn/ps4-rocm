#!/usr/bin/env bash
# Build only q40mv for host+gfx701 and audit the exact device code.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

HIP_PREFIX=${HIP_PREFIX:-"$HOME/rocm-hip"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
HIPAMD_INCLUDE=${HIPAMD_INCLUDE:-}
CLANG=${CLANG:-clang++}
local_checkout=0

# The development checkout has headers/device libraries but no HIP runtime;
# use it automatically for the requested local device-only audit.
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
  printf 'q40/build.sh: required tool not found: %s\n' "$name" >&2
  return 1
}

CLANG=$(find_tool "$CLANG")
BUNDLER=$(find_tool clang-offload-bundler)
OBJCOPY=$(find_tool llvm-objcopy)
[[ -d "$HIP_PREFIX/include/hip" ]] || {
  printf 'q40/build.sh: HIP headers missing under %s\n' "$HIP_PREFIX" >&2
  exit 1
}
[[ -e "$ARCH_ROCM/amdgcn/bitcode/oclc_isa_version_701.bc" ]] || {
  printf 'q40/build.sh: gfx701 device libraries missing under %s\n' "$ARCH_ROCM" >&2
  exit 1
}

include_flags=()
[[ -n "$HIPAMD_INCLUDE" ]] && include_flags+=(-I"$HIPAMD_INCLUDE")
local_flags=()
if [[ $local_checkout -eq 1 ]]; then
  # Clang 20 otherwise prefers the machine's newer /usr HIP headers.  The
  # supplied bitcode was produced by LLVM 24, so this syntax-only/codegen
  # audit uses no device libraries; direct work-item builtins keep it linkable.
  local_flags=(-nogpuinc -nogpulib -I"$($CLANG -print-resource-dir)" -I"$HIP_PREFIX/include")
fi
device_flags=(
  -x hip -std=c++17 -O2 --offload-arch=gfx701 --cuda-device-only
  --gpu-bundle-output -mcode-object-version=5
  --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM"
  --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode"
  -Xclang -target-feature -Xclang -flat-for-global
  # gfx7 (as our kernel driver sets it up) does NOT do unaligned buffer loads: a dwordx4 from a 2-byte-aligned
  # address silently returns wrong bytes (k0 measured 6.7% error on the PS4, 2026-12-01). LLVM assumes it can, so
  # it merged k0's byte loads of 18-byte Q4_0 blocks into one unaligned dwordx4. Turn the assumption off.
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

audit_assembly() {
  local asm=$1
  local flat_count private_bad scratch_count
  flat_count=$(grep -cE '(^|[[:space:]])flat_[[:alnum:]_]+' "$asm" || true)
  private_bad=$(grep -Ec '\.private_segment_fixed_size:?[[:space:]]+[1-9][0-9]*|\.amdhsa_private_segment_fixed_size:?[[:space:]]+[1-9][0-9]*' "$asm" || true)
  scratch_count=$(grep -cE '(^|[[:space:]])scratch_(load|store)|SCRATCH_RSRC|private_segment_wavefront_offset[[:space:]]+1' "$asm" || true)
  printf 'q40mv audit: FLAT instructions=%s nonzero-private-segments=%s scratch-markers=%s\n' \
    "$flat_count" "$private_bad" "$scratch_count"
  if [[ "$flat_count" != 0 ]]; then
    grep -nE '(^|[[:space:]])flat_[[:alnum:]_]+' "$asm" >&2 || true
    return 1
  fi
  if [[ "$private_bad" != 0 || "$scratch_count" != 0 ]]; then
    grep -nE '\.private_segment_fixed_size|\.amdhsa_private_segment_fixed_size|scratch_(load|store)|SCRATCH_RSRC|private_segment_wavefront_offset' "$asm" >&2 || true
    return 1
  fi
  # An offen buffer store is not itself scratch: global MUBUF stores use it too.
  # A zero private segment and no scratch resource/offset prove those stores global.
  printf 'q40mv audit: private segment is zero; any MUBUF offen stores are global\n'
}

rm -rf temps-q40mv
mkdir -p temps-q40mv
# Ubuntu installs version-suffixed LLVM tools; the bundler looks up the
# unversioned objcopy name internally.
mkdir -p temps-q40mv/tools
ln -s "$OBJCOPY" temps-q40mv/tools/llvm-objcopy
export PATH="$PWD/temps-q40mv/tools:$PATH"
"$CLANG" "${device_flags[@]}" -save-temps=obj q40mv.hip -o temps-q40mv/q40mv.hipfb
mv temps-q40mv/q40mv.hipfb q40mv.hipfb
extract_gfx701 q40mv.hipfb q40mv.device.co
asm=$(find temps-q40mv -maxdepth 1 -name '*gfx701*.s' -print -quit)
[[ -n "$asm" && -s "$asm" ]] || { printf 'q40/build.sh: no gfx701 assembly\n' >&2; exit 1; }
cp "$asm" q40mv.s
audit_assembly q40mv.s

if [[ -e "$HIP_PREFIX/lib/libamdhip64.so" ]]; then
  "$CLANG" -x hip -std=c++17 -O2 --offload-arch=gfx701 --cuda-host-only \
    -include clang23_ocml_compat.h "${include_flags[@]}" \
    --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM" \
    --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode" \
    -Xclang -fcuda-include-gpubinary -Xclang q40mv.hipfb \
    q40mv.hip -L"$HIP_PREFIX/lib" -Wl,-rpath,"$HIP_PREFIX/lib" \
    -lamdhip64 -o q40mv
  "$OBJCOPY" --dump-section .hip_fatbin=q40mv.extracted.hipfb q40mv
  extract_gfx701 q40mv.extracted.hipfb q40mv.embedded.co
  cmp q40mv.device.co q40mv.embedded.co || {
    printf '%s\n' 'q40/build.sh: embedded and audited gfx701 code objects differ' >&2
    exit 1
  }
  printf '%s\n' 'q40mv audit: embedded gfx701 code object matches audited device build'
  printf 'q40/build.sh: PASS (q40mv executable built)\n'
else
  printf 'q40/build.sh: PASS (device-only; libamdhip64.so unavailable, host executable not built)\n'
fi
