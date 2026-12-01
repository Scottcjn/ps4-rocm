#!/usr/bin/env bash
# Build host+gfx701 HIP executables and audit the exact embedded code objects.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

HIP_PREFIX=${HIP_PREFIX:-"$HOME/rocm-hip"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
CLANG=${CLANG:-clang++}

find_tool() {
  local name=$1 candidate
  for candidate in "$name" "$name-23" "$ARCH_ROCM/bin/$name"; do
    if command -v "$candidate" >/dev/null 2>&1; then
      command -v "$candidate"
      return
    fi
  done
  printf 'hip-test/build.sh: required tool not found: %s\n' "$name" >&2
  return 1
}

CLANG=$(find_tool "$CLANG")
OBJCOPY=$(find_tool llvm-objcopy)
OBJDUMP=$(find_tool llvm-objdump)
BUNDLER=$(find_tool clang-offload-bundler)

[[ -e "$HIP_PREFIX/lib/libamdhip64.so" ]] || {
  printf 'hip-test/build.sh: missing %s\n' "$HIP_PREFIX/lib/libamdhip64.so" >&2
  exit 1
}
[[ -e "$ARCH_ROCM/amdgcn/bitcode/oclc_isa_version_701.bc" ]] || {
  printf 'hip-test/build.sh: gfx701 device libraries missing under %s\n' "$ARCH_ROCM" >&2
  exit 1
}

device_flags=(
  -x hip -std=c++17 -O2 --offload-arch=gfx701 --cuda-device-only
  --gpu-bundle-output -mcode-object-version=5
  --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM"
  --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode"
  -Xclang -target-feature -Xclang -flat-for-global
  -Xclang -target-feature -Xclang -enable-ds128
  -include clang23_ocml_compat.h
)

extract_gfx701() {
  local bundle=$1 output=$2 target
  target=$("$BUNDLER" --list --type=o --input="$bundle" | \
    grep -E 'amdgcn.*gfx701$' | head -n 1 || true)
  [[ -n "$target" ]] || { printf '%s: no gfx701 bundle entry\n' "$bundle" >&2; return 1; }
  "$BUNDLER" --unbundle --type=o --targets="$target" --input="$bundle" --output="$output"
}

audit() {
  local exe=$1 original="$1.device.co" fatbin="$1.extracted.hipfb"
  local code_object="$1.co" disassembly="$1.dis"
  if ! "$OBJCOPY" --dump-section ".hip_fatbin=$fatbin" "$exe" 2>/dev/null; then
    # A host-only program (e.g. memset: all GPU work is CLR's own blit kernels) embeds no fatbin.
    # Accept that only if its device compile really produced no kernels.
    local asm0
    asm0=$(ls "temps-$1"/*gfx701*.s 2>/dev/null | head -n 1)
    if [[ -s "$asm0" ]] && ! grep -q '\.amdhsa_kernel' "$asm0"; then
      printf '%s audit: no device kernels, no .hip_fatbin (runtime blit kernels audited separately)\n' "$exe"
      return 0
    fi
    printf '%s: .hip_fatbin missing but device code has kernels\n' "$exe" >&2
    return 1
  fi
  [[ -s "$fatbin" ]] || { printf '%s: empty .hip_fatbin\n' "$exe" >&2; return 1; }
  extract_gfx701 "$fatbin" "$code_object"
  [[ -s "$code_object" ]] || { printf '%s: empty gfx701 code object\n' "$exe" >&2; return 1; }
  cmp "$original" "$code_object" || {
    printf '%s: embedded and extracted gfx701 code objects differ\n' "$exe" >&2
    return 1
  }
  # llvm-objdump cannot disassemble gfx7 ("disassembly not yet supported for subtarget"), so audit
  # the assembly the same device compile emitted (-save-temps); cmp above proves it is the shipped object.
  local asm
  asm=$(ls "temps-$1"/*gfx701*.s 2>/dev/null | head -n 1)
  [[ -s "$asm" ]] || { printf '%s: no gfx701 assembly from -save-temps\n' "$exe" >&2; return 1; }
  cp "$asm" "$disassembly"
  local flat_count
  flat_count=$(grep -cE '(^|[[:space:]])flat_[[:alnum:]_]+' "$disassembly" || true)
  printf '%s audit: FLAT instructions = %s (code object %s)\n' "$exe" "$flat_count" "$code_object"
  [[ "$flat_count" == 0 ]] || {
    grep -nE '(^|[[:space:]])flat_[[:alnum:]_]+' "$disassembly" >&2 || true
    return 1
  }
}

for test_name in hello vadd memset; do
  printf 'building %s.hip\n' "$test_name"
  rm -rf "temps-$test_name"; mkdir -p "temps-$test_name"
  "$CLANG" "${device_flags[@]}" -save-temps="obj" "$test_name.hip" -o "temps-$test_name/$test_name.hipfb"
  mv "temps-$test_name/$test_name.hipfb" "$test_name.hipfb"
  extract_gfx701 "$test_name.hipfb" "$test_name.device.co"
  "$CLANG" -x hip -std=c++17 -O2 --offload-arch=gfx701 --cuda-host-only -include clang23_ocml_compat.h \
    --hip-path="$HIP_PREFIX" --rocm-path="$ARCH_ROCM" \
    --rocm-device-lib-path="$ARCH_ROCM/amdgcn/bitcode" \
    -Xclang -fcuda-include-gpubinary -Xclang "$test_name.hipfb" \
    "$test_name.hip" -L"$HIP_PREFIX/lib" -Wl,-rpath,"$HIP_PREFIX/lib" \
    -lamdhip64 -o "$test_name"
  audit "$test_name"
done

printf 'hip-test/build.sh: PASS\n'
