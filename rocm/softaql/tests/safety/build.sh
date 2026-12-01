#!/usr/bin/env bash
# Build the softaql safety tests and audit the gfx701 kernels.
#   HSA_PREFIX   ROCr install to compile and link against (default $HOME/rocm-softaql-uswc)
#   HSA_INCLUDE  optional: a directory holding hsa.h and hsa_ext_amd.h directly (a ROCr
#                source tree's inc/).  Used only when HSA_PREFIX has no library: the C
#                files are then compiled to objects as a syntax check and not linked.
#   CLANG, LLD   kernel toolchain (default clang, ld.lld)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

HSA_PREFIX=${HSA_PREFIX:-"$HOME/rocm-softaql-uswc"}
HSA_INCLUDE=${HSA_INCLUDE:-}
CLANG=${CLANG:-clang}
LLD=${LLD:-ld.lld}
TESTS=(ringfull chain sigchurn evict)
KERNELS=(st_fill st_spin st_chain_a st_chain_b)

# gfx701 rules (see hsa-test/build.sh and q40/build.sh): FLAT addressing hangs this GPU,
# ds128 is not usable, and unaligned buffer loads silently return wrong data.  Each
# "-target-feature -name" below turns the named feature off.
kernel_flags=(
  -x cl -cl-std=CL1.2 -target amdgcn-amd-amdhsa -mcpu=hawaii -nogpulib -O2
  -mcode-object-version=5
  -Xclang -target-feature -Xclang -flat-for-global
  -Xclang -target-feature -Xclang -enable-ds128
  -Xclang -target-feature -Xclang -unaligned-access-mode
)

count() { grep -cE -- "$1" "$2" || true; }

audit() {
  local asm=$1 fail=0 name
  local flat b128 private scratch wave32 multidim preload calls kernels
  flat=$(count '(^|[[:space:]])flat_[[:alnum:]_]+' "$asm")
  b128=$(count 'b128' "$asm")
  private=$(count '\.amdhsa_private_segment_fixed_size[[:space:]]+[1-9]' "$asm")
  scratch=$(count '(^|[[:space:]])scratch_(load|store)|SCRATCH_RSRC|\.amdhsa_user_sgpr_flat_scratch_init[[:space:]]+1|\.amdhsa_uses_dynamic_stack[[:space:]]+1|\.amdhsa_system_sgpr_private_segment_wavefront_offset[[:space:]]+1|\.amdhsa_user_sgpr_private_segment_size[[:space:]]+1' "$asm")
  wave32=$(count '\.amdhsa_wavefront_size32[[:space:]]+1' "$asm")
  multidim=$(count '\.amdhsa_system_sgpr_workgroup_id_[yz][[:space:]]+1' "$asm")
  preload=$(count '\.amdhsa_user_sgpr_kernarg_preload_length[[:space:]]+[1-9]' "$asm")
  calls=$(count '(^|[[:space:]])s_(swappc|call)[[:space:]]' "$asm")
  kernels=$(count '^[[:space:]]*\.amdhsa_kernel[[:space:]]' "$asm")
  printf 'kernel audit: FLAT instructions=%s b128=%s nonzero-private-segments=%s scratch-markers=%s wave32=%s multi-dim=%s kernarg-preload=%s calls=%s kernels=%s\n' \
    "$flat" "$b128" "$private" "$scratch" "$wave32" "$multidim" "$preload" "$calls" "$kernels"
  for name in flat b128 private scratch wave32 multidim preload calls; do
    if [[ "${!name}" != 0 ]]; then
      printf 'build.sh: kernel audit FAILED: %s=%s\n' "$name" "${!name}" >&2
      fail=1
    fi
  done
  if [[ "$kernels" != "${#KERNELS[@]}" ]]; then
    printf 'build.sh: expected %s kernels, found %s\n' "${#KERNELS[@]}" "$kernels" >&2
    fail=1
  fi
  for name in "${KERNELS[@]}"; do
    grep -qE "^[[:space:]]*\.amdhsa_kernel[[:space:]]+$name\$" "$asm" || {
      printf 'build.sh: kernel %s missing from %s\n' "$name" "$asm" >&2
      fail=1
    }
  done
  if [[ $fail -ne 0 ]]; then
    grep -nE '(^|[[:space:]])flat_|b128|private_segment|scratch|dynamic_stack|wavefront_size32|workgroup_id_[yz]|preload|s_swappc|s_call' "$asm" >&2 || true
    return 1
  fi
}

"$CLANG" "${kernel_flags[@]}" -S -o kernels.s kernels.cl
audit kernels.s
"$CLANG" "${kernel_flags[@]}" -c -o kernels.o kernels.cl
"$LLD" -shared kernels.o -o kernels.co
grep -E '^[[:space:]]*\.amdhsa_(kernel|kernarg_size|user_sgpr_count|next_free_vgpr)[[:space:]]|amdgcn_target' kernels.s

cflags=(-std=gnu11 -O2 -g -Wall -Wextra -pthread)
if [[ -e "$HSA_PREFIX/lib/libhsa-runtime64.so" ]]; then
  for t in "${TESTS[@]}"; do
    gcc "${cflags[@]}" -I"$HSA_PREFIX/include" "$t.c" -o "$t" \
      -L"$HSA_PREFIX/lib" -lhsa-runtime64 -Wl,-rpath,"$HSA_PREFIX/lib"
  done
  printf 'build.sh: PASS (kernels audited; %s built against %s)\n' "${TESTS[*]}" "$HSA_PREFIX"
elif [[ -n "$HSA_INCLUDE" && -e "$HSA_INCLUDE/hsa.h" ]]; then
  inc=$(mktemp -d)
  trap 'rm -rf "$inc"' EXIT
  ln -s "$(readlink -f "$HSA_INCLUDE")" "$inc/hsa"
  for t in "${TESTS[@]}"; do
    gcc "${cflags[@]}" -I"$inc" -c "$t.c" -o "$inc/$t.o"
  done
  printf 'build.sh: PASS (kernels audited; %s compiled only, NOT linked: no libhsa-runtime64.so under %s)\n' \
    "${TESTS[*]}" "$HSA_PREFIX"
else
  printf 'build.sh: no libhsa-runtime64.so under %s (set HSA_PREFIX, or HSA_INCLUDE for a compile-only check)\n' \
    "$HSA_PREFIX" >&2
  exit 1
fi
