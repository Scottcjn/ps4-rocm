#!/bin/bash
# Builds lb.co (gfx701 code object) and lbench (HSA host program).
# ROCM_PREFIX: ROCr install prefix with include/hsa and lib (default $HOME/rocm-gfx7).
# LB_KERNELS_ONLY=1 builds and audits only the code object.
set -e
cd "$(dirname "$0")"
ROCM_PREFIX="${ROCM_PREFIX:-$HOME/rocm-gfx7}"
FLAGS=(-x cl -cl-std=CL1.2 -target amdgcn-amd-amdhsa -mcpu=hawaii -nogpulib -O2 -mcode-object-version=5
  -Xclang -target-feature -Xclang -flat-for-global -Xclang -target-feature -Xclang -enable-ds128
  -Xclang -target-feature -Xclang -unaligned-access-mode)
clang "${FLAGS[@]}" -S -o lb.s lb.cl
clang "${FLAGS[@]}" -c -o lb.o lb.cl
ld.lld -shared lb.o -o lb.co
flat=$(grep -Ec '^[[:space:]]+flat_' lb.s || true)
b128=$(grep -c 'b128' lb.s || true)
scratch=$(grep -E 'private_segment_fixed_size' lb.s | grep -vc ' 0$' || true)
echo "lb audit: flat_instructions=$flat b128=$b128 kernels_with_scratch=$scratch"
grep -E '\.amdhsa_kernel |private_segment_fixed_size|kernarg_segment_size|amdgcn_target' lb.s
test "$flat" -eq 0
test "$b128" -eq 0
test "$scratch" -eq 0
[ "${LB_KERNELS_ONLY:-0}" = 1 ] && exit 0
gcc -O2 -g -Wall -Wextra -I"$ROCM_PREFIX/include" lbench.c -o lbench \
  -L"$ROCM_PREFIX/lib" -lhsa-runtime64 -Wl,-rpath,"$ROCM_PREFIX/lib"
