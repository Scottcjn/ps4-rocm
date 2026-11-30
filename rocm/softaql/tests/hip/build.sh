#!/bin/bash
# Stage 3a: HIP device code for gfx701 with clang, no HIP headers or device-libs, FLAT audit.
# Output kfill.co runs unchanged under ../hsafill (same kernel name "fill" and args).
set -e; cd "$(dirname "$0")"
F="-x hip --offload-arch=gfx701 --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc -O2
   -mcode-object-version=5 -Xclang -target-feature -Xclang -flat-for-global
   -Xclang -target-feature -Xclang -enable-ds128"
clang $F -S -o kfill.s kfill.hip
clang $F -o kfill.co kfill.hip
n=$(grep -cE '^\s+flat_' kfill.s || true); echo "audit: FLAT instructions = $n"; [ "$n" = 0 ]
