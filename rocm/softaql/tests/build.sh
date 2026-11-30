#!/bin/bash
set -e
cd "$(dirname "$0")"
clang -x cl -cl-std=CL1.2 -target amdgcn-amd-amdhsa -mcpu=hawaii -nogpulib -O2 -mcode-object-version=5 \
  -Xclang -target-feature -Xclang -flat-for-global -Xclang -target-feature -Xclang -enable-ds128 -S -o k.s k.cl
clang -x cl -cl-std=CL1.2 -target amdgcn-amd-amdhsa -mcpu=hawaii -nogpulib -O2 -mcode-object-version=5 \
  -Xclang -target-feature -Xclang -flat-for-global -Xclang -target-feature -Xclang -enable-ds128 -c -o k.o k.cl
ld.lld -shared k.o -o k.co
echo "audit: flat_=$(grep -c 'flat_' k.s || true) b128=$(grep -c 'b128' k.s || true)"
grep -E "private_segment_fixed_size|kernarg_segment_size|amdgcn_target|amdhsa_code_object_version|buffer_|ds_" k.s
gcc -O2 -g -Wall -I$HOME/rocm-softaql/include hsafill.c -o hsafill -L$HOME/rocm-softaql/lib -lhsa-runtime64 -Wl,-rpath,$HOME/rocm-softaql/lib
gcc -O2 -g -Wall -pthread -I$HOME/rocm-softaql/include hsastress.c -o hsastress -L$HOME/rocm-softaql/lib -lhsa-runtime64 -Wl,-rpath,$HOME/rocm-softaql/lib
gcc -O2 -g -Wall -I$HOME/rocm-softaql/include hsabarrier.c -o hsabarrier -L$HOME/rocm-softaql/lib -lhsa-runtime64 -Wl,-rpath,$HOME/rocm-softaql/lib
