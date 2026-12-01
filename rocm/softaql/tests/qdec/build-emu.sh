#!/usr/bin/env bash
# Build qdec-emu: the same sources with the GPU kernels run on the CPU
# (QDEC_EMU, see qdec_dev.h).  No HIP, no GPU.  Use it for --info, --cpu and to
# check kernel logic (--selftest, --check) on any x86-64 Linux machine.
# It proves nothing about FLAT, alignment, scratch or softaql.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
CXX=${CXX:-g++}
"$CXX" -std=c++17 -O2 -march=native -pthread -DQDEC_EMU -Wall -Wextra -Wno-unknown-pragmas \
  -x c++ qdec.hip -o qdec-emu
printf '%s\n' 'build-emu.sh: PASS (qdec-emu built)'
