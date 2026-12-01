#!/usr/bin/env bash
# Build ROCm CLR 6.4.4 HIP for the PS4 without modifying the ROCr or Arch prefixes.
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CLR_SRC=${CLR_SRC:-"$ROOT_DIR/clr"}
HIP_COMMON_DIR=${HIP_COMMON_DIR:-"$HOME/hip-src"}
HSA_PREFIX=${HSA_PREFIX:-"$HOME/rocm-softaql"}
ARCH_ROCM=${ARCH_ROCM:-"$HOME/rocm-arch/opt/rocm"}
INSTALL_PREFIX=${INSTALL_PREFIX:-"$HOME/rocm-hip"}
BUILD_DIR=${BUILD_DIR:-"$ROOT_DIR/build-clr-ps4"}
LOG_DIR=${LOG_DIR:-"$ROOT_DIR/logs"}

fail() { printf 'build-clr-ps4: ERROR: %s\n' "$*" >&2; exit 1; }
for path in "$CLR_SRC/CMakeLists.txt" "$HIP_COMMON_DIR/VERSION" \
            "$HSA_PREFIX/lib/cmake/hsa-runtime64" \
            "$ARCH_ROCM/lib/cmake/amd_comgr/amd_comgr-config.cmake" \
            "$ARCH_ROCM/amdgcn/bitcode/oclc_isa_version_701.bc"; do
  [[ -e "$path" ]] || fail "required path is missing: $path"
done
[[ "$INSTALL_PREFIX" != "$HSA_PREFIX" ]] || fail 'install prefix must not be rocm-softaql'
[[ "$INSTALL_PREFIX" != "$HOME/rocm-gfx7" ]] || fail 'install prefix must not be rocm-gfx7'

command -v cmake >/dev/null || fail 'cmake is not installed'
command -v ninja >/dev/null || fail 'ninja is not installed'
mkdir -p "$BUILD_DIR" "$LOG_DIR"

export LD_LIBRARY_PATH="$HSA_PREFIX/lib:$ARCH_ROCM/lib:$ARCH_ROCM/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$ARCH_ROCM/lib/llvm/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CC=${CC:-gcc}
export CXX=${CXX:-g++}

CONFIG_LOG="$LOG_DIR/clr-configure.log"
BUILD_LOG="$LOG_DIR/clr-build.log"
INSTALL_LOG="$LOG_DIR/clr-install.log"

printf 'CLR source:       %s\nHIP common:       %s\nROCr-softaql:     %s\nArch ROCm:        %s\nInstall prefix:   %s\nBuild directory: %s\n' \
  "$CLR_SRC" "$HIP_COMMON_DIR" "$HSA_PREFIX" "$ARCH_ROCM" "$INSTALL_PREFIX" "$BUILD_DIR"

cmake --fresh -S "$CLR_SRC" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX" \
  -DCMAKE_PREFIX_PATH="$HSA_PREFIX;$ARCH_ROCM" \
  -DCMAKE_BUILD_RPATH="$HSA_PREFIX/lib;$ARCH_ROCM/lib;$ARCH_ROCM/lib/llvm/lib" \
  -DCMAKE_INSTALL_RPATH="\$ORIGIN;$HSA_PREFIX/lib;$ARCH_ROCM/lib;$ARCH_ROCM/lib/llvm/lib" \
  -DCLR_BUILD_HIP=ON \
  -DCLR_BUILD_OCL=OFF \
  -DHIP_PLATFORM=amd \
  -DHIP_COMMON_DIR="$HIP_COMMON_DIR" \
  -DHIPCC_BIN_DIR="$ARCH_ROCM/bin" \
  -DROCM_PATH="$ARCH_ROCM" \
  -Dhsa-runtime64_DIR="$HSA_PREFIX/lib/cmake/hsa-runtime64" \
  -Damd_comgr_DIR="$ARCH_ROCM/lib/cmake/amd_comgr" \
  -DAMDDeviceLibs_DIR="$ARCH_ROCM/lib/cmake/AMDDeviceLibs" \
  -DHIP_ENABLE_ROCPROFILER_REGISTER=OFF \
  -DUSE_PROF_API=OFF \
  -D__HIP_ENABLE_PCH=OFF \
  -DBUILD_TESTING=OFF 2>&1 | tee "$CONFIG_LOG"

cmake --build "$BUILD_DIR" --parallel 8 2>&1 | tee "$BUILD_LOG"
cmake --install "$BUILD_DIR" 2>&1 | tee "$INSTALL_LOG"

[[ -e "$INSTALL_PREFIX/lib/libamdhip64.so" ]] || \
  fail "install completed without $INSTALL_PREFIX/lib/libamdhip64.so"
printf 'build-clr-ps4: installed %s\n' "$INSTALL_PREFIX/lib/libamdhip64.so"
