# Codex brief: HIP (CLR 6.4.4) on the PS4 Pro over softaql

## Where things stand (all verified 2026-11-30)
- `ROCR-Runtime/` (branch `softaql`): ROCr 6.4.4 + gfx7 patch + softaql (AQL translated to PM4 in software).
  On the PS4 (gfx701, Arch Linux, glibc 2.44, gcc-libs 16, clang 23.1.5, 8 Jaguar cores) it passes
  hsa_executable_freeze, 2x1000 dispatches, barriers; installed there at `~/rocm-softaql`.
- A HIP kernel compiled by clang (`--offload-arch=gfx701 -nogpulib -nogpuinc`, target feature
  `-flat-for-global`, `-enable-ds128`, code object v5) has 0 FLAT instructions and runs bit-exact through
  softaql (see `~/elya-work/ps4-ai-cluster/rocm/softaql/tests/hip/`).
- `clr/` and `hip/` = ROCm/clr and ROCm/HIP at tag rocm-6.4.4 (shallow clones, no network in your sandbox).
- `rocm-arch-pkgs/root/opt/rocm/` = Arch Linux's prebuilt ROCm 10.2 comgr (`libamd_comgr.so.3`), device-libs
  (has `oclc_isa_version_701.bc`), rocm-llvm-libs, rocm-core, plus Arch's hip-runtime-amd 10.1 for reference.
  It will be unpacked on the PS4 at `~/rocm-arch/opt/rocm` (private prefix, NOT installed with pacman).
- Arch's prebuilt libamdhip64 10.1 cannot be used: it needs 18 HSA functions ROCr 6.4.4 lacks and is linked -z now.
- Reference: `ROCR-Runtime` softaql commits, `pm4bridge-ref/`, and
  `~/elya-work/ps4-ai-cluster/rocm/softaql/{SPEC.md,STAGE2-NOTES.md}`, `docs/FINDINGS.md` (§1 FLAT hangs, §2c, §2n).

## Goal
Build CLR 6.4.4's HIP runtime (`libamdhip64`) for the PS4 against ROCr-softaql + Arch comgr/device-libs 10.2,
and get two HIP programs bit-exact on gfx701: `hello` (hipGetDeviceCount/Properties, an empty kernel,
hipDeviceSynchronize) and `vadd` (hipMalloc, hipMemcpy H2D, c=a+b kernel over 1M floats, hipMemcpy D2H, check).

## Work (in this directory; commit small steps in `clr/` on a new branch `softaql-gfx7`)
1. Read before writing. In `clr/`: the ISA table (`rocclr/device/device.cpp` supportedIsas), every other place
   that rejects or special-cases gfx < 8 or gfx < 9 (grep for gfx8/gfx9/`gfxipMajor`/`isa().versionMajor()`),
   how the ROC device builds its blit kernels (`rocclr/device/blit*`, `rocblit.cpp`, comgr compile options)
   and how it launches kernels (AQL packets, barrier/OR packets, signals, scratch). Write down in
   `STAGE3-NOTES.md` what CLR will send to the queue, so we can check it against what softaql translates
   (softaql refuses: barrier-OR, grids that aren't whole workgroups, scratch, multi-dim unless HSA_SOFTAQL_MULTIDIM=1,
   64-bit signal values unless HSA_SOFTAQL_SIG64=1 — read the softaql code for the exact list).
2. Add the gfx701 ISA row (Maj 7 Min 0 Stp 1, no SRAMECC/XNACK, LDS 64 KiB) and fix any other gfx7 gate.
3. **FLAT is the hang risk.** Every code object CLR builds or loads for gfx701 must be compiled with the
   `-flat-for-global` target feature: user kernels (our build flags), blit kernels (CLR compiles them at
   runtime through comgr — find where options are set and add it for gfx7, or if that is impractical make
   the blit paths fall back to CPU copies/fills for gfx7), and device-libs code linked into them.
   If any path can't be made FLAT-free, make CLR refuse it with a clear error on gfx7 rather than run it.
4. Plan for copies: softaql makes ROCr's own copies CPU-side. Check what hipMemcpy H2D/D2H/D2D and hipMemset
   use in CLR on this device (blit kernel, SDMA, or HSA copy) and make sure the gfx7 path is one that works.
5. A build script `build-clr-ps4.sh` to run ON the PS4: CMake configure+build of CLR (HIP on, OpenCL off,
   rocprofiler-register off if possible, tests off) with HIP_COMMON_DIR=`~/hip-src`, ROCr from `~/rocm-softaql`,
   comgr/device-libs from `~/rocm-arch/opt/rocm`, install to `~/rocm-hip`. It must not touch `~/rocm-gfx7` or
   `~/rocm-softaql`. Use Ninja; RelWithDebInfo; -j8 is fine. Expect C++ errors from gcc 16 / clang 23 on 6.4.4
   sources: fix them minimally in the patch.
6. Tests in `hip-test/`: `hello.hip`, `vadd.hip`, `build.sh` (host+device compile with clang 23 on the PS4,
   `--offload-arch=gfx701`, the FLAT-off feature applied to DEVICE compilation only, device-libs from
   `~/rocm-arch`, links `~/rocm-hip`) that also extracts the device code object and runs the FLAT audit
   (count of `flat_` instructions must be 0, else exit non-zero), and `run.sh` that runs each with
   `HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0`, `timeout -k 5 60`, and records GPU-trouble kernel lines before/after
   (copy the pattern from `~/elya-work/ps4-ai-cluster/rocm/softaql/tests/run.sh`).
7. Export the patch: `git -C clr diff rocm-6.4.4..softaql-gfx7 > clr-6.4.4-softaql-gfx7.patch`.

## Rules
- You have no GPU and no network. Do not try to ssh anywhere. I (Claude) copy your files to the PS4,
  build, run, and send you the logs. Make scripts fail loudly and log everything.
- If ROCr-softaql itself needs a change for CLR (e.g. a packet type CLR sends that softaql refuses), do it as a
  separate commit on `ROCR-Runtime` branch `softaql`, explain why in STAGE3-NOTES.md, and keep softaql's
  existing behaviour and tests intact.
- No scratch kernels, no image support, no OpenCL. Smallest change that is correct; no refactors.
- Commit author: `Scottcjn <121303252+Scottcjn@users.noreply.github.com>`, message trailer
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- End with a short report in STAGE3-NOTES.md: what you changed, what you could not verify, the exact
  order for me to run things on the PS4, and the top risks of a hang.
