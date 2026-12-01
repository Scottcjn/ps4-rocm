# Codex brief: HIP Q4_0 mat-vec microbenchmark for the PS4 Pro (gfx701)

## Context (verified 2026-12-01)
- HIP (CLR 6.4.4) runs on the PS4 Pro over softaql: hello, vadd, hipMemset all bit-exact. See
  `../STAGE3-NOTES.md` and the test pattern in this directory (`build.sh`, `memset.hip`).
- Question this answers: can a hand-written HIP Q4_0 mat-vec beat Mesa/RADV's Vulkan shader on gfx7?
  Vulkan's best (variant 2, `~/elya-work/ps4-ai-cluster/prof/q40x/README.md`) gives Qwen3-4B Q4_0 33.7 tok/s.
  Its known waste: Q4_0 blocks are 18 bytes, so every load needs unaligned-dword fix-ups and `ib*18` address math
  (~75 adds + 53 shifts per 128 weights). Read that README before designing.
- Hardware: gfx701 (GCN2), 36 CUs, wave64, 64 KiB LDS. No packed math, no dot instructions, no DPP,
  no `ds_bpermute` (so no `__shfl*`). fp16→fp32 conversion (`v_cvt_f32_f16`) exists.

## Hard constraints (a violation can hang the GPU and need a power-cycle)
1. **No FLAT instructions.** Compile with the flags in `build.sh` (`-flat-for-global`). Only pass pointers the
   compiler can prove are global (`__global__` args used directly; no generic pointers, no pointers through
   structs or LDS). The audit in `build.sh` must report 0 FLAT for the new program.
2. **No scratch.** Kernels must not spill or use private arrays that land in scratch. Check the `.s`
   (`.private_segment_fixed_size 0`, no `scratch_`/`buffer_store ... offen` to private) and make build.sh fail otherwise.
3. **1-D grids that are whole workgroups** (grid % block == 0). Bounds-check rows in the kernel.
4. No `__shfl*`, no cooperative groups, no printf in kernels, no `hipLaunchCooperativeKernel`.
   Reduce across a wave with LDS.

## Work (in this directory `q40/`; do not touch other directories)
1. `q40mv.hip`: y[N] = W[N×K] · x[K], W in **ggml Q4_0** (block of 32 weights = `uint16 d (fp16)` + 16 bytes
   nibbles; weight j<16 = low nibble of byte j, j≥16 = high nibble of byte j-16; value = (q − 8)·d), x and y fp32.
   Kernels (selectable from the command line):
   - `k0` baseline: one wave per row, threads stride over blocks, LDS reduction.
   - `k1` lean dequant on the native 18-byte layout (uint loads, masks, fold the −8 into `8·Σx` per block).
   - `k2` **repacked** layout: scales in their own fp16 array, quants in a 16-byte-aligned array
     (`uint4` per block), so loads are aligned dwordx4. Include the host-side repack.
   - `k3` like k2 but several rows per 256-thread workgroup (pick rows/wg, document why).
   Keep each kernel simple and readable; comments explain the layout and the reduction.
2. Host: random W (fixed seed) and x; CPU reference in double; check every kernel: max relative error vs
   reference ≤ 1e-3 (report it). Shapes (Qwen3-4B): K=2560 N=9728, K=9728 N=2560, K=2560 N=2560,
   and the LM head K=2560 N=151936. Timing: warm up 5, then 50 launches back to back + one
   `hipDeviceSynchronize`, host `std::chrono` wall clock; print µs/call and effective GB/s
   (bytes of W + x + y per call). Do not use hipEvents (untested on this stack). One line per kernel×shape,
   machine-parseable. Exit non-zero on any wrong result.
   Command line: `./q40mv [kernel|all] [shape|all]` so the runner can run one combination per process.
3. Extend `build.sh` to build `q40mv` (keep hello/vadd/memset out of it: build only q40mv here), keep the FLAT
   audit, add the scratch audit. Add `run-q40.sh` modeled on `../../ps4-ai-cluster/rocm/softaql/tests/hip-clr/run.sh`
   (`HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0`, `timeout -k 5 60`, GPU-trouble lines before/after, stop at the first
   failure or new trouble line). Order: smallest shape with k0 first, LM head last.
4. If you have hipcc/clang with HIP headers available locally, compile for gfx701 device-only to check FLAT and
   scratch in the `.s`. You have no GPU and no network; I (Claude) run it on the PS4. Write what you could not
   verify in `NOTES.md`, plus the expected bandwidth ceiling reasoning (PS4 Pro GDDR5 ~218 GB/s peak; earlier
   Vulkan measurements in the ps4-ai-cluster FINDINGS §2k–2m) and which kernel you expect to win and why.

## Rules
- Smallest correct thing; no frameworks. Do not commit; leave files for review.
- No credentials, no IP addresses, no `/home/...` paths in files (use `$HOME` / `~`).

## Local tools (Victus)
clang++ 20 at /usr/bin/clang++. HIP headers: `../hip/include` (HIP 6.4.4) and CLR's `../clr/hipamd/include`;
device-libs: `../rocm-arch-pkgs/root/opt/rocm/amdgcn/bitcode`. A device-only compile with `-save-temps` is enough
to audit FLAT/scratch locally; the PS4 build uses clang 23 and may differ, so the PS4 audit is the one that counts.
