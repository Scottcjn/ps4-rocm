# Codex brief: write-combined device memory for HIP on the PS4 Pro (libhsakmt, ROCr 6.4.4 + softaql)

## Problem (measured 2026-12-01)
- HIP Q4_0 mat-vec kernels on the PS4 Pro (gfx701) read weights at only ~18 GB/s, whatever the kernel design
  (7 designs, `q40/`). `hipMalloc` memory on this console is CPU-cached GTT (KFD reports the GTT as the GPU's
  "VRAM" heap, heap_type 1, 5.9 GB), and the GPU reads cached pages through the snooped (coherent) path.
- Already proven (`~/elya-work/ps4-ai-cluster/docs/FINDINGS.md` §2 table, `bridge/pm4bridge/tests/t_vrambw.c`,
  `pm4bridge-ref/` `pm4_import_dmabuf`): a GTT BO allocated through libdrm with `AMDGPU_GEM_CREATE_CPU_GTT_USWC`,
  exported as a dmabuf and imported into KFD (`hsaKmtRegisterGraphicsHandleToNodes` + `hsaKmtMapMemoryToGPUNodes`),
  reads at 167–176 GB/s. Vulkan uses the same kind of memory and gets ~104 GB/s on Q4_0 mat-vec.
- HIP's own options fail here: `hipHostMalloc(WriteCombined|Mapped)` and `hipExtMallocWithFlags(Uncached)` both
  return out-of-memory even for 14 MB.

## Goal
With an opt-in env var `HSAKMT_PS4_USWC=1`, device-local allocations made through libhsakmt on a gfx701 node
(`hsaKmtAllocMemoryAlign` → `hsakmt_fmm_allocate_device`, VRAM aperture; read `libhsakmt/src/memory.c` and `fmm.c`)
are backed by a write-combined GTT BO instead, and the rest of the stack sees an ordinary device allocation:
- The GPU VA works for kernels (the q40 benchmark), and ROCr/CLR can free it with the normal calls.
- The **CPU can access it at the same address** (softaql does H2D/D2H copies with CPU memcpy on the device pointer:
  `runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp`, `SoftCpuAddress`). The natural way: mmap the BO
  (dmabuf fd or the amdgpu BO's mmap offset on the render node) with MAP_FIXED over the VA libhsakmt reserved,
  as libhsakmt already does for host-accessible VRAM. Check how `fmm.c` maps CPU-visible VRAM BOs and imported
  graphics handles, and reuse that machinery rather than inventing a parallel one. Read before writing.
- Without the env var, or on any other GPU, behaviour is byte-for-byte unchanged.
- On any failure in the new path, fail the allocation with a clear stderr message (do not silently fall back to
  cached memory: a silent fallback would make the benchmark lie).

## Work
1. Read `libhsakmt/src/{memory.c,fmm.c,openclose.c}` (how it opens the DRM render node: `amdgpu_device_initialize`
   is probably already available) and `pm4bridge-ref/` and `~/elya-work/ps4-ai-cluster/bridge/pm4bridge/tests/t_vrambw.c`.
   Write a short design in `USWC-NOTES.md` first: which function you hook, how the VA/CPU mapping/free work, what
   happens to the BO handle and dmabuf fd, and what you could not determine.
2. Implement as a separate commit on `ROCR-Runtime` branch `softaql` (author `Scottcjn
   <121303252+Scottcjn@users.noreply.github.com>`, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`).
   Smallest correct change, no refactors.
3. Add `hsa-test/uswc_bw.c` (or extend an existing hsa-test): allocate 256 MiB from the GPU's coarse-grained pool,
   fill it from the CPU, run a read-bandwidth kernel (copy the pattern of the existing hsa tests; kernels must be
   FLAT-free: see `../ps4-ai-cluster/rocm/softaql/tests/hip/build.sh` flags) and verify. Print GB/s. Same test
   with and without the env var.
4. Make sure it builds on the Victus (`build-victus/` or whatever the existing build uses). You have no GPU and no
   network; I (Claude) run everything on the PS4.

## Rules
- Do not touch `clr/`, `hip/`, or anything outside `ROCR-Runtime/` and `hsa-test/` and the notes file.
- Hang risk: none of this changes what the GPU executes, but bad page tables can fault. Keep it opt-in.
- No credentials, IPs or `/home/...` paths in files.
- End `USWC-NOTES.md` with: what changed, what you could not verify, the exact test order for me, risks.
