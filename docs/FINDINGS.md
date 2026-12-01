# Findings log

All of this was measured on one PS4 Pro: GoldHEN 12.00, Arch Linux, Strawberry kernel `7.3.4-Strawberry-Server-FullLTO`, Mesa 26.3.1. Unless a line says otherwise, nothing here has been verified on a base PS4.

## Hardware as Linux sees it (PS4 Pro)

| | |
|---|---|
| CPU | 8× AMD Jaguar, 800–2100 MHz (2.1 GHz = Pro; base/Slim = 1.6), AVX (no AVX2) |
| GPU | Gladius `1002:9924`, driven by amdgpu's gfx_v7 IP blocks. CP firmware `gladius_b` |
| CUs | **36**, measured via `VK_AMD_shader_core_properties`: 4 SE × 9 CU, 4 SIMD/CU, wave64 |
| Memory | 8 GB GDDR5 unified; Linux sees 7.6 GiB. 128 MiB VRAM carve-out + 3.9 GiB GTT. Vulkan heaps: 2682 MiB device-local, 1341 MiB host |
| Vulkan | RADV reports it as `AMD GL-B2 (RADV KAVERI)`, Vulkan 1.3. int8 yes, **FP16 not exposed** (the Pro's packed FP16 is hidden behind the gfx7 identity) |
| Disk | Stock PS4 Pro drive: HGST Travelstar 5K1000 `HTS541010B9E380`, 1 TB 2.5" SATA, **mechanical** (`rotational=1`; 5400 rpm per the model number, not measured) |
| KFD | **Off** in stock Strawberry builds (`# CONFIG_HSA_AMD is not set`) |

## 1. Vulkan compute hangs: root cause = FLAT

Symptom: `llama-bench -ngl 99` never finishes. dmesg repeats `amdgpu: ring comp_1.0.0 timeout, but soft recovered`.

Ruled out:
- **Queue type:** `RADV_DEBUG=nocompute` moves the hang to `ring gfx`.
- **int-dot:** the hang persists with it disabled.
- **llama.cpp shaders:** `test-backend-ops -o ADD` dies in `ggml_vk_buffer_read`, before any ggml shader is compiled.

`tools/vkbisect` (every combination of compute/graphics queue × host/local memory):

| test | result |
|---|---|
| fill (RADV meta shader → `flat_store_dwordx2`) | HANG, data untouched |
| copy (RADV meta shader) | HANG, data untouched |
| trivial SSBO compute shader (`buffer_store_dword`) | OK, 4096/4096 correct |

`RADV_DEBUG=shaders,metashaders` confirms that the fill shader is FLAT and our shader is MUBUF.

Independent confirmation: Garlic LLM compiles PS4 kernels with `-target-feature -flat-for-global`, with the comment "FLAT instructions hang the PS4's GPU". That observation comes from Sony's OS, not Linux, which suggests a hardware property rather than a Linux setup bug.

Other PS4 GPU rules documented by Garlic and not yet tested on Linux:
- `ds_read_b128` / `ds_write_b128` return wrong LDS data.
- Scratch / register spills are unsupported.
- L1 is not coherent between dispatches.
- The L2 does not see CPU writes without an invalidate.

## 2. KFD (ROCm kernel driver)

The Strawberry 7.3.4 tree already lists `CHIP_LIVERPOOL` / `CHIP_GLADIUS` in:
- the KFD CRAT cache info (marked with a TODO),
- the aperture setup (`kfd_flat_memory.c`),
- the packet manager and the queue manager.

**Only `kgd2kfd_probe()` was missing**, so KFD never initialised.
`kernel/0001-amdkfd-register-ps4-liverpool-gladius.patch` registers both chips:
- as gfx701 (Hawaii-style dGPU path, which avoids the Kaveri APU / IOMMUv2-ATS path),
- with CWSR off (no gfx7 trap-handler firmware),
- with PCIe atomics not required (internal APU bus).

Also `kernel/0002-…`: the existing PS4 line in `cik_event_interrupt.c` has an unbalanced parenthesis.
That code is never compiled in stock builds (KFD off), so nobody noticed it. The patch fixes it and adds Gladius next to
Liverpool/Hawaii in the "VMID/PASID not written into IH ring entry" workaround (assumed for Gladius, not observed).
With both patches the whole amdgpu/amdkfd directory compiles cleanly (clang 20, LLVM=1).

Pre-boot review (Grok read the tree; a research agent read the tree and upstream ROCm independently) found
two more never-run problems, both fixed:
- `0003`: in no-HWS mode (forced for these chips), `start_nocpsch()` initialised the packet manager only for
  Hawaii, but the dequeue TC flush ran for Liverpool too, which is a **NULL `pmf` dereference** (kernel oops) on the
  first queue destroy. Gladius was missing from both. One helper now keeps flush and `pm_init`/`pm_uninit` in sync.
- `0004`: `kgd_set_pasid_vmid_mapping()` spun **forever** waiting for the ATC handshake, which no PS4 had ever
  exercised. It's now bounded by `usec_timeout`; on timeout it warns once and continues. ATC is off in the MQD
  (GPUVM path), and the IH LUT, which KFD events need, is still programmed.
Checked and fine: doorbell BAR 2 is 8 MiB; MSI interrupts are enabled (`PS4 GPU IRQ: … msi_enabled=1`); KFD forces
the SW scheduler (no HWS) for these chips; VMIDs are split 8-15 for KFD. `AMD_IS_APU` is set, so KFD takes the modern
APU memory path (GTT as public local memory, no IOMMUv2/ATS).

Status: **BOOTED, and KFD works on the PS4 Pro (2026-11-25).** As far as we know, this is the first KFD on a PS4. Kernel `7.3.4-Strawberry-Server-FullLTO+ #2`
with patches 0001–0004, launched by sending GoldHEN's BinLoader (port 9090) `/data/payloads/linux-128mb.elf`.

```
kfd kfd: Allocated 3969056 bytes on gart
kfd kfd: Total number of KFD nodes to be created: 1
amdgpu: SW scheduler is used
kfd kfd: added device 1002:9924
/dev/kfd  crw-rw-rw- root render
```
KFD topology node 1, `gladius`:
- `gfx_target_version 70001`, `simd_count 144` (= 36 CU × 4), wave 64, LDS 64 KB.
- `fw_version 421`, `num_sdma_engines 2`, `num_cp_queues 24`.
- One public mem bank of 3.9 GB (GTT, the APU path).
- `capability 0x280`: doorbell type 0 (legacy), so ROCr **6.4.4** is the last runtime that accepts it.

Cosmetic: `cu_per_simd_array 10` is the max, not the 9 active. No KFD errors, no oops, and no ATC-timeout warning at boot.
Regression check on the new kernel (patched Mesa):
- vkbisect is all OK and there are 0 GPU timeouts.
- llama-bench 0.6B: tg32 is unchanged (23.0 tok/s), but **pp128 dropped 1164 → 790 tok/s**. Not explained yet; suspects are the GPU clock state or the KFD GTT reservation.

Building the kernel needs the firmware blobs that the running kernel has built in (`mrvl/sd8797_uapsta.bin` can't be downloaded by `build.sh`). `tools/extract-builtin-fw.py` lifts all 37 of them byte-for-byte from the running `bzImage`.

## 2b. Mesa ACO patch: no FLAT, no 128-bit LDS on PS4 (tested on Gladius)

A PCI-ID-gated (0x9920, 0x9924) `has_flat_hang_bug` / `has_lds_b128_bug` in `ac_gpu_info`:
- ACO lowers global memory to MUBUF addr64 (the GFX6 path), not FLAT.
- LDS accesses wider than 64 bits are split.

The patch is written but not yet in this repo.

| test (patched RADV) | before | after |
|---|---|---|
| vkbisect, all 12 combinations | 8 HANG | **12 OK, 0 GPU timeouts** |
| meta fill shader ISA | `flat_store_dwordx2` | `buffer_store_dwordx2` |
| llama.cpp `test-backend-ops -o ADD` | device lost | **173/173 passed** |
| llama.cpp `test-backend-ops -o MUL_MAT` | device lost | **2636/2636 passed** (after the queue fix below) |

**Second bug: the compute queues.** After the FLAT fix, one MUL_MAT job still hung, always on a compute ring
(`ring comp_1.0.1 timeout`, hard reset), and always at the same submission in the full run. It passed alone.
- llama.cpp used RADV's compute queue plus the GFX queue (transfers via meta compute shaders).
- The hang didn't follow shader code, ISA, buffers or VAs. It moved when the submission layout changed, and it
  vanished when every submit was waited on, or when everything ran on the GFX ring.

Fix (in the Mesa patch): RADV exposes no compute queue on the PS4 PCI IDs. The root trigger is not identified (hypothesis:
compute rings + GFX-ring compute on the same context). Upstream already disables compute queues on GFX6.

### First llama.cpp numbers on the PS4 Pro GPU (2026-11-25, llama.cpp 244640b, patched Mesa 26.3.1)

`llama-bench -p 128 -n 32`. The GPU column is `-ngl 99`; the CPU column is `-ngl 0 -t 8` with the GPU hidden.

| model | test | GPU (tok/s) | CPU 8×Jaguar (tok/s) |
|---|---|---|---|
| Qwen3 0.6B Q8_0 | pp128 | **1164** | 54 |
| Qwen3 0.6B Q8_0 | tg32 | 22.9 | 22.9 |
| Qwen3 4B Q4_K_M | pp128 | **94** | — |
| Qwen3 4B Q4_K_M | tg32 | 6.7 | 5.6 |

Prompt processing is ~21× the CPU. **Generation is barely faster than the CPU.** 6.7 tok/s × 2.3 GB ≈ 16 GB/s effective,
versus ~218 GB/s of GDDR5, and Garlic reports ~45 tok/s on a 9B on this console. Generation is limited by something other than
bandwidth. Suspects:
- per-token submit latency,
- the single GFX queue,
- the GPU left at its boot clock (dmesg `SCLK … DID=16`, "leave strap").

That's the next optimisation target.

## 3. Platform gotchas (all handled in the scripts)

- Kernel build on Ubuntu: `LLVM=1` calls `llvm-objcopy` / `llvm-readelf`, which Ubuntu installs only as `*-20`.
  Put `/usr/lib/llvm-20/bin` first in `PATH` (`kernel/build-kfd-kernel.sh` does this).

- `vulkaninfo` crashes: with `amdgpu.dc=0` there is no display engine (`VK_KHR_display` → OUT_OF_HOST_MEMORY). Use `tools/vkprobe`.
- Fresh PS4 Arch images ship without a pacman keyring.
- The PS4 kernel is not a pacman package, so `pacman -Syu` cannot replace it.
- sshd stopped during the openssh upgrade and stayed down. Fixed with a `Restart=always` override.
- `echo pass | sudo -S tee file` in a pipeline writes **empty** files: stdin is shared between the password and the data. Use askpass (`node/lib.sh`).
- iwd deletes the driver's wifi interface (`mlan0`) and recreates it as `wlanN`.
- `iwctl … connect` blocks on a prompt over ssh. Use `--passphrase`.
- `pkill -f <pattern>` over ssh kills your own ssh shell. Use `pkill -x`.
- The PS4 user partition is `/dev/mapper/ps4hdd` (UFS2), already mounted rw by the initramfs. A second mount must reuse that superblock (`mount` + `remount,bind,ro`); a plain `-o ro` mount is refused.
- The kernel lives at `/data/linux/boot/bzImage` on that partition. The root filesystem is a loop image (`/user/app/linux.img`).

## 2c. ROCm 6.4.4 + kfdtest on KFD (2026-11-25): first KFD compute on a PS4

ROCr/libhsakmt `rocm-6.4.4` (the last release with the legacy doorbell path) and kfdtest were built on the Pro (clang/LLVM 23, cmake 4.5).
`rocm/rocr-6.4.4-ps4-gfx7.patch` holds the toolchain fixes and the kfdtest no-FLAT shader. The parts that matter:
- `kfdtest/ShaderStore.cpp`: `CopyDwordIsa` gfx7 → `buffer_load/store_dword … addr64`, rsrc `{0,0,0,0x100f000}`.
- (The libhsakmt CWSR workaround the first run needed is gone: kernel `0005` fixes it. See below.)

| kfdtest | result |
|---|---|
| `KFDTopologyTest.*` (7) | PASS |
| `KFDQMTest.CreateDestroyCpQueue` | PASS (once the CWSR bug is worked around; see 0005) |
| `KFDQMTest.SubmitNopCpQueue` | PASS (12 ms) |
| `KFDQMTest.EmptyDispatch` | **PASS (13 ms): first wave launch under KFD; the EOP event arrived** |
| `KFDQMTest.SimpleWriteDispatch` (no-FLAT shader) | **PASS: a shader read and wrote memory correctly through a KFD PM4 queue** |
| `KFDQMTest.SubmitPacketCpQueue` | PASS |
| `KFDQMTest.CreateAqlCpQueue` | PASS (create/destroy only) |

HSA: `hsa_init` works and lists the agent as **`gfx701`, 36 CUs**. A clang `-mcpu=hawaii` no-FLAT code object compiles clean.
**Blocker: AQL.** ROCr's first GPU work (`hsa_executable_freeze` → `InvalidateCodeCaches` → PM4 inside the AQL utility queue)
never retires. A probe showed the MEC executed the slot's PM4 and IB, but it **never advanced the read index**. The
gladius MEC firmware apparently doesn't implement AQL (`RELEASE_MEM` event index 7 / AQL packet processing).
Result: `cp queue preemption time out` → `Failed to evict process queues` → after 3 hangs a kfdtest process stuck in D
state, and KFD needed a reboot. Vulkan still worked.
**So:** stock ROCr can't dispatch on this firmware. The way forward is a **PM4-queue dispatch path**: an
HSA-compatible bridge that submits code objects the way kfdtest does (`DISPATCH_DIRECT` on a PM4 compute queue).

Kernel side:
- `0005`: `kfd_queue_acquire/release_buffers()` looked up a CWSR save area even on nodes with `cwsr_size 0`,
  so every compute queue create failed with `EINVAL`. Skipped now.
- The ATC handshake works: there was no `ATC PASID mapping not acked`.
- One unexplained `WARN_ONCE` happened during the first queue run: `FW bug: No PASID in KFD interrupt` (vmid 8, pasid 0).
  It did **not** recur on kernel v3.
- **0005 validated (kernel v3, build #3, booted via GoldHEN BinLoader):** with stock libhsakmt (no workaround),
  CreateDestroyCpQueue 48 ms, SubmitNopCpQueue 12 ms, EmptyDispatch 229 ms and SimpleWriteDispatch 58 ms all PASS,
  with 0 GPU timeouts and no new kernel warnings.

## 2d. pm4bridge: clang kernels on KFD PM4 queues (2026-11-25), `bridge/pm4bridge/`

A C library (`pm4_init/alloc/load/dispatch/wait`) that loads a clang `-mcpu=hawaii` no-FLAT code object (`.text` + `.kd`) and
dispatches it with `DISPATCH_DIRECT` on a KFD PM4 compute queue (kfdtest-derived, MIT). All tests pass, **0 hangs**:

| test | result |
|---|---|
| noop | ~10 µs round trip |
| fill ×2 (stale-cache check), vadd 16M, matvec 4096² | bit-exact vs CPU |
| stress 2×1000 dispatches | none lost; 10.7 µs sync / 7.6 µs async per dispatch |
| errors | 20 misuse cases rejected; a scratch-needing kernel is refused at load |
| **copy/read bandwidth** | **read 18.2 GB/s, write 7.3 GB/s**, copy 9.1 GB/s (CPU memcpy 5.25 GB/s) |
| matvec f32 | 9.0 GFLOP/s at 18.0 GB/s (column-major); CPU 1 thread 1.25 GFLOP/s |

**The GPU memory path tops out at ~18 GB/s read**, which matches llama.cpp generation (~16 GB/s effective). This is the
real token-generation bottleneck. More waves, 16-byte loads, pinned GTT and CU masks all leave it unchanged.
**SOLVED: it's CPU-cached (snooped) vs write-combined memory, not VRAM vs GTT** (`tests/t_vrambw`, `vk/vkbw`, 2026-11-25).

| memory | GPU read | write | copy |
|---|---|---|---|
| CPU-cached GTT / userptr (KFD default, llama.cpp default) | 18 GB/s | 7.3 | 9.0 |
| real VRAM carve-out (Vulkan DEVICE_LOCAL) | 161–164 | 107 | 57 |
| **write-combined GTT** (`AMDGPU_GEM_CREATE_CPU_GTT_USWC`, or Vulkan HOST_VISIBLE non-cached) | **167–176** | **111** | **56** |

Cached pages go through the GPU's coherent (snooped) path; WC pages and VRAM don't. **No bigger VRAM carve-out is needed.**
pm4bridge gained `pm4_import_dmabuf()`: allocate a GTT BO with USWC via libdrm, export it as a dmabuf, import it into KFD.

### llama.cpp: one env var, ~3× token generation
`GGML_VK_PREFER_HOST_MEMORY=1` puts weights in the host-visible, non-cached memory type, i.e. the fast path:

| model | test | default | **PREFER_HOST_MEMORY=1** |
|---|---|---|---|
| Qwen3 0.6B Q8_0 | tg32 | 22.9 | **73.3 tok/s** |
| Qwen3 0.6B Q8_0 | pp128 | 790 | 853 |
| Qwen3 4B Q4_K_M | tg32 | 6.6 | **20.5 tok/s** |
| Qwen3 4B Q4_K_M | pp128 | 94 | 142 |

(`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` doesn't help: 6.6.) Output is verified correct (4B: "Paris … the Seine"), with 0 GPU timeouts.
Always run with: `VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1`.
For comparison, Garlic (native, hand-written kernels) reports ~45 tok/s on a 9B on this console. Next: check whether the 4B is now
compute-limited (20.5 tok/s × 2.3 GB ≈ 47 GB/s, well under 165 GB/s).

Other findings:
- kfdtest's `DISPATCH_INITIATOR 0x21` makes gfx7 treat `dim_x` as a *thread* count; the correct value is `0x1` (Garlic's).
- `buffer_*_dwordx4` (global) is fine; the b128 bug is LDS-only.
- GPU timestamps tick at ~100 MHz.

## 2e. How big a model fits on one PS4 Pro (2026-11-25)

Same setup as above: patched Mesa ICD + `GGML_VK_PREFER_HOST_MEMORY=1`, llama.cpp 244640b, `llama-bench -r 1`
(single runs; treat ±10% as noise). Each run was followed by a GPU health check (`vkbisect`) and a hang/oops count;
none changed. The 8 GB is shared by CPU, GPU and the OS, so "GPU layers" doesn't free RAM — every layer lives in
the same memory, and the rest spills to the HDD swap.

| Model | Size | GPU layers | pp128 tok/s | tg32 tok/s |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M | 2.32 GiB | all | 142 | 20.5 |
| Qwen3-8B Q3_K_S | 3.51 GiB | all | 70 | **9.3** |
| Granite 3.3 8B Q3_K_S | 3.34 GiB | all | 61 | 8.3 |
| Qwen3-8B Q4_K_M | 4.68 GiB | 30 of 36 | 22 | 7.7 |
| Qwen3-8B Q4_K_M | 4.68 GiB | all | — | `Not enough memory for command submission` → DeviceLost |
| Phi-4 14B Q3_K_S | 6.05 GiB | 18 | 19 | 2.1 |
| Qwen3-14B Q4_K_M | 8.38 GiB | 0 | 1.1 | 0.01 (tg8; HDD-bound) |

Takeaways:
- **~8B at Q3 is the single-console ceiling** (~9 tok/s, fully on the GPU) *for standard quants*. Ternary
  quants move it: a 9B at 2.25 GiB runs fully on the GPU at 14.2 tok/s (§2f).
- 8B Q4_K_M fully offloaded fails at command submission, not at load: the GPU-visible budget (~2.6 GiB device-local +
  host heap) runs out once the KV cache and compute buffers are added. Partial offload (30/36) works.
- 14B doesn't fit in RAM at all; it pages from the HDD. **Bigger models need more consoles** → llama.cpp RPC split
  across PS4s (next).

## 2f. Round 2: current small models (2026-11-25/26)

PrismML's llama.cpp fork (`f702476`, branch `prism`) ships Vulkan shaders for its ternary formats. They run on gfx7 with
the patched Mesa, so ternary models stay on the GPU instead of falling back to the CPU. Same env as §2e, `-r 2`.
Full rows: [ps4-ai-benchmarks](https://github.com/Scottcjn/ps4-ai-benchmarks) `results/llm.csv`.

| Model | Size | pp128 | tg32 | note |
|---|---|---|---|---|
| Ternary-Bonsai-2-2B PQ2_0 | 0.48 GiB | 368 | **43.0** | 16k ctx in 988 MiB GTT |
| Gemma-4-E2B-it IQ4_XS | 2.78 GiB | 255 | **27.0** | best overall; 3/3 smoke prompts |
| Qwen3.5-4B Q4_0 | 2.41 GiB | 157 | 23.7 | |
| Qwen3-4B Q4_K_M (round-1 model, this build) | 2.32 GiB | 137 | 20.1 | build ~3% slower than 244640b |
| **Ternary-Bonsai-2-9B PQ2_0** | 2.25 GiB | 86 | **14.2** | **a 9B fully on the GPU**; 1.5× the best 8B Q3 |
| Gemma-4-E4B-it Q3_K_S | 3.60 GiB | 114 | 11.1 | needs `-lm mmap` |
| Qwen3.5-9B Q3_K_S (ngl 28) | 4.02 GiB | 40 | 5.8 | over the GTT cap |

- **The fork loads without mmap by default.** Near the ~3.9 GiB cap that fails with `Not enough memory for command submission` → DeviceLost. Use `-lm mmap`.
- There were 12 such DeviceLost events in the run. All were in user space, with 0 kernel GPU hangs.
- **Bits per weight is the lever on this console, not compute.** At 2.25 GiB the 9B ternary model is smaller than a 4B at Q4.

## 2g. Regression check, 2026-11-26: the KFD queue hangs under memory pressure

The pm4bridge `make check` ran on the same kernel and boot as §2d's all-pass run (2026-11-25 22:00).
- `noop`, `errors` and both `fill` runs passed.
- **`t_vadd` hung.** It needs 3 × 64 MiB GTT buffers. Its fence never retired: `rptr 0, wptr 11`, so the CP never read the queue.
- Teardown then logged `cp queue preemption time out` → `Failed to evict process queues` → `Failed to quiesce KFD` (3 preemption timeouts).
- No process was left in D state, and the miner kept running.

State at the time:
- Only 343 MiB of RAM was free; 7.2 GiB was page cache, mostly model files from §2f.
- §2f's runs had also left 12 DeviceLost events in user space.

**One variable changed:** the model files' page cache was dropped as the normal user (`posix_fadvise(DONTNEED)`, no root), leaving 3.8 GiB free.
- `t_vadd` then **PASSED**: bit-exact, 18.6 GB/s.
- The rest of the suite then passed with numbers matching §2d: stress 7.6 µs/dispatch, read 18.2 GB/s, write 7.3 GB/s, matvec 9.1 GFLOP/s, wide 18.2 GB/s.
- The trouble count stayed at 5 throughout.

**Reproduced on purpose (2026-11-26 15:13), with evidence of an eviction.**
- Setup: page cache refilled with the model files (457 MiB free), then `t_vadd` run once.
- KFD's own sysfs counter `/sys/class/kfd/kfd/proc/<pid>/stats_<gpuid>/evicted_ms` went **0 → 64** about 3 s in. The process's queues were evicted, then restored after 64 ms.
- Rep 0 completed: bit-exact, 18.3 GB/s.
- Rep 1 was never fetched: `fence 2 not reached … rptr 11, wptr 22`. **After evict + restore the queue is dead.**
- Teardown again logged `preemption time out` / `Failed to quiesce KFD`.
- No D state; the miner was unaffected.

Tally: 2 failures at < 500 MiB free, 1 pass at 3.8 GiB free.

**Code suspect (not yet proven).** No-HWS evict/restore in `kfd_device_queue_manager.c`:
- `evict_process_queues_nocpsch` → `destroy_mqd` → gfx7 `kgd_hqd_destroy` (`amdgpu_amdkfd_gfx_v7.c`). This dequeues (DRAIN_PIPE) but **does not copy HQD state back into the MQD**.
- `restore_process_queues_nocpsch` → `kgd_hqd_load` rewrites every register from `CP_MQD_BASE_ADDR` to `CP_MQD_CONTROL` from the MQD. That includes `CP_HQD_PQ_RPTR` and its other ring state.
- Unless the Gladius MEC firmware writes the HQD back to the MQD on dequeue, the restored queue starts from **stale state**.
- Next proof step needs root:
  1. Dump `/sys/kernel/debug/kfd/hqds` before and after the eviction during one hung `t_vadd`.
  2. Compare `CP_HQD_PQ_RPTR` / `WPTR` / `ACTIVE` / `DOORBELL_CONTROL` with the MQD.
- Candidate fix (`0006`): in gfx7 `kgd_hqd_destroy`, after the dequeue completes, read the HQD registers back into the MQD (as `kgd_hqd_dump` reads them). Then restore resumes from live state.

**Fixed by 0006, see §2l.** Before that fix: run KFD/pm4bridge work with RAM free. Drop model page cache first. Don't run it right after big llama.cpp sessions.

## 2h. Split across two machines: PS4 Pro + Victus over llama.cpp RPC (2026-11-26)

There is no second Linux PS4 (the base console is on fw 13.52), so the HP Victus stood in as the second node.
- Setup:
  - Head node: the Pro, Vulkan, patched Mesa, `GGML_VK_PREFER_HOST_MEMORY=1`.
  - Second node: `ggml-rpc-server` on the Victus, CPU only, 8 threads, bound to the cable address 10.42.0.1 only (RPC has no auth).
  - Link: the direct cable through Victus ICS, 0.2 ms RTT.
- Both sides at llama.cpp `244640b`. On this commit the target is `ggml-rpc-server`, not `rpc-server`.
  - Pro: new dir `build-vk-rpc` (`-DGGML_RPC=ON`); `build-vk` untouched.
  - Victus: fresh clone in `rpc/llama.cpp-244640b` (gitignored), `build-rpc-cpu`.
- Victus gotcha: `~/.local/bin/cc` is a tmux launcher that shadows the C compiler. Configure with `CC=/usr/bin/gcc CXX=/usr/bin/g++`.

| Model | Where | ts (Pro/Victus) | pp128 tok/s | tg32 tok/s |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | Pro + Victus | 50/50 | 548 | 58.1 |
| Phi-4 14B Q3_K_S (6.05 GiB) | Pro alone, 18 layers on GPU (§2e) | – | 19 | 2.1 |
| Phi-4 14B Q3_K_S | **Pro + Victus** | 45/55 | **42.9** | **5.97** |
| Phi-4 14B Q3_K_S | Victus CPU alone, 8 threads (control) | – | 64.9 | 8.43 |
| Qwen3-14B Q4_K_M (8.38 GiB) | Pro + Victus | 40/60, 30/70, 15/85, and 30/70 with `-lm none` | ❌ DeviceLost at load | – |

- Every run: no OOM-killer event, and no new kernel ring timeout (trouble count stayed at 5).

**Findings**
- **The split works.** A 14B the Pro can't run usefully alone ran at 2.8× the Pro-only generation speed (5.97 vs 2.1 tok/s).
- **The Victus alone is faster than the split** (8.43 vs 5.97 tok/s).
  - Layers run in sequence, so each token waits for the Pro's share.
  - The Victus CPU is much faster than a second PS4 would be. Read these numbers as the most a split can do on this link, not what two consoles would get.
- **Qwen3-14B Q4_K_M fails whatever the GPU share.** At 15/85 only about 1.3 GiB of layers were on the Pro, and it still hit `vk::Queue::submit: ErrorDeviceLost` while loading.
  - Peak RAM use was 6.4 to 7.4 GiB of 7.8; GTT peaked at 3.1 to 3.7 GiB.
  - Phi-4's file is 6.05 GiB and loads; Qwen's is 8.38 GiB and doesn't. The head node reads the whole file to stream the RPC layers out.
  - Suspected cause: memory pressure on the Pro's shared RAM during that read, not the GPU share itself. **Not yet proven.**
- After each DeviceLost, a 0.6B Vulkan run on the Pro passed (811 pp / 73 tg), so the GPU recovers without a reboot.
- Afterwards, the model page cache was dropped as the normal user (`posix_fadvise(DONTNEED)`), per §2g: 1.5 → 4.9 GiB free.

**Next:** try a 14B at about 6 GiB (Q3_K_S, with licence receipt), or start `ggml-rpc-server -c` on the Victus with the GGUF already cached there, so the Pro sends hashes instead of weights.

## 2i. Where micro-model token time goes (2026-11-27, kernel #4)

**Method.**
- For each model, two `llama-bench` runs: a plain tg64 run, then the same with `GGML_VK_PERF_LOGGER=1` for per-op GPU time.
- Scripts and raw logs: `prof/prof.sh`, `prof/parse.py`, `prof/run1/`.
- Qwen models on `244640b`; Bonsai and Gemma on the PrismML fork `f702476`.
- Env: prefer-host on, patched Mesa. No kernel ring timeouts.

| Model | tg tok/s | GPU busy | GPU ops/token | Biggest cost |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 73.1 | 99% | ~400 | FLASH_ATTN_EXT **43%** (210 µs/call at ~256 ctx) |
| Ternary-Bonsai-2-2B PQ2_0 | 43.5 | 99% | ~680 | pq2_0 matvec, ~34 GB/s |
| gemma-4-E2B IQ4_XS | 27.0 | 99% | ~640 | iq4_xs matvec 58–66 GB/s; FA 27% |
| Qwen3-4B Q4_K_M | 20.4 | ~100% | ~510 | q4_K matvec 50–54 GB/s |

**Findings**
- **CPU and dispatch overhead is ~0.** The GPU is busy for the whole token, so the cost is shader time.
- **Matvec read speed depends on the quant type** (bytes read ÷ op time):

  | Quant | Matvec read speed |
  |---|---|
  | q8_0 | **100–121 GB/s** |
  | q6_K | 83–91 GB/s |
  | iq4_xs | 58–66 GB/s |
  | q4_K | 49–54 GB/s |
  | pq2_0 (ternary) | ~34 GB/s |

  - gfx7 has no packed integer dot product, so 4-bit and 2-bit dequant is ALU-bound.
  - Q8_0 at 121 GB/s also confirms that prefer-host puts weights in write-combined memory, not the 18 GB/s cached type.
- **The prefer-host flag matters a lot** (6b28850e session, kernel #4): Qwen3-0.6B tg 23.0 off vs 73.3 on; Qwen3-4B 60.8/6.65 off vs 142.0/20.5 on.
  - It is checked with `getenv() != nullptr`, so setting it empty still turns it on. Use `env -u` for an "off" run.

**Flash attention off (`-fa 0`) is faster on every micro model** (tg64 tok/s, `-r 3`, 0 hangs):

| Model | fa 1, depth 0 | **fa 0, depth 0** | fa 1, depth 1024 | **fa 0, depth 1024** |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 73.0 | **110.1 (+51%)** | 66.0 | **79.4 (+20%)** |
| Qwen3-4B Q4_K_M | 20.6 | **22.5 (+10%)** | 19.5 | **20.4 (+5%)** |
| Ternary-Bonsai-2-2B | 43.5 | **44.6** | 42.1 | **44.4** |
| gemma-4-E2B IQ4_XS | 27.1 | **34.8 (+29%)** | 20.5 | **32.1 (+57%)** |

- **Use `-fa off` for decoding on the PS4.** Only tg was measured here; the FA effect on prompt reading (pp) is not yet measured.

**Next levers, in order of expected gain**
1. Quant choice: Q4_0 or Q8_0 over K-quants and IQ formats where the model still fits.
2. A gfx7-tuned dequant for q4_K, iq4_xs and pq2_0 matvec.
3. Speculative decoding with a tiny draft model.

## 2j. Matvec rows per workgroup: not the lever (2026-11-28, kernel #4)

**Why tested.** In §2i, q4_K reads at ~52 GB/s against q8_0's 100–121 GB/s. Arithmetic says the math units are only ~18% busy at that rate (≈90 G weights/s × ~4 ops vs. the GPU's ~2 T ops/s). That points to too few weight loads in flight, not unpacking cost. The q4_K shader already decodes both nibbles of each byte in one 32-bit op. The cheap knob is rows per workgroup: llama.cpp uses `rm_kq=4` and `rm_stdq=2` on AMD GCN.

**Patch.** `prof/rm/rm-override-244640b.patch` adds env overrides `GGML_VK_RM_STDQ` (1..8), `GGML_VK_RM_KQ` (1..16) and `GGML_VK_RM_IQ` (1..16). Defaults are unchanged when unset.
- Built as new trees `~/llama.cpp-rm` (244640b) and `~/llama.cpp-r2rm` (PrismML f702476) with `prof/rm/rm-build.sh`.
- Swept with `prof/rm/rm-sweep.sh`: tg64, `-fa 0`, `-r 3`.
- PQ2_0 uses `rm_stdq` (2×rows), not `rm_kq`.

| Format (model) | env var | rows → tg64 tok/s (default **bold**) | best vs default |
|---|---|---|---|
| q4_K (Qwen3-4B Q4_K_M) | RM_KQ | 2: 21.8 · **4: 22.4** · 8: 22.6 · 16: 20.6 | +1% |
| q8_0 (Qwen3-0.6B) | RM_STDQ | 1: 92.8 · **2: 107.1** · 4: 111.7 · 8: 105.0 | +4% |
| iq4_xs (gemma-4-E2B) | RM_IQ | 4: 35.2 · **8: 34.7** · 16: 33.1 | +1% |
| pq2_0 (Ternary-Bonsai-2-2B) | RM_STDQ | **2: 44.7** · 4: 46.5 · 8: 44.7 | +4% |

- **Correctness.** Greedy 32-token output is byte-identical at every value for all four models (`-c 512`).
- **Memory.** `llama-completion` without `-c` on gemma-4 and Bonsai-2 runs out of GPU memory ("Not enough memory for command submission"), because their default context is huge. Always pass `-c`.
- **Hangs.** 0 → 0. Also tested on the Victus RTX 4070: more rows is *slower* there (299 → 256 tok/s at 16).
- **Conclusion.** Rows per workgroup moves every format by only a few percent, and q4_K stays at about half of q8_0's read rate. Upstream's GCN defaults are already near-optimal for the PS4. The 4-bit gap is not fixed by more rows in flight per workgroup. The remaining suspects are the narrow 32-bit loads per thread and the per-superblock scale decode. Next test: a wide-load q4_K shader (64/128-bit loads, two superblocks per thread), checked for identical output on the Victus first.
- **Ternary "both channels" hypothesis (Scott).** Neither confirmed nor refuted. PQ2_0 responded like q8_0 (+4%), and this knob didn't move the 4-bit formats either.
- **GB/s caveat.** Whole-file GB/s (model size × tok/s) is only a proxy: gemma-E2B's per-layer embeddings inflate it to ~104, and 0.6B is not matvec-only. Use §2i's per-kernel GB/s, which comes from the perf logger, for format comparisons.

## 2k. Wide-load q4_K shader: slower. Q4_0 files: faster (2026-11-28, kernel #4)

**Wide-load shader.** `prof/q4w/mul_mat_vec_q4_k.comp` (diff: `prof/q4w/q4k-wide-244640b.patch`) uses 8 threads per 144-byte superblock instead of 16.
- Each thread makes two 16-byte loads (`block_q4_K_packed128`: header + 16 qs bytes).
- All rows' loads are issued before any math.
- Output was checked against the CPU on the Victus 4070 first.
- On thebe it was built as `~/llama.cpp-q4w`, a copy of `~/llama.cpp-rm` with only this shader swapped, using `prof/q4w/q4w-run.sh`.
- Test model: Qwen3-4B Q4_K_M, tg64, `-fa 0`, `-r 3`. Stddev was ≤ 0.006 tok/s on every run.

| RM_KQ | stock tok/s | wide tok/s | wide vs stock |
|---|---|---|---|
| 2 | 21.91 | 17.89 | −18% |
| **4** (default) | 22.51 | 19.55 | −13% |
| 8 | 22.90 | 21.23 | −7% |

- **Correctness.** The greedy 32-token text is byte-identical to stock at all three RM_KQ values.
- **Hangs.** None: the hang counter read 59 at the start and 59 at the end. The 59 earlier ring timeouts came from the other session's health check, which ran without the ps4 ICD.
- **Reading.** The wide shader loses most where there are the fewest rows per workgroup, and gets closest to stock at RM_KQ=8.
  That fits a latency-hiding problem on GCN: the GPU needs more threads and wavefronts in flight, not fewer, wider loads per thread.
  Halving the threads per superblock halves the memory parallelism, and the wider loads don't make up for it.
  The §2j guess ("narrow 32-bit loads per thread") is therefore **refuted** as the main cause. The stock 16-thread layout is the better one on gfx7.
  Not kept. The patch stays in `prof/q4w/` for the record.

**Q4_0 instead of Q4_K_M (same tok/s test, stock `~/llama.cpp-rm`, RM_STDQ=2 default).** Each file has a `LICENSE_RECEIPT.txt` (from `prof/q4w/fetch-q4_0.sh`; anonymous download, Apache-2.0, sha256 checked against the LFS oid).

| Model | Q4_0 tok/s | compared with | change |
|---|---|---|---|
| Qwen3-4B | **28.63** | Q4_K_M 22.51 | **+27%** |
| gemma-4-E2B-it | 37.57 | IQ4_XS 34.7 (§2j) | +8% |
| Qwen3-0.6B | 111.6 | q8_0 107.1 (§2j) | +4% |
| Qwen3.5-4B | 24.44 | (no Q4_K run yet) | — |

- **Conclusion.** For 4-bit weights on the PS4 GPU, the format matters more than the shader. Q4_0's simple 18-byte blocks (one f16 scale, no sub-block scale decode) beat Q4_K_M by 27% on the same model, at the cost of some quality.
- **Recommendation.** Use Q4_0 for micro models on thebe when speed matters. Check quality per model before switching a served model.
- **Caveats.**
  - These are tg64 numbers only; pp was not measured.
  - The Qwen3.5-4B Q4_0 file came from an earlier fetch (`unsloth/Qwen3.5-4B-GGUF@e87f1764`, sha256 298fcb5f…). Its `LICENSE_RECEIPT.txt` and upstream licence copy are present (Apache-2.0 per the card).
  - The 0.6B model is not matvec-bound, so its comparison says little about the format.

## 2l. KFD queue survives evict/restore: fix 0006 (2026-11-28, kernel #4)

**Cause of §2g's hang (found with root register reads, `tools/hqdscan.py`).** §2g guessed that the HQD state was never written back to the MQD. The opposite is true.
- The gfx7 MEC **does** write the live HQD back into the MQD on dequeue.
- But `kgd_hqd_destroy()` has already cleared `CP_HQD_PQ_DOORBELL_CONTROL` and set `CP_HQD_DEQUEUE_REQUEST` by then. So the saved MQD holds doorbell offset 0 and a latched dequeue request.
- `restore_process_queues_nocpsch` reloads that MQD. The queue comes back `ACTIVE=1` but deaf to its doorbell (DB_CTL `0x40000000`, DEQUEUE_REQUEST 1; a fresh queue has `0xc0003000` / 0). That matches §2g's `rptr 11, wptr 22`.

**Fix.** `kernel/0006-amdkfd-cik-rederive-doorbell-and-dequeue-on-mqd-load.patch`: `load_mqd()` in `kfd_mqd_manager_cik.c` re-derives the doorbell control from the queue's doorbell offset and clears the dequeue request before loading.
- The saved RPTR is kept, so the queue resumes where it stopped.
- It is a no-op for a freshly initialised MQD.
- `kernel/build-kfd-kernel.sh` applies `0*.patch`, so it is included in kernel #4.

**Test.** `prof/evict/evict.sh` loops `t_vaddloop` (`prof/evict/t_vaddloop.c`: t_vadd, 3 × 64 MiB GTT, prints KFD's `evicted_ms` every rep).
- 4 s in, it loads Qwen3-8B Q3_K_S on Vulkan (`-ngl 99 -lm none`) to squeeze GTT and force an eviction.
- `hqdscan.py watch <pid>` records the HQD registers every 0.25 s.
- Evidence per run is in `prof/evict/v4-squeeze{1,2}/`. The kernel logs are trimmed, with firewall lines removed. The full squeeze1 log is still on thebe (`~/benchlogs/evict/`).

| Run | Vulkan driver | Evictions (evicted_ms) | Result |
|---|---|---|---|
| v3, no fix (§2g) | — | 0 → 64 | queue dead after the first eviction |
| v4-squeeze1 (02:41) | **stock system Mesa** (env missing) | 0 → 64 → 128 → 160 | reps 0–20 bit-exact through 3 evictions, then fence 22 timed out |
| v4-squeeze2 (21:48) | ps4 Mesa ICD + `GGML_VK_PREFER_HOST_MEMORY=1` | 0 → 8 | **PASS 160/160 bit-exact**, ~18 GB/s throughout |

- **squeeze1 is not a clean result.** Without the ps4 ICD, stock Mesa wedged ring `comp_1.0.0` by itself: "timeout, but soft recovered" every ~2 s from 02:41:51, 368 times in all, with a devcoredump naming llama-bench. The KFD queue stalled while that was happening. Most likely collateral, but not proven.
- **squeeze2 registers at the eviction (t = 9.6 s).** The reloaded KFD queue reads `DB_CTL=0x40003000`: enabled, **offset 0x3000 kept**, hit bit not yet set. Then RPTR advances `e7 → f2` and DB_CTL returns to `0xc0003000`. Without the fix, offset 0 would have been written.
- **squeeze2 side effects.** GTT peaked at 3647 / 3896 MiB. There were 0 ring timeouts in the window and the trouble count stayed at 59. The only kernel message was the "FW bug: No PASID in KFD interrupt" WARN, which shows up on every boot. llama-bench ran at 9.43 tok/s.
- **Not yet covered.** These are two runs with four evictions in all. Only one eviction happened under clean conditions, and there has been no long soak test. The §2g workaround (drop page cache first) is no longer required, but it is still the safer habit until a soak run.

## 2m. GTT raised to 5.5 GiB; speculative decoding barely helps (2026-11-30, kernel #4)

**GTT raise.** Plan and rollback: `prof/spec/gtt-plan.md`.
- The 3896 MiB limit was TTM's default of 50% of RAM, not hardware.
- `/data/linux/boot/bootargs.txt` (read by the payload) now holds `amdgpu.dc=0 console=uart8250,mmio32,0xC890E000 console=tty0 ttm.pages_limit=1441792`.
- After reboot: `mem_info_gtt_total` = **5632 MiB**. Health check 1035.8 pp128 / 110.2 tg32 (unchanged), 0 ring timeouts.
- Rollback: delete `bootargs.txt` (from Linux or GoldHEN FTP); the payload then uses its built-in cmdline.

**Qwen3.5-9B now fits fully on the GPU** (`-ngl 99`, `GGML_VK_PREFER_HOST_MEMORY=1`):

| Model | Before (GTT 3.9 GiB) | Now (GTT 5.5 GiB) |
|---|---|---|
| Qwen3.5-9B Q3_K_S | 6.2 tok/s at ngl 28 (§2) | 9.4 tok/s (llama-bench tg32; pp128 73.7); GTT peak 4334 MiB |
| Qwen3.5-9B Q4_0 | did not fit | **14.9 tok/s** (llama-server, below) |

Q4_0 beats Q3_K_S by 60% on the same model despite being larger, consistent with §2k (simple formats win on gfx7).

**Speculative decoding.** `prof/spec/spec-run.sh` (llama.cpp 244640b, `--spec-type`) starts llama-server per config, runs 3 prompts × 2 at temperature 0, 192 tokens, thinking off, and reads tok/s and draft acceptance from the server's own timings. Models: `prof/spec/fetch-mtp.sh` (pinned unsloth MTP GGUFs, licence receipts). Raw logs and output texts: `prof/spec/runs/`.

| Config (tok/s; acceptance) | chat | code | long list |
|---|---|---|---|
| Qwen3.5-4B Q4_0, none | 23.3 | 23.5 | 23.5 |
| + MTP, 2 drafts | 24.5 (0.64) | **30.3 (0.92)** | 22.8 (0.56) |
| + MTP, 3 drafts | 22.5 (0.54) | 29.6 (0.82) | 20.6 (0.46) |
| Qwen3-4B Q4_0, none | 27.4 | 27.4 | 27.4 |
| + Qwen3-0.6B draft model, 4 drafts | 15.0 (0.40) | 24.9 (0.82) | 16.2 (0.44) |
| Qwen3.5-9B Q3_K_S, none | 9.3 | 9.3 | 9.3 |
| + MTP, 2 drafts | 8.5 (0.66) | 9.7 (0.82) | 8.5 (0.65) |
| Qwen3.5-9B Q4_0, none | 14.9 | 14.9 | 14.9 |
| + MTP, 2 drafts | ✗ out of GPU memory | | |

- **Every speculative output matched its no-speculation baseline exactly** (text check in `run.log`). 0 new GPU hangs in either phase.
- **Net effect is small.** MTP gives +29% on code on the 4B, about ±5% elsewhere, and −8% on 9B chat. A separate draft model is a loss.
- **Why.** Acceptance is decent (0.56–0.92), so the guesses aren't the problem. Each draft step is another set of small GPU submissions, and per-submission cost is this GPU's weak spot (§2i). On big GPUs that cost is negligible; here it eats the gain.
- **Verify ceiling.** ngram on the *second* run of each prompt drafted from the first run and accepted 100%: 56–69 tok/s on the 4B. That is an artifact of repeating the prompt, not a real result, but it shows the 4B could verify ~2.5–3× faster than it decodes if drafts were free and right.
- **9B Q4_0 + MTP:** "radv/amdgpu: Not enough memory for command submission" → `vk::DeviceLostError` during warm-up (`prof/spec/runs/B-1130T1919/q35-9bQ-mtp2.server.errors.txt`). An OOM, not a hang: the hang counter stayed 0 → 0. GTT 6 GiB (`ttm.pages_limit=1572864`) or a smaller `-c` might fit it; untested.
- **Versus Garlic** (native PS4, reported 31–45 tok/s on Qwen3.5-9B with MTP): our best 9B is 14.9 tok/s, a 2–3× gap (was ~5×). Not measured on the same console yet (Next 4). Closing it likely needs fewer, larger GPU submissions per token, not more speculation settings.
- **Caveats.** One run each (2 repeats per prompt, variance < 1%). Three prompts only. The 9B llama-bench line was run by hand; its log is not in the repo.

## 2l. Q4_0 vs Q4_K_M: quality and prompt speed (2026-11-30, kernel #4, GTT 5632 MiB)

**Setup.**
- Script: `prof/ppl/ppl-run.sh` on stock `~/llama.cpp-rm`.
- Speed: tg64 with `-r 3`, pp512 with `-r 2`, both `-fa 0`.
- Quality: perplexity on wikitext-2 raw test, first 50 chunks at `-c 512` (25,600 tokens), identical text for every model. Lower is better.
- The wikitext copy is pinned to `ggml-org/ci@927b3642` and has a `DATASET_RECEIPT.txt` (CC BY-SA 3.0, evaluation only).
- The new Qwen3.5-4B Q4_K_M file is sha-checked, with a receipt appended in its model folder.
- Hangs: 0 → 0.

| Model | Format | Quantizer | tg64 tok/s | pp512 tok/s | PPL (50 chunks) |
|---|---|---|---|---|---|
| Qwen3.5-4B | Q4_K_M | unsloth, imatrix | 19.69 | 160.9 | 9.089 ± 0.216 |
| Qwen3.5-4B | **Q4_0** | unsloth, imatrix | **24.33 (+24%)** | **170.2 (+6%)** | **9.059 ± 0.215** |
| Qwen3-4B | Q4_K_M | Qwen official, **no** imatrix | 22.52 | 156.5 | 15.20 ± 0.49 |
| Qwen3-4B | Q4_0 | unsloth, imatrix | 28.65 (+27%) | 166.3 (+6%) | 13.36 ± 0.41 |

- **The fair pair is Qwen3.5-4B.** Both files come from the same repo revision (`unsloth/Qwen3.5-4B-GGUF@e87f1764`), with the same importance matrix. Q4_0 gives up no measurable quality on this test (9.06 vs 9.09; the gap is far inside ±0.22). It is 24% faster at generation and 6% faster on prompts.
- **The Qwen3-4B pair is confounded and must not be read as "Q4_0 is better".** Qwen's official Q4_K_M has no `quantize.imatrix.*` keys, but unsloth's Q4_0 does. The lower PPL comes from the importance matrix, not from the format. Its speed numbers are still valid: speed depends only on the format.
- **GTT change.** Raising GTT from 3896 to 5632 MiB did not change speed: Qwen3-4B Q4_K_M ran 22.52 vs 22.51 tok/s (§2k), and Q4_0 28.65 vs 28.63.
- **Why prompts gain less than generation.** Prompt processing (pp) is closer to compute-bound, while generation (tg) is bound by memory reads and per-block scale decode. That decode is where Q4_K pays on gfx7 (§2k).
- **Caveats.**
  - 50 chunks is a short sample. The ± values are each model's own uncertainty, not a paired test.
  - Perplexity is not task quality. KL-divergence against an F16 reference would be the stricter test, but the F16 model does not fit on the console.
  - This is one model family.
- **Recommendation.** On the PS4, use imatrix Q4_0 for 4B-class models. It gives a +24–27% generation speed-up with no measurable quality loss in the fair comparison.

## 2n. softaql: ROCm's HSA runtime dispatches on the PS4 (2026-11-30, kernel #4)

The §2c blocker (no AQL in the Gladius MEC firmware) is worked around in software. `rocm/softaql/`:
- ROCr's `AqlQueue` is its own doorbell. A new doorbell type 3 (`HSA_SOFTAQL=1`) translates each AQL packet into
  PM4 (pm4bridge's proven encodings, `RELEASE_MEM` event index 5) on a KFD PM4 queue, in the submitting thread.
- Off by default; with `HSA_SOFTAQL` unset ROCr takes its normal paths.
- Built by Codex from a Fable research pass (`STAGE1-NOTES.md`), reviewed by Fable (`WIP-REVIEW.md`) before it
  touched the GPU; 64-bit signal writes and multi-dim grids are opt-in (`HSA_SOFTAQL_SIG64`, `_MULTIDIM`), untested.
- Built on the Pro into `~/rocm-softaql` (`IMAGE_SUPPORT=OFF`, as the §2c build); stock `~/rocm-gfx7` untouched.

| test (`HSA_SOFTAQL=1`) | result |
|---|---|
| `hsafill`: code object load → **`hsa_executable_freeze`** (hung in §2c) → 3 dispatches | **PASS**: freeze 0.030 s, 3 × 0/4096 wrong |
| `hsabarrier`: dispatch → barrier-AND → dispatch | PASS, order correct, 0 wrong |
| `hsastress`: 2 threads × 50, then 2 × 1000 dispatches | PASS: 0 lost, 0 wrong, 0 timeouts |

- 0 new GPU trouble lines (ring timeouts, preemption, evict failures) across all runs.
- The one kernel WARN was the known once-per-boot `FW bug: No PASID in KFD interrupt` on the first KFD interrupt.
- Whole `hsastress` (init + 2,000 dispatches) takes 0.115 s wall, about the same as `hsafill` with 3, so
  per-dispatch cost is small; not measured properly yet.
- **Not covered:** HIP (CLR 6.4.4 has no gfx7 device entry), scratch kernels, `hsa_memory_copy` on the CPU
  fallback path, multi-dim grids, 64-bit signals, long runs, eviction while a soft queue is busy.

## 2o. HIP runs on the PS4: CLR 6.4.4 over softaql (2026-11-30, kernel #4)
HIP's runtime (CLR 6.4.4, built on the Pro) now runs real HIP programs on gfx701, through softaql (§2n).
Details: `rocm/softaql/STAGE3-NOTES.md`, patches `rocm/softaql/clr-6.4.4-softaql-gfx7.patch` and
`rocr-6.4.4-softaql.patch`, tests `rocm/softaql/tests/hip-clr/`.

| Test (`HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0`) | Result |
|---|---|
| `hello`: hipGetDeviceProperties, empty kernel, sync | PASS: gfx701, 36 CUs, wave64, 5.5 GiB |
| `vadd`: hipMalloc, hipMemcpy H2D ×2, 4096×256 launch, hipMemcpy D2H | PASS: 1,048,576 floats bit-exact |
| both, 20 more times each | 40/40 PASS |

- 0 GPU trouble lines. Kernels: clang 23 `-x hip --offload-arch=gfx701` with the `-flat-for-global` target
  feature, 0 FLAT (audited on the compiler's assembly; byte-compared with the embedded object).
- Stack: CLR 6.4.4 + 6 small patches; comgr/device-libs from Arch's ROCm 10.2 packages, unpacked into a private
  prefix (device-libs still ship gfx701 bitcode); our ROCr 6.4.4 + softaql. Two softaql bugs found by HIP and fixed
  (exit-time queue destroy, CPU copies of pinned memory).
- **FLAT, two lessons.** (1) LLVM cannot disassemble gfx7, so `llvm-objdump` audits silently check nothing; we scan
  raw instruction words instead (`tests/flatscan.py`: FLAT's first dword has bits 31:26 = 110111). (2) FLAT-off
  only covers pointers the compiler can prove global. CLR's own blit kernels, compiled at runtime, had 118 FLAT
  instructions because the option was applied at the wrong compile step; fixed, and `batchMemOp` (generic
  addresses, FLAT regardless) is refused on gfx7.
- After the fix, the runtime blit object dumped on the PS4 has FLAT only in `batchMemOp` (18, refused); 118 before.
- **hipMemset and device-to-device copies run (2026-12-01).** `tests/hip-clr/memset.hip`, one case per process,
  4 MiB buffer pre-filled with a guard byte, checked byte by byte after read back:
  `hipMemset` 4 MiB, `hipMemsetD32` 1 MiB (rest untouched), `hipMemsetAsync` on a stream, `hipMemcpy` D2D 4 MiB,
  and `hipMemset` at offset 3 with length 1,000,003. All bit-exact, then 20 more rounds of all five: 100/100,
  0 GPU trouble lines (`logs/softaql-hip-clr-memset.log`).
  - Fills run CLR's runtime-built fill kernel (one 9216-thread grid; the unaligned case runs head, body and tail as
    three dispatches). CLR pads every grid to whole workgroups and bounds-checks in the kernel, so softaql's
    "partial grid" refusal never fires for its own blits. D2D runs no kernel: gfx7 copies go to ROCr's CPU copy.
- **Not covered yet:** 2D/3D copies, scratch/spills, multi-dim grids, long runs, real kernels.

## 2p. HIP Q4_0 mat-vec within 1.6% of Vulkan's lean shader once weights are write-combined: 324 vs 319 µs (2026-12-01, kernel #4)
Standalone HIP benchmark `rocm/softaql/tests/hip-q40/` (Codex wrote k0–k3, Claude reviewed and added k4–k6), run through
CLR + softaql. Every kernel matches a double-precision CPU reference on every shape (normalized error ≤ 1e-7, full −8..7
weight range), 0 new GPU trouble lines in any run. Log: `rocm/softaql/logs/softaql-hip-q40.log`.

| Kernel (GB/s, 50 launches incl. dispatch overhead) | 2560×9728 | 9728×2560 | LM head 2560×151936 | 14336×4096 |
|---|---|---|---|---|
| k2: one row per wave, repacked aligned blocks, `hipMalloc` (cached) | 18.0 | 16.4 | 18.4 | — |
| k2, write-combined weights (`HSAKMT_PS4_USWC=1`) | 25.8 | 25.3 | 26.2 | 24.5 |
| **k5: 4 rows per wave share x, block split over 4 lanes, write-combined** | **82.7** | **78.2** | **93.1** | **81.8** (404 µs) |
| **k10: k5 with every row's loads issued before any math** | **92.1** | **97.5** | **99.7** | **102.1** (324 µs) |
| Vulkan **lean** Q4_0 shader (§2q patched master tree; *not* stock), same console, `test-backend-ops perf`, prefer-host | | | | **~104** (319 µs) |

- **`hipMalloc` memory caps every kernel at ~18 GB/s.** It is CPU-cached GTT, read through the snooped path (same cause
  as §2's 18 GB/s table). HIP's own escape hatches fail on this stack: `hipHostMalloc(WriteCombined|Mapped)` and
  `hipExtMallocWithFlags(Uncached)` return out-of-memory even for 14 MB.
- **Fix, userspace only (ROCr commit 180eb71, in `rocr-6.4.4-softaql.patch`).** With `HSAKMT_PS4_USWC=1`, libhsakmt backs
  gfx701 device allocations with a write-combined GTT BO from libdrm, imported into KFD as a dmabuf and mmapped at the same
  address for CPU access (the pm4bridge §2 recipe). `tests/uswc_bw.c`, 256 MiB GPU read: 18.1 → **167.8 GB/s**, 0 mismatches,
  no faults, no GTT leak. Opt-in; default behaviour unchanged. Notes: `rocm/softaql/USWC-NOTES.md`.
- **Kernel shape matters once memory is fast.** One row per wave re-reads x for every row (128 bytes of x per 18 bytes of
  weights) and leaves lanes idle (K=2560 is 80 blocks for 64 lanes): 25 GB/s. Sharing each x load across 4 rows and giving
  each lane one aligned quant dword (K/8 tasks, divides evenly for K = 2560, 9728, 14336) gives 3.2–3.6×. 8 rows is worse
  (more registers, fewer waves).
- **New gfx7 hazard: unaligned loads return wrong data silently.** clang assumes gfx7 handles unaligned buffer loads and
  merged k0's byte loads of 18-byte Q4_0 blocks into one `buffer_load_dwordx4` from a 2-byte-aligned address; the result was
  6.7% wrong, with no fault. Fix: `-Xclang -target-feature -Xclang -unaligned-access-mode` (off). Every gfx7 HIP build should
  carry it; the hip-clr tests and CLR's runtime blit compile do not yet (they passed bit-exact, but are unaudited for this).
- **Issue all loads first.** k5 checked `row < n` per row; the branches split the loop, so clang loaded one row, waited
  (`s_waitcnt vmcnt(0)`), then the next: 4 serialized memory round trips per task. k10 checks rows once per wave and
  loads all 4 rows' quants and scales before any math (10 loads back to back): +7–24%, and parity with Vulkan, whose
  319 µs we compare against a HIP time that still includes ~15 µs of launch overhead. Things that did not help: 4 waves
  per workgroup (k7, −2–6%: occupancy is not the limit), two tasks per iteration (k8/k9, −10–30%), 8 rows per wave
  (spills to scratch).
- **Caveats (12-agent review, 2026-12-01).** The Vulkan number is the lean shader, not stock; stock at this shape is
  unmeasured. HIP is one 50-launch sample (no spread), the timed launches are not re-checked, and HIP needs repacked
  weights (on native GGUF blocks HIP is 12–18 GB/s). k10 also drops the last N%4 rows (all tested shapes are multiples
  of 4). "Parity" means this one microbenchmark; the Stage 3 tok/s gate is the real test.
- **Per-launch overhead** is roughly 15 µs (small-shape k4: 59 µs for 3.7 MB). A decode token is ~200 mat-vecs, so ~3 ms per
  token before any kernel work: significant at 30+ tok/s.
- **Next.** A real decode path (the other ops, launch overhead), since the mat-vec itself is no longer behind. Stage 3's gate
  (Qwen3-4B tok/s HIP vs Vulkan) is still open.

## 2r. First full HIP decode on the PS4: Qwen3-4B Q4_0 at 23.5 tok/s, token-exact vs CPU (2026-12-01, kernel #4)
Review by 10 Fable agents + Codex + Grok (2026-12-01), then 5 Fable agents built the fixes; Claude ran everything on
the console in stages, 0 GPU trouble lines in every stage. Full log: `rocm/softaql/logs/softaql-2026-12-01-stages.log`.
ROCr = branch integ-1201 (`rocr-6.4.4-softaql.patch`): write-combined memory narrowed to plain data buffers + sfence
after CPU copies, opt-in watchdog, fix for a real "completion signal −1" race, opt-in fence trimming + GPU timestamps.

- **Own decoder (`tests/qdec/`), unfused, 543 launches/token, waits once per layer:** greedy "The capital of France is"
  → " Paris. The capital of Germany is Berlin. The capital of Italy is Rome. …" **23.5 tok/s**, prompt 55.6 ms/token.
  `--check` vs an fp32 CPU reference: 64 tokens, 0 token mismatches, worst per-op error 5.9e-5. 33/33 kernel self-tests.
  For scale: Vulkan lean 33.7 (30.2 with the perf logger on), stock 26.2–28.6 on the same file.
- **Mat-vec vs Vulkan on Qwen3-4B Q4_0's real shapes (µs per call; Vulkan = GPU time from the perf logger, HIP = wall
  time incl. ~7–10 µs launch):** Q 73.1 vs lean 67.5 / stock 82.2; K,V 27.6 vs 22.0 / 26.7; O 87.6 vs 65.9 / 82.0;
  gate/up 155.5 vs 148.8 / 181.7; down 145.6 vs 142.7 / 178.7. HIP k10 ≈ the lean shader minus launch cost, beats stock;
  it is **not** ≥15% faster than lean, so a HIP decoder is not a speed win on its own (Grok's bake-off gate).
  The 4096×14336 reference: stock 399.5, lean 319.0, HIP k10 326.7 µs (5 batches, spread <0.1%).
- **Launch cost is GPU-side and ~7 µs is the floor.** Batched 7.1–7.4 µs/dispatch, single 13 µs, CPU submit <1 µs.
  GPU stamps (100 MHz ticks): pre-invalidate 0.9, launch+drain 1.9, end-of-pipe wait 4.5, post-invalidate 0.7 µs.
  Fence trimming: the no-L2 EOP packet works, but trimming the pre-dispatch L2 invalidate gives **stale kernargs**
  (gfx7's K-cache fills from L2); with that kept (mask 0x06) all checks pass but the gain is only ~4%, because the
  end-of-pipe drain itself is the cost. Fewer launches (fusion, batching) is the lever.
- **Unaligned loads: the cause is the driver.** `tests/align_probe` on kernel #4: ALIGN_MODE=DWORD (192/192 loads and
  stores match "low 2 bits dropped"). KFD never sets SH_MEM_CONFIG on gfx7 (`update_qpd_cik()` is empty).
  `kernel/0007-…-unaligned.patch` sets ALIGNMENT_MODE=UNALIGNED by default; kernel #5 built, copied to the boot
  partition as `bzImage-kfd-v5`, **not booted yet**. Until then every gfx7 build keeps `-unaligned-access-mode` off.
- **Safety ladder (`tests/safety/`), all PASS plain and write-combined, again with the watchdog at 2 s (never fired):**
  PM4 ring full (865 submits waited for ring space; all 2000 dispatches correct), GPU-write→GPU-read chains,
  400k dispatches of signal reuse with 0 negative values. Eviction test not run yet.
- **Other measured facts:** k10 fixed for N%4 and ragged K, gate tightened to 1e-6 and re-checked after timing;
  clang 23 issues all 10 k10 loads before math; write-combined bandwidth 151–159 GB/s mean over 6 runs (best 165).
- **Next.** Boot kernel #5 (needs Scott at the console in case it fails), then decide: fuse the decoder toward
  ~180 launches/token, or move k10's repacked layout into the Vulkan shader (Grok's pick for raw tok/s).

## 2m. Q4_0 mat-vec variants: lean dequant gives +13–18%. New micro models (2026-12-01, kernel #4, GTT 5632 MiB)

**Shader variants.** All variants are in `prof/q40x/`: the patch is `q40x-on-rm.patch` on top of the rm-override tree, and the details are in `prof/q40x/README.md`.
- They are selected by `GGML_VK_Q40_VARIANT`. When it is unset, the code is unchanged.
- They passed `test-backend-ops` MUL_MAT / MUL_MAT_ID for q4_0 on the Victus 4070 (alone and in every combination) before the PS4 run.
- The PS4 run (`prof/q40x/q40x-run.sh`) used tg64 with `-r 3` and a greedy 32-token text compare.
- Hangs: 0 → 0. The default tree matched stock both before and after the variants, so there was no drift. `default2` was within 0.2% of `default`.

| Variant | What it changes | Qwen3.5-4B Q4_0 tok/s | Qwen3-4B Q4_0 tok/s | Text |
|---|---|---|---|---|
| default (unset) | — | 24.55 | 28.60 | = stock |
| **2** | lean dequant: one uint per 4 weight bytes, two masks, the −8 folded into one `8·Σb` term, per-thread base addressing | **27.81 (+13%)** | **33.69 (+18%)** | identical |
| 3 | load-first, two K-steps per call | 24.30 (−1%) | 28.29 (−1%) | identical |
| 2+3 | — | 26.56 (+8%) | 31.66 (+11%) | identical |
| 1 | split-K: 256-thread (4-wave) workgroups instead of one 64-thread wave | 15.01 (−39%) | 16.38 (−43%) | identical |
| 1+2 | — | 15.78 | 17.36 | identical |

- **Reading.** On gfx7 the Q4_0 mat-vec is limited by instruction issue and address math, not by too few waves.
  - Gfx7 compiler statistics for variant 2 (`prof/q40x/aco-gfx7-stats.txt`, RADV null device, Mesa 25.2.8): per 128 weights, 642 vs 773 ALU instructions, 40 vs 56 loads and 24 vs 36 waits. That trimming paid off directly.
  - Splitting K across 4 waves (variant 1) adds a shared-memory reduction and a barrier per row group, which costs far more than the extra waves gain. That is the opposite of the §2k guess, so "more waves" is not the lever either. Fewer instructions per weight is.
- **Combined with §2l.** Qwen3-4B Q4_0 with variant 2 runs at 33.7 tok/s, against 22.5 for the Q4_K_M we started with: about +50% on the same model and machine.
- **Note.** The script printed "did not log the variant line" for each variant. That is harmless: llama-bench hides INFO logs. The speed changes show each variant was active.
- **Next.** Variant 2 is worth upstreaming as the default for Q4_0 on AMD GCN without int8 dot. It first needs re-checking on current llama.cpp master, then re-running on another GCN chip.

**New micro models (stock `~/llama.cpp-rm`, no variant; tg64 `-r 3`, pp512 `-r 2`).**
- Downloads came from `prof/models/jobs-2026-11-30.txt` via `prof/q4w/fetch-q4_0.sh`. Each file is sha256-checked against its LFS oid and has a `LICENSE_RECEIPT.txt`. All are Apache-2.0 and ungated.
- Candidate list and licence notes: `docs/research/micro-model-candidates-2026-11.md`.
- Every model produced sensible greedy text, so all architectures work on this build.

| Model | File | tg64 tok/s | pp512 tok/s |
|---|---|---|---|
| Qwen3.5-0.8B | Q4_0 | 87.7 | 1008 |
| Qwen3.5-0.8B | Q8_0 | 86.1 | 1011 |
| Qwen3.5-2B | Q4_0 | 51.8 | 435 |
| MiniCPM5-2B | Q4_0 (bartowski) | 46.1 | 296 |
| granite-4.2-3b | Q4_0 (IBM, no imatrix) | 32.3 | 189 |
| FrogNano-4B-2609 (coding) | Q4_0 (bartowski, imatrix) | 24.8 | 171 |

- At 0.8B, Q8_0 is as fast as Q4_0. A model that small is not limited by weight reads, so use Q8_0 there for quality.
- FrogNano's GGUF card says MIT, while Microsoft's upstream says Apache-2.0. The receipt records both; the upstream licence governs.
- Research notes for the next steps (ternary Q2_0 Bonsai-2 9B, a newer llama.cpp/Mesa, n-gram speculation, measuring the bandwidth ceiling): `docs/research/micro-device-methods-2026-11.md`.

## 2q. Lean Q4_0 mat-vec on current llama.cpp master: holds, +5–16% (2026-12-01, kernel #4, GTT 5632 MiB)

- **Patch.** Variant 2 of §2m was ported to llama.cpp master `1f1e6cb` as a plain shader change, with no env var and no spec constant. A Q4_0-only `iter_q4_0()` is chosen by a macro, so `compute_outputs` and every other type are untouched.
  - File: `prof/q40x/q4_0-lean-master-1f1e6cb.patch`, 61 added and 3 removed lines in `mul_mat_vec.comp` only.
  - Local branch `q4_0-lean-mmv` in `rpc/llama.cpp-q40v2`, not pushed.
- **Victus RTX 4070 (Vulkan, int dot 0, so the dmmv path).**
  - `test-backend-ops` q4_0: MUL_MAT 106/106 and MUL_MAT_ID 112/112, the same as stock master.
  - Sabotage check: with the folded −8 changed to −7.9, MUL_MAT fell to 91/106. Restored and rebuilt, it was back to 106/106.
  - Cache-resident kernel (q4_0 m=4096 n=1 k=14336): 71.4 and 72.5 µs stock against 65.5 and 65.9 µs patched, so about −9%.
- **PS4 Pro** (`prof/q40x/master-run.sh`). Stock and patched were built on thebe from the same `git archive` tarball. Log: `prof/q40x/master-logs/run.log`.
  - `test-backend-ops` q4_0 on the PS4 itself, both trees: MUL_MAT 106/106 and MUL_MAT_ID 112/112.
  - Hangs 0 → 0. Greedy text from patched matched stock for every model, and stock re-runs matched too.

| Model (Q4_0) | stock tg64 | patched tg64 | stock again | gain |
|---|---|---|---|---|
| Qwen3-4B | 28.58 | **33.15** | 28.62 | +16% |
| Qwen3.5-4B | 24.78 | **27.92** | 24.93 | +13% |
| Qwen3.5-2B | 52.64 | **57.85** | 52.65 | +10% |
| Qwen3.5-0.8B | 89.37 | **93.41** | 88.62 | +5% |

- **Reading.** The gain grows with model size. At 0.8B the mat-vecs are a smaller share of each token, as with Q8_0 equal to Q4_0 there (§2m). Master's stock numbers are the same as 244640b's (28.6 / 24.6), so nothing upstream had already closed the gap.
- **Bonsai-2 9B, upstream Q2_0 (ternary), stock master.** tg64 14.48 tok/s, pp512 90.3, sensible greedy text.
  - Same file and receipt as `~/models/prism-ml__Ternary-Bonsai-2-9B-gguf`, Apache-2.0.
  - The offload grep matched nothing, because llama-completion's log text differs. At 14.5 tok/s the run cannot have been on the Jaguar CPU, so it ran on the GPU.
  - That matches our best 9B so far (Qwen3.5-9B with MTP, 14.9 tok/s, §2m GTT section) at 2.56 GB instead of ~5 GB. A Q2_0 mat-vec tune is the obvious follow-up.
- **Next.** Upstream PR for the patch, which needs Scott's OK because it posts under his name. Then a second GCN chip if one turns up.

## 2r. Lean Q2_0 mat-vec: Bonsai-2 9B 14.5 → 20.1 tok/s (+38%). LFM models run (2026-12-01, kernel #4, GTT 5632 MiB)

- **Two variants were written by agents in parallel**, both on top of the §2q Q4_0 commit (master 1f1e6cb). Both are only in `mul_mat_vec.comp`; patches are in `prof/q20x/`.
  - **A** (`q2_0-lean-a.patch`): same thread layout as stock, 8 weights per thread per step, one u16 qs load.
    - Crumbs are split with `w = q | q<<12` and two `0x03030303` masks, then converted byte-wise.
    - The −1 is folded into one `Σb` per column, shared by all rows.
    - Addressing goes through a flat u16 view of the buffer from per-thread bases, so ACO stops rebuilding `ib*18` for every load.
  - **B** (`q2_0-wide-b.patch`): 16 weights (4 qs bytes) per thread per step, only when NUM_COLS == 1.
- **Static gfx7 counts** (RADV null device, Mesa 25.2.8), main loop per 128 weights per thread:

  | | VGPRs | waves/SIMD | VALU | VMEM | s_waitcnt |
  |---|---|---|---|---|---|
  | stock | 40 | 6 | 751 | 56 | 35 |
  | A | 40 | 6 | 506 | 40 | 20 |
  | B | 48 | 5 | 428 | 24 | 17 |

- **4070 (Vulkan, dmmv path).**
  - Both variants pass `test-backend-ops` q2_0 MUL_MAT 123/123 and MUL_MAT_ID 78/78. I re-ran these myself, not only the agents.
  - Sabotage checks: A at Σb×1.1 failed 25 of 123; B at ×1.5 failed every odd-k n=1 case.
  - B was also tested with extra temporary k values (64·odd, up to 12352) for partial last steps.
  - The 4070 can't separate them, because it is bandwidth-bound at n=1.
- **PS4** (`prof/q20x/q20x-run.sh`, log `prof/q20x/logs/run.log`). Stock is `~/llama.cpp-master-q40`, whose Q2_0 path is stock. Variants were built incrementally in `~/llama.cpp-q20x`, and each variant's `libggml-vulkan.so` has a distinct md5.
  - `test-backend-ops` q2_0 on the PS4: 123/123 and 78/78 for stock, A and B.
  - Hangs 0 → 0.

| Bonsai-2 9B Q2_0 | tg64 tok/s | text vs stock | pp512 |
|---|---|---|---|
| stock | 14.51 | — | 90.61 |
| **A (lean, 8/thread)** | **20.05 (+38%)** | identical | 90.67 |
| B (wide, 16/thread) | 16.98 (+17%) | identical | 90.65 |
| stock again | 14.49 | identical | — |

- **Reading.** Same lesson as Q4_0, but stronger: fewer instructions per weight *without losing occupancy* is the lever.
  - B cuts more instructions than A but drops from 6 to 5 waves per SIMD, and it lands well behind A. That fits §2k (wide loads lost) and §2m (split-K lost).
  - pp is unchanged, as expected, because prompt processing uses the matmul shaders, not mat-vec.
  - At 20 tok/s, a 2.56 GB ternary 9B is now the fastest 9B on the console: Qwen3.5-9B Q4_0 + MTP is 14.9.
  - Weight reads come to about 50 GB/s, against about 76 GB/s for Q4_0 Qwen3-4B, so there is still headroom. The remaining addressing cost is ~4 VALU per row-step.
- **Reference for §2p (HIP).** q4_0 m=4096 n=1 k=14336 `test-backend-ops perf` on the PS4: stock master **399.5 µs**, lean Q4_0 (§2q) **319.0 µs**. So the lean shader is −20% on this kernel, and HIP k10 (324 µs) is ~19% faster than stock Vulkan.
- **LFM models** (licence accepted by Scott 2026-12-01; receipts in each `~/models/LiquidAI__*` folder; fetch `prof/models/jobs-2026-12-01-lfm.txt`, commit 1509b76). Run on `~/llama.cpp-master-q40`, tg64 `-r 2`, pp512 `-r 1`, log `prof/models/lfm-logs/run.log`. Hangs 0 → 0.

| Model | File | tg64 tok/s | pp512 | greedy text |
|---|---|---|---|---|
| LFM2.5-230M | Q8_0 | 226.5 | 3166 | sensible |
| LFM2.5-350M | Q8_0 | 172.1 | 1973 | sensible |
| LFM2.5-1.2B-Thinking | Q4_0 | 108.5 | 615 | sensible, but it hedges |
| LFM3-1.7B | QAD Q4_0 | 69.9 | 424 | sensible |
| LFM2.5-2.6B | QAD Q4_0 | 51.0 | 263 | sensible |
| LFM2.5-8B-A1B (MoE, ~1B active) | Q4_0 | **59.2** | 299 | sensible |

  - Every LFM architecture (lfm2, lfm2moe, LFM3) works on Vulkan on gfx7, which was "UNCONFIRMED" in the candidates doc.
  - The 8B MoE runs at 59 tok/s, 4× Qwen3.5-9B, because only ~1B parameters are read per token. It is the best quality-per-speed option found so far, but quality has not been measured.
  - The GPU-layer grep was empty again (log text differs). The speeds rule out the CPU.
  - Licence: commercial use only while under USD 10M revenue (see the receipts).
- **Next.**
  - Fold A into the upstream PR, or make it a second PR after the Q4_0 one.
  - Try the same treatment on Q8_0 and on the MoE `mul_mat_vec_id` path, which LFM 8B-A1B uses.
  - Perplexity for Bonsai and LFM 8B-A1B.

## 4. Installing a test kernel from Linux (done on the Pro, 2026-11-25)

The payload hardcodes `bzImage` (it checks USB0, then USB1, then `/data/linux/boot`). We swapped from the running Linux
through the shared `/dev/mapper/ps4hdd` UFS2 mount (`CONFIG_UFS_FS_WRITE=y`, which the root image already relies on):
1. Verify the current `bzImage` against the backup.
2. Write `bzImage-new`, `sync`, drop caches, verify sha256 from disk.
3. Rename `bzImage` → `bzImage-stock` and `bzImage-new` → `bzImage`; verify again from disk.

Zero UFS/I/O errors in dmesg. Rollback: rename back from Linux, or over GoldHEN FTP with `tools/ps4-ftp-kernel.sh rollback`.
The initramfs only *mounts* an existing `/ps4hdd/app/linux.img`. Reinstalling (`install-linux-int.sh`) is manual and
requires typing `YES`, so reboots don't wipe the install.

## Next

1. ~~Boot the KFD kernel~~ ✅ booted. ~~kfdtest~~ ✅ (§2c).
2. ~~Mesa ACO patch~~ ✅ (§2b): vkbisect 12/12 OK, llama.cpp runs.
3. ROCr user space: ✅ `hsa_init` sees gfx701. ❌ Stock ROCr can't dispatch, because the MEC firmware has no AQL (§2c).
   ✅ pm4bridge dispatches clang kernels on PM4 queues instead (§2d), re-verified 2026-11-26 (§2g).
   ~~Open: a HIP-like front end over pm4bridge.~~ ✅ softaql (§2n): stock HSA API dispatches via software AQL. HIP (CLR) runs over it (§2o).
   Open: HIP through CLR (gfx7 device entry, FLAT-free codegen), scratch.
3b. ~~Fix the KFD queue hang under memory pressure (§2g)~~ ✅ fix 0006 (§2l): the queue survives evict/restore, 160/160 bit-exact. Open: a long soak run.
3c. Explain the pp128 drop on the KFD kernel (1164 → 790, §2); tg is unchanged.
4. Benchmarks: Linux Vulkan vs Garlic on the same Pro, same model.
5. Expose the Pro's packed FP16 to RADV/LLVM.
6. Two-PS4 split: `rpc-server` on a second console, head node on the Pro → run a 14B across both (§2e).
   ✅ Stand-in done with the Victus as the second node (§2h): Phi-4 14B at 5.97 tok/s. ❌ Qwen3-14B Q4_K_M DeviceLost at load.
   **Shelved 2026-11-27 (Scott): not worth it.** A split adds memory, not speed. Ten Pros could hold a 70B Q4, but at
   an estimated ~0.8 tok/s. Focus moves to making micro models (≤ ~4 GiB, fully on one console's GPU) faster.
7. ~~Wide-load q4_K shader~~ ❌ slower on gfx7, −7 to −18% (§2k). ✅ Q4_0 runs +24–27% faster than Q4_K_M; on the fair pair (Qwen3.5-4B, same quantizer) its PPL matches (9.06 vs 9.09, §2l). Prefer imatrix Q4_0.
8. ~~More GPU memory~~ ✅ GTT 5.5 GiB via `ttm.pages_limit` (§2m): Qwen3.5-9B Q4_0 fully on GPU, 14.9 tok/s.
   Speculative decoding (MTP, draft model) ✅ tested, small gain at best (§2m). Open: cut per-token submission count.
8. ✅ Q4_0 shader variant 2 (lean dequant) is +13–18% (§2m), and it holds on current master: +5–16%, PS4 tests pass (§2q). Next: upstream PR (Scott OK), second GCN chip. ❌ The split-K / more-waves variant is −40%.
9. Next from the research (§2m): Bonsai-2 9B ternary Q2_0 on a current llama.cpp build, n-gram speculation, and a bandwidth-ceiling microbenchmark.
