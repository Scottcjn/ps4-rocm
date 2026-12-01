# q40x: Q4_0 mat-vec variants for gfx7 (2026-11-30)

**Status: built and checked for correctness on the Victus RTX 4070. Not yet run on thebe.** The 4070 numbers below are only a sanity check.

## Why

- §2i–2l: Q4_0 is our fastest 4-bit format on the PS4. Its tg still reads only about 66 GB/s against a 218 GB/s peak.
- The q4_K wide-load result (§2k) says gfx7 wants more threads and wavefronts in flight, not fewer threads doing wider loads.
- How stock 244640b runs Q4_0 dmmv on AMD GCN:
  - Shader: `mul_mat_vec.comp` with `K_PER_ITER=8`.
  - Workgroup: one subgroup, 64 threads. `ggml_vk_get_dequantize_mul_mat_vec` picks `DMMV_WG_SIZE_LARGE` only for NVIDIA (Turing and newer) and Intel.
  - Reduction: `subgroupAdd` with no shared memory.
  - Rows: 4 per workgroup (`2*rm_stdq`).
- That gives one wavefront per 4 output rows. On Qwen3-4B (PS4 Pro: 36 CUs × 4 SIMDs = 144 SIMDs), at most:

  | matrix | m × k | waves | waves/SIMD |
  |---|---|---|---|
  | attn k/v | 1024 × 2560 | 256 | 1.8 |
  | attn out, ffn down | 2560 × 4096 / 9728 | 640 | 4.4 |
  | attn q | 4096 × 2560 | 1024 | 7.1 |
  | ffn gate/up | 9728 × 2560 | 2432 | 16.9 |

  For every matrix except gate/up, the grid itself is too small to fill the 6–10 waves per SIMD that GCN needs to hide memory latency.
- The VALU is not the limit. Static ACO counts (below): stock does ~6 VALU per weight. At 36 CUs × 911 MHz that caps out around 350 G weights/s, and we observe ~117 G weights/s. That leaves latency hiding.

## Variants

All three are behind `GGML_VK_Q40_VARIANT`. When it is unset or empty, the code is unchanged: the shader takes the stock `iter()` path because the spec constant `Q40X_MODE=0` removes the new code.

- Each digit 1..3 turns one variant on, and digits combine: `1`, `2`, `3`, `12`, `1,3`, `123`.
- Any other character makes the whole variable ignored, with a warning.
- The variable is read once per process. The load prints `ggml_vulkan: GGML_VK_Q40_VARIANT=… (split-K wg=…, lean dequant=…, load-first x2=…)`.
- Only Q4_0 is touched: `mul_mat_vec_q4_0_{f32,f16}_f32` and `mul_mat_vec_id_q4_0_f32`. The integer-dot (q8_1) path is not changed.

| var | what | where | why it might help gfx7 |
|---|---|---|---|
| **1** | **Split-K workgroups.** Q4_0 always uses the existing `DMMV_WG_SIZE_LARGE` pipeline: 4 subgroups = 256 threads per workgroup, same 4 rows, K split 4 ways, hybrid subgroupAdd + 4 KiB shared-memory reduction. | `ggml-vulkan.cpp`, dispatch only; no shader change | 4× the wavefronts for the same rows. The k/v, o and down matrices go from 1.8–4.4 to 7–18 waves/SIMD. VGPRs are unchanged (40). Cost: one barrier plus an LDS reduce per workgroup. On k=2560 the last K-iteration is only 25% occupied (2560 = 1.25 × 2048). |
| **2** | **Lean dequant + lean addressing.** The 4 qs bytes become one uint. Two `& 0x0F0F0F0F` masks split the nibbles, and each byte converts with one op (`v_cvt_f32_ubyteN`). The −8 offset is folded into one `8·Σb` per column, shared by all rows. Block and B indices come from per-thread bases plus a row stride plus a step, instead of `(row*ncols+col)/32` for every load. | shader, `Q40X_MODE` bit 2 | Fewer instructions between loads, so each wave reaches its next load sooner. Per 128 weights: 642 vs 773 VALU (−17%) and 40 vs 56 VMEM instructions (−29%). The two u16 qs loads merge into one `dwordx2` + `v_alignbyte`. Cost: 48 VGPRs → 5 waves/SIMD cap (stock 6). |
| **3** | **Load-first, two K-steps per call, independent accumulators.** Every A (qs + scale) and B load for 2 K-iterations × all rows is issued before any math. Step 2 accumulates into separate registers. The stock 4-iteration unroll is kept (2 calls × 2 steps). | shader, `Q40X_MODE` bit 1 | More loads in flight per wave with the same thread layout and wave count (the opposite of §2k's fewer threads with wider loads). It does what it intends: 13 `s_waitcnt` per 128 weights vs 36. Side effect: the qs load is also the merged `dwordx2` form. Cost: 64 VGPRs → 4 waves/SIMD cap, which can only hurt gate/up (the one grid-rich matrix). |

Promising combos: `12` (more waves plus fewer instructions) and `13`. The VGPR cost of 3 can eat into 1's extra waves, so `13` is a real test, not a sure gain.

## Correctness (Victus RTX 4070, Vulkan, NVIDIA 580 driver)

- Run with `VK_ICD_FILENAMES=nvidia_icd.json GGML_VK_VISIBLE_DEVICES=0`, so the only Vulkan device is the 4070; the 780M was never opened. The driver reports `int dot: 0`, so the Q4_0 mat-vec runs the dmmv shaders, as on the PS4.
- Command: `test-backend-ops test -b Vulkan0 -o MUL_MAT -p q4_0`, and the same with `-o MUL_MAT_ID`. The cases include f32 and f16 B, n=1..16, k from 96 to 14336 (tails and partial unrolls), and MoE ids.

| GGML_VK_Q40_VARIANT | MUL_MAT | MUL_MAT_ID |
|---|---|---|
| unset | 105/105 | 112/112 |
| 1, 2, 3, 12, 13, 23, 123 | 105/105 each | 112/112 each |
| 2 / 123 with RM_STDQ=1 and 4 | 105/105 | — |

- **Sabotage check.** I changed the −8 to −7.9 in the variant code only. Variant 2 then failed 15/105 and variant 3 failed 2/105; unset still passed. So the tests really do run the new paths. The change was reverted and rebuilt before all the numbers here.

## 4070 numbers (sanity only)

- Model: TinyLlama-1.1B requantized Q4_K_M → Q4_0 with `llama-quantize --allow-requantize`. It lives in scratch only; source receipt: `~/models/tinyllama-1.1b-chat-v1.0-hf/LICENSE_RECEIPT.txt`, Apache-2.0. No Q4_0 file under 2 GB existed locally.
- tg64, `-fa 0`, `-r 5`, two rounds, tok/s:

| var | unset | 1 | 2 | 3 | 12 | 13 | 23 | 123 |
|---|---|---|---|---|---|---|---|---|
| round 1 | 304.7 | 307.5 | 307.5 | 304.8 | 308.6 | 304.6 | 290.6 (sd 15) | 306.4 |
| round 2 | 300.9 (sd 14) | 306.5 | 307.4 | 304.6 | 308.3 | 304.3 | 306.4 | 302.0 |

- tg is DRAM-bound on the 4070. 640 MB × 305 ≈ 195 GB/s against a ~256 GB/s peak. The per-kernel perf logger showed every variant within ±3% of the unset run, about the same as unset-vs-unset drift. **The 4070 cannot tell these variants apart in tg.**
- One cache-resident kernel: `test-backend-ops perf`, q4_0 m=4096 n=1 k=14336. The 33 MB matrix fits mostly in the 4070's L2, so this is not DRAM-bound.

| var | unset | 1 | 2 | 3 | 12 | 13 | 23 | 123 |
|---|---|---|---|---|---|---|---|---|
| µs/run | 72.7 | 73.4 | **65.7** | 115.7 | 66.5 | 115.6 | 84.0 | 83.5 |

- On NVIDIA, variant 2 is 10% faster when not memory-bound. **Variant 3 is 59% slower.** I did not dig into the NVIDIA cause; the likely one is the 2× live registers costing occupancy.
- Variant 1 is a no-op here: NVIDIA already picks the LARGE workgroup for this shape.
- Variant 3 is still worth the PS4 run, because the gfx7 reasoning (grid-limited waves) differs, but treat it as the most likely loser.

## Static gfx7 code (ACO, no GPU used)

- `aco-gfx7-stats.txt` comes from compiling the built SPIR-V with RADV's null device. Tool: `pipestat.c`, a 60-line Vulkan program that only creates the pipeline, with `RADV_FORCE_FAMILY=hawaii RADV_DEBUG=shaders,shaderstats`.
- It ran under `bwrap --dev /dev`, so no `/dev/dri`, `/dev/kfd` or NVIDIA node existed. No hardware was touched.
- Mesa is the Victus's 25.2.8, not mesa-ps4, so the counts are indicative only.
- Main loop, per thread per 128 weights (4 rows × 4 K-iterations):

| config | VGPRs | waves/SIMD cap | instr | VMEM | VALU | s_waitcnt |
|---|---|---|---|---|---|---|
| stock | 40 | 6 | 882 | 56 | 773 | 36 |
| var 2 | 48 | 5 | 726 | 40 | 642 | 24 |
| var 3 | 64 | 4 | 925 | 40 | 857 | 13 |
| var 2+3 | 64 | 4 | 713 | 40 | 633 | 22 |
| var 1 (LARGE wg, stock shader) | 40 | 6 | 880 | 56 | 773 | 34 (+4 KiB LDS) |

- **Addressing is still a big share of the VALU.** Even in variant 2, about 75 `v_add_co_u32` + 53 shifts per 128 weights remain. ACO rebuilds `ib*18` and the unaligned-dword fix-up (`and -4`, `alignbyte`) for every load, and never folds the constant step into the MUBUF immediate offset.
- The cause is the 18-byte Q4_0 block (2-byte aligned qs). Fixing it means repacking weights at load time (a separate d array plus 16-byte qs). That is a bigger change and is not attempted here.

## Files

- `q40x-on-rm.patch`: **use this on thebe.** It applies on top of `prof/rm/rm-override-244640b.patch`, which `~/llama.cpp-rm` already has. Verified: `git archive 244640b` + rm patch + this patch gives a byte-identical `ggml/src/ggml-vulkan` to the Victus test tree.
- `q40x-244640b.patch`: the full diff against 244640b. It includes the rm-override hunk, so it applies to a pristine 244640b. Also verified identical.
- `q40x-run.sh`: the thebe A/B script. Not run.
  1. Upload `q40x-on-rm.patch` to `~/benchlogs/q40x/` first.
  2. It copies `~/llama.cpp-rm` → `~/llama.cpp-q40x`, dry-runs and then applies the patch, and builds llama-bench and llama-completion.
  3. For Qwen3.5-4B-Q4_0 and Qwen3-4B-Q4_0 it runs: stock rm tree; q40x unset; variants 1, 2, 3; combos `12` and `23`; q40x unset again (drift check). Each run is tg64 `-fa 0 -r 3` plus greedy 32-token text compared with the unset run. It logs whether each run printed the variant line.
  4. It aborts on any new ring timeout or preemption line.
  5. It exports the ps4 ICD and `GGML_VK_PREFER_HOST_MEMORY=1`.
  6. `BUILD_ONLY=1` builds without touching the GPU. `VARIANTS=` and `COMBOS=` override the lists, e.g. `COMBOS="12 13 123"`.
- `pipestat.c`, `blocks.py`: the static-analysis tools above.

## Unsure / not checked

- **Reduction mode on the PS4.** I assumed RADV gfx7 reports subgroup arithmetic, so stock uses `subgroup_no_shmem` with 64 threads. If it does not, stock and variant 1 both use the shared-memory tree reduction, with 64 and 256 threads. Both paths compile and pass on the 4070, but only the subgroup ones were run there.
- **Greedy text.** It may differ from stock under variants 2 and 3, because the float sum order changes: −8·Σb is folded, and step 2 has its own accumulator. A text difference alone is not a failure. Check `test-backend-ops` on thebe if one appears (it is not built by the script).
- **The thebe source.** The script assumes `~/llama.cpp-rm`'s `mul_mat_vec.comp`, `ggml-vulkan.cpp` and `ggml-vulkan-types.h` are stock 244640b plus the rm patch. If not, the dry-run catches it and the script aborts before building.
- **The script.** `q40x-run.sh` was only syntax-checked (`bash -n`).
- **CSV columns.** The `llama-bench -o csv` column positions (avg_ts = second-to-last) are copied from `q4w-run.sh` as-is.

## PS4 Pro result (2026-12-01)

Variant 2 measured +13% (Qwen3.5-4B Q4_0, 24.55 → 27.81 tok/s) and +18% (Qwen3-4B Q4_0, 28.60 → 33.69). Variant 3 measured −1%, and variant 1 measured −39% to −43%. Greedy text was identical for every variant, with no GPU hangs. Full table in docs/FINDINGS.md §2m.
