# qdec: minimal HIP decoder for Qwen3-4B Q4_0 on the PS4 Pro (gfx701)

Phase 1 of the "own decoder" route (panel report F5). The goal of this phase is
**correctness, not speed**: greedy decoding, batch 1, context up to 1024, every
kernel simple and unfused, and a CPU reference to compare against.

**Nothing here has run on a GPU yet.** Everything in "Verified locally" below
was done on the workstation, with the GPU kernels executed on the CPU.

## Files

| File | What it is |
|---|---|
| `qdec.hip` | Host program: GGUF load, CPU reference, GPU decode loop, `--check`, `--selftest`. |
| `qdec_kernels.hip` | The nine device kernels, one file. |
| `qdec_dev.h` | Portability layer. HIP build: real kernels. `QDEC_EMU` build: the same kernel source run on the CPU, one fiber per work-item, with real barrier semantics. |
| `gguf.h` | GGUF v2/v3 reader (mmap) and row dequantizers. |
| `build.sh` | Device build + audits (same flags as `../q40/build.sh`), host build, embedded-object comparison. |
| `build-emu.sh` | Builds `qdec-emu` (no HIP, no GPU). `build.sh` runs it and its selftest first. |
| `run.sh` | PS4 runner: softaql environment, timeout, GPU-trouble count before and after each step. |

No tokenizer: prompt token ids go in with `--tokens 1,2,3`, generated ids come
out on the `generated ids:` line. Use llama.cpp's `llama-tokenize` on the
console for both directions.

## Model graph (verified against llama.cpp `src/models/qwen3.cpp`)

Per layer, pre-norm:

1. `xn = RMSNorm(h) * attn_norm`
2. `q = Wq xn` (n_head x head_dim), `k = Wk xn`, `v = Wv xn` (n_head_kv x head_dim), no biases
3. per head: `RMSNorm(head_dim) * attn_q_norm` (or `attn_k_norm`), then RoPE
4. attention with `scale = 1/sqrt(head_dim)`, grouped queries (query head `h` uses KV head `h / (n_head/n_head_kv)`)
5. `h += Wo att`
6. `xn = RMSNorm(h) * ffn_norm`; `h += Wdown (silu(Wgate xn) * (Wup xn))`

Then `RMSNorm(h) * output_norm` and the LM head.

- RoPE is NeoX style for `qwen3` (`llama_model_rope_type`, llama-model.cpp):
  element `p` pairs with `p + head_dim/2`. The angle table is built the way
  ggml builds it (`theta_0 = pos`, `theta_{i+1} = theta_i * base^(-2/head_dim)`,
  all fp32), on the CPU, once, for every position up to the context size.
- The output matrix is `output.weight` if the file has one, otherwise
  `token_embd.weight` (tied). Both cases are handled; the load line says which.
- Other architectures are refused (`qwen35` has a different graph).
- Any tensor the graph does not use (a bias, an extra head) stops the load,
  because ignoring it would give wrong output.

## Tensor types

`--info` prints every tensor (name, type, shape) and a per-role summary; the
summary is also printed at every load. That is the answer to "is the output /
embedding matrix Q4_0 in this file".

| Type in the file | CPU reference | GPU |
|---|---|---|
| Q4_0 matrix | native 18-byte blocks | repacked at load to k10's layout: one fp16 scale array + one aligned quant-dword array |
| Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 matrix | dequantized row by row | dequantized at load to **dense fp16** (2 bytes per weight), `qd_matvec_f16` |
| F32/F16 norm vectors | fp32 | fp32 |
| anything else (Q2_K, Q3_K, IQ*, ...) | refused with the tensor name | refused |

Notes:

- Unsloth "Q4_0" files are mixed. The Qwen3.5-4B Q4_0 file on the workstation
  has a Q6_K `token_embd`, four Q4_1 and one Q8_0 matrix. The Qwen3-4B Q4_0
  file was not available locally; `./run.sh info` on the console shows its mix.
- A Q6_K tied embedding/head costs 742 MiB as dense fp16 (Q4_0: 209 MiB) and
  runs through the slower dense kernel. The load line reports it.
- fp16 rounding of a dequantized weight is about 1e-3 relative at layer outputs.
  That is the only place the GPU path uses different numbers from llama.cpp.
- `--requant-q40` re-quantizes every non-Q4_0 matrix to Q4_0 with ggml's
  reference quantizer. It is lossy (output differs from llama.cpp); it exists
  to save memory and to exercise the Q4_0 kernel on files that are not Q4_0.
- The embedding row is dequantized on the CPU (one row) and copied to the device.

## Kernels (`qdec_kernels.hip`)

All: 1-D grid of whole workgroups, no FLAT, no scratch, no shuffles, no
atomics, no printf, no library calls (sqrt is `v_rsq`/`v_sqrt`, exp is an
inline polynomial `qd_exp`, measured worst error 9.8e-8 relative over
[-87, 88]). Reductions go through LDS with `s_barrier`.

| Kernel | Grid x block | What it does |
|---|---|---|
| `qd_matvec_q40<4>` | ceil(N/4) x 64 | k10 from `../q40/q40mv.hip`: 4 rows per wave share the x loads, one aligned quant dword per lane, zero point folded into `8*sum(x)`. Tail rows handled by clamping the row index (any N). K must be a multiple of 32. |
| `qd_matvec_f16<4>` | ceil(N/4) x 64 | Dense fp16 weights, 8 per lane step (one `uint4`). Same tail rule. K multiple of 8. |
| `qd_rmsnorm` | 1 x 256 | Sum of squares over LDS, then `x * g / sqrt(mean + eps)`. |
| `qd_headnorm_rope` | heads x 64 | Per-head RMSNorm with gain, then NeoX rotation. For K the output pointer is the KV-cache slot. |
| `qd_attn` | n_head x 256 | One query. One thread per cached position computes `scale * q.k`; scores live in LDS (4 KiB, hence the 1024 limit); LDS max; `exp(score - max)`; LDS sum; one thread per output element sums `w[p] * v[p]`. |
| `qd_silu_mul` | ceil(n/64) x 64 | `silu(gate) * up`. |
| `qd_add` | ceil(n/64) x 64 | `y += x`. |
| `qd_argmax` | 1 x 256 | Greedy pick over the logits (lowest index wins ties, -1 if all NaN), so only 8 bytes come back per token instead of 608 KiB from write-combined memory. |
| `qd_nop` | 1 x 64 | Launch-overhead and queue probe. |

**KV-cache append** has no kernel of its own: `Wv xn` writes straight into the
V slot for this position, and `qd_headnorm_rope` writes the rotated K straight
into the K slot.

### Launches per token

Per layer: 2 `rmsnorm` + 7 mat-vecs + 2 `headnorm_rope` + 1 `attn` + 1
`silu_mul` + 2 `add` = **15**.

- 36 layers: **540** launches (every prompt token except the last stops here).
- Last prompt token and every generated token: + final norm + LM head + argmax = **543**.
- Per token there is one small host-to-device copy (the embedding row, 10 KiB)
  and one 4-byte device-to-host copy (the token id).

This is three times the fused F5 design (181); fusing is phase 2. At about
15 us per launch that is roughly 8 ms per token of launch overhead alone, so
expect phase 1 to be slower than Vulkan.

### Waiting on the queue (`--sync`)

- `layer` (default): `hipDeviceSynchronize` after every layer, so at most 15
  dispatches are outstanding. This stays below softaql's PM4 ring-full path,
  which has never run (report F9, item 1).
- `token`: one wait per token, 543 dispatches outstanding. This **will** go
  through the ring-full path. Try it only after `./run.sh nop 300 0` passes.
- `launch`: wait after every launch (slow, for locating a bad dispatch).

A watchdog thread exits with code 124 and names the last stage (kernel name
and layer) if nothing progresses for `--watchdog` seconds (default 60).
`run.sh` adds the outer `timeout`.

## Memory

Device memory comes from a bump allocator over 256 MiB `hipMalloc` slabs
(`--slab-mb`), so the weights are about 9 buffer objects, not 500.

| Item (Qwen3-4B, all matrices Q4_0) | Size |
|---|---|
| Weights, repacked | 2158 MiB (9 slabs = 2304 MiB) |
| KV cache | 0.28 MiB per position: 18 MiB at ctx 64, 288 MiB at ctx 1024 |
| Activations, norm gains, RoPE table, logits | under 6 MiB |

- The context defaults to prompt + N; `--ctx` sets it (maximum 1024).
- After the upload the GPU path asks the kernel to drop the model's page-cache
  copy (`--keep-page-cache` turns that off). `--check` cannot do that: it keeps
  the file mapped for the CPU reference, so during `--check` the model is in
  memory twice (page cache, reclaimable, plus device memory).
- All device memory is freed before exit.

## `--check`

Runs the CPU reference and the GPU path over the same token sequence (the
CPU's greedy tokens feed both) and compares, at every position:

- all 15 intermediate results of every layer (GPU waits and copies back after
  each launch),
- the final norm and the full logits,
- the two greedy token sequences.

Reported error: `max_abs = max|gpu - cpu|` and `max_rel = max_abs / max|cpu|`
over the vector. Output: one line per position, a per-layer table (layer
outputs), a per-op table (worst layer), the first layer/op above tolerance,
both id lists, and `PASS`/`FAIL`. Exit code 1 on: any non-finite value, any
`max_rel` above `--tol` (default 5e-4), or a token mismatch that is not a
near tie (CPU top-2 margin larger than 4x the logit error).

When the file has non-Q4_0 matrices, `--check` makes the CPU reference use the
same fp16-rounded weights as the GPU, so the table shows kernel error only.
Plain `--cpu` uses exact dequantized weights.

Each path keeps its own hidden state, so errors accumulate through the layers.
Under emulation the accumulated error stays near 2e-5.

## Verified locally (workstation, clang 20.1.8, g++ 15, no GPU)

- `./build.sh` passes: device-only gfx701 compile with the q40 flags
  (`-flat-for-global`, `-unaligned-access-mode` off, `-enable-ds128` off),
  no ignored target feature, **FLAT = 0, private segment 0 in all 9 kernels,
  no dynamic stack, no calls, no atomics, no 96/128-bit LDS access**; host side
  compiles against the HIP 6.4.4 headers (object only, not linked).
- Dequantizers: bit-exact against gguf-py on real tensors for Q4_0, Q4_1, Q8_0,
  Q4_K, Q5_K, Q6_K and F32.
- CPU reference on Qwen's own Qwen3-4B Q4_K_M file: prompt ids for "The
  capital of France is" give " Paris. Paris is a city in France. So, the".
  So the graph, QK-norm, NeoX RoPE, GQA and tied head are right.
- Kernel logic under emulation (`./qdec-emu --selftest`): 33 cases pass,
  including ragged shapes (N=1, 3, 7, 4097; K=32, 2592, 2600), T = 1, 2, 65,
  300, 1024, a peaked softmax, argmax ties and all-NaN. Outputs are
  NaN-poisoned before each launch.
- Whole model under emulation, `--check`, Qwen3-4B:
  - with `--requant-q40` (all 253 matrices through `qd_matvec_q40`): 6
    positions, worst `max_rel` 2.2e-5, tokens identical;
  - without (all 253 through `qd_matvec_f16`): 4 positions, worst `max_rel`
    2.4e-5, tokens identical;
  - plain GPU-path generation under emulation (`--sync token`, 543 launches
    per token) gives the same ids as `--cpu`.

## Not verified

- **No GPU run of any kind.** FLAT, alignment, scratch and softaql behaviour
  are only checked through the compiler output.
- The audit above is clang 20's code. The console builds with clang 23, whose
  code generation differs; `./build.sh` on the console is the authority.
- The real target file (unsloth Qwen3-4B Q4_0) was not on the workstation.
- Not compared token-for-token with llama.cpp (the local `llama-cli` is
  chat-only). Expect small differences anyway: llama.cpp's CPU backend
  quantizes activations to 8 bits for Q4_0 mat-vecs; compare with the Vulkan
  build at temperature 0 and expect divergence only at near ties.
- The emulation runs the lanes of a workgroup one after another, so it proves
  barrier counts and index math, not freedom from races. The LDS access
  pattern was reviewed by hand (each tree step reads `[offset, 2*offset)` and
  writes `[0, offset)`; the max and the sum use separate arrays).
- Q5_0, F16 and BF16 dequantizers have no real-file test.
- CPU reference speed on the Jaguar cores is unknown (0.8 s per token on the
  16-thread workstation; expect several seconds per token on the console).

### First uses on this GPU (things k10 did not exercise)

1. Kernel output read by the next dispatch from the same write-combined
   buffer, 543 times per token (F9 item 6).
2. `hipMemcpy` to and from addresses inside a larger allocation.
3. In `qd_attn`: a scalar (`s_load_dwordx4`) read of the query vector, which
   the compiler emits because the address is the same in every lane; and LDS
   arrays of 4 KiB indexed by a loop variable.
4. `v_rsq_f32`, `v_rcp_f32`, float-to-int conversion (`qd_exp`).
5. 16-byte loads (`buffer_load_dwordx4`) of fp16 weights and of K-cache rows;
   all are 16-byte aligned by construction (256-byte aligned buffers, row
   sizes multiples of 16 bytes).
6. Roughly 2.3 GiB of write-combined buffer objects alive at once.

`build.sh` prints the memory instructions each kernel uses, so a change after
the clang 23 build is visible.

## PS4 test order

Build on the console first: `./build.sh` (must end in `PASS (qdec executable
built ...)`; read the audit lines). Get prompt ids from `llama-tokenize`.

```sh
export MODEL=/path/to/Qwen3-4B-Q4_0.gguf
export TOKENS=785,6722,315,9625,374     # example: "The capital of France is"
```

Each step is one process with a timeout; `run.sh` stops at the first non-zero
exit or new GPU-trouble line. Do not go on after a failure. Two hangs in one
boot means reboot (F9).

| # | Command | GPU | What it answers | Pass |
|---|---|---|---|---|
| 0 | `./run.sh info` | no | Tensor types of the file, hyperparameters, tied or not. | Loads; note every non-Q4_0 matrix. |
| 1 | `./run.sh cpu 8` | no | CPU reference on the console. Decode the ids with llama.cpp. | Sensible text. |
| 2 | `./run.sh selftest` | yes | Every kernel alone, small shapes first, against the CPU. | 33 cases PASS, trouble count unchanged. |
| 3 | `./run.sh nop 64 0` | yes | Launch overhead; 64 outstanding dispatches. | PASS; note `us_per_launch`. |
| 4 | `./run.sh check 1` | yes | Whole model, prompt positions + 1 token, per-layer and per-op errors. | PASS, tokens equal. |
| 5 | `./run.sh check 16` | yes | Same, 16 tokens. | PASS. |
| 6 | `./run.sh check 64` | yes | Same, 64 tokens. | PASS. |
| 7 | `./run.sh gen 64` | yes | Timing: ms per token, launches per token. | Ids equal to step 6's GPU ids. |

`./run.sh ladder` runs 0 to 7 in order. Later, separately:

- `./run.sh nop 300 0`, then `./run.sh nop 2000 0`: the PM4 ring-full path.
- `QDEC_ARGS="--sync token" ./run.sh gen 64`: one wait per token.
- `--ctx 1024` runs: attention at depth.

If step 4 fails, the "first op above tolerance" line names the layer and the
kernel. If a step hangs, exit code 124 and the log's `WATCHDOG` line name the
last launch.

Memory before step 4: the model is in memory twice during `--check` (about
2.4 GiB page cache + 2.3 GiB device). `run.sh` prints MemFree/MemAvailable
before and after each step. Stop if MemAvailable is under 1 GiB.

## Next (not in this phase)

- Fuse RMSNorm into the following mat-vecs, residual into O/down, gate+up+SwiGLU
  (F5: 5 launches per layer).
- Fewer or batched waits; launch cost.
- A k10-style kernel for Q4_1 (scale and offset), so mixed files do not need
  fp16.
- Position-parallel V sum in the attention kernel.
