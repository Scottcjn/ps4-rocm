# Methods for fast LLM inference on small, bandwidth-limited devices

Date written: 2026-11-30. Web research only. Nothing was run on the PS4.

Target: PS4 Pro, Linux, GCN2 (gfx7), about 218 GB/s shared GDDR5, 8 GB, llama.cpp Vulkan (RADV/ACO), no packed int8 dot, so llama.cpp uses its dequant mat-vec shaders. Models up to about 4 GiB.

## How to read this

Every claim has a tag.

- MEASURED = someone posted numbers (the source is linked).
- CLAIMED = the author says so, no independent numbers.
- SPECULATION = my inference. Treat it as a hypothesis.

Limits of this research:
- Search tool summaries were my first pass. I opened the primary pages for the key items (PRs, model cards, READMEs). Where I did not, I say so.
- tweaktown returned 403. I used hwbusters and the project README instead.
- I could not find any llama.cpp Vulkan benchmark on a real PS4 or on gfx7 in 2026. The closest is a FirePro W8100 (Hawaii, gfx7).
- Some PR pages were long. I read only the first part of them. Later comments may change the picture.

---

## 0. Three findings that matter most

### 0.1 A PS4 project already runs Qwen3.5-9B much faster than we do (MEASURED by its author)

"Garlic LLM" (GPLv3, github.com/leonardo-alegria/garlic-llm, site garlicllm.dev) runs Qwen3.5-9B on a jailbroken PS4 with hand-written GCN compute kernels. It writes PM4 command buffers directly. It does not use llama.cpp or Vulkan.

- Weights: 4-bit for most matrices, about 3.5 bits per weight for the two big MLP matrices (gate and up). KV cache is 4-bit. Model is 4.32 GiB, or 4.52 GiB with the MTP head. Context fixed at 16K.
- Base and Slim PS4: 31-39 tok/s chat, up to 43 on code. Voice mode drops to about 22 tok/s.
- PS4 Pro: up to 45 tok/s in "base mode", up to 60 tok/s in native Pro mode (test build 1.21).
- Speed comes from custom kernels plus Qwen3.5's own MTP head, drafting up to 2 tokens.
- Sources: [README](https://github.com/leonardo-alegria/garlic-llm), [garlicllm.dev](https://garlicllm.dev), [hwbusters write-up](https://hwbusters.com/?p=124287). These are the developer's own numbers, not independent.
- The README points to a 147-page guide with "techniques, measurements and dead ends". I did not read it. It is the best next read.

My arithmetic (SPECULATION on the exact bytes): about 4.64 GB per token at 22 tok/s is about 102 GB/s. The base PS4 peak is 176 GB/s. That is about 58 percent of peak. We are at about 63 GB/s of 218, about 29 percent. So there is a gap that a different kernel design closed on the same chip family. Whether the 22 tok/s figure is with or without MTP is unclear in the sources.

License note: GPLv3. Reading it for ideas is fine. Copying code into llama.cpp (MIT) is not.

### 0.2 GCN2 (Hawaii) looks much less bandwidth-efficient than GCN4 (Polaris) on llama.cpp Vulkan (MEASURED, my arithmetic on top)

From the community thread [llama.cpp discussion #10879](https://github.com/ggml-org/llama.cpp/discussions/10879), Llama 2 7B Q4_0 (about 3.83 GB), tg128:

| Card | Arch | Date / build | tg128 | Implied read rate | % of card peak |
|---|---|---|---|---|---|
| FirePro W8100 | Hawaii, gfx7 (same family as PS4) | Dec 2024, b4351 | 28.51 | about 109 GB/s | about 34% of 320 |
| FirePro W8100 | Hawaii | Aug 2025, b6249 | 29.52 | about 113 GB/s | about 35% |
| RX 470 | Polaris | Dec 2024, b4351 | 33.45 | about 128 GB/s | about 61% of 211 |
| RX 470 | Polaris | Jul 9 2026, b9934, FA off | 40.11 | about 154 GB/s | about 73% |
| RX 470 | Polaris | Jul 9 2026, b9934, FA on | 43.35 | about 166 GB/s | about 79% |
| RX 580 | Polaris | undated | 39.32 | about 151 GB/s | about 59% of 256 |
| Vega 64 | GCN5 | undated | 63.43 | about 243 GB/s | about 59% of 484 |

Reading this:
- Polaris gained about 30 percent on tg between late 2024 and mid 2026 on the same card. Hawaii gained about 3 percent over a shorter span (Dec 2024 to Aug 2025). The Hawaii data stops in Aug 2025, so it cannot show later gains.
- Our PS4 Pro at about 29 percent of peak looks like the W8100 at about 34 percent, not like Polaris at 73-79 percent.
- SPECULATION: something specific to gfx7 holds it back. Candidates: how ACO compiles the shaders for gfx7, missing or slower instructions, wave64 behavior, cache or memory-controller behavior. I found no issue or PR that names this. The data does not say which.
- Caveat: the cards differ in bus width, clocks and CU counts. This is a pattern, not proof.

### 0.3 Ternary models now run in upstream llama.cpp Vulkan (CLAIMED + MEASURED partial)

- Upstream Vulkan Q2_0 support merged July 17, 2026 as [PR #25430](https://github.com/ggml-org/llama.cpp/pull/25430) (release b10058). The author says initial mat-vec speed was worse than Q2_K and doubling rows per workgroup "made a big difference". No numbers and no GPU named.
- PrismML's Bonsai 2 ternary models are built on Qwen3.5, in 2B, 4B and 9B ([HF 9B card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf), Apache 2.0, base Qwen3.5-9B, architecture unchanged).
- 9B file sizes: PTQ1_0 2.00 GB, PQ2_0 2.42 GB, Q2_0 2.56 GB, MTP variant 2.68 GB. FP16 is about 17.9 GB.
- Upstream runs only the Q2_0 file, from release b11556 onward. Older builds give wrong output with no warning. PTQ1_0 and PQ2_0 need the PrismML fork. The card lists CUDA, Metal, CPU as backends. Vulkan is not listed on the card, but upstream Vulkan Q2_0 exists per the PR.
- The card gives no accuracy table for the 9B and no Q4 comparison. PrismML's own README says 27B Bonsai 2 keeps 98.2 percent of FP16 on its mix of tests (CLAIMED, 27B, not 9B) ([Bonsai-demo README](https://raw.githubusercontent.com/PrismML-Eng/Bonsai-demo/main/README.md)).
- The older Ternary Bonsai 8B (Qwen3-8B base) card: 75.5 average vs 79.3 for Qwen3 8B FP16 (CLAIMED) ([card](https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf)).
- Size math: 2.56 GB vs our 9B Q4_0 at roughly 5 GB means about half the bytes per token. If we stay at 63 GB/s that is about 25 tok/s vs 14.9. If the Q2_0 shader is ALU-bound on GCN2, less. SPECULATION.

---

## 1. Quant formats newer than K-quants

| Format | What it is | Bytes vs Q4_0 | llama.cpp Vulkan? | Evidence |
|---|---|---|---|---|
| Q2_0 (ternary, g64 or g128 blocks, about 2.1-2.3 bpw) | Bonsai ternary packing | about 0.5x | Yes, upstream since Jul 17 2026 (PR #25430) | MEASURED: none on Vulkan. CLAIMED: card sizes. Block size is unclear: HF card says g128 (34 bytes per 128 weights = 2.125 bpw); PR comments say 64. |
| PQ2_0, PTQ1_0 (1.78-2.16 bpw) | Bonsai variants | 0.4-0.5x | No, fork only; PTQ1_0 in upstream review (#29672 CPU, #29676 CUDA) | Bonsai-demo README |
| Q1_0 (1-bit, g128, 1.125 bpw) | Bonsai 1-bit | about 0.25x | Not confirmed upstream for Vulkan. An open PR on the PrismML fork (#9) adds Q1_0_g128 Vulkan shaders | thin: could not confirm merge status |
| TQ1_0 / TQ2_0 (BitNet-style ternary) | In llama.cpp for a long time | 0.35-0.5x | A Tether QVAC fork has Vulkan shaders for them ([HF blog](https://huggingface.co/blog/qvac/fabric-llm-finetune-bitnet)). Mainline Vulkan status not confirmed | CLAIMED "multi-fold" gains, no numbers seen |
| NVFP4 | 4-bit float, block scale | about 1.0x (same bytes as Q4_0) | Yes, [PR #21455](https://github.com/ggml-org/llama.cpp/pull/21455) merged Apr 14 2026. Goes through fp16/fp32 path, no dp4, "little performance tuning". No benchmark numbers | MEASURED: none |
| MXFP4 | 4-bit float, block scale | about 1.0x | Not verified for Vulkan in this research | thin |
| QTIP / trellis (IQ*_KT) | Trellis-coded quants | 4-bit class about 1.0x | ik_llama.cpp fork only (CUDA/CPU). No Vulkan evidence found | thin; no decode-speed comparison found |
| IQ4_NL / IQ4_XS | Non-uniform 4-bit | about 1.0x | Believed present in Vulkan (from my background knowledge, not re-verified here) | no benchmark found |
| Q4_0 repack | CPU feature | n/a | CPU only. Not relevant to a GPU path | background knowledge |

Takeaways:
- 4-bit formats all read about the same bytes. FP4 types will not beat Q4_0 on a bandwidth-bound GPU. They matter for accuracy, not speed. SPECULATION (based on bytes read).
- The only way to read fewer bytes is fewer bits: ternary and 1-bit. That is where the real headroom is.
- The 2024 finding we already have (Q4_0 beats Q4_K_M on tg) matches the Strix Halo table in the community data, where Q4_K_M was slightly faster on that chip (47.9 vs 45.8). So the winner depends on the shader and the chip. Test on the PS4.
- Accuracy of ternary at 9B is the main risk. It is CLAIMED only. We must measure perplexity and a task check before trusting it.
- Model license rule (CLAUDE.md priority 0): any Bonsai download must keep LICENSE, model card and a LICENSE_RECEIPT.txt (repo, revision sha, date, license sha256, terms). Apache 2.0 for these cards.

---

## 2. Decoding tricks

The upstream docs list what exists today: [docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md).

| Method | In llama.cpp? | Evidence | Fit for PS4 |
|---|---|---|---|
| Draft model (draft-simple) | Yes | We measured +5-29% on 4B, about 0 on 9B | Memory cost of a second model on 8 GB |
| MTP (draft-mtp) | Yes, [PR #22673](https://github.com/ggml-org/llama.cpp/pull/22673) merged May 16 2026 | MEASURED by others, CUDA/Strix Halo: 1.28x to 2x+ on Qwen3.6 27B/35B. Vulkan: garbled output and 0.013 acceptance reported on R9700 in early May; the author said it depended on #22400 (partial seq_rm for hybrid models), "not yet implemented for Vulkan" | We already tested: small gains. Prefill slower with MTP (one user: about half) |
| EAGLE-3 (draft-eagle3) | Yes, [PR #18039](https://github.com/ggml-org/llama.cpp/pull/18039) merged Jun 12 2026; Qwen3.5/3.6 added in #24593 Jun 19 | MEASURED on RTX A6000: Llama-3.1-8B Q4_K_M 1.62-2.26x; Qwen3-8B BF16 1.62-2.17x; Qwen3-32B Q4_K_M 1.16-1.30x; MoE and gpt-oss often 0.83-1.08x. Batch size over 1 unsupported, no tree attention | Needs a trained draft for the exact target. Not tested on Vulkan. I did not verify a Qwen3.5-9B EAGLE3 draft exists |
| DFlash / DFlash2 / DSpark / LiliCorr | Yes, in the docs (block-diffusion drafts) | Docs only; Bonsai 2 9B card lists a 1.57 GB DFlash2 drafter (fork only) | Memory heavy. No Vulkan numbers |
| n-gram (ngram-simple, ngram-map-k, ngram-mod, ngram-cache) | Yes, no extra model | Docs say good for code rewriting, repeated text, summaries. No small-GPU benchmarks found | Free in memory. Helps only on repetitive output |
| Medusa, lookahead, layer-skip / self-speculative | Not in the supported list in the docs | I found nothing that says they were merged | Not available |

Why our 9B MTP gain was about 0 (SPECULATION):
- Verifying 3 tokens in one pass only helps if a 3-column pass costs about the same as a 1-column pass. On bandwidth-bound shaders that should hold up to about 8 columns. But if the Vulkan path switches to a slower matrix-matrix shader, or the dequant ALU work scales with columns, the saving disappears.
- Check this directly with `llama-bench -p 1,2,3,4,8` on the PS4. If pp3 costs more than about 1.3x pp1, speculation cannot pay on that build.
- The big Vulkan matmul change of 2026, [PR #31990](https://github.com/ggml-org/llama.cpp/pull/31990) (narrow N, merged Nov 14 2026), only touches the coopmat1/coopmat2 paths. GCN2 has no cooperative matrices, so it does not help us. N=1 was unchanged in that PR.
- Metal got dedicated few-row verify kernels in 2026 ([release b11404 notes](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11404)). I found no Vulkan equivalent. That gap is a possible contribution, not an existing feature.
- Related open problem: [issue #23126](https://github.com/ggml-org/llama.cpp/issues/23126), draft model and target on the same Vulkan UMA iGPU were extremely slow on an RDNA3 780M. Closed by stale-bot, no root cause, UMA-specific, unknown on GCN2. The PS4 is also a unified-memory device, so watch for this.

---

## 3. Architecture trends in micro models

- Qwen3.5 small dense models (0.8B, 2B, 4B, 9B, released March 2 2026, Apache 2.0) use hybrid attention: Gated DeltaNet layers mixed with full attention at roughly 3:1 ([NYU RITS summary](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/), [mlabonne](https://huggingface.co/blog/mlabonne/qwen35)). Only the attention layers hold a normal KV cache.
  - For us: weights dominate bytes per token, not the KV cache, at short context. So the hybrid design helps long context and memory, not raw tg at short context. SPECULATION.
  - Vulkan has had a stream of DeltaNet/GDN work (chunked GDN replay #32721 on Nov 24, ssm_scan changes). Those target other GPUs. Nothing visible for GCN2.
- Gemma 4 E2B / E4B use Per-Layer Embeddings. The "effective" counts (2.3B, 4.5B) exclude embedding tables of 5.1B and 8B ([Raschka](https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/)). The tables are lookups, so they should cost little bandwidth per token even though they cost disk and RAM. This is my inference. I found nothing on how llama.cpp places them.
  - For us: a Gemma 4 E4B would use about 4.5B worth of matmul bandwidth but needs the big table in memory. On an 8 GB box with a 4 GiB model cap, check the file size first.
- Tiny-active MoE: the idea is to read only a few experts per token. Gains on CUDA are real but verification and routing add cost (the EAGLE3 PR reports MoE speculative gains are smaller because verification touches more experts). I did not research Vulkan MoE speed on GCN. The candidates under 4 GiB (for example OLMoE-1B-7B) are from my background knowledge, not sourced here. SPECULATION.
- Ternary on a dense base (Bonsai 2) is the one trend with a direct, sourced path to fewer bytes per token for the model sizes we care about (section 0.3).

---

## 4. llama.cpp Vulkan changes, last ~6 months, for AMD GCN / no int8 dot

What I found (list from merged Vulkan PRs after Jun 1 2026, [GitHub PR search](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr+is%3Amerged+vulkan+in%3Atitle+merged%3A%3E2026-06-01), page 1 of 209 results, only 25 viewed):

- Relevant to us:
  - #25430 Q2_0 support (Jul 17).
  - #21455 NVFP4 (Apr 14, a bit older than 6 months window edge).
  - The RX 470 data point: tg went from 33.45 to 43.35 tok/s between b4351 and b9934. The changes responsible are not identified in what I read.
- Not relevant to GCN2: #31990 narrow-N matmul (coopmat only), #32860 coopmat2 GDN, #32466 and #32415 AMD Windows driver workarounds for flash attention, #33123 RDNA1 misclassification, #32024 Intel UMA copies.
- Old but still the GCN-specific code: [PR #10721](https://github.com/ggml-org/llama.cpp/pull/10721) detects GCN via subgroup size and adjusts rows per workgroup for AMD. [PR #10665](https://github.com/ggml-org/llama.cpp/pull/10665) doubled rows per workgroup. We measured only 1-4 percent from rows tuning, so that lever is spent.
- Integer dot / DP4A paths ([PR #12135](https://github.com/ggml-org/llama.cpp/pull/12135), [PR #14903](https://github.com/ggml-org/llama.cpp/pull/14903)): the author of #12135 noted the approach is not worth it on hardware without integer dot acceleration; hardware support listed as Nvidia Pascal+ and AMD Vega20+. So GCN2 stays on the fp16/fp32 dequant path.
- I found no GCN2-specific issue or PR in 2026. Search was thin here. I could not list all 209 PRs, only the first page.

Benchmarks on old AMD cards: the table in section 0.2. Steam Deck in that thread (RDNA2, not GCN) does 17.5-18.4 tok/s on Llama 2 7B Q4_0 (MEASURED, undated). Nothing from 2026 for R9 290 or RX 480 beyond the above.

---

## 5. Other runtimes

| Runtime | What I found | Beat llama.cpp Vulkan on GCN2? |
|---|---|---|
| Garlic LLM (custom PM4 kernels) | See 0.1. Same chip family, much higher tok/s on 9B, with MTP and 3-4 bit mixed quant | Likely yes on the PS4, by its own numbers (CLAIMED). Not portable: it runs under OpenOrbis on the FreeBSD-based system software, not Linux |
| ExecuTorch Vulkan | Llama 3.2 1B decode about 29.8 tok/s on a Mali phone GPU ([Arm learning path](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/executorch-vulkan-learning-path/how-to-5-deploy-run-and-measure/)); BitNet ternary on Vulkan, Collabora, [Apr 2026](https://www.collabora.com/news-and-blog/blog/2026/04/17/bringing-bitnet-to-executorch-via-vulkan/), no numbers seen | No evidence either way. Not tested on AMD GCN |
| MLC-LLM | No 2026 benchmark found against llama.cpp on old AMD. Last AMD post I found is 2023 | Unknown. Search came back thin |
| PowerInfer-2 | [Paper](https://arxiv.org/html/2406.06282v3): phone with NPU plus flash offload, claims 24.6x (up to 27.8x) over llama.cpp on a OnePlus 12. The baseline was a modified llama.cpp | Not applicable. Its gains come from NPU, sparsity, flash I/O. We have none of that and our model fits in RAM |
| mllm, ExecuTorch Qualcomm | Nothing found | Unknown |

Bottom line for runtimes: no mainstream runtime has published evidence of beating llama.cpp Vulkan on GCN2. The only strong signal is the bespoke Garlic LLM kernels.

---

## Ranked list: 5 things to test next on the PS4 Pro

### 1. Bonsai 2 9B ternary (Q2_0) on current upstream llama.cpp Vulkan

- What: Build llama.cpp at b11556 or newer with Vulkan. Download Ternary-Bonsai-2-9B Q2_0 (2.56 GB). Keep LICENSE and LICENSE_RECEIPT.txt per lab rule. Run `llama-bench -ngl 99 -p 128 -n 128` and compare against Qwen3.5-9B Q4_0 imatrix (14.9 tok/s). Then measure perplexity and a short task set against that Q4_0.
- Expected gain: up to about 1.5-1.8x tg (about 22-27 tok/s) if the shader reaches our current 63 GB/s on half the bytes. Reason: bytes per token drop from about 5 GB to 2.56 GB.
- Effort: about 3-4 hours.
- Fails if: the Q2_0 mat-vec shader is slower per byte on GCN2 (the PR itself says it started worse than Q2_K), if ternary decode becomes ALU-bound without dot instructions, if the 9B ternary quality is clearly worse than Q4_0, or if the build is older than b11556 (silently wrong output; check the first outputs by eye).

### 2. Rebuild on today's master, re-bench, and probe the gfx7 gap

- What: Build latest master and Mesa as new as possible. Run the same Llama 2 7B Q4_0 `llama-bench` used in discussion #10879 (`-ngl 99 -p 512 -n 128`, with `-fa 0` and `-fa 1`). Post-compare against the W8100 (29.5 tok/s) and RX 470 (43.35). Also compare against our own Qwen3.5-9B numbers on the old and new builds. If tg did not move, bisect Vulkan shader changes between b6249 and now, or test a Polaris-tuned variant of the mat-vec shader on gfx7.
- Expected gain: 0-30 percent. Polaris gained about 30 percent from 2024 to 2026. Hawaii showed about 3 percent through Aug 2025. Unknown for gfx7 since then.
- Effort: 3-5 hours (more if bisecting).
- Fails if: the Polaris gain came from something gfx7 cannot use (hardware features, driver), or we are already on a recent build.

### 3. Measure the real verify cost, then retest speculation

- What: `llama-bench -p 1,2,3,4,6,8 -n 0` on the 9B and 4B. If a 3-token batch costs under about 1.3x one token, speculation can pay. If not, find which shader the batch hits. Then try the draft-free types (`--spec-type ngram-mod` or `ngram-simple`) on a repetitive job (code rewrite, summarizing). Re-test MTP on a build after PR #22400-style fixes if it exists for Vulkan.
- Expected gain: 1.3-2x on repetitive output only, about 0 on free-form chat. Zero extra memory. Reason: the n-gram drafts cost nothing, and MTP on Garlic LLM reached big gains with a purpose-built verify path.
- Effort: about 2-3 hours for the diagnostic and n-gram test.
- Fails if: the verify batch uses a slower matrix-matrix shader on GCN2, or the UMA stall seen in issue #23126 shows up.

### 4. Measure the true bandwidth ceiling and memory placement

- What: Write or find a tiny Vulkan read-only kernel that streams a 4 GiB buffer, with different memory types (device-local vs host-visible vs cached). Compare against llama.cpp's 63 GB/s. Also check which memory heap llama.cpp puts weights in on the PS4 under RADV. Garlic LLM names a specific GPU-direct ("Garlic") memory path as important.
- Expected gain: unknown, 0 to 40 percent. Reason: if a plain read kernel gets 120+ GB/s, the shader is the limit and tuning is worth it. If it caps near 63-75 GB/s, the memory system is the limit and only fewer bytes (item 1) will help.
- Effort: about 4-6 hours.
- Fails if: the Linux driver exposes only one memory type for the GPU, leaving nothing to change. The Garlic/Onion link to Linux/RADV memory types is SPECULATION on my part; the sources discuss it only for the PS4 system software.

### 5. EAGLE-3 on Qwen3.5, if a matching draft exists

- What: Check whether an EAGLE3 draft exists for Qwen3.5 4B or 9B (PR #24593 added Qwen3.5 support in llama.cpp; I did not confirm a published draft file). If yes, run `--spec-type draft-eagle3` on Vulkan.
- Expected gain: 1.2-2x on dense models if acceptance is high (measured on CUDA: Llama 8B Q4_K_M 1.62-2.26x, Qwen3-32B Q4_K_M 1.16-1.30x). The draft is one layer, so it is cheap in memory. Reason: it reads the target's hidden states.
- Effort: about 3 hours if a draft exists; much more if we would have to train one.
- Fails if: no draft file exists for our model, Vulkan shows the same low acceptance or garbling that MTP did, the verify cost from item 3 is bad, or batch size over 1 is needed.

### Honorable mention (not ranked)

Read the Garlic LLM guide for their kernel and memory notes (ideas only, GPLv3), and consider asking the author about the Linux/Vulkan path. Cheap and could re-order items 2 and 4.

---

## Sources

- Garlic LLM: https://github.com/leonardo-alegria/garlic-llm , https://garlicllm.dev , https://hwbusters.com/?p=124287
- llama.cpp Vulkan old-AMD thread: https://github.com/ggml-org/llama.cpp/discussions/10879
- PR #25430 Q2_0 Vulkan: https://github.com/ggml-org/llama.cpp/pull/25430
- PR #21455 NVFP4 Vulkan: https://github.com/ggml-org/llama.cpp/pull/21455
- PR #22673 MTP: https://github.com/ggml-org/llama.cpp/pull/22673
- PR #18039 EAGLE3: https://github.com/ggml-org/llama.cpp/pull/18039
- PR #31990 narrow N Vulkan matmul: https://github.com/ggml-org/llama.cpp/pull/31990
- Issue #23126: https://github.com/ggml-org/llama.cpp/issues/23126
- Speculative docs: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md
- Bonsai: https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf , https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf , https://raw.githubusercontent.com/PrismML-Eng/Bonsai-demo/main/README.md
- Qwen3.5 architecture: https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/ , https://huggingface.co/blog/mlabonne/qwen35
- Gemma 4 PLE: https://sebastianraschka.com/llm-architecture-gallery/per-layer-embeddings/
- PowerInfer-2: https://arxiv.org/html/2406.06282v3
- ExecuTorch Vulkan: https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/executorch-vulkan-learning-path/how-to-5-deploy-run-and-measure/ , https://www.collabora.com/news-and-blog/blog/2026/04/17/bringing-bitnet-to-executorch-via-vulkan/
- QVAC BitNet Vulkan: https://huggingface.co/blog/qvac/fabric-llm-finetune-bitnet
