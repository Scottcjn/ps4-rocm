# Micro-model candidates for PS4 Pro (llama.cpp Vulkan), scouted 2026-11-30

Scope: web / Hugging Face API lookups only. Nothing downloaded, no logins, no licences accepted.
Every sha, filename, size and LFS oid below came from `https://huggingface.co/api/models/<repo>` or
`.../tree/<sha>` responses fetched 2026-11-30. Budget: GGUF <= ~4.5 GiB, Q4_0 preferred (Q8_0 ok under 1B).
Already owned (not repeated): Qwen3-0.6B, Qwen3-4B, Qwen3.5-4B, Qwen3.5-9B, gemma-4-E2B-it, Ternary-Bonsai-2-2B.

None of these repos is gated (`gated: False` in every API response). Nothing here needs Scott to accept a gate.
Two families (Liquid LFM) carry a custom licence with a revenue threshold; those are flagged and kept out of the
auto-fetch block until Scott decides.

## Summary table

| # | Model | Role | Released (upstream) | Q4_0 GGUF repo / file | Size (GiB) | Licence | Fit | llama.cpp |
|---|-------|------|---------------------|----------------------|-----------|---------|-----|-----------|
| 1 | microsoft/FrogNano-4B-2609 | coding agent (Qwen3.5-4B RL) | 2026-09-17 | bartowski/FrogNano-4B-2609-GGUF `FrogNano-4B-2609-Q4_0.gguf` (imatrix) | 2.529 | Apache-2.0 | yes | qwen35 arch, same as our Qwen3.5-4B |
| 2 | openbmb/MiniCPM5-2B | general / tools / code, 2B | 2026-09-06 | bartowski/MiniCPM5-2B-GGUF `MiniCPM5-2B-Q4_0.gguf` (imatrix) | 1.413 | Apache-2.0 | yes | plain Llama arch, safe |
| 3 | ibm-granite/granite-4.2-3b | general / tool use / RAG | 2026-08-07 | ibm-granite/granite-4.2-3b-GGUF `granite-4.2-3b-Q4_0.gguf` | 1.983 | Apache-2.0 | yes | `granite` arch, mature |
| 4 | LiquidAI/LFM3-1.7B | general chat, newest | 2026-10-23 | LiquidAI/LFM3-1.7B-GGUF `LFM3-1.7B-QAD-Q4_0.gguf` (QAD) | 0.978 | LFM Open License v1.0 (custom) | yes | needs build >= b11960; Vulkan UNCONFIRMED |
| 5 | LiquidAI/LFM2.5-8B-A1B | MoE, ~1B active | 2026-05-28 | LiquidAI/LFM2.5-8B-A1B-GGUF `LFM2.5-8B-A1B-Q4_0.gguf` | 4.512 | LFM Open License v1.0 (custom) | BORDERLINE (weights alone 0.012 GiB over 4.5) | lfm2moe; Vulkan UNCONFIRMED |
| 6 | LiquidAI/LFM2.5-2.6B | general chat | 2026-07-28 | LiquidAI/LFM2.5-2.6B-GGUF `LFM2.5-2.6B-QAD-Q4_0.gguf` (+ plain `-Q4_0`) | 1.484 | LFM Open License v1.0 | yes | lfm2 arch; Vulkan UNCONFIRMED |
| 7 | LiquidAI/LFM2.5-1.2B-Thinking | reasoning, 1.2B | 2026-01-20 (GGUF updated 2026-10-29) | LiquidAI/LFM2.5-1.2B-Thinking-GGUF `LFM2.5-1.2B-Thinking-Q4_0.gguf` | 0.648 | LFM Open License v1.0 | yes | lfm2 arch |
| 8 | Qwen/Qwen3.5-2B | general 2B | 2026-02-28 (older than 4 months) | unsloth/Qwen3.5-2B-GGUF `Qwen3.5-2B-Q4_0.gguf` | 1.131 | Apache-2.0 | yes | known good (qwen35) |
| 9 | Qwen/Qwen3.5-0.8B | tiny (<1B) | 2026-02-28 (older than 4 months) | unsloth/Qwen3.5-0.8B-GGUF `Qwen3.5-0.8B-Q4_0.gguf` (Q8_0 0.756 GiB also) | 0.472 | Apache-2.0 | yes | known good |
| 10 | LiquidAI/LFM2.5-350M | tiny (<1B) | 2026-03-31 | LiquidAI/LFM2.5-350M-GGUF `LFM2.5-350M-Q8_0.gguf` or `-QAD-Q4_0` | 0.353 / 0.204 | LFM Open License v1.0 | yes | lfm2 |
| 11 | LiquidAI/LFM2.5-230M | tiny (<1B) | 2026-06-24 | LiquidAI/LFM2.5-230M-GGUF `LFM2.5-230M-Q8_0.gguf` or `-QAD-Q4_0` | 0.230 / ~0.14 | LFM Open License v1.0 | yes | lfm2 |

Evaluated and rejected (see notes at the end): gemma-4-E4B QAT Q4_0 (4.801 GiB, over budget), Nemotron-3.5-Bolt-E4B
(no Q4_0, 4.7 GiB at Q4_K_XL), Microsoft Aion-1.0-Instruct-2.3B (stock llama.cpp lacks the arch), Qwen3.8-1.0B-A0.6B
(toy test model), Mellum2.1-12B-A2.5B and other MoEs (too large).

## Machine-readable block for the fetch script

Format: `<localdir>|<gguf repo>|<gguf repo sha>|<gguf filename>|<upstream repo>|<upstream sha>|<licence filename in upstream repo or ->`
Only ungated, plainly permissive (Apache-2.0) candidates are active lines. Upstream repos for granite and MiniCPM5 have
no LICENSE file in the repo (licence is card metadata only), so the last field is `-`; per the lab licence rule, save the
model card README and write the Apache-2.0 receipt by hand at download time.

```
bartowski__FrogNano-4B-2609-GGUF|bartowski/FrogNano-4B-2609-GGUF|dfbb801e04ddf045ffd245b9f1a546ed0c7d960f|FrogNano-4B-2609-Q4_0.gguf|microsoft/FrogNano-4B-2609|1844d06083df631f634e417938b3b8feda5f9f48|LICENSE
bartowski__MiniCPM5-2B-GGUF|bartowski/MiniCPM5-2B-GGUF|31fee0334c4ed9f1e079afe586ba30cb83e0f883|MiniCPM5-2B-Q4_0.gguf|openbmb/MiniCPM5-2B|42433e90dad95123ab87729fd7011e7110629556|-
ibm-granite__granite-4.2-3b-GGUF|ibm-granite/granite-4.2-3b-GGUF|c40945d71cd90f249a56985e8155551a9188dc30|granite-4.2-3b-Q4_0.gguf|ibm-granite/granite-4.2-3b|4e9c275e232f10211ec88644d106a1f6a1b60e06|-
unsloth__Qwen3.5-2B-GGUF|unsloth/Qwen3.5-2B-GGUF|f6d5376be1edb4d416d56da11e5397a961aca8ae|Qwen3.5-2B-Q4_0.gguf|Qwen/Qwen3.5-2B|15852e8c16360a2fea060d615a32b45270f8a8fc|LICENSE
unsloth__Qwen3.5-0.8B-GGUF|unsloth/Qwen3.5-0.8B-GGUF|6ab461498e2023f6e3c1baea90a8f0fe38ab64d0|Qwen3.5-0.8B-Q4_0.gguf|Qwen/Qwen3.5-0.8B|2fc06364715b967f1860aea9cf38778875588b17|LICENSE
unsloth__Qwen3.5-0.8B-GGUF|unsloth/Qwen3.5-0.8B-GGUF|6ab461498e2023f6e3c1baea90a8f0fe38ab64d0|Qwen3.5-0.8B-Q8_0.gguf|Qwen/Qwen3.5-0.8B|2fc06364715b967f1860aea9cf38778875588b17|LICENSE
```

HELD pending Scott's decision on the Liquid licence (custom, $10M revenue threshold). Not active; remove the leading `#`
only after Scott agrees:

```
# LiquidAI__LFM3-1.7B-GGUF|LiquidAI/LFM3-1.7B-GGUF|cd0c74c575b5c416f3011b5b4c298077f26ca8c2|LFM3-1.7B-QAD-Q4_0.gguf|LiquidAI/LFM3-1.7B|1da06bec6a819da10b54c67e5c90972b46d81871|LICENSE
# LiquidAI__LFM2.5-8B-A1B-GGUF|LiquidAI/LFM2.5-8B-A1B-GGUF|49c14831707011e64d70b2ebd8462ba08d608434|LFM2.5-8B-A1B-Q4_0.gguf|LiquidAI/LFM2.5-8B-A1B|dd83f5cb02aa2938b66bba9a9998d38d0517c1f3|LICENSE
# LiquidAI__LFM2.5-2.6B-GGUF|LiquidAI/LFM2.5-2.6B-GGUF|e7caca5d835a3901a8e0d63e94009429bafafdfc|LFM2.5-2.6B-QAD-Q4_0.gguf|LiquidAI/LFM2.5-2.6B|7141b56cd4650af95c7c7b86983443aed050c96a|LICENSE
# LiquidAI__LFM2.5-1.2B-Thinking-GGUF|LiquidAI/LFM2.5-1.2B-Thinking-GGUF|b71945805f7d4d87dabd73e26098d44bcad6c35f|LFM2.5-1.2B-Thinking-Q4_0.gguf|LiquidAI/LFM2.5-1.2B-Thinking|fa4681e33c27d2861d1eacc9d29ccb68840344a0|LICENSE
# LiquidAI__LFM2.5-350M-GGUF|LiquidAI/LFM2.5-350M-GGUF|657e078c94084481950a2d555a941481f715536b|LFM2.5-350M-Q8_0.gguf|LiquidAI/LFM2.5-350M|9921cd4d82c0e3986887aa4b376f9446729ef8a3|LICENSE
# LiquidAI__LFM2.5-230M-GGUF|LiquidAI/LFM2.5-230M-GGUF|03502067c64ce32ac4fe87b0cec0310a1a13d3e9|LFM2.5-230M-Q8_0.gguf|LiquidAI/LFM2.5-230M|40cb2ad3b3044d5a41eee083a6103c8b523afa45|LICENSE
```

Note for the fetch script: the Qwen3.5-0.8B lines share one repo and sha, so they should share one local dir and one
licence receipt. The gguf repo shas are repo-level heads at scouting time; pin them with `revision=<sha>`.

## Per-file integrity data (from `/api/models/<repo>/tree/<sha>`)

| GGUF repo @ sha | File | Bytes | LFS sha256 |
|-----------------|------|-------|-----------|
| bartowski/FrogNano-4B-2609-GGUF @ dfbb801e04ddf045ffd245b9f1a546ed0c7d960f | FrogNano-4B-2609-Q4_0.gguf | 2715739936 | 6abc0607eda019137ebc392ab2e45eb2dbdc548239235daf6881f84f7cf3a1e2 |
| bartowski/MiniCPM5-2B-GGUF @ 31fee0334c4ed9f1e079afe586ba30cb83e0f883 | MiniCPM5-2B-Q4_0.gguf | 1516997856 | 5f6870f31c6d8bb814865cceb5ed01c4945006e1477622c6426b10c31d477d10 |
| ibm-granite/granite-4.2-3b-GGUF @ c40945d71cd90f249a56985e8155551a9188dc30 | granite-4.2-3b-Q4_0.gguf | 2129118752 | d34a4a7c0b230d3f544eca502beb7e04efc3a0ebd59e2f2df50058f23cc20711 |
| unsloth/Qwen3.5-2B-GGUF @ f6d5376be1edb4d416d56da11e5397a961aca8ae | Qwen3.5-2B-Q4_0.gguf | 1214873856 | cd70221bebaee0503e0f6717e174250cd7825aa88438b3aabec9ad55731d9bb1 |
| unsloth/Qwen3.5-0.8B-GGUF @ 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 | Qwen3.5-0.8B-Q4_0.gguf | 507154688 | 444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c |
| (same) | Qwen3.5-0.8B-Q8_0.gguf | 811843840 | 0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c |
| LiquidAI/LFM3-1.7B-GGUF @ cd0c74c575b5c416f3011b5b4c298077f26ca8c2 | LFM3-1.7B-QAD-Q4_0.gguf | 1049615680 | 43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452 |
| LiquidAI/LFM2.5-8B-A1B-GGUF @ 49c14831707011e64d70b2ebd8462ba08d608434 | LFM2.5-8B-A1B-Q4_0.gguf | 4844678368 | 48ed1465d761311b2fd57b7fb46cf969a20b3a8281945b04e10f52bd1609e715 |
| LiquidAI/LFM2.5-2.6B-GGUF @ e7caca5d835a3901a8e0d63e94009429bafafdfc | LFM2.5-2.6B-QAD-Q4_0.gguf | 1593894944 | a247afd6414918eac8e520a9e6137dc271235461ecbe1180462221d5b8d40b03 |
| (same) | LFM2.5-2.6B-Q4_0.gguf | 1593894912 | e1a61bf937bc60726e18626e97f7ee9bfd2574d95744c2ed909de98b78006fbe |
| LiquidAI/LFM2.5-1.2B-Thinking-GGUF @ b71945805f7d4d87dabd73e26098d44bcad6c35f | LFM2.5-1.2B-Thinking-Q4_0.gguf | 695755392 | b7739ac36c81bb412f93127e5c3ec3af636bd52ef656ea8c4a88289bf9df5608 |
| LiquidAI/LFM2.5-350M-GGUF @ 657e078c94084481950a2d555a941481f715536b | LFM2.5-350M-Q8_0.gguf | 379217632 | be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766 |
| (same) | LFM2.5-350M-QAD-Q4_0.gguf | 219312832 | 3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d |
| (same) | LFM2.5-350M-Q4_0.gguf | 219309792 | 85e32858daafad55b7bcd6b97a1343ee0661188e8036f9862d14d6b563142f50 |
| LiquidAI/LFM2.5-230M-GGUF @ 03502067c64ce32ac4fe87b0cec0310a1a13d3e9 | LFM2.5-230M-Q8_0.gguf | 246598496 | 855be85429300602eda72958547614703541b7d6dd965a8f8f6052b85a7aa935 |
| (same) | LFM2.5-230M-Q4_0.gguf | 149080928 | 430fbec5b1b355e9bb12cd0638c9f2a8f21fedd6eafb4103e42c7e88887daa73 |

## Per-model notes

### 1. microsoft/FrogNano-4B-2609 (coding)
- Upstream sha `1844d06083df631f634e417938b3b8feda5f9f48`, created 2026-09-17 (card says release 22-SEP-2026), last modified 2026-11-12.
- GGUF: `bartowski/FrogNano-4B-2609-GGUF` @ `dfbb801e04ddf045ffd245b9f1a546ed0c7d960f`, `FrogNano-4B-2609-Q4_0.gguf`,
  2715739936 bytes (2.529 GiB). Card says "Llamacpp imatrix Quantizations"; imatrix file is in the repo
  (`FrogNano-4B-2609-imatrix.gguf`, calibration-v6). This is the imatrix Q4_0 we want.
- Licence: card metadata Apache-2.0; upstream repo has a `LICENSE` file; not gated. Commercial use allowed, no user/revenue
  threshold, no output restriction found. Card notes it is derived from Qwen/Qwen3.5-4B (Apache-2.0), upstream notices
  retained, so keep both. Discrepancy: bartowski's GGUF card says `license: mit`, upstream says Apache-2.0. Trust upstream, and
  record the discrepancy in LICENSE_RECEIPT.txt.
- Arch: Qwen3.5 hybrid Gated DeltaNet + gated attention (gguf arch `qwen35`), identical to Qwen3.5-4B we already run; no new
  Vulkan risk. Bartowski quantised with llama.cpp b11279. Vision parts inherited but not trained; use text only.
- Why: repo-level coding agent RL-trained on the 5-tool Leaf harness, at the same size and arch as a model we already know runs.

### 2. openbmb/MiniCPM5-2B
- Upstream sha `42433e90dad95123ab87729fd7011e7110629556`, created 2026-09-06, modified 2026-11-09.
- GGUF: `bartowski/MiniCPM5-2B-GGUF` @ `31fee0334c4ed9f1e079afe586ba30cb83e0f883`, `MiniCPM5-2B-Q4_0.gguf`, 1516997856 bytes
  (1.413 GiB). imatrix repo (`MiniCPM5-2B-imatrix.gguf` present in the repo; the card text was not read for the claim).
  Official `openbmb/MiniCPM5-2B-GGUF` has only F16/Q4_K_M/Q8_0, no Q4_0. unsloth and ggml-org repos for it returned 401 (do not exist).
- Licence: Apache-2.0 in card metadata. No LICENSE file in the upstream repo (only READMEs). Not gated. Permissive, no threshold.
- Arch: plain `LlamaForCausalLM`, gguf arch `llama`. Lowest-risk arch in the list.
- Why: card claims 2B-class SOTA, competitive with 4B models on code, math, long context and tool use; 1.4 GiB leaves room for large context on the PS4.

### 3. ibm-granite/granite-4.2-3b
- Upstream sha `4e9c275e232f10211ec88644d106a1f6a1b60e06`, created 2026-08-07, modified 2026-10-20.
- GGUF: `ibm-granite/granite-4.2-3b-GGUF` @ `c40945d71cd90f249a56985e8155551a9188dc30`, `granite-4.2-3b-Q4_0.gguf`,
  2129118752 bytes (1.983 GiB). IBM's own conversion; the card does not claim an imatrix, so treat it as plain Q4_0. The repo
  ships a BF16 GGUF if we want to make an imatrix Q4_0 ourselves.
- Licence: Apache-2.0 (metadata). No LICENSE file in either repo. Not gated. No threshold, no output restriction known.
- Arch: dense `GraniteForCausalLM`, gguf arch `granite` (not the hybrid Mamba `granite-4.0-h` variants). Mature in llama.cpp.
- Why: enterprise-trained 3B with strong instruction, tool-calling and RAG focus; a different training lineage than Qwen/Gemma for comparison.

### 4. LiquidAI/LFM3-1.7B (flag: custom licence)
- Upstream sha `1da06bec6a819da10b54c67e5c90972b46d81871`, created 2026-10-23, modified 2026-11-09.
- GGUF: `LiquidAI/LFM3-1.7B-GGUF` @ `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`, `LFM3-1.7B-QAD-Q4_0.gguf`, 1049615680 bytes
  (0.978 GiB). This is a Quantization-Aware Distillation Q4_0, trained to recover Q4_0 loss. It is not an imatrix quant. Plain
  Q4_K_M etc. are also in the repo. `ggml-org/LFM3-1.7B-GGUF` exists but has no Q4_0.
- Licence: `license: other`, name `lfm1.0` = LFM Open License v1.0 (Apache-2.0 style text with a commercial limit). Read in full
  from the repo `LICENSE`: commercial use is licensed only while the user or its controlled entities are under USD 10,000,000
  annual revenue ("Threshold"); above that, commercial use is not licensed; qualified non-profits are exempt for non-commercial or
  research use. Redistribution needs the licence copy, change notices and NOTICE retention. Patent licence ends if you sue over
  patents. No output-ownership or output-use restriction text found, and no separate acceptable-use clause found in the licence
  file. Not gated. Not plainly permissive: SCOTT TO DECIDE (Elyan Labs is presumably under the threshold today, but it caps
  future commercial shipping and any customer above $10M).
- Arch: `Lfm3ForCausalLM` (gguf `lfm3`, hybrid conv + attention). Card says supported in llama.cpp b11960 (v0.8.0) or newer.
  Vulkan support for the lfm3/lfm2 short-conv op is NOT confirmed by me: a GitHub issue search found no LFM Vulkan bug or
  fix either way. Run `llama-cli` on the PS4 before trusting it. The card's other note (b12088, PR #31608) is about the NVFP4 file only.
- Why: newest small chat model from a lab that publishes a Q4_0-specific QAD checkpoint, which should beat naive Q4_0 on quality
  at exactly the format that is fastest on our GPU. About 1 GiB, so fits with a huge context.

### 5. LiquidAI/LFM2.5-8B-A1B (MoE, ~1B active; flag: custom licence, borderline size)
- Upstream sha `dd83f5cb02aa2938b66bba9a9998d38d0517c1f3`, created 2026-05-28, modified 2026-11-03 (older than 4 months by
  creation, but updated within the window).
- GGUF: `LiquidAI/LFM2.5-8B-A1B-GGUF` @ `49c14831707011e64d70b2ebd8462ba08d608434`, `LFM2.5-8B-A1B-Q4_0.gguf`, 4844678368 bytes
  (4.512 GiB, 8.47B total params). Plain Q4_0, no imatrix claim.
- Fit: weights alone are 0.012 GiB over the 4.5 GiB guideline, before KV cache and compute buffers. Likely a no-go for "fully on GPU"
  unless we have headroom; it is the only MoE with small active params I found that is close. Treat as a stretch test.
- Licence: same LFM Open License v1.0 as above (USD 10M revenue threshold). Not gated.
- Arch: `Lfm2MoeForCausalLM` (gguf `lfm2moe`). Mainline llama.cpp supports it (ggml-org publishes LFM2.5-24B-A2B). Vulkan MoE
  path on the PS4 GPU unverified. Expect expert-routing ops (`mul_mat_id`) to be the speed question.
- Why: only credible MoE near budget: ~1B active params should give far faster generation than any dense 4B on a bandwidth-bound GPU.

### 6. LiquidAI/LFM2.5-2.6B (flag: custom licence)
- Upstream sha `7141b56cd4650af95c7c7b86983443aed050c96a`, created 2026-07-28, modified 2026-11-03.
- GGUF: `LiquidAI/LFM2.5-2.6B-GGUF` @ `e7caca5d835a3901a8e0d63e94009429bafafdfc`; both `LFM2.5-2.6B-Q4_0.gguf` (1593894912 bytes) and
  `LFM2.5-2.6B-QAD-Q4_0.gguf` (1593894944 bytes), 1.484 GiB each. The QAD one is the one to prefer; the repo also ships the QAD
  safetensors source in `qad/`.
- Licence: LFM Open License v1.0 (see 4). Arch: `lfm2`. Vulkan unconfirmed.
- Why: 2.6B at 1.5 GiB lets us compare QAD Q4_0 against the imatrix Q4_0 models on equal footing.

### 7. LiquidAI/LFM2.5-1.2B-Thinking (reasoning; flag: custom licence)
- Upstream sha `fa4681e33c27d2861d1eacc9d29ccb68840344a0`, created 2026-01-20; GGUF repo sha `b71945805f7d4d87dabd73e26098d44bcad6c35f`
  modified 2026-10-29 (older than 4 months by creation).
- File `LFM2.5-1.2B-Thinking-Q4_0.gguf`, 695755392 bytes (0.648 GiB), plain Q4_0 (no QAD file in this repo). Licence as above.
- Why: smallest dedicated reasoning model that fits comfortably; the upstream repo carries GPQA, GSM8K and MMLU-Pro eval results.

### 8. Qwen/Qwen3.5-2B
- Upstream sha `15852e8c16360a2fea060d615a32b45270f8a8fc`, created 2026-02-28, last modified 2026-03-02. Older than the
  4-month window, listed because we have 0.6B, 4B, 9B but not this size.
- GGUF: `unsloth/Qwen3.5-2B-GGUF` @ `f6d5376be1edb4d416d56da11e5397a961aca8ae`, `Qwen3.5-2B-Q4_0.gguf`, 1214873856 bytes (1.131 GiB).
  The repo contains `imatrix_unsloth.gguf_file`; the card does not state that the plain Q4_0 used it, so the "imatrix" claim is unverified.
- Licence: Apache-2.0, upstream `LICENSE` present, not gated. Arch qwen35, already running on the PS4.
- Why: fills the gap between 0.6B and 4B on a known-good architecture; a cheap speed/quality data point.

### 9. Qwen/Qwen3.5-0.8B (tiny)
- Upstream sha `2fc06364715b967f1860aea9cf38778875588b17` (created 2026-02-28). GGUF `unsloth/Qwen3.5-0.8B-GGUF`
  @ `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`: `Qwen3.5-0.8B-Q4_0.gguf` 507154688 bytes (0.472 GiB) and `Qwen3.5-0.8B-Q8_0.gguf`
  811843840 bytes (0.756 GiB). Apache-2.0, LICENSE present. Use Q8_0 for a sub-1B model per our rule.
- Why: the tiny model that shares the Qwen3.5 tokenizer, so it can serve as a draft model for Qwen3.5-4B/9B speculative decoding
  (not tested here).

### 10. LiquidAI/LFM2.5-350M and 11. LFM2.5-230M (tiny; flag: custom licence)
- 350M: upstream sha `9921cd4d82c0e3986887aa4b376f9446729ef8a3` (2026-03-31), GGUF repo sha `657e078c94084481950a2d555a941481f715536b`,
  `LFM2.5-350M-Q8_0.gguf` 379217632 bytes (0.353 GiB); QAD Q4_0 is 219312832 bytes (0.204 GiB).
- 230M: upstream sha `40cb2ad3b3044d5a41eee083a6103c8b523afa45` (2026-06-24), GGUF repo sha `03502067c64ce32ac4fe87b0cec0310a1a13d3e9`,
  `LFM2.5-230M-Q8_0.gguf` 246598496 bytes (0.230 GiB); Q4_0 149080928 bytes (0.139 GiB).
- Licence LFM Open License v1.0. Arch lfm2. Why: far smaller than Qwen3-0.6B, useful for measuring the speed ceiling and for
  extract/route/classify jobs; prefer 350M if only one is wanted.

## Considered and rejected (so we do not re-research them)

- Microsoft Aion-1.0-Instruct-2.3B (MIT, created 2026-11-18, sha `28902cbfd9f4e0347d6c853aa1301f5d559b2fc0`): custom-code arch
  `aion_instruct`. Third-party GGUF repos (Xylolabs, AtomicChat) both state stock llama.cpp does not know the `aion` architecture and
  ship an out-of-tree patch. A random-user Q4_0 exists (`timmyboy26/aion-1.0-instruct-2.3b-q4_0-gguf`, 1401770144 bytes) but depends on that
  patch and is an unvetted uploader. Revisit once upstream llama.cpp merges Aion; Microsoft says official GGUF will follow.
- google/gemma-4-E4B-it QAT Q4_0 (official, `google/gemma-4-E4B-it-qat-q4_0-gguf` @ `4b4a2c1d584be7264f87aac328a1bc739ce81b6c`,
  `gemma-4-E4B_q4_0-it.gguf` 5154941280 bytes = 4.801 GiB): over budget by 0.3 GiB. Licence is Apache-2.0 and not gated, and the
  arch is the same as the E2B we run, so it is the natural step up if the PS4 has spare memory. Upstream `google/gemma-4-E4B-it` sha `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`.
- nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB (sha `0e5d71fc20036486786f71befa103d23a97b79b1`): gemma4 arch, 7.5B tensors with embeddings; only Q4_K_M in
  NVIDIA's repo, and unsloth's Q4_K_XL is 5060482240 bytes (4.713 GiB). No Q4_0 anywhere. Licence is NVIDIA OpenMDW 1.1 (custom), not
  checked in full. Would need our own imatrix Q4_0 requant (unsloth publishes `imatrix_unsloth.gguf`, 8868320 bytes); size after Q4_0 unknown.
- inference-optimization/Qwen3.8-1.0B-A0.6B: a randomly-trained tiny shape-copy of Qwen3.8-2.4T for tooling tests ("perplexity ~1.0" on a toy dataset). Not a usable model.
- Qwen3.8 family (27B, Flash-Next, 2.4T-A95B), Inkling-2-Mini, Mellum2.1-12B-A2.5B (~6.9 GiB at Q4_0), GLM-5.3-Flash, LFM2.5-24B-A2B: all far over 4.5 GiB.
- Others seen but not pursued: tencent Hy-MT3-1.8B and WeMM-Ecom (translation / e-commerce specialists), mistralai Shieldstral-3B (safety classifier),
  allenai olmicro-* (base models only, no instruct), openbmb MiniCPM5-1B (1.08B, official GGUF has no Q4_0; bartowski/unsloth 1B repos not found),
  and many community fine-tunes / abliterations (not scouted; not upstream).

## Caveats (honest limits)

- Vulkan support for the LFM (lfm2, lfm2moe, lfm3) conv layers on this exact GPU is not verified; I only confirmed mainline llama.cpp support
  from the model cards (LFM3 needs build >= b11960). Test each with a short `llama-cli` run before benchmarking.
- "imatrix" is confirmed from the card text only for FrogNano (bartowski). MiniCPM5-2B has an imatrix file in the repo but I did not read the
  card claim. unsloth Qwen3.5 repos contain an imatrix file but their card does not say Q4_0 used it. LFM QAD files are quantization-aware distilled, not imatrix.
  Granite is plain.
- Licence reading: Apache-2.0 verdicts come from API card metadata plus a LICENSE file where listed. Only the LFM Open License v1.0 was read in full. Nothing was accepted or logged into.
- Sizes use GiB = 2^30; the 4.5 GiB budget check ignores KV cache and compute buffers.
- No weights were downloaded, so no file was hashed locally; the sha256 values are the LFS oids from the HF tree API.
- Lab licence rule for download day: store LICENSE*/NOTICE*/card README plus `LICENSE_RECEIPT.txt` (repo id, exact sha, UTC date, account, licence name,
  sha256 of each licence file, terms relied on) beside each model. Granite and MiniCPM5 upstream have no LICENSE file, so the receipt must cite the card metadata.

## Ranked download order (top 6)

1. bartowski/FrogNano-4B-2609-GGUF Q4_0 (coding; imatrix; Apache; known arch)
2. openbmb MiniCPM5-2B via bartowski Q4_0 (1.4 GiB; Llama arch; Apache; imatrix)
3. ibm-granite/granite-4.2-3b-GGUF Q4_0 (2.0 GiB; Apache; official)
4. LiquidAI/LFM3-1.7B-GGUF QAD-Q4_0 (1.0 GiB; newest; QAD; needs Scott's OK on the $10M-threshold licence and a Vulkan check)
5. LiquidAI/LFM2.5-8B-A1B-GGUF Q4_0 (the only near-fit MoE; 4.512 GiB borderline; same licence decision)
6. unsloth/Qwen3.5-0.8B-GGUF Q8_0 (tiny, known arch, possible draft model for the Qwen3.5 family); LFM2.5-350M as the alternate tiny once licence is cleared
