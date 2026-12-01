Title: Vulkan on a PS4 Pro (GCN gfx7): Q4_0 is about 25% faster than Q4_K_M for token gen, same perplexity

Hey all. I've been running llama.cpp on a PS4 Pro under Linux using the Vulkan backend and wanted to share some numbers since I don't see much out there for older GCN chips.

The box: PS4 Pro, AMD Liverpool GPU (gfx7 / GCN 2), 8 GB shared GDDR5. Linux kernel 7.3.4 with my own patches, Mesa RADV with a small ACO patch so it runs on this chip. llama.cpp at 244640b, all layers on the GPU (-ngl 99), flash attention off. GGML_VK_PREFER_HOST_MEMORY=1 is needed on this box.

Short version: on this GPU the 4 bit format matters more than anything I tried in the shader. Q4_0 beats Q4_K_M by 24 to 27 percent on token generation, and on a fair comparison the perplexity is the same.

Numbers (llama-bench tg64 -r 3, pp512 -r 2, perplexity on wikitext-2 raw test, first 50 chunks at -c 512):

| Model | Quant | tg64 t/s | pp512 t/s | PPL |
|---|---|---|---|---|
| Qwen3.5-4B | Q4_K_M | 19.69 | 160.9 | 9.089 +/- 0.216 |
| Qwen3.5-4B | Q4_0 | 24.33 | 170.2 | 9.059 +/- 0.215 |
| Qwen3-4B | Q4_K_M (Qwen official) | 22.52 | 156.5 | 15.20 +/- 0.49 |
| Qwen3-4B | Q4_0 (unsloth) | 28.65 | 166.3 | 13.36 +/- 0.41 |

The Qwen3.5-4B pair is the fair one. Both files are from the same unsloth upload and both used an imatrix. Q4_0 is the same perplexity there and 24 percent faster on gen, 6 percent on prompt.

Don't read the Qwen3-4B PPL as Q4_0 being better. The official Qwen Q4_K_M has no imatrix and the unsloth Q4_0 does, so that gap is the imatrix not the format. The speed numbers for that pair are still good since speed only depends on the format.

Other small models on Q4_0 for reference: Qwen3-0.6B 111.6 t/s, gemma-4-E2B-it 37.6 t/s (IQ4_XS was 34.7).

Things that did not help:

- Rows per workgroup. I added env overrides for rm_kq / rm_stdq / rm_iq and swept them. Everything moved 1 to 4 percent at most. The GCN defaults are already about right here.
- A wide load Q4_K matvec shader. I wrote one that uses 8 threads per superblock with two 16 byte loads each instead of 16 threads with a bunch of small loads. Output was identical but it was 7 to 18 percent slower depending on rows. My read is this GPU needs more threads in flight to hide memory latency, not fewer threads doing wider loads. So the stock layout is the right call on gfx7. Posting it anyway so nobody else burns a night on it.

- More workgroup threads on Q4_0 (the 256 thread split-K layout NVIDIA gets). 39 to 43 percent slower. That surprised me, but the extra barrier and shared memory reduce costs more than the extra waves buy.

One thing that did help: a leaner Q4_0 matvec. Same thread layout as stock. It reads the 4 quant bytes as one uint, splits the nibbles with two masks, and folds the minus 8 into one sum of B per column, so the math isn't done again for every row. It also steps the block and B indexes from a base, so it doesn't rebuild (row*ncols+col)/32 on every load. On gfx7 that's about 17 percent fewer VALU ops and 29 percent fewer memory instructions per weight in the ACO output.

| Model (Q4_0) | stock t/s | lean t/s | |
|---|---|---|---|
| Qwen3.5-4B | 24.55 | 27.81 | +13% |
| Qwen3-4B | 28.60 | 33.69 | +18% |

Greedy output was identical, and test-backend-ops passes on an RTX 4070 too (where it's about the same speed in tg since that card is DRAM bound, and 10 percent faster on a cache resident kernel). So with Q4_0 plus that shader, Qwen3-4B went from 22.5 t/s (Q4_K_M, stock) to 33.7 t/s on the same console.

My guess on why Q4_0 wins: gfx7 has no packed int8 dot, so llama.cpp uses the dmmv path, and per block Q4_K has to unpack the 6 bit scales and mins while Q4_0 just has one f16 scale. That decode seems to cost more than the memory reads on this chip.

Caveats: 50 chunks is a short run, PPL is not task quality, and it's one model family. I couldn't do KLD against F16 since F16 doesn't fit on the console.

Scripts, the shader patch and full notes are here: https://github.com/Scottcjn/ps4-rocm (docs/FINDINGS.md sections 2j to 2m).

If anyone has other GCN 1/2 cards (R9 290, 7970 etc) I'd be curious if Q4_0 vs Q4_K_M lines up the same way.
