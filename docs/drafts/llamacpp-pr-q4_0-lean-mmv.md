Title: vulkan: leaner Q4_0 mat-vec dequant and addressing

Branch: q4_0-lean-mmv (one commit on master 1f1e6cb, only mul_mat_vec.comp)

## Overview

This adds a Q4_0 specific inner loop to the non int dot mat-vec shader. It cuts the instructions per weight, which makes token generation 5 to 16 percent faster on a GCN 2 (gfx7) GPU and a bit faster on NVIDIA when the kernel is not DRAM bound.

The new loop reads the 4 quant bytes as one uint, splits the nibbles with two masks and converts them byte wise, and applies the minus 8 once per column as 8 times the sum of B, shared by all rows. Block and B indexes are stepped from per thread bases instead of computing (row*ncols+col)/32 on every load. The thread layout, rows per workgroup and reduction are the same as before, and every other type still goes through iter().

## Additional information

I'm running this on a PS4 Pro under Linux (Liverpool GPU, gfx7, RADV, no int8 dot so the dmmv path is used). In the gfx7 ACO output the main loop goes from 773 to 642 VALU and from 56 to 40 VMEM instructions per 128 weights. I also tried giving Q4_0 the 256 thread split K workgroup and it was about 40 percent slower on this chip, so the win here is fewer instructions, not more waves.

<details>
<summary>Benchmarks and tests</summary>

PS4 Pro, llama-bench tg64 -fa 0 -r 3, all layers on GPU. Stock and patched built from the same tree. Greedy text from the patched build matched stock for every model.

| Model (Q4_0) | master | this PR | master again |
|---|---|---|---|
| Qwen3-4B | 28.58 | 33.15 | 28.62 |
| Qwen3.5-4B | 24.78 | 27.92 | 24.93 |
| Qwen3.5-2B | 52.64 | 57.85 | 52.65 |
| Qwen3.5-0.8B | 89.37 | 93.41 | 88.62 |

RTX 4070 Laptop (Vulkan, int dot 0, so this shader is used):

```
test-backend-ops perf -o MUL_MAT -p 'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336'
master:   71.35 / 72.50 us/run
this PR:  65.54 / 65.94 us/run
```

Token generation on the 4070 is about the same since it's DRAM bound there.

test-backend-ops test -o MUL_MAT -p q4_0: 106/106, and -o MUL_MAT_ID -p q4_0: 112/112, on both the PS4 and the 4070. As a check that the tests reach the new code, changing the folded 8 to 7.9 makes 15 of the MUL_MAT cases fail.

I don't have an int dot capable AMD or Intel card to test, but those use the q8_1 path for Q4_0 and are not touched.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES. Claude (Opus 5.5) wrote the shader change and the test scripts with me. I ran and checked the tests and benchmarks on my own hardware.

_Written with Claude Opus 5.5_
