# Q4_0 HIP microbenchmark notes

## Delivered

- `q40mv.hip` implements native ggml Q4_0 mat-vec for the four requested Qwen3-4B shapes.
- `k0` is the bytewise one-wave-per-row baseline.
- `k1` keeps the native 18-byte blocks, assembles each quant dword from aligned loads, and folds the `-8` zero point into `8*sum(x)` once per block.
- `k2` uses host-repacked fp16 scales plus aligned `uint4` quant blocks.
- `k3` maps four independent row-waves to one 256-thread workgroup. Four rows amortize workgroup scheduling while retaining the same per-wave LDS reduction as `k2`; it does not split K or require a cross-wave reduction.
- The host uses fixed-seed random positive x and full-range (0..15) Q4_0 quants, builds a double-precision reference while generating the matrix, checks every selected result at `max_rel_err <= 1e-4`, where the error is normalized by sum|d·(q−8)·x| per row (signed sums can cancel; Claude review 12/1 replaced the original 8..15-only quants, which never produced a negative weight, and padded k1's buffer by 16 bytes for its read past the last block), warms up five launches, and times 50 launches plus one `hipDeviceSynchronize` with `std::chrono`.
- Output is one machine-readable `key=value` line per kernel/shape.
- `build.sh` builds only `q40mv`, audits FLAT and scratch/private-segment use, and fails either audit.
- `run-q40.sh` runs one combination per process with the requested softaql environment and 60-second hard timeout. It starts with `k0` on the smallest shape, leaves the LM head until last, and stops at the first command failure or new GPU-trouble line.

## Local verification

`./build.sh` completed the gfx701 device-only build with local Clang 20.1.8. Its final audit was:

```text
q40mv audit: FLAT instructions=0 nonzero-private-segments=0 scratch-markers=0
q40mv audit: private segment is zero; any MUBUF offen stores are global
q40/build.sh: PASS (device-only; libamdhip64.so unavailable, host executable not built)
```

The generated assembly has four kernels, `.private_segment_fixed_size: 0` for each, LDS reductions, native aligned-down dword pairs in `k1`, and aligned `buffer_load_dwordx4` quant loads in `k2`/`k3`. The host translation unit also compiled successfully through object generation (without linking), and `bash -n build.sh run-q40.sh` passed. The source/scripts contain no fixed machine paths, credentials, or network addresses. On a full build, the script extracts the embedded gfx701 object and requires it to match the object whose assembly was audited.

The local device-library bitcode was produced by a newer LLVM and cannot be read by Clang 20. For this local audit, `build.sh` therefore uses library-free device codegen and direct AMD work-item builtins. On the PS4 build, where the normal HIP prefix and compatible device libraries exist, it uses the regular device-library path and embeds the audited gfx701 bundle in the host executable.

## Not verified here

There is no GPU or linkable `libamdhip64.so` locally, so I could not build the host executable, run correctness comparisons, collect timings, exercise softaql, or inspect PS4 Clang 23's final assembly. The PS4 `./build.sh` audit is authoritative because compiler versions can change code generation. Run `./build.sh`, then `./run-q40.sh` there; any numerical failure, timeout, or new kernel trouble stops the sequence.

## Bandwidth ceiling and expectation

The reported effective bytes are logical Q4_0 weights (`18/32` byte per weight), one x vector, and one y vector. At the PS4 Pro's approximate 218 GB/s GDDR5 peak, impossible-to-beat transfer-only times are:

| K | N | Effective bytes | 218 GB/s time |
|---:|---:|---:|---:|
| 2560 | 2560 | 3,706,880 | 17.0 us |
| 2560 | 9728 | 14,057,472 | 64.5 us |
| 9728 | 2560 | 14,057,472 | 64.5 us |
| 2560 | 151936 | 219,405,824 | 1006.4 us |

Those are hardware ceilings, not forecasts. The earlier Vulkan Q4_0 path reached only about 66 GB/s effective despite a 218 GB/s peak, and its lean native-layout dequant improved generation by 13–18%. That evidence says instruction issue, the `ib*18` address work, and unaligned-load fix-ups matter more than raw DRAM bandwidth. The x vector should be cache-resident; counting it once is therefore a useful model-level effective-bandwidth convention even though waves issue repeated x loads.

I expect `k2` to win: it keeps `k1`'s lean zero-point arithmetic while eliminating 18-byte quant addressing and replacing fix-up loads with aligned dwordx4 loads. `k3` should be close and may save some dispatch overhead, but grouping four waves can constrain workgroup placement and adds no memory-traffic advantage over `k2`. `k1` should beat `k0`, while `k0` is primarily the correctness and scheduling baseline.
