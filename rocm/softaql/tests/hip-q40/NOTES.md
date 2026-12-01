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

## Panel fixes (2026-12-01) — NOT yet run on the PS4

Source: review panel reports F3 (kernel) and Codex adversarial review.

- **k10/k11 row tail.** The grid was `n / R`, so the last `n % R` rows were never written (and `n < R` launched nothing). Now the grid is `(n + R - 1) / R`, the row used for the per-row base pointers is clamped to `n - 1` (tail slots load a duplicate of the last row), the per-wave `row0 + R <= n` guard is gone, and only the y write is guarded. No branch surrounds the loads. Whole 64-thread workgroups are kept.
- **K must be a multiple of 32.** `run_one` rejects anything else with a message (the kernels compute `k / 32` and `k / 8`). K/8 need not be a multiple of 64.
- **Checker.** y is NaN-poisoned before the correctness launch and again before the timed launches; any non-finite result or non-finite normalized error is FAIL (`std::max` used to drop NaN); y is checked again after the timing loop (`max_rel_err_after`). x is signed, -1..1. Gate tightened from 1e-4 to 1e-6, still normalized by sum|d·(q−8)·x|. A FAIL line now names the stage, the row, and got/want.
- **Shapes.** Added `k2592_n4097` (324 tasks, N = 4·1024 + 1) and `k2560_n1027` (N = 4·256 + 3). `run-q40.sh` runs them first for k0/k2/k5/k10/k11, and now also runs k10/k11 on all five standard shapes.
- **wc allocation.** `Weights<T>` keeps the host pointer (for `hipHostFree`) and the device pointer (for the kernel) separately.
- **Timing.** `Q40_REPEATS` (default 50) launches per batch, 5 batches, each ended by one `hipDeviceSynchronize`. The line prints `us_min`, `us_median`, and `us_per_call` (= median, kept for old parsers); `gb_s` uses the median, `gb_s_best` the minimum. Earlier logs' `us_per_call` was one batch, so compare against `us_median`.
- **build.sh.** Fails if clang prints "not a recognized feature" (a misspelled/renamed `-target-feature` is otherwise only a warning; tested with a deliberately misspelled `-unaligned-acess-mode`, rc=1). Fails on `.amdhsa_uses_dynamic_stack 1`. Requires every `.amdhsa_kernel` to declare a zero private segment (12 of 12). FLAT and private-segment checks unchanged. New informational line per build: how many of k10's loop loads are issued before the first float op (`Q40_REQUIRE_LOADS_FIRST=1` makes it a failure). `Q40_SCHED_STRATEGY=max-ilp|max-memory-clause` passes `-mllvm -amdgpu-sched-strategy=…`; unset = compiler default, as in the recorded timings.

### What was checked locally (clang 20.1.8, device-only; no GPU)

```text
q40mv audit: clang accepted every -target-feature (no "not a recognized feature")
q40mv audit: FLAT instructions=0 nonzero-private-segments=0 scratch-markers=0 dynamic-stack=0 kernels=12 zero-private-kernels=12
q40mv audit: k10<4> loop: 5 of 10 loads issued before the first float op, 9 vmcnt waits
q40mv audit: k10<2> loop: 3 of 6 loads issued before the first float op, 5 vmcnt waits
```

- **Load order, honestly:** with local clang 20 the k10 loop is still one basic block, but not all loads come first. k10<4>: the four quant dwords and one x dwordx4 are issued up front; the second x dwordx4 and all four scale loads are sunk into the math. The previous source under the same clang 20 gave 8 of 10 up front (two scales sunk), so the clamp made clang 20's schedule worse for R=4; k10<2> is unchanged (3 of 6 both before and after). With `Q40_SCHED_STRATEGY=max-ilp`, clang 20 issues 10 of 10 and 6 of 6 first. Clang 23 on the PS4 is what matters and was not available here: read the two `k10<…> loop` lines from the PS4 build before trusting any k10 timing, and re-time against the 324 µs figure.
- A CPU transcription of the new k10<4>/k10<2> loop, plus k0 and k2 arithmetic (float, no FMA, same data generator, ASan/UBSan on) passed all seven shapes and K=32/N=3, K=64/N=1 with every row written and no out-of-range index; worst normalized error 7e-8, so the 1e-6 gate has about 15× margin on this arithmetic. That checks the algorithm and the gate, not the GPU.
- Host half of `q40mv.hip` passes `-fsyntax-only` with clang 20; the host executable still cannot be linked here.
