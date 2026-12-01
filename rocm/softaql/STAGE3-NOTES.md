# Stage 3 notes: HIP/CLR 6.4.4 on PS4 Pro through softaql

Date: 2026-11-30. CLR base: tag `rocm-6.4.4`; completed branch: `softaql-gfx7`.
ROCr base: existing `ROCR-Runtime` branch `softaql` at `5f271660`; no ROCr change was needed.

No command in this work was run on the PS4, on a GPU, over SSH, or over the network. The target build and the
two hardware gates remain for Scott/Claude to run on the PS4.

## Queue compatibility analysis

### What CLR 6.4.4 sends

- `roc::VirtualGPU` owns a normal HSA AQL multi-producer queue. Kernel launches reserve one 64-byte packet,
  fill `hsa_kernel_dispatch_packet_t`, publish its header with release ordering, and ring the queue doorbell.
- A dispatch contains the kernel descriptor address, kernarg pointer, exact global sizes, local sizes, dynamic
  LDS plus the kernel's fixed LDS, and the kernel metadata's private-segment size. CLR does not round the global
  size to a whole workgroup here. A kernel with compiler stack/spills gets a nonzero private segment.
- Normal launches use `HSA_PACKET_TYPE_KERNEL_DISPATCH`, usually with the barrier bit set and agent- or
  system-scope acquire/release fences. The packet setup field reports one, two, or three dimensions.
- Dependencies that cannot live in a dispatch are emitted as `HSA_PACKET_TYPE_BARRIER_AND`, at most five
  dependency signals per packet. Marker/fence work also uses barrier-AND. Signals are normally initialized to 1
  and completion decrements them to 0. CLR does not emit barrier-OR in these paths.
- The AMD barrier-value vendor packet is enabled only for gfx90a/gfx94x in `rocsettings.cpp`, so it is disabled
  on gfx701. ROCr can still issue its validated vendor PM4-IB packet while loading/freezing an executable; that
  packet is already supported by softaql Stage 2.
- Profiling or an attached completion requests a user signal on the dispatch. A synchronous fence is another
  barrier-AND followed by a CPU signal wait.
- CLR creates and loads its internal OpenCL-C blit program when a virtual GPU is created even if the requested
  operation later uses an HSA copy. Its linear copy/fill kernels use one-dimensional, whole-workgroup grids;
  image and rectangular kernels can be multidimensional.

### What softaql accepts and refuses

The exact checks are in `ROCR-Runtime/runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp`:

- Accepted packet types are kernel-dispatch, barrier-AND, and the validated AMD vendor format-1 PM4-IB packet.
  Barrier-OR, agent-dispatch, other packet types, and other vendor formats fail the queue.
- Every grid and workgroup dimension must be nonzero, and every grid dimension must be an exact multiple of its
  corresponding workgroup dimension. Anything but 1D is refused unless `HSA_SOFTAQL_MULTIDIM=1`.
- A dispatch is refused for any actual private segment/scratch, descriptor scratch enable, wave32, dynamic
  stack, kernarg preload, null kernel object, misaligned entry point, more than 64 KiB group segment, or a user
  SGPR layout above 16 dwords/mismatching the descriptor.
- Completion must be a user signal. The default writes the 64-bit value as two proven 32-bit writes;
  `HSA_SOFTAQL_SIG64=1` enables the unverified qword form and must stay off for these tests.
- Barrier-AND dependencies are waited by the translating CPU with a bounded deadline. The queue is failed on a
  timeout. Multi-dimensional and 64-bit-signal experiments remain opt-in and are not needed here.

The checked-in tests deliberately stay inside that envelope: `hello` launches 1x1, and `vadd` launches
1,048,576 work-items as exactly 4096 workgroups of 256. Both are 1D, both are built at `-O2`, and the extracted
code objects must have zero FLAT instructions before either executable can run. Scratch is still a hard failure,
not a supported feature.

## CLR changes

Three small commits were made in `clr/` with the requested author and trailer:

1. `abed336 Add gfx701 to the ROC device ISA table`
   - Adds gfx701 as ROC-supported, PAL-unsupported, version 7.0.1, no SRAMECC/XNACK, four SIMDs/CU, wave64,
     and 64 KiB LDS.
   - The other pre-gfx8/pre-gfx9 conditions inspected are capability choices rather than rejection gates:
     gfx7 gets the existing pre-gfx8 SGPR count, pre-gfx9 settings, wave64, and no gfx9+ OpenCL/SVM features.
     HIP's ELF/code-object parsers already contain gfx700 through gfx705 cases.
2. `9ec9db4 Disable FLAT lowering for gfx7 COMGR codegen`
   - Adds `-mattr=-flat-for-global` to COMGR's BC-to-code-object options for gfx7. This is after device-library
     linking, so it covers the full linked module used by CLR's runtime-built internal blit program.
3. `54283b9 Route gfx7 linear copies through ROCr`
   - Forces gfx7 H2D, D2H, and D2D linear buffer copies through `DmaBlitManager`/ROCr.
   - If the ROCr copy fails, CLR prints a clear error and refuses the shader fallback. With
     `HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0`, ROCr Stage 2 performs these copies on the CPU. This is the path exercised
     by all three `hipMemcpy` calls in `vadd`.

The exported diff is `clr-6.4.4-softaql-gfx7.patch`. It intentionally contains only the three CLR source
changes. No image support, scratch support, OpenCL runtime, or unrelated refactor was added.

## Build and test tooling

- `build-clr-ps4.sh` configures with Ninja, `RelWithDebInfo`, HIP on, OpenCL off, tests off, profiling API and
  rocprofiler-register off. It uses `~/hip-src`, `~/rocm-softaql`, and `~/rocm-arch/opt/rocm`, installs only to
  `~/rocm-hip`, logs configure/build/install separately, and refuses either protected prefix as its install
  destination. Arch's private LLVM library directory is present in build and runtime search paths.
- `hip-test/build.sh` performs separate device-only and host-only clang compilations. The device pass alone gets
  `-flat-for-global` and `+enable-ds128`, code-object v5, gfx701, and Arch's device-library directory. The exact
  device object is bundled into the host program. The script then extracts `.hip_fatbin`, unbundles gfx701,
  byte-compares it with the input object, disassembles it, counts `flat_`, and fails unless the count is zero.
- `hip-test/hello.hip` checks device count/properties, launches an empty 1x1 kernel, and synchronizes.
- `hip-test/vadd.hip` allocates three 1M-float device buffers, does two H2D copies, launches a 4096x256 vector
  add, does one D2H copy, and compares every result exactly. Inputs and sums are exactly representable floats.
- `hip-test/run.sh [hello|vadd ...]` supplies `HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0`, applies `timeout -k 5 60`, logs
  each program, records GPU-trouble counts before/after, shows new kernel lines, detects surviving processes,
  and fails on a program error or any increase in the trouble counter.

## Verification performed off-target

1. `git -C clr diff --check rocm-6.4.4..softaql-gfx7` passed; the CLR worktree is clean.
2. The modified `device.cpp`, `devprogram.cpp`, and `rocblit.cpp` passed `g++ 15.2 -std=c++17 -fsyntax-only`
   against the checked-in OpenCL headers, ROCr 6.4.4 headers, and Arch comgr 10.2 headers. Only existing
   deprecation warnings were emitted.
3. `bash -n` passed for all three scripts. A build-script smoke run stopped loudly at the first missing target
   prerequisite (`~/hip-src/VERSION`) and did not configure or install anything.
4. Clang 20 `-###` confirmed the device-only invocation passes `-target-feature -flat-for-global` and
   `-target-feature -enable-ds128` only to the amdgcn cc1 job.
5. The device bundle/list/unbundle path and host-only `.hip_fatbin` embedding/extraction path were exercised
   locally; the extracted bundle was byte-identical, and the host halves of both HIP tests compiled against the
   supplied headers. This plumbing test used no device libraries or GPU.
6. A local end-to-end HIP compile was attempted but cannot represent the target: the host has clang 20, while
   the supplied Arch 10.2 device-library layout is for clang 23/24 and clang 20 rejects it as undiscoverable.
   The brief records clang 23.1.5 plus these same libraries as already proven for gfx701 on the PS4.

Not verified here: a full CLR configure/link with PS4 gcc 16, COMGR accepting the new codegen option at runtime,
the internal blit program's generated ISA, HIP initialization, any AQL packet from CLR on hardware, copy
coherency through the new route, or either numerical test. Those are target gates, not claimed successes.

## Exact PS4 run order

Keep the first hardware attempts separate. Do not enable `HSA_SOFTAQL_SIG64` or
`HSA_SOFTAQL_MULTIDIM`.

1. Prepare the already specified private prefixes: unpack Arch ROCm at `~/rocm-arch/opt/rocm`, keep the proven
   ROCr-softaql install at `~/rocm-softaql`, and place the ROCm/HIP 6.4.4 source tree at `~/hip-src`.
2. From this Stage 3 directory, confirm `git -C clr branch --show-current` prints `softaql-gfx7`. If transferring
   only the patch instead, start at CLR tag `rocm-6.4.4` and apply `clr-6.4.4-softaql-gfx7.patch` before building.
3. Run `./build-clr-ps4.sh`. On failure, stop and return `logs/clr-configure.log` or `logs/clr-build.log`; do not
   proceed with a partial install. On success, confirm `~/rocm-hip/lib/libamdhip64.so` exists.
4. Run `cd hip-test && ./build.sh`. Stop unless both extracted audits say `FLAT instructions = 0`.
5. Run the smallest gate alone with tracing: `HSA_SOFTAQL_TRACE=1 ./run.sh hello`. Stop on a nonzero return,
   timeout, queue error, surviving process, or an increased GPU-trouble count.
6. Only after `hello` is clean, run `HSA_SOFTAQL_TRACE=1 ./run.sh vadd`. Require `1048576 floats bit-exact`,
   return code 0, and no new GPU-trouble line.
7. If both isolated gates pass, run `./run.sh` once without trace as the combined regression and retain
   `hip-test/logs/hello.log`, `hip-test/logs/vadd.log`, plus relevant kernel journal lines.

## Top hang and failure risks

1. **FLAT remains the primary hang risk.** User test objects are audited byte-for-byte after embedding, but CLR's
   runtime COMGR blit object is not externally extracted by this harness. The COMGR codegen option should cover
   it, and the tested linear copies never launch it, but `hipMemset`, images, rectangular copies, or another
   internal path must not be tried until that internal object is independently audited.
2. **Scratch/spills are unsupported.** A nonzero private segment is refused by softaql. This should be a queue
   error rather than bad PM4, but an application waiting forever after a custom error callback can still appear
   hung. Keep `-O2`, inspect the first queue error, and retain the outer timeout.
3. **Partial or multidimensional grids are refused.** The two gates use exact one-dimensional grids. General HIP
   programs often do not, and enabling `HSA_SOFTAQL_MULTIDIM=1` would broaden the hardware risk without proving
   partial workgroups.
4. **Runtime/toolchain skew is real.** CLR is 6.4.4 while comgr/device-libs are Arch 10.2. The relevant API and
   gfx701 bitcode are present, but only the PS4 configure/build and first runtime COMGR invocation can prove the
   combination. A COMGR failure is safer than launching unaudited ISA.
5. **Signal/event behavior is still experimental CIK territory.** Leave the default two 32-bit signal writes in
   place, keep the external timeout, and treat any new KFD/ring/preemption/reset line as a failed gate even if a
   program prints PASS.

## Corrections and results after the PS4 runs (Claude, 2026-11-30)

Everything above was Codex's off-target work. What happened on the PS4:

1. **The comgr option was wrong twice.** `-mattr=-flat-for-global` is an llc flag; the clang driver rejects it
   ("unknown argument"). Replaced by `-Xclang -target-feature -Xclang -flat-for-global`. Even then, adding it only
   at codegen (`linkImplLC`) had **no effect**: CLR's source->bitcode compile already fixes each function's target
   features. The runtime blit object dumped with `GPU_DUMP_CODE_OBJECT=1` had 118 FLAT instructions, with the exact
   per-kernel counts of a FLAT-allowed offline build. Fixed by adding the option to `compileImplLC` too (e038254).
2. **FLAT-off does not remove all FLAT.** Accesses through pointers the compiler cannot prove global stay FLAT.
   Offline, the blit source with the option has 18 FLAT, all in `__amd_rocclr_batchMemOp` (generic addresses).
   `hipStreamBatchMemOp` is therefore refused on gfx7.
3. **LLVM cannot disassemble gfx7** ("disassembly not yet supported for subtarget"), so `llvm-objdump` audits read
   nothing. Audits now use the compiler's own `-save-temps` assembly (tests) or `flatscan.py`/`flatfuncs.py`: every
   gfx7 FLAT instruction's first dword has bits 31:26 = 0b110111, so a scan of all `.text` dwords with 0 hits proves
   no FLAT. Validated: it catches a known `flat_store_dword`; on a FLAT-allowed blit build it found 405 = the 405
   `flat_` lines in the assembly (no false positives there).
4. Build fixes: HIP PCH off (HIP 6.4.4 fp16 headers vs clang 23); hipcc install takes only files that exist (Arch's
   hipcc is a binary, no Perl helpers); tests force-include `clang23_ocml_compat.h` (3 ocml f64 declarations and
   `__AMDGCN_WAVEFRONT_SIZE`, both dropped by clang 23). Device-libs 10.2 link with "different data layouts"
   warnings (newer LLVM than clang 23.1.5); harmless for these kernels, unverified in general.
5. CLR start-up failed on the mgpu sync buffer (fine-grain SVM atomics, absent on gfx7): now skipped on gfx7;
   multi-device cooperative launches are refused.
6. Two softaql (ROCr) bugs found by HIP: the in-flight signal table was a function-local static destroyed before
   CLR's exit-time `hsa_queue_destroy` (SIGSEGV at exit; now leaked on purpose, e3583bb), and CPU copies used the
   GPU-side alias of pinned host memory (SIGSEGV in vadd; now translated via PtrInfo, b99538a).

**Results on the PS4 Pro (gfx701), HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0:** `hello` PASS (HIP sees gfx701, 36 CUs, wave64,
5.5 GiB; empty kernel), `vadd` PASS (1,048,576 floats bit-exact: hipMalloc, 2x hipMemcpy H2D, 4096x256 launch,
hipMemcpy D2H), then both 20 more times: 40/40 PASS. 0 GPU-trouble kernel lines all session. The softaql trace showed
only our kernels dispatched (no blit kernel ran).

**Verified after the fix (01:13Z 12/1):** `hello` with `GPU_DUMP_CODE_OBJECT=1`; `flatfuncs.py` on the runtime blit
object: 2061 dwords, 18 FLAT-pattern words, all in `__amd_rocclr_batchMemOp` (refused on gfx7). Was 118 across 10
kernels before e038254. Fill/copy blit kernels are FLAT-free, but hipMemset and 2D/3D copies have still never been run
on the PS4 (they may also hit softaql's refusal of partial grids). Scratch, partial grids, multi-dim grids, long runs,
and real workloads are untested.
