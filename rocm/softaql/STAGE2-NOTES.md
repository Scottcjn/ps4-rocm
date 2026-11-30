# softaql stage 2 implementation notes

Date: 2026-11-30.  Source base: ROCr 6.4.4 branch `softaql`.

No command in this work was run on the PS4 Pro or on any GPU.  The runtime changes were checked by compiling
the affected C++ translation units with `g++ -fsyntax-only`; the two new HSA tests were compiled and linked on
the host against the existing `$HOME/rocm-gfx7` installation.

## What was implemented

- `HSA_SOFTAQL=1` is read once and changes gfx7 queues only.  Such a queue keeps its public AQL ring but creates
  a separate KFD PM4 queue and executable PM4 ring/IB pool.  The activation banner prints once per process.
- The type-3 doorbell path serializes translation with a mutex, consumes packets in dispatch-index order, marks
  a copied slot INVALID before submitting its translation, and stops at a producer-owned INVALID slot.
- Kernel dispatches use the PM4 sequence from `pm4bridge-ref/pm4bridge.c`: the two `ACQUIRE_MEM` packets,
  `SET_SH_REG` state, `DISPATCH_DIRECT` initiator 1, EOP `RELEASE_MEM`, and `WAIT_REG_MEM`.  Non-multiple grids,
  scratch/wave32/dynamic-stack kernels, unsupported packets, and non-user completion signals fail the queue.
- Stage 2 accepts Flat Scratch Init and Private Segment Size kernel-property SGPRs while continuing to refuse
  actual scratch use.  The Private Segment Buffer SRD is zero, matching the proven pm4bridge stream.
- Completion values default to two proven 32-bit `RELEASE_MEM` writes (high, then low).  The unverified 64-bit
  selector is available only with `HSA_SOFTAQL_SIG64=1`.  Event mailboxes use event index 5, `INT_SEL=2`, and
  32-bit data.  `read_dispatch_id` is retired last with the proven one-dword `WRITE_DATA` form (plus a high-word
  write only at a 2^32 wrap).  The process-wide in-flight table preserves absolute-decrement semantics across
  consecutive packets and queues and removes an entry if ring placement fails.
- Barrier-AND dependencies are waited on by the translating CPU with one deadline for the whole packet.
  Barrier-OR is refused.  Multi-dimensional dispatch is refused by default and can be enabled for a later
  isolated test with `HSA_SOFTAQL_MULTIDIM=1`.
- Vendor PM4-IB packets are validated and rebuilt with BYPASS cache policy.  Soft `ExecutePM4` takes this path;
  both its queue-space and completion waits are bounded and print queue/PM4 indices on timeout.
- Suspend stops translation; Resume restarts it.  Inactivate excludes translation while draining and destroying
  the KFD PM4 queue.  The soft legacy-doorbell pointer remains null.
- Interrupt/event waits are sliced to at most 5 ms while `HSA_SOFTAQL` is enabled, including the general
  multi-signal wait missed by the WIP.  This permits polling progress when CIK drops an EOP interrupt.
- gfx7 soft-mode linear copy/fill and copy-on-engine use host `memcpy`/fill after bounded dependency waits.
  The rect-copy API returns `HSA_STATUS_ERROR_INVALID_ARGUMENT`, because it promises SDMA and neither SDMA nor
  the gfx7 FLAT blit shader is safe for this path.  Cooperative/GWS queues remain refused.
- `hsa-test/hsastress.c` uses two producer threads, 1,000 dispatches each, and a 64-slot queue.  It verifies all
  128,000 output words and reports submission failures, completion losses, lost dispatches, and wrong elements.
  The whole completion phase has one 30-second bound.
- `hsa-test/hsabarrier.c` submits fill A, barrier-AND on A's completion, then fill B to the same buffer.  It
  checks both signals and requires the complete final buffer to contain B's pattern.  `hsa-test/build.sh` builds
  both programs without changing the existing Hawaii code-object flags or FLAT audit.

## File and line map

Line numbers refer to the completed working tree.

- `ROCR-Runtime/runtime/hsa-runtime/core/inc/amd_aql_queue.h:67,269-277,332-346`: public soft-mode controls,
  translator helpers, and per-queue PM4 state.
- `ROCR-Runtime/runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp:80-226`: exact packet encoders, descriptor
  layout, opt-in experiment switches, and process-wide completion tracking.
- `amd_aql_queue.cpp:230-315`: environment parsing, gfx7 gating, one-time banner, and queue-size cap.
- `amd_aql_queue.cpp:479-526`: PM4 ring/IB allocation and KFD `HSA_QUEUE_COMPUTE` creation.
- `amd_aql_queue.cpp:712-835`: bounded waits/ring placement and absolute completion/event/read-index emission.
- `amd_aql_queue.cpp:838-1056`: dispatch, barrier, and validated vendor-IB translation.
- `amd_aql_queue.cpp:1059-1083`: ordered doorbell translation and pre-submit INVALID reset.
- `amd_aql_queue.cpp:1426-1489`: Suspend, Resume, bounded drain, and serialized destroy.
- `amd_aql_queue.cpp:2186-2395`: vendor-IB `ExecutePM4` path and its two bounded waits.
- `ROCR-Runtime/runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp:973-1060,1153-1162,1283-1322`: CPU linear
  copy/fill paths, copy-on-engine coverage, and rect-copy refusal.
- `amd_gpu_agent.cpp:1705-1710,2320-2330`: cooperative-queue refusal and pm4bridge `ACQUIRE_MEM` cache invalidation.
- `ROCR-Runtime/runtime/hsa-runtime/core/runtime/interrupt_signal.cpp:197`,
  `signal.cpp:324,430`, `runtime.cpp:1599`: 5 ms KFD event-wait slices.
- `hsa-test/hsa_test_common.h:1-181`: shared finite-wait setup, allocation, code-object load, and safe packet publish.
- `hsa-test/hsastress.c:1-92`: concurrent 2 x 1,000 wrap/loss test.
- `hsa-test/hsabarrier.c:1-68`: dispatch/barrier/dispatch order test.
- `hsa-test/build.sh:4-13`: unchanged kernel flags/audit and the two new host targets.

## Verification performed here

1. `git diff --check` passed for the ROCr commits.
2. `g++ -std=c++17 -fsyntax-only` passed for `amd_aql_queue.cpp`, `amd_gpu_agent.cpp`,
   `interrupt_signal.cpp`, `signal.cpp`, and `runtime.cpp`, using the repository headers and the pre-existing
   `/tmp/softaql-syntax/amd_trap_handler_v2.h` generated-header stub.
3. `hsastress.c` and `hsabarrier.c` passed `gcc -fsyntax-only -Wall -Wextra` and linked successfully against
   `$HOME/rocm-gfx7/lib/libhsa-runtime64` into `/tmp`.
4. A real CMake configure was attempted in `build-victus-gcc`.  It cannot generate a build because the installed
   Clang 20 CMake package references missing `/usr/lib/llvm-20/lib/libclangBasic.a`.  LibEdit is also not found.
   No dependency was installed, so a full object/link build was not possible.

## Assumptions and facts not verified on target hardware

- No PM4 emitted by this implementation has been run on Gladius.  The copied pm4bridge dispatch sequence is
  known from prior evidence, but its use inside this queue lifecycle is not yet proven.
- `RELEASE_MEM (INT_SEL=3, DATA_SEL=1)` is used for each 32-bit absolute signal half.  The 32-bit form is proven,
  but two ordered writes to an HSA signal have not been tested here.  `DATA_SEL=2` remains explicitly unverified
  and is off by default.
- The one-dword `WRITE_DATA` form is supported by prior notes, not by a run in this work.  Its high-word behavior
  at the 2^32 dispatch-index wrap is untested.
- CIK event delivery can lose interrupts with PASID 0.  The mailbox write and 5 ms polling slices should recover,
  but their latency and CPU cost have not been measured.  Enabling the env var makes the wait slicing
  process-wide, including other agents in a mixed system.
- Multi-dimensional `DISPATCH_DIRECT` values are unverified and therefore disabled by default.  Partial workgroups
  remain refused rather than rounded.
- The PM4 ring and IB pool use ROCr executable system allocation, not pm4bridge's explicit uncached allocation.
  CPU-to-MEC visibility of repeated cached writes is assumed from ROCr's existing PM4 IB behavior.
- Kernel descriptors and every pointer dereferenced by the translator are assumed host-readable.  Destroying a
  dependency signal while a barrier packet still names it remains invalid producer behavior.
- CPU copy/fill assumes all memory passed on this PS4 path is host-visible GTT.  This is not generally true for
  discrete ROCm allocations; the path is consequently restricted to a gfx7 agent with `HSA_SOFTAQL=1`.
- Two simultaneous soft queues (for example, a utility queue plus a user queue), shared completion signals across
  them, and the process-wide in-flight table have not been exercised.
- Flat Scratch Init and Private Segment Size SGPR values follow the Stage 1 source analysis.  A compiled kernel
  requesting those SGPRs but no actual scratch has not been dispatched.
- A queue error leaves the failing packet's and later packets' completion signals unsatisfied.  The default ROCr
  callback aborts, but a custom callback can leave an infinite application wait hung; target tests use finite waits.
- A CPU barrier wait occurs while holding the queue translation mutex.  One packet deadline limits the stall, but
  a producer thread needed to satisfy that dependency can still be delayed until the queue error timeout.
- On an `ExecutePM4` completion timeout the local signal is deliberately leaked because the queued GPU packet may
  still write it later.  Recovery after a soft queue error is not implemented or verified.
- Profiling timestamps are not emitted.  Correct dispatch results are in scope; meaningful CLR profiling times are not.
- CLR 6.4.4 still has no gfx7 device-table row.  These ROCr changes and HSA tests do not make HIP accept the agent.

## Recommended target test order

Use an external process timeout/hang counter for every step.  Do not combine the experimental env vars on a first
run.

1. With `HSA_SOFTAQL` unset, run `hsafill` under `PS4_PM4_TIMEOUT_MS`.  This is only a no-regression check for the
   old path; on the current console evidence it is expected to time out at executable freeze.
2. Run a minimal `hsa_init` + queue create + queue destroy program with
   `HSA_SOFTAQL=1 HSA_SOFTAQL_TRACE=1`.
3. Run through code-object load and `hsa_executable_freeze`, then stop.  This is the first vendor-PM4-IB gate.
4. Run one `hsafill` dispatch with `HSA_SOFTAQL=1 HSA_SOFTAQL_TRACE=1` and confirm its output, completion value,
   event wakeup, and clean queue destruction.
5. Run `HSA_SOFTAQL=1 HSA_SOFTAQL_TRACE=1 ./hsabarrier ./k.co`.
6. Temporarily reduce `PER_PRODUCER` in a copy of `hsastress.c` and run a small stress case.  If clean, run the
   checked-in `HSA_SOFTAQL=1 ./hsastress ./k.co` for the full 2 x 1,000 case.
7. Only after all default tests pass, try `HSA_SOFTAQL_SIG64=1` and `HSA_SOFTAQL_MULTIDIM=1` separately, one packet
   at a time, with the hardware hang counter active.  No current checked-in test emits a multidimensional grid.
