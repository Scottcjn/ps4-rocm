# softaql: AQL in software for the PS4 Pro (gfx7 "Gladius", no AQL in MEC firmware)

Status 2026-11-30: **stage 2 passed on the PS4 Pro** (FINDINGS §2n). Patch: `rocr-6.4.4-softaql.patch`
(on top of `../rocr-6.4.4-ps4-gfx7.patch`). Research: `STAGE1-NOTES.md`; implementation map: `STAGE2-NOTES.md`;
review of the first draft: `WIP-REVIEW.md`; Codex's task: `CODEX-BRIEF.md`; tests: `tests/`.
Stage 1 deviations adopted: barrier-AND resolved on the CPU; grids that aren't whole workgroups are refused.
HIP, first step done 2026-11-30: a HIP kernel compiled by clang 20 for gfx701 (`tests/hip/`, no HIP headers or
device-libs, a generic-pointer helper included) has 0 FLAT instructions and ran bit-exact under softaql
(`logs/softaql-hip3a-kfill.log`: 3 dispatches, 0/4096 wrong, 0 GPU trouble lines). Not CLR yet: next is
comgr + device-libs (Arch ROCm 10.2 packages, which still ship gfx701 bitcode) and CLR with a gfx701 entry.
HIP through CLR done 2026-11-30 (FINDINGS §2o, `STAGE3-NOTES.md`): hello + vadd bit-exact, 40/40 repeats, 0 hangs.

## Problem
ROCr 6.4.4 runs on the Pro (`hsa_init` sees gfx701, FINDINGS §2c) but nothing dispatches: the Gladius MEC
firmware executes PM4 but never parses AQL packets or advances the AQL read index. pm4bridge (§2d) already
dispatches clang code objects on KFD **PM4** queues, bit-exact, ~10 µs per dispatch.

## Idea
Keep ROCr's AQL queue as the *user-facing* object (ring of 64-byte packets, `hsa_queue_t`, read/write
indices, completion signals) so HSA, HIP (CLR) and tools work unchanged. Underneath, translate each AQL
packet into PM4 and submit it to a KFD PM4 compute queue, the path pm4bridge proved works.

## Hook (read from ROCr 6.4.4 source on thebe)
- `core/inc/amd_aql_queue.h:57`: `class AqlQueue : public core::Queue, private core::LocalSignal, public core::DoorbellSignal`.
  The queue *is* its doorbell signal; HIP/HSA submit by `hsa_signal_store_*` on it.
- `core/runtime/amd_aql_queue.cpp:475`: `StoreRelaxed()` picks a doorbell path by `doorbell_type_`:
  2 = AQL hardware doorbell, 0 = legacy GFXIP 7 (dword index), 1 = legacy.
- `amd_aql_queue.cpp:288`: queue is created with `hsaKmtCreateQueueExt(..., HSA_QUEUE_COMPUTE_AQL, ...)`.
- `amd_gpu_agent.cpp:1742`: the only `new AqlQueue`.

**Change:** add `doorbell_type_ = 3` ("soft"), chosen when an env var or the gfx701+Gladius device id says so.
- Create a KFD `HSA_QUEUE_COMPUTE` (PM4) queue instead of an AQL one; the AQL ring stays plain GTT memory.
- `StoreRelaxed()` for type 3: under the existing legacy-doorbell spinlock, translate packets
  `[translated_id, write_dispatch_id)` that are in a valid (non-INVALID) state, append PM4 to the PM4 ring,
  ring the PM4 doorbell. Translation runs in the submitting thread: no extra thread, no polling latency.
- After each packet the PM4 stream itself updates `amd_queue_.read_dispatch_id` (WRITE_DATA) so ROCr's
  queue-full logic works exactly as with firmware AQL.

## Packet translation
| AQL packet | PM4 |
|---|---|
| kernel dispatch | `SET_SH_REG` COMPUTE_PGM_LO/HI, RSRC1/2 (from the code object's kernel descriptor), COMPUTE_NUM_THREAD_X/Y/Z, USER_DATA SGPRs per the descriptor's enable bits (private segment buffer, dispatch ptr → the packet in the ring, queue ptr, kernarg ptr, dispatch id), TMPRING if scratch, then `DISPATCH_DIRECT` with workgroup counts and initiator `0x1` (§2d: `0x21` is wrong on gfx7) |
| header `barrier` bit | `EVENT_WRITE CS_PARTIAL_FLUSH` before the dispatch |
| acquire fence (agent/system) | `ACQUIRE_MEM` cache invalidate (K$/I$/TC as scope needs) |
| release fence + completion signal | `RELEASE_MEM` (TC writeback, write signal value, interrupt if the signal has an event) |
| barrier-AND (≤5 deps) | `WAIT_REG_MEM` on each dep signal == 0 (low then high dword), then release as above |
| barrier-OR | not expressible in PM4: translate on the CPU (block until one dep fires). Rare in HIP. |
| AMD vendor PM4-IB packet (ROCr's cache invalidate, §2c blocker) | `INDIRECT_BUFFER` to the embedded IB (the firmware already executed these fine) |

Completion signal semantics: AQL decrements the signal by 1. The translator knows the value at submit
time, so it writes `value - 1` (absolute). Caveat: only valid while one queue owns the signal's decrements;
check how CLR uses shared signals before relying on it.

## Known traps
1. **FLAT.** Vulkan's hangs were FLAT instructions (§1). HIP code uses generic pointers, which LLVM lowers to
   FLAT on gfx7. Compile with `-mattr=-flat-for-global` and audit every code object for FLAT
   (`bridge/pm4bridge/kernels/audit.sh`); unresolved generic accesses must be fixed in source or refused at load.
2. **Wave shuffles.** HIP `__shfl` uses `ds_bpermute_b32`, which is gfx8+. Unverified what device-libs emit
   for gfx701; kernels using shuffles may need an LDS fallback.
3. **Scratch.** pm4bridge refuses scratch kernels today. Needed for HIP (-O0, spills): private segment buffer
   via buffer resource (no flat-scratch, no FLAT).
4. **Partial workgroups.** AQL grids are in work-items; DISPATCH_DIRECT takes workgroup counts. Check whether
   gfx7 COMPUTE_NUM_THREAD_* has a usable partial-group field (Mesa `sid.h`); otherwise round up and rely on
   kernel bounds checks (HIP's hidden remainder args).
5. **Hangs.** A bad PM4 stream can wedge the queue; §2c needed a reboot after 3 hangs. Every stage runs short
   tests first with a hang counter, like `spec-run.sh`.

## What this buys, honestly
- It unlocks the ROCm stack on the PS4: HSA, HIP via CLR, clang HIP kernels, ROCr tools.
- It does **not** make decode faster by itself. Review (2026-11-30) agrees the GPU is busy ~99% of a token;
  speed comes from kernels. HIP makes writing those kernels much easier than raw pm4bridge.
- Strata still won't run as-is: its gfx906 kernels use dot/packed-math instructions gfx7 lacks. softaql makes
  a gfx701 port *possible*, not free.

## Stages (each has a gate; stop if a gate fails)
0. **Read** CLR's packet use (which types, shared signals, barrier-OR use) and Mesa sid.h partial groups.
1. **ROCr soft queue**: dispatch, barrier bit, barrier-AND, vendor IB, completion signals, read index.
   Gate: ROCr's `hsa_executable_freeze` returns (the §2c blocker); hsa vector_copy bit-exact; 2×1000 dispatches
   none lost; 0 new GPU hangs. Measure per-dispatch overhead vs pm4bridge's 10.7 µs.
2. **HIP hello + vadd** through CLR, `-mattr=-flat-for-global`, FLAT audit = 0. Gate: bit-exact, 0 hangs.
3. **Scratch + real kernels**: llama.cpp HIP backend (gfx701, no dp4a) or our own Q4_0 matvec in HIP.
   Gate: Qwen3-4B Q4_0 decode tok/s HIP vs Vulkan (27.4) on the same console. If HIP is not faster, the payoff
   is tooling only and we say so.
