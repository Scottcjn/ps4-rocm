# softaql WIP review (commit 0d34425 "softaql WIP", parent ab0f56b)

Read-only review, 2026-11-30. Nothing was built, run, or sent to a GPU. Everything below is from reading
the diff, the full changed files, `pm4bridge-ref/pm4bridge.c`, SPEC, CODEX-BRIEF and STAGE1-NOTES.

Shorthand: `Q` = `ROCR-Runtime/runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp`,
`QH` = `.../core/inc/amd_aql_queue.h`, `A` = `.../core/runtime/amd_gpu_agent.cpp`,
`S` = `.../core/runtime/signal.cpp`, `IS` = `.../core/runtime/interrupt_signal.cpp`,
`R` = `.../core/runtime/runtime.cpp`, `P` = `pm4bridge-ref/pm4bridge.c`. Line numbers are HEAD of branch `softaql`.

What I did not check: the libhsakmt side beyond `queues.c:693-705`; anything in CLR; whether the code links.
Compile status: Codex's log (`codex-stage2.log:28841`, `:31581`, `:40056`) shows `g++ -fsyntax-only` passing for
all five changed `.cpp` files on the Victus. There are no object files in `build-victus*`, so no full build or
link was done, and I cannot tell whether the syntax check was re-run after the last edit.

---

## 1. Completeness

### 1.1 CODEX-BRIEF scope

| # | Item | State | Where |
|---|---|---|---|
| 1 | Off by default, `HSA_SOFTAQL=1`, read once | done | `Q:215-221` (static, read once) |
| 1 | One stderr line when active | partial: prints once **per queue**, not once | `Q:284` |
| 1 | Byte-identical when off | done, see §1.3 | |
| 2 | `doorbell_type_ == 3`, PM4 KFD queue, separate `HsaQueueResource` | done | `Q:280-285`, `Q:458-485`, `QH:334` |
| 2 | Translation in `StoreRelaxed` under a mutex | done | `Q:990-1007` |
| 2 | INVALID-header reset | present but in the wrong place (bug B1) | `Q:1003` |
| 2 | Per-slot IB pool | done | `Q:465-472`, `Q:881-884` |
| 2 | `read_dispatch_id` updates | done (2-dword `WRITE_DATA`, unproven form, B4) | `Q:803`, `Q:161-169` |
| 2 | Completion signals: absolute write + in-flight table | done (64-bit `data_sel 2`, unproven form, B3) | `Q:753-800`, `Q:197-211` |
| 2 | Interrupt / event handling | partial: event packet done `Q:797-799`; wait clamp at 3 sites, 4th site missed (B8) | `IS:197`, `S:429`, `R:1599` |
| 2 | Suspend / Resume / SetPriority with the PM4 ring | done | `Q:1350-1366`, `Q:1394-1404` |
| 2 | Inactivate drain, destroy | partial: drain done `Q:1371-1386`, cleanup `Q:605-618`; no lock against a concurrent translator (B7) | |
| 3 | `HSA_SOFTAQL_TRACE=1` | done (dispatch, barrier-AND, vendor IB) | `Q:282-283`, `Q:925-931`, `Q:942-944`, `Q:968-970` |
| 3 | `HSA_SOFTAQL_TIMEOUT_MS` on every CPU wait | partial: translator waits are bounded; `ExecutePM4` has two unbounded waits in soft mode (B2) | `Q:223-234`; gaps `Q:2106`, `Q:2256` |
| 4 | `hsastress.c`, `hsabarrier.c`, `build.sh` | **missing** (hsa-test has only the old files) | |
| 5 | `STAGE2-NOTES.md` | **missing** | |

### 1.2 STAGE1-NOTES §0 decisions

| # | Decision | State | Where / note |
|---|---|---|---|
| 1 | PM4 queue, separate rsrc, power-of-two ring, executable alloc | done | `Q:253` (16 KiB), `Q:463-467`, `Q:479-485` |
| 2 | Keep AQL ring, `amd_queue_`, `LEGACY_DOORBELL` kind | done | `Q:339` |
| 3 | `hsaKmtUpdateQueue` gets the PM4 ring | done | `Q:1352-1354`, `Q:1361-1363`, `Q:1400-1402` |
| 4 | Bounded drain in `Inactivate` | done | `Q:1371-1386` |
| 5 | Real mutex for type 3 | done | `Q:992`, `QH:344` |
| 6 | In-order loop, stop at INVALID, ignore doorbell value | done | `Q:994-1005` |
| 7 | Store INVALID after copying the slot | **wrong order**: stored after submit (B1) | `Q:1001-1003` |
| 8 | One IB slot per AQL slot, 128 dwords | done | `Q:88`, `Q:881-883` |
| 9 | pm4bridge IB unchanged, initiator 1, ring = IB jump + completion | done; one difference in SGPR 0-3 contents (B10) | `Q:887-918`, `Q:924` |
| 10 | `ACQUIRE_MEM 28C00000` before / `08400000` after every dispatch | done | `Q:887`, `Q:918` |
| 11 | No packet for the barrier bit | done | (nothing emitted) |
| 12 | Never index 7, `CS_PARTIAL_FLUSH`, `ATOMIC_MEM`, `MEM_SEMAPHORE`, `0x21` | done in the translator. The stock index-7 code still exists at `Q:2169` but is unreachable in soft mode (`Q:2136`) | |
| 13 | Absolute value by `RELEASE_MEM` to `handle + 8` | done, unproven selector (B3) | `Q:795-796` |
| 14 | Process-global in-flight table | done; stale entry on a failed translate (B13) | `Q:762-792` |
| 15 | Order: value, event, read index last | done | `Q:795-803` |
| 16 | Event packet `int_sel 2`, `data_sel 1` | done | `Q:797-799` |
| 17 | Clamp event wait at the three sites | partial (B8) | `IS:197`, `S:429`, `R:1599` |
| 18 | Refuse non-USER completion signal | done | `Q:757-760` |
| 19 | Barrier-AND on the CPU, bounded, queue error on timeout | done. Optional `WAIT_REG_MEM` env variant not written | `Q:945-947`, `Q:704-716` |
| 20 | Refuse non-multiple grids | done. Optional partial-group env experiments not written | `Q:813-819` |
| 21 | `ExecutePM4` takes the vendor-IB branch | done, but its waits are unbounded (B2) | `Q:2136`, `Q:2175`, `Q:2226`; translator `Q:951-971` |
| 22 | `InvalidateCodeCaches` sends pm4bridge's `ACQUIRE_MEM` | done | `A:2312-2320` |
| 23 | Refuse barrier-OR, agent dispatch, other vendor formats | done | `Q:948-950`, `Q:952-955`, `Q:972-976` |
| 24 | Refuse scratch, wave32, preload, unaligned entry, SGPR mismatch | done, but **also refuses Flat Scratch Init (bit 5)**, which §5.2 says not to (B9) | `Q:827-844`, `Q:875-879` |
| 25 | Refuse cooperative / GWS | done | `A:1700`, `Q:2593` |
| 26 | Errors through the existing handlers | done; codes match the tables at `Q:1838-1855` and `Q:1911-1937` | `Q:692-702` |
| 27 | CPU path for `DmaCopy` / `DmaFill` | partial: three entry points done; `DmaCopyOnEngine`, `DmaCopyRect` not gated (B12) | `A:973-978`, `A:1045-1058`, `A:1309-1313` |
| 28 | CLR has no gfx7 row | not in scope here | |

### 1.3 Gating with `HSA_SOFTAQL` unset

Every behavioural change is behind `doorbell_type_ == 3` or `SoftModeEnabled()`. I found no ungated change in
behaviour. Things that do run in stock mode and are harmless:

- `Q:317` zeroes the new member `soft_pm4_rsrc_`; `Q:252-260` initialise new members; `QH:344` constructs one more
  `KernelMutex` per queue; `Q:458-461` scope guard sees null pointers and does nothing.
- `Q:498-500`, `Q:506`, `Q:1352-1353`, `Q:1361-1362`, `Q:1400-1401`: ternaries that pick the old value.
- `Q:2136`, `Q:2175`, `Q:2226`: extra `doorbell_type_` term, same result when not 3.
- `IS:197`, `S:429`, `R:1599`: one call to `SoftModeEnabled()` (a static bool) on the wait path, same timeout value.
- `A:973`, `A:1045`, `A:1309`, `A:1700`, `A:2312`: early `if` that is false.
- The object layout of `AqlQueue` grows. No one outside ROCr depends on it.

So "byte-identical behaviour" holds as far as I can read. The binary itself is of course different.

### 1.4 PM4 encodings against pm4bridge

Checked word by word:

| Packet | softaql | pm4bridge | Result |
|---|---|---|---|
| Header | `Q:100-102` | `P:66` | same |
| `ACQUIRE_MEM` | `Q:110-119`, values `Q:887`, `Q:918` | `pk_acquire_mem`, `P:84-85` | same (`C0055802, coher, FFFFFFFF, 0, 0, 0, 4`) |
| `SET_SH_REG` | `Q:121-127` | `P:240-245` | same |
| `RELEASE_MEM` dword 1 | `0x04028514` `Q:133` | `P:254-259` | same: type 0x14, **event index 5**, l2_wb, l2_inv, BYPASS |
| `RELEASE_MEM` dword 2 | `(int_sel<<24)|(data_sel<<29)` `Q:134` | `P:260-262` | same layout |
| `WAIT_REG_MEM` | `Q:142-151` | `P:270-280` | same |
| `INDIRECT_BUFFER` | `Q:153-159` | `P:282-289` | same |
| Dispatch IB, 83 dwords | `Q:887-918` | `P:838-898` | same order and counts; y/z are no longer fixed to 1; SGPR 0-3 differ (B10) |
| Ring pointers, pad NOP, doorbell | `Q:718-751` | `P:297-335` | same |
| `WRITE_DATA` | `Q:161-169` (`0x04100500`) | not in pm4bridge | matches STAGE1-NOTES §3.3, not pm4bridge |

Selector combinations used that pm4bridge never sent: `RELEASE_MEM (int 3, data 2)` at `Q:796` and
`(int 2, data 1)` at `Q:798` (the second is proven by kfdtest per notes §3.3; the first is proven by nobody).

---

## 2. Bugs

### Group A: could hang or wedge the GPU queue (needs care before the first run on thebe)

None of these is a certain wedge. They are the places where softaql sends something this firmware has not been
shown to accept, on every packet.

**B3. 64-bit `RELEASE_MEM` (`data_sel = 2`, `int_sel = 3`) on every completion signal. `Q:795-796`.**
STAGE1-NOTES §8.1 lists this as not settled; the brief says copy pm4bridge's encodings and do not invent new
ones. `int_sel 3` means "wait for write confirm", so if the MEC does not complete a 64-bit write the packet sits
at end-of-pipe and the HQD stalls. The first packet with a completion signal is the `ExecutePM4` from
`hsa_executable_freeze`, so this is hit on the first test.
Fix: default to two proven 32-bit writes `(int 3, data 1)`: high dword to `handle + 12` first, then low dword to
`handle + 8` (for the usual 1 -> 0 the high dword does not change, so a reader never sees a wrong value). Keep the
single 64-bit packet behind an env var (for example `HSA_SOFTAQL_SIG64=1`) for a later, separate test.

**B4. `WRITE_DATA` with two data dwords on every packet. `Q:161-169`, used at `Q:803`.**
Only the one-dword form is proven (notes §3.3, §8.2). Low risk, but it is on every packet and it has
`wr_confirm` set.
Fix: when `(index + 1) >> 32 == index >> 32` (always, in practice) write only the low dword with the proven
5-dword packet. Use the 6-dword form only at the 2^32 wrap, or never.

**B5. The vendor PM4-IB packet is forwarded without any check. `Q:964-967`.**
`ring[0..3]` are copied from the AQL slot. A producer that writes format 1 with a bad `ib_jump_cmd` puts an
arbitrary header into the PM4 ring. Today the only producer is `ExecutePM4`, so this is a guard against future
callers and memory corruption, not a known failure.
Fix: require `jump[0] == 0xC0023F02`, `jump[1] & 3 == 0`, size field `1..0xFFFFF`, valid bit set; rebuild dword 3
as `(size) | 1<<23 | 2<<28` and dword 2 as `& 0xFFFF`; otherwise `SoftQueueError(23, 256, ...)`.

**B6. 2-D and 3-D dispatches go out unchecked. `Q:889-891`, `Q:908-910`.**
pm4bridge only ever sent `wg_y = wg_z = 1` and `groups_y = groups_z = 1` (notes §3.2, §8.3). The code now sends
whatever the packet says.
Fix: in stage 2 refuse `workgroup_size_y/z != 1` or `grid_size_y/z != 1` unless an env var
(`HSA_SOFTAQL_MULTIDIM=1`) is set, and list the multi-dim test late in the test order.

**B14. `Suspend()` followed by more submissions. `Q:1350-1356`.**
With the queue at 0 %, the translator keeps appending until the 16 KiB ring is full, then `SoftPlaceRing` times
out and raises a queue error (`Q:728-730`). Stock AQL just lets packets wait. Not reached in stage 1 (the callers
are the scratch paths at `Q:1457`, `Q:1523`, `Q:1887`, `Q:1993`; the last two run after an error anyway).
Fix: in `StoreRelaxed` return without translating while `suspended_`; have `Resume()` run the translate loop once.

### Group B: CPU-side hangs and lost packets (no GPU wedge, but the process stalls)

**B1. INVALID is stored after the packet was submitted. `Q:1001-1003`. Highest-priority code bug.**
Sequence today: copy slot, translate, place in ring, ring doorbell (`Q:978-979`), then store INVALID (`Q:1003`).
The GPU can finish the packet and write `read_dispatch_id = index + 1` before the CPU reaches line 1003 (a
dispatch takes about 10 µs; the translating thread can be preempted). A producer waiting on a full queue then
reuses the slot for packet `index + size`, writes its body and a valid header, and the translator overwrites
that new header with INVALID. The loop then stops at that slot forever (`Q:999`): the packet is lost and every
later packet on the queue is stuck behind it. Needs a full queue, so hsastress (2 x 1000) is the test that would
hit it.
Fix: store INVALID immediately after the `memcpy` at `Q:1001`, before `SoftTranslatePacket`. Decision 7 says
exactly this ("after copying a slot"). On a translate failure the queue is failed anyway, so the header does not
need to be restored. The Dispatch Ptr SGPR still points at the slot; kernels do not read the header (notes §5.2).

**B2. `ExecutePM4` has two waits with no timeout in soft mode. `Q:2106-2108` and `Q:2256-2257`.**
- `Q:2106`: `while (write_idx - read >= size) YieldThread();` If the soft queue has failed or the GPU stopped
  consuming, this never ends.
- `Q:2256`: `hsa_signal_wait_scacquire(local_signal, LT, 1, (uint64_t)-1, ACTIVE)`. If translation failed
  (`soft_failed_`), the packet is never sent and this spins forever. This is the same symptom as the original §2c
  hang, just moved. Notes §7 asked for a bound here.
Fix: in soft mode bound both with `SoftTimeoutMs()`. On timeout print write/read index, `soft_translated_id_`,
PM4 rptr/wptr, then raise the queue error and return (the function is `void`; do not `_exit` as the PS4 debug
path at `Q:2247` does, unless Scott wants that). Do not destroy `local_signal` while a packet that names it may
still be in the ring: leak it on the timeout path.

**B8. The general multi-signal wait is not clamped. `S:324` (`Signal::WaitMultiple`).**
The clamp was put at `S:429`, which is in `WaitAnyExceptions` (the exception-monitor loop), because notes §2.4
gave line 428 and called it `Signal::WaitAny`. That was my error in the notes: the line was right for the old
file but the function name was wrong, and the site that user waits go through is `S:324`. So
`hsa_signal_wait_any` / `hsa_amd_signal_wait_all`, and the async-events loop when `wait_any` is on (`R:1617`,
timeout -1), still sleep for the caller's full timeout if KFD drops the EOP interrupt (PASID 0).
Fix: add `if (AMD::AqlQueue::SoftModeEnabled()) wait_ms = std::min(wait_ms, 5u);` before `S:324`.

About the three clamps that are there (the question in the brief):
- All three are gated on `SoftModeEnabled()`.
- `IS:197` uses `std::min(wait_ms, 5u)`: correct. The loop re-reads the value and checks the caller's timeout
  each pass (`IS:158-170`), so the only cost is a wake-up every 5 ms while blocked.
- `R:1599`: sane. The loop re-checks every signal after each wake (`R:1651-1695`). Cost: the async-events
  thread wakes 200 times a second while idle.
- `S:429` forces 5 ms even when `wait_ms` was 0 ("another waiter is already asleep, do not sleep",
  `S:353-356`). It turns a busy poll into a 5 ms sleep, which is harmless, but it should be
  `std::min(wait_ms, 5u)` like the other one. This site only watches CPU-written exception signals, so the clamp
  there is not needed for correctness; keeping it does no harm.
- The process-wide switch means a mixed system (soft GPU plus any other agent) gets 5 ms slices everywhere. Fine
  on the PS4.

**B7. `Inactivate()` and the destructor do not exclude a running translator. `Q:1368-1392`, `Q:605-618`.**
`hsaKmtDestroyQueue` frees libhsakmt's queue struct, and `soft_pm4_rsrc_.Queue_read_ptr / Queue_write_ptr` point
into it (`libhsakmt/src/queues.c:693-696`). A `StoreRelaxed` on another thread after `Q:1387` reads and writes
freed memory (`Q:724-725`, `Q:747-750`) and rings a doorbell that may belong to a new queue. Stock code has a
milder form of the same misuse (a stray doorbell write only).
Fix: take `soft_translate_mutex_` in `Inactivate` around the drain and destroy, and set a flag (reuse
`soft_failed_` or test `active_`) that `StoreRelaxed` checks under the same mutex (`Q:993`).

**B11. Long CPU waits while holding `soft_translate_mutex_`. `Q:992` over `Q:704-716`, `Q:718-733`, `Q:764-792`.**
Lock order is `pm4_ib_mutex_` -> `soft_translate_mutex_` -> `SoftInflightMutex()` and nothing takes them the
other way, so I see no lock-order deadlock. `SoftQueueError` (`Q:698-700`) only stores to a signal; the handlers
run on the async thread and take none of these locks. The remaining problem is duration: a barrier-AND with 5
dependencies can hold the mutex for 5 x timeout (the deadline restarts for each dependency, `Q:707`), and every
other producer on the queue blocks in its doorbell call meanwhile. A dependency that is meant to be completed by
a thread now stuck in that doorbell call can only end by timeout.
Fix: one deadline per packet (compute it in `SoftTranslatePacket` and pass it down). Document the rest in
STAGE2-NOTES; it is inherent in decision 19.

**B15. Silent failure returns. `Q:859`, `Q:866`, `Q:869`, `Q:872`, `Q:873`.**
These `return false` without `SoftQueueError`, so `soft_failed_` stays clear and the same packet would be retried
on every doorbell with no message. Today they cannot trigger (the most the five fields can use is 12 of 16
SGPRs), so this is dead code that will bite when bits 5/6 are added for B9.
Fix: route them through `SoftQueueError(22, 128, ...)`.

### Group C: wrong results or wrong refusals

**B9. Kernels with Flat Scratch Init (bit 5) are refused. `Q:827-834`.**
Notes §5.2 say not to refuse on bit 5: on gfx7 clang sets it for any kernel with calls or stack objects, and
decision 24 does not list it. HIP kernels in stage 2 will hit this. Bit 6 (Private Segment Size) is refused too
and has no SGPR code either.
Fix: accept bit 5 and append 2 SGPRs (lo = `(uint32_t)amd_queue_.scratch_backing_memory_location`,
hi = `amd_queue_.scratch_wave64_lane_byte_size`); accept bit 6 and append 1 SGPR (0 in stage 2). Keep refusing
`private_segment_size > 0`, RSRC2 bit 0, wave32, dynamic stack. The error text at `Q:832` should then name only
what is refused.

**B10. Private Segment Buffer SGPRs are not zero. `Q:858-862`.**
pm4bridge sends zeros (`P:880-886`). softaql copies `amd_queue_.scratch_resource_descriptor`, which is not zero
on a queue without scratch: `FillBufRsrcWord1` sets `SWIZZLE_ENABLE` (`Q:2283`), word 3 carries format bits, and
the unions are not zero-initialised (`Q:2264`, `Q:2272`). Notes §5.2 assumed "zeros when the queue has no
scratch"; that assumption was wrong. A kernel that does not use scratch ignores these, so I expect no visible
effect, but it is a difference from the proven stream.
Fix: stage 2 sends four zeros (scratch is refused anyway). Use the SRD only when scratch support is added.

**B12. Blit paths still reachable in soft mode. `A:1152` (`DmaCopyOnEngine`), `A:1279` (`DmaCopyRect`).**
`DmaCopy` (both forms) and `DmaFill` are covered. `hsa_amd_memory_async_copy_on_engine` and
`hsa_amd_memory_async_copy_rect` are not, and can reach `BlitKernel` (FLAT) or SDMA (untested on this console).
Fix: in soft mode make `DmaCopyOnEngine` call the soft `DmaCopy` body and `DmaCopyRect` either do a CPU rect copy
or return `HSA_STATUS_ERROR_INVALID_ARGUMENT`. Also in the async soft path (`A:1045-1058`): a dependency that is
negative (error) just runs to the timeout; and on timeout `out_signal` is left untouched, which is right, but say
so in the notes.

**B16. A refused packet never signals its waiter. `Q:692-702`.**
After a queue error the completion signal of the failing packet and of everything behind it is never written.
Whoever waits with an infinite timeout hangs unless the error callback aborts the process (ROCr's default for a
queue error is to report and abort; CLR installs its own callback). Acceptable for stage 2 if STAGE2-NOTES says
so and the tests always wait with a finite timeout.

### Group D: leaks, crashes, small things

**B13. In-flight table entry is left behind when the translate fails after `Q:783`.** If `SoftPlaceRing` times
out (`Q:978`), the entry `{this, index}` never retires, and another queue using the same signal waits a full
timeout and then fails too. Entries are otherwise only removed when the same handle is reused or the queue is
destroyed, so the table grows with the number of distinct signal addresses (bounded, small).
Fix: erase the entry on the failure path; optionally sweep retired entries when the table passes a size.

**B17. `soft_ib_pool_bytes_` can overflow. `Q:465`.** `queue_size_pkts * 512` in 32 bits wraps at 8M packets;
`ComputeRingBufferMaxPkts` allows 2^25 (`Q:1119-1131`). Fix: refuse soft queues above, say, 65536 packets.

**B18. Soft mode is not tied to gfx7. `Q:280-285`.** With the env var set, every GPU agent's queues become soft
and `DmaCopy` becomes `memcpy` for all agents. Fix: require `isa->GetMajorVersion() == 7` at `Q:280`; make the
agent-side checks per agent (a small `GpuAgent::soft_mode()` accessor) rather than the static.

**B19. `signal_.legacy_hardware_doorbell_ptr` is set to the PM4 doorbell. `Q:498-500`.** Notes §6.2 said leave it
null in soft mode. Nothing in ROCr writes through it for type 3, so this is only a trap for later code.
Fix: null in soft mode; `SoftSubmitRing` already uses `soft_pm4_rsrc_.Queue_DoorBell`.

**B20. Banner printed per queue. `Q:284`.** The brief asks for one line. Fix: `static std::once_flag`.

**B21. `SoftWaitSignal` reads a dependency through its raw handle without `Retain`. `Q:706-708`.** A signal
destroyed while the barrier waits is read after free. Firmware AQL has the same contract, so low priority.

**B22. Ring and IB pool are not uncached. `Q:463-467`.** pm4bridge allocates both as uncached + executable
(`P:509-510`); softaql uses `AllocateExecutable` only. ROCr's own `pm4_ib_buf_` is allocated the same way and the
firmware ran it (FINDINGS §2c), so I expect this to be fine. Put it in the "assumptions not verified" list.

---

## 3. What remains, in order

Do the code fixes first; they are small and the tests depend on them.

1. **B1**: move the INVALID store to right after the copy (`Q:1001`).
2. **B3, B4**: completion value as two 32-bit `RELEASE_MEM`; read index as a one-dword `WRITE_DATA`; 64-bit forms
   behind env vars, default off.
3. **B2**: bound both `ExecutePM4` waits in soft mode with `SoftTimeoutMs()`, with a diagnostic line.
4. **B7**: lock `Inactivate` against the translator; `StoreRelaxed` returns when the queue is inactive.
5. **B8**: clamp `S:324`; change `S:429` to `std::min`.
6. **B6, B5**: refuse multi-dim by default (env to allow); validate the vendor IB jump.
7. **B10, B9, B15**: zero SGPR 0-3; accept bits 5 and 6 with their SGPRs; every `return false` goes through
   `SoftQueueError`.
8. **B12, B13, B14, B17-B20**: remaining blit entry points, in-flight cleanup, suspend handling, pool size cap,
   gfx7 check, null legacy doorbell pointer, one banner.
9. **B11**: one deadline per packet.
10. Re-run the `-fsyntax-only` check on all five files (command at `codex-stage2.log:28841`); try a real build in
    `build-victus-gcc` and record what is missing (the log shows `amd_trap_handler_v2.h`, a generated header, had
    to be stubbed from `/tmp/softaql-syntax`).
11. **Tests (scope 4)**, new files only in `hsa-test/`:
    - `hsastress.c`: 2 x 1000 dispatches of `k.co`, a queue small enough to wrap and fill (this is what exercises
      B1), every wait with a finite timeout, verify every result, count losses, exit non-zero on any loss.
    - `hsabarrier.c`: dispatch -> barrier-AND on its signal -> dispatch, verify order.
    - `build.sh`: add both, keep `-mcpu=hawaii`, `-flat-for-global`, the FLAT audit.
12. **STAGE2-NOTES.md (scope 5)**: what was implemented with a file:line map; assumptions not verified (at least:
    `RELEASE_MEM` selectors used, `WRITE_DATA` form, event delivery and the 5 ms clamp, multi-dim dispatch,
    cached ring/IB memory, host-readable kernel descriptor, host-visible memory for the CPU copy path, 2 soft
    queues at once = utility + user, behaviour after a queue error); and the test order, shortest and safest first:
    1. `HSA_SOFTAQL` unset: `hsafill` behaves as before (no regression check, expected to hang at freeze as today,
       so run it with `PS4_PM4_TIMEOUT_MS`).
    2. `HSA_SOFTAQL=1 HSA_SOFTAQL_TRACE=1`, `hsa_init` + queue create + destroy only.
    3. `hsa_executable_freeze` (one vendor-IB packet, the §2c gate).
    4. `hsafill` once (one dispatch, one completion signal, one event).
    5. `hsabarrier`.
    6. `hsastress` with a small count, then 2 x 1000.
    7. Only then the env-gated experiments (64-bit signal write, multi-dim), one at a time, with the hang counter.
13. Commit as the brief says (small commits, Scottcjn author, the Co-Authored-By trailer from the brief).

Optional, not needed for the stage gate: profiling timestamps (notes §3.6), the `WAIT_REG_MEM` barrier variant
(decision 19), partial-group experiments (decision 20).
