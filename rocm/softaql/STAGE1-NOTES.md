# softaql stage 1 research notes (read-only pass, 2026-11-30)

Nothing here was run on a GPU. "Proven on thebe" means FINDINGS/pm4bridge logs say so; "unverified" means I am
inferring from source. Kernel references are upstream **v6.12**, not the Strawberry 7.3.4 tree on thebe.

Path shorthands:
- `R/` = `~/elya-work/softaql/ROCR-Runtime/runtime/hsa-runtime/`
- `K/` = `~/elya-work/softaql/ROCR-Runtime/libhsakmt/`
- `P/` = `~/elya-work/softaql/pm4bridge-ref/`
- `F` = `~/elya-work/ps4-ai-cluster/docs/FINDINGS.md`
- `CLR:` = https://github.com/ROCm/clr/blob/rocm-6.4.4/ (commit 123eb51)
- `LNX:` = https://github.com/torvalds/linux/blob/v6.12/drivers/gpu/drm/amd/
- `MESA:` = https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-24.2.0/
- `LLVM:` = https://github.com/llvm/llvm-project/blob/llvmorg-19.1.0/

---

## 0. Decisions for Codex

Items marked **(deviates from SPEC)** change something SPEC.md says; the caller should confirm them.

**Queue**
1. Soft mode = `doorbell_type_ == 3`. Create the KFD queue with
   `hsaKmtCreateQueueExt(node, HSA_QUEUE_COMPUTE, 100, priority_, 0, pm4_ring, pm4_ring_bytes, event_or_NULL, &pm4_rsrc)`
   using a **separate** `HsaQueueResource` (libhsakmt overwrites the rptr/wptr pointers for non-AQL queues, §6).
   `pm4_ring_bytes` must be a power of two. Ring and IB pool: `agent_->system_allocator()(.., 0x1000, AllocateExecutable)`.
2. Keep the AQL ring, `amd_queue_`, and `signal_.kind = AMD_SIGNAL_KIND_LEGACY_DOORBELL` as they are.
3. Every `hsaKmtUpdateQueue` call (`Suspend`, `Resume`, `SetPriority`) must pass the **PM4** ring pointer and size
   in soft mode, not `ring_buf_` / `ring_buf_alloc_bytes_`.
4. `Inactivate()`: wait a bounded time for PM4 `rptr == wptr` before `hsaKmtDestroyQueue` (pm4bridge does this).
5. Replace the CAS spinlock in `StoreRelaxed` with a real mutex for type 3: translation can wait.

**Translation loop** (in `StoreRelaxed`, type 3)
6. Translate strictly in index order from `translated_id` up to `amd_queue_.write_dispatch_id`. Stop at the first
   slot whose header type is `INVALID` (a producer that reserved the slot but has not written it; its own doorbell
   call resumes the loop). Ignore the doorbell value itself.
7. After copying a slot, **store `HSA_PACKET_TYPE_INVALID` into its 16-bit header**. Without this a wrapped
   producer's reserved-but-unwritten slot still shows last lap's valid header and gets re-executed.
   Exception: leave the header valid until any scratch handshake is done (§5.4).
8. One IB slot per AQL slot index (`index & mask`), 128 dwords each. The IB slot is free exactly when the AQL slot
   is (read index passed it), so no extra tracking is needed.

**PM4 to emit (all proven on thebe unless marked)**
9. Per dispatch, IB = pm4bridge's sequence unchanged (§3.2), initiator `0x1`.
   Ring = `INDIRECT_BUFFER` (cache policy BYPASS) + completion packets (§3.3).
10. Emit pm4bridge's `ACQUIRE_MEM 0x28C00000` before and `0x08400000` after **every** dispatch regardless of the
    AQL fence bits. The PS4 L1/L2 are not coherent with CPU writes (F:41-42).
11. The barrier bit needs no packet: each IB already drains (`RELEASE_MEM` + `WAIT_REG_MEM`), so the stream is serial.
12. Never emit: `RELEASE_MEM` event index 7, `EVENT_WRITE CS_PARTIAL_FLUSH` (untried here), `ATOMIC_MEM`,
    `MEM_SEMAPHORE`, `DISPATCH_DIRECT` with `0x21` (unless item 20's experiment is on).

**Completion signals**
13. Write an **absolute** value with `RELEASE_MEM` (EOP, 64-bit data, no interrupt) to `signal.handle + 8`.
    No GPU atomic is available that I can vouch for (§2.3).
14. Guard the absolute write with a process-global table of in-flight completion signals:
    same queue already in flight -> `new = previous_written - 1`; another queue in flight -> wait (bounded) for that
    packet to retire, then `new = load - 1`; otherwise `new = load - 1`. On timeout raise a queue error.
15. Order per packet: signal value, then event, then `read_dispatch_id` **last** (the table uses the read index as
    "retired", so the value must already be written).
16. If `amd_signal_t.event_mailbox_ptr != 0`: add kfdtest's packet, `RELEASE_MEM` writing `event_id` (32-bit) to
    `event_mailbox_ptr` with `INT_SEL = 2`.
17. In soft mode clamp the event wait slice to a few ms at the three `hsaKmtWaitOn*Event*` sites (§2.4). KFD drops
    interrupts that arrive with PASID 0, and thebe logs that warning on every boot (F:187, F:494).
18. Refuse a completion signal whose `kind` is not `AMD_SIGNAL_KIND_USER` (doorbell-kind signals from InterceptQueue).

**Barrier-AND (deviates from SPEC)**
19. Stage 1: resolve dep signals on the **CPU**, in the translator, with a bounded wait and a queue error on timeout.
    Keep `WAIT_REG_MEM` on dep signals behind an env var for a later test. Reason: a long or never-satisfied
    `WAIT_REG_MEM` wedges the HQD, and a wedged queue is the reboot-after-3 failure in F:178-179. Whether the MEC
    services other HQDs or can be preempted while one sits in `WAIT_REG_MEM` is unverified.

**Grids**
20. If any `grid_size % workgroup_size != 0`: refuse (`HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS`) by default. Do not
    round up silently: AQL kernels do not bounds-check. Two experiments behind env vars, both unverified on this
    firmware (§4): `PARTIAL_TG_EN` + `NUM_THREAD_PARTIAL`, and initiator `0x21` with thread counts.

**ExecutePM4 / InvalidateCodeCaches (the §2c blocker)**
21. In soft mode make `ExecutePM4` take the existing gfx>=9 branch (write a `VENDOR_SPECIFIC` `amd_aql_pm4_ib`
    packet, wait on a signal) instead of the gfx<=8 raw-PM4 slot. The translator then needs one vendor case:
    copy `ib_jump_cmd[0..3]`, OR in cache policy BYPASS, complete the signal.
22. In soft mode make `InvalidateCodeCaches` on gfx7 send pm4bridge's proven `ACQUIRE_MEM` (the existing
    `PS4_ICACHE_MODE=kfdtest` body, `R/core/runtime/amd_gpu_agent.cpp:2323-2331`) rather than ROCr's ranged,
    poll-interval-0 packet.

**Refuse in stage 1 (queue error, never a silent skip)**
23. `BARRIER_OR`, `AGENT_DISPATCH`, vendor `BARRIER_VALUE` (format 2), vendor intercept marker (0xFE), any other
    vendor format.
24. Dispatch with `private_segment_size > 0`, or KD `RSRC2` bit 0 (scratch enable), wave32 bit, non-zero kernarg
    preload, entry not 256-byte aligned, user SGPR count mismatch or > 16.
25. `HSA_QUEUE_TYPE_COOPERATIVE` / `EnableGWS`.
26. Error reporting: use the existing handlers. If `KfdVersion().supports_exception_debugging`:
    `exception_signal_->StoreRelease(1ull << (code - 1))` with the `EC_*` codes in
    `R/core/runtime/amd_aql_queue.cpp:1362-1400`; else store the legacy bit into `queue_inactive_signal`
    (codes at `:1289-1322`).

**Blits**
27. In soft mode `DmaCopy` / `DmaFill` must not use `BlitKernel`: the gfx7 blit shaders are FLAT (§1.1). Stage 1:
    do them on the CPU (memcpy/fill, wait deps, decrement the out signal) since all KFD memory here is
    host-accessible GTT. Keep `HSA_ENABLE_SDMA=0` (SDMA on this console is untested).

**Known stage 2 blocker, found on the way**
28. CLR 6.4.4 has **no gfx7 entry** in its device table (first row is `gfx801`,
    `CLR:rocclr/device/device.cpp#L125`). HIP will not accept the agent without a CLR patch.

---

## 1. AQL packet types actually submitted

### 1.1 ROCr itself

| Producer | Packet | Evidence |
|---|---|---|
| `AqlQueue::ExecutePM4`, gfx <= 8 | **Raw PM4 written into the 64-byte AQL slot**, not an AQL packet: `NOP` (5 dw) + `INDIRECT_BUFFER` (4 dw) + `RELEASE_MEM` (7 dw, `event_index = 7`, all other fields 0). Then spins on `LoadReadIndexRelaxed() <= write_idx`. | `R/core/runtime/amd_aql_queue.cpp:1587-1625`, wait at `:1677-1703` |
| `AqlQueue::ExecutePM4`, gfx >= 9 | `VENDOR_SPECIFIC`, `amd_aql_pm4_ib` (layout in §1.3), fences from the caller, completion signal. | `:1626-1657`, wait at `:1704-1711` |
| `GpuAgent::InvalidateCodeCaches` | One `ExecutePM4` call carrying a 7-dword `ACQUIRE_MEM`. Only caller on the normal path. | `R/core/runtime/amd_gpu_agent.cpp:2284-2373` |
| PC sampling | `ExecutePM4` (CP DMA). gfx9+ only. | `amd_gpu_agent.cpp:3075`, `:3175` |
| `BlitKernel` copy/fill | `KERNEL_DISPATCH`, acquire = release = SYSTEM, **no barrier bit**, 1-D, workgroup 64, grid rounded up to 64. `kernel_object` points at an `amd_kernel_code_t` (256-byte v2 header), not an LLVM KD. | `R/core/runtime/amd_blit_kernel.cpp:1242-1279`; header built at `amd_gpu_agent.cpp:419-468` |
| `BlitKernel` async copy with deps | `BARRIER_AND`, up to 5 `dep_signal`, fences NONE, no barrier bit, no completion signal; one packet per 5 deps. | `amd_blit_kernel.cpp:1041-1088` |
| `InterceptQueue` (only when a tool wraps a queue) | `BARRIER_AND` whose completion signal is a doorbell-kind signal; vendor marker format `0xFE`. | `R/core/runtime/intercept_queue.cpp:53-78, 258-263`; `R/inc/hsa_api_trace.h:81` |
| `hsa_executable_freeze` | No packet of its own. `RegionMemory::Freeze` does `memcpy` (or `DmaCopy` if the object is > `HSA_CO_DMACOPY_SIZE`, default 1 MiB, or large BAR is off), then `InvalidateCodeCaches`. | `R/core/runtime/amd_loader_context.cpp:349-373`; `R/core/util/flag.h:288-289` |
| `hsa_memory_copy` | `Runtime::CopyMemory` -> `agent->DmaCopy` -> blit object (SDMA or `BlitKernel`). | `R/core/runtime/runtime.cpp:471-539`; `amd_gpu_agent.cpp:813-930` |

No ROCr producer emits `BARRIER_OR` or `AGENT_DISPATCH` (grep over `R/core`, `R/loader`: only type definitions
and string tables).

The gfx7 blit kernels are FLAT: the shader source uses `flat_load_*`/`flat_store_*` throughout
(`amd_blit_kernel.cpp:128-485`), and the precompiled `kCodeCopyAligned7` contains FLAT opcode words
(`0xDC200000`, `0xDC600000`, 18 words with the `0xDC..0xDF` prefix, `R/core/inc/amd_blit_shaders.h:49-91`).

The hsafill test sends `KERNEL_DISPATCH | barrier`, fences NONE, with an `hsa_signal_create` signal
(`hsa-test/hsafill.c:66-89`).

### 1.2 CLR / HIP (rocclr + hipamd/src at rocm-6.4.4)

| Packet | Where | Notes |
|---|---|---|
| `KERNEL_DISPATCH` | `CLR:rocclr/device/rocm/rocvirtual.cpp#L1309-L1330`, filled at `#L3484-L3503`, submitted by `dispatchGenericAqlPacket` `#L897-L1006` | Fences AGENT or SYSTEM; barrier bit set by default, cleared for "any order launch" (`#L3521-L3525`). `completion_signal` is **0** unless profiling/attach is on (`#L927-L929`). `private_segment_size` can be forced to the device stack size (`#L3505-L3518`). |
| `BARRIER_AND` | headers `#L84-L102`, `dispatchBarrierPacket` `#L1101-L1170`, dep waits `#L1012-L1023` | Always has the barrier bit. Up to 5 deps per packet; extra deps go in preceding "NOP" barriers (fences NONE). |
| `VENDOR_SPECIFIC` barrier-value (`HSA_AMD_PACKET_TYPE_BARRIER_VALUE` = 2) | `#L104-L114`, `dispatchBarrierValuePacket` `#L1173-L1244` | Used when `settings.barrier_value_packet_` (only gfx90a / gfx94x, `CLR:rocclr/device/rocm/rocsettings.cpp#L166-L172`) or for stream-wait ops when `GPU_STREAMOPS_CP_WAIT` (default false, `CLR:rocclr/utils/flags.hpp#L232`). Not reached on gfx7 by default. |
| `VENDOR_SPECIFIC` PM4 IB for perf counters | `dispatchCounterAqlPacket` `#L1079-L1095` | gfx9/gfx10 only. |

- **Barrier-OR is not used anywhere** in rocclr or hipamd/src (grep for `BARRIER_OR`, `barrier_or`,
  `AGENT_DISPATCH`: no hits). `samples/common/hsa_test.cpp:348` in the ROCr tree only prints the type.
- CLR turns profiling on for every queue (`hsa_amd_profiling_set_profiler_enabled(queue, 1)`,
  `CLR:rocclr/device/rocm/rocdevice.cpp#L3133`) and later reads `start_ts`/`end_ts` through
  `hsa_amd_profiling_get_dispatch_time` (`rocvirtual.cpp#L146-L150`). softaql does not have to fill them for
  correctness, but the times will be zero until it does (§3.6).
- CLR also calls `hsa_amd_queue_set_priority` and `hsa_amd_queue_cu_set_mask` (`rocdevice.cpp#L3121`, `#L3194`).
  Both map to KFD calls that work on a PM4 queue.

### 1.3 Vendor PM4-IB packet layout

Defined inline, `R/core/runtime/amd_aql_queue.cpp:1628-1635`:

```c
struct amd_aql_pm4_ib {          // 64 bytes
  uint16_t header;               // VENDOR_SPECIFIC | acquire fence << 9 | release fence << 11
  uint16_t ven_hdr;              // AMD_AQL_FORMAT_PM4_IB = 0x1
  uint32_t ib_jump_cmd[4];       // a complete INDIRECT_BUFFER packet (below)
  uint32_t dw_cnt_remain;        // 0xA
  uint32_t reserved[8];
  hsa_signal_t completion_signal;
};
// ib_jump_cmd (amd_aql_queue.cpp:1573-1579, macros R/core/inc/amd_gpu_pm4.h:65-75):
//   [0] PM4_HDR(INDIRECT_BUFFER 0x3F, 4 dw, gfxip)   [1] ib_addr & ~3
//   [2] (ib_addr >> 32) & 0xFFFF                     [3] ib_dwords | (1 << 23)   (no cache policy bits)
```

The generic vendor header is `{uint16 header; uint8 AmdFormat; uint8 reserved}` (`R/inc/hsa_ext_amd.h:122-138`),
so byte 2 of the slot is the format: 1 = PM4 IB, 2 = barrier value, 0xFE = intercept marker.

Trap for any translator that still sees the gfx<=8 form: dword 0 of that slot is the PM4 NOP header
`0xC0031002`, whose low 16 bits decode as an AQL header of type 2 (`KERNEL_DISPATCH`) with release fence 2.
Test the whole dword `== 0xC0031002` before decoding as AQL. Decision 21 avoids the form entirely.

---

## 2. Completion signals

### 2.1 Layout and who needs an event

`amd_signal_t` (`R/inc/amd_hsa_signal.h:61-78`), 64-byte aligned:

| Offset | Field | Use |
|---|---|---|
| 0 | `kind` (int64) | 1 = USER, -1 = DOORBELL, -2 = LEGACY_DOORBELL |
| 8 | `value` (int64) | what AQL decrements |
| 16 | `event_mailbox_ptr` (u64) | address of this event's slot in the KFD signal page, or 0 |
| 24 | `event_id` (u32) | KFD event id, or 0 |
| 32 / 40 | `start_ts` / `end_ts` | GPU clock, when queue profiling is on |
| 48 | `queue_ptr` | doorbell signals only |

`hsa_signal_t.handle` is the address of the `amd_signal_t` (`R/core/inc/signal.h:192-203`, `:285-290`).
Signal memory comes from the system allocator (`R/core/runtime/signal.cpp:75-103`, `runtime.cpp:197-212`), the
same GPU-mapped pool the firmware would write to.

- `InterruptSignal` fills `event_id` and `event_mailbox_ptr = event_->EventData.HWData2`
  (`R/core/runtime/interrupt_signal.cpp:94-112`); libhsakmt sets `HWData2 = &events_page[slot]`
  (`K/src/events.c:114-115`).
- `DefaultSignal` (busy wait) has both zero.
- `hsa_signal_create` gives an `InterruptSignal` unless interrupts are off (`HSA_ENABLE_INTERRUPT=0`), the signal
  is IPC, or `HSA_AMD_SIGNAL_AMD_GPU_ONLY` is passed (`R/core/runtime/hsa_ext_amd.cpp:527-550`).
- `hsa_amd_signal_async_handler` **rejects** non-interrupt signals when interrupts are on (`hsa_ext_amd.cpp:639-641`).

So an event is needed exactly when `event_mailbox_ptr != 0`. In practice: ROCr's blit completion signal
(`amd_blit_kernel.cpp:942`), hsafill's signal, and CLR's interrupt signals (`rocvirtual.cpp#L378-L396`: created
with `hsa_signal_create` when a callback/async handler is needed or active wait is off; otherwise GPU-only).

### 2.2 How the event must be fired

- `InterruptSignal::WaitRelaxed` spins 200 us, then blocks in `hsaKmtWaitOnEvent_Ext` for up to the caller's
  whole timeout (`interrupt_signal.cpp:153, 181-197`). A lost event means a wait as long as the timeout.
- Upstream KFD, CIK path: an end-of-pipe interrupt (`CIK_INTSRC_CP_END_OF_PIPE` 0xB5,
  `LNX:amdkfd/cik_int.h#L35`) calls `kfd_signal_event_interrupt(pasid, ihre->data & 0xfffffff, 28)`
  (`LNX:amdkfd/cik_event_interrupt.c#L93-L101`). That looks the id up **and requires the event's slot in the
  signal page to be != UNSIGNALED**; if the id is wrong it scans all slots for signalled ones
  (`LNX:amdkfd/kfd_events.c#L720-L781`). The kernel resets the slot itself (`kfd_events.c#L706`).
- So the stream must (a) write something other than all-ones to the mailbox slot, and (b) raise an EOP interrupt.
  kfdtest does both with one packet: `RELEASE_MEM(address = HWData2, data = EventId)`, `int_sel = 2`,
  `data_sel = 1` (`K/tests/kfdtest/src/Dispatch.cpp:95`, `PM4Packet.cpp:83-146`). That packet delivered an event on
  thebe (`KFDQMTest.EmptyDispatch` PASS, F:169, F:190).
- Whether the IH payload equals `data_lo` on CIK is unverified; the fallback scan makes it not matter.
- Risk: `cik_event_interrupt_isr` drops any interrupt whose PASID field is 0 with
  `WARN_ONCE("FW bug: No PASID in KFD interrupt")` (`cik_event_interrupt.c#L71-L74`). thebe logged it on the first
  queue run (F:187) and "on every boot" (F:494). It is a WARN_ONCE, so how often events are lost is unknown.
  Hence decision 17.

### 2.3 Absolute write or atomic decrement?

What the producers do:

- **CLR**: one signal per packet. `ActiveSignal` resets the pool signal to its init value with a silent store
  and waits on the CPU for its previous use first (`rocvirtual.cpp#L424-L453`, `#L500-L502`). Init value is 1.
  One exception: a blocking callback adds 1 on the CPU **before** dispatch (`#L519-L525`) and subtracts 1 on the CPU
  **after** the GPU's decrement fires the handler (`#L245`). Ordered, so an absolute GPU write of `2 - 1` is correct.
- **ROCr blit**: stores 1, sends one packet, waits (`amd_blit_kernel.cpp:1002-1021`, `:1194-1213`).
- **ROCr SDMA**: genuinely uses atomic decrements from several engines on one signal for ganged copies
  (`R/core/runtime/amd_blit_sdma.cpp:479-496`, `amd_gpu_agent.cpp:1052-1118`). Only with gang factor > 1 (xGMI);
  not reachable on the PS4 and not through an AQL queue.
- **HSA API contract / tests**: a signal set to N with N dispatches (possibly on several queues) is legal and
  common in HSA samples and rocrtst. Unverified which rocrtst cases do it.

Conclusion: an absolute write is safe for CLR and ROCr-internal use, and unsafe for a signal shared by packets
that are in flight together. Decision 14's table closes that hole without GPU atomics.

GPU-side atomic: `PACKET3_ATOMIC_MEM` (0x1E) and `PACKET3_MEM_SEMAPHORE` (0x39, "increment or write 1") exist in
the CIK opcode list (`LNX:amdgpu/cikd.h#L239`, `#L280-L285`). The KFD MEC opcode list has `IT_MEM_SEMAPHORE` but
**no** `ATOMIC_MEM` entry (`LNX:amdkfd/kfd_pm4_opcodes.h#L36-L58`). ROCr only uses `ATOMIC_MEM` in gfx9+ PC
sampling. Nothing shows the Gladius MEC implements either, and neither is a decrement. Treat as unavailable.

Things the absolute write depends on:
- The CPU must not change the value between translate time and the GPU write. True for the producers above.
- 64-bit `RELEASE_MEM` data needs a qword-aligned address (`address_lo_qword_aligned`,
  `K/tests/kfdtest/include/pm4_pkt_struct_ci.h:104-112`). `value` at +8 qualifies. `data_sel = 2` itself is
  **unverified on this firmware** (pm4bridge proved `data_sel = 1` and `3`). Fallback: two 32-bit writes, or
  `WRITE_DATA` with 2 dwords after the EOP flush.

### 2.4 Event wait sites to clamp

`R/core/runtime/interrupt_signal.cpp:197`, `R/core/runtime/signal.cpp:428` (`Signal::WaitAny`),
`R/core/runtime/runtime.cpp:1601` (`AsyncEventsLoop`).

---

## 3. CIK PM4 encodings

Header (`P/pm4bridge.c:65-66`, same as `PACKET3_COMPUTE`, `LNX:amdgpu/cikd.h#L223-L227`, and ROCr's
`PM4_HDR(.., gfxip 7)`, `R/core/inc/amd_gpu_pm4.h:60-70`):

```
hdr(op, ndw) = 0xC0000000 | ((ndw - 2) & 0x3FFF) << 16 | op << 8 | 0x2      // 0x2 = compute shader type
one-dword pad NOP = 0xFFFF1002
```

### 3.1 Registers (SET_SH_REG 0x76, operand = reg - 0x2C00)

From `LNX:include/asic_reg/gca/gfx_7_2_d.h#L1199-L1246`; pm4bridge uses the same numbers (`P/pm4bridge.c:68-76`).

| Register | mm | Notes |
|---|---|---|
| COMPUTE_DISPATCH_INITIATOR | 0x2E00 | set by DISPATCH_DIRECT's last dword |
| COMPUTE_START_X/Y/Z | 0x2E04-06 | 0 |
| COMPUTE_NUM_THREAD_X/Y/Z | 0x2E07-09 | bits 0-15 FULL, bits 16-31 PARTIAL (`gfx_7_2_sh_mask.h#L7483-L7485`) |
| COMPUTE_PIPELINESTAT_ENABLE, PERFCOUNT_ENABLE | 0x2E0A-0B | 0 |
| COMPUTE_PGM_LO / HI | 0x2E0C-0D | `entry >> 8`, `(entry >> 40) & 0xFF`; bit 8 of HI = INST_ATC, leave 0 |
| COMPUTE_PGM_RSRC1 / RSRC2 | 0x2E12-13 | from the kernel descriptor (§5) |
| COMPUTE_RESOURCE_LIMITS | 0x2E15 | 0 |
| COMPUTE_STATIC_THREAD_MGMT_SE0/1 | 0x2E16-17 | do not write; KFD programs them from the MQD |
| COMPUTE_TMPRING_SIZE | 0x2E18 | WAVES bits 0-11, WAVESIZE bits 12-24, unit 1 KiB (`gfx_7_2_sh_mask.h#L7577-L7579`) |
| COMPUTE_STATIC_THREAD_MGMT_SE2/3 | 0x2E19-1A | do not write |
| COMPUTE_RESTART_X/Y/Z, THREAD_TRACE_ENABLE | 0x2E1B-1E | 0 |
| COMPUTE_USER_DATA_0..15 | 0x2E40-4F | user SGPRs (§5) |

DISPATCH_INITIATOR bits (`gfx_7_2_sh_mask.h#L7447-L7469`): 0 COMPUTE_SHADER_EN, 1 PARTIAL_TG_EN,
2 FORCE_START_AT_000, 3 ORDERED_APPEND_ENBL, 5 USE_THREAD_DIMENSIONS, 6 ORDER_MODE, 12 DATA_ATC.

### 3.2 Indirect buffer per dispatch (pm4bridge, proven; `P/pm4bridge.c:838-898`)

```
C0055802  ACQUIRE_MEM (7 dw): 28C00000, FFFFFFFF, 0, 0, 0, 4
C0087602  SET_SH_REG 0x204: 0,0,0, wg_x, wg_y, wg_z, 0, 0        (START_X.. PERFCOUNT)
C0027602  SET_SH_REG 0x20C: entry>>8, (entry>>40)&0xFF
C0027602  SET_SH_REG 0x212: rsrc1, rsrc2
C0017602  SET_SH_REG 0x215: 0                                     (RESOURCE_LIMITS)
C0017602  SET_SH_REG 0x218: tmpring                               (0 without scratch)
C0047602  SET_SH_REG 0x21B: 0,0,0,0                               (RESTART_X.., THREAD_TRACE)
C0107602  SET_SH_REG 0x240: 16 user-data dwords
C0031502  DISPATCH_DIRECT: groups_x, groups_y, groups_z, 0x00000001
C0001002  NOP + 1 fence dword (written as 0)
C0054902  RELEASE_MEM -> that fence dword, data 0xdeadbeef, int_sel 3, data_sel 1
C0053C02  WAIT_REG_MEM: 0x13, addr_lo, addr_hi, 0xdeadbeef, 0xFFFFFFFF, 0x80000004
C0055802  ACQUIRE_MEM: 08400000, FFFFFFFF, 0, 0, 0, 4
```

83 dwords. pm4bridge only ever sent `wg_y = wg_z = 1` and `groups_y = groups_z = 1`; 2-D and 3-D dispatch through
this path is **unverified on thebe**.

`ACQUIRE_MEM` (0x58) is the compute-ring cache sync on CIK: the kernel's own compute rings emit the same 7-dword
form with the same mask `TCL1 | TC | SH_KCACHE | SH_ICACHE` = bits 22, 23, 27, 29 = `0x28C00000`
(`LNX:amdgpu/gfx_v7_0.c#L4913-L4922`, bits at `cikd.h#L331-L342`). `SURFACE_SYNC` (0x43) is the gfx-ring form
(`gfx_v7_0.c#L4901-L4910`); do not use it on a compute queue.

### 3.3 Ring packets per AQL packet

```
C0023F02  INDIRECT_BUFFER: ib & ~3, (ib >> 32) & 0xFFFF, ndw | 1<<23 | 2<<28     (valid, cache policy BYPASS)
[ C0054902  RELEASE_MEM: 04028514, 43000000, &sig.value & ~7, hi, new_lo, new_hi ]   64-bit, no interrupt
[ C0054902  RELEASE_MEM: 04028514, 22000000, mailbox & ~3, hi, event_id, 0 ]         32-bit, interrupt
  C0043702  WRITE_DATA (6 dw): 04100500, &read_dispatch_id & ~3, hi, (idx+1) lo, (idx+1) hi
```

`RELEASE_MEM` (0x49) dword 1 = `0x04028514` (`P/pm4bridge.c:250-268`, struct at
`K/tests/kfdtest/include/pm4_pkt_struct_ci.h:65-127`):

| Bits | Field | Value |
|---|---|---|
| 0-5 | event_type | 0x14 `CACHE_FLUSH_AND_INV_TS_EVENT` |
| 8-11 | event_index | **5** (`EVENT_WRITE_EOP`) |
| 15 / 17 | l2_wb / l2_inv | 1 / 1 |
| 24 | atc | 0 (KFD reports a dGPU-style node here) |
| 25-26 | cache_policy | 2 (BYPASS) |

Dword 2: bits 16-17 dst_sel (0 = memory controller), bits 24-26 **int_sel**, bits 29-31 **data_sel**.
- int_sel: 0 none, 1 interrupt only, 2 interrupt after write confirm, 3 wait for write confirm without interrupt.
- data_sel: 0 none, 1 low 32 bits, 2 64 bits, 3 GPU clock counter.
- Proven on thebe: `(int 3, data 1)` and `(int 3, data 3)` by pm4bridge; `(int 2, data 1)` and `(int 0, data 0)`
  by kfdtest. `(int 3, data 2)` is not proven.

**Which completion packet is safe.** `RELEASE_MEM` with event index 5 is safe: it is what kfdtest and pm4bridge use
here, and it is what the kernel's own gfx7 compute rings use for every fence, interrupt included
(`LNX:amdgpu/gfx_v7_0.c#L2158-L2175`). Event index **7** is the one to avoid: ROCr labels it
`PM4_RELEASE_MEM_EVENT_INDEX_AQL` (`R/core/inc/amd_gpu_pm4.h:93-94`) and kfdtest's comment calls it "Reserved
(previously) for EVENT_WRITE packet" (`PM4Packet.cpp:95-98`). It only means "advance the AQL read index" to
firmware that implements AQL, and F:175-179 shows this firmware does nothing useful with it.
`PACKET3_EVENT_WRITE_EOP` (0x47) is the gfx-ring packet (`gfx_v7_0.c#L2122-L2143`); not needed and untested on KFD.

`WRITE_DATA` (0x37), dword 1 = `0x04100500`: dst_sel 5 (memory, async) bits 8-11, addr_incr bit 16 = 0,
wr_confirm bit 20, cache_policy BYPASS bits 25-26 (`K/tests/kfdtest/src/PM4Packet.cpp:50-68`, fields at
`LNX:amdgpu/cikd.h#L259-L278`). Proven with one data dword (`KFDQMTest.SubmitPacketCpQueue` PASS, F:171;
test body `K/tests/kfdtest/src/KFDQMTest.cpp:103-125`). Two data dwords is the same packet with a longer count;
unverified but low risk. The two dwords are not written atomically: at a 2^32 wrap a reader can briefly see a read
index 2^32 too small, which only makes producers think the queue is full for an instant.

`WAIT_REG_MEM` (0x3C), 7 dw: dword 1 = `0x13` (function 3 "==", mem_space 1 = memory), addr lo/hi, reference, mask,
dword 6 = poll interval 4 | bit 31 (`P/pm4bridge.c:270-280`; fields `cikd.h#L287-L308`). 32-bit compare only, so a
64-bit signal needs two packets (low dword, then high). Proven only for a value the GPU itself writes a moment
later. Reading a CPU-written value through it is unverified.

`INDIRECT_BUFFER` (0x3F): `cikd.h#L309-L316`. Always set cache policy BYPASS: the IB is rewritten by the CPU for
every dispatch and the GPU L2 does not see CPU writes. ROCr's own `ib_jump_cmd` leaves the policy at 0 (LRU);
OR `2 << 28` into dword 3 when forwarding it. (Inferred from F:42 and from kfdtest/pm4bridge both using BYPASS.)

`EVENT_WRITE` (0x46) `CS_PARTIAL_FLUSH`: 2 dwords, `C0004602`, `0x00000407` (event type 7, index 4;
`K/tests/kfdtest/src/PM4Packet.cpp:350-361`, `gfx_7_2_enum.h:4781`). kfdtest replaced it with the
`RELEASE_MEM` + `WAIT_REG_MEM` pair because it "causes problems with preemptions" (`Dispatch.cpp:261-271`), and
pm4bridge never tried it (`P/README.md`, "Partial flush"). Use the pair.

### 3.4 PM4 ring, pointers, doorbell

Same as pm4bridge (`P/pm4bridge.c:292-335`) and kfdtest (`K/tests/kfdtest/src/PM4Queue.cpp:57-72`,
`BaseQueue.cpp:130-169`):
- `*Queue_read_ptr`: 32-bit, in dwords, wraps at ring size, written by the CP.
- Space check: `avail = (rptr - 1 - wptr + ring_dw) % ring_dw`.
- A packet must not straddle the end: pad with `0xFFFF1002` to the end, then wrap.
- Submit: store `wptr` (dwords) to `*Queue_write_ptr`, then the same value to `*Queue_DoorBell` (32-bit).

### 3.5 Raising an interrupt

Only through `RELEASE_MEM` int_sel 1 or 2 (§2.2). No other packet is needed.

### 3.6 Timestamps (optional, stage 2)

`RELEASE_MEM` with `data_sel = 3` writes the 64-bit GPU clock to an address; pm4bridge does this before and after
each dispatch (`P/pm4bridge.c:840-844`, `:905-906`) and measured about 100 MHz. Targets would be `signal + 32`
(`start_ts`) and `signal + 40` (`end_ts`) when `AMD_QUEUE_PROPERTIES_ENABLE_PROFILING` is set.

---

## 4. Partial workgroups on gfx7

What exists in the register spec:
- `COMPUTE_NUM_THREAD_X/Y/Z` have a `NUM_THREAD_PARTIAL` field in bits 16-31 and `DISPATCH_INITIATOR` has
  `PARTIAL_TG_EN` (bit 1) on gfx7 (`LNX:include/asic_reg/gca/gfx_7_2_sh_mask.h#L7449`, `#L7485`; Mesa
  `MESA:src/amd/registers/gfx6.json#L7822-L7842`).
- radeonsi uses them with no generation check: FULL = block size, PARTIAL = size of the last block (or the full
  block size in dimensions that divide evenly), `PARTIAL_TG_EN = 1`, and the dispatch dims are block counts
  including the partial block (`MESA:src/gallium/drivers/radeonsi/si_compute.c#L961-L987`, `#L1106-L1115`).
- RADV does the same for unaligned dispatches (`MESA:src/amd/vulkan/radv_cmd_buffer.c#L11772-L11805`).

What was measured on thebe:
- With initiator `0x21` (`USE_THREAD_DIMENSIONS`), `dim_x = 3907` and `NUM_THREAD_X = 256` wrote exactly 3907
  elements (`P/pm4bridge.c:87-91`, `P/README.md` "Differences"). So in that mode the dims are thread counts and
  the last group was partial without `PARTIAL_TG_EN`. RADV's comment agrees that the dims are "in thread
  dimensions" in that mode (`radv_cmd_buffer.c#L11842-L11854`). One accidental 1-D data point; group ids and
  local sizes inside the partial group were not checked.

Answer: the hardware very likely can run a partial last group, by either mechanism, but neither has been tested
on purpose on this firmware. pm4bridge rounds up and makes the kernel bounds-check (`P/pm4bridge.h:73-75`), which
softaql cannot assume for AQL kernels. HIP grids are always whole multiples of the block, so stage 1 and 2 do not
need partial groups: refuse by default (decision 20).

---

## 5. Kernel descriptor to SGPRs

### 5.1 `kernel_object`

- For code object v3+ the loader's kernel symbol is `<name>.kd` and `HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT`
  returns its loaded address (`R/loader/executable.cpp:465-471`, `:1463-1491`). So `packet.kernel_object` is the
  address of a 64-byte `llvm::amdhsa::kernel_descriptor_t` (`R/loader/AMDHSAKernelDescriptor.h:199-211`).
- Blit kernels pass the address of a 256-byte `amd_kernel_code_t` (`R/inc/amd_hsa_kernel_code.h:224-259`).
- The two share the fields a dispatcher needs at the **same offsets**:

| Offset | KD (v3+) | amd_kernel_code_t (v2) |
|---|---|---|
| 16 | `kernel_code_entry_byte_offset` (i64) | same |
| 48 | `compute_pgm_rsrc1` | same |
| 52 | `compute_pgm_rsrc2` | same |
| 56 | `kernel_code_properties` (u16) | `kernel_code_properties` (u32, same low bits) |
| 58 | `kernarg_preload` (u16) | (high half of properties) |
| 0 / 4 / 8 | group size / private size / kernarg size | version major / minor / machine |

- `entry = kernel_object + kernel_code_entry_byte_offset`; must be 256-byte aligned (`PGM_LO` holds `entry >> 8`).
- Use the **packet's** `group_segment_size` and `private_segment_size`, not the descriptor's: CLR adds dynamic LDS
  to the packet (`rocvirtual.cpp#L3502-L3503`) and the blit header leaves both descriptor fields 0.
  `rsrc2 = (kd.rsrc2 & ~(0x1FF << 15)) | ((group_segment_size + 511) / 512) << 15` (as `P/pm4bridge.c:771-772`).
- CPU and GPU addresses are identical on this node (`P/README.md` "ATC"). Reading the KD on the CPU at
  `kernel_object` should work because the loader `memcpy`s into that memory (`amd_loader_context.cpp:364`);
  unverified that it is CPU-readable in every pool.

### 5.2 User SGPR order

Dense, in this order, each present only if its enable bit is set
(`LLVM:llvm/docs/AMDGPUUsage.rst#L5554-L5650`; bits at `R/loader/AMDHSAKernelDescriptor.h:184-193` and
`R/inc/amd_hsa_kernel_code.h:144-154`):

| Bit | Name | SGPRs | Value softaql must supply |
|---|---|---|---|
| 0 | Private Segment Buffer | 4 | `amd_queue_.scratch_resource_descriptor[0..3]` (zeros when the queue has no scratch) |
| 1 | Dispatch Ptr | 2 | GPU address of the 64-byte packet in the AQL ring |
| 2 | Queue Ptr | 2 | `&amd_queue_` |
| 3 | Kernarg Segment Ptr | 2 | `packet.kernarg_address` |
| 4 | Dispatch Id | 2 | the packet's 64-bit index |
| 5 | Flat Scratch Init | 2 | lo = `(uint32)amd_queue_.scratch_backing_memory_location`, hi = `amd_queue_.scratch_wave64_lane_byte_size` |
| 6 | Private Segment Size | 1 | `private_segment_size` rounded up to 4 |
| 7-9 | Grid workgroup count X/Y/Z (v2 header only) | 1 each | `ceil(grid / workgroup)` |

- Total must equal `RSRC2.USER_SGPR` (bits 1-5) and be <= 16. Fill unused `USER_DATA` with 0.
- Workgroup ids, workgroup info, the scratch wave offset and work-item ids are set by the hardware from the
  `RSRC2` enable bits; nothing to do (`AMDGPUUsage.rst#L5634-L5650`).
- clang always requests the Private Segment Buffer for amdhsa
  (`LLVM:llvm/lib/Target/AMDGPU/AMDGPUSubtarget.cpp#L1068-L1069`); hsafill's kernel has 6 user SGPRs = buffer +
  kernarg (`hsa-test/k.s:33-40`).
- **Do not refuse a kernel just because bit 5 is set.** On gfx7 clang requests Flat Scratch Init whenever the
  kernel has calls or stack objects (`AMDGPUSubtarget.cpp#L1088-L1092`), and the prolog then only writes the
  `FLAT_SCR` registers (`LLVM:llvm/lib/Target/AMDGPU/SIFrameLowering.cpp#L705-L718`). That is not a FLAT memory
  access. The audit for `flat_` instructions stays the real gate. (LLVM 19 read; thebe has a newer clang.)
- The Dispatch Ptr points into the AQL ring, so the kernel reads the packet after the translator set the header
  to INVALID. Only the 16-bit header changes, and kernels read sizes, not the header. The ring is GPU-mapped
  already (`amd_aql_queue.cpp:744-747`).

### 5.3 What ROCr does today for gfx7 scratch

All of it is bookkeeping in `amd_queue_` for the firmware to read; ROCr never programs a register itself.

- SRD: `InitScratchSRD` default branch (`R/core/runtime/amd_aql_queue.cpp:2002-2009`) fills
  `scratch_resource_descriptor`: word0 = base low, word1 = base high | `SWIZZLE_ENABLE`, word2 = size,
  word3 = `DATA_FORMAT_32 | ELEMENT_SIZE 4 bytes | INDEX_STRIDE 64 | ADD_TID_ENABLE | TYPE = BUF`,
  ATC bit only on the FULL profile (`:1714-1785`). The base is the absolute scratch address.
- `compute_tmpring_size`: WAVESIZE = per-wave bytes / 1024 rounded up, WAVES = min(size / wave size,
  CUs x `MaxSlotsScratchCU`), must be divisible by the number of shader engines (`:1845-1874`).
- `scratch_backing_memory_location` = base minus scratch pool base for gfx <= 8
  (`R/core/runtime/amd_gpu_agent.cpp:1760`, `:1935-1937`); `scratch_wave64_lane_byte_size` (`amd_aql_queue.cpp:2030-2031`).
- On the BASE profile a queue starts with **no** scratch (`amd_gpu_agent.cpp:1701-1703`). The firmware asks for
  it by writing bit 0 (wave64) or 0x400 (wave32) into `queue_inactive_signal`; `DynamicQueueEventsHandler` ->
  `HandleInsufficientScratch` allocates, refills the SRD and stores 0 to resume
  (`amd_aql_queue.cpp:1279-1286`, `:992-1235`).
- gfx < 8 forces `large = false`, `use_reclaim = false` (`amd_gpu_agent.cpp:1807-1811`): scratch is sized for
  every slot on the device and there is no "reduce occupancy" fallback (`:1884-1886`).

How the kernel uses it (`AMDGPUUsage.rst#L5928-L5980`): the prolog copies the Private Segment Buffer into the
scratch V# and adds the per-wave **Scratch Wavefront Offset**, a system SGPR the hardware supplies when `RSRC2`
bit 0 is set, using `COMPUTE_TMPRING_SIZE`. Stack accesses are then buffer (MUBUF) instructions. No FLAT is
involved unless the code itself uses flat scratch.

### 5.4 Scratch plan (stage 3, not stage 1)

A software version of the firmware handshake reuses all of the above: when a dispatch has
`private_segment_size > 0` and the queue's per-thread size is too small, the translator stores 1 into
`queue_inactive_signal`, waits for the handler to store 0, then emits `TMPRING_SIZE = amd_queue_.compute_tmpring_size`,
the SRD in SGPR 0-3 and `RSRC2` bit 0 from the descriptor. Constraints found:
- The handler scans from `read_dispatch_id` for a **valid** dispatch needing scratch
  (`amd_aql_queue.cpp:1035-1052`, assert in `R/core/inc/queue.h:93-104`), so the header must still be valid then.
- All-slots sizing is large: slots = CUs rounded up to the engine count x `MaxSlotsScratchCU`, x 64 lanes x
  bytes per thread. softaql is free to program a smaller WAVES count to bound memory.
- Whether scratch works at all on this GPU is open: Garlic says scratch and spills are unsupported on the PS4
  (F:40, under Sony's OS), and kfdtest's only scratch test uses flat scratch
  (`K/tests/kfdtest/src/ShaderStore.cpp:203-232`), which cannot be used here.

---

## 6. Queue plumbing

### 6.1 Creating the PM4 queue

- pm4bridge: `hsaKmtCreateQueue(node, HSA_QUEUE_COMPUTE, 100, HSA_QUEUE_PRIORITY_NORMAL, ring, 16 KiB, NULL, &q)`
  (`P/pm4bridge.c:514-521`); kfdtest: `K/tests/kfdtest/src/BaseQueue.cpp:40-88`.
- For any type other than `COMPUTE_AQL`, libhsakmt points `QueueRptrValue` / `QueueWptrValue` at its **own**
  `q->rptr` / `q->wptr` and hands those to KFD (`K/src/queues.c:693-705`). The caller reads them back as
  `Queue_read_ptr` / `Queue_write_ptr` (32-bit) (`K/include/hsakmt/hsakmttypes.h:748-776`).
- Doorbell: `Queue_DoorBell`, 32-bit, at `queue_id * 4` in the doorbell page for pre-SOC15 chips
  (`K/src/queues.c:732-748`).
- KFD requires a power-of-two ring size (`LNX:amdkfd/kfd_chardev.c#L210`). The CIK MQD takes
  `queue_address >> 8` and `order_base_2(size / 4) - 1` (`LNX:amdkfd/kfd_mqd_manager_cik.c#L191-L196`).
- On CIK an AQL queue is the same HQD with `cp_hqd_iq_rptr = AQL_ENABLE` and `NO_UPDATE_RPTR`
  (`kfd_mqd_manager_cik.c#L133-L134`, `#L200-L201`). A PM4 queue has neither, so the CP reports its rptr. That is
  the path §2c/§2d proved.
- These chips run KFD's software scheduler, so every queue holds a hardware HQD. thebe reports
  `num_cp_queues 24` (F:86). ROCr creates the utility queue plus user queues, and CLR pools more. Keep
  `HSA_MAX_QUEUES` low; the exact limit per process is unverified.
- `hsaKmtCreateQueueExt` also accepts the queue event and `ErrorReason` for a PM4 queue
  (`K/src/queues.c:611-619`, `:698`); pass the same arguments the AQL call does.

### 6.2 What in `AqlQueue` assumes a firmware AQL queue

| Code | Assumption | Soft mode |
|---|---|---|
| ctor `:144-153` | KFD reads/writes `amd_queue_.read_dispatch_id` and the write proxy through `Queue_*_ptr_aql` | separate `HsaQueueResource`; the stream writes `read_dispatch_id` |
| ctor `:288-292` | `HSA_QUEUE_COMPUTE_AQL` on the AQL ring | `HSA_QUEUE_COMPUTE` on the PM4 ring |
| ctor `:298` | `signal_.legacy_hardware_doorbell_ptr` = AQL doorbell | keep the PM4 doorbell in a soft-only member; leave this null |
| ctor `:107-110`, `AllocRegisteredRingBuffer :735-755` | `queue_full_workaround_` double-maps the ring so the hardware can take `doorbell == last + size` | harmless; only software reads the ring. Keep it (fewer code paths) |
| `StoreRelaxed :475-544` | hardware doorbell types 0/1/2 | add type 3 |
| `ExecutePM4 :1587-1625, :1677-1703` | gfx<=8 firmware runs raw PM4 from the AQL slot and index-7 `RELEASE_MEM` advances the read index | decision 21 |
| ctor `:322-339`, `DynamicQueueEventsHandler :1237-1355`, `ExceptionHandler :1357-1452` | firmware/KFD write error bits into `queue_inactive_signal` / `exception_signal_` | keep registered; the translator is now the writer (decision 26) |
| `HandleInsufficientScratch :992-1235` | firmware raises "insufficient scratch" | not triggered in stage 1 (refuse scratch) |
| `AsyncReclaimMainScratch/AltScratch :884-990`, `CheckScratchLimits :857-873`, ctor `:311-312` | firmware sets `AMD_QUEUE_CAPS_CP_ASYNC_RECLAIM` and updates `scratch_last_used_index` | already inert: `queue_scratch_.async_reclaim` is false unless the agent enables it. Make sure it stays false |
| `Suspend/Resume/SetPriority :823-855` | `hsaKmtUpdateQueue` with `ring_buf_` | pass the PM4 ring (decision 3) |
| `Inactivate :837-845` | destroy at any time | drain first (decision 4) |
| `SetCUMasking :1454-1520` | `hsaKmtSetQueueCUMask(queue_id_)` | works unchanged: KFD writes the mask into the MQD (`kfd_mqd_manager_cik.c#L45-L68`) |
| `EnableGWS :2043-2049` | `hsaKmtAllocQueueGWS` | refuse |
| `GetInfo :551-568` | doorbell id only for type 2 | already returns an error for other types |
| ctor `:280-284`, `amd_queue_` fields | the debugger reads `amd_queue_` of a KFD AQL queue | not supported; no action |
| agent `QueueCreate :1746-1751` | `doorbell_queue_map_` for the trap handler | null on gfx7 (`BindTrapHandler` returns early, `amd_gpu_agent.cpp:2243-2246`) |

Related agent-side facts:
- `is_kv_device_` is true only for gfx 7.0.0 (`amd_gpu_agent.cpp:189-192`); this GPU is 7.0.1.
- The profile is BASE because KFD reports no CPU cores on the node (`:121-122`; `P/README.md` "ATC").
- The utility queue is created on the first `QueueCreate` (`:1738`) and is an ordinary `AqlQueue`, so it becomes
  a soft queue too.

---

## 7. The hang: InvalidateCodeCaches

Chain: `hsa_executable_freeze` -> `RegionMemory::Freeze` -> `GpuAgent::InvalidateCodeCaches(ptr, size)`
(`amd_loader_context.cpp:369-371`). It is active because the MEC firmware is 421 and the gfx7 cut-off is
`uCode < 420` (`amd_gpu_agent.cpp:2287-2291`; F:86).

Exact packets today:

1. The command, copied into `pm4_ib_buf_` (`amd_gpu_agent.cpp:2336-2373`), 7 dwords:
   ```
   C0055802  ACQUIRE_MEM
   28840000  coher_cntl = SH_ICACHE(29) | SH_KCACHE(27) | TC(23) | TC_WB(18)   (no TCL1)
   size>>8 granules, size_hi, base>>8, base>>40
   00000000  poll interval 0
   ```
2. The AQL slot, written by `ExecutePM4` (gfx<=8 branch, `amd_aql_queue.cpp:1587-1625`), 16 dwords:
   ```
   C0031002 + 4 zero dwords              NOP pad
   C0023F02, ib & ~3, ib>>32 & 0xFFFF, 7 | 1<<23      INDIRECT_BUFFER (cache policy LRU)
   C0054902, 00000700, 0, 0, 0, 0, 0     RELEASE_MEM, event_index 7 only
   ```
3. Then it spins until `read_dispatch_id > write_idx` (`:1682`).

F:175-179: the MEC ran the slot's PM4 and the IB but the read index never moved, so step 3 never ends. The queue
was created as AQL, so the MQD has `NO_UPDATE_RPTR` and nothing else reports progress either.

What a translator has to emit for it (with decisions 21 and 22):

```
ring:  C0023F02  INDIRECT_BUFFER -> pm4_ib_buf_, 7 dwords, valid, cache policy BYPASS
       IB contents: C0055802 28C00000 FFFFFFFF 00000000 00000000 00000000 00000004    (pm4bridge's proven form)
       RELEASE_MEM (index 5) completing the packet's signal        (§3.3)
       WRITE_DATA  read_dispatch_id = idx + 1
```

Notes:
- `pm4_ib_buf_` is one shared buffer guarded by `pm4_ib_mutex_` for the whole `ExecutePM4` call (`:1549`), so the
  IB is not reused until the packet has completed. That stays true if `ExecutePM4` keeps waiting.
- ROCr's ranged form (`28840000`, poll interval 0) was never shown to complete on this firmware; the full-range
  `28C00000` / poll 4 form runs before every pm4bridge dispatch.
- With decision 21 the wait becomes `hsa_signal_wait_scacquire(local_signal, LT, 1, forever, ACTIVE)` (`:1707`).
  ACTIVE means it polls the value and does not depend on the event. Give it the same bounded timeout as the
  existing `PS4_PM4_TIMEOUT_MS` code (`:1678-1700`).

---

## 8. Not settled

1. `RELEASE_MEM` with 64-bit data (`data_sel = 2`) on this firmware. Needed for the signal value; fallback in §2.3.
2. `WRITE_DATA` with two data dwords (only one-dword writes are proven).
3. Multi-dimensional `DISPATCH_DIRECT` (pm4bridge is 1-D only).
4. Partial workgroups: both mechanisms exist on paper, neither tested deliberately (§4).
5. How often KFD loses EOP interrupts to the PASID-0 check on thebe (§2.2).
6. Whether `WAIT_REG_MEM` sees CPU-written memory, and whether a queue parked in it can be preempted or starves
   other HQDs (reason for decision 19).
7. Scratch on Gladius at all (§5.4).
8. Whether the IH payload of a CI `RELEASE_MEM` interrupt is `data_lo` (does not matter because of the fallback scan).
9. Which rocrtst cases share one completion signal across packets or queues (decision 14 covers them, slowly).
10. Per-process queue limit under the software scheduler (24 HQDs device-wide is the only number known).
11. Everything kernel-side was read from upstream v6.12; the Strawberry 7.3.4 tree with patches 0001-0006 was not
    available here and may differ.
12. SDMA on this console (ROCr's default blit path on gfx7 when `HSA_ENABLE_SDMA` is not 0).
