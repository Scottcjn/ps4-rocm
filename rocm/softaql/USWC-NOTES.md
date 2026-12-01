# PS4 USWC device-allocation design

## Hook and scope

The hook is `hsakmt_fmm_allocate_device`, after its existing GPU lookup and
before the normal KFD VRAM allocation.  It is selected only when
`HSAKMT_PS4_USWC=1`, the selected node is exactly gfx701, and the request is a
real allocation with a virtual address (`OnlyAddress` and `NoAddress` retain
their existing paths).  All other allocations execute the original code
unchanged.  A selected-path failure is reported and returned as an allocation
failure; it never falls back to the cached KFD allocation.

## Allocation, VA, and CPU mapping

The selected path reserves the same aperture VA and alignment that the normal
device allocator would use.  It allocates a libdrm `AMDGPU_GEM_DOMAIN_GTT` BO
with `AMDGPU_GEM_CREATE_CPU_GTT_USWC`, exports that BO as a dma-buf, and imports
the dma-buf with `AMDKFD_IOC_IMPORT_DMABUF` at the reserved GPU VA.  This is the
same KFD import operation and address convention used by
`hsakmt_fmm_register_graphics_handle`.

The imported KFD handle is installed in the ordinary aperture `vm_object`, so
ROCr's later `hsaKmtMapMemoryToGPUNodes`, `hsaKmtUnmapMemoryToGPU`, pointer
queries, and `hsaKmtFreeMemory` use the existing machinery.  The dma-buf is
also mapped `MAP_SHARED | MAP_FIXED`, read/write, over the reserved VA.  Thus
the pointer returned as the GPU VA is also the CPU pointer used by softaql's
`memcpy` copy path.  The mapping gets `MADV_DONTFORK`, matching the existing
CPU mapping helper.

## Ownership and free

After a successful KFD import and CPU mapping, the temporary dma-buf fd is
closed and the original libdrm BO handle is freed.  The KFD import handle and
the live CPU mapping each retain the GEM object.  Normal release first frees
the KFD handle and then releases the aperture area; aperture release removes
the fixed CPU mapping.  No new global handle table or parallel free API is
needed.

Failure cleanup reverses completed steps: remove the VM object/KFD import,
release the reserved aperture, close the dma-buf fd, and free the libdrm BO.

## Open questions before implementation

The PS4 must confirm that its dma-buf fd accepts a direct offset-zero `mmap`;
the reference benchmark maps through `amdgpu_bo_cpu_map` instead.  Direct
dma-buf mapping is preferable here because it supports the required fixed VA
without retaining a private libdrm mapping.  The no-GPU build can validate
the API usage and cleanup structure but cannot validate KFD's gfx701 import
address convention, CPU cache attributes, GPU PTE attributes, or bandwidth.

## What changed

`libhsakmt/src/fmm.c` now detects the exact opt-in/gfx701 combination and uses
the design above for ordinary addressed device allocations.  It emits a
specific `PS4 USWC allocation:` error and fails the request at every new-path
failure point.  Address-only, handle-only, non-gfx701, and non-opt-in requests
keep the old path.  No CLR or HIP source changed.

`hsa-test/uswc_bw.c` and `uswc_bw.cl` allocate and CPU-fill 256 MiB from the
GPU coarse-grained pool, read every word with a 65,536-work-item kernel, check
per-work-item sums, and print per-run and summary GB/s.  `hsa-test/build.sh`
builds it and rejects FLAT instructions or b128 operations in its assembly.

## What could not be verified here

The libhsakmt target builds successfully in `build-victus-gcc`, and the HSA
test plus gfx701 code object build successfully; its audit reports zero FLAT
instructions and zero b128 operations.  A full ROCr configure on this machine
is blocked by an incomplete system LLVM/Clang installation (the configured
Clang package names a missing static library), unrelated to these changes.
There is no GPU here, so dma-buf fixed mapping, KFD import/map/free, data
correctness, PTE cache attributes, bandwidth, and teardown remain unverified.

## Exact PS4 test order

From the workspace after rebuilding/installing ROCr and running
`hsa-test/build.sh`:

1. Record recent kernel messages and GTT use, then run the cached baseline:
   `cd hsa-test && env -u HSAKMT_PS4_USWC HSA_ENABLE_SDMA=0 timeout -k 5 30 ./uswc_bw uswc_bw.co`.
2. Check for new KFD/VM faults, resets, or leaked GTT.  If clean, run the USWC
   case: `HSAKMT_PS4_USWC=1 HSA_ENABLE_SDMA=0 timeout -k 5 30 ./uswc_bw uswc_bw.co`.
3. Check kernel messages and GTT use again.  Require `RESULT OK`, zero
   mismatches, and a clear bandwidth increase before continuing.
4. From `q40`, run one small comparison without the opt-in:
   `env -u HSAKMT_PS4_USWC ./run-q40.sh k6:k2560_n2560`.
5. Run the same small case with the opt-in:
   `HSAKMT_PS4_USWC=1 ./run-q40.sh k6:k2560_n2560`.
6. If outputs remain correct and the kernel log remains clean, run the full
   suite: `HSAKMT_PS4_USWC=1 ./run-q40.sh`.
7. Finally, repeat allocation/free runs and compare GTT use before and after
   to catch retained dma-buf, KFD-handle, or CPU-mapping references.

## Risks

The largest unknown is whether this kernel's dma-buf supports direct
offset-zero `MAP_FIXED` mapping; failure is explicit and will not produce a
misleading cached-memory result.  The opt-in affects all ordinary addressed
gfx701 device allocations, including internal runtime allocations, not only
weight buffers.  A wrong old-GPU import VA convention could cause a VM fault,
so the small test must precede q40.  CPU writes to write-combined memory may be
slower, and the expected gain is specifically GPU read bandwidth.  Reference
ownership relies on standard GEM semantics: the exported fd keeps the BO alive
until KFD import and CPU mapping acquire their references, after which normal
free removes both.
