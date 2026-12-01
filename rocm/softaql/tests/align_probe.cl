/* gfx701 alignment-mode probe.  One 32-bit load and one 32-bit store per work
 * item at byte offset (id & 3) inside the item's own 16-byte slot.
 *
 * Build WITHOUT "-target-feature -unaligned-access-mode": the amdhsa default
 * (+unaligned-access-mode) is what keeps each access a single
 * buffer_load_dword / buffer_store_dword on a possibly misaligned address.
 * With the feature off clang splits them into byte accesses and the probe
 * would report UNALIGNED on any hardware.  build.sh checks the .s for that.
 * No FLAT, no ds128, no scratch, 1-D grid of whole workgroups. */
typedef struct __attribute__((packed)) { unsigned v; } u32_any;

__kernel void align_probe(__global const uchar *src, __global uchar *dst,
                          __global unsigned *loaded)
{
    unsigned id = __builtin_amdgcn_workgroup_id_x() * 64u +
                  __builtin_amdgcn_workitem_id_x();
    unsigned at = id * 16u + (id & 3u);

    loaded[id] = ((__global const u32_any *)(src + at))->v;
    ((__global u32_any *)(dst + at))->v = 0xE0C0A080u + (id & 31u) * 0x01010101u;
}
