/* gfx701 read-bandwidth kernel: compile with FLAT globals and ds128 disabled. */
__kernel void uswc_read(__global const unsigned *src, __global unsigned *sums,
                        unsigned words, unsigned stride)
{
    unsigned id = __builtin_amdgcn_workgroup_id_x() * 256u +
                  __builtin_amdgcn_workitem_id_x();
    unsigned sum = 0;

    for (unsigned i = id; i < words; i += stride)
        sum += src[i];
    sums[id] = sum;
}
