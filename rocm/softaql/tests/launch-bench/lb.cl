/* gfx701 launch-overhead and cache-coherence kernels.
 * No FLAT, no ds128, no calls, no scratch; every access is an aligned dword.
 * All dispatches use 1-D grids that are a whole number of work groups. */

/* Launch cost only: waves start and end. */
__kernel void empty(void)
{
}

/* One dword written per dispatch (lane 0 of group 0). */
__kernel void one(__global unsigned *out, unsigned value)
{
    if ((__builtin_amdgcn_workgroup_id_x() | __builtin_amdgcn_workitem_id_x()) == 0)
        out[0] = value;
}

/* One dword written at a kernarg-chosen index: detects stale kernargs. */
__kernel void put(__global unsigned *out, unsigned value, unsigned index)
{
    if ((__builtin_amdgcn_workgroup_id_x() | __builtin_amdgcn_workitem_id_x()) == 0)
        out[index] = value;
}

/* Chained step: every element depends on the previous dispatch's output. */
__kernel void step(__global const unsigned *in, __global unsigned *out, unsigned salt, unsigned wg)
{
    unsigned i = __builtin_amdgcn_workgroup_id_x() * wg + __builtin_amdgcn_workitem_id_x();
    out[i] = in[i] * 1664525u + 1013904223u + salt + i;
}
