/* gfx701 (PS4 Pro "gladius") fill kernel: no FLAT, no ds128, no calls, no scratch. */
__kernel void fill(__global unsigned *out, unsigned value, unsigned wg)
{
    unsigned i = __builtin_amdgcn_workgroup_id_x() * wg + __builtin_amdgcn_workitem_id_x();
    out[i] = value + i;
}
