/* gfx701 safety-test kernels.
 * Rules: no FLAT addressing, no ds128, no calls, no scratch, 1-D grids made of
 * whole workgroups.  build.sh audits the generated assembly for all of these.
 * Every kernel takes its workgroup size so the global index needs no dispatch
 * pointer. */

static inline unsigned st_gid(unsigned wg)
{
    return __builtin_amdgcn_workgroup_id_x() * wg + __builtin_amdgcn_workitem_id_x();
}

/* out[i] = value + i */
__kernel void st_fill(__global unsigned *out, unsigned value, unsigned wg)
{
    unsigned i = st_gid(wg);
    out[i] = value + i;
}

/* Same result shape as st_fill after `iters` xorshift32 rounds on `value`
 * (the host recomputes it once per dispatch).  Used to make a kernel last
 * roughly 200 us without touching memory. */
__kernel void st_spin(__global unsigned *out, unsigned value, unsigned wg, unsigned iters)
{
    unsigned i = st_gid(wg);
    unsigned x = value | 1u;
    for (unsigned n = 0; n < iters; ++n) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
    }
    out[i] = x + i;
}

/* Chain step A: b[i] = (i ^ seed) * 2654435761 + seed */
__kernel void st_chain_a(__global unsigned *b, unsigned seed, unsigned wg)
{
    unsigned i = st_gid(wg);
    b[i] = (i ^ seed) * 2654435761u + seed;
}

/* Chain step B: c[i] = (b[i] ^ key) * 0x85EBCA6B + i */
__kernel void st_chain_b(__global const unsigned *b, __global unsigned *c,
                         unsigned key, unsigned wg)
{
    unsigned i = st_gid(wg);
    c[i] = (b[i] ^ key) * 0x85EBCA6Bu + i;
}
