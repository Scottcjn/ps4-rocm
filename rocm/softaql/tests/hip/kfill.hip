// Stage 3a: the hsafill kernel written as HIP, same name and args so hsafill runs it unchanged.
// No HIP headers (-nogpuinc): only clang builtins, so nothing pulls in device-libs yet.
#define __global__ __attribute__((global))
struct Cell { unsigned v; };
// A __device__ helper taking a plain (generic) pointer: the pattern that lowers to FLAT on gfx7
// unless address-space inference proves it is global.
__attribute__((device)) static inline void put(Cell *c, unsigned v) { c->v = v; }
extern "C" __global__ void fill(unsigned *out, unsigned value, unsigned wg)
{
    unsigned i = __builtin_amdgcn_workgroup_id_x() * wg + __builtin_amdgcn_workitem_id_x();
    put(reinterpret_cast<Cell *>(out) + i, value + i);
}
