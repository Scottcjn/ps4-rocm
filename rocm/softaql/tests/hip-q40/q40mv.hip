// Q4_0 matrix-vector microbenchmark for gfx701.
//
// Native ggml blocks are 18 bytes: fp16 scale, then 16 bytes whose low
// nibbles are weights 0..15 and high nibbles are weights 16..31.  k2/k3 use
// the same data repacked as one fp16 scale array and one aligned uint4 array.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kWave = 64;
constexpr int kWarmups = 5;
constexpr int kRepeats = 50;

__device__ __forceinline__ float fp16_value(uint16_t bits) {
  _Float16 value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return static_cast<float>(value);
}

__device__ __forceinline__ unsigned workitem_x() {
#if __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_workitem_id_x();
#else
  return 0;
#endif
}
__device__ __forceinline__ unsigned workgroup_x() {
#if __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_workgroup_id_x();
#else
  return 0;
#endif
}

// One wave owns one row.  This intentionally straightforward baseline reads
// individual quant bytes and applies the Q4_0 zero point per weight.
__global__ void q40_k0(const uint8_t* __restrict__ w,
                       const float* __restrict__ x,
                       float* __restrict__ y, int n, int k) {
  __shared__ float partial[kWave];
  const int lane = static_cast<int>(workitem_x());
  const int row = static_cast<int>(workgroup_x());
  float sum = 0.0f;
  if (row < n) {
    const int blocks = k / 32;
    for (int ib = lane; ib < blocks; ib += kWave) {
      const size_t block = (static_cast<size_t>(row) * blocks + ib) * 18;
      const uint16_t dbits = static_cast<uint16_t>(w[block]) |
                             (static_cast<uint16_t>(w[block + 1]) << 8);
      const float d = fp16_value(dbits);
      const int xbase = ib * 32;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const uint8_t q = w[block + 2 + j];
        sum += d * static_cast<float>(static_cast<int>(q & 15) - 8) * x[xbase + j];
        sum += d * static_cast<float>(static_cast<int>(q >> 4) - 8) * x[xbase + 16 + j];
      }
    }
  }
  partial[lane] = sum;
  __syncthreads();
  // gfx701 has no usable shuffle path here, so reduce the wave through LDS.
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) partial[lane] += partial[lane + offset];
    __syncthreads();
  }
  if (lane == 0 && row < n) y[row] = partial[0];
}

// Native 18-byte blocks, but quant data is consumed four bytes at a time.
// Each potentially unaligned dword is assembled from two aligned global
// dwords.  The -8 zero point is folded into one 8*sum(x) term per block.
__global__ void q40_k1(const uint8_t* __restrict__ w,
                       const float* __restrict__ x,
                       float* __restrict__ y, int n, int k) {
  __shared__ float partial[kWave];
  const int lane = static_cast<int>(workitem_x());
  const int row = static_cast<int>(workgroup_x());
  float sum = 0.0f;
  if (row < n) {
    const int blocks = k / 32;
    for (int ib = lane; ib < blocks; ib += kWave) {
      const size_t block = (static_cast<size_t>(row) * blocks + ib) * 18;
      const uint16_t dbits = static_cast<uint16_t>(w[block]) |
                             (static_cast<uint16_t>(w[block + 1]) << 8);
      const float d = fp16_value(dbits);
      float weighted = 0.0f;
      float xsum = 0.0f;
#pragma unroll
      for (int group = 0; group < 4; ++group) {
        const size_t address = block + 2 + group * 4;
        const size_t aligned = address & ~size_t(3);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(w + aligned);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(w + aligned + 4);
        const unsigned shift = static_cast<unsigned>((address & 3) * 8);
        const uint32_t packed = shift ? (lo >> shift) | (hi << (32 - shift)) : lo;
        const int xb = ib * 32 + group * 4;
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
          const uint32_t q = packed >> (byte * 8);
          const float xl = x[xb + byte];
          const float xh = x[xb + 16 + byte];
          weighted += static_cast<float>(q & 15) * xl;
          weighted += static_cast<float>((q >> 4) & 15) * xh;
          xsum += xl + xh;
        }
      }
      sum += d * (weighted - 8.0f * xsum);
    }
  }
  partial[lane] = sum;
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) partial[lane] += partial[lane + offset];
    __syncthreads();
  }
  if (lane == 0 && row < n) y[row] = partial[0];
}

// Repacked blocks: scales[block] is fp16 and quants[block] is an aligned
// dwordx4.  The arithmetic matches k1, without 18-byte address fix-ups.
__global__ void q40_k2(const uint16_t* __restrict__ scales,
                       const uint4* __restrict__ quants,
                       const float* __restrict__ x,
                       float* __restrict__ y, int n, int k) {
  __shared__ float partial[kWave];
  const int lane = static_cast<int>(workitem_x());
  const int row = static_cast<int>(workgroup_x());
  float sum = 0.0f;
  if (row < n) {
    const int blocks = k / 32;
    for (int ib = lane; ib < blocks; ib += kWave) {
      const size_t block = static_cast<size_t>(row) * blocks + ib;
      const float d = fp16_value(scales[block]);
      const uint4 words = quants[block];
      float weighted = 0.0f;
      float xsum = 0.0f;
#pragma unroll
      for (int group = 0; group < 4; ++group) {
        const uint32_t packed = group == 0 ? words.x : group == 1 ? words.y :
                                group == 2 ? words.z : words.w;
        const int xb = ib * 32 + group * 4;
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
          const uint32_t q = packed >> (byte * 8);
          const float xl = x[xb + byte];
          const float xh = x[xb + 16 + byte];
          weighted += static_cast<float>(q & 15) * xl;
          weighted += static_cast<float>((q >> 4) & 15) * xh;
          xsum += xl + xh;
        }
      }
      sum += d * (weighted - 8.0f * xsum);
    }
  }
  partial[lane] = sum;
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) partial[lane] += partial[lane + offset];
    __syncthreads();
  }
  if (lane == 0 && row < n) y[row] = partial[0];
}

// Four independent row-waves share a 256-thread workgroup.  Four rows keeps
// the mapping simple, amortizes workgroup scheduling, and avoids the costly
// split-K/cross-wave reduction that lost on the earlier Vulkan experiment.
__global__ void q40_k3(const uint16_t* __restrict__ scales,
                       const uint4* __restrict__ quants,
                       const float* __restrict__ x,
                       float* __restrict__ y, int n, int k) {
  __shared__ float partial[256];
  const int tid = static_cast<int>(workitem_x());
  const int lane = tid & 63;
  const int row = static_cast<int>(workgroup_x()) * 4 + (tid >> 6);
  float sum = 0.0f;
  if (row < n) {
    const int blocks = k / 32;
    for (int ib = lane; ib < blocks; ib += kWave) {
      const size_t block = static_cast<size_t>(row) * blocks + ib;
      const float d = fp16_value(scales[block]);
      const uint4 words = quants[block];
      float weighted = 0.0f;
      float xsum = 0.0f;
#pragma unroll
      for (int group = 0; group < 4; ++group) {
        const uint32_t packed = group == 0 ? words.x : group == 1 ? words.y :
                                group == 2 ? words.z : words.w;
        const int xb = ib * 32 + group * 4;
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
          const uint32_t q = packed >> (byte * 8);
          const float xl = x[xb + byte];
          const float xh = x[xb + 16 + byte];
          weighted += static_cast<float>(q & 15) * xl;
          weighted += static_cast<float>((q >> 4) & 15) * xh;
          xsum += xl + xh;
        }
      }
      sum += d * (weighted - 8.0f * xsum);
    }
  }
  partial[tid] = sum;
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) partial[tid] += partial[tid + offset];
    __syncthreads();
  }
  if (lane == 0 && row < n) y[row] = partial[tid];
}


// k4<R>: repacked layout, R rows per wave sharing x, quarter-block tasks.
// One task = one aligned quant dword of one block (4 low-nibble weights at
// j..j+3 and 4 high-nibble weights at 16+j..19+j) and the 8 matching x
// values, loaded once and reused for all R rows.  A row has K/8 tasks, so
// K=2560 (320) and K=9728 (1216) split evenly over 64 lanes with no idle
// pass, unlike one block per lane (80 blocks: 16 lanes busy twice).
template <int R>
__global__ void q40_k4(const uint16_t* __restrict__ scales,
                       const uint32_t* __restrict__ quants,
                       const float4* __restrict__ x4,
                       float* __restrict__ y, int n, int k) {
  __shared__ float partial[R][kWave];
  const int lane = static_cast<int>(workitem_x());
  const int row0 = static_cast<int>(workgroup_x()) * R;
  const int blocks = k / 32;
  const int tasks = k / 8;
  float sum[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r] = 0.0f;
  for (int t = lane; t < tasks; t += kWave) {
    const int ib = t >> 2, sub = t & 3;
    // x float4 index: block start ib*8, low weights at +sub, high at +4+sub.
    const float4 xl = x4[ib * 8 + sub];
    const float4 xh = x4[ib * 8 + 4 + sub];
    const float xsum = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int row = row0 + r;
      if (row < n) {
        const size_t block = static_cast<size_t>(row) * blocks + ib;
        const uint32_t q = quants[block * 4 + sub];
        const float d = fp16_value(scales[block]);
        float acc = static_cast<float>(q & 15) * xl.x;
        acc += static_cast<float>((q >> 8) & 15) * xl.y;
        acc += static_cast<float>((q >> 16) & 15) * xl.z;
        acc += static_cast<float>((q >> 24) & 15) * xl.w;
        acc += static_cast<float>((q >> 4) & 15) * xh.x;
        acc += static_cast<float>((q >> 12) & 15) * xh.y;
        acc += static_cast<float>((q >> 20) & 15) * xh.z;
        acc += static_cast<float>(q >> 28) * xh.w;
        sum[r] += d * (acc - 8.0f * xsum);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) partial[r][lane] = sum[r];
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) {
#pragma unroll
      for (int r = 0; r < R; ++r) partial[r][lane] += partial[r][lane + offset];
    }
    __syncthreads();
  }
  if (lane < R && row0 + lane < n) y[row0 + lane] = partial[lane][0];
}


// One quarter-block task for R rows: 2 x loads shared, R quant dwords + R scales.
template <int R>
__device__ __forceinline__ void q40_task(const uint16_t* __restrict__ scales,
                                         const uint32_t* __restrict__ quants,
                                         float4 xl, float4 xh, int row0, int n,
                                         int blocks, int ib, int sub, float (&sum)[R]) {
  const float xsum = (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = row0 + r;
    if (row < n) {
      const size_t block = static_cast<size_t>(row) * blocks + ib;
      const uint32_t q = quants[block * 4 + sub];
      const float d = fp16_value(scales[block]);
      float acc = static_cast<float>(q & 15) * xl.x;
      acc += static_cast<float>((q >> 8) & 15) * xl.y;
      acc += static_cast<float>((q >> 16) & 15) * xl.z;
      acc += static_cast<float>((q >> 24) & 15) * xl.w;
      acc += static_cast<float>((q >> 4) & 15) * xh.x;
      acc += static_cast<float>((q >> 12) & 15) * xh.y;
      acc += static_cast<float>((q >> 20) & 15) * xh.z;
      acc += static_cast<float>(q >> 28) * xh.w;
      sum[r] += d * (acc - 8.0f * xsum);
    }
  }
}

// k7/k8: k5's per-wave work (R rows share x, quarter-block tasks), but W
// independent waves per workgroup.  With 64-thread workgroups the per-CU
// workgroup limit caps occupancy at 16 of gfx7's 40 waves per CU; W=4 lifts
// that cap.  UNROLL=2 (k8) loads two tasks' x before using either, putting
// more independent memory requests in flight per wave.
template <int R, int W, int UNROLL>
__global__ void __launch_bounds__(64 * W)
q40_k7(const uint16_t* __restrict__ scales, const uint32_t* __restrict__ quants,
       const float4* __restrict__ x4, float* __restrict__ y, int n, int k) {
  __shared__ float partial[W][R][kWave];
  const int tid = static_cast<int>(workitem_x());
  const int lane = tid & 63, wave = tid >> 6;
  const int row0 = (static_cast<int>(workgroup_x()) * W + wave) * R;
  const int blocks = k / 32, tasks = k / 8;
  float sum[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r] = 0.0f;
  int t = lane;
  if (UNROLL == 2) {
    for (; t + kWave < tasks; t += 2 * kWave) {
      const int t2 = t + kWave;
      const float4 xl0 = x4[(t >> 2) * 8 + (t & 3)], xh0 = x4[(t >> 2) * 8 + 4 + (t & 3)];
      const float4 xl1 = x4[(t2 >> 2) * 8 + (t2 & 3)], xh1 = x4[(t2 >> 2) * 8 + 4 + (t2 & 3)];
      q40_task<R>(scales, quants, xl0, xh0, row0, n, blocks, t >> 2, t & 3, sum);
      q40_task<R>(scales, quants, xl1, xh1, row0, n, blocks, t2 >> 2, t2 & 3, sum);
    }
  }
  for (; t < tasks; t += kWave) {
    const float4 xl = x4[(t >> 2) * 8 + (t & 3)], xh = x4[(t >> 2) * 8 + 4 + (t & 3)];
    q40_task<R>(scales, quants, xl, xh, row0, n, blocks, t >> 2, t & 3, sum);
  }
#pragma unroll
  for (int r = 0; r < R; ++r) partial[wave][r][lane] = sum[r];
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) {
#pragma unroll
      for (int r = 0; r < R; ++r) partial[wave][r][lane] += partial[wave][r][lane + offset];
    }
    __syncthreads();
  }
  if (lane < R && row0 + lane < n) y[row0 + lane] = partial[wave][lane][0];
}


// k10: k5's work split, but all R rows' loads are issued before any math.
// k5 guards each row with `if (row < n)`, which splits the loop into basic
// blocks, so clang issued one row's loads and waited on them (vmcnt(0))
// before the next row: R serialized memory round trips per task.  Here the
// row check is per wave (host guarantees n % R == 0 for this kernel), the
// per-row base pointers are computed once, and within a row the quant dword
// index is simply the task index t.
template <int R>
__global__ void q40_k10(const uint16_t* __restrict__ scales,
                        const uint32_t* __restrict__ quants,
                        const float4* __restrict__ x4,
                        float* __restrict__ y, int n, int k) {
  __shared__ float partial[R][kWave];
  const int lane = static_cast<int>(workitem_x());
  const int row0 = static_cast<int>(workgroup_x()) * R;
  const int blocks = k / 32, tasks = k / 8;
  const uint32_t* qrow[R];
  const uint16_t* srow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    qrow[r] = quants + static_cast<size_t>(row0 + r) * tasks;
    srow[r] = scales + static_cast<size_t>(row0 + r) * blocks;
  }
  float sum[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r] = 0.0f;
  if (row0 + R <= n) {
    for (int t = lane; t < tasks; t += kWave) {
      const int ib = t >> 2, sub = t & 3;
      uint32_t q[R];
      uint16_t sbits[R];
#pragma unroll
      for (int r = 0; r < R; ++r) { q[r] = qrow[r][t]; sbits[r] = srow[r][ib]; }
      const float4 xl = x4[ib * 8 + sub];
      const float4 xh = x4[ib * 8 + 4 + sub];
      const float xsum8 = 8.0f * ((xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t v = q[r];
        float acc = static_cast<float>(v & 15) * xl.x;
        acc += static_cast<float>((v >> 8) & 15) * xl.y;
        acc += static_cast<float>((v >> 16) & 15) * xl.z;
        acc += static_cast<float>((v >> 24) & 15) * xl.w;
        acc += static_cast<float>((v >> 4) & 15) * xh.x;
        acc += static_cast<float>((v >> 12) & 15) * xh.y;
        acc += static_cast<float>((v >> 20) & 15) * xh.z;
        acc += static_cast<float>(v >> 28) * xh.w;
        sum[r] += fp16_value(sbits[r]) * (acc - xsum8);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) partial[r][lane] = sum[r];
  __syncthreads();
  for (int offset = 32; offset > 0; offset >>= 1) {
    if (lane < offset) {
#pragma unroll
      for (int r = 0; r < R; ++r) partial[r][lane] += partial[r][lane + offset];
    }
    __syncthreads();
  }
  if (lane < R && row0 + lane < n) y[row0 + lane] = partial[lane][0];
}

struct Shape { const char* name; int k; int n; };
constexpr Shape kShapes[] = {
    {"k2560_n2560", 2560, 2560},
    {"k2560_n9728", 2560, 9728},
    {"k9728_n2560", 9728, 2560},
    {"k2560_n151936", 2560, 151936},
    // Same shape as llama.cpp test-backend-ops' MUL_MAT q4_0 perf case (m=4096, k=14336),
    // for a same-machine comparison with Vulkan.
    {"k14336_n4096", 14336, 4096},
};
constexpr const char* kKernels[] = {"k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11"};  // k10<8> spilled to scratch on gfx701: dropped

struct FixedRng {
  uint32_t state = 0x51403430u;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  float unit16() { return static_cast<float>(next() & 0xffffu) * (1.0f / 65535.0f); }
};

void hip_check(hipError_t error, const char* call) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s failed: %s (%d)\n", call, hipGetErrorString(error),
                 static_cast<int>(error));
    std::exit(1);
  }
}
#define HIP_CHECK(call) hip_check((call), #call)

uint16_t float_to_half(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0) {
    if (exponent < -10) return static_cast<uint16_t>(sign);
    mantissa = (mantissa | 0x800000u) >> (1 - exponent);
    return static_cast<uint16_t>(sign | ((mantissa + 0x1000u) >> 13));
  }
  if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  mantissa += 0x1000u;
  if (mantissa & 0x800000u) {
    mantissa = 0;
    if (++exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) |
                               (mantissa >> 13));
}

float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exponent = (h >> 10) & 31u;
  uint32_t mantissa = h & 1023u;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) bits = sign;
    else {
      int e = -14;
      while ((mantissa & 0x400u) == 0) { mantissa <<= 1; --e; }
      mantissa &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}


// Weight allocation (Q40_ALLOC env): "dev" = hipMalloc (KFD default: CPU-cached GTT on
// the PS4, read through the snooped path, ~18 GB/s); "wc" = hipHostMalloc write-combined
// + mapped (device pointer of the host allocation); "uc" = hipExtMallocWithFlags uncached.
template <class T>
T* alloc_weights(size_t bytes) {
  const char* mode = std::getenv("Q40_ALLOC");
  void* p = nullptr;
  if (mode && !std::strcmp(mode, "wc")) {
    HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocWriteCombined | hipHostMallocMapped));
    void* dp = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&dp, p, 0));
    if (dp != p) std::fprintf(stderr, "note: wc device pointer %p != host %p\n", dp, p);
    return static_cast<T*>(dp);
  }
  if (mode && !std::strcmp(mode, "uc")) {
    HIP_CHECK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
    return static_cast<T*>(p);
  }
  HIP_CHECK(hipMalloc(&p, bytes));
  return static_cast<T*>(p);
}
void free_weights(void* p) {
  const char* mode = std::getenv("Q40_ALLOC");
  if (mode && !std::strcmp(mode, "wc")) HIP_CHECK(hipHostFree(p));
  else HIP_CHECK(hipFree(p));
}

void launch(const char* kernel, const uint8_t* w, const uint16_t* scales,
            const uint4* quants, const float* x, float* y, int n, int k) {
  if (!std::strcmp(kernel, "k0"))
    q40_k0<<<n, 64>>>(w, x, y, n, k);
  else if (!std::strcmp(kernel, "k1"))
    q40_k1<<<n, 64>>>(w, x, y, n, k);
  else if (!std::strcmp(kernel, "k2"))
    q40_k2<<<n, 64>>>(scales, quants, x, y, n, k);
  else if (!std::strcmp(kernel, "k3"))
    q40_k3<<<(n + 3) / 4, 256>>>(scales, quants, x, y, n, k);
  else if (!std::strcmp(kernel, "k4"))
    q40_k4<2><<<(n + 1) / 2, 64>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                   reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k5"))
    q40_k4<4><<<(n + 3) / 4, 64>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                   reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k10"))
    q40_k10<4><<<n / 4, 64>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                              reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k11"))
    q40_k10<2><<<n / 2, 64>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                              reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k7"))
    q40_k7<4, 4, 1><<<(n + 15) / 16, 256>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                           reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k8"))
    q40_k7<4, 4, 2><<<(n + 15) / 16, 256>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                           reinterpret_cast<const float4*>(x), y, n, k);
  else if (!std::strcmp(kernel, "k9"))
    q40_k7<2, 4, 2><<<(n + 7) / 8, 256>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                          reinterpret_cast<const float4*>(x), y, n, k);
  else
    q40_k4<8><<<(n + 7) / 8, 64>>>(scales, reinterpret_cast<const uint32_t*>(quants),
                                   reinterpret_cast<const float4*>(x), y, n, k);
}

bool run_one(const char* kernel, const Shape& shape) {
  const int k = shape.k, n = shape.n, blocks = k / 32;
  const size_t block_count = static_cast<size_t>(n) * blocks;
  std::vector<uint8_t> w(block_count * 18);
  std::vector<uint16_t> scales(block_count);
  std::vector<uint4> quants(block_count);
  std::vector<float> x(k), got(n);
  std::vector<double> reference(n, 0.0), magnitude(n, 0.0);

  // Quants use the full 0..15 range (signed weights -8..7), so the zero point and
  // both nibbles are exercised.  Signed sums can cancel, so the error is
  // normalized by sum|d*(q-8)*x| per row instead of |y|.  Fixed seed per run.
  FixedRng rng;
  for (float& value : x) value = 0.25f + 0.75f * rng.unit16();
  // Generate and reference each row together: one xorshift draw gives four
  // random quant bytes (8 nibbles), keeping the LM-head setup inside the
  // runner's hard timeout on the Jaguar CPU.
  for (int row = 0; row < n; ++row) {
    double sum = 0.0, mag = 0.0;
    for (int ib = 0; ib < blocks; ++ib) {
      const size_t b = static_cast<size_t>(row) * blocks + ib;
      const uint16_t dbits = float_to_half(0.002f + 0.048f * rng.unit16());
      const double d = half_to_float(dbits);
      scales[b] = dbits;
      w[b * 18] = static_cast<uint8_t>(dbits);
      w[b * 18 + 1] = static_cast<uint8_t>(dbits >> 8);
      uint32_t words[4] = {};
      for (int group = 0; group < 4; ++group) {
        const uint32_t random = rng.next();
        for (int byte = 0; byte < 4; ++byte) {
          const uint8_t q = static_cast<uint8_t>(random >> (byte * 8));
          const int low = q & 15, high = q >> 4;
          const int j = group * 4 + byte;
          w[b * 18 + 2 + j] = q;
          words[group] |= static_cast<uint32_t>(q) << (byte * 8);
          const double tl = d * static_cast<double>(low - 8) * x[ib * 32 + j];
          const double th = d * static_cast<double>(high - 8) * x[ib * 32 + 16 + j];
          sum += tl + th;
          mag += std::abs(tl) + std::abs(th);
        }
      }
      quants[b] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    reference[row] = sum;
    magnitude[row] = mag;
  }

  uint8_t* dw = nullptr;
  uint16_t* ds = nullptr;
  uint4* dq = nullptr;
  float *dx = nullptr, *dy = nullptr;
  const bool repacked = std::strcmp(kernel, "k0") && std::strcmp(kernel, "k1");
  if (repacked) {
    ds = alloc_weights<uint16_t>(scales.size() * sizeof(uint16_t));
    dq = alloc_weights<uint4>(quants.size() * sizeof(uint4));
    HIP_CHECK(hipMemcpy(ds, scales.data(), scales.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dq, quants.data(), quants.size() * sizeof(uint4), hipMemcpyHostToDevice));
  } else {
    // k1 reads the aligned dword after each quant dword, up to 4 bytes past the
    // last block; pad the allocation so that read stays inside it.
    dw = alloc_weights<uint8_t>(w.size() + 16);
    HIP_CHECK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  }
  HIP_CHECK(hipMalloc(&dx, x.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&dy, got.size() * sizeof(float)));
  HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));

  launch(kernel, dw, ds, dq, dx, dy, n, k);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipMemcpy(got.data(), dy, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  double max_relative = 0.0;
  for (int row = 0; row < n; ++row) {
    const double relative = std::abs(static_cast<double>(got[row]) - reference[row]) /
                            magnitude[row];
    max_relative = std::max(max_relative, relative);
  }
  if (!(max_relative <= 1.0e-4)) {
    std::printf("kernel=%s shape=%s K=%d N=%d max_rel_err=%.9g status=FAIL\n",
                kernel, shape.name, k, n, max_relative);
    return false;
  }

  for (int i = 0; i < kWarmups; ++i) launch(kernel, dw, ds, dq, dx, dy, n, k);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipGetLastError());
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kRepeats; ++i) launch(kernel, dw, ds, dq, dx, dy, n, k);
  HIP_CHECK(hipDeviceSynchronize());
  const auto stop = std::chrono::steady_clock::now();
  HIP_CHECK(hipGetLastError());
  const double us = std::chrono::duration<double, std::micro>(stop - start).count() / kRepeats;
  const double bytes = static_cast<double>(block_count * 18 +
                                           static_cast<size_t>(k + n) * sizeof(float));
  const double gb_s = bytes / (us * 1000.0);
  std::printf("alloc=%s kernel=%s shape=%s K=%d N=%d max_rel_err=%.9g status=PASS us_per_call=%.3f gb_s=%.3f\n",
              std::getenv("Q40_ALLOC") ? std::getenv("Q40_ALLOC") : "dev",
              kernel, shape.name, k, n, max_relative, us, gb_s);

  if (dw) free_weights(dw);
  if (ds) free_weights(ds);
  if (dq) free_weights(dq);
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dy));
  return true;
}

bool valid_kernel(const char* value) {
  if (!std::strcmp(value, "all")) return true;
  for (const char* kernel : kKernels) if (!std::strcmp(value, kernel)) return true;
  return false;
}
bool valid_shape(const char* value) {
  if (!std::strcmp(value, "all")) return true;
  for (const Shape& shape : kShapes) if (!std::strcmp(value, shape.name)) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || !valid_kernel(argv[1]) || !valid_shape(argv[2])) {
    std::fprintf(stderr,
                 "usage: q40mv k0|k1|k2|k3|k4|k5|k6|k7|k8|k9|k10|k11|all "
                 "k2560_n2560|k2560_n9728|k9728_n2560|k2560_n151936|k14336_n4096|all\n");
    return 2;
  }
  bool ok = true;
  for (const Shape& shape : kShapes) {
    if (std::strcmp(argv[2], "all") && std::strcmp(argv[2], shape.name)) continue;
    for (const char* kernel : kKernels) {
      if (std::strcmp(argv[1], "all") && std::strcmp(argv[1], kernel)) continue;
      if (!run_one(kernel, shape)) ok = false;
    }
  }
  return ok ? 0 : 1;
}
