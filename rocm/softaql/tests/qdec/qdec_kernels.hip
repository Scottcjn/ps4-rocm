// qdec device kernels for gfx701 (PS4 Pro) over softaql.  Phase 1: correct and
// simple, not fused, not tuned.
//
// Rules every kernel here follows (softaql refuses or the GPU hangs otherwise):
//   * 1-D grid of whole workgroups; block size 64 (one wave) or 256 (4 waves).
//   * No FLAT addressing: every pointer is a kernel argument (global) or LDS.
//   * No scratch: no per-thread arrays that the compiler cannot keep in
//     registers, no recursion, no calls.  Per-position scores live in LDS.
//   * Reductions go through LDS + s_barrier.  No shuffles, no atomics, no printf.
//   * Every barrier is executed by every lane the same number of times.
//   * Multi-dword loads only through float4/uint4 pointers that the host keeps
//     16-byte aligned; scales are 2-byte loads at 2-byte-aligned addresses.
//   * No libm calls: sqrt is the hardware instruction, exp is qd_exp below.
#pragma once
#include "qdec_dev.h"

#define QD_WAVE 64
#define QD_MAX_CTX 1024   // attention scores are held in LDS: 4 bytes per position

QD_DEV float qd_half(uint32_t bits16) {
  const uint16_t h = static_cast<uint16_t>(bits16);
  _Float16 value;
  __builtin_memcpy(&value, &h, sizeof(value));
  return static_cast<float>(value);
}

// exp(x) with no library call.  Argument is clamped to [-87, 88], so the result
// is never 0, inf or denormal.  Range reduction x = k*ln2 + r, |r| <= 0.3466,
// degree-7 Taylor polynomial (truncation error below 1e-8 relative).
QD_DEV float qd_exp(float x) {
  x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
  const float t = x * 1.44269504088896341f;
  const int k = static_cast<int>(t + (t < 0.0f ? -0.5f : 0.5f));
  const float kf = static_cast<float>(k);
  float r = x - kf * 0.693145751953125f;
  r -= kf * 1.42860682030941723212e-6f;
  float p = 1.0f / 5040.0f;
  p = p * r + 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
  float scale;
  __builtin_memcpy(&scale, &bits, sizeof(scale));
  return p * scale;
}

// ---------------------------------------------------------------------------
// Q4_0 mat-vec, y = W x.  Same scheme as q40/q40mv.hip k10 (R rows per wave
// share the x loads; each lane takes one aligned quant dword = 8 weights; the
// -8 zero point is folded into 8*sum(x)).
//   scales: n * k/32 fp16 values, row-major.
//   quants: n * k/8 dwords, row-major; dword s of a block = ggml bytes 4s..4s+3
//           of qs[] (low nibbles = weights 4s..4s+3, high = 16+4s..16+4s+3).
//   x4:     k floats, 16-byte aligned.   Requires k % 32 == 0.
// Grid: (n + R - 1) / R workgroups of 64.  Tail slots clamp to row n-1 (valid
// loads, result discarded), so any n is correct and the loop stays one block.
template <int R>
QD_KERNEL qd_matvec_q40(const uint16_t* __restrict__ scales,
                        const uint32_t* __restrict__ quants,
                        const float4* __restrict__ x4,
                        float* __restrict__ y, int n, int k) {
  QD_SHARED float partial[R][QD_WAVE];
  const int lane = static_cast<int>(qd_item());
  const int row0 = static_cast<int>(qd_group()) * R;
  const int blocks = k / 32, tasks = k / 8;
  const uint32_t* qrow[R];
  const uint16_t* srow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = row0 + r < n ? row0 + r : n - 1;
    qrow[r] = quants + static_cast<size_t>(row) * tasks;
    srow[r] = scales + static_cast<size_t>(row) * blocks;
  }
  float sum[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r] = 0.0f;
  for (int t = lane; t < tasks; t += QD_WAVE) {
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
      sum[r] += qd_half(sbits[r]) * (acc - xsum8);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) partial[r][lane] = sum[r];
  QD_BARRIER();
  for (int offset = QD_WAVE / 2; offset > 0; offset >>= 1) {
    if (lane < offset) {
#pragma unroll
      for (int r = 0; r < R; ++r) partial[r][lane] += partial[r][lane + offset];
    }
    QD_BARRIER();
  }
  if (lane < R && row0 + lane < n) y[row0 + lane] = partial[lane][0];
}

// ---------------------------------------------------------------------------
// Dense fp16 mat-vec, y = W x, for matrices whose GGUF type is not Q4_0 (the
// host dequantizes them to fp16 at load).  w4: n rows of k/8 uint4, each uint4
// = 8 fp16 weights in order.  Requires k % 8 == 0.  Same grid/tail rule as
// qd_matvec_q40.
template <int R>
QD_KERNEL qd_matvec_f16(const uint4* __restrict__ w4,
                        const float4* __restrict__ x4,
                        float* __restrict__ y, int n, int k) {
  QD_SHARED float partial[R][QD_WAVE];
  const int lane = static_cast<int>(qd_item());
  const int row0 = static_cast<int>(qd_group()) * R;
  const int tasks = k / 8;
  const uint4* wrow[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int row = row0 + r < n ? row0 + r : n - 1;
    wrow[r] = w4 + static_cast<size_t>(row) * tasks;
  }
  float sum[R];
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r] = 0.0f;
  for (int t = lane; t < tasks; t += QD_WAVE) {
    uint4 q[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q[r] = wrow[r][t];
    const float4 xa = x4[t * 2];
    const float4 xb = x4[t * 2 + 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float acc = qd_half(q[r].x & 0xffffu) * xa.x;
      acc += qd_half(q[r].x >> 16) * xa.y;
      acc += qd_half(q[r].y & 0xffffu) * xa.z;
      acc += qd_half(q[r].y >> 16) * xa.w;
      acc += qd_half(q[r].z & 0xffffu) * xb.x;
      acc += qd_half(q[r].z >> 16) * xb.y;
      acc += qd_half(q[r].w & 0xffffu) * xb.z;
      acc += qd_half(q[r].w >> 16) * xb.w;
      sum[r] += acc;
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) partial[r][lane] = sum[r];
  QD_BARRIER();
  for (int offset = QD_WAVE / 2; offset > 0; offset >>= 1) {
    if (lane < offset) {
#pragma unroll
      for (int r = 0; r < R; ++r) partial[r][lane] += partial[r][lane + offset];
    }
    QD_BARRIER();
  }
  if (lane < R && row0 + lane < n) y[row0 + lane] = partial[lane][0];
}

// ---------------------------------------------------------------------------
// RMSNorm with gain: y[i] = x[i] * g[i] / sqrt(mean(x^2) + eps).
// Grid: 1 workgroup of 256.  x and y must be different buffers.
QD_KERNEL qd_rmsnorm(const float* __restrict__ x, const float* __restrict__ g,
                     float* __restrict__ y, int n, float eps) {
  QD_SHARED float red[256];
  const int tid = static_cast<int>(qd_item());
  float s = 0.0f;
  for (int i = tid; i < n; i += 256) { const float v = x[i]; s += v * v; }
  red[tid] = s;
  QD_BARRIER();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (tid < offset) red[tid] += red[tid + offset];
    QD_BARRIER();
  }
  const float scale = 1.0f / qd_sqrt(red[0] / static_cast<float>(n) + eps);
  for (int i = tid; i < n; i += 256) y[i] = x[i] * scale * g[i];
}

// ---------------------------------------------------------------------------
// Per-head RMSNorm (gain g[head_dim], shared by all heads) followed by NeoX
// RoPE: element p pairs with p + head_dim/2.  cs = this position's table,
// cs[p] = cos(theta_p), cs[head_dim/2 + p] = sin(theta_p) (two separate runs,
// so each lane does single-dword loads only).
// Grid: one workgroup of 64 per head.  x and out must be different buffers;
// for K, `out` is the layer's KV-cache slot for this position (the append).
QD_KERNEL qd_headnorm_rope(const float* __restrict__ x, const float* __restrict__ g,
                           const float* __restrict__ cs, float* __restrict__ out,
                           int head_dim, float eps) {
  QD_SHARED float red[QD_WAVE];
  const int lane = static_cast<int>(qd_item());
  const int head = static_cast<int>(qd_group());
  const int half = head_dim / 2;
  const float* xh = x + static_cast<size_t>(head) * head_dim;
  float* oh = out + static_cast<size_t>(head) * head_dim;
  float s = 0.0f;
  for (int p = lane; p < half; p += QD_WAVE) {
    const float a = xh[p], b = xh[p + half];
    s += a * a + b * b;
  }
  red[lane] = s;
  QD_BARRIER();
  for (int offset = QD_WAVE / 2; offset > 0; offset >>= 1) {
    if (lane < offset) red[lane] += red[lane + offset];
    QD_BARRIER();
  }
  const float scale = 1.0f / qd_sqrt(red[0] / static_cast<float>(head_dim) + eps);
  for (int p = lane; p < half; p += QD_WAVE) {
    const float a = xh[p] * scale * g[p];
    const float b = xh[p + half] * scale * g[p + half];
    const float c = cs[p], sn = cs[half + p];
    oh[p] = a * c - b * sn;
    oh[p + half] = a * sn + b * c;
  }
}

// ---------------------------------------------------------------------------
// Single-query grouped-query attention for one new token.
//   q4:  n_head * head_dim floats (normed + rotated query), 16-byte aligned.
//   kc4: K cache, T positions * kv_dim floats (kv_dim = n_head_kv * head_dim).
//   vc:  V cache, same shape.
//   out: n_head * head_dim floats.
// Grid: one workgroup of 256 per query head; KV group = head / gqa.
// Requires 1 <= T <= QD_MAX_CTX and head_dim % 4 == 0.
// Steps: score[p] = scale * q.k[p] (one thread per position, scores kept in
// LDS); LDS max; w[p] = exp(score - max); LDS sum; out[j] = sum_p w[p]*v[p][j] / sum.
// Only 32-bit LDS accesses are used on purpose.
QD_KERNEL qd_attn(const float4* __restrict__ q4, const float4* __restrict__ kc4,
                  const float* __restrict__ vc, float* __restrict__ out,
                  int T, int head_dim, int kv_dim, int gqa, float scale) {
  QD_SHARED float sc[QD_MAX_CTX];
  QD_SHARED float red_max[256];
  QD_SHARED float red_sum[256];
  const int tid = static_cast<int>(qd_item());
  const int head = static_cast<int>(qd_group());
  const int group = head / gqa;
  const int hd4 = head_dim / 4;

  const float4* qh = q4 + static_cast<size_t>(head) * hd4;
  float m = -3.0e38f;
  for (int p = tid; p < T; p += 256) {
    const float4* kp = kc4 + static_cast<size_t>(p) * (kv_dim / 4) + static_cast<size_t>(group) * hd4;
    float d = 0.0f;
    for (int j = 0; j < hd4; ++j) {
      const float4 a = qh[j];
      const float4 b = kp[j];
      d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    d *= scale;
    sc[p] = d;
    m = d > m ? d : m;
  }
  red_max[tid] = m;
  QD_BARRIER();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (tid < offset) {
      const float other = red_max[tid + offset];
      if (other > red_max[tid]) red_max[tid] = other;
    }
    QD_BARRIER();
  }
  m = red_max[0];

  float s = 0.0f;
  for (int p = tid; p < T; p += 256) {
    const float w = qd_exp(sc[p] - m);
    sc[p] = w;
    s += w;
  }
  red_sum[tid] = s;
  QD_BARRIER();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (tid < offset) red_sum[tid] += red_sum[tid + offset];
    QD_BARRIER();
  }
  const float inv = 1.0f / red_sum[0];

  for (int j = tid; j < head_dim; j += 256) {
    const float* vp = vc + static_cast<size_t>(group) * head_dim + j;
    float acc = 0.0f;
    // Not unrolled on purpose: unrolling merges the sc[] reads into 64-bit LDS
    // reads, which have never run on this console.
#pragma clang loop unroll(disable)
    for (int p = 0; p < T; ++p) acc += sc[p] * vp[static_cast<size_t>(p) * kv_dim];
    out[static_cast<size_t>(head) * head_dim + j] = acc * inv;
  }
}

// ---------------------------------------------------------------------------
// SwiGLU inner step: y[i] = silu(gate[i]) * up[i], silu(v) = v / (1 + exp(-v)).
// Grid: ceil(n / 64) workgroups of 64.
QD_KERNEL qd_silu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                      float* __restrict__ y, int n) {
  const int i = static_cast<int>(qd_group()) * QD_WAVE + static_cast<int>(qd_item());
  if (i < n) {
    const float v = gate[i];
    y[i] = v / (1.0f + qd_exp(-v)) * up[i];
  }
}

// Residual: y[i] += x[i].  Grid: ceil(n / 64) workgroups of 64.
QD_KERNEL qd_add(float* __restrict__ y, const float* __restrict__ x, int n) {
  const int i = static_cast<int>(qd_group()) * QD_WAVE + static_cast<int>(qd_item());
  if (i < n) y[i] += x[i];
}

// ---------------------------------------------------------------------------
// Greedy pick: out_index[0] = lowest index of the maximum of x[0..n), or -1 if
// no element compares greater than -3e38 (all NaN).  out_value[0] = that
// maximum.  Grid: 1 workgroup of 256.
QD_KERNEL qd_argmax(const float* __restrict__ x, int n, int* __restrict__ out_index,
                    float* __restrict__ out_value) {
  QD_SHARED float best_v[256];
  QD_SHARED int best_i[256];
  const int tid = static_cast<int>(qd_item());
  float bv = -3.0e38f;
  int bi = -1;
  for (int i = tid; i < n; i += 256) {
    const float v = x[i];
    if (v > bv) { bv = v; bi = i; }
  }
  best_v[tid] = bv;
  best_i[tid] = bi;
  QD_BARRIER();
  for (int offset = 128; offset > 0; offset >>= 1) {
    if (tid < offset) {
      const float v1 = best_v[tid], v2 = best_v[tid + offset];
      const int i1 = best_i[tid], i2 = best_i[tid + offset];
      if (i2 >= 0 && (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1))) {
        best_v[tid] = v2;
        best_i[tid] = i2;
      }
    }
    QD_BARRIER();
  }
  if (tid == 0) {
    out_index[0] = best_i[0];
    out_value[0] = best_v[0];
  }
}

// Empty kernel for launch-overhead and PM4 ring tests: one store per workgroup.
QD_KERNEL qd_nop(int* __restrict__ out, int value) {
  if (qd_item() == 0) out[qd_group()] = value;
}
