// Device-code portability layer for qdec.
//
// Two builds share qdec_kernels.hip:
//   * HIP (default): real gfx701 kernels, launched with kernel<<<grid, block>>>.
//   * QDEC_EMU: plain host C++.  Every workgroup runs as `block` fibers on the
//     CPU; __syncthreads() switches fibers, so LDS reductions and barrier
//     placement behave as on the GPU (all lanes reach barrier i before any lane
//     passes it).  This is how the kernels are checked without a GPU.  It says
//     nothing about FLAT, alignment, scratch or softaql: those are GPU-only.
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef QDEC_EMU
#include <hip/hip_runtime.h>

#define QD_DEV __device__ __forceinline__
#define QD_KERNEL __global__ void
#define QD_SHARED __shared__
#define QD_BARRIER() __syncthreads()

QD_DEV unsigned qd_item() {
#if __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_workitem_id_x();
#else
  return 0;
#endif
}
QD_DEV unsigned qd_group() {
#if __HIP_DEVICE_COMPILE__
  return __builtin_amdgcn_workgroup_id_x();
#else
  return 0;
#endif
}
QD_DEV float qd_sqrt(float v) { return __builtin_sqrtf(v); }

#else  // QDEC_EMU ----------------------------------------------------------

#include <ucontext.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };

#define QD_DEV static inline
#define QD_KERNEL void
#define QD_SHARED static thread_local
#define QD_BARRIER() ::qd_emu::barrier()

namespace qd_emu {

constexpr size_t kStack = 64 * 1024;

struct Worker {
  ucontext_t sched;
  std::vector<ucontext_t> fiber;
  std::vector<char> stacks;
  std::vector<unsigned char> done;
  const std::function<void()>* body = nullptr;
  unsigned item = 0, group = 0;
};
inline thread_local Worker t_worker;

inline void barrier() {
  Worker& w = t_worker;
  swapcontext(&w.fiber[w.item], &w.sched);
}
inline void fiber_entry() {
  Worker& w = t_worker;
  (*w.body)();
  t_worker.done[t_worker.item] = 1;
  // uc_link returns to the scheduler.
}

inline void run_group(unsigned group, unsigned block, const std::function<void()>& body) {
  Worker& w = t_worker;
  if (w.fiber.size() < block) {
    w.fiber.resize(block);
    w.stacks.resize(static_cast<size_t>(block) * kStack);
    w.done.resize(block);
  }
  w.body = &body;
  w.group = group;
  for (unsigned i = 0; i < block; ++i) {
    w.done[i] = 0;
    getcontext(&w.fiber[i]);
    w.fiber[i].uc_stack.ss_sp = w.stacks.data() + static_cast<size_t>(i) * kStack;
    w.fiber[i].uc_stack.ss_size = kStack;
    w.fiber[i].uc_link = &w.sched;
    makecontext(&w.fiber[i], fiber_entry, 0);
  }
  for (;;) {
    unsigned finished = 0;
    for (unsigned i = 0; i < block; ++i) {
      w.item = i;
      swapcontext(&w.sched, &w.fiber[i]);
      finished += w.done[i];
    }
    if (finished == block) break;
    if (finished != 0) {
      // On the GPU this is a wave waiting forever at s_barrier.
      std::fprintf(stderr, "qd_emu: non-uniform barrier count in workgroup %u (%u of %u lanes finished)\n",
                   group, finished, block);
      std::abort();
    }
  }
}

inline unsigned& thread_count() {
  static unsigned n = std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4;
  return n;
}

// 1-D grid of `grid` workgroups with `block` work-items each.
inline void launch(unsigned grid, unsigned block, const std::function<void()>& body) {
  unsigned nthreads = thread_count();
  if (grid < 8 || nthreads <= 1) {
    for (unsigned g = 0; g < grid; ++g) run_group(g, block, body);
    return;
  }
  if (nthreads > grid) nthreads = grid;
  std::vector<std::thread> threads;
  for (unsigned t = 0; t < nthreads; ++t) {
    threads.emplace_back([=, &body] {
      for (unsigned g = t; g < grid; g += nthreads) run_group(g, block, body);
    });
  }
  for (auto& th : threads) th.join();
}

}  // namespace qd_emu

QD_DEV unsigned qd_item() { return qd_emu::t_worker.item; }
QD_DEV unsigned qd_group() { return qd_emu::t_worker.group; }
QD_DEV float qd_sqrt(float v) { return std::sqrt(v); }

#endif  // QDEC_EMU
