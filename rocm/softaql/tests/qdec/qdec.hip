// qdec: minimal greedy decoder for Qwen3 (arch "qwen3") GGUF files on gfx701.
// Phase 1 = correctness.  Batch 1, context <= 1024, no tokenizer (token ids in,
// token ids out).  See README.md.
//
// One source, two builds:
//   HIP build  (build.sh):      GPU path = real kernels through HIP/softaql.
//   QDEC_EMU   (build-emu.sh):  GPU path = the same kernels run on the CPU.
// Both builds contain the plain C++ fp32 reference (--cpu) and --check.
#include "qdec_kernels.hip"

#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// ===========================================================================
// Small utilities
// ===========================================================================

[[noreturn]] void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "qdec: ERROR: ");
  std::vfprintf(stderr, fmt, ap);
  std::fprintf(stderr, "\n");
  va_end(ap);
  std::fflush(nullptr);
  std::_Exit(1);
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

unsigned g_threads = 0;

// Run fn(begin, end) over [0, n) on g_threads threads.
void parallel_for(int n, const std::function<void(int, int)>& fn) {
  const unsigned nt = std::min<unsigned>(g_threads, n > 0 ? static_cast<unsigned>(n) : 1u);
  if (nt <= 1) { fn(0, n); return; }
  std::vector<std::thread> threads;
  for (unsigned t = 0; t < nt; ++t) {
    const int b = static_cast<int>(static_cast<int64_t>(n) * t / nt);
    const int e = static_cast<int>(static_cast<int64_t>(n) * (t + 1) / nt);
    threads.emplace_back([&fn, b, e] { fn(b, e); });
  }
  for (auto& th : threads) th.join();
}

struct Rng {
  uint32_t state;
  explicit Rng(uint32_t seed) : state(seed ? seed : 1u) {}
  uint32_t next() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
  float uniform() { return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
  float signed_unit() { return 2.0f * uniform() - 1.0f; }
};

// ===========================================================================
// Watchdog: a stuck dispatch must not hang the process silently.  The outer
// `timeout` in run.sh is the hard limit; this one says where it stopped.
// ===========================================================================

std::atomic<int64_t> g_progress_ms{0};
std::atomic<const char*> g_stage{"start"};
std::atomic<int> g_stage_layer{-1};
std::atomic<uint64_t> g_launches{0};

void progress(const char* stage, int layer = -1) {
  g_stage.store(stage, std::memory_order_relaxed);
  g_stage_layer.store(layer, std::memory_order_relaxed);
  g_progress_ms.store(static_cast<int64_t>(now_ms()), std::memory_order_relaxed);
}

void start_watchdog(int seconds) {
  if (seconds <= 0) return;
  progress("start");
  std::thread([seconds] {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const int64_t idle = static_cast<int64_t>(now_ms()) - g_progress_ms.load(std::memory_order_relaxed);
      if (idle > static_cast<int64_t>(seconds) * 1000) {
        std::fprintf(stderr,
                     "qdec: WATCHDOG: no progress for %d s; last stage \"%s\" layer %d, %" PRIu64
                     " launches so far. Exiting with code 124.\n",
                     seconds, g_stage.load(), g_stage_layer.load(), g_launches.load());
        std::fflush(nullptr);
        std::_Exit(124);
      }
    }
  }).detach();
}

// ===========================================================================
// Device layer: HIP, or the CPU emulation of it
// ===========================================================================

#ifdef QDEC_EMU
const char* backend_name() { return "emu (kernels on CPU fibers; NOT a GPU run)"; }
void* dev_alloc(size_t bytes) {
  void* p = nullptr;
  if (posix_memalign(&p, 4096, (bytes + 4095) / 4096 * 4096) != 0) die("host allocation of %zu bytes failed", bytes);
  return p;
}
void dev_free(void* p) { std::free(p); }
void dev_h2d(void* dst, const void* src, size_t bytes) { std::memcpy(dst, src, bytes); }
void dev_d2h(void* dst, const void* src, size_t bytes) { std::memcpy(dst, src, bytes); }
void dev_sync() {}
#define QD_LAUNCH(grid, block, kern, ...)                                         \
  do {                                                                            \
    g_launches.fetch_add(1, std::memory_order_relaxed);                           \
    progress(#kern, g_stage_layer.load(std::memory_order_relaxed));               \
    qd_emu::launch(static_cast<unsigned>(grid), static_cast<unsigned>(block),     \
                   [&] { kern(__VA_ARGS__); });                                   \
  } while (0)
#else
const char* backend_name() { return "hip"; }
void hip_check(hipError_t error, const char* call) {
  if (error != hipSuccess)
    die("%s failed: %s (%d); last stage \"%s\" layer %d", call, hipGetErrorString(error),
        static_cast<int>(error), g_stage.load(), g_stage_layer.load());
}
#define HIP_CHECK(call) hip_check((call), #call)
void* dev_alloc(size_t bytes) {
  void* p = nullptr;
  HIP_CHECK(hipMalloc(&p, bytes));
  return p;
}
void dev_free(void* p) { HIP_CHECK(hipFree(p)); }
void dev_h2d(void* dst, const void* src, size_t bytes) { HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice)); }
void dev_d2h(void* dst, const void* src, size_t bytes) { HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost)); }
void dev_sync() {
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipGetLastError());
}
#define QD_LAUNCH(grid, block, kern, ...)                                         \
  do {                                                                            \
    g_launches.fetch_add(1, std::memory_order_relaxed);                           \
    progress(#kern, g_stage_layer.load(std::memory_order_relaxed));               \
    kern<<<static_cast<unsigned>(grid), static_cast<unsigned>(block)>>>(__VA_ARGS__); \
  } while (0)
#endif

// Bump allocator over a few large device allocations (few KFD buffer objects
// instead of one per tensor).  Every block is 256-byte aligned.
struct Arena {
  size_t slab_bytes = 256u << 20;
  std::vector<void*> slabs;
  char* cur = nullptr;
  size_t left = 0;
  size_t total = 0;

  void* alloc(size_t bytes) {
    bytes = (bytes + 255) / 256 * 256;
    if (bytes > left) {
      const size_t size = std::max(slab_bytes, bytes);
      progress("device allocation");
      cur = static_cast<char*>(dev_alloc(size));
      slabs.push_back(cur);
      left = size;
      total += size;
    }
    void* p = cur;
    cur += bytes;
    left -= bytes;
    return p;
  }
  template <class T> T* alloc_n(size_t count) { return static_cast<T*>(alloc(count * sizeof(T))); }
  void release() {
    for (void* p : slabs) dev_free(p);
    slabs.clear();
    cur = nullptr;
    left = 0;
  }
};

// ===========================================================================
// Model
// ===========================================================================

enum DevKind { kDevNone = 0, kDevQ40 = 1, kDevF16 = 2 };

struct Mat {
  std::string name;
  int n = 0, k = 0;            // y[n] = W[n][k] x[k]
  uint32_t type = 0;
  const uint8_t* data = nullptr;
  size_t row_bytes = 0;
  std::vector<uint8_t> owned;  // synthetic or requantized weights
  DevKind dev = kDevNone;
  uint16_t* d_scales = nullptr;
  uint32_t* d_quants = nullptr;
  uint4* d_f16 = nullptr;
  const uint8_t* row(int r) const { return data + static_cast<size_t>(r) * row_bytes; }
};

struct Vec {
  std::string name;
  std::vector<float> v;
  float* d = nullptr;
};

struct Layer {
  Vec attn_norm, q_norm, k_norm, ffn_norm;
  Mat wq, wk, wv, wo, gate, up, down;
};

struct Model {
  std::string arch;
  int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0;
  int kv_dim = 0, q_dim = 0;
  float eps = 1e-6f, freq_base = 10000.0f;
  int eos = -1;
  Mat tok_embd;
  Mat output;            // only used when the file has a separate output.weight
  bool tied = true;
  Vec output_norm;
  std::vector<Layer> layers;
  const Mat& head() const { return tied ? tok_embd : output; }
  Mat& head() { return tied ? tok_embd : output; }
};

double kv_num(const gguf::File& f, const std::string& key, bool required, double fallback = 0.0) {
  const gguf::Value* v = f.find(key);
  if (!v || v->type == 8 || v->type == 9) {
    if (required) die("GGUF metadata key missing: %s", key.c_str());
    return fallback;
  }
  return v->num;
}

std::string shape_string(const gguf::Tensor& t) {
  std::string s = "[";
  for (size_t i = 0; i < t.dims.size(); ++i) s += (i ? ", " : "") + std::to_string(t.dims[i]);
  return s + "]";
}

void print_tensor_table(const gguf::File& f, bool full) {
  std::map<std::string, int> by_type;
  std::map<std::string, std::map<std::string, int>> by_role;   // role -> type -> count
  std::map<std::string, std::string> role_shape;
  for (const gguf::Tensor& t : f.tensors) {
    const char* type = gguf::type_info(t.type).name;
    by_type[type]++;
    std::string role = t.name;
    if (role.rfind("blk.", 0) == 0) {
      const size_t dot = role.find('.', 4);
      if (dot != std::string::npos) role = "blk.*" + role.substr(dot);
    }
    by_role[role][type]++;
    role_shape[role] = shape_string(t);
    if (full) std::printf("tensor %-40s %-5s %s\n", t.name.c_str(), type, shape_string(t).c_str());
  }
  std::printf("tensor types by role (shape = [row length K, rows N]):\n");
  for (const auto& role : by_role) {
    std::string types;
    for (const auto& tc : role.second) types += (types.empty() ? "" : ", ") + tc.first + " x" + std::to_string(tc.second);
    std::printf("  %-34s %-22s %s\n", role.first.c_str(), types.c_str(), role_shape[role.first].c_str());
  }
  std::string totals;
  for (const auto& tc : by_type) totals += (totals.empty() ? "" : ", ") + tc.first + " x" + std::to_string(tc.second);
  std::printf("tensor type totals: %s (%zu tensors)\n", totals.c_str(), f.tensors.size());
}

struct LoadOptions {
  bool requant_q40 = false;
  bool allow_unused = false;
  bool force_arch = false;
};

Mat bind_mat(const gguf::File& f, const std::string& name, int k, int n, std::vector<std::string>& used) {
  const gguf::Tensor* t = f.tensor(name);
  if (!t) die("tensor missing: %s", name.c_str());
  const gguf::TypeInfo ti = gguf::type_info(t->type);
  if (t->dims.size() != 2 || static_cast<int64_t>(t->dims[0]) != k || static_cast<int64_t>(t->dims[1]) != n)
    die("tensor %s has shape %s, expected [%d, %d]", name.c_str(), shape_string(*t).c_str(), k, n);
  if (!ti.dequant) die("tensor %s has type %s, which qdec cannot read", name.c_str(), ti.name);
  Mat m;
  m.name = name;
  m.n = n;
  m.k = k;
  m.type = t->type;
  m.data = t->data;
  m.row_bytes = static_cast<size_t>(k) / ti.block_weights * ti.block_bytes;
  used.push_back(name);
  return m;
}

Vec bind_vec(const gguf::File& f, const std::string& name, int n, std::vector<std::string>& used) {
  const gguf::Tensor* t = f.tensor(name);
  if (!t) die("tensor missing: %s", name.c_str());
  if (t->dims.size() != 1 || static_cast<int64_t>(t->dims[0]) != n)
    die("tensor %s has shape %s, expected [%d]", name.c_str(), shape_string(*t).c_str(), n);
  if (!gguf::type_info(t->type).dequant) die("tensor %s has an unsupported type", name.c_str());
  Vec v;
  v.name = name;
  v.v.resize(n);
  gguf::dequant_row(t->type, t->data, v.v.data(), n);
  used.push_back(name);
  return v;
}

// Replace a non-Q4_0 matrix by ggml's reference Q4_0 quantization of it (lossy).
void requantize_q40(Mat& m) {
  if (m.type == gguf::Q4_0) return;
  if (m.k % 32) die("%s: cannot requantize, K=%d is not a multiple of 32", m.name.c_str(), m.k);
  const size_t row_bytes = static_cast<size_t>(m.k) / 32 * 18;
  std::vector<uint8_t> out(static_cast<size_t>(m.n) * row_bytes);
  parallel_for(m.n, [&](int b, int e) {
    std::vector<float> row(m.k);
    for (int r = b; r < e; ++r) {
      gguf::dequant_row(m.type, m.row(r), row.data(), m.k);
      gguf::quantize_row_q4_0(row.data(), out.data() + static_cast<size_t>(r) * row_bytes, m.k);
    }
  });
  m.owned.swap(out);
  m.data = m.owned.data();
  m.row_bytes = row_bytes;
  m.type = gguf::Q4_0;
}

void load_model(const gguf::File& f, const LoadOptions& opt, Model& m) {
  const gguf::Value* arch = f.find("general.architecture");
  if (!arch || arch->type != 8) die("general.architecture missing");
  m.arch = arch->str;
  if (m.arch != "qwen3" && !opt.force_arch)
    die("architecture is \"%s\"; qdec implements \"qwen3\" only (pre-norm RMSNorm, per-head QK-norm, NeoX RoPE, "
        "SwiGLU). --force-arch tries anyway and will be wrong for a different graph.", m.arch.c_str());
  const std::string a = m.arch + ".";
  m.n_layer = static_cast<int>(kv_num(f, a + "block_count", true));
  m.n_embd = static_cast<int>(kv_num(f, a + "embedding_length", true));
  m.n_ff = static_cast<int>(kv_num(f, a + "feed_forward_length", true));
  m.n_head = static_cast<int>(kv_num(f, a + "attention.head_count", true));
  m.n_head_kv = static_cast<int>(kv_num(f, a + "attention.head_count_kv", false, m.n_head));
  m.head_dim = static_cast<int>(kv_num(f, a + "attention.key_length", false, m.n_head ? m.n_embd / m.n_head : 0));
  const int value_length = static_cast<int>(kv_num(f, a + "attention.value_length", false, m.head_dim));
  m.eps = static_cast<float>(kv_num(f, a + "attention.layer_norm_rms_epsilon", true));
  m.freq_base = static_cast<float>(kv_num(f, a + "rope.freq_base", false, 10000.0));
  const int n_rot = static_cast<int>(kv_num(f, a + "rope.dimension_count", false, m.head_dim));
  const double freq_scale = kv_num(f, a + "rope.scaling.factor", false, 1.0);
  m.eos = static_cast<int>(kv_num(f, "tokenizer.ggml.eos_token_id", false, -1));

  if (m.n_layer <= 0 || m.n_embd <= 0 || m.n_head <= 0 || m.n_head_kv <= 0 || m.head_dim <= 0) die("bad hyperparameters");
  if (m.n_head % m.n_head_kv) die("n_head %d is not a multiple of n_head_kv %d", m.n_head, m.n_head_kv);
  if (value_length != m.head_dim) die("value_length %d != key_length %d is not supported", value_length, m.head_dim);
  if (n_rot != m.head_dim) die("rope.dimension_count %d != head_dim %d is not supported", n_rot, m.head_dim);
  if (freq_scale != 1.0 && freq_scale != 0.0) die("RoPE scaling (factor %g) is not supported", freq_scale);
  if (m.head_dim % 4) die("head_dim %d is not a multiple of 4", m.head_dim);
  if (m.n_embd % 32 || m.n_ff % 32) die("n_embd/n_ff must be multiples of 32");
  m.q_dim = m.n_head * m.head_dim;
  m.kv_dim = m.n_head_kv * m.head_dim;

  const gguf::Tensor* te = f.tensor("token_embd.weight");
  if (!te || te->dims.size() != 2) die("token_embd.weight missing or not 2-D");
  m.n_vocab = static_cast<int>(te->dims[1]);

  std::vector<std::string> used;
  m.tok_embd = bind_mat(f, "token_embd.weight", m.n_embd, m.n_vocab, used);
  m.tied = f.tensor("output.weight") == nullptr;
  if (!m.tied) m.output = bind_mat(f, "output.weight", m.n_embd, m.n_vocab, used);
  m.output_norm = bind_vec(f, "output_norm.weight", m.n_embd, used);
  m.layers.resize(m.n_layer);
  for (int i = 0; i < m.n_layer; ++i) {
    Layer& L = m.layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    L.attn_norm = bind_vec(f, p + "attn_norm.weight", m.n_embd, used);
    L.wq = bind_mat(f, p + "attn_q.weight", m.n_embd, m.q_dim, used);
    L.wk = bind_mat(f, p + "attn_k.weight", m.n_embd, m.kv_dim, used);
    L.wv = bind_mat(f, p + "attn_v.weight", m.n_embd, m.kv_dim, used);
    L.wo = bind_mat(f, p + "attn_output.weight", m.q_dim, m.n_embd, used);
    L.q_norm = bind_vec(f, p + "attn_q_norm.weight", m.head_dim, used);
    L.k_norm = bind_vec(f, p + "attn_k_norm.weight", m.head_dim, used);
    L.ffn_norm = bind_vec(f, p + "ffn_norm.weight", m.n_embd, used);
    L.gate = bind_mat(f, p + "ffn_gate.weight", m.n_embd, m.n_ff, used);
    L.up = bind_mat(f, p + "ffn_up.weight", m.n_embd, m.n_ff, used);
    L.down = bind_mat(f, p + "ffn_down.weight", m.n_ff, m.n_embd, used);
  }
  std::sort(used.begin(), used.end());
  int unused = 0;
  for (const gguf::Tensor& t : f.tensors) {
    if (!std::binary_search(used.begin(), used.end(), t.name)) {
      std::fprintf(stderr, "qdec: tensor not used by this decoder: %s %s %s\n", t.name.c_str(),
                   gguf::type_info(t.type).name, shape_string(t).c_str());
      ++unused;
    }
  }
  if (unused && !opt.allow_unused)
    die("%d tensors in the file are not part of the graph qdec implements (biases? extra heads?). "
        "Ignoring them would give wrong output; --allow-unused overrides.", unused);

  if (opt.requant_q40) {
    int count = 0;
    auto rq = [&](Mat& x) { progress("requant"); if (x.type != gguf::Q4_0) { requantize_q40(x); ++count; } };
    rq(m.tok_embd);
    if (!m.tied) rq(m.output);
    for (Layer& L : m.layers) { rq(L.wq); rq(L.wk); rq(L.wv); rq(L.wo); rq(L.gate); rq(L.up); rq(L.down); }
    std::printf("requant: %d matrices re-quantized to Q4_0 (LOSSY: output will differ from llama.cpp on this file)\n", count);
  }

  std::printf("model: arch=%s n_layer=%d n_embd=%d n_ff=%d n_head=%d n_head_kv=%d head_dim=%d n_vocab=%d\n",
              m.arch.c_str(), m.n_layer, m.n_embd, m.n_ff, m.n_head, m.n_head_kv, m.head_dim, m.n_vocab);
  std::printf("model: rms_eps=%g rope_freq_base=%g rope=neox eos=%d output=%s (%s)\n", m.eps, m.freq_base, m.eos,
              m.tied ? "tied to token_embd.weight" : "separate output.weight",
              gguf::type_info(m.head().type).name);
}

// RoPE table as ggml builds it: theta_0 = pos, theta_{i+1} = theta_i * base^(-2/n_dims),
// all in fp32.  Row layout: cos[half] then sin[half].
std::vector<float> make_rope_table(const Model& m, int ctx) {
  const int half = m.head_dim / 2;
  std::vector<float> table(static_cast<size_t>(ctx) * m.head_dim);
  const float theta_scale = std::pow(m.freq_base, -2.0f / static_cast<float>(m.head_dim));
  for (int pos = 0; pos < ctx; ++pos) {
    float theta = static_cast<float>(pos);
    float* row = table.data() + static_cast<size_t>(pos) * m.head_dim;
    for (int i = 0; i < half; ++i) {
      row[i] = std::cos(theta);
      row[half + i] = std::sin(theta);
      theta *= theta_scale;
    }
  }
  return table;
}

void embed_token(const Model& m, int token, float* out) {
  if (token < 0 || token >= m.n_vocab) die("token id %d outside vocabulary [0, %d)", token, m.n_vocab);
  gguf::dequant_row(m.tok_embd.type, m.tok_embd.row(token), out, m.n_embd);
}

// ===========================================================================
// CPU reference (fp32)
// ===========================================================================

float dot8(const float* a, const float* b, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int l = 0; l < 8; ++l) acc[l] += a[i + l] * b[i + l];
  float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

float q40_row_dot(const uint8_t* row, const float* x, int k) {
  float sum = 0.0f;
  for (int b = 0; b < k / 32; ++b, row += 18, x += 32) {
    const float d = gguf::half_to_float(gguf::rd16(row));
    float w[32];
    for (int j = 0; j < 16; ++j) {
      w[j] = static_cast<float>((row[2 + j] & 15) - 8);
      w[j + 16] = static_cast<float>((row[2 + j] >> 4) - 8);
    }
    sum += d * dot8(w, x, 32);
  }
  return sum;
}

// The GPU holds non-Q4_0 matrices as fp16.  --check sets this so the CPU uses
// the same rounded weights and the comparison measures the kernels, not the
// fp16 rounding (about 1e-3 relative on its own).  --cpu leaves it off and
// uses the exact dequantized values, as llama.cpp does.
bool g_cpu_round_f16 = false;

void cpu_matvec(const Mat& m, const float* x, float* y) {
  parallel_for(m.n, [&](int b, int e) {
    if (m.type == gguf::Q4_0) {
      for (int r = b; r < e; ++r) y[r] = q40_row_dot(m.row(r), x, m.k);
    } else {
      std::vector<float> row(m.k);
      for (int r = b; r < e; ++r) {
        gguf::dequant_row(m.type, m.row(r), row.data(), m.k);
        if (g_cpu_round_f16)
          for (int i = 0; i < m.k; ++i) row[i] = gguf::half_to_float(gguf::float_to_half(row[i]));
        y[r] = dot8(row.data(), x, m.k);
      }
    }
  });
}

void cpu_rmsnorm(const float* x, const float* g, float* y, int n, float eps) {
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += x[i] * x[i];
  const float scale = 1.0f / std::sqrt(s / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * scale * g[i];
}

void cpu_headnorm_rope(const float* x, const float* g, const float* cs, float* out, int heads, int head_dim, float eps) {
  const int half = head_dim / 2;
  for (int h = 0; h < heads; ++h) {
    const float* xh = x + static_cast<size_t>(h) * head_dim;
    float* oh = out + static_cast<size_t>(h) * head_dim;
    float s = 0.0f;
    for (int i = 0; i < head_dim; ++i) s += xh[i] * xh[i];
    const float scale = 1.0f / std::sqrt(s / static_cast<float>(head_dim) + eps);
    for (int p = 0; p < half; ++p) {
      const float a = xh[p] * scale * g[p], b = xh[p + half] * scale * g[p + half];
      oh[p] = a * cs[p] - b * cs[half + p];
      oh[p + half] = a * cs[half + p] + b * cs[p];
    }
  }
}

void cpu_attn(const float* q, const float* kc, const float* vc, float* out, int T, int n_head, int head_dim,
              int kv_dim, int gqa, float scale) {
  parallel_for(n_head, [&](int hb, int he) {
    std::vector<float> w(T);
    for (int h = hb; h < he; ++h) {
      const int g = h / gqa;
      const float* qh = q + static_cast<size_t>(h) * head_dim;
      float m = -std::numeric_limits<float>::infinity();
      for (int p = 0; p < T; ++p) {
        w[p] = scale * dot8(qh, kc + static_cast<size_t>(p) * kv_dim + static_cast<size_t>(g) * head_dim, head_dim);
        m = std::max(m, w[p]);
      }
      float sum = 0.0f;
      for (int p = 0; p < T; ++p) { w[p] = std::exp(w[p] - m); sum += w[p]; }
      const float inv = 1.0f / sum;
      for (int j = 0; j < head_dim; ++j) {
        float acc = 0.0f;
        for (int p = 0; p < T; ++p) acc += w[p] * vc[static_cast<size_t>(p) * kv_dim + static_cast<size_t>(g) * head_dim + j];
        out[static_cast<size_t>(h) * head_dim + j] = acc * inv;
      }
    }
  });
}

void cpu_silu_mul(const float* gate, const float* up, float* y, int n) {
  for (int i = 0; i < n; ++i) y[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

int cpu_argmax(const float* x, int n) {
  int best = -1;
  float bv = -3.0e38f;
  for (int i = 0; i < n; ++i) if (x[i] > bv) { bv = x[i]; best = i; }
  return best;
}

// Intermediate results of one layer, in graph order.  --check compares each.
enum Op {
  OP_ATTN_NORM, OP_Q, OP_K, OP_V, OP_Q_ROPE, OP_K_ROPE, OP_ATTN, OP_ATTN_OUT, OP_RESID1,
  OP_FFN_NORM, OP_GATE, OP_UP, OP_SILU_MUL, OP_DOWN, OP_LAYER_OUT, OP_COUNT
};
const char* const kOpNames[OP_COUNT] = {
  "attn_norm", "q", "k", "v", "q_norm_rope", "k_norm_rope", "attention", "attn_output", "residual1",
  "ffn_norm", "ffn_gate", "ffn_up", "silu_mul", "ffn_down", "layer_out"};

struct Trace {
  std::vector<std::vector<float>> v;   // [layer * OP_COUNT + op]
  std::vector<float> final_norm;
  void init(int n_layer) { v.assign(static_cast<size_t>(n_layer) * OP_COUNT, {}); }
  std::vector<float>& at(int layer, int op) { return v[static_cast<size_t>(layer) * OP_COUNT + op]; }
};

struct CpuDecoder {
  const Model& m;
  int ctx;
  std::vector<float> rope;
  std::vector<std::vector<float>> kc, vc;
  std::vector<float> h, xn, q, k, qr, att, o, gate, up, act, down, logits;

  CpuDecoder(const Model& model, int context) : m(model), ctx(context) {
    rope = make_rope_table(m, ctx);
    kc.assign(m.n_layer, std::vector<float>(static_cast<size_t>(ctx) * m.kv_dim));
    vc.assign(m.n_layer, std::vector<float>(static_cast<size_t>(ctx) * m.kv_dim));
    h.resize(m.n_embd); xn.resize(m.n_embd); q.resize(m.q_dim); k.resize(m.kv_dim); qr.resize(m.q_dim);
    att.resize(m.q_dim); o.resize(m.n_embd); gate.resize(m.n_ff); up.resize(m.n_ff); act.resize(m.n_ff);
    down.resize(m.n_embd); logits.resize(m.n_vocab);
  }

  // Returns the greedy token when want_logits, else -1.
  int step(int token, int pos, bool want_logits, Trace* tr) {
    if (pos >= ctx) die("position %d exceeds context %d", pos, ctx);
    auto save = [&](int il, int op, const float* p, int n) { if (tr) tr->at(il, op).assign(p, p + n); };
    embed_token(m, token, h.data());
    const float* cs = rope.data() + static_cast<size_t>(pos) * m.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    for (int il = 0; il < m.n_layer; ++il) {
      progress("cpu layer", il);
      const Layer& L = m.layers[il];
      float* kslot = kc[il].data() + static_cast<size_t>(pos) * m.kv_dim;
      float* vslot = vc[il].data() + static_cast<size_t>(pos) * m.kv_dim;
      cpu_rmsnorm(h.data(), L.attn_norm.v.data(), xn.data(), m.n_embd, m.eps);   save(il, OP_ATTN_NORM, xn.data(), m.n_embd);
      cpu_matvec(L.wq, xn.data(), q.data());                                      save(il, OP_Q, q.data(), m.q_dim);
      cpu_matvec(L.wk, xn.data(), k.data());                                      save(il, OP_K, k.data(), m.kv_dim);
      cpu_matvec(L.wv, xn.data(), vslot);                                         save(il, OP_V, vslot, m.kv_dim);
      cpu_headnorm_rope(q.data(), L.q_norm.v.data(), cs, qr.data(), m.n_head, m.head_dim, m.eps);
      save(il, OP_Q_ROPE, qr.data(), m.q_dim);
      cpu_headnorm_rope(k.data(), L.k_norm.v.data(), cs, kslot, m.n_head_kv, m.head_dim, m.eps);
      save(il, OP_K_ROPE, kslot, m.kv_dim);
      cpu_attn(qr.data(), kc[il].data(), vc[il].data(), att.data(), pos + 1, m.n_head, m.head_dim, m.kv_dim,
               m.n_head / m.n_head_kv, scale);
      save(il, OP_ATTN, att.data(), m.q_dim);
      cpu_matvec(L.wo, att.data(), o.data());                                     save(il, OP_ATTN_OUT, o.data(), m.n_embd);
      for (int i = 0; i < m.n_embd; ++i) h[i] += o[i];
      save(il, OP_RESID1, h.data(), m.n_embd);
      cpu_rmsnorm(h.data(), L.ffn_norm.v.data(), xn.data(), m.n_embd, m.eps);     save(il, OP_FFN_NORM, xn.data(), m.n_embd);
      cpu_matvec(L.gate, xn.data(), gate.data());                                 save(il, OP_GATE, gate.data(), m.n_ff);
      cpu_matvec(L.up, xn.data(), up.data());                                     save(il, OP_UP, up.data(), m.n_ff);
      cpu_silu_mul(gate.data(), up.data(), act.data(), m.n_ff);                   save(il, OP_SILU_MUL, act.data(), m.n_ff);
      cpu_matvec(L.down, act.data(), down.data());                                save(il, OP_DOWN, down.data(), m.n_embd);
      for (int i = 0; i < m.n_embd; ++i) h[i] += down[i];
      save(il, OP_LAYER_OUT, h.data(), m.n_embd);
    }
    if (!want_logits) return -1;
    progress("cpu head");
    cpu_rmsnorm(h.data(), m.output_norm.v.data(), xn.data(), m.n_embd, m.eps);
    if (tr) tr->final_norm = xn;
    cpu_matvec(m.head(), xn.data(), logits.data());
    return cpu_argmax(logits.data(), m.n_vocab);
  }
};

// ===========================================================================
// --check bookkeeping
// ===========================================================================

struct Err {
  double max_abs = 0.0, max_rel = 0.0;
  bool bad = false;       // non-finite value seen
  void merge(const Err& o) { max_abs = std::max(max_abs, o.max_abs); max_rel = std::max(max_rel, o.max_rel); bad = bad || o.bad; }
};

// max_abs = max|got - ref|; max_rel = max_abs / max|ref| (error relative to the
// vector's largest element; per-element ratios are meaningless near zero).
Err compare_vec(const float* got, const float* ref, size_t n) {
  Err e;
  double ref_max = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { e.bad = true; continue; }
    e.max_abs = std::max(e.max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    ref_max = std::max(ref_max, std::fabs(static_cast<double>(ref[i])));
  }
  e.max_rel = e.max_abs / (ref_max > 0.0 ? ref_max : 1.0);
  if (e.bad) { e.max_abs = e.max_rel = std::numeric_limits<double>::infinity(); }
  return e;
}

struct Checker {
  Trace* trace = nullptr;
  int n_layer = 0;
  std::vector<Err> stats;       // [layer * OP_COUNT + op], worst over tokens
  Err final_norm, logits;
  std::vector<float> scratch;
  void init(int layers) { n_layer = layers; stats.assign(static_cast<size_t>(layers) * OP_COUNT, Err()); }
  void compare(int layer, int op, const float* dev, int n) {
    dev_sync();
    scratch.resize(n);
    dev_d2h(scratch.data(), dev, static_cast<size_t>(n) * sizeof(float));
    const std::vector<float>& ref = trace->at(layer, op);
    if (static_cast<int>(ref.size()) != n) die("check: trace size mismatch at layer %d op %s", layer, kOpNames[op]);
    stats[static_cast<size_t>(layer) * OP_COUNT + op].merge(compare_vec(scratch.data(), ref.data(), n));
  }
};

// ===========================================================================
// GPU decoder
// ===========================================================================

enum SyncMode { kSyncToken = 0, kSyncLayer = 1, kSyncLaunch = 2 };

struct DevStats { size_t q40_bytes = 0, f16_bytes = 0; int q40_count = 0, f16_count = 0; };

// Copy a matrix into device memory in the layout its kernel wants.
void upload_mat(Mat& m, Arena& arena, DevStats& stats) {
  if (m.dev != kDevNone) return;
  progress("upload");
  const size_t chunk_rows = std::max<size_t>(1, (32u << 20) / (static_cast<size_t>(m.k) * 2 + 64));
  if (m.type == gguf::Q4_0) {
    const size_t blocks = static_cast<size_t>(m.k) / 32;
    m.d_scales = arena.alloc_n<uint16_t>(static_cast<size_t>(m.n) * blocks);
    m.d_quants = arena.alloc_n<uint32_t>(static_cast<size_t>(m.n) * blocks * 4);
    std::vector<uint16_t> scales(chunk_rows * blocks);
    std::vector<uint32_t> quants(chunk_rows * blocks * 4);
    for (size_t r0 = 0; r0 < static_cast<size_t>(m.n); r0 += chunk_rows) {
      const size_t rows = std::min(chunk_rows, static_cast<size_t>(m.n) - r0);
      parallel_for(static_cast<int>(rows), [&](int b, int e) {
        for (int r = b; r < e; ++r) {
          const uint8_t* src = m.row(static_cast<int>(r0) + r);
          for (size_t ib = 0; ib < blocks; ++ib, src += 18) {
            scales[r * blocks + ib] = gguf::rd16(src);
            std::memcpy(&quants[(r * blocks + ib) * 4], src + 2, 16);   // little-endian: dword s = bytes 4s..4s+3
          }
        }
      });
      dev_h2d(m.d_scales + r0 * blocks, scales.data(), rows * blocks * sizeof(uint16_t));
      dev_h2d(m.d_quants + r0 * blocks * 4, quants.data(), rows * blocks * 4 * sizeof(uint32_t));
      progress("upload");
    }
    m.dev = kDevQ40;
    stats.q40_bytes += static_cast<size_t>(m.n) * blocks * 18;
    stats.q40_count++;
  } else {
    if (m.k % 8) die("%s: K=%d is not a multiple of 8 (fp16 kernel)", m.name.c_str(), m.k);
    const size_t tasks = static_cast<size_t>(m.k) / 8;
    m.d_f16 = arena.alloc_n<uint4>(static_cast<size_t>(m.n) * tasks);
    std::vector<uint16_t> halves(chunk_rows * m.k);
    for (size_t r0 = 0; r0 < static_cast<size_t>(m.n); r0 += chunk_rows) {
      const size_t rows = std::min(chunk_rows, static_cast<size_t>(m.n) - r0);
      parallel_for(static_cast<int>(rows), [&](int b, int e) {
        std::vector<float> row(m.k);
        for (int r = b; r < e; ++r) {
          gguf::dequant_row(m.type, m.row(static_cast<int>(r0) + r), row.data(), m.k);
          for (int i = 0; i < m.k; ++i) halves[static_cast<size_t>(r) * m.k + i] = gguf::float_to_half(row[i]);
        }
      });
      dev_h2d(reinterpret_cast<uint16_t*>(m.d_f16) + r0 * m.k, halves.data(), rows * m.k * sizeof(uint16_t));
      progress("upload");
    }
    m.dev = kDevF16;
    stats.f16_bytes += static_cast<size_t>(m.n) * m.k * 2;
    stats.f16_count++;
  }
}

void upload_vec(Vec& v, Arena& arena) {
  v.d = arena.alloc_n<float>(v.v.size());
  dev_h2d(v.d, v.v.data(), v.v.size() * sizeof(float));
}

void gpu_matvec(const Mat& m, const float* x, float* y) {
  if (m.dev == kDevQ40) {
    QD_LAUNCH((m.n + 3) / 4, QD_WAVE, qd_matvec_q40<4>, m.d_scales, m.d_quants,
              reinterpret_cast<const float4*>(x), y, m.n, m.k);
  } else if (m.dev == kDevF16) {
    QD_LAUNCH((m.n + 3) / 4, QD_WAVE, qd_matvec_f16<4>, m.d_f16, reinterpret_cast<const float4*>(x), y, m.n, m.k);
  } else {
    die("matrix %s was not uploaded", m.name.c_str());
  }
}

struct GpuDecoder {
  Model& m;
  int ctx;
  SyncMode sync_mode = kSyncLayer;
  Arena weights, work;
  DevStats stats;
  std::vector<float*> d_kc, d_vc;
  float *d_rope = nullptr, *d_h = nullptr, *d_xn = nullptr, *d_q = nullptr, *d_k = nullptr, *d_qr = nullptr,
        *d_att = nullptr, *d_o = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_down = nullptr,
        *d_logits = nullptr, *d_arg_v = nullptr;
  int* d_arg_i = nullptr;
  std::vector<float> h_host;
  uint64_t launches_last_step = 0;

  GpuDecoder(Model& model, int context, size_t slab_bytes) : m(model), ctx(context) {
    weights.slab_bytes = slab_bytes;
    work.slab_bytes = std::min<size_t>(slab_bytes, 64u << 20);
  }

  void setup() {
    if (ctx > QD_MAX_CTX) die("context %d exceeds the attention kernel's limit %d", ctx, QD_MAX_CTX);
    const double t0 = now_ms();
    for (Layer& L : m.layers) {
      upload_mat(L.wq, weights, stats); upload_mat(L.wk, weights, stats); upload_mat(L.wv, weights, stats);
      upload_mat(L.wo, weights, stats); upload_mat(L.gate, weights, stats); upload_mat(L.up, weights, stats);
      upload_mat(L.down, weights, stats);
      upload_vec(L.attn_norm, work); upload_vec(L.q_norm, work); upload_vec(L.k_norm, work); upload_vec(L.ffn_norm, work);
    }
    upload_mat(m.head(), weights, stats);
    upload_vec(m.output_norm, work);
    const std::vector<float> rope = make_rope_table(m, ctx);
    d_rope = work.alloc_n<float>(rope.size());
    dev_h2d(d_rope, rope.data(), rope.size() * sizeof(float));
    const size_t cache = static_cast<size_t>(ctx) * m.kv_dim;
    for (int i = 0; i < m.n_layer; ++i) {
      d_kc.push_back(work.alloc_n<float>(cache));
      d_vc.push_back(work.alloc_n<float>(cache));
    }
    d_h = work.alloc_n<float>(m.n_embd); d_xn = work.alloc_n<float>(m.n_embd);
    d_q = work.alloc_n<float>(m.q_dim); d_k = work.alloc_n<float>(m.kv_dim); d_qr = work.alloc_n<float>(m.q_dim);
    d_att = work.alloc_n<float>(m.q_dim); d_o = work.alloc_n<float>(m.n_embd);
    d_gate = work.alloc_n<float>(m.n_ff); d_up = work.alloc_n<float>(m.n_ff); d_act = work.alloc_n<float>(m.n_ff);
    d_down = work.alloc_n<float>(m.n_embd); d_logits = work.alloc_n<float>(m.n_vocab);
    d_arg_i = work.alloc_n<int>(64); d_arg_v = work.alloc_n<float>(64);
    h_host.resize(m.n_embd);
    dev_sync();
    std::printf("device: backend=%s weights: Q4_0 x%d %.1f MiB, fp16-dense x%d %.1f MiB; device memory: weights %.1f MiB "
                "in %zu slabs, work+KV(ctx %d) %.1f MiB in %zu slabs; load %.1f s\n",
                backend_name(), stats.q40_count, stats.q40_bytes / 1048576.0, stats.f16_count,
                stats.f16_bytes / 1048576.0, weights.total / 1048576.0, weights.slabs.size(), ctx,
                work.total / 1048576.0, work.slabs.size(), (now_ms() - t0) / 1000.0);
    if (stats.f16_count)
      std::printf("device: NOTE: %d matrices are not Q4_0 in this file and run through the slow fp16-dense kernel "
                  "(2 bytes per weight instead of 0.5625). --requant-q40 converts them (lossy).\n",
                  stats.f16_count);
  }

  void release() {
    dev_sync();
    work.release();
    weights.release();
  }

  // One token through the network.  Returns the greedy token when want_logits.
  int step(int token, int pos, bool want_logits, Checker* chk) {
    if (pos >= ctx) die("position %d exceeds context %d", pos, ctx);
    const uint64_t launches0 = g_launches.load();
    auto after = [&](int il, int op, const float* p, int n) {
      if (chk) chk->compare(il, op, p, n);
      else if (sync_mode == kSyncLaunch) dev_sync();
    };
    embed_token(m, token, h_host.data());
    dev_h2d(d_h, h_host.data(), static_cast<size_t>(m.n_embd) * sizeof(float));
    const float* cs = d_rope + static_cast<size_t>(pos) * m.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const int gqa = m.n_head / m.n_head_kv;
    const int vec_groups = (m.n_embd + QD_WAVE - 1) / QD_WAVE;
    for (int il = 0; il < m.n_layer; ++il) {
      g_stage_layer.store(il, std::memory_order_relaxed);
      const Layer& L = m.layers[il];
      float* kslot = d_kc[il] + static_cast<size_t>(pos) * m.kv_dim;
      float* vslot = d_vc[il] + static_cast<size_t>(pos) * m.kv_dim;
      QD_LAUNCH(1, 256, qd_rmsnorm, d_h, L.attn_norm.d, d_xn, m.n_embd, m.eps);          after(il, OP_ATTN_NORM, d_xn, m.n_embd);
      gpu_matvec(L.wq, d_xn, d_q);                                                         after(il, OP_Q, d_q, m.q_dim);
      gpu_matvec(L.wk, d_xn, d_k);                                                         after(il, OP_K, d_k, m.kv_dim);
      gpu_matvec(L.wv, d_xn, vslot);          /* V goes straight into its cache slot */    after(il, OP_V, vslot, m.kv_dim);
      QD_LAUNCH(m.n_head, QD_WAVE, qd_headnorm_rope, d_q, L.q_norm.d, cs, d_qr, m.head_dim, m.eps);
      after(il, OP_Q_ROPE, d_qr, m.q_dim);
      QD_LAUNCH(m.n_head_kv, QD_WAVE, qd_headnorm_rope, d_k, L.k_norm.d, cs, kslot, m.head_dim, m.eps);
      after(il, OP_K_ROPE, kslot, m.kv_dim);
      QD_LAUNCH(m.n_head, 256, qd_attn, reinterpret_cast<const float4*>(d_qr),
                reinterpret_cast<const float4*>(d_kc[il]), d_vc[il], d_att, pos + 1, m.head_dim, m.kv_dim, gqa, scale);
      after(il, OP_ATTN, d_att, m.q_dim);
      gpu_matvec(L.wo, d_att, d_o);                                                        after(il, OP_ATTN_OUT, d_o, m.n_embd);
      QD_LAUNCH(vec_groups, QD_WAVE, qd_add, d_h, d_o, m.n_embd);                          after(il, OP_RESID1, d_h, m.n_embd);
      QD_LAUNCH(1, 256, qd_rmsnorm, d_h, L.ffn_norm.d, d_xn, m.n_embd, m.eps);            after(il, OP_FFN_NORM, d_xn, m.n_embd);
      gpu_matvec(L.gate, d_xn, d_gate);                                                    after(il, OP_GATE, d_gate, m.n_ff);
      gpu_matvec(L.up, d_xn, d_up);                                                        after(il, OP_UP, d_up, m.n_ff);
      QD_LAUNCH((m.n_ff + QD_WAVE - 1) / QD_WAVE, QD_WAVE, qd_silu_mul, d_gate, d_up, d_act, m.n_ff);
      after(il, OP_SILU_MUL, d_act, m.n_ff);
      gpu_matvec(L.down, d_act, d_down);                                                   after(il, OP_DOWN, d_down, m.n_embd);
      QD_LAUNCH(vec_groups, QD_WAVE, qd_add, d_h, d_down, m.n_embd);                       after(il, OP_LAYER_OUT, d_h, m.n_embd);
      if (sync_mode == kSyncLayer && !chk) { progress("sync", il); dev_sync(); }
    }
    g_stage_layer.store(-1, std::memory_order_relaxed);
    int result = -1;
    if (want_logits) {
      QD_LAUNCH(1, 256, qd_rmsnorm, d_h, m.output_norm.d, d_xn, m.n_embd, m.eps);
      gpu_matvec(m.head(), d_xn, d_logits);
      QD_LAUNCH(1, 256, qd_argmax, d_logits, m.n_vocab, d_arg_i, d_arg_v);
      progress("sync head");
      dev_sync();
      dev_d2h(&result, d_arg_i, sizeof(int));
      if (result < 0 || result >= m.n_vocab) die("GPU argmax returned %d: logits are NaN or the kernel failed", result);
    } else {
      progress("sync token");
      dev_sync();
    }
    progress("token done");
    launches_last_step = g_launches.load() - launches0;
    return result;
  }
};

// ===========================================================================
// --selftest: every kernel alone, on small and ragged synthetic shapes, against
// the CPU reference functions.  No model file needed.
// ===========================================================================

struct SelfTest {
  Arena arena;
  DevStats stats;
  int failures = 0;
  int cases = 0;

  float* dev_floats(const std::vector<float>& v) {
    float* d = arena.alloc_n<float>(std::max<size_t>(v.size(), 4));
    dev_h2d(d, v.data(), v.size() * sizeof(float));
    return d;
  }
  float* dev_poison(size_t n) {
    std::vector<float> nan(n, std::numeric_limits<float>::quiet_NaN());
    return dev_floats(nan);
  }
  void report(const char* what, const std::string& shape, const float* dev, const std::vector<float>& ref, double tol) {
    dev_sync();
    std::vector<float> got(ref.size());
    dev_d2h(got.data(), dev, ref.size() * sizeof(float));
    const Err e = compare_vec(got.data(), ref.data(), ref.size());
    const bool ok = !e.bad && e.max_rel <= tol;
    ++cases;
    if (!ok) ++failures;
    std::printf("selftest %-16s %-34s max_abs=%.3e max_rel=%.3e %s\n", what, shape.c_str(), e.max_abs, e.max_rel,
                ok ? "PASS" : "FAIL");
    std::fflush(stdout);
  }

  Mat random_mat(uint32_t type, int n, int k, Rng& rng) {
    Mat m;
    m.name = "synthetic";
    m.n = n; m.k = k; m.type = type;
    if (type == gguf::Q4_0) {
      m.row_bytes = static_cast<size_t>(k) / 32 * 18;
      m.owned.resize(static_cast<size_t>(n) * m.row_bytes);
      for (size_t b = 0; b < m.owned.size() / 18; ++b) {
        const uint16_t d = gguf::float_to_half((0.002f + 0.05f * rng.uniform()) * (rng.next() & 1 ? 1.0f : -1.0f));
        std::memcpy(&m.owned[b * 18], &d, 2);
        for (int j = 0; j < 16; ++j) m.owned[b * 18 + 2 + j] = static_cast<uint8_t>(rng.next());
      }
    } else {
      m.row_bytes = static_cast<size_t>(k) * 2;
      m.owned.resize(static_cast<size_t>(n) * m.row_bytes);
      for (size_t i = 0; i < m.owned.size() / 2; ++i) {
        const uint16_t h = gguf::float_to_half(0.1f * rng.signed_unit());
        std::memcpy(&m.owned[i * 2], &h, 2);
      }
    }
    m.data = m.owned.data();
    return m;
  }

  void test_matvec(uint32_t type, int n, int k, Rng& rng) {
    Mat m = random_mat(type, n, k, rng);
    std::vector<float> x(k), ref(n);
    for (float& v : x) v = rng.signed_unit();
    cpu_matvec(m, x.data(), ref.data());
    upload_mat(m, arena, stats);
    float* dx = dev_floats(x);
    float* dy = dev_poison(n);
    gpu_matvec(m, dx, dy);
    // Error relative to max|y|; rows are sums of K signed terms, so allow 1e-4.
    report(type == gguf::Q4_0 ? "matvec_q40" : "matvec_f16", "N=" + std::to_string(n) + " K=" + std::to_string(k), dy, ref, 1e-4);
  }

  void test_rmsnorm(int n, Rng& rng) {
    std::vector<float> x(n), g(n), ref(n);
    for (float& v : x) v = 3.0f * rng.signed_unit();
    for (float& v : g) v = 0.5f + rng.uniform();
    cpu_rmsnorm(x.data(), g.data(), ref.data(), n, 1e-6f);
    float *dx = dev_floats(x), *dg = dev_floats(g), *dy = dev_poison(n);
    QD_LAUNCH(1, 256, qd_rmsnorm, dx, dg, dy, n, 1e-6f);
    report("rmsnorm", "n=" + std::to_string(n), dy, ref, 1e-5);
  }

  void test_headnorm_rope(int heads, int head_dim, Rng& rng) {
    const int half = head_dim / 2;
    std::vector<float> x(static_cast<size_t>(heads) * head_dim), g(head_dim), cs(head_dim), ref(x.size());
    for (float& v : x) v = 5.0f * rng.signed_unit();
    for (float& v : g) v = 0.5f + rng.uniform();
    for (int p = 0; p < half; ++p) {
      const float theta = 700.0f * rng.uniform();
      cs[p] = std::cos(theta);
      cs[half + p] = std::sin(theta);
    }
    cpu_headnorm_rope(x.data(), g.data(), cs.data(), ref.data(), heads, head_dim, 1e-6f);
    float *dx = dev_floats(x), *dg = dev_floats(g), *dcs = dev_floats(cs), *dy = dev_poison(x.size());
    QD_LAUNCH(heads, QD_WAVE, qd_headnorm_rope, dx, dg, dcs, dy, head_dim, 1e-6f);
    report("headnorm_rope", "heads=" + std::to_string(heads) + " head_dim=" + std::to_string(head_dim), dy, ref, 1e-5);
  }

  void test_attn(int T, int n_head, int n_kv, int head_dim, float sharpness, Rng& rng, double tol = 2e-5) {
    const int kv_dim = n_kv * head_dim, q_dim = n_head * head_dim;
    std::vector<float> q(q_dim), kc(static_cast<size_t>(T) * kv_dim), vc(kc.size()), ref(q_dim);
    for (float& v : q) v = sharpness * rng.signed_unit();
    for (float& v : kc) v = rng.signed_unit();
    for (float& v : vc) v = rng.signed_unit();
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    cpu_attn(q.data(), kc.data(), vc.data(), ref.data(), T, n_head, head_dim, kv_dim, n_head / n_kv, scale);
    float *dq = dev_floats(q), *dk = dev_floats(kc), *dv = dev_floats(vc), *dy = dev_poison(q_dim);
    QD_LAUNCH(n_head, 256, qd_attn, reinterpret_cast<const float4*>(dq), reinterpret_cast<const float4*>(dk), dv, dy,
              T, head_dim, kv_dim, n_head / n_kv, scale);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "T=%d heads=%d/%d dim=%d sharp=%g", T, n_head, n_kv, head_dim, sharpness);
    report("attention", shape, dy, ref, tol);
  }

  void test_silu_add(int n, Rng& rng) {
    std::vector<float> gate(n), up(n), ref(n);
    for (int i = 0; i < n; ++i) { gate[i] = (i % 7 == 0 ? 120.0f : 8.0f) * rng.signed_unit(); up[i] = rng.signed_unit(); }
    cpu_silu_mul(gate.data(), up.data(), ref.data(), n);
    float *dg = dev_floats(gate), *du = dev_floats(up), *dy = dev_poison(n);
    QD_LAUNCH((n + QD_WAVE - 1) / QD_WAVE, QD_WAVE, qd_silu_mul, dg, du, dy, n);
    report("silu_mul", "n=" + std::to_string(n), dy, ref, 1e-5);
    for (int i = 0; i < n; ++i) ref[i] = gate[i] + up[i];
    QD_LAUNCH((n + QD_WAVE - 1) / QD_WAVE, QD_WAVE, qd_add, dg, du, n);
    report("add", "n=" + std::to_string(n), dg, ref, 0.0);
  }

  void test_argmax(int n, int mode, Rng& rng) {
    std::vector<float> x(n);
    for (float& v : x) v = 10.0f * rng.signed_unit();
    int expect;
    if (mode == 1) {           // tie: lowest index must win
      const int a = n / 3, b = n / 3 + 257;
      x[a] = 50.0f;
      if (b < n) x[b] = 50.0f;
      expect = a;
    } else if (mode == 2) {    // all NaN
      for (float& v : x) v = std::numeric_limits<float>::quiet_NaN();
      expect = -1;
    } else {
      expect = cpu_argmax(x.data(), n);
    }
    float* dx = dev_floats(x);
    int* di = arena.alloc_n<int>(64);
    float* dv = arena.alloc_n<float>(64);
    const int poison = -7;
    dev_h2d(di, &poison, sizeof(int));
    QD_LAUNCH(1, 256, qd_argmax, dx, n, di, dv);
    dev_sync();
    int got = -9;
    dev_d2h(&got, di, sizeof(int));
    const bool ok = got == expect;
    ++cases;
    if (!ok) ++failures;
    std::printf("selftest %-16s n=%d mode=%d got=%d expect=%d %s\n", "argmax", n, mode, got, expect, ok ? "PASS" : "FAIL");
  }

  int run() {
    Rng rng(0x51403430u);
    std::printf("selftest: backend=%s\n", backend_name());
    // Smallest first, as in q40/run-q40.sh.
    const int q40_shapes[][2] = {{1, 32}, {3, 64}, {7, 2592}, {4097, 32}, {1024, 2560}, {2560, 9728}};
    for (const auto& s : q40_shapes) test_matvec(gguf::Q4_0, s[0], s[1], rng);
    const int f16_shapes[][2] = {{1, 8}, {3, 64}, {7, 2600}, {1025, 2560}};
    for (const auto& s : f16_shapes) test_matvec(gguf::F16, s[0], s[1], rng);
    for (int n : {1, 100, 2560}) test_rmsnorm(n, rng);
    test_headnorm_rope(8, 128, rng);
    test_headnorm_rope(32, 128, rng);
    test_headnorm_rope(3, 256, rng);
    test_headnorm_rope(5, 8, rng);
    for (int T : {1, 2, 65, 300, QD_MAX_CTX}) test_attn(T, 32, 8, 128, 1.0f, rng);
    test_attn(300, 32, 8, 128, 40.0f, rng);     // peaked softmax: exercises the exp clamp
    // Scores of several hundred: wrong unless the maximum is subtracted before exp.
    // Nearly one-hot, so score rounding (about 1e-4 absolute) is visible: looser tolerance.
    test_attn(64, 32, 8, 128, 400.0f, rng, 1e-3);
    test_attn(77, 4, 4, 256, 3.0f, rng);
    for (int n : {100, 9728}) test_silu_add(n, rng);
    test_argmax(1000, 0, rng);
    test_argmax(151936, 0, rng);
    test_argmax(151936, 1, rng);
    test_argmax(4096, 2, rng);
    dev_sync();
    arena.release();
    std::printf("selftest: %d cases, %d failed: %s\n", cases, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
  }
};

// Launch-overhead / PM4-ring probe: n trivial launches, sync every `every`
// (0 = one sync at the end).  More than ~130 outstanding dispatches is the
// never-exercised ring-full path in softaql, so start small.
int nop_bench(int n, int every) {
  Arena arena;
  int* out = arena.alloc_n<int>(256);
  std::vector<int> zero(256, 0), got(256, -1);
  dev_h2d(out, zero.data(), 256 * sizeof(int));
  for (int i = 0; i < 8; ++i) QD_LAUNCH(1, QD_WAVE, qd_nop, out, -1);
  dev_sync();
  const double t0 = now_ms();
  for (int i = 0; i < n; ++i) {
    QD_LAUNCH(1, QD_WAVE, qd_nop, out, i + 1);
    if (every > 0 && (i + 1) % every == 0) dev_sync();
  }
  progress("nop sync");
  dev_sync();
  const double t1 = now_ms();
  dev_d2h(got.data(), out, 256 * sizeof(int));
  const bool ok = got[0] == n;
  std::printf("nop-bench: backend=%s launches=%d sync_every=%d total_ms=%.3f us_per_launch=%.2f last_value=%d %s\n",
              backend_name(), n, every, t1 - t0, (t1 - t0) * 1000.0 / n, got[0], ok ? "PASS" : "FAIL");
  arena.release();
  return ok ? 0 : 1;
}

// ===========================================================================
// Command line
// ===========================================================================

struct Options {
  std::string model;
  std::vector<int> tokens;
  int n_predict = 16;
  int ctx = 0;
  bool info = false, cpu = false, check = false, selftest = false, ignore_eos = false, verbose = false;
  bool keep_cache = false;
  int nop = 0, nop_every = 0;
  SyncMode sync = kSyncLayer;
  int watchdog_s = 60;
  size_t slab_mb = 256;
  double tol = 5e-4;
  LoadOptions load;
};

void usage() {
  std::fprintf(stderr,
    "usage: qdec MODEL.gguf --info                        tensor-type table and hyperparameters, no GPU\n"
    "       qdec MODEL.gguf --tokens 1,2,3 [-n N] --cpu   greedy decode on the CPU reference, no GPU\n"
    "       qdec MODEL.gguf --tokens 1,2,3 [-n N]         greedy decode on the GPU\n"
    "       qdec MODEL.gguf --tokens 1,2,3 [-n N] --check CPU and GPU side by side, per-layer errors\n"
    "       qdec --selftest                               each kernel alone vs CPU, synthetic data\n"
    "       qdec --nop-bench N [--nop-sync-every M]       launch overhead / queue probe\n"
    "options:\n"
    "  -n N                 tokens to generate (default 16)\n"
    "  --ctx C              context positions to allocate (default prompt + N; max %d)\n"
    "  --sync token|layer|launch   when the GPU path waits for the queue (default layer)\n"
    "  --threads T          CPU threads (default: all cores)\n"
    "  --slab-mb M          device allocation unit for weights (default 256)\n"
    "  --watchdog S         exit(124) after S seconds without progress (default 60, 0 = off)\n"
    "  --tol X              --check fails above this relative error (default 5e-4)\n"
    "  --requant-q40        re-quantize non-Q4_0 matrices to Q4_0 at load (lossy)\n"
    "  --ignore-eos  --keep-page-cache  --allow-unused  --force-arch  --verbose\n",
    QD_MAX_CTX);
}

std::vector<int> parse_ids(const char* s) {
  std::vector<int> ids;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || v < 0) die("bad token list near \"%s\"", p);
    ids.push_back(static_cast<int>(v));
    p = end;
    while (*p == ',' || *p == ' ') ++p;
  }
  return ids;
}

Options parse_args(int argc, char** argv) {
  Options o;
  auto value = [&](int& i) -> const char* {
    if (i + 1 >= argc) die("%s needs a value", argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--info") o.info = true;
    else if (a == "--cpu") o.cpu = true;
    else if (a == "--check") o.check = true;
    else if (a == "--selftest") o.selftest = true;
    else if (a == "--ignore-eos") o.ignore_eos = true;
    else if (a == "--verbose") o.verbose = true;
    else if (a == "--keep-page-cache") o.keep_cache = true;
    else if (a == "--requant-q40") o.load.requant_q40 = true;
    else if (a == "--allow-unused") o.load.allow_unused = true;
    else if (a == "--force-arch") o.load.force_arch = true;
    else if (a == "--tokens") o.tokens = parse_ids(value(i));
    else if (a == "-n") o.n_predict = std::atoi(value(i));
    else if (a == "--ctx") o.ctx = std::atoi(value(i));
    else if (a == "--threads") g_threads = static_cast<unsigned>(std::atoi(value(i)));
    else if (a == "--slab-mb") o.slab_mb = static_cast<size_t>(std::atol(value(i)));
    else if (a == "--watchdog") o.watchdog_s = std::atoi(value(i));
    else if (a == "--tol") o.tol = std::atof(value(i));
    else if (a == "--nop-bench") o.nop = std::atoi(value(i));
    else if (a == "--nop-sync-every") o.nop_every = std::atoi(value(i));
    else if (a == "--sync") {
      const std::string v = value(i);
      if (v == "token") o.sync = kSyncToken;
      else if (v == "layer") o.sync = kSyncLayer;
      else if (v == "launch") o.sync = kSyncLaunch;
      else die("--sync takes token, layer or launch");
    } else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
    else if (!a.empty() && a[0] != '-' && o.model.empty()) o.model = a;
    else { usage(); die("unknown argument %s", a.c_str()); }
  }
  return o;
}

void print_ids(const char* label, const std::vector<int>& ids) {
  std::printf("%s", label);
  for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
  std::printf("\n");
}

int run_generate(Model& model, const Options& o, const gguf::File& file) {
  const int P = static_cast<int>(o.tokens.size());
  const int steps = P + o.n_predict - 1;
  const int ctx = o.ctx > 0 ? o.ctx : P + o.n_predict;
  if (steps > ctx) die("prompt (%d) + n (%d) does not fit context %d", P, o.n_predict, ctx);

  std::unique_ptr<CpuDecoder> cpu;
  std::unique_ptr<GpuDecoder> gpu;
  if (o.cpu) cpu.reset(new CpuDecoder(model, ctx));
  else {
    gpu.reset(new GpuDecoder(model, ctx, o.slab_mb << 20));
    gpu->sync_mode = o.sync;
    gpu->setup();
    if (!o.keep_cache) file.drop_cache();   // weights now live in device memory; free the page-cache copy
  }
  std::vector<int> seq = o.tokens, generated;
  double prompt_ms = 0.0, gen_ms = 0.0;
  int gen_timed = 0;
  uint64_t launches = 0;
  for (int i = 0; i < steps; ++i) {
    const bool want = i >= P - 1;
    const double t0 = now_ms();
    const int next = o.cpu ? cpu->step(seq[i], i, want, nullptr) : gpu->step(seq[i], i, want, nullptr);
    const double ms = now_ms() - t0;
    if (gpu) launches = gpu->launches_last_step;
    if (want) {
      generated.push_back(next);
      seq.push_back(next);
      if (i >= P) { gen_ms += ms; ++gen_timed; } else prompt_ms += ms;
    } else {
      prompt_ms += ms;
    }
    std::printf("step %d pos=%d in=%d out=%d ms=%.3f launches=%" PRIu64 "\n", i, i, seq[i], want ? next : -1, ms,
                gpu ? launches : 0);
    std::fflush(stdout);
    if (want && next == model.eos && !o.ignore_eos) { std::printf("eos token %d reached\n", next); break; }
  }
  print_ids("prompt ids: ", o.tokens);
  print_ids("generated ids: ", generated);
  std::printf("timing: backend=%s prompt_tokens=%d prompt_ms_per_token=%.3f", o.cpu ? "cpu" : backend_name(), P,
              prompt_ms / P);
  if (gen_timed)
    std::printf(" gen_tokens=%d gen_ms_per_token=%.3f gen_tok_per_s=%.3f", gen_timed, gen_ms / gen_timed,
                1000.0 * gen_timed / gen_ms);
  if (gpu) std::printf(" launches_per_token=%" PRIu64 " sync=%s", launches,
                       o.sync == kSyncToken ? "token" : o.sync == kSyncLayer ? "layer" : "launch");
  std::printf("\n");
  if (gpu) gpu->release();
  return 0;
}

int run_check(Model& model, const Options& o) {
  const int P = static_cast<int>(o.tokens.size());
  const int steps = P + o.n_predict - 1;
  const int ctx = o.ctx > 0 ? o.ctx : P + o.n_predict;
  if (steps > ctx) die("prompt (%d) + n (%d) does not fit context %d", P, o.n_predict, ctx);

  CpuDecoder cpu(model, ctx);
  GpuDecoder gpu(model, ctx, o.slab_mb << 20);
  gpu.setup();
  if (gpu.stats.f16_count) {
    g_cpu_round_f16 = true;
    std::printf("check: the CPU reference rounds the %d non-Q4_0 matrices to fp16, as the GPU path does, so errors "
                "below are kernel errors only. Token ids can differ from a plain --cpu run.\n", gpu.stats.f16_count);
  }
  Trace trace;
  trace.init(model.n_layer);
  Checker chk;
  chk.init(model.n_layer);
  chk.trace = &trace;

  // Both paths are fed the CPU's greedy tokens, so layer outputs stay comparable
  // even if the GPU would pick a different token.
  std::vector<int> seq = o.tokens, cpu_ids, gpu_ids;
  std::vector<float> xn(model.n_embd), logits(model.n_vocab);
  int mismatches = 0;
  bool hard_mismatch = false;
  for (int i = 0; i < steps; ++i) {
    const bool want = i >= P - 1;
    const int c = cpu.step(seq[i], i, want, &trace);
    const int g = gpu.step(seq[i], i, want, &chk);
    Err step_worst;   // cumulative: worst layer output over every position so far
    for (int il = 0; il < model.n_layer; ++il) step_worst.merge(chk.stats[static_cast<size_t>(il) * OP_COUNT + OP_LAYER_OUT]);
    if (want) {
      dev_d2h(xn.data(), gpu.d_xn, xn.size() * sizeof(float));
      chk.final_norm.merge(compare_vec(xn.data(), trace.final_norm.data(), xn.size()));
      dev_d2h(logits.data(), gpu.d_logits, logits.size() * sizeof(float));
      const Err le = compare_vec(logits.data(), cpu.logits.data(), logits.size());
      chk.logits.merge(le);
      cpu_ids.push_back(c);
      gpu_ids.push_back(g);
      seq.push_back(c);
      if (c != g) {
        ++mismatches;
        // A different pick is only excusable when the CPU's own top two are closer than the logit error.
        float second = -3.0e38f;
        for (int t = 0; t < model.n_vocab; ++t) if (t != c && cpu.logits[t] > second) second = cpu.logits[t];
        const double margin = static_cast<double>(cpu.logits[c]) - second;
        const bool near_tie = margin <= 4.0 * le.max_abs;
        if (!near_tie) hard_mismatch = true;
        std::printf("check step %d: TOKEN MISMATCH cpu=%d gpu=%d cpu_margin=%.6g logit_max_abs_err=%.3e (%s)\n", i, c, g,
                    margin, le.max_abs, near_tie ? "near tie" : "not a tie: real error");
      }
    }
    std::printf("check step %d pos=%d in=%d cpu_out=%d gpu_out=%d worst_layer_out_rel_so_far=%.3e\n", i, i, seq[i],
                want ? c : -1, want ? g : -1, step_worst.max_rel);
    std::fflush(stdout);
  }

  std::printf("\nper-layer output error, worst over %d positions (max_abs, max_abs / max|ref|):\n", steps);
  Err worst_all;
  for (int il = 0; il < model.n_layer; ++il) {
    const Err& e = chk.stats[static_cast<size_t>(il) * OP_COUNT + OP_LAYER_OUT];
    std::printf("  layer %2d  max_abs=%.3e  max_rel=%.3e\n", il, e.max_abs, e.max_rel);
  }
  std::printf("\nper-op error, worst over all layers and positions:\n");
  for (int op = 0; op < OP_COUNT; ++op) {
    Err e;
    int at = 0;
    for (int il = 0; il < model.n_layer; ++il) {
      const Err& s = chk.stats[static_cast<size_t>(il) * OP_COUNT + op];
      if (s.max_rel > e.max_rel || s.bad) at = il;
      e.merge(s);
    }
    worst_all.merge(e);
    std::printf("  %-12s max_abs=%.3e  max_rel=%.3e  (worst at layer %d)\n", kOpNames[op], e.max_abs, e.max_rel, at);
  }
  std::printf("  %-12s max_abs=%.3e  max_rel=%.3e\n", "final_norm", chk.final_norm.max_abs, chk.final_norm.max_rel);
  std::printf("  %-12s max_abs=%.3e  max_rel=%.3e\n", "logits", chk.logits.max_abs, chk.logits.max_rel);
  worst_all.merge(chk.final_norm);
  worst_all.merge(chk.logits);
  // First layer where an op exceeds the tolerance: that is where to look.
  bool located = false;
  for (int il = 0; il < model.n_layer && !located; ++il) {
    for (int op = 0; op < OP_COUNT && !located; ++op) {
      const Err& s = chk.stats[static_cast<size_t>(il) * OP_COUNT + op];
      if (s.bad || s.max_rel > o.tol) {
        std::printf("first op above tolerance: layer %d %s (max_rel=%.3e)\n", il, kOpNames[op], s.max_rel);
        located = true;
      }
    }
  }
  print_ids("prompt ids: ", o.tokens);
  print_ids("cpu generated ids: ", cpu_ids);
  print_ids("gpu generated ids: ", gpu_ids);
  const bool pass = !worst_all.bad && worst_all.max_rel <= o.tol && !hard_mismatch;
  std::printf("check: backend=%s positions=%d generated=%zu token_mismatches=%d worst_rel=%.3e tol=%.1e %s\n",
              backend_name(), steps, cpu_ids.size(), mismatches, worst_all.max_rel, o.tol, pass ? "PASS" : "FAIL");
  gpu.release();
  return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);   // keep stdout and stderr in order in a shared log
  g_threads = std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4;
  Options o = parse_args(argc, argv);
  if (g_threads == 0) g_threads = 1;
#ifdef QDEC_EMU
  qd_emu::thread_count() = g_threads;
#endif
  start_watchdog(o.watchdog_s);
  try {
    if (o.selftest) { SelfTest t; return t.run(); }
    if (o.nop > 0) return nop_bench(o.nop, o.nop_every);
    if (o.model.empty()) { usage(); return 2; }
    gguf::File file;
    progress("open model");
    file.open(o.model);
    std::printf("gguf: version=%u tensors=%zu file=%.1f MiB\n", file.version, file.tensors.size(), file.size() / 1048576.0);
    print_tensor_table(file, o.info || o.verbose);
    Model model;
    if (o.info) {
      LoadOptions lo = o.load;
      lo.requant_q40 = false;
      load_model(file, lo, model);
      return 0;
    }
    if (o.tokens.empty()) die("--tokens is required (token ids from llama-tokenize)");
    if (o.n_predict < 1) die("-n must be at least 1");
    progress("load model");
    load_model(file, o.load, model);
    return o.check ? run_check(model, o) : run_generate(model, o, file);
  } catch (const std::exception& e) {
    die("%s", e.what());
  }
}
