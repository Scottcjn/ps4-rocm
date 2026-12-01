// Minimal GGUF v2/v3 reader (mmap, little-endian host) and row dequantizers
// for the tensor types qdec accepts.  Plain C++17, no dependencies.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace gguf {

enum Type : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15, BF16 = 30,
};

struct TypeInfo { const char* name; int block_weights; int block_bytes; bool dequant; };

inline TypeInfo type_info(uint32_t type) {
  switch (type) {
    case F32:  return {"F32", 1, 4, true};
    case F16:  return {"F16", 1, 2, true};
    case BF16: return {"BF16", 1, 2, true};
    case Q4_0: return {"Q4_0", 32, 18, true};
    case Q4_1: return {"Q4_1", 32, 20, true};
    case Q5_0: return {"Q5_0", 32, 22, true};
    case Q5_1: return {"Q5_1", 32, 24, false};
    case Q8_0: return {"Q8_0", 32, 34, true};
    case Q8_1: return {"Q8_1", 32, 36, false};
    case Q2_K: return {"Q2_K", 256, 84, false};
    case Q3_K: return {"Q3_K", 256, 110, false};
    case Q4_K: return {"Q4_K", 256, 144, true};
    case Q5_K: return {"Q5_K", 256, 176, true};
    case Q6_K: return {"Q6_K", 256, 210, true};
    case Q8_K: return {"Q8_K", 256, 292, false};
    default:   return {"?", 0, 0, false};
  }
}

inline float half_to_float(uint16_t h) {
  _Float16 v;
  std::memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}
inline uint16_t float_to_half(float f) {
  const _Float16 v = static_cast<_Float16>(f);
  uint16_t h;
  std::memcpy(&h, &v, sizeof(h));
  return h;
}
inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// Dequantize `k` weights (one matrix row, or any whole number of blocks) from
// `src` into `dst`.  Same arithmetic as ggml's dequantize_row_* functions.
inline void dequant_row(uint32_t type, const uint8_t* src, float* dst, int64_t k) {
  switch (type) {
    case F32:
      std::memcpy(dst, src, static_cast<size_t>(k) * 4);
      return;
    case F16:
      for (int64_t i = 0; i < k; ++i) dst[i] = half_to_float(rd16(src + 2 * i));
      return;
    case BF16:
      for (int64_t i = 0; i < k; ++i) {
        const uint32_t bits = static_cast<uint32_t>(rd16(src + 2 * i)) << 16;
        std::memcpy(&dst[i], &bits, 4);
      }
      return;
    case Q4_0:
      for (int64_t b = 0; b < k / 32; ++b, src += 18, dst += 32) {
        const float d = half_to_float(rd16(src));
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>((src[2 + j] & 15) - 8) * d;
          dst[j + 16] = static_cast<float>((src[2 + j] >> 4) - 8) * d;
        }
      }
      return;
    case Q4_1:
      for (int64_t b = 0; b < k / 32; ++b, src += 20, dst += 32) {
        const float d = half_to_float(rd16(src)), m = half_to_float(rd16(src + 2));
        for (int j = 0; j < 16; ++j) {
          dst[j] = static_cast<float>(src[4 + j] & 15) * d + m;
          dst[j + 16] = static_cast<float>(src[4 + j] >> 4) * d + m;
        }
      }
      return;
    case Q5_0:
      for (int64_t b = 0; b < k / 32; ++b, src += 22, dst += 32) {
        const float d = half_to_float(rd16(src));
        uint32_t qh;
        std::memcpy(&qh, src + 2, 4);
        for (int j = 0; j < 16; ++j) {
          const uint8_t h0 = ((qh >> j) << 4) & 0x10;
          const uint8_t h1 = (qh >> (j + 12)) & 0x10;
          dst[j] = static_cast<float>(((src[6 + j] & 15) | h0) - 16) * d;
          dst[j + 16] = static_cast<float>(((src[6 + j] >> 4) | h1) - 16) * d;
        }
      }
      return;
    case Q8_0:
      for (int64_t b = 0; b < k / 32; ++b, src += 34, dst += 32) {
        const float d = half_to_float(rd16(src));
        for (int j = 0; j < 32; ++j) dst[j] = static_cast<float>(static_cast<int8_t>(src[2 + j])) * d;
      }
      return;
    case Q4_K:
    case Q5_K: {
      const bool five = type == Q5_K;
      const int bytes = five ? 176 : 144;
      for (int64_t b = 0; b < k / 256; ++b, src += bytes) {
        const float d = half_to_float(rd16(src)), dmin = half_to_float(rd16(src + 2));
        const uint8_t* scales = src + 4;
        const uint8_t* qh = src + 16;                      // Q5_K only
        const uint8_t* ql = src + (five ? 48 : 16);
        auto scale_min = [&](int j, uint8_t& sc, uint8_t& m) {
          if (j < 4) { sc = scales[j] & 63; m = scales[j + 4] & 63; }
          else {
            sc = static_cast<uint8_t>((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
            m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
          }
        };
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
          uint8_t sc, m;
          scale_min(is, sc, m);
          const float d1 = d * sc, m1 = dmin * m;
          scale_min(is + 1, sc, m);
          const float d2 = d * sc, m2 = dmin * m;
          for (int l = 0; l < 32; ++l)
            *dst++ = d1 * static_cast<float>((ql[l] & 0xF) + ((five && (qh[l] & u1)) ? 16 : 0)) - m1;
          for (int l = 0; l < 32; ++l)
            *dst++ = d2 * static_cast<float>((ql[l] >> 4) + ((five && (qh[l] & u2)) ? 16 : 0)) - m2;
          ql += 32;
          is += 2;
          u1 = static_cast<uint8_t>(u1 << 2);
          u2 = static_cast<uint8_t>(u2 << 2);
        }
      }
      return;
    }
    case Q6_K:
      for (int64_t b = 0; b < k / 256; ++b, src += 210) {
        const uint8_t* ql = src;
        const uint8_t* qh = src + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(src + 192);
        const float d = half_to_float(rd16(src + 208));
        for (int n = 0; n < 256; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            dst[l] = d * sc[is] * q1;
            dst[l + 32] = d * sc[is + 2] * q2;
            dst[l + 64] = d * sc[is + 4] * q3;
            dst[l + 96] = d * sc[is + 6] * q4;
          }
          dst += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    default:
      throw std::runtime_error(std::string("dequant_row: unsupported type ") + type_info(type).name);
  }
}

// ggml's reference Q4_0 quantizer (quantize_row_q4_0_ref).  Lossy.
inline void quantize_row_q4_0(const float* x, uint8_t* dst, int64_t k) {
  for (int64_t b = 0; b < k / 32; ++b, x += 32, dst += 18) {
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < 32; ++j) {
      if (amax < std::fabs(x[j])) { amax = std::fabs(x[j]); max = x[j]; }
    }
    const float d = max / -8;
    const float id = d ? 1.0f / d : 0.0f;
    const uint16_t h = float_to_half(d);
    std::memcpy(dst, &h, 2);
    for (int j = 0; j < 16; ++j) {
      const int a = static_cast<int8_t>(x[j] * id + 8.5f);
      const int c = static_cast<int8_t>(x[j + 16] * id + 8.5f);
      const uint8_t lo = static_cast<uint8_t>(a < 15 ? a : 15);
      const uint8_t hi = static_cast<uint8_t>(c < 15 ? c : 15);
      dst[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
    }
  }
}

struct Value {
  uint32_t type = 0;       // GGUF metadata value type
  double num = 0.0;        // any scalar number or bool
  std::string str;         // string
  uint32_t elem_type = 0;  // arrays
  uint64_t count = 0;      // arrays: element count
};

struct Tensor {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> dims;   // dims[0] = innermost (row length K), dims[1] = rows N
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  const uint8_t* data = nullptr;
  uint64_t elements() const { uint64_t n = 1; for (uint64_t d : dims) n *= d; return n; }
};

class File {
 public:
  uint32_t version = 0;
  std::map<std::string, Value> kv;
  std::vector<Tensor> tensors;
  uint64_t data_offset = 0;

  ~File() { close_file(); }

  void open(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed");
    size_ = static_cast<uint64_t>(st.st_size);
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
    base_ = static_cast<const uint8_t*>(p);
    parse();
  }

  const Value* find(const std::string& key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
  }
  const Tensor* tensor(const std::string& name) const {
    for (const Tensor& t : tensors) if (t.name == name) return &t;
    return nullptr;
  }
  // Ask the kernel to drop the page-cache copy of the tensor data.
  void drop_cache() const {
    if (!base_) return;
    madvise(const_cast<uint8_t*>(base_), size_, MADV_DONTNEED);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  }
  uint64_t size() const { return size_; }

 private:
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  uint64_t pos_ = 0;

  void close_file() {
    if (base_) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
    base_ = nullptr;
    fd_ = -1;
  }
  void need(uint64_t n) const {
    if (n > size_ || pos_ > size_ - n) throw std::runtime_error("GGUF truncated or corrupt");
  }
  template <class T> T rd() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, base_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }
  std::string rd_string() {
    const uint64_t n = rd<uint64_t>();
    need(n);
    std::string s(reinterpret_cast<const char*>(base_ + pos_), n);
    pos_ += n;
    return s;
  }
  static uint64_t scalar_size(uint32_t t) {
    switch (t) {
      case 0: case 1: case 7: return 1;
      case 2: case 3: return 2;
      case 4: case 5: case 6: return 4;
      case 10: case 11: case 12: return 8;
      default: return 0;
    }
  }
  double rd_scalar(uint32_t t) {
    switch (t) {
      case 0: return rd<uint8_t>();
      case 1: return rd<int8_t>();
      case 2: return rd<uint16_t>();
      case 3: return rd<int16_t>();
      case 4: return rd<uint32_t>();
      case 5: return rd<int32_t>();
      case 6: return rd<float>();
      case 7: return rd<uint8_t>() != 0;
      case 10: return static_cast<double>(rd<uint64_t>());
      case 11: return static_cast<double>(rd<int64_t>());
      case 12: return rd<double>();
      default: throw std::runtime_error("GGUF: bad scalar type");
    }
  }
  void parse() {
    pos_ = 0;
    if (rd<uint32_t>() != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
    version = rd<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
    const uint64_t n_tensors = rd<uint64_t>();
    const uint64_t n_kv = rd<uint64_t>();
    if (n_tensors > (1u << 20) || n_kv > (1u << 20)) throw std::runtime_error("GGUF: implausible counts");
    for (uint64_t i = 0; i < n_kv; ++i) {
      const std::string key = rd_string();
      Value v;
      v.type = rd<uint32_t>();
      if (v.type == 8) {
        v.str = rd_string();
      } else if (v.type == 9) {
        v.elem_type = rd<uint32_t>();
        v.count = rd<uint64_t>();
        if (v.elem_type == 8) {
          for (uint64_t e = 0; e < v.count; ++e) { const uint64_t n = rd<uint64_t>(); need(n); pos_ += n; }
        } else {
          const uint64_t sz = scalar_size(v.elem_type);
          if (!sz) throw std::runtime_error("GGUF: unsupported array element type in " + key);
          if (v.count > size_ / sz) throw std::runtime_error("GGUF truncated or corrupt");
          need(v.count * sz);
          pos_ += v.count * sz;
        }
      } else {
        v.num = rd_scalar(v.type);
      }
      kv[key] = v;
    }
    tensors.resize(n_tensors);
    for (Tensor& t : tensors) {
      t.name = rd_string();
      const uint32_t nd = rd<uint32_t>();
      if (nd > 4) throw std::runtime_error("GGUF: tensor with more than 4 dims: " + t.name);
      t.dims.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) t.dims[d] = rd<uint64_t>();
      t.type = rd<uint32_t>();
      t.offset = rd<uint64_t>();
    }
    uint64_t align = 32;
    if (const Value* a = find("general.alignment")) align = static_cast<uint64_t>(a->num);
    if (align == 0 || (align & (align - 1))) throw std::runtime_error("GGUF: bad alignment");
    data_offset = (pos_ + align - 1) / align * align;
    for (Tensor& t : tensors) {
      const TypeInfo ti = type_info(t.type);
      if (ti.block_weights == 0) { t.nbytes = 0; t.data = nullptr; continue; }  // unknown type: listed, not usable
      const uint64_t ne = t.elements();
      const uint64_t row = t.dims.empty() ? 1 : t.dims[0];
      if (row % ti.block_weights != 0) throw std::runtime_error("GGUF: row length not a block multiple: " + t.name);
      t.nbytes = ne / ti.block_weights * ti.block_bytes;
      if (data_offset > size_ || t.offset > size_ - data_offset || t.nbytes > size_ - data_offset - t.offset)
        throw std::runtime_error("GGUF: tensor data outside file: " + t.name);
      t.data = base_ + data_offset + t.offset;
    }
  }
};

}  // namespace gguf
