#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    hipError_t error = (call);                                                  \
    if (error != hipSuccess) {                                                  \
      std::fprintf(stderr, "%s failed: %s (%d)\n", #call,                    \
                   hipGetErrorString(error), static_cast<int>(error));          \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void vector_add(const float* a, const float* b, float* c, size_t n) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  constexpr size_t count = 1u << 20;
  constexpr size_t bytes = count * sizeof(float);
  std::vector<float> a(count), b(count), c(count);
  for (size_t i = 0; i < count; ++i) {
    a[i] = static_cast<float>(i % 1024);
    b[i] = static_cast<float>((i % 17) * 2);
  }

  float *da = nullptr, *db = nullptr, *dc = nullptr;
  HIP_CHECK(hipMalloc(&da, bytes));
  HIP_CHECK(hipMalloc(&db, bytes));
  HIP_CHECK(hipMalloc(&dc, bytes));
  HIP_CHECK(hipMemcpy(da, a.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b.data(), bytes, hipMemcpyHostToDevice));

  constexpr unsigned block_size = 256;
  vector_add<<<count / block_size, block_size>>>(da, db, dc, count);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(c.data(), dc, bytes, hipMemcpyDeviceToHost));

  size_t wrong = 0;
  for (size_t i = 0; i < count; ++i) {
    const float expected = a[i] + b[i];
    if (c[i] != expected) {
      if (wrong < 8) {
        std::fprintf(stderr, "mismatch[%zu]: got %.9g expected %.9g\n", i, c[i], expected);
      }
      ++wrong;
    }
  }

  HIP_CHECK(hipFree(dc));
  HIP_CHECK(hipFree(db));
  HIP_CHECK(hipFree(da));
  if (wrong != 0) {
    std::fprintf(stderr, "vadd: FAIL: %zu/%zu wrong\n", wrong, count);
    return 1;
  }
  std::printf("vadd: PASS: %zu floats bit-exact\n", count);
  return 0;
}
