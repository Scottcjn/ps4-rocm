#include <hip/hip_runtime.h>

#include <cstdio>

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    hipError_t error = (call);                                                  \
    if (error != hipSuccess) {                                                  \
      std::fprintf(stderr, "%s failed: %s (%d)\n", #call,                    \
                   hipGetErrorString(error), static_cast<int>(error));          \
      return 1;                                                                \
    }                                                                          \
  } while (0)

__global__ void empty_kernel() {}

int main() {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  if (count < 1) {
    std::fprintf(stderr, "no HIP device found\n");
    return 1;
  }

  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  std::printf("devices=%d name=%s gcn=%s CUs=%d warp=%d global=%zu\n", count,
              properties.name, properties.gcnArchName,
              properties.multiProcessorCount, properties.warpSize,
              properties.totalGlobalMem);

  empty_kernel<<<1, 1>>>();
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  std::puts("hello: PASS");
  return 0;
}
