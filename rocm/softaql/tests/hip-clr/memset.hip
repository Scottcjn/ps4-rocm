// hipMemset / hipMemsetD32 / D2D copy gates for gfx701 over softaql.
// One case per process (argv[1]) so a refused or hung blit stays isolated.
// Every case writes a known guard pattern first, then checks both the target
// range and the bytes around it after a device-to-host read back.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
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

namespace {
constexpr size_t kBytes = 4u << 20;  // 4 MiB buffer
constexpr uint8_t kGuard = 0x3C;

size_t check(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, const char* name) {
  size_t wrong = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      if (wrong < 8) std::fprintf(stderr, "%s mismatch[%zu]: got 0x%02x expected 0x%02x\n",
                                  name, i, got[i], want[i]);
      ++wrong;
    }
  }
  return wrong;
}
}  // namespace

int main(int argc, char** argv) {
  const char* which = argc > 1 ? argv[1] : "";
  std::vector<uint8_t> host(kBytes, kGuard), want(kBytes, kGuard), got(kBytes, 0);
  uint8_t* dev = nullptr;
  HIP_CHECK(hipMalloc(&dev, kBytes));
  HIP_CHECK(hipMemcpy(dev, host.data(), kBytes, hipMemcpyHostToDevice));

  if (!std::strcmp(which, "d8")) {
    // Whole buffer, byte value, aligned size.
    HIP_CHECK(hipMemset(dev, 0xA5, kBytes));
    std::memset(want.data(), 0xA5, kBytes);
  } else if (!std::strcmp(which, "d32")) {
    // 32-bit pattern over the first 1 MiB of words; the rest must keep the guard.
    constexpr size_t words = (1u << 20) / 4;
    HIP_CHECK(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(dev), 0xDEADBEEF, words));
    for (size_t i = 0; i < words; ++i) {
      const uint32_t v = 0xDEADBEEFu;
      std::memcpy(want.data() + 4 * i, &v, 4);
    }
  } else if (!std::strcmp(which, "odd")) {
    // Unaligned start and length: CLR splits this into head/body/tail pieces,
    // and the grid may not be whole workgroups (softaql refuses those).
    constexpr size_t off = 3, len = 1000003;
    HIP_CHECK(hipMemset(dev + off, 0x5A, len));
    std::memset(want.data() + off, 0x5A, len);
  } else if (!std::strcmp(which, "async")) {
    hipStream_t s = nullptr;
    HIP_CHECK(hipStreamCreate(&s));
    HIP_CHECK(hipMemsetAsync(dev, 0x11, kBytes / 2, s));
    HIP_CHECK(hipStreamSynchronize(s));
    HIP_CHECK(hipStreamDestroy(s));
    std::memset(want.data(), 0x11, kBytes / 2);
  } else if (!std::strcmp(which, "d2d")) {
    // Device-to-device copy of a counting pattern into a second buffer.
    for (size_t i = 0; i < kBytes; ++i) host[i] = static_cast<uint8_t>(i * 7 + 1);
    HIP_CHECK(hipMemcpy(dev, host.data(), kBytes, hipMemcpyHostToDevice));
    uint8_t* dst = nullptr;
    HIP_CHECK(hipMalloc(&dst, kBytes));
    HIP_CHECK(hipMemcpy(dst, dev, kBytes, hipMemcpyDeviceToDevice));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(got.data(), dst, kBytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dst));
    want = host;
    HIP_CHECK(hipFree(dev));
    const size_t wrong = check(got, want, which);
    if (wrong) { std::fprintf(stderr, "memset %s: FAIL: %zu/%zu wrong\n", which, wrong, kBytes); return 1; }
    std::printf("memset %s: PASS: %zu bytes bit-exact\n", which, kBytes);
    return 0;
  } else {
    std::fprintf(stderr, "usage: memset d8|d32|odd|async|d2d\n");
    return 2;
  }

  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(got.data(), dev, kBytes, hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(dev));
  const size_t wrong = check(got, want, which);
  if (wrong) {
    std::fprintf(stderr, "memset %s: FAIL: %zu/%zu wrong\n", which, wrong, kBytes);
    return 1;
  }
  std::printf("memset %s: PASS: %zu bytes bit-exact (guard bytes intact)\n", which, kBytes);
  return 0;
}
