/* Allocate the gfx701 coarse GPU pool, write it from the CPU, then measure and
 * verify a complete GPU read.  Run once normally and once with
 * HSAKMT_PS4_USWC=1. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { \
  const char *m_ = ""; hsa_status_string(s_, &m_); \
  fprintf(stderr, "FAIL %s:%d %s: 0x%x %s\n", __FILE__, __LINE__, #x, s_, m_); \
  exit(2); } } while (0)

enum { BYTES = 256 * 1024 * 1024, GRID = 64 * 1024, WG = 256, REPS = 5 };

struct state {
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t gpu_coarse, karg;
  bool have_gpu, have_gpu_coarse, have_karg;
};

struct pool_walk { struct state *s; bool gpu; };

static double now_seconds(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static hsa_status_t pool_cb(hsa_amd_memory_pool_t pool, void *opaque)
{
  struct pool_walk *walk = opaque;
  hsa_amd_segment_t segment;
  uint32_t flags = 0;
  bool alloc = false;

  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment));
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags));
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc));
  if (segment != HSA_AMD_SEGMENT_GLOBAL || !alloc)
    return HSA_STATUS_SUCCESS;
  if (walk->gpu && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) &&
      !walk->s->have_gpu_coarse) {
    walk->s->gpu_coarse = pool;
    walk->s->have_gpu_coarse = true;
  }
  if (!walk->gpu && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) &&
      !walk->s->have_karg) {
    walk->s->karg = pool;
    walk->s->have_karg = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent_cb(hsa_agent_t agent, void *opaque)
{
  struct state *s = opaque;
  hsa_device_type_t type;
  struct pool_walk walk;

  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  walk.s = s;
  walk.gpu = type == HSA_DEVICE_TYPE_GPU;
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, pool_cb, &walk));
  if (walk.gpu && !s->have_gpu) {
    s->gpu = agent;
    s->have_gpu = true;
  }
  return HSA_STATUS_SUCCESS;
}

static void *load_file(const char *path, size_t *size)
{
  FILE *f = fopen(path, "rb");
  void *data;
  long length;

  if (!f) { perror(path); exit(3); }
  if (fseek(f, 0, SEEK_END) || (length = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET))
    exit(3);
  data = malloc((size_t)length);
  if (!data || fread(data, 1, (size_t)length, f) != (size_t)length)
    exit(3);
  fclose(f);
  *size = (size_t)length;
  return data;
}

struct kernargs {
  const uint32_t *src;
  uint32_t *sums;
  uint32_t words;
  uint32_t stride;
};

static double dispatch(hsa_queue_t *queue, uint64_t kernel, uint32_t group_size,
                       struct kernargs *args, hsa_signal_t signal, uint64_t frequency)
{
  uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
  hsa_kernel_dispatch_packet_t *packet =
      (hsa_kernel_dispatch_packet_t *)queue->base_address + (index & (queue->size - 1));
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  double start;

  while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {}
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->workgroup_size_x = WG;
  packet->workgroup_size_y = packet->workgroup_size_z = 1;
  packet->grid_size_x = GRID;
  packet->grid_size_y = packet->grid_size_z = 1;
  packet->group_segment_size = group_size;
  packet->kernel_object = kernel;
  packet->kernarg_address = args;
  packet->completion_signal = signal;
  hsa_signal_store_relaxed(signal, 1);
  start = now_seconds();
  __atomic_store_n((uint32_t *)packet, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, frequency * 10,
                                HSA_WAIT_STATE_BLOCKED) != 0) {
    fprintf(stderr, "FAIL GPU read timed out\n");
    exit(4);
  }
  return now_seconds() - start;
}

int main(int argc, char **argv)
{
  const char *code_object = argc > 1 ? argv[1] : "uswc_bw.co";
  struct state s = {0};
  uint32_t *src = NULL, *sums = NULL, *expected = NULL;
  struct kernargs *args = NULL;
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
  hsa_executable_symbol_t symbol;
  hsa_queue_t *queue;
  hsa_signal_t signal;
  uint64_t kernel = 0, frequency = 0;
  uint32_t private_size = 0, group_size = 0, kernarg_size = 0;
  size_t image_size;
  void *image;
  double total = 0.0, best = 0.0;
  unsigned bad = 0;

  setvbuf(stdout, NULL, _IOLBF, 0);
  CHECK(hsa_init());
  CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency));
  CHECK(hsa_iterate_agents(agent_cb, &s));
  if (!s.have_gpu || !s.have_gpu_coarse || !s.have_karg) {
    fprintf(stderr, "FAIL missing GPU coarse-grained or CPU kernarg pool\n");
    return 3;
  }

  CHECK(hsa_amd_memory_pool_allocate(s.gpu_coarse, BYTES, 0, (void **)&src));
  CHECK(hsa_amd_memory_pool_allocate(s.gpu_coarse, GRID * sizeof(*sums), 0,
                                     (void **)&sums));
  CHECK(hsa_amd_memory_pool_allocate(s.karg, sizeof(*args), 0, (void **)&args));
  CHECK(hsa_amd_agents_allow_access(1, &s.gpu, NULL, args));
  expected = calloc(GRID, sizeof(*expected));
  if (!expected) return 3;

  for (uint32_t i = 0; i < BYTES / sizeof(*src); ++i) {
    src[i] = i * 2654435761u + 12345u;
    expected[i % GRID] += src[i];
  }
  memset(sums, 0, GRID * sizeof(*sums));
  __sync_synchronize();

  image = load_file(code_object, &image_size);
  CHECK(hsa_code_object_reader_create_from_memory(image, image_size, &reader));
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  NULL, &executable));
  CHECK(hsa_executable_load_agent_code_object(executable, s.gpu, reader, NULL, NULL));
  CHECK(hsa_executable_freeze(executable, NULL));
  CHECK(hsa_executable_get_symbol_by_name(executable, "uswc_read.kd", &s.gpu, &symbol));
  CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &private_size));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_size));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size));
  if (private_size || kernarg_size > sizeof(*args)) {
    fprintf(stderr, "FAIL kernel private=%u kernarg=%u host-kernarg=%zu\n",
            private_size, kernarg_size, sizeof(*args));
    return 3;
  }

  CHECK(hsa_queue_create(s.gpu, 256, HSA_QUEUE_TYPE_SINGLE, NULL, NULL,
                         UINT32_MAX, UINT32_MAX, &queue));
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  args->src = src;
  args->sums = sums;
  args->words = BYTES / sizeof(*src);
  args->stride = GRID;
  __sync_synchronize();

  printf("mode=%s src=%p bytes=%u grid=%u\n",
         getenv("HSAKMT_PS4_USWC") ? getenv("HSAKMT_PS4_USWC") : "unset",
         (void *)src, BYTES, GRID);
  for (int rep = 0; rep < REPS; ++rep) {
    double seconds = dispatch(queue, kernel, group_size, args, signal, frequency);
    double gbps = (double)BYTES / seconds / 1e9;
    printf("rep %d: %.3f ms %.2f GB/s\n", rep + 1, seconds * 1e3, gbps);
    total += seconds;
    if (!best || seconds < best) best = seconds;
  }
  for (uint32_t i = 0; i < GRID; ++i)
    if (sums[i] != expected[i] && bad++ < 8)
      fprintf(stderr, "mismatch[%u] got 0x%08x expected 0x%08x\n",
              i, sums[i], expected[i]);
  printf("SUMMARY mean %.2f GB/s best %.2f GB/s mismatches %u RESULT %s\n",
         (double)BYTES * REPS / total / 1e9, (double)BYTES / best / 1e9,
         bad, bad ? "FAIL" : "OK");

  CHECK(hsa_signal_destroy(signal));
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_executable_destroy(executable));
  CHECK(hsa_code_object_reader_destroy(reader));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(sums));
  CHECK(hsa_amd_memory_pool_free(src));
  free(expected);
  free(image);
  CHECK(hsa_shut_down());
  return bad ? 5 : 0;
}
