/* Shared helpers for the softaql safety tests (HSA API only, no HIP).
 * Same conventions as hsa-test/hsa_test_common.h: one process per test,
 * PASS/FAIL lines, and no object teardown after a timeout (the GPU may still
 * write to them). */
#ifndef SOFTAQL_SAFETY_TEST_COMMON_H
#define SOFTAQL_SAFETY_TEST_COMMON_H

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ST_CHECK(x) do { hsa_status_t st_s = (x); if (st_s != HSA_STATUS_SUCCESS) { \
  const char *st_m = ""; hsa_status_string(st_s, &st_m); \
  fprintf(stderr, "FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, st_s, st_m); \
  exit(2); } } while (0)

/* Kernel argument blocks; layouts match kernels.cl. */
struct st_fill_args { uint32_t *out; uint32_t value; uint32_t wg; };
struct st_spin_args { uint32_t *out; uint32_t value; uint32_t wg; uint32_t iters; };
struct st_chain_a_args { uint32_t *b; uint32_t seed; uint32_t wg; };
struct st_chain_b_args { const uint32_t *b; uint32_t *c; uint32_t key; uint32_t wg; };

struct st_kernel { uint64_t object; uint32_t group_size; uint32_t kernarg_size; };

struct st_context {
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t device_pool, karg_pool;
  bool have_gpu, have_device_pool, device_pool_coarse, have_karg_pool;
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
  uint64_t timestamp_frequency;
  void *image;
};

/* Set from the queue error callback (softaql reports its refusals and
 * timeouts through it).  Every wait loop below gives up when it is set. */
static volatile int st_queue_error;

static __attribute__((unused)) void st_queue_error_cb(hsa_status_t status, hsa_queue_t *source,
                                                      void *data) {
  (void)source; (void)data;
  const char *text = "";
  hsa_status_string(status, &text);
  fprintf(stderr, "FAIL queue error callback: 0x%x %s\n", status, text);
  st_queue_error = 1;
}

static double st_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* "--name value" lookup; returns the default when absent.  Unknown options are
 * rejected by st_check_args so a typo cannot silently run the defaults. */
static __attribute__((unused)) uint64_t st_opt(int argc, char **argv, const char *name,
                                               uint64_t fallback) {
  for (int i = 1; i + 1 < argc; ++i)
    if (strcmp(argv[i], name) == 0) {
      char *end = NULL;
      unsigned long long v = strtoull(argv[i + 1], &end, 0);
      if (end == argv[i + 1] || *end != '\0') {
        fprintf(stderr, "bad value for %s: %s\n", name, argv[i + 1]);
        exit(64);
      }
      return v;
    }
  return fallback;
}

static __attribute__((unused)) const char *st_opt_str(int argc, char **argv, const char *name,
                                                      const char *fallback) {
  for (int i = 1; i + 1 < argc; ++i)
    if (strcmp(argv[i], name) == 0) return argv[i + 1];
  return fallback;
}

/* names: NULL-terminated list of accepted "--name" options (all take a value). */
static __attribute__((unused)) void st_check_args(int argc, char **argv, const char *const *names) {
  for (int i = 1; i < argc; i += 2) {
    bool known = false;
    for (int k = 0; names[k] != NULL; ++k) known |= strcmp(argv[i], names[k]) == 0;
    if (!known || i + 1 >= argc) {
      fprintf(stderr, "usage: %s", argv[0]);
      for (int k = 0; names[k] != NULL; ++k) fprintf(stderr, " [%s N]", names[k]);
      fprintf(stderr, "\n");
      exit(64);
    }
  }
}

struct st_pool_walk { struct st_context *ctx; bool is_gpu; };

static hsa_status_t st_pool_cb(hsa_amd_memory_pool_t pool, void *opaque) {
  struct st_pool_walk *walk = opaque;
  struct st_context *ctx = walk->ctx;
  hsa_amd_segment_t segment;
  uint32_t flags = 0;
  bool alloc = false;
  ST_CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment));
  ST_CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags));
  ST_CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                        &alloc));
  if (segment != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  if (walk->is_gpu) {
    /* The coarse-grained GPU pool is the one HSAKMT_PS4_USWC=1 turns into
     * write-combined GTT (same choice as hsa-test/uswc_bw.c). */
    bool coarse = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0;
    if (!ctx->have_device_pool || (coarse && !ctx->device_pool_coarse)) {
      ctx->device_pool = pool;
      ctx->have_device_pool = true;
      ctx->device_pool_coarse = coarse;
    }
  } else if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ctx->have_karg_pool) {
    ctx->karg_pool = pool;
    ctx->have_karg_pool = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t st_agent_cb(hsa_agent_t agent, void *opaque) {
  struct st_context *ctx = opaque;
  hsa_device_type_t type;
  ST_CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  struct st_pool_walk walk = {ctx, type == HSA_DEVICE_TYPE_GPU};
  if (walk.is_gpu && ctx->have_gpu) return HSA_STATUS_SUCCESS;
  ST_CHECK(hsa_amd_agent_iterate_memory_pools(agent, st_pool_cb, &walk));
  if (walk.is_gpu) ctx->gpu = agent, ctx->have_gpu = true;
  return HSA_STATUS_SUCCESS;
}

static void st_init(struct st_context *ctx, const char *code_object) {
  memset(ctx, 0, sizeof(*ctx));
  setvbuf(stdout, NULL, _IOLBF, 0);
  ST_CHECK(hsa_init());
  ST_CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ctx->timestamp_frequency));
  ST_CHECK(hsa_iterate_agents(st_agent_cb, ctx));
  if (!ctx->have_gpu || !ctx->have_device_pool || !ctx->have_karg_pool) {
    fprintf(stderr, "FAIL missing GPU agent, GPU device pool or CPU kernarg pool\n");
    exit(3);
  }
  const char *uswc = getenv("HSAKMT_PS4_USWC");
  printf("env: HSA_SOFTAQL=%s HSAKMT_PS4_USWC=%s HSA_SOFTAQL_WATCHDOG=%s device_pool=%s\n",
         getenv("HSA_SOFTAQL") ? getenv("HSA_SOFTAQL") : "unset", uswc ? uswc : "unset",
         getenv("HSA_SOFTAQL_WATCHDOG") ? getenv("HSA_SOFTAQL_WATCHDOG") : "unset",
         ctx->device_pool_coarse ? "gpu-coarse" : "gpu-other");

  FILE *f = fopen(code_object, "rb");
  if (f == NULL) { perror(code_object); exit(3); }
  if (fseek(f, 0, SEEK_END) != 0) exit(3);
  long bytes = ftell(f);
  if (bytes <= 0 || fseek(f, 0, SEEK_SET) != 0) exit(3);
  ctx->image = malloc((size_t)bytes);
  if (ctx->image == NULL || fread(ctx->image, 1, (size_t)bytes, f) != (size_t)bytes) exit(3);
  fclose(f);
  ST_CHECK(hsa_code_object_reader_create_from_memory(ctx->image, (size_t)bytes, &ctx->reader));
  ST_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                     NULL, &ctx->executable));
  ST_CHECK(hsa_executable_load_agent_code_object(ctx->executable, ctx->gpu, ctx->reader,
                                                 NULL, NULL));
  ST_CHECK(hsa_executable_freeze(ctx->executable, NULL));
}

/* name is the kernel name without ".kd"; host_args is sizeof the host block. */
static struct st_kernel st_get_kernel(struct st_context *ctx, const char *name, size_t host_args) {
  char symbol_name[96];
  hsa_executable_symbol_t symbol;
  struct st_kernel k = {0};
  uint32_t private_size = 0;
  snprintf(symbol_name, sizeof(symbol_name), "%s.kd", name);
  ST_CHECK(hsa_executable_get_symbol_by_name(ctx->executable, symbol_name, &ctx->gpu, &symbol));
  ST_CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                          &k.object));
  ST_CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &private_size));
  ST_CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group_size));
  ST_CHECK(hsa_executable_symbol_get_info(
      symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg_size));
  if (private_size != 0 || k.kernarg_size > host_args) {
    fprintf(stderr, "FAIL kernel %s: private=%u (must be 0) kernarg=%u host block=%zu\n", name,
            private_size, k.kernarg_size, host_args);
    exit(3);
  }
  return k;
}

/* GPU device memory (write-combined under HSAKMT_PS4_USWC=1).  Returns NULL on
 * failure when `fatal` is false. */
static void *st_alloc_device(struct st_context *ctx, size_t bytes, bool fatal) {
  void *ptr = NULL;
  hsa_status_t status = hsa_amd_memory_pool_allocate(ctx->device_pool, bytes, 0, &ptr);
  if (status != HSA_STATUS_SUCCESS) {
    if (!fatal) return NULL;
    ST_CHECK(status);
  }
  return ptr;
}

static void *st_alloc_karg(struct st_context *ctx, size_t bytes) {
  void *ptr = NULL;
  ST_CHECK(hsa_amd_memory_pool_allocate(ctx->karg_pool, bytes, 0, &ptr));
  ST_CHECK(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ptr));
  return ptr;
}

static hsa_queue_t *st_queue_create(struct st_context *ctx, uint32_t packets) {
  hsa_queue_t *queue = NULL;
  ST_CHECK(hsa_queue_create(ctx->gpu, packets, HSA_QUEUE_TYPE_MULTI, st_queue_error_cb, NULL,
                            UINT32_MAX, UINT32_MAX, &queue));
  return queue;
}

/* Queue one 1-D dispatch (barrier bit set).  Blocks only for an AQL slot (and,
 * inside the runtime's doorbell store, for PM4 ring space).  Returns 0, or -1
 * if no AQL slot appeared within timeout_seconds or the queue reported an error. */
static int st_submit(hsa_queue_t *queue, const struct st_kernel *kernel, void *args,
                     hsa_signal_t completion, uint32_t grid, uint32_t workgroup,
                     double timeout_seconds) {
  if (grid == 0 || workgroup == 0 || grid % workgroup != 0) {
    fprintf(stderr, "FAIL test bug: grid %u is not whole workgroups of %u\n", grid, workgroup);
    exit(3);
  }
  uint64_t index = hsa_queue_add_write_index_scacq_screl(queue, 1);
  double deadline = st_now() + timeout_seconds;
  while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
    if (st_queue_error || st_now() >= deadline) return -1;
    sched_yield();
  }
  hsa_kernel_dispatch_packet_t *packet =
      (hsa_kernel_dispatch_packet_t *)queue->base_address + (index & (queue->size - 1));
  /* Keep the slot INVALID until the complete body and setup word are ready. */
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->workgroup_size_x = (uint16_t)workgroup;
  packet->workgroup_size_y = packet->workgroup_size_z = 1;
  packet->grid_size_x = grid;
  packet->grid_size_y = packet->grid_size_z = 1;
  packet->private_segment_size = 0;
  packet->group_segment_size = kernel->group_size;
  packet->kernel_object = kernel->object;
  packet->kernarg_address = args;
  packet->completion_signal = completion;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  __atomic_store_n((uint32_t *)packet, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  return st_queue_error ? -1 : 0;
}

enum { ST_WAIT_OK = 0, ST_WAIT_TIMEOUT = -1, ST_WAIT_NEGATIVE = -2, ST_WAIT_QUEUE_ERROR = -3 };

/* Poll a completion signal until it reads exactly 0.  A negative value is
 * reported at once: softaql writes absolute values, so a signal that started
 * at 1 must never go below 0.  `yield` selects sched_yield between polls. */
static int st_wait_zero(hsa_signal_t signal, double timeout_seconds, bool yield,
                        hsa_signal_value_t *last) {
  double deadline = st_now() + timeout_seconds;
  unsigned spins = 0;
  for (;;) {
    hsa_signal_value_t value = hsa_signal_load_scacquire(signal);
    if (last != NULL) *last = value;
    if (value == 0) return ST_WAIT_OK;
    if (value < 0) return ST_WAIT_NEGATIVE;
    if (st_queue_error) return ST_WAIT_QUEUE_ERROR;
    if (yield) sched_yield();
    if ((++spins & 0x3FF) == 0 && st_now() >= deadline) return ST_WAIT_TIMEOUT;
  }
}

static __attribute__((unused)) const char *st_wait_name(int result) {
  switch (result) {
    case ST_WAIT_OK: return "ok";
    case ST_WAIT_TIMEOUT: return "timeout";
    case ST_WAIT_NEGATIVE: return "negative signal value";
    default: return "queue error";
  }
}

/* Host reference for st_spin. */
static __attribute__((unused)) uint32_t st_spin_ref(uint32_t value, uint32_t iters) {
  uint32_t x = value | 1u;
  for (uint32_t n = 0; n < iters; ++n) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
  }
  return x;
}

static __attribute__((unused)) uint32_t st_chain_a_ref(uint32_t i, uint32_t seed) {
  return (i ^ seed) * 2654435761u + seed;
}

static __attribute__((unused)) uint32_t st_chain_b_ref(uint32_t b, uint32_t key, uint32_t i) {
  return (b ^ key) * 0x85EBCA6Bu + i;
}

/* Exit without tearing anything down: used after a failure, when the GPU may
 * still hold references to our buffers and signals. */
static __attribute__((unused, noreturn)) void st_fail_exit(const char *test) {
  printf("RESULT %s FAIL\n", test);
  fflush(NULL);
  _Exit(1);
}

static __attribute__((unused)) void st_fini(struct st_context *ctx) {
  ST_CHECK(hsa_executable_destroy(ctx->executable));
  ST_CHECK(hsa_code_object_reader_destroy(ctx->reader));
  free(ctx->image);
  ST_CHECK(hsa_shut_down());
}

#endif
