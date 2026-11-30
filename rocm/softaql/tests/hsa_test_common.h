#ifndef SOFTAQL_HSA_TEST_COMMON_H
#define SOFTAQL_HSA_TEST_COMMON_H

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TC_CHECK(x) do { hsa_status_t tc_s = (x); if (tc_s != HSA_STATUS_SUCCESS) { \
  const char *tc_m = ""; hsa_status_string(tc_s, &tc_m); \
  fprintf(stderr, "FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, tc_s, tc_m); \
  exit(2); } } while (0)

struct tc_args { uint32_t *out; uint32_t value; uint32_t wg; };

struct tc_context {
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t gpu_pool, cpu_pool, karg_pool;
  bool have_gpu, have_gpu_pool, have_cpu_pool, have_karg_pool;
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
  uint64_t kernel_object;
  uint32_t private_size, group_size;
  uint64_t timestamp_frequency;
  void *image;
};

static double tc_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

struct tc_pool_data { struct tc_context *ctx; bool is_gpu; };

static hsa_status_t tc_pool_cb(hsa_amd_memory_pool_t pool, void *opaque) {
  struct tc_pool_data *data = opaque;
  struct tc_context *ctx = data->ctx;
  bool is_gpu = data->is_gpu;
  hsa_amd_segment_t segment;
  uint32_t flags = 0;
  bool alloc = false, all = false;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &all);
  if (segment != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  if (is_gpu) {
    if (!ctx->have_gpu_pool && all) ctx->gpu_pool = pool, ctx->have_gpu_pool = true;
  } else if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ctx->have_karg_pool) {
    ctx->karg_pool = pool, ctx->have_karg_pool = true;
  } else if (!ctx->have_cpu_pool) {
    ctx->cpu_pool = pool, ctx->have_cpu_pool = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t tc_agent_cb(hsa_agent_t agent, void *opaque) {
  struct tc_context *ctx = opaque;
  hsa_device_type_t type;
  TC_CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  struct tc_pool_data data = {ctx, type == HSA_DEVICE_TYPE_GPU};
  TC_CHECK(hsa_amd_agent_iterate_memory_pools(agent, tc_pool_cb, &data));
  if (type == HSA_DEVICE_TYPE_GPU && !ctx->have_gpu)
    ctx->gpu = agent, ctx->have_gpu = true;
  return HSA_STATUS_SUCCESS;
}

static void tc_init(struct tc_context *ctx, const char *code_object) {
  memset(ctx, 0, sizeof(*ctx));
  TC_CHECK(hsa_init());
  TC_CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY,
                               &ctx->timestamp_frequency));
  TC_CHECK(hsa_iterate_agents(tc_agent_cb, ctx));
  if (!ctx->have_gpu || (!ctx->have_gpu_pool && !ctx->have_cpu_pool) ||
      (!ctx->have_karg_pool && !ctx->have_cpu_pool && !ctx->have_gpu_pool)) {
    fprintf(stderr, "no usable GPU or allocation pools\n");
    exit(3);
  }

  FILE *f = fopen(code_object, "rb");
  if (f == NULL) { perror(code_object); exit(3); }
  if (fseek(f, 0, SEEK_END) != 0) exit(3);
  long bytes = ftell(f);
  if (bytes <= 0 || fseek(f, 0, SEEK_SET) != 0) exit(3);
  ctx->image = malloc((size_t)bytes);
  if (ctx->image == NULL || fread(ctx->image, 1, (size_t)bytes, f) != (size_t)bytes) exit(3);
  fclose(f);

  TC_CHECK(hsa_code_object_reader_create_from_memory(ctx->image, (size_t)bytes, &ctx->reader));
  TC_CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL,
                                     HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL,
                                     &ctx->executable));
  TC_CHECK(hsa_executable_load_agent_code_object(ctx->executable, ctx->gpu, ctx->reader,
                                                  NULL, NULL));
  TC_CHECK(hsa_executable_freeze(ctx->executable, NULL));
  hsa_executable_symbol_t symbol;
  TC_CHECK(hsa_executable_get_symbol_by_name(ctx->executable, "fill.kd", &ctx->gpu, &symbol));
  TC_CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ctx->kernel_object));
  TC_CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &ctx->private_size));
  TC_CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &ctx->group_size));
  if (ctx->private_size != 0) {
    fprintf(stderr, "fill kernel unexpectedly needs %u bytes of scratch\n", ctx->private_size);
    exit(3);
  }
}

static void *tc_alloc(struct tc_context *ctx, size_t bytes, bool kernarg) {
  hsa_amd_memory_pool_t pool;
  bool allow = false;
  if (kernarg && ctx->have_karg_pool) pool = ctx->karg_pool, allow = true;
  else if (!kernarg && ctx->have_gpu_pool) pool = ctx->gpu_pool;
  else if (ctx->have_cpu_pool) pool = ctx->cpu_pool, allow = true;
  else pool = ctx->gpu_pool;
  void *ptr = NULL;
  TC_CHECK(hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr));
  if (allow) TC_CHECK(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ptr));
  return ptr;
}

static int tc_wait_queue_slot(hsa_queue_t *queue, uint64_t index, double timeout_seconds) {
  double deadline = tc_now() + timeout_seconds;
  while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
    if (tc_now() >= deadline) return -1;
    sched_yield();
  }
  return 0;
}

static int tc_submit_dispatch(struct tc_context *ctx, hsa_queue_t *queue, uint64_t index,
                              struct tc_args *args, hsa_signal_t completion,
                              uint32_t grid, uint32_t workgroup) {
  if (tc_wait_queue_slot(queue, index, 10.0) != 0) return -1;
  hsa_kernel_dispatch_packet_t *packet =
      (hsa_kernel_dispatch_packet_t *)queue->base_address + (index & (queue->size - 1));
  // Keep the slot INVALID until the complete body and setup word are ready.
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->workgroup_size_x = workgroup;
  packet->workgroup_size_y = packet->workgroup_size_z = 1;
  packet->grid_size_x = grid;
  packet->grid_size_y = packet->grid_size_z = 1;
  packet->private_segment_size = ctx->private_size;
  packet->group_segment_size = ctx->group_size;
  packet->kernel_object = ctx->kernel_object;
  packet->kernarg_address = args;
  packet->completion_signal = completion;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  __atomic_store_n((uint32_t *)packet, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  return 0;
}

static __attribute__((unused)) int tc_wait_signal(struct tc_context *ctx, hsa_signal_t signal,
                                                   double seconds) {
  uint64_t ticks = (uint64_t)(seconds * (double)ctx->timestamp_frequency);
  return hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, ticks,
                                    HSA_WAIT_STATE_BLOCKED) == 0 ? 0 : -1;
}

static void tc_fini(struct tc_context *ctx) {
  TC_CHECK(hsa_executable_destroy(ctx->executable));
  TC_CHECK(hsa_code_object_reader_destroy(ctx->reader));
  free(ctx->image);
  TC_CHECK(hsa_shut_down());
}

#endif
