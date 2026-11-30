#include "hsa_test_common.h"

enum { GRID = 4096, WG = 64 };

static int submit_barrier(hsa_queue_t *queue, uint64_t index,
                          hsa_signal_t dependency) {
  if (tc_wait_queue_slot(queue, index, 10.0) != 0) return -1;
  hsa_barrier_and_packet_t *packet =
      (hsa_barrier_and_packet_t *)queue->base_address + (index & (queue->size - 1));
  // Keep the slot INVALID while another producer's doorbell may translate.
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->dep_signal[0] = dependency;
  uint16_t header = (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  __atomic_store_n(&packet->header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  return 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  struct tc_context ctx;
  tc_init(&ctx, argc > 1 ? argv[1] : "k.co");
  uint32_t *output = tc_alloc(&ctx, GRID * sizeof(*output), false);
  struct tc_args *args = tc_alloc(&ctx, 2 * sizeof(*args), true);
  memset(output, 0xCD, GRID * sizeof(*output));
  args[0] = (struct tc_args){output, 0x11110000u, WG};
  args[1] = (struct tc_args){output, 0x22220000u, WG};
  hsa_signal_t first, second;
  TC_CHECK(hsa_signal_create(1, 0, NULL, &first));
  TC_CHECK(hsa_signal_create(1, 0, NULL, &second));
  hsa_queue_t *queue;
  TC_CHECK(hsa_queue_create(ctx.gpu, 64, HSA_QUEUE_TYPE_MULTI, NULL, NULL,
                            UINT32_MAX, UINT32_MAX, &queue));

  uint64_t first_index = hsa_queue_add_write_index_scacq_screl(queue, 1);
  if (tc_submit_dispatch(&ctx, queue, first_index, &args[0], first, GRID, WG) != 0)
    return 4;
  uint64_t barrier_index = hsa_queue_add_write_index_scacq_screl(queue, 1);
  if (submit_barrier(queue, barrier_index, first) != 0) return 4;
  uint64_t second_index = hsa_queue_add_write_index_scacq_screl(queue, 1);
  if (tc_submit_dispatch(&ctx, queue, second_index, &args[1], second, GRID, WG) != 0)
    return 4;

  int timeout = tc_wait_signal(&ctx, second, 10.0) != 0;
  uint32_t wrong = 0, first_pattern = 0;
  for (uint32_t i = 0; i < GRID; ++i) {
    if (output[i] != args[1].value + i) ++wrong;
    if (output[i] == args[0].value + i) ++first_pattern;
  }
  printf("hsabarrier: first_signal=%lld second_signal=%lld wrong=%u first_pattern=%u\n",
         (long long)hsa_signal_load_scacquire(first),
         (long long)hsa_signal_load_scacquire(second), wrong, first_pattern);
  int failed = timeout || hsa_signal_load_scacquire(first) != 0 || wrong != 0;

  if (!timeout) {
    TC_CHECK(hsa_signal_destroy(second));
    TC_CHECK(hsa_signal_destroy(first));
    TC_CHECK(hsa_queue_destroy(queue));
    TC_CHECK(hsa_amd_memory_pool_free(args));
    TC_CHECK(hsa_amd_memory_pool_free(output));
    tc_fini(&ctx);
  } else {
    fprintf(stderr, "completion timeout; leaving live objects intact to avoid late GPU writes\n");
  }
  printf("RESULT %s\n", failed ? "FAIL" : "OK");
  return failed ? 1 : 0;
}
