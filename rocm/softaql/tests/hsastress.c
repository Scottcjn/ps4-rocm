#include "hsa_test_common.h"
#include <pthread.h>

enum { PRODUCERS = 2, PER_PRODUCER = 1000, GRID = 64, WG = 64 };

struct producer {
  struct tc_context *ctx;
  hsa_queue_t *queue;
  struct tc_args *args;
  hsa_signal_t *signals;
  uint32_t *output;
  int id;
  int submit_failures;
};

static void *produce(void *opaque) {
  struct producer *p = opaque;
  for (int i = 0; i < PER_PRODUCER; ++i) {
    int dispatch = p->id * PER_PRODUCER + i;
    p->args[dispatch].out = p->output + dispatch * GRID;
    p->args[dispatch].value = 0x10000000u + (uint32_t)dispatch * 0x100u;
    p->args[dispatch].wg = WG;
    uint64_t index = hsa_queue_add_write_index_scacq_screl(p->queue, 1);
    if (tc_submit_dispatch(p->ctx, p->queue, index, &p->args[dispatch],
                           p->signals[dispatch], GRID, WG) != 0)
      ++p->submit_failures;
  }
  return NULL;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  struct tc_context ctx;
  tc_init(&ctx, argc > 1 ? argv[1] : "k.co");
  const int total = PRODUCERS * PER_PRODUCER;
  uint32_t *output = tc_alloc(&ctx, (size_t)total * GRID * sizeof(*output), false);
  struct tc_args *args = tc_alloc(&ctx, (size_t)total * sizeof(*args), true);
  hsa_signal_t *signals = calloc((size_t)total, sizeof(*signals));
  if (signals == NULL) return 3;
  memset(output, 0xCD, (size_t)total * GRID * sizeof(*output));
  for (int i = 0; i < total; ++i) TC_CHECK(hsa_signal_create(1, 0, NULL, &signals[i]));

  hsa_queue_t *queue;
  TC_CHECK(hsa_queue_create(ctx.gpu, 64, HSA_QUEUE_TYPE_MULTI, NULL, NULL,
                            UINT32_MAX, UINT32_MAX, &queue));
  printf("hsastress: queue=%u, producers=%d, dispatches=%d each\n",
         queue->size, PRODUCERS, PER_PRODUCER);

  pthread_t threads[PRODUCERS];
  struct producer producers[PRODUCERS];
  for (int i = 0; i < PRODUCERS; ++i) {
    producers[i] = (struct producer){&ctx, queue, args, signals, output, i, 0};
    if (pthread_create(&threads[i], NULL, produce, &producers[i]) != 0) return 3;
  }
  for (int i = 0; i < PRODUCERS; ++i) pthread_join(threads[i], NULL);

  unsigned submit_failures = 0, timeouts = 0, lost_dispatches = 0, wrong_elements = 0;
  for (int i = 0; i < PRODUCERS; ++i) submit_failures += producers[i].submit_failures;
  double deadline = tc_now() + 30.0;
  for (;;) {
    unsigned pending = 0;
    for (int dispatch = 0; dispatch < total; ++dispatch)
      pending += hsa_signal_load_scacquire(signals[dispatch]) != 0;
    if (pending == 0 || tc_now() >= deadline) { timeouts = pending; break; }
    sched_yield();
  }
  for (int dispatch = 0; dispatch < total; ++dispatch) {
    uint32_t wrong = 0;
    for (uint32_t lane = 0; lane < GRID; ++lane) {
      uint32_t expected = args[dispatch].value + lane;
      if (output[dispatch * GRID + lane] != expected) ++wrong;
    }
    if (wrong != 0) ++lost_dispatches;
    wrong_elements += wrong;
  }
  printf("hsastress: submit_failures=%u timeouts=%u lost_dispatches=%u wrong_elements=%u\n",
         submit_failures, timeouts, lost_dispatches, wrong_elements);

  int failed = submit_failures || timeouts || lost_dispatches;
  if (!timeouts) {
    for (int i = 0; i < total; ++i) TC_CHECK(hsa_signal_destroy(signals[i]));
    TC_CHECK(hsa_queue_destroy(queue));
    TC_CHECK(hsa_amd_memory_pool_free(args));
    TC_CHECK(hsa_amd_memory_pool_free(output));
    tc_fini(&ctx);
  } else {
    fprintf(stderr, "timeouts occurred; leaving live objects intact to avoid late GPU writes\n");
  }
  free(signals);
  printf("RESULT %s\n", failed ? "FAIL" : "OK");
  return failed ? 1 : 0;
}
