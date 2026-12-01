/* ringfull: queue far more dispatches than softaql's 4096-dword PM4 ring can
 * hold (about 136-178 signal-bearing dispatches) before waiting once, so the
 * producer has to go through the runtime's ring-full wait.  Every dispatch
 * writes value+lane into its own 64-word slot.
 *
 *   --dispatches N   dispatches per round (default 2000)
 *   --rounds N       repeat count (default 1)
 *   --queue N        AQL queue packets, power of two (default 4096)
 *   --spin-iters N   0 = trivial fill kernel (default); >0 = spin kernel doing
 *                    N xorshift rounds per lane (about 40000 for ~200 us; the
 *                    per-kernel time is printed so it can be tuned)
 *   --signals N      1 = one completion signal per dispatch (default),
 *                    0 = only the last dispatch carries a signal
 *   --timeout-s N    limit for the single wait of a round (default 60)
 */
#include "st_common.h"

enum { LANES = 64 };

int main(int argc, char **argv) {
  static const char *const names[] = {"--dispatches", "--rounds", "--queue", "--spin-iters",
                                      "--signals", "--timeout-s", "--code", NULL};
  st_check_args(argc, argv, names);
  const uint32_t total = (uint32_t)st_opt(argc, argv, "--dispatches", 2000);
  const uint32_t rounds = (uint32_t)st_opt(argc, argv, "--rounds", 1);
  const uint32_t queue_packets = (uint32_t)st_opt(argc, argv, "--queue", 4096);
  const uint32_t iters = (uint32_t)st_opt(argc, argv, "--spin-iters", 0);
  const bool each_signal = st_opt(argc, argv, "--signals", 1) != 0;
  const double timeout_s = (double)st_opt(argc, argv, "--timeout-s", 60);
  if (total == 0 || total > queue_packets || total > (1u << 20)) {
    fprintf(stderr, "--dispatches must be 1..min(--queue, 1048576): all are queued before the wait\n");
    return 64;
  }

  struct st_context ctx;
  st_init(&ctx, st_opt_str(argc, argv, "--code", "kernels.co"));
  struct st_kernel fill = st_get_kernel(&ctx, "st_fill", sizeof(struct st_fill_args));
  struct st_kernel spin = st_get_kernel(&ctx, "st_spin", sizeof(struct st_spin_args));

  uint32_t *slots = st_alloc_device(&ctx, (size_t)total * LANES * sizeof(*slots), true);
  struct st_spin_args *args = st_alloc_karg(&ctx, (size_t)total * sizeof(*args));
  const uint32_t signal_count = each_signal ? total : 1;
  hsa_signal_t *signals = calloc(signal_count, sizeof(*signals));
  uint32_t *expect = calloc(total, sizeof(*expect));
  if (signals == NULL || expect == NULL) return 3;
  for (uint32_t i = 0; i < signal_count; ++i) ST_CHECK(hsa_signal_create(1, 0, NULL, &signals[i]));
  hsa_queue_t *queue = st_queue_create(&ctx, queue_packets);
  printf("ringfull: dispatches=%u rounds=%u queue=%u kernel=%s spin_iters=%u signals=%s\n", total,
         rounds, queue->size, iters ? "st_spin" : "st_fill", iters, each_signal ? "each" : "last");

  unsigned failures = 0;
  uint64_t worst_outstanding = 0;
  for (uint32_t round = 0; round < rounds && failures == 0; ++round) {
    for (size_t i = 0; i < (size_t)total * LANES; ++i) slots[i] = 0xCDCDCDCDu;
    for (uint32_t i = 0; i < signal_count; ++i) hsa_signal_store_relaxed(signals[i], 1);
    for (uint32_t d = 0; d < total; ++d) {
      uint32_t value = 0x10000000u + round * 0x01000000u + d * 0x100u;
      args[d].out = slots + (size_t)d * LANES;
      args[d].value = value;
      args[d].wg = LANES;
      args[d].iters = iters;
      expect[d] = iters ? st_spin_ref(value, iters) : value;
    }
    __sync_synchronize();

    unsigned submit_failures = 0, blocked = 0;
    double longest_submit = 0.0;
    uint64_t outstanding_max = 0;
    double t0 = st_now();
    for (uint32_t d = 0; d < total; ++d) {
      hsa_signal_t signal = {0};
      if (each_signal) signal = signals[d];
      else if (d == total - 1) signal = signals[0];
      double s0 = st_now();
      if (st_submit(queue, iters ? &spin : &fill, &args[d], signal, LANES, LANES, timeout_s) != 0) {
        ++submit_failures;
        break;
      }
      double took = st_now() - s0;
      if (took > longest_submit) longest_submit = took;
      if (took > 1e-3) ++blocked;
      uint64_t outstanding = hsa_queue_load_write_index_relaxed(queue) -
                             hsa_queue_load_read_index_relaxed(queue);
      if (outstanding > outstanding_max) outstanding_max = outstanding;
    }
    double t_submit = st_now() - t0;
    if (outstanding_max > worst_outstanding) worst_outstanding = outstanding_max;

    /* The one wait: every signal must reach exactly 0. */
    unsigned timeouts = 0, negatives = 0;
    if (submit_failures == 0) {
      double deadline = st_now() + timeout_s;
      for (uint32_t i = signal_count; i-- > 0 && timeouts == 0 && negatives == 0;) {
        double left = deadline - st_now();
        hsa_signal_value_t last = 0;
        int r = st_wait_zero(signals[i], left > 0.001 ? left : 0.001, true, &last);
        if (r == ST_WAIT_NEGATIVE) {
          ++negatives;
          fprintf(stderr, "FAIL signal %u went negative: %lld\n", i, (long long)last);
        } else if (r != ST_WAIT_OK) {
          ++timeouts;
          fprintf(stderr, "FAIL waiting for signal %u: %s (value %lld)\n", i, st_wait_name(r),
                  (long long)last);
        }
      }
    }
    double t_total = st_now() - t0;

    unsigned lost = 0, wrong = 0;
    if (submit_failures == 0 && timeouts == 0) {
      for (uint32_t d = 0; d < total; ++d) {
        unsigned bad = 0;
        for (uint32_t lane = 0; lane < LANES; ++lane)
          if (slots[(size_t)d * LANES + lane] != expect[d] + lane) ++bad;
        if (bad != 0 && lost++ < 8)
          fprintf(stderr, "mismatch dispatch %u: %u/%u lanes wrong, lane0 got 0x%08x expected 0x%08x\n",
                  d, bad, (unsigned)LANES, slots[(size_t)d * LANES], expect[d]);
        wrong += bad;
      }
    }
    printf("round %u: submit %.1f ms, total %.1f ms (%.1f us/dispatch), longest submit %.3f ms, "
           "submits>1ms %u, max outstanding %llu, submit_failures=%u timeouts=%u negatives=%u "
           "lost_dispatches=%u wrong_elements=%u queue_error=%d\n",
           round, t_submit * 1e3, t_total * 1e3, t_total * 1e6 / total, longest_submit * 1e3,
           blocked, (unsigned long long)outstanding_max, submit_failures, timeouts, negatives,
           lost, wrong, (int)st_queue_error);
    failures += submit_failures + timeouts + negatives + lost + (st_queue_error ? 1 : 0);
  }

  /* 4095 usable ring dwords / 30 dwords per signal+event dispatch = 136. */
  if (worst_outstanding < 137)
    printf("NOTE max outstanding %llu < 137: the PM4 ring probably never filled; "
           "use --spin-iters to slow the kernels\n", (unsigned long long)worst_outstanding);
  printf("SUMMARY ringfull dispatches=%u rounds=%u max_outstanding=%llu failures=%u\n", total,
         rounds, (unsigned long long)worst_outstanding, failures);
  if (failures != 0) st_fail_exit("ringfull");

  for (uint32_t i = 0; i < signal_count; ++i) ST_CHECK(hsa_signal_destroy(signals[i]));
  ST_CHECK(hsa_queue_destroy(queue));
  ST_CHECK(hsa_amd_memory_pool_free(args));
  ST_CHECK(hsa_amd_memory_pool_free(slots));
  st_fini(&ctx);
  free(signals);
  free(expect);
  printf("RESULT ringfull PASS\n");
  return 0;
}
