/* sigchurn: completion-signal recycling.  softaql writes absolute signal
 * values from a table of in-flight signals; a signal that is reset to 1 and
 * reused the instant it reads 0 (before the previous packet is retired) must
 * still complete at exactly 0, never -1.
 *
 * Each round queues 1..burst-max dispatches, each with a signal taken from a
 * small pool, then waits for every one of them.  Pool slots are used twice in
 * a row before rotating, so half of all reuses are "same signal as the
 * dispatch that just completed" (the tight case) and the rest are older.
 *
 *   --dispatches N  total dispatches (default 100000)
 *   --pool N        signals in the pool (default 4)
 *   --burst-max N   dispatches per round, random 1..N (default 1); must be
 *                   <= --pool so no signal is shared by two in-flight packets
 *   --yield N       1 = sched_yield between polls; 0 = pure spin, which
 *                   reuses the signal soonest (default 0)
 *   --timeout-s N   per-wait limit (default 5, the softaql deadline)
 *   --seed N        burst-size random seed (default 1)
 */
#include "st_common.h"

enum { LANES = 64 };

int main(int argc, char **argv) {
  static const char *const names[] = {"--dispatches", "--pool", "--burst-max", "--yield",
                                      "--timeout-s", "--seed", "--queue", "--code", NULL};
  st_check_args(argc, argv, names);
  const uint64_t total = st_opt(argc, argv, "--dispatches", 100000);
  const uint32_t pool = (uint32_t)st_opt(argc, argv, "--pool", 4);
  const uint32_t burst_max = (uint32_t)st_opt(argc, argv, "--burst-max", 1);
  const bool yield = st_opt(argc, argv, "--yield", 0) != 0;
  const double timeout_s = (double)st_opt(argc, argv, "--timeout-s", 5);
  uint32_t rng = (uint32_t)st_opt(argc, argv, "--seed", 1) | 1u;
  const uint32_t queue_packets = (uint32_t)st_opt(argc, argv, "--queue", 256);
  if (pool == 0 || pool > 4096 || burst_max == 0 || burst_max > pool ||
      burst_max > queue_packets) {
    fprintf(stderr, "need 1 <= --burst-max <= --pool <= 4096 and --burst-max <= --queue\n");
    return 64;
  }

  struct st_context ctx;
  st_init(&ctx, st_opt_str(argc, argv, "--code", "kernels.co"));
  struct st_kernel fill = st_get_kernel(&ctx, "st_fill", sizeof(struct st_fill_args));
  uint32_t *out = st_alloc_device(&ctx, (size_t)pool * LANES * sizeof(*out), true);
  struct st_fill_args *args = st_alloc_karg(&ctx, (size_t)pool * sizeof(*args));
  hsa_signal_t *signals = calloc(pool, sizeof(*signals));
  uint32_t *slot_of = calloc(burst_max, sizeof(*slot_of));
  if (signals == NULL || slot_of == NULL) return 3;
  /* Created at 0: every use below stores 1 first, like a recycled signal. */
  for (uint32_t i = 0; i < pool; ++i) ST_CHECK(hsa_signal_create(0, 0, NULL, &signals[i]));
  hsa_queue_t *queue = st_queue_create(&ctx, queue_packets);
  printf("sigchurn: dispatches=%llu pool=%u burst_max=%u wait=%s timeout=%.0f s\n",
         (unsigned long long)total, pool, burst_max, yield ? "yield" : "spin", timeout_s);

  uint64_t done = 0, uses = 0, negatives = 0, timeouts = 0, wrong = 0, submit_failures = 0;
  double longest_wait = 0.0, t0 = st_now(), next_report = t0 + 5.0;
  while (done < total && !negatives && !timeouts && !wrong && !submit_failures) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    uint32_t burst = 1 + rng % burst_max;
    if (burst > total - done) burst = (uint32_t)(total - done);
    for (uint32_t k = 0; k < burst; ++k) {
      /* 0,0,1,1,2,2,...: distinct within a burst because burst <= pool. */
      uint32_t slot = burst == 1 ? (uint32_t)((uses / 2) % pool) : (uint32_t)(uses % pool);
      ++uses;
      slot_of[k] = slot;
      args[slot].out = out + (size_t)slot * LANES;
      args[slot].value = (uint32_t)(done + k) * 0x100u + 0x40000000u;
      args[slot].wg = LANES;
      hsa_signal_store_relaxed(signals[slot], 1);
    }
    __sync_synchronize();
    for (uint32_t k = 0; k < burst; ++k)
      if (st_submit(queue, &fill, &args[slot_of[k]], signals[slot_of[k]], LANES, LANES,
                    timeout_s) != 0) {
        ++submit_failures;
        break;
      }
    if (submit_failures) break;
    for (uint32_t k = 0; k < burst; ++k) {
      uint32_t slot = slot_of[k];
      hsa_signal_value_t last = 0;
      double w0 = st_now();
      int r = st_wait_zero(signals[slot], timeout_s, yield, &last);
      double waited = st_now() - w0;
      if (waited > longest_wait) longest_wait = waited;
      if (r == ST_WAIT_NEGATIVE) {
        ++negatives;
        fprintf(stderr, "FAIL dispatch %llu: signal %u went negative: %lld (0x%016llx)\n",
                (unsigned long long)(done + k), slot, (long long)last, (unsigned long long)last);
      } else if (r != ST_WAIT_OK) {
        ++timeouts;
        fprintf(stderr, "FAIL dispatch %llu: signal %u wait: %s after %.3f s (value %lld)\n",
                (unsigned long long)(done + k), slot, st_wait_name(r), waited, (long long)last);
      }
    }
    if (negatives || timeouts) break;
    for (uint32_t k = 0; k < burst; ++k) {
      uint32_t slot = slot_of[k];
      for (uint32_t lane = 0; lane < LANES; ++lane)
        if (out[(size_t)slot * LANES + lane] != args[slot].value + lane && wrong++ < 8)
          fprintf(stderr, "mismatch dispatch %llu lane %u: got 0x%08x expected 0x%08x\n",
                  (unsigned long long)(done + k), lane, out[(size_t)slot * LANES + lane],
                  args[slot].value + lane);
    }
    done += burst;
    if (st_now() >= next_report) {
      printf("progress: %llu/%llu dispatches, longest wait %.3f ms\n", (unsigned long long)done,
             (unsigned long long)total, longest_wait * 1e3);
      next_report += 5.0;
    }
  }
  double seconds = st_now() - t0;

  /* A wrong late write would land after the wait that saw 0: look again. */
  if (!negatives && !timeouts && !submit_failures) {
    struct timespec settle = {0, 20 * 1000 * 1000};
    nanosleep(&settle, NULL);
    for (uint32_t i = 0; i < pool; ++i) {
      hsa_signal_value_t value = hsa_signal_load_scacquire(signals[i]);
      if (value != 0) {
        ++negatives;
        fprintf(stderr, "FAIL signal %u reads %lld after the run (expected 0)\n", i,
                (long long)value);
      }
    }
  }
  printf("SUMMARY sigchurn dispatches_done=%llu/%llu negatives=%llu timeouts=%llu "
         "wrong_elements=%llu submit_failures=%llu queue_error=%d longest_wait=%.3f ms "
         "%.1f us/dispatch\n", (unsigned long long)done, (unsigned long long)total,
         (unsigned long long)negatives, (unsigned long long)timeouts, (unsigned long long)wrong,
         (unsigned long long)submit_failures, (int)st_queue_error, longest_wait * 1e3,
         done ? seconds * 1e6 / (double)done : 0.0);
  if (negatives || timeouts || wrong || submit_failures || st_queue_error || done != total)
    st_fail_exit("sigchurn");

  for (uint32_t i = 0; i < pool; ++i) ST_CHECK(hsa_signal_destroy(signals[i]));
  ST_CHECK(hsa_queue_destroy(queue));
  ST_CHECK(hsa_amd_memory_pool_free(args));
  ST_CHECK(hsa_amd_memory_pool_free(out));
  st_fini(&ctx);
  free(signals);
  free(slot_of);
  printf("RESULT sigchurn PASS\n");
  return 0;
}
