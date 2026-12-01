/* chain: GPU-write -> GPU-read visibility across consecutive dispatches.
 * Kernel A writes device buffer B; the next dispatch (barrier bit set) reads
 * B and writes device buffer C.  B is reused by every pair with new data, so a
 * read that sees stale contents produces a wrong C.  Under HSAKMT_PS4_USWC=1
 * both buffers are write-combined GTT.
 *
 *   --pairs N      A/B pairs in total (default 1000)
 *   --batch N      pairs queued before each wait+verify (default 1); pairs of
 *                  one batch all reuse the same B and get their own C region
 *   --elems N      32-bit elements per buffer (default 4096)
 *   --wg N         workgroup size, must divide --elems (default 256)
 *   --offsets N    1 = shift B by a different element offset per pair, like a
 *                  KV append (default 1); 0 = fixed address
 *   --timeout-s N  per-wait limit (default 10)
 */
#include "st_common.h"

enum { MAX_OFFSET = 61 };

int main(int argc, char **argv) {
  static const char *const names[] = {"--pairs", "--batch", "--elems", "--wg", "--offsets",
                                      "--timeout-s", "--queue", "--code", NULL};
  st_check_args(argc, argv, names);
  const uint32_t pairs = (uint32_t)st_opt(argc, argv, "--pairs", 1000);
  const uint32_t batch = (uint32_t)st_opt(argc, argv, "--batch", 1);
  const uint32_t elems = (uint32_t)st_opt(argc, argv, "--elems", 4096);
  const uint32_t wg = (uint32_t)st_opt(argc, argv, "--wg", 256);
  const bool offsets = st_opt(argc, argv, "--offsets", 1) != 0;
  const double timeout_s = (double)st_opt(argc, argv, "--timeout-s", 10);
  const uint32_t queue_packets = (uint32_t)st_opt(argc, argv, "--queue", 256);
  if (elems == 0 || wg == 0 || wg > 1024 || elems % wg != 0 || batch == 0 ||
      2ull * batch > queue_packets || pairs == 0) {
    fprintf(stderr, "need --elems a multiple of --wg (<= 1024) and 2*--batch <= --queue\n");
    return 64;
  }

  struct st_context ctx;
  st_init(&ctx, st_opt_str(argc, argv, "--code", "kernels.co"));
  struct st_kernel ka = st_get_kernel(&ctx, "st_chain_a", sizeof(struct st_chain_a_args));
  struct st_kernel kb = st_get_kernel(&ctx, "st_chain_b", sizeof(struct st_chain_b_args));

  uint32_t *b = st_alloc_device(&ctx, ((size_t)elems + MAX_OFFSET) * sizeof(*b), true);
  uint32_t *c = st_alloc_device(&ctx, (size_t)batch * elems * sizeof(*c), true);
  struct st_chain_a_args *args_a = st_alloc_karg(&ctx, (size_t)batch * sizeof(*args_a));
  struct st_chain_b_args *args_b = st_alloc_karg(&ctx, (size_t)batch * sizeof(*args_b));
  uint32_t *seeds = calloc(batch, sizeof(*seeds)), *keys = calloc(batch, sizeof(*keys));
  if (seeds == NULL || keys == NULL) return 3;
  hsa_signal_t signal;
  ST_CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = st_queue_create(&ctx, queue_packets);
  printf("chain: pairs=%u batch=%u elems=%u wg=%u offsets=%d b=%p c=%p\n", pairs, batch, elems,
         wg, (int)offsets, (void *)b, (void *)c);

  unsigned long long wrong = 0;
  unsigned bad_pairs = 0, wait_failures = 0, submit_failures = 0;
  uint32_t done = 0;
  double t0 = st_now();
  while (done < pairs && bad_pairs == 0 && wait_failures == 0 && submit_failures == 0) {
    uint32_t n = pairs - done < batch ? pairs - done : batch;
    for (size_t i = 0; i < (size_t)n * elems; ++i) c[i] = 0xCDCDCDCDu;
    hsa_signal_store_relaxed(signal, 1);
    for (uint32_t k = 0; k < n; ++k) {
      uint32_t pair = done + k;
      seeds[k] = pair * 0x9E3779B9u + 0x7F4A7C15u;
      keys[k] = pair * 0xC2B2AE35u + 0x165667B1u;
      uint32_t *b_view = b + (offsets ? pair % (MAX_OFFSET + 1) : 0);
      args_a[k] = (struct st_chain_a_args){b_view, seeds[k], wg};
      args_b[k] = (struct st_chain_b_args){b_view, c + (size_t)k * elems, keys[k], wg};
    }
    __sync_synchronize();
    for (uint32_t k = 0; k < n && submit_failures == 0; ++k) {
      hsa_signal_t none = {0};
      if (st_submit(queue, &ka, &args_a[k], none, elems, wg, timeout_s) != 0 ||
          st_submit(queue, &kb, &args_b[k], k == n - 1 ? signal : none, elems, wg, timeout_s) != 0)
        ++submit_failures;
    }
    if (submit_failures != 0) break;
    hsa_signal_value_t last = 0;
    int r = st_wait_zero(signal, timeout_s, true, &last);
    if (r != ST_WAIT_OK) {
      fprintf(stderr, "FAIL pair %u wait: %s (signal value %lld)\n", done + n - 1, st_wait_name(r),
              (long long)last);
      ++wait_failures;
      break;
    }
    for (uint32_t k = 0; k < n; ++k) {
      unsigned bad = 0;
      const uint32_t *out = c + (size_t)k * elems;
      for (uint32_t i = 0; i < elems; ++i) {
        uint32_t expected = st_chain_b_ref(st_chain_a_ref(i, seeds[k]), keys[k], i);
        if (out[i] != expected && bad++ < 4)
          fprintf(stderr, "mismatch pair %u elem %u: got 0x%08x expected 0x%08x\n", done + k, i,
                  out[i], expected);
      }
      if (bad != 0) ++bad_pairs;
      wrong += bad;
    }
    done += n;
  }
  double seconds = st_now() - t0;
  printf("SUMMARY chain pairs_done=%u/%u bad_pairs=%u wrong_elements=%llu wait_failures=%u "
         "submit_failures=%u queue_error=%d %.1f us/pair\n", done, pairs, bad_pairs, wrong,
         wait_failures, submit_failures, (int)st_queue_error, done ? seconds * 1e6 / done : 0.0);
  if (bad_pairs || wait_failures || submit_failures || st_queue_error || done != pairs)
    st_fail_exit("chain");

  ST_CHECK(hsa_signal_destroy(signal));
  ST_CHECK(hsa_queue_destroy(queue));
  ST_CHECK(hsa_amd_memory_pool_free(args_b));
  ST_CHECK(hsa_amd_memory_pool_free(args_a));
  ST_CHECK(hsa_amd_memory_pool_free(c));
  ST_CHECK(hsa_amd_memory_pool_free(b));
  st_fini(&ctx);
  free(seeds);
  free(keys);
  printf("RESULT chain PASS\n");
  return 0;
}
