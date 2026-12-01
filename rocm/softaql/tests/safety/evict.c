/* evict: bit-exact GPU chain under memory pressure.
 *
 * 1. Allocates device "ballast" buffers until GTT use (read from
 *    the amdgpu sysfs files mem_info_gtt_total and mem_info_gtt_used) leaves only
 *    --free-mib free, tagging one word per page.
 * 2. Runs the chain test's A->B pair in a loop (GPU writes B, next dispatch
 *    reads B and writes C), verifying all of C on the CPU after every pair.
 * 3. Meanwhile a CPU thread allocates, touches and frees host memory, and
 *    prints GTT and host-memory numbers once a second (also while the GPU
 *    loop is stuck, so a stall is visible in the log).
 * Stops at the first mismatch, failed wait or queue error.  Finally re-checks
 * the ballast tags and that GTT use returns to its starting value.
 *
 * This program cannot see evictions itself (that needs the KFD sysfs
 * evicted_ms counter or the kernel log; run.sh records the kernel log).
 * All defaults are conservative; every size is an option:
 *
 *   --free-mib N           GTT to leave free after ballast (default 600)
 *   --ballast-mib N        allocate exactly N MiB instead of using sysfs
 *   --max-ballast-mib N    upper bound on ballast (default 8192); ballast also
 *                          stops when host MemAvailable would drop below
 *                          --host-min-avail-mib, or when gtt_used does not
 *                          follow the allocations
 *   --chunk-mib N          ballast allocation unit (default 64)
 *   --elems N              32-bit elements in B and in C (default 262144)
 *   --wg N                 workgroup size, must divide --elems (default 256)
 *   --seconds N            run time of the GPU loop (default 30)
 *   --host-pressure N      1 = run the host allocate/touch/free thread (default 1)
 *   --host-max-mib N       most host memory the thread holds (default 512)
 *   --host-chunk-mib N     host allocation unit (default 32)
 *   --host-min-avail-mib N ballast and the thread back off below this
 *                          MemAvailable (default 1024)
 *   --gtt-slack-mib N      allowed GTT growth over baseline at the end (default 128)
 *   --timeout-s N          per-wait limit for one pair (default 20)
 */
#include "st_common.h"
#include <glob.h>
#include <pthread.h>
#include <sys/mman.h>

#define MIB (1024ull * 1024ull)
enum { PAGE = 4096, MAX_CHUNKS = 4096 };

static char gtt_total_path[512], gtt_used_path[512];
static bool have_gtt;

static long long read_ll(const char *path) {
  FILE *f = fopen(path, "r");
  long long v = -1;
  if (f == NULL) return -1;
  if (fscanf(f, "%lld", &v) != 1) v = -1;
  fclose(f);
  return v;
}

static void find_gtt(void) {
  glob_t g;
  if (glob("/sys/class/drm/card*/device/mem_info_gtt_total", 0, NULL, &g) == 0) {
    for (size_t i = 0; i < g.gl_pathc && !have_gtt; ++i) {
      size_t len = strlen(g.gl_pathv[i]);
      if (len + 1 >= sizeof(gtt_total_path)) continue;
      strcpy(gtt_total_path, g.gl_pathv[i]);
      strcpy(gtt_used_path, g.gl_pathv[i]);
      strcpy(gtt_used_path + len - strlen("total"), "used");
      have_gtt = read_ll(gtt_total_path) > 0 && read_ll(gtt_used_path) >= 0;
    }
    globfree(&g);
  }
}

static long long gtt_total_mib(void) { return have_gtt ? read_ll(gtt_total_path) / (long long)MIB : -1; }
static long long gtt_used_mib(void) { return have_gtt ? read_ll(gtt_used_path) / (long long)MIB : -1; }

static long long mem_available_mib(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  char line[256];
  long long kb = -1;
  if (f == NULL) return -1;
  while (fgets(line, sizeof(line), f) != NULL)
    if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
  fclose(f);
  return kb < 0 ? -1 : kb / 1024;
}

struct monitor {
  bool pressure;
  uint64_t host_max_mib, host_chunk_mib, host_min_avail_mib;
  volatile int stop;
  volatile uint64_t pairs_done;   /* written by the GPU loop */
  volatile uint64_t ballast_mib;
  double t0;
};

static void *monitor_thread(void *opaque) {
  struct monitor *m = opaque;
  void *held[1024];
  unsigned count = 0;
  uint64_t held_mib = 0, cycles = 0;
  const size_t chunk = (size_t)(m->host_chunk_mib * MIB);
  double next_print = st_now();
  while (!m->stop) {
    if (m->pressure) {
      long long avail = mem_available_mib();
      bool room = held_mib + m->host_chunk_mib <= m->host_max_mib && count < 1024 &&
                  avail >= 0 && (uint64_t)avail > m->host_min_avail_mib + m->host_chunk_mib;
      if (room) {
        void *p = mmap(NULL, chunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
          for (size_t off = 0; off < chunk; off += PAGE) ((volatile char *)p)[off] = (char)off;
          held[count++] = p;
          held_mib += m->host_chunk_mib;
        }
      } else if (count != 0) {
        /* Limit reached (or the system is short): give half back, oldest first. */
        unsigned drop = (count + 1) / 2;
        for (unsigned i = 0; i < drop; ++i) munmap(held[i], chunk);
        memmove(held, held + drop, (count - drop) * sizeof(held[0]));
        count -= drop;
        held_mib -= (uint64_t)drop * m->host_chunk_mib;
        ++cycles;
      }
    }
    double now = st_now();
    if (now >= next_print) {
      printf("t=%4.0fs gtt_used=%lld MiB gtt_total=%lld MiB mem_available=%lld MiB "
             "host_held=%llu MiB host_cycles=%llu ballast=%llu MiB pairs=%llu\n",
             now - m->t0, gtt_used_mib(), gtt_total_mib(), mem_available_mib(),
             (unsigned long long)held_mib, (unsigned long long)cycles,
             (unsigned long long)m->ballast_mib, (unsigned long long)m->pairs_done);
      next_print += 1.0;
    }
    struct timespec nap = {0, 50 * 1000 * 1000};
    nanosleep(&nap, NULL);
  }
  for (unsigned i = 0; i < count; ++i) munmap(held[i], chunk);
  return NULL;
}

static uint32_t ballast_tag(unsigned chunk, size_t page) {
  return 0xBA110000u ^ (chunk * 0x9E3779B9u) ^ (uint32_t)(page * 0x85EBCA6Bu);
}

int main(int argc, char **argv) {
  static const char *const names[] = {
      "--free-mib", "--ballast-mib", "--max-ballast-mib", "--chunk-mib", "--elems", "--wg",
      "--seconds", "--host-pressure", "--host-max-mib", "--host-chunk-mib",
      "--host-min-avail-mib", "--gtt-slack-mib", "--timeout-s", "--queue", "--code", NULL};
  st_check_args(argc, argv, names);
  const uint64_t free_mib = st_opt(argc, argv, "--free-mib", 600);
  const uint64_t fixed_ballast = st_opt(argc, argv, "--ballast-mib", UINT64_MAX);
  const uint64_t max_ballast = st_opt(argc, argv, "--max-ballast-mib", 8192);
  const uint64_t chunk_mib = st_opt(argc, argv, "--chunk-mib", 64);
  const uint32_t elems = (uint32_t)st_opt(argc, argv, "--elems", 262144);
  const uint32_t wg = (uint32_t)st_opt(argc, argv, "--wg", 256);
  const double seconds = (double)st_opt(argc, argv, "--seconds", 30);
  const uint64_t gtt_slack = st_opt(argc, argv, "--gtt-slack-mib", 128);
  const double timeout_s = (double)st_opt(argc, argv, "--timeout-s", 20);
  struct monitor mon = {
      .pressure = st_opt(argc, argv, "--host-pressure", 1) != 0,
      .host_max_mib = st_opt(argc, argv, "--host-max-mib", 512),
      .host_chunk_mib = st_opt(argc, argv, "--host-chunk-mib", 32),
      .host_min_avail_mib = st_opt(argc, argv, "--host-min-avail-mib", 1024),
  };
  if (elems == 0 || wg == 0 || wg > 1024 || elems % wg != 0 || chunk_mib == 0 ||
      chunk_mib > 1024 || mon.host_chunk_mib == 0 || mon.host_chunk_mib > 1024) {
    fprintf(stderr, "need --elems a multiple of --wg (<= 1024); chunk sizes 1..1024 MiB\n");
    return 64;
  }

  struct st_context ctx;
  st_init(&ctx, st_opt_str(argc, argv, "--code", "kernels.co"));
  struct st_kernel ka = st_get_kernel(&ctx, "st_chain_a", sizeof(struct st_chain_a_args));
  struct st_kernel kb = st_get_kernel(&ctx, "st_chain_b", sizeof(struct st_chain_b_args));
  find_gtt();
  const long long baseline = gtt_used_mib();
  printf("evict: gtt sysfs %s, baseline used=%lld MiB total=%lld MiB, mem_available=%lld MiB\n",
         have_gtt ? "found" : "NOT found", baseline, gtt_total_mib(), mem_available_mib());

  /* Working buffers first, so the ballast target accounts for them. */
  uint32_t *b = st_alloc_device(&ctx, (size_t)elems * sizeof(*b), true);
  uint32_t *c = st_alloc_device(&ctx, (size_t)elems * sizeof(*c), true);
  struct st_chain_a_args *args_a = st_alloc_karg(&ctx, sizeof(*args_a));
  struct st_chain_b_args *args_b = st_alloc_karg(&ctx, sizeof(*args_b));
  hsa_signal_t signal;
  ST_CHECK(hsa_signal_create(0, 0, NULL, &signal));
  hsa_queue_t *queue = st_queue_create(&ctx, (uint32_t)st_opt(argc, argv, "--queue", 256));

  static uint32_t *ballast[MAX_CHUNKS];
  unsigned chunks = 0;
  const size_t chunk_bytes = (size_t)(chunk_mib * MIB);
  if (fixed_ballast == UINT64_MAX && !have_gtt)
    printf("NOTE no GTT sysfs numbers and no --ballast-mib: running without ballast\n");
  const long long used_before = gtt_used_mib();
  const char *stopped = "target reached";
  for (;;) {
    uint64_t have = (uint64_t)chunks * chunk_mib;
    if (chunks == MAX_CHUNKS || have + chunk_mib > max_ballast) { stopped = "--max-ballast-mib"; break; }
    long long avail = mem_available_mib();
    if (avail >= 0 && (uint64_t)avail < mon.host_min_avail_mib + chunk_mib) {
      stopped = "host MemAvailable at --host-min-avail-mib";
      break;
    }
    if (fixed_ballast != UINT64_MAX) {
      if (have + chunk_mib > fixed_ballast) break;
    } else {
      long long total = gtt_total_mib(), used = gtt_used_mib();
      if (!have_gtt || total < 0 || used < 0) { stopped = "no GTT numbers"; break; }
      if (total - used < (long long)(free_mib + chunk_mib)) break;
      /* If the counter does not follow our allocations, it cannot steer them. */
      if (chunks >= 2 && used - used_before < (long long)(have / 2)) {
        stopped = "gtt_used does not track these allocations (use --ballast-mib)";
        break;
      }
    }
    uint32_t *p = st_alloc_device(&ctx, chunk_bytes, false);
    if (p == NULL) { stopped = "device allocation refused"; break; }
    for (size_t page = 0; page < chunk_bytes / PAGE; ++page)
      p[page * (PAGE / sizeof(uint32_t))] = ballast_tag(chunks, page);
    ballast[chunks++] = p;
  }
  printf("evict: ballast allocation stopped: %s\n", stopped);
  __sync_synchronize();
  mon.ballast_mib = (uint64_t)chunks * chunk_mib;
  printf("evict: ballast=%llu MiB in %u chunks, gtt_used=%lld MiB (free %lld MiB), elems=%u "
         "wg=%u seconds=%.0f host_pressure=%d host_max=%llu MiB host_min_avail=%llu MiB\n",
         (unsigned long long)mon.ballast_mib, chunks, gtt_used_mib(),
         have_gtt ? gtt_total_mib() - gtt_used_mib() : -1, elems, wg, seconds, (int)mon.pressure,
         (unsigned long long)mon.host_max_mib, (unsigned long long)mon.host_min_avail_mib);

  pthread_t thread;
  mon.t0 = st_now();
  if (pthread_create(&thread, NULL, monitor_thread, &mon) != 0) return 3;

  unsigned long long wrong = 0;
  unsigned failures = 0;
  uint64_t pair = 0;
  double longest_pair = 0.0;
  while (st_now() - mon.t0 < seconds) {
    uint32_t seed = (uint32_t)pair * 0x9E3779B9u + 0x7F4A7C15u;
    uint32_t key = (uint32_t)pair * 0xC2B2AE35u + 0x165667B1u;
    hsa_signal_t none = {0};
    *args_a = (struct st_chain_a_args){b, seed, wg};
    *args_b = (struct st_chain_b_args){b, c, key, wg};
    hsa_signal_store_relaxed(signal, 1);
    __sync_synchronize();
    double p0 = st_now();
    if (st_submit(queue, &ka, args_a, none, elems, wg, timeout_s) != 0 ||
        st_submit(queue, &kb, args_b, signal, elems, wg, timeout_s) != 0) {
      fprintf(stderr, "FAIL pair %llu: submit failed\n", (unsigned long long)pair);
      ++failures;
      break;
    }
    hsa_signal_value_t last = 0;
    int r = st_wait_zero(signal, timeout_s, true, &last);
    double took = st_now() - p0;
    if (took > longest_pair) longest_pair = took;
    if (r != ST_WAIT_OK) {
      fprintf(stderr, "FAIL pair %llu wait: %s after %.3f s (signal value %lld)\n",
              (unsigned long long)pair, st_wait_name(r), took, (long long)last);
      ++failures;
      break;
    }
    for (uint32_t i = 0; i < elems; ++i) {
      uint32_t expected = st_chain_b_ref(st_chain_a_ref(i, seed), key, i);
      if (c[i] != expected && wrong++ < 8)
        fprintf(stderr, "mismatch pair %llu elem %u: got 0x%08x expected 0x%08x (b=0x%08x)\n",
                (unsigned long long)pair, i, c[i], expected, b[i]);
    }
    if (wrong != 0) {
      fprintf(stderr, "FAIL pair %llu: %llu wrong elements; gtt_used=%lld MiB "
              "mem_available=%lld MiB; stopping\n", (unsigned long long)pair, wrong,
              gtt_used_mib(), mem_available_mib());
      ++failures;
      break;
    }
    mon.pairs_done = ++pair;
  }
  mon.stop = 1;
  pthread_join(thread, NULL);

  unsigned long long bad_tags = 0;
  if (failures == 0)
    for (unsigned k = 0; k < chunks; ++k)
      for (size_t page = 0; page < chunk_bytes / PAGE; ++page)
        if (ballast[k][page * (PAGE / sizeof(uint32_t))] != ballast_tag(k, page) && bad_tags++ < 8)
          fprintf(stderr, "ballast chunk %u page %zu: tag lost\n", k, page);

  long long final_used = -1;
  bool gtt_leak = false;
  if (failures == 0 && !st_queue_error) {
    for (unsigned k = 0; k < chunks; ++k) ST_CHECK(hsa_amd_memory_pool_free(ballast[k]));
    ST_CHECK(hsa_signal_destroy(signal));
    ST_CHECK(hsa_queue_destroy(queue));
    ST_CHECK(hsa_amd_memory_pool_free(args_b));
    ST_CHECK(hsa_amd_memory_pool_free(args_a));
    ST_CHECK(hsa_amd_memory_pool_free(c));
    ST_CHECK(hsa_amd_memory_pool_free(b));
    final_used = gtt_used_mib();
    gtt_leak = have_gtt && final_used > baseline + (long long)gtt_slack;
  }
  printf("SUMMARY evict pairs=%llu wrong_elements=%llu bad_ballast_tags=%llu failures=%u "
         "queue_error=%d longest_pair=%.1f ms gtt_baseline=%lld MiB gtt_final=%lld MiB%s\n",
         (unsigned long long)pair, wrong, bad_tags, failures, (int)st_queue_error,
         longest_pair * 1e3, baseline, final_used, gtt_leak ? " (GTT did not return to baseline)" : "");
  if (failures || wrong || bad_tags || st_queue_error || gtt_leak || pair == 0)
    st_fail_exit("evict");
  st_fini(&ctx);
  printf("RESULT evict PASS\n");
  return 0;
}
