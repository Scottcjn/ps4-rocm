/* lbench: per-dispatch launch cost and cache-coherence checks for softaql.
 *
 *   lbench <lb.co> bench    [options]   timing matrix (us per dispatch, host wall clock)
 *   lbench <lb.co> chain    [steps]     bit-exact chained test, agent-scope dispatches   PASS/FAIL
 *   lbench <lb.co> karg     [rounds]    kernarg rewritten in place between dispatches    PASS/FAIL
 *   lbench <lb.co> kargline [rounds]    kernargs sharing cache lines, written late       PASS/FAIL
 *   lbench <lb.co> cpuwrite [rounds]    CPU rewrites kernel input between dispatches     INFO + PASS/FAIL
 *   lbench <lb.co> readback [rounds]    CPU reads output before any system-scope flush   INFO + PASS/FAIL
 *   lbench <lb.co> verify               chain + karg + kargline + cpuwrite + readback
 *
 * bench options (default: the full matrix):
 *   --kernel=empty|one   --batch=N   --barrier=0|1   --scope=system|agent|none
 *   --wait=barrier|poll  --reps=N    --csv
 *
 * Each bench configuration uses its own queue, so with HSA_SOFTAQL_TS=1 the
 * runtime's "softaql-ts:" summary printed at queue destroy belongs to the
 * "## config" line printed just before it.
 *
 * No test here can hand the GPU a wild pointer: every kernarg slot holds valid
 * buffer pointers and an in-range index before the first dispatch, and only
 * scalar fields change afterwards.  A coherence failure shows up as wrong
 * data, which the CPU check reports.
 */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { hsa_status_t lb_s = (x); if (lb_s != HSA_STATUS_SUCCESS) { \
  const char *lb_m = ""; hsa_status_string(lb_s, &lb_m); \
  fprintf(stderr, "FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, lb_s, lb_m); \
  exit(2); } } while (0)

enum { WG = 64, TIMEOUT_S = 10 };
enum { K_EMPTY, K_ONE, K_PUT, K_STEP, K_COUNT };
static const char *const kernel_names[K_COUNT] = {"empty", "one", "put", "step"};

struct kernel { uint64_t object; uint32_t private_size, group_size; };

struct args_one  { uint32_t *out; uint32_t value; };
struct args_put  { uint32_t *out; uint32_t value; uint32_t index; };
struct args_step { const uint32_t *in; uint32_t *out; uint32_t salt; uint32_t wg; };
/* One kernarg per 64-byte line where a test wants no line sharing. */
union slot_put  { struct args_put a;  char pad[64]; };
union slot_step { struct args_step a; char pad[64]; };

struct context {
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t gpu_pool, cpu_pool, karg_pool;
  bool have_gpu, have_gpu_pool, have_cpu_pool, have_karg_pool;
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
  struct kernel kernels[K_COUNT];
  void *image;
};

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

struct pool_data { struct context *ctx; bool is_gpu; };

static hsa_status_t pool_cb(hsa_amd_memory_pool_t pool, void *opaque) {
  struct pool_data *data = opaque;
  struct context *ctx = data->ctx;
  hsa_amd_segment_t segment;
  uint32_t flags = 0;
  bool alloc = false, all = false;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &all);
  if (segment != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  if (data->is_gpu) {
    if (!ctx->have_gpu_pool && all) ctx->gpu_pool = pool, ctx->have_gpu_pool = true;
  } else if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ctx->have_karg_pool) {
    ctx->karg_pool = pool, ctx->have_karg_pool = true;
  } else if (!ctx->have_cpu_pool) {
    ctx->cpu_pool = pool, ctx->have_cpu_pool = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent_cb(hsa_agent_t agent, void *opaque) {
  struct context *ctx = opaque;
  hsa_device_type_t type;
  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  struct pool_data data = {ctx, type == HSA_DEVICE_TYPE_GPU};
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, pool_cb, &data));
  if (type == HSA_DEVICE_TYPE_GPU && !ctx->have_gpu) ctx->gpu = agent, ctx->have_gpu = true;
  return HSA_STATUS_SUCCESS;
}

static void init(struct context *ctx, const char *code_object) {
  memset(ctx, 0, sizeof(*ctx));
  CHECK(hsa_init());
  CHECK(hsa_iterate_agents(agent_cb, ctx));
  if (!ctx->have_gpu || (!ctx->have_gpu_pool && !ctx->have_cpu_pool)) {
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

  CHECK(hsa_code_object_reader_create_from_memory(ctx->image, (size_t)bytes, &ctx->reader));
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  NULL, &ctx->executable));
  CHECK(hsa_executable_load_agent_code_object(ctx->executable, ctx->gpu, ctx->reader, NULL, NULL));
  CHECK(hsa_executable_freeze(ctx->executable, NULL));
  for (int k = 0; k < K_COUNT; ++k) {
    char name[32];
    snprintf(name, sizeof(name), "%s.kd", kernel_names[k]);
    hsa_executable_symbol_t symbol;
    CHECK(hsa_executable_get_symbol_by_name(ctx->executable, name, &ctx->gpu, &symbol));
    CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                         &ctx->kernels[k].object));
    CHECK(hsa_executable_symbol_get_info(symbol,
        HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &ctx->kernels[k].private_size));
    CHECK(hsa_executable_symbol_get_info(symbol,
        HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &ctx->kernels[k].group_size));
    if (ctx->kernels[k].private_size != 0) {
      fprintf(stderr, "kernel %s unexpectedly needs scratch\n", kernel_names[k]);
      exit(3);
    }
  }
}

static void *alloc(struct context *ctx, size_t bytes, bool kernarg) {
  hsa_amd_memory_pool_t pool;
  bool allow = false;
  if (kernarg && ctx->have_karg_pool) pool = ctx->karg_pool, allow = true;
  else if (!kernarg && ctx->have_gpu_pool) pool = ctx->gpu_pool;
  else if (ctx->have_cpu_pool) pool = ctx->cpu_pool, allow = true;
  else pool = ctx->gpu_pool;
  void *ptr = NULL;
  CHECK(hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr));
  if (allow) CHECK(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ptr));
  return ptr;
}

/* A hung wait must not be followed by teardown: late GPU writes would land in freed memory. */
static void die_timeout(const char *what) {
  fprintf(stderr, "TIMEOUT waiting for %s; leaving live objects intact\n", what);
  printf("RESULT FAIL (timeout)\n");
  fflush(NULL);
  _Exit(4);
}

static uint64_t reserve(hsa_queue_t *queue) {
  uint64_t index = hsa_queue_add_write_index_scacq_screl(queue, 1);
  double deadline = now() + TIMEOUT_S;
  while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
    if (now() >= deadline) die_timeout("a queue slot");
    sched_yield();
  }
  return index;
}

static uint16_t make_header(unsigned type, unsigned barrier, unsigned acquire, unsigned release) {
  return (uint16_t)((type << HSA_PACKET_HEADER_TYPE) | (barrier << HSA_PACKET_HEADER_BARRIER) |
                    (acquire << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                    (release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

/* Grid is 1-D and a whole number of WG-sized work groups. */
static uint64_t dispatch(hsa_queue_t *queue, const struct kernel *kernel, void *kernarg,
                         uint32_t grid, unsigned barrier, unsigned scope) {
  uint64_t index = reserve(queue);
  hsa_kernel_dispatch_packet_t *packet =
      (hsa_kernel_dispatch_packet_t *)queue->base_address + (index & (queue->size - 1));
  /* Keep the slot INVALID until the complete body and setup word are ready. */
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->workgroup_size_x = WG;
  packet->workgroup_size_y = packet->workgroup_size_z = 1;
  packet->grid_size_x = grid;
  packet->grid_size_y = packet->grid_size_z = 1;
  packet->private_segment_size = kernel->private_size;
  packet->group_segment_size = kernel->group_size;
  packet->kernel_object = kernel->object;
  packet->kernarg_address = kernarg;
  uint16_t header = make_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, scope, scope);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  __atomic_store_n((uint32_t *)packet, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  return index;
}

/* Wait for retirement without any completion signal, so nothing flushes L2. */
static void poll_retired(hsa_queue_t *queue, uint64_t index) {
  double deadline = now() + TIMEOUT_S;
  while (hsa_queue_load_read_index_scacquire(queue) <= index) {
    if (now() >= deadline) die_timeout("the queue read index");
  }
}

/* System-scope barrier-AND with a completion signal: the same shape as a CLR
 * sync.  Returns once the CPU sees the signal (pure user-mode polling). */
static void flush(hsa_queue_t *queue, hsa_signal_t signal) {
  hsa_signal_store_screlease(signal, 1);
  uint64_t index = reserve(queue);
  hsa_barrier_and_packet_t *packet =
      (hsa_barrier_and_packet_t *)queue->base_address + (index & (queue->size - 1));
  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->completion_signal = signal;
  uint16_t header = make_header(HSA_PACKET_TYPE_BARRIER_AND, 1, HSA_FENCE_SCOPE_SYSTEM,
                                HSA_FENCE_SCOPE_SYSTEM);
  __atomic_store_n(&packet->header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  double deadline = now() + TIMEOUT_S;
  while (hsa_signal_load_scacquire(signal) != 0) {
    if (now() >= deadline) die_timeout("the barrier completion signal");
  }
  /* The signal is written just before the packet retires; reusing it earlier
   * would let the runtime count it down from an in-flight value. */
  poll_retired(queue, index);
}

static hsa_queue_t *make_queue(struct context *ctx, uint32_t packets) {
  hsa_queue_t *queue;
  CHECK(hsa_queue_create(ctx->gpu, packets, HSA_QUEUE_TYPE_MULTI, NULL, NULL, UINT32_MAX,
                         UINT32_MAX, &queue));
  return queue;
}

static const char *scope_name(unsigned scope) {
  return scope == HSA_FENCE_SCOPE_SYSTEM ? "system" : scope == HSA_FENCE_SCOPE_AGENT ? "agent" : "none";
}

static uint32_t step_cpu(uint32_t in, uint32_t salt, uint32_t i) {
  return in * 1664525u + 1013904223u + salt + i;
}

/* ---- bench ------------------------------------------------------------- */

struct bench_opts {
  int kernel, batch, barrier, scope, reps;   /* -1 = sweep */
  bool wait_poll, csv;
};

static void bench_one(struct context *ctx, int kernel, int batch, unsigned barrier,
                      unsigned scope, const struct bench_opts *o, hsa_signal_t signal,
                      uint32_t *out, struct args_one *args) {
  int reps = o->reps > 0 ? o->reps : batch >= 1000 ? 5 : batch >= 100 ? 20 : batch >= 10 ? 100 : 500;
  hsa_queue_t *queue = make_queue(ctx, 2048);
  const struct kernel *k = &ctx->kernels[kernel];
  uint32_t value = 0;
  double total = 0, submit = 0, best = 1e30;
  /* Warm-up: first dispatch pays one-time costs on every path. */
  for (int rep = -1; rep < reps; ++rep) {
    uint64_t last = 0;
    double t0 = now();
    for (int i = 0; i < batch; ++i) {
      void *karg = NULL;
      if (kernel == K_ONE) {
        args[i].value = ++value;   /* slots were given a valid `out` before the first dispatch */
        karg = &args[i];
      }
      last = dispatch(queue, k, karg, WG, barrier, scope);
    }
    double t1 = now();
    if (o->wait_poll) poll_retired(queue, last);
    else flush(queue, signal);
    double t2 = now();
    if (rep < 0) continue;
    total += t2 - t0;
    submit += t1 - t0;
    if (t2 - t0 < best) best = t2 - t0;
  }
  if (o->wait_poll) flush(queue, signal);   /* make the last write CPU-visible */
  bool ok = kernel != K_ONE || out[0] == value;
  double n = (double)reps * batch;
  if (o->csv)
    printf("%s,%d,%u,%s,%s,%d,%.3f,%.3f,%.3f,%s\n", kernel_names[kernel], batch, barrier,
           scope_name(scope), o->wait_poll ? "poll" : "barrier", reps, total / n * 1e6,
           best / batch * 1e6, submit / n * 1e6, ok ? "ok" : "WRONG");
  else
    printf("%-5s batch=%-4d barrier=%u scope=%-6s wait=%-7s reps=%-3d  %8.3f us/dispatch  "
           "(best %8.3f, cpu submit %7.3f)  %s\n", kernel_names[kernel], batch, barrier,
           scope_name(scope), o->wait_poll ? "poll" : "barrier", reps, total / n * 1e6,
           best / batch * 1e6, submit / n * 1e6, ok ? "ok" : "WRONG DATA");
  fflush(stdout);
  fprintf(stderr, "## config kernel=%s batch=%d barrier=%u scope=%s wait=%s\n", kernel_names[kernel],
          batch, barrier, scope_name(scope), o->wait_poll ? "poll" : "barrier");
  CHECK(hsa_queue_destroy(queue));   /* HSA_SOFTAQL_TS summary is printed here */
}

static int run_bench(struct context *ctx, const struct bench_opts *o) {
  static const int batches[] = {1, 10, 100, 1000};
  static const unsigned scopes[] = {HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_AGENT};
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  uint32_t *out = alloc(ctx, 4096, false);
  int max_batch = o->batch > 0 ? o->batch : 1000;
  struct args_one *args = alloc(ctx, (size_t)max_batch * sizeof(*args), true);
  memset(out, 0, 4096);
  for (int i = 0; i < max_batch; ++i) args[i] = (struct args_one){out, 0};
  if (o->csv) printf("kernel,batch,barrier,scope,wait,reps,us_per_dispatch,best_us,cpu_submit_us,data\n");
  for (int kernel = K_EMPTY; kernel <= K_ONE; ++kernel) {
    if (o->kernel >= 0 && o->kernel != kernel) continue;
    for (unsigned s = 0; s < 2; ++s) {
      unsigned scope = o->scope >= 0 ? (unsigned)o->scope : scopes[s];
      for (unsigned barrier = 0; barrier < 2; ++barrier) {
        if (o->barrier >= 0 && (unsigned)o->barrier != barrier) continue;
        for (unsigned b = 0; b < 4; ++b) {
          int batch = o->batch > 0 ? o->batch : batches[b];
          bench_one(ctx, kernel, batch, barrier, scope, o, signal, out, args);
          if (o->batch > 0) break;
        }
      }
      if (o->scope >= 0) break;
    }
  }
  CHECK(hsa_signal_destroy(signal));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(out));
  return 0;
}

/* ---- verify ------------------------------------------------------------ */

/* Kernel B reads kernel A's output, `steps` times, agent scope, no signals;
 * the CPU reads only after a system-scope barrier.  The CPU-written input is
 * consumed by a system-scope first dispatch, as CLR does after a host copy. */
static int test_chain(struct context *ctx, int steps, uint32_t elems) {
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = make_queue(ctx, 256);
  uint32_t *buf[2] = {alloc(ctx, (size_t)elems * 4, false), alloc(ctx, (size_t)elems * 4, false)};
  union slot_step *args = alloc(ctx, (size_t)steps * sizeof(*args), true);
  uint32_t *expect = malloc((size_t)elems * 4);
  if (expect == NULL) exit(3);
  int failed = 0;
  for (int round = 0; round < 3; ++round) {
    for (uint32_t i = 0; i < elems; ++i) buf[0][i] = expect[i] = i * 2654435761u + (uint32_t)round;
    memset(buf[1], 0xCD, (size_t)elems * 4);
    for (int s = 0; s < steps; ++s) {
      uint32_t salt = (uint32_t)(round * 1000 + s);
      args[s].a = (struct args_step){buf[s & 1], buf[(s + 1) & 1], salt, WG};
      dispatch(queue, &ctx->kernels[K_STEP], &args[s], elems, 1,
               s == 0 ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
      for (uint32_t i = 0; i < elems; ++i) expect[i] = step_cpu(expect[i], salt, i);
    }
    flush(queue, signal);
    const uint32_t *result = buf[steps & 1];
    uint32_t wrong = 0, first = 0;
    for (uint32_t i = 0; i < elems; ++i)
      if (result[i] != expect[i] && wrong++ == 0) first = i;
    printf("chain: elems=%u steps=%d round=%d wrong=%u%s", elems, steps, round, wrong,
           wrong ? "" : "\n");
    if (wrong) printf(" first=%u got=0x%08x want=0x%08x\n", first, result[first], expect[first]);
    failed |= wrong != 0;
  }
  free(expect);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(buf[1]));
  CHECK(hsa_amd_memory_pool_free(buf[0]));
  CHECK(hsa_signal_destroy(signal));
  return failed;
}

/* One kernarg slot, rewritten by the CPU after each dispatch retires.  The
 * GPU has read that very cache line before each rewrite, so a cache that
 * still serves the old line makes the kernel store the old value/index. */
static int test_karg(struct context *ctx, int rounds, unsigned scope) {
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = make_queue(ctx, 256);
  uint32_t *out = alloc(ctx, (size_t)rounds * 4, false);
  union slot_put *args = alloc(ctx, sizeof(*args), true);
  memset(out, 0xCD, (size_t)rounds * 4);
  args->a = (struct args_put){out, 0, 0};
  flush(queue, signal);
  for (int r = 0; r < rounds; ++r) {
    args->a.value = 0xA5000000u + (uint32_t)r;
    args->a.index = (uint32_t)r;
    poll_retired(queue, dispatch(queue, &ctx->kernels[K_PUT], args, WG, 1, scope));
  }
  flush(queue, signal);
  uint32_t wrong = 0;
  for (int r = 0; r < rounds; ++r) wrong += out[r] != 0xA5000000u + (uint32_t)r;
  printf("karg: scope=%s rounds=%d stale=%u\n", scope_name(scope), rounds, wrong);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(out));
  CHECK(hsa_signal_destroy(signal));
  return wrong != 0;
}

/* Kernargs packed four to a 64-byte line, value written just before its own
 * dispatch (what a kernarg pool does).  Pointers and indices are in place
 * before the first dispatch; a stale line yields the poison value. */
static int test_kargline(struct context *ctx, int rounds, unsigned scope) {
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = make_queue(ctx, 256);
  uint32_t *out = alloc(ctx, (size_t)rounds * 4, false);
  struct args_put *args = alloc(ctx, (size_t)rounds * sizeof(*args), true);
  memset(out, 0xCD, (size_t)rounds * 4);
  for (int r = 0; r < rounds; ++r) args[r] = (struct args_put){out, 0xDEAD0000u, (uint32_t)r};
  flush(queue, signal);
  for (int r = 0; r < rounds; ++r) {
    args[r].value = 0x5A000000u + (uint32_t)r;
    poll_retired(queue, dispatch(queue, &ctx->kernels[K_PUT], &args[r], WG, 1, scope));
  }
  flush(queue, signal);
  uint32_t wrong = 0;
  for (int r = 0; r < rounds; ++r) wrong += out[r] != 0x5A000000u + (uint32_t)r;
  printf("kargline: scope=%s rounds=%d stale=%u\n", scope_name(scope), rounds, wrong);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(out));
  CHECK(hsa_signal_destroy(signal));
  return wrong != 0;
}

/* Dispatch A reads `in`; the CPU then rewrites `in`; dispatch B (given scope)
 * reads it again.  System scope must see the new data.  Agent scope is not
 * required to: its count only says whether the GPU caches hide CPU writes. */
static uint32_t test_cpuwrite(struct context *ctx, int rounds, unsigned scope) {
  enum { ELEMS = 4096 };
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = make_queue(ctx, 256);
  uint32_t *in = alloc(ctx, ELEMS * 4, false), *out = alloc(ctx, ELEMS * 4, false);
  union slot_step *args = alloc(ctx, 2 * sizeof(*args), true);
  args[0].a = (struct args_step){in, out, 1, WG};
  args[1].a = (struct args_step){in, out, 2, WG};
  uint32_t stale_rounds = 0;
  for (int r = 0; r < rounds; ++r) {
    for (uint32_t i = 0; i < ELEMS; ++i) in[i] = 0x10000000u + (uint32_t)r * 7919u + i;
    poll_retired(queue, dispatch(queue, &ctx->kernels[K_STEP], &args[0], ELEMS, 1,
                                 HSA_FENCE_SCOPE_SYSTEM));
    for (uint32_t i = 0; i < ELEMS; ++i) in[i] = 0x20000000u + (uint32_t)r * 104729u + i;
    dispatch(queue, &ctx->kernels[K_STEP], &args[1], ELEMS, 1, scope);
    flush(queue, signal);
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < ELEMS; ++i) wrong += out[i] != step_cpu(in[i], 2, i);
    stale_rounds += wrong != 0;
  }
  printf("cpuwrite: scope=%s rounds=%d rounds_with_stale_input=%u\n", scope_name(scope), rounds,
         stale_rounds);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(out));
  CHECK(hsa_amd_memory_pool_free(in));
  CHECK(hsa_signal_destroy(signal));
  return stale_rounds;
}

/* The CPU reads kernel output right after retirement (no signal, so no
 * system-scope flush yet), then again after a system-scope barrier.  The
 * second read must be exact.  The first, for agent scope, only says whether
 * GPU writes can sit in L2 out of the CPU's sight. */
static int test_readback(struct context *ctx, int rounds, unsigned scope, uint32_t *early_out) {
  enum { ELEMS = 4096 };
  hsa_signal_t signal;
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  hsa_queue_t *queue = make_queue(ctx, 256);
  uint32_t *in = alloc(ctx, ELEMS * 4, false), *out = alloc(ctx, ELEMS * 4, false);
  union slot_step *args = alloc(ctx, sizeof(*args), true);
  args->a = (struct args_step){in, out, 0, WG};
  for (uint32_t i = 0; i < ELEMS; ++i) in[i] = i * 40503u;
  memset(out, 0xCD, ELEMS * 4);
  flush(queue, signal);
  uint32_t early = 0, late = 0;
  for (int r = 0; r < rounds; ++r) {
    args->a.salt = (uint32_t)r + 1;   /* same-slot rewrite: `karg` must pass first */
    poll_retired(queue, dispatch(queue, &ctx->kernels[K_STEP], args, ELEMS, 1,
                                 r == 0 ? HSA_FENCE_SCOPE_SYSTEM : scope));
    uint32_t wrong = 0;
    for (uint32_t i = 0; i < ELEMS; ++i) wrong += out[i] != step_cpu(in[i], (uint32_t)r + 1, i);
    early += wrong != 0;
    flush(queue, signal);
    wrong = 0;
    for (uint32_t i = 0; i < ELEMS; ++i) wrong += out[i] != step_cpu(in[i], (uint32_t)r + 1, i);
    late += wrong != 0;
  }
  printf("readback: scope=%s rounds=%d wrong_before_flush=%u wrong_after_flush=%u\n",
         scope_name(scope), rounds, early, late);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(out));
  CHECK(hsa_amd_memory_pool_free(in));
  CHECK(hsa_signal_destroy(signal));
  *early_out = early;
  return late != 0;
}

static int result(const char *name, int failed) {
  printf("RESULT %s %s\n", name, failed ? "FAIL" : "OK");
  fflush(stdout);
  return failed;
}

static int usage(void) {
  fprintf(stderr,
          "usage: lbench <lb.co> bench [--kernel=empty|one] [--batch=N] [--barrier=0|1]\n"
          "                            [--scope=system|agent|none] [--wait=barrier|poll] [--reps=N] [--csv]\n"
          "       lbench <lb.co> chain|karg|kargline|cpuwrite|readback [count]\n"
          "       lbench <lb.co> verify\n");
  return 64;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (argc < 3) return usage();
  const char *mode = argv[2];
  int count = argc > 3 && argv[3][0] != '-' ? atoi(argv[3]) : 0;
  struct bench_opts o = {-1, -1, -1, -1, 0, false, false};
  for (int i = 3; i < argc; ++i) {
    const char *a = argv[i];
    if (!strcmp(a, "--kernel=empty")) o.kernel = K_EMPTY;
    else if (!strcmp(a, "--kernel=one")) o.kernel = K_ONE;
    else if (!strncmp(a, "--batch=", 8)) o.batch = atoi(a + 8);
    else if (!strncmp(a, "--barrier=", 10)) o.barrier = atoi(a + 10) != 0;
    else if (!strcmp(a, "--scope=system")) o.scope = HSA_FENCE_SCOPE_SYSTEM;
    else if (!strcmp(a, "--scope=agent")) o.scope = HSA_FENCE_SCOPE_AGENT;
    else if (!strcmp(a, "--scope=none")) o.scope = HSA_FENCE_SCOPE_NONE;
    else if (!strcmp(a, "--wait=poll")) o.wait_poll = true;
    else if (!strcmp(a, "--wait=barrier")) o.wait_poll = false;
    else if (!strncmp(a, "--reps=", 7)) o.reps = atoi(a + 7);
    else if (!strcmp(a, "--csv")) o.csv = true;
    else if (a[0] == '-') return usage();
  }
  if (o.batch == 0 || o.batch > 1000000 || count < 0 || count > 1000000) return usage();

  struct context ctx;
  init(&ctx, argv[1]);
  int failed = 0;
  uint32_t early = 0;
  bool all = !strcmp(mode, "verify");
  if (!strcmp(mode, "bench")) {
    failed = run_bench(&ctx, &o);
  } else if (all || !strcmp(mode, "karg") || !strcmp(mode, "kargline") || !strcmp(mode, "chain") ||
             !strcmp(mode, "cpuwrite") || !strcmp(mode, "readback")) {
    /* Order matters: kernarg visibility first, everything else depends on it. */
    if (all || !strcmp(mode, "karg")) {
      int f = test_karg(&ctx, count ? count : 256, HSA_FENCE_SCOPE_SYSTEM);
      f |= test_karg(&ctx, count ? count : 256, HSA_FENCE_SCOPE_AGENT);
      failed |= result("karg", f);
    }
    if (all || !strcmp(mode, "kargline")) {
      int f = test_kargline(&ctx, count ? count : 256, HSA_FENCE_SCOPE_SYSTEM);
      f |= test_kargline(&ctx, count ? count : 256, HSA_FENCE_SCOPE_AGENT);
      failed |= result("kargline", f);
    }
    if (all || !strcmp(mode, "chain")) {
      int f = test_chain(&ctx, count ? count : 64, 4096);
      f |= test_chain(&ctx, count ? count : 64, 1u << 20);
      failed |= result("chain", f);
    }
    if (all || !strcmp(mode, "cpuwrite")) {
      int f = test_cpuwrite(&ctx, count ? count : 32, HSA_FENCE_SCOPE_SYSTEM) != 0;
      uint32_t agent = test_cpuwrite(&ctx, count ? count : 32, HSA_FENCE_SCOPE_AGENT);
      printf("INFO cpuwrite: agent-scope dispatch %s CPU-rewritten input\n",
             agent ? "MISSED (GPU caches hide CPU writes; system scope is required after them)"
                   : "saw (no stale input observed)");
      failed |= result("cpuwrite", f);
    }
    if (all || !strcmp(mode, "readback")) {
      int f = test_readback(&ctx, count ? count : 32, HSA_FENCE_SCOPE_SYSTEM, &early);
      f |= test_readback(&ctx, count ? count : 32, HSA_FENCE_SCOPE_AGENT, &early);
      printf("INFO readback: agent-scope output %s before the system-scope flush\n",
             early ? "was NOT CPU-visible (L2 write-back matters)" : "was already CPU-visible");
      failed |= result("readback", f);
    }
  } else {
    return usage();
  }

  CHECK(hsa_executable_destroy(ctx.executable));
  CHECK(hsa_code_object_reader_destroy(ctx.reader));
  free(ctx.image);
  CHECK(hsa_shut_down());
  printf("RESULT %s\n", failed ? "FAIL" : "OK");
  return failed ? 1 : 0;
}
