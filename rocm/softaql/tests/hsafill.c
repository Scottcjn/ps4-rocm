// Minimal HSA dispatch test for PS4 Pro (gfx701) on ROCr 6.4.4.
// Never calls hsa_memory_copy / hsa_amd_memory_fill (ROCr's gfx7 blit shaders use FLAT).
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#define CHECK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { \
  const char *m_ = ""; hsa_status_string(s_, &m_); \
  fprintf(stderr, "FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, s_, m_); exit(2); } } while (0)

static hsa_agent_t gpu, cpu; static int have_gpu, have_cpu;
static hsa_amd_memory_pool_t gpu_pool, cpu_pool, karg_pool; static int have_gpu_pool, have_cpu_pool, have_karg_pool;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static hsa_status_t pool_cb(hsa_amd_memory_pool_t pool, void *data) {
  int is_gpu = *(int *)data;
  hsa_amd_segment_t seg; uint32_t flags = 0; size_t size = 0; bool alloc = false, all = false;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &size);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &all);
  printf("    pool: segment=%d global_flags=0x%x size=%zu MiB alloc_allowed=%d accessible_by_all=%d\n",
         (int)seg, flags, size >> 20, alloc, all);
  if (seg != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  if (is_gpu) { if (!have_gpu_pool && all) { gpu_pool = pool; have_gpu_pool = 1; } }
  else {
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !have_karg_pool) { karg_pool = pool; have_karg_pool = 1; }
    else if (!have_cpu_pool) { cpu_pool = pool; have_cpu_pool = 1; }
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent_cb(hsa_agent_t a, void *data) {
  char name[64] = {0}, vendor[64] = {0}, isaname[64] = {0}; hsa_device_type_t type; hsa_isa_t isa; uint32_t node = 0;
  hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
  hsa_agent_get_info(a, HSA_AGENT_INFO_VENDOR_NAME, vendor);
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &type);
  hsa_agent_get_info(a, HSA_AGENT_INFO_NODE, &node);
  if (hsa_agent_get_info(a, HSA_AGENT_INFO_ISA, &isa) == HSA_STATUS_SUCCESS)
    hsa_isa_get_info_alt(isa, HSA_ISA_INFO_NAME, isaname);
  printf("  agent: node=%u type=%s name='%s' vendor='%s' isa='%s'\n", node,
         type == HSA_DEVICE_TYPE_GPU ? "GPU" : type == HSA_DEVICE_TYPE_CPU ? "CPU" : "other", name, vendor, isaname);
  if (type == HSA_DEVICE_TYPE_GPU) {
    char prod[64] = {0}; uint32_t cu = 0, q = 0, qsz = 0;
    hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_PRODUCT_NAME, prod);
    hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &cu);
    hsa_agent_get_info(a, HSA_AGENT_INFO_QUEUES_MAX, &q);
    hsa_agent_get_info(a, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qsz);
    printf("    product='%s' compute_units=%u queues_max=%u queue_max_size=%u\n", prod, cu, q, qsz);
  }
  int is_gpu = (type == HSA_DEVICE_TYPE_GPU);
  hsa_amd_agent_iterate_memory_pools(a, pool_cb, &is_gpu);
  if (is_gpu && !have_gpu) { gpu = a; have_gpu = 1; }
  if (type == HSA_DEVICE_TYPE_CPU && !have_cpu) { cpu = a; have_cpu = 1; }
  return HSA_STATUS_SUCCESS;
}

struct args { uint32_t *out; uint32_t value; uint32_t wg; };

static int dispatch(hsa_queue_t *q, uint64_t kobj, uint32_t priv, uint32_t grp, void *karg,
                    hsa_signal_t sig, uint32_t n, uint32_t wg, uint64_t freq, double *secs) {
  hsa_signal_store_relaxed(sig, 1);
  uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
  hsa_kernel_dispatch_packet_t *p = (hsa_kernel_dispatch_packet_t *)q->base_address + (idx & (q->size - 1));
  uint16_t hdr0 = p->header;
  memset((char *)p + 4, 0, sizeof(*p) - 4);
  p->workgroup_size_x = wg; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
  p->grid_size_x = n; p->grid_size_y = 1; p->grid_size_z = 1;
  p->private_segment_size = priv; p->group_segment_size = grp;
  p->kernel_object = kobj; p->kernarg_address = karg; p->completion_signal = sig;
  (void)hdr0;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  double t0 = now();
  __atomic_store_n((uint32_t *)p, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_relaxed(q->doorbell_signal, idx);
  hsa_signal_value_t v = 1;
  for (int i = 0; i < 100 && v != 0; i++)   // up to ~10 s total, never block forever
    v = hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, freq / 10, HSA_WAIT_STATE_BLOCKED);
  *secs = now() - t0;
  return v == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
  const char *co = argc > 1 ? argv[1] : "k.co";
  const uint32_t N = 4096, WG = 64;
  setvbuf(stdout, NULL, _IOLBF, 0);
  double t = now();
  CHECK(hsa_init());
  printf("hsa_init ok (%.3f s)\n", now() - t);
  uint16_t maj = 0, min = 0; uint64_t freq = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &maj); hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MINOR, &min);
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  printf("HSA %u.%u, timestamp freq %lu\n", maj, min, (unsigned long)freq);
  CHECK(hsa_iterate_agents(agent_cb, NULL));
  if (!have_gpu) { fprintf(stderr, "no GPU agent\n"); return 3; }
  if (argc > 2 && !strcmp(argv[2], "info")) { CHECK(hsa_shut_down()); return 0; }

  // Output buffer from a host-accessible pool.
  uint32_t *out = NULL; struct args *karg = NULL;
  if (have_gpu_pool) { printf("out buffer: GPU agent pool (accessible_by_all)\n");
    CHECK(hsa_amd_memory_pool_allocate(gpu_pool, N * sizeof(uint32_t), 0, (void **)&out)); }
  else if (have_cpu_pool) { printf("out buffer: CPU agent pool + allow_access\n");
    CHECK(hsa_amd_memory_pool_allocate(cpu_pool, N * sizeof(uint32_t), 0, (void **)&out));
    CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, out)); }
  else { fprintf(stderr, "no usable pool\n"); return 3; }
  if (have_karg_pool) { CHECK(hsa_amd_memory_pool_allocate(karg_pool, 4096, 0, (void **)&karg)); printf("kernarg: CPU kernarg pool\n"); }
  else if (have_cpu_pool) { CHECK(hsa_amd_memory_pool_allocate(cpu_pool, 4096, 0, (void **)&karg)); printf("kernarg: CPU pool\n"); }
  else { CHECK(hsa_amd_memory_pool_allocate(gpu_pool, 4096, 0, (void **)&karg)); printf("kernarg: GPU pool\n"); }
  if (have_cpu_pool || have_karg_pool) hsa_amd_agents_allow_access(1, &gpu, NULL, karg);
  printf("out=%p karg=%p\n", (void *)out, (void *)karg);

  // Load code object.
  FILE *f = fopen(co, "rb"); if (!f) { perror(co); return 3; }
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  void *img = malloc(sz); if (fread(img, 1, sz, f) != (size_t)sz) return 3; fclose(f);
  hsa_code_object_reader_t rd; hsa_executable_t exe; hsa_executable_symbol_t sym;
  CHECK(hsa_code_object_reader_create_from_memory(img, sz, &rd));
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exe));
  t = now();
  CHECK(hsa_executable_load_agent_code_object(exe, gpu, rd, NULL, NULL));
  printf("code object loaded (%.3f s)\n", now() - t);
  t = now();
  CHECK(hsa_executable_freeze(exe, NULL));
  printf("executable frozen (%.3f s)\n", now() - t);
  CHECK(hsa_executable_get_symbol_by_name(exe, "fill.kd", &gpu, &sym));
  uint64_t kobj = 0; uint32_t priv = 0, grp = 0, kasz = 0;
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj));
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv));
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &grp));
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kasz));
  printf("kernel_object=0x%lx private=%u group=%u kernarg=%u\n", (unsigned long)kobj, priv, grp, kasz);
  if (priv != 0) { fprintf(stderr, "kernel needs scratch (%u), refusing\n", priv); return 3; }

  hsa_queue_t *q; hsa_signal_t sig;
  t = now();
  CHECK(hsa_queue_create(gpu, 4096, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &q));
  printf("queue created (%.3f s) size=%u\n", now() - t, q->size);
  CHECK(hsa_signal_create(1, 0, NULL, &sig));

  int rc = 0;
  const uint32_t vals[3] = {0x11110000u, 0xABCD0000u, 0x5a5a0000u};
  for (int run = 0; run < 3 && rc == 0; run++) {
    memset(out, run == 0 ? 0xEE : 0xDD, N * sizeof(uint32_t));
    karg->out = out; karg->value = vals[run]; karg->wg = WG;
    double secs = 0;
    printf("dispatch %d: value=0x%08x grid=%u wg=%u ...\n", run + 1, vals[run], N, WG);
    if (dispatch(q, kobj, priv, grp, karg, sig, N, WG, freq, &secs)) {
      printf("dispatch %d: TIMEOUT after %.3f s (completion signal never fired)\n", run + 1, secs);
      // still inspect the buffer: tells "kernel ran but no completion" from "nothing ran"
      uint32_t ok = 0; for (uint32_t i = 0; i < N; i++) ok += (out[i] == vals[run] + i);
      printf("dispatch %d: %u/%u elements nevertheless correct; out[0]=0x%08x\n", run + 1, ok, N, out[0]);
      rc = 4; break;
    }
    uint32_t bad = 0, first = 0, stale = 0;
    for (uint32_t i = 0; i < N; i++) if (out[i] != vals[run] + i) {
      if (!bad) { first = i; } bad++;
      if (run > 0 && out[i] == vals[run - 1] + i) stale++; }
    printf("dispatch %d: %s in %.6f s (%u/%u wrong", run + 1, bad ? "MISMATCH" : "CORRECT", secs, bad, N);
    if (bad) printf(", first at %u: got 0x%08x want 0x%08x, %u look like the previous value = stale L1", first, out[first], vals[run] + first, stale);
    printf(")\n");
    if (bad) rc = 5;
  }
  if (rc == 4) { printf("not tearing down after timeout\n"); fflush(stdout); _Exit(rc); }
  CHECK(hsa_signal_destroy(sig));
  CHECK(hsa_queue_destroy(q));
  CHECK(hsa_executable_destroy(exe));
  CHECK(hsa_code_object_reader_destroy(rd));
  CHECK(hsa_amd_memory_pool_free(out)); CHECK(hsa_amd_memory_pool_free(karg));
  CHECK(hsa_shut_down());
  printf("RESULT %s\n", rc ? "FAIL" : "OK");
  return rc;
}
