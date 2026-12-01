/* Which SH_MEM_CONFIG.ALIGNMENT_MODE does this process's VMID run with?
 * Answered from behaviour, no register access.
 *
 * The kernel (align_probe.cl) does, per work item, one buffer_load_dword and
 * one buffer_store_dword at byte offset (id & 3) of the item's 16-byte slot.
 *   UNALIGNED mode: the access uses the address as given.
 *   DWORD mode:     the low two address bits are dropped, so the access lands
 *                   on the slot's first dword.
 * The host builds both predictions and prints one of
 *   ALIGN_MODE=DWORD | ALIGN_MODE=UNALIGNED | ALIGN_MODE=UNEXPECTED
 * Offset-0 items are the control: both models agree there, so a mismatch on
 * them means the test itself is broken (-> UNEXPECTED).
 *
 * usage: align_probe [align_probe.co [DWORD|UNALIGNED]]
 * exit:  0 definite mode (and equal to the expected one, if given),
 *        1 definite mode but not the expected one, 5 UNEXPECTED. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { \
  const char *m_ = ""; hsa_status_string(s_, &m_); \
  fprintf(stderr, "FAIL %s:%d %s: 0x%x %s\n", __FILE__, __LINE__, #x, s_, m_); \
  exit(2); } } while (0)

enum { GRID = 256, WG = 64, SLOT = 16, BYTES = GRID * SLOT };

struct state {
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t gpu_coarse, karg;
  bool have_gpu, have_gpu_coarse, have_karg;
};

struct pool_walk { struct state *s; bool gpu; };

static hsa_status_t pool_cb(hsa_amd_memory_pool_t pool, void *opaque)
{
  struct pool_walk *walk = opaque;
  hsa_amd_segment_t segment;
  uint32_t flags = 0;
  bool alloc = false;

  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment));
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags));
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc));
  if (segment != HSA_AMD_SEGMENT_GLOBAL || !alloc)
    return HSA_STATUS_SUCCESS;
  if (walk->gpu && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) &&
      !walk->s->have_gpu_coarse) {
    walk->s->gpu_coarse = pool;
    walk->s->have_gpu_coarse = true;
  }
  if (!walk->gpu && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) &&
      !walk->s->have_karg) {
    walk->s->karg = pool;
    walk->s->have_karg = true;
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t agent_cb(hsa_agent_t agent, void *opaque)
{
  struct state *s = opaque;
  hsa_device_type_t type;
  struct pool_walk walk;

  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  walk.s = s;
  walk.gpu = type == HSA_DEVICE_TYPE_GPU;
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, pool_cb, &walk));
  if (walk.gpu && !s->have_gpu) {
    s->gpu = agent;
    s->have_gpu = true;
  }
  return HSA_STATUS_SUCCESS;
}

static void *load_file(const char *path, size_t *size)
{
  FILE *f = fopen(path, "rb");
  void *data;
  long length;

  if (!f) { perror(path); exit(3); }
  if (fseek(f, 0, SEEK_END) || (length = ftell(f)) <= 0 || fseek(f, 0, SEEK_SET))
    exit(3);
  data = malloc((size_t)length);
  if (!data || fread(data, 1, (size_t)length, f) != (size_t)length)
    exit(3);
  fclose(f);
  *size = (size_t)length;
  return data;
}

struct kernargs {
  const uint8_t *src;
  uint8_t *dst;
  uint32_t *loaded;
};

static void dispatch(hsa_queue_t *queue, uint64_t kernel, uint32_t group_size,
                     struct kernargs *args, hsa_signal_t signal, uint64_t frequency)
{
  uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
  hsa_kernel_dispatch_packet_t *packet =
      (hsa_kernel_dispatch_packet_t *)queue->base_address + (index & (queue->size - 1));
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER);
  uint16_t setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;

  memset((char *)packet + sizeof(uint32_t), 0, sizeof(*packet) - sizeof(uint32_t));
  packet->workgroup_size_x = WG;
  packet->workgroup_size_y = packet->workgroup_size_z = 1;
  packet->grid_size_x = GRID;
  packet->grid_size_y = packet->grid_size_z = 1;
  packet->group_segment_size = group_size;
  packet->kernel_object = kernel;
  packet->kernarg_address = args;
  packet->completion_signal = signal;
  hsa_signal_store_relaxed(signal, 1);
  __atomic_store_n((uint32_t *)packet, header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)index);
  if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, frequency * 10,
                                HSA_WAIT_STATE_BLOCKED) != 0) {
    fprintf(stderr, "FAIL probe dispatch timed out\n");
    exit(4);
  }
}

/* Must match align_probe.cl. */
static uint32_t slot_offset(uint32_t id) { return id * SLOT + (id & 3u); }
static uint32_t store_value(uint32_t id) { return 0xE0C0A080u + (id & 31u) * 0x01010101u; }
static uint8_t src_byte(uint32_t k) { return (uint8_t)(k * 37u + 11u); }
/* dst starts with bytes < 0x80; every stored byte is >= 0x80. */
static uint8_t dst_byte(uint32_t k) { return (uint8_t)((k * 37u + 11u) & 0x7fu); }

static uint32_t le32(const uint8_t *p)
{
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void put_le32(uint8_t *p, uint32_t v)
{
  p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

enum mode { MODE_UNEXPECTED, MODE_DWORD, MODE_UNALIGNED };
static const char *const mode_name[] = { "UNEXPECTED", "DWORD", "UNALIGNED" };

int main(int argc, char **argv)
{
  const char *code_object = argc > 1 ? argv[1] : "align_probe.co";
  const char *want = argc > 2 ? argv[2] : NULL;
  struct state s = {0};
  uint8_t *src = NULL, *dst = NULL, *host_src, *model_u, *model_d, *got_dst;
  uint32_t *loaded = NULL;
  struct kernargs *args = NULL;
  hsa_code_object_reader_t reader;
  hsa_executable_t executable;
  hsa_executable_symbol_t symbol;
  hsa_queue_t *queue;
  hsa_signal_t signal;
  uint64_t kernel = 0, frequency = 0;
  uint32_t private_size = 0, group_size = 0, kernarg_size = 0;
  size_t image_size;
  void *image;
  unsigned load_u = 0, load_d = 0, load_other = 0, control_bad = 0, probes = 0, shown = 0;
  enum mode load_mode, store_mode, verdict;

  setvbuf(stdout, NULL, _IOLBF, 0);
  if (want && strcmp(want, "DWORD") && strcmp(want, "UNALIGNED")) {
    fprintf(stderr, "usage: %s [align_probe.co [DWORD|UNALIGNED]]\n", argv[0]);
    return 3;
  }
  CHECK(hsa_init());
  CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency));
  CHECK(hsa_iterate_agents(agent_cb, &s));
  if (!s.have_gpu || !s.have_gpu_coarse || !s.have_karg) {
    fprintf(stderr, "FAIL missing GPU coarse-grained or CPU kernarg pool\n");
    return 3;
  }

  CHECK(hsa_amd_memory_pool_allocate(s.gpu_coarse, BYTES, 0, (void **)&src));
  CHECK(hsa_amd_memory_pool_allocate(s.gpu_coarse, BYTES, 0, (void **)&dst));
  CHECK(hsa_amd_memory_pool_allocate(s.gpu_coarse, GRID * sizeof(*loaded), 0,
                                     (void **)&loaded));
  CHECK(hsa_amd_memory_pool_allocate(s.karg, sizeof(*args), 0, (void **)&args));
  CHECK(hsa_amd_agents_allow_access(1, &s.gpu, NULL, args));
  host_src = malloc(BYTES);
  model_u = malloc(BYTES);
  model_d = malloc(BYTES);
  got_dst = malloc(BYTES);
  if (!host_src || !model_u || !model_d || !got_dst) return 3;
  if (((uintptr_t)src | (uintptr_t)dst | (uintptr_t)loaded) & 3u) {
    /* The models assume dword-aligned buffer bases. */
    fprintf(stderr, "FAIL pool returned a non-dword-aligned buffer\n");
    return 3;
  }

  for (uint32_t k = 0; k < BYTES; ++k) {
    host_src[k] = src_byte(k);
    model_u[k] = model_d[k] = dst_byte(k);
  }
  memcpy(src, host_src, BYTES);
  memcpy(dst, model_u, BYTES);
  for (uint32_t id = 0; id < GRID; ++id) {
    loaded[id] = 0xDEADBEEFu;
    put_le32(model_u + slot_offset(id), store_value(id));
    put_le32(model_d + (slot_offset(id) & ~3u), store_value(id));
  }
  __sync_synchronize();

  image = load_file(code_object, &image_size);
  CHECK(hsa_code_object_reader_create_from_memory(image, image_size, &reader));
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  NULL, &executable));
  CHECK(hsa_executable_load_agent_code_object(executable, s.gpu, reader, NULL, NULL));
  CHECK(hsa_executable_freeze(executable, NULL));
  CHECK(hsa_executable_get_symbol_by_name(executable, "align_probe.kd", &s.gpu, &symbol));
  CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &private_size));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_size));
  CHECK(hsa_executable_symbol_get_info(symbol,
      HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size));
  if (private_size || kernarg_size > sizeof(*args)) {
    fprintf(stderr, "FAIL kernel private=%u kernarg=%u host-kernarg=%zu\n",
            private_size, kernarg_size, sizeof(*args));
    return 3;
  }

  CHECK(hsa_queue_create(s.gpu, 256, HSA_QUEUE_TYPE_SINGLE, NULL, NULL,
                         UINT32_MAX, UINT32_MAX, &queue));
  CHECK(hsa_signal_create(1, 0, NULL, &signal));
  args->src = src;
  args->dst = dst;
  args->loaded = loaded;
  __sync_synchronize();

  printf("uswc=%s src=%p dst=%p grid=%u wg=%u\n",
         getenv("HSAKMT_PS4_USWC") ? getenv("HSAKMT_PS4_USWC") : "unset",
         (void *)src, (void *)dst, GRID, WG);
  dispatch(queue, kernel, group_size, args, signal, frequency);
  __sync_synchronize();
  memcpy(got_dst, dst, BYTES);

  /* Loads. */
  for (uint32_t id = 0; id < GRID; ++id) {
    uint32_t at = slot_offset(id), got = loaded[id];
    uint32_t if_u = le32(host_src + at), if_d = le32(host_src + (at & ~3u));

    if (!(id & 3u)) {
      if (got != if_u) {
        ++control_bad;
        if (shown++ < 8)
          fprintf(stderr, "control load id %u: got 0x%08x expected 0x%08x\n", id, got, if_u);
      }
      continue;
    }
    ++probes;
    if (got == if_u) ++load_u;
    else if (got == if_d) ++load_d;
    else {
      ++load_other;
      if (shown++ < 8)
        fprintf(stderr, "load id %u off %u: got 0x%08x unaligned 0x%08x dword 0x%08x\n",
                id, id & 3u, got, if_u, if_d);
    }
  }
  load_mode = control_bad ? MODE_UNEXPECTED :
              load_u == probes ? MODE_UNALIGNED :
              load_d == probes ? MODE_DWORD : MODE_UNEXPECTED;
  printf("load:  unaligned-model %u dword-model %u neither %u of %u, control mismatches %u -> %s\n",
         load_u, load_d, load_other, probes, control_bad, mode_name[load_mode]);

  /* Stores: the whole destination must equal exactly one model. */
  store_mode = !memcmp(got_dst, model_u, BYTES) ? MODE_UNALIGNED :
               !memcmp(got_dst, model_d, BYTES) ? MODE_DWORD : MODE_UNEXPECTED;
  if (store_mode == MODE_UNEXPECTED) {
    shown = 0;
    for (uint32_t k = 0; k < BYTES && shown < 8; ++k)
      if (got_dst[k] != model_u[k] && got_dst[k] != model_d[k] && ++shown)
        fprintf(stderr, "store byte %u (id %u, slot byte %u): got 0x%02x unaligned 0x%02x dword 0x%02x\n",
                k, k / SLOT, k % SLOT, got_dst[k], model_u[k], model_d[k]);
    if (!shown)
      fprintf(stderr, "store: every byte fits one model, but the items disagree on which\n");
  }
  printf("store: -> %s\n", mode_name[store_mode]);

  verdict = load_mode == store_mode ? load_mode : MODE_UNEXPECTED;
  if (load_mode != store_mode)
    fprintf(stderr, "loads say %s but stores say %s\n",
            mode_name[load_mode], mode_name[store_mode]);
  printf("ALIGN_MODE=%s\n", mode_name[verdict]);

  CHECK(hsa_signal_destroy(signal));
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_executable_destroy(executable));
  CHECK(hsa_code_object_reader_destroy(reader));
  CHECK(hsa_amd_memory_pool_free(args));
  CHECK(hsa_amd_memory_pool_free(loaded));
  CHECK(hsa_amd_memory_pool_free(dst));
  CHECK(hsa_amd_memory_pool_free(src));
  free(got_dst);
  free(model_d);
  free(model_u);
  free(host_src);
  free(image);
  CHECK(hsa_shut_down());
  if (verdict == MODE_UNEXPECTED) return 5;
  return want && strcmp(want, mode_name[verdict]) ? 1 : 0;
}
