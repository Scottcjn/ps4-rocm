/* vaddloop: t_vadd for N reps with a gap, printing KFD evicted_ms each rep.
 * Built for the 0006 eviction test: keeps one KFD queue alive long enough
 * for a GTT squeeze to evict and restore it mid-run.
 * usage: t_vaddloop [reps=60] [gap_ms=250] */
#include "common.h"
#include <unistd.h>

struct vadd_args { uint64_t a, b, c; uint32_t n, block; } __attribute__((packed));

static long evicted_ms(void)
{
	char p[128]; long v = -1; FILE *f;
	snprintf(p, sizeof p, "/sys/class/kfd/kfd/proc/%d/stats_60976/evicted_ms", (int)getpid());
	if ((f = fopen(p, "r"))) { if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); }
	return v;
}

int main(int argc, char **argv)
{
	const uint32_t n = 16u << 20, block = 256;
	int reps = argc > 1 ? atoi(argv[1]) : 60, gap = argc > 2 ? atoi(argv[2]) : 250;
	pm4_ctx *ctx; pm4_kernel *k; pm4_buf A, B, C;
	struct vadd_args args; float *a, *b, *c;
	uint32_t i, bad = 0, badrep; double t; int rep;

	OK(pm4_init(&ctx));
	OK(pm4_load(ctx, kpath("vadd.co"), "vadd", &k));
	OK(pm4_alloc(ctx, (size_t)n * 4, 0, &A));
	OK(pm4_alloc(ctx, (size_t)n * 4, 0, &B));
	OK(pm4_alloc(ctx, (size_t)n * 4, 0, &C));
	a = A.cpu; b = B.cpu; c = C.cpu;
	args.a = A.gpu; args.b = B.gpu; args.c = C.gpu; args.n = n; args.block = block;
	printf("vaddloop pid %d reps %d gap %d ms\n", (int)getpid(), reps, gap); fflush(stdout);

	for (rep = 0; rep < reps; rep++) {
		for (i = 0; i < n; i++) {
			a[i] = (float)(i % 4099) * 0.25f + (float)rep;
			b[i] = (float)(i % 8191) * -0.5f;
			c[i] = -12345.0f;
		}
		t = run_sync(ctx, k, n, block, &args, sizeof(args), NULL);
		badrep = 0;
		for (i = 0; i < n; i++)
			if (c[i] != a[i] + b[i]) badrep++;
		bad += badrep;
		printf("rep %d: %.2f ms %.2f GB/s mismatches %u evicted_ms %ld\n",
		       rep, t * 1e3, (double)n * 12 / t / 1e9, badrep, evicted_ms());
		fflush(stdout);
		usleep(gap * 1000);
	}
	OK(pm4_free(ctx, &A)); OK(pm4_free(ctx, &B)); OK(pm4_free(ctx, &C));
	OK(pm4_unload(ctx, k));
	OK(pm4_shutdown(ctx));
	printf("RESULT %s vaddloop n=%u reps=%d final_evicted_ms=%ld\n", bad ? "FAIL" : "PASS", n, reps, evicted_ms());
	return bad != 0;
}
