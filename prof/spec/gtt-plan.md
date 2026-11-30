# Raising the PS4 Pro's GPU memory limit (GTT): plan

**Status 2026-11-30: step 1 done.** GTT is 5632 MiB. There was no `bootargs.txt`; we created a new one (the payload reads it, and otherwise falls back to its built-in cmdline), so rollback is simply deleting it. Results in docs/FINDINGS.md §2m. Step 2 (6 GiB) not tried.

## Why the limit is 3.9 GiB
The limit isn't hardware. It's a kernel default, read from the source of the Strawberry tree we build (`linux/`):
- `drivers/gpu/drm/ttm/ttm_device.c`: TTM limits GPU-pageable memory to **50% of system RAM** (`num_pages /= 2`).
- `drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c`: amdgpu sizes the GTT domain from `ttm_tt_pages_limit()`. The old `amdgpu.gttsize` is deprecated ("please use ttm.pages_limit"). On an APU it caps GTT at total RAM.
- 7794 MiB RAM / 2 = **3896 MiB**, which is exactly the GTT total we see.
- `CONFIG_DRM_TTM=y` is built in, so `ttm.pages_limit=` works on the kernel command line.
- The value is read once, when amdgpu starts, so changing it needs a reboot. Writing it under /sys at runtime doesn't resize GTT.
- VRAM carve-out size doesn't matter. §2 of FINDINGS showed write-combined GTT is as fast as VRAM (167–176 vs 161–164 GB/s).

## Target
| Step | GTT | `ttm.pages_limit=` (4 KiB pages) | Leaves for the OS (of 7.6 GiB) | Model that should fit fully |
|---|---|---|---|---|
| 1 | 5.5 GiB | `1441792` | ~2.1 GiB + 8 GiB swap | Qwen3.5-9B Q3_K_S MTP (4.15 GiB) |
| 2 | 6.0 GiB | `1572864` | ~1.6 GiB + swap | Qwen3.5-9B Q4_0 MTP (5.17 GiB), tight |

The pages are only used when a GPU buffer is allocated, so normal use costs nothing extra.

## Procedure (PS4 on, Linux up)
1. Record the current state: `cat /proc/cmdline`, `cat /sys/class/drm/card0/device/mem_info_gtt_total`.
   Find the `bootargs.txt` the payload reads. It checks /mnt/usb0, /mnt/usb1, then `/data/linux/boot`. From Linux, that last one is on the `/dev/mapper/ps4hdd` UFS2 mount, the same place we swapped `bzImage` (FINDINGS §4).
2. `cp bootargs.txt bootargs.txt.bak-gtt`. Then append ` ttm.pages_limit=1441792` to the single line, and `sync`. Re-read it from disk.
   If no `bootargs.txt` exists, stop: the cmdline is built into the payload, and we decide another way.
3. Reboot. Scott re-arms the payload.
4. Verify:
   - `mem_info_gtt_total` = 5632 MiB
   - `dmesg | grep -i "GTT memory ready"`
   - the Vulkan heap sizes (`vulkaninfo --summary` with the ps4 ICD)
   - no new amdgpu warnings at boot
5. Health check (same as every run): llama-bench Qwen3-0.6B, expect pp128 ~1035 / tg32 ~107, with 0 new ring timeouts.
6. Run the 9B fully on the GPU:
   - `llama-bench -m Qwen3.5-9B-Q3_K_S.gguf -ngl 99 -lm none -fa 0` (§2 had it at ngl 28 → 6.2 tok/s)
   - then `prof/spec/spec-run.sh B`
7. If that's stable, try step 2 (6 GiB) and the Q4_0 file.

## Rollback
- From Linux: `mv bootargs.txt.bak-gtt bootargs.txt; sync`.
- If Linux won't boot: restore the same file over GoldHEN FTP (port 2121), as with `tools/ps4-ftp-kernel.sh rollback`.

## Risks
- Memory pressure on the CPU side when a big model is loaded. Watch `free -m` and swap during step 6.
- The KFD eviction path (fix 0006) will be exercised more. That's useful, but keep `hqdscan.py` handy.
