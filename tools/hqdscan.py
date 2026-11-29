#!/usr/bin/env python3
# Read-only scan of gfx7 MEC HQD registers via BAR5 (umr-style). Writes only SRBM_GFX_CNTL, reset to 0 at exit.
import mmap, os, sys, time
SRBM = 0x391
R = dict(MQD_BASE=0x3245, ACTIVE=0x3247, VMID=0x3248, PQ_BASE=0x324d, PQ_BASE_HI=0x324e, RPTR=0x324f,
         RPTR_RPT=0x3250, DB_CTL=0x3254, WPTR=0x3255, PQ_CTL=0x3256, IQ_RPTR=0x325c, DEQ_REQ=0x325d, MQD_CTL=0x3267)
fd = os.open("/sys/bus/pci/devices/0000:00:01.0/resource5", os.O_RDWR | os.O_SYNC)
m = mmap.mmap(fd, 0x40000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
mv = memoryview(m).cast("I")
def scan():
    out = {}
    try:
        for me in (1, 2):
            for pipe in range(4):
                for q in range(8):
                    mv[SRBM] = pipe | (me << 2) | (q << 8)
                    v = {k: mv[a] for k, a in R.items()}
                    if v["ACTIVE"] & 1 or v["PQ_BASE"]:
                        out[(me, pipe, q)] = v
    finally:
        mv[SRBM] = 0
    return out
def fmt(k, v):
    return "me%d p%d q%d " % k + " ".join("%s=%x" % (n, v[n]) for n in R)
mode = sys.argv[1]
if mode == "scan":
    for k, v in scan().items(): print(fmt(k, v))
else:  # watch <pid> <statsfile-glob-dir>
    pid = int(sys.argv[2]); last = {}; t0 = time.time()
    while os.path.exists("/proc/%d" % pid):
        s = scan()
        ev = ""
        try: ev = open("/sys/class/kfd/kfd/proc/%d/stats_60976/evicted_ms" % pid).read().strip()
        except OSError: pass
        for k, v in s.items():
            if last.get(k) != v: print("t=%.1f ev=%s %s" % (time.time() - t0, ev, fmt(k, v)), flush=True)
        for k in set(last) - set(s): print("t=%.1f ev=%s me%d p%d q%d GONE" % ((time.time() - t0, ev) + k), flush=True)
        last = s; time.sleep(0.25)
mv.release(); m.close()
