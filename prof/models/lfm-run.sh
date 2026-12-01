#!/bin/bash
# lfm-run.sh — run ON thebe in an agreed GPU window. Six Liquid LFM GGUFs (receipted, LFM Open
# License v1.0 accepted by Scott 2026-12-01) on ~/llama.cpp-master-q40 (master 1f1e6cb + lean Q4_0).
# Per model: tg64 -r 2, pp512 -r 1, greedy 32-token text, GPU layer count. Aborts on a new GPU hang.
set -u
O=~/benchlogs/lfm; L=$O/run.log; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }
busy(){ pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -x test-backend-ops >/dev/null || pgrep -f "bin/llama-completion" >/dev/null || pgrep -f pm4bridge >/dev/null || pgrep -x hsafill >/dev/null; }
if busy; then log "BUSY: another GPU job is running, not starting"; exit 3; fi
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
B=~/llama.cpp-master-q40/build-vk/bin
h0=$(hangs); log "== LFM start hang0=$h0"
for f in ~/models/LiquidAI__*/*.gguf; do
  t=$(basename $f .gguf)
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang"; break; }
  cat $f > /dev/null
  timeout 900 $B/llama-bench -m $f -ngl 99 -fa 0 -p 0 -n 64 -r 2 -o csv > $O/$t.tg.csv 2> $O/$t.tg.err
  log "$t tg64 rc=$? $(tail -1 $O/$t.tg.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  timeout 900 $B/llama-bench -m $f -ngl 99 -fa 0 -p 512 -n 0 -r 1 -o csv > $O/$t.pp.csv 2> $O/$t.pp.err
  log "$t pp512 rc=$? $(tail -1 $O/$t.pp.csv | awk -F, '{print $(NF-1)}')"
  timeout 300 $B/llama-completion -m $f -ngl 99 -fa off -c 512 -no-cnv --temp 0 --seed 1 -n 32 -p "The three primary colors of light are" 2> $O/$t.cerr </dev/null > $O/$t.txt
  log "$t text rc=$? gpu=\"$(grep -m1 -oiE 'offload(ed|ing) [0-9]+/[0-9]+ layers' $O/$t.cerr)\" \"$(head -c 140 $O/$t.txt | tr '\n' ' ')\""
  python3 -c "import os;fd=os.open('$f',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
  sleep 3
done
log "== LFMDONE hang $h0->$(hangs)"
