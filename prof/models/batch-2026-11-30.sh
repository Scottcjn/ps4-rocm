#!/bin/bash
# batch-2026-11-30.sh — run ON thebe in an agreed GPU window. One chain:
# 1) in parallel: fetch the scouted models (network, receipts) + build the q40x tree (CPU only)
# 2) GPU: q40x shader variants A/B (q40x-run.sh)
# 3) GPU: new models on stock ~/llama.cpp-rm: tg64 -r 3, pp512 -r 2, greedy 32-token text (sanity)
set -u
O=~/benchlogs/models; L=$O/run.log; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }
cd ~/benchlogs
if [ "${SKIP_PREP:-0}" != 1 ]; then
bash ./fetch-q4_0.sh ~/benchlogs/models/jobs.txt > $O/fetch.out 2>&1 & F=$!
( cd ~/benchlogs/q40x && BUILD_ONLY=1 bash ./q40x-run.sh > build.out 2>&1 )
log "q40x build: $(tail -1 ~/benchlogs/q40x/run.log)"
wait $F; log "fetch: $(tail -1 ~/benchlogs/q4_0-fetch.log) ($(grep -c 'sha256 ok\|already present' ~/benchlogs/q4_0-fetch.log) files ok)"
fi
[ "${PREP_ONLY:-0}" = 1 ] && { log "== PREPDONE"; exit 0; }
for p in hsafill hello vadd; do pgrep -x $p >/dev/null && { log "BUSY: peer test $p running, not starting GPU"; exit 3; }; done

( cd ~/benchlogs/q40x && bash ./q40x-run.sh > gpu.out 2>&1 )
log "q40x gpu: $(grep -E 'Q40XDONE|ABORT|BUSY' ~/benchlogs/q40x/run.log | tail -1)"
grep -qE "ABORT: new GPU hang" ~/benchlogs/q40x/run.log && { log "STOP: GPU hang during q40x"; log "== BATCHDONE"; exit 9; }

export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
B=~/llama.cpp-rm/build-vk/bin; h0=$(hangs); log "== models start hang0=$h0"
while IFS='|' read -r dir repo rev f up uprev lic; do
  model=~/models/$dir/$f; t=$(basename $f .gguf)
  [ -f $model ] || { log "MISSING $model"; continue; }
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang"; break; }
  cat $model > /dev/null
  timeout 600 $B/llama-bench -m $model -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o csv > $O/$t.tg.csv 2> $O/$t.tg.err
  log "$t tg64 rc=$? $(tail -1 $O/$t.tg.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  timeout 900 $B/llama-bench -m $model -ngl 99 -fa 0 -p 512 -n 0 -r 2 -o csv > $O/$t.pp.csv 2> $O/$t.pp.err
  log "$t pp512 rc=$? $(tail -1 $O/$t.pp.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  timeout 300 $B/llama-completion -m $model -ngl 99 -fa off -c 512 -no-cnv --temp 0 --seed 1 -n 32 -p "The three primary colors of light are" 2>$O/$t.txt.err </dev/null > $O/$t.txt
  log "$t text rc=$? \"$(tr '\n' ' ' < $O/$t.txt | cut -c1-140)\""
  python3 -c "import os;fd=os.open('$model',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
  sleep 3
done < <(grep -vE '^\s*(#|$)' ~/benchlogs/models/jobs.txt)
log "== BATCHDONE hang $h0->$(hangs)"
