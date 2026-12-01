#!/bin/bash
# q20x-run.sh — run ON thebe. Q2_0 mat-vec variants vs stock on Ternary-Bonsai-2-9B (FINDINGS §2r).
# Tree ~/llama.cpp-q20x = master 1f1e6cb + q4_0-lean patch, already built (q20x-prebuild.sh).
# BUILD (CPU): for each patch in $PATCHES (files in ~/benchlogs/q20x/), apply, rebuild, copy
#   build-vk/bin to ~/q20x-bins/<name>/, revert. Shared libs: runs use LD_LIBRARY_PATH=<bindir>.
# GPU (agreed window only): stock = ~/llama.cpp-master-q40 (its Q2_0 path is stock master).
#   per tree: test-backend-ops MUL_MAT / MUL_MAT_ID -p q2_0; Bonsai tg64 -r 3 + greedy text;
#   stock again at the end. pp512 once for stock and each variant. Plus stock-vs-lean q4_0
#   4096x14336 kernel perf (reference for the HIP session).
# Env: PATCHES="q2_0-lean-a q2_0-wide-b", PREP_ONLY=1, SKIP_PREP=1.
set -u
O=~/benchlogs/q20x; L=$O/run.log; mkdir -p $O ~/q20x-bins
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
busy(){ pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -x llama-cli >/dev/null || pgrep -x test-backend-ops >/dev/null || pgrep -f "bin/llama-completion" >/dev/null || pgrep -f pm4bridge >/dev/null || pgrep -x hsafill >/dev/null || pgrep -x hello >/dev/null || pgrep -x vadd >/dev/null; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }
T=~/llama.cpp-q20x; PATCHES=${PATCHES:-"q2_0-lean-a"}

if [ "${SKIP_PREP:-0}" != 1 ]; then
  [ -x $T/build-vk/bin/llama-bench ] || { log "ABORT: $T not prebuilt"; exit 1; }
  for p in $PATCHES; do
    f=$O/$p.patch; [ -f $f ] || { log "ABORT: $f missing"; exit 1; }
    ( cd $T && patch -p1 --forward --dry-run < $f > /dev/null && patch -p1 --forward < $f > $O/$p.apply.log 2>&1 ) || { log "ABORT: $p does not apply"; exit 1; }
    nice -n 15 cmake --build $T/build-vk --target llama-bench llama-completion test-backend-ops -j4 > $O/$p.build.log 2>&1
    rc=$?; log "$p build rc=$rc"
    rm -rf ~/q20x-bins/$p && cp -a $T/build-vk/bin ~/q20x-bins/$p
    ( cd $T && patch -p1 -R < $f > /dev/null ) || { log "ABORT: could not revert $p"; exit 1; }
    [ $rc = 0 ] || { log "ABORT: $p build failed"; exit 1; }
  done
  log "PREPDONE"
fi
[ "${PREP_ONLY:-0}" = 1 ] && exit 0

if busy; then log "BUSY: another GPU job is running, not starting"; exit 3; fi
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
unset GGML_VK_Q40_VARIANT GGML_VK_RM_STDQ GGML_VK_RM_KQ GGML_VK_RM_IQ
h0=$(hangs); log "== GPU start hang0=$h0 patches=$PATCHES"
STOCK=~/llama.cpp-master-q40/build-vk/bin
bindir(){ if [ "$1" = stock ]; then echo $STOCK; else echo ~/q20x-bins/$1; fi; }
BZ=~/models/prism-ml__Ternary-Bonsai-2-9B-gguf/Ternary-Bonsai-2-9B-Q2_0.gguf
PROMPT="The three primary colors of light are"

for v in stock $PATCHES; do
  B=$(bindir $v)
  for o in MUL_MAT MUL_MAT_ID; do
    [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang"; exit 9; }
    LD_LIBRARY_PATH=$B timeout 1800 $B/test-backend-ops test -b Vulkan0 -o $o -p q2_0 > $O/$v.$o.tbo 2>&1
    log "$v test-backend-ops $o rc=$? $(grep -E 'tests passed' $O/$v.$o.tbo | tail -1) fails=$(grep -c FAIL $O/$v.$o.tbo)"
  done
done

run(){ # variant tag
  local B; B=$(bindir $1)
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang"; return 9; }
  LD_LIBRARY_PATH=$B timeout 900 $B/llama-bench -m $BZ -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o csv > $O/$2.csv 2> $O/$2.err
  log "$2 rc=$? tg64=$(tail -1 $O/$2.csv | awk -F, '{print $(NF-1)}') sd=$(tail -1 $O/$2.csv | awk -F, '{print $NF}')"
  LD_LIBRARY_PATH=$B timeout 300 $B/llama-completion -m $BZ -ngl 99 -fa off -c 512 -no-cnv --temp 0 --seed 1 -n 32 -p "$PROMPT" 2> $O/$2.cerr </dev/null > $O/$2.txt
  sleep 3
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang after $2"; return 9; }
}
cmptxt(){ if cmp -s $O/$1.txt $O/$2.txt; then log "  text $2 MATCHES $1"; else log "  text $2 DIFFERS from $1 -> diff $O/$1.txt $O/$2.txt"; fi; }

cat $BZ > /dev/null
run stock bz.stock || exit 9
for v in $PATCHES; do run $v bz.$v || exit 9; cmptxt bz.stock bz.$v; done
run stock bz.stock2 || exit 9; cmptxt bz.stock bz.stock2
for v in stock $PATCHES; do
  B=$(bindir $v)
  LD_LIBRARY_PATH=$B timeout 900 $B/llama-bench -m $BZ -ngl 99 -fa 0 -p 512 -n 0 -r 2 -o csv > $O/bz.$v.pp.csv 2> $O/bz.$v.pp.err
  log "bz.$v pp512 rc=$? $(tail -1 $O/bz.$v.pp.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
done

# q4_0 4096x14336 kernel: stock master vs lean (reference number for the HIP comparison)
for t in llama.cpp-master llama.cpp-master-q40; do
  B=~/$t/build-vk/bin
  r=$(timeout 600 $B/test-backend-ops perf -b Vulkan0 -o MUL_MAT -p 'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336' 2>&1 | grep -oE '[0-9.]+ us/run' | head -1)
  log "q4_0 4096x14336 perf $t: $r"
done
log "== Q20XDONE hang $h0->$(hangs)"
grep -E "tg64=|pp512|test-backend-ops|perf" $L | tail -24
