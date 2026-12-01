#!/bin/bash
# master-run.sh — run ON thebe. A/B of the upstream-ready Q4_0 lean mat-vec patch on current
# llama.cpp master (variant 2 of q40x, no env var). GPU part only in a window agreed with the
# other thebe session.
# Upload to ~/benchlogs/master/ first:  src.tar.gz (git archive of master), q4_0-lean.patch
# 1) CPU: unpack src twice -> ~/llama.cpp-master (stock) and ~/llama.cpp-master-q40 (patched),
#    build llama-bench, llama-completion, test-backend-ops with the cmake options of ~/llama.cpp-rm.
# 2) GPU: test-backend-ops MUL_MAT / MUL_MAT_ID q4_0 on the PS4 for both trees, then per model
#    tg64 (-fa 0 -r 3) + greedy 32-token text: stock, patched, stock again (drift check).
# Env: PREP_ONLY=1 builds and stops before any GPU use. SKIP_PREP=1 goes straight to the GPU part.
set -u
O=~/benchlogs/master; L=$O/run.log; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
busy(){ pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -x llama-cli >/dev/null || pgrep -x test-backend-ops >/dev/null || pgrep -f "bin/llama-completion" >/dev/null || pgrep -f pm4bridge >/dev/null || pgrep -x hsafill >/dev/null || pgrep -x hello >/dev/null || pgrep -x vadd >/dev/null; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }
A=~/llama.cpp-master; P=~/llama.cpp-master-q40

if [ "${SKIP_PREP:-0}" != 1 ]; then
  [ -f $O/src.tar.gz ] && [ -f $O/q4_0-lean.patch ] || { log "ABORT: upload src.tar.gz + q4_0-lean.patch to $O"; exit 1; }
  opts=$(grep -E '^(GGML|LLAMA)_[A-Z0-9_]+:BOOL=(ON|OFF)' ~/llama.cpp-rm/build-vk/CMakeCache.txt | grep -vE 'LLAMA_BUILD_(TESTS|EXAMPLES|SERVER)|LLAMA_CURL' | sed -E 's/^([A-Z0-9_]+):BOOL=(.*)$/-D\1=\2/' | tr '\n' ' ')
  for T in $A $P; do
    rm -rf $T && mkdir -p $T && tar -xzf $O/src.tar.gz -C $T || { log "ABORT: unpack $T"; exit 1; }
  done
  ( cd $P && patch -p1 --forward --dry-run < $O/q4_0-lean.patch > /dev/null && patch -p1 --forward < $O/q4_0-lean.patch > $O/patch.log 2>&1 ) || { log "ABORT: patch does not apply"; exit 1; }
  grep -q iter_q4_0 $P/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp || { log "ABORT: patch not in place"; exit 1; }
  for T in $A $P; do
    t=$(basename $T)
    cmake -S $T -B $T/build-vk -DCMAKE_BUILD_TYPE=Release $opts -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF > $O/$t.build.log 2>&1 || { log "ABORT: cmake $t"; exit 1; }
    nice -n 15 cmake --build $T/build-vk --target llama-bench llama-completion test-backend-ops -j4 >> $O/$t.build.log 2>&1
    log "$t build rc=$?"
    for b in llama-bench llama-completion test-backend-ops; do [ -x $T/build-vk/bin/$b ] || { log "ABORT: $t/$b missing"; exit 1; }; done
  done
  log "PREPDONE"
fi
[ "${PREP_ONLY:-0}" = 1 ] && exit 0

# ---------- GPU ----------
if busy; then log "BUSY: another GPU job is running, not starting"; exit 3; fi
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
unset GGML_VK_Q40_VARIANT GGML_VK_RM_STDQ GGML_VK_RM_KQ GGML_VK_RM_IQ
h0=$(hangs); log "== GPU start hang0=$h0"
for T in $A $P; do
  t=$(basename $T)
  for o in MUL_MAT MUL_MAT_ID; do
    [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang seen"; exit 9; }
    timeout 1800 $T/build-vk/bin/test-backend-ops test -b Vulkan0 -o $o -p q4_0 > $O/$t.$o.tbo 2>&1
    log "$t test-backend-ops $o rc=$? $(grep -E 'tests passed' $O/$t.$o.tbo | tail -1) fails=$(grep -c FAIL $O/$t.$o.tbo)"
  done
done

PROMPT="The three primary colors of light are"
run(){ # tree tag model
  local B=$1/build-vk/bin tag=$2 model=$3
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang seen"; return 9; }
  timeout 600 $B/llama-bench -m $model -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o csv > $O/$tag.csv 2> $O/$tag.err
  log "$tag rc=$? tg64=$(tail -1 $O/$tag.csv | awk -F, '{print $(NF-1)}') sd=$(tail -1 $O/$tag.csv | awk -F, '{print $NF}')"
  timeout 300 $B/llama-completion -m $model -ngl 99 -fa off -c 512 -no-cnv --temp 0 --seed 1 -n 32 -p "$PROMPT" 2> $O/$tag.cerr </dev/null > $O/$tag.txt
  sleep 3
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang after $tag"; return 9; }
}
cmptxt(){ if cmp -s $O/$1.txt $O/$2.txt; then log "  text $2 MATCHES $1"; else log "  text $2 DIFFERS from $1 -> diff $O/$1.txt $O/$2.txt"; fi; }

M=~/models
for model in $M/unsloth__Qwen3-4B-GGUF/Qwen3-4B-Q4_0.gguf $M/unsloth__Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_0.gguf \
             $M/unsloth__Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_0.gguf $M/unsloth__Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_0.gguf; do
  [ -f $model ] || { log "MISSING $model"; continue; }
  m=$(basename $model .gguf)
  cat $model > /dev/null
  run $A $m.stock  $model || break
  run $P $m.lean   $model || break
  cmptxt $m.stock $m.lean
  run $A $m.stock2 $model || break
  cmptxt $m.stock $m.stock2
  python3 -c "import os;fd=os.open('$model',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
done
# bonus, stock master only (the patch touches Q4_0 only): Ternary-Bonsai-2-9B in upstream Q2_0
# (receipted, Apache-2.0, ~/models/prism-ml__Ternary-Bonsai-2-9B-gguf). Logs which backend ran.
bz=$M/prism-ml__Ternary-Bonsai-2-9B-gguf/Ternary-Bonsai-2-9B-Q2_0.gguf
if [ -f $bz ] && [ "$(hangs)" = "$h0" ]; then
  cat $bz > /dev/null
  run $A Bonsai2-9B-Q2_0.stock $bz
  timeout 900 $A/build-vk/bin/llama-bench -m $bz -ngl 99 -fa 0 -p 512 -n 0 -r 2 -o csv > $O/bonsai.pp.csv 2> $O/bonsai.pp.err
  log "Bonsai2-9B-Q2_0 pp512 rc=$? $(tail -1 $O/bonsai.pp.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  log "  offload: $(grep -m1 -oE 'offloaded [0-9]+/[0-9]+ layers' $O/Bonsai2-9B-Q2_0.stock.cerr) text: $(head -c 140 $O/Bonsai2-9B-Q2_0.stock.txt | tr '\n' ' ')"
fi
log "== MASTERDONE hang $h0->$(hangs)"
grep -E "tg64=|test-backend-ops" $L | tail -20
