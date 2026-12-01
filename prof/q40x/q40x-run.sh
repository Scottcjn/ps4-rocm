#!/bin/bash
# q40x-run.sh — run ON thebe, only in a GPU window agreed with the other thebe session.
# 1) CPU: copy ~/llama.cpp-rm (244640b + GGML_VK_RM_* overrides) to ~/llama.cpp-q40x, apply
#    q40x-on-rm.patch (Q4_0 mat-vec variants behind GGML_VK_Q40_VARIANT), build llama-bench +
#    llama-completion.
# 2) GPU: for Qwen3.5-4B Q4_0 and Qwen3-4B Q4_0, tg64 (-fa 0, -r 3) + greedy 32-token text for
#    stock ~/llama.cpp-rm, then q40x tree with the variant unset (default), 1, 2, 3, the combos in
#    $COMBOS, and the default again at the end (drift check). Aborts on any new GPU hang.
# Expects ~/benchlogs/q40x/q40x-on-rm.patch to be uploaded first.
# Env: BUILD_ONLY=1 builds and stops before any GPU use. VARIANTS / COMBOS override the lists.
set -u
O=~/benchlogs/q40x; L=$O/run.log; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
busy(){ pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -x llama-cli >/dev/null || pgrep -f "bin/llama-completion" >/dev/null || pgrep -f pm4bridge >/dev/null; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }

# ---------- build (CPU only) ----------
SRC=~/llama.cpp-rm; DST=~/llama.cpp-q40x; PATCH=$O/q40x-on-rm.patch
[ -x $SRC/build-vk/bin/llama-bench ] || { log "ABORT: $SRC not built"; exit 1; }
[ -f $PATCH ] || { log "ABORT: $PATCH missing (upload prof/q40x/q40x-on-rm.patch)"; exit 1; }
grep -q GGML_VK_RM_STDQ $SRC/ggml/src/ggml-vulkan/ggml-vulkan.cpp || { log "ABORT: $SRC has no rm-override patch"; exit 1; }
rsync -a --delete --exclude '/build*' $SRC/ $DST/ || { log "rsync failed"; exit 1; }
( cd $DST && patch -p1 --forward --dry-run < $PATCH > /dev/null && patch -p1 --forward < $PATCH > $O/patch.log 2>&1 ) || { log "ABORT: patch does not apply (see $O/patch.log)"; exit 1; }
grep -q GGML_VK_Q40_VARIANT $DST/ggml/src/ggml-vulkan/ggml-vulkan.cpp && grep -q Q40X_MODE $DST/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp || { log "ABORT: q40x code not in place"; exit 1; }
opts=$(grep -E '^(GGML|LLAMA)_[A-Z0-9_]+:BOOL=(ON|OFF)' $SRC/build-vk/CMakeCache.txt | grep -vE 'LLAMA_BUILD_(TESTS|EXAMPLES|SERVER)' | sed -E 's/^([A-Z0-9_]+):BOOL=(.*)$/-D\1=\2/' | tr '\n' ' ')
cmake -S $DST -B $DST/build-vk -DCMAKE_BUILD_TYPE=Release $opts -DLLAMA_BUILD_TESTS=OFF > $O/build.log 2>&1 || { log "cmake failed"; exit 1; }
nice -n 15 cmake --build $DST/build-vk --target llama-bench llama-completion -j4 >> $O/build.log 2>&1
log "build rc=$?"
[ -x $DST/build-vk/bin/llama-bench ] && [ -x $DST/build-vk/bin/llama-completion ] || { log "ABORT: binaries missing"; exit 1; }

[ "${BUILD_ONLY:-0}" = 1 ] && { log "BUILDDONE (BUILD_ONLY, no GPU use)"; exit 0; }

# ---------- GPU ----------
if busy; then log "BUSY: another GPU job is running, not starting"; exit 3; fi
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
unset GGML_VK_Q40_VARIANT GGML_VK_RM_STDQ GGML_VK_RM_KQ GGML_VK_RM_IQ
h0=$(hangs); log "== GPU start hang0=$h0"
PROMPT="The three primary colors of light are"
M=~/models
VARIANTS=${VARIANTS:-"1 2 3"}
COMBOS=${COMBOS:-"12 23"}

run(){ # tree tag model variant ("-" = unset)
  local B=~/llama.cpp-$1/build-vk/bin tag=$2 model=$3 v=$4 ev
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang seen"; return 9; }
  if [ "$v" = "-" ]; then ev="-u GGML_VK_Q40_VARIANT"; else ev="GGML_VK_Q40_VARIANT=$v"; fi
  env $ev timeout 600 $B/llama-bench -m $model -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o csv > $O/$tag.csv 2> $O/$tag.err
  local rc=$?
  local seen; seen=$(grep -o "GGML_VK_Q40_VARIANT=[^ ]*" $O/$tag.err | head -1)
  log "$tag rc=$rc tg64=$(tail -1 $O/$tag.csv | awk -F, '{print $(NF-1)}') sd=$(tail -1 $O/$tag.csv | awk -F, '{print $NF}') ${seen:-variant-unset}"
  if [ "$v" != "-" ] && [ -z "$seen" ]; then log "WARN: $tag did not log the variant line"; fi
  env $ev timeout 300 $B/llama-completion -m $model -ngl 99 -fa off -c 512 -no-cnv --temp 0 --seed 1 -n 32 -p "$PROMPT" 2>/dev/null </dev/null > $O/$tag.txt
  sleep 3
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang after $tag"; return 9; }
}
cmptxt(){ if cmp -s $O/$1.txt $O/$2.txt; then log "  text $2 MATCHES $1"; else log "  text $2 DIFFERS from $1 (possible: different float sum order) -> diff $O/$1.txt $O/$2.txt"; fi; }

for model in "$M/unsloth__Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_0.gguf" "$M/unsloth__Qwen3-4B-GGUF/Qwen3-4B-Q4_0.gguf"; do
  [ -f "$model" ] || { log "MISSING $model"; continue; }
  m=$(basename $model .gguf)
  cat "$model" > /dev/null
  run rm   $m.stock   "$model" -  || break
  run q40x $m.default "$model" -  || break
  cmptxt $m.stock $m.default
  ok=1
  for v in $VARIANTS $COMBOS; do
    run q40x $m.v$v "$model" $v || { ok=0; break; }
    cmptxt $m.default $m.v$v
  done
  [ $ok = 1 ] || break
  run q40x $m.default2 "$model" - || break
  cmptxt $m.default $m.default2
  python3 -c "import os;fd=os.open('$model',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
done
log "== Q40XDONE hang $h0->$(hangs)"
grep -E "tg64=" $L | tail -20
