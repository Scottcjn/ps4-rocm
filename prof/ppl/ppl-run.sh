#!/bin/bash
# ppl-run.sh — run ON thebe in an agreed GPU window. Q4_0 vs Q4_K_M quality + speed (FINDINGS §2l).
# Prep (CPU/net): Qwen3.5-4B Q4_K_M (pinned, sha-checked, receipt), wikitext-2 raw test (pinned, receipt),
#                 llama-perplexity in ~/llama.cpp-rm.
# GPU: per model tg64 (-r 3), pp512 (-r 2), perplexity on wikitext-2 test, -c 512, first $CHUNKS chunks.
set -u
O=~/benchlogs/ppl; L=$O/run.log; mkdir -p $O
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
hangs(){ journalctl -k -b --no-pager | grep -ciE "ring .*timeout|preemption time out"; }
busy(){ pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -x llama-perplexity >/dev/null || pgrep -f "bin/llama-[c]ompletion" >/dev/null || pgrep -f pm4bridge >/dev/null; }
HF=https://huggingface.co; M=~/models; B=~/llama.cpp-rm/build-vk/bin; CHUNKS=${CHUNKS:-50}

# ---- Qwen3.5-4B Q4_K_M (same pinned revision as the Q4_0 already present) ----
D=$M/unsloth__Qwen3.5-4B-GGUF; REV=e87f176479d0855a907a41277aca2f8ee7a09523
F=Qwen3.5-4B-Q4_K_M.gguf; WANT=00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4
cd $D || exit 1
if [ -f $F ] && [ "$(sha256sum $F | cut -d' ' -f1)" = $WANT ]; then log "$F present, sha ok"; else
  nice -n 15 ionice -c3 curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -C - -o $F.part "$HF/unsloth/Qwen3.5-4B-GGUF/resolve/$REV/$F" || { log "ABORT: $F download failed"; exit 1; }
  [ "$(sha256sum $F.part | cut -d' ' -f1)" = $WANT ] || { log "ABORT: $F sha mismatch (kept .part)"; exit 1; }
  mv $F.part $F; log "$F sha256 ok"
  { echo ""; echo "===== Q4_K_M receipt $(date -u +%FT%TZ) ====="
    echo "file:            $F  sha256=$WANT"
    echo "repo:            unsloth/Qwen3.5-4B-GGUF  revision=$REV (same revision as the Q4_0 above)"
    echo "download date:   $(date -u +%F) (UTC)"
    echo "account used:    none (anonymous HTTPS download, no Hugging Face login or token)"
    echo "licence:         Apache-2.0 per model card (same card + upstream licence copy as above)"
    echo "gated:           no"
    echo "licence files (sha256):"; for f in README.md LICENSE.upstream-*; do [ -f "$f" ] && echo "  $(sha256sum "$f")"; done
    echo "terms relied on: Apache License 2.0 — see the Q4_0 section above."
    echo "use here:        local benchmarking/perplexity on PS4 Pro (thebe); weights not redistributed."
  } >> LICENSE_RECEIPT.txt; log "receipt appended: $D/LICENSE_RECEIPT.txt"
fi

# ---- wikitext-2 raw (test split) from ggml-org/ci, pinned ----
W=~/datasets/wikitext-2-raw; mkdir -p $W; cd $W
if [ ! -f wiki.test.raw ]; then
  DREV=$(curl -sS --retry 8 --retry-all-errors --retry-delay 5 -A hf-client $HF/api/datasets/ggml-org/ci/revision/main | python3 -c "import sys,json;print(json.load(sys.stdin)['sha'])")
  [ -n "$DREV" ] || { log "ABORT: no dataset revision"; exit 1; }
  curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -o wikitext-2-raw-v1.zip "$HF/datasets/ggml-org/ci/resolve/$DREV/wikitext-2-raw-v1.zip" || { log "ABORT: wikitext download failed"; exit 1; }
  python3 -I -c "import zipfile;z=zipfile.ZipFile('wikitext-2-raw-v1.zip');n=[x for x in z.namelist() if x.endswith('wiki.test.raw')][0];open('wiki.test.raw','wb').write(z.read(n))" || exit 1
  { echo "===== dataset receipt $(date -u +%FT%TZ) ====="
    echo "file:            wikitext-2-raw-v1.zip  sha256=$(sha256sum wikitext-2-raw-v1.zip | cut -d' ' -f1)"
    echo "extracted:       wiki.test.raw  sha256=$(sha256sum wiki.test.raw | cut -d' ' -f1)"
    echo "source:          huggingface.co/datasets/ggml-org/ci  revision=$DREV (the copy llama.cpp's scripts/get-wikitext-2.sh uses)"
    echo "original:        WikiText-2 (raw), Merity et al. 2016, Salesforce; text from English Wikipedia"
    echo "download date:   $(date -u +%F) (UTC); account: none (anonymous)"
    echo "licence:         CC BY-SA 3.0 (WikiText's stated licence; Wikipedia text). Attribution + share-alike apply if redistributed."
    echo "use here:        perplexity evaluation only; not redistributed, no model trained on it."
  } > DATASET_RECEIPT.txt; log "wikitext ok ($(wc -c < wiki.test.raw) bytes), receipt written"
fi

# ---- build llama-perplexity (CPU) ----
if [ ! -x $B/llama-perplexity ]; then
  nice -n 15 cmake --build ~/llama.cpp-rm/build-vk --target llama-perplexity -j4 > $O/build.log 2>&1; log "perplexity build rc=$?"
  [ -x $B/llama-perplexity ] || { log "ABORT: llama-perplexity missing"; exit 1; }
fi
log "PREPDONE"
[ "${PREP_ONLY:-0}" = 1 ] && exit 0

# ---- GPU ----
if busy; then log "BUSY: another GPU job is running, not starting"; exit 3; fi
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
h0=$(hangs); log "== GPU start hang0=$h0 $(grep -o 'ttm.pages_limit=[0-9]*' /proc/cmdline) chunks=$CHUNKS"
for model in $M/Qwen__Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf $M/unsloth__Qwen3-4B-GGUF/Qwen3-4B-Q4_0.gguf \
             $D/Qwen3.5-4B-Q4_K_M.gguf $D/Qwen3.5-4B-Q4_0.gguf; do
  t=$(basename $model .gguf)
  [ -f $model ] || { log "MISSING $model"; continue; }
  [ "$(hangs)" = "$h0" ] || { log "ABORT: new GPU hang seen"; break; }
  cat $model > /dev/null
  timeout 600 $B/llama-bench -m $model -ngl 99 -fa 0 -p 0 -n 64 -r 3 -o csv > $O/$t.tg.csv 2> $O/$t.tg.err
  log "$t tg64 rc=$? $(tail -1 $O/$t.tg.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  timeout 900 $B/llama-bench -m $model -ngl 99 -fa 0 -p 512 -n 0 -r 2 -o csv > $O/$t.pp.csv 2> $O/$t.pp.err
  log "$t pp512 rc=$? $(tail -1 $O/$t.pp.csv | awk -F, '{print $(NF-1), "+-", $NF}')"
  timeout 3600 $B/llama-perplexity -m $model -ngl 99 -fa off -c 512 -b 512 --chunks $CHUNKS -f $W/wiki.test.raw > $O/$t.ppl.out 2>&1
  log "$t ppl rc=$? $(grep -m1 'Final estimate' $O/$t.ppl.out)"
  python3 -c "import os;fd=os.open('$model',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)"
  sleep 3
done
log "== PPLDONE hang $h0->$(hangs)"
