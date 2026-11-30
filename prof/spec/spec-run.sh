#!/bin/bash
# spec-run.sh — speculative decoding on the PS4 Pro GPU (run ON thebe, uses the GPU).
#   usage: ./spec-run.sh A        phase A: 4B models (fit in the stock 3.9 GiB GTT)
#          ./spec-run.sh B        phase B: 9B MTP models, needs the raised GTT (see gtt-plan.md)
#   Results of the 2026-11-30 runs: runs/ and docs/FINDINGS.md §2m.
# Each config starts llama-server, sends the same prompts at temperature 0, records tok/s and
# draft acceptance from the server's own timings, and saves the text. At temperature 0 speculative
# decoding must give the SAME text as no speculation; any difference is flagged as a mismatch.
set -u
PHASE=${1:-A}
BIN=${LLAMA_BIN:-$HOME/llama.cpp/build-vk/bin}
M=$HOME/models; OUT=$HOME/benchlogs/spec/$PHASE-$(date -u +%m%dT%H%M); mkdir -p "$OUT"
LOG=$OUT/run.log; PORT=8090
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
HANG='ring .*timeout|preemption time out|Failed to evict|kfd.*(hang|reset)|soft recovered'
hangs(){ journalctl -k -b --no-pager 2>/dev/null | grep -cE "$HANG"; }

[ -x "$BIN/llama-server" ] || { log "ABORT: no $BIN/llama-server"; exit 2; }
busy=$(pgrep -x 'llama-bench|llama-server|llama-completion|llama-cli|t_vaddloop' | tr '\n' ' ')
[ -z "$busy" ] || { log "ABORT: GPU busy: $busy"; exit 3; }

Q35_4=$M/unsloth__Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_0.gguf
Q3_4=$M/unsloth__Qwen3-4B-GGUF/Qwen3-4B-Q4_0.gguf
Q3_06=$M/unsloth__Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf
Q35_9S=$M/unsloth__Qwen3.5-9B-MTP-GGUF/Qwen3.5-9B-Q3_K_S.gguf
Q35_9Q=$M/unsloth__Qwen3.5-9B-MTP-GGUF/Qwen3.5-9B-Q4_0.gguf
# tag | model | extra llama-server args
if [ "$PHASE" = A ]; then CONFIGS=(
 "q35-4b-none|$Q35_4|--spec-type none"
 "q35-4b-mtp2|$Q35_4|--spec-type draft-mtp --spec-draft-n-max 2"
 "q35-4b-mtp3|$Q35_4|--spec-type draft-mtp --spec-draft-n-max 3"
 "q35-4b-ngram|$Q35_4|--spec-type ngram-mod"
 "q3-4b-none|$Q3_4|--spec-type none"
 "q3-4b-draft06|$Q3_4|--spec-type draft-simple --spec-draft-model $Q3_06 --spec-draft-ngl 99 --spec-draft-n-max 4"
); else CONFIGS=(
 "q35-9bS-none|$Q35_9S|--spec-type none"
 "q35-9bS-mtp2|$Q35_9S|--spec-type draft-mtp --spec-draft-n-max 2"
 "q35-9bQ-none|$Q35_9Q|--spec-type none"
 "q35-9bQ-mtp2|$Q35_9Q|--spec-type draft-mtp --spec-draft-n-max 2"
); fi

h0=$(hangs); log "== phase $PHASE start $(uname -v) gtt_total=$(( $(cat /sys/class/drm/card0/device/mem_info_gtt_total) >> 20 )) MiB hangs=$h0"
free -m | sed -n 2p | tee -a "$LOG"
for c in "${CONFIGS[@]}"; do
  IFS='|' read -r tag model extra <<< "$c"
  [ -f "$model" ] || { log "$tag SKIP: missing $model"; continue; }
  "$BIN/llama-server" -m "$model" -ngl 99 -c 4096 -np 1 -fa off --host 127.0.0.1 --port $PORT $extra \
      > "$OUT/$tag.server.log" 2>&1 & SP=$!
  up=0; for i in $(seq 300); do
    kill -0 $SP 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { up=1; break; }; sleep 1; done
  if [ $up = 0 ]; then log "$tag FAIL: server did not come up (see $tag.server.log)"; kill $SP 2>/dev/null; wait $SP 2>/dev/null; continue; fi
  python3 - "$PORT" "$OUT" "$tag" <<'PY' | tee -a "$LOG"
import json, sys, urllib.request
port, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
P = {"chat": "Explain in three short paragraphs why the sky is blue.",
     "code": "Write a Python function that returns the first n prime numbers, with a docstring.",
     "long": "List 30 interesting facts about the PowerPC G4 processor, one per line."}
texts = {}
for name, prompt in P.items():
    for run in range(2):
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 192,
                           "temperature": 0, "cache_prompt": False,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        t = r.get("timings", {}); txt = r["choices"][0]["message"]["content"]
        dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        acc = f"{da/dn:.2f}" if dn else "n/a"
        print(f"{tag} {name} run{run} tok/s={t.get('predicted_per_second', 0):.2f} "
              f"n={t.get('predicted_n')} draft={dn} acc={da} rate={acc}", flush=True)
        if run == 0: texts[name] = txt
json.dump(texts, open(f"{out}/{tag}.texts.json", "w"), indent=1)
PY
  kill $SP; wait $SP 2>/dev/null
  h=$(hangs); [ "$h" -gt "$h0" ] && { log "STOP: new GPU hangs ($h0 -> $h) after $tag"; break; }
done
# Text check: every speculative config must match its no-speculation baseline exactly.
python3 - "$OUT" <<'PY' | tee -a "$LOG"
import json, glob, os, sys
out = sys.argv[1]; T = {os.path.basename(f)[:-11]: json.load(open(f)) for f in glob.glob(f"{out}/*.texts.json")}
for tag, tx in sorted(T.items()):
    base = tag.rsplit("-", 1)[0] + "-none"
    if tag == base or base not in T: continue
    bad = [k for k in tx if tx[k] != T[base].get(k)]
    print(f"text {tag} vs {base}: {'MATCH' if not bad else 'MISMATCH ' + ','.join(bad)}")
PY
log "== SPECDONE phase $PHASE hangs $h0 -> $(hangs)  logs: $OUT"
