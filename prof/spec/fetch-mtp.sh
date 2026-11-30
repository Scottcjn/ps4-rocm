#!/bin/bash
# fetch-mtp.sh — download Qwen3.5 GGUFs that KEEP the MTP (multi-token prediction) layers,
# for speculative decoding with llama.cpp --spec-type draft-mtp. CPU/network only, no GPU.
# Each file gets the quantizer card, upstream card + LICENSE and a LICENSE_RECEIPT.txt (lab rule 2026-10-16).
# Anonymous download: no HF account/token. Pinned revisions so the receipt names exactly what was fetched.
#   usage: MODELS=~/models ./fetch-mtp.sh            (default MODELS=~/models; works on thebe or the Victus)
set -u
M=${MODELS:-$HOME/models}; mkdir -p "$M"; LOG=$M/mtp-fetch.log; : > "$LOG"
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
free_gb=$(df -BG --output=avail "$M" | tail -1 | tr -dc 0-9)
log "free on $M: ${free_gb} GB"
[ "$free_gb" -ge 20 ] || { log "ABORT: need >=20 GB free"; exit 2; }

HF=https://huggingface.co
# dir | repo | revision | gguf | upstream repo | upstream revision | upstream licence file
JOBS=(
 "unsloth__Qwen3.5-4B-MTP-GGUF|unsloth/Qwen3.5-4B-MTP-GGUF|86835bf9949e4d14d6860f7910b1340ad4f271a9|Qwen3.5-4B-Q4_0.gguf|Qwen/Qwen3.5-4B|851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a|LICENSE"
 "unsloth__Qwen3.5-9B-MTP-GGUF|unsloth/Qwen3.5-9B-MTP-GGUF|9716a636ee4bddc3fed678220b7a33dd2a4160ae|Qwen3.5-9B-Q3_K_S.gguf|Qwen/Qwen3.5-9B|c202236235762e1c871ad0ccb60c8ee5ba337b9a|LICENSE"
 "unsloth__Qwen3.5-9B-MTP-GGUF|unsloth/Qwen3.5-9B-MTP-GGUF|9716a636ee4bddc3fed678220b7a33dd2a4160ae|Qwen3.5-9B-Q4_0.gguf|Qwen/Qwen3.5-9B|c202236235762e1c871ad0ccb60c8ee5ba337b9a|LICENSE"
)
for jb in "${JOBS[@]}"; do
  IFS='|' read -r dir repo rev gguf up uprev uplic <<< "$jb"
  D=$M/$dir; mkdir -p "$D"; cd "$D" || continue
  log "== $repo@$rev $gguf"
  want=$(curl -s -A hf-client "$HF/api/models/$repo/tree/$rev" | python3 -c "
import sys,json
for f in json.load(sys.stdin):
    if f['path']=='$gguf': print((f.get('lfs') or {}).get('oid',''))")
  [ -n "$want" ] || { log "no LFS oid for $gguf, skipping"; continue; }
  if [ -f "$gguf" ] && [ "$(sha256sum "$gguf" | cut -d' ' -f1)" = "$want" ]; then log "already present, sha ok"
  else
    nice -n 15 ionice -c3 curl -sSfL -A hf-client -C - -o "$gguf.part" "$HF/$repo/resolve/$rev/$gguf" || { log "download failed rc=$?"; continue; }
    got=$(sha256sum "$gguf.part" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { log "SHA MISMATCH got=$got want=$want (kept .part)"; continue; }
    mv "$gguf.part" "$gguf"; log "sha256 ok $got"
  fi
  curl -sSfL -A hf-client -o "README.md.$rev" "$HF/$repo/resolve/$rev/README.md"
  curl -sSfL -A hf-client -o "UPSTREAM_README.md.$uprev" "$HF/$up/resolve/$uprev/README.md"
  curl -sSfL -A hf-client -o "UPSTREAM_LICENSE.$uprev" "$HF/$up/resolve/$uprev/$uplic"
  lic_card=$(sed -n '1,30p' "README.md.$rev" | grep -m1 -i '^license:' | tr -d '\r')
  lic_up=$(sed -n '1,40p' "UPSTREAM_README.md.$uprev" | grep -m1 -i '^license:' | tr -d '\r')
  {
    echo ""
    echo "===== MTP receipt $(date -u +%FT%TZ) ====="
    echo "file:            $gguf  sha256=$want"
    echo "repo:            $repo  revision=$rev"
    echo "upstream model:  $up  revision=$uprev"
    echo "download date:   $(date -u +%F) (UTC)"
    echo "account used:    none (anonymous HTTPS download, no Hugging Face login or token)"
    echo "licence:         Apache-2.0 (quantizer card '$lic_card'; upstream card '$lic_up'; upstream LICENSE copied)"
    echo "gated:           no (no licence acceptance was required or given)"
    echo "licence files (sha256):"
    for f in "README.md.$rev" "UPSTREAM_README.md.$uprev" "UPSTREAM_LICENSE.$uprev"; do [ -f "$f" ] && echo "  $(sha256sum "$f")"; done
    echo "note:            $repo ships no LICENSE file of its own; the upstream Qwen LICENSE is kept here."
    echo "terms relied on: Apache License 2.0 — commercial use allowed, no revenue/user threshold;"
    echo "                 outputs are not restricted by the licence; redistribution of the weights must"
    echo "                 keep the licence + any NOTICE and mark modifications; no trademark rights granted."
    echo "use here:        local benchmarking on PS4 Pro (thebe); weights not redistributed."
  } >> LICENSE_RECEIPT.txt
  log "receipt written: $D/LICENSE_RECEIPT.txt"
done
log "FETCHDONE"
