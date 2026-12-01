#!/bin/bash
# fetch-q4_0.sh — run ON thebe (CPU/network only, no GPU). Downloads Q4_0 GGUFs of the
# micro models already profiled, each with its card + licence + LICENSE_RECEIPT.txt
# (lab rule 2026-10-16). Anonymous download: no HF account/token is used.
# Pinned revisions so the receipt names exactly what was fetched.
#
# Optional environment (defaults reproduce the original Apache-2.0 Q4_0 run):
#   FETCH_LOG=path        log file (default ~/benchlogs/q4_0-fetch.log; truncated at start)
#   MIN_FREE_GB=n         abort unless this much is free on ~/models (default 15)
#   LICENCE_PROFILE=apache2 | lfm1.0
#     lfm1.0 = Liquid AI "LFM Open License v1.0" (custom, USD 10M revenue threshold). Also needs
#     LICENCE_ACCEPTED_BY and LICENCE_ACCEPTED_ON: the human who accepted the licence and the UTC date.
#     An agent never fills these in on its own; they record the owner's decision.
set -u
PROFILE=${LICENCE_PROFILE:-apache2}
case "$PROFILE" in
  apache2) ;;
  lfm1.0) [ -n "${LICENCE_ACCEPTED_BY:-}" ] && [ -n "${LICENCE_ACCEPTED_ON:-}" ] || {
            echo "LICENCE_PROFILE=lfm1.0 needs LICENCE_ACCEPTED_BY and LICENCE_ACCEPTED_ON" >&2; exit 3; } ;;
  *) echo "unknown LICENCE_PROFILE=$PROFILE" >&2; exit 3 ;;
esac
M=~/models; LOG=${FETCH_LOG:-~/benchlogs/q4_0-fetch.log}; mkdir -p ~/benchlogs; : > "$LOG"
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
free_gb=$(df -BG --output=avail $M | tail -1 | tr -dc 0-9)
log "free on $M: ${free_gb} GB"
[ "$free_gb" -ge "${MIN_FREE_GB:-15}" ] || { log "ABORT: need >=${MIN_FREE_GB:-15} GB free"; exit 2; }

HF=https://huggingface.co
# dir | repo | revision | gguf | upstream repo | upstream revision | upstream licence file (or -)
JOBS=(
 "unsloth__Qwen3-0.6B-GGUF|unsloth/Qwen3-0.6B-GGUF|50968a4468ef4233ed78cd7c3de230dd1d61a56b|Qwen3-0.6B-Q4_0.gguf|Qwen/Qwen3-0.6B|c1899de289a04d12100db370d81485cdf75e47ca|LICENSE"
 "unsloth__Qwen3-4B-GGUF|unsloth/Qwen3-4B-GGUF|22c9fc8a8c7700b76a1789366280a6a5a1ad1120|Qwen3-4B-Q4_0.gguf|Qwen/Qwen3-4B|1cfa9a7208912126459214e8b04321603b3df60c|LICENSE"
 "unsloth__gemma-4-E2B-it-GGUF|unsloth/gemma-4-E2B-it-GGUF|0314792d7f1f7e229411f620751375812bb9faf2|gemma-4-E2B-it-Q4_0.gguf|google/gemma-4-E2B-it|4adf15748de9e1a0097b6274cee9c15836c41c37|-"
)
# optional: a jobs file (same | format, # lines ignored) replaces the built-in list
if [ -n "${1:-}" ]; then mapfile -t JOBS < <(grep -vE '^\s*(#|$)' "$1"); fi
for jb in "${JOBS[@]}"; do
  IFS='|' read -r dir repo rev gguf up uprev uplic <<< "$jb"
  D=$M/$dir; mkdir -p "$D"; cd "$D" || continue
  log "== $repo@$rev $gguf"
  # expected sha256 = LFS oid from the pinned tree
  tree=$(curl -sS --retry 8 --retry-all-errors --retry-delay 5 -A hf-client "$HF/api/models/$repo/tree/$rev")
  want=$(printf '%s' "$tree" | python3 -c "
import sys,json
for f in json.load(sys.stdin):
    if f['path']=='$gguf': print((f.get('lfs') or {}).get('oid',''))")
  [ -n "$want" ] || { log "no LFS oid for $gguf, skipping"; continue; }
  if [ -f "$gguf" ] && [ "$(sha256sum "$gguf" | cut -d' ' -f1)" = "$want" ]; then log "already present, sha ok"
  else
    nice -n 15 ionice -c3 curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -C - -o "$gguf.part" "$HF/$repo/resolve/$rev/$gguf" || { log "download failed rc=$?"; continue; }
    got=$(sha256sum "$gguf.part" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { log "SHA MISMATCH got=$got want=$want (kept .part)"; continue; }
    mv "$gguf.part" "$gguf"; log "sha256 ok $got"
  fi
  # cards + licence (quantizer card, upstream card, upstream licence if it has one)
  curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -o "README.md.$rev" "$HF/$repo/resolve/$rev/README.md"
  curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -o "UPSTREAM_README.md.$uprev" "$HF/$up/resolve/$uprev/README.md"
  [ "$PROFILE" = lfm1.0 ] && curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -o "LICENSE.$rev" "$HF/$repo/resolve/$rev/LICENSE"
  [ "$uplic" != "-" ] && curl -sSfL --retry 8 --retry-all-errors --retry-delay 5 -A hf-client -o "UPSTREAM_LICENSE.$uprev" "$HF/$up/resolve/$uprev/$uplic"
  lic_card=$(sed -n '1,30p' "README.md.$rev" | grep -m1 -i '^license:' | tr -d '\r')
  lic_up=$(sed -n '1,40p' "UPSTREAM_README.md.$uprev" | grep -m1 -i '^license:' | tr -d '\r')
  if [ "$PROFILE" = lfm1.0 ]; then
    # NOTICE files at the pinned revisions (licence s.4(d) only bites if the Work ships one)
    notices=$( { printf '%s' "$tree"; echo; curl -sS --retry 8 --retry-all-errors --retry-delay 5 -A hf-client "$HF/api/models/$up/tree/$uprev"; } \
      | python3 -c "
import sys,json
s=sys.stdin.read(); d=json.JSONDecoder(); i=0; out=[]
while True:
    while i<len(s) and s[i].isspace(): i+=1
    if i>=len(s): break
    v,i=d.raw_decode(s,i); out+=[f['path'] for f in v if f['path'].upper().startswith('NOTICE')]
print(' '.join(out))")
    lictext_ok=yes
    for f in "LICENSE.$rev" "UPSTREAM_LICENSE.$uprev"; do
      { [ -f "$f" ] && grep -q 'LFM Open License v1.0' "$f" && grep -q '10,000,000' "$f"; } || lictext_ok=NO
    done
    [ "$lictext_ok" = yes ] || log "WARNING: licence text in $D is not the expected LFM Open License v1.0"
  fi
  if [ "$PROFILE" = apache2 ]; then {
    echo ""
    echo "===== Q4_0 receipt $(date -u +%FT%TZ) ====="
    echo "file:            $gguf  sha256=$want"
    echo "repo:            $repo  revision=$rev"
    echo "upstream model:  $up  revision=$uprev"
    echo "download date:   $(date -u +%F) (UTC)"
    echo "account used:    none (anonymous HTTPS download, no Hugging Face login or token)"
    echo "licence:         Apache-2.0 per upstream model-card metadata (quantizer card '$lic_card'; upstream card '$lic_up')"
    [ "${lic_card,,}" != "${lic_up,,}" ] && echo "  note: the quantizer card and the upstream card disagree; the upstream licence governs the weights."
    echo "gated:           no (no licence acceptance was required or given)"
    echo "licence files (sha256):"
    for f in "README.md.$rev" "UPSTREAM_README.md.$uprev" UPSTREAM_LICENSE.*; do [ -f "$f" ] && echo "  $(sha256sum "$f")"; done
    [ "$uplic" = "-" ] && echo "  note: neither $repo nor $up ships a LICENSE file at these revisions; the licence is stated only in the model cards above."
    echo "terms relied on: Apache License 2.0 — commercial use allowed, no revenue/user threshold;"
    echo "                 outputs are not restricted by the licence; redistribution of the weights must"
    echo "                 keep the licence + any NOTICE and mark modifications; no trademark rights granted."
    echo "use here:        local benchmarking on PS4 Pro (thebe); weights not redistributed."
  } >> LICENSE_RECEIPT.txt
  else {
    echo ""
    echo "===== GGUF receipt $(date -u +%FT%TZ) ====="
    echo "file:            $gguf  sha256=$want"
    echo "repo:            $repo  revision=$rev"
    echo "upstream model:  $up  revision=$uprev"
    echo "download date:   $(date -u +%F) (UTC)"
    echo "account used:    none (anonymous HTTPS download, no Hugging Face login or token)"
    echo "licence:         LFM Open License v1.0 (custom; card metadata 'license: other', license_name lfm1.0;"
    echo "                 quantizer card '$lic_card'; upstream card '$lic_up'). Licensor: Liquid AI, Inc."
    echo "gated:           no (Hugging Face gated=False; no click-through was required)"
    echo "accepted by:     $LICENCE_ACCEPTED_BY on $LICENCE_ACCEPTED_ON (UTC). The owner accepted it, not an agent;"
    echo "                 the agent only downloaded and recorded."
    echo "licence text:    checked to be LFM Open License v1.0 with the USD 10,000,000 threshold: $lictext_ok"
    echo "licence files (sha256):"
    for f in "LICENSE.$rev" "UPSTREAM_LICENSE.$uprev" "README.md.$rev" "UPSTREAM_README.md.$uprev"; do [ -f "$f" ] && echo "  $(sha256sum "$f")"; done
    echo "  note: the LICENSE files from the two repos may differ in whitespace/line endings only; read both."
    echo "NOTICE files:    ${notices:-none} (in $repo@$rev and $up@$uprev)"
    echo "terms relied on (read from the LICENSE text above):"
    echo "  - s.2/s.3: perpetual, worldwide, royalty-free copyright + patent licence to use, reproduce, make"
    echo "    derivative works of, sublicense and distribute the Work, all subject to the s.5 commercial limit."
    echo "  - s.5 Commercial Use limit: rights for Commercial Use (any use for direct or indirect commercial"
    echo "    advantage or monetary compensation) are conditioned on You or Your Legal Entity (You plus every"
    echo "    entity that controls, is controlled by, or is under common control with You; control = power"
    echo "    to direct management, 50%+ of the shares, or beneficial ownership)"
    echo "    not exceeding the Threshold = annual revenue of USD 10,000,000 or more. Commercial Use by a"
    echo "    Legal Entity over the Threshold is not licensed. The Threshold does not apply to a Qualified"
    echo "    Non-Profit (501(c)(3) or foreign equivalent) using it for Non-Commercial or Research Purposes."
    echo "    Non-commercial / research use carries no revenue limit in the text."
    echo "  - s.4 Redistribution: give recipients a copy of this License; mark modified files with prominent"
    echo "    change notices; keep copyright, patent, trademark and attribution notices; carry NOTICE"
    echo "    attributions if the Work ships a NOTICE file (none at these revisions, see above)."
    echo "  - s.3: the patent licence ends if we sue anyone claiming the Work infringes a patent."
    echo "  - s.7: no trademark rights except describing the origin of the Work."
    echo "  - s.11: the licence ends automatically on any breach; then all use stops and all copies are deleted."
    echo "  - s.8/s.9: provided AS IS, no warranty, no liability."
    echo "  - The text has no acceptable-use / prohibited-use list and says nothing about who owns or may"
    echo "    use model outputs."
    echo "use here:        local benchmarking on PS4 Pro (thebe); weights not redistributed. Any commercial"
    echo "                 use or shipping must first confirm Elyan Labs' Legal Entity is under the USD 10M"
    echo "                 Threshold; a customer above it would not be licensed for its own commercial use."
  } >> LICENSE_RECEIPT.txt
  fi
  log "receipt written: $D/LICENSE_RECEIPT.txt"
  python3 -c "import os;fd=os.open('$D/$gguf',os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)" 2>/dev/null
done
log "FETCHDONE"
