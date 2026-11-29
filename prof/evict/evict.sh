#!/bin/bash
# usage: evict.sh <tag>   (root password in ~/.evictpw, mode 600; read then deleted)
# Not stdin: a backgrounded non-interactive bash gets stdin from /dev/null.
# Loops t_vaddloop (KFD queue) and, 4 s in, loads a big Vulkan model to squeeze GTT.
PW=$(cat ~/.evictpw 2>/dev/null); rm -f ~/.evictpw
[ -n "$PW" ] || { echo "no ~/.evictpw" >&2; exit 3; }
TAG=${1:-run}; D=~/benchlogs/evict; mkdir -p $D; L=$D/$TAG.log
G=/sys/class/drm/card0/device/mem_info_gtt_used
# Same Vulkan setup as every published bench. Without these, stock Mesa wedges comp_1.0.0 on its own.
export VK_ICD_FILENAMES=$HOME/mesa-ps4/share/vulkan/icd.d/radeon_icd.x86_64.json GGML_VK_PREFER_HOST_MEMORY=1
cd ~/pm4bridge
{
echo "== $(date -Is) $(uname -v) icd=$VK_ICD_FILENAMES host=$GGML_VK_PREFER_HOST_MEMORY"; free -m | sed -n 2p; echo "gtt_used $(( $(cat $G) >> 20 )) MiB"
( while :; do echo "gtt $(date +%T) $(( $(cat $G) >> 20 ))"; sleep 1; done ) > $D/$TAG.gtt & GP=$!
TAILN=200 ./run.sh t_vaddloop 240 160 250 > $D/$TAG.vadd 2>&1 & RP=$!
for i in $(seq 50); do P=$(pgrep -x t_vaddloop) && break; sleep 0.1; done
echo "t_vaddloop pid $P"
printf "%s\n" "$PW" | sudo -S -p "" python3 -u hqdscan.py watch "$P" > $D/$TAG.hqd 2>&1 &
sleep 1; grep -q "incorrect\|no password" $D/$TAG.hqd && { echo "hqdscan sudo failed"; kill $GP; pkill -x -P $RP timeout; exit 4; }
sleep 4
echo "== $(date +%T) launching squeeze"
timeout -k 5 120 ~/llama.cpp/build-vk/bin/llama-bench -m ~/models/unsloth__Qwen3-8B-GGUF/Qwen3-8B-Q3_K_S.gguf \
  -ngl 99 -lm none -fa 0 -p 0 -n 16 -r 1 2>&1 | grep -vE "^ggml_vulkan: [0-9]|^load" | tail -8
echo "== $(date +%T) squeeze done rc=${PIPESTATUS[0]}"
wait $RP; echo "== run.sh rc=$?"
kill $GP
echo "== $(date -Is) done"
} > $L 2>&1
