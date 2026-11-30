#!/bin/bash
# usage: run.sh <logname> [VAR=val ...] -- runs hsafill with HSA_ENABLE_SDMA=0, 60 s cap
cd "$(dirname "$0")"; NAME="$1"; shift
L=~/rocm-src/logs/tests/$NAME.log
K(){ journalctl -k -b --no-pager | grep -v "UFW BLOCK"; }
T(){ K | grep -ciE "ring .*timeout|kfd.*(hang|reset|timeout)|preemption time out|Resetting wave|Failed to (evict|quiesce|recover)"; }
B=$(T); N0=$(K | wc -l)
env HSA_ENABLE_SDMA=0 PS4_PM4_TIMEOUT_MS=5000 "$@" timeout -k 5 60 ./hsafill k.co > "$L" 2>&1; RC=$?
echo "== $NAME rc=$RC  gpu-trouble lines before=$B after=$(T)  log=$L"; cat "$L"
echo "-- new kernel lines:"; K | tail -n +$((N0+1)) | tail -20
sleep 6; pgrep -l hsafill && echo "!! hsafill still alive"; K | tail -n +$((N0+1)) | tail -6 | grep -iE "preempt|Reset|evict" 
