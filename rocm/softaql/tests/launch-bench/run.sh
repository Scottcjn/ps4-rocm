#!/bin/bash
# usage: run.sh <logname> [VAR=val ...] -- <lbench arguments after lb.co>
# Runs lbench with softaql enabled, SDMA off and a wall-clock cap, and shows
# new kernel log lines so GPU trouble is noticed straight away.
#   run.sh base        -- bench
#   run.sh base-ts     HSA_SOFTAQL_TS=1 -- bench
#   run.sh trim-verify HSA_SOFTAQL_FENCE_TRIM=1 -- verify
cd "$(dirname "$0")"; NAME="$1"; shift
ENVS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done; shift
mkdir -p logs; L="logs/$NAME.log"
K(){ journalctl -k -b --no-pager 2>/dev/null | grep -v "UFW BLOCK"; }
T(){ K | grep -ciE "ring .*timeout|kfd.*(hang|reset|timeout)|preemption time out|Resetting wave|Failed to (evict|quiesce|recover)"; }
B=$(T); N0=$(K | wc -l)
env HSA_SOFTAQL=1 HSA_ENABLE_SDMA=0 "${ENVS[@]}" timeout -k 5 "${LB_CAP_S:-120}" ./lbench lb.co "$@" > "$L" 2>&1; RC=$?
echo "== $NAME rc=$RC  gpu-trouble lines before=$B after=$(T)  log=$L"; cat "$L"
echo "-- new kernel lines:"; K | tail -n +$((N0+1)) | tail -20
