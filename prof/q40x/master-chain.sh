#!/bin/bash
# wait for the PREP_ONLY build (pid $1), then run the GPU part if it finished cleanly
O=~/benchlogs/master
while kill -0 $1 2>/dev/null; do sleep 20; done
if grep -q PREPDONE $O/run.log 2>/dev/null; then
  echo "$(date -u +%FT%TZ) chain: PREPDONE seen, starting GPU part" >> $O/run.log
  SKIP_PREP=1 $O/master-run.sh > $O/gpu.out 2>&1
else
  echo "$(date -u +%FT%TZ) chain: NO PREPDONE, GPU part not started" >> $O/run.log
fi
