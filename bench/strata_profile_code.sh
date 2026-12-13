#!/bin/bash
# Profile arm: per-stage GPU time (STRATA_VERIFY_PROFILE=1, slows decode ~20%: compare stages, not speed) of a config on
# the code workloads, pipelined decode.  strata_profile_code.sh <tag> <config> [image] [model]
set -u
TAG=$1 CFG=$2 IMG=${3:-strata-gfx906:0.1.47-011c9e6} MODEL=${4:-qwen3.8-flash-next-iq3s}
B=/root/strata-ab/bench; L=/root/strata-ab/logs; SR=/root/gfx-build/gpu-tune/safe-run.sh
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
: > $L/strata-engine.log
tmux new-session -d -s strata "IMAGE=$IMG CFG=$CFG EXTRA_DOCKER='-e STRATA_DECODE_TIMING=1 -e STRATA_VERIFY_PROFILE=1' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-$TAG.log 2>/dev/null; do
  grep -qE 'END rc=|Traceback' $L/strata-serve-$TAG.log 2>/dev/null && { echo "[$TAG] failed"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "[$TAG] timeout"; exit 1; }; sleep 5; done
(cd $B && COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py http://127.0.0.1:8080 $MODEL $TAG decode codegen codeedit)
cp $L/strata-engine.log $L/strata-engine.log.$TAG
grep -E "decode GPU stages" $L/strata-engine.log | tail -2 | sed 's/|/\n   |/g' | cut -c1-700
grep -E "^strata decode timing: [0-9]+ windows|pipeline classes" $L/strata-engine.log | tail -3 | cut -c1-250
docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
echo PROFILE_DONE
