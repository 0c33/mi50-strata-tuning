#!/bin/bash
# DeepSeek-V4.1 arm: fresh engine (serve-ds41.sh) with a config variant + env, decode after a 4k prompt (x3, 128 tokens),
# the engine's own pass split printed.  ds_dec_arm.sh <tag> <config in configs/>   env: EXTRA_DOCKER ("-e K=V ...")
set -u
TAG=$1 CFG=$2
L=/root/strata-ab/logs
docker stop ds41 >/dev/null 2>&1; tmux kill-session -t ds41 2>/dev/null; sleep 3
: > $L/ds41-engine.log
tmux new-session -d -s ds41 "CFG=$CFG XSRC=${XSRC:-/root/strata-ab/src/Xolotl-port} EXTRA_DOCKER='${EXTRA_DOCKER:-}' /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-ds41.sh 2>&1 | tee $L/ds41-serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/ds41-serve-$TAG.log 2>/dev/null; do
  if grep -qE 'END rc=|Traceback' $L/ds41-serve-$TAG.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
    echo "[$TAG] server did not come up"; tail -20 $L/ds41-serve-$TAG.log; tail -20 $L/ds41-engine.log; exit 1; fi
  sleep 5
done
echo "[$TAG] ready after $(( $(date +%s) - t0 )) s ($CFG, ${XSRC:-port1}, ${EXTRA_DOCKER:-})"
grep -E "^tier:|remote tier|DSpark:|VRAM ready seed|dense requant" $L/ds41-engine.log | cut -c1-160
cd /root/strata-ab/bench
COOL_C=50 ABORT_C=76 REPS=3 MAX_TOKENS=128 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8161 deepseek-v4.1-flash-1017 $TAG decode 4096
cp $L/ds41-engine.log $L/ds41-engine.log.$TAG
grep -E "pass split|DSpark [0-9]+ passes|^serve: [0-9]+ tokens in" $L/ds41-engine.log | tail -6 | cut -c1-200
python3 summarize.py /root/strata-ab/results $TAG | grep -E "==|decode|prime"
