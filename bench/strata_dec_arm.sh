#!/bin/bash
# Decode-focused Strata arm: fresh engine with a config variant, decode 4k x5 + 32k x3 (more reps than strata_variant.sh:
# decode varies +-10% run to run), engine log kept per arm.  strata_dec_arm.sh <tag> <config> [image]
set -u
TAG=$1 CFG=$2 IMAGE=${3:-strata-gfx906:0.1.47-011c9e6}
L=/root/strata-ab/logs
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
: > $L/strata-engine.log
tmux new-session -d -s strata "IMAGE=$IMAGE CFG=$CFG EXTRA_DOCKER='${EXTRA_DOCKER:-}' /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-$TAG.log 2>/dev/null; do
  if grep -qE 'END rc=|Traceback' $L/strata-serve-$TAG.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
    echo "[$TAG] server did not come up"; tail -20 $L/strata-serve-$TAG.log; exit 1; fi
  sleep 5
done
echo "[$TAG] ready after $(( $(date +%s) - t0 )) s ($IMAGE, $CFG, ${EXTRA_DOCKER:-})"
cd /root/strata-ab/bench
COOL_C=50 ABORT_C=76 REPS=5 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8080 ${MODEL:-qwen3.8-flash-next-iq3s} $TAG decode 4096
[ "${SKIP32:-0}" = 1 ] || COOL_C=50 ABORT_C=76 REPS=3 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8080 ${MODEL:-qwen3.8-flash-next-iq3s} $TAG decode 32768
cp $L/strata-engine.log $L/strata-engine.log.$TAG
grep -E "decode timing: [0-9]+ windows" $L/strata-engine.log | tail -2 | cut -c1-200
python3 summarize.py /root/strata-ab/results $TAG | grep -E "==|decode"
