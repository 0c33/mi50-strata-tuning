#!/bin/bash
# One Strata tuning arm: restart the server with a config variant, wait until ready, run the short A/B set
# (decode 4k + 32k x3, cold prefill 32k x2), stop. Every arm on a fresh engine; all under the watchdog.
#   strata_variant.sh <tag> <config file in configs/> [image]      env: EXTRA_DOCKER (e.g. "-e STRATA_X=1")
set -u
TAG=$1 CFG=$2 IMAGE=${3:-strata-gfx906:0.1.47-011c9e6}
L=/root/strata-ab/logs
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
: > $L/strata-engine.log.$TAG    # the config's "log" is per run: copy it after
tmux new-session -d -s strata "IMAGE=$IMAGE CFG=$CFG EXTRA_DOCKER='${EXTRA_DOCKER:-}' /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-$TAG.log 2>/dev/null; do
  if grep -qE 'END rc=|Traceback|error:' $L/strata-serve-$TAG.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
    echo "[$TAG] server did not come up"; tail -20 $L/strata-serve-$TAG.log; exit 1
  fi
  sleep 5
done
echo "[$TAG] ready after $(( $(date +%s) - t0 )) s ($IMAGE, $CFG, ${EXTRA_DOCKER:-})"
cd /root/strata-ab/bench
COOL_C=50 REPS=3 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8080 qwen3.8-flash-next-iq3s $TAG decode 4096 32768
COOL_C=50 REPS=2 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8080 qwen3.8-flash-next-iq3s $TAG prefill 32768
cp $L/strata-engine.log $L/strata-engine.log.$TAG
python3 summarize.py /root/strata-ab/results $TAG
