#!/bin/bash
# Night 2026-11-07 A/B arm: start Strata with IMAGE + CFG (+ EXTRA_DOCKER env switches) on 127.0.0.1:8080 under the watchdog,
# wait for ready, run decode (prose 4k, codegen, codeedit; WARMUP 256, 512 tokens x REPS) and cold prefill 4k + 32k (SEG 2),
# keep the engine log, stop.  The production service must be stopped first (same container name, GPUs, RAM).
#   night_arm.sh <tag> <cfg in configs/> <image>      env: EXTRA_DOCKER, REPS (3), PREFILL (1 = run prefill), KEEP (1 = leave running)
set -u
TAG=$1 CFG=$2 IMAGE=$3
L=/root/strata-ab/logs; N=$L/night-1107; SR=/root/gfx-build/gpu-tune/safe-run.sh; B=/root/strata-ab/bench
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080
systemctl is-active -q strata-flashnext && { echo "production is running: stop it first"; exit 2; }
docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge ${1:-50}000 ]; do sleep 5; done; }
cool 50
tmux new-session -d -s strata "IMAGE=$IMAGE CFG=$CFG EXTRA_DOCKER='${EXTRA_DOCKER:-}' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $N/serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $N/serve-$TAG.log 2>/dev/null; do
  if grep -qE 'END rc=|Traceback|rror:' $N/serve-$TAG.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
    echo "[$TAG] server did not come up"; tail -25 $N/serve-$TAG.log; cp $L/strata-engine.log $N/engine-$TAG.log 2>/dev/null; exit 1
  fi
  sleep 5
done
echo "[$TAG] ready after $(( $(date +%s) - t0 )) s ($IMAGE, $CFG, ${EXTRA_DOCKER:-})"
cd $B
W=0; t() { local r=$?; { [ $r = 5 ] || [ $r = 6 ]; } && W=$r; return 0; }
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-$TAG.txt 2>&1; t; tail -3 $N/smoke-$TAG.txt
cool 50; COOL_C=50 ABORT_C=76 REPS=${REPS:-3} WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $TAG decode 4096 codegen codeedit >/dev/null; t
if [ "${PREFILL:-1}" = 1 ]; then
  cool 48; COOL_C=48 ABORT_C=76 REPS=1 $SR -l 80 -- python3 abbench.py $U $M $TAG prefill 4096 >/dev/null; t
  cool 48; COOL_C=48 ABORT_C=76 REPS=1 SEG=2 $SR -l 80 -- python3 abbench.py $U $M $TAG prefill 32768 >/dev/null; t
fi
cp $L/strata-engine.log $N/engine-$TAG.log
python3 summarize.py /root/strata-ab/results $TAG | grep -vE "^$" | tail -12
if [ "${KEEP:-0}" != 1 ]; then docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; fi
[ $W != 0 ] && { echo "[$TAG] WATCHDOG rc=$W"; exit $W; }
echo "[$TAG] ARM_DONE"
