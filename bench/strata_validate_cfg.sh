#!/bin/bash
# Full validation of one Strata config: smoke, 32k needles, the five agent tasks, cold prefill 32k x2, decode 32k x3
# (+ the 4k prose / code workloads already screened).  strata_validate_cfg.sh <tag> <config> <image> <model> [env K=V ...]
set -u
TAG=$1 CFG=$2 IMG=$3 MODEL=$4; shift 4
L=/root/strata-ab/logs; B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; U=http://127.0.0.1:8080
ED="-e STRATA_DECODE_TIMING=1"; for kv in "$@"; do ED="$ED -e $kv"; done
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
: > $L/strata-engine.log
tmux new-session -d -s strata "IMAGE=$IMG CFG=$CFG EXTRA_DOCKER='$ED' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-$TAG.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-$TAG.log 2>/dev/null; do
  grep -qE 'END rc=|Traceback' $L/strata-serve-$TAG.log 2>/dev/null && { echo "server failed"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "server timeout"; exit 1; }; sleep 5; done
echo "[$TAG] ready after $(( $(date +%s) - t0 )) s ($IMG $CFG $ED)"
cd $B
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done; }
URL=$U MODEL=$MODEL $SR -l 80 -- python3 smoke.py
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $MODEL 32768 0.4
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $MODEL 32768 0.7
cool; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $MODEL A-$TAG)
python3 $B/summarize.py /root/strata-ab/results x | grep -E "agent-A-$TAG"
cool; COOL_C=50 ABORT_C=76 REPS=2 $SR -l 80 -- python3 abbench.py $U $MODEL $TAG-pf prefill 32768
cool; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=128 $SR -l 80 -- python3 abbench.py $U $MODEL $TAG-32k decode 32768
cp $L/strata-engine.log $L/strata-engine.log.$TAG
python3 $B/summarize.py /root/strata-ab/results $TAG-pf $TAG-32k | grep -E "==|decode|prefill"
docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
echo VALIDATE_${TAG}_DONE
