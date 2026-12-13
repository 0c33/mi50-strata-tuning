#!/bin/bash
# Validation of the v2 Strata config (final + --spec 2): smoke, 32k needles, the five agent tasks (opencode, thinking on:
# the server's model-card thinking sampling), then decode after a 131k prompt (SEG=4, cool-downs).  PP=0 greedy decode.
set -u
L=/root/strata-ab/logs; B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh
CFG=strata-iq3s-2gpu-final-v2.json; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
: > $L/strata-engine.log
tmux new-session -d -s strata "CFG=$CFG EXTRA_DOCKER='-e STRATA_DECODE_TIMING=1' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-V2.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-V2.log 2>/dev/null; do
  grep -qE 'END rc=|Traceback' $L/strata-serve-V2.log 2>/dev/null && { echo "server failed"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "server timeout"; exit 1; }; sleep 5; done
echo "ready after $(( $(date +%s) - t0 )) s"
cd $B
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done; }
URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7
cool; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M A8-strata-v2-spec2)
cp $L/strata-engine.log $L/strata-engine.log.A8-agent
python3 $B/summarize.py /root/strata-ab/results x | grep -E "agent-A(6|8)"
cool; COOL_C=50 ABORT_C=76 REPS=3 SEG=4 $SR -l 80 -- python3 abbench.py $U $M V2-spec2-128k decode 131072
cp $L/strata-engine.log $L/strata-engine.log.V2-128k
python3 $B/summarize.py /root/strata-ab/results V2-spec2-128k | grep -E "==|decode"
echo VALIDATE_V2_DONE
