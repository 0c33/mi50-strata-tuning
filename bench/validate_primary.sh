#!/bin/bash
# Validation of the running primary (strata-flashnext.service on :8000): smoke, 32k needles, the five agent tasks, decode
# on prose 4k / codegen / codeedit (WARMUP 256, 512 tokens x3).  Client side only: the service keeps running.
set -u
B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; U=http://127.0.0.1:8000
M=${M:-qwen3.8-flash-next-iq3s}; T=${T:-PQ-iq3s-quality}   # another config: M=<model name> T=<tag> validate_primary.sh
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done; }
cd $B
URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4
cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7
cool; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M A-$T)
python3 $B/summarize.py /root/strata-ab/results x | grep -E "agent-A-$T"
cool; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $T decode 4096 codegen codeedit
python3 $B/summarize.py /root/strata-ab/results $T | grep -E "==|decode"
echo VALIDATE_PRIMARY_DONE
