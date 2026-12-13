#!/bin/bash
# vLLM MTP profile: the steps the first pass skipped (its 32k cold read aborted at 78 C and the watchdog then refused
# the hot starts). Every step waits until the cards are below 50 C first; long reads in more segments.
set -u
B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; URL=http://127.0.0.1:8000; M=qwen3.8-27b; T=V1-vllm-mtp-75w
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done; }
bench() { cool; COOL_C=50 ABORT_C=78 $SR -l 80 -s -- python3 $B/abbench.py $URL $M "$@"; }
cd $B
t0=$(date +%s); until [ "$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 $URL/health)" = 200 ]; do sleep 10; [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo "vLLM not healthy"; exit 1; }; done
python3 tmpl_check.py $URL $M 131072 12 | tail -1; python3 tmpl_check.py $URL $M 143360 12 | tail -1
REPS=3 SEG=3 SEG_API=completions bench $T prefill 32768
REPS=3 SEG=12 SEG_API=completions bench $T decode 131072
REPS=1 SEG=12 SEG_API=completions bench $T prefill 143360
cool; PREREAD=3 $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.4
cool; PREREAD=3 $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.7
python3 summarize.py /root/strata-ab/results $T
(cool; cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $URL $M A3-vllm-mtp)
python3 summarize.py /root/strata-ab/results x | grep agent-A
echo VLLM_REST_DONE
