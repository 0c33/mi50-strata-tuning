#!/bin/bash
# vLLM MTP profile, third pass: the long-context runs with size-bounded segments (SEG_CHARS=20000, ~5.5k tokens: a
# read under ~50 s) and the client abort at 74 C (card 1 heats ~1 C per 5-8 s under vLLM's prefill at the 75 W cap and
# the chunk in flight finishes after an abort), then needles (pre-read in 6 parts) and the agent tasks. Before every
# step: wait for the server (a watchdog restart) and for cool cards.
set -u
B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; URL=http://127.0.0.1:8000; M=qwen3.8-27b; T=V1-vllm-mtp-75w
ready() {
  until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 $URL/health)" = 200 ]; do sleep 10; done
  while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done
}
bench() { ready; COOL_C=50 ABORT_C=74 SEG_CHARS=20000 SEG_API=completions $SR -l 80 -s -- python3 $B/abbench.py $URL $M "$@"; }
cd $B
REPS=2 bench $T prefill 32768
REPS=3 bench $T decode 131072
#EPS=1 bench $T prefill 143360
ready; ABORT_C=74 PREREAD=6 $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.4
ready; ABORT_C=74 PREREAD=6 $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.7
ready; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $URL $M A4-vllm-mtp)
python3 summarize.py /root/strata-ab/results $T
python3 summarize.py /root/strata-ab/results x | grep agent-A
echo VLLM_REST3_DONE
