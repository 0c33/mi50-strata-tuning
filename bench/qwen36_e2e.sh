#!/bin/bash
# Qwen3.6-35B-A3B on llama.cpp (serve-qwen36.sh): start under the watchdog, smoke, decode 4k/32k, cold prefill 32k
# (segmented: llama-server's slot cache continues a prompt that extends the previous one, so chat-API segments reuse),
# 32k needle, the five agent tasks; leaves the server running (stop: docker stop qwen36).
set -u
B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; URL=http://127.0.0.1:8002; M=qwen3.6-35b-a3b; T=Q1-qwen36-llamacpp-75w
L=/root/strata-ab/logs
tmux kill-session -t qwen36 2>/dev/null
tmux new-session -d -s qwen36 "$SR -l 80 -- /root/strata-ab/serve-qwen36.sh 2>&1 | tee $L/qwen36-serve.log"
t0=$(date +%s)
until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 $URL/health)" = 200 ]; do
  sleep 5; [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "llama-server did not come up"; tail -20 $L/qwen36-serve.log; exit 1; }
done
echo "llama-server ready after $(( $(date +%s) - t0 )) s"
cd $B
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge 50000 ]; do sleep 5; done; }
URL=$URL MODEL=$M $SR -l 80 -- python3 smoke.py
cool; COOL_C=50 ABORT_C=74 REPS=3 $SR -l 80 -- python3 abbench.py $URL $M $T decode 4096 32768
cool; COOL_C=50 ABORT_C=74 REPS=2 SEG_CHARS=40000 $SR -l 80 -- python3 abbench.py $URL $M $T prefill 32768
cool; ABORT_C=74 $SR -l 80 -- python3 needle.py $URL $M 32768 0.4
cool; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $URL $M A5-qwen36-llamacpp)
python3 summarize.py /root/strata-ab/results $T
python3 summarize.py /root/strata-ab/results x | grep agent-A5
echo QWEN36_DONE
