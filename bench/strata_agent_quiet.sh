#!/bin/bash
# Strata final config: start (under the watchdog), smoke + 32k needle, then the agent tasks.
set -u
L=/root/strata-ab/logs
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
tmux new-session -d -s strata "CFG=strata-iq3s-2gpu-final.json /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-final-quiet.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-final-quiet.log 2>/dev/null; do
  grep -qE 'END rc=|Traceback' $L/strata-serve-final-quiet.log 2>/dev/null && { echo "server failed"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "server timeout"; exit 1; }; sleep 5; done
echo "ready after $(( $(date +%s) - t0 )) s"
cd /root/strata-ab/bench
URL=http://127.0.0.1:8080 MODEL=qwen3.8-flash-next-iq3s /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 smoke.py
/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 needle.py http://127.0.0.1:8080 qwen3.8-flash-next-iq3s 32768 0.4
cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh http://127.0.0.1:8080 qwen3.8-flash-next-iq3s A6-strata-final-quiet
python3 /root/strata-ab/bench/summarize.py /root/strata-ab/results x | grep agent-A1
