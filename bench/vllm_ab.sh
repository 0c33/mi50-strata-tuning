#!/bin/bash
# The vLLM side of the A/B, same harness and prompts as Strata's (abbench.py), at the power cap the host sets.
#   vllm_ab.sh mtp      the production agent profile (serve-agent.sh via the systemd service: MTP k=3, 200k, RAM tier)
#   vllm_ab.sh dflash2  serve-dflash2.sh (DFlash2 k=7, 32k context, no prefix cache), under the watchdog
# Long reads are segmented (SEG=k, SEG_API=completions: exact token prefixes, checked first with tmpl_check.py) so a
# read at the fixed cap stays under the 80 C watchdog; a straight read that the harness aborts at ABORT_C is retried
# segmented. Strata must be stopped first (GPUs and RAM).
set -u
MODE=$1
B=/root/strata-ab/bench
L=/root/strata-ab/logs
SR=/root/gfx-build/gpu-tune/safe-run.sh
URL=http://127.0.0.1:8000
M=qwen3.8-27b
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
wait_health() {
  local t0=$(date +%s)
  until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 $URL/health)" = 200 ]; do
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { echo "vLLM did not come up"; exit 1; }
    sleep 10
  done
  echo "vLLM healthy after $(( $(date +%s) - t0 )) s"
}
bench() {   # bench <tag> <mode> <sizes...>   (env SEG / SEG_API / REPS passed through)
  COOL_C=${COOL_C:-50} ABORT_C=${ABORT_C:-78} $SR -l 80 -s -- python3 $B/abbench.py $URL $M "$@"
}
cd $B
if [ "$MODE" = mtp ]; then
  T=V1-vllm-mtp-75w
  systemctl start vllm-qwen38; wait_health
  python3 tmpl_check.py $URL $M 131072 8 && python3 tmpl_check.py $URL $M 143360 8 || { echo "template check failed"; exit 1; }
  URL=$URL MODEL=$M $SR -l 80 -s -- python3 smoke.py
  REPS=3 SEG=2 SEG_API=completions bench $T decode 4096 32768
  REPS=3 bench $T prefill 32768 || REPS=3 SEG=2 SEG_API=completions bench $T prefill 32768
  REPS=3 SEG=8 SEG_API=completions bench $T decode 131072
  REPS=1 SEG=8 SEG_API=completions bench $T prefill 143360
  $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.4
  $SR -l 80 -s -- python3 needle.py $URL $M 32768 0.7
  (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $URL $M A2-vllm-mtp)
elif [ "$MODE" = dflash2 ]; then
  T=V2-vllm-dflash2-75w
  systemctl stop vllm-qwen38
  tmux kill-session -t dflash 2>/dev/null
  tmux new-session -d -s dflash "$SR -l 80 -s -- /root/gfx-build/serve-dflash2.sh 2>&1 | tee $L/vllm-dflash2-serve.log"
  wait_health
  URL=$URL MODEL=$M $SR -l 80 -s -- python3 smoke.py
  # no prefix cache in this profile: every request reads its whole prompt, so no segmenting; 32k reads may abort
  REPS=3 bench $T decode 4096
  REPS=2 bench $T decode 32768 || echo "dflash2 decode 32768 aborted (thermal)"
  REPS=2 bench $T prefill 32768 || echo "dflash2 prefill 32768 aborted (thermal)"
  docker stop vllm-qwen38 >/dev/null 2>&1; tmux kill-session -t dflash 2>/dev/null
fi
python3 summarize.py /root/strata-ab/results ${T}
