#!/bin/bash
# Avalon (gfx906 port of github.com/freriadoc/Avalon @ad2c6e7) vs the production Strata on the 2x MI50, one phase per call:
#   avalon_ab.sh <phase> [args]
# Phases (all GPU work under gpu-tune/safe-run.sh -l 80; benches cool to < 50 C first, abort at 76 C):
#   strata-base        client-only re-measure of the RUNNING production (decode prose/codegen/codeedit + 32k prefill)
#   stop-prod          systemctl stop strata-flashnext (ONLY with the user's OK)
#   tbo                test-backend-ops on card 0 for the ops Avalon changed (GPU vs CPU reference)
#   ppl <tag> <model>  llama-perplexity 8 x 4096 on data/ppl/{en,fr,code}.txt (GPUS / LAYER_DEV as serve-avalon.sh)
#   up <tag>           start serve-avalon.sh in tmux (knobs: GPUS, LAYER_DEV, MODEL, MTP, CTX, UB, ...), wait for /health
#   down               stop the Avalon server
#   bench <tag>        smoke + decode 4096/codegen/codeedit (512 tok x3, WARMUP 256) + 32k prefill
#   accept <tag>       needles 32k (0.4, 0.7) + the five opencode agent tasks
#   restore-prod       stop Avalon, systemctl start strata-flashnext, wait for /v1/models, smoke
set -u
B=/root/strata-ab/bench; SR=/root/gfx-build/gpu-tune/safe-run.sh; L=/root/strata-ab/logs
AU=http://127.0.0.1:8003; AM=qwen3.8-flash-next-avalon
PU=http://127.0.0.1:8000; PM=qwen3.8-flash-next-iq3s
cool() { while [ $(cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1) -ge ${1:-50}000 ]; do sleep 5; done; }
health() { for i in $(seq 1 ${2:-180}); do curl -sf -m 5 "$1" >/dev/null && return 0; sleep 5; done; return 1; }
ph=$1; shift
cd $B
case $ph in
strata-base)
  T=${1:-S-base-20261101}
  cool; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $PU $PM $T decode 4096 codegen codeedit
  cool; COOL_C=50 ABORT_C=76 REPS=1 SEG=2 $SR -l 80 -- python3 abbench.py $PU $PM $T prefill 32768
  python3 summarize.py /root/strata-ab/results $T | grep -E "==|decode|prefill"
  ;;
stop-prod)
  systemctl stop strata-flashnext; sleep 3; systemctl is-active strata-flashnext
  cat /sys/class/drm/card[01]/device/mem_info_vram_used
  ;;
tbo)
  OPS=${OPS:-MUL_MAT,MUL_MAT_ID,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION,FWHT_GATE,FWHT_SET_ROWS,FLASH_ATTN_EXT,SSM_CONV,TOP_K,ARGSORT,SOFT_MAX,ROPE,RMS_NORM,GET_ROWS,SET_ROWS,CPY,ADD,MUL,GLU,SCALE}
  cool; $SR -l 80 -- docker run --rm --name avalon-tbo --label gfxjob=1 --device=/dev/kfd --device=/dev/dri \
    --group-add 992 --group-add 44 -e HIP_VISIBLE_DEVICES=0 -v /root/strata-ab/src/Avalon:/src:ro \
    --entrypoint /src/build-906/bin/test-backend-ops avalon-env:rocm7.14 test -b ROCm0 -o "$OPS" 2>&1 | tee $L/avalon-tbo.log | grep -E "FAIL|Backend|passed|tests" | tail -40
  ;;
ppl)
  T=$1 MODEL=$2
  ENVS=(-e HIP_VISIBLE_DEVICES=${GPUS:-0}); [ "${LAYER_DEV:-0}" = 1 ] && ENVS+=(-e GGML_MOE_CACHE_LAYER_DEVICE=1)
  for f in en fr code; do
    cool; $SR -l 80 -- docker run --rm --name avalon-ppl --label gfxjob=1 --device=/dev/kfd --device=/dev/dri \
      --group-add 992 --group-add 44 --ipc=host "${ENVS[@]}" -v /root/strata-ab/src/Avalon:/src:ro \
      -v /root/strata-ab/models:/models:ro -v /root/strata-ab/data/ppl:/ppl:ro ${EXTRA_DOCKER:-} \
      --entrypoint /src/build-906/bin/llama-perplexity avalon-env:rocm7.14 \
      -m /models/$MODEL -f /ppl/$f.txt -c 4096 --chunks 8 -b 4096 -ub 4096 -fa on ${EXTRA:-} \
      > $L/avalon-ppl-$T-$f.log 2>&1
    echo "$T $f: $(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.]+' $L/avalon-ppl-$T-$f.log)"
  done
  ;;
up)
  T=$1
  tmux kill-session -t avalon-srv 2>/dev/null; docker rm -f avalon >/dev/null 2>&1
  cool 55
  tmux new-session -d -s avalon-srv "$SR -l 80 -- /root/strata-ab/serve-avalon.sh > $L/avalon-srv-$T.log 2>&1"
  t0=$(date +%s)
  if health $AU/health 240; then echo "UP $T after $(( $(date +%s) - t0 )) s"; else echo "NOT UP $T"; tail -30 $L/avalon-srv-$T.log; exit 1; fi
  grep -E "MoE cache|moe cache|expert cache|fit|VRAM|offloaded|model buffer|KV buffer|compute buffer" $L/avalon-srv-$T.log | tail -25
  ;;
down)
  docker stop -t 20 avalon >/dev/null 2>&1; tmux kill-session -t avalon-srv 2>/dev/null; docker rm -f avalon >/dev/null 2>&1; echo down
  ;;
bench)
  T=$1
  URL=$AU MODEL=$AM $SR -l 80 -- python3 smoke.py
  cool; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $AU $AM $T decode 4096 codegen codeedit
  cool; COOL_C=50 ABORT_C=76 REPS=1 SEG=${SEG:-2} $SR -l 80 -- python3 abbench.py $AU $AM $T prefill 32768
  python3 summarize.py /root/strata-ab/results $T | grep -E "==|decode|prefill"
  ;;
accept)
  T=$1
  cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $AU $AM 32768 0.4
  cool; ABORT_C=76 $SR -l 80 -- python3 needle.py $AU $AM 32768 0.7
  cool; (cd /root/strata-ab/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $AU $AM A-$T)
  python3 summarize.py /root/strata-ab/results x | grep -E "agent-A-$T"
  ;;
restore-prod)
  bash $0 down
  systemctl start strata-flashnext
  if health $PU/v1/models 120; then echo "PRODUCTION UP"; else echo "PRODUCTION NOT UP"; systemctl status strata-flashnext --no-pager | tail -20; exit 1; fi
  URL=$PU MODEL=$PM $SR -l 80 -- python3 smoke.py
  ;;
*) echo "unknown phase $ph"; exit 2 ;;
esac
