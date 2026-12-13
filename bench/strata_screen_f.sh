#!/bin/bash
# Screen F: Q2_0 (all-Q2_0 experts, no lookup-table formats) with the combined settings; then repeat starts of the finalists.
# (prompts/pcodeedit.json, mostly copied text: the lookup / suffix drafts' case), 512 greedy tokens x3, fresh engine per arm.
set -u
B=/root/strata-ab/bench; L=/root/strata-ab/logs; SR=/root/gfx-build/gpu-tune/safe-run.sh
arm() {  # arm <tag> <config> <image> <model> <env...>
  local tag=$1 cfg=$2 img=$3 model=$4; shift 4
  local ed="-e STRATA_DECODE_TIMING=1"; for kv in "$@"; do ed="$ed -e $kv"; done
  docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
  : > $L/strata-engine.log
  tmux new-session -d -s strata "IMAGE=$img CFG=$cfg EXTRA_DOCKER='$ed' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-$tag.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $L/strata-serve-$tag.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback' $L/strata-serve-$tag.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      echo "[$tag] server did not come up"; tail -5 $L/strata-serve-$tag.log; return 1; fi
    sleep 5
  done
  echo "[$tag] ready after $(( $(date +%s) - t0 )) s ($img, $cfg, $ed)"
  (cd $B && COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py http://127.0.0.1:8080 $model $tag decode codegen codeedit 4096)
  cp $L/strata-engine.log $L/strata-engine.log.$tag
  grep -E "^strata pipeline:.*speculative|^strata decode timing: [0-9]+ windows|lookup chain" $L/strata-engine.log | grep -v "decode timing: 1 windows" | tail -6 | cut -c1-200
  (cd $B && python3 summarize.py /root/strata-ab/results $tag | grep -E "==|decode")
  docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 5
}
S=strata-gfx906:0.1.47-011c9e6




H=strata-gfx906:0.1.47-011c9e6-hcp64
arm F1-q2-s3-en-kv16      strata-E-q2-s3-en-kv16.json      $S qwen3.8-flash-next-q2_0
arm F2-q2-s2-en-kv16      strata-E-q2-s2-en-kv16.json      $S qwen3.8-flash-next-q2_0
arm F3-xxs-s3-en-kv16-r2  strata-E-xxs-s3-en-kv16.json     $S qwen3.8-flash-next-iq3xxs
arm F4-s3-en-kv16-r2      strata-E-s3-en-kv16.json         $S qwen3.8-flash-next-iq3s
echo SCREEN_F_DONE
