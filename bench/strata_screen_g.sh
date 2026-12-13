#!/bin/bash
# Screen G: Q2_0 spec 2 + EN vocab + kv16 base: the persistent hc read, theta 0.1, 4-bit drafter, spec 3.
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
H=strata-gfx906:0.1.47-011c9e6-hcp64
arm G1-q2-s2-hcp          strata-E-q2-s2-en-kv16.json        $H qwen3.8-flash-next-q2_0 STRATA_HC_PERSIST=1
arm G2-q2-s2-hcp-th01     strata-E-q2-s2-en-kv16.json        $H qwen3.8-flash-next-q2_0 STRATA_HC_PERSIST=1 STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_THETA=0.1
arm G3-q2-s2-hcp-q4all    strata-E-q2-s2-en-kv16-q4all.json  $H qwen3.8-flash-next-q2_0 STRATA_HC_PERSIST=1
arm G4-q2-s3-hcp          strata-E-q2-s3-en-kv16.json        $H qwen3.8-flash-next-q2_0 STRATA_HC_PERSIST=1
echo SCREEN_G_DONE
