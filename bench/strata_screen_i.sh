#!/bin/bash
# Screen I (spec 2 base): the wave64 persistent hyper-connection read (patched image), the layer split re-balanced for the
# pipelined decode, IQ3_XXS.  4k x5 each; I0 / I1 also 32k x3.  PP=0 greedy, STRATA_DECODE_TIMING on.
set -u
B=/root/strata-ab/bench
NEW=strata-gfx906:0.1.47-011c9e6-hcp64
env_of() { local o="-e STRATA_DECODE_TIMING=1"; for kv in $*; do o="$o -e $kv"; done; echo "$o"; }
arm() {  # arm <tag> <config> <image> <SKIP32> <env...>
  local tag=$1 cfg=$2 img=$3 s32=$4; shift 4
  SKIP32=$s32 EXTRA_DOCKER="$(env_of "$@")" $B/strata_dec_arm.sh $tag $cfg $img
  grep -E "^strata hc:|^strata pipeline:.*speculative|^strata decode timing: [0-9]+ windows" /root/strata-ab/logs/strata-engine.log | grep -v "decode timing: 1 windows" | tail -3 | cut -c1-200
  docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 5
}
arm I0-spec2         strata-final-spec2.json      strata-gfx906:0.1.47-011c9e6 0
arm I1-spec2-hcp64   strata-final-spec2.json      $NEW 0 STRATA_HC_PERSIST=1
arm I2-spec2-ls25    strata-final-spec2-ls25.json strata-gfx906:0.1.47-011c9e6 1
arm I3-spec2-ls29    strata-final-spec2-ls29.json strata-gfx906:0.1.47-011c9e6 1
MODEL=qwen3.8-flash-next-iq3xxs arm I4-xxs-spec2 strata-iq3xxs-spec2.json strata-gfx906:0.1.47-011c9e6 1
echo SCREEN_I_DONE
