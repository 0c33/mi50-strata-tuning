#!/bin/bash
# Follow-up screen (4k decode x5, fresh engine each, PP=0 greedy, STRATA_DECODE_TIMING on):
#  H1 serial loop vs the pipelined G0 on identical requests; H2 the per-kernel-node cost (STRATA_DUMMY_NODES=8 adds 8 empty
#  graph nodes per layer = 384 per window: (ms/window H2 - G0) / 384 = one node's cost); H3 the speculation gate at 0.5.
set -u
B=/root/strata-ab/bench
env_of() { local o="-e STRATA_DECODE_TIMING=1"; for kv in $*; do o="$o -e $kv"; done; echo "$o"; }
arm() {
  local tag=$1 cfg=$2; shift 2
  SKIP32=1 EXTRA_DOCKER="$(env_of "$@")" $B/strata_dec_arm.sh $tag $cfg
  grep -E "^strata pipeline:.*speculative|^strata decode timing: [0-9]+ windows" /root/strata-ab/logs/strata-engine.log | tail -4 | cut -c1-200
  docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 5
}
arm H1-s3-pw0     strata-final-spec3-pw0.json
arm H2-s3-dummy8  strata-final-spec3.json STRATA_DUMMY_NODES=8
arm H3-s3-theta05 strata-final-spec3.json STRATA_PIPELINE_DEBUG=1 STRATA_PIPELINE_THETA=0.5
arm H4-spec2      strata-final-spec2.json
arm H5-s3-rep     strata-final-spec3.json
echo SCREEN_H_DONE
