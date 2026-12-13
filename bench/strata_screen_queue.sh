#!/bin/bash
# Screening queue (4k decode x5 per arm, fresh engine each): decode-speed switches that Strata turns on by default only
# on gfx12 / gfx1151, measured on gfx906.  Every row carries text_sha (the greedy answer's hash) for the exactness check.
set -u
B=/root/strata-ab/bench
DEC="STRATA_Q8_PACKED=1 STRATA_Q6_PACKED=1 STRATA_MMVF_ROWS=1 STRATA_ATTN_LANECELL=1 STRATA_EXPERT_V2=1 STRATA_TSUM=1 STRATA_LFUSE=1 STRATA_GDN_SPLIT=1 STRATA_QFUSE=1 STRATA_PLE_BATCH=1 STRATA_SH_STREAM=1"
env_of() { local o="-e STRATA_DECODE_TIMING=1"; for kv in $*; do o="$o -e $kv"; done; echo "$o"; }
arm() {  # arm <tag> <config> <env K=V ...>
  local tag=$1 cfg=$2; shift 2
  SKIP32=1 EXTRA_DOCKER="$(env_of "$@")" $B/strata_dec_arm.sh $tag $cfg
  docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 5
}
# G0: the same engine, the old request form (PP=none: the server's model-card presence_penalty 1.5 -> serial decode) and then
# plain greedy (PP=0 -> the pipelined decode), so the two differ only in the request
SKIP32=1 EXTRA_DOCKER="-e STRATA_DECODE_TIMING=1" $B/strata_dec_arm.sh G0-base strata-iq3s-2gpu-final.json
(cd $B && PP=none COOL_C=50 ABORT_C=76 REPS=5 /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- python3 abbench.py http://127.0.0.1:8080 qwen3.8-flash-next-iq3s G0-base-pp15 decode 4096)
cp /root/strata-ab/logs/strata-engine.log /root/strata-ab/logs/strata-engine.log.G0-base
(cd $B && python3 summarize.py /root/strata-ab/results G0-base-pp15 | grep -E "==|decode")
docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 5
arm G1-mtpstage0 strata-iq3s-2gpu-final.json STRATA_MTP_STAGE0=1
arm G2-hcq8      strata-iq3s-2gpu-final.json STRATA_HC_Q8=1
arm G3-decset    strata-iq3s-2gpu-final.json $DEC
arm G4-spec3     strata-final-spec3.json
echo SCREEN_DONE
