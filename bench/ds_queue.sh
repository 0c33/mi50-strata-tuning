#!/bin/bash
# DeepSeek-V4.1-Flash-1017 (gfx906 port) arms after the fused-op rebuild (-DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON):
# D2 = the D1 config (arena 40 GiB), D3 = arena 48 GiB with the conversation cache cut to 2 GiB.  STRATA_DEC_PROF=1: the
# engine's per-stage decode split.
set -u
B=/root/strata-ab/bench
EXTRA_DOCKER="-e STRATA_DEC_PROF=1" $B/ds_dec_arm.sh D2-fused-a40 ds41-1017-gfx906.json
grep -E "decode step ms/token|pass split|DSpark [0-9]+ passes" /root/strata-ab/logs/ds41-engine.log | tail -4 | cut -c1-220
docker stop -t 60 ds41 >/dev/null 2>&1; tmux kill-session -t ds41 2>/dev/null; sleep 10
EXTRA_DOCKER="-e STRATA_DEC_PROF=1" $B/ds_dec_arm.sh D3-fused-a48c2 ds41-1017-gfx906-arena48c2.json
grep -E "decode step ms/token|pass split|DSpark [0-9]+ passes" /root/strata-ab/logs/ds41-engine.log | tail -4 | cut -c1-220
docker stop -t 60 ds41 >/dev/null 2>&1; tmux kill-session -t ds41 2>/dev/null
echo DS_QUEUE_DONE
