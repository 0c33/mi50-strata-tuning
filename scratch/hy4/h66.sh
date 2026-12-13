#!/bin/bash
# H66: opt-in peer prefill streaming A/B, build d1ff12c93.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
B=d1ff12c93
P="TASKSET=14-27,42-55"
E="HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
K="--chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4 --spec-rv 1024"
$T h66 $B \
  "ref|$E $P|12288|$K" \
  "peer|$E HY4_PF_PEER_SHARE=0.5 $P|12288|$K" \
  "ref2|$E $P|12288|$K" \
  2>&1 | tee /root/gfx-build/strata-scratch/hy4/h66-summary.txt
