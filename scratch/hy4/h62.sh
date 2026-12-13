#!/bin/bash
# H62: peer expert share A/B (bit-identical placement change), build 39bee5687.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
B=39bee5687
P="TASKSET=14-27,42-55"
E="HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
K="--chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4 --spec-rv 1024"
$T h62 $B \
  "ref|$E $P|12288|$K" \
  "s15|$E HY4_PEER_EXPERT_SHARE=1.5 $P|12288|$K" \
  "s20|$E HY4_PEER_EXPERT_SHARE=2.0 $P|12288|$K" \
  "s30|$E HY4_PEER_EXPERT_SHARE=3.0 $P|12288|$K" \
  "ref2|$E $P|12288|$K" \
  2>&1 | tee /root/gfx-build/strata-scratch/hy4/h62-summary.txt
