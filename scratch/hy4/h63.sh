#!/bin/bash
# H63: HY4_MOE_NO_WL one-launch-per-stage A/B (bit-exact gate), build ace46f4f3.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
B=ace46f4f3
P="TASKSET=14-27,42-55"
E="HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
K="--chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4 --spec-rv 1024"
$T h63 $B \
  "ref|$E $P|12288|$K" \
  "nowl|$E HY4_MOE_NO_WL=1 $P|12288|$K" \
  "ref2|$E $P|12288|$K" \
  2>&1 | tee /root/gfx-build/strata-scratch/hy4/h63-summary.txt
