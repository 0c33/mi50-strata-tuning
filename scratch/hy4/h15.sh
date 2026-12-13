#!/bin/bash
# H15: spec-k sweep from Claude's verified h54 baseline (build 548f8f5fa, pinned).
# Service is down through 12-06, so no window management needed.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
TAG=h15
B=548f8f5fa
E="HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
K="--chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2"
$T $TAG $B \
  "ref|$E TASKSET=14-27,42-55|12288|$K --spec-fixed --spec-k 4" \
  "k1|$E TASKSET=14-27,42-55|12288|$K --spec-fixed --spec-k 1" \
  "k2|$E TASKSET=14-27,42-55|12288|$K --spec-fixed --spec-k 2" \
  "k3|$E TASKSET=14-27,42-55|12288|$K --spec-fixed --spec-k 3" \
  "k5|$E TASKSET=14-27,42-55|12288|$K --spec-fixed --spec-k 5" \
  "adapt|$E TASKSET=14-27,42-55|12288|$K" \
  2>&1 | tee /root/gfx-build/strata-scratch/hy4/h15-summary.txt
