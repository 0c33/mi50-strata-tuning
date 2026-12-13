#!/bin/bash
# H65: VALU rewrite (512-based expert dequant) bit-exact A/B.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
P="TASKSET=14-27,42-55"
E="HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
K="--chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4 --spec-rv 1024"
$T h65 548f8f5fa \
  "ref|$E $P|12288|$K|548f8f5fa" \
  "new|$E $P|12288|$K|8462c3e38" \
  "ref2|$E $P|12288|$K|548f8f5fa" \
  2>&1 | tee /root/gfx-build/strata-scratch/hy4/h65-summary.txt
