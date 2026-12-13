#!/bin/bash
# H56: attention v3 validation across prompts (P2 from HANDOFF-HY4.md).
# Common env now includes h53 winners GEMV906B + ASYNC_HYB.
set -u
T=/root/gfx-build/strata-scratch/tools/hy4ab3.sh
B=548f8f5fa
P="TASKSET=14-27,42-55"
E="HY4_ROUTER906=1 HY4_MOE906=4"
for prompt in ids-8kb ids-8k ids-16k ids-lock; do
  K="--chunk 4096 --tokens /scratch/hy4/$prompt.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4"
  $T h56-$prompt $B "a1|$E HY4_ATTN906=1 $P|12288|$K" "a3|$E HY4_ATTN906=3 $P|12288|$K" 2>&1 | tail -3
done
