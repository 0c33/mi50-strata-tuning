#!/bin/bash
# Build A: grouped-MoE gfx906 kernels, EP2 split 0.5 on both cards.
set -u
B=/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling
M=/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf
T=/scratch/inkling-tok/ba; mkdir -p $T
export HSA_XNACK=0
common="--native $M --gpus 2 --devices 0,1 --ep-split 0.5 --kv fp16"
case $1 in
check) STRATA_INK906_CHECK=1 timeout 600 $B --bench $common --parallel 1 --prompt-len 512 --gen 8 >$T/check.out 2>$T/check.err
  grep -h "ink906" $T/check.out $T/check.err; grep -h "\[bench\]" $T/check.out;;
bench) for v in 0 1; do for p in 512 2048; do echo "--- INK906=$v len=$p"
  STRATA_INK906=$v timeout 600 $B --bench $common --parallel 1 --prompt-len $p --gen 32 >$T/b$v-$p.out 2>$T/b$v-$p.err
  grep -h "\[bench\]" $T/b$v-$p.out || tail -2 $T/b$v-$p.err; done; done;;
ppl) for v in 0 1; do echo "--- INK906=$v"
  STRATA_INK906=$v timeout 900 $B --kld-eval /scratch/inkling-tok/ref2048f16.bin $common --max-context 4096 >$T/p$v.out 2>$T/p$v.err
  grep -h "kld-eval" $T/p$v.out || tail -2 $T/p$v.err; done;;
esac
