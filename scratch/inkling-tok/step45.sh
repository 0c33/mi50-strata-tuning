#!/bin/bash
# Steps 4+5: smoke (thinking on/off), PPL with fp16 KV, and prefill/decode at several context lengths.
set -u
B=/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling
M=/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf
T=/scratch/inkling-tok
export HSA_XNACK=0
step() { echo "=== $* ==="; }

step "smoke thinking 0.9"
timeout 240 python3 $T/drive.py $T/p_think.ids 200 $T/out_think.ids || echo SMOKE_THINK_FAILED
step "smoke thinking none"
timeout 240 python3 $T/drive.py $T/p_nothink.ids 200 $T/out_nothink.ids || echo SMOKE_NOTHINK_FAILED

step "dump-ref n=2048 kv=fp16 ctx=4096"
$B --dump-ref $T/ref2048f16.bin --native $M --gpu 1 --kv fp16 --max-context 4096 --prompt-ids "$(cat $T/eval.ids)" || echo DUMP_F16_FAILED
step "kld-eval n=2048 kv=fp16"
$B --kld-eval $T/ref2048f16.bin --native $M --gpu 1 --kv fp16 --max-context 4096 --prompt-ids "$(cat $T/eval.ids)" || echo KLD_F16_FAILED

step "bench 16k"
timeout 300 $B --bench --native $M --gpu 1 --prompt-len 16384 --gen 64 --max-context 16640 || echo BENCH16K_FAILED
step "bench 61k"
timeout 420 $B --bench --native $M --gpu 1 --prompt-len 61000 --gen 32 --max-context 61440 || \
  timeout 420 $B --bench --native $M --gpu 1 --kv k8v4 --prompt-len 61000 --gen 32 --max-context 61440 || echo BENCH61K_FAILED
step "bench 2 parallel slots"
timeout 300 $B --bench --native $M --gpu 1 --parallel 2 --prompt-len 2048 --gen 64 --max-context 4096 || echo BENCH2_FAILED
step "bench 120k attempt"
timeout 300 $B --bench --native $M --gpu 1 --prompt-len 120000 --gen 16 --max-context 131072 || echo BENCH120K_FAILED
echo "step45 done"
