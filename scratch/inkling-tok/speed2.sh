#!/bin/bash
# Speed on both cards (EP-2GPU split 0.9): prefill/decode at short, 2k, 16k; then slot variants.
set -u
B=/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling
M=/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf
T=/scratch/inkling-tok/sp
mkdir -p $T
export HSA_XNACK=0
common="--native $M --gpus 2 --devices 0,1 --ep-split ${SPLIT:-0.9} --kv auto"
run() { # name, extra args
  local n=$1; shift
  echo "=== $n: $* ==="
  timeout 420 $B --bench $common "$@" 2> $T/$n.err | tee $T/$n.out
  grep -h "EP2 active\|Auto-selected\|Capped max_prefill" $T/$n.err | sed 's/^/  /'
}
case "${WHICH:-a}" in
a) run s128  --parallel 1 --prompt-len 128   --gen 32
   run s2k   --parallel 1 --prompt-len 2048  --gen 32
   run s16k  --parallel 1 --prompt-len 16384 --gen 32 ;;
b) run s128  --parallel 1 --prompt-len 128   --gen 32
   run p2    --parallel 2 --prompt-len 128   --gen 32
   run p3    --parallel 3 --prompt-len 128   --gen 32 ;;
esac
echo "speed2 done"
