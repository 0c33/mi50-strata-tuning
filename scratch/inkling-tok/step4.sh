#!/bin/bash
# Step 4: Inkling2 gfx906 smoke (thinking on/off) + teacher-forced PPL on the lab eval text.
set -u
B=/scratch/build/next-73d4f4196-dirty/src/inkling2/strata-inkling
M=/scratch/models/inkling-2-mini-uncensored/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf
T=/scratch/inkling-tok
export HSA_XNACK=0

echo "=== smoke: thinking effort 0.9 ==="
python3 $T/drive.py $T/p_think.ids 200 $T/out_think.txt
echo "=== smoke: thinking effort none ==="
python3 $T/drive.py $T/p_nothink.ids 200 $T/out_nothink.txt

echo "=== dump-ref n=2048 ==="
if $B --dump-ref $T/ref2048.bin --native $M --gpu 1 --prompt-ids "$(cat $T/eval.ids)"; then
  REF=$T/ref2048.bin; IDS=$T/eval.ids
else
  echo "dump-ref 2048 failed, falling back to 1024"
  $B --dump-ref $T/ref1024.bin --native $M --gpu 1 --prompt-ids "$(cat $T/eval1024.ids)" || exit 3
  REF=$T/ref1024.bin; IDS=$T/eval1024.ids
fi
echo "=== kld-eval (PPL) ==="
$B --kld-eval $REF --native $M --gpu 1 --prompt-ids "$(cat $IDS)" || exit 4
echo "step4 done"
