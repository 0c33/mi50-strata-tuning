#!/bin/bash
# Quality + speed gate for the experimental STRATA_FN_LOOP_PASSES retrofit.
# Uses the serial (--no-capture) path because that is where the patch is wired.
set -uo pipefail
cd /work
B=/scratch/build/582b548ee-dirty
CFG=/scratch/fn-loop-nocap.json
PPLCFG=/scratch/fn-loop-ppl-nocap.json
echo '=== greedy parity / speed (short cases) ==='
for ARM in base loop2; do
  if [ "$ARM" = base ]; then E=""; else E="--env STRATA_FN_LOOP_PASSES=2 --env STRATA_FN_LOOP_ALPHA=0.5"; fi
  python3 lab/strata/bench.py --build "$B" --config "$CFG" --cases short --parity \
    --label "fnloop-$ARM" $E > /scratch/fnloop-$ARM.log 2>&1 || echo "FAILED $ARM"
  echo "$ARM: $(grep -c '^{\"case\"' /scratch/fnloop-$ARM.log) cases"
done
echo '=== PPL quality gate ==='
for ARM in pplbase pplloop; do
  if [ "$ARM" = pplbase ]; then E=""; else E="--env STRATA_FN_LOOP_PASSES=2 --env STRATA_FN_LOOP_ALPHA=0.5"; fi
  python3 lab/strata/ppl.py --build "$B" --config "$PPLCFG" --label "fnloop-$ARM" $E > /scratch/fnloop-$ARM.log 2>&1 || echo "FAILED $ARM"
  grep -E '^\{"label"' /scratch/fnloop-$ARM.log | head -1 | cut -c1-320
done
