#!/bin/bash
# Gate harness for opt-in STRATA_GDN_FUSED_VERIFY=1.
# Usage: gpurun -p strata -g 0,1 -t 1200 -- bash /scratch/tools/gdn_fused_gate.sh
set -uo pipefail
cd /work
B=/scratch/build/582b548ee-dirty
CFG=/strata/lab-configs/flashnext-fn-bench.json
PPL=/strata/lab-configs/flashnext-lab.json
echo '=== PPL gate (7726 positions) ==='
for ARM in pplbase pplfused; do
  if [ "$ARM" = pplbase ]; then E=""; else E="--env STRATA_GDN_FUSED_VERIFY=1"; fi
  python3 lab/strata/ppl.py --build "$B" --config "$PPL" --label "gdn-$ARM" $E > /scratch/gdn-$ARM.log 2>&1 || echo "FAILED $ARM"
  grep -E '^\{"label"' /scratch/gdn-$ARM.log | head -1 | cut -c1-340
done
echo '=== bench short + 60k turns ==='
for ARM in base fused; do
  if [ "$ARM" = base ]; then E=""; else E="--env STRATA_GDN_FUSED_VERIFY=1"; fi
  python3 lab/strata/bench.py --build "$B" --config "$CFG" --turns \
    --env STRATA_VERIFY_PROFILE=1 $E --label "gdn-$ARM" > /scratch/gdn-$ARM.log 2>&1 || echo "FAILED $ARM"
  echo "$ARM: $(grep -c '^{"case"' /scratch/gdn-$ARM.log) cases"
done
