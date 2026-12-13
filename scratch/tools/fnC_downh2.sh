#!/bin/bash
set -uo pipefail
cd /work
for SPEC in base "STRATA_EXP_DOWN_H2=1"; do
  LBL=fnC-dh2-$(echo "$SPEC" | tr '=.' '--' | tr -d ' ')
  echo "=== $SPEC ==="
  if [ "$SPEC" = base ]; then
    python3 lab/strata/bench.py --build /scratch/build/fnB-582b548ee --config /strata/lab-configs/flashnext-fn-bench.json --cases short --label "$LBL" > /tmp/$LBL.log 2>&1
  else
    python3 lab/strata/bench.py --build /scratch/build/fnB-582b548ee --config /strata/lab-configs/flashnext-fn-bench.json --cases short --env "$SPEC" --label "$LBL" > /tmp/$LBL.log 2>&1
  fi
done
