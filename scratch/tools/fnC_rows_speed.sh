#!/bin/bash
set -uo pipefail
cd /work
for ARM in ref split rows; do
  case $ARM in
    ref) EXTRA="";;
    split) EXTRA="--env STRATA_GR_SPLIT=1";;
    rows) EXTRA="--env STRATA_GR_SPLIT=1 --env STRATA_GR_DOWN_ROWS=1";;
  esac
  python3 lab/strata/bench.py --build /scratch/build/582b548ee-dirty \
    --config /strata/lab-configs/flashnext-fn-bench.json --cases short \
    --env STRATA_VERIFY_PROFILE=1 $EXTRA --label rows-speed-$ARM > /tmp/rows-speed-$ARM.log 2>&1 || echo FAILED-$ARM
done
