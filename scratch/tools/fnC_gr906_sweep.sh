#!/bin/bash
set -uo pipefail
cd /work
for ARM in base DV1 UV2 RPW4; do
  case $ARM in
    base) EXTRA="";;
    DV1) EXTRA="--env STRATA_GR906_DV=1";;
    UV2) EXTRA="--env STRATA_GR906_UV=2";;
    RPW4) EXTRA="--env STRATA_GR906_RPW=4";;
  esac
  python3 lab/strata/bench.py --build /scratch/build/582b548ee-dirty \
    --config /strata/lab-configs/flashnext-fn-bench.json --cases short \
    $EXTRA --label gr906-$ARM > /tmp/gr906-$ARM.log 2>&1 || echo FAILED-$ARM
done
