#!/bin/bash
set -uo pipefail
cd /work
run() {
  local label=$1; shift
  python3 lab/strata/bench.py --build /scratch/build/582b548ee-dirty \
    --config /strata/lab-configs/flashnext-fn-bench.json --cases short --parity \
    "$@" --label "$label" > /tmp/$label.log 2>&1 || echo "FAILED $label"
  echo "$label: $(grep -c '^{"case"' /tmp/$label.log) cases"
}
run rows-ref
run rows-split --env STRATA_GR_SPLIT=1
run rows-on --env STRATA_GR_SPLIT=1 --env STRATA_GR_DOWN_ROWS=1
run rows-r8 --env STRATA_GR_SPLIT=1 --env STRATA_GR_DOWN_ROWS=1 --env STRATA_GR_DOWN_R=8
