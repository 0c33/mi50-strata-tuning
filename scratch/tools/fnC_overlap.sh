#!/bin/bash
set -uo pipefail
cd /work
BASE="python3 lab/strata/bench.py --build /scratch/build/fnB-582b548ee --config /strata/lab-configs/flashnext-fn-bench.json --cases short --env STRATA_PIPELINE_DEBUG=1 --env STRATA_DECODE_TIMING=1"
for SPEC in base "STRATA_PIPELINE_AGREE=0" "STRATA_PIPELINE_SPEC_DEPTH=1" "STRATA_PIPELINE_LOOKUP_PON=1.0" "STRATA_PIPELINE_SNAP_OVERLAP=0"; do
  LBL=fnC-ov-$(echo "$SPEC" | tr '=.' '--' | tr -d ' ')
  echo "=== $SPEC -> $LBL ==="
  if [ "$SPEC" = base ]; then
    $BASE --label "$LBL" > /tmp/$LBL.log 2>&1
  else
    $BASE --env "$SPEC" --label "$LBL" > /tmp/$LBL.log 2>&1
  fi
  grep -E '^\{"case"' /tmp/$LBL.log | python3 -c 'import sys,json; print(" ".join(f"{json.loads(l)[\"decode_tok_s\"]:.1f}" for l in sys.stdin))' || true
done
