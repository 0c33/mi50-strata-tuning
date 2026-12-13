#!/bin/bash
# 2026-12-01 telemetry: STRATA_VERIFY_PROFILE stage timers + rocm-smi sampling.
set -uo pipefail
cd /work
if command -v rocm-smi >/dev/null 2>&1; then
  ( for i in $(seq 1 90); do
      rocm-smi --showtemp --showclocks --showpower 2>/dev/null | grep -E 'Temperature|Clock|Power' | tr '\n' ' ' >> /scratch/fn12-rocm-smi.log
      echo >> /scratch/fn12-rocm-smi.log
      sleep 2
    done ) &
  SMI_PID=$!
else
  SMI_PID=0
fi
python3 lab/strata/bench.py --build /scratch/build/582b548ee \
  --config /strata/lab-configs/flashnext-fn-bench.json --cases short \
  --env STRATA_VERIFY_PROFILE=1 --env STRATA_DECODE_TIMING=1 \
  --label fn12-telemetry > /scratch/fn12-telemetry.log 2>&1
RC=$?
if [ "$SMI_PID" -ne 0 ]; then kill "$SMI_PID" 2>/dev/null; wait "$SMI_PID" 2>/dev/null; fi
echo "bench rc=$RC"
grep -E '^\{"case"' /scratch/fn12-telemetry.log | python3 -c 'import sys,json; [print(json.loads(l)["case"], json.loads(l)["decode_tok_s"]) for l in sys.stdin]' || true
exit "$RC"
