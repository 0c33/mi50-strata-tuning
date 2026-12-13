#!/bin/bash
# Window C: sweep STRATA_PIPELINE_THETA on one server via STRATA_PIPELINE_SWITCH.
set -uo pipefail
SW=/scratch/traceTheta/switch.txt
mkdir -p /scratch/traceTheta
cp /scratch/bench/fnC-classify-20261129-190046/config.json /scratch/traceTheta/config.json
python3 - <<'PY'
import json
p = '/scratch/traceTheta/config.json'
d = json.load(open(p))
d['port'] = 8080
d['env']['STRATA_PIPELINE_SWITCH'] = '/scratch/traceTheta/switch.txt'
d['env']['STRATA_DECODE_TIMING'] = '1'
json.dump(d, open(p, 'w'), indent=1)
PY
echo 'theta=0.20' > "$SW"
cd /strata
PYTHONPATH=/strata python3 -m serve.server --engine strata --config /scratch/traceTheta/config.json \
  --host 127.0.0.1 --port 8080 --no-api-key > /scratch/traceTheta/server.log 2>&1 &
SPID=$!
for i in $(seq 1 180); do
  kill -0 "$SPID" 2>/dev/null || { echo "server exited early"; tail -20 /scratch/traceTheta/server.log; exit 3; }
  if curl -fsS --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then echo "server ready after ${i}s"; break; fi
  sleep 1
done
cd /work
for TH in 0.10 0.15 0.20 0.30 0.40; do
  echo "theta=$TH pw=2" > "$SW"
  echo "=== theta $TH ==="
  python3 lab/strata/bench.py --base-url http://127.0.0.1:8080 \
    --build /scratch/build/fnB-582b548ee \
    --config /strata/lab-configs/flashnext-fn-bench.json \
    --cases short --label "fnC-th$TH" 2>&1 | grep -E '^\{"case"' | \
    python3 -c 'import sys,json; [print(f"{json.loads(l)[\"case\"]:7s} dec={json.loads(l)[\"decode_tok_s\"]:6.1f}") for l in sys.stdin]'
done
pkill -f 'serve.server --engine strata --config /scratch/traceTheta/config.json' 2>/dev/null || true
kill -INT "$SPID" 2>/dev/null || true
sleep 2
kill -KILL "$SPID" 2>/dev/null || true
