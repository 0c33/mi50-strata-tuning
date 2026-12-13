#!/bin/bash
# Window C: rocprofv3 --kernel-trace of one 120k decode request.
set -euo pipefail
mkdir -p /scratch/traceC
cp /scratch/bench/fnC-classify-20261129-190046/config.json /scratch/traceC/config.json
python3 - <<'PY'
import json
p = '/scratch/traceC/config.json'
d = json.load(open(p))
d['port'] = 8080
for k in ('STRATA_PIPELINE_DEBUG', 'STRATA_PIPELINE_LOG'):
    d['env'].pop(k, None)
json.dump(d, open(p, 'w'), indent=1)
PY
cd /scratch/traceC
export PYTHONPATH=/strata
rocprofv3 --kernel-trace --output-format csv -- \
  python3 -m serve.server --engine strata --config /scratch/traceC/config.json \
  --host 127.0.0.1 --port 8080 --no-api-key > /scratch/traceC/server.log 2>&1 &
PID=$!
ready=0
for i in $(seq 1 180); do
  kill -0 "$PID" 2>/dev/null || { echo "trace: server exited early"; break; }
  if curl -fsS --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "trace: server ready after ${i}s"; ready=1; break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then echo "trace: server did not become ready"; tail -20 /scratch/traceC/server.log; kill -KILL $PID 2>/dev/null || true; exit 3; fi
cd /work
python3 lab/strata/bench.py --base-url http://127.0.0.1:8080 \
  --build /scratch/build/fnB-582b548ee \
  --config /strata/lab-configs/flashnext-fn-bench.json \
  --cases long --long-tokens 120000 --label fnC-trace-120k
pkill -f 'serve.server --engine strata --config /scratch/traceC/config.json' 2>/dev/null || true
kill -INT $PID 2>/dev/null || true
sleep 3
kill -KILL $PID 2>/dev/null || true
wait $PID 2>/dev/null || true
echo 'trace: output files'
ls -lh /scratch/traceC | tail -12
