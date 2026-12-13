#!/bin/bash
# Window C: attach rocprofv3 to the engine only during 120k decode.
set -uo pipefail
mkdir -p /scratch/traceC2
cp /scratch/bench/fnC-classify-20261129-190046/config.json /scratch/traceC2/config.json
python3 - <<'PY'
import json
p = '/scratch/traceC2/config.json'
d = json.load(open(p))
d['port'] = 8080
for k in ('STRATA_PIPELINE_DEBUG', 'STRATA_PIPELINE_LOG'):
    d['env'].pop(k, None)
json.dump(d, open(p, 'w'), indent=1)
PY
cd /strata
python3 -m serve.server --engine strata --config /scratch/traceC2/config.json \
  --host 127.0.0.1 --port 8080 --no-api-key > /scratch/traceC2/server.log 2>&1 &
SPID=$!
ready=0
for i in $(seq 1 180); do
  kill -0 "$SPID" 2>/dev/null || { echo "server exited early"; break; }
  if curl -fsS --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "server ready after ${i}s"; ready=1; break
  fi
  sleep 1
done
[ "$ready" -eq 1 ] || { tail -20 /scratch/traceC2/server.log; exit 3; }
cd /work
python3 lab/strata/bench.py --base-url http://127.0.0.1:8080 \
  --build /scratch/build/fnB-582b548ee \
  --config /strata/lab-configs/flashnext-fn-bench.json \
  --cases long --long-tokens 120000 --label fnC-attach-120k > /scratch/traceC2/bench.log 2>&1 &
BPID=$!
# Wait until the 120k prompt has been read, then attach for the decode only.
for i in $(seq 1 400); do
  if grep -q '120,145 of 120,150 tokens' /scratch/traceC2/server.log 2>/dev/null; then
    echo "prompt read complete after ${i}s"; break
  fi
  kill -0 "$BPID" 2>/dev/null || { echo "bench ended before prompt read"; break; }
  sleep 1
done
sleep 3
EPID=$(pgrep -f '/scratch/build/fnB-582b548ee/strata' | head -1)
echo "engine pid: $EPID"
if [ -n "$EPID" ]; then
  cd /scratch/traceC2
  rocprofv3 --kernel-trace --output-format csv --attach "$EPID" \
    --attach-duration-msec 6000 --attach-sync-output > /scratch/traceC2/rocprof.log 2>&1
  echo "rocprof rc=$?"; tail -10 /scratch/traceC2/rocprof.log
  ls -lh /scratch/traceC2 | tail -12
fi
cd /work
wait "$BPID" 2>/dev/null || true
tail -3 /scratch/traceC2/bench.log
pkill -f 'serve.server --engine strata --config /scratch/traceC2/config.json' 2>/dev/null || true
kill -INT "$SPID" 2>/dev/null || true
sleep 2
kill -KILL "$SPID" 2>/dev/null || true
