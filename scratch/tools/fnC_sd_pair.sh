#!/bin/bash
# Paired 60k turns: base vs SPEC_DEPTH=1. Usage: bash fnC_sd_pair.sh ORDER
# ORDER=base-first or sd-first
set -uo pipefail
cd /work
run() {
  local label=$1; shift
  python3 lab/strata/bench.py --build /scratch/build/fnB-582b548ee \
    --config /strata/lab-configs/flashnext-fn-bench.json --turns \
    --env STRATA_PIPELINE_DEBUG=1 --env STRATA_DECODE_TIMING=1 "$@" \
    --label "$label" > /tmp/$label.log 2>&1 || echo "FAILED $label"
  echo "=== $label ==="
  python3 - "$label" <<'PY'
import json, sys, glob
for p in glob.glob('/root/gfx-build/strata-scratch/bench/' + sys.argv[1] + '-*/results.jsonl'):
    for line in open(p):
        d = json.loads(line)
        if d.get('case','').startswith('turn'):
            b = (d.get('blocks') or [{}])[0]
            print('%s dec=%.1f ms/win=%.2f on=%d rback=%d late=%d' % (
                d['case'], d['decode_tok_s'], b.get('ms_per_window',0),
                b.get('on_path',0), b.get('rolled_back',0), b.get('chain_late',0)))
PY
}
if [ "${1:-}" = "sd-first" ]; then
  run fnC-sd-r2-SD --env STRATA_PIPELINE_SPEC_DEPTH=1
  run fnC-sd-r2-BASE
else
  run fnC-sd-r1-BASE
  run fnC-sd-r1-SD --env STRATA_PIPELINE_SPEC_DEPTH=1
fi
