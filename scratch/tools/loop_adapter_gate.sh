#!/bin/bash
# Gate harness for the opt-in trained loop adapter. Run through the GPU broker, one job at a time:
#   gpurun -p strata -g 0,1 -t 1200 -- bash /scratch/tools/loop_adapter_gate.sh /scratch/build/<id>
#
# Gates (NOT deployed automatically):
#   T=1  adapter loaded but loop lanes off must be byte-identical in PPL (and bad=0, target_match=1.0).
#   T=2  adapter loaded with 2 loop lanes: record PPL delta, tokens/completion and wall-clock per turn.
#        This is a quality/efficiency experiment, not a lossless speed claim; the published method changes
#        token counts deliberately. Nothing here deploys a binary or edits a service config.
set -uo pipefail
cd /work
B=${1:-/scratch/build/582b548ee-dirty}
MODE=${2:-all}   # all | ppl | bench (split to fit the 1200 s strata profile)
PPL=/strata/lab-configs/flashnext-lab.json
CFG=/strata/lab-configs/flashnext-fn-bench.json
ADAPTER=/scratch/models/looped-flashnext
OUT=/scratch/loop-adapter-gate
mkdir -p "$OUT"

echo "=== build: $B ==="
[ -x "$B/strata" ] || { echo "no executable $B/strata"; exit 2; }

if [ "$MODE" = all ] || [ "$MODE" = ppl ]; then
echo "=== [1/3] PPL: base / T=1 identity / T=2 ==="
for ARM in base t1 t2; do
  case "$ARM" in
    base) E=() ;;
    t1)   E=(--env STRATA_FN_LOOP_ADAPTER="$ADAPTER" --env STRATA_FN_LOOP_LANES=0) ;;
    t2)   E=(--env STRATA_FN_LOOP_ADAPTER="$ADAPTER" --env STRATA_FN_LOOP_LANES=2) ;;
  esac
  python3 lab/strata/ppl.py --build "$B" --config "$PPL" --label "la-$ARM" "${E[@]}" \
      > "$OUT/ppl-$ARM.log" 2>&1 || echo "FAILED ppl $ARM"
  grep -E '^\{"label"' "$OUT/ppl-$ARM.log" | head -1 | cut -c1-360
done

echo "=== [2/3] T=1 byte-identity gate ==="
python3 - "$OUT" <<'PY'
import json,sys,glob,os
out=sys.argv[1]
def row(arm):
    for line in open(os.path.join(out,'ppl-%s.log'%arm)):
        if line.startswith('{"label"'):
            return json.loads(line)
    return {}
b,t=row('base'),row('t1')
if not b or not t:
    print('IDENTITY: FAIL (missing PPL result)'); raise SystemExit(1)
dp=abs(t.get('ppl',0)-b.get('ppl',0))
ok=(dp<=1e-6 and t.get('bad',1)==0 and t.get('target_match',0)==1.0
    and t.get('positions')==b.get('positions'))
print('IDENTITY: %s  base=%.6f t1=%.6f |dPPL|=%.9f bad=%s target_match=%s positions=%s/%s'
      %('PASS' if ok else 'FAIL',b.get('ppl',0),t.get('ppl',0),dp,
        t.get('bad'),t.get('target_match'),t.get('positions'),b.get('positions')))
if not ok: raise SystemExit(1)
PY

fi
if [ "$MODE" = all ] || [ "$MODE" = bench ]; then
echo "=== [3/3] bench turns: base / T=1 / T=2 (tokens per completion + wall) ==="
for ARM in base t1 t2; do
  case "$ARM" in
    base) E=() ;;
    t1)   E=(--env STRATA_FN_LOOP_ADAPTER="$ADAPTER" --env STRATA_FN_LOOP_LANES=0) ;;
    t2)   E=(--env STRATA_FN_LOOP_ADAPTER="$ADAPTER" --env STRATA_FN_LOOP_LANES=2) ;;
  esac
  python3 lab/strata/bench.py --build "$B" --config "$CFG" --turns \
      --env STRATA_VERIFY_PROFILE=1 "${E[@]}" --label "la-$ARM" \
      > "$OUT/bench-$ARM.log" 2>&1 || echo "FAILED bench $ARM"
  python3 - "$OUT/bench-$ARM.log" "$ARM" <<'PY'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"case"')]
for r in rows:
    e=r.get('engine',{})
    print('%-4s %-8s decode=%6.2f tok/s  completion_tok=%4d  wall=%6.2fs  accepted=%s/%s'
          %(sys.argv[2],r.get('case'),r.get('decode_tok_s',0),r.get('completion_tokens',0),
            r.get('wall_s',0),e.get('draft_n_accepted'),e.get('draft_n')))
PY
done
fi
echo "=== done (no deploy performed) ==="
