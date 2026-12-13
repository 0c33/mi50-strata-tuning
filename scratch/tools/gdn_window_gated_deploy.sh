#!/bin/bash
# gdn_gated_deploy.sh - gate STRATA_GDN_WINDOW_STATE=1, then deploy only if every gate passes.
#
# This file is authored but intentionally NOT run when it is created. Run it from the host
# (it needs gpurun, systemctl and the production binary mount path):
#   bash /root/gfx-build/strata-scratch/tools/gdn_gated_deploy.sh
#
# Stages:
#   1. build /strata with lab/strata/build.sh (STRATA_SRC=/strata, STRATA_TARGETS=strata,
#      MAX_JOBS=4) in a `gpurun -p strata_build` job.
#   2. lab/strata/ppl.py on flashnext-lab.json, base vs STRATA_GDN_WINDOW_STATE=1 arm:
#      parse ppl / bad / target_match for both arms.
#   3. lab/strata/bench.py --turns on flashnext-fn-bench.json, base vs fused arm:
#      compare per-turn decode_tok_s; a regression beyond noise fails the gate.
#   4. ONLY if all gates pass: copy the new binary to /root/strata-ab/bin/strata-e8ac5a2dc470,
#      restart strata-flashnext, and verify /health (status=ok, loaded != false).
#
# Every gate prints an explicit PASS/FAIL line. Any failure exits non-zero and leaves the
# production binary untouched. Logs for each stage are kept under OUT (below).

set -uo pipefail

# ---------------------------------------------------------------- configuration
REPO=/root/gfx-build/portfolio/mi50-vllm-lab
GPURUN=/root/gfx-build/.klab-host/lab/gpurun
SCRATCH=/root/gfx-build/strata-scratch
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$SCRATCH/gdn-window-gated-deploy/$STAMP

B=/scratch/build/582b548ee-dirty
BHOST=/root/gfx-build/strata-scratch/build/582b548ee-dirty
PPL_CFG=/strata/lab-configs/flashnext-lab.json
BENCH_CFG=/strata/lab-configs/flashnext-fn-bench.json

DEST=/root/strata-ab/bin/strata-e8ac5a2dc470
SVC=strata-flashnext
HEALTH_URL=http://127.0.0.1:8000/health

# Gate limits (documented so they are easy to audit / change).
PPL_LIMIT_PCT=0.3          # |delta PPL| in percent, base vs fused
TARGET_MATCH_MIN=0.999999  # target_match=1.0 (ppl.py rounds to 6 decimals)
DECODE_TOL_PCT=5.0         # fused decode may not be more than 5% below base ...
DECODE_TOL_ABS=1.0         # ... nor more than 1.0 tok/s below that bound (noise slack)
HEALTH_TRIES=120           # 120 x 5 s = 10 min for the model to load
HEALTH_SLEEP=5

die()      { echo "DEPLOY FAIL: $*" >&2; exit 1; }
pass()     { echo "GATE $1: PASS $2"; }
fail_gate(){ echo "GATE $1: FAIL $2" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
mkdir -p "$OUT" || die "cannot create $OUT"
[ -x "$GPURUN" ] || GPURUN=$REPO/lab/gpurun
[ -x "$GPURUN" ] || die "gpurun not found (looked in .klab-host/lab and $REPO/lab)"
[ -f "$REPO/lab/strata/build.sh" ] || die "missing $REPO/lab/strata/build.sh"
[ -f "$REPO/lab/strata/ppl.py" ] || die "missing $REPO/lab/strata/ppl.py"
[ -f "$REPO/lab/strata/bench.py" ] || die "missing $REPO/lab/strata/bench.py"
command -v python3 >/dev/null || die "python3 not on PATH"
command -v awk >/dev/null || die "awk not on PATH"
command -v curl >/dev/null || die "curl not on PATH"
command -v systemctl >/dev/null || die "systemctl not on PATH (this script must run on the host)"
cd "$REPO" || die "cannot cd $REPO"

echo "=== gdn gated deploy: $STAMP ==="
echo "repo=$REPO gpurun=$GPURUN out=$OUT"
echo "build=$B ppl_cfg=$PPL_CFG bench_cfg=$BENCH_CFG deploy=$DEST"
echo "limits: dPPL<=${PPL_LIMIT_PCT}% target_match>=${TARGET_MATCH_MIN} decode>=-${DECODE_TOL_PCT}%/-${DECODE_TOL_ABS}tok/s"

# ---------------------------------------------------------------- helpers
# ppl.py writes one JSON result line per repeat on stdout. gpurun relays the job's tail,
# so filter for a result object rather than for surrounding progress lines.
ppl_row() {
  python3 -I - "$1" <<'PY'
import json, sys
rows = []
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            r = json.loads(s)
        except ValueError:
            continue
        if {"label", "ppl", "bad", "target_match"} <= set(r):
            rows.append(r)
if not rows:
    raise SystemExit("no ppl result row")
r = rows[-1]
for k in ("ppl", "bad", "target_match", "positions"):
    v = r.get(k)
    sys.stdout.write(("%.6f" % v if isinstance(v, (int, float)) else "NA") + "\t")
sys.stdout.write(str(r.get("label", "")) + "\n")
PY
}

# bench.py --turns writes three rows: turn1 (fresh prompt), turn2 (append), turn3 (repeat).
bench_rows() {
  python3 -I - "$1" <<'PY'
import json, sys
d = {}
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.strip()
        if not s.startswith('{"case"'):
            continue
        try:
            r = json.loads(s)
        except ValueError:
            continue
        c, v = r.get("case"), r.get("decode_tok_s")
        if c in ("turn1", "turn2", "turn3") and "summary" not in r and isinstance(v, (int, float)):
            d[c] = float(v)
for c in ("turn1", "turn2", "turn3"):
    print("%s\t%s" % (c, ("%.1f" % d[c]) if c in d else "NA"))
PY
}

health_ok() {
  python3 -I -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
except Exception:
    d = {}
print(1 if d.get("status") == "ok" and d.get("loaded") is not False else 0)
' <<<"$1" 2>/dev/null || echo 0
}

# ---------------------------------------------------------------- [1/4] build
echo
echo "=== [1/4] build /strata via gpurun -p strata_build ==="
if ! "$GPURUN" -p strata_build -t 1800 -- \
      env STRATA_SRC=/strata STRATA_TARGETS=strata MAX_JOBS=4 \
      bash lab/strata/build.sh 2>&1 | tee "$OUT/build.log"; then
  fail_gate build "gpurun failed (see $OUT/build.log)"
fi
SUMMARY=$(grep -m1 '^strata-build: status=' "$OUT/build.log" || true)
case "$SUMMARY" in
  *status=OK*) ;;
  *) fail_gate build "no status=OK summary: ${SUMMARY:-none} (see $OUT/build.log)" ;;
esac
ACTUAL=$(sed -n 's/.* build=\([^[:space:]]*\).*/\1/p' <<<"$SUMMARY")
[ "$ACTUAL" = "$B" ] || fail_gate build "built $ACTUAL, expected $B"
[ -x "$BHOST/strata" ] || fail_gate build "no executable $B/strata"
pass build "$SUMMARY"

# ---------------------------------------------------------------- [2/4] PPL A/B
echo
echo "=== [2/4] PPL gate: base vs STRATA_GDN_WINDOW_STATE=1 ==="
run_ppl() {
  local arm=$1 label=$2 extra=()
  [ "$arm" = fused ] && extra=(--env STRATA_GDN_WINDOW_STATE=1 --env STRATA_GDN_FUSED_MAX_LAYER=24)
  echo "--- ppl arm=$arm label=$label env=${extra[*]:-base} ---"
  "$GPURUN" -p strata -g 0,1 -t 1200 -- \
    python3 lab/strata/ppl.py --build "$B" --config "$PPL_CFG" --label "$label" \
    "${extra[@]+"${extra[@]}"}" 2>&1 | tee "$OUT/ppl-$arm.log"
}

for arm in base fused; do
  if ! run_ppl "$arm" "gdn-ppl-$arm"; then
    fail_gate "ppl-$arm" "gpurun failed (see $OUT/ppl-$arm.log)"
  fi
  row=$(ppl_row "$OUT/ppl-$arm.log") || fail_gate "ppl-$arm" "no result row (see $OUT/ppl-$arm.log)"
  IFS=$'\t' read -r ppl bad tm pos lbl <<< "$row"
  [[ "$ppl" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail_gate "ppl-$arm" "unparsable ppl=$ppl"
  [[ "$bad" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail_gate "ppl-$arm" "unparsable bad=$bad"
  [[ "$tm" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail_gate "ppl-$arm" "unparsable target_match=$tm"
  [[ "$pos" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail_gate "ppl-$arm" "unparsable positions=$pos"
  awk -v v="$bad" 'BEGIN{exit !(v==0)}' || fail_gate "ppl-$arm" "bad=$bad (must be 0)"
  awk -v v="$pos" 'BEGIN{exit !(v>0)}' || fail_gate "ppl-$arm" "positions=$pos (must be > 0)"
  awk -v v="$tm" -v lim="$TARGET_MATCH_MIN" 'BEGIN{exit !(v>=lim)}' \
    || fail_gate "ppl-$arm" "target_match=$tm (must be 1.0)"
  case "$arm" in
    base)  base_ppl=$ppl ;;
    fused) fused_ppl=$ppl ;;
  esac
  pass "ppl-$arm" "ppl=$ppl bad=$bad target_match=$tm positions=$pos label=$lbl"
done

awk -v a="$base_ppl" 'BEGIN{exit !(a>0)}' || fail_gate ppl-delta "base ppl=$base_ppl is not positive"
DP=$(awk -v a="$base_ppl" -v b="$fused_ppl" 'BEGIN{d=(b-a)/a*100; printf "%.4f", d}')
ABS=$(awk -v d="$DP" 'BEGIN{printf "%.4f", (d<0 ? -d : d)}')
if awk -v x="$ABS" -v lim="$PPL_LIMIT_PCT" 'BEGIN{exit !(x<=lim)}'; then
  pass ppl-delta "|ΔPPL|=${ABS}% (limit ${PPL_LIMIT_PCT}%) base=$base_ppl fused=$fused_ppl"
else
  fail_gate ppl-delta "|ΔPPL|=${ABS}% > ${PPL_LIMIT_PCT}% (base=$base_ppl fused=$fused_ppl)"
fi

# ---------------------------------------------------------------- [3/4] bench --turns A/B
echo
echo "=== [3/4] decode gate: bench.py --turns, base vs fused ==="
run_bench() {
  local arm=$1 label=$2 extra=()
  [ "$arm" = fused ] && extra=(--env STRATA_GDN_WINDOW_STATE=1 --env STRATA_GDN_FUSED_MAX_LAYER=24)
  echo "--- bench arm=$arm label=$label env=${extra[*]:-base} ---"
  "$GPURUN" -p strata -g 0,1 -t 1200 -- \
    python3 lab/strata/bench.py --build "$B" --config "$BENCH_CFG" --turns \
    --label "$label" "${extra[@]+"${extra[@]}"}" 2>&1 | tee "$OUT/bench-$arm.log"
}

declare -A DEC
for arm in base fused; do
  if ! run_bench "$arm" "gdn-bench-$arm"; then
    fail_gate "bench-$arm" "gpurun failed (see $OUT/bench-$arm.log)"
  fi
  mapfile -t brows < <(bench_rows "$OUT/bench-$arm.log")
  [ "${#brows[@]}" -eq 3 ] || fail_gate "bench-$arm" "expected 3 turn rows, got ${#brows[@]} (see $OUT/bench-$arm.log)"
  for row in "${brows[@]}"; do
    IFS=$'\t' read -r c v <<< "$row"
    [[ "$v" =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail_gate "bench-$arm" "turn $c has no numeric decode_tok_s ($v)"
    DEC["$arm,$c"]=$v
  done
  pass "bench-$arm" "decode tok/s turn1=${DEC[$arm,turn1]} turn2=${DEC[$arm,turn2]} turn3=${DEC[$arm,turn3]}"
done

for c in turn1 turn2 turn3; do
  bv=${DEC[base,$c]}
  fv=${DEC[fused,$c]}
  D=$(awk -v b="$bv" -v f="$fv" 'BEGIN{printf "%.2f", (f-b)/b*100}')
  if awk -v f="$fv" -v b="$bv" -v p="$DECODE_TOL_PCT" -v a="$DECODE_TOL_ABS" \
       'BEGIN{exit !(f >= b*(1-p/100) - a)}'; then
    pass "decode-$c" "base=${bv} fused=${fv} tok/s (Δ=${D}%; limit >= -${DECODE_TOL_PCT}% / -${DECODE_TOL_ABS} tok/s)"
  else
    fail_gate "decode-$c" "base=${bv} fused=${fv} tok/s (Δ=${D}%) exceeds the noise limit"
  fi
done

# ---------------------------------------------------------------- [4/4] deploy
echo
echo "=== [4/4] all gates PASS -> deploy $DEST and restart $SVC ==="
[ -x "$BHOST/strata" ] || fail_gate deploy "$B/strata is not executable"
[ -d "$(dirname "$DEST")" ] || fail_gate deploy "missing $(dirname "$DEST")"

BACKUP=$OUT/strata-previous
if [ -f "$DEST" ]; then
  cp -p "$DEST" "$BACKUP" || fail_gate deploy "cannot back up $DEST to $BACKUP"
  echo "deploy: previous binary backed up to $BACKUP"
else
  echo "deploy: no existing $DEST to back up"
fi

NEW_SHA=$(sha256sum "$BHOST/strata" | awk '{print $1}')
echo "deploy: new binary sha256=$NEW_SHA"

# Replace by rename, not by writing over a running executable (ETXTBSY on the bind mount).
TMPDEST=$DEST.new.$$
cp -f "$BHOST/strata" "$TMPDEST" || fail_gate deploy "cannot stage new binary at $TMPDEST"
chmod 0755 "$TMPDEST" || fail_gate deploy "cannot chmod $TMPDEST"
mv -f "$TMPDEST" "$DEST" || fail_gate deploy "cannot move $TMPDEST -> $DEST"
pass deploy "copied $BHOST/strata -> $DEST"

systemctl restart "$SVC" || fail_gate deploy "systemctl restart $SVC failed"
echo "deploy: $SVC restarted; waiting up to $((HEALTH_TRIES*HEALTH_SLEEP)) s for $HEALTH_URL"

HEALTH_BODY=""
HEALTH_OK=0
for i in $(seq 1 "$HEALTH_TRIES"); do
  body=$(curl -fsS --max-time 5 "$HEALTH_URL" 2>/dev/null || true)
  if [ -n "$body" ] && [ "$(health_ok "$body")" = 1 ]; then
    HEALTH_BODY=$body
    HEALTH_OK=1
    break
  fi
  [ "$i" -eq 1 ] || [ $((i % 12)) -eq 0 ] && echo "deploy: still waiting for /health ($i/$HEALTH_TRIES)"
  sleep "$HEALTH_SLEEP"
done

if [ "$HEALTH_OK" -ne 1 ]; then
  echo "GATE health: FAIL no status=ok/loaded from $HEALTH_URL after $((HEALTH_TRIES*HEALTH_SLEEP)) s" >&2
  if [ -f "$BACKUP" ]; then
    echo "rollback: restoring $BACKUP and restarting $SVC" >&2
    cp -p "$BACKUP" "$TMPDEST" 2>/dev/null && mv -f "$TMPDEST" "$DEST" || true
    systemctl restart "$SVC" || true
  fi
  exit 1
fi
pass health "$HEALTH_BODY"

echo
echo "=== GATE SUMMARY: ALL PASS ==="
echo "  build:      OK $B (sha from build summary above)"
echo "  ppl base:   ppl=$base_ppl bad=0 target_match=1.0"
echo "  ppl fused:  ppl=$fused_ppl |ΔPPL|=${ABS}% <= ${PPL_LIMIT_PCT}%"
echo "  decode:     turn1/turn2/turn3 all within -${DECODE_TOL_PCT}% / -${DECODE_TOL_ABS} tok/s"
echo "  deployed:   $DEST sha256=$NEW_SHA"
echo "  service:    $(systemctl is-active "$SVC" 2>/dev/null || echo unknown)"
echo "  health:     $HEALTH_BODY"
echo "  logs:       $OUT"
exit 0
