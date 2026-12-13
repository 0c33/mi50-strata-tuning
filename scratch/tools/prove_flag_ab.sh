#!/bin/bash
# prove_flag_ab.sh ENV_SPEC TAG — rigorous paired A/B for one opt-in flag.
# ENV_SPEC is the full env assignment string for the fused arm, e.g.
#   "STRATA_GDN_FUSED_VERIFY=1 STRATA_GDN_FUSED_MAX_LAYER=24"
# Runs A B B A A B B A A (5 paired rounds), waits for card0 <55 C each arm.
set -uo pipefail
SPEC="${1:?usage: prove_flag_ab.sh 'ENV=VAL ...' TAG}"
TAG="${2:?tag}"
cd /root/gfx-build/portfolio/mi50-vllm-lab || exit 1
G=/root/gfx-build/.klab-host/lab/gpurun
B=/scratch/build/582b548ee-dirty
CFG=/strata/lab-configs/flashnext-fn-bench.json
H=/root/gfx-build/strata-scratch
HW=$(ls -d /sys/class/drm/card0/device/hwmon/hwmon* 2>/dev/null | head -1)
wait_cool() {
  for _ in $(seq 1 60); do
    [ -n "$HW" ] && [ -r "$HW/temp2_input" ] || break
    t=$(( $(cat "$HW/temp2_input") / 1000 ))
    [ "$t" -lt 55 ] && break
    sleep 10
  done
}
run_arm() {
  local arm="$1"; local extra="$2"; local label="${TAG}-${arm}-r${ROUND}"
  wait_cool
  $G -p strata -g 0,1 -t 1200 -- env $extra python3 lab/strata/bench.py \
    --build "$B" --config "$CFG" --turns \
    --env STRATA_DECODE_TIMING=1 --env STRATA_VERIFY_PROFILE=1 \
    --label "$label" > "$H/proof-$label.log" 2>&1
  echo "$arm r$ROUND rc=$? $(grep -c '^{\"case\"' "$H/proof-$label.log") cases"
}
ROUND=0
for spec in "A:0" "B:0" "B:0" "A:0" "A:1" "B:1" "B:1" "A:1" "A:2" "B:2" "B:2" "A:2"; do
  arm="${spec%%:*}"; ROUND="${spec##*:}"
  if [ "$arm" = A ]; then run_arm A ""; else run_arm B "$SPEC"; fi
done
ROUND=3
python3 - "$TAG" "$H" <<'PY'
import json, glob, statistics, sys, math
tag,h = sys.argv[1], sys.argv[2]
def vals(arm,r):
    p=f'{h}/proof-{tag}-{arm}-r{r}.log'
    out={}
    for line in open(p, errors='ignore'):
        if line.startswith('{"case"'):
            d=json.loads(line)
            if d.get('case','').startswith('turn'):
                out[d['case']]=d['decode_tok_s']
    return out
rows=[]
for r in range(0,3):
    a,b=vals('A',r),vals('B',r)
    for c in ('turn1','turn2','turn3'):
        if c in a and c in b: rows.append((r,c,a[c],b[c],b[c]-a[c],(b[c]-a[c])/a[c]*100))
print(f'PROOF {tag}: {len(rows)} paired observations')
for r,c,a,b,d,p in rows: print(f'  r{r} {c}: base={a:.2f} fused={b:.2f} delta={d:+.2f} ({p:+.2f}%)')
for c in ('turn1','turn2','turn3'):
    ds=[x[4] for x in rows if x[1]==c]
    if not ds: continue
    m=statistics.mean(ds); sd=statistics.stdev(ds) if len(ds)>1 else 0
    ci=1.96*sd/math.sqrt(len(ds))
    print(f'  {c}: mean_delta={m:+.3f} tok/s ({m/abs([x[2] for x in rows if x[1]==c][0])*100:+.2f}%) 95%CI=[{m-ci:+.3f},{m+ci:+.3f}] lower>0={"YES" if m-ci>0 else "NO"}')
PY
