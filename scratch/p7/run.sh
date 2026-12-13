#!/bin/bash
# Part 7 A/B: one fresh server, Part 5 step 3a agent-turn pattern at 120k, arm P (layer_split 25) or C (24).
# usage: run.sh P|c TAG
set -u
ARM=${1:?arm P or C}; TAG=${2:?tag}
cd /work || exit 97
OUT=/scratch/p7
mkdir -p "$OUT"
bash lab/strata/sysfs_sample.sh "$OUT/sysfs-$TAG.log" &
SMPID=$!
extra=()
[ "$ARM" = C ] && extra=(--set-config layer_split=24)
echo "== arm $ARM ($TAG) extra=${extra[*]:-none}"
python3 lab/strata/bench.py --build image --config /strata/lab-configs/flashnext-lab.json \
  --cases long --turns --long-tokens 120000 --max-tokens 1024 \
  --label "p7-$ARM-$TAG" --out "$OUT/bench" "${extra[@]}" 2>&1 | tee "$OUT/$TAG.out"
rc=${PIPESTATUS[0]}
kill $SMPID 2>/dev/null; wait $SMPID 2>/dev/null
echo "== arm $ARM tag $TAG rc=$rc"
exit $rc
