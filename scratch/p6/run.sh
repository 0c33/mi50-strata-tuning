#!/bin/bash
# Part 6 steps 1+3: one 120k server, A (thinking off) / B (budget 512) / C (budget 900) / A again,
# 1 s sysfs sampler + per-second server/engine /proc CPU sampling inside step1.py.  No clocks touched.
cd /work || exit 97
set -u
OUT=/scratch/p6
mkdir -p "$OUT"
bash lab/strata/sysfs_sample.sh "$OUT/sysfs.log" &
SMPID=$!
python3 /scratch/p6/step1.py
rc=$?
kill $SMPID 2>/dev/null
wait $SMPID 2>/dev/null
echo "== step1 rc=$rc"
exit $rc
