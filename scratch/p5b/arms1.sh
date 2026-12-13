#!/bin/bash
# 5b.2 / Part 5 step 5: arms 1-2 (baseline, STRATA_VERIFY_DEVICE_PLAN=1)
cd /work || exit 97
OUT=/scratch/p5b
. /scratch/p5b/arms_common.sh
bash lab/strata/sysfs_sample.sh "$OUT/sysfs-arms1.log" &
SMPID=$!
arm baseline
arm dplan --env STRATA_VERIFY_DEVICE_PLAN=1
kill $SMPID 2>/dev/null
wait $SMPID 2>/dev/null
echo "arms1 done"
