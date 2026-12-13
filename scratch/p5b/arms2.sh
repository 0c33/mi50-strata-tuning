#!/bin/bash
# 5b.2 / Part 5 step 5: arms 3-4 (STRATA_FUSE_WAIT=1, =2)
cd /work || exit 97
OUT=/scratch/p5b
. /scratch/p5b/arms_common.sh
bash lab/strata/sysfs_sample.sh "$OUT/sysfs-arms2.log" &
SMPID=$!
arm fw1 --env STRATA_FUSE_WAIT=1
arm fw2 --env STRATA_FUSE_WAIT=2
kill $SMPID 2>/dev/null
wait $SMPID 2>/dev/null
echo "arms2 done"
