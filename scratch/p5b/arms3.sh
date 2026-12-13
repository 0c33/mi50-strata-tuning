#!/bin/bash
# 5b.2 / Part 5 step 5, take 2: FUSE_WAIT without STRATA_VERIFY_PROFILE.
# Reason: verify.cpp:2394/2428 gate the fused wait on !prof_on_ and prof_on_ = getenv("STRATA_VERIFY_PROFILE")
# (verify.cpp:1142), so the first 4-arm job measured FUSE_WAIT=1/2 as no-ops.  Baseline first (same order as job 1),
# then FUSE_WAIT=1; PPL gate only if the arm wins by >= 2 % (ppl.py, ~340 s, still inside the 1200 s cap).
cd /work || exit 97
OUT=/scratch/p5b
CFG=/strata/lab-configs/flashnext-lab.json
bash lab/strata/sysfs_sample.sh "$OUT/sysfs-arms3.log" &
SMPID=$!
arm() {  # name, then extra bench args
  name=$1; shift
  echo "== arm $name extra: $*"
  python3 lab/strata/bench.py --build image --config "$CFG" --cases long --long-tokens 61000 \
      --max-tokens 1024 --repeat-long 4 "$@" --label "p5b-$name"
  echo "== arm $name rc=$?"
}
arm base2
B=$(ls -td /scratch/bench/p5b-base2-* | head -1)
arm fw1b --env STRATA_FUSE_WAIT=1
F=$(ls -td /scratch/bench/p5b-fw1b-* | head -1)
echo "base2=$B fw1b=$F"
if python3 /scratch/p5b/win.py "$B" "$F"; then
  echo "== fw1b wins >=2 %: PPL gate with STRATA_FUSE_WAIT=1"
  python3 lab/strata/ppl.py --build image --config "$CFG" --label p5b-fw1b-ppl --env STRATA_FUSE_WAIT=1
  echo "== ppl rc=$?"
else
  echo "== fw1b does not win: no PPL gate"
fi
kill $SMPID 2>/dev/null
wait $SMPID 2>/dev/null
echo "arms3 done"
