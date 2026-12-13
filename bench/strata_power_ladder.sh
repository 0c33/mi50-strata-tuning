#!/bin/bash
# Power ladder (needs the host mi50-guard running with CARDS=auto, TARGET_C 76, HARD_C 78): the container asks the guard for
# a ceiling (and optionally a top clock level) through /root/gfx-build/gpu-tune/max_w; the guard still steers the real cap
# by temperature.  One warm engine, code + 4k prose decode per rung, sensors (sclk, power, temps) in each tag's .sensors.csv.
#   strata_power_ladder.sh <config> <model> "<rung> <rung> ..."   rung = watts or watts:level (e.g. "75 100 125 150:5")
set -u
CFG=$1 MODEL=$2 RUNGS=$3
B=/root/strata-ab/bench; L=/root/strata-ab/logs; SR=/root/gfx-build/gpu-tune/safe-run.sh; REQ=/root/gfx-build/gpu-tune/max_w
cap() { echo $(( $(cat /sys/class/drm/card0/device/hwmon/hwmon*/power1_cap) / 1000000 ))/$(( $(cat /sys/class/drm/card1/device/hwmon/hwmon*/power1_cap) / 1000000 )); }
docker stop strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3
echo 75 > $REQ; sleep 12
tmux new-session -d -s strata "CFG=$CFG EXTRA_DOCKER='-e STRATA_DECODE_TIMING=1' $SR -l 80 -- /root/strata-ab/serve-strata.sh 2>&1 | tee $L/strata-serve-ladder.log"
t0=$(date +%s)
until grep -qE '^ready:' $L/strata-serve-ladder.log 2>/dev/null; do
  grep -qE 'END rc=|Traceback' $L/strata-serve-ladder.log 2>/dev/null && { echo "server failed"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "timeout"; exit 1; }; sleep 5; done
for r in $RUNGS; do
  w=${r%%:*}; lv=""; [ "$r" != "$w" ] && lv=${r#*:}
  echo "$w ${lv:-auto}" > $REQ; sleep 15
  echo "=== rung $r: request '$(cat $REQ)', caps now $(cap) W"
  (cd $B && COOL_C=50 ABORT_C=76 REPS=3 WARMUP=128 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py http://127.0.0.1:8080 $MODEL P-$w${lv:+L$lv} decode codegen codeedit 4096)
done
echo 75 > $REQ
docker stop -t 60 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
echo LADDER_DONE
