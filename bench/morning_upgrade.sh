#!/bin/bash
# morning_upgrade.sh - Strata 0.1.47 -> 0.1.58 (v0.2.12) upgrade of the :8000 production server, with A/B, validation,
# then switch or roll back.  RUN ONLY WITH THE USER'S OK: production (strata-flashnext) is DOWN for about 60-75 min.
#
#   bench/morning_upgrade.sh            full run: A (prod) + B (new, same args) + C (new + agent cache) + V (C + vision)
#   VISION=0 bench/morning_upgrade.sh   no vision arm (deploys the text config if C passes)
#   DRY=1 bench/morning_upgrade.sh      preflight only, nothing stopped
#
# Every GPU load runs under gpu-tune/safe-run.sh (-l 80).  A watchdog trip (rc 5/6) or a sensor incident stops the run
# and leaves the cards ALONE - the server is then NOT restarted automatically (gpu-thermal-safety rule: ask first).
# Any other ending (a failed arm, a failed validation, Ctrl-C) restores the backed-up production settings and starts
# the service again, so the box ends with a server on :8000.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/night-1107; SR=/root/gfx-build/gpu-tune/safe-run.sh
TS=$(date -u +%Y%m%d-%H%M); LOG=$N/upgrade-$TS.log; CHK=$N/upgrade-$TS.checks
OLD_IMAGE=strata-gfx906:0.1.47-011c9e6-hcp64-wr; OLD_CFG=flashnext-iq3s-abliterated.json
NEW_IMAGE=strata-gfx906:0.1.58-0212; NEW_VIS_IMAGE=strata-gfx906:0.1.58-0212-vis
CFG_SAME=n0212-same.json; CFG_AGENT=n0212-agent.json; CFG_VIS=n0212-agent-vision.json
VISION=${VISION:-1}; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080
A=U-A-prod-$TS; Bt=U-B-0212same-$TS; C=U-C-0212agent-$TS; V=U-V-0212vis-$TS
DEF=/etc/default/strata-flashnext; DEF_BAK=$N/strata-flashnext.default.bak-$TS
mkdir -p $N; exec > >(tee -a $LOG) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
INCIDENT=0; SWITCHED=0
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG)
# a watchdog trip: rc 5/6 from a safe-run call, or any new TRIP line in its log (the server's own watchdog in tmux too)
trip() { local rc=$1 what=$2
  if [ "$rc" = 5 ] || [ "$rc" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
    INCIDENT=1; say "WATCHDOG TRIP (rc=$rc) during $what:"; tail -n +$((SR0 + 1)) $SRLOG | grep "TRIP:" | tail -3; exit 9; fi; }
finish() {
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then
    say "STOPPED after a watchdog/sensor incident: production is DOWN on purpose (gpu-thermal-safety). Check the cards, then:"
    say "  cp $DEF_BAK $DEF && systemctl start strata-flashnext      (old engine)"
    return
  fi
  if [ $SWITCHED = 0 ] && [ -f "$DEF_BAK" ]; then cp -p "$DEF_BAK" $DEF; say "production settings restored (old engine)"; fi
  systemctl is-active -q strata-flashnext || systemctl start strata-flashnext
  for i in $(seq 1 60); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" \
    || say "WARNING: :8000 not answering yet - journalctl -u strata-flashnext"
}

# ---- preflight (nothing is stopped yet) ----
for img in $OLD_IMAGE $NEW_IMAGE $( [ $VISION = 1 ] && echo $NEW_VIS_IMAGE ); do
  docker image inspect $img >/dev/null 2>&1 || { say "missing image $img"; exit 1; }; done
for c in $OLD_CFG $CFG_SAME $CFG_AGENT $( [ $VISION = 1 ] && echo $CFG_VIS ); do
  python3 -c "import json,sys; json.load(open('$S/configs/$c'))" || { say "bad config $c"; exit 1; }; done
say "preflight OK: images + configs present; hottest sensor $(( $(hottest) / 1000 )) C; log $LOG"
[ "${DRY:-0}" = 1 ] && { say "DRY run: nothing stopped"; exit 0; }
# wait (up to 20 min) until nobody is connected to :8000
for i in $(seq 1 240); do
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5
done
cp -p $DEF $DEF_BAK
trap finish EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5

# ---- A: production engine + config (tonight's baseline, same clocks/caps) ----
KEEP=1 $B/night_arm.sh $A $OLD_CFG $OLD_IMAGE; rc=$?; trip $rc "A arm"; [ $rc = 0 ] || { say "A arm failed rc=$rc"; exit 1; }
cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M $A); trip 0 "agent A"; docker stop -t 30 strata-ab >/dev/null 2>&1
# ---- B: new engine, the same arguments ----
$B/night_arm.sh $Bt $CFG_SAME $NEW_IMAGE; rc=$?; trip $rc "B arm"; [ $rc = 0 ] || { say "B arm failed rc=$rc (new engine)"; exit 1; }
# ---- C: new engine + agent cache: the full validation ----
KEEP=1 $B/night_arm.sh $C $CFG_AGENT $NEW_IMAGE; rc=$?; trip $rc "C arm"; [ $rc = 0 ] || { say "C arm failed rc=$rc"; exit 1; }
cd $B
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py >/dev/null 2>&1; rc=$?; trip $rc smoke; echo "smoke_C=$rc" >> $CHK
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4; rc=$?; trip $rc needle; echo "needle_C_04=$rc" >> $CHK
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7; rc=$?; trip $rc needle; echo "needle_C_07=$rc" >> $CHK
cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M $C); trip 0 "agent C"
cp $S/logs/strata-engine.log $N/engine-$C-full.log; docker stop -t 30 strata-ab >/dev/null 2>&1
# ---- V: C + the GPU picture reader ----
if [ $VISION = 1 ]; then
  PREFILL=0 KEEP=1 $B/night_arm.sh $V $CFG_VIS $NEW_VIS_IMAGE; rc=$?; trip $rc "V arm"
  if [ $rc = 0 ]; then
    cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py >/dev/null 2>&1; rc=$?; trip $rc smoke; echo "smoke_V=$rc" >> $CHK
    cool 50; $SR -l 80 -- python3 vision/vision_probe.py --url $U > $N/vision-$V.txt 2>&1; rc=$?; trip $rc vision
    grep -q "ALL PASS" $N/vision-$V.txt && echo "vision_V=PASS" >> $CHK || echo "vision_V=FAIL" >> $CHK
    tail -3 $N/vision-$V.txt
  else echo "vision_V=NOSTART" >> $CHK; fi
  docker stop -t 30 strata-ab >/dev/null 2>&1
fi
# ---- decide ----
say "results:"; python3 $B/night_decide.py $S/results $A $Bt $C $( [ $VISION = 1 ] && echo $V ) --checks $CHK | tee $N/upgrade-$TS.decision
D=$(grep -oE "^DECISION=[a-z-]+" $N/upgrade-$TS.decision | cut -d= -f2)
case "$D" in
  switch-vision) sed -i -e "s#^CFG=.*#CFG=$CFG_VIS#" -e "s#^IMAGE=.*#IMAGE=$NEW_VIS_IMAGE#" $DEF; SWITCHED=1 ;;
  switch-text)   sed -i -e "s#^CFG=.*#CFG=$CFG_AGENT#" -e "s#^IMAGE=.*#IMAGE=$NEW_IMAGE#" $DEF; SWITCHED=1 ;;
  *) say "keeping the old engine" ;;
esac
[ $SWITCHED = 1 ] && say "switched production to: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ')  (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
# finish (trap) starts the service and checks :8000
