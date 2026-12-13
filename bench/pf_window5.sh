#!/bin/bash
# pf_window5.sh - 2026-11-08/09 night (user: "from now its all yours"): final validation + switch.
#   B: today's production settings (pf-nopark-test.json = production minus the profile save key) on the base image
#   C: the candidate ($CAND_CFG on $CAND_IMG), K3 bit-exactness reference read first
# Both arms run the SAME sequence: boot, warm 2048, reads 4k/16k/32k, decode REPS=3.  C then: needles 0.4/0.7, smoke,
# 5 agent tasks.  Switch rule: needles PASS, smoke OK, agent >= 4/5, decode >= 95 % of B (method noise measured +-5 %),
# prefill geomean >= 110 % of B.  The switched config gets the profile-learning key.  Watchdog trip = stop, cards alone.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1108; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261108.jsonl
BASE_IMG=strata-gfx906:0.1.58-0212; CAND_IMG=${CAND_IMG:?}; CAND_CFG=${CAND_CFG:?}; CAND_ENV=${CAND_ENV:-}
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w5-$TS; CHK=$N/w5.checks
mkdir -p $N; exec > >(tee -a $N/window5.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0; SWITCHED=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
finish() {
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then say "STOPPED after a watchdog incident: production DOWN on purpose. Check the cards, then: cp $DEF_BAK $DEF; systemctl start strata-flashnext"; return; fi
  if [ $SWITCHED = 0 ] && [ -f "$DEF_BAK" ]; then cp -p "$DEF_BAK" $DEF; fi
  systemctl start strata-flashnext
  for i in $(seq 1 60); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {   # tag image cfg extra-docker
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3; cool 50
  tmux new-session -d -s strata "IMAGE=$2 CFG=$3 EXTRA_DOCKER='$4' $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3, $4)"
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
seqrun() {   # tag: the identical measurement sequence
  probe $1-warm --sizes 2048
  probe $1 --sizes 4096,16384,32768
  cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1-dec decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"
}
[ "${DRY:-0}" = 1 ] && { say "DRY: $CAND_IMG $CAND_CFG env '$CAND_ENV'; hottest $(( $(hottest) / 1000 )) C"; exit 0; }
for i in $(seq 1 120); do [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5; done
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
start W5-B $BASE_IMG pf-nopark-test.json "" || exit 1; seqrun W5-B
start W5-C $CAND_IMG $CAND_CFG "$CAND_ENV" || exit 1
probe W5-C-ref --sizes 8192 --fixed --gen 96     # K3 bit-exactness: compare with W4-on-ref (K1 image, same env)
seqrun W5-C
cd $B
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W5-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W5-04.txt)"
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W5-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W5-07.txt)"
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W5.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W5.txt | head -1)"
cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W5-C-agent); trip 0 agent
cp $S/logs/strata-engine.log $N/engine-W5.log
python3 $B/pf_decide5.py | tee $N/w5.decision
if grep -q "^DEPLOY=yes" $N/w5.decision; then
  python3 - <<PY
import json
c = json.load(open('$S/configs/$CAND_CFG')); c['expert_profile_save'] = '/data/expert-profile-learned.bin'
env_extra = dict(kv.split('=', 1) for kv in '$CAND_ENV'.replace('-e ', '').split()) if '$CAND_ENV'.strip() else {}
c['env'] = {**c.get('env', {}), **env_extra}
json.dump(c, open('$S/configs/flashnext-0212-prod2.json', 'w'), indent=1)
PY
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod2.json#" -e "s#^IMAGE=.*#IMAGE=$CAND_IMG#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW5_DONE"
