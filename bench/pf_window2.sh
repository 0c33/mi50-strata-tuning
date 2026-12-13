#!/bin/bash
# pf_window2.sh - 2026-11-08 prefill window 2 (user: "test, auto-switch if valid"): FP16 prompt GEMMs combined with the
# pipeline chunking (512/1024) on split 27 (W2-A) and 24 (W2-B, only if P3's decode held), a dense-MMQ screen (W2-C),
# then the candidate's full validation with the FP16 range counters on (W2-D: 2 needles at 32k, smoke, 5 agent tasks,
# decode).  Switch rule (pf_decide2.py validate): needles + smoke OK, agent >= 4/5, decode >= 97 % of arm C, prefill
# >= 110 % of today's prompt path.  A watchdog trip stops everything and leaves the cards alone.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1108; SR=/root/gfx-build/gpu-tune/safe-run.sh
IMG=strata-gfx906:0.1.58-0212; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261108.jsonl
CHK=$N/w2.checks; DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-$TS
VTAG=W2-D-cand-$TS; PROD_CFG=flashnext-0212-pf.json
mkdir -p $N; exec > >(tee -a $N/window2.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0; SWITCHED=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
finish() {
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then say "STOPPED after a watchdog incident: production DOWN on purpose. Check the cards, then: systemctl start strata-flashnext"; return; fi
  if [ $SWITCHED = 0 ] && [ -f "$DEF_BAK" ]; then cp -p "$DEF_BAK" $DEF; say "production settings unchanged (restored from backup)"; fi
  systemctl start strata-flashnext
  for i in $(seq 1 60); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" \
    || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {   # tag cfg extra-docker
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3; cool 50
  tmux new-session -d -s strata "IMAGE=$IMG CFG=$2 EXTRA_DOCKER='$3' $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3)"
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
sweep() { local L=$1; for p in default 512 1024; do probe $L --sizes 4096,4096,16384,16384,32768 --pipe $p; done; }

[ "${DRY:-0}" = 1 ] && { say "DRY: hottest $(( $(hottest) / 1000 )) C"; python3 $B/pf_decide2.py dec24; exit 0; }
for i in $(seq 1 120); do [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5; done
cp -p $DEF $DEF_BAK
trap finish EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5
: > $CHK
T="-e STRATA_PREFILL_TIMING=1 -e STRATA_HIP_PROMPT_F16=1"
# ---- W2-A: split 27 + FP16, pipe default / 512 / 1024 ----
start W2-A n0212-agent.json "$T" || exit 1
probe W2-A-warm --sizes 2048
sweep W2-A
cp $S/logs/strata-engine.log $N/engine-W2-A.log
# ---- W2-B: split 24 + FP16 (only if the 24/24 decode held in P3) ----
if python3 $B/pf_decide2.py dec24; then
  start W2-B pf-split24.json "$T" || exit 1
  probe W2-B-warm --sizes 2048
  sweep W2-B
  cp $S/logs/strata-engine.log $N/engine-W2-B.log
else say "split 24 skipped (decode below 97 % of arm C)"; fi
# ---- W2-C: dense projections on int8 MMQ (screen) ----
start W2-C n0212-agent.json "$T -e STRATA_DENSE_MMQ=1" || exit 1
probe W2-C-warm --sizes 2048
probe W2-C-dmmq --sizes 16384,16384
cp $S/logs/strata-engine.log $N/engine-W2-C.log
# ---- pick the candidate ----
python3 $B/pf_decide2.py pick | tee $N/w2.pick || { say "no candidate"; exit 1; }
grep -oE "^CAND_PF=[0-9.]+" $N/w2.pick | sed 's/CAND_PF/cand_pf/' >> $CHK
grep -oE "^BASE_PF=[0-9.]+" $N/w2.pick | sed 's/BASE_PF/base_pf/' >> $CHK
cp $S/configs/pf-cand.json $S/configs/$PROD_CFG
# ---- W2-D: the candidate's full validation (FP16 range counters on: overflow check on real prompts) ----
start W2-D $PROD_CFG "-e STRATA_F16_RANGE=1" || exit 1
probe W2-D-warm --sizes 2048
cd $B
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W2-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W2-04.txt)"
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W2-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W2-07.txt)"
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W2.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W2.txt | head -1)"
cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M $VTAG); trip 0 "agent"
cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $VTAG decode 4096 codegen codeedit >/dev/null; rc=$?; trip $rc decode
cp $S/logs/strata-engine.log $N/engine-W2-D.log
say "FP16 range report (W2-D):"; grep -h "strata f16 range" $N/engine-W2-D.log | tail -8
# ---- decide ----
python3 $B/pf_decide2.py validate $VTAG | tee $N/w2.decision
if grep -q "^DEPLOY=yes" $N/w2.decision; then
  sed -i -e "s#^CFG=.*#CFG=$PROD_CFG#" -e "s#^IMAGE=.*#IMAGE=$IMG#" $DEF; SWITCHED=1
  say "switched production to CFG=$PROD_CFG IMAGE=$IMG (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW2_DONE"
