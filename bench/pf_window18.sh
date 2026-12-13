#!/bin/bash
# pf_window18.sh - 2026-11-11 (short window, ~20 min): the gfx906 append kernel per request, then the long-context decode
# breakdown, on ONE server: image k10, production's config + STRATA_GCN_SKINNY=1 (the candidate's default) +
# STRATA_PREFILL_TIMING=1 + STRATA_DECODE_TIMING=1 (phase lines in the log).
#   turns.py: a 100k conversation; appends of 300 / 700 / 1500 / 3000 tokens, per request gcn=0 (MMQ, production) and
#   gcn=1 (gcn_skinny) alternating, 2 rounds; then decode turns of up to 400 tokens at 100k (default, spec_min_p 0.3 /
#   0.7, pcie_frac 0.4 per request) and at 4k (default)
#   pf_decide18.py pick: gcn=1 >= 105 % -> needles + smoke + agent on this server -> production prod8 (image k10,
#   prod7 + STRATA_GCN_SKINNY=1)
# Gate: :8000 idle for 60 min (the user works in bursts; 11-11 a 2 h window was cut short when they came back).
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261111.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w18-$TS; CHK=$N/w18.checks
mkdir -p $N; exec > >(tee -a $N/window18.log) 2>&1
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
  for i in $(seq 1 90); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {   # tag image cfg extra-docker
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3; cool 50
  tmux new-session -d -s strata "IMAGE=$2 CFG=$3 EXTRA_DOCKER='$4' $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 1500 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3, $4)"
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
reads() {   # tag: the 8k greedy reference, a warm read, then 16k / 32k / 48k cold reads
  probe $1-ref --sizes 8192 --fixed --gen 96
  probe $1-warm --sizes 2048
  probe $1 --sizes 16384,32768,49152
}
dec() { cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1-dec decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"; }
idle_for() {
  [ "$(docker logs --since ${1}m strata-ab 2>&1 | grep -c 'done:')" = 0 ] && \
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ]
}
PIMG=$(sed -n 's/^IMAGE=//p' $DEF); PCFG=$(sed -n 's/^CFG=//p' $DEF)
mem() {   # tag
  local p; p=$(pgrep -x strata-host | head -1); [ -n "$p" ] || p=$(pgrep -x strata | head -1)
  local rss=$( [ -n "$p" ] && ps -o rss= -p $p | awk '{print int($1/1024)}' )
  local fr=$(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo)
  say "[$1] MEM engine RSS ${rss:-?} MB, node1 free $fr MB, node1 file $(awk '/FilePages/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB, LXC swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MB"
  echo "mem_$1=${rss:-0},$fr" >> $CHK
}
dec() { cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1-dec decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"; }
round() {   # arm-tag round image cfg [decode]
  start $1-r$2 $3 $4 "" || exit 1
  [ $2 = 1 ] && probe $1-ref --sizes 8192 --fixed --gen 96
  probe $1-r$2-warm --sizes 2048
  probe $1 --sizes 4096,16384,32768,49152
  [ "${5:-}" = dec ] && dec $1
  mem $1-r$2
}
K10=${K10:-strata-gfx906:0.1.58-0212-k10}
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
IDLE=${IDLE:-60}
[ "${DRY:-0}" = 1 ] && { say "DRY: P = $PIMG $PCFG; K10 $(docker image inspect $K10 >/dev/null 2>&1 && echo present || echo MISSING); idle$IDLE=$(idle_for $IDLE && echo yes || echo no)"; exit 0; }
docker image inspect $K10 >/dev/null 2>&1 || { say "no $K10 image"; exit 1; }
for i in $(seq 1 4320); do idle_for $IDLE && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for $IDLE min"; sleep 10; done
idle_for $IDLE && up_for 600 || { say "production never went idle: no window"; exit 0; }
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
c['env'].update({'STRATA_GCN_SKINNY': '1', 'STRATA_PREFILL_TIMING': '1', 'STRATA_DECODE_TIMING': '1'})
json.dump(c, open(S + 'pf18-b.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 18 (P = $PIMG $PCFG; test server $K10 pf18-b.json)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
start W18-B $K10 pf18-b.json "" || exit 1
cool 50
$SR -l 80 -- python3 $B/turns.py $U $M W18 --ctx 100000 --sizes 300,700,1500,3000 --append-arms gcn=0,gcn=1 --rounds 2 \
    --decode-arms default,spec_min_p=0.3,spec_min_p=0.7,pcie_frac=0.4 --decode-turns 2 --gen 400 --short-ctx 4000; rc=$?; trip $rc turns
grep -E "STRATA_GCN_SKINNY" $S/logs/strata-engine.log | tail -5 | cut -c1-200
mem W18-B
python3 $B/pf_decide18.py pick | tee $N/w18.pick
if grep -q "^CAND=yes" $N/w18.pick; then
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W18-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W18-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W18-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W18-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W18.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W18.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W18-B-agent); trip 0 agent
  mem W18-B-final
fi
cp $S/logs/strata-engine.log $N/engine-W18.log
python3 $B/pf_decide18.py validate | tee $N/w18.decision
if grep -q "^CAND=yes" $N/w18.pick && grep -q "^DEPLOY=yes" $N/w18.decision; then
  python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c['env']['STRATA_GCN_SKINNY'] = '1'
json.dump(c, open(S + 'flashnext-0212-prod8.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod8.json#" -e "s#^IMAGE=.*#IMAGE=$K10#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW18_DONE"
