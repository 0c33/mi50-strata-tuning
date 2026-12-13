#!/bin/bash
# pf_window23.sh - 2026-11-11: STRATA_CPU_ASYNC (k11) - the pipelined verify windows' CPU experts on their own worker
# thread, so the one host thread that answers both cards' doorbells never waits ~0.4 ms per missed expert (the host
# serialization behind waitA/waitB in window 19: ~8 ms of each stage's ~38 ms window).  Exact: same rows, same kernels.
#   P  production (k7, prod7) on :8000, BEFORE it stops: a 60k conversation, 3 decode turns (the same-window baseline)
#   A  k11, prod7 + STRATA_CPU_ASYNC=1 (worker pinned to logical CPU 25) + --pool-workers 10 (its core freed for it):
#      one 60k conversation, decode arms default (async) / cpuasync=0 / pcie_frac=1.0 per request, 3 turns each
#   pf_decide23.py: async >= 1.05 x paired cpuasync=0 and >= 1.03 x P -> needles 0.4/0.7 + smoke + agent on the same
#   server -> production = k11 + prod8.  Otherwise production comes back unchanged.
# Since the 07:19 host crash: bench/settle.sh before EVERY engine start (node 1 free >= 45 GB stable, >= 30 s gap).
# Gate: :8000 up >= 10 min and idle 60 min.  ~20 min measurement (+ ~25 min validation if it qualifies).
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s-abliterated; U=http://127.0.0.1:8080; UP=http://127.0.0.1:8000
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w23-$TS; CHK=$N/w23.checks
K11=strata-gfx906:0.1.58-0212-k11
mkdir -p $N; exec > >(tee -a $N/window23.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0; SWITCHED=0; STOPPED=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
settle() { say "settle before $1: $($B/settle.sh)"; }
finish() {
  [ $STOPPED = 1 ] || return
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then say "STOPPED after a watchdog incident: production DOWN on purpose. Check the cards, then: cp $DEF_BAK $DEF; systemctl start strata-flashnext"; return; fi
  if [ $SWITCHED = 0 ] && [ -f "$DEF_BAK" ]; then cp -p "$DEF_BAK" $DEF; fi
  settle production
  systemctl start strata-flashnext
  for i in $(seq 1 90); do curl -sf -m 5 $UP/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 $UP/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {   # tag image cfg
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; settle $1; cool 50
  tmux new-session -d -s strata "IMAGE=$2 CFG=$3 $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 1500 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3)"
}
mem() {
  local fr=$(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo)
  say "[$1] node1 free $fr MB, LXC swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MB"
  echo "mem_$1=$fr" >> $CHK
}
idle_for() {
  [ "$(docker logs --since ${1}m strata-ab 2>&1 | grep -c 'done:')" = 0 ] && \
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ]
}
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
# 2026-11-11: a container younger than the idle span has no log to prove idleness: it must be that old too
idle_ok() { idle_for $IDLE && up_for $(( IDLE * 60 )); }
IDLE=${IDLE:-60}
docker image inspect $K11 >/dev/null 2>&1 || { say "no $K11 image: build it first (k11/build-k11.sh)"; exit 1; }
[ "${DRY:-0}" = 1 ] && { say "DRY: idle$IDLE=$(idle_for $IDLE && echo yes || echo no) up600=$(up_for 600 && echo yes || echo no)"; exit 0; }
for i in $(seq 1 4320); do systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for $IDLE min"; sleep 10; done
systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 || { say "production never went idle: no window"; exit 0; }
PIMG=$(sed -n 's/^IMAGE=//p' $DEF); PCFG=$(sed -n 's/^CFG=//p' $DEF)
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
c['env']['STRATA_DECODE_TIMING'] = '1'
c['env']['STRATA_CPU_ASYNC'] = '1'
c['env']['STRATA_CPU_ASYNC_CORE'] = '25'
c['args'] += ['--pool-workers', '10']
json.dump(c, open(S + 'pf23-a.json', 'w'), indent=1)
PY2
: > $CHK
say "W23-P: production's own decode at 60k (no restart)"
cool 50; $SR -l 80 -- python3 $B/turns.py $UP $M W23-P --ctx 60000 --rounds 0 --decode-arms default --decode-turns 3 --gen 400 \
    --short-ctx 0; rc=$?; trip $rc "turns P"
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 23 (P = $PIMG $PCFG; k11 async test)"; systemctl stop strata-flashnext; STOPPED=1; sleep 5
start W23-A $K11 pf23-a.json || exit 1
grep -E "pool workers on logical|CPU_ASYNC|PCIe share" $S/logs/strata-engine.log | tail -3 | cut -c1-220
mem W23-A-start
cool 50; $SR -l 80 -- python3 $B/turns.py $U $M W23-A --ctx 60000 --rounds 0 --decode-arms default,cpuasync=0,pcie_frac=1.0 \
    --decode-turns 3 --gen 400 --short-ctx 0; rc=$?; trip $rc "turns A"
grep -E "CPU_ASYNC" $S/logs/strata-engine.log | tail -1 | cut -c1-200
mem W23-A-after
cp $S/logs/strata-engine.log $N/engine-W23-A.log
python3 $B/dec_report.py W23-P W23-A 2>&1 | tee $N/w23.report | grep -E "^=="
python3 $B/pf_decide23.py pick | tee $N/w23.pick
if grep -q "^CAND=async" $N/w23.pick; then
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W23-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W23-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W23-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W23-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W23.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W23.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W23-A-agent); trip 0 agent
  mem W23-A-final
  PASS=$(python3 -c "import json; r=[json.loads(l) for l in open('$S/results/agent-W23-A-agent.jsonl') if l.strip()]; print(sum(x['pass'] for x in r))" 2>/dev/null)
  say "agent: ${PASS:-?}/5 passed"; echo "agent=${PASS:-0}" >> $CHK
  if grep -q "^needle_04=0" $CHK && grep -q "^needle_07=0" $CHK && grep -q "^smoke=0" $CHK && [ "${PASS:-0}" -ge 4 ]; then
    python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1]))
c['env']['STRATA_CPU_ASYNC'] = '1'
c['env']['STRATA_CPU_ASYNC_CORE'] = '25'
c['args'] += ['--pool-workers', '10']
json.dump(c, open(S + 'flashnext-0212-prod8.json', 'w'), indent=1)
PY2
    sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod8.json#" -e "s#^IMAGE=.*#IMAGE=$K11#" $DEF; SWITCHED=1
    say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
  else say "validation failed: keeping the current production config"; fi
else say "async did not qualify: keeping the current production config"; fi
say "WINDOW23_DONE"
