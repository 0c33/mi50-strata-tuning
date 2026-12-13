#!/bin/bash
# pf_window26.sh - 2026-11-11 (measurement only, ~20 min): the gfx906 decode kernels inside the engine, by the GPU's own phase
# profile (STRATA_VERIFY_PROFILE=1), not by tok/s alone (window 25: a fresh server's colder expert cache moved tok/s more
# than the kernels).  One image (k14), two servers, the same 60k conversation and the same 3 tasks:
#   N  STRATA_GR906=1 STRATA_ROUTER906=1 STRATA_EXP_MODE=9 (the hyper-connection read, the router GEMV, the VRAM experts)
#   S  the stock kernels
# Production comes back unchanged.  bench/settle.sh before EVERY engine start.  Gate: :8000 up >= 10 min and idle 60 min.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s-abliterated; U=http://127.0.0.1:8080; UP=http://127.0.0.1:8000
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w26-$TS
IMG=strata-gfx906:0.1.58-0212-k14
mkdir -p $N; exec > >(tee -a $N/window26.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0; STOPPED=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
settle() { say "settle before $1: $($B/settle.sh)"; }
finish() {
  [ $STOPPED = 1 ] || return
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then say "STOPPED after a watchdog incident: production DOWN on purpose. Check the cards, then: cp $DEF_BAK $DEF; systemctl start strata-flashnext"; return; fi
  [ -f "$DEF_BAK" ] && cp -p "$DEF_BAK" $DEF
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
idle_for() {
  [ "$(docker logs --since ${1}m strata-ab 2>&1 | grep -c 'done:')" = 0 ] && \
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ]
}
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
# 2026-11-11: a container younger than the idle span has no log to prove idleness: it must be that old too
idle_ok() { idle_for $IDLE && up_for $(( IDLE * 60 )); }
IDLE=${IDLE:-60}
docker image inspect $IMG >/dev/null 2>&1 || { say "no $IMG"; exit 1; }
[ "${DRY:-0}" = 1 ] && { say "DRY: idle$IDLE=$(idle_for $IDLE && echo yes || echo no) up600=$(up_for 600 && echo yes || echo no)"; exit 0; }
for i in $(seq 1 4320); do systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for $IDLE min"; sleep 10; done
systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 || { say "production never went idle: no window"; exit 0; }
PCFG=$(sed -n 's/^CFG=//p' $DEF)
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
c['env']['STRATA_DECODE_TIMING'] = '1'
c['env']['STRATA_VERIFY_PROFILE'] = '1'
json.dump(c, open(S + 'pf26-s.json', 'w'), indent=1)
n = json.loads(json.dumps(c))
n['env'].update({'STRATA_GR906': '1', 'STRATA_ROUTER906': '1', 'STRATA_EXP_MODE': '9'})
json.dump(n, open(S + 'pf26-n.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production for window 26 (k14 kernels on/off, GPU phase profiles)"; systemctl stop strata-flashnext; STOPPED=1; sleep 5
arm() {   # tag cfg
  start W26-$1 $IMG $2 || exit 1
  cool 50
  $SR -l 80 -- python3 $B/turns.py $U $M W26-$1 --ctx 60000 --rounds 0 --decode-arms default --decode-turns 3 --gen 400 \
      --short-ctx 0; rc=$?; trip $rc "turns $1"
}
arm N pf26-n.json
arm S pf26-s.json
python3 $B/dec_report.py W26-N W26-S 2>&1 | tee $N/w26.report
say "WINDOW26_DONE"
