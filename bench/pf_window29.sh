#!/bin/bash
# pf_window29.sh - 2026-11-11 (measurement only, ~15 min): one k15 server (the gfx906 decode kernels + per-request switches)
# from the learned expert profile snapshot, paired per-request arms on IDENTICAL prompts (turns.py --paired):
#   default            the kernels, Foresight swap space ON (STRATA_FS_SLOTS=4, the router look-ahead feeding it)
#   fs=0               the same with the swap space off for the request (no slot served, refilled or predicted into)
#   sw:theta=0.1/0.35  the pipeline's speculation gate (STRATA_PIPELINE_SWITCH file, read per request)
#   spec_min_p=0.35    longer draft windows
# plus STRATA_LOOKAHEAD_STATS=1 (the look-ahead's hit rate) and STRATA_PIPELINE_TRACE (every pipeline event, timed).
# Production comes back unchanged.  bench/settle.sh before EVERY engine start.  Gate: :8000 up >= 10 min and idle 60 min.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s-abliterated; U=http://127.0.0.1:8080; UP=http://127.0.0.1:8000
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w29-$TS
IMG=strata-gfx906:0.1.58-0212-k15
mkdir -p $N; exec > >(tee -a $N/window29.log) 2>&1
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
for i in $(seq 1 4320); do systemctl is-active -q strata-flashnext && idle_ok && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for $IDLE min"; sleep 10; done
systemctl is-active -q strata-flashnext && idle_ok || { say "production never went idle: no window"; exit 0; }
PCFG=$(sed -n 's/^CFG=//p' $DEF)
cp -p $S/data/expert-profile-learned.bin $S/data/expert-profile-w29.bin; : > $S/logs/pl_switch.txt; : > $S/logs/pl_trace-w29.txt
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
a = c['args']
if '--expert-profile' in a: a[a.index('--expert-profile') + 1] = '/data/expert-profile-w29.bin'   # the learned snapshot
c['env'].update({'STRATA_DECODE_TIMING': '1', 'STRATA_GR906': '1', 'STRATA_ROUTER906': '1', 'STRATA_EXP_MODE': '9',
                 'STRATA_FS_SLOTS': '4', 'STRATA_LOOKAHEAD_STATS': '1', 'STRATA_PIPELINE_DEBUG': '1',
                 'STRATA_PIPELINE_SWITCH': '/logs/pl_switch.txt', 'STRATA_PIPELINE_TRACE': '/logs/pl_trace-w29.txt'})
json.dump(c, open(S + 'pf29-a.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production for window 29 (k14 kernels on/off, GPU phase profiles)"; systemctl stop strata-flashnext; STOPPED=1; sleep 5
start W29-A $IMG pf29-a.json || exit 1
grep -E "foresight swap|routing-aware prefetch" $S/logs/strata-engine.log | tail -2 | cut -c1-220
cool 50
$SR -l 80 -- python3 $B/turns.py $U $M W29-A --ctx 60000 --rounds 0 --paired --switch-file $S/logs/pl_switch.txt \
    --decode-arms default,fs=0,sw:theta=0.1,sw:theta=0.35,spec_min_p=0.35 --decode-turns 4 --gen 400 --short-ctx 0; rc=$?; trip $rc "turns A"
cp $S/logs/strata-engine.log $N/engine-W29-A.log
grep -E "look-ahead|lookahead|foresight" $S/logs/strata-engine.log | tail -6 | cut -c1-260
python3 $B/paired_report.py W29-A default 2>&1 | tee $N/w29.report
say "WINDOW29_DONE"
