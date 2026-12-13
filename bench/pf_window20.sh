#!/bin/bash
# pf_window20.sh - 2026-11-11 (~16 min, measurement only): decode switches that attack the per-layer miss waits
# (window 19: at 107k ~24 ms of each stage's ~46 ms window are waits - host plan, PCIe share landing, CPU rows).
# Every arm gives the same tokens (exact switches, greedy decode), so tok/s differences are speed only.
#   P   production (prod7, + STRATA_DECODE_TIMING=1 which it has)
#   E6  + STRATA_VERIFY_DEVICE_PLAN=1 (a layer whose routed experts are all in VRAM is planned on the device: no host wait)
#   D   + --pcie-mode direct (the PCIe share read in place over PCIe: no staging copy kernel)
#   F   + STRATA_FUSE_WAIT=1 (the waits and the copies of the CPU rows in one launch; gfx12's default)
#   order P, E6, D, F, P: each a fresh server, a 30k conversation, 4 decode turns of up to 400 tokens (pipelined)
# Gate: :8000 up >= 10 min and idle 60 min.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261111.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w20-$TS; CHK=$N/w20.checks
mkdir -p $N; exec > >(tee -a $N/window20.log) 2>&1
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
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
# 2026-11-11: a container younger than the idle span has no log to prove idleness: it must be that old too
idle_ok() { idle_for $IDLE && up_for $(( IDLE * 60 )); }
IDLE=${IDLE:-60}
[ "${DRY:-0}" = 1 ] && { say "DRY: P = $PIMG $PCFG; idle$IDLE=$(idle_for $IDLE && echo yes || echo no)"; exit 0; }
for i in $(seq 1 4320); do systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for $IDLE min"; sleep 10; done
systemctl is-active -q strata-flashnext && idle_for $IDLE && up_for 600 || { say "production never went idle: no window"; exit 0; }
PIMG=$(sed -n 's/^IMAGE=//p' $DEF); PCFG=$(sed -n 's/^CFG=//p' $DEF)
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
c['env']['STRATA_DECODE_TIMING'] = '1'
json.dump(c, open(S + 'pf20-p.json', 'w'), indent=1)
e6 = json.loads(json.dumps(c)); e6['env']['STRATA_VERIFY_DEVICE_PLAN'] = '1'
json.dump(e6, open(S + 'pf20-e6.json', 'w'), indent=1)
d = json.loads(json.dumps(c)); d['args'] += ['--pcie-mode', 'direct']
json.dump(d, open(S + 'pf20-d.json', 'w'), indent=1)
f = json.loads(json.dumps(c)); f['env']['STRATA_FUSE_WAIT'] = '1'
json.dump(f, open(S + 'pf20-f.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 20 (P = $PIMG $PCFG; decode switches)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
arm() {   # tag cfg
  start W20-$1 $PIMG $2 "" || exit 1
  grep -E "pcie|PCIe share|device plan|FUSE" $S/logs/strata-engine.log | tail -3 | cut -c1-200
  cool 50
  $SR -l 80 -- python3 $B/turns.py $U $M W20-$1 --ctx 30000 --rounds 0 --decode-arms default --decode-turns 4 --gen 400 \
      --short-ctx 0; rc=$?; trip $rc "turns $1"
  cp $S/logs/strata-engine.log $N/engine-W20-$1.log
}
arm P pf20-p.json; arm E6 pf20-e6.json; arm D pf20-d.json; arm F pf20-f.json; arm P2 pf20-p.json
python3 $B/dec_report.py W20-P W20-E6 W20-D W20-F W20-P2 2>&1 | tee $N/w20.report | grep -E "^=="
say "WINDOW20_DONE"
