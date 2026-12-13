#!/bin/bash
# pf_window17.sh - 2026-11-11: decode at long context (86 % of the user's engine time on 11-10: 27 tok/s at 60k+).
# Measurement only - nothing is switched.  Production's image and config + STRATA_DECODE_TIMING=1 (a window breakdown per
# request):
#   D  : dec_ctx.py at 100k: agent turns of up to 400 generated tokens, per-request arms rotating turn by turn:
#        default (spec_min_p 0.5, the measured PCIe share), spec_min_p=0.3, spec_min_p=0.7, pcie_frac=0.4
#   S  : the same tasks at 4k context (default only): what the context costs
#   D3 : the server with --spec 3 (drafts up to 3) at 100k, default only
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261111.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w17-$TS; CHK=$N/w17.checks
mkdir -p $N; exec > >(tee -a $N/window17.log) 2>&1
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
[ "${DRY:-0}" = 1 ] && { say "DRY: P = $PIMG $PCFG; idle10=$(idle_for 10 && echo yes || echo no)"; exit 0; }
for i in $(seq 1 2880); do idle_for 10 && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for 10 min"; sleep 10; done
idle_for 10 && up_for 600 || { say "production never went idle: no window"; exit 0; }
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
c['env']['STRATA_DECODE_TIMING'] = '1'
a = c['args']; a[a.index('--conversation-cache-mib') + 1] = '0'
json.dump(c, open(S + 'pf17-d.json', 'w'), indent=1)
d3 = json.loads(json.dumps(c)); a = d3['args']; a[a.index('--spec') + 1] = '3'
json.dump(d3, open(S + 'pf17-d3.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 17 (P = $PIMG $PCFG)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
start W17-D $PIMG pf17-d.json "" || exit 1
cool 50
$SR -l 80 -- python3 $B/dec_ctx.py $U $M W17-D --ctx 100000 --turns 4 --gen 400 \
    --arms default,spec_min_p=0.3,spec_min_p=0.7,pcie_frac=0.4; rc=$?; trip $rc dec_ctx
$SR -l 80 -- python3 $B/dec_ctx.py $U $M W17-S --ctx 4000 --turns 4 --gen 400 --arms default; rc=$?; trip $rc dec_ctx_short
mem W17-D
cp $S/logs/strata-engine.log $N/engine-W17-D.log
start W17-D3 $PIMG pf17-d3.json "" || exit 1
cool 50
$SR -l 80 -- python3 $B/dec_ctx.py $U $M W17-D3 --ctx 100000 --turns 4 --gen 400 --arms default; rc=$?; trip $rc dec_ctx_spec3
cp $S/logs/strata-engine.log $N/engine-W17-D3.log
say "WINDOW17_DONE"
