#!/bin/bash
# pf_window13.sh - 2026-11-09 night: the sclk ceiling at the same 75 W cap.
# Found in the 10:52 sampler log: under the 75 W cap at clock level 4 (max 1425 MHz, the user's 2026-10-28 choice against
# junction spikes) a busy card sits at the floor (854 MHz, mclk 350 MHz) in a third of the samples and bursts to 1420 MHz
# and up to 154 W in between - a bang-bang limiter.  The host's mi50-guard lets this container ask for a LOWER ceiling in
# gpu-tune/max_w ("<watts> <level>"; the guard clamps it): level 3 = 1316 MHz, level 2 = 1153 MHz.  The watts stay 75, no
# limit is raised, and the 80 C watchdog (safe-run) runs as always.
#   1. one engine (production's image and config), levels 4, 3, 2 then 2, 3, 4: cold reads 32k/48k + decode (REPS=2)
#      per level, a 1 Hz clock/power/temperature sampler tagged with the level
#   2. pf_decide13.py level -> the level kept in gpu-tune/max_w (4 unless a lower one is clearly faster and no hotter)
#   3. one 32k read with STRATA_PREFILL_TIMING=1 at that level (the phase table for the pipeline plan)
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w13-$TS; CHK=$N/w13.checks
K7=${K7:-strata-gfx906:0.1.58-0212-k7}
mkdir -p $N; exec > >(tee -a $N/window13.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0; SWITCHED=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
finish() {
  [ $INCIDENT = 1 ] && FINAL=$L0   # after a watchdog incident: the clock request as it was
  printf '%s %s\n' "$W0" "$FINAL" > $MW.w13 && mv $MW.w13 $MW; echo - > $N/w13.tag; say "clock level request: $(cat $MW)"
  [ -n "${SAMPLER:-}" ] && kill $SAMPLER 2>/dev/null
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
MW=/root/gfx-build/gpu-tune/max_w
MW0=$(head -c 32 $MW | head -n 1); W0=${MW0%% *}; L0=${MW0##* }; FINAL=$L0
setlevel() {   # level tag
  printf '%s %s\n' "$W0" "$1" > $MW.w13 && mv $MW.w13 $MW; echo - > $N/w13.tag; sleep 15
  say "clock level $1 requested ($(cat $MW)); performance level $(cat /sys/class/drm/card0/device/power_dpm_force_performance_level)"
}
dec2() { cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1-dec decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"; }
arm() {   # level
  setlevel $1
  echo "L$1" > $N/w13.tag; probe W13-L$1 --sizes 32768,49152
  echo "L$1d" > $N/w13.tag; dec2 W13-L$1
  echo - > $N/w13.tag
}
[ "${DRY:-0}" = 1 ] && { say "DRY: P0 = $PIMG $PCFG; max_w '$MW0' (watts $W0, level $L0); idle10=$(idle_for 10 && echo yes || echo no)"; ls -la $S/k8/dp4a_tile 2>&1 | tail -1; exit 0; }
[ "$W0" = 75 ] && [ "$L0" = 4 ] || { say "gpu-tune/max_w is '$MW0', not '75 4': not touching the clock levels"; exit 1; }
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
for i in $(seq 1 1440); do idle_for 10 && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for 10 min"; sleep 10; done
idle_for 10 && up_for 600 || { say "production never went idle: no window"; exit 0; }
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
json.dump(c, open(S + 'pf13-p.json', 'w'), indent=1)
t = json.loads(json.dumps(c)); t['env']['STRATA_PREFILL_TIMING'] = '1'
json.dump(t, open(S + 'pf13-timing.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; echo - > $N/w13.tag; trap finish EXIT
say "stopping production (strata-flashnext) for window 13 (P = $PIMG $PCFG; clock request '$MW0')"; systemctl stop strata-flashnext; sleep 5; : > $CHK
$B/clk_sampler2.sh $N/clk-W13.log 9000 $N/w13.tag & SAMPLER=$!
cool 50
start W13-P $PIMG pf13-p.json "" || exit 1
probe W13-warm --sizes 2048
for L in 4 3 2 2 3 4; do arm $L; done
mem W13-P
python3 $B/pf_decide13.py level | tee $N/w13.pick
LV=$(sed -n 's/^LEVEL=//p' $N/w13.pick)
case "$LV" in 2|3) FINAL=$LV; say "clock level $LV kept (gpu-tune/max_w = '$W0 $LV'; back: echo '$MW0' > $MW)";; *) say "clock level stays $L0";; esac
setlevel $FINAL
start W13-timing $PIMG pf13-timing.json "" || exit 1
probe W13-timing-warm --sizes 2048
echo "L${FINAL}t" > $N/w13.tag; probe W13-timing --sizes 32768; echo - > $N/w13.tag
cp $S/logs/strata-engine.log $N/engine-W13-timing.log
say "WINDOW13_DONE"
