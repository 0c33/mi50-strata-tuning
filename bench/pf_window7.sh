#!/bin/bash
# pf_window7.sh - 2026-11-09 memory work (user: the LXC has only NUMA node 1 = 62.9 GB; "work for these steps too").
# Production holds a pinned RAM copy of EVERY expert (46.8 GiB), ~14 GiB of it experts that never leave VRAM.
# The engine's file-backed arena (STRATA_ARENA_MMAP=1: experts.bin mapped read-only, the VRAM-held experts handed back
# to the OS, the rest kept by the page cache) is tested against today's production settings, same sequence:
#   B  : pf-prod2-test.json (production minus the profile save key) - warm, reads 4k/16k/32k, decode REPS=3
#   Mw : STRATA_ARENA_MMAP=1, first start: writes /data/packs/iq3s-abliterated/experts.bin (46.8 GiB) - started, stopped
#   M  : STRATA_ARENA_MMAP=1 + --pcie-frac 0 (no device alias of a mapped file) - the same sequence, then needles, smoke
#   MP : M + parking back on (--conversation-cache-mib 2048): conversation switching (pk_switch.py)
# Memory (engine RSS, node-1 free, node-1 file pages) logged after each arm.  Switch rule (pf_decide7.py): needles +
# smoke OK, decode >= 95 % of B, prefill >= 97 % of B, switches restore (>= 90 % reused); then production = M + parking.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
IMG=${IMG:-strata-gfx906:0.1.58-0212-k1k3}
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w7-$TS; CHK=$N/w7.checks
mkdir -p $N; exec > >(tee -a $N/window7.log) 2>&1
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
mem() {   # tag: the memory picture now
  local p; p=$(pgrep -x strata-host | head -1)
  local rss=$( [ -n "$p" ] && ps -o rss= -p $p | awk '{print int($1/1024)}' )
  say "[$1] MEM engine RSS ${rss:-?} MB, node1 free $(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB, node1 file $(awk '/FilePages/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB, node1 anon $(awk '/AnonPages/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB, LXC swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MB"
  echo "mem_$1=${rss:-0},$(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo)" >> $CHK
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
seqrun() {   # tag: the identical measurement sequence
  probe $1-warm --sizes 2048
  probe $1 --sizes 4096,16384,32768
  cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=3 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1-dec decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"
  mem $1
}
idle_for() {   # minutes: no request finished in the last N minutes and no open :8000 connection
  [ "$(docker logs --since ${1}m strata-ab 2>&1 | grep -c 'done:')" = 0 ] && \
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ]
}
mkcfg() {   # name: write the arm configs from the production test config
  python3 - <<'PY'
import json
S = '/root/strata-ab/configs/'
c = json.load(open(S + 'pf-prod2-test.json'))
c['env'].update({'STRATA_DEQUANT_WIDE': '1', 'STRATA_SPLIT_MTP_BATCH': '1'})
json.dump(c, open(S + 'pf-e-test.json', 'w'), indent=1)
m = json.loads(json.dumps(c)); m['env']['STRATA_ARENA_MMAP'] = '1'; m['args'] += ['--pcie-frac', '0']
json.dump(m, open(S + 'pf-mmap-test.json', 'w'), indent=1)
w = json.loads(json.dumps(c)); w['env']['STRATA_ARENA_MMAP'] = '1'
json.dump(w, open(S + 'pf-mmap-write.json', 'w'), indent=1)
p = json.loads(json.dumps(m)); a = p['args']; a[a.index('--conversation-cache-mib') + 1] = '2048'
json.dump(p, open(S + 'pf-mmap-park-test.json', 'w'), indent=1)
PY
}
[ "${DRY:-0}" = 1 ] && { mkcfg; say "DRY: $IMG; hottest $(( $(hottest) / 1000 )) C; idle10=$(idle_for 10 && echo yes || echo no)"; ls -la $S/configs/pf-mmap-*.json; exit 0; }
for i in $(seq 1 1440); do idle_for 10 && break; [ $i = 1 ] && say "waiting until :8000 has been idle for 10 min"; sleep 10; done
idle_for 10 || { say "production never went idle: no window"; exit 0; }
mkcfg; cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for the memory window"; systemctl stop strata-flashnext; sleep 5; : > $CHK
mem W7-idle
start W7-B $IMG pf-prod2-test.json "" || exit 1; mem W7-B-start
probe W7-B-ref --sizes 8192 --fixed --gen 96
seqrun W7-B
start W7-E $IMG pf-e-test.json "" || exit 1
grep -E "draft layer prompt K/V batched|SPLIT_MTP_BATCH=1 declined" $S/logs/strata-engine.log | tail -1
probe W7-E-ref --sizes 8192 --fixed --gen 96
seqrun W7-E
if [ ! -s $S/data/packs/iq3s-abliterated/experts.bin ]; then
  start W7-Mw $IMG pf-mmap-write.json "" || exit 1
  grep -E "STRATA_ARENA_MMAP" $S/logs/strata-engine.log | tail -2
fi
ls -la $S/data/packs/iq3s-abliterated/experts.bin 2>&1 | tail -1
start W7-M $IMG pf-mmap-test.json "" || exit 1
grep -E "mapped read-only|handed back|ARENA_MMAP" $S/logs/strata-engine.log | tail -3
mem W7-M-start; seqrun W7-M
start W7-MP $IMG pf-mmap-park-test.json "" || exit 1
mem W7-MP-start
cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W7-MP --tokens 12000 --convs 2 --rounds 3; rc=$?; trip $rc "switch test"
cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W7-MP3 --tokens 8000 --convs 3 --rounds 2; rc=$?; trip $rc "switch test 3"
mem W7-MP-after
probe W7-MP-after --sizes 16384
python3 $B/pf_decide7.py pick | tee $N/w7.pick
CAND=$(sed -n 's/^CAND=//p' $N/w7.pick)
if [ -n "$CAND" ] && [ "$CAND" != none ]; then
  [ "$CAND" = pf-mmap-park-test.json ] || { start W7-C $IMG $CAND "" || exit 1; }
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W7-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W7-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W7-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W7-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W7.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W7.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W7-C-agent); trip 0 agent
fi
cp $S/logs/strata-engine.log $N/engine-W7.log
python3 $B/pf_decide7.py validate "${CAND:-none}" | tee $N/w7.decision
if grep -q "^DEPLOY=yes" $N/w7.decision; then
  python3 - "$CAND" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c['expert_profile_save'] = '/data/expert-profile-learned.bin'
json.dump(c, open(S + 'flashnext-0212-prod3.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod3.json#" -e "s#^IMAGE=.*#IMAGE=$IMG#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW7_DONE"
