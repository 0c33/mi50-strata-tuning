#!/bin/bash
# pf_window10b.sh - 2026-11-09: window 10 again, C with STRATA_PREFILL_RING=384.  (was: the confirmation round, with repeats (window 8's single reads swung up to 18 % at 16k).
#   P0 : production as it runs (IMAGE/CFG of /etc/default/strata-flashnext, minus the profile save key)
#   C  : k6 + STRATA_DEQUANT_WIDE=1 + STRATA_SPLIT_MTP_BATCH=1 (window 7's E) + STRATA_GFX906_PATTN=4 + STRATA_PF_SMALLN=1 +
#        STRATA_GDN_REC_BOUND=2 (window 8's long-read signals) + STRATA_ARENA_TRIM=3600,2850 (+ ARENA_LOCK=0,
#        GPU_PINNED_MIN_XFER_SIZE=1000000) - parking off, as P0
#   rounds P0, C, P0, C: warm + cold reads 4k/16k/32k/48k each; decode (REPS=3) in each arm's second round; memory after
#   CP : C + --conversation-cache-mib 2048: conversation switching, then needles + smoke + agent
# Switch rule (pf_decide10.py): C/P0 geomean over the 4 sizes (each the mean of 2 rounds) >= 1.03 with no size < 0.95,
# decode >= 95 %, node 1 >= 6 GB free after C's runs, CP's switches reuse >= 90 %, every quality check passes -> production = CP.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w10b-$TS; CHK=$N/w10b.checks
K6=${K6:-strata-gfx906:0.1.58-0212-k6}
mkdir -p $N; exec > >(tee -a $N/window10b.log) 2>&1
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
mkcfg() {
  python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
a = c['args']; a[a.index('--conversation-cache-mib') + 1] = '0'
json.dump(c, open(S + 'pf10b-p0.json', 'w'), indent=1)
t = json.loads(json.dumps(c))
t['env'].update({'STRATA_DEQUANT_WIDE': '1', 'STRATA_SPLIT_MTP_BATCH': '1', 'STRATA_GFX906_PATTN': '4', 'STRATA_PF_SMALLN': '1',
                 'STRATA_GDN_REC_BOUND': '2', 'STRATA_ARENA_TRIM': '3600,2850', 'STRATA_ARENA_LOCK': '0',
                 'GPU_PINNED_MIN_XFER_SIZE': '1000000', 'STRATA_PREFILL_RING': '384'})
json.dump(t, open(S + 'pf10b-c.json', 'w'), indent=1)
p = json.loads(json.dumps(t)); a = p['args']; a[a.index('--conversation-cache-mib') + 1] = '2048'
json.dump(p, open(S + 'pf10b-cp.json', 'w'), indent=1)
PY2
}
K6=${K6:-strata-gfx906:0.1.58-0212-k6}
[ "${DRY:-0}" = 1 ] && { mkcfg; say "DRY: P0 = $PIMG $PCFG; K6 = $K6; idle10=$(idle_for 10 && echo yes || echo no)"; docker image inspect $K6 >/dev/null 2>&1 && echo "k6 image present" || echo "k6 image MISSING"; ls /root/strata-ab/data/packs/iq3s-abliterated/ | grep -c experts.bin; exit 0; }
docker image inspect $K6 >/dev/null 2>&1 || { say "no $K6 image"; exit 1; }
[ -e $S/data/packs/iq3s-abliterated/experts.bin ] && { say "experts.bin is in the pack: the trim needs the GGUF-native arena - remove it first"; exit 1; }
# window 10b continues window 10 (stopped after round 1: C's ring fell to 96 slots, the trim lowering the pinned share):
# production is already stopped
systemctl is-active --quiet strata-flashnext && { say "production is running: this continuation expects it stopped"; exit 1; }
mkcfg; cp -p $DEF $DEF_BAK; trap finish EXIT
say "window 10b (production stopped since 14:54; P0 = $PIMG $PCFG; C + STRATA_PREFILL_RING=384)"; : > $CHK
round W10b-P0 1 $PIMG pf10b-p0.json
round W10b-C 1 $K6 pf10b-c.json
grep -E "STRATA_ARENA_TRIM|handed back" $S/logs/strata-engine.log | tail -4
round W10b-P0 2 $PIMG pf10b-p0.json dec
round W10b-C 2 $K6 pf10b-c.json dec
grep -E "STRATA_ARENA_TRIM|handed back|read again" $S/logs/strata-engine.log | tail -4
start W10b-CP $K6 pf10b-cp.json "" || exit 1
mem W10b-CP-start
cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W10b-CP --tokens 12000 --convs 2 --rounds 3; rc=$?; trip $rc "switch test"
cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W10b-CP3 --tokens 8000 --convs 3 --rounds 2; rc=$?; trip $rc "switch test 3"
mem W10b-CP-after
WTAG=W10b python3 $B/pf_decide10.py pick | tee $N/w10b.pick
if grep -q "^CAND=pf10b-cp.json" $N/w10b.pick; then
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W10b-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W10b-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W10b-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W10b-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W10.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W10.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W10b-C-agent); trip 0 agent
fi
grep -E "STRATA_ARENA_TRIM|read again" $S/logs/strata-engine.log | tail -3
cp $S/logs/strata-engine.log $N/engine-W10.log
WTAG=W10b python3 $B/pf_decide10.py validate | tee $N/w10b.decision
if grep -q "^DEPLOY=yes" $N/w10b.decision; then
  python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + 'pf10b-cp.json')); prod = json.load(open(S + sys.argv[1]))
if 'expert_profile_save' in prod: c['expert_profile_save'] = prod['expert_profile_save']
json.dump(c, open(S + 'flashnext-0212-prod5.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod5.json#" -e "s#^IMAGE=.*#IMAGE=$K6#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW10B_DONE"
