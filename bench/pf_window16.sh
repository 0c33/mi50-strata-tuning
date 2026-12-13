#!/bin/bash
# pf_window16.sh - 2026-11-11: gfx906's own expert kernels in the engine, image k9 (pf_decide16.py has the rule).
#   A : production's config on k9 (MMQ everywhere: what production runs)
#   B : A + STRATA_GCN_SKINNY=1 (launches with <= 24 columns per expert: gcn_skinny, the agent turns' appends) +
#       STRATA_GCN_TILE=1 (mean >= 96 columns per expert: gcn_tile, long cold reads)
#   visits A, B, A, B: ctx_append (a 140k conversation, then appends of 512 / 1500 / 4700 tokens, one round per visit),
#   cold reads 4k/16k/32k/48k; decode (REPS=3) in each arm's second visit.  B qualifies -> parking on, needles + smoke +
#   agent -> production (prod8, image k9).
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1111; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261111.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w16-$TS; CHK=$N/w16.checks
mkdir -p $N; exec > >(tee -a $N/window16.log) 2>&1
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
K9=${K9:-strata-gfx906:0.1.58-0212-k9}
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
[ "${DRY:-0}" = 1 ] && { say "DRY: P = $PIMG $PCFG; K9 $(docker image inspect $K9 >/dev/null 2>&1 && echo present || echo MISSING); idle10=$(idle_for 10 && echo yes || echo no)"; exit 0; }
docker image inspect $K9 >/dev/null 2>&1 || { say "no $K9 image"; exit 1; }
for i in $(seq 1 2880); do idle_for 10 && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for 10 min"; sleep 10; done
idle_for 10 && up_for 600 || { say "production never went idle: no window"; exit 0; }
python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
a = c['args']; park = a[a.index('--conversation-cache-mib') + 1]; a[a.index('--conversation-cache-mib') + 1] = '0'
json.dump(c, open(S + 'pf16-a.json', 'w'), indent=1)
b = json.loads(json.dumps(c)); b['env'].update({'STRATA_GCN_SKINNY': '1', 'STRATA_GCN_TILE': '1'})
json.dump(b, open(S + 'pf16-b.json', 'w'), indent=1)
bp = json.loads(json.dumps(b)); a = bp['args']; a[a.index('--conversation-cache-mib') + 1] = park
json.dump(bp, open(S + 'pf16-bp.json', 'w'), indent=1)
PY2
cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 16 (P = $PIMG $PCFG; arms on $K9)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
visit() {   # arm round
  start W16-$1-r$2 $K9 pf16-$(echo $1 | tr A-Z a-z).json "" || exit 1
  grep -E "STRATA_GCN_(SKINNY|TILE)" $S/logs/strata-engine.log | tail -4 | cut -c1-200
  cool 50
  $SR -l 80 -- python3 $B/ctx_append.py $U $M W16-$1 --ctx 140000 --sizes 512,1500,4700 --pipes default --rounds 1 \
      --out $S/results/ctx-20261111.jsonl; rc=$?; trip $rc "ctx_append $1"
  probe W16-$1-r$2-warm --sizes 2048
  probe W16-$1 --sizes 4096,16384,32768,49152
  [ $2 = 2 ] && dec W16-$1
  grep -E "STRATA_GCN_(SKINNY|TILE)" $S/logs/strata-engine.log | tail -4 | cut -c1-200
  mem W16-$1-r$2
}
visit A 1; visit B 1; visit A 2; visit B 2
python3 $B/pf_decide16.py pick | tee $N/w16.pick
CAND=$(sed -n 's/^CAND=//p' $N/w16.pick)
if [ "$CAND" = pf16-b.json ]; then
  start W16-BP $K9 pf16-bp.json "" || exit 1
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W16-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W16-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W16-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W16-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W16.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W16.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W16-B-agent); trip 0 agent
  mem W16-BP-final
fi
cp $S/logs/strata-engine.log $N/engine-W16.log
python3 $B/pf_decide16.py validate | tee $N/w16.decision
if [ "$CAND" = pf16-b.json ] && grep -q "^DEPLOY=yes" $N/w16.decision; then
  python3 - "$PCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + 'pf16-bp.json')); prod = json.load(open(S + sys.argv[1]))
if 'expert_profile_save' in prod: c['expert_profile_save'] = prod['expert_profile_save']
json.dump(c, open(S + 'flashnext-0212-prod8.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod8.json#" -e "s#^IMAGE=.*#IMAGE=$K9#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW16_DONE"
