#!/bin/bash
# pf_window12.sh - 2026-11-09 evening: the k7 image - trim v2 and batched expert copies - against production.
#   0. h2d_batch (k7/h2d_batch.hip, ~2 min): if 2D copies of 8 adjacent blobs do not move >= 15 % more bytes than single
#      copies with both cards copying, the batch arm is dropped (TX = T, without STRATA_PREFILL_COPY_BATCH)
#   P0 : production as it runs (k6 + prod5, parking 0)
#   B  : k7 + prod5 + STRATA_PREFILL_COPY_BATCH=8
#   TB : B + STRATA_ARENA_TRIM=3600,2850 (+ STRATA_ARENA_LOCK=0, GPU_PINNED_MIN_XFER_SIZE=1000000): trim v2 - the adaptive
#        tier keeps the handed-back experts in VRAM, a re-read one is registered again, the prompt ring keeps 384 slots
#   rounds P0, B, TB, P0, B, TB: warm + cold reads 4k/16k/32k/48k; decode (REPS=3) in each arm's second round
#   then pf_decide12.py: the trim candidate gets a parking test (--conversation-cache-mib 4096: two switch tests); the final
#   candidate: needles + smoke + agent -> production (prod6)
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w12-$TS; CHK=$N/w12.checks
K7=${K7:-strata-gfx906:0.1.58-0212-k7}
mkdir -p $N; exec > >(tee -a $N/window12.log) 2>&1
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
json.dump(c, open(S + 'pf12-p0.json', 'w'), indent=1)
b = json.loads(json.dumps(c)); b['env']['STRATA_PREFILL_COPY_BATCH'] = '8'
json.dump(b, open(S + 'pf12-b.json', 'w'), indent=1)
tb = json.loads(json.dumps(b))
tb['env'].update({'STRATA_ARENA_TRIM': '3600,2850', 'STRATA_ARENA_LOCK': '0', 'GPU_PINNED_MIN_XFER_SIZE': '1000000'})
json.dump(tb, open(S + 'pf12-tb.json', 'w'), indent=1)
t = json.loads(json.dumps(tb)); t['env'].pop('STRATA_PREFILL_COPY_BATCH')
json.dump(t, open(S + 'pf12-t.json', 'w'), indent=1)
for n, x in (('pf12-tbp.json', tb), ('pf12-tp.json', t)):
    p = json.loads(json.dumps(x)); a = p['args']; a[a.index('--conversation-cache-mib') + 1] = '4096'
    json.dump(p, open(S + n, 'w'), indent=1)
PY2
}
trimlog() { grep -E "STRATA_ARENA_TRIM|registered again|read again|slot ring|COPY_BATCH" $S/logs/strata-engine.log | tail -6; }
[ "${DRY:-0}" = 1 ] && { mkcfg; say "DRY: P0 = $PIMG $PCFG; K7 = $K7; idle10=$(idle_for 10 && echo yes || echo no)"; docker image inspect $K7 >/dev/null 2>&1 && echo "k7 image present" || echo "k7 image MISSING"; ls /root/strata-ab/data/packs/iq3s-abliterated/ | grep -c experts.bin; exit 0; }
docker image inspect $K7 >/dev/null 2>&1 || { say "no $K7 image"; exit 1; }
[ -e $S/data/packs/iq3s-abliterated/experts.bin ] && { say "experts.bin is in the pack: the trim needs the GGUF-native arena - remove it first"; exit 1; }
for i in $(seq 1 1440); do idle_for 10 && break; [ $i = 1 ] && say "waiting until :8000 has been idle for 10 min"; sleep 10; done
idle_for 10 || { say "production never went idle: no window"; exit 0; }
mkcfg; cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 12 (P0 = $PIMG $PCFG)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
cool 50
$SR -l 80 -- docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 -v $S/k7:/w $K7 /w/h2d_batch 2>&1 | tee $N/h2d_batch-W12.txt | grep -E "GB/s|GPUs"
trip 0 h2d_batch
DO_B=$(python3 - $N/h2d_batch-W12.txt <<'PY2'
import re, sys
t = open(sys.argv[1]).read()
def both(k, m):
    x = re.search(rf"k=\s*{k} {m}\s.*?= *([\d.]+) GB/s", t)
    return float(x.group(1)) if x else 0.0
s1, b8 = both(1, "sep"), both(8, "2d")
print(1 if s1 > 0 and b8 >= 1.15 * s1 else 0)
print(f"both cards: single copies {s1} GB/s, 2D batches of 8 {b8} GB/s", file=sys.stderr)
PY2
)
say "batch arm: $([ "$DO_B" = 1 ] && echo run || echo dropped)"
if [ "$DO_B" = 1 ]; then TX=TB; TXC=pf12-tb.json; else TX=T; TXC=pf12-t.json; fi
round W12-P0 1 $PIMG pf12-p0.json
[ "$DO_B" = 1 ] && { round W12-B 1 $K7 pf12-b.json; trimlog; }
round W12-$TX 1 $K7 $TXC; trimlog
round W12-P0 2 $PIMG pf12-p0.json dec
[ "$DO_B" = 1 ] && round W12-B 2 $K7 pf12-b.json dec
round W12-$TX 2 $K7 $TXC dec; trimlog
python3 $B/pf_decide12.py pick | tee $N/w12.pick
CAND=$(sed -n 's/^CAND=//p' $N/w12.pick)
if [ "$CAND" = pf12-tb.json ] || [ "$CAND" = pf12-t.json ]; then
  CP=${CAND%.json}p.json
  start W12-CP $K7 $CP "" || exit 1
  mem W12-CP-start
  cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W12-CP --tokens 12000 --convs 2 --rounds 3; rc=$?; trip $rc "switch test"
  cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W12-CP3 --tokens 8000 --convs 3 --rounds 2; rc=$?; trip $rc "switch test 3"
  mem W12-CP-after; trimlog
  python3 $B/pf_decide12.py parking | tee -a $N/w12.pick
  if grep -q "^PARKING=ok" $N/w12.pick; then CAND=$CP; else start W12-Cb $K7 $CAND "" || exit 1; fi
elif [ "$CAND" = pf12-b.json ]; then
  start W12-Cb $K7 $CAND "" || exit 1
fi
if [ -n "$CAND" ] && [ "$CAND" != none ]; then
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W12-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W12-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W12-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W12-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W12.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W12.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W12-C-agent); trip 0 agent
  mem W12-C-final; trimlog
fi
cp $S/logs/strata-engine.log $N/engine-W12.log
python3 $B/pf_decide12.py validate "${CAND:-none}" | tee $N/w12.decision
if grep -q "^DEPLOY=yes" $N/w12.decision; then
  python3 - "$PCFG" "$CAND" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[2])); prod = json.load(open(S + sys.argv[1]))
if 'expert_profile_save' in prod: c['expert_profile_save'] = prod['expert_profile_save']
json.dump(c, open(S + 'flashnext-0212-prod6.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod6.json#" -e "s#^IMAGE=.*#IMAGE=$K7#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
say "WINDOW12_DONE"
