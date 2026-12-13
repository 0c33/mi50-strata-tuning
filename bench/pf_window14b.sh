#!/bin/bash
# pf_window14.sh - 2026-11-10: the layer split for prompts.  STRATA_PREFILL_TIMING on production (split 27, window 13):
# card 0's 27 layers take 58.1 s of GPU time in a 32k read, card 1's 21 layers 43.6 s - the second card waits a quarter
# of the read.  Per layer both cost the same (2.15 / 2.08 s), so 24 : 24 balances them.
#   S27 : production's image and config (parking off for the timed arms)
#   S25 : "layer_split": "25", STRATA_ARENA_TRIM=3700,2700 (the trim counts follow each card's never-lent slots)
#   S24 : "layer_split": "24", STRATA_ARENA_TRIM=3750,2650
#   rounds S27, S25, S24, S27, S25, S24: warm + cold reads 4k/16k/32k/48k; decode (REPS=3) in each arm's second round
#   pf_decide14.py: the winner gets parking back (4096 MiB: switch tests), then needles + smoke + agent -> production (prod7)
# Phase 2 (only if k8/gcn_tile_test passed in step 0 and the k8 image exists): the new expert kernel in the engine, on
# whatever phase 1 left as production (parking off for the timed arms):
#   P8 : image k8, the kernel off (the same code path as k7)      G : image k8 + STRATA_GCN_TILE=1
#   rounds P8, G, P8 (decode), G (decode); G qualifies with prefill >= 103 %, no size < 97 %, decode >= 97 %
#   then G with parking: needles + smoke + agent -> production (prod8, image k8)
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1110; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261110.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w14-$TS; CHK=$N/w14.checks
mkdir -p $N; exec > >(tee -a $N/window14.log) 2>&1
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
json.dump(c, open(S + 'pf14-s27.json', 'w'), indent=1)
for split, trim in (('25', '3700,2700'), ('24', '3750,2650')):
    x = json.loads(json.dumps(c)); x['layer_split'] = split; x['env']['STRATA_ARENA_TRIM'] = trim
    json.dump(x, open(S + f'pf14-s{split}.json', 'w'), indent=1)
    p = json.loads(json.dumps(x)); a = p['args']; a[a.index('--conversation-cache-mib') + 1] = '4096'
    json.dump(p, open(S + f'pf14-s{split}p.json', 'w'), indent=1)
PY2
}
facts() { grep -E "layer split: CUDA1 runs|expert cache [0-9]+ slots|borrows|handed back to the OS|MiB of VRAM free with" $S/logs/strata-engine.log | tail -7 | cut -c1-230; }
up_for() { local t; t=$(docker inspect -f '{{.State.StartedAt}}' strata-ab 2>/dev/null) || return 1; [ $(( $(date +%s) - $(date -d "$t" +%s) )) -ge $1 ]; }
[ "${DRY:-0}" = 1 ] && { mkcfg; say "DRY: P = $PIMG $PCFG; idle10=$(idle_for 10 && echo yes || echo no)"; python3 -c "
import json
for n in ('s27','s25','s24','s25p','s24p'):
    c=json.load(open('/root/strata-ab/configs/pf14-'+n+'.json')); a=c['args']
    print(n, c['layer_split'], c['env'].get('STRATA_ARENA_TRIM'), a[a.index('--conversation-cache-mib')+1])"; exit 0; }
[ -e $S/data/packs/iq3s-abliterated/experts.bin ] && { say "experts.bin is in the pack: the trim needs the GGUF-native arena - remove it first"; exit 1; }
for i in $(seq 1 2880); do idle_for 10 && up_for 600 && break; [ $i = 1 ] && say "waiting until :8000 has been up and idle for 10 min"; sleep 10; done
idle_for 10 && up_for 600 || { say "production never went idle: no window"; exit 0; }
mkcfg; cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 14 (P = $PIMG $PCFG)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
# step 0 (2 min, the cards are free): the new expert kernel against the host reference, every block shape
if [ -x $S/k8/gcn_tile_test ]; then cool 50; for GA in "0 160 16 0 0" "0 160 16 1 0" "0 626 16 1 128" "0 40 16 1 0"; do
  $SR -l 80 -- docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 -v $S/k8:/w $PIMG /w/gcn_tile_test $GA 2>&1 | tee -a $N/gcn_tile-W14.txt | grep -E "TOPS|ALL OK|FAILED|experts per launch"; trip 0 gcn_tile_test
done; fi
for R in 1 2; do
  for A in 27 25 24; do
    if [ $R = 1 ]; then round W14-S$A 1 $PIMG pf14-s$A.json; facts; else round W14-S$A 2 $PIMG pf14-s$A.json dec; fi
  done
done
python3 $B/pf_decide14.py pick | tee $N/w14.pick
CAND=$(sed -n 's/^CAND=//p' $N/w14.pick)
if [ -n "$CAND" ] && [ "$CAND" != none ]; then
  CP=${CAND%.json}p.json
  start W14-CP $PIMG $CP "" || exit 1
  mem W14-CP-start; facts
  cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W14-CP --tokens 12000 --convs 2 --rounds 3 --out $S/results/pk-20261110.jsonl; rc=$?; trip $rc "switch test"
  cool 50; $SR -l 80 -- python3 $B/pk_switch.py $U $M W14-CP3 --tokens 8000 --convs 3 --rounds 2 --out $S/results/pk-20261110.jsonl; rc=$?; trip $rc "switch test 3"
  mem W14-CP-after
  python3 $B/pf_decide14.py parking $CP | tee -a $N/w14.pick
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W14-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W14-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W14-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W14-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W14.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W14.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W14-C-agent); trip 0 agent
  mem W14-C-final
fi
cp $S/logs/strata-engine.log $N/engine-W14.log
python3 $B/pf_decide14.py validate "${CAND:-none}" | tee $N/w14.decision
if grep -q "^DEPLOY=yes" $N/w14.decision; then
  python3 - "$PCFG" "${CAND%.json}p.json" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[2])); prod = json.load(open(S + sys.argv[1]))
if 'expert_profile_save' in prod: c['expert_profile_save'] = prod['expert_profile_save']
json.dump(c, open(S + 'flashnext-0212-prod7.json', 'w'), indent=1)
PY2
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod7.json#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
else say "keeping the current production config"; fi
# ---------------------------------------------------------------- phase 2: gcn_tile in the engine
K8=${K8:-strata-gfx906:0.1.58-0212-k8}
GOK=$(grep -c "^ALL OK" $N/gcn_tile-W14.txt 2>/dev/null); GBAD=$(grep -c "FAILED\|MISMATCH" $N/gcn_tile-W14.txt 2>/dev/null)
if docker image inspect $K8 >/dev/null 2>&1 && [ "${GOK:-0}" -ge 4 ] && [ "${GBAD:-1}" = 0 ]; then
  BCFG=$(sed -n 's/^CFG=//p' $DEF)
  python3 - "$BCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
a = c['args']; park = a[a.index('--conversation-cache-mib') + 1]; a[a.index('--conversation-cache-mib') + 1] = '0'
json.dump(c, open(S + 'pf14-p8.json', 'w'), indent=1)
g = json.loads(json.dumps(c)); g['env']['STRATA_GCN_TILE'] = '1'
json.dump(g, open(S + 'pf14-g.json', 'w'), indent=1)
gp = json.loads(json.dumps(g)); a = gp['args']; a[a.index('--conversation-cache-mib') + 1] = park
json.dump(gp, open(S + 'pf14-gp.json', 'w'), indent=1)
PY2
  say "phase 2: gcn_tile on $K8 against the same image without it (base $BCFG)"
  : > $CHK.g
  round W14-P8 1 $K8 pf14-p8.json
  round W14-G 1 $K8 pf14-g.json
  grep -E "STRATA_GCN_TILE" $S/logs/strata-engine.log | tail -6 | cut -c1-200
  round W14-P8 2 $K8 pf14-p8.json dec
  round W14-G 2 $K8 pf14-g.json dec
  python3 $B/pf_decide14.py gpick | tee $N/w14.gpick
  if grep -q "^GCAND=yes" $N/w14.gpick; then
    start W14-GP $K8 pf14-gp.json "" || exit 1
    cd $B
    cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W14g-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK.g; say "G needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W14g-04.txt)"
    cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W14g-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK.g; say "G needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W14g-07.txt)"
    cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W14g.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK.g; say "G smoke rc=$rc: $(tail -2 $N/smoke-W14g.txt | head -1)"
    cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W14-G-agent); trip 0 agent
    cp $S/logs/strata-engine.log $N/engine-W14g.log
    python3 $B/pf_decide14.py gvalidate | tee $N/w14.gdecision
    if grep -q "^GDEPLOY=yes" $N/w14.gdecision; then
      python3 - "$BCFG" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c['env']['STRATA_GCN_TILE'] = '1'
json.dump(c, open(S + 'flashnext-0212-prod8.json', 'w'), indent=1)
PY2
      sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod8.json#" -e "s#^IMAGE=.*#IMAGE=$K8#" $DEF; SWITCHED=1
      say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
    else say "the new kernel is not deployed"; fi
  else say "the new kernel does not qualify: not deployed"; fi
else
  say "phase 2 skipped (k8 image or a clean gcn_tile_test missing: $GOK runs ALL OK, $GBAD bad lines)"
fi
say "WINDOW14_DONE"
