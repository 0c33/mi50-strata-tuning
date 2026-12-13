#!/bin/bash
# pf_window8.sh - 2026-11-09: the k5 image's changes one at a time against today's production, same window:
#   P  : production (IMAGE/CFG from /etc/default/strata-flashnext, minus the profile save key) + window 7's E switches
#        (STRATA_DEQUANT_WIDE=1, STRATA_SPLIT_MTP_BATCH=1: 4k +5 %, 16k +14 %, 32k -1 %, decode 103 % in window 7) - ref, reads, decode
#   then a greedy chain on the k5 image, each change on top of the best so far, kept at >= 101 % (32k+48k geomean):
#   g  STRATA_GDN_REC_BOUND=2 (GDN recurrence at 128 VGPRs, 34 spilled)  g8 STRATA_GDN_REC_RG8=1 (8 row groups, FP32-level)
#   g4 STRATA_GFX906_PATTN=4 (K1 two blocks/CU)
#   gt STRATA_PREFILL_EDGE=0,2048 (small last chunk)  gh STRATA_PREFILL_EDGE=2048,0 (small first chunk)
#   gs STRATA_PF_SMALLN=1 (HC inject / shared gate in one pass)  ga STRATA_ARENA_THP=1 (only if huge pages copy >= 20 % faster)
# Reads 16k / 32k / 48k (the edges matter from 2 chunks up).  The best arm by the 32k+48k geomean then gets decode
# (same sequence as P), needles, smoke, agent; switch rule (pf_decide8.py): every check passes, decode >= 95 % of P,
# prefill >= 103 % of P, the 8k greedy reference identical to P's.  Last: one rocprof-traced 32k read of the result.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
DEF=/etc/default/strata-flashnext; TS=$(date -u +%Y%m%d-%H%M); DEF_BAK=$N/strata-flashnext.default.bak-w8-$TS; CHK=$N/w8.checks
K5=${K5:-strata-gfx906:0.1.58-0212-k5}
mkdir -p $N; exec > >(tee -a $N/window8.log) 2>&1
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
mkcfg() {   # test copies of production's config: P (as is), and the env variants
  python3 - "$PCFG" <<'PY'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c.pop('expert_profile_save', None)
# window 7's E (qualified on speed, its quality checks were lost to a service restart): the two env switches join P
c['env'].update({'STRATA_DEQUANT_WIDE': '1', 'STRATA_SPLIT_MTP_BATCH': '1'})
json.dump(c, open(S + 'pf8-p.json', 'w'), indent=1)
for name, env in (('pf8-g4', {'STRATA_GFX906_PATTN': '4'}),):
    d = json.loads(json.dumps(c)); d['env'].update(env); json.dump(d, open(S + name + '.json', 'w'), indent=1)
PY
}
edgecfg() {   # base-config edge -> configs/pf8-<tag>.json
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1])); c['env']['STRATA_PREFILL_EDGE'] = sys.argv[2]
json.dump(c, open(S + 'pf8-' + sys.argv[3] + '.json', 'w'), indent=1)
PY
}
[ "${DRY:-0}" = 1 ] && { mkcfg; say "DRY: P = $PIMG $PCFG; K5 = $K5; hottest $(( $(hottest) / 1000 )) C; idle10=$(idle_for 10 && echo yes || echo no)"; docker image inspect $K5 >/dev/null 2>&1 && echo "k5 image present" || echo "k5 image MISSING"; exit 0; }
docker image inspect $K5 >/dev/null 2>&1 || { say "no $K5 image: build it first (k5/build-k5.sh)"; exit 1; }
for i in $(seq 1 1440); do idle_for 10 && break; [ $i = 1 ] && say "waiting until :8000 has been idle for 10 min"; sleep 10; done
idle_for 10 || { say "production never went idle: no window"; exit 0; }
mkcfg; cp -p $DEF $DEF_BAK; trap finish EXIT
say "stopping production (strata-flashnext) for window 8 (P = $PIMG $PCFG)"; systemctl stop strata-flashnext; sleep 5; : > $CHK
# host->device copy rate by host memory kind (4 KB-page registered / THP registered / hipHostMalloc), no engine loaded
$SR -l 80 -- docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 -v $S/k5:/w $PIMG /w/h2d_bw 2>&1 | tee $N/h2d_bw-W8.txt | grep -E "GB/s|GPUs"
# the GCN MMQ tile-config variants (k5/mmq_variants.sh): 16-expert launches of the pack's formats at 40/160/626 rows
for b in $S/k5/bench/mmq_bench_v*; do [ -x "$b" ] || continue; cool 50
  $SR -l 80 -- docker run --rm --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 -e BENCH_CASES=iq2_s,iq3_xxs,iq3_s,iq4_nl,q2_0 \
     -v $S/k5/bench:/b $PIMG bash -c "cd /src/build-906 && /b/$(basename $b) 40 160 626" > $N/mmq-$(basename $b).txt 2>&1; say "$(basename $b): $(grep -c TOPS $N/mmq-$(basename $b).txt) rows"
done
start W8-P $PIMG pf8-p.json "" || exit 1; reads W8-P; dec W8-P
# greedy forward selection on the k5 image: each change on top of the best so far, kept only if it reads >= 1 % faster
# (32k+48k geomean) with the 8k greedy reference prefix unchanged; the chain starts from P's config on the k5 image
envcfg() {   # base-config new-name KEY=VAL ...: a copy of base with env set
  python3 - "$@" <<'PY2'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1]))
for kv in sys.argv[3:]:
    k, v = kv.split('=', 1); c['env'][k] = v
json.dump(c, open(S + sys.argv[2], 'w'), indent=1)
PY2
}
step() {   # arm-tag KEY=VAL...: run the base + the change, then keep or drop it
  local tag=$1; shift
  envcfg $BCFG pf8-$tag.json "$@"
  start W8-$tag $K5 pf8-$tag.json "" || exit 1; reads W8-$tag
  read BTAG BCFG <<< "$(python3 $B/pf_decide8.py step $BTAG $BCFG W8-$tag pf8-$tag.json)"
  say "after $tag ($*): base $BTAG $BCFG"
}
BTAG=W8-P; BCFG=pf8-p.json
step g STRATA_GDN_REC_BOUND=2
step g8 STRATA_GDN_REC_RG8=1
step g4 STRATA_GFX906_PATTN=4
step gt STRATA_PREFILL_EDGE=0,2048
step gh STRATA_PREFILL_EDGE=2048,0
step gs STRATA_PF_SMALLN=1
THPGAIN=$(python3 - $N/h2d_bw-W8.txt <<'PY2'
import os, re, sys
t = open(sys.argv[1]).read() if os.path.exists(sys.argv[1]) else ''
g = {m.group(1): float(m.group(2)) for m in re.finditer(r'^\s+(\w+)\s+card0\s+([\d.]+) GB/s', t, re.M)}
print(round(g['regthp'] / g['reg4k'], 3) if g.get('reg4k') and g.get('regthp') else 0)
PY2
)
say "copy test: THP / 4 KB pages = $THPGAIN"
python3 -c "import sys; sys.exit(0 if float('$THPGAIN') >= 1.2 else 1)" && step ga STRATA_ARENA_THP=1
echo "CHAIN=$BTAG $BCFG" >> $CHK
python3 $B/pf_decide8.py pick $BTAG $BCFG | tee $N/w8.pick
CAND=$(sed -n 's/^CAND=//p' $N/w8.pick); CTAG=$(sed -n 's/^CTAG=//p' $N/w8.pick)
if [ -n "$CAND" ] && [ "$CAND" != none ]; then
  LAST=$(tac $N/window8.log | grep -m1 -oE "\[W8-[a-z0-9]+\] ready" | grep -oE "W8-[a-z0-9]+")
  [ "$CTAG" = "$LAST" ] || { start W8-C $K5 $CAND "" || exit 1; }
  dec W8-C
  cd $B
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W8-04.txt 2>&1; rc=$?; trip $rc needle; echo "needle_04=$rc" >> $CHK; say "needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W8-04.txt)"
  cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W8-07.txt 2>&1; rc=$?; trip $rc needle; echo "needle_07=$rc" >> $CHK; say "needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W8-07.txt)"
  cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W8.txt 2>&1; rc=$?; trip $rc smoke; echo "smoke=$rc" >> $CHK; say "smoke rc=$rc: $(tail -2 $N/smoke-W8.txt | head -1)"
  cool 45; (cd $S/agent && TIMEOUT=1200 AGENT_IMAGE=opencode-agent:1.19.3 ./run_tasks.sh $U $M W8-C-agent); trip 0 agent
fi
cp $S/logs/strata-engine.log $N/engine-W8.log
python3 $B/pf_decide8.py validate "${CAND:-none}" | tee $N/w8.decision
if grep -q "^DEPLOY=yes" $N/w8.decision; then
  python3 - "$CAND" "$PCFG" <<'PY'
import json, sys
S = '/root/strata-ab/configs/'
c = json.load(open(S + sys.argv[1]))
prod = json.load(open(S + sys.argv[2]))
if 'expert_profile_save' in prod: c['expert_profile_save'] = prod['expert_profile_save']
json.dump(c, open(S + 'flashnext-0212-prod4.json', 'w'), indent=1)
PY
  sed -i -e "s#^CFG=.*#CFG=flashnext-0212-prod4.json#" -e "s#^IMAGE=.*#IMAGE=$K5#" $DEF; SWITCHED=1
  say "switched production: $(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' ') (rollback: cp $DEF_BAK $DEF && systemctl restart strata-flashnext)"
  # one traced 32k read on the new production settings (rocprof attach) for the next profile
  start W8-T $K5 $CAND "--cap-add SYS_PTRACE -e ROCP_TOOL_ATTACH=1" || exit 1
  probe W8-T-warm --sizes 2048
  pid=$(docker exec strata-ab pgrep -x strata-host | head -1); cool 50
  docker exec strata-ab /opt/rocm/bin/rocprofv3 --attach "$pid" --attach-children=false --kernel-trace --memory-copy-trace \
      --attach-duration-msec 150000 --attach-sync-output -d /logs/pf-1109/prof/W8-t32k -o W8-t32k -f csv > $N/prof-W8-t32k.attach.log 2>&1 &
  ap=$!; sleep 10
  timeout 420 $SR -l 80 -- python3 $B/pf_probe.py $U $M W8-T --sizes 32768 --cool 99 --out $OUT; wait $ap
else say "keeping the current production config"; fi
say "WINDOW8_DONE"
