#!/bin/bash
# pf_window4.sh - 2026-11-08 window 4 (user: GPU windows as needed today): K1 v2 standalone test, then the K1 image
# in the engine: FP16 prompt path with K1 off vs on (same image, same reads), K1 numerics (fixed 8k prompt, 96 greedy
# tokens), 32k needles and smoke with K1 on.  Production config unchanged; restarted at the end.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1108; SR=/root/gfx-build/gpu-tune/safe-run.sh
IMG=strata-gfx906:0.1.58-0212-k1; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261108.jsonl
mkdir -p $N; exec > >(tee -a $N/window4.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
SRLOG=/root/gfx-build/gpu-tune/safe-run.log; SR0=$(wc -l < $SRLOG); INCIDENT=0
trip() { if [ "$1" = 5 ] || [ "$1" = 6 ] || tail -n +$((SR0 + 1)) $SRLOG | grep -q "TRIP:"; then
  INCIDENT=1; say "WATCHDOG TRIP (rc=$1) during $2"; tail -n +$((SR0 + 1)) $SRLOG | grep TRIP: | tail -3; exit 9; fi; }
finish() {
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null
  if [ $INCIDENT = 1 ]; then say "STOPPED after a watchdog incident: production DOWN on purpose. Check the cards, then: systemctl start strata-flashnext"; return; fi
  systemctl start strata-flashnext
  for i in $(seq 1 60); do curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && break; sleep 5; done
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 (config unchanged)" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3; cool 50
  tmux new-session -d -s strata "IMAGE=$IMG CFG=$2 EXTRA_DOCKER='$3' $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3)"
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
[ "${DRY:-0}" = 1 ] && { say "DRY: hottest $(( $(hottest) / 1000 )) C"; docker image inspect $IMG --format '{{.Id}}' | cut -c1-19; exit 0; }
for i in $(seq 1 120); do [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5; done
trap 'kill $VMS 2>/dev/null; finish' EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5
( while true; do echo "$(date -u +%H:%M:%S) $(vmstat 1 2 | tail -1) node1free=$(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo)MB"; sleep 2; done ) > $N/vmstat-W4.log 2>&1 &
VMS=$!
cool 50
$SR -l 80 -- docker run --rm --name k1test --label gfxjob=1 --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
  -v $S/k1:/k1:ro --entrypoint /k1/k1_test2 strata-gfx906:0.1.58-0212 2048 2048 32768 64 1.5 5; rc=$?; trip $rc "k1 test2"
T="-e STRATA_PREFILL_TIMING=1 -e STRATA_HIP_PROMPT_F16=1"
for arm in off:0 on:${K1_MODE:-1}; do
  tag=${arm%%:*}; m=${arm#*:}
  start W4-$tag pf-nopark-test.json "$T -e STRATA_GFX906_PATTN=$m" || exit 1
  grep -h "K1 on" $S/logs/strata-engine.log | tail -1
  probe W4-$tag-warm --sizes 2048
  probe W4-$tag --sizes 4096,16384,32768
  probe W4-$tag-ref --sizes 8192 --fixed --gen 96
  if [ $tag = off ]; then   # does a decode run make the next read slower (W3: 16k at 202 vs 297 tok/s)?
    cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M W4-off-dec decode 4096 codegen codeedit >/dev/null; rc=$?; trip $rc decode
    probe W4-off-afterdec --sizes 16384
  fi
done
# ---- W4-mem: parking off + --resident-experts (RAM holds only the experts the GPUs do not), FP16 + K1 ----
start W4-mem flashnext-0212-nopark-resident.json "$T -e STRATA_GFX906_PATTN=${K1_MODE:-1}" || exit 1
say "W4-mem engine RSS $(ps -o rss= -p $(pgrep -f strata-host | head -1) | awk '{print int($1/1024)}') MB, node1 free $(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB"
grep -hE "resident|RAM copy|experts loaded|mapped" $S/logs/strata-engine.log | tail -4
probe W4-mem-warm --sizes 2048
probe W4-mem --sizes 4096,16384,32768
cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M W4-mem-dec decode 4096 codegen codeedit >/dev/null; rc=$?; trip $rc decode
say "W4-mem after decode: engine RSS $(ps -o rss= -p $(pgrep -f strata-host | head -1) | awk '{print int($1/1024)}') MB, node1 free $(awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo) MB"
probe W4-mem-afterdec --sizes 16384
# ---- K1 quality on the K1 arm's settings (the mem arm is the one running now: same K1 + FP16) ----
cd $B
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.4 > $N/needle-W4-04.txt 2>&1; rc=$?; trip $rc needle; say "K1 needle 0.4 rc=$rc: $(grep -m1 needle $N/needle-W4-04.txt)"
cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.7 > $N/needle-W4-07.txt 2>&1; rc=$?; trip $rc needle; say "K1 needle 0.7 rc=$rc: $(grep -m1 needle $N/needle-W4-07.txt)"
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-W4.txt 2>&1; rc=$?; trip $rc smoke; say "K1 smoke rc=$rc: $(tail -2 $N/smoke-W4.txt | head -1)"
cp $S/logs/strata-engine.log $N/engine-W4.log
say "WINDOW4_DONE"
