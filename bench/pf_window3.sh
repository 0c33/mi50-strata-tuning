#!/bin/bash
# pf_window3.sh - 2026-11-08 window 3 (user: GPU windows as needed today): (1) K1 standalone attention test (fp64
# reference + timing), (2) controlled decode A/B: production config vs the W2 candidate, each: fresh decode, then heavy
# prefill + parks, then decode again, with NUMA node 1 memory logged.  Production config is NOT changed; it is restarted
# at the end.  A watchdog trip stops everything and leaves the cards alone.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1108; SR=/root/gfx-build/gpu-tune/safe-run.sh
IMG=strata-gfx906:0.1.58-0212; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261108.jsonl
mkdir -p $N; exec > >(tee -a $N/window3.log) 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
hottest() { cat /sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input | sort -n | tail -1; }
cool() { while [ "$(hottest)" -ge "${1:-50}000" ]; do sleep 5; done; }
mem() { say "mem: node1 $(awk '/MemFree|Inactive\(file\)/{printf "%s %d MB  ", $3, $4/1024}' /sys/devices/system/node/node1/meminfo) swap-in $(awk '/pswpin/{print $2}' /proc/vmstat) $(free -m | awk '/Swap/{print "swap used "$3" MB"}')"; }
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
start() {   # tag cfg extra-docker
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
dec() { cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M $1 decode 4096 codegen codeedit >/dev/null; local rc=$?; trip $rc "decode $1"; mem; }

[ "${DRY:-0}" = 1 ] && { say "DRY: hottest $(( $(hottest) / 1000 )) C"; mem; ls -la $S/k1/k1_test; exit 0; }
for i in $(seq 1 120); do [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5; done
trap finish EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5; mem
# ---- (1) K1 standalone: both precision modes, page 64 and 256 ----
cool 50
for ps in 64 256; do
  $SR -l 80 -- docker run --rm --name k1test --label gfxjob=1 --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
    -v $S/k1:/k1:ro --entrypoint /k1/k1_test $IMG 2048 2048 32768 $ps 1.5 5; rc=$?; trip $rc "k1 test page $ps"
done
# ---- (2) decode A/B: fresh, after heavy prefill + parks ----
for arm in prod:n0212-agent.json cand:flashnext-0212-pf.json; do
  tag=${arm%%:*}; cfg=${arm#*:}
  start W3-$tag $cfg "" || exit 1
  probe W3-$tag-warm --sizes 2048
  dec W3-$tag-fresh
  probe W3-$tag-load --sizes 16384,4096,32768,4096
  dec W3-$tag-after
done
cp $S/logs/strata-engine.log $N/engine-W3.log
say "WINDOW3_DONE"
