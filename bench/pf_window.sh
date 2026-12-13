#!/bin/bash
# pf_window.sh - 2026-11-08 prefill window (user OK'd ~90 min of :8000 downtime): P1 profile + pipe sweep on the production
# config, P2 FP16 prompt GEMMs (+ numerics, needle, smoke), P3 a 24/24 layer split; then production back (config untouched).
# A watchdog trip (rc 5/6 or a new TRIP line) stops everything and leaves the cards alone (gpu-thermal-safety).
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1108; SR=/root/gfx-build/gpu-tune/safe-run.sh
IMG=strata-gfx906:0.1.58-0212; M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261108.jsonl
mkdir -p $N; exec > >(tee -a $N/window.log) 2>&1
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
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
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
saveeng() { cp $S/logs/strata-engine.log $N/engine-$1.log; }

[ "${DRY:-0}" = 1 ] && { say "DRY: scripts present, hottest $(( $(hottest) / 1000 )) C"; exit 0; }
for i in $(seq 1 120); do [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ] && break; [ $i = 1 ] && say "waiting for :8000 to go idle"; sleep 5; done
trap finish EXIT
say "stopping production (strata-flashnext)"; systemctl stop strata-flashnext; sleep 5

# ---- P1: production config, phase timing, then the cross-card pipeline chunking ----
T="-e STRATA_PREFILL_TIMING=1"
start P1-base n0212-agent.json "$T" || exit 1
probe P1-warm --sizes 2048
probe P1-base --sizes 4096,16384,32768
probe P1-pipe --sizes 4096,16384 --pipe 1,512,1024,2048
probe P1-ref --sizes 8192 --fixed --gen 96
saveeng P1-base
# ---- P2: FP16 prompt GEMMs (not bit-identical: numerics + needle + smoke) ----
start P2-f16 n0212-agent.json "$T -e STRATA_HIP_PROMPT_F16=1" || exit 1
probe P2-warm --sizes 2048
probe P2-f16 --sizes 4096,16384,32768
probe P2-ref --sizes 8192 --fixed --gen 96
cd $B; cool 50; ABORT_C=76 $SR -l 80 -- python3 needle.py $U $M 32768 0.5 > $N/needle-P2.txt 2>&1; rc=$?; trip $rc needle; say "P2 needle rc=$rc: $(tail -1 $N/needle-P2.txt)"
cool 50; URL=$U MODEL=$M $SR -l 80 -- python3 smoke.py > $N/smoke-P2.txt 2>&1; rc=$?; trip $rc smoke; say "P2 smoke rc=$rc: $(tail -1 $N/smoke-P2.txt)"
saveeng P2-f16
# ---- P3: 24/24 layer split ----
start P3-split24 pf-split24.json "$T" || exit 1
probe P3-warm --sizes 2048
probe P3-split24 --sizes 4096,16384,32768
cd $B; cool 50; COOL_C=50 ABORT_C=76 REPS=2 WARMUP=256 MAX_TOKENS=512 $SR -l 80 -- python3 abbench.py $U $M P3-split24-dec decode 4096 codegen >/dev/null; rc=$?; trip $rc decode
saveeng P3-split24
say "WINDOW_DONE"
