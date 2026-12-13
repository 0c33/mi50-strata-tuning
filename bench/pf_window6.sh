#!/bin/bash
# pf_window6.sh - 2026-11-09 (user: "complete the next steps", no questions): a kernel-level profile of today's
# production engine (image + config, minus the profile-learning key), no switch.  rocprofv3 attaches to the running
# engine (the test container gets CAP_SYS_PTRACE: ptrace_scope=1) for one cold read each of 32k / 16k / 4k.  If no
# trace came out, the phase timing (STRATA_PREFILL_TIMING=1) of a 32k read instead.  Production is restored at the end.
set -u
S=/root/strata-ab; B=$S/bench; N=$S/logs/pf-1109; SR=/root/gfx-build/gpu-tune/safe-run.sh
M=qwen3.8-flash-next-iq3s; U=http://127.0.0.1:8080; OUT=$S/results/pf-20261109.jsonl
IMG=${IMG:-strata-gfx906:0.1.58-0212-k1k3}; CFG=${CFG:-pf-prod2-test.json}; TAG=${TAG:-W6}
DEF=/etc/default/strata-flashnext
mkdir -p $N/prof; exec > >(tee -a $N/window6.log) 2>&1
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
  curl -sf -m 5 http://127.0.0.1:8000/v1/models >/dev/null && say "production up on :8000 ($(grep -E '^(IMAGE|CFG)=' $DEF | tr '\n' ' '))" || say "WARNING: :8000 not answering - journalctl -u strata-flashnext"
}
start() {   # tag image cfg extra-docker
  docker stop -t 30 strata-ab >/dev/null 2>&1; tmux kill-session -t strata 2>/dev/null; sleep 3; cool 50
  tmux new-session -d -s strata "IMAGE=$2 CFG=$3 EXTRA_DOCKER='$4' $SR -l 80 -- $S/serve-strata.sh 2>&1 | tee $N/serve-$1.log"
  local t0=$(date +%s)
  until grep -qE '^ready:' $N/serve-$1.log 2>/dev/null; do
    if grep -qE 'END rc=|Traceback|rror:' $N/serve-$1.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      say "[$1] server did not come up"; tail -20 $N/serve-$1.log; trip 0 "start $1"; return 1; fi
    sleep 5
  done
  say "[$1] ready after $(( $(date +%s) - t0 )) s ($2, $3, $4)"
}
probe() { $SR -l 80 -- python3 $B/pf_probe.py $U $M "$@" --out $OUT; local rc=$?; trip $rc "probe $*"; return 0; }
traced() {   # name size msec: one cold read with rocprofv3 attached to the engine
  local pid; pid=$(docker exec strata-ab pgrep -x strata-host | head -1)
  [ -n "$pid" ] || { say "no strata-host in the container"; return 1; }
  cool 50
  docker exec strata-ab /opt/rocm/bin/rocprofv3 --attach "$pid" --attach-children=false --kernel-trace --memory-copy-trace \
      --attach-duration-msec "$3" --attach-sync-output -d /logs/pf-1109/prof/$1 -o $1 -f csv > $N/prof-$1.attach.log 2>&1 &
  local ap=$!
  sleep 10
  timeout 420 $SR -l 80 -- python3 $B/pf_probe.py $U $M $1 --sizes $2 --cool 99 --out $OUT; local rc=$?
  [ $rc = 124 ] && say "[$1] the traced read timed out (engine stuck under the profiler?)"; trip $rc "traced $1"
  wait $ap; say "[$1] attach rc=$? ($(tail -1 $N/prof-$1.attach.log | cut -c1-150))"
  find $N/prof/$1 -name '*kernel_trace.csv' -size +10k 2>/dev/null | head -1 | grep -q . && return 0
  return 1
}
idle_for() {   # minutes: no request finished in the last N minutes and no open :8000 connection
  [ "$(docker logs --since ${1}m strata-ab 2>&1 | grep -c 'done:')" = 0 ] && \
  [ "$(ss -tn state established '( sport = :8000 )' | tail -n +2 | wc -l)" = 0 ]
}
[ "${DRY:-0}" = 1 ] && { say "DRY: $IMG $CFG; hottest $(( $(hottest) / 1000 )) C; idle10=$(idle_for 10 && echo yes || echo no)"; exit 0; }
if [ "${SKIP_STOP:-0}" != 1 ]; then
  for i in $(seq 1 720); do idle_for 10 && break; [ $i = 1 ] && say "waiting until :8000 has been idle for 10 min"; sleep 10; done
  idle_for 10 || { say "production never went idle: no window"; exit 0; }
fi
trap finish EXIT
say "stopping production (strata-flashnext) for the profile window"; systemctl stop strata-flashnext; sleep 5
# rocprofv3 --attach needs the target started with ROCP_TOOL_ATTACH=1 (its 'rocp-bg-attach' thread) and ptrace rights
start $TAG-prof $IMG $CFG "--cap-add SYS_PTRACE -e ROCP_TOOL_ATTACH=1" || exit 1
probe $TAG-warm --sizes 2048
ok=1
traced $TAG-t32k 32768 170000 || ok=0
if [ $ok = 1 ]; then
  traced $TAG-t16k 16384 90000 || true
  traced $TAG-t4k 4096 45000 || true
else
  say "no kernel trace: the phase timing instead"
  start $TAG-timing $IMG $CFG "-e STRATA_PREFILL_TIMING=1" || exit 1
  probe $TAG-warm2 --sizes 2048
  probe $TAG-timing --sizes 32768
fi
cp $S/logs/strata-engine.log $N/engine-$TAG.log
say "WINDOW6_DONE"
