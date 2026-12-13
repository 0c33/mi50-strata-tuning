#!/bin/bash
# settle.sh - 2026-11-11, after the host crash at 07:19 (an engine started 18 s after another exited): wait until no
# engine container runs, >= MIN_GAP s (30) have passed since the last one exited, and NUMA node 1's MemFree is >= MIN_GB
# (45) and stable (two reads 10 s apart within 1 GB).  Gives up after MAX_S (600) s with rc 1.
MIN_GB=${MIN_GB:-45}; MIN_GAP=${MIN_GAP:-30}; MAX_S=${MAX_S:-600}
t0=$(date +%s); gone=""
free_mb() { awk '/MemFree/{print int($4/1024)}' /sys/devices/system/node/node1/meminfo; }
while :; do
  if [ $(( $(date +%s) - t0 )) -gt $MAX_S ]; then echo "settle: gave up after $MAX_S s (node1 free $(free_mb) MB)"; exit 1; fi
  # the engine containers run with --rm: "gone since" is when this loop first saw none running
  if docker ps --format '{{.Names}}' | grep -qE '^strata' || pgrep -x strata >/dev/null; then gone=""; sleep 5; continue; fi
  [ -n "${gone:-}" ] || gone=$(date +%s)
  if [ $(( $(date +%s) - gone )) -lt $MIN_GAP ]; then sleep 3; continue; fi
  a=$(free_mb); sleep 10; b=$(free_mb)
  d=$(( a > b ? a - b : b - a ))
  if [ $b -ge $(( MIN_GB * 1024 )) ] && [ $d -le 1024 ]; then
    echo "settle: node1 free $b MB (stable), $(( $(date +%s) - t0 )) s"; exit 0; fi
done
