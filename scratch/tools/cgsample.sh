#!/bin/bash
# cgsample.sh OUT SECONDS - every 5 s record cpu.stat of the running klab-job container (last line per container = its final state)
OUT=$1; END=$(( $(date +%s) + ${2:-1200} ))
while [ $(date +%s) -lt $END ]; do
  for c in $(docker ps -q --filter name=klab-job); do
    id=$(docker inspect -f '{{.Id}} {{.Name}}' $c 2>/dev/null) || continue
    f=/sys/fs/cgroup/system.slice/docker-${id%% *}.scope/cpu.stat
    [ -r $f ] && echo "$(date +%T) ${id##* } $(grep -E 'usage_usec|nr_periods|nr_throttled|throttled_usec' $f | tr '\n' ' ')" >> $OUT
  done
  sleep 5
done
