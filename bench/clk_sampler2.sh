#!/bin/bash
# clk_sampler2.sh OUT SECONDS [TAGFILE]: per second, a tag (the first word of TAGFILE: the arm running), and per card
# sclk/mclk (MHz), power (W), the power cap (W), busy %, edge/junction/mem (C) - read-only sysfs (2026-11-09 window 13)
OUT=$1; END=$(( $(date +%s) + ${2:-5400} )); TAG=${3:-}
echo "time tag c0_sclk c0_mclk c0_W c0_cap c0_busy c0_edge c0_junc c0_mem c1_sclk c1_mclk c1_W c1_cap c1_busy c1_edge c1_junc c1_mem" > $OUT
while [ $(date +%s) -lt $END ]; do
  t=-; [ -n "$TAG" ] && [ -r "$TAG" ] && read -r t _ < "$TAG"
  line="$(date -u +%H:%M:%S) ${t:--}"
  for c in 0 1; do
    d=/sys/class/drm/card$c/device; h=$(echo $d/hwmon/hwmon*)
    line="$line $(( $(cat $h/freq1_input) / 1000000 )) $(( $(cat $h/freq2_input 2>/dev/null || echo 0) / 1000000 )) $(( $(cat $h/power1_input 2>/dev/null || cat $h/power1_average) / 1000000 )) $(( $(cat $h/power1_cap) / 1000000 )) $(cat $d/gpu_busy_percent 2>/dev/null || echo -) $(( $(cat $h/temp1_input) / 1000 )) $(( $(cat $h/temp2_input) / 1000 )) $(( $(cat $h/temp3_input) / 1000 ))"
  done
  echo "$line" >> $OUT; sleep 1
done
