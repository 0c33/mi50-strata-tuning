#!/bin/bash
# clk_sampler.sh OUT SECONDS: per second, each card's sclk/mclk (MHz, freq1/freq2_input), power (W) and busy % - read-only sysfs
OUT=$1; END=$(( $(date +%s) + ${2:-5400} ))
echo "time c0_sclk c0_mclk c0_W c0_busy c1_sclk c1_mclk c1_W c1_busy" > $OUT
while [ $(date +%s) -lt $END ]; do
  line=$(date -u +%H:%M:%S)
  for c in 0 1; do
    d=/sys/class/drm/card$c/device; h=$(echo $d/hwmon/hwmon*)
    line="$line $(( $(cat $h/freq1_input) / 1000000 )) $(( $(cat $h/freq2_input 2>/dev/null || echo 0) / 1000000 )) $(( $(cat $h/power1_input 2>/dev/null || cat $h/power1_average) / 1000000 )) $(cat $d/gpu_busy_percent 2>/dev/null || echo -)"
  done
  echo "$line" >> $OUT; sleep 1
done
