#!/bin/bash
# Watcher for Hy4 lab work: one status line every 5 min; restarts the GPU broker if it died.
G=/root/gfx-build/.klab-host/lab; H=/root/gfx-build/strata-scratch/hy4; T=/root/gfx-build/strata-scratch/tools/bwn-static
while true; do
  st=""
  if ! systemctl is-active --quiet kernel-lab-gpu; then
    systemctl reset-failed kernel-lab-gpu 2>/dev/null || true
    systemd-run --quiet --unit kernel-lab-gpu --collect -p Restart=on-failure -p RestartSec=5 -E KLAB_ROOT=/root/gfx-build/portfolio/mi50-vllm-lab /bin/bash $G/gpu-broker \
      && st="BROKER WAS DOWN -> restarted;" || st="BROKER DOWN, restart FAILED;"
  else st="broker ok;"; fi
  job=$(docker ps --format '{{.Names}}' | grep -c '^klab-job-')
  last=$(ls -t $H/*.log 2>/dev/null | head -1); age=-1; [ -n "$last" ] && age=$(( $(date +%s) - $(stat -c %Y "$last") ))
  wait_msg=$(tail -2 "$last" 2>/dev/null | grep -c 'no broker answer')
  temps=""; for c in /sys/class/drm/card[01]/device; do h=$(ls -d $c/hwmon/hwmon* 2>/dev/null | head -1); [ -n "$h" ] && temps="$temps $(( $(cat $h/temp2_input 2>/dev/null || cat $h/temp1_input) / 1000 ))C"; done
  bw="skip(job)"; if [ "$job" = 0 ]; then bw=$(taskset -c 14-27 $T 8 1 2>/dev/null | grep -o -E 'best [0-9.]+ GB/s' | cut -d' ' -f2); bw="${bw}GB/s"; fi
  flag=""; [ "$wait_msg" -gt 0 ] && [ "$job" = 0 ] && flag=" STUCK: job waiting, broker idle;"; [ "$wait_msg" -gt 0 ] && [ "$job" -gt 0 ] && flag=" (next run queued)"; [ "$age" -gt 1200 ] && [ "$job" -gt 0 ] && [ "$wait_msg" = 0 ] && flag="$flag STALE log ${age}s;"
  case "$bw" in [0-9]*) b=${bw%%.*}; [ "${b%%G*}" -lt 40 ] 2>/dev/null && flag="$flag RAM LOW;";; esac
  echo "$(date +%H:%M) $st jobs=$job log=$(basename "${last:-none}") age=${age}s junction:$temps ram8t=$bw prod=$(systemctl is-active strata-flashnext)$flag"
  sleep 300
done
