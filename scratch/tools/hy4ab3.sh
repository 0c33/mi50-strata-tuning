#!/bin/bash
# Hy4 A/B runner. Usage: hy4ab.sh TAG BUILD "ARM_NAME|ENV ...|CTX|ARGS ..." ...   (ref arm = first; 30 s cool-down between arms)
# Common env: the best settings of 2026-11-28 (override per arm, later env wins).
TAG=$1; B=$2; shift 2
cd /root/gfx-build/portfolio/mi50-vllm-lab || exit 1
G=/root/gfx-build/.klab-host/lab/gpurun; H=/root/gfx-build/strata-scratch/hy4; N=/scratch/build/$B/strata-hy4
M="--model /scratch/models/hy4-flash/Hy4-Flash-SQ-64.strata --engram /scratch/models/hy4-flash/Hy4-Flash-Engram-Q8.strata --gpus 0,1"
C="HY4_DEC_PCIE_SHARE=0 STRATA_CPUEXP_ACT=q8 STRATA_CPUEXP_PF=4 HY4_GEMV906=1 HY4_GEMV906B=1 HY4_ASYNC_HYB=1 HY4_EXPERT_PROFILE=/scratch/hy4/route-agent.txt HY4_EXPERT_PROFILE_PW=0 HY4_PEER_RESERVE_MB=1024 HY4_CPU_THREADS=12 HY4_CUBLAS_PF=0 HY4_CUBLAS_MLA=0"
first=""
for spec in "$@"; do
  IFS="|" read -r n e ctx args bb <<< "$spec"; NB=/scratch/build/${bb:-$B}/strata-hy4
  [ -z "$first" ] && first=$n || sleep 30
  # thermal fairness: wait until card 0's junction is below 55 C (max 4 min)
  HW=$(ls -d /sys/class/drm/card0/device/hwmon/hwmon* | head -1); for _w in $(seq 1 48); do [ $(( $(cat $HW/temp2_input) / 1000 )) -lt 55 ] && break; sleep 5; done
  mkdir -p $H/out-$TAG-$n
  CC=$C; for u in $(echo "$e" | grep -o -E 'UNSET=[A-Z0-9_]+' | cut -d= -f2); do CC=$(echo "$CC" | sed -E "s/(^| )$u=[^ ]*//"); done; e=$(echo "$e" | sed -E 's/UNSET=[A-Z0-9_]+//g')
  # TASKSET=<cpu list> in the arm env: run the engine under taskset (one-node runs must stay on socket 1: TASKSET=14-27,42-55)
  TS=$(echo "$e" | grep -o -E 'TASKSET=[0-9,-]+' | cut -d= -f2); e=$(echo "$e" | sed -E 's/TASKSET=[0-9,-]+//g'); PFX=""; [ -n "$TS" ] && PFX="taskset -c $TS"
  $G -p strata -g 0,1 -t 900 -- $PFX env $CC $e $NB $M --ctx $ctx $args --out /scratch/hy4/out-$TAG-$n > $H/$TAG-$n.log 2>&1
  same=$(python3 -I -c "
import sys
def ids(n):
    try: return open('$H/out-$TAG-'+n+'/gen_ids.txt').read().split()
    except Exception: return []
r=ids('$first'); g=ids('$n'); k=next((i for i,(a,b) in enumerate(zip(r,g)) if a!=b), min(len(r),len(g))); print(f'{k}/{min(len(r),len(g))}')")
  printf '%-7s %s | same-as-%s %s | %s\n' "$n" "$(grep -a -o -E "\[decode\] [0-9]+ tokens in [0-9.]+ s = [0-9.]+ tok/s" $H/$TAG-$n.log | tail -1) pf=$(grep -a -o -E "total [0-9.]+ s = [0-9.]+ ppts" $H/$TAG-$n.log | tail -1 | grep -o -E "[0-9.]+ ppts")" "$first" "$same" \
    "$(grep -a -o -E 'accepted drafts per step [0-9.]+|reason="[^"]*"|\[spec\] check: [^\n]{0,70}' $H/$TAG-$n.log | tr '\n' ';' | cut -c1-140)"
done
