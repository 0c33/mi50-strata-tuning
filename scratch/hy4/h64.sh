#!/bin/bash
# H64: REAP-25% pack speed test (quality gate only if it wins).
set -u
G=/root/gfx-build/.klab-host/lab/gpurun
H=/root/gfx-build/strata-scratch/hy4
N=/scratch/build/548f8f5fa/strata-hy4
E="HY4_DEC_PCIE_SHARE=0 STRATA_CPUEXP_ACT=q8 STRATA_CPUEXP_PF=4 HY4_GEMV906=1 HY4_GEMV906B=1 HY4_ASYNC_HYB=1 HY4_EXPERT_PROFILE=/scratch/hy4/route-agent.txt HY4_EXPERT_PROFILE_PW=0 HY4_PEER_RESERVE_MB=1024 HY4_CPU_THREADS=12 HY4_CUBLAS_PF=0 HY4_CUBLAS_MLA=0 HY4_ROUTER906=1 HY4_MOE906=4 HY4_ATTN906=1"
A="--model /scratch/models/hy4-flash/Hy4-Flash-SQ-64.strata --engram /scratch/models/hy4-flash/Hy4-Flash-Engram-Q8.strata"
B="--model /scratch/models/hy4-flash/Hy4-Flash-SQ-64-REAP25.strata --engram /scratch/models/hy4-flash/Hy4-Flash-Engram-Q8.strata"
K="--gpus 0,1 --ctx 12288 --chunk 4096 --tokens /scratch/hy4/ids-8kb.txt --gen 200 --draft dfly2 --spec-fixed --spec-k 4 --spec-rv 1024"
run() { n=$1; m=$2; mkdir -p $H/out-h64-$n; $G -p strata -g 0,1 -t 900 -- taskset -c 14-27,42-55 env $E $N $m $K --out /scratch/hy4/out-h64-$n > $H/h64-$n.log 2>&1; printf '%-8s %s | %s\n' "$n" "$(grep -a -o -E '\[decode\] [0-9]+ tokens in [0-9.]+ s = [0-9.]+ tok/s' $H/h64-$n.log | tail -1)" "$(grep -a -o -E 'VRAM-resident \([0-9]+ / [0-9]+\)|host waited [0-9.]+ ms' $H/h64-$n.log | tail -2 | tr '\n' ' ' | cut -c1-110)"; }
run base "$A"
run reap "$B"
run base2 "$A"
