#!/bin/bash
# DeepSeek: RAM-tier misses computed by the CPU pool instead of PCIe copies (STRATA_TIER_BATCH_PCIE = share over PCIe;
# default 1.0 = all PCIe).  Socket 2 of the E5-2680 v4: 12 cores, 4 DDR4 channels vs PCIe 3.0 x16.
set -u
B=/root/strata-ab/bench
for f in 0.5 0.0; do
  EXTRA_DOCKER="-e STRATA_TIER_BATCH_PCIE=$f" $B/ds_dec_arm.sh D-tbp$f ds41-1017-gfx906.json
  grep -E "pass split" /root/strata-ab/logs/ds41-engine.log | tail -2 | cut -c1-200
  docker stop -t 60 ds41 >/dev/null 2>&1; tmux kill-session -t ds41 2>/dev/null; sleep 10
done
echo DS_QUEUE2_DONE
