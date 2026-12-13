#!/bin/bash
# Background model downloads that do not disturb benchmarks: one systemd scope (CPU quota for hf_xet's decoding,
# MemoryHigh so its page cache is reclaimed inside its own cgroup instead of evicting the engines' files), nice 19,
# idle I/O class, plain HTTP (no hf_xet: it buffers GBs in RAM, and Strata leaves ~5 GiB free). Resumes .incomplete files.  Usage: dl-throttled.sh <log> <hf download args...>
LOG=$1; shift
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
exec systemd-run --scope -q -p CPUQuota=${DL_CPU:-150%} -p MemoryHigh=${DL_MEM:-2G} -p MemoryMax=${DL_MEMMAX:-3G} \
  nice -n 19 ionice -c3 /root/.local/bin/hf download "$@" >> "$LOG" 2>&1
