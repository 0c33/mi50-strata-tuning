#!/bin/bash
# Build + run the standalone gfx906 parity test for the trained loop adapter device math.
# Host-side wrapper: compile is CPU-only; the RUN goes through the GPU broker, one job at a time.
# Build:  bash /root/gfx-build/strata-scratch/tools/loop_adapter_parity.sh build
# Run:    bash /root/gfx-build/strata-scratch/tools/loop_adapter_parity.sh run
set -uo pipefail

SRC=/root/gfx-build/strata-scratch/tools/loop_adapter_parity.hip.cpp
BIN=/root/gfx-build/strata-scratch/tools/loop_adapter_parity
LOG=/tmp/opencode/loop_adapter_parity.log

case "${1:-run}" in
  build)
    docker exec kernel-lab-exec bash -c '
      hipcc -O3 --offload-arch=gfx906 -std=c++17 \
        -I/strata/include -I/strata/engine/src/kernels/cuda \
        /scratch/tools/loop_adapter_parity.hip.cpp \
        /strata/src/core/loop_adapter.cpp \
        -o /scratch/tools/loop_adapter_parity'
    ;;
  run)
    cd /root/gfx-build
    .klab-host/lab/gpurun -p strata -g 1 -t 300 -- /scratch/tools/loop_adapter_parity 2>&1 | tee "$LOG"
    ;;
  *)
    echo "usage: $0 build|run" >&2
    exit 2
    ;;
esac
