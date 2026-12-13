#!/bin/bash
# The Strata engine under rocprofv3 kernel tracing (per-kernel GPU timeline for the decode analysis).
# Output: /logs/prof-$PROF_TAG/ (kernel_trace.csv + kernel_stats.csv).
exec /opt/rocm/bin/rocprofv3 --kernel-trace --stats -f csv -d /logs/prof-${PROF_TAG:-strata} -- /src/build-906/strata "$@"
