#!/bin/bash
# profile_buckets_smi.sh - 100 ms rocm-smi telemetry sampler for --profile-buckets runs (gfx906 / MI50).
#
# Samples SCLK, MCLK, package power and the junction temperature of one GPU (or all GPUs) and writes
# one CSV row per sample.  Run it beside an engine started with STRATA_PROFILE_BUCKETS=1; join the CSV
# to the engine's JSON lines on ts_epoch_ms (both use the host's epoch clock).
#
# Usage:
#   profile_buckets_smi.sh -o OUT.csv [-g GPU] [-i 0.1] (-d SECONDS | -p PID | -- CMD ARGS...)
#   profile_buckets_smi.sh -o OUT.csv --once            # one sample, for a quick self-test
#
#   -o, --out FILE     output CSV (required; parent directories are created)
#   -g, --gpu N        rocm-smi -i N (default: all GPUs; each GPU gets its own row per tick)
#   -i, --interval S   sleep between samples (default 0.1 s).  Actual cadence is recorded as
#                      elapsed_ms; rocm-smi's own run time adds to it, so 100 ms is best-effort.
#   -d, --duration S   stop after S seconds
#   -p, --pid PID      stop when PID exits
#   --once             take one sample and exit
#   -- CMD ARGS...     run CMD and stop when it exits
#
# Output schema (CSV, '#' lines are metadata):
#   # profile_buckets_smi v1
#   # gpu=<n|all> interval_requested_ms=<N> start_epoch_ms=<T>
#   ts_epoch_ms,elapsed_ms,gpu,sclk_mhz,mclk_mhz,power_w,junction_c
#   ...
#   # samples=<N> elapsed_ms=<M> failures=<F>
# Missing readings are left EMPTY (never guessed: e.g. edge temperature is not reported as junction).
set -uo pipefail

OUT=""
GPU=""
INTERVAL="0.1"
DURATION=""
PID=""
ONCE=0
CMD=()

usage() { sed -n '2,30p' "$0"; }

while [ $# -gt 0 ]; do
    case "$1" in
        -o|--out)      OUT="${2:-}"; shift 2 ;;
        -g|--gpu)      GPU="${2:-}"; shift 2 ;;
        -i|--interval) INTERVAL="${2:-}"; shift 2 ;;
        -d|--duration) DURATION="${2:-}"; shift 2 ;;
        -p|--pid)      PID="${2:-}"; shift 2 ;;
        --once)        ONCE=1; shift ;;
        --)            shift; CMD=("$@"); break ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "profile_buckets_smi: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "$OUT" ]; then echo "profile_buckets_smi: -o OUT.csv is required" >&2; exit 2; fi
if ! command -v rocm-smi >/dev/null 2>&1; then
    echo "profile_buckets_smi: rocm-smi not found on PATH (ROCm not sourced?)" >&2
    exit 3
fi
if ! awk -v s="$INTERVAL" 'BEGIN{exit !(s ~ /^[0-9]+([.][0-9]+)?$/ && s+0 > 0)}'; then
    echo "profile_buckets_smi: bad --interval '$INTERVAL'" >&2; exit 2
fi
if [ -n "$DURATION" ] && ! awk -v d="$DURATION" 'BEGIN{exit !(d ~ /^[0-9]+([.][0-9]+)?$/ && d+0 > 0)}'; then
    echo "profile_buckets_smi: bad --duration '$DURATION'" >&2; exit 2
fi

mkdir -p "$(dirname "$OUT")" || exit 3
START=$(date +%s%3N)
{
    echo '# profile_buckets_smi v1'
    echo "# gpu=${GPU:-all} interval_requested_ms=$(awk -v s="$INTERVAL" 'BEGIN{printf "%.0f", s*1000}') start_epoch_ms=$START"
    echo 'ts_epoch_ms,elapsed_ms,gpu,sclk_mhz,mclk_mhz,power_w,junction_c'
} > "$OUT" || exit 3

SAMPLES=0
FAILURES=0
STOP_RC=0
CHILD=0
cleanup() {
    if [ "$CHILD" -ne 0 ]; then kill "$CHILD" 2>/dev/null || true; fi
    {
        echo "# samples=$SAMPLES elapsed_ms=$(( $(date +%s%3N) - START )) failures=$FAILURES"
    } >> "$OUT" 2>/dev/null || true
}
trap 'exit 0' INT TERM
trap cleanup EXIT

# Start the watched command (if any) before the first sample.
if [ "${#CMD[@]}" -gt 0 ]; then
    "${CMD[@]}" &
    CHILD=$!
    PID=$CHILD
fi

ARGS=(--showclocks --showpower --showtemp)
if [ -n "$GPU" ]; then ARGS=(-i "$GPU" "${ARGS[@]}"); fi

# One row per GPU in the rocm-smi output.  Each block is delimited by a GPU[n] header; with -i the
# output still carries that header, so the same parser handles both cases.
sample_once() {
    local txt rc sclk mclk power junction label
    txt=$(rocm-smi "${ARGS[@]}" 2>/dev/null); rc=$?
    if [ $rc -ne 0 ] || [ -z "$txt" ]; then
        FAILURES=$((FAILURES + 1))
        return 1
    fi
    FAILURES=0

    # Split into per-GPU chunks.  A chunk with no GPU header (some rocm-smi builds) is treated as GPU 0.
    printf '%s\n' "$txt" | awk '
        function flush() {
            if (gpu == "") return
            printf "%s\t%s\t%s\t%s\t%s\n", gpu, sclk, mclk, power, junction
            sclk = ""; mclk = ""; power = ""; junction = ""
        }
        /GPU\[[0-9]+\]/ {
            line = $0; sub(/^.*GPU\[/, "", line); sub(/\].*$/, "", line)
            if (gpu != "" && gpu != line) flush()   # a new GPU block starts
            gpu = line
            # fall through: rocm-smi prefixes EVERY line with GPU[n]; the rest of this line is data
        }
        {
            if (gpu == "") gpu = "0"
            l = tolower($0)
            if (sclk == "" && l ~ /sclk|core clock/) {
                for (i = 1; i <= NF; i++) if ($i ~ /^-?[0-9]+([.][0-9]+)?$/) { sclk = $i; break }
            }
            if (mclk == "" && l ~ /mclk|memory clock/) {
                for (i = 1; i <= NF; i++) if ($i ~ /^-?[0-9]+([.][0-9]+)?$/) { mclk = $i; break }
            }
            if (power == "" && l ~ /power/ && l ~ /\(w\)/) {
                for (i = 1; i <= NF; i++) if ($i ~ /^-?[0-9]+([.][0-9]+)?$/) { power = $i; break }
            }
            if (junction == "" && l ~ /junction/) {
                for (i = 1; i <= NF; i++) if ($i ~ /^-?[0-9]+([.][0-9]+)?$/) { junction = $i; break }
            }
        }
        END { flush() }
    ' | while IFS=$'\t' read -r label sclk mclk power junction; do
        local now
        now=$(date +%s%3N)
        printf '%s,%s,%s,%s,%s,%s,%s\n' \
            "$now" "$((now - START))" "$label" "$sclk" "$mclk" "$power" "$junction" >> "$OUT"
    done

    SAMPLES=$((SAMPLES + 1))
    return 0
}

while :; do
    if [ "$ONCE" -eq 0 ]; then
        if [ -n "$PID" ] && ! kill -0 "$PID" 2>/dev/null; then break; fi
        if [ -n "$DURATION" ] && awk -v e="$(( $(date +%s%3N) - START ))" -v d="$DURATION" \
                'BEGIN{exit !(e >= d*1000)}'; then
            break
        fi
        if [ "$FAILURES" -ge 10 ]; then
            echo "profile_buckets_smi: 10 consecutive rocm-smi failures, stopping" >&2
            STOP_RC=4
            break
        fi
    fi

    sample_once || true
    [ "$ONCE" -eq 1 ] && break
    sleep "$INTERVAL"
done

exit "$STOP_RC"
