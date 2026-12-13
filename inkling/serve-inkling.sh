#!/bin/bash
# serve-inkling.sh - PRODUCTION since 2026-11-23: Inkling-2-Mini, AtomicChat "Uncensored" AD-Q4_K GGUF (16.53 GB,
# SHA-256 checked against Hugging Face), on both MI50s with llama.cpp b12648 (44d5087) built for gfx906 (HIP, ROCm 7.14).
# It runs inside the Strata production image, which has the ROCm runtime and hipBLAS the build was linked against.
# Started by inkling-llamacpp.service under gpu-tune/safe-run.sh -l 86 (thermal watchdog). OpenAI-compatible API on
# $PUBLISH (0.0.0.0:8000), no API key - the same endpoint the Flash Next server had.
# Knobs (/etc/default/inkling-llamacpp): IMAGE PUBLISH CTX PARALLEL KV_TYPE THREADS EXTRA_DOCKER EXTRA_SERVER.
# Every file it runs lives in /root/inkling-prod (root only; the lab executor cannot write here).
set -euo pipefail
BASE=/root/inkling-prod
IMAGE=${IMAGE:-strata-gfx906:0.1.58-0212-k14park-vis}
PUBLISH=${PUBLISH:-0.0.0.0:8000}
CTX=${CTX:-262144}          # KV tokens in total, shared by the slots (--kv-unified)
PARALLEL=${PARALLEL:-2}     # concurrent requests (agents)
KV_TYPE=${KV_TYPE:-q8_0}    # q8_0 halves the KV cache of f16 (needs flash attention)
THREADS=${THREADS:-12}
TS=${TS:-}                  # layer split between card 0 and card 1, e.g. 10,12 (card 0 also holds the vision projector)
( cd "$BASE/llama.cpp-b12648" && sha256sum -c --quiet ../llama.cpp-b12648.sha256 ) \
  || { echo "serve-inkling: llama.cpp binary checksum mismatch, not starting" >&2; exit 3; }
exec docker run --rm --name inkling --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
  --ipc=host --shm-size 2g \
  -p "$PUBLISH":8080 \
  -v "$BASE/llama.cpp-b12648":/opt/llama:ro -v "$BASE/models":/models:ro -v "$BASE/slots":/slots \
  -e LD_LIBRARY_PATH=/opt/llama -e HSA_XNACK=0 \
  ${EXTRA_DOCKER:-} "$IMAGE" \
  /opt/llama/llama-server \
    -m /models/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf --mmproj /models/mmproj-Inkling-2-Mini-Uncensored-F16.gguf \
    --alias inkling-2-mini --jinja -ngl 99 -sm layer -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
    -c "$CTX" --parallel "$PARALLEL" --kv-unified --cache-reuse 256 --slot-save-path /slots --metrics \
    ${TS:+-ts "$TS"} -t "$THREADS" --host 0.0.0.0 --port 8080 ${EXTRA_SERVER:-}
