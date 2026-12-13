#!/bin/bash
# serve-strata-inkling.sh - Inkling-2-Mini (AtomicChat "Uncensored" AD-Q4_K GGUF) on both MI50s with Strata's own Inkling
# engine (strata-inkling, Strata-GFX906 port: upstream 73d4f4196 + the gfx906 kernels of builds A-F) behind Strata's
# OpenAI-compatible server (terminal/serve/server.py). Prepared 2026-11-23; NOT enabled.
#
# Measured on both cards, --ep-split 0.5:
# - prompt reading 205 tok/s; generation 44.5 tok/s at 512 tokens, 32 at 16k;
# - with the long-context attention (build C), generation stays flat to 32k (see lab/strata/RESULTS-inkling.md).
#
# How it runs:
# - Started by strata-inkling.service under gpu-tune/safe-run.sh -l 86.
# - API on $PUBLISH, no API key, like the Flash Next server.
# - Every file it runs lives in /root/inkling-prod (root only; checksums in strata-gfx906.sha256).
# - The image is the Strata production image (ROCm 7.14 runtime, Python 3.12 with the server's dependencies).
#
# Knobs (/etc/default/strata-inkling): IMAGE PUBLISH CFG EXTRA_DOCKER EXTRA_SERVER.
set -euo pipefail
BASE=/root/inkling-prod
P=$BASE/strata-gfx906
IMAGE=${IMAGE:-strata-gfx906:0.1.58-0212-k14park-vis}
PUBLISH=${PUBLISH:-0.0.0.0:8000}
CFG=${CFG:-inkling.json}
( cd "$P" && sha256sum -c --quiet ../strata-gfx906.sha256 ) \
  || { echo "serve-strata-inkling: checksum mismatch in $P, not starting" >&2; exit 3; }
exec docker run --rm --name strata-inkling --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
  --ipc=host --shm-size 2g \
  -p "$PUBLISH":8080 \
  -v "$P/bin":/opt/strata/bin:ro -v "$P/terminal":/opt/strata/terminal:ro -v "$P/tokenizer":/opt/strata/tokenizer:ro \
  -v "$P/$CFG":/opt/strata/inkling.json:ro -v "$BASE/models":/models:ro -v "$P/logs":/logs \
  -v "$P/inkling.shared-settings.json":/opt/strata/inkling.shared-settings.json \
  -w /opt/strata/terminal -e HSA_XNACK=0 \
  ${EXTRA_DOCKER:-} "$IMAGE" \
  python -m serve.server --engine strata --config /opt/strata/inkling.json --host 0.0.0.0 --port 8080 --no-api-key ${EXTRA_SERVER:-}
