#!/bin/bash
# Strata's per-token GPU floor on ONE MI50 (generate mode, --gpu-only-full: replay pre+post for all 48 layers plus the
# LM head with the resident experts, no CPU pool; --stats: per-stage breakdown) - the small-M question: how far one
# decode token's GPU work is from the HBM bandwidth bound. Run with the server stopped, under the watchdog:
#   /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/bench/strata_gpufloor.sh
M=/models/ista-gsq-rco/IQ3_S
exec docker run --rm --name strata-floor --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 --ipc=host \
  -e HIP_VISIBLE_DEVICES=0 \
  -v /root/strata-ab/models:/models:ro -v /root/strata-ab/data:/data \
  strata-gfx906:0.1.47-011c9e6 ./build-906/strata \
  --pack /data/packs/iq3s --native $M/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple-gguf $M/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  --expert-profile /src/data/expert-profile.bin --expert-cache auto --max-context 8192 --kv int8 \
  --spec 4 --spec-min-p 0.5 --mtp /data/mtp/rt --prefill 512 \
  --tokens "785,3974,315,279,6528,29001,374,264,1273,13" --max-new 1 ${MODE:---gpu-only-full} --stats
