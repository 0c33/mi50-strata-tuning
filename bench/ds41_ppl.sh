#!/bin/bash
# Perplexity of the fixed 3k-token text (data/ppl/ppl3k.i32) on the Xolotl gfx906 port, the serve config's tier
# (XQ v2, VRAM + remote card + 40 GiB arena + NVMe), with the given cache-aware routing applied during the prompt
# (--bias-prompt: the would-be VRAM set = the first N ranked experts).  ds41_ppl.sh <tag> <route-bias> <route-bias-file>
# env XSRC (engine tree), BIASN (default 2255 = 607 VRAM + 1648 remote-card experts of the serve layout)
set -u
TAG=$1 RB=$2 RBF=$3
XSRC=${XSRC:-/root/strata-ab/src/Xolotl-port}
L=/root/strata-ab/logs/ds41-ppl-$TAG.log
/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- docker run --rm --name ds41ppl --label gfxjob=1 --ulimit core=0 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 --ipc=host --shm-size 2g \
  -v "$XSRC":/xsrc -v /root/strata-ab/models:/models:ro -v /root/strata-ab/data/ppl:/ppl:ro -w /xsrc \
  -e STRATA_SERVE_DSPARK= strata-gfx906:0.1.47-011c9e6 \
  tools/v41/serve/ds41-engine-gfx906.sh -m /models/ds41-1017/v2/V41-XQ-1017.gguf --backend cuda --experts gpu \
    --engram /models/ds41-1017-engram --rank /models/ds41-1017/v2/rank-1017-085.bin --ctx 8192 --kv-fp4 \
    --route-bias "$RB" --route-bias-file "$RBF" --bias-prompt "${BIASN:-2255}" --arena-gib 40 --prompt-batch 4096 \
    --remote-device 1 --ids-file /ppl/ppl3k.i32 --ppl -n 1 > "$L" 2>&1
echo "rc=$?" >> "$L"
grep -E '^PPL|prompt split|rc=' "$L"
