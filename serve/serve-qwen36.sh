#!/bin/bash
# Qwen3.6-35B-A3B (unsloth UD-Q4_K_XL with its MTP head, rev 5bc3e238) on both MI50s with llama.cpp
# (mixa3607/llama.cpp-gfx906:b11669-rocm-7.14, commit 620d222): layer split, flash attention, q8_0 KV, MTP drafts
# (--spec-type draft-mtp --spec-draft-n-max 2, unsloth's setting). OpenAI API on $PUBLISH (default 127.0.0.1:8002).
# Strata's gfx906 build has no Qwen3.6 engine (qwen35moe is excluded there), hence llama.cpp.
# Always under the watchdog:  /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-qwen36.sh
# Stop vLLM / Strata first if they hold the cards.  Knobs: CTX (131072), NDRAFT (2), PUBLISH, EXTRA (more llama-server args).
M=/root/strata-ab/models/qwen36-35b-a3b-mtp
exec docker run --rm --name qwen36 --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 --ipc=host \
  -p "${PUBLISH:-127.0.0.1:8002}":8002 -v $M:/models:ro \
  --entrypoint /app/llama-server mixa3607/llama.cpp-gfx906:b11669-rocm-7.14 \
  -m /models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --alias qwen3.6-35b-a3b \
  -ngl 999 -sm layer -ts 1,1 -fa on -ctk q8_0 -ctv q8_0 -c "${CTX:-131072}" \
  --spec-type draft-mtp --spec-draft-n-max "${NDRAFT:-2}" \
  --jinja --host 0.0.0.0 --port 8002 --metrics ${EXTRA:-}
