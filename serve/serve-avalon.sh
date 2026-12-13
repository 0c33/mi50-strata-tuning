#!/bin/bash
# Avalon (github.com/freriadoc/Avalon @ad2c6e7, llama.cpp fork for Qwen3.8-Flash-Next) on the MI50s, gfx906 build
# (build/avalon/build-avalon-906.sh -> src/Avalon/build-906). OpenAI API on $PUBLISH (default 127.0.0.1:8003).
# Always under the watchdog (the container carries gfxjob=1, so a trip kills it):
#   /root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-avalon.sh
# Strata (strata-flashnext.service) must be stopped first: it holds both GPUs and ~56 GiB of RAM.
# Defaults = the author's launcher (install.sh / README "Run"): 256k ctx, ub 9536, q8_0/q4_0 KV, MTP 2 drafts.
# Knobs:
#   GPUS        HIP_VISIBLE_DEVICES ("0" = one card as the author runs it; "0,1" = both)
#   LAYER_DEV   1 = GGML_MOE_CACHE_LAYER_DEVICE=1 (second GPU = more expert cache; experimental upstream)
#   MODEL       GGUF path under /models (default: the Avalon IQ3_KS hybrid); e.g.
#               sc117-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
#   MTP         1 = MTP draft head (default), 0 = off
#   CTX (262144), UB (9536), NDRAFT (2), THREADS (llama.cpp default), ALIAS, PUBLISH, EXTRA (more llama-server args),
#   EXTRA_DOCKER (e.g. "-e GGML_CUDA_MOE_HOSTED_STATS=1")
M=/root/strata-ab/models
AV=avalon-iq3ks
MODEL=${MODEL:-$AV/Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf}
GPUS=${GPUS:-0}
ENVS=(-e HIP_VISIBLE_DEVICES="$GPUS")
[ "${LAYER_DEV:-0}" = 1 ] && ENVS+=(-e GGML_MOE_CACHE_LAYER_DEVICE=1)
ARGS=(-m /models/"$MODEL" -c "${CTX:-262144}" -b "${UB:-9536}" -ub "${UB:-9536}" -fa on -ctk q8_0 -ctv q4_0
      --jinja --parallel 1 --host 0.0.0.0 --port 8003 --metrics --alias "${ALIAS:-qwen3.8-flash-next-avalon}")
if [ "${MTP:-1}" = 1 ]; then
  ARGS+=(-md /models/$AV/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type draft-mtp
         --spec-draft-n-max "${NDRAFT:-2}" -ubd 256 -ctkd q8_0 -ctvd q8_0)
fi
[ -n "${THREADS:-}" ] && ARGS+=(-t "$THREADS")
exec docker run --rm --name avalon --label gfxjob=1 \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 --ipc=host \
  -p "${PUBLISH:-127.0.0.1:8003}":8003 \
  -v /root/strata-ab/src/Avalon:/src:ro -v $M:/models:ro \
  "${ENVS[@]}" ${EXTRA_DOCKER:-} -w /models/$AV \
  --entrypoint /src/build-906/bin/llama-server avalon-env:rocm7.14 \
  "${ARGS[@]}" ${EXTRA:-}
