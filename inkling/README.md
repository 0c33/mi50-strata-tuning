# /root/inkling-prod - Inkling-2-Mini production files (prepared 2026-11-23, NOT enabled)

- `models/`: AtomicChat Inkling-2-Mini-Uncensored-AD-Q4_K.gguf (16.53 GB) + mmproj F16, SHA-256 checked (tree.json).
- `llama.cpp-b12648/`: the gfx906 HIP build (from the lab) + `../llama.cpp-b12648.sha256` (checked at every start).
- `serve-inkling.sh`: docker run of the Strata production image with llama-server on 0.0.0.0:8000 (no API key).
- `/etc/default/inkling-llamacpp`: CTX, PARALLEL, KV_TYPE, TS, THREADS, IMAGE, PUBLISH.
- `/etc/systemd/system/inkling-llamacpp.service`: under gpu-tune/safe-run.sh -l 86, Conflicts=strata-flashnext.

Status: llama.cpp b12648 ignores the layer split for this architecture (whole model on card 0, ~10 tok/s, 16k context
fails), so the service failed with out-of-memory and is stopped and disabled. Do not enable it until the split works
or Strata's Inkling engine replaces llama.cpp. Lab journal: mi50-vllm-lab/docs/lab-journal-2026-11.md.
