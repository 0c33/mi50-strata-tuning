# Basalt-derived experiments for this box (queue)

Source: `basalt_portability.md`. All Basalt numbers are on NVIDIA Blackwell; here each idea is an A/B with a rollback.

## Already present — no action
- Expert profile beside engine: Strata `--expert-profile` (config already sets it).
- Conversation disk/RAM cache: config has `--conversation-cache-mib 98304`, 8 slots, min 4096; parking on.
- Suffix/prompt-lookup drafts: config has `--lookup-chain 3`.

## E1 — MTP window policy (cheapest)
- Basalt: spec 8 default, exact verify, 275/275 prompts and 62,271/62,271 logit rows bit-identical at spec 0 vs 7; +13% on repeated prompts via prompt-lookup. Our `--spec 3` was measured worse here, so do NOT change `--spec`; A/B `mtp_max` 2 -> 4 first, then 6, with `--spec 2` fixed.
- Gate: PPL within 0.3% vs 10.4986, MTP acceptance not lower, greedy text on code/prose/57k, paired A/B.
- Config copy: `flashnext-mtpmax4.json` (change only `mtp_max`).

## E2 — Adaptive tier cadence
- Basalt: adaptive rounds counted in verify windows, not wall clock; defaults adapt-every=1, swaps=96, decay=0.85; slow cadence measured 297.8 -> 212.1 tok/s.
- Our config: `--expert-cache auto`, adapt params implicit. A/B explicit `--adapt-every 1` plus the corresponding swap/decay switches if exposed by `--help`; measure on a long 57k prompt AND a multi-turn session (the regime where tier position matters).
- Gate: same, plus expert cache hit rate from `/metrics`.

## E3 — Next-chunk n-gram/PLE prefetch
- Basalt: prefetch next prompt chunk's n-gram rows beside the current chunk: 40k/100k/250k prompts +12/+20/+22%, same bytes/output.
- Here: the PLE/n-gram table is 26.8-28.8 GiB in RAM; long prefill is 600-700 tok/s. Implement as host-side prefetch of the next chunk's rows into page cache (read-ahead) while the GPU processes the current chunk; measure TTFT at 57k and 120k.
- Higher effort; do after E1/E2.

## E4 — Copy-engine / pool scheduling
- Basalt: promotion pieces yield copy engines, pinned buffers on their own stream, parked pool worker yields every 50 us, "read before wait" ordering: -4.6% per window on one card.
- Here: local profile shows `wait` = 72.6% of a 26.8 ms window and 36% GPU-idle. Look for the equivalent host knobs (`GPU_PINNED_MIN_XFER_SIZE` is set to 1000000 in the config; pool workers 11). A/B pool-worker count and pinned xfer size; low effort, config-only first.

## Not portable / blocked
- NVFP4 planes, TMA scale tiles, mxf4nvf4, sm_120a, CUDA graphs/PDL, cuBLAS-specific prefill algorithms, NVDEC.
- Sort-free indexer top-k: the idea transfers, but our qsa_topk906 attempt crashed because the `__device__` scratch pointer was cached from card 0 and reused on card 1. Revisit only with per-device scratch.

## Draft vocabulary follow-up (from PR #5361 study, same idea as Basalt E1)
- Notes: `draft_vocab.md`. Our `/src/data/draft_vocab_en.bin` is 40,525 ids (English/code); the head itself is also 40,525 tokens. PR's 66,829-id de/en file is not reproducible here (no hunspell dicts, and system Python lacks `regex`).
- The subset only limits what the drafter may propose; the full target verifier still decides output, and greedy is byte-identical in Strata (`STRATA_SPEC_PROB=1` makes sampled output exact too).
- Defer behind the kernel port; then one config-only A/B changing only `--mtp-draft-vocab` (never overwrite the production file), comparing acceptance/tok/s/PPL/text. Keep only with >=3% decode and unchanged quality, else revert the one config line.
