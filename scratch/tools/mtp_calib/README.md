# Offline MTP / draft-head calibration (`mtp_calib`)

Fits a *small* calibration on top of a drafter's LM head using only cached data from real
workloads: the target hidden states dumped by `STRATA_TAP_FILE` and the top-K logits dumped by
`STRATA_LOGPOS` + `STRATA_LOGPOS_TOPK`.  No model runs, no GPU jobs, no torch/numpy, no edits to
the engine.  Python 3.9+ stdlib only.

The result is a self-describing safetensors artifact (or the equivalent `MTC1` binary) carrying
the calibration tensors, the input file hashes and the observed quality.  `verify` re-reads that
artifact from disk, checks its shapes and payload sha256, and measures what the calibration
actually does to draft acceptance on held-out positions.

## Where the inputs come from

| Cache | Writer | Used here as |
| --- | --- | --- |
| `tap.bin` | `STRATA_TAP_FILE=<file>` (`src/core/verify.cpp::tap_write`) | target hidden states. Header `STAP`/v1, `int32 pos, token`, then `float32[n_taps][n_embd]`. `--tap-mode last\|mean\|concat\|index` selects which tap feeds the head. |
| `run.tsv` | `STRATA_LOGPOS=<file>` + `STRATA_LOGPOS_TOPK=K` (`window_logprobs`) | target log-probabilities. TSV: `pos, target, logp(target), argmax, logp(argmax), hit, logp(extra), logp(no-extra), id:logp × K`. Joined to the tap records by `pos`. |
| `head.safetensors` / `head.bin` | existing MTP head weights (e.g. dequantized `mtp.fc_hidden`/head rows) | the head being corrected; only the top-K rows referenced by the cache are read. `[V, d]` F32/F16/BF16. |

`data/draft_vocab.bin` (int32 token ids) can restrict the fit to the engine's draft subset via
`--vocab`; otherwise the token ids in the artifact are exactly the distinct top-K ids.

## CLI

```sh
# rank-16 adapter (default) + out-of-sample verification report
python3 mtp_calib.py fit \
  --taps tap.bin --logpos run.tsv --head head.safetensors \
  --out mtp_calib.safetensors --report fit.json --require-gain

# independent re-check of the artifact against another (or the same) cache
python3 mtp_calib.py verify \
  --artifact mtp_calib.safetensors --taps tap.bin --logpos run.tsv \
  --head head.safetensors --report verify.json

# int8 head scale / zero-point calibration instead of a low-rank adapter
python3 mtp_calib.py fit --taps tap.bin --logpos run.tsv --head head.bin \
  --head-dtype f16 --mode scale-zp --group 32 --format binary \
  --out mtp_calib.bin

python3 mtp_calib.py info --artifact mtp_calib.safetensors
python3 mtp_calib.py selftest --out /tmp/mtp-calib-selftest     # synthetic cache, fit, verify, assert gain
python3 -m unittest -v test_mtp_calib                            # 7 stdlib unit tests
```

`fit` shuffles positions with a fixed seed and holds out `--eval-frac` (default 0.3) **before**
fitting; the reported `eval` numbers are out of sample.  `--require-gain` makes it (and `verify`)
exit 2 if top-1 agreement does not improve.  Useful knobs: `--max-samples` (default 4096, evenly
spaced over the cache), `--fit-samples`, `--eval-samples`, `--rank` (16), `--nnz` (32 nonzeros per
A row), `--ridge`, `--weight flat|rank|exp`, `--refine-steps`, `--tap-mode`, `--window` (8).

## What is fitted

**Adapter mode.**  `A` is a seeded sparse sign projection (`rank × dim`, `--nnz` nonzeros/row,
values ±1/√nnz).  For each draft token `t` the tool solves a small ridge regression on the
features `[1, A·h]` against `target_logp(t) − base_logit(t)` using only that token's observed
top-K rows:

```
corrected_logit[t] = base_logit[t] + bias[t] + B[t] · (A · h)
```

`B` and `bias` are stored, `B` rounded to the fp16 the GPU reads, so CPU verification matches the
HIP kernel bitwise on the correction.  `--refine-steps N` optionally gradient-refines A's nonzero
entries on a subsample and refits B.  A random-feature A is intentional: it keeps fitting O(obs ×
rank²) with pure Python and keeps the GPU apply to a 16×dim matvec; the held-out report tells you
whether the resulting rank-16 correction actually helps.

**Scale/zp mode.**  The selected head rows are quantized per group of `--group` vocabulary rows to
int8 (`dequant = code*scale − zp`).  For each group a 2×2 least-squares fit of `scale, zp` maps
`Σ code·h` and `Σ h` onto the target logits; a per-token `bias` absorbs the per-row logsumexp
offset that a weight-level zero-point cannot express.  The artifact stores the codes, group
scale/zp, bias and token ids.

## Artifacts

`safetensors` (default) — header with `__metadata__` (mode, rank, dim, vocab, group, source
sha256s, fit settings, `payload_sha256`) and these tensors:

| mode | tensors |
| --- | --- |
| adapter | `token_ids I32[V]`, `A F32[16,dim]`, `B F16[V,16]`, `bias F32[V]` |
| scale-zp | `token_ids I32[V]`, `codes U8[V,dim]`, `scale F32[G]`, `zero_point F32[G]`, `bias F32[V]` |

`--format binary` writes the same tensors with a `MTC1` header (magic, version, mode, rank, dim,
vocab, group, reserved, metadata length, JSON metadata, payload).  Both are read by `verify` and
`info`; a changed byte in the payload is rejected via `payload_sha256`.

## Verification report

Per evaluated position, logits are compared only on the tokens the target actually put in its
top-K: top-1 greedy agreement with the target argmax, top-K recall, softmax NLL of the target
token over that observed set, logit MSE against the target log-probabilities, and an expected
number of accepted tokens per window, `E = (1 − a^W)/(1 − a)` with `a` the top-1 agreement and
`W = --window`.  NLL/MSE are diagnostic (log-probabilities carry a per-row offset); acceptance
and top-1 are the pass/fail quantities.  The synthetic selftest builds a cache whose corruption
is exactly rank 16 and asserts a ≥0.5 out-of-sample top-1 gain.

## Inference side

`engine/src/kernels/cuda/mtp_calib_gfx906.hip.h` is the opt-in gfx906 apply path, compiled clean
with `hipcc -O3 --offload-arch=gfx906` (no `-ffast-math`, no engine changes):

* `mtp_calib_apply<RANK=16>(h, logits, A, B_bits, bias, token_ids, d_feat, W, D, V, V_FULL, stream)`
  — computes `f = A·h` in one kernel (one wave per window row, wave64 DPP/shfl reduction) and
  scatters `bias + B·f` into the existing logits buffer in a second kernel.  `d_feat` is
  caller-owned device scratch of `8*RANK` floats.
* `mtp_calib_lowbit_apply(codes, scale, zp, bias, ...)` — decodes the int8 head rows and adds the
  calibrated logits for the draft subset.

Both take `void* stream`, allocate nothing and sync nowhere; the engine keeps its default path
unchanged when the header is not included.
