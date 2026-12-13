# Draft-vocabulary optimization from Strata PR #5361 — research notes for this box

Date: 2026-11-25. Scope: research only; no source files changed, no GPU used, nothing downloaded.

Sources:
- Patch: `research_notes/MI50 Flash Next speed/pr5361.diff` (line numbers below refer to that file).
- Port checklist: `research_notes/MI50 Flash Next speed/pr5361_port_checklist.md`.
- Local tool and docs: `/root/gfx-build/portfolio/mi50-strata/tools/draft_vocab.py` (same file as
  `/root/strata-ab/src/Strata/tools/draft_vocab.py`, md5 `824691f8c6b9`), `.../include/strata/spec/draft_vocab.hpp`,
  `docs/DETAILS.md`, `docs/release-notes-0.2.7.md`, `docs/COMMUNITY_BENCHMARKS.md`.
- Production config: `/root/strata-ab/configs/flashnext-iq3s-abliterated.json`; bench configs under
  `/root/gfx-build/strata-scratch/p6/bench/...` and `.../p8/...`.

## 1. What the patch actually claims

- "From f18 on, `--mtp-draft-vocab` is a German/English subset of 66,829 ids" (line 48).
- f18 step: "+ German/English draft vocabulary (`--mtp-draft-vocab`, 66,829 ids) | 107.5 | 70.6 | 77.0 | bit-identical"
  (line 159). The previous state f10 was 104.7 / 61.2 / 71.6 tok/s, so the attributed delta is +2.7% code,
  +15.4% German prose, +7.5% long10k on *their* machine/model/config.
- "The draft vocabulary raises prose acceptance from 65 of 128 to 80 of 130" (line 167). Code acceptance did **not**
  change (116 of 144 in every state); long10k went 93/154 -> 97/155.
- Text hashes (first 8 hex of SHA-256 of each answer): code `d0f87379`, prose `294fcadd`, long10k `84a03701` for
  f0, f7, f10, f18, f22, f25, f27, including f18 with the new vocabulary (lines 76-87). "Bit-identical" means
  same text hash as f0; the patch's own caveat is that long10k text can vary with pipeline timing in the stock
  engine (Known issues, lines 346-349).
- Run config is `--spec 3 --kv int8 --layer-split 24 --pipeline-windows 2 --max-context 10240`, model
  *OrcaRouter Qwen3.8 Flash Next Uncensored IQ3_M*, 2x MI50 32 GB, engine 0.2.8 (+ re-run on 0.2.9), card 1 on
  PCIe 3.0 x4 (lines 23-48, 88-112). Our config is **not** this: `--spec 2 --kv fp16 --layer-split 27`,
  uncensored IQ3_S pack, engine 0.1.58-era tree, 204,800 context. Do not import their flags.
- The patch explicitly limits scope: "Not measured here: more prompts, other models, a single card, other HIP
  targets, and CUDA/SYCL/Metal on hardware" (line 112). It contains **no PPL measurement** for the draft vocab.

## 2. Where `tools/draft_vocab.py` is and how the file is derived

The tool is not in the patch; the patch says so: "It is not part of this branch" (line 219). Local copies:

| Path | Notes |
| --- | --- |
| `/root/gfx-build/portfolio/mi50-strata/tools/draft_vocab.py` | 6,751 B, md5 `824691f8c6b9`. Also in `/root/strata-ab/src/Strata`, `Strata-0212`, `Strata-0242`, `Xolotl*`. |
| `/root/gfx-build/portfolio/mi50-strata/.worktrees/next/terminal/tools/draft_vocab.py` | 7,352 B, md5 `e02ec922acd6`; adds `--add arabic`, otherwise the same algorithm. |
| Upstream `main` (`raw.githubusercontent.com/Niko1221/Strata/main/terminal/tools/draft_vocab.py`) | Same as the `.worktrees/next` copy — still **no** `--hunspell` option. |

### Derivation (from the local tool, lines 91-146)

1. `Tokenizer.from_gguf(--gguf)` reads only the GGUF **metadata** (`tokenizer.ggml.tokens`, `.merges`, `.pre=qwen35`,
   token types); it does not load weights and needs no GPU. Our local GGUF/pack tokenizer has 248,320 tokens
   (ids 0..248319).
2. `--base FILE` loads a previous subset as a flat int32 array; every id must be in `[0, n_vocab)`.
3. `--add` selects whole Unicode scripts by code-point ranges (han, kana, hangul, cjk_punct, cjk, cyrillic, and in
   the newer copy arabic). A token qualifies only when its bytes decode as whole UTF-8 text and it is not special.
4. `--corpus FILE...` tokenizes each UTF-8 file as plain text (no special tokens), counts token occurrences, and
   `covering()` sorts ids by descending count with lower id winning ties, adding ids until the cumulative share
   reaches `--coverage` (default 0.99). `outside()` prints the share of corpus occurrences outside the base and
   outside the result.
5. `added = [i for i in range(n) if i not in base and (script match or in covering-set)]` and
   `ids = base + added`. **Base ids keep their original order; added ids follow in ascending id order.** No
   negative ids, no duplicates, no re-sorting of the base. `--stats` prints per-script counts.
6. `--out` writes `array('i', ids).tobytes()` — little-endian raw `int32`, **no header, no version, no checksum**.

### Format on disk

- `N = file_size / 4` ids; file size must be divisible by 4. The engine (`mtp.cpp` `set_draft_vocab` path) reads
  the raw bytes, checks `raw.size() % 4 == 0`, copies them to the device as the subset's `sub_to_id` map and
  gathers one main-head weight row per id into a smaller draft head. A token outside the subset can **never be
  drafted**, but the verifier still samples from the full vocabulary.
- Missing file = startup error when an explicit `--mtp-draft-vocab` is given; without the flag the engine uses
  `<--mtp DIR>/draft_vocab.bin` (`draft_vocab.hpp:23-32`).

### The PR's exact recipe

Per patch lines 218-219: built from the model's GGUF with `tools/draft_vocab.py`, using the German (`de_DE_frami`)
and English (`en_US`) hunspell dictionaries at coverage 0.999, on top of a **German base subset**; output
`draft_vocab_de_en.bin`, 66,829 ids. The local tool has no hunspell-specific parser, so the most plausible reading
is that the dictionary word lists were supplied as `--corpus` files (or a newer/private tool variant did so); that
is an inference — the exact script and the 66,829-id file are not in the patch or any local clone. Reproducing that
exact file is therefore **not possible from this box as-is**.

## 3. What the current draft-vocabulary files are

`/root/strata-ab/data/draft_vocab_en.bin` **does not exist** on this box (the `data/` dir holds only expert profiles,
`mtp/`, `packs/`, `ppl/`). The production path in the config is `/src/data/draft_vocab_en.bin`, a container path not
mounted here; the bench logs show the same path. The byte-identical shipped file in every local clone is the best
identification of what that path points to:

| File | Size | Ids | md5 | Detail |
| --- | ---: | ---: | --- | --- |
| `/root/strata-ab/src/Strata/data/draft_vocab_en.bin` (and all clones) | 162,100 B | 40,525 | `f674c9341b56f3f8c495f67daac6fd7c` | English/code subset; ids unique, 0..248319, all valid for the 248,320-token vocab; first ids 0..11. |
| `/root/strata-ab/data/mtp/rt/draft_vocab.bin` | 425,196 B | 106,299 | `4135aad364e18d71caec866dc37d34e7` | Default subset used when no explicit flag is given; includes CJK/Cyrillic etc. |
| `draft_vocab_fr.bin` / `draft_vocab_cyrillic.bin` | 184,844 / 235,852 B | 46,211 / 58,963 | — | Other shipped language subsets. |

So "English only" in the production config means the 40,525-id shipped subset. The PR's 66,829-id German/English
subset and its German base are not present locally.

## 4. Can a larger English/code vocabulary be generated locally, with no downloads?

**In principle yes, not with the documented recipe as-is.**

Available locally:
- The production GGUFs: `/root/strata-ab/models/sc117-abliterated/IQ3_S/...-00001-of-00002.gguf` (55 GB) and
  `...-00002-of-00002.gguf` (28.8 GB), plus the pack tokenizer `vocab.json`/`merges.txt`. The tool reads GGUF
  metadata only, so no GPU and no weight download are needed.
- A local English word list: `/usr/share/dict/american-english` (104,334 lines; 985 KB). No hunspell `.dic`
  files, no `de_DE_frami`, no `en_US`, no German word list anywhere under `/root/gfx-build` or `/root/strata-ab`.
- Local code/prose corpora: Strata sources (`/root/strata-ab/src/Strata`, ~202 MB), Strata docs (~15 MB), and the
  many repo copies under `/root/gfx-build/portfolio/`. Use a small, fixed subset for reproducibility; record paths
  and a sha256 of the concatenated corpus.

Blockers:
- The system Python lacks the `regex` module; running `python3 draft_vocab.py --gguf ... --stats` fails with
  `ModuleNotFoundError: regex`. There is no venv and no cached wheel/deb on this box. Installing it would be a
  download/environment change, out of scope here. On the production box, use an existing venv that has `regex`.
- Without hunspell dictionaries the PR's 66,829-id file cannot be reproduced. A locally generated substitute must
  be treated as a **new experiment**, not a port of #5361.
- If `regex` is unavailable, an offline fallback is to build a subset directly from the GGUF token strings
  (script/ASCII-Latin selection, or a stdlib-only approximate pre-tokenizer over a code corpus). That is not the
  documented `covering()` algorithm and needs its own gates.
- The existing 106,299-id default subset is a zero-generation "larger vocabulary" arm worth testing as an upper
  bound; it adds all scripts, not just English/code, and increases draft-head VRAM/time.

## 5. Concrete experiment for this box

No build is needed: this is a config + data-file change only. Do **not** overwrite
`/src/data/draft_vocab_en.bin`; write candidates to new names (e.g. `/src/data/draft_vocab_en_code_XXk.bin`) and
copy the production config to a new file for each arm.

### Arms

- **A (control):** current config unchanged, `--mtp-draft-vocab /src/data/draft_vocab_en.bin` (40,525 ids).
- **B (candidate):** only that one argument points at a locally generated English/code file built from the 40,525-id
  base plus a fixed local corpus (English word list + selected code/docs) at coverage 0.99–0.999. Record its id
  count, sha256, corpus paths and the exact command. Optional **C:** existing 106,299-id default subset, to see
  whether any larger subset helps at all.

### Config changes (only these)

In a copy of `/root/strata-ab/configs/flashnext-iq3s-abliterated.json`, change only the `--mtp-draft-vocab`
value. Keep `--spec 2 --spec-min-p 0.5 --kv fp16 --kv-resident 32768 --layer-split 27 --pipeline-windows 2
--lookup-chain 3 --max-context 204800 --prefill auto --expert-cache auto --trim-stage-weights`. Do **not** add
the PR's `--kv int8`, `--spec 3`, `--layer-split 24`, `--resident-experts`, or any new env switch. For quality
runs add `--adapt-every 0` (and for diagnosing text drift, `STRATA_IQ_MT_MIN=1`); for A/B speed runs keep the
production adaptive tier identical in both arms. No `STRATA_SPEC_PROB`/`STRATA_SPEC_COUPLED` (they are opt-in and
change sampled-request behavior; Strata docs say they are not reliably faster).

### Offline pre-flight (no GPU)

- `size % 4 == 0`; ids unique and in `[0, 248319]`; base ids preserved in the same order; record sha256.
- Compare candidate vs control id sets (added/removed counts) and check that no special/control ids were dropped.

### Gates

1. **Text hash (hard gate):** temperature 0, seed 42, same fixed prompts, SHA-256 (first 8 hex) of each reply
   must equal the A-arm baseline on code, English prose, a German prose prompt, and a long (~57k) prompt. The
   patch's hashes (`d0f87379`, `294fcadd`, `84a03701`) are for their model/config and are **not** our expected
   values — capture our own baseline first. If B differs, rerun with `STRATA_IQ_MT_MIN=1` to separate IQ
   one-token/multi-token rounding from any real distribution change; if it still differs, reject.
2. **PPL (hard gate):** with `--adapt-every 0`, `|dPPL| <= 0.3%` vs our local baseline 10.4986. Expect no change,
   since target logits are untouched; the patch supplies no PPL number.
3. **Acceptance:** parse `drafts accepted X of Y` from `engine.log` per request. No arm may lose more than 1 pp
   versus A on code/long prompts; for a keep you want a clear gain on a prose/German prompt, comparable to the
   patch's 65/128 -> 80/130 (+11.7 pp). Our local baseline logs already show ~70% acceptance at `spec 2`
   (e.g. `p8/speed61/engine.log`: 297/416, 444/577, 474/628).
4. **tok/s:** paired, interleaved A/B, >=3 rotated rounds, same prompts and context, median improvement >=3% and
   95% paired CI lower bound >0 to keep. If the CI lower bound is only > -2%, treat as neutral (the lab's
   "exabit rule") and prefer the smaller/simpler file.
5. **VRAM/startup:** engine must start with the same `--kv-resident 32768` and 204,800 context; watch for
   "the draft head does not fit" (larger subset = more head rows). Record ready time and any OOM.
6. **Sampled traffic smoke test:** one temperature>0 prompt with a fixed seed per arm; Strata docs promise the
   default exact-match rule keeps the target's token, but reproducibility with the adaptive tier is not guaranteed.

### Rollback

1. Stop the B server, restore the original config (or point `--mtp-draft-vocab` back to
   `/src/data/draft_vocab_en.bin`), restart. No rebuild, no model change.
2. Keep the original 40,525-id file untouched so rollback is one line; leave the candidate file unused or delete
   it after the result is recorded. If the engine will not start with B, this is the immediate fallback.
3. Append results (ids, hashes, PPL, acceptance, tok/s, CIs, verdict) to this notes file or the local RESULTS log;
   never change the production config in place without a backup.

## 6. Risk assessment: does this change the output distribution?

**Direct answer: it should not change the model's distribution; it changes only which guesses the draft layer may
offer. The observed risks are speed/VRAM and IQ-reproducibility, not a changed target distribution.**

Evidence:
- Tool docstring (and `docs/DETAILS.md` "Draft layer"): the engine "computes the draft logits over those rows
  only: a smaller head is faster and takes less VRAM, but a token outside the subset can never be drafted." Every
  draft is still verified by the full target model.
- Patch's own claim: f18 (the 66,829-id vocabulary step) is listed as "bit-identical" with hash `d0f87379` /
  `294fcadd` / `84a03701` (lines 159, 77-87); only acceptance/speed changed. That is evidence for *three greedy
  requests on one model*, not a universal proof.
- Strata docs, `docs/DETAILS.md` "Sampled drafting": "With temperature above 0 the engine keeps a draft only when
  it equals the token the model sampled for that position ... greedy requests (temperature 0) are never touched
  and stay byte-identical." `STRATA_SPEC_PROB=1` is the opt-in rejection-sampling rule under which "every token
  is distributed exactly as without drafts" (text for a seed then depends on drafts). It is off by default and
  documented as not reliably faster; leave it off.
- Counter-risk on IQ packs: `docs/DETAILS.md` "Reproducible output" warns that with IQ models the CPU rounds
  one-token expert groups differently from multi-token groups, so the same prompt at temperature 0 can end in a
  different, equally good answer when drafting, cache state or conversation state differs; `STRATA_IQ_MT_MIN=1`
  removes that dependence at -1..-3% IQ3_S decode. Our model is IQ3_S, so hash equality must be tested locally
  rather than assumed from the patch.
- Larger subset has a cost: bigger draft head (more gathered rows, more VRAM, more work per draft step). The PR's
  f18 gain came from higher acceptance on German prose; our traffic is mostly English/code, and their code
  acceptance did not move at all. Expect little upside on our workload.
- The patch also warns that the long10k text depends on pipeline timing in the stock engine (~1 in 9 runs),
  so use code/prose hashes as the primary text gate and treat a long10k mismatch with suspicion only if repeated.
- `docs/COMMUNITY_BENCHMARKS.md` asks for draft vocabularies to be reported with hashes or reproducible
  preparation steps — record the sha256 and command for any candidate.

## 7. Recommendation

This is a one-line, reversible config experiment, so it is cheap to try, but it is **not** the main win in #5361
and the PR's numbers should not be copied onto this box. The measured gain there was on German prose; our service
is mostly English/code, already uses a 40,525-id English subset, and runs a different engine/quant/config.

Recommendation: **defer behind the kernel port, then run one A/B only if baseline text hashes and PPL are
recorded.** First test the zero-download arm (existing 106,299-id subset) or a locally generated English/code
subset once a Python env with `regex` is available. Keep it only if text hashes and PPL are unchanged and a
paired A/B shows >=3% decode with 95% CI lower bound >0 (or a clear acceptance gain on the prose/German prompt).
Otherwise revert the single config line and keep the current file. Do not attempt to reproduce the exact 66,829-id
file without the hunspell dictionaries and the exact tool version; no downloads were used in this research.
