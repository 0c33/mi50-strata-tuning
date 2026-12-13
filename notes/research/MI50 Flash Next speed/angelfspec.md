# AngelSpec for Strata gfx906 / 2×MI50 / Qwen3.8-Flash-Next

Research notes, 2026-11-27. No source files modified, no GPU used. Every claim about Strata below is
**unconfirmed static analysis** (file reads + grep) unless it is a direct quote of the repo docs;
no new measurement was made for this note. Follow `AGENTS.md`: opt-in, default path byte-identical,
no claim without a measurement.

## 0. Bottom line

1. **The name is not ambiguous.** `AngelSpec` is a real Tencent Hunyuan AI Infra project: repo
   `github.com/Tencent/AngelSpec`, paper **arXiv:2607.25852** ("AngelSpec: Towards Real-World High
   Performance Inference with Speculative Decoding", v2 2026-07-29), docs `angelspec.readthedocs.io`.
   A second paper, **arXiv:2611.34776** (DFly2, 2026-11-25), is the follow-up. The Chinese coverage
   (Tencent Cloud article 2026-07-30) confirms it.
2. **AngelSpec is a *training* framework, not an inference engine.** The transferable inference-side
   ideas are **D-cut** (adaptive verification budgeting: prefix-survival estimate + profiled cost),
   the **DFly** block-drafter architecture, and the **acceptance-aligned losses / TTT** recipe. There
   is no new acceptance rule: verification is standard lossless speculative sampling.
3. **No compatible checkpoint exists** for Qwen3.8-Flash-Next (or Qwen3-Next). Released drafters are
   for Qwen3-8B, Hy3-A21B, Hy4/Hy4-flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash. The Qwen3-8B MTP
   checkpoint is dimension-bound to a different target; it cannot be loaded into a Qwen3.8-Flash-Next
   MTP slot.
4. **Strata already implements most of the useful part.** `include/strata/spec/window_rule.hpp:77-116`
   `AdaptiveGate` is a request-local D-cut analogue (prefix survival from draft confidence + cost
   per committed token); `DraftPolicy` has measured cost curves; `src/spec/controller.cpp` is a
   cost/expected-utility controller that appears **unwired** (grep found it only in its own
   header/cpp/test). Strata's `--draft dflash2` is **not** Tencent DFly2 — it is a tuned copy of
   Inco AI's `Qwen3.8-Flash-Next-DFlash2` (`docs/DETAILS.md:1404-1408`).
5. **Recommended first step:** do not port a checkpoint and do not train anything. Add an opt-in,
   MTP-only, *request-local D-cut* window rule (calibrated survival from the draft's own `dprob`
   plus Strata's measured cost curve), wired at the two existing `choose_window` call sites. Keep
   the verifier untouched. Gate with exactness tests first, then A/B on the MI50s. Expect a small
   gain here: D-cut's published +15.7 % needs concurrency 48–64, which this 2-card engine does not
   have.

## 1. What AngelSpec actually is

| Item | Finding |
|---|---|
| Repo | `github.com/Tencent/AngelSpec` (created 2026-07-23; v0.1.0 2026-07-29, v0.2.0 2026-11-18 adding DFly2) |
| Paper | arXiv:2607.25852v2, Tencent Inc.; authors Hong Liu, Rui Cen, … Guanghua Yu, Jianchen Zhu |
| Companion papers | D-cut arXiv:2607.14647; DFly2 arXiv:2611.34776; DFlash arXiv:2602.06036; DSpark arXiv:2607.05147; LK losses arXiv:2602.23881; D-PACE arXiv:2605.18810 |
| Docs | `angelspec.readthedocs.io` — "Speculative Decoding", "The Draft-Model Family", "MTP", "Checkpoint Conversion", "Quickstart" |
| Hardware base | Built on TorchSpec (LightSeek Foundation); inference workers stream target hidden states to training workers over Mooncake RDMA; FSDP2; 8 GPUs for the Qwen3-8B quickstart (4 inference + 4 training) |
| 7 draft arches | DFly2, DFly, DFlash, DFlare, Eagle3, DSpark, MTP — switch by config |
| HF collection | `huggingface.co/collections/AngelSlim/angelspec` |

This is distinct from **AngelSlim** (`github.com/Tencent/AngelSlim`), the compression toolkit that
*contains* AngelSpec as a submodule, and from Tencent's "Angel" PTM/MLIR names. If someone says
"AngelSpec inference", they almost certainly mean DFly/DFly2 + D-cut from these papers.

## 2. The algorithm (what could actually be adapted)

AngelSpec is a *system* of three pieces. None of them changes the target distribution.

### 2.1 MTP + TTT (short-horizon, high-entropy chat)

- The drafter is a **native MTP module attached to the target**: it reuses the target's token
  embedding and frozen `lm_head`, consumes the target's **last** hidden state only. It is *not* a
  separate small LM.
- Shared-parameter, multi-depth unrolling (paper §2.1, eq. 1–2): one physical MTP Transformer layer
  and projection are reused for logical depths `k = 0..D-1`. Input at depth `k` is
  `W_proj[RMSNorm(h^(k-1)); RMSNorm(E(x̃_k))]`, then one Transformer layer, then `q_k = softmax(W_lm h^(k))`.
  For `k≥1`, `x̃_k` is the previous depth's **own prediction** during rollout.
- **TTT (Training-Time Test, paper §2.2)** is EAGLE-3's idea applied to this MTP block: train on
  self-generated trajectories with a growing depth-indexed draft KV cache and a
  causal-prefix-plus-diagonal attention pattern. Target backbone and `lm_head` stay frozen; MTP
  inputs are detached.
- Losses (paper §2.3): forward/top-k KL → adaptive KL–TV blend (`λ = exp(-η sg[α])`) → negative
  log-overlap `L_LK^α = -log(α+ε)` as cold start → **end-to-end TV** on expected accepted length
  `L_e2e = 1 - (1/|I|D) Σ_i Σ_m Π_{k≤m} α_{i,k}`. `α(p,q) = Σ min(p,q) = 1 - TV`. Paper uses
  `K=10000` teacher top-K support. Training data = target-model rollouts over a diverse mixture
  (incl. long code-agent trajectories).
- Published effect on Hy3-A21B, `D=3`: T=0 average acceptance 52.8 % → 66.4 %, MAL 2.58 → 2.99;
  T=0.9 51.3 % → 63.3 %, MAL 2.54 → 2.90. First-position rate almost unchanged (0.799→0.814),
  deep positions improve most (p3 0.266→0.524).

### 2.2 DFly / DFly2 (long-horizon, code/math)

- **DFly** (v0.1 paper §3): block-parallel proposer, **block size B=8** (7 drafts + 1 target bonus
  token), 5 draft layers. Hybrid target conditioning: shared FC context `c_t = W_fc[h_t^(1);…;h_t^(T)]`
  plus per-layer softmax fusion `f_t^(i) = Σ_j α_j^(i) h_t^(j)`, combined as `g_t^(i)=RMSNorm(c_t+f_t^(i))`.
  A small **hidden-correction head** runs left-to-right after the parallel backbone:
  `ẑ = z + SwiGLU([z̃; e_{prev}])`, so each block position is conditioned on the realized
  predecessor (paper eq. 15). A cheaper Markov variant `q_i = softmax(U_i + W1[x_{i-1}]W2)` was
  ablated and was slightly worse. Result: Hy3-A21B MAL 4.79 vs DFlash 3.69 / MTP 3.00; Qwen3-8B
  MAL 5.41 vs DSpark 5.32 / DFlash 4.57 / MTP 3.24.
- **DFly2** (v0.2, arXiv:2611.34776) is for *natively sparse* targets only. Each draft layer pairs
  with a sparse target layer and **shares its KV cache (KV Share) and its indexer's top-k positions
  (Index Share)** — no drafter cache, no scoring pass, constant ~2K keys per token. Paired layers /
  top-k: DS-V4.1-Flash `[28,32,36]` k=512, GLM-5.3-Flash `[35,39,43]` k=512 pools of 4,
  Hy4-flash `[33,37,41]` k=2048. 5-layer drafter (0.85B in Hy4-flash, 3.3B in Hy4). Beat same-recipe
  DSpark by 3.9–10.5 % general and 10.0–31.5 % long/agentic; best decode speedup 4.55×
  (Hy4-flash, ALB, greedy, c=1), best end-to-end 2.51× (CodeSpan 64K). All measured by the authors
  on H20/H200; no independent reproduction. **Not applicable to Qwen3.8-Flash-Next** (dense attention,
  no exposed sparse indexer in Strata's engine).

### 2.3 D-cut — the part that matters for Strata

Paper §4, companion arXiv:2607.14647. Verification is treated as a **shared batch-level resource**.

- Batch of `B` requests; request `i` drafted `D` tokens; retaining `n_i` drafts costs `n_i+1` verify
  positions; global budget `K = Σ_i (n_i+1)`.
- Per-request estimated progress (eq. 19–21): `Â_i(n) = Σ_{k=0}^{n} s_{i,k}`, with prefix survival
  `s_{i,k} = Π_{t≤k} c_{i,t}` from the drafter's per-token confidence `c_{i,t}`.
- Global keep depths: select the top-`K` scores across all requests; because `s_{i,k}` is
  non-increasing in `k`, this yields **contiguous prefixes with no holes**.
- Budgets restricted to `ρ ∈ {0.25, 0.5, 0.75, 1.0}`,
  `K_ρ(B) = max(B, ceil(ρ·B·(D+1)))`; at startup profile step latency `C(B,ρ)`; at runtime choose
  `ρ* = argmax_ρ U(B,ρ)/C(B,ρ)` (eq. 22–24).
- **Correctness:** only changes how far a draft is evaluated; retained tokens still go through the
  original target verification. Under the deterministic-draft, target-only verification protocol,
  target output distribution is preserved exactly. D-cut explicitly does *not* guarantee a gain for
  every batch.
- Results: Hy3-295B-A21B TP=8, 8×H20, live traffic, c48/56/64: +3.0/+9.2/+15.7 % throughput
  over DFly; MAL 2.50→2.46 (≈1.5 %), at c64 2.50→2.43 with +15.7 % throughput.
- Limits admitted by the authors: selector overhead, only piecewise CUDA graphs, budget selection
  not yet off the critical path.

### 2.4 Draft shape and acceptance rule

- **No tree**. MTP = short **linear chain** `D=3` (ablations `D=4`); DFly/DFlash/DSpark = one
  **flat block** of 8 positions verified in parallel with a left-to-right correction head. D-cut
  prunes the block suffix to a contiguous prefix.
- Acceptance is the standard lossless rule (Leviathan et al. / Chen et al.): accept the longest
  prefix the target agrees with; on first rejection emit the target's own bonus token from the
  residual; discard the suffix. Greedy = argmax match. Stochastic = rejection sampling with the
  drafter's exact proposal law `q`. AngelSpec introduces **no new verification test** — its
  contribution to acceptance is on the *training* side (TV/LK objectives make `q` closer to `p`,
  raising `α`) and on the *budget* side (D-cut).

## 3. Differences from neighbouring methods

| Method | Draft | Novelty vs AngelSpec | Published numbers (authors) |
|---|---|---|---|
| **EAGLE / EAGLE-3** | Feature-space autoregressive drafter; EAGLE-3 introduced TTT | AngelSpec's MTP+TTT reuses EAGLE-3's TTT principle but applies it to the **target's native MTP layer** with shared parameters and frozen target head; adds acceptance-aligned losses and dual-drafter specialization. AngelSpec trains Eagle3 as one of 7 arches, but it is not the headline. | EAGLE-3 (external): up to ~5× on some models; not in AngelSpec's tables |
| **Medusa** (ICML'24) | Multiple parallel heads + tree-style verification | AngelSpec uses one block backbone with a single sequential correction head, **no tree**; no Medusa-style candidate tree, accepts only a single prefix chain | Not benchmarked in AngelSpec |
| **MTP (native, e.g. DeepSeek/Qwen3-Next)** | Attached prediction layer(s), normally teacher-forced | AngelSpec fixes train/infer mismatch with TTT rollout + target-rollout data + LK/e2e-TV; Strata uses the vendor-trained native MTP head unchanged | Hy3 MAL 2.58→2.99 after TTT |
| **DFlash** (arXiv:2602.06036) | Block diffusion; all draft positions share one projected multi-layer target context, bidirectional attention | DFly adds per-layer target fusion and a predecessor-conditioned correction head; DFlash is the baseline and is also trained by AngelSpec | Qwen3-8B MAL 4.57; Hy3 3.69 |
| **DSpark** (arXiv:2607.05147) | DFlash backbone + low-rank Markov bias + accept-rate head; confidence-scheduled semi-AR | DFly's Markov head follows DSpark; DFly's hidden-correction head beat it (Hy3 4.60 vs 4.56 in ablation). Both DSpark and D-cut treat verification as a batch resource; AngelSpec integrates D-cut | Qwen3-8B MAL 5.32 |
| **DFly2** (arXiv:2611.34776) | Block-parallel, shares sparse target KV + indexer picks | v0.2 successor to DFly; only for natively sparse targets | 4.55× decode single-request, 2.51× end-to-end; +62/+81 % throughput at 64K |
| **Nightjar** (arXiv:2512.22420, 2026) | Existing draft model; **no drafter training** | Resource-aware: contextual multi-armed bandit picks speculative length from load, **disables speculation** when unprofitable and offloads the draft to CPU to free KV cache. Confidence/acceptance-driven D-cut vs load-driven Nightjar; different objectives | Up to +14.76 % throughput / −20.18 % latency (ScienceDirect v5); +27.29 % vs AR average (v3/v4); 7B on 4090, 13B on A100, vLLM. |

Note the hardware/metric mismatch: all AngelSpec numbers are Hy3/Hy4/H20/H200 TP=8 with batch
concurrency 4–64. Nothing in these papers was measured on gfx906, 2×16 GB, or at c=1–2.

## 4. Checkpoint availability for Qwen3.8-Flash-Next

- AngelSpec collection contains exactly these drafters: `Hy4-flash-DFly2-B6`, `DS-V4.1-Flash-DFly2-B6`,
  `GLM-5.3-Flash-DFly2-B6`, `Hy3-DFly-Block8`, `Hy3-DFly-Block8-Think-High`, `Hy3-MTP-TTT3`,
  `Qwen3-8B-DFly-Block8`, `Hy3-DFlash-B8`, `Hy3-DFlash-B16`, `Qwen3-8B-MTP-TTT3`.
- `Qwen3-8B-MTP-TTT3` and `Qwen3-8B-DFly-Block8` are for **Qwen3-8B**, not Qwen3.8-Flash-Next.
  Their model card says BF16, 8B params, trained 10 epochs on Open-PerfectBlend target rollouts,
  MTP 3 tokens / DFly 8 tokens, served via vLLM PR 50246. An MTP head is dimension- and
  tokenizer-bound to its target: it cannot be dropped into Strata's Qwen3.8-Flash-Next MTP slot.
- No `Qwen3-Next` or `Qwen3.8-Flash-Next` drafter appears in the collection; AngelSpec docs list
  training examples only for Qwen3-8B (`examples/qwen3-8b-dfly`, `qwen3-8b-mtp`, `qwen3-8b-dspark`).
- Strata's own DFlash2 pack is `docs/DETAILS.md:1404-1408`: a Strata-tuned copy of
  `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0), with a Q4_0 selector variant from
  `nazeshinjite/...`. It is dimension-compatible with the target, but it is **not** Tencent's
  DFly/DFly2 and carries no AngelSpec acceptance-aligned training guarantee.
- Training an AngelSpec drafter for this target is not realistic on the current box: AngelSpec's
  quickstart expects 8 GPUs (4 inference/4 training), BF16, vLLM hidden-state hooks, Mooncake RDMA;
  the MI50s are 16 GB gfx906 with no BF16/fp8. It would also change drafter weights (still lossless
  at the output, but a different machine/quality project).

**Answer to the MTP-head question:** yes — keep Strata's existing native MTP head as the proposer
and borrow only AngelSpec/D-cut's *acceptance-aware scheduling and confidence calibration*. The
MTP chain already emits a per-draft probability and is self-conditioned at inference, so the
required inputs already exist. No checkpoint port, no training, no weight change.

## 5. Strata code map (static analysis; file:line)

| Concern | Anchor | Reading |
|---|---|---|
| Opt-in CLI flags | `src/program/generate.cpp:867-1013` | `--spec`, `--spec-min-p`, `--draft`, `--draft-conf`, `--draft auto`, `--draft-cap` |
| Serve-mode window selection | `src/program/generate.cpp:19043-19088` | `prepare_gated_window` / `choose_window(wr)` at `:19061`; DFlash2 gate override at `:19062`; suffix-policy at `:19067-19087` |
| Serve-mode observation | `src/program/generate.cpp:19498-19531` | `observe_committed`, `policy.observe_probs(dwin_s,T_mtp-1,a)` at `:19517`, `df2_gate.observe(...)` at `:19518-19520`, `a` committed at `:19530-19531` |
| CLI window selection | `src/program/generate.cpp:20872-20894`, `21064-21101` | cost-aware chain setup; `choose_window(wr)` at `:21085`; suffix policy `:21090-21100` |
| CLI observation | `src/program/generate.cpp:21287`, `:20921-20940` | `observe_probs(dwin, T_mtp-1, a)`; chain rule installed at `:20939-20940` |
| Serve chain rule | `src/program/generate.cpp:14119-14125` | `policy.keep_draft(chain_st, idx, pj, S_mtp)` |
| Window rules | `include/strata/spec/window_rule.hpp:16-71` | `WindowRuleIn`, `cost_window_applies`, `mtp_q_applies` (`:36-38`), `choose_window` (`:57-71`) |
| Request-local D-cut analogue | `include/strata/spec/window_rule.hpp:77-116` | `AdaptiveGate`: 6 confidence buckets, prior `C^1.3`, `ms_per_tok`, `row_ms`, `survival/choose/observe/observe_round`; enabled by `STRATA_DF2_GATE` (`:118-125`) |
| Cost/utility controller | `include/strata/spec/controller.hpp:23-71`, `src/spec/controller.cpp:8-71` | `CostModel::step_ms` `:8-18`; priors from 2026-09-23 measurements `:12-15`; `expected` `:27-34`; `choose` `:36-55`; `observe` `:57-71`. Grep finds no call site outside header/cpp/test — **unwired** |
| Measured cost + source policy | `include/strata/spec/draft_policy.hpp:29-133` | `cost_ms(t)` `:69`, context buckets `:73-75`, `draft_rate(p)` `:107`, `keep_draft` `:104`, `observe_probs` `:106`, `seed_costs` `:72` |
| MTP chain / probabilities | `src/core/mtp.cpp:1774-1861` | fast path and step-by-step path; `pj = h_prob_[j]` `:1839,:1857`; chain continuation condition `:1842`; `chain_rule_` final call `:1861`; `draft_long` `:1895-1913`; setter `include/strata/core/mtp.hpp:146` |
| Exact sampling | `src/core/verify.cpp:3594-3650` | position-tied Philox `counter=pos0` `:3605`; "a rejected row's draw is discarded" `:3597`; `sample_tokens_spec` with q lists `:3606-3626`; error on invalid proposal `:3643-3648` |
| State correctness | `src/core/verify.cpp:4825-4831` | "one prefix per slot: rejected draft rows must not enter recurrent state" |
| Stochastic exactness doc | `docs/DETAILS.md:592-602` | gated `STRATA_SPEC_PROB` rule; `mu`; `spec_admission_test`, `gated_proposal_test`, `spec_proposal_parity`; gated rule needs serial decode and **no** `STRATA_SPEC_COST` |
| Owner's gfx906 gate | `GFX906.md:23-35` | pipelined penalties from exact committed prefix; 9,293 rows / 4,647 windows, 0 bad; PPL on fixed 7,726-token text, spread 0.066 % |
| DFlash2 identity | `docs/DETAILS.md:1404-1408`, `docs/MAC.md:100-102` | Inco AI pack, Apache-2.0, Strata-tuned; not Tencent DFly2 |

## 6. Concrete implementation plan

All steps are **opt-in**, off by default; the default path stays byte-identical.

### Minimal first prototype (request-local D-cut, MTP only)

Goal: replace the fixed-width `S_mtp` window with a width chosen from calibrated per-position
survival and the *measured* MI50 cost curve. This is AngelSpec D-cut eq. 19–21 + eq. 24 with
`B=1` (so `K_ρ` and the cross-request top-K are deferred to phase 2). It changes only which rows are
verified; the verifier and sampler are untouched.

1. **`include/strata/spec/window_rule.hpp:77-116`** — generalise `AdaptiveGate` (or add a sibling
   `AngelGate` next to it) so it can serve the MTP path too:
   - keep `survival(j, c)` but replace the ad-hoc `prior = c^1.3` with counts conditioned on the
     draft's own probability bucket, exactly the D-cut prefix-product idea; seed with a neutral
     prior, shrink by `prior_n`.
   - add `choose(dprob, cap, cost_ms_by_size)` that evaluates `_Â(n)` for `n=1..cap` and picks
     `argmax_n Â(n)/cost(n)` (D-cut eq. 24 with `U` replaced by the single-request utility), with a
     discrete candidate set of keep ratios `{0.25,0.5,0.75,1.0}` mapped onto `cap` so the shapes
     Strata must capture stay finite.
   - keep `observe(dprob,T,a)` and `observe_round(ms, committed)`; feed the round's cost into the
     measured cost table rather than a hard-coded `row_ms=3.0` (`window_rule.hpp:83`). On gfx906 the
     3 ms prior is from a Mac measurement and must not be trusted.
2. **`src/program/generate.cpp:18149`** — instantiate the gate for the MTP path in the serve loop,
   beside `AdaptiveGate df2_gate`, behind e.g. `STRATA_ANGEL_GATE=1`.
3. **`src/program/generate.cpp:19057-19063`** (serve) and **`src/program/generate.cpp:21079-21086`**
   (CLI) — add one branch: when the gate is enabled, active source is MTP, and
   `!first_window && !from_sfx`, set `T = angel_gate.choose(dprob.data(), S_mtp, cost_table)`.
   Respect `cost_window_applies` / `mtp_q_applies` (`window_rule.hpp:31-38`): never let an MTP
   confidence govern DFlash2 or suffix candidates.
4. **`src/program/generate.cpp:19517-19520`** (serve) and **`:21287`** (CLI) — after `a` is known,
   call `angel_gate.observe(dwin_s.data(), T_mtp-1, a)` and
   `angel_gate.observe_round(round_ms, a+1)` only for rounds the gate chose, and only when the
   timing is not tainted (mirror `timed_round` / `defer_cost` at `:19501-19503`).
5. **Do not change** `src/core/verify.cpp`, `src/core/mtp.cpp`, or drafter weights. `mtp.cpp:1839/1857`
   already supplies `pj`; `mtp.cpp:1842` already continues the chain one step at a time when a
   `chain_rule_` is installed, which is exactly what is needed to expose all candidate positions
   before deciding the keep depth.
6. **`src/spec/controller.cpp:8-71`** — optional cleanup only: the `CostModel` priors at
   `controller.hpp:26-34` are from 2026-09-23 on another machine. Either delete the unused class or
   add a setter that seeds it from `DraftPolicy::cost_ms()`; do not wire a second, stale cost model.

### Phase 2 (only if real batch concurrency appears on this engine)

Implement the actual global D-cut budget: collect all slots' `s_{i,k}` before verification, compute
`K_ρ(B)` for `ρ∈{0.25,0.5,0.75,1}`, top-K across requests (ties → shallower), pack one dense batch,
and profile `C(B,ρ)` at startup. Anchors: slot loop around `generate.cpp:15845-15946` and batch
DFlash2 drafts `:6781-6796`. On 2×MI50 with B=1–2 this is expected to lose to ρ=1 because of the
selector/packing overhead — the paper itself says `ρ=1` retains the full block but still pays
selection cost. Do not claim a speedup without measuring it.

### Phase 3 (research, not for this deliverable)

If the owner ever wants a *trained* AngelSpec drafter: use AngelSpec's MTP+TTT recipe with
acceptance-aligned losses and target rollouts on Qwen3.8-Flash-Next, on a machine with 8 modern
GPUs. This changes proposal quality, not output correctness, but it is a separate project and cannot
run on the MI50s.

## 7. Quality gates for "no output change"

Required before any A/B, in this order:

1. **Default-off proof.** With the new env var unset, every command's binary and text output is
   byte-identical to the current build. Compare an identity gate: 10 prompts + `exact_pp` at 4K and
   20K (`docs/DETAILS.md:1105,1296`).
2. **Owner's gfx906 gate.** Teacher-forced perplexity on the fixed 7,726-token text, with the known
   0.066 % run-to-run spread (`GFX906.md:34-35`); and re-run the forced-rollback history check,
   9,293 rows in 4,647 windows, 0 bad rows (`GFX906.md:30`). The new rule changes window widths, so
   the penalty staging must still be derived from the exact committed prefix
   (`generate.cpp` pipelined penalties, `GFX906.md:23-30`).
3. **Verifier untouched.** No edit to `src/core/verify.cpp:3594-3650` or `:4825-4831`. Position-tied
   Philox (`counter = pos0`, `:3605`) must remain; a rejected row's draw must never be reused.
4. **Stochastic exactness.** If `STRATA_SPEC_PROB=1` is in play, q must remain the exact proposal law
   (`window_rule.hpp:36-38` `mtp_q_applies`), and the gated rule's constraints must be preserved
   (serial decode, `--lookup-chain 0 --adapt-swaps 0 --pcie-frac 0`, **no** `STRATA_SPEC_COST`,
   `docs/DETAILS.md:598-600`). Run `spec_admission_test`, `gated_proposal_test`, `spec_proposal_parity`,
   `spec_prob_test`, `coupled_draft_test`.
5. **New property tests (add to `src/spec/window_rule_test.cpp`):** (a) top-K keep depths produce
   contiguous prefixes with no holes; (b) for all candidate ratios, the committed token sequence is
   bit-identical to ρ=1 for a fixed greedy and a fixed seeded sampled prompt; (c) the gate's decision
   does not depend on the request's own draws (mirror the `defer_cost` discipline in
   `draft_policy.hpp:48-58`); (d) a gated window never lets MTP confidence govern DFlash2 or suffix
   candidates. Also extend `src/spec/controller_test.cpp` if `Controller` is modified.
6. **Measurement discipline.** A/B interleaved, same-day build, on 2×MI50 at 61k and 120k context,
   report tok/s with the window sizes chosen and the number of pairs; mark anything not measured as
   not measured. Baseline to beat: 28.9→41.35 tok/s at 61k and 27.35→37.25 at 120k from the existing
   pipelined-penalties work (`GFX906.md:29`); note `--spec 3` was already measured at **−5.5 %** on
   this hardware (`GFX906.md:32`), so widening windows is not automatically a win here.

## 8. Ambiguity check and closest alternative

- "AngelSpec" is unambiguous as a Tencent project. The only naming traps are (a) **AngelSlim**, the
  parent compression toolkit, and (b) Strata's **`--draft dflash2`**, which is Inco AI's drafter and
  not Tencent's DFly2. A search for "Tencent AngelSpec inference engine" returns the training
  framework and vLLM/SGLang recipes, not a standalone engine that could be dropped into Strata.
- Closest concrete alternatives already in the tree, ranked for this hardware:
  1. **D-cut-style adaptive keep depth from draft confidence + measured cost** (§6 prototype) —
     faithful to AngelSpec §4, no new model, lossless.
  2. **Nightjar-style load-aware enable/disable** — also lossless and arguably more relevant to a
     2-card box under memory pressure, but Strata already has `DraftPolicy` and the adaptive tier;
     adding a third scheduler risks conflicting window decisions.
  3. **MTP+TTT training** — not feasible here and not needed for losslessness.
  4. **DFly2 proper** — inapplicable: requires a natively sparse target exposing indexer top-k.

## 9. Confidence and recommended first step

- Confidence: **high** on what AngelSpec is, its algorithm, numbers, and checkpoint inventory
  (paper + repo + docs + HF collection all agree); **medium-high** on the Strata code mapping
  (thorough static reads, no build/run); **low** on any speedup estimate for 2×MI50 — none of the
  published setups resemble it, and the only local `--spec` data point is negative.
- **Recommended first step:** implement only step 1–4 of §6 behind `STRATA_ANGEL_GATE=1`, then run
  the gates in §7 items 1–5 **before** any timing. Do not touch the verifier, do not port a
  checkpoint, do not start training. If the identity/perplexity/history gates pass, run one
  interleaved A/B at 61k and 120k; if the gain is inside noise, leave the switch off and record the
  result rather than promoting it to a default.

## 10. Sources

- arXiv:2607.25852v2 (full HTML read); arXiv:2611.34776 (abstract + HTML); arXiv:2607.14647,
  2602.06036, 2607.05147, 2512.22420, 2607.05147 (via paper references / abstracts)
- `github.com/Tencent/AngelSpec` README; `angelspec.readthedocs.io` pages "Speculative Decoding",
  "The Draft-Model Family", "MTP", "Checkpoint Conversion", "Quickstart", "DFly2"
- `huggingface.co/collections/AngelSlim/angelspec` and the `Qwen3-8B-MTP-TTT3`,
  `Qwen3-8B-DFly-Block8`, `Hy3-DFlash-B8/B16` model cards
- Tencent Cloud developer article 2026-07-30 (Chinese); MarkTechPost / explainx.ai DFly2 coverage
  2026-11-26 (corroboration only, not primary evidence)
- Local: `AGENTS.md`, `GFX906.md`, `docs/AI_REFERENCE.md`, `docs/DETAILS.md`, `docs/MAC.md`,
  `docs/SPLIT_ENGINE.md`, `include/strata/spec/*.hpp`, `src/spec/*.cpp`, `src/core/mtp.cpp`,
  `src/core/verify.cpp`, `src/program/generate.cpp` (exact anchors in §5)
