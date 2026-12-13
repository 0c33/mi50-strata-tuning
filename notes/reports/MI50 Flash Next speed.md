# MI50 Flash Next speed: research synthesis and plan

## Executive answer

Do not replace the stack. On 2x MI50 16 GB at 90 W, the current Strata setup (~51–54 tok/s short decode with Part 8 pipelining, ~600–700 tok/s prefill) is already competitive with published Flash-Next numbers that use **twice the cards, twice the VRAM and ~3x the power**. No non-Strata stack has a published end-to-end Flash-Next number on 2x MI50 16 GB; forced-fit estimates are *lower* (roughly 20–35 tok/s decode). The useful work is hybrid: keep Strata, its mandatory MTP path and its pipelining, and replace the parts that research shows are structurally wasteful.

Two facts reframe the whole effort:

1. **Decode is not context-bound.** With all experts resident, decode falls only ~50.1 → 45.7 tok/s from 4K to 128K on 2x MI50. On a single 16 GB Vega 20 card the ~34% deficit versus a 32 GB MI50 is attributed to expert-cache misses over PCIe, not to attention growth.
2. **The largest measured win already found on this hardware is scheduling**: `--pipeline-windows 2` gives 49.2 → 66.9 tok/s (+36%), which is what Part 8 reproduced locally (~+40%). Config mining beyond that is exhausted; fieldnotes report 80% of tried settings made things worse or did nothing, and ~36% of each decode window is GPU-idle on host-side work.

The two biggest *unapplied* levers are therefore: keep more speculative windows on the pipelined path, and change the weight layout at load time. A from-scratch GEMM stack is the lowest-value option — a hand-written v_dot2 FP16 GEMM and a self-tuned rocBLAS table were both built and measured *slower* end to end on this box.

## Current state and why the obvious knobs are exhausted

Live: `strata-flashnext`, engine 0.1.58, IQ3_S abliterated pack, layer split 25, `--spec 2 / mtp_max 2 / lookup 3`, `--pipeline-windows 2`, fp16 KV, 204800 context, vision on, `STRATA_PIPELINE_PENALTIES=1` (Part 8).

Measured and rejected here, with numbers:

| Attempt | Result |
|---|---|
| `qsa_topk906` integration | No short-context gain; GPU memory faults at long context (cached `__device__` pointer from card 0) — reverted |
| `--pipeline-windows 3` | 45–53 vs 51–54 tok/s, noise — reverted |
| `--prefill-pipe 1024` | 35.2 vs 37.6 decode, 640 vs 637 prefill — reverted |
| `STRATA_GFX906_PATTN=2` | Won on one prompt, lost on another — noise — reverted |
| Self-tuned rocBLAS table | 1.97x–13.9x on single shapes, **613 vs 672 tok/s prefill** end to end — reverted |
| `--kv int8` | Decode +12–14%, prefill −8–13%, lossy (quality gate) — reverted |
| ROCm 10.2 gfx906 nightly build | Prefill +1–4%, decode parity/noisy — reverted |
| Hand-written v_dot2 FP16 GEMM | Correct after stride fix, **3–5% slower** prefill — reverted |

Two caveats from the research that matter for interpreting all A/Bs here: chunk size changes GEMM tiles and therefore the last bits of prompt state (KL ~4e-3 between chunk sizes), so prompt timing comparisons are not output-identical; and greedy token equality is not reproducible on this box even with identical binaries, so gates must be PPL/KL/top-1 plus paired interleaved timing, not token SHA.

## Ranked opportunities

Each entry gives mechanism, evidence, expected gain, effort, risk and exactness impact. **[M]** = measured somewhere (marked where local), **[E]** = estimate, **[S]** = static reasoning.

### 1. Keep speculative windows on the pipeline path — highest measured upside

- **Mechanism.** At 61k, 151 speculative windows ran on the pipeline path at 32.77 ms and 122 fresh windows at 62.95 ms; `window = f_on*t_on + (1-f_on)*t_fresh`. If all windows stayed on path: 1.66 tokens / 32.77 ms = 50.7 tok/s, **+39% over the measured 36.4 tok/s** [M, local]. Fresh-window causes are rollback, below-gate and chain-late. `--spec 3` lost and `theta` had no usable effect [M, local].
- **Where the loss comes from.** Penalty-driven serialization was already fixed by Part 8 [M, local]. The remaining fresh windows are structural. On MI50 a speculative cycle costs ~1.66x a plain decode, so break-even acceptance is ~41–42% — verifying K tokens activates the *union* of each token's experts (~2.5x for 4 tokens), so "free parallel verify" fails on a MoE [M, community, different models].
- **Exact levers that lower the cycle cost** (all from Strata PR #5361, bit-identical text): eight logit loads in flight per sampler thread removes ~243 dependent rounds (~110 µs target argmax); DPP `quad_perm`/`ds_swizzle` replaces constant-mask shuffles (~4 µs/token on the hyper-connection read); `STRATA_MMVQ_ROWS=1` fixes a 509–512 block GEMV launch taking ~46 µs instead of ~11 µs [M]. Depth 2–3 also peaks before it falls on MI50 [M].
- **Effort:** 1–3 days for the kernel micro-fixes; regulator work is a longer research item. **Risk:** low for bit-identical kernel fixes, medium for a new controller. **Exactness:** the micro-fixes are output-preserving; do not relax acceptance or use lossy margin rules.
- **Note.** `STRATA_GR_SPLIT=1` (~3% per window on gfx906) changes summation order and once caused a cross-stream race; if used, it needs stream-local scratch and a KL/top-1 gate [M].

### 2. Load-time IQ3_S expert repack — best gain per unit of code

- **Mechanism.** Canonical IQ blocks are 2-byte aligned with odd sizes (IQ3_S = 110 B / 256 weights) and Q8_0 uses a 34-byte block stride, capping GCN matvecs at ~58% of HBM; three-plane repacks into aligned quant/scale planes sustain ~89% [M, furnace]. This is a byte permutation at load, not a math change.
- **Evidence.** Furnace: Qwen3.8-27B Q4_K_XL pp512 216 → 325 tok/s [M, one MI50 225 W]. mx-llama.cpp: Q8_0 +12–41% prefill (bit-exact), Q6_K +69%, IQ4_NL +133% (PPL 7.4748 vs 7.4741), Q5_1 +84% [M]. Strata's own bf16→fp16 prompt conversion gave +16–31% prefill with byte-identical greedy output [M, local]. IQ3_S specifically is supported by furnace's repack but has no published number.
- **Expected:** +10–40% prefill, 0–10% decode **[E, by analogy — unvalidated on this engine]**. **Effort:** 2–5 day spike, 1–3 weeks production. **Risk:** low if it stays a pure permutation; the gate is PPL |dPPL| ≤ 0.3% vs 10.4986, greedy identity on 3 prompts, MTP acceptance not lower.
- **First check before coding:** read Strata's native expert matvec/MMQ loaders to see whether an equivalent planarization already happens internally — local fieldnotes say `native_gdn.cu` / `native_mmvq.cu` contain mechanisms found in community patches. If it already does, this opportunity shrinks sharply.
- **Do not repack the draft head**: in a DeepSeek speculative setup, repacking the *target* changed draft acceptance from 83.5% to 63.8% [M, mx-llama.cpp]. Keep canonical bytes for `/data/mtp/rt`.

### 3. mmap experts — prepared, untested, unblocks the iteration loop

- **Mechanism.** `--mmap-experts` maps the expert files so the OS page cache holds what VRAM does not, instead of pinning ~46 GiB in RAM [M, Strata docs]. The service currently loads 46.84 GiB at ~1.1 GiB/s and takes 95–175 s to start.
- **Expected:** faster startup and ~46 GiB more reclaimable RAM **[E]** — which would let `strata_build` jobs run *while the model serves*, removing the main bottleneck on all future experiments. Decode could regress if experts are read from SSD rather than RAM; this box has 84 GB RAM so the page cache should cover most.
- **State:** config `flashnext-mmap.json` and `strata-scratch/prof/mmap-ab.sh` are prepared; the script times readiness, runs short + 57k benchmarks and restores the baseline via a trap. **Do not run while the owner is using :8000.**

### 4. Exact QSA scorer/top-k and sparse-QSA prefill — medium effort, large long-context payoff

- QSA's indexer+top-k is 47% of a 128K prefill layer on NVIDIA for the analogous DSA design [M]. On gfx906 the prompt path uses the FP32 fallback attention kernel, so scorer/top-k work is more promising here than WMMA rewrites.
- Exact wins elsewhere: `STRATA_SCORES_THREAD` 3.6–4.0x scorer and 8.7–16.4% prompt at 131K–230K on R9700; wide top-k 716 → 962 tok/s on a fresh 500K prompt; `STRATA_SELECT_TWO_PASS` +5.2% at 256K with cells, order and ties preserved [M]. These switches are CUDA/gfx103x-gated, so porting them to gfx906 is real kernel work.
- Furnace's sparse-QSA prompt gather reads only selected keys once context is 3x the selection: pp4096 at 48K **622 → 1150 tok/s** [M, 4x MI50]. This is the largest published prefill number for this architecture but needs a new kernel and a KLD gate.
- Bit-parity requirements are strict: block mean, normalization, RoPE at the block's first position, unweighted sum over 4 indexer heads in head order, top-512 blocks expanded to 2048 tokens plus the incomplete tail with its `+1e9` term, and exact tie/order behavior [M, Strata parity tests].
- **Effort:** 3–10 days for an exact scorer/top-k port; 1–2 weeks for a sparse-prefill gather. **Risk:** medium-high. **Exactness:** bit-identical IDs is achievable and is the right gate.

### 5. Split-overlap, FA occupancy and MoE grouping — third wave

- `STRATA_SPLIT_OVERLAP=1` removes one stream sync and one graph launch per window by using a ready flag and launching the next stage's graph while the previous still runs: 53 → 70.1 tok/s on 2x RX 7900 XTX, noise on RTX A4000 [M]. It is mutually exclusive with `--pipeline-windows`, so test it as an alternative base, and note the MI50 pipeline result is already +36%.
- FA counters on MI50 show the head-256 tile is latency-bound at 2 waves/SIMD (89 VGPR, 26.5 KB LDS, 45% VALU busy, 193 `s_waitcnt` per ~1040 dots); a three-wave tile needs ≤84 VGPR and ≤21.8 KB LDS [M, rocprof]. This is a working hypothesis, not yet separated from dependency stalls — instrument before rewriting.
- MoE: activation-quant dedup is bit-identical and cut quant GPU time 78.2 → 30.4 ms (−61%) on a 5090; extending it from fp4 to q8_1 on gfx906 is untested [M]. Furnace's 16-token grouped prefill tile gave +12% on Qwen3.6-35B-A3B [M]. Strata's Mode 7 grouped experts already cover part of this.
- L2 prefetch of weights, six-head GQA packing, nwarps=2 MMQ and token-rounding are **measured negatives or lossy** [M] — skip them.

## Recommended plan

**Phase 0 — now, CPU only while the model is in use**
1. Read Strata's native expert loaders (`src/kernels/native_mmvq.cu`, `native_gdn.cu`, expert cache) and determine whether IQ3_S planarization already exists. This decides whether opportunity 2 is real.
2. Read the PR #5361 kernel diffs (sampler loads, DPP reductions, MMVQ rows) and prepare an opt-in patch set that can be built in one job.
3. Adopt the rigorous gate: PPL |dPPL| ≤ 0.3% vs 10.4986, greedy identity on 3 prompts, MTP acceptance not lower, and paired interleaved A/B with ≥3 rotated rounds and 95% paired CI lower bound > −2% (exabit's rule).
4. Keep the model healthy on the validated binary; do not touch `/etc/default` or deploy anything.

**Phase 1 — first GPU window, each change isolated and reversible**
1. `mmap-ab.sh` — startup time, RAM, short + 57k, rollback built in. Keep only if startup/RAM improves without decode regression.
2. PR #5361 exact kernel micro-fixes — short and 57k decode, PPL and acceptance gate. Expected small but free because they lower `C_cycle` without touching sampling.
3. IQ3_S repack prototype, flag off by default — prefill at 2k and 57k, PPL/greedy/MTP gate. Keep only if prefill improves ≥5% with no decode regression.

**Phase 2 — after the above, larger kernel work**
1. Port one exact scorer/top-k win to gfx906 (`STRATA_SCORES_THREAD` equivalent) with `memcmp`-level ID parity at T=1..4 and 131K.
2. A/B `STRATA_SPLIT_OVERLAP=1` as an alternative to pipeline windows, and rocprof the prefill handoff for a real card-0 gap before building double buffering.
3. Sparse-QSA prefill gather with KLD/top-1 gating, using furnace's 3x-selection threshold as the starting point.

**Phase 3 — only if phases 1–2 plateau**
1. FA three-wave tile experiment with PMC counters (`LDSBankConflict`, `ALUStalledByLDS`, `SQ_INSTS_VALU`) before and after.
2. W8A8 expert matvec with `v_dot4_i32_i8` and per-channel scales, gated by a separate quality check. Nominal 2x `v_dot2`, but int8 KV on this model already showed −8–13% prefill, so treat this as lossy until proven otherwise.

## What not to do

- No wholesale stack swap: DSpark is DeepSeek/Qwen3-Omni-specific, gfx950/CUDA-only, with no Flash-Next checkpoint; vLLM QSA-fp16 is measured but the checkpoint does not fit 2x16 GB; llama.cpp furnace needs 4x32 GB/300 W to beat Strata.
- No new from-scratch GEMM stack unless a profiler first shows GEMM arithmetic is the bottleneck: two such attempts here already measured slower.
- No config/rocBLAS-table tuning: measured regressions.
- No int8 KV: quality gate, and prefill regression.
- No dynamic chunk resizing without PPL/top-1 gating: chunk size changes prompt GEMM tiles and therefore outputs.
- No token rounding / relaxed acceptance / AdaptiveSpec-style margin rules: lossy.
- No `STRATA_GR_SPLIT` without stream-local scratch and a KL gate: a shared-slice race once changed window text.

## Open questions

1. Does Strata's native IQ3_S expert loader already planarize weights? (Decides opportunity 2.)
2. What is the actual `f_on` on the *current* production config at short and long context? The 45% figure is from a 61k lab run; without a live measurement the +39% is an upper bound, not a promise.
3. Which PR #5361 kernel fixes are already present in engine 0.1.58? Part 8 came from the old tree; some of these may already be in.
4. Is `STRATA_TOPK906` still useful if scratch is made per-device? It crashed here, but the per-GEMM speedup was real; revisit only after phase 1.
5. Can mmap-experts run without a decode penalty on this native IQ pack? The prepared script answers this in one restart.

Sources: the four note files in `research_notes/MI50 Flash Next speed/` contain inline citations to Strata docs/PRs, llama.cpp fork READMEs, exabit/hipfire/furnace/reinstinct/mx-llama.cpp reports, TeraPipe/SGLang/vLLM docs, 2025–26 arXiv papers, and local measurements. Absolute tok/s from community sources are box-specific; the relative deltas and counter-backed reasoning are the portable findings.

## Deep dive: PR #5361 as the concrete implementation source

The research surfaced a far better source than generic techniques: **Strata PR #5361, "gfx906 performance branch"**. Its full 6,177-line diff is saved at `research_notes/MI50 Flash Next speed/pr5361.diff`. It targets the *same architecture and model family* and reports a controlled, bit-identical progression:

| State | Code | Prose | long10k (9,927 tokens) | Text |
|---|---:|---:|---:|---|
| e0: stock 0.2.8 | – | – | 51.5 tok/s | – |
| f0: drafter on last card + existing switches | 90.1 | 52.0 | 61.8 | reference |
| f7: GEMV activations in LDS, four lanes/cell, global expert loads | 102.5 | 57.2 | 69.0 | bit-identical |
| f10: router GEMV without dispatch stall (`STRATA_MMVF_ROWS=1`) | 104.7 | 61.2 | 71.6 | bit-identical |
| f18: German/English draft vocabulary | 107.5 | 70.6 | 77.0 | bit-identical |
| f22: expert gate/up H2, Q5_0 down via LDS | 112.2 | 72.7 | 78.5 | bit-identical |
| f25: IQ GEMV two rows/warp, sampler loads in flight, attention switches | 112.8 | 73.4 | 81.5 | bit-identical |
| f27: hyper-connection down-prefetch, `STRATA_HIP_SWIGLU_FUSED=1` | **115.0** | **74.7** | **82.3** | bit-identical |

Rebased on 0.2.9, stock-with-its-own-switches 67.0 → branch 82.8 tok/s (+23.6%) on long10k, with **all five rows producing the same four text hashes**. This is the strongest evidence in the whole research set: the remaining performance is in output-preserving kernels and host scheduling, not in a new stack.

**Hardware caveat:** their box is 2x MI50 **32 GB at 150 W** with IQ3_M, `--kv int8`, `--spec 3`, `--prefill 4096`, `--resident-experts --mmap-experts`. Ours is 2x 16 GB at 90 W with IQ3_S, fp16 KV and `--spec 2`. Absolute tok/s will not transfer, and their `--kv int8` failed our quality gate. The kernel changes and the repack mechanism do transfer.

### Port status against this engine (0.1.58 tree)

Already ported into `/root/gfx-build/portfolio/mi50-strata` (uncommitted, no build yet because the GPU is in use):

| # | Patch hunk | File here | What it does | Expected |
|---|---|---|---|---|
| 1 | `__shfl_xor_sync` -> DPP/`ds_swizzle` | `include/strata/platform/hip_compat/strata_hip.h` | Replaces an LDS round trip per reduction step with a VALU lane exchange for constant masks 1/2/4/8/16; same values/order | ~4 us/token on the hyper-connection read (upstream) |
| 2 | `STRATA_MMVF_ROWS=1` for one token, `RPB=4->2` | `src/kernels/cuda/native_bf16.cu` | The 512-row router launches 256 blocks instead of 512, avoiding a ~46 us gfx906 dispatch stall | ~11 us vs ~46 us per router call (upstream) |
| 3 | Eight logits loads in flight | `src/kernels/cuda/sampler.cu` | Removes ~243 dependent rounds over a 248,320-logit row | ~110 us to less; ~-0.4% end to end (upstream) |
| 4 | Eight loads in flight in verify softmax | `src/kernels/cuda/verify_kernels.cu` | Same sum order, fewer load/wait chains | small, bit-identical |

All four are opt-in or bit-identical by construction; none changes the default numerics. They still need one build and the standard gates before deployment.

Remaining hunks worth porting, in order of value:

| # | Patch hunk | Why | Effort / risk |
|---|---|---|---|
| 5 | `iq_kernels.cu`: `STRATA_IQ_MMVQ_XLDS`, `_RB=16`, `_R2=1`, `STRATA_EXP_X4`, `STRATA_EXP_GU_H2`, `STRATA_EXP_LDS_Q50` | Address-unit-bound quantized GEMVs: activations in LDS, 4 lanes in one, 2 rows/warp, half-warp expert rows. Upstream f7/f22/f25 | 2-4 days; bit-identical claims verified per hunk |
| 6 | `fused_gr.cu`: `STRATA_GR_DOWN_PF=1` (new 6-rows/block down kernel), `STRATA_GR_DOWN_TG=a`, 3 waves/SIMD for the up kernel, stream-local `GR_SPLIT` scratch | Upstream f27, ~-17..-21% on the up kernel and the largest single decode step; the old `GR_SPLIT` race had changed text | 3-5 days; the stream-local slot is a correctness fix, not optional |
| 7 | `src/prefill/rp/` + `rp_moe.cu`, `STRATA_PF_RP=1/2`, `STRATA_DENSE_RP=1` | The actual repacked IQ3_S/IQ4_NL expert GEMM: a de-aliased nibble plane + f16 scale plane, vendored from mx-llama.cpp, with a dedicated A/B switch `STRATA_PF_RP=2` that sizes buffers but keeps MMQ. This is opportunity 2, already implemented upstream | 1-2 weeks; needs CMake targets and integration into `prefill.cpp`/`gemm.cu`; gates already exist in the patch (`rp_expert_bench`, `dense_mmq_bench`) |
| 8 | `generate.cpp`: `reserve_prefill(o.spec, e)` instead of `prepare_prefill`, and `pl_apply` defers while a verify is in flight | Fixes the MTP-prefill/host-doorbell stall that hangs or slows pipelined runs on HIP. Directly relevant to our `f_on` problem | 1 day; bit-identical text claimed upstream |
| 9 | `dflash2.cpp` one-line `STRATA_HIP_GFX906` guard | Build fix only | minutes |

### How to make the research valuable here

1. **Use the patch as an implementation spec, not as a branch to merge.** It is based on 0.2.7/0.2.9 and would not apply cleanly to 0.1.58; the hunks above are being ported individually.
2. **Port in the patch's own order**, because each state was validated against the previous text hash: host/scheduler fixes first (#8), then exact kernel micro-fixes (#1-4, #6), then the GEMV group (#5), then the repacked GEMM stack (#7).
3. **Keep its gate discipline**: standalone microbench hash, greedy text hash on the three fixed prompts, and an interleaved A/B where a change is kept only if improvements survive a paired 95% CI. The patch explicitly warns that a post-quantization hash can hide a 1-ulp difference.
4. **Do not import its config wholesale.** Skip `--kv int8` (our quality gate), keep `--spec 2` (their `--spec 3` lost here), and keep fp16 KV. `--prefill-pipe` must be recalibrated on this box, not copied (r~300-450 is a 4x MI50 32 GB result).
5. **The mmap A/B remains first**, because freeing ~46 GiB of RAM is what allows builds to run while the model serves and makes every subsequent iteration cheap.

`pr5361.diff` is now the primary implementation source for this section; the four note files remain the evidence base for the ranked opportunities above.

## Basalt: can it run here? (2026-11-25)

**No.** Basalt (`jesdga95/basalt`) is explicitly NVIDIA Blackwell-only: sm_120 (or GB10 sm_121), CUDA 13+, R580+ driver. Its CMake hard-fails on any other architecture, and its main kernels use NVFP4/TMA/Blackwell instructions. The only non-Blackwell exception is an Ada sm_89 card as a *second*, expert-tier GPU; the main card must still be sm_120. There is no ROCm/HIP code, gfx906 branch or release as of 25 Nov 2026; the "AMD support?" issue was closed without a maintainer answer or code change. Published comparisons showing Basalt beating Strata are all on RTX 5090 / PRO 6000 / 5060 Ti class hardware, so they do not apply to this box. Full notes: `research_notes/MI50 Flash Next speed/basalt_portability.md`.

Transferable ideas from Basalt (not the engine itself), ranked by relevance here:
1. **Vocabulary-restricted, self-distilled MTP head** — ~70% acceptance and 184 -> 320 tok/s on Blackwell; the concept (restrict the draft vocabulary, train/derive a small head) applies to our mandatory MTP path, but needs a Flash-Next-matched head. A separate agent is assessing the simpler draft-vocabulary variant from PR #5361.
2. **Expert profile shipped beside the engine, not in the pack** — Strata already does this (`--expert-profile`), so no action.
3. **Precomputed int8 hyper-connection table in the pack** — ~0.5 s startup saved; low value on this 95-175 s startup, but the mmap A/B may help far more.
4. **Elastic KV with a published ceiling** — Strata has `--kv-resident`/elastic KV options; worth checking after mmap.
5. **Next-chunk n-gram prefetch** — 12/20/22% at 40k/100k/250k on Blackwell; an interesting long-context prefill idea, but it depends on fast NVMe and Blackwell copy scheduling, so treat as [E] here.

## Other engines survey (2026-11-25)

Full notes: `research_notes/MI50 Flash Next speed/other_engines.md`. No non-Strata Flash-Next benchmark exists on exactly 2x MI50 16 GB @90 W, so all numbers are single-box/single-owner.

1. **Share compute and selected-KV blocks across concurrent lanes; persistent prefix/state snapshots** — the largest measured wins are scheduling/caching, not kernels. Infernix served 84.5% of prompt tokens from cache vs Strata's 46.1% (1 vs 15-17 full re-prefills; TTFT 3.1 vs 12.3 s); capy-flash's lane-shared staging cache cut selected-block fetches from 43% to 16% (3 agents 274 -> 171 s); two vLLM flags on local 2x MI50 cut 12-14.5 s to 4.4-5.3 s. Hook here: `--prefix-match-unit 16`, pipeline windows.
2. **Adaptive MTP depth gated by active slots** — capy-flash MTP1 beats MTP3 from 2 lanes; `--adaptive-draft` fixed replay -3.7% -> +0.1%; Infernix confidence-gated drafts +14% at 1 request but -6% at 2, consistent with our `--spec 3` loss. Hook: `--spec-min-p` / `mtp_max`.
3. **Async pinned staging in the prompt pipeline** — Strata's own `--adapt-async 1` gave 33.07 -> 38.71 tok/s on a 3060; local profile shows 36% of the decode window GPU-idle and `wait` 72.6% of 26.8 ms. This is the most directly relevant host-side idea for this box.
4. **Q8 paged FA / split-K verify attention** — local `fa_pth` measured 3.2-4.5x on 2x MI50; llama.cpp MI50 pp16384 38 -> 708 tok/s. Long-context payoff, but int8 QSA is capacity-only here (up to 2.68x slower prefill).
5. **Two/three-plane quant repack + wave64 MMQ tile table** — mx-llama.cpp IQ4_NL +133%, Q8_0 +12-41% bit-exact; entry point on this box is the repacked expert GEMM stack now being ported.

Guardrail: add a bitwise batched-vs-serial logit gate before adopting #1/#2 — 1-ULP batch variance flips greedy tokens, the same class as PR #5361's `GR_SPLIT` race.
