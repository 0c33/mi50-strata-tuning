# Newest AI-Box Performance Plan — 2026-12-01

**Author: Ergo**
**Status: Newest plan; supersedes older box-specific performance plans where they conflict.**

## Scope

This plan is based on the box-specific research reports, Flash Next/Hy4/Inkling lab notes, GPU-tuning documents, prepared kernel notes, and the latest session decisions through 2026-12-01. Vendored upstream documentation and duplicate mirrors were treated as reference material rather than box-specific evidence.

# Executive recommendation

Run **one primary performance track for Flash Next**, and keep Hy4, Inkling, and the trained loop adapter as separate, gated experiments.

Do **not** start with another configuration sweep or a blind re-port of PR #5361. Flash Next is already at a local optimum for the available switches. The remaining gains require:

1. Removing measured GPU critical-path work: **LM head, expert hits, GDN, QSA**.
2. Improving **accepted tokens per verify window**, not merely draft acceptance.
3. Attacking **prefill MoE and scheduling costs** with exact kernels.
4. Keeping quality changes—especially the loop adapter—out of the production performance baseline.

## Current truth

- Production Flash Next is active and enabled, using the current binary/config with 150 GiB parking.
- Useful baseline ranges from the latest notes:
  - Short decode: roughly **55–67 tok/s**, depending on benchmark.
  - 60k: **713–725 tok/s prefill**, **51–59 tok/s decode**.
  - 120k: **660–664 tok/s prefill**, **46–48 tok/s decode**.
- Latest measured short-window critical path:
  - GDN projections: **1.48–1.52 ms/window**
  - VRAM expert hits: **1.81–1.96 ms**
  - LM head: **1.67 ms**
  - QSA query/indexer: **0.63–0.65 ms**
  - QSA attention: **0.49 ms**
- The early “ALL PASS” result for `STRATA_GDN_FUSED_VERIFY` is **superseded by DEC-20261201-014**: rigorous paired testing found a decode regression. Leave it off.
- `STRATA_HEAD_WINDOW_BATCH` passed non-inferiority gates, but did **not** demonstrate a clear speed win.
- `STRATA_GDN_WINDOW_STATE` is reported deployed, but still needs the same rigorous paired treatment before being considered beneficial.
- Hy4’s best verified state is approximately **30.29 tok/s decode / 182.8 tok/s prefill**. B6 builds, but is blocked by a GPU embedding fault.
- Inkling has good prefill after its kernel work, but remains a separate model/service decision.

---

# Phase 0 — Rebaseline and stop trusting stale results

Do this before changing code.

## 0.1 Freeze the current production state

Record:

- Binary hash and source revision.
- Active config and every performance-related environment variable.
- Which experimental flags are actually enabled, not merely compiled into the binary.
- VRAM use per card, expert-cache capacity, KV settings, and parking configuration.

Keep the known-good binary and config as the rollback pair.

## 0.2 Establish a same-day baseline

Do not compare new results directly against old tok/s numbers. Run an A/A pair first, then A/B/A with rotated order.

Measure:

| Workload | Metrics |
|---|---|
| Short prompts | Decode tok/s, ms/window, accepted tokens/window, MTP acceptance |
| 60k agent turns | Fresh prefill, cached follow-up, repeat-after-idle decode, TTFT |
| 120k | Prefill, decode, QSA/indexer time, expert hit rate |
| All runs | Per-card temperature/power, VRAM, expert misses, `f_on`, fresh/on-path window counts |

Use the current config’s **same-day PPL baseline**. The older `10.4986` reference and the later `10.174649` reference belong to different configurations; neither should be reused blindly.

## 0.3 Confirm the machine is healthy

Before each benchmark block:

- Measure pinned memory bandwidth on both NUMA nodes.
- Stop if node 1 has fallen back to the roughly 12 GB/s throttled state.
- Check DIMM/thermal status and watch for engine-load hangs.
- Keep jobs short, one at a time, through `lab/gpurun`.
- Never build during an A/B.
- Run `rag check --strict` before and after GPU windows.

**Deliverable:** one baseline report that all subsequent changes must beat.

---

# Phase 1 — Cheap, already-prepared experiments

These are the only quick experiments worth doing before deeper kernel work.

## 1.1 `STRATA_HEAD_WINDOW_BATCH=1`

The head is about **1.67 ms/window**, so this is a real target.

- A/B against the flag-off path at short, 60k, and 120k.
- Require:
  - PPL non-inferiority.
  - No reduction in MTP acceptance.
  - No regression in any workload.
  - A repeatable head-time reduction, not just total tok/s noise.

If it is neutral, leave it off permanently.

## 1.2 `STRATA_GDN_WINDOW_STATE=1`

This is more promising than reviving the rejected fused-verify kernel because it targets state movement rather than changing the whole verify path.

- Run the same paired matrix.
- Record GDN-specific time and total window time.
- Keep it only if the improvement survives at least two clean rounds.

## 1.3 Draft-vocabulary A/B

This is a one-line, reversible experiment.

- Control: current 40,525-token vocabulary.
- Candidate: existing 106,299-token vocabulary, or a clean English/code subset if already available.
- Keep only if:
  - Acceptance improves on the actual prose/code mix.
  - Decode improves by at least 3% with a credible paired interval.
  - VRAM and draft-head latency do not erase the gain.

Do not spend time reproducing the German/English vocabulary from PR #5361.

## 1.4 Explicit non-experiments

Do not retest these unless new code changes their mechanism:

- `STRATA_GDN_FUSED_VERIFY`
- `STRATA_CHAIN_CAP`
- `STRATA_TOPK906`
- `STRATA_PF_RP` as a normal serving configuration
- `STRATA_SH_STREAM=0` or `STRATA_MTP_SHARED_BRANCH=0`
- `--spec 3`, `--pipeline-windows 3`, `--prefill-pipe 1024`
- `--kv-resident 8192`, `--mmap-experts` for serving
- `STRATA_EXPERT_WAVE64` in its rejected form

---

# Phase 2 — Flash Next kernel program

Work in measured critical-path order. Each item gets its own opt-in switch and its own gate.

## 2.1 LM head: reduce the 1.67 ms/window

Two-stage approach:

1. **First:** validate window batching.
2. **Then:** integrate the prepared exact-check cascade properly:
   - Replace the current linear top-M scan with a radix/select implementation; the present scan is likely too expensive.
   - Keep the draft token in the shortlist.
   - Exactly rescore only shortlisted rows.
   - Add a device-side top-1/top-2 gap check against the error bound.
   - Fall back to the full exact head when the bound cannot guarantee the argmax.

Only consider two-GPU vocab parallelism if profiling shows that exchanging top-K candidates is cheaper than the head time saved.

**Success metric:** lower head ms/window and lower end-to-end decode time, with greedy/verify behavior preserved under the stated bound.

## 2.2 Expert hits: reduce the 1.81–1.96 ms/window

The previous wave64 expert attempt failed because it broke routing. Start again from correctness, not speed.

Priority order:

1. Confirm the exact formats and active dispatch for each expert type.
2. Build native wave64 GEMV with:
   - Coalesced 16-byte loads issued up front.
   - Planar quant/scale layouts where useful.
   - DPP reductions.
   - No 32-lane compatibility shuffles.
3. Verify each format against the existing dequantized reference before integration.
4. Add verify-window expert deduplication only if it preserves per-token arithmetic and routing.
5. Test async prefetch only with counters proving:
   - Actual overlap.
   - No extra misses.
   - No increase in PCIe traffic that negates the compute saving.

**Do not** change routing, expert placement, or CPU/GPU execution split as a “performance tweak” without a quality gate; those change rounding and acceptance behavior.

## 2.3 GDN: optimize projections and state movement, not the rejected fusion

The latest telemetry says GDN is larger than just the recurrence:

- qkv/indexer projections: **1.48–1.52 ms**
- z: **0.82–0.84 ms**
- recurrence: **0.30 ms**
- output projection: **0.84–0.86 ms**

Therefore:

1. Audit which PR #5361 MMVQ optimizations are actually active in the current binary.
2. Optimize the Q6_K/Q5_K projection shapes with `__mul24`, packed loads, and the existing `native_mmvq` mechanisms.
3. Fuse convolution, SiLU, q/k normalization, and gate preparation into the recurrence’s load stage.
4. Fuse output normalization and sigmoid gating into the output write.
5. Keep the successful parts of window-resident state only if Phase 1 proves a win.

Do not spend another cycle tuning the current fused-verify kernel; its regression is already measured.

## 2.4 QSA/attention: exact fixes first, long-context fusion second

Implement in this order:

1. Fuse the sigmoid gate into prompt and decode attention epilogues, eliminating FP32 intermediate round-trips.
2. Fix `attn_chunk_slots_kernel` and `attn_chunk_rows_kernel` so query swizzle/reduce12 are forwarded instead of forcing serial per-row fallback.
3. Add the exact small-candidate identity skip when selection is guaranteed to contain everything.
4. Port the block scorer to native wave64/DPP.
5. For 120k+, build a fused indexer-plus-exact-top-k path:
   - Conservative threshold.
   - Exact tail selection.
   - Position-sorted output.
   - Bit-identical IDs against the reference.

Only attempt SpecSA/cell-union verification after measuring adjacent-query selection overlap. If overlap is low, the extra masked work will lose.

## 2.5 Speculative pipeline: improve useful accepted work

No more theta or chain-cap sweeps.

Use three mechanisms:

1. **Offline MTP calibration**
   - Capture real target hidden states and top-K logits.
   - Fit the rank-16 correction with the prepared `mtp_calib` tool.
   - Require out-of-sample top-1 improvement before engine integration.
   - Target verification remains authoritative, so this must not change target outputs.

2. **Expansion-aware pruning**
   - Calibrate cold-expert cost from measured dispatch data.
   - Start with `lambda = 0`, which must reproduce the existing draft exactly.
   - Enable pruning only if accepted tokens per loaded expert and wall-clock decode both improve.

3. **Cheaper draft execution**
   - Optimize the Q6_K/Q4 draft-head path.
   - Cancel doomed draft chains asynchronously where safe.
   - Preserve the current shared-stream defaults that already tested faster.

**Success metric:** more committed tokens per second at 60k/120k, not merely higher acceptance or fewer chain-late events.

---

# Phase 3 — Prefill-specific program

Prefill needs its own plan because decode settings should not be sacrificed for it.

## 3.1 Exact IQ/MoE kernel work

Implement and validate independently:

- `v_xad_u32` sign application, with byte-for-byte dequantization tests.
- LDS-resident IQ grids.
- Stride-68 LDS layouts with `ds_read_b128`.
- Two-class MoE tiles: full tiles plus small remainder tiles.
- Row-innermost work ordering.
- One grouped launch per GEMM type where possible.
- Activation quantization deduplication, including gate/up sharing.

This attacks the largest prefill slice without relying on the previously disappointing repack path.

## 3.2 Make repack prefill-only or abandon it

`STRATA_PF_RP` gave about **+4.4% prefill but −11% short decode**.

Only revisit it if the engine can:

- Use repacked weights during prompt processing.
- Release or bypass that state before decode.
- Preserve the normal decode path and expert residency.

Otherwise, close it as a net loss.

## 3.3 Prefix-aware two-stage chunk planning

Fit separate cost models for the two unequal stages:

\[
t_s(n,P)=c_s+b_sn+a_sn(P+n/2)+d_sP
\]

Then solve the two-machine flow-shop schedule rather than using equal-time chunks.

Guardrails:

- Minimum chunk size based on measured per-token efficiency.
- Larger initial chunks for longer prompts.
- Accept a plan only if predicted gain exceeds model error.
- Quality-gate every new chunk schedule; chunk size changes GEMM tiling and can change outputs.
- Hide draft-KV/checkpoint work behind the next stage’s compute where possible.

Only after card 1 has slack from the kernel work should you test a **prefill-only** 23/25 or 24/24 split, restoring the decode-optimal split afterward.

---

# Phase 4 — Separate experimental tracks

These must not contaminate the production Flash Next baseline.

## 4.1 Trained Flash Next loop adapter

The host loader is verified; device math is prepared. Proceed only in an experimental binary.

Required order:

1. Compile and run kernel parity tests.
2. Wire the loader and device math.
3. Prove `T=1` is the unchanged baseline.
4. Prove cache snapshot/restore and speculative rollback.
5. Run PPL and task-level evaluations.
6. Measure **tokens per task and wall-clock per task**, not just tok/s.

This adapter can intentionally change reasoning behavior and token count. Treat it as a quality/efficiency project, not a guaranteed lossless speed feature.

## 4.2 Hy4

Keep Hy4 secondary until it beats the current Flash Next service.

- First fix the B6 `k_embed_sk` host-mapped embedding fault.
- Then run the full gate:
  - 200/200 IDs.
  - Acceptance above the current 1.897 baseline.
  - Decode above 30.29 tok/s.
  - Prefill above 182.8 tok/s.
- In parallel only if resources permit, test the prepared prefill work:
  - NUMA node-1 hugepage placement.
  - GPU route histogram.
  - Fused dequant/grouped GEMM.
  - Remove host routing synchronization only where data dependencies permit.

If B6 cannot pass, stop pursuing the old 100/500 tok/s theory. The measured kernel-rewrite paths are largely exhausted at parity.

## 4.3 Inkling

Only resume if you want Inkling as the served model.

Priorities:

1. Preserve the deployed prefill and prompt-reuse wins.
2. Finish decode launch/handoff overlap.
3. Improve long-context attention and KV capacity.
4. Make DSpark pay by reducing small-batch verify cost; its current acceptance gain is outweighed by verify cost.
5. Add KV parking and safe 8-bit KV for multi-agent contexts.

## 4.4 Qwen3.8-27B / vLLM

DSpine is a separate model-specific experiment. It could plausibly improve on DFlash2 by roughly the published ~10%, but only after:

- A working gfx906 port.
- Correct block-causal attention and 8192-token drafter window.
- FP16 overflow testing.
- Target-verified lossless decoding.
- A same-day comparison against the existing 73.7 tok/s DFlash2 setup.

It should not delay Flash Next work.

---

# Hardware policy

Keep HBM overclocking and the 32 GB MI50 timing profiles out of this plan. They are not transferable to the 16 GB cards and have already produced hangs/ECC errors elsewhere.

Under the current local rules, do not change clocks, power caps, or thermal limits. If a separate hardware-maintenance track is later authorized, the only reasonable candidate is a **power-neutral GFX undervolt**, with stock `pp_table` backup, ECC/RAS monitoring, thermal gates, and automatic rollback. It is not a prerequisite for the software plan.

If the software phases produce only small gains, the honest step-change is more VRAM/newer hardware—not another month of flag tuning.

---

# Adoption gates for every change

A change ships only when all applicable checks pass:

1. **Default-off and rollback ready.**
2. **Kernel parity:** exact where claimed; otherwise FP32/FP64 reference error within the kernel’s contract.
3. **Quality:** same-day PPL baseline, `bad=0`, `target_match=1.0`, and `|ΔPPL| ≤ 0.3%`.
4. **Acceptance:** MTP/DFlash acceptance not lower unless wall-clock throughput clearly improves.
5. **Performance:** at least three rotated paired rounds; report median and paired interval.
6. **No hidden regression:** short, 60k, 120k, prefill, decode, VRAM, and temperatures all reported.
7. **No greedy-SHA gate:** this box is not token-reproducible even with identical binaries.
8. **Record the decision:** append to the session RAG with evidence and supersede stale claims.

---

# Practical targets

These are goals, not promises:

| Track | Near-term gate | Stretch outcome |
|---|---|---|
| Flash Next short decode | Beat same-day baseline consistently | 70+ tok/s |
| Flash Next 60k | Decode >60 tok/s, prefill >750 tok/s | Sustained improvement without turn-type regressions |
| Flash Next 120k | Decode >50 tok/s, prefill >700 tok/s | Larger gain from exact indexer/top-k work |
| Hy4 | Beat 30.29 decode / 182.8 prefill | Reassess 50/500 only after B6 and prefill kernels pass |
| Loop adapter | T=1 identical, task quality preserved | Lower tokens and wall-clock per completed task |
| Inkling | Beat its current same-day decode baseline | 60+ short decode before another DSpark attempt |

If the Phase 1 experiments are neutral and the first two Phase 2 kernel projects do not produce statistically credible gains, stop broad optimization and keep the current production configuration. The remaining upside would then be concentrated in the loop-adapter research or hardware changes, not routine tuning.
