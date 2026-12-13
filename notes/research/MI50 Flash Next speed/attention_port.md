# gfx906 attention port — CPU/static pass (2026-11-25)

Scope: engine 0.1.58 tree at `/root/gfx-build/portfolio/mi50-strata`. No GPU job, no build, no A/B run: the owner is
running those. Evidence tags: **[D]** code inspection / CPU simulation (unconfirmed until built), **[M]** measured
elsewhere (see cited notes). Only `src/kernels/cuda/qsa_decode_attn.cu` was edited; `qsa_prompt_attn.cu` was left alone.

## 1. Call-site map on gfx906 (Flash-Next)

| Path | Call site | Kernel actually used on gfx906 |
|---|---|---|
| Prompt QSA, indexer + top-k | `src/prefill/prefill.cpp:8042-8054` (scores at `:8048-8052`, top-k `:8053-8054`); second prompt path `:4733-4736` | `qsa_block_scores`/`qsa_block_topk`, scan **all** blocks of the visible context |
| Prompt QSA, attention | `src/prefill/prefill.cpp:8058-8069` and `:4746-4763`: `qsa_prompt_attn_batch` first, then per-chunk `qsa_decode_attn_batch` | gfx906 dispatch `src/kernels/cuda/qsa_prompt_attn.cu:2482-2486` → `qsa_prompt_attn_gfx906` at `:3019-3042`. That function requires fp16 pools and `STRATA_GFX906_PATTN>0` (`:3028-3032`), otherwise returns false → **FP32 fallback**: `attn_chunk_kernel` via `qsa_decode_attn_batch` (`qsa_decode_attn.cu:1061-1071`). With `--kv int8` K1 can never be taken. |
| Decode, single token (non-verify) | `src/core/layer.cpp:1278-1280` | `qsa_decode_attn_step` (`qsa_decode_attn.cu:1196-1242`); the two switches deliberately do not apply here |
| Decode verify window | `src/core/verify.cpp:2080-2082` (rows), `:2107-2115` (slots → per-row), `:2126-2128` (per-row), `:2154-2156` (batch); split attempt `:2148-2151` is sm_80+ only (`qsa_prompt_attn.cu:2385-2387` returns false on HIP) | `attn_chunk_kernel` (+ `attn_merge_kernel`/`attn_merge_v2_kernel`, `:699-802`); slots/rows variants fall back to per-row batch calls on gfx906 (`:1100-1107`, `:1172-1182`) |
| MTP drafter window | `src/core/mtp.cpp:1193-1194` | same `qsa_decode_attn_batch` |

**Global/SWA:** there is no separate sliding-window attention call site for Flash-Next in this engine. All 12 QSA
layers use one global sparse selection (`qsa_block_topk` at `prefill.cpp:8053-8054`, `layer.cpp:1270-1273`).
`sliding_window` exists only in the DeepSeek V4.1 path (`src/dsv41/ds4_model.cu:569`) and as a `window` argument in the
vLLM lab's FA launcher (`mi50-vllm-lab/upstream/PR-dflash2.md:15`), neither of which this engine calls for Flash-Next.

**Which kernel dominates at 57k [D, not measured on this box].** No per-kernel profile at 57k exists in the local notes.
Statically, the only attention-side work that **grows** with 57k is the indexer/top-k at `prefill.cpp:8048-8054`; QSA's
budget is 512 four-token blocks (2,048 cells), so `attn_chunk_kernel` (`qsa_decode_attn.cu:289-299`, grid sized by
`cap`, real width from `step[kStepWidth]`) is essentially context-length invariant. This matches the measured picture:
gfx906 decode falls only ~9 % from 4k to 128k (`flashnext_hotspots.md:13,15`) and the long-prompt hotspot is scorer/
top-k, not core attention (`flashnext_hotspots.md:19,27`). Within the attention kernels themselves the chunk pass is
the fixed-size cost centre; **at 57k the context-dependent winner is the scorer/top-k, so porting the two switches can
only improve the fixed-size attention part**. Decode at 57k is dominated by expert cache misses and pipeline scheduling
(`flashnext_hotspots.md:15,25`), not attention.

## 2. What changed

The two PR #5361 switches were **already present** in this tree's `qsa_decode_attn.cu`: gfx906 device check
(`:804-830`), query-swizzle store/read (`:151-159`, `:217-225`, `:233-243`), `reduce12_gfx906` (`:91-119`), env gates
and dispatch (`:965-978`, `:991-1023`, `:1100-1106`). They were restricted to `kv_mode == 1` (INT8 pools), which meant
the **FP16-pool FP32 prompt fallback** — the path a 57k prompt actually takes — could not use them.

Changed (all in `src/kernels/cuda/qsa_decode_attn.cu`):

1. `:969-974` — allow the opt-in path for `kv_mode == 0` as well as 1, still requiring: env flag on, gfx906 device with
   64-lane wave, `kernel < 0` (env choice), and no lane-cell scoring.
2. `:992-1023` — dispatch `attn_chunk_kernel<0,false,true,{false,true}>` for fp16 pools and the existing `<1,...>`
   instantiation for int8 pools; trace now prints `kv_mode`. The same env flags, same opt-in semantics.
3. `:1104-1106` — make `qsa_decode_attn_slots` decline (→ per-row batch calls) for fp16 pools too when the swizzle is
   active, so the slots path reaches the swizzled kernel instead of a mismatched unswizzled one.

**Bit-identity [D]:** query swizzle is a bijective XOR of LDS dimensions with the reads undoing it, so every product
and its order are unchanged; `reduce12` performs the same pairwise adds as `warp_sum`'s xor 16/8/4/2/1 butterfly,
distributed across lanes (verified by CPU simulation: all 16 heads × 32 lanes, max |reduce12 − warp_sum| = 0.0).
The kernel body, scale products, softmax and merge are untouched; no new quantisation, no int8 KV, no precision change.
With either flag unset the previously selected kernels are launched exactly as before.

**Not changed:** `qsa_prompt_attn.cu`. Its K1 gfx906 prompt kernel is a 64-lane wave design with lane = cell
(`:2609`, `:2691-2720`, `:2884-2903`); the 32-lane, 12-head reduce12 swizzle does not map onto it, and K1 rejects int8
pools anyway (`:3028-3032`). Porting there would be a new kernel, not this switch.

## 3. fa_pth / pth_dec assessment: not a drop-in, no integration performed

`fa_pth` (`mi50-vllm-lab/kernels/fa_pth/fa_pth.patch:70-165`, `docs/RESULTS.md:106-134`) and `pth_dec`
(`kernels/pth_dec/pth_dec.cu:86-160`, `pth_dec.cpp:25-41`, `docs/RESULTS.md:136-158`) are fast because they own their
cache layout. Strata's contracts differ in ways that cannot be bridged without changing outputs:

- **Cache layout.** Lab kernels need vLLM's 260-byte per-token-head row `[K 256 | fp32 scale | V 256 | fp32 scale]`
  (`pth_dec.cu:95-96,153-155`; `pth_dec.cpp:27-41`). Strata uses separate planes `[page][kv_head][slot][256]` with
  **four fp16 scales per 64 values** (`include/strata/kernels/kv_q8.hpp:5-12,22`; `qsa_decode_attn.hpp:23-33`), and
  possibly fp16 pools or q4_0. One fp32 scale per row is not the same dequantisation.
- **Selection semantics.** Lab FA is dense causal paged attention over `[0, seq_len)` with a block table and a
  `window` argument (`test_pth.py:29-56`). Strata attends to `ids[]` (512 four-token blocks + tail) via a page table,
  with `page == -1` cells masked to score `-FLT_MAX` and weight 0 (`qsa_decode_attn.cu:160-170,208-214,264-266`).
  A paged FA kernel would need a gather or an index-aware rewrite of its K loop.
- **Precision.** `fa_pth` quantises Q to q8_0; its measured error floor is that quantisation
  (`docs/RESULTS.md:109,113`). Strata's q is fp32 with a power-of-two prescale and hi/lo fp16 split
  (`qsa_prompt_attn.cu:136-154`), and the decode kernel is fp32 (`qsa_decode_attn.hpp:45-51`). Adopting q8_0 is a
  lossy precision change and is excluded by the task rule.
- **Shape/merge.** `pth_dec` checks `Hq/Hkv == 6` (`pth_dec.cpp:76`) and takes fp16 Q (`pth_dec.cpp:54-57`);
  Strata has `G = 12` (`qsa_decode_attn.cu:23-25`), fp32 Q, scratch layout
  `[n_chunks][n_head][HD+2]` (`:953-957`) and an `expf`/`-FLT_MAX` merge (`:699-722`) versus the lab's log2 partials
  and fp16 combine. Its one-key-read-for-all-rows schedule is graph-safe (`:22-23`), which is the one property that
  transfers directly.

**Integration plan if a bit-exact version is ever wanted (not attempted):** (1) new kernel under my owned
`qsa_gfx906_*.h`/`qsa_decode_attn.cu`, no cache-format change — read Strata's existing `k_q`/`k_scale` planes through
the page table and selected `ids`, preserving the per-64 fp16 scales and `-FLT_MAX` masking; (2) keep fp32 Q and the
exact `load8<KV_MODE>` products, use the lab's wave64 DPP reduction only as a *replacement pairing order*, then prove
bit-identity with the existing parity tools (`src/kernels/qsa_merge_daily_parity.cpp:252-260`,
`src/kernels/kv_hybrid_parity.cpp:215-278`); (3) emit Strata's existing partial layout so `attn_merge_kernel` is
unchanged; (4) gate on `STRATA_GFX906_ATTN_...`, off by default; (5) only then run PPL/top-1 and interleaved A/B.
Obstacles: items above, plus the lab kernels' 15-case parity is against *their* float64 reference, not Strata's
bitwise reference; the measured 3.2-4.5x is not evidence of bit-identity.

## 4. Validation owed before deployment (not done here)

Build every backend touched (HIP here; the file is CUDA/HIP-shared), then: PPL |Δ| <= 0.3 % vs 10.4986
(`pr5361_port_checklist.md:19-22`), greedy text on code/prose/57k, MTP acceptance not lower, paired interleaved A/B
(>=3 rotated rounds), and trace flag `STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE` /
`STRATA_GFX906_ATTN_REDUCE12_TRACE` to confirm the new mode-0 path is actually selected.

**Confidence:** high that the edit is opt-in and bit-identical (static proof + CPU simulation); medium on speed gain
(no GPU measurement); high that fa_pth/pth_dec cannot be integrated without changing outputs under the stated rules.
