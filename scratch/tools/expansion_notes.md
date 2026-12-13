# Expansion-aware dynamic tree drafting + truncation (gfx906 / Hy4-Flash-Next)

Status: **prepared only**. No build, no GPU run, no commit, no edit to any existing source file.
Two new files only:

* `engine/src/kernels/cuda/expansion_aware_gfx906.hip.h` (device code + dispatch API)
* `strata-scratch/tools/expansion_notes.md` (this note)

Branch: `gfx906-fn-1127`. Target hardware: MI50 / Radeon Pro VII, gfx906, wave64, 60 CUs,
HBM2, no MFMA/WMMA, no bf16/fp8. Target model: Qwen3.8-Flash-Next (512 routed experts,
top-10, 48/64 layers) in the Strata engine.

## 1. What the primitive does

It is an **opt-in post-draft prune/truncate stage**, not a replacement for the verifier.
After the draft layer has produced a tree of candidate continuations (MTP argmax chain plus
optional top-2 / lookup siblings), the primitive:

1. prices each node by the **cold experts its routing would newly load** (`ea_cost_kernel`);
2. scores every root-to-node path as `token_value_us * P(accept path) - lambda * cost_us`,
   applies a hard low-confidence gate and a hard cold-expert budget, and keeps the best
   path as a `keep[]` mask plus a compacted token list (`ea_prune_kernel`);
3. hands the pruned window to the existing verifier unchanged.

`lambda = 0` reproduces the old behaviour (ignore cost, keep the full draft). The default is
**off** until explicitly enabled by the integrator; nothing in the existing verify/draft path
changes when the header is not included or the launch is not called.

Objective: maximise **accepted tokens per newly loaded expert** by charging each branch for
the distinct not-in-VRAM experts it would force into the VRAM tier, and cutting branches
whose draft confidence cannot pay for their misses.

## 2. Exact API (file:line in the new header)

All line numbers refer to `engine/src/kernels/cuda/expansion_aware_gfx906.hip.h`.

| Item | Line | Contract |
|---|---|---|
| `kEaMaxNodes = 64`, `kEaExpertBits = 16`, `kEaWave = 64`, `kEaMetaWords = 8` | 50-53 | Hard caps; 512 experts / 32 bits = 16 words. |
| `struct ExpansionNode { token, parent, conf, depth, reserved }` | 59-67 | Tree node. Root: `parent < 0`, `token = -1`, `depth = 0`. `conf` = draft probability. |
| `struct ExpansionCostParams { ... }` | 74-90 | Cost model knobs; all times in microseconds. |
| `struct ExpansionAwareBuffers { ... }` | 126-140 | All caller-owned device buffers; detailed layout in header lines 92-125. |
| `ea_wave_sum`, `ea_wave_sum_i`, `ea_wave_best` | 147-188 | Wave64-safe butterfly reductions; `__shfl_xor` masks 32..1 on HIP, 16..1 on CUDA. No hard-coded `0xffffffffu` mask. |
| `ea_conf`, `ea_node_cost_us` | 190-200 | NaN-safe confidence clamp; device-callable single-node cost formula. |
| `ea_cost_kernel<MAX_NODES>` | 208-263 | Grid = 64 waves, 64 threads/wave, 64 B LDS. One wave per node: 512-bit shared bitset counts **distinct** cold experts; `cost_us`, `cold`, `cold_mass`, `value`, `cold_bits` written. |
| `ea_prune_kernel<MAX_NODES>` | 272-382 | Grid = 1 wave. Resets `keep[]`, scores each candidate path (parent walk + bitset union), wave argmax, writes `keep[]`, compacted `out_tokens[]`/`out_conf[]` and 8 `meta[]` words. No global atomics. |
| `expansion_aware_validate(cst, n_nodes, &why)` | 398-413 | Host-only shape check; no device calls. |
| `expansion_aware_plan()` | 415-422 | Fixed launch geometry for graph capture. |
| `expansion_aware_launch(buffers, cst, n_nodes, stream, plan)` | 424-437 | Two kernel launches, nothing else. No alloc/copy/sync/error check. |

`meta[]` write-back (header lines 118-125): `best_leaf, n_kept, cold_experts,
round(cost_us), round(1000*P_path), pruned, status, best_score_bits`. `status = 1` means no
path passed the gates and the caller must fall back to `T = 1` (no drafts).

Buffer ownership: the caller allocates all arrays once (setup / graph-capture time). The
kernels initialise every output element they write, so there is no `cudaMemsetAsync` and no
dependency on previous contents. The pointer tables `route_ids[i]`, `route_w[i]` and
`res_rows[l]` are **device-resident pointers to device memory**.

## 3. Expert-miss cost model: required inputs

The primitive needs five inputs groups; three already exist in the engine, two are new and
must be produced by a small device-side extension of the draft layer.

| Input | Shape / source | Notes |
|---|---|---|
| Residency table | `res_rows[l][e]`, `int32`, slot >= 0 in VRAM / < 0 cold; per layer | Same convention as `native_route_resident`'s `res_layer` and `hits.d_res` / `cache_base` in `src/core/verify.cpp`. MTP's `set_route_resident()` already consumes a 512-entry row of this form (see `include/strata/core/mtp.hpp:52-57`). |
| Routing ids | `route_ids[i][l*topk + r]`, `int32`, top-10 per node/layer | **New**: the draft layer's router logits for each drafted token, top-k selected by the same rule as the verifier. `ss.k = 10` for Flash Next. If `nullptr` for a node, it is priced as zero cold experts (for suffix / lookup point-mass drafts). |
| Router weights (optional) | `route_w[i][...]`, float | When present, cold cost is the summed router mass of cold entries; otherwise it is the distinct cold count. |
| Draft confidence | `nodes[i].conf`, float [0,1] | `probs[]` from `MtpDrafter::draft()` / `chain_prob()` (the draft's own probability), or the q-mass at the token when `STRATA_SPEC_PROB` / gated proposal is active (`mtp.spec_q()`, `spec_prob.hpp:75-77`, `gated_proposal.hpp:29-39`). NaN / out-of-range is treated as 0. |
| Calibration constants | `ExpansionCostParams` | `cold_load_us`, `branch_us`, `reject_us`, `token_value_us`, `lambda`, `min_conf`, `topk`, `n_layers`, `n_experts`, `max_new_experts`, `max_draft_depth`. |

Calibration guidance (to be measured, not claimed):

* `cold_load_us`: the incremental cost of one expert that is not in VRAM in a window —
  the PCIe/host-stage transfer plus DMA queueing and the wait for it. Order of magnitude is
  suggested by the `native_router.cu:253-264` note that routing swaps saved ~2.4 ms of PCIe
  experts in a window, but that is a **window total**, not a per-expert cost; derive the
  per-expert number from `STRATA_VERIFY_PROFILE` / dispatch stats (`src/core/dispatch_stats.hpp`)
  and the expert-cache hit counters before enabling the primitive.
* `branch_us`: one MTP step / extra draft branch on MI50 (drafter-side, not verifier).
* `reject_us`: one token's share of a verify window (hot-expert GEMV + QSA attention + router)
  — measure from a same-day `T = 1` vs `T = k` decode run, greedy, teacher-forced text.
* `token_value_us`: `1e6 / decode_tok/s` on the same card/context, e.g. ~25,000 us at 40 tok/s.
* `min_conf`, `max_new_experts`, `max_draft_depth`: policy gates. Start conservative
  (`min_conf` from the MTP acceptance curve in `include/strata/core/mtp.hpp:2-5`,
  ~0.85-0.89; `max_draft_depth` = configured `--spec` count; `max_new_experts` from the
  VRAM-tier slack) and sweep.

Correctness invariant: this stage **only changes how many draft rows enter the window**.
The verifier still decides every emitted token (`src/core/verify.cpp:3243-3664`, and the
host acceptance loop `while (a < T-1 && window[a+1] == outv[a]) ++a` in
`src/program/generate.cpp:19356-19357`). With `lambda = 0` and no gates it keeps all branches.

## 4. Hooking into the existing speculative loop with no host sync

Existing loop (relevant facts, read-only):

* `MtpDrafter::draft()` returns `drafts` and per-step `probs`; `chain_launch()` /
  `chain_outputs_ready()` expose them without a stream stall
  (`include/strata/core/mtp.hpp:136-193`).
* The window is staged and verified via `Verifier::run()` (`src/core/verify.cpp:3243`);
  the all-resident / doorbell graph is launched once (`verify.cpp:3380-3393`) and the host
  serves expert layers through mapped doorbells. In a layer split there is explicitly **no
  host sync between stages** (`verify.cpp:3552-3558`).
* `MtpDrafter::set_chain_rule(std::function<bool(int,float)>)`
  (`include/strata/core/mtp.hpp:145-148`) is the existing early-stop hook, but it is called
  on the **host** between draft steps; using it for a miss-aware rule would add a sync per
  step. The new primitive deliberately does not use it.

Integration plan (three placements, all sync-free):

1. **Between draft and window build (recommended).** On the drafter stream, immediately
   after the last `chain_outputs_ready()` / `draft()` launch:
   * a small device producer kernel builds `ExpansionNode[]` from `chain_tok()` /
     `chain_prob()` (or from the existing `drafts[]` / `dprob[]` after they have been copied
     to device by the drafter) and fills `route_ids[]` from the draft-layer router;
   * `expansion_aware_launch(...)` writes `keep[]` and `out_tokens[]`;
   * the existing window-builder kernel assembles `window[]` by reading `out_tokens[]` and
     `meta[1]` (n_kept) on the device. The host never reads the decision, so there is no
     `cudaMemcpy(D2H)` and no `cudaStreamSynchronize`; `Verifier::run()` is launched with the
     window already pruned.
2. **As graph nodes inside the window graph.** The two kernels use fixed grid geometry and
   caller-owned buffers, so they can be captured into the verify graph before layer 0.
   The drafter's `chain_launch()` event already feeds the window (`verify.cpp:848`); add the
   prune nodes after that event. `meta[6]` (status) is consumed by a device-side fallback
   selector that substitutes `T = 1` when no path is eligible — again without the host.
3. **Pipelined with the in-flight window.** Stage (1) for window *N+1* on the drafter stream
   while the host serves the doorbells of window *N*; the prune result is only read by the
   next window builder. This mirrors the existing `--pipeline-windows 2` arrangement.

Capture constraint: `n_nodes` and the launch geometry are fixed (`kEaMaxNodes` waves). If a
round produces fewer drafts, fill unused nodes with `conf = 0` / `parent = -1`, or pass the
smaller `n_nodes` (the launch grid stays fixed; extra waves early-exit at header line 222).
The verifier's own graph variants are keyed by `T` (`verify.cpp:3280-3299`), so an integrator
that must keep a fixed `T` can let the verifier run the full width and mask pruned rows in
its existing sampler instead of changing the graph set — the keep mask is already on device.

## 5. Compile risks (static analysis only — not compiled)

1. **`__shfl_xor` width.** The helper assumes HIP's `__shfl_xor(v, mask)` uses the full wave
   (`warpSize == 64` on gfx906), so mask 32 is legal. Verify with the ROCm/HIP version used
   by the branch (the repo has ROCm 6.x and a local 10.2 tree in `strata-scratch/`). If a
   toolchain exposes only 32-wide shuffles, replace `ea_wave_sum*` with the proven DPP +
   `readlane` pattern from `engine/src/kernels/cuda/gdn_verify_fused_gfx906.hip.h:13-27`
   (`__builtin_amdgcn_mov_dpp` 0xB1/0x4E/0x141/0x140, then `__builtin_amdgcn_readlane`
   lanes 0/16/32/48). This is the single highest-risk item.
2. **LDS atomics.** `atomicOr` on `__shared__ uint32_t` (header line 239) requires GCN3+
   shared atomics; gfx906 has them, but confirm with a tiny standalone HIP probe before
   wiring in. Fallback: private 16-word masks per lane + a DPP OR-reduction across the wave.
3. **`__float_as_int`** (lines 336, 380) is available in HIP; CUDA 12 marks some bit-cast
   intrinsics deprecated. The header is intended for HIP only; if a nvcc TU includes it,
   use `__float_as_uint` or a 4-byte `memcpy` instead.
4. **`inline constexpr` at namespace scope** (lines 50-53) needs C++17; the repo already
   uses this idiom (`include/strata/core/spec_prob.hpp:76-77`), so no flag change expected.
5. **Stream type.** `ea_stream_t` is `hipStream_t` under `__HIPCC__` and `cudaStream_t`
   otherwise (lines 31-37). The existing gfx906 kernels use `cudaStream_t` in HIP builds via
   hipify; if this header is included into a hipified `.cu`, confirm the alias does not
   collide, or simply pass the existing `cs_` (both resolve to the same handle).
6. **Block geometry.** Both kernels are `__launch_bounds__(64, 1)`; on gfx906 a 64-thread
   block is exactly one wave. Do not change to 32 threads: the butterfly would cover only
   half a wave and `ea_wave_best` would pick two different winners per 64-lane wave.
7. **Float discipline.** Do not compile with `-ffast-math`: `ea_conf()` relies on NaN
   comparison being false (line 192) and the tie-break relies on exact `==` (line 182).
   `-O3 --offload-arch=gfx906` is the intended configuration.
8. **Kernel parameter POD.** `ExpansionCostParams` is passed by value to `__global__`
   functions (lines 214, 278); it is a plain aggregate (floats/ints), so no host/device
   ABI issue, but keep it POD if fields are added.
9. **Graph capture and dynamic `n_nodes`.** The launch geometry is fixed, but the kernel
   reads `n_nodes` from a host argument captured into the graph. If `n_nodes` changes
   between replays, it must be either a device-memory value read by the kernel or the graph
   must be re-captured / the fixed-max convention used. Recommended: always pass
   `kEaMaxNodes` and mark unused nodes inactive.
10. **Include placement.** The header defines `__global__` kernels; include it only in a
    HIP (`hipcc`) translation unit. It is safe unused (no side effects, no allocation).
11. **Unconfirmed by measurement.** Every cost constant and the net benefit are static
    design inputs; no PPL, token-id, or throughput result is claimed here. The existing
    measurement rule applies: teacher-forced perplexity on the fixed 7,726-token text for
    correctness and same-day A/B decode runs for speed.

## 6. Files touched

* Created: `engine/src/kernels/cuda/expansion_aware_gfx906.hip.h`
* Created: `strata-scratch/tools/expansion_notes.md`
* Modified: none. In particular `CMakeLists.txt`, `include/strata/kernels/verify_kernels.hpp`,
  `src/core/verify.cpp` and `src/kernels/cuda/verify_kernels.cu` (pre-existing work-tree
  changes from other agents) were read only.
