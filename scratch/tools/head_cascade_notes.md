# head_cascade_gfx906 — design note (prepared, not built, not run)

Owner file: `engine/src/kernels/cuda/head_cascade_gfx906.hip.h` on branch `gfx906-fn-1127`.
No existing source file is edited. No build, GPU run or commit was performed for this task.
Status: opt-in, unwired, unmeasured. Everything below is static analysis of the code in that header.

## What it is

A two-stage exact-check cascade for the `lm_head` of `src/core/layer.cpp:1412-1428`:

1. **Full-vocab low-bit shortlist.** Quantize the fp32 activation `bb.mixed` once more,
   to a 4-bit `q4x` block (`{float d; uint8 nibbles[16]}`, 20 B / 32 elements, code =
   `clamp(nearest(x/d), -7, 7)`, nibble = code + 8, d = amax/7). One wave64 per
   vocabulary row scores all `n_out` rows against the canonical S-family weight planes
   (`codes`, `scales`, `offset`, `SForm`) using `v_dot4_i32_i8` for four elements at a
   time and a native DPP wave64 sum. It writes the approximate score to
   `logits[row]`, a per-row worst-case error bound to `bound[row]`, and zeroes
   `selected[row]`.
2. **Device-only top-M select.** A single 256-thread kernel repeatedly finds the
   largest still-unselected approximate score (DPP max + min-id across four waves),
   writing `M = 256` ids to `shortlist[]`. The draft token is forced into slot 0 and
   excluded from the scan. The same scan reduces `max(bound[])` into `*worst_err`.
   Ties resolve to the lower token id. No atomics, no host sync, no allocation.
3. **Exact rescoring on only M rows.** One wave64 per shortlisted row recomputes the
   Q8_K-activation GEMV with the same per-element float decode as
   `s_gemv_q8k_split` (`src/kernels/cuda/s_gemv.cu:142-299`) and overwrites
   `logits[id]` with the exact score. It also stores the exact score in
   `exact[slot]`, so a later verification kernel or a captured graph can read the
   top-1/top-2 gap without a host round trip. The other `n_out - M` logits remain
   at their approximate values: the sampler (`sample_tokens`) still sees a full
   vocabulary vector, so repetition penalties and top-k/top-p keep working, but
   see approximate values outside the shortlist.

The cascade is a pure swap of the last GEMV of `lm_head`: it does not change the
`output_hc_norm/down/up` mix (line 1424) or the Q8_K quantization (line 1425).

## Exact API

All of this is in namespace `strata::kernels::head_cascade`.

```cpp
constexpr int kDefaultM = 256;

struct Workspace {
    uint8_t* q4;         // [ceil(n_in/32)][20 B]
    uint8_t* selected;   // [n_out] bytes
    float* bound;        // [n_out]
    int32_t* shortlist;  // [M+1] ids
    float* worst_err;    // one float = max(bound[])
    float* exact;        // [M+1] exact scores
};

uint64_t workspace_bytes(int64_t n_in, int64_t n_out, int M = kDefaultM);
void     workspace_init(int64_t n_in, int64_t n_out, int M, void* base, Workspace& ws);

bool head_cascade_lm_head(const float* x_f32, const uint8_t* x_q8k,
                          const uint8_t* codes, const float* scales,
                          const float* offset, const SForm& form, float* logits,
                          int64_t n_in, int64_t n_out, int draft_token, int M,
                          const Workspace& ws, void* stream, std::string& err);
```

`draft_token < 0` means no draft. `stream` is the caller's `cudaStream_t`/`hipStream_t`
passed as `void*` (the same convention as `s_gemv_q8k_split`). `workspace_bytes` is
called once at setup; the allocation is owned by the caller. `workspace_init` only
partitions it — every byte is written by a kernel before it is read, so no memset is
needed. `head_cascade_lm_head` enqueues four kernels on `stream` and returns; it
never synchronizes, allocates, or reads device memory on the host, so it is safe
to call inside a captured graph.

Rejected inputs (returns `false` with `err`): null pointers, uninitialised
workspace, `M < 1 || M > n_out`, `n_out >= INT_MAX-1`, `n_in` not a positive
multiple of 256, `group_elems` not a power of two >= 16, `code_bits` outside
`{2,4,8}`, an affine codebook whose decoded codes do not fit in int8, and an
`offset` plane that disagrees with `form.has_offset`.

## Replacing layer.cpp:1426

The existing tail of `lm_head` (`src/core/layer.cpp:1424-1427`) is:

```cpp
if (!lm_head_mix(tables, g, bb, stream, err)) return false;
strata::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
return gemv_quantized(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                      g.n_embd, wo->ne1, "output.weight", stream, err);
```

With a `strata::kernels::head_cascade::Workspace` allocated and initialised once
at setup, and a draft token id obtained from the verify window, the replacement is:

```cpp
if (!lm_head_mix(tables, g, bb, stream, err)) return false;
strata::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
return strata::kernels::head_cascade::head_cascade_lm_head(
    bb.mixed,                 // x_f32  -> q4x shortlist activation
    bb.head_q8k,              // x_q8k  -> exact stage
    planes.codes, planes.scales, planes.offset, form,
    logits, g.n_embd, wo->ne1,
    draft_token,              // int32, -1 when there is no draft
    strata::kernels::head_cascade::kDefaultM,
    cascade_ws, stream, err);
```

The `SForm` and `Planes` used are the ones already produced at lines 1416-1419.
`wo->ne1` is `n_out` (the vocabulary), `g.n_embd` is `n_in`. For a native
(`wo->native_data`) output weight the old `gemv_quantized` path is different
(`native_mmvq`); this header does not cover that case — guard the replacement
with `!wo->native_data` and fall back to the old call otherwise.

## Correctness: when is the argmax exact?

Notation for vocabulary row `v`:

* `x_i` — fp32 activation; `X8_i = d8[b] * q8_i` — the Q8_K image used by the exact stage;
  `X4_i = d4[b] * q4_i` — the q4x image used by the shortlist. Both quantizers
  round to nearest, so `|X8_i - x_i| <= d8[b]/2` and `|X4_i - x_i| <= d4[b]/2`,
  hence `|X4_i - X8_i| <= (d8[b] + d4[b]) / 2`.
* `w_i = decode(code_i) * scale_g + off_g` — exact float weight.
  `w^S_i` — the shortlist weight: `decode` rounded to an int8 byte (identical for
  `Affine`; for `Iq4Nl` the table is already integer) and the group scale applied
  once per quad after the `dot4` integer sum.
* `S_v = sum_i w_i * X8_i` (exact score), `T_v = sum_i w^S_i * X4_i` (shortlist
  score). The kernel computes `bound[v] = sum_i |w_i| * (d8[b]+d4[b])/2 + 1e-4*(|T_v|+1)`,
  which upper-bounds `|T_v - S_v|` including the F32 reassociation slack. The
  selection kernel writes `E = max_v bound[v]` to `*worst_err`.

**Guarantee.** Let `a` be the exact argmax, `S_a - S_b` its gap to the exact
runner-up, and let the shortlist contain the top M scores by `T` plus the draft
token. If `S_a - S_b > 2E`, then `a` is in the shortlist and the cascade's output
argmax equals `a`. Proof: if `a` were absent, at least M rows `v` would have
`T_v >= T_a >= S_a - E`, so `S_v >= T_v - E >= S_a - 2E > S_b`, contradicting
that `b` is the runner-up. Hence `a` is present; its exact score is written by
stage 3 and dominates every other row's exact score, so the argmax is preserved.
The draft token is included even when it is not in the top M, which is what a
speculative verify window needs for its accept/reject comparison.

The guarantee is about the **argmax only**. The other `n_out - M` logits are
approximate, so top-p/min-p/temperature samples from the tail can differ from a
full exact head. Greedy decode and the verify step's token comparison are exact
under the stated gap condition. A device-side check can compare `exact[0]` and
`exact[1]` against `2 * *worst_err` and set a flag, but no such kernel is in
this header (no host sync in the hot path).

## Compile risks (none checked — no build was run)

1. `__builtin_amdgcn_mov_dpp` / `__builtin_amdgcn_readlane` / `__builtin_amdgcn_sdot4`
   must be available in the HIP compiler for `--offload-arch=gfx906`. The DPP
   controls (`0xB1`, `0x4E`, `0x141`, `0x128`) are the ones used by
   `src/kernels/cuda/gr906.cuh:67-77` (`sum8_lanes`, `sum16_lanes`); the tail uses
   `readlane(0/16/32/48)` as in `engine/src/kernels/cuda/gdn_verify_fused_gfx906.hip.h:13-21`.
   `0x140` in that older header was replaced by the documented `row_ror:8` (`0x128`).
   Verify the reduction with a wave64 unit test before trusting top-M.
2. `memcpy(&i, &v, 4)` in the device helper `hc_nearest` is transcribed from
   `include/strata/kernels/quantize_act_dev.cuh:27-32`; a HIP front end that rejects
   it needs `__builtin_bit_cast` instead.
3. The header includes `<hip/hip_runtime.h>` directly and `strata/kernels/s_gemv.hpp`
   for `SForm`/`Codebook`. A CUDA-only translation unit cannot compile it; the
   guard is the caller's include site, not this file. `hipcc -O3
   --offload-arch=gfx906` with **no `-ffast-math`** (fast math would invalidate
   the bound and change the exact stage's rounding).
4. The `<<<...>>>` launches use `hipStream_t`; `stream` arrives as `void*` from
   `layer.cpp` (`cudaStream_t` in that TU). The HIP compat shim makes the two
   layouts identical on this branch, but a mismatch here would show up as an
   illegal stream argument rather than a compile error.
5. `__launch_bounds__(256)` and four `__shared__` arrays (16 B + 16 B in stages 1
   and 3; 56 B in stage 2) are within gfx906 limits. Stage 2 is a single block
   that runs `M` scans of `n_out` floats: O(M * n_out) reads, roughly 39 M floats
   for a 152 k vocabulary. This is correct but likely the dominant cost of the
   cascade; replacing it with a radix select is a follow-up, not a correctness fix.
6. The int8 weight restriction is a real form limit: an affine S8 form with
   `code_bias = 0` would wrap when packed into bytes, so the dispatcher refuses it.
   All S2/S4 and the common S8 biases (-16, -128) pass.
7. `n_in` must be a multiple of 256 (already checked at `layer.cpp:1420`) and
   `group_elems` a power of two >= 16; both are checked again in the dispatcher.
   A group smaller than four elements would break the quad/group alignment.
8. The exact stage uses four accumulators per lane and a wave64 DPP tree rather
   than `s_gemv_q8k_split`'s 16 accumulators and 32-lane shuffle tree. It computes
   the same sum in F32 but may differ in the last bits; the `1e-4` slack in
   `bound[]` is intended to cover that. A bitwise-parity test against the
   baseline `gemv_quantized` on the shortlisted rows is still required before
   making this a default.
9. No parity, correctness or performance gate was run for this task by design;
   all claims about speed are absent rather than estimated.
