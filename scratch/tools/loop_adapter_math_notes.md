# Flash Next loop-adapter device math (gfx906 / MI50, branch `gfx906-fn-1127`)

Status (updated 2026-12-01 23:08 UTC): **device parity PASSED on gfx906** (11/11 checks, worst rel_rms
5.9e-08; log `/tmp/opencode/loop_parity_final.log`). Three header bugs were fixed after the first parity run:
lane-offset low-rank loads, entry concat token stride, and the ignored `rem_delta` gate. The loader/CLI and
layer/verify hooks are now wired opt-in; see `loop_adapter_wiring_notes.md`. No commit or deploy.

Original status when this note was written: **prepared only**. No build, no GPU run, no commit, no edit to any
existing source file, CMakeLists or `/root/strata-ab`. Two new files only:

* `engine/src/kernels/cuda/loop_adapter_gfx906.hip.h` (device kernels + pure launch helpers; 521 lines)
* `strata-scratch/tools/loop_adapter_math_notes.md` (this note)

Target: MI50 / Radeon Pro VII, gfx906 (Vega 20, wave64, 60 CUs, no MFMA / WMMA / native bf16 ALU). All line
numbers below for the new header refer to the file as written; all `looped_qwen38_flash.py` / `qwen4_exp_mlx.py`
lines refer to the MIT reference in `/root/gfx-build/strata-scratch/loopedqwen/`.

## 0. Shapes — resolving the `entry_a [128,20480]` question

`hidden_size = 2560`, `hc_count = 4` ⇒ `hc_hidden = 4 * 2560 = 10240`; one **stream group** is `2560` values.
`entry_a` is `[rank=128, 20480]` because the low-rank input is the concatenation of two full widened states:

```
cat = concat( norm_s(s_prev), norm_a(anchor) )     # [tokens, 2*10240] = [tokens, 20480]
h   = cat @ entry_a.T                             # [tokens, 128]
delta = h @ entry_b.T                             # entry_b [10240,128] -> [tokens, 10240]
```

(`looped_qwen38_flash.py:285-291`, `:326-327`). The mixer is half that width: `mix_a [128,10240]`,
`mix_b [10240,128]` (`:353-358`, `:386-387`). LoRA is rank 16 for GDN / QSA / MoE router / shared expert,
`scale = alpha/rank = 32/16 = 2`, core pass slots `max_extra_passes = max_passes-1 = 7`, coda LoRA has **no**
pass gates (`max_extra_passes=0`) and covers the first 8 coda layers (`looped_qwen38_flash.py:55-62`,
`:480`, `:518-529`, `looped_qwen38.py:362-375`).

## 1. Exact math implemented (source-backed)

All of the following is FP32 arithmetic; `T` is the activation storage type (`float` or bf16 `uint16_t`).

| Primitive | Formula | Reference |
|---|---|---|
| Grouped RMS | per stream `r = sqrt(mean(x_group^2)+eps)`, `y = x_group/r * weight[stream_group+i]` | `qwen4_exp_mlx.py:289-310`; `looped_qwen38_flash.py:36-44` |
| Workspace entry | `ns=norm_s(s_prev)`, `na=norm_a(anchor)`, `s_hat=ns*rms_stream(anchor)`, `delta=(cat@A.T)@B.T`, `out=af+tanh(gs)*(s_hat-af)+gm*delta`, `gs/gm = base + pass[pi] + rem[ri]` | `looped_qwen38_flash.py:310-342` |
| Cross-pass mixer | `u=norm(m_prev)`, `delta=(u@mix_a.T)@mix_b.T`, `out = x + dk*x + g*delta`, `g/dk = base + pass[pi] + rem[ri]` | `looped_qwen38_flash.py:376-400` |
| Rank-16 LoRA | `h=x@lora_a.T`, `h *= 1+pass_delta[pi]+rem_delta[ri]`, `delta=(h@lora_b.T)*scale`, `out=base_y+delta` | `looped_qwen38.py:177-201`, `:397-425` |
| LoopCD | `e=mf+omega*(mf-ref)`, `out=e*sqrt((mean(mf^2)+eps)/(mean(e^2)+eps))` | `looped_qwen38_flash.py:1306-1320`; `looped_qwen38.py:61-65` |

Important details preserved from the reference:

* `pi = clamp(p_idx, 0, min(n_slots-1, max_slot))`, `ri = clamp(rem_idx, ...)` with `max_slot < 0` = no cap
  (`looped_qwen38_flash.py:332-338`, `looped_qwen38.py:164-168,384-388`). Callers pass `p_idx=p-1`,
  `rem_idx=T-1-p`, `max_slot=t_max-2` (`:1087-1088`, `:92`).
* **Pristine zero-init identity**: with zero base/pass/rem gates, `tanh(0)=0` and `gm=0` ⇒ the workspace entry
  returns `anchor`; with zero `gamma`/`delta_kappa` the mixer returns `x`; with `lora_b=0` the LoRA delta is 0.
  The kernels expose `bypass` (entry/mixer) and `active` (LoRA) flags for the untrained/ablated case; with
  `bypass=true` they copy input to output, which also keeps a zero-init trained checkpoint bit-identical.
* LoopCD's RMS-match target is **always `mf`** (the final pass), even when `ref = core_outs[0]` ("first")
  is selected for the extrapolation. `omega = 0` or a non-thinking/training pass returns `mf` unchanged;
  the launch helper simply refuses to queue when `omega == 0`. `eps` is the artifact RMS eps (1e-6 here).
  The deployed-loop note records `omega = 0.15` as the trained setting (DEC-20261130-004); this header takes it
  as an explicit argument and does not bake in a value.
* Both norms carry the trainable `[hc_hidden]` `GroupedRMSNorm.weight`; a `nullptr` weight means all ones.

## 2. API of the new header (`engine/src/kernels/cuda/loop_adapter_gfx906.hip.h`)

| Item | Line | Contract |
|---|---|---|
| fixed constants (`kWave=64`, `kHidden=2560`, `kHcCount=4`, `kHcHidden=10240`, `kCatElems=20480`, ranks 128/128/16, `kBlock=256`, `kMaxPassSlots=8`) | 43-54 | Compile-time geometry; `kMaxNormGroup=4096` is the static LDS cap for one stream group. |
| `lad_wave64_sum` | 59-73 | Native gfx906 DPP butterfly + `readlane` broadcast (same pattern as `gdn_verify_fused_gfx906.hip.h:13-21`); CUDA fallback uses 32-lane `__shfl_xor_sync`. Every lane receives the full sum. |
| `lad_traits`, `lad_f32`, `lad_from_f32`, `lad_load_vec` | 76-112 | `float` and bf16-as-`uint16_t` activation types; one 16-B `uint4` load per vector; bf16↔fp32 exact widen / RNE narrow (mirrors `include/strata/kernels/bf16_bits.hpp:37-59`). |
| `lad_slot`, `lad_gate` | 115-129 | Device pass-slot clamp and `base + pass[slot] + rem[slot]`; null pointers contribute zero. |
| `lad_grouped_rms_kernel<T>` | 136-188 | One CTA per (token, stream), 256 threads = 4 waves. Writes fp32 normed·weight to `y` and optional per-stream RMS. The shared `[hc_hidden]` weight is indexed by stream (`row % hc_count`), not by token row. |
| `lad_lowrank_project<T,R>` / `lad_lowrank_dot<R>` | 193-220 / 224-236 | Generic fp32 low-rank projection (A matrix) and rank-fp32 row dot (B matrix, four `uint4` loads per row); `rank_gate` applies the LoRA pass gate while writing the projected vector. |
| `hc_workspace_entry_kernel<T>` | 243-278 | One CTA/token: `(cat@A.T)@B.T` (rank 128), `s_hat`, `tanh(gs)`, `gm*delta`; `bypass` copies anchor. |
| `hc_cross_pass_mixer_kernel<T>` | 285-314 | One CTA/token: `(u@mix_a.T)@mix_b.T` (rank 128), `x*(1+dk)+g*delta`; `bypass` copies x. |
| `lora_rank16_kernel<T>` | 322-350 | One CTA/token, generic `in_dim/out_dim`: rank-16 delta + pass/rem gate + `alpha/rank` scale, added to optional `base_y`; `active=false` copies/zeroes output. |
| `loopcd_extrapolate_kernel<T>` | 357-422 | One CTA/row, two passes over the row: wave64 reduction of `mf^2` and `e^2`, then `e*sqrt((sum_mf+n*eps)/(sum_e+n*eps))`. |
| `launch_entry_norms<T>` | 431-444 | 2 launches: normed `prev` → `cat[0:hc_hidden]`, normed `anchor` → `cat[hc_hidden:]`, plus `rms_anchor`. |
| `launch_mixer_norm<T>` | 447-455 | 1 launch: normed `m_prev` → `u`. |
| `launch_workspace_entry<T>` | 458-476 | 1 launch of `hc_workspace_entry_kernel` with explicit norm scratch and all gate buffers. |
| `launch_cross_pass_mixer<T>` | 478-495 | 1 launch of `hc_cross_pass_mixer_kernel` with explicit `u` scratch and gate buffers. |
| `launch_lora_rank16<T>` | 497-510 | 1 launch for one projection (call once per wrapped GDN/QSA/router/shared-expert/coda matrix). |
| `launch_loopcd<T>` | 512-520 | 1 launch over `n_rows` rows of length `n` (10240 for a widened hidden state). |

All launch helpers accept `lad_stream_t` (`hipStream_t` on HIP, `cudaStream_t` on CUDA), validate only shapes /
pointer nullness, queue nothing on invalid input (`false`), and never allocate, memcpy, memset, synchronize,
query errors or read the environment.

## 3. Caller-owned buffers (no allocation inside the header)

| Buffer | Shape / dtype | Produced by | Consumed by |
|---|---|---|---|
| `prev`, `anchor`, `x`, `m_prev`, `mf`, `ref`, `out` | `[n_tokens,10240]`, `T` = `float` or bf16 bits | engine | entry / mixer / LoRA / LoopCD |
| `cat` scratch | `[n_tokens,20480]`, fp32 (80 KB/token) | `launch_entry_norms` | `launch_workspace_entry` |
| `rms_anchor` scratch | `[n_tokens,4]`, fp32 | `launch_entry_norms` | `launch_workspace_entry` |
| `u` scratch | `[n_tokens,10240]`, fp32 (40 KB/token) | `launch_mixer_norm` | `launch_cross_pass_mixer` |
| `entry_a / entry_b`, `mix_a / mix_b`, `lora_a / lora_b` | fp32, trained adapter tensors | adapter loader | respective kernels |
| `g_*`, `gamma*`, `dkappa*`, `pass_delta`, `rem_delta` | fp32, `[slots,width]` or `[width]` | adapter loader | gates (`n_slots=7` core, `0` coda) |
| norm weights | `[10240]`, fp32 | adapter loader | norm kernels |

Vectorized `uint4` paths assume 16-B aligned row starts; this holds for every shape here (`2560*2 = 5120 B`,
`10240*2 = 20480 B`, `20480*4 = 81920 B`, LoRA rows `16*4 = 64 B`). The B-row dot assumes `out_dim % 4 == 0`
(rank 16/128), true for all listed projections. `out` must not alias `mf` / `ref` in LoopCD (the second pass
re-reads them); entry/mixer/LoRA outputs may alias their inputs because each CTA writes only its own row and
reads it before writing.

Per pass `p >= 1` the intended sequence is: `launch_entry_norms(anchor, m_prev)` → `launch_workspace_entry`
→ for each of the 16 core steps, `launch_mixer_norm(m_prev, step i)` → `launch_cross_pass_mixer` → each
wrapped projection's `launch_lora_rank16(..., p_idx=p-1, rem_idx=T-1-p, max_slot=t_max-2)`. After the final
pass, optionally `launch_loopcd(final, ref=core_outs[0] or core_outs[-2], ...)` before the coda. The coda LoRAs
use `n_slots=0, has_pass_gates=false, scale=2`.

## 4. gfx906 / capture / numerical choices

* **wave64 & DPP**: all reductions use `lad_wave64_sum`; CTAs are 256 threads = four 64-lane waves, one wave
  per low-rank output row, with the rank split across waves. No hard-coded 32-lane mask in the HIP path.
* **uint4 loads**: activation vectors (norm and GEMV), low-rank B rows and LoopCD final/ref vectors use 16-B
  loads; scalar tails cover any remainder.
* **No host sync / capture safe**: launch geometry depends only on `n_tokens`/shapes passed at capture time;
  scratch is caller-owned and every output element is written. Replays re-read the same device buffers.
  Caveat: `p_idx`, `rem_idx`, `omega`, `scale` and the `bypass`/`active` flags are kernel parameters captured
  **by value**. A driver that needs a different pass index inside one replayed graph must capture one graph
  per pass (or adapt the helper to read those values from a device int written by an async H2D copy, as
  `loop_lanes_gfx906.hip.h:9-19` does for `loop_pass_idx`).
* **No `-ffast-math`**: `sqrtf`, `tanhf`, `fmaf` are ordinary HIP maths; the build's gfx906 target already omits
  `--use_fast_math` (CMakeLists.txt:716). No `__expf`-style approximations, no reassociation-dependent logic.
* **FP32 adapters**: all accumulations are fp32, including LoRA (the MLX eval fast path casts to the activation
  dtype, but `fp32_lora_eval=True` / training use the fp32 path we mirror). bf16 activations are widened exactly.
* **Reduction order differs from MLX** (wave64 butterfly vs. a single matmul), so this is a numerical
  equivalent, **not** a bit-exact claim. The zero-init identity and the gate/slot clamping are exact.

## 5. Not done / limits

* No build, no compile check, no GPU run, no parity test, no performance measurement, no commit, no wiring into
  the engine. Compile under `-O3 --offload-arch=gfx906` with no `-ffast-math` when integrating.
* `hidden` must be ≤ `kMaxNormGroup=4096` and row sizes must be 16-B aligned for the vectorized path; both hold
  for `hidden=2560`. `max_slot` is host-supplied; passing a stale trained-slot cap is a caller error.
* The header is standalone (no `strata/` includes) so it can sit beside `loop_lanes_gfx906.hip.h` and the other
  opt-in gfx906 headers; it compiles for CUDA too (warp32 fallback) but is intended only for gfx906.
