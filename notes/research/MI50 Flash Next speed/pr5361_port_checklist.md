# PR #5361 port checklist for this engine (0.1.58 / old tree)

Source patch: `pr5361.diff` in this folder. Reference measurements: `docs/AMD_MI50.md` inside the patch.
Rule: port in this order; after each state, check standalone microbench hash + greedy text on code/prose/long10k.
Do **not** import the branch config: keep `--kv fp16`, `--spec 2`, and recalibrate `--prefill-pipe` here.

## Already ported (uncommitted, NOT built or deployed)

- [x] `include/strata/platform/hip_compat/strata_hip.h`: `__shfl_xor_sync` -> `strata_shfl_xor` (DPP/ds_swizzle for constant masks 1/2/4/8/16). Bit-identical; ~4 us/token.
- [x] `src/kernels/cuda/native_bf16.cu`: `mmvf_rows()` helper, RPB 4->2, single token via rows kernel. Removes the 509-512-block dispatch stall (~46 -> ~11 us/router call).
- [x] `src/kernels/cuda/sampler.cu`: `sampler_greedy_kernel` eight loads in flight (strict `>` and ascending order preserved).
- [x] `src/kernels/cuda/verify_kernels.cu`: `row_top_prob_kernel` eight loads in flight (same sum order).
- [x] `src/program/generate.cpp`: `pl_prepare` uses `reserve_prefill(o.spec, e)`; `pl_apply` defers while a verifier is in flight on HIP.
- [x] `src/core/dflash2.cpp`: both `STRATA_USE_HIP` guards extended with `STRATA_HIP_GFX906`.
- [x] `src/kernels/cuda/iq_kernels.cu`: `exp_blob()` helper (global address space) applied to all 23 `(const uint8_t*) grp_ptr[g]` casts.

## Gate before deploying any of the above

1. One build: `gpurun -p strata_build -- bash -c 'STRATA_TARGETS=strata MAX_JOBS=4 exec lab/strata/build.sh'` (needs the service stopped for RAM).
2. PPL gate: |dPPL| <= 0.3% vs 10.4986 with `--adapt-every 0`.
3. Greedy text on 3 fixed prompts (code/prose/57k), MTP acceptance not lower.
4. Paired interleaved A/B, >=3 rotated rounds, 95% paired CI lower bound > -2% (exabit rule).

## Remaining, in order

### A. `fused_gr.cu` (decode, highest value) — PORTED, unbuilt
- [x] `GR_DOWN_PF` kernel from patch lines 1128-1230 (6 rows/block, 40 weight chunks up front, 1-3 tokens, same sums). Constants `PF_RB=6`; `set_staged_attr` in `down_chunk`; dispatch under `STRATA_GR_DOWN_PF=1 && exact_t && ct<=3`.
- [x] `GR_UP` occupancy: template `gr_up_fast_kernel<MT>` and `GR_UP_OCC __attribute__((amdgpu_waves_per_eu(3)))`; `launch_up_fast()` switch on `m.T`.
- [x] `STRATA_GR_DOWN_TG` test knob in `down_tg()` (`a` -> 1/2/3 by ct).
- [x] **Correctness fix**: stream-local `g_gr_part` slots (kGrSlots=16, mutex registry), `GrMulti::slot`, `fin` path, `STRATA_GR_FIN_SEP=1` to restore the separate finish launch. The old module-scope array raced the MTP drafter against the verifier.
- [ ] `STRATA_HIP_SWIGLU_FUSED=1` switch — not located yet.
- [ ] Deliberately skipped: `GR_DOWN_ROWS`, `GR_SPLIT_NORM`, and the patch's q8-ownership change.

### B. `iq_kernels.cu` (decode, exact) — PORTED, unbuilt
- [x] `row_dot_multi_r2()` helper and `mmvq_multi_kernel<..., XL, R2>`: `STRATA_IQ_MMVQ_XLDS=1`, `STRATA_IQ_MMVQ_R2=1` (ncols 3/4), `STRATA_IQ_MMVQ_RB` default 4 / supports 16. Same warp_sum tree.
- [x] `STRATA_EXP_X4` with `x4_sums()`, `STRATA_EXP_GU_H2` / `STRATA_EXP_DOWN_H2` half-warp kernels, `STRATA_EXP_LDS_Q50=1`, `STRATA_EXP_GU_WPE=3`.
- [x] Address-unit fixes: `nib_mask()` uses `v_perm` under HIP, 64-lane `row_dot64()` uses `strata_shfl_xor`, `alignas(16)` -> `__align__(16)`.
- [ ] Skipped: `STRATA_GU_FMTS X(20)` default-path change, `gu_ipb()` (no caller).

### C. Repacked expert GEMM (prefill, largest upside) — PORTED, unbuilt
- [x] Added `src/prefill/rp/` (6 files), `src/prefill/rp_moe.cu`, `include/strata/prefill/rp_moe.hpp`.
- [x] CMake: `rp_moe.cu` in `strata_mmq` (CUDA and HIP branches), conditional bench targets.
- [x] `gemm.cu`: `STRATA_GEMM_DENSE_MMQ`, per-Gemm repacked state, `STRATA_DENSE_RP` dispatch, dense opt-out; preserves the earlier gfx906gemm and rocBLAS-table edits.
- [x] `prefill.cpp`: `rp::Context`, `STRATA_PF_RP_CHECK`, repacked slot sizing, gather/product dispatch, bitwise check vs MMQ. Use `STRATA_PF_RP=2` first (buffer sizing only, MMQ products unchanged).
- [x] Draft head/peer/fused paths deliberately left canonical/MMQ.
- [ ] Not added: `rp_expert_bench.cpp`, `dense_mmq_bench.cu` (CMake targets exist but have no sources); `STRATA_DENSE_MMQ_PROFILE` debug switch.
- [ ] Syntax-only HIP compiles of rp_moe.cu / gemm.cu / prefill.cpp passed (agent, ROCm 10.2 clang). Full build + gates still needed.

### D. Optional
- [ ] `STRATA_MTP_STAGE0` default 0 (drafter on last card; slower on card 0 upstream).
- [ ] Draft vocabulary restricted to German/English; upstream raised prose acceptance 65/128 -> 80/130, but this changes the sampling set and needs its own quality gate.

## Do not port
- `--kv int8` (failed our quality gate and prefill), `--spec 3` (lost here), token rounding, relaxed acceptance, L2 weight prefetch, six-head GQA packing, nwarps=2 MMQ.
