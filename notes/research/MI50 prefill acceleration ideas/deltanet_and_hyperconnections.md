# Chunked Gated DeltaNet prefill and hyper-connection (HC / mHC / Qwen "Gated Residual") inference cost, mapped to MI50 (gfx906)

Conventions in these notes:
- **[EXACT]** = same math, different order or association (only fp rounding changes). **[LOSSY]** = changes the numbers beyond reordering (lower precision, approximation).
- **gfx906 →** marks how a finding maps to the target (60 CUs, wave64, 64 KB LDS per CU, no matrix cores, packed fp16 FMA, v_dot2_f32_f16, int8 dot4, about 1.0 GHz, HBM2 about 1 TB/s).
- "(search summary)" means the claim comes from a search-result summary and I did not fetch that page. Treat it as weaker evidence.
- Target model facts (36 GDN layers, d_k = d_v = 128, 16 key heads, 48 value heads, conv 4, HC n = 4 × 2560, low-rank 320) come from the assignment brief, not from a web source.

---

## Q1. How does the flash-linear-attention (fla) chunked Gated DeltaNet algorithm (WY / UT transform) work? Chunk sizes, per-stage footprint, prep/scan split, numerics, and measured speedups over the token recurrence

### Takeaway
fla's forward runs as about 4 launches. (1) A chunk-local cumsum of the log-gates, in base 2. (2) One fused "intra" kernel per (chunk, head): it builds A = strictLower(diag(β)(Γ⊙KKᵀ)), inverts (I+A) in fp32 by 16×16 forward substitution plus block merges, and forms W = A·(k⊙β⊙2^g) and U = A·(v⊙β). (3) A state-scan kernel. It is sequential over chunks and parallel only over (head, BV-wide value-column block), and it keeps a 128×BV fp32 state in registers. (4) A fully parallel output kernel. The default chunk is 64; 16, 32 and 64 are allowed.

Measured end-to-end prefill gains from chunking in llama.cpp are +1% to +21% on tensor-core GPUs; for Qwen3.8-Flash-Next on GB10 the gain is +5.2% to +5.7%. On RDNA3.5 (Vulkan, WMMA) the gain is only +0.2% to +0.7%, even though the GDN op itself ran 1.37–1.52× faster on the Flash-Next head shape.

### Cited Findings
**Math (DeltaNet and Gated DeltaNet papers)**
- DeltaNet recurrence: S_t = S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ. The UT transform is T = (I + tril(diag(β)KKᵀ, −1))⁻¹ diag(β), with W = TK and U = TV. The chunk recurrence is S_[t+1] = S_[t] + (U − W S_[t]ᵀ)ᵀ K, with output O = Q S_[t]ᵀ + (QKᵀ ⊙ M)(U − W S_[t]ᵀ). The paper says the triangular inverse "can be solved efficiently by forward substitution". — [Yang et al. 2024, Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/html/2406.06484)
- Complexity: parallel O(L²d + Ld²), recurrent O(Ld²), chunkwise O(LCd + Ld²) with O(L/C) sequential steps. "In practice C is set to a small constant (usually 64 or 128)". C = 1 gives the recurrent form and C = L the parallel form. — [arXiv 2406.06484](https://arxiv.org/html/2406.06484)
- Motivation: the plain WY recursion (Eq. 7) is fully recurrent and cannot use tensor cores, so the UT transform rewrites most operations as matmuls. Intra-chunk states "need not be materialized". — [arXiv 2406.06484](https://arxiv.org/html/2406.06484)
- Speedup: Figure 1 plots chunkwise vs recurrent speedup against sequence length for head dims 64, 128 and 256 (d = 2048, B×L = 16384). The speedup grows with length and head dim, but the exact values cannot be read from the text. Their Triton recurrent kernel is "already 2×" faster than the original Schlag et al. CUDA kernel. — [arXiv 2406.06484](https://arxiv.org/html/2406.06484)
- Stability: "crucial to ensure that the norm of each eigenvalue of the transition matrices does not exceed one". This is achieved with L2-normalized q and k. The paper does not discuss fp32 vs bf16. — [arXiv 2406.06484](https://arxiv.org/html/2406.06484)
- Gated DeltaNet recurrence: S_t = S_{t−1}(α_t(I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ.
  - γ is the cumulative product of α within a chunk, restarting at each chunk.
  - Γ_ij = γ_i/γ_j.
  - Decay-aware UT transform: Ũ = [I + strictLower(diag(β)(Γ⊙KKᵀ))]⁻¹ diag(β) V.
  - The state update S_[t+1] = S→_[t] + (Ũ − W← S_[t]ᵀ)ᵀ K→ and the output O = Q← S_[t]ᵀ + (QKᵀ⊙M)(Ũ − W← S_[t]ᵀ) use decay-scaled q, k and S.
  - Throughput is "essentially the same" as DeltaNet and slightly below Mamba2 (1.3B models on one H100). The paper gives no kernel-level numbers.
  - [Gated DeltaNet, arXiv 2412.06464](https://arxiv.org/html/2412.06464)

**fla forward implementation (current main)**
- `chunk_gated_delta_rule`: `chunk_size` defaults to 64 and must be 16, 32 or 64. The default scale is K^−0.5. q/k L2 norm (`use_qk_l2norm_in_kernel`) and beta sigmoid (`use_beta_sigmoid_in_kernel`) can optionally run in-kernel.
  - The gates go through `chunk_local_cumsum(g, chunk_size, scale=RCP_LN2)`, which moves them to the log2 domain. Alternatively, `gdn_gate_chunk_cumsum(g, A_log, dt_bias)` fuses the gate activation with the cumsum.
  - Next, `chunk_gated_delta_rule_fwd_intra` "fused kkt + solve_tril + recompute_w_u" returns w, u ("u is actually the new v") and A.
  - Then `chunk_gated_delta_rule_fwd_h` returns h, v_new and final_state, and `chunk_fwd_o` produces o.
  - [fla chunk.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk.py)
- `solve_tril`:
  - It inverts the 16×16 diagonal blocks by elementwise forward substitution (no dot), then merges them to 32×32 and 64×64 with block formulas (Ai21 = −Ai22·A21·Ai11; Ai31 = −Ai33·(A31·Ai11 + A32·Ai21); …).
  - Inputs are cast to fp32 and the output is fp32 by default. Dots use `input_precision='ieee'`; TF32 modes are offered only on NVIDIA.
  - The grid is (NT, B·H): one program per (chunk, head).
  - [fla solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py)
- W/U: u = A·(v⊙β) and w = A·(k⊙β⊙exp2(g)), with BK = BV = 64 and grid (NT, B·HV). — [fla wy_fast.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/wy_fast.py)
- State scan (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`):
  - The grid is cdiv(V,BV)·N·HV. Chunks are processed sequentially inside each program.
  - K is held in 64-wide fp32 register accumulators `b_h1..b_h4` (K ≤ 256).
  - BV is in {32, 64} if `check_shared_mem('ada')` passes, else BV = 32. num_stages is {2,3,4} with Ampere-class shared memory, else {2,1}. num_warps is {2,4} on most GPUs.
  - Per chunk:
    1. Store h.
    2. v = u − w·h. For this dot h is cast to w's dtype.
    3. v *= exp2(g_last − g); h *= exp2(g_last).
    4. h += kᵀ·v.
  - h is stored for every chunk as (B, NT, HV, K, V) in k's dtype. The final state is fp32.
  - [fla chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)
- Output kernel:
  - o = scale·(q·h)⊙exp2(g) + scale·[((qkᵀ)⊙exp2(g_i − g_j)) masked by `tl.where` *after* the exp]·v.
  - Accumulators are fp32. The score tile b_A is cast to v's dtype before its dot.
  - BT = 64. (BK, BV, warps) is (64, 64, 4) or (32, 32, 2); (128, 128, 8) is used only on Blackwell.
  - The grid is (cdiv(V,BV)·NT, B·HV).
  - [fla chunk_o.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_o.py)
- llama.cpp graph-level reference (`build_delta_net_chunking`):
  - `CS = kda ? 16 : 64`.
  - The causal mask (`ggml_tri`) is applied *before* `ggml_exp` on the gate differences.
  - `ggml_solve_tri(I + attn, attn)` followed by `+ I` gives (I+A)⁻¹.
  - The per-chunk loop computes v_new = v − k_cd·s, then the output, then s = s·exp(g_last) + kgᵀ·v_new.
  - [llama.cpp delta-net-base.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/delta-net-base.cpp)

**Measured speedups and accuracy of chunked vs token-recurrent kernels**
- llama.cpp PR #26001 (CUDA, closed and replaced):
  - Design: CS = 16 in three stages. Stage 1 is FP32 forward substitution. Stage 2 is a BF16 WMMA masked QKᵀ with exp(g_cum[t] − g_cum[s]). Stage 3 does the state update with a fused output, using FP32 accumulation and an FP32 H-state.
  - About 9.1 KB of shared memory in the QKᵀ kernel. FP32 pool buffers of about 546 MiB (H = 32) and 819 MiB (H = 48) at 16K tokens.
  - End-to-end gains of +3.2% to +18.7%. On AMD MI210: pp2048 606 → 678 t/s (+11.8%) and pp8192 911 → 1021 t/s (+12.1%).
  - The PR's chunked path was 2.3–2.7× slower than fla's bf16 kernel, and a fused follow-up was 2.7–3.1× faster than it.
  - Accuracy: KLD mean 0.0083, top-1 agreement 96.8%, MMLU-Pro 0.4437 → 0.4357. A reviewer called the 3.2% top-1 change "pretty high".
  - [llama.cpp #26001](https://github.com/ggml-org/llama.cpp/pull/26001)
- llama.cpp PR #29353 (merged 14 Oct 2026, `gated-delta-net-mma.cu`):
  - Enabled on SM86 and SM89; other GPUs fall back to the recurrent kernel.
  - End-to-end gains of +0.9% to +20.6%. Qwen3.8-Flash-Next-UD-IQ4_XS on GB10: 1044.7 → 1104.3 t/s (+5.7%, pp2048) and 1068.7 → 1124.0 t/s (+5.2%, pp4096).
  - Accuracy: KLD 0.000463 and top-1 agreement 98.82%.
  - [llama.cpp #29353](https://github.com/ggml-org/llama.cpp/pull/29353)
- halo-box Vulkan PR #128 (RDNA3.5 gfx1151, f16 cooperative-matrix):
  - Op time on the Flash-Next head shape (16 q/k × 48 v heads, T = 2048): 1994 → 1313 µs (1.52×). A reviewer measured 1861 → 1355 µs.
  - Other shapes: 4 heads at T = 1024 gave 3.06×; 32 heads gave 1.04×.
  - End-to-end only +0.2% to +0.7% (Flash-Next REAP-320 646.5 → 649.4 t/s), saving 25–33 ms per 2048-token ubatch.
  - NMSE about 2e-7. Flash-Next KLD 0.0483 → 0.0483.
  - [halo-box/strix-llama.cpp #128](https://github.com/halo-box/strix-llama.cpp/pull/128)

### Inferences
- **FLOP accounting for the target ([EXACT] algorithm), d = 128, per token per value head.**
  - Recurrent: 3d² = 49,152 MAC (S·k, the rank-1 update, S·q).
  - Chunked, using triangularity: ≈ 3d² + 2.5·C·d + C²/6. This is 54.3K (1.10×) at C = 16, 59.6K (1.21×) at C = 32, and 70.3K (1.43×) at C = 64.
  - Sharing KKᵀ/QKᵀ across the 3 value heads per key head removes about 0.67·C·d.
  - So on a no-matrix-core GPU chunking does *not* cut arithmetic. Its value comes from three things:
    1. The Q·h output term (1/3 of the work) and all intra-chunk work become fully parallel over chunks.
    2. The serial chain shrinks from T to T/C steps, and each step is a small GEMM with operand reuse.
    3. Most of the work can use fp16 operands on v_dot2_f32_f16 (2 MAC/lane/clk with fp32 accumulation). The recurrent update must stay fp32 FMA (1 MAC/lane/clk).
- **Rough gfx906 bound per GDN layer at T = 2048, 48 value heads.**
  - Recurrent: 4.83 GMAC, which is 1.26 ms at 100% of the fp32-FMA peak (60×64 lanes at 1 GHz = 3.84 TMAC/s), or about 45 ms for 36 layers.
  - Chunked, C = 32: about 5.6–5.9 GMAC, which is about 0.75 ms at 100% of the v_dot2 peak (7.68 TMAC/s), or about 27 ms for 36 layers. This assumes v_dot2_f32_f16 issues at full rate on gfx906; I did not verify that this session.
  - A recurrent kernel with serial cross-lane reductions per token and about 1.6 waves per SIMD likely runs well below peak. If the measured 6% of prefill is about 150–180 ms per 2048 tokens, a good chunked kernel could plausibly save about 3–4% of prefill. That is the ceiling; the Vulkan result above (+0.4% end-to-end) shows the gain can be much smaller.
- **Precision recommendation:** use fp16 (not bf16) operands with fp32 accumulation, keep the state and T in fp32. The evidence: f16 WMMA had NMSE about 2e-7 and unchanged KLD (Vulkan/HIP), while BF16 WMMA (#26001) had KLD 0.0083 with 3.2% top-1 flips. This maps directly to v_dot2_f32_f16. [LOSSY vs fp32, within NMSE about 2e-7 per the cited tests]
- **Gate numerics.**
  - Compute a chunk-local cumsum in fp32 and in log2 units (fla's RCP_LN2 trick). On GCN, v_exp_f32 computes 2^x natively; that is ISA background, not verified this session.
  - All decays used, g_t (chunk-local) and g_last − g_t, are ≤ 0, so every factor lies in (0, 1]. Only the masked upper triangle (i < j) has positive exponents.
  - Mask with a select (v_cndmask) or before the exp, never by multiplying with a 0/1 mask after the exp, because inf·0 = NaN. Both fla (`tl.where` after exp2) and llama.cpp (`ggml_tri` before exp) avoid the multiply.
  - Do not carry cumulative gates across a whole 2048-token super-block. Their exponentials underflow, so keep the cumsum per chunk.

### Gaps
- No source gave exact LDS or register footprints for the fla kernels, because Triton chooses them. The footprints in Q3 are my arithmetic from block sizes.
- The DeltaNet paper's Figure 1 speedup values were not extractable. No source reports chunked-vs-recurrent numbers on gfx906 or on any GPU without matrix cores.
- No source quantifies the conditioning or magnitude of T = (I+A)⁻¹ entries, so it is unknown whether T could safely be stored in fp16. fla keeps T in fp32 by default.

---

## Q2. Which implementations exist for GPUs with small shared memory or no tensor cores (Triton on AMD, MLX/Metal, CPU, llama.cpp GGML_OP_GATED_DELTA_NET, "gdn-hip")?

### Takeaway
I found no public chunked GDN kernel for gfx906 or any GPU without matrix cores. Every chunked GPU kernel found uses MMA hardware: CUDA mma/WMMA, RDNA3 WMMA, or gfx950 MFMA. The merged llama.cpp MMA path reportedly does not run on gfx906.

Platforms without suitable MMA, such as Apple MLX and ROCm hip-ep, ship an optimized token-sequential kernel with the fp32 state in registers. MLX's "packed" layout of that kernel gave a reported 3–8% prefill gain. A package named "gdn-hip" was not found. The closest matches are ROCm's hip-kernel-provider GDN family for gfx950 and ROCm/hip-ep's recurrent kernel.

### Cited Findings
- GGML_OP_GATED_DELTA_NET first landed as "a basic vector impl"; the chunked variant was left as a TODO (search summary). — [llama.cpp #19504](https://github.com/ggml-org/llama.cpp/pull/19504)
- An RFC for a chunked CUDA prefill kernel was closed as not planned (search summary). — [llama.cpp #22967](https://github.com/ggml-org/llama.cpp/issues/22967)
- In the merged chunked MMA kernel, AMD support came in refactor #29612. Downstream commit messages on the PR page say the MMA path runs on RDNA3.5 only and that **gfx906 does not take it**; this is secondhand. — [llama.cpp #29353](https://github.com/ggml-org/llama.cpp/pull/29353)
- llama.cpp dispatches the fused op when `fused_gdn_ar` / `fused_gdn_ch` are set. Otherwise it uses the graph-level `build_delta_net_chunking` (ggml mul_mat plus solve_tri), which needs no special kernel. — [llama.cpp delta-net-base.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/delta-net-base.cpp)
- HIP robustness issues (search summary):
  - The fused GDN op on HIP carries recurrent state across requests on a reused server slot. — [llama.cpp #29092](https://github.com/ggml-org/llama.cpp/issues/29092)
  - HIP silently corrupts Qwen3.5-27B on gfx1151. — [llama.cpp #27556](https://github.com/ggml-org/llama.cpp/issues/27556)
  - The HIP fused kernel underperforms on gfx1151. — [llama.cpp #20354](https://github.com/ggml-org/llama.cpp/issues/20354)
- halo-box HIP PR #91: chunk prep plus a sequential scan, both on WMMA with f16 q/k/v. It fuses the causal conv + SiLU, the q/k L2 norm and the gated output RMSNorm. Env controls are `GGML_GDN_CHUNK=0` and `GGML_GDN_CHUNK_MIN`. NMSE about 2e-7. GPUs without WMMA are not discussed. — [halo-box/strix-llama.cpp #91](https://github.com/halo-box/strix-llama.cpp/pull/91)
- The Vulkan chunked path is gated to RDNA3 wave32 on RADV; other drivers keep the sequential kernel. — [halo-box #128](https://github.com/halo-box/strix-llama.cpp/pull/128)
- ROCm hip-kernel-provider GDN design doc:
  - GDN prefill is a mode of the KDA chunkwise kernel.
  - The triangular solve is "wave-0-only" (`tid < 64`), a blocked scalar substitution whose cost is linear in `solve_block`.
  - The prefill state layout is [BH, DV, DK]. Decode is a separate single-token kernel; the doc argues decode "cannot be prefill at chunk size 1".
  - `value_splits` uses 8 splits at batch 1–2 for Hv = 32.
  - gfx950 only; no performance figures are published.
  - [ROCm/rocm-libraries #11807](https://github.com/ROCm/rocm-libraries/pull/11807)
  - A follow-up adds gfx950 GDN chunkwise prefill (search summary). — [ROCm/rocm-libraries #12646](https://github.com/ROCm/rocm-libraries/pull/12646)
- ROCm/hip-ep lowers GatedDeltaNet to a recurrent HIP kernel with fp32 state, token by token (search summary). — [ROCm/hip-ep #1283](https://github.com/ROCm/hip-ep/pull/1283)
- Triton on AMD: SGLang reports a HIP "invalid configuration argument" and a hang in `chunk_gated_delta_rule_fwd` on ROCm (search summary). — [sglang #31594](https://github.com/sgl-project/sglang/issues/31594)
- fla's own fallbacks for small shared memory: BV is restricted to 32 and num_stages to {2,1} when the GPU lacks Ada- or Ampere-class shared memory. — [fla chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)
- Backward tiling (`CONST_TILING`) drops to 32 on GPUs that are not Hopper, Ampere or Ada. — [fla chunk_o.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_o.py)
- mlx-lm has **no chunked/WY path**. All Metal kernels loop over T inside the kernel with the state in registers and use **no threadgroup memory**.
  - Generic kernel: one 32-lane simdgroup per value row, Dk/32 = 4 state elements per lane, two `simd_sum` reductions per token.
  - Packed kernel (`gated_delta_step_packed_btree`; Dk = 128, scalar gate, fp32 state and gate): 8 value rows per simdgroup, 4 lanes per row, 32 state elements per lane. The reduction is 3 local tree levels plus only 2 `simd_shuffle_xor` steps. Grid (32, Dv/8, B·Hv), threadgroup (32, 2, 1).
  - The CPU stream falls back to a sequential ops loop.
  - [mlx-lm gated_delta.py](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/models/gated_delta.py)
  - The packed kernel is bitwise-identical to an explicit-tree comparator. — [lablup/mlxcel #2407](https://github.com/lablup/mlxcel/issues/2407)
- Reported gains of these sequential kernels (search summaries):
  - Packed kernel: about 8% faster prefill on an M5 Max ([mlx-vlm #2442](https://github.com/Blaizzy/mlx-vlm/pull/2442)) and about 3% at 16K/64K on a 27B model ([krcm0209/sous #167](https://github.com/krcm0209/sous/issues/167)).
  - MLX-core fused gated-delta op: "up to 1.9× per layer" but whole-model prefill unchanged on a 9B model. — [mlx-swift-lm #740](https://github.com/ml-explore/mlx-swift-lm/pull/740)
  - Unsloth fused Metal forward: 1.4–2.6× over the stock kernel at long lengths on an M3 Max, not bitwise-identical. — [unsloth-zoo #1142](https://github.com/unslothai/unsloth-zoo/pull/1142)
- One search summary attributed to "an mlx-llm write-up" the claim that the fused sequential kernel beat the chunkwise WY form at every length on Metal. I could not locate or verify that source, and the mlx-lm source itself has no chunked path to compare against.

### Inferences
- **gfx906 →** The low-risk first step is a GCN version of MLX's packed sequential kernel. [EXACT up to summation order]
  - In wave64, assign 16 value rows per wave with 4 lanes per row and 32 fp32 state elements per lane (32 VGPRs). The 4-lane reductions then map to DPP `quad_perm` / `row_shr` operand modifiers, which are essentially free (GCN ISA background) instead of LDS round-trips.
  - Put the 3 value heads that share a key head in one workgroup so q and k (2 × 128 fp16 per token) are loaded once.
  - Parallelism is thin: 48 heads × 8 waves = 384 waves on 240 SIMDs, about 1.6 waves per SIMD. Using 8 lanes per row (16 elements per lane) doubles the wave count for latency hiding at the cost of one more reduction step.
- **gfx906 →** llama.cpp's graph-level chunking (mul_mat + solve_tri) is a portable correctness reference that runs on rocBLAS/hipBLAS GEMMs on gfx906. It materializes many intermediates, so it is unlikely to beat a fused sequential kernel; its use is validating a custom chunked kernel. [EXACT]
- Every found chunked kernel relies on MMA. On gfx906 a chunked kernel must be hand-written with v_dot2_f32_f16 (or packed fp16 FMA for non-accumulating parts). There is no off-the-shelf code to port without rewriting the MMA fragments.

### Gaps
- No package named "gdn-hip" was found. The user may mean a private or local project.
- I did not verify whether upstream Triton or fla can target gfx906.
- No chunked GDN implementation for MMA-less GPUs was found, and there are no MI50 or gfx906 GDN measurements of any kind.

---

## Q3. How can the chunked scan be restructured to fit 64 KB LDS (value-column slices, recompute vs store, head splitting), and what does it cost?

### Takeaway
The fla design already fits small shared memory because it never holds the full state in shared memory. Each program keeps only a 128×BV fp32 state slice in registers and streams C×128 operand tiles. On gfx906 the fixes, in order:
1. Move the state out of LDS into VGPRs.
2. Slice the value dimension (BV = 32 or 64). This is exact and costs only extra re-reads of the W/K/Q tiles.
3. Use fp16 operand tiles.
4. Use C = 32.
5. Fuse the output into the scan, or recompute W·h as T·(K̃·h) the way the Vulkan port does, so neither per-chunk h nor W/U need storing.

A fused C = 32, BV = 32 scan needs about 20–30 KB of LDS, which allows 2–3 workgroups per CU. C = 64, BV = 64 needs about 56–64 KB, so only 1 workgroup per CU.

### Cited Findings
- fla's scan keeps the fp32 state in register accumulators in 64-wide K slices and parallelizes over value-column blocks (BV), with chunks sequential inside a program. Small-shared-memory GPUs get BV = 32 and ≤ 2 stages. h is written for every chunk so a separate, fully parallel output kernel can read it. — [fla chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)
- fla's output kernel is parallel over (V-block × chunk, head) with BK/BV of 32 or 64. — [fla chunk_o.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_o.py)
- Vulkan port split:
  - Prep runs per (q/k head, 32-token chunk). It builds f16 Q, K and Kᵀ fragments and computes T and P.
  - "Value heads share KK/QK, while A, T, and P are recomputed per value head."
  - Prep writes a chunk-major scratch buffer in fragment-tile order. A head-major layout made prep about 3.6× slower because it "camped on DRAM channels".
  - The scan uses one wave32 per 16 state columns and reads its A fragments directly from the scratch.
  - [halo-box #128](https://github.com/halo-box/strix-llama.cpp/pull/128)
- CUDA #26001: the QKᵀ kernel used about 9.1 KB of shared memory with 32-thread blocks. The per-chunk FP32 pools reached 819 MiB at 16K tokens for H = 48, which is the memory cost of storing per-chunk intermediates. — [llama.cpp #26001](https://github.com/ggml-org/llama.cpp/pull/26001)
- ROCm's GDN kernels split the value dimension ("value_splits", 8 splits at batch 1–2) to add parallelism. — [ROCm/rocm-libraries #11807](https://github.com/ROCm/rocm-libraries/pull/11807)
- WY/UT avoids materializing per-step states. Hidden states are recomputed in the backward pass rather than stored. — [arXiv 2406.06484](https://arxiv.org/html/2406.06484)

### Inferences
- **Probable cause of the engine's ~94 KB:** a full fp32 128×128 state in LDS (64 KB) plus two fp32 32×128 tiles (2 × 16 KB) adds up to about 96 KB, which matches the reported footprint. This is a guess at the decomposition; I have not seen the engine kernel.
- **LDS budgets** (fp16 operand tiles, fp32 state slice in VGPRs, fp32 accumulation; my arithmetic):

| Stage (per workgroup) | C = 32 | C = 64 |
|---|---|---|
| Prep, per (chunk, key head) serving 3 v-heads: K, Q tiles (fp16), KKᵀ and QKᵀ (fp32), T per v-head (fp32, reused), V tile (fp16) | 8+8+4+4+4+8 ≈ **36 KB** | 16+16+16+16+16+16 ≈ 96 KB: does not fit unless streamed (drop Q until after T, V in 32-column slices) ≈ 48–64 KB |
| Scan with fused output, per (v-head, BV slice): one reused C×128 fp16 tile for W/Q/K, fp16 copy of h (128×BV), U and v_new slices, P (C×C fp16) | BV = 32: 8+8+2+4+2 ≈ **24 KB** (2–3 WG/CU) | BV = 64: 16+16+8+8–16+8 ≈ **56–64 KB** (1 WG/CU) |
| Same scan with separate W, Q, K buffers (more overlap) | ≈ 40 KB | > 96 KB: does not fit |
| Separate output kernel, per (chunk, v-head, BV): Q, P, h_c (fp16), v_new | BV = 64: 8+2+16+4 ≈ 30 KB; BV = 128: ≈ 50 KB | BV = 64: 16+8+16+8 ≈ 48 KB |

- **VGPRs:** a 128×BV fp32 state slice is 16 KB at BV = 32, i.e. 16 VGPRs per lane in a 256-thread workgroup. A full head (BV = 128) is 64 VGPRs per lane, which also fits; gfx906 has 64 KB of VGPRs per SIMD. Keeping the state in VGPRs rather than LDS removes the 64 KB term entirely. [EXACT]
- **V-slicing cost:** [EXACT] Value columns of the state evolve independently given W, K and g, so slicing changes neither the math nor the FLOPs. The cost is that the W, K̃ and Q tiles are re-read once per slice: 4× at BV = 32.
  - At T = 2048 the W/K/Q tiles total about 75 MB per layer for one pass in fp16, so about 300 MB per layer at 4 slices if every re-read went to HBM. That is about 0.3 ms per layer, comparable to the compute.
  - Co-scheduling the slices of one head, and the 3 value heads of a key head, adjacently should let L2 absorb most of it. I assume the MI50 L2 is 4 MB but did not verify that.
  - Parallelism: 48 heads × 128/BV gives 192 workgroups at BV = 32 (good for 60 CUs) but only 96 at BV = 64 (1.6 per CU, poor balance).
- **Recompute instead of store:** [EXACT, reassociation] Write v_new = U − W·h = T·[(V⊙β) − (K⊙β⊙2^g)·h].
  - With this, prep only stores T (C×C, 4 KB fp32 at C = 32) and P instead of W and U (2 × C×128 fp16 = 16 KB per chunk per v-head). The scan reads raw K and V (K shared per key head) and applies T itself, which is what the Vulkan scan does by reading A fragments from scratch.
  - Extra cost: C²·BV/2 MAC per chunk-slice, about +3.5% FLOPs at C = 32. It also adds one small triangular GEMM to the serial chain.
  - Saving: about 50 MB per layer of W/U write and read traffic at T = 2048.
- **Fusing the output into the scan:** [EXACT] This avoids storing h for every chunk. At C = 32, T = 2048, that store would be 64 chunks × 48 heads × 32 KB (fp16) ≈ 100 MB per layer (200 MB in fp32), written and read again.
  - Cost: the serial kernel also does Q·h and P·v_new, which lengthens each step, and the output norm and gate see only BV-wide slices (see Q4).
  - The alternative is a separate output kernel with BV = 128. It has plenty of parallelism (64 chunks × 48 heads = 3072 workgroups) but needs the per-chunk h store.
- **Chunk size on FMA-only hardware:** C = 32 is the best compromise. The extra FLOPs over recurrent are 1.21× at C = 32 against 1.43× at C = 64, the LDS footprint allows 2+ workgroups per CU, and the serial chain is 64 steps for 2048 tokens. C = 16 (1.10×, 128 steps) is the fallback if the scan proves latency-bound.
- **Layout:** write prep scratch chunk-major and tile-ordered, per the Vulkan 3.6× result. Avoid large power-of-two head strides on HBM2, which risk channel camping; this is an extrapolation to MI50.
- **Overlap:** the prep and output kernels are embarrassingly parallel, while the scan uses only about 192 workgroups. Running the scan concurrently with other work (for example the next layer's independent GEMMs on another stream, if the engine permits) could hide part of it. This is speculative.

### Gaps
- There are no measurements of V-slicing overhead or L2 hit rates on AMD GPUs. The MI50 L2 size and HBM2 channel-interleave behavior were not verified in this session.
- No source measured fused-output vs separate-output scans, or the "apply T in the scan" variant vs stored W/U. The Vulkan PR gives only end-to-end op timings.

---

## Q4. How can the GDN short convolution, gates and projections be fused, and the output gating and norm?

### Takeaway
All of these fusions are exact and well precedented: gate activation fused with the cumsum, beta sigmoid in-kernel, q/k L2 norm in-kernel, conv + SiLU + L2 norm + gated output RMSNorm fused into the chunked path on HIP. On the target, though, they are worth roughly 1% or less of prefill, because they remove only small elementwise passes. The 13% "GDN projections" cost is GEMM compute and has to be attacked in the GEMM kernels.

### Cited Findings
- fla fuses the gate activation (g = −exp(A_log)·softplus(a + dt_bias)) with the chunk cumsum (`use_gate_in_kernel`, `gdn_gate_chunk_cumsum`), and offers `fused_beta_sigmoid` and in-kernel q/k L2 norm. — [fla chunk.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk.py)
- The HIP chunked path fuses "causal conv + SiLU, q/k L2 norm, and gated output RMS norm". — [halo-box #91](https://github.com/halo-box/strix-llama.cpp/pull/91)
- Qwen3.8-Next GDN layer:
  - W_q, W_k and W_v are each followed by a depthwise causal ShortConv and SiLU; q and k are then L2-normalized.
  - β_t = σ(W_β x_t) and α_t = exp(−exp(A)·softplus(W_α x_t + b_α)).
  - Output o_t = W_o[σ(W_z x_t) ⊙ RMSNorm(y_t)], a **sigmoid** output gate. Norms are zero-centered RMSNorm.
  - Three GDN layers for every full-attention layer.
  - [Qwen3.8-Next architecture paper](https://arxiv.org/html/2608.30320)
- The GDN gate is −exp(A_log)·softplus(·), so it is always ≤ 0. — [ROCm #11807](https://github.com/ROCm/rocm-libraries/pull/11807)
- MLX computes the gate in fp32 (`mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))`), uses β = sigmoid(b) (×2 if `allow_neg_eigval`), and `normalize_qk` folds the readout scale into q with `rms_eps = eps * inv_scale**2`. — [mlx-lm gated_delta.py](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/models/gated_delta.py)
- llama.cpp scales q by 1/√S_k before the chunked computation. — [llama.cpp delta-net-base.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/delta-net-base.cpp)

### Inferences
- **What fusion buys:** per token, the 10240-wide conv input is 20 KB in fp16, so a separate conv + SiLU pass reads and writes about 40 KB per token. That is about 84 MB per layer at T = 2048, roughly 84 µs per layer at 1 TB/s, or about 3 ms for 36 layers: around 0.1% of a prefill that takes seconds. Gates, beta and L2 norm are smaller still. Fusions are worth doing mainly to cut launches and passes, not as a big win.
- **One GEMM for all input projections:** concatenate the qkv (10240), z (6144), a (48) and b (48) weights into a single 2560 → 16480 GEMM. [EXACT] The wider N improves tile occupancy on gfx906. Gate and beta math (softplus, exp, sigmoid, to log2 domain) can go in the epilogue of the a/b columns.
- **Do not fuse the conv into the GEMM epilogue.** A kernel-4 causal conv needs a 3-row halo per M-tile. Recomputing the halo costs about 3/BM of that GEMM (+4.7% at BM = 64, i.e. about +0.6% of prefill), which outweighs the bandwidth saved. Instead, fuse conv + SiLU + q/k L2 norm (+ the q scale folded into the norm) + gates into the chunk-prep or scan load stage, as the HIP path does. [EXACT]
- **Output RMSNorm(y)·gate:** the norm is per 128-wide head.
  - (a) A separate output kernel with BV = 128 can do the RMSNorm and gate in its epilogue. [EXACT]
  - (b) With a fused, V-sliced scan, emit per-slice partial Σy² and apply the norm and gate in the out-projection GEMM prologue, or in a small elementwise pass. [EXACT]
  - Fold the zero-centered norm weight (1 + w) into W_o's input columns, which makes the out-GEMM do the scaling. [EXACT]
- **Check the engine's gate activation:** the Qwen3.8 paper says sigmoid, while earlier Qwen3-Next code used a SiLU-gated norm. I did not verify which one the deployed checkpoint or engine uses.

### Gaps
- No source measured the end-to-end value of these fusions separately. The HIP PR's large gains (+25.8% / +76.6%) bundle many unrelated changes (QSA, MoE, router), so they cannot be attributed to GDN fusion.

---

## Q5. Hyper-connections (HC, arXiv 2409.19606) and DeepSeek mHC (arXiv 2512.24880): exact inference computation, fused kernels, memory traffic, algebraic simplifications, precision

### Takeaway
HC and mHC widen the residual stream to n×C and, per sublayer, compute small dynamic mixing coefficients:
- HC: tanh-scaled linear maps of norm(H).
- mHC: an RMSNorm, then a single nC → n² + 2n projection, sigmoid/2σ for H_pre/H_post, and 20 Sinkhorn-Knopp iterations for a doubly stochastic H_res.

Their coefficient FLOPs are negligible (HC +0.15–0.2%), so the inference cost is **memory traffic** on the widened stream and launch overhead. Measured costs:
- mHC n = 4: 6.7% of training time, 11.4% prefill overhead at 2K tokens (xHC paper), and about 8% forward overhead for a 27B model.

The inference kernels that work:
- One kernel per seam that fuses the post/write of sublayer l with the "delayed" pre/read of sublayer l+1 plus RMSNorm (DeepSeek/vLLM "Mega-mHC", 1.14–1.51× over TileLang).
- Projecting the *unnormalized* stream and dividing by the norm after the matmul (exact).
- fp32 coefficients with a bf16 residual.

### Cited Findings
**HC (ByteDance)**
- Static HC: the matrix [[0, B], [A_m, A_r]]. The layer input is h0ᵀ = A_mᵀ H, the residual mix is H' = A_rᵀ H, and the output is Ĥ = Bᵀ T(h0)ᵀ + H'. — [Hyper-Connections, arXiv 2409.19606](https://arxiv.org/html/2409.19606)
- Dynamic HC: H̄ = norm(H); B(H) = s_β∘tanh(H̄W_β)ᵀ + B; A_m(H) = s_α∘tanh(H̄W_m) + A_m; A_r(H) = s_α∘tanh(H̄W_r) + A_r. The dynamic weights start at 0 (equivalent to Pre-Norm at init). The scales are 0.01 in the listing. — [arXiv 2409.19606](https://arxiv.org/html/2409.19606)
- Overhead: compute O(d·n·(n+1)), described as negligible. OLMo-7B-DHC×4 adds +0.147% FLOPs and +0.023% params, and training activation memory +26–28% (Table 9). — [arXiv 2409.19606](https://arxiv.org/html/2409.19606)
- On inference, the paper says activation memory is dominated by the KV cache and earlier hidden states can be freed. Static HC is token-independent, and parallel-like blocks "can be physically reorganized". The paper does not discuss folding static weights or give inference latency. — [arXiv 2409.19606](https://arxiv.org/html/2409.19606)

**mHC (DeepSeek)**
- Per sublayer, with n = 4:
  - x→' = RMSNorm(vec(x)).
  - H̃_pre = α_pre·(x→'φ_pre) + b_pre; H̃_post = α_post·(x→'φ_post) + b_post; H̃_res = α_res·mat(x→'φ_res) + b_res. Shapes: φ_pre, φ_post ∈ ℝ^{nC×n}, φ_res ∈ ℝ^{nC×n²}.
  - H_pre = σ(·), H_post = 2σ(·), H_res = Sinkhorn-Knopp(exp(H̃_res)) with t_max = 20.
  - The sublayer input is H_pre·x and the output is H_res·x + H_postᵀ·F(H_pre·x).
  - [mHC, arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- The fused kernel form (Eqs. 14–16) projects the *unnormalized* x→ and divides by r = ‖x→‖₂/√(nC) after the matmul, which "maintains mathematical equivalence". — [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- Precision: φ in tfloat32, x→ in bfloat16, α and b in fp32, and all intermediate H̃ and the final H_pre/H_post/H_res in fp32. — [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- Kernels (TileLang):
  - Kernel 1 fuses the two scans over x→.
  - Kernel 2 fuses the coefficient ops.
  - Kernel 3 runs Sinkhorn-Knopp in a single kernel with on-chip recompute in the backward.
  - Applying the mappings is fused with the residual merge, which cuts reads from (3n+1)C to (n+1)C and writes from 3nC to nC.
  - [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- Memory I/O per token (Table 2): a plain residual is 2C reads and C writes. HC is (5n+1)C + n² + 2n reads and (3n+1)C + n² + 2n writes, i.e. 21C + 24 and 13C + 24 at n = 4. — [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- Overhead: "only a 6.7% additional time overhead when expansion rate n=4" in large-scale training. The paper makes no statement about inference. — [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- Stability:
  - HC's composite mapping has an "Amax Gain Magnitude" with "peaks of 3000". mHC reduces this by about three orders of magnitude, to a maximum of about 1.6.
  - Doubly stochastic matrices have spectral norm ≤ 1 and are closed under multiplication.
  - [arXiv 2512.24880](https://arxiv.org/html/2512.24880)
- "For inference prefill at 2K tokens, mHC adds 11.4% extra overhead over the vanilla baseline" (N = 4). — [xHC, arXiv 2607.14530](https://arxiv.org/html/2607.14530)
- Per-token traffic per sublayer (xHC Table 4): mHC N = 4 is 34C; xHC-Flash-4sub is 40C. Residual states and projection operands are bf16; norms, mapping coefficients and Sinkhorn are fp32. — [arXiv 2607.14530](https://arxiv.org/html/2607.14530)
- xHC's exact tricks:
  - Norm corrections are applied after the projection, so normalized full-state tensors are never materialized.
  - An "exact dense-read correction" updates the MLP input with a scalar α times the attention output, avoiding a second full-state read. This relies on jointly generated pre-mappings, i.e. an architectural change.
  - [arXiv 2607.14530](https://arxiv.org/html/2607.14530)
- go-mHC: the mHC projection costs "≈8% additional time overhead for a 27B model" even with custom kernels (search summary). — [go-mHC, arXiv 2604.02309](https://arxiv.org/pdf/2604.02309)

**Production inference kernels for mHC (DeepSeek-V4.x)**
- vLLM "Mega-mHC" (#56962) fuses "the post step, the delayed-pre step, and RMSNorm" into one kernel and is 1.14–1.51× faster than the TileLang version on GB200.
- In V4.1 the mHC coefficients are shifted by one sublayer, so the next seam's coefficient GEMM reads only residual streams that exist before attention or the FFN runs. At small batch it runs on a side stream, giving about 4% lower latency at TP4.
- [vLLM DeepSeek-V4.1-Flash blog](https://vllm.ai/blog/2026-10-07-deepseek-v41-flash)
- ROCm single-launch HIP Mega-MHC (gfx950, draft):
  - It fuses the "post-mix, gate projection, Sinkhorn, collapse, and its RMSNorm". It replaces 2 launches (a split-K main kernel plus a per-token reduce) with 1, where the last-arriving workgroup sums the partials.
  - The projection weight `fn` is split into **bf16 hi/lo** parts with fp32 accumulation. Each pack is about 2 MB at H = 5120.
  - Timing at H = 5120: 2048 tokens 84.34 → 53.15 µs; 4096 tokens 140.82 → 95.89 µs; 1 token 12.54 → 8.08 µs.
  - End-to-end: +1.7% to +2.4%.
  - Accuracy: the residual is within 1 bf16 ulp of a float64 reference.
  - [vLLM #65992](https://github.com/vllm-project/vllm/pull/65992)
- Search summaries:
  - SGLang has `mhc_pre_big_fuse_tilelang` (RMSNorm + Sinkhorn + residual mixing in one kernel, with PDL).
  - vLLM's `hc_pre` fuses RMSNorm into the pre kernel when a norm weight is passed.
  - The TileLang mHC kernels JIT-compile at inference time for uncovered token sizes. — [vLLM #48809](https://github.com/vllm-project/vllm/issues/48809)
  - On ROCm, `mhc_fused_post_pre_large_m` was at one point not actually fused. — [vLLM RFC #56506](https://github.com/vllm-project/vllm/issues/56506)

### Inferences
- **Merging write(l) with read(l+1)** [EXACT as a kernel fusion]. With dynamic coefficients (DHC, mHC, GR), the read coefficients of sublayer l+1 depend on the freshly written stream, so this cannot be a weight fold. It *can* be one kernel: compute the new stream, write it once, and in the same pass accumulate the RMS statistics and the coefficient projection for l+1. That is the Mega-mHC "post + delayed pre" seam.
  - For *static* HC the maps compose exactly: h0^(l+1) = (A_m'ᵀBᵀ)·y + (A_m'ᵀA_rᵀ)·H, so the next input can be produced in the write pass from precomputed constants. Ĥ must still be materialized for later layers.
  - DeepSeek V4.1's one-sublayer shift of the coefficients is an architectural (trained) change, not an inference trick.
- **Norm after matmul** (mHC Eqs. 14–16, xHC) [EXACT]: project the raw stream, then scale by 1/rms per token, so the normalized stream is never materialized. With per-branch norms (GR, Q6), keep per-branch partial accumulators.
- **Precision on gfx906 for mHC** (relevant to the DeepSeek-V4.1 "Maya" engine):
  - The reference uses tf32 φ with fp32 coefficients and Sinkhorn; production ROCm uses a bf16 hi/lo split with fp32 accumulation.
  - On gfx906 the analog is an fp16 hi/lo split: W = W_hi + W_lo, computed as 2–3 v_dot2_f32_f16 passes. That gives near-fp32 accuracy at roughly the cost of one fp32-FMA pass. [near-EXACT]
  - Plain fp32 FMA is also affordable, since the φ GEMM is only nC × (n² + 2n) = 10240 × 24 ≈ 0.25M MAC per token at nC = 10240.
  - Keep Sinkhorn (20 iterations on 4×4 per token) in fp32 in one kernel per token block.
- **fp16 safety of the residual for HC/mHC:** unconstrained HC's composite gain reaches about 3000, so an fp16 residual stream could plausibly overflow in HC-style models. mHC bounds the gain to about 1.6, which makes an fp16 residual plausible, but no source tested it; all references use bf16. [fp16 storage is LOSSY in range and more precise in mantissa; verify max|x|]

### Gaps
- There are no published decode or serving numbers for mHC alone beyond the DeepSeek/vLLM kernel microbenchmarks, and no source reports the share of prefill time spent in mHC on any GPU.
- No source evaluates fp16 (as opposed to bf16) residual storage for HC or mHC.
- HC (2409.19606) does not discuss inference-time weight folding. I found no paper on static-weight folding for dynamic HC variants.

---

## Q6. Qwen3.8-Flash-Next's own variant ("Gated Residual", GR): exact computation, fusion, algebraic simplification and fp16 safety on gfx906

### Takeaway
The target model does not use HC or mHC mixing. It uses Qwen's **Gated Residual (GR)**, which drops H_res entirely.
- Read: per-branch RMSNorm, then a low-rank gate G = σ(W_u·SiLU(W_d·vec(R̂)/4)) with r = d/8 = 320. The layer input is x = mean_i(G_i ⊙ R̂_i).
- Write: 4 scalars s = 2σ(W_w·vec(R̂)/4) computed from the *same* block-entry R̂, then R'_i = R_i + s_i·y.

Qwen says GR's inference cost is memory-dominated. On MI50 prefill my arithmetic says the opposite: the two low-rank GEMMs (about 6.6 M MAC per token per module, ×96 modules ≈ 1.27 GFLOP per token, about 10% of the model's FLOPs) dominate, which matches the measured 8–10%. So the exact fusions (norm folding, a merged 10240 → 324 down/coefficient GEMM, a gate-merge epilogue with reordered weights, write(l) + stats(l+1)) mainly cut launches and traffic, and the only large further lever is **lossy** int8 (dot4) for the two GEMMs.

### Cited Findings
- GR read:
  - Per-branch norm R̂_i = RMSNorm(R_i; γ_i), with γ_i ∈ ℝ^d (Eq. 30).
  - Gate G = unvec σ(W_u·SiLU((1/n_r)·W_d·vec(R̂))) ∈ ℝ^{n_r×d}, with W_d ∈ ℝ^{r×n_r·d}, W_u ∈ ℝ^{n_r·d×r} and **r = d/8** (Eq. 31).
  - Merge x = (1/n_r)·Σ_i G_i ⊙ R̂_i (Eq. 32). The block's own pre-norm is removed.
  - [Qwen3.8-Next architecture paper](https://arxiv.org/html/2608.30320)
- GR write:
  - s = 2·σ((1/n_r)·W_w·vec(R̂)) ∈ ℝ^{n_r}, with W_w ∈ ℝ^{n_r×n_r·d} and no SiLU (Eq. 33).
  - R'_i = R_i + s_i·y with y = F(x) (Eq. 34).
  - **No stream-to-stream mixing (H_res dropped).** "The static terms contribute negligibly."
  - n_r = 4, with separate GR modules for the attention block and the MLP block of every layer.
  - [arXiv 2608.30320](https://arxiv.org/html/2608.30320)
- Inference statements in the paper:
  - "The inference cost of GR is dominated by the memory traffic of the widened residual state."
  - Removing H_res "eliminates a full read of the residual state per block".
  - The read and the write are each fused into a single kernel, with the group RMSNorm folded into the read, so "the widened stream is traversed once per block in each direction".
  - Storing the branches in **FP8** "halves the bytes moved for the residual state relative to BF16, with almost no loss in quality".
  - Sparse top-2 writes were rejected because quality "degraded clearly after post-training".
  - GR vs dynamic mHC loss: 1.590 vs 1.594.
  - [arXiv 2608.30320](https://arxiv.org/html/2608.30320)
- Stability: sigmoid gates beat tanh. GR's gate is "a key contributor to the stability margin", and the full run went without loss spikes or qk-clip. Numeric activation magnitudes were not visible in the fetched portion. — [arXiv 2608.30320](https://arxiv.org/html/2608.30320)
- Model context: 125B parameters total, about 6B active (search summary). — [Alibaba Cloud blog](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towards-ultimate-cost-efficiency_603501); [FoneArena](https://www.fonearena.com/blog/490674/qwen3-8-flash-features.html)
- SGLang GR kernels:
  - Mix at small M (≤ 16) is a split-K CuTe GEMM with SiLU, sigmoid, gating and the final reduction fused into the two GEMM epilogues. "Up-projection weights are reordered offline so the four gate values for each output can be reduced locally within a tile."
  - Mix at large M uses cuBLAS.
  - Combine is one fused pass per row at large M, and is split along hidden for M ≤ 32. FP32 accumulation; outputs are bitwise-identical to the reference.
  - B300 at M = 4: Mix 12.36 → 6.03 µs, Combine 4.17 → 2.13 µs. Combine is up to 2.54× faster than the cuBLAS-based baseline at 6144 GB/s.
  - [LMSYS SGLang Flash-Next blog](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/)

### Inferences
- **Cost model for the target** (d = 2560, n_r = 4, r = 320; my arithmetic):
  - Per module per token: down 10240×320 = 3.28M MAC, coefficients 10240×4 = 0.04M, up 320×10240 = 3.28M, so ≈ 6.6M MAC ≈ 13.2 MFLOP.
  - The model has 36 GDN + 12 attention layers (the 3:1 pattern) × 2 modules = 96 modules, so ≈ 1.27 GFLOP per token, or ≈ 2.6 TFLOP per 2048-token prompt. That is about 10% of the ~12 GFLOP per token implied by 6B active parameters, which matches the measured 8–10%.
  - Traffic: about 40–65 KB per token per module, so about 8–13 GB per 2048 tokens, or about 8–13 ms at 1 TB/s. Compute at an achieved ~10 TFLOPS fp16 is about 260 ms.
  - **On MI50 prefill GR is about 95% GEMM compute.** Qwen's "memory-dominated" statement applies to tensor-core GPUs and decode.
  - Comparison: the GR gate generator is about 27× the FLOPs of mHC's φ projection at the same nC.
- **Exact folds** [EXACT]:
  1. Fold (1/n_r)·diag(γ_i) into the columns of W_d and W_w, and γ_i/n_r into a precomputed per-branch merge vector. Only the per-(token, branch) scalar 1/rms_i then remains at run time.
  2. Concatenate W_w under W_d into one 10240 → 324 GEMM. The 4 write coefficients come from the same R̂ (Eq. 33), so they cost one extra output tile, not another pass.
  3. Apply 1/rms_i after the matmul on 4 per-branch partial accumulators. The K = 10240 loop crosses the 4 branches in order. This is the mHC/xHC norm-after-matmul trick, generalized per branch.
  4. Fuse SiLU into the down-GEMM epilogue.
  5. Fuse sigmoid ⊙ R̂_i and the 4-branch average into the up-GEMM epilogue, with W_u rows reordered so that channel c of all 4 branches lands in the same tile (the SGLang trick). The 10240-wide G is then never written.
  6. Fuse the write R'_i = R_i + s_i·y with the per-branch Σ(R'_i)² needed by the next module's read, so R' is read only by the next down-GEMM and up-epilogue.
  - The resulting traffic is about 14C per module, against about 38C unfused and 34C for mHC per xHC Table 4.
- **No exact FLOP reduction exists.** Linearity lets W_d^(l+1)·(R + s·y) split into W_d·R + s·(W_d·y), but per-token s_i forces 4 separate W_d,i·y products, which doubles the work. An "exact dense-read correction" like xHC's needs gates shared between sublayers, which the trained GR does not have.
- **gfx906 GEMM shapes:**
  - The down GEMM (M = 2048, N = 324, K = 10240) is K-heavy and N-skinny. With 128×128 tiles it yields only 48 tiles for 60 CUs, so use 64×64 tiles (192 tiles) or split-K with an in-kernel last-block reduce (as in the ROCm Mega-MHC).
  - The up GEMM (K = 320, N = 10240) is output-heavy. Use v_dot2_f32_f16 with fp32 accumulation, not packed fp16 accumulation: K = 10240 sums need fp32.
- **Lossy lever: int8 dot4 for W_d and W_u** [LOSSY]. On gfx906, v_dot4_i32_i8 has about 2× the peak of v_dot2_f32_f16, so it could save up to about half of GR time (≈4–5% of prefill).
  - Per-output-channel weight scales.
  - For the down GEMM, a per-(token, branch) activation scale merges naturally with the per-branch 1/rms_i epilogue.
  - For the up GEMM, the sigmoid downstream damps pre-activation errors (σ' ≤ 1/4).
  - This needs KLD/PPL validation. No source tested int8 GR.
- **fp16 safety on gfx906:**
  - Gates (0, 1), s (0, 2) and R̂ (RMS-normalized) are fp16-safe.
  - Σ R² must accumulate in fp32: 2560 squares overflow fp16 once |R| is around 5 or more.
  - GR has no H_res, so there is no multiplicative composite gain like HC's ~3000. Residual growth is additive (R_L = R_0 + Σ s·y), and Qwen stores the residual in FP8 "with almost no loss", which suggests modest precision needs. fp16 storage has 3 more mantissa bits than bf16, so it is at least as precise as the bf16 reference *if* max|R| < 65504 on long prompts.
  - Recommendation: log per-layer max|R| on real long-context prompts before switching residual storage to fp16. [fp16 residual: EXACT-or-better in precision, LOSSY only if range overflows]
  - Converting the BF16 GR weights to fp16 is safe in range; tiny weights below about 6e-8 flush to zero, which is negligible.
- **Decode side note** (outside the prefill scope): the GR weights are about 6.6M params × 96 ≈ 0.63B params ≈ 1.27 GB in BF16. They are read every decode step, about 1.3 ms at 1 TB/s, which makes them a quantization candidate for decode.

### Gaps
- The fetched part of the Qwen paper gives no overhead percentages for GR, no dtypes for the GR weights, and no activation magnitudes. It does not specify how FP8 residual scaling works (per-tensor, per-token or per-block).
- No source measures GR on AMD hardware, in int8, or with an fp16 residual.
- The exact layer count (48 = 36 GDN + 12 attention) is inferred from the brief's 36 GDN layers and the paper's 3:1 pattern; it was not confirmed from a model config.
