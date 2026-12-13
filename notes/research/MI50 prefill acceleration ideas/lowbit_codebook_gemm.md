# Fast GEMM inner loops for low-bit, codebook and lattice-quantized weights on dp4a-only SIMD GPUs (large-M prefill), mapped to MI50 / gfx906

Scope: the inner loop only (decode-once vs decode-per-use, LUT approaches, exact algebraic rewrites, what gfx906 llama.cpp forks measured, LDS/pipelining/occupancy). Grouped-GEMM scheduling, padding, device-side grouping and expert streaming are in `moe_prefill_kernels.md` and are not repeated here.

Conventions: **[EXACT]** = bit-identical decoded operands and integer dot results; any change is only fp32 accumulation or rounding order. **[LOSSY]** = changes what is computed (re-quantization, table quantization, coarser activation scales). gfx906 peaks at the 1.0 GHz / 75 W operating point are my own arithmetic (60 CU x 64 lanes x MACs/lane/clk): v_dot4_i32_i8 15.36 T MAC/s, v_dot8_i32_i4 30.7 T, packed fp16 / v_dot2_f32_f16 7.68 T, fp32 FMA 3.84 T.

**Local ISA probe used throughout (this session, compile-only, no GPU run).** I compiled llama.cpp's real MMQ template instances (`ggml/src/ggml-cuda/template-instances/mmq-instance-{iq2_s,iq3_xxs,iq4_nl,q8_0,q6_k}.cu`) from the local checkout at commit 3cf03257f (2026-09-20, before PR #29478 merged). Command: `clang++ -x hip --offload-arch=gfx906 -O3 -DGGML_USE_HIP --cuda-device-only -S`. The compiler was AMD clang 24.0.0git, in the `mixa3607/rocm-gfx906:10.1-complete` container with `--network none` and no /dev/kfd. I then counted instructions per loop region in the `mul_mat_q<type, J=64, fallback=false>` kernels and weighted each region by its loop trip count. The trip counts come from the work division (I x J x 256 / 4 / threads = 1024 dp4a per thread per 256-wide K step) and were checked against the loop counter (`s_add_i32 s22, s4, 8; s_cmp_lt_u32 s4, 24` gives 4 trips). These are **static instruction counts weighted by trip count. They are not hardware counter profiles.** Artifacts are in the ephemeral scratchpad `/tmp/claude-0/-root-gfx-build/7309f7b9-a733-4667-8ec8-d9e63776c0bd/scratchpad/isa/` and `.../isa2/`.

---

## Q1. LUT-based GEMM (LUT-GEMM, T-MAC, FLUTE, LUT Tensor Core, CodeGEMM, BitBLAS/Ladder; Marlin/QuIP#/AQLM/QTIP decode paths): how do they structure the inner loop, when does lookup beat dequantize-then-multiply, and which apply to large M?

### Takeaway
Table-lookup GEMMs that precompute activation partial sums (LUT-GEMM, T-MAC, FLUTE, CodeGEMM) save memory traffic for GEMV and small batches. Every source that measured larger batches reports a crossover in favour of dequantize-then-multiply: FLUTE below 32, CodeGEMM already at M=4 against cuBLAS and "M > 32" in its own limitations, and "dequantization-based ... consistently outperforms" on A100 CUDA cores. For large-M prefill on gfx906, the lookups that pay are the small decode lookups. Those are a register LUT through `v_perm_b32` for 16-entry tables (IQ4_NL) and grid tables of 1-8 KB held in LDS or L1, in the QuIP#/QTIP style. Activation x codebook partial-sum tables do not pay at these shapes (arithmetic in Inferences).

### Cited Findings
- **T-MAC (CPU, bit-serial LUT).** Each n-bit weight matrix is split into n one-bit planes (A x W = sum_i 2^i A x W_i). For every [1,g] activation slice a table of 2^g entries is precomputed with adds/subtracts only; g=4 gives a 16-entry table that sits in one NEON register. Lookups use TBL on NEON or PSHUF on AVX2, with the table register-resident. Axis reordering keeps only a small [1,K] table live, and larger M tiles reuse one table across more weight rows. — [T-MAC](https://arxiv.org/html/2407.00088)
- T-MAC exactness:
  - "Mirror consolidation" (storing half of a symmetric table) is **[EXACT]** and halves table length.
  - Table quantization to int8 is **[LOSSY]**, with NMSE 3.35e-3 against 3.33e-3 for llama.cpp.
  - "Fast aggregation" using averaging instructions is **[LOSSY]**: NMSE 8.09e-3 and perplexity +0.4/+1.0 on two tasks.
  — [T-MAC](https://arxiv.org/html/2407.00088)
- T-MAC speed:
  - GEMV: up to 11.2x/5.8x/4.7x/3.1x over llama.cpp for 1/2/3/4-bit (single thread).
  - GEMM at sequence length 256 (against llama.cpp using BLAS): 2-bit gains 4.0x on Raspberry Pi 5 and 5.3x on Jetson Orin and Surface, but only up to 2.0x on M2-Ultra, which has AMX.
  - The paper gives no large-M crossover analysis.
  — [T-MAC](https://arxiv.org/html/2407.00088)
- **FLUTE (GPU, LUT in shared memory, feeding tensor cores).**
  - Weights are restructured offline so dequantized values land in MMA layout. 3-bit weights are split into 1-bit and 2-bit slices.
  - The LUT is copied to shared memory once per block. For 4-bit codes a "vectorized" table indexed by code pairs holds 2^8 entries of 32-bit values (just over 1 KB) and returns two fp16 values per lookup.
  - A naive 4-bit layout can suffer "up to 8-way bank conflicts", so FLUTE keeps several copies of the table in different banks. The paper gives no separate measurement of the duplication effect.
  - Stream-K partitioning is used.
  — [FLUTE](https://arxiv.org/html/2407.10960)
- FLUTE scope: speedup claims hold "at batch sizes < 32". It "is designed for memory-bound scenarios such as LLM decoding" and its "performance tends to degrade with larger batch sizes". End to end, LLaMA-3-8B W4G128 at batch 1 goes 44.8 to 98.1 tok/s on A6000 and 90.2 to 121.6 on A100. — [FLUTE](https://arxiv.org/html/2407.10960)
- **LUT Tensor Core (software findings on A100).**
  - "The dequantization-based kernel consistently outperforms the LUT-based kernel."
  - "When the batch size is large, the LUT-based kernel suffers from significant performance degradation due to table access overhead."
  - LUT-GEMM "improves performance only in GEMV cases, but is several dozen times slower in GEMM compared to cuBLAS."
  - Table precompute on CUDA cores cost 16.47%/24.41% overhead, falling to 2.62%/2.52% as a separate fused operator.
  - Reinterpreting {0,1} weights as {-1,1} halves the table to 2^(K-1) entries **[EXACT]**, applied offline.
  - Int8 tables are **[LOSSY]** (LLaMA2-7B 2-bit PPL 7.68 to 7.69).
  - The large-batch gains in that paper come from *simulated new hardware*, not from existing GPUs.
  — [LUT Tensor Core](https://arxiv.org/html/2408.06003)
- **CodeGEMM ("Psumbook", NeurIPS 2025).**
  - Mechanism: precompute inner products between each length-v activation segment and every centroid (p = sum_k c_k x_k for all 2^b centroids), keep them in shared memory, and accumulate one Psumbook entry per weight code per codebook, with no dequantization.
  - Costs: the build is O(m * 2^b * K * N) and the reads are O(m * M * K/v * N).
  - At M=1 on A100 (Llama-3-8B linear layers): 152.69 us against cuBLAS fp16 332.45, AQLM-2x8 250.12, QuIP# 162.63 and QTIP 189.94.
  — [CodeGEMM](https://arxiv.org/html/2512.17970v1)
- CodeGEMM batch scaling (Table 9, us, batch 1/4/8/16):
  - cuBLAS: 332/333/336/340.
  - CodeGEMM m1v4: 153/405/744/1416, which grows roughly linearly with M.
  - CodeGEMM m2v8: 172/491/909/1748.
  - It loses to tensor-core cuBLAS from batch 4, and its own Limitations say it "underperforms ... Tensor Core-based cuBLAS when the batch size is large (e.g., M > 32)".
  - The fetched summary also claimed it still beats "cuBLAS+Dequant" (1361-1367 us) at 16, but 1416 > 1367, so treat that claim as unverified.
  — [CodeGEMM](https://arxiv.org/html/2512.17970v1)
- **QuIP# E8P (lattice codebook, GEMV).**
  - The 2^16-entry E8P codebook needs lookups into only a 2^8-entry table. Each 16-bit code is 8 bits of table index + 7 sign bits + 1 bit for a +/-1/4 shift; the 8th sign comes from parity.
  - The table "requires only 1KiB ... fits in the L1 cache ... even after duplicating for bank conflicts (32x)", and decodes in "<5 instructions per weight".
  - It exceeds 50% of peak memory bandwidth at 2 bits (2-70B on RTX 4090: 32.74 tok/s, 56.84%).
  - AQLM's 2^16 x 8 codebooks are 1 MiB each, so they miss L1 and AQLM "is actually slower than FP16".
  — [QuIP#](https://arxiv.org/html/2402.04396)
- **QTIP (trellis plus computed codes).**
  - 1MAD and 3INST codes need about 3-4 ALU instructions per weight and no LUT.
  - HYB uses a 2^Q x 2 fp16 LUT; at Q=9 that is 2 KiB, which fits L1 even with 32x duplication, at an "amortized 2 instructions per weight".
  - Matvec reaches over 80% of peak bandwidth (RTX 6000 Ada, 2-7B: QTIP-2bit 188 tok/s, QuIP# 186, AQLM 81.5, FP16 55.9).
  - The fetched text does not discuss larger batches.
  — [QTIP](https://arxiv.org/html/2406.11235)
- **Marlin (W4A16, dequantize per use in registers, feeding tensor cores).**
  - Weights are reshuffled offline into 16x64 tiles so each thread does 128-bit loads. A 4-stage cp.async pipeline uses evict_first.
  - Int4 is converted to fp16 with a lop3 mask/OR plus a magic-exponent subtract, two values per 32-bit register.
  - Activation tiles use an XOR index transform in shared memory. Partitioning is striped (stream-K-like).
  - About 3.87x up to batch 16-32, falling "towards 1.5x" at batch 128 (A10).
  - At prefill it is "nearly identical to an uncompressed compute-bound matmul up to batch size 1024" (A100), with about 10% slowdown at larger shapes.
  — [Marlin](https://arxiv.org/html/2408.11743)
- **Ladder/BitBLAS.** The abstract only describes a compiler with a "tType" type system that optimizes storage, memory access and type conversion for custom low-bit types "without hardware modifications". No inner-loop or AMD details were retrievable. — [Ladder, OSDI'24](https://www.usenix.org/conference/osdi24/presentation/wang-lei)
- **Measured gfx906 instruction rates (MI50, ROCm 7.14 probe).**
  - fp32 FMA: 5,824 GMAC/s.
  - v_pk_fma_f16: 13,210.
  - v_dot4_i32_i8: 25,877 (full rate, 4 MAC/lane/clk).
  - v_dot8_i32_i4: 49,600 (8 MAC/lane/clk, both operands int4).
  - "i8 to half2 expand + 2x fdot2": 1,002, so expansion "kills it".
  - "i4 to i8 unpack + 2x sdot4": 1,375.
  - The probe ran at about 1.5 GHz effective.
  — [local dequant-instructions.md (from skyne98 wiki-gfx906)](file:///root/gfx-build/vllm-src/docs/gfx906/dequant-instructions.md)
- **llama.cpp IQ4_NL tile load on gfx906 already uses a register LUT.** The compiled IQ4_NL MMQ K-step contains 48 `v_perm_b32` (byte-select from an 8-byte register pair) for the 16-entry non-linear table. Its decode part is 172 VALU per 64 weights per thread (local ISA probe, method in the header). — [llama.cpp mmq-load-tiles.cuh at 3cf03257f (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-load-tiles.cuh)

### Inferences
- **Why Psumbook/LUT loses on gfx906 at these shapes (arithmetic, [EXACT] in principle).** Take IQ3_XXS: a 4-dim grid with 256 entries plus 4 signs per group. An exact partial-sum table must be indexed by (grid index, sign pattern), which is 4096 entries per 4-element activation segment per token. Even using sign symmetry (16 sign patterns from 4 products in 15 adds), building it costs about 256 x (4 mul + 15 add), roughly 1,200 ops per activation element per token. The direct GEMM costs N MACs per activation element per token: N/4 = 160 dp4a instructions for N=640 (gate/up), 640 for N=2560 (down). The table build alone is 2-8x the direct work, before any lookup.
- **Unsigned codebooks fare no better.** For an unsigned 8-dim codebook (AQLM 2x8-style), the build is 256 MAC per element per token and each lookup replaces 8 MACs. A wave64 ds_read_b32 with random addresses costs at least 2 LDS clocks plus conflicts, against 4 MACs/lane/clk from dp4a. So the lookups would need to be several times cheaper than LDS can deliver.
- **The register-LUT analog of T-MAC on GCN is `v_perm_b32`.** It looks up 4 bytes from an 8-byte table per instruction (g = 3 bit-serial), but its results are int8 partial sums that must be widened and accumulated. That is no cheaper than one dp4a on decoded int8, which already performs 4 int8 MACs per instruction.
- **Where lookups do pay: weight-side decode tables.** IQ2_S (1024 x 8 B = 8 KB), IQ3_XXS (256 x 4 B = 1 KB) and IQ3_S (512 x 4 B = 2 KB) are QuIP#/QTIP-sized tables. They fit LDS, or L1 at 16 KB. IQ3_XXS's "256-entry abs-value grid + 7 sign bits + parity" is structurally E8P at 4 dimensions. QuIP# (<5 instr/weight) and QTIP (2-4 instr/weight) show such codes can decode in a handful of ALU ops, while llama.cpp's HIP path measures about 8 VALU/weight (Q2).
- **Marlin's large-M recipe (decode per use in registers) relies on MMA.** One decoded register fragment feeds an MMA that consumes it for many output columns at once. Without MMA, a decoded int8 word on gfx906 is reused only across the tokens one thread owns (8 in MMQ), so per-use decode costs decode/8 VALU per dp4a. That is too expensive for grid formats (Q2).
- **The dot8 path is closed for these formats without re-quantization.** v_dot8_i32_i4 needs int4 on both operands. Decoded magnitudes are IQ2_S {8,25,43}, IQ3_XXS up to 62, IQ3_S up to 15 and IQ4_NL -127..113, none of which fit int4. Only Q2_0 ({-1,0,1,2} times d) fits int4 weights, and int4 activations are **[LOSSY]**.

### Gaps
- No source evaluates LUT/Psumbook GEMMs on AMD GCN or any dp4a-only, no-MMA GPU. The "no" above is arithmetic, not a measurement.
- The full Ladder/BitBLAS paper (decode placement, AMD support) was not retrieved, and I could not verify whether it targets non-MMA AMD GPUs.
- QuIP#/QTIP/AQLM fetched texts describe batch-1 kernels only; their large-batch (prefill) paths were not found.

---

## Q2. Decode once per tile (into int8/fp16 in LDS) vs decode per use: which is better for codebook weights at large M, what tile shapes do the best kernels use, and what does a grid lookup cost per weight on a GPU?

### Takeaway
On dp4a-only hardware, decoding once per tile into int8 in LDS and reusing it across as many tokens as possible is clearly better. llama.cpp MMQ on GCN does this with I=128 weight rows x J<=64 tokens x K=256 tiles. In the current HIP build the IQ2_S and IQ3_XXS decode costs about 8 VALU per weight (IQ4_NL about 2, Q8_0 about 0.7). At J=64 that is about 22-24% of all VALU issue. An exact 32-bit bit-trick decode with the grid in LDS measured about 2 VALU/weight. The decode is not the largest loss, though: the dp4a dot loop itself carries 0.70-0.96 non-dp4a VALU per dp4a (Q4).

### Cited Findings
- **MMQ decodes IQ weights to int8 at tile-load time.** PR #8495 added MMQ for i-quants by "converting the data to q8_0 or q8_1 with a block size of 32 or 16 upon loading". This was faster for int8 tensor cores, while q6_K and the `__dp4a` kernels were left on their old paths.
  - RX 6800, pp2048: IQ2_XXS at microbatch 16 was 210.94 vs 71.13 t/s (2.97x), but gains shrank toward 1.0x at large microbatches (IQ1_S at mb512: 1.03; IQ3_S-mix at mb1024: 1.07).
  - RTX 3090: IQ2_S at mb2048 was 0.85x, slower than the previous dequant+cuBLAS path.
  — [llama.cpp PR #8495](https://github.com/ggml-org/llama.cpp/pull/8495)
- **Current IQ2_S tile loader.** Per 8 weights it does:
  - one 64-bit grid lookup `iq2s_grid[qs[l] | ((qh << (8-2l)) & 0x300)]` (1024-entry table);
  - two sign masks via `__vcmpne4(bitspread, 0)`;
  - `grid = __vsub4(grid ^ signs, signs)`;
  - two int32 stores into the LDS tile at row stride 2*32+1 = 65 dwords (dp4a path).
  - Per-16 sub-block scales are stored as float `((ls & 0xF)*d + d/2)/4`.
  - IQ3_XXS does two 32-bit lookups into a 256-entry grid per 8 weights, `unpack_ksigns` (popcount parity), the same `__vcmpne4`/`__vsub4` pair, and one float scale per 32.
  — [mmq-load-tiles.cuh at 3cf03257f (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-load-tiles.cuh)
- **On HIP these CUDA SIMD-video intrinsics are emulated.** `__vcmpne4` is a 4-iteration per-byte compare loop, and at that commit `__vsub4` returned the *saturating* `__vsubss4` (`__builtin_elementwise_sub_sat` on int8x4). The grid tables are `static const __device__` arrays, i.e. global memory gathered per lane. — [vendors/hip.h (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/vendors/hip.h); [ggml-common.h (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-common.h)
- **GCN tile configuration (mmq-config-gcn.cuh, 3cf03257f).**
  - IQ2_S, IQ3_XXS, IQ3_S and IQ4_NL use (threads, occupancy, I, J) = (256, 2, 64, 8), (256, 2, 128, 16), (512, 2, 128, 32), (512, 2, 128, 64), plus 256-thread I=64 variants at J=24/40/48.
  - K per iteration is MMQ_ITER_K = 256, and stream_k is false.
  - IQ2_S uses the Q3_K SRAM layout (dp4a: Q8_0_16, scales per 16); the others use the Q8_0 layout.
  - The largest J on GCN is 64.
  — [mmq-config-gcn.cuh (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-config-gcn.cuh)
- **Measured decode cost inside the compiled MMQ kernels** (local ISA probe, J=64, fallback=false; the "tile-load" region is the K-loop body minus the two dp4a loops; each thread decodes 64 weights per K-step):

  | type | VALU in tile-load region per K-step | VALU per weight | global loads per K-step | dominant ops |
  |---|---|---|---|---|
  | IQ2_S | 563 | 8.8 | 28 | v_lshlrev_b16 80, v_sub_i16 64, v_or_b32_sdwa 48, v_bfe 66, v_cmp_ne_u16 32, v_cndmask 32, v_perm 32 |
  | IQ3_XXS | 556 | 8.7 | 32 | same emulation pattern plus v_and/v_xor for ksigns |
  | IQ4_NL | 172 | 2.7 | 20 | v_perm_b32 48 (register LUT) |
  | Q8_0 | 44 | 0.7 | 28 | copy plus addressing only |
  | Q6_K | 301 | 4.7 | 36 | (Q6_K lane, for comparison) |

  — [llama.cpp MMQ sources at 3cf03257f (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-load-tiles.cuh), compiled for gfx906 (method in the header)
- **Decode micro-kernels (local ISA probe, 32 IQ2_S weights per thread, gfx906 -O3).**
  - (a) Upstream formulation (global grid, `__vcmpne4` + saturating `__vsubss4`): **268 VALU, about 8.4 VALU/weight**.
  - (b) Same with a non-saturating int8x4 subtract (the semantics of PR #29478): 235 VALU, about 7.3/weight. Per-byte ops still lower to 16-bit SDWA sequences.
  - (c) Proposed **[EXACT]** variant (grid copied to LDS, sign masks by multiply-spread, `v_xad_u32`): **63 VALU after the table-fill barrier, about 2.0/weight**. Eight of those were 32-bit `v_mul_lo_u32`, because the compiler turned `(m01<<8)-m01` back into `m01*0xFF`.
  — micro-kernel source and method in the Q3 Inferences; [same local sources](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/vendors/hip.h)
- **Published decode costs elsewhere.** QuIP# E8P: "<5 instructions per weight". QTIP: 1MAD/3INST about 3-4, HYB amortized 2. QServe unpacks 32 reordered UINT4 weights to UINT8 "with only three logical operations" using 4-way register-level parallelism. — [QuIP#](https://arxiv.org/html/2402.04396); [QTIP](https://arxiv.org/html/2406.11235); [QServe](https://arxiv.org/html/2405.04532)
- **Tile shapes in the best published kernels.** Marlin uses N_sm in {64, 128, 256}, a warp sub-tile width of 64, K_sm >= 64 and P=4 pipeline stages. — [Marlin](https://arxiv.org/html/2408.11743). QServe's main-loop dequant runs on CUDA cores, where "a CUDA core operation is as expensive as 50 INT4 tensor core operations" on A100, causing "20-90%" runtime overhead. — [QServe](https://arxiv.org/html/2405.04532)
- **CPU precedent for "decode once, then int8/f32 GEMM" at batch > 32 (ik_llama.cpp; search-snippet level, PR pages not fetched).**
  - PR 482 added a "dequantizing GEMM" for the trellis quants: IQ2_KT PP512 went from 57.3 to 135.0 t/s (dequant + f32 GEMM).
  - PR 531 moved several IQ quants to the Q8_K_R8 path, described as the fastest matmul at batch above about 32 (15-20% gains; about 12x for IQ1_M).
  - PR 141 introduced Q8_K_R8 (LLaMA-3.1-8B PP-512: about 269 to 369 t/s on Zen4).
  — [ik_llama.cpp PR 482](https://github.com/ikawrakow/ik_llama.cpp/pull/482); [PR 531](https://github.com/ikawrakow/ik_llama.cpp/pull/531); [PR 141](https://github.com/ikawrakow/ik_llama.cpp/pull/141)
- **Down projections with K=640 are probably IQ4_NL.** llama.cpp's quantizer falls back to a 32-block type when a row length is not divisible by 256. IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S are listed as falling back to block-32 types. This matters because K=640 = 2.5 x 256. — [llama-quant.cpp (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/src/llama-quant.cpp)

### Inferences
- **Amortization arithmetic (J=64, per dp4a).** Decode costs 4 x (VALU per weight) / J: IQ2_S/IQ3_XXS about 4 x 8.1 / 64 = 0.51 VALU per dp4a, IQ4_NL about 0.13, Q8_0 about 0.01. Decode-per-use in registers with 8 tokens per thread would cost 4 x 8.1 / 8 = 4 VALU per dp4a, so LDS staging is about 8x cheaper for grid formats. Even IQ4_NL (about 1-2 VALU/weight with v_perm) loses with per-use decode (0.5-1 VALU per dp4a).
- **Shapes (my reading of the user's model).** Gate/up IQ2_S/IQ3_XXS at K=2560 is valid for 256-blocks. Down at K=640 cannot be IQ2_S/IQ3_XXS, so the quantizer likely stored it as IQ4_NL, which is consistent with IQ4_NL appearing in the user's format list. Down-projection optimization should therefore focus on the IQ4_NL dp4a loop, where decode is already cheap and the vec_dot overhead dominates. This should be verified against the actual GGUF tensor types.
- **Re-decode count.** With M = 100-300 tokens per expert and J<=64, each weight tile is decoded ceil(M/64) = 2-5 times. Options, all **[EXACT]**:
  - (a) J=128 per block. LDS is about 41.7 KB for the IQ2_S x-tile plus 18 KB for y (by my reading of the TXS macros), so it still fits in 64 KB but leaves no room for an LDS grid table.
  - (b) Cut the decode to about 2 VALU/weight (Q3), which matters more than J.
  - (c) A per-call pre-pass that decodes an expert's IQ2_S/IQ3_XXS weights into an int8 + scale scratch, followed by the Q8_0/Q8_0_16-layout MMQ.
- **Cost of (c).** For one 640x2560 expert matrix: read 0.51 MB (IQ2_S), write about 1.7-1.9 MB (int8 + per-16 scales), then GEMM reads of that buffer instead of 0.51 MB. That is about 3.5-4 MB of extra traffic, around 4-5 us at about 800 GB/s, against about 27 us of pure dp4a time at M=256 (419 M MAC / 15.36 T). It raises the static dp4a share of VALU from 39.8% to 49.9% (IQ2_S, with the per-16 scale loop kept) or from 44.7% to 57.5% (IQ3_XXS) (Q4 table). This is the IQ analog of what ik_llama.cpp does on CPU and of mx-llama.cpp's load-time repack. Load-time int8 repack is not viable for IQ2_S, because it costs 3.2x the memory.
- **fp16 alternative.** Decoding into fp16 in LDS and using v_pk_fma_f16 / v_dot2_f32_f16 halves the peak (7.68 vs 15.36 T MAC/s at 1 GHz). It is only worth it if it removes more than half of the int path's overheads. The local record says hipBLAS fp16 reaches 57% of fp16 peak on fat dense shapes but sits in a 0.81-0.95x band on MoE-expert-like N=512/1024 shapes — [local int8-investigation-qwen.md](file:///root/gfx-build/vllm-src/docs/gfx906/int8-investigation-qwen.md). So it is not a clear win for these expert shapes.

### Gaps
- No hardware-counter (rocprof/omniperf) measurement of decode time share in the IQ2_S/IQ3_XXS MMQ kernels on MI50. The numbers above are static counts.
- No published gfx906 measurement of IQ2_S/IQ3_XXS MMQ prefill specifically. Fork READMEs report Q8_0, Q6_K, K-quants, MXFP4 and IQ4_NL.
- The ik_llama.cpp PR details are from search snippets. It is unclear whether PR 531 repacks weights on the fly or only changes the activation type.

---

## Q3. Exact algebraic reformulations of codebook dot products that reduce work on int8-dot hardware (sign tricks, LDS tables, scale factoring, activation-side precompute at large M)

### Takeaway
The highest-value exact rewrites for gfx906 are on the weight-decode and epilogue side, not activation precompute.
- (1) Apply signs with plain 32-bit ops, `(g ^ m) + (m & 0x01010101)` via `v_xad_u32`. This is bit-exact because no byte of the iq2s, iq2xxs, iq3xxs or iq3s grids is 0 (verified), and it replaces the HIP-emulated `__vcmpne4`/`__vsub4`.
- (2) Put the 1-8 KB grids in LDS. For IQ3_XXS a sign-folded 16 KB table turns decode into one LDS read per 4 weights.
- (3) Fold integer sub-block scales in int32 and hoist the super-block scale out of the K loop.
- (4) Fold Q2_0's -1 offset with q8_1's precomputed activation sums.

Activation x codebook partial-sum tables are exact but cost more than they save at N = 640/2560 (Q1). Coarser activation scales (Q8_K-style per 256) would remove most of the epilogue but are **[LOSSY]** relative to q8_1.

### Cited Findings
- **Grid byte values (parsed from ggml-common.h): no zeros.** iq2s_grid (1024 entries): {8, 25, 43}. iq2xxs_grid: {8, 25, 43}. iq3xxs_grid (256): {4, 12, 20, 28, 36, 44, 52, 62}. iq3s_grid (512): {1, 3, ..., 15}. — [ggml-common.h (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-common.h)
- **IQ3_XXS sign encoding.** `unpack_ksigns(v)`: 7 stored sign bits, with the 8th recovered from parity (`p = __popc(v) & 1; s = v ^ p << 7`) and broadcast with `* 0x01010101` for selector masks `0x08040201` / `0x80402010`. — [vecdotq.cuh (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/vecdotq.cuh)
- **Q2_0 format.** QK2_0 = 64, one fp16 `d` plus 2-bit codes; values are `((int)q - 1) * d`, i.e. {-1, 0, +1, +2} x d (2.25 bpw). — [ggml-quants.c (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-quants.c); [ggml-common.h (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-common.h)
- **IQ2_S scales.** Each 16-weight sub-block has a 4-bit integer scale `ls`, with dequant scale `(ls*d + d/2)/4 = d*(2*ls+1)/8` (one fp16 `d` per 256). IQ3_XXS uses `(ls*d + d/2)/2` per 32. — [mmq-load-tiles.cuh (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-load-tiles.cuh)
- **Saturation matters.** QServe found that saturating instead of a protective range "will severely damage the computation throughput, reducing speed by as much as 67%". Its "subtraction after multiplication" keeps intermediates inside int8 so 4-way packed ops stay valid. — [QServe](https://arxiv.org/html/2405.04532)
- **PR #29478 (merged 2026-09-29) swapped HIP `__vsubss4` for non-saturating `__vsub4`** in fattn-common, mmq-load-tiles and vecdotq. Results on MI50 (Llama-3-8B): TG128 Q6_K 58.97 to 66.27 (+12.4%) and Q3_K_S +8.5%, Q4_0 PP1024 unchanged (1093.57 to 1093.39). JohannesGaessler said `__vsubss4` "was a mistake". — [llama.cpp PR #29478](https://github.com/ggml-org/llama.cpp/pull/29478)
- **Compiled micro-kernel result** (local ISA probe): the proposed decode compiles to `v_mul_u32_u24` (x 0x204081), `v_and_b32`, `v_xad_u32` and LDS `ds_read_b64` grid reads, at 63 VALU per 32 weights against 268 for the upstream formulation. — local probe on [vendors/hip.h semantics (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/vendors/hip.h)
- **The "psumbook" rewrite (activation x centroid precompute) is CodeGEMM's** [EXACT up to fp rounding], and its build cost is O(m * 2^b * K * N). — [CodeGEMM](https://arxiv.org/html/2512.17970v1). The LUT Tensor Core table-symmetry trick halves the table and is exact. — [LUT Tensor Core](https://arxiv.org/html/2408.06003)

### Inferences
1. **Sign application [EXACT].** For a grid word g (4 bytes, each in 1..127) and 4 sign bits b:

   ```
   m01 = (b * 0x204081u) & 0x01010101u   // bit k -> byte k (shifted copies land on disjoint bits, so no carries)
   msk = (m01 << 8) - m01                 // 0x00/0xFF per byte (or v_perm_b32 with 0x0C/0x0D selectors - unverified)
   w   = (g ^ msk) + m01                  // ~g + 1 = -g in flagged bytes; no carry out because g != 0
   ```

   - This gives the same bytes as upstream `vsubss4(g ^ s, s)`.
   - Cost: about 6 full-rate VALU per 4 weights (bfe, mul_u24, and, lshl, sub, xad). Upstream costs about 30+.
   - Write `msk` in inline asm. Otherwise the compiler emits a 32-bit `v_mul_lo_u32`, as it did in the probe; its rate on GCN was not measured here.
   - For IQ3_XXS, recover the 8th sign first (v_bcnt_u32_b32 + and + xor: 3 VALU per 8 weights).
2. **Grid tables in LDS [EXACT].** Removes the per-lane global gathers from `__device__` tables (28-32 global loads per K-step in the compiled IQ kernels include these) and their latency from the critical path. Cost: 8 KB (IQ2_S) or 1-2 KB (IQ3_XXS/IQ3_S) of LDS next to the roughly 48-52 KB MMQ tile.
3. **Sign-folded table for IQ3_XXS [EXACT].** 256 grid entries x 16 sign patterns x 4 B = 16 KB. Decode becomes "12-bit index, then one ds_read_b32 per 4 weights" with zero sign ALU, at the cost of random-address LDS bank conflicts. Not viable for IQ2_S: 1024 x 16 x 2 halves x 4 B = 128 KB.
4. **Integer scale folding [EXACT in int32 + one fewer fp rounding; not bit-identical to the current fp32 epilogue].**
   - IQ2_S per 32-element q8_1 block: `sumi = S0*(2*ls0+1) + S1*(2*ls1+1)` (v_mul_i32_i24 + v_mad_i32_i24). The worst case is about 16 x 43 x 127 x 31 x 2, roughly 5.4e6, which fits int32.
   - Then `acc += d_y * float(sumi)` (cvt + fmac), with `d_x/8` applied once per 256 super-block per accumulator.
   - Epilogue cost per (row, token) pair per 32-K drops from 5 VALU now (2 cvt + 2 fmac + 1 fma) to about 4.1. For IQ3_XXS (scale per 32) there is no saving: 3 ops either way. The large epilogue savings need **[LOSSY]** per-256 activation scales (Q8_K-like, as llama.cpp's CPU backend uses).
5. **Q2_0 [EXACT].** Decode raw codes q in 0..3 (no per-byte -1) and correct with `d_x * (d_y*Σq a - d_y*Σa)`. q8_1 already stores d·Σa per 32 for the same purpose in other formats.
   - Split one int32 of 16 codes into four int8x4 words with 3 shifts + 4 ANDs (0x03030303), about 0.44 VALU/weight.
   - That interleaves weights (byte j of word k = weight 4j+k). Match it by permuting the activation layout inside the q8_1 quantize kernel at no extra cost. This is the "compute-aware reordering" idea from QServe/Marlin applied to activations.
6. **No useful bit-plane / ternary decompositions for dp4a.** Writing IQ2_S magnitudes as 8 + 17·b1 + 18·b2 turns 1 dp4a into 3. A masked-dot sign trick (`dot(g,a) - 2·dot(g&mask,a)`) doubles dp4a count. Both lose.

### Gaps
- The `v_perm_b32` special-selector behaviour (0x0C yields 0x00, 0x0D yields 0xFF) and the issue rate of `v_mul_lo_u32` on gfx906 were not verified in this session. Use the shift-subtract form if unsure.
- None of these rewrites were run on hardware. Bit-exactness of (1) follows from the verified grid bytes, but a byte-compare unit test against `dequantize_row_iq2_s` should precede any kernel work.

---

## Q4. What do llama.cpp's MMQ kernels do for IQ formats on AMD GCN, what have the gfx906 forks changed and measured, and what exactly is the "~41% issue ceiling"?

### Takeaway
llama.cpp MMQ on GCN decodes each IQ tile into an int8 LDS tile once per (I=128, K=256) step, using grid gathers from global tables and HIP-emulated byte intrinsics. It then runs a dp4a loop with 2 rows x 8 tokens of register blocking per thread at 2 waves/SIMD (512-thread blocks, 87 VGPR).

In the compiled J=64 kernel (the one milpster says runs 96.9% of MoE MMQ cycles), dp4a is only 39.8% (IQ2_S), 44.7% (IQ3_XXS), 53.7% (IQ4_NL), 57.5% (Q8_0) and **41.5% (Q6_K)** of VALU instructions. The Q6_K figure matches milpster's undefined "~41% issue ceiling", whose main lane is Q6_K. That points to a ceiling set by the MMQ code structure (float scale epilogue, LDS address arithmetic, decode), not by gfx906 hardware. The user's 15% of int8 peak fits a roughly 40% issue ceiling times about 38% VALU utilization from latency and barrier stalls at 2 waves/SIMD.

### Cited Findings
- **milpster/gfx906-llama-cpp.**
  - "Did not work": "MMQ inner-loop restructures, 5 variants (fork probes)", with the note "~41% issue ceiling is structural on gfx906". The README does not define the metric, kernel or profiler.
  - Upstream #24546 (MoE expert-width N-tiles) was rejected because "96.9% of MMQ cycles already run J=64 fb=0 - no headroom".
  - Worked: wave64 kernel tables, including "MMQ tiles (Q6_K I=64)", plus 1 to 2 waves gave about +20% PP.
  - PP16384 320.0 to 439.6 t/s (+37%) against upstream master (2026-09-09).
  - The reference model is Qwen3.8-27B i1-Q6_K.
  — [milpster/gfx906-llama-cpp](https://github.com/milpster/gfx906-llama-cpp)
- **Local ISA probe, J=64 fallback=false MMQ kernels (llama.cpp 3cf03257f, gfx906, AMD clang 24).** Per wave per 256-wide K step (1024 dp4a each):

  | type | threads / VGPR | non-dp4a VALU in dot loop (per 128 dp4a) | tile-load VALU | total VALU | **dp4a share of VALU** | LDS read instr per dp4a |
  |---|---|---|---|---|---|---|
  | Q8_0 | 512 / n.a. | 89 | 44 | 1780 | **57.5%** | 0.39 |
  | IQ4_NL | 512 / n.a. | 89 | 172 | 1908 | **53.7%** | 0.39 |
  | IQ3_XXS | 512 / 84 | 89 | 556 | 2292 | **44.7%** | 0.39 |
  | IQ2_S | 512 / 87 | 123 | 563 | 2571 | **39.8%** | 0.39 |
  | Q6_K | 256 / 82 | 143 (286 per 256) | 301 | 2469 | **41.5%** | 0.60 |

  - Dot-loop overhead per 128 dp4a in the Q8_0-layout types: 40 `v_add_u32` LDS address adds, 16 `v_cvt_f32_i32`, 16 `v_mul_f32` and 16 `v_fmac_f32`.
  - IQ2_S (scales per 16) has 42 adds, 32 cvt, 32 fmac and 16 fma.
  - LDS reads are 42 `ds_read2_b32` + 8 `ds_read_b32` per 128 dp4a, with no b64/b128 reads (the odd 65-dword row stride prevents them).
  - IQ2_S, all instruction types per K-step: 3,370 instructions, so dp4a is 30.4% of all issued instructions.
  - `.amdhsa_group_segment_fixed_size` is 0 (dynamic LDS).
  — [llama.cpp MMQ at 3cf03257f (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq.cuh), compiled locally (method in the header)
- **exabit-io/llama.cpp-gfx906-tuning (dense Qwen3.8-27B, 4x Vega 20).**
  - The gfx906 MMQ config (tile) table alone gives "+30% four-die and +37% one-die Q8_0 prefill" (89% of the fork's gain).
  - Production prefill is 1130 tok/s at the 200 W cap, about "15.4 TOPS per die, 27% of the die's dp4a peak".
  - Prefill scales with sclk: 1130/932/733 tok/s at 200/125/85 W.
  - On the MMVQ path: "Halving registers to double the waves lost 20-35%", "Reducing instructions between load and accumulate won 8-62%", i.e. it is "bound by load instructions per dot product rather than by occupancy".
  — [exabit-io tuning guide](https://github.com/exabit-io/llama.cpp-gfx906-tuning)
- **mx-llama.cpp (mxxm-t) weight repack (on by default for gfx906).** Separate quant and scale planes with de-aliased rows, so "prefill stop[s] paying for per-block scale gathers". Prefill against canonical:
  - Q8_0: +12 to +41% (prefill bit-exact).
  - **IQ4_NL: +133% (1 GPU) / +112% (2 GPU tensor)**, PPL 7.4748 vs 7.4741 (reassociation-level).
  - Q6_K: +69% / +59%.
  - Q5_K_M: +55% / +50%.
  - Q5_1: +84% / +74%.
  - Q4_K_M: only +2% / +5%.
  - Reusing the q8_1 activation copy across matmuls that read the same input is bit-exact, +2.2-2.6%.
  - IQ2_S/IQ3_XXS are not in the repack list.
  — [mx-llama.cpp FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md); [mx-llama.cpp README](https://github.com/mxxm-t/mx-llama.cpp)
- **mx-llama.cpp PR #4 ("q8 repack") as recorded locally.** Two-plane Q8_0 layout, PPL bit-identical; "multi-token GEMM (LDS-staged, double-buffered, issue-bound)" gained **+21...+51%** while single-token mat-vec was neutral (-1.1...+6.4%). It pads the plane row stride by one 32-value sub-block when the sub-block count is a power of two. — [local dequant-instructions.md](file:///root/gfx-build/vllm-src/docs/gfx906/dequant-instructions.md); [local lds-layout.md](file:///root/gfx-build/vllm-src/docs/gfx906/lds-layout.md)
- **iacopPBK/llama.cpp-gfx906** lists "Vectorized MMQ loads", "Software pipelining for Q8_0 MMQ loads", "A Q8 MMQ 'need_check' path ... avoiding LDS conflicts", DPP warp reductions, and a "prequantized MMQ helpers"/Q8 cross-op cache. The README text has no numbers (benchmarks are SVGs) and says the fork "is not updated". — [iacopPBK/llama.cpp-gfx906](https://github.com/iacopPBK/llama.cpp-gfx906)
- **arte-fact/llamacpp-gfx-906-turbo** merges iacopPBK's wave64 kernels ("software-pipelined MMQ", "vectorized loads and software pipelining for GCN in mmq.cu/mmq.cuh"). Warp-cooperative MMVQ covers only Q4_0/Q4_1/Q8_0 ("IQ types: no (generic path, slower)"). It notes "LDS limit 64KB". — [arte-fact README](https://github.com/arte-fact/llamacpp-gfx-906-turbo)
- **Upstream issue #31599 (open, Nov 2026).**
  - #29948 made column tiles innermost to share x tiles through L2. On MI60 this made MoE prompt processing much slower: Qwen3.6-35B-A3B pp4096 1488 to 1040 t/s; reverting gives +17-100% on OLMoE, gemma-4-26B-A4B and gpt-oss-20b.
  - The proposed fix keeps row tiles innermost on GCN ("this order costs ~30% of prompt processing").
  - rocprofv3 showed "the busiest CU does 4x the average and some CUs get no work at all".
  — [llama.cpp issue #31599](https://github.com/ggml-org/llama.cpp/issues/31599)
- **Upstream dp4a mapping on gfx906.** `ggml_cuda_dp4a` uses `__builtin_amdgcn_sdot4` (v_dot4_i32_i8) on CDNA, RDNA2 and `__gfx906__`. — [common.cuh (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/common.cuh)

### Inferences
- **Probable meaning of the "~41% issue ceiling".** On GCN a SIMD issues at most one VALU instruction per 4 cycles, and non-VALU instructions from other waves issue in parallel. So with 2 or more waves per SIMD, the best possible dp4a rate is (dp4a / all VALU instructions) of peak. For milpster's Q6_K lane that is 41.5% by my count. The match is strong but circumstantial, since milpster's metric is undocumented. Either way it is a ceiling of the current MMQ dp4a code shape, not of the silicon.
- **Cross-check with measured numbers.** exabit measured Q8_0 dense prefill at 27% of dp4a peak against a 57.5% static ceiling, so about 47% of the ceiling is realized. Scaling by the ceiling ratio IQ2_S/Q8_0 (39.8/57.5) predicts about 19% for IQ2_S at 200 W. The user's about 15% (75 W, MoE expert shapes, more tile and launch quantization) is in the same range.
- **Where the VALU goes (IQ2_S, per 1024 dp4a).** dp4a 1024 (39.8%), dot-loop overhead 984 (38.3%), decode/tile-load 563 (21.9%). So the dot loop costs more than the decode. Even with free decode, an IQ2_S MMQ tops out at about 51% (1024/(1024+984)), and Q8_0-layout types at about 59%.
- **Fixing the dot loop.**
  - The 40-42 `v_add_u32` per 128 dp4a exist because `ds_read2_b32` offsets are 8-bit dword fields (at most 1020 B), and the odd 65-dword stride rules out 8/16-byte reads.
  - A row stride of 68 dwords (≡ 4 mod 32, conflict-free for `ds_read_b128` by 8-lane groups) lets 16-bit immediate offsets replace the adds **[EXACT]**.
  - Folding the per-32 float epilogue as in Q3 cuts it further.
  - The Q8_0-layout dot loop could then reach about 128 dp4a + 48 VALU (73%) exactly, or about 86% with [LOSSY] per-256 activation scales.
- **Estimated exact-path IQ2_S ceiling** (decode about 2 VALU/weight with LDS grid, dot loop without address adds): 1024 / (1024 + 8 x 81 + about 175), about 55-60% at J=64, and somewhat higher at J=128. That is roughly 1.5x the current 39.8% ceiling, before any stall improvements. This is design arithmetic, not a measurement.
- **mx-llama.cpp's +133% IQ4_NL prefill** shows layout and scale-gather changes in the tile load pay large dividends on gfx906 even for a cheap-decode format. IQ2_S and IQ3_XXS have more decode overhead to recover and have not been repacked by any fork found.

### Gaps
- milpster does not define the 41% metric, profiler or kernel, so the link to my static count is inferred.
- I found no fork that changed the IQ2_S/IQ3_XXS decode itself or published IQ2_S/IQ3_XXS prefill numbers on gfx906.
- The VGPR counts for the Q8_0 and IQ4_NL J=64 kernels were not extracted, and the exact dynamic LDS size per block was estimated from the TXS macros, not read from the binary.

---

## Q5. Software pipelining / double buffering of global-to-LDS loads, LDS bank-conflict-free int8 tile layouts, and occupancy trade-offs on GCN (256 VGPR/lane, 64 KB LDS)

### Takeaway
The J=64 MMQ kernels sit at 2 waves/SIMD: 87 VGPR, and about 48-52 KB LDS per 512-thread block, so one block per CU. They use narrow LDS reads (`ds_read2_b32`/`ds_read_b32`) that local microbenchmarks show reach only a fraction of `ds_read_b128` bandwidth, and they have no room for an LDS double buffer.

Because compressed IQ weights are tiny, the cheapest pipelining is a register prefetch of the next K-step's *compressed* bytes (about 6 VGPRs for IQ2_S), with decode overlapped against the dot loop. Removing VALU overhead will soon hit LDS bandwidth (about 73% utilized already), so the dot loop also needs `ds_read_b128` with a stride ≡ 4 (mod 32) dwords (or +1 vec4 pad), and possibly SGPR-delivered (wave-uniform) activation operands.

### Cited Findings
- **Measured LDS behaviour on MI50 (`ds_read_b128`/`ds_write_b128`).** Contiguous vec4 about 4257 GB/s. Column-style access with ld=32 vec4 about 1865 GB/s, recovered to about 3974 GB/s with one vec4 of padding (ld=33). Rule: "+1 vec4 pad per row" for column-consumed operands, and pad any power-of-two stride (also in global planes). — [local lds-layout.md (from skyne98 wiki-gfx906)](file:///root/gfx-build/vllm-src/docs/gfx906/lds-layout.md); [skyne98 wiki-gfx906](https://skyne98.github.io/wiki-gfx906/)
- **Measured LDS width effect (MI50, pure streaming).** `ds_read/write_b32` about 1.9-3.9 TB/s, `_b64` about 4.3-8.8 TB/s, `_b128` about 9.5-11.2 TB/s.
  - DPP row shuffles are about 2x LDS-based exchange (about 1778 vs 906 Gxchg/s).
  - `ds_bpermute_b32` is about 962-970 Gxchg/s.
  - `global_load_dwordx4` beats dword loads (about 867-873 vs 814 GB/s).
  - The latency-hiding mechanism is "multiple loads first, staged `s_waitcnt vmcnt/lgkmcnt`".
  — [local latency-hiding.md (from skyne98 wiki-gfx906)](file:///root/gfx-build/vllm-src/docs/gfx906/latency-hiding.md)
- **LDS padding in llama.cpp MMQ.** The design comment says the K tile is "padded to avoid shared memory bank conflicts ... K % 2 == 1 for dp4a or K % 8 == 4 for mma". The dp4a x tile uses row stride 2*32+1 = 65 dwords. — [mmq.cuh (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq.cuh)
- **Kernel resources (local ISA probe).** IQ2_S J=64: `.max_flat_workgroup_size: 512`, `.vgpr_count: 87`, `.sgpr_count: 38`, no scratch. IQ3_XXS J=64: 84 VGPR. Q6_K J=64: 256 threads, 82 VGPR. The dot loop issues 25-40 `s_waitcnt` per 128 dp4a. — compiled from [llama.cpp MMQ at 3cf03257f (local)](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq.cuh)
- **Community occupancy findings on gfx906.** 1 to 2 waves "hides latency and gives about +20% PP" (milpster wave64 tables). Halving registers to double waves "lost 20-35%" on MMVQ, and attention prefill runs at "two waves per SIMD and 45% VALU issue" (exabit). arte-fact copies vllm-gfx906's "num_stages=1 everywhere ('LDS stability'), num_warps=4". — [milpster](https://github.com/milpster/gfx906-llama-cpp); [exabit-io](https://github.com/exabit-io/llama.cpp-gfx906-tuning); [arte-fact](https://github.com/arte-fact/llamacpp-gfx-906-turbo)
- **Pipelining precedents.** Marlin uses a 4-stage cp.async pipeline ("sufficient ... to completely hide latency"). mx-llama.cpp's gfx906 multi-token GEMM is "LDS-staged, double-buffered" (+21...+51%). iacopPBK added "software pipelining for Q8_0 MMQ loads". — [Marlin](https://arxiv.org/html/2408.11743); [local dequant-instructions.md](file:///root/gfx-build/vllm-src/docs/gfx906/dequant-instructions.md); [iacopPBK](https://github.com/iacopPBK/llama.cpp-gfx906)
- **Marlin reloads scales from shared memory per sub-tile** because skipping reloads caused "10-20%" slowdowns from compiler reordering, a codegen caveat that likely carries over to HIP. — [Marlin](https://arxiv.org/html/2408.11743)

### Inferences
- **Occupancy arithmetic** (standard GCN rules, not re-measured): 256 VGPRs per lane per SIMD with granule 4, so 87 rounds to 88 and floor(256/88) = 2 waves. 84 VGPR would allow 3. But the about 41.7 KB (IQ2_S) or about 37.5 KB (IQ3_XXS) x-tile plus about 10 KB padded y-tile per 512-thread block allows only one block per 64 KB CU, which is 8 waves, i.e. 2/SIMD. Raising occupancy means smaller LDS tiles and therefore more decode and LDS bytes per MAC. The community data (+20% going 1 to 2 waves; -20-35% when trading registers for waves) argues for keeping 2 waves/SIMD and adding ILP and prefetch instead.
- **LDS bandwidth wall** (my arithmetic; GCN LDS delivers about 128 B/clk/CU, consistent with the about 11.2 TB/s b128 measurement across 60 CUs).
  - Per 128 dp4a a wave reads 42 x 512 B + 8 x 256 B = 23.5 KB, about 184 LDS clocks.
  - Its VALU time is (128 + 123) x 4 = 1004 SIMD clocks.
  - With 4 SIMDs sharing the LDS, that is 736 of 1004 clocks, about 73% LDS utilization.
  - Cutting VALU overhead to 48 per 128 dp4a (704 clocks) would make LDS the limit unless bytes per dp4a fall.
  - Levers: (a) more register blocking (e.g. 4 rows x 8 tokens: 0.375 instead of 0.72 dwords per dp4a), (b) b128 reads (fewer instructions; b32/b64 measured far below b128), and (c) wave-uniform activation reads.
  - In MMQ's dp4a path the token index `j = j0 + threadIdx.y` is wave-uniform. Those operands could come from SGPRs via `s_load_dwordx8` (64 SGPRs per 8 tokens x 8 dwords), removing y from LDS entirely. A VOP3P `v_dot4_i32_i8` can take one SGPR source under gfx9's constant-bus limit. This is unverified and no precedent was found.
- **Pipelining for compressed formats.** No LDS double buffer fits next to a roughly 48-52 KB tile, but the next K-step's raw IQ2_S bytes per thread (2 rows x {4 B qs, 1 B qh, 4 B signs, 1 B scales, 2 B d}, about 24 B) need only about 6 VGPRs, and q8_1 y about 9 VGPRs. So 87 + 15 = 102 VGPRs keeps 2 waves/SIMD (128 or fewer) while hiding global latency. This is a better trade than a decoded int8 prefetch (16+ VGPRs) because the bytes are small.
- **Possible LDS-direct DMA.** GCN MUBUF loads with the LDS modifier (global to LDS without VGPRs, dword granularity) could stage the q8_1 y tile asynchronously. Not verified for gfx906 in this session.
- **Layout recommendation for a new dp4a tile ([EXACT]).** x rows 16-B aligned with stride ≡ 4 (mod 32) dwords (e.g. 68 for K=256 int8), read with `ds_read_b128` and immediate offsets. Scales in a separate plane (mx-llama.cpp's two-plane idea) with k-major staging. Never power-of-two strides at any granularity. Grid tables in LDS (8 KB IQ2_S). Keep the block at 512 threads and 2 waves/SIMD.

### Gaps
- No hardware measurement of LDS conflict rates or LDS-vs-VALU boundedness for the IQ MMQ kernels on MI50. The 73% LDS figure is arithmetic from static counts and the nominal 128 B/clk.
- `ds_read2_b32` throughput was not in the local microbenchmarks.
- SGPR-operand dp4a, MUBUF LDS-direct loads and `v_mul_lo_u32` rate on gfx906 were not checked against the Vega 7nm ISA manual in this session.
- No published software-pipelined IQ-format GEMM for GCN was found. The fork pipelining work is Q8_0/MXFP4-only and has no published per-kernel numbers.
