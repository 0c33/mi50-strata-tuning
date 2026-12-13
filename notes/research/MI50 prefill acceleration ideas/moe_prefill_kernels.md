# MoE prefill kernels for small, uneven per-expert batches: grouped GEMM, padding, device-side grouping, expert streaming (mapped to 2x MI50 / gfx906)

Tags used below: **[EXACT]** = same math as the per-expert baseline (and bitwise-identical unless noted). **[EXACT-math]** = same math, but the float summation order changes, so results can differ in the last bits. **[LOSSY]** = changes routing or the computed values. "Local source" means code or git history read on this box (llama.cpp fork at `/root/strata-ab/src/Avalon`, whose history includes upstream llama.cpp commits). Target numbers in the Inferences are my own estimates. They assume ~3.44 bpw (IQ3_S-like) experts, ~12 GB/s effective pinned H2D per PCIe 3.0 x16 link, and a 1.0 GHz int8 dot4 peak of 60 CU x 64 lanes x 8 ops = ~30.7 TOPS (so the reported 15% is ~4.6 TOPS). None of these assumptions was measured in this session.

## Q1. Grouped GEMM designs for many small, uneven expert batches (MegaBlocks, ScatterMoE, SonicMoE, vLLM fused_moe, DeepGEMM/FlashInfer, TensorRT-LLM, Tutel, llama.cpp MMQ-ids): padding, load balance, launch count, efficiency at ~100-300 tokens/expert

### Takeaway
The designs differ mostly in what they do with each expert's last partial tile. Some pad the data and materialize it (MegaBlocks copies; DeepGEMM requires every expert segment padded to the M block, 128). Some pad only the index list and mask the loads (vLLM fused_moe, ScatterMoE, SonicMoE, llama.cpp MMQ-ids). SonicMoE's token rounding changes the routing instead, which is lossy. All of them replace "one launch per expert" with one launch over a flat list of (expert, M-tile, N-tile) work items. Published efficiency numbers at exactly 100-300 tokens/expert are scarce. The best evidence (SonicMoE) shows padding waste and IO growing about linearly with sparsity, with quality-safe tile tricks only once there are at least 2 tiles of tokens per expert.

### Cited Findings
- **MegaBlocks [EXACT; materialized padding]:** MoE is reformulated as block-sparse operations so that no tokens are dropped and `capacity_factor` goes away. It is up to 40% faster than Tutel's best capacity-factor configuration and up to 2.4x faster than dense Megatron-LM training. A `megablocks[gg]` grouped-GEMM backend (`mlp_impl=grouped`) is recommended on Hopper. The repository is now archived. — [MegaBlocks README](https://github.com/databricks/megablocks); [arXiv 2211.15841](https://arxiv.org/abs/2211.15841)
- MegaBlocks' separate gather and scatter kernels cost "a total IO cost of 8TKd bytes", which SonicMoE calls a potential bottleneck for fine-grained MoEs. — [SonicMoE, arXiv 2512.14080](https://arxiv.org/html/2512.14080v1)
- **ScatterMoE [EXACT; index-only padding]:** The `scatter2scatter` Triton kernel fuses the grouped GEMM with scattered reads and writes. Tokens are sorted by expert and "pad the indices instead", so the padded array is never materialized in HBM (MegaBlocks does materialize it). Measured: +38.1% training throughput over Sparse MegaBlocks (1.5B Mixtral-style model, 8x A100). Memory is 66.2% (training) and 53.6% (inference) of MegaBlocks'. Mixture-of-Attention inference with k=8 is 24.0% faster. ScatterMoE's relative advantage grows with granularity (more, smaller experts), which the authors attribute to MegaBlocks' padding growing as experts shrink. — [ScatterMoE, arXiv 2403.08245v2](https://arxiv.org/html/2403.08245v2)
- **SonicMoE [EXACT kernels + optional LOSSY token rounding]:**
  - Gathers are fused into the GEMM's HBM-to-SMEM load (cp.async), so gathered inputs are never materialized. Forward uses a varlen-M grouped GEMM.
  - It reports "DeepGEMM assumes the inputs are already contiguously packed and padded to multiples of 128."
  - Speed: 1.86x compute throughput vs ScatterMoE BF16 on Hopper for a fine-grained 7B MoE. For sparse, fine-grained Qwen3-Next-style configs: +61% over ScatterMoE and +92% over MoMoE forward. Its down-proj runs 10.0% higher TFLOPS than DeepGEMM on average.
  - Fusing the gather changes grouped-GEMM TFLOPS by 6.3% (gather on M) and 8.5% (gather on K) on average.
  - — [SonicMoE](https://arxiv.org/html/2512.14080v1)
- **SonicMoE arithmetic-intensity model:** forward intensity is 3 / ((2+2G)/d + 3/(T·ρ)) with G = d/n and ρ = K/E. Higher granularity and sparsity "push MoE training towards the memory-bound regime". Wasted padding FLOPs "roughly linearly increase with the MoE sparsity". — [SonicMoE](https://arxiv.org/html/2512.14080v1)
- **SonicMoE token rounding (TR) [LOSSY]:** TR changes the token-to-expert assignment so each expert's count is a multiple of M_tile (default: round to the nearest multiple). The deviation is bounded by one tile per expert. Speedups:
  - Qwen3-Next-80B-A3B (K/E = 10/512, the same routing ratio as the target): +19.6% forward, +7.9% backward.
  - 128 experts (K/E = 1/64): +16.5% forward, +9.4% end-to-end.
  - Quality: TR "preserves its trained MoE quality when T̄e/Mtile ≥ 2", with "noticeable degradation" at T̄e/M_tile = 1.
  - Experiments use M_tile = 128.
  - — [SonicMoE](https://arxiv.org/html/2512.14080v1)
- **vLLM fused_moe (Triton) [EXACT; index-only padding]:**
  - `moe_align_block_size` (a custom op, `ops.moe_align_block_size`) pads each expert's token count to a multiple of `block_size`. It produces `sorted_token_ids` (padding slots hold a sentinel index), `expert_ids` (one per block) and `num_tokens_post_padded`.
  - The worst-case buffer is `topk_ids.numel() + num_experts * (block_size - 1)`.
  - — [vLLM moe_align_block_size.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)
- **vLLM `fused_moe_kernel` internals:**
  - A rows are gathered via `offs_token // top_k`. Padding is masked with `offs_token < num_valid_tokens`.
  - Programs with `pid_m * BLOCK_SIZE_M >= num_tokens_post_padded` return immediately, so the grid can be sized to the worst case without a host readback.
  - `MUL_ROUTED_WEIGHT` multiplies router weights into the fp32 accumulator in the epilogue.
  - Tuned configs are looked up by the nearest M. A "naive" per-token block assignment is used when `num_tokens * top_k * 4 <= num_experts`.
  - — [vLLM fused_moe docs/source](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/fused_moe/)
- **DeepGEMM [EXACT; materialized padding]:** The contiguous layout groups only the M axis (N and K fixed). Each expert segment must be aligned to the GEMM M block (`get_mk_alignment_for_contiguous_layout()`). The masked layout exists for CUDA-graph decode "when the CPU does not know how many tokens each expert receives": the kernel computes only the valid part given a mask. Input transposition and FP8 casting are left to the user. — [DeepGEMM README](https://github.com/deepseek-ai/DeepGEMM)
- **Persistent Triton grouped GEMM (PyTorch) [EXACT]:**
  - Grid = number of SMs (132 on H100). Each program loops over tiles and builds a per-expert TMA descriptor on the device.
  - Speedups: up to 2.62x over a per-expert PyTorch loop (1.42-2.62x end-to-end tokens/s, DeepSeekV3-16B, 8x H100), and up to 1.50x over a baseline Triton grouped GEMM.
  - — [PyTorch blog](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
- **FlashDMoE (single persistent MoE kernel) [likely LOSSY in its evaluated config]:**
  - Tiles are statically 128x64. Token buffers are sized by expert capacity C, with slots aligned to 128 rows. The evaluation uses top-2 routing with capacity factor 1.0; the text does not say how tokens over capacity are handled.
  - SM utilization averages 93.17%, vs 9.67-59.11% for the baselines. Caveat: FlashDMoE ran in FP32 while the baselines ran in FP16.
  - — [FlashDMoE arXiv 2506.04667v3](https://arxiv.org/html/2506.04667v3)
- **Tutel:** The adaptive parallelism and pipelining stack ("Flex") switches at zero runtime cost. Measured: single MoE layer 4.96x faster (16 A100s) and 5.75x faster (2,048 A100s) than the prior state of the art; end-to-end SwinV2-MoE 1.55x (training) and 2.11x (inference) vs Fairseq. — [Tutel arXiv 2206.03382](https://arxiv.org/abs/2206.03382)
- **llama.cpp MMQ with ids (the code Strata calls) [EXACT; index-only padding]:**
  - The MoE kernel reads per-expert column ranges from `expert_bounds[e]..expert_bounds[e+1]` and loads `ids_dst` into shared memory, so one launch covers all experts.
  - Since PR #15525, the helper that builds `ids_src1`, `ids_dst` and `expert_bounds` runs on the device. Before, it ran on the host and needed a synchronization.
  - — local source: `/root/strata-ab/src/Avalon/ggml/src/ggml-cuda/mmq.cuh` (lines ~1040-1066) and `mmid.cu`; [llama.cpp PR #15525](https://github.com/ggml-org/llama.cpp/pull/15525)
- **llama.cpp PR #15525 measurements (t/s, pp512):**
  - Small physical batches: P40 deepseek2-16B Q4_0 at ub=8 went 114.87 -> 178.14 (1.55x). RX 6800 at ub=8 went 93.89 -> 164.02 (1.75x). 3x P40 GLM-4.5-Air-class at ub=8 went 30.99 -> 90.81 (2.93x).
  - CDNA gpt-oss-20B: ub=64 went 435.87 -> 591.27 (1.36x), but ub=256 (1229.95 -> 1229.05) and ub=512 (1930.04 -> 1928.51) were unchanged.
  - The PR also "sets a tighter bound for the maximum number of columns" for tile selection, so not all of the gain is from removing the sync.
  - It packs token position and expert slot into 22/10 bits to halve shared memory.
  - — [llama.cpp PR #15525](https://github.com/ggml-org/llama.cpp/pull/15525)
- **Real routing is very uneven:** on Qwen3-30B-A3B prefill, expert-load imbalance reaches 16.15x (max/min tokens per expert) across 48 layers. MFU rises with chunked-prefill size and sequence length "because larger token batches improve GEMM geometry". — [MoE-Prefill arXiv 2605.02960v2](https://arxiv.org/html/2605.02960v2)

### Inferences
- **How the MMQ tile maps onto gfx906.** In this llama.cpp tree, the GCN MMQ configs use 256-512 threads (4-8 wave64), occupancy 2, I = 64 or 128 weight rows per tile, and J (token columns) in {8, 16, 24, 32, 40, 48, 64} for most types (Q8_0 up to 112), with `stream_k = false` (local source: `/root/strata-ab/src/Avalon/ggml/src/ggml-cuda/mmq-config-gcn.cuh`).
  - MMQ therefore already has the "swap-AB" orientation: the wide weight dimension is on I, and the narrow, uneven token dimension is on J.
  - At 160 tokens/expert with J=64, an expert uses 3 column tiles = 192 columns, so 32 columns (~17%) are padding.
  - Experts with few tokens are much worse: 10 tokens in a J=64 tile is 84% waste. With skewed routing (16x max/min, as above), expected padding is plausibly 15-25% of the MMQ work at J=64. This is my estimate, not measured.
- **Where the 15% of peak may come from.** If Strata issues one MMQ launch per expert group, a gate or up GEMM (N=640, I=64) at 160 tokens has 10 x 3 = 30 workgroups. The MI50 has 60 CUs x occupancy 2 = 120 slots, so each launch fills about 25% of the GPU unless launches overlap.
  - Down-proj (N=2560) gives 120 workgroups, about one wave, with a tail.
  - Launch count per chunk would be about 512 experts x 2-3 GEMMs x number of MoE layers. A single grouped launch per GEMM type per layer (MMQ-ids style, grid z = experts, early exit for empty tiles) removes both the under-fill and most of the launch count. **[EXACT]**
  - This is likely a bigger lever than padding. Confirm how Strata launches today.
- **SonicMoE's model applied to the target** (d=2560, n=640 so G=4; ρ = 10/512; T=8192): AI = 3 / (10/2560 + 3/160), about 132 FLOP/byte for BF16 weights. With ~3.4-bit weights the weight term shrinks further.
  - The MI50 int8 ridge point is about 30.7 TOPS / 1 TB/s, roughly 31 ops/byte. So the expert GEMMs are compute-bound from HBM at 8192-token chunks.
  - The 15%-of-peak problem is therefore in-kernel issue efficiency (dp4a issue rate, LDS traffic, IQ codebook dequant cost) plus tile and launch quantization, not HBM bandwidth.
- **Token rounding** gave +19.6% forward on a 10/512 model in SonicMoE. It is excluded here because it is lossy. Its quality claims are for models trained with TR at T̄e/M_tile ≥ 2; applying it at inference to a model trained with standard top-K routing was not evaluated in what I read.
- **DeepGEMM-style 128-row padding would be a poor fit:** at 160 tokens/expert it pads to 256 (60% extra rows on average). Index-only padding with small J (vLLM/ScatterMoE/MMQ style) is the right family for gfx906.

### Gaps
- **TensorRT-LLM:** I could not retrieve primary documentation or source for the MoE path (permute/expand kernel, finalize/unpermute, CUTLASS grouped GEMM) in this session. The kernel names could not be confirmed.
- **FlashInfer grouped/fused MoE:** not covered from a primary source.
- **MegaBlocks block size and "% of cuBLAS":** neither appears on the abstract page or the README I read, so both are unverified.
- **Tutel's dynamic capacity factor:** whether it is lossless (capacity raised to the max load) was not verifiable from the abstract.
- **Efficiency at 100-300 tokens/expert:** no source gives absolute TFLOPS or % of peak at this range. SonicMoE's sparse-regime results are the closest. vLLM's tuned BLOCK_SIZE_M per M was not visible on the fetched page.

## Q2. Lossless padding reduction: packing leftover rows across experts, variable tile sizes per expert, stream-K / split-K, persistent schedulers with work queues

### Takeaway
The proven lossless padding fixes are: index-only padding (never materialize the padding), a small pool of residual-tile shapes per expert (the TMA-adaptive grouped GEMM uses log2(block_M) residual shapes), and choosing the token-tile width from the typical per-expert count. Packing rows of different experts into one tile is not used in any source I found: a tile multiplies by a single weight matrix. Stream-K and persistent schedulers fix wave quantization and imbalance when there are few tiles. Once all experts are in one grouped launch with thousands of equal-cost tiles, the hardware dispatcher already balances well, and stream-K on GCN is disabled in llama.cpp anyway.

### Cited Findings
- **Index-only padding [EXACT]:** ScatterMoE pads indices, not data. Tiles are loaded into SRAM through the padded index list, so no padded copy exists in HBM. — [ScatterMoE](https://arxiv.org/html/2403.08245v2)
- **Residual-tile pool [EXACT]:** The TMA-adaptive FP8 grouped GEMM (ICML 2025) removes per-group padding to 128 by precomputing a pool of log2(block_M) TMA descriptors that "handle every residual row case". Reported: 1.7-20.4% speedup and up to 23.8% memory reduction vs padding plus a state-of-the-art FP8 grouped GEMM, numerically equivalent on valid data. Source caveat: these numbers come from the abstract via a search summary and were not checked against the full text. A related repo still requires K padded to 128. — [arXiv 2508.16584](https://arxiv.org/abs/2508.16584)
- **Tile width from typical expert width [EXACT]:**
  - llama.cpp PR #15525 bounds the column count the tile selector optimizes for more tightly, which "reduces waste at small batch sizes". — [llama.cpp PR #15525](https://github.com/ggml-org/llama.cpp/pull/15525)
  - Later upstream commits do the same per architecture: "CUDA: size routed MoE MMQ N-tiles from typical expert width on RDNA3 (#28552)" (picks the MMQ tile against an `ncols_opt` set on the host) and "HIP: broaden MoE ncols_opt tile heuristic on RDNA3.5 (#28935)". — local source: git log of `/root/strata-ab/src/Avalon` (commits d4abd573f, fccf7166f); upstream PR pages not fetched
- **Stream-K [EXACT-math]:** Stream-K gives each processor an even share of the total inner-loop (K) iterations instead of whole output tiles. Across 32,824 GEMM shapes it shows peak speedups of up to 14x and 6.7x, using a single tile size per precision instead of library kernel-selection heuristics. — [Stream-K arXiv 2301.03598](https://arxiv.org/abs/2301.03598)
- **Stream-K in llama.cpp MMQ:**
  - MMQ has a stream-K path with a fixup kernel. The grid is `min(nsm, nwork)` work units, except on NVIDIA when tile efficiency is ≥ 90%, where it uses one block per tile. — local source: `/root/strata-ab/src/Avalon/ggml/src/ggml-cuda/mmq.cuh` lines ~1479-1511
  - On AMD, stream-K is enabled only for CDNA3: "The code path and stream-k is only enabled on CDNA3 for now as it fails to outperform blas in all cases on the other devices". The same change improved most quant formats on GCN (q4_0/q4_1 regressed slightly). — local git commit 66906cd82 / [llama.cpp PR #14624](https://github.com/ggml-org/llama.cpp/pull/14624)
  - The GCN configs in this tree have `stream_k=false`. — local source: `mmq-config-gcn.cuh`
- **CUTLASS grouped-GEMM scheduler (persistent "problem visitor") [EXACT]:**
  - Blocks take tiles round-robin (start at `blockIdx.x`, advance by `gridDim.x`).
  - `kDeviceOnly` (the default): each warp lane loads one problem's size and computes its tile count, and a warp-wide prefix sum finds which problem owns a tile.
  - `kHostPrecompute`: the host builds per-block `(problem_idx, starting_tile)` arrays. It is useful when host work overlaps the previous layer, and matters most for low-intensity problems.
  - Sorting problems by descending K improved runtime by ~30% on GA100.
  - — [CUTLASS grouped scheduler docs](https://docs.nvidia.com/cutlass/4.4.1/media/docs/cpp/grouped_scheduler.html)
- **Persistent kernel with a work queue:** FlashDMoE uses N-1 "processor" blocks and one "OS" block (3 subscriber warps decode tasks, 1 scheduler warp). Task descriptors are typed GEMM0/GEMM1/Combine per tile. The scheduler keeps a circular ready queue of processor IDs, and finishing GEMM0 on a tile triggers GEMM1 for that tile. Result: 93.17% average SM utilization. — [FlashDMoE](https://arxiv.org/html/2506.04667v3)
- **Persistent grouped GEMM:** a grid of #SMs avoids wave quantization ("output tiles not evenly divisible by the number of SMs") and launch overhead; up to 1.50x over the non-persistent Triton baseline. — [PyTorch blog](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
- **Lossy alternative for contrast:** SonicMoE token rounding bounds the deviation by one tile per expert but changes routing. — [SonicMoE](https://arxiv.org/html/2512.14080v1)

### Inferences
- **Two-class tiles (gfx906 analog of the residual-tile pool) [EXACT].** For each expert, emit floor(n_e/64) full J=64 column tiles plus one remainder tile with J_r = roundup(n_e mod 64, 8).
  - Implement it as two launches over all experts (one bulk J=64 MMQ, one small-J MMQ over the remainders), or as one kernel templated on several J values that dispatches per work item.
  - This caps padding at ≤ 7 columns per expert: about 512 x 3.5 = ~1.8k of ~82k rows, or ~2%. Today the expected waste is ~17% or more at J=64.
  - The remainder tiles reuse the weight tile less, but they are only one per expert.
  - The upside of padding work alone is about 1.1-1.25x on the expert GEMMs. That is less than the launch/under-fill fix in Q1.
- **No cross-expert row packing.** Packing rows of experts A and B into one MMQ tile would need two different weight tiles in LDS, which defeats the tile reuse. The remainder-tile approach gets the same benefit without that cost. No source shows cross-expert packing as a win.
- **Stream-K on gfx906 is low priority once grouped.** A grouped launch at 8192 tokens has, for gate+up, about 512 x 10 row tiles x ~3 column tiles = ~15k equal-cost tiles over 120 workgroup slots, about 128 waves, so the tail is under 1%.
  - Stream-K or split-K only helps per-expert launches or very small chunks.
  - Splitting K (2560 or 640) also changes the float accumulation order of the scale-multiplied int32 partial sums: [EXACT-math], not bitwise.
- **Persistent workgroups on ROCm.** A persistent grid of 60 x 2 workgroups that pulls tiles from a device-built flat list, via an atomic counter or a static stride, avoids dispatching thousands of early-exit workgroups when the grid is sized for the worst case. It also lets the kernel order tiles expert-major (Q5).
  - On gfx906, the atomic is a global integer `atomicAdd`, which is fine for a work counter.

### Gaps
- No source measures padding-reduction schemes on AMD GCN, or for dp4a-based (no matrix core) integer kernels specifically.
- I did not find a published "variable tile size per expert" kernel for MoE other than the TMA-adaptive residual-descriptor pool and the llama.cpp N-tile heuristics.
- Measured stream-K results for MoE grouped GEMM (as opposed to dense GEMM) were not found.

## Q3. Device-side routing/grouping (histogram + prefix sum + scatter on the GPU) to remove the per-layer host sync; fusing the permutation with q8 activation quantization and the combine with the weighted sum

### Takeaway
Device-side grouping is standard (vLLM `moe_align_block_size`, the Megatron Core permute kernels, the llama.cpp `mm_ids_helper` since 2025-08). It uses per-expert counts, a prefix sum, and a scatter of indices, with the GEMM grid sized for the worst case and empty tiles exiting early.

At prefill-sized batches, removing the sync gave little by itself (llama.cpp on CDNA: 1.00x at ubatch 256/512). Its value is enabling a single grouped launch, graph capture and overlap.

The biggest measured fusion win is quantizing each token once instead of once per routed expert. llama.cpp measured a 61% cut in activation-quant time at an 8192-token prefill, bit-identical to the old path. The combine is best done as router-weight multiply in the down-proj epilogue plus a separate gather-sum. SonicMoE avoids scatter in the epilogue; gfx906 also lacks native global fp32 atomics (to verify).

### Cited Findings
- **llama.cpp device-side MoE helper [EXACT]:** "moves the helper code for the MoE MMQ kernel from host code to device code", which "eliminates the need for synchronization". Speedups are largest at small physical batches (1.36-2.93x at ub 8-64) and absent at ub 256-512 on CDNA (Q1 has the numbers). — [llama.cpp PR #15525](https://github.com/ggml-org/llama.cpp/pull/15525)
- **Design of that helper in this tree [EXACT]:**
  - One block per expert. Each warp scans a contiguous slice of tokens into its own part of shared memory, and the slices are then written in order (equivalent to one warp scanning all tokens).
  - At 4 bytes per token, the store fits ~16k tokens in RDNA3 shared memory. Above that, a "direct" mode scans twice (count, then write).
  - Token index and expert slot are packed into 22/10 bits.
  - `ids_src1` can hold the inverse map (token slot -> compact row) "for quant dedup".
  - — local source: `/root/strata-ab/src/Avalon/ggml/src/ggml-cuda/mmid.cu` (comment lines 4-34, 183)
- **vLLM [EXACT]:** `moe_align_block_size` runs as a GPU custom op producing `sorted_token_ids`, `expert_ids` and `num_tokens_post_padded`. Experts not on the rank can be marked -1 or skipped (`expert_map`, `ignore_invalid_experts`). The GEMM grid is sized from the padded upper bound and blocks past `num_tokens_post_padded` return early, so no host readback is needed. — [vLLM moe_align_block_size.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py); [vLLM fused_moe](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/fused_moe/)
- **Megatron Core inference permute kernels:**
  - `permute_and_quantize_mxfp8` does token counting, offset computation, permutation and MXFP8 quantization (with swizzled scales) in a single kernel launch. **[EXACT** w.r.t. quantizing after the permute]
  - `compute_local_tokens_per_expert` and `_prefix_sum_kernel` produce the grouped-GEMM offsets on the device. Kernels launch a fixed grid sized to the maximum, with `valid_tokens` gating the work, for CUDA-graph compatibility. A persistent-grid counting variant launches `num_sms` CTAs.
  - Alignment defaults to 1 for plain permute and 128 for MXFP8. Padding rows are marked -1.
  - `unpermute_tokens` applies routing probabilities and accumulates the top-k contributions with fp32 atomic adds. **[EXACT-math]**: atomics make the order nondeterministic.
  - — [Megatron Core moe.permute docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.inference.moe.permute.html)
- **llama.cpp "dedup MoE gate/up activation quantization" [EXACT, bit-identical]:**
  - The gate/up src1 activation is broadcast across a token's routed experts, so the MMQ path "re-quantized each token's activation n_expert_used times". The new path quantizes each unique token once and writes the quantized block straight to all n_expert_used slots, using an inverse token -> compact-row map.
  - RTX 5090, Qwen3.6-35B-A3B-NVFP4, prefill at 8192 tokens: activation-quant GPU-busy time fell 61% (78.2 -> 30.4 ms) with the fused quantize+scatter, vs 33% (78.2 -> 52.8 ms) for a two-kernel quantize-then-gather. Verified bit-identical with test-backend-ops MUL_MAT_ID (790/790).
  - The commit covers fp4 src0 types (NVFP4/MXFP4).
  - — local git commit 5839ba352, upstream "#25441" per its title; [llama.cpp PR #25441](https://github.com/ggml-org/llama.cpp/pull/25441) (PR page not fetched; the commit message was read from local history)
- **Gather fused into the GEMM load [EXACT]:** SonicMoE fuses the gather into the HBM-to-SMEM load. Only indices are fetched synchronously, with prefetching and cooperative fetching among producer warps. Fusing changes grouped-GEMM TFLOPS by 6.3% (M) / 8.5% (K) on average. — [SonicMoE](https://arxiv.org/html/2512.14080v1)
- **Combine:**
  - SonicMoE uses a separate gather-and-sum aggregation kernel rather than fusing the scatter into the GEMM epilogue, "because synchronous st.global blocks the next MMA tile". The aggregation reaches 2.92x ScatterMoE's bandwidth and 0.98x of a Triton upper bound (2.85+ TB/s, 85%+ of peak). Its dS computation adds 0 extra HBM bytes, vs 2TKd for the alternative. — [SonicMoE](https://arxiv.org/html/2512.14080v1)
  - vLLM multiplies router weights into the accumulator in fp32 before the output cast (`MUL_ROUTED_WEIGHT`). — [vLLM fused_moe](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/fused_moe/)
- **Combine the final reduction with later work:** vLLM's docs reportedly describe a TRTLLM-Gen path with `do_finalize=False` that returns the permuted output, routing weights and permute map, so the top-k reduction can be fused with later work. Caveat: this is from a search-result summary; the page was not fetched. — [vLLM moe_output docs](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/moe_output/)
- **FP8-Flow-MoE (training) [EXACT-math dataflow]:** a casting-free FP8 dataflow with fused FP8 operators cuts explicit cast operations "from 12 to 2". Reported: up to 21% higher throughput and 16.5 GB less memory per GPU on a 671B MoE. — [FP8-Flow-MoE arXiv 2511.02302](https://arxiv.org/abs/2511.02302)
- **Graph-friendly layout when counts are unknown on the host:** DeepGEMM's masked layout. — [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
- **CUTLASS** recommends device-only scheduling "when a previous device kernel sets the kernel parameters", since host precompute adds host-device traffic. — [CUTLASS grouped scheduler](https://docs.nvidia.com/cutlass/4.4.1/media/docs/cpp/grouped_scheduler.html)

### Inferences
- **What removing the host sync buys at 8192-token chunks.** The expert GEMMs take on the order of 100+ ms per layer per chunk on one MI50 at ~4.6 TOPS effective. A sub-millisecond host round trip per MoE layer is then only a few percent of MoE time (consistent with llama.cpp's 1.00x at ub 256/512).
  - The real wins are structural. One grouped launch per GEMM type replaces many per-expert launches.
  - The host thread becomes free to drive PCIe expert streaming (Q4).
  - Graph capture of the whole layer becomes possible. SeqMoE also stresses "synchronization-free orchestration" for graph capture (Q4).
- **Porting the device helper to gfx906.** The `mm_ids_helper` design fits 64 KB LDS: 8192 tokens x 4 B = 32 KB per expert block in the shared store. One block per expert (512 blocks) fills the 60 CUs.
  - Size the MMQ grid for the worst case, `ceil((T·k + E·(J-1))/J)` column tiles, and let empty tiles exit early (vLLM pattern). That avoids reading counts back.
  - **[EXACT]**: same tiles and K order as today.
- **Fuse the gather with the q8_1 quantization [EXACT, bitwise].** Quantize each token's 2560-wide activation once to the MMQ q8_1 layout, then write it to its 10 expert-sorted slots, or keep one copy and gather through `ids` in the MMQ y-tile load. MMQ already stages `ids_dst` in shared memory, and the 2560-byte int8 token rows are long enough for coalesced gathers.
  - The llama.cpp dedup above is fp4-only. Extending it to q8_1 for gfx906 cuts the gate/up activation-quant work by up to ~90% (10 copies -> 1).
  - Also share one quantized activation between gate and up, which have the same input.
- **Combine on gfx906.**
  - Fold the router weight into the down-proj MMQ epilogue (vLLM-style). This is [EXACT-math]: it changes the rounding order versus multiplying after.
  - Then run a deterministic gather-sum: per token, read its 10 slot rows through the inverse map. That is about 8192 x 10 x 2560 x 4 B = ~0.84 GB per layer in fp32, roughly 1 ms at HBM2 speeds, small next to ~100+ ms of GEMMs.
  - Avoid fp32 global atomics. My understanding is that gfx906 has no native global fp32 atomic add (CAS loops); verify on the ISA.
  - Writing per-slot outputs in fp16 would halve combine traffic but is **[LOSSY]** (small rounding).
  - The shared expert can join the same combine pass, or run as "expert 513" with all tokens in the same grouped launch. **[EXACT]**

### Gaps
- No measured numbers on AMD (gfx906 or any GCN) for device-side MoE grouping, fused permute+quant, or the combine.
- I did not confirm whether the q8_1 (non-fp4) MMQ path in this tree already dedups activation quantization. The `mmid.cu` comment mentions "quant dedup", but the PR text says fp4.
- The gfx906 global fp32 atomic capability was not verified from an ISA document in this session.
- The SGLang / TensorRT-LLM fused permute+quant kernels and their numbers were not retrieved.

## Q4. Overlapping expert-weight streaming (PCIe) with compute at sub-layer granularity when only part of the experts fit in VRAM (stream-loading prefill, MoE-Prefill, SeqMoE, KTransformers, MoE-Lightning, Fiddler, MoE-Gen, llama.cpp)

### Takeaway
For prefill, the systems that win stream weights to the GPU and overlap the copy with compute at module or expert granularity, sizing the batch so compute per layer covers the transfer.
- Stream-loading prefill (SLP) uses a per-expert ring buffer, 3 threads and 3 streams with ON/OFF events.
- MoE-Prefill prefetches a sliding window of layers over H2D, with a startup "saturation threshold" T = t_EP x F_GPU x γ.
- llama.cpp copies only the experts actually used.

CPU-compute designs (KTransformers, Fiddler) fit hosts with a strong CPU. Fiddler itself says CPU compute becomes impractical for long prefill. SeqMoE's 45%-residency result (80% of full-load) is decode-oriented prediction. At prefill, nearly every expert is hit, so prediction matters little and total bytes streamed per layer per batch is what counts.

### Cited Findings
- **Stream-loading prefill (SLP) [EXACT]:**
  - Weights (the attention module and each expert module) are staged from host DRAM into GPU memory by a loader thread. A model thread waits on per-module ON events and sets OFF events. An unloader frees or reuses ring-buffer slots; nothing is copied back, since the host copy is authoritative.
  - A fixed ~1 GB budget covers the non-ring tensors.
  - The expert ring buffer is shared across layers. Its length equals one layer's expert count for short, transfer-bound prompts, and drops to 2 (ping-pong) beyond a ~50K-token turning point where prefill becomes compute-bound. It is 11.3-16.9 GB for DeepSeek-V3 and Kimi-K2.
  - Results on 2x RTX 5090 over PCIe 5.0 x16: up to ~1,200 tokens/s; TTFT under 30 s for 4K-32K prompts; at 4K tokens "weight transfer dominates".
  - DSLP (context parallelism + SmallEP across 2 GPUs) reaches 1.64x SLP (>1,800 tokens/s). SmallEP all-gathers tokens, then gates and sorts locally, for ~50% less MoE communication and 18% lower layer latency than standard EP.
  - — [arXiv 2606.10493](https://arxiv.org/html/2606.10493)
- **MoE-Prefill / AsyncEP [EXACT]:**
  - It "gathers experts by weight rather than routing by activation". Each GPU runs the current MoE layer locally while a background D2D AllGather assembles the next layer's experts (per-layer granularity).
  - With offloading, the full expert set lives in pinned CPU memory and a second channel prefetches over H2D PCIe for layers further ahead (a sliding window of k layers).
  - The frontend enforces the threshold T = t_EP x F_GPU x γ (γ ≈ 1.2): per-batch compute must cover the slowest per-layer expert transfer.
  - Results: 1.35-1.37x end-to-end over the strongest vLLM strategy, up to 1.59x on long context, 29.8-36.2% per-GPU MFU. It runs on 1-2 GPUs at 32.0-36.2% MFU, where baselines need at least 4 GPUs.
  - — [MoE-Prefill arXiv 2605.02960v2](https://arxiv.org/html/2605.02960v2)
- **llama.cpp "copy only the used experts when offloading prompt processing" [EXACT]:**
  - With experts in host memory and a large batch offloaded to the GPU, only experts with routed tokens are copied, each with its own async copy. To keep MMQ's padding valid, the copy includes up to 512 bytes of the following expert.
  - pp2048 t/s: gpt-oss-120B 22.37 -> 59.09 (2.64x) at ub=128, 345.01 -> 483.99 (1.40x) at ub=2048. gpt-oss-20B 1629.92 -> 2089.53 (1.28x) at ub=2048.
  - Expert usage: about 50-95 of 128 experts per layer at batch 512, and 99-128 of 128 at batch 2048.
  - — [llama.cpp PR #15346](https://github.com/ggml-org/llama.cpp/pull/15346)
- **Experts read in place in this tree [EXACT]:** this llama.cpp fork adds an `x_experts` pointer table to MMQ ("MUL_MAT_ID, a prefill reading experts in place: each expert at its own address"). Commit 6f9964d23: "prefill reads the experts the cache holds in place, copies only the others". This lets one grouped launch read resident experts where they sit and streamed experts from a staging buffer. — local source: `/root/strata-ab/src/Avalon/ggml/src/ggml-cuda/mmq.cuh` lines ~1082-1084, 1423; local git log
- **Fiddler [EXACT math; CPU path uses different kernels]:**
  - Per expert per layer: use the GPU if the expert is resident; else copy the weights and run on the GPU if cpu_lat(s) > gpu_lat + trans_lat (s = tokens routed to that expert); else run on the CPU. GPU latency is modeled as constant and CPU latency as linear in s.
  - "Weight transfer takes about 2-5 times longer than GPU computation".
  - Environment 1 is a Quadro RTX 6000 on PCIe Gen3 x16 with 56/256 experts resident.
  - For long prefill (512-4096 tokens), CPU execution becomes "impractical", so weight copies are preferred. The prefill gain is modest: 1.07x over DeepSpeed-MII, 1.65x over Eliseev & Mazur.
  - Popularity-based placement barely beats random: 25.2% vs 21.9% hit rate in environment 1, 53.0% vs 48.8% in environment 2.
  - — [Fiddler arXiv 2402.07033](https://arxiv.org/html/2402.07033)
- **KTransformers (SOSP '25):** experts are computed on the CPU with AMX kernels (up to 21.3 TFLOPS sustained per Xeon socket, 3.9x PyTorch native), switching between AMX for prefill and AVX-512 for decode. Prefill speedups are 4.62-19.74x over existing systems. Its "Expert Deferral" defers some experts' outputs to later layers. It is **[LOSSY]** (accuracy variation < 0.5%) and a decode-phase gain (up to 1.45x). — [LMSYS blog](https://www.lmsys.org/blog/2025-10-22-KTransformers); [MADSys paper page](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/)
- **MoE-Lightning [EXACT]:** the CGOPipe CPU-GPU-I/O pipeline with paged weights, plus a Hierarchical-Roofline performance model (HRM) to choose policies. Up to 10.3x throughput over offloading baselines for Mixtral 8x7B on a single T4 (16 GB), with 2-3x less CPU memory needed to reach the GPU-memory-bound ceiling. It targets batch throughput. — [MoE-Lightning arXiv 2411.11217](https://arxiv.org/abs/2411.11217)
- **MoE-Gen [EXACT]:** "module-based batching" accumulates tokens in host memory and launches large per-module batches, so fewer repeated host-to-GPU weight transfers are needed. Reported: 8-31x over model-based batching systems (FlexGen, MoE-Lightning, DeepSpeed), and prefill throughput 7.7-11x on DeepSeek-class models. Source caveat: from a search summary of the abstract/HTML. — [MoE-Gen arXiv 2503.09716](https://arxiv.org/html/2503.09716v1)
- **SeqMoE [EXACT]:**
  - It forecasts expert activation as sequence modeling and schedules prefetches as Job Sequencing with Deadlines, with probabilistic-Belady eviction.
  - A "graph-compatible runtime" uses "compute-transparent expert placement and synchronization-free orchestration".
  - At 45% expert residency: 96.97% average hit rate and 80.22% of full-load performance.
  - The abstract does not specify prefill handling or hardware.
  - — [SeqMoE arXiv 2609.12978](https://arxiv.org/abs/2609.12978)

### Inferences
- **Target arithmetic, per expert.** One expert (3 x 2560 x 640 = 4.9M weights) is ~2.1 MB at ~3.44 bpw. One layer's 512 experts are ~1.08 GB, so ~0.59 GB per layer is non-resident at 45% residency. At ~12 GB/s per x16 link that is ~50 ms of transfer per layer per chunk.
- **Target arithmetic, compute.** At 8192 tokens, the layer's expert work is 81,920 pairs x 9.83 MFLOP = ~805 GOP. That is ~175 ms at today's ~4.6 TOPS, or ~65 ms at 40% of the 1 GHz int8 peak.
- **Conclusion from those numbers.** At today's kernel speed, streaming is ~30% of expert compute and can be fully hidden with expert-granular double-buffering. Prefetching the next layer's experts during attention and the shared expert widens the window further.
  - Streaming becomes the bottleneck once the expert GEMM passes roughly 50% of peak at 8192-token chunks (break-even ≈ 160 tokens/expert at ~16 TOPS).
  - Kernel speedups beyond ~3x will need bigger MoE batches (Q5) to stay hidden.
- **Applying the MoE-Prefill threshold to the target.** T = t_EP x F x γ with t_EP ≈ 50 ms, F = effective expert-GEMM rate, γ = 1.2 gives the minimum tokens per MoE batch. This is the rule for choosing the MoE chunk size: about 2.5k tokens at today's rate and about 7-8k tokens at 40% of peak.
- **Recommended structure (all [EXACT]):**
  1. A per-GPU pinned-host staging ring of expert slots, in groups of ~32-64 experts (~70-135 MB). Copies run on a dedicated HIP stream, with events per group, as in SLP.
  2. Within a layer, compute the resident experts first while the non-resident groups stream in.
  3. One grouped MMQ launch per GEMM type per group, or per layer, reading weights through an `x_experts`-style pointer table, so resident and staged experts mix without copies.
  4. Skip experts with zero routed tokens. At 8192 tokens almost none are skipped (llama.cpp saw 99-128 of 128 experts used at batch 2048), so this mainly helps short prompts.
  5. Each MI50 streams over its own x16 link (if the platform gives each GPU a full x16 to the CPU). Splitting each layer's experts across both GPUs, SmallEP-style, halves the per-GPU stream volume per layer. A layer split instead keeps the activations local. Choose by which link is the bottleneck.
- **CPU compute for experts (Fiddler/KTransformers) is not attractive here.** The host CPU has no AMX-class matrix engine, and prefill tokens per expert are high, so Fiddler's own rule picks "copy to GPU" for long prefill.
- **Residency choice matters little for prefill throughput.** Nearly every expert is used per 8192-token chunk, so the bytes streamed are almost independent of which 45% is resident; residency mainly matters for decode. SeqMoE- and Fiddler-style placement is a decode optimization.

### Gaps
- Exact effective PCIe 3.0 H2D bandwidth on this platform (pinned, per GPU, both GPUs at once) was not measured. The 12 GB/s figure is an assumption.
- SeqMoE's prefill behavior, hardware, and how it achieves CUDA-graph compatibility were not available from the abstract.
- I could not extract KTransformers' prefill tokens/s or any prompt-length threshold; the PDF could not be parsed here.
- MoE-Gen's exact batching and transfer schedule was not read in full.
- No source evaluates expert streaming on AMD/ROCm (HIP streams, pinned memory, PCIe 3.0) specifically.

## Q5. Expert-order scheduling for cache/L2 reuse and for minimizing PCIe traffic across chunks (larger chunks for MoE layers only, reusing streamed experts across chunks)

### Takeaway
Two lossless levers have published evidence.
- Within a kernel, order tiles expert-major / grouped so that consecutive workgroups reuse the same weight tile in L2. PyTorch measured 1.33x and +60% L2 hit rate.
- Across chunks, stop reloading expert weights once per chunk: either process the MoE layers over the whole prompt (layered prefill, module-based batching), or size the MoE batch so compute covers the transfer.

Chunked prefill's redundant expert reloads add up to 39% memory traffic. Layered prefill cuts TTFT by up to 70%.

### Cited Findings
- **Grouped launch ordering in a persistent grouped GEMM [EXACT]:** holding a band of A rows in cache and traversing column-major lets consecutive CTAs reuse the same B (expert-weight) tile. On (8 groups, m=4096, k=2048, n=7168) this gave a 1.33x speedup and +60% L2 hit rate. — [PyTorch blog](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
- **Ordering problems in a grouped GEMM [EXACT]:** sorting problems by descending K improved runtime ~30% on GA100, though it is "not guaranteed to help". — [CUTLASS grouped scheduler](https://docs.nvidia.com/cutlass/4.4.1/media/docs/cpp/grouped_scheduler.html)
- **Layered prefill [EXACT]:**
  - Chunked prefill's "redundant expert weight loads increase memory traffic by up to 39%".
  - Layered prefill uses transformer layer groups, not token chunks, as the scheduling unit, eliminating "chunk-induced MoE weight reloads".
  - Results: TTFT reduced by up to 70%, end-to-end latency by 41%, per-token energy by up to 22%.
  - — [arXiv 2510.08055](https://arxiv.org/abs/2510.08055)
- **Module-based batching [EXACT]:** larger per-module batches "reduce the need for repeated host-to-GPU transfers". — [MoE-Gen](https://arxiv.org/html/2503.09716v1)
- **Ring sizing by regime:** SLP sizes its expert ring to a full layer when transfer-bound (short prompts, maximum lookahead) and to 2 when compute-bound (>~50K tokens). — [arXiv 2606.10493](https://arxiv.org/html/2606.10493)
- **Bigger batches help both MFU and expert geometry:** MoE-Prefill MFU rises with chunked-prefill size, and its threshold forces per-batch compute to cover expert transfer. — [MoE-Prefill](https://arxiv.org/html/2605.02960v2)
- **Expert usage per batch:** at batch 512 roughly 50-95 of 128 experts per layer were used; at batch 2048 most layers used 99-128 of 128. The traffic saved by skipping unused experts disappears as chunks grow. — [llama.cpp PR #15346](https://github.com/ggml-org/llama.cpp/pull/15346)
- **Static popularity placement is weak:** 25.2% vs 21.9% (random) hit rate, and 53.0% vs 48.8%. — [Fiddler](https://arxiv.org/html/2402.07033)

### Inferences
- **Layer-major MoE over the whole prompt [EXACT]:** for each layer, stream its non-resident experts once and run every chunk's tokens through them before moving to the next layer. Today the experts are streamed once per chunk.
  - Attention is causal, so layer L for chunk c needs only layer-L KV of chunks ≤ c, which is produced in the same layer pass. Attention can stay chunked inside the layer.
  - Extra memory is small: hidden states of 32k tokens x 2560 x 2 B ≈ 168 MB, plus per-chunk MoE scratch.
  - PCIe traffic per prompt drops from (#chunks x ~0.59 GB) to ~0.59 GB per layer.
  - Results stay bitwise identical as long as the expert kernels are batch-invariant: MMQ without stream-K/split-K computes each token column independently, with the same K order.
  - This is the strongest lossless lever once the expert GEMM gets faster than the PCIe stream (Q4).
- **A cheaper middle ground [EXACT]:** keep the attention chunk at 8192 but give the MoE layers a larger batch (16k-32k tokens) by deferring each layer's MoE until 2-4 attention chunks are buffered. This raises tokens per expert to 320-640, which also improves the MMQ tile fill (fewer partial tiles; J=64 waste falls toward ~5-10%), and cuts streaming per token proportionally.
- **Within a grouped launch on gfx906:** order the work items expert-major, then by weight row tile, with that tile's 2-3 column tiles adjacent (grouped launch ordering).
  - One expert's gate+up+down weights (~2.1 MB at ~3.44 bpw) fit in the MI50's L2. I believe it is 4 MB, but that was not verified here. Its column tiles then hit in L2 instead of re-reading HBM.
  - Order the experts resident-first, then in arrival order of the streamed groups (Q4).
  - At ~132 FLOP/B (Q1) these kernels are compute-bound, so the gain from L2 ordering is likely modest (single-digit to ~10%, my estimate). It matters more for the small remainder tiles and for down-proj (K=640, short K loop).
- **Reusing streamed experts across consecutive chunks** is only possible if a layer's non-resident experts stay in VRAM until the next chunk reaches that layer. That needs the ~0.59 GB/layer x number of layers of headroom that does not exist; layer-major order gets the same effect for free.
  - A partial variant: keep the last few layers' streamed groups (or the first few layers') in a spare slot pool so the next chunk starts with a hit. Gains ≈ (pool size / per-chunk stream volume), small.
- **Drop Fiddler/SeqMoE-style residency optimization for prefill.** With almost all experts hit per chunk, residency choice does not change prefill bytes. Prioritize making the resident set contiguous and pre-padded (the 512-byte MMQ tail, as in llama.cpp #15346) so the grouped kernel reads it in place.

### Gaps
- Layered prefill's models, hardware and per-layer traffic numbers were not in the abstract I read. Its 39% traffic figure is for a GPU-resident setup, not PCIe streaming.
- No source quantifies L2 hit-rate effects for MoE grouped GEMMs on AMD GCN (MI50 L2 size and behavior were not verified here).
- No published study measures "MoE-only larger batch" (deferring MoE across attention chunks) as a separate technique; the closest are layered prefill and MoE-Gen module batching.
