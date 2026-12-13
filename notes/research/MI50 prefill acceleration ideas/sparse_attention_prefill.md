# Sparse-attention prefill with a learned per-query top-k selector (DSA "lightning indexer") and block-sparse relatives: kernels, measured numbers, exactness, and mapping to MI50 / gfx906

Conventions used in this file:
- Tags: [EXACT] means the output equals plain sparse attention over the same per-query top-k set, up to floating-point summation order. [LOSSY] means the selection or the output can differ.
- Target model, as given by the user: 12 full-attention layers, 24 query heads, 2 KV heads (GQA 12), head dim 256, an indexer with 4 heads x dim 128, top-2048 per query, and some layers that compress KV 4:1.
- Target GPU, as given by the user: MI50 at about 1.0 GHz. fp16 peak is about 15.4 TFLOP/s through packed FMA or v_dot2_f32_f16, int8 dot4 is about 2x that, and HBM2 is about 1 TB/s.
- Any arithmetic about the target is my own and is labelled as an inference.

## Q1. How DeepSeek V3.2 DSA prefill is implemented: indexer, top-k and sparse attention in FlashMLA, DeepGEMM, TileLang, vLLM, SGLang, TensorRT-LLM and llama.cpp, with tile shapes and layouts

### Takeaway
Every production DSA prefill path has three stages:
1. A GEMM-shaped indexer. Its M dimension is (query tokens x indexer heads), it fuses ReLU, the per-head weight and the sum over heads, and it writes a [q, kv] logits matrix.
2. A separate exact top-k per query row, using radix select with one CTA per row.
3. A gather-based sparse attention kernel. One CTA handles one query token, its M dimension is all query heads that share the single MQA/MLA KV entry (64 to 128 heads), and it walks the 2048 indices in chunks of 64 gathered rows.

The target model has only 12 query heads per KV head and no matrix cores. The FlashMLA tile shape therefore does not carry over directly; the structure and the exact shortcuts do.

### Cited Findings
**DSA algorithm (primary source)**
- Index score: I_{t,s} = Σ_j w_{t,j} · ReLU(q_{t,j} · k_s). ReLU was chosen "for throughput consideration". The indexer "has a small number of heads and can be implemented in FP8". — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- Sparse training selects "2048 key-value tokens for each query token". — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- DSA is built on the MQA mode of MLA, so each latent KV entry is shared by all query heads of a token. Core attention drops from O(L²) to O(Lk), while the indexer stays O(L²) at much lower cost. — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- For short-sequence prefill, DeepSeek implements "a masked MHA mode to simulate DSA", which is more efficient at short context. This is an exact dense-with-mask fallback. — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- Indexer training: a dense warm-up uses a KL loss against head-summed, L1-normalised attention for 1000 steps x 16 x 128K tokens. Sparse training follows, with the indexer input detached. — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- DeepSeek-V4-Flash CSA indexer: H_I = 64 heads, d = 128, compression ratio m = 4, per-query top-k of 512 or 1024. — [StreamIndex](https://arxiv.org/html/2605.02568v1)

**FlashMLA sparse kernels**
- Prefill call `flash_mla_sparse_fwd`. Shapes: q [s_q, h_q, d_qk] bf16; kv [s_kv, h_kv=1, d_qk] bf16; indices [s_q, h_kv, topk] int32. d_v can only be 512.
- Indices that are -1 or ≥ s_kv are ignored. Optional `attn_sink` [h_q] and `topk_length` [s_q] (query i uses only its first topk_length[i] indices).
- There is no batch dimension. A query with no valid index returns zeros with lse = +inf.
- — [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
- Performance:
  - 2025.09.29 release: "up to 640 TFlops during prefilling and 410 TFlops during decoding".
  - Current: sparse prefill "up to 1350 TFlops on B200 with CUDA 13.3", and 410 TFlops (95% of peak) on Ascend 950.
  - Hopper support was removed in the 2026.09.30 release; requirements are now SM100/SM103.
  - There are deep-dive docs for Hopper FP8 sparse decode and Ascend sparse prefill.
  - — [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
- Sparse decode accepts FP8 or FP4 KV only. V4.1 formats: 528 B/token (512 B fp8 e4m3 plus 16 B e8m0 scales, one per 32 values) and 288 B/token for FP4. Decode indices encode page_block x page_size + offset. — [FlashMLA](https://github.com/deepseek-ai/FlashMLA)

**TileLang reference kernels (DeepSeek's)**
- `sparse_mla_fwd.py` defaults: `block_I=64` selected keys per iteration, `num_stages=2`, `threads=256`.
  - Grid is (seq_len x REPLICATE_H, batch, kv_group), so one CTA per query token. It takes 64 heads per CTA when heads > 64, otherwise heads padded up to ≥16.
  - topk must be a multiple of block_I. The causal mask is applied per selected index.
  - The test shape is H=128, DQK=576, DV=512, topk=2048.
  - — [TileLang sparse_mla_fwd.py](https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/sparse_mla_fwd.py)
- The pipelined variant copies FlashMLA's schedule:
  - Consumer warpgroup 0 computes the left half of the 512-wide output and consumer 1 the right half. A producer warpgroup (tx ≥ 256) loads the gathered KV, for 384 threads in total.
  - KV_shared is [num_stages=2, BI, D]. It runs "close to 600 TFlops on H800 SXM".
  - FP8 variant at S=8192, H=128, topk=2048: 25.79 ms with the mma.sync fallback, 14.24 ms with K-major V, and 13.77 ms for the bf16 kernel of the same structure.
  - — [TileLang DSA examples README](https://github.com/tile-ai/tilelang/tree/main/examples/deepseek_v32)
- The FP8 indexer `mqa_attn_return_logits` computes T.gemm, then ReLU, then the head-weighted reduce_sum. It writes a full [seq_len, seq_len_kv] logits matrix, with per-token KV bounds CuSeqLenKS/KE.
  - Defaults: `block_N=256`, `num_stages=3`, `threads=512`, `block_Q = 128 // heads`, so each CTA handles 128 (query x head) rows.
  - `clean_logits` sets out-of-range entries to -inf.
  - — [TileLang fp8_lighting_indexer.py](https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/fp8_lighting_indexer.py)

**DeepGEMM indexer**
- Prefill call `fp8_fp4_mqa_logits`. Inputs: q (data, scale), logically [seq_len, heads, dim]; kv [seq_len_kv, dim] with a per-token scale; weights [seq_len, heads]; per-query `cu_seq_len_k_start/end`.
- The output is compressed to [seq_len, max_seqlen_k]: row i holds its valid span starting at column 0.
- ReLU and the head-weighted sum are fused. A paged variant serves decode.
- — [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)

**Serving frameworks**
- vLLM:
  - Uses the DeepGEMM indexer kernels and the FlashMLA sparse kernel, with TileLang's top-k as reference.
  - Top-k output is a (q, 2048) tensor padded with -1, and each query carries start/end context bounds.
  - The indexer K cache is a separate buffer and is not stored contiguously per token.
  - — [vLLM blog](https://vllm.ai/blog/2025-09-29-deepseek-v3-2)
- vLLM's flashmla_sparse backend defaults to top-k 2048 and documents an FP8 cache of 656 B/token. — [vLLM docs](https://docs.vllm.ai/en/latest/api/vllm/v1/attention/backends/mla/flashmla_sparse/)
- SGLang: `flashmla_sparse` is the default prefill backend on Hopper with BF16 KV, and a `flashmla_sparse_q8` FP8 prefill path exists for SM90. — [SGLang DeepSeek-V3.2 docs](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2); [SGLang PR #41790](https://github.com/sgl-project/sglang/pull/41790)
- TensorRT-LLM on Blackwell:
  - Indexer K cache and MQA math are blockwise FP8.
  - DeepGEMM's MQA kernel uses a larger MMA tile, worth "up to a 10%" gain, and supports paged KV for any block size B with 64 % B = 0.
  - Sparse MLA gathers KV with TMA `LDG.Gather4` (4 rows per instruction) and uses per-tensor FP8 Q/KV.
  - For N ≤ 2048 it uses dense indices and skips the MQA indexer and top-k entirely, with separate CUDA graphs for short and long sequences.
  - — [TensorRT-LLM tech blog 15](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)
- vLLM ROCm (open PR #46103, MI355/gfx950):
  - Uses `rocm_fp8_mqa_logits` plus `top_k_per_row_prefill`.
  - The prefill indexer had been computed redundantly on every TP rank. The PR shards its query rows across ranks.
  - GLM-5.1-FP8 at ISL 199000: throughput 14.5 → 30.9 tok/s, TTFT 150.4 → 59.7 s.
  - DeepSeek-V4-Pro at ISL 512000: 10.5 → 14.7 tok/s.
  - — [vLLM PR #46103](https://github.com/vllm-project/vllm/pull/46103)

**llama.cpp**
- Sparse FA was added in PR #27970 (merged 2026-09-02) for DSV4 and GLM.
  - The top-k reaches FA as an f16 KQ mask (finite = selected), plus a hint `n_kv_max` that must bound the finite entries in every mask row.
  - `flash_attn_mask_to_sparse_indices` compacts each row into an index list padded with -1.
  - Only the MMA kernel has the sparse path.
  - DSV4 IQ2_XXS: pp2048@d131072 rose 204.63 → 315.26 t/s (1.54x) and @d1048576 33.99 → 74.90 (2.20x).
  - RTX PRO 6000, 153,806-token prompt: 1050 → 1263 t/s. Perplexity at 32k matched: 1.2421 vs 1.2415.
  - — [llama.cpp PR #27970](https://github.com/ggml-org/llama.cpp/pull/27970)
- A commenter on that PR reports that Flash-Next (head 256/256, GQA 12) never selects the sparse kernel on CUDA, because the dispatcher picks ncols2 = 4. — [llama.cpp PR #27970](https://github.com/ggml-org/llama.cpp/pull/27970)

### Inferences
**The tile shape does not port directly.** FlashMLA and TileLang use the many query heads of one token (64 to 128) as the MMA M dimension, so they need no cross-query sharing. The target model has 12 query heads per KV head, so a per-query kernel has M = 12 per KV head. On gfx906 there is no MMA shape requirement, so M = 12 is not a problem in itself. Each fp16 K half2 a lane loads can feed 12 dot2 ops, one per head, against Q held in VGPRs, SGPRs or broadcast from LDS.

**Workload arithmetic for the target, per layer** (fp16 K/V assumed; s_t = min(t, 2048)):
- Sparse attention costs 24 x s_t x (256+256) x 2 = 24,576·s_t FLOP per query, which is 50.3 MFLOP at s_t = 2048.
- K+V gather is s_t x 2 KV heads x 512 x 2 B, which is 4 MiB per query, giving 12 FLOP per gathered byte when there is no reuse across queries.
- Prefill to N tokens:

| N | Sparse attention per layer | Sparse attention, 12 layers | Indexer per layer (≈512·N² FLOP; ¼ in ratio-4 layers) | Indexer, 12 layers |
|---|---|---|---|---|
| 32k | ≈1.6 TFLOP | ≈19 TFLOP | ≈0.55 TFLOP | ≈6.6 TFLOP |
| 200k | ≈10.1 TFLOP | ≈121 TFLOP | ≈20.5 TFLOP | ≈246 TFLOP (all layers uncompressed) |

- Indexer FLOPs equal attention FLOPs at N ≈ 98k for uncompressed layers and N ≈ 393k for ratio-4 layers.
- At the measured 1.2 TFLOP/s, sparse attention alone is about 16 s for a 32k prefill and about 100 s at 200k.
- At 5 TFLOP/s it would be about 3.9 s and 24 s. The 5 TFLOP/s figure is an assumption, not a measurement.

**Balance point.** MI50's balance is about 15 FLOP/B. A gather kernel with no cross-query reuse (12 FLOP/B) has an HBM ceiling of roughly 10 to 12 TFLOP/s. The current 1.2 TFLOP/s is therefore probably limited by latency, coalescing, LDS or occupancy, not by raw HBM bandwidth.

**Exact shortcuts to copy:**
- For query positions where the candidate count is ≤ 2048, the top-k is "everything". The indexer and top-k can be skipped and dense causal FA run instead (TensorRT-LLM's N ≤ 2048 path, DeepSeek's masked-MHA short-prefill mode).
- In ratio-4 compressed layers, if selection runs over compressed entries, this covers query positions up to about 8192.

**Logits layout.** DeepGEMM's [seq_len, max_seqlen_k] layout (each row's valid span starting at column 0) is a good fit for chunked prefill on gfx906. The compaction and causal bounds come free.

**Indexer precision on gfx906:**
- v_dot2_f32_f16 (fp16 inputs, fp32 accumulate) is the natural exact-ish match to an fp16/bf16 reference.
- int8 v_dot4 with per-token scales doubles throughput, but it is [LOSSY] relative to the model's reference indexer precision; selections flip near the threshold.
- DeepSeek's own indexer is FP8 by design, so low precision is tolerated for that model family. That tolerance is unverified for the target model.

### Gaps
- I did not read FlashMLA's Ascend sparse-prefill deep-dive (docs/20260930-ascend-prefill-deep-dive.md). It is the only non-NVIDIA sparse prefill design document found, and it may have tile shapes relevant to a non-NVIDIA GPU.
- FlashMLA's README gives no tile sizes for the SM100 sparse prefill kernel. TileLang's are given above.
- No source states the target model's indexer precision or whether its top-k is shared across both KV-head groups. I assumed one selection per query token shared by all heads, as in DSA.

## Q2. Exploiting overlapping selections in prefill, and block-sparse relatives (union-of-query-tile, NSA, MoBA, block-sparse FA, MInference, FlexPrefill, XAttention): exactness and reported speedups

### Takeaway
The exact way to exploit overlap is the "union per query tile + per-query mask" scheme:
1. Build the deduplicated union of the selected keys of B_q neighbouring queries.
2. Gather each union key once per tile.
3. Apply a per-query membership mask (−∞ for non-members).

llama.cpp (#28770, B_q = 8) and LiteDSA do exactly this. LiteDSA reports a 1.7 to 1.81x faster attention kernel; llama.cpp's Qwen4 path gives 1.08 to 1.26x end to end.

The cost is wasted (masked) FLOPs that grow with union size. Measured adjacent-query overlap in DSV3.2 decode is only about 35 to 50% in middle layers, so on gfx906 the union must be measured for the target model before it is adopted.

NSA, MoBA, MInference, FlexPrefill and XAttention are different, block-granular selection rules ([LOSSY] relative to a token-level top-k). Only their kernel infrastructure (per-tile block lists) is reusable.

### Cited Findings
**llama.cpp union path (PR #28770, merged 2026-09-20)**
- For ncols1 = 8 queries per tile, the author takes "the union of the KV tokens used by the queries in the tile", which is at most ncols1 x n_kv_max. Sparse turns on once context reaches twice that, "32768 ctx" for Qwen4.
- New MMA instances: (DKQ 256, DV 256, ncols1 1, ncols2 8) and (256, 256, 8, 8).
- DGX Spark, qwen4exp A3B IQ1_S: pp2048 speedup 1.08x (d10000), 1.09x (d20000), 1.16x (d50000), 1.26x (d100000); tg32 1.03 to 1.18x.
- The author notes that for Qwen4 "the entire kv-cache is re-scored everytime".
- A Metal fork reports 253 vs 241 tok/s at pp2048@8k on M1 Max.
- — [llama.cpp PR #28770](https://github.com/ggml-org/llama.cpp/pull/28770)
- Current upstream code: the compaction kernel's comment reads "one list per group of ncols1 queries: a column is selected if any query of the group can see it".
  - It uses ballot plus popc with 64-bit lane masks on wave64, 256 threads, and 8 values per lane.
  - The list length is n_kv_max = min(K_len, ncols1 x n_kv_max_query), padded with -1.
  - Per-element mask values are still gathered and applied, so each query keeps its own selection.
  - — [llama.cpp fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu); [fattn-common.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-common.cuh)
- Upstream gating (shall_use_sparse):
  - Requires NVIDIA with Turing MMA, or AMD MFMA. On CDNA "only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support".
  - Requires no ALiBi and no softcap.
  - Requires K_len ≥ max(4096, 2·n_gather), where n_gather = (ncols1 == 1 ? min(n_q, 64/ncols2) : ncols1) x n_kv_max.
  - The wide 8-query variant is preferred when the batch exceeds 32/ncols2 queries.
  - The sparse gather is "not implemented for multi-stage loading" (single stage, no cp.async), and "the sparse mask values are gathered per element".
  - — [fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu); [fattn-mma-f16.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-mma-f16.cuh)
- Regressions and follow-ups:
  - A runtime query loop in the compaction kernel stopped unrolling, making sparse decode up to 2x slower. The fix templates the loop on ncols1. — [PR #28770](https://github.com/ggml-org/llama.cpp/pull/28770); [issue #29281](https://github.com/ggml-org/llama.cpp/issues/29281)
  - PR #29298 re-enabled DSV4 sparse prefill with a clamp and prefers the wide kernel at large batch. DSV4 pp2048@d131072: 172.75 → 244.46 t/s (1.42x). — [PR #29298](https://github.com/ggml-org/llama.cpp/pull/29298)

**Other backends and ports**
- Metal sparse FA, DSv4 on M2 Ultra: pp 32768 went 170.35 → 347.85 t/s and pp 65536 went 107.08 → 323.54 t/s. — [llama.cpp PR #28098](https://github.com/ggml-org/llama.cpp/pull/28098)
- Vulkan sparse FA support merged 2026-09-15. — [llama.cpp PR #28105](https://github.com/ggml-org/llama.cpp/pull/28105)
- Volta sparse FA (PR #28887, closed without merge), per-query gather:
  - Instance <512, 512, 1, 32>, 64 query heads on 1 KV head, n_kv_max = 640.
  - At kv = 32768, batch 256: dense 50.86 ms vs sparse 3.47 ms (14.6x).
  - End to end, DeepSeek-V4-Flash, 54,564-token prompt: 147.1 → 178.4 t/s. Attention cost per 1K of context fell from 54.1 ms to 2.65 ms per ubatch.
  - KLD was 0.0046, attributed to summation order: "the same instance without the sparse gather gives KLD 0.000000".
  - — [llama.cpp PR #28887](https://github.com/ggml-org/llama.cpp/pull/28887)
- A Vulkan-fork user reported the largest gains from "dense attention over the contiguous block of recent keys, sparse attention over the selected keys, and then combining the two". — [llama.cpp PR #27970](https://github.com/ggml-org/llama.cpp/pull/27970)

**LiteDSA (LiteTopK paper)**
- Adjacent queries' top-k sets are merged into a shared union.
- Mechanism: a shared-memory bitmap over candidate positions deduplicates through `atomicOr`, and is then compacted into one KV list per group. A per-query membership bitmask over union slots sets non-member scores to −∞, "so the output matches the original sparse attention".
- The attention kernel is 1.7 to 1.81x faster than the official DSA attention. End-to-end GLM-5.2 1M prefill improved 1.34x (the paper also states 1.35x and 1.39x in different places).
- The paper does not report group size, union-size statistics or overlap ratios. Hardware: 8x B200, FP8 GLM-5.2, vLLM 0.23.
- — [LiteTopK / LiteDSA](https://arxiv.org/html/2607.11976v3)

**Overlap data**
- Raw overlap of the previous decode step's top-k with the current step's (that is, adjacent query positions) in DeepSeek-V3.2 is about 35 to 50% on average for layers 20 to 60 (max about 60%), and about 1 to 2% for layers 0 and 1. — [GVR](https://arxiv.org/html/2604.22312v1)

**NSA (trained-in blockwise selection)**
- Hyperparameters: compression block l = 32, stride d = 16; selection block l' = 64; n = 16 selected blocks (including the initial block and 2 local blocks); sliding window 512; 4 GQA groups and 64 heads.
- Block scores are summed across the heads of a GQA group, so selection is shared within the group.
- Kernel:
  - Loads all heads of a GQA group for one query position, plus the shared block indices, into SRAM.
  - The inner loop walks the contiguous selected blocks in tiles B_k that divide l'.
  - The outer loop over queries is left to Triton's grid scheduler.
- Up to 9.0x forward and 6.0x backward vs Triton FlashAttention-2 at 64k on A100. Decode is expected to be 11.6x faster at 64k (5632 vs 65536 tokens loaded).
- — [NSA](https://arxiv.org/html/2502.11089v2)

**Training-free and dense-approximation methods**
- MoBA: block partition with top-k gating on mean-pooled keys. Up to 6.5x attention speedup prefilling 1M tokens and 16x at 10M; deployed for Kimi. These numbers come from paper summaries. — [MoBA GitHub](https://github.com/moonshotai/MoBA); [summary](https://www.emergentmind.com/papers/2502.13189)
- MInference: per-head A-shape, Vertical-Slash or Block-Sparse patterns chosen offline, with sparse indices built online. "Reduces inference latency by up to 10x for pre-filling on an A100". — [MInference](https://arxiv.org/abs/2407.02490)
- XAttention: scores blocks by antidiagonal sums. Up to 13.5x attention acceleration at 256k (density about 7.3%) vs FlashInfer FA. Pattern selection is up to 24.9x faster than MInference's. — [XAttention](https://arxiv.org/abs/2503.16428); [PDF](https://arxiv.org/pdf/2503.16428)
- FlexPrefill: at 10 ms per-head latency it reaches 92% of full-attention quality vs 85% for MInference. — [FlexPrefill](https://arxiv.org/pdf/2502.20766)
- FlashPrefill (2026) claims 27.78x vs FlashAttention at 256k on Qwen3-30B-A3B. The baselines' bar labels were not cleanly extractable. — [FlashPrefill](https://arxiv.org/pdf/2603.06199)

### Inferences
**Exactness of each technique, and how it maps to gfx906**

| Technique | Exactness | Mapping to gfx906 |
|---|---|---|
| Union per query tile + per-query mask (llama.cpp #28770, LiteDSA) | [EXACT] | Directly implementable. The wave64 ballot/popc compaction already exists upstream. M = B_q x 12 heads per KV group. |
| Per-query gather, no union (FlashMLA, TileLang, llama.cpp ncols1 = 1, Volta PR) | [EXACT] | M = 12 per KV head. That is fine for SIMT dot2, but there is no KV reuse across queries. |
| Dense masked FA for short or early positions (DeepSeek masked MHA, TensorRT-LLM N ≤ 2048) | [EXACT] | Use the existing dense tile FA with a top-k mask. |
| Local dense block + sparse remainder, merged by LSE (Vulkan-fork idea) | [EXACT] if each key is counted exactly once | Coalesced dense tile for recent keys; gather only for older keys. |
| NSA, MoBA (block top-k, trained in) | [LOSSY] vs a token-level top-k model | Not applicable to an existing DSA model. Reusable idea: shared selection across a GQA group, contiguous block loads. |
| MInference, FlexPrefill, XAttention, FlashPrefill (training-free block-sparse estimates of dense attention) | [LOSSY] | Not applicable to a given top-k. Their block-sparse FA kernels are the "union at block granularity" case. |
| Block-sparse FA over a block mask | [EXACT] w.r.t. the block mask only | Exact for token top-k only with blocks = union of blocks containing selected tokens, plus a token mask inside each block. |

**Cost model for union tiles** (my model). Let the union be |U| = u·2048 for a tile of B_q queries.
- Masked dense-over-union does u x the useful FLOPs, and the HBM gather per query drops to (u/B_q) x 4 MiB.
- With adjacent-query overlap ρ, u ≈ 1 + (B_q − 1)(1 − ρ). At GVR-like ρ ≈ 0.5: B_q = 2 gives u ≈ 1.5, B_q = 4 gives 2.5, B_q = 8 gives 4.5.
- On gfx906 the current kernel looks compute- or latency-bound, not HBM-bound (Q1). Dense-over-union at B_q = 8 could then be slower than per-query gather unless ρ is high, say ≥ 0.85.
- Measure u(B_q) for B_q = 2, 4, 8, 16, per layer, on real prompts first. GVR's data says early layers overlap far less.

**A members-only alternative** (exact, my design inference):
- Sort each query's 2048 indices by position. A bitmap of selected positions per query gives sorted order for free, and LiteDSA builds such a bitmap anyway.
- Stream the tile's union in position order through LDS in chunks, for example 32 keys x 256 dims x fp16 = 16 KB for K plus 16 KB for V.
- Let each query process only its member keys within the chunk.
- This keeps the reduced HBM traffic without wasted FLOPs, at the price of irregular per-query work. Assign one (query, head-group) per wave and use per-lane key slots to limit divergence.

**Volta numbers as a reference point.** The per-query gather kernel reached about 6.2 TFLOP/s against about 21.6 TFLOP/s for the dense kernel on the same GPU. That is 256 q x 64 h x 640 keys x 2048 FLOP in 3.47 ms vs 32768 keys in 50.86 ms (my arithmetic). Gather-based sparse attention ran at about 29% of dense FLOP efficiency there. Expect a similar penalty on gfx906 unless gathers are staged or amortised.

**Why llama.cpp's Qwen4 gain is small.** The modest 1.08 to 1.26x end to end is consistent with limited cross-query overlap, plus the "re-scored every time" indexer overhead.

**Dense-vs-sparse crossover.** Dense masked tile FA costs t keys per query; sparse costs 2048 keys at r x worse efficiency, where r is about 2.5 to 3.5 on these numbers. Dense is the better exact choice for positions up to about 5k to 7k tokens.

### Gaps
- No published union-size or overlap statistics exist for prefill query tiles of a DSA model. LiteTopK does not report them, and GVR's overlap is DSV3.2 decode only. The target model's overlap is unknown and must be measured.
- llama.cpp's sparse path is MMA-only (NVIDIA Turing+, or CDNA MFMA for 576/512 only). I found no gfx906/GCN sparse FA implementation or measurement.
- The baseline branch in #28770 ("qsa-blk-cache") is not described, so it is unclear what the 1.08 to 1.26x is measured against.
- MoBA's 6.5x and 16x figures were confirmed only through summaries. XAttention's 13.5x context and baseline come from the search extraction of the PDF.

## Q3. Top-k selection kernels on GPUs for k = 2048 out of up to 200k candidates: algorithms, costs, best practice

### Takeaway
Exact radix (histogram) select is the standard: one CTA per query row, 8- or 11-bit digits, early exit to a small sort once fewer than k candidates remain. TileLang, TensorRT-LLM, vLLM, and vLLM's ROCm path all use it.

Two newer exact refinements cut passes:
- LiteTopK (prefill) fuses scoring with a threshold gate seeded from a sample. It is 3.4 to 3.5x faster than materialise-then-topk at 1M context.
- GVR (decode) uses the previous step's indices as a guess. It is 1.5 to 1.75x faster at 64k to 131k.

Fusion matters most at 150k to 200k, where materialising fp32 logits costs about 12 B of HBM traffic per (query, key) pair.

### Cited Findings
**TileLang `topk_selector`**
- One CTA per row, RADIX = 256. It uses 1024 threads on CUDA and 256 threads on ROCm (`threads = _RADIX if torch.version.hip`).
- Stage 1:
  - Builds an 8-bit histogram from the top byte of an order-preserving fp16 conversion of each fp32 score, with atomics in shared memory.
  - A suffix sum picks the threshold bin.
  - A collect pass writes elements above the threshold bin straight to the output at atomic positions, and threshold-bin elements to a global workspace [batch, 2, seq_len].
- Stage 2: up to 4 rounds of 8-bit radix on the fp32 bit pattern of the remaining candidates, ping-ponging between the two workspace halves.
- — [TileLang topk_selector.py](https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/topk_selector.py); [README](https://github.com/tile-ai/tilelang/tree/main/examples/deepseek_v32)

**TensorRT-LLM `TopKPerRow`**
- Uses partition-based radix select; priority queues "grow rapidly" in runtime for K = 2048.
- Plain 32-bit keys with 8-bit digits take 4 iterations, each with 4 launches (histogram, prefix sum, find digit, filter). There is also an 11-bit, 3-iteration variant.
- Early exit: once fewer than 2048 candidates remain, it ranks them by O(N²) comparison for small counts, or uses CUB sort.
- PR-9255 adds a preliminary 11-bit bin step that halves the candidate set.
- Non-deterministic ties were accepted: GPQA 79.8 vs 79.9.
- On B200 with input [64, 9295]: torch.topk 106.067 µs vs TopKPerRow 14.327 µs (7.41x). End-to-end gain 25 to 40% in low-latency serving.
- — [TensorRT-LLM blog 15](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)

**GVR, Guess-Verify-Refine (B200, decode)**
- The baseline is TensorRT-LLM's radix with a "half → 11 → 11 → 10 bit" schedule.
- Single row, k = 2048, 512 threads:

| N | GVR | Radix baseline | Speedup |
|---|---|---|---|
| 8,192 | 16.5 µs | 11.2 µs | 0.68x |
| 16,384 | 21.9 µs | 22.0 µs | 1.01x |
| 65,536 | 31.9 µs | 47.9 µs | 1.50x |
| 131,072 | 43.4 µs | 76.1 µs | 1.75x |

- On real DSV3.2 data it averages 1.88x (up to 2.42x).
- Phases: statistics over the predicted set, then a secant-style threshold search (usually 1 to 2 global passes), then ballot-free candidate collection into shared memory, then exact histogram selection.
- Containment is guaranteed only when K ≤ f(T) ≤ C, with C = 6144. Empirically it is bit-exact vs torch.topk.
- In prefill it falls back to radix select.
- — [GVR](https://arxiv.org/html/2604.22312v1)

**LiteTopK (fused indexer + top-k, prefill)**
- Observation: DSA scores concentrate in a narrow range (GLM-5.2 layer 1 at 1M: mostly 25 to 35; scores ≥ 45 about 10K).
- Algorithm:
  - Sample k' = 3k tokens: those most frequent in the previous chunk's top-k.
  - Split the sample's range into m equal-width bins and set the threshold bin from the sample's k-th score.
  - Fold the bin mapping into the indexer's FFMA as an affine "bin-space" score.
  - Candidates that pass the gate go to warp-local staging lists, flushed to shared memory in batches of 32 or 64. Histogram updates are fire-and-forget atomics.
  - An idle warp refreshes the threshold with a plain store.
  - An exact tail selection runs inside the threshold bin only.
- Exactness: the sample's k-th score ≤ the true k-th score, so no true top-k element is dropped, and a stale threshold only admits extras.
- The candidate buffer is 12k (24,576 slots for k = 2048).
- B200, 1M context, chunk 8192, k = 2048:
  - Official DSA (DeepGEMM score kernel + torch topk): 146.6 → 41.9 ms (3.5x, also stated as 3.38x).
  - vs vLLM's Blackwell kernel: 52.3 → 41.9 ms (1.24x).
  - At 256K: 36.6 → 12.6 ms (2.90x).
  - DSA without fusion needs about 32 GB extra memory at 1M with an 8192 chunk.
- — [LiteTopK](https://arxiv.org/html/2607.11976v3)

**StreamIndex (exact chunked streaming top-k)**
- Because the score is per-key separable, partitioned top-k plus a merge equals the global top-k as a set.
- (c_S, c_T) tiles, with the head reduction fused in a Triton kernel, so only a [B, c_S, c_T] fp32 buffer is written. Larger key tiles are faster.
- H200, V4-Flash dims: S = 32,768 went 317 ms / 129 GB → 31 ms / 0.40 GB (10.3x). S = 1M took 30.9 s / 6.21 GB. k = 2048 at S = 262,144 took 2217 ms.
- FP16 accumulation gives mean recall 0.9998, but only 91.82% of rows reach perfect recall (99.99% with FP32).
- — [StreamIndex](https://arxiv.org/html/2605.02568v1)

**General GPU top-k literature**
- AIR Top-K and GridSelect (SC23): 1.98 to 21.48x (batch 1) and 8.01 to 574.78x (batch 100) over previous radix top-k, and 1.44 to 7.34x / 1.38 to 31.91x over the state of the art. — [SC23 AIR top-k](https://sc23.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap294.html)
- RadiK: merge-based GPU top-k is limited by on-chip memory to k ≈ 512 to 1024. RadiK (radix) targets large k: up to 2.5x (non-batch) and 4.8x (batch) over prior art, plus up to 2.7x on adversarial distributions. — [RadiK](https://arxiv.org/abs/2501.14336)

### Inferences
**Recommended gfx906 kernel** (exact): one 256-thread workgroup (4 waves) per query row, as TileLang's ROCm config does.
- 256-bin LDS histogram (1 KB) with `ds_add_u32` atomics.
- wave64 ballot plus popc compaction; the same pattern as llama.cpp's 64-bit lane masks.
- First digit taken from an order-preserving 16-bit key, then fp32 refinement rounds on the threshold bin only.

**Cost estimate for materialised fp32 logits** (my arithmetic): about 4 B written plus at least 8 B read per pair.
- 32k prefill: Σt ≈ 5.4e8 pairs per layer, about 6.4 GB, about 6 to 8 ms per layer. Small.
- 200k prefill: about 2e10 pairs per layer, about 240 GB, about 0.24 to 0.3 s per layer, about 3 to 3.6 s over 12 layers. A 2048-query chunk at 200k also needs a 1.6 GB fp32 logits buffer.

**A fused LiteTopK-style gate removes most of that traffic.**
- The indexer tile computes scores in registers and compares each against a threshold seeded from the previous query block's selections, which is exact by LiteTopK's argument.
- Only survivors (about 3k to 12k per row) are written.
- On gfx906, per-row candidate buffers can live in LDS if packed (for example 16-bit score key + 18-bit index in a 32-bit word: 12k x 4 B = 48 KB), or in global memory.

**Ordering of indices.** Radix select outputs indices in atomic order. For coalesced K/V gathers and for union or bitmap merges in Q2, either emit a per-query position bitmap (N/8 bytes: 25 KB at 200k) or sort the 2048 indices in LDS (8 KB of int32).

**Precision.** Keep fp32 (or exactly reproduced) scores for selection. Using fp16 scores or fp16 accumulation is [LOSSY] (see StreamIndex's 91.82% perfect-recall rows). Tie order is non-deterministic in all production kernels, an accepted deviation.

### Gaps
- No top-k benchmarks exist for AMD GCN/CDNA. The TileLang ROCm path (256 threads) has no published numbers.
- No prefill-specific GVR evaluation exists; the authors list prefill as future work.
- LiteTopK's H100 numbers are not given in the text, and the paper does not describe a non-NVIDIA port.

## Q4. FlashAttention-style kernels on GPUs without matrix cores (llama.cpp tile/vec on GCN, Pascal, Volta, Metal): achievable efficiency, D = 256 tiles with 64 KB LDS, fp16 vs fp32 accumulation

### Takeaway
The best-documented kernel for this hardware class is llama.cpp's CUDA/HIP "tile" FA, tuned on MI50 by its author.
- It keeps KQ accumulation and softmax in FP32 and uses fast FP16 elsewhere.
- It uses v_dot2_f32_f16 on AMD, 8/16-byte LDS reads, and an FP32→FP16 conversion before LDS writes.
- It ships GCN-specific configs for D = 256.

From its published MI50 throughput, dense causal FA runs at no less than about 3.0 to 3.7 TFLOP/s effective at stock clocks (my lower bound). The target's 1.2 TFLOP/s sparse kernel at about 1.0 GHz therefore has headroom even before algorithmic changes.

### Cited Findings
**Upstream tile FA development, as tuned on MI50**
- PR #15769 (merged 2025-09-06): tile FA refactor plus head size 256 for "Pascal/AMD without FP16 mma".
  - "If fast FP16 math is available it is now used, but the KQ accumulation and the softmax are always [done] with FP32 precision".
  - kq_stride and kq_nbatch were tuned for P40, RX 6800 and MI50. "It is also possible to use a warp_size of 64 rather than 32 but I was not able to get better performance".
  - MI50 llama 8B Q4_0 pp16384 at ubatch 512: 38.35 → 203.44 t/s.
  - — [llama.cpp PR #15769](https://github.com/ggml-org/llama.cpp/pull/15769)
- PR #15927: "AMD GPUs support reads of up to 16 bytes from SRAM", so 8- and 16-byte LDS reads were added, with the FP32→FP16 conversion moved before the SRAM write.
  - `v_dot2_f32_f16` "seems to be available everywhere except for RDNA 1". It references iacopPBK/llama.cpp-gfx906.
  - MI50 llama 8B pp16384 at ubatch 512: 508.27 → 606.21 t/s.
  - — [llama.cpp PR #15927](https://github.com/ggml-org/llama.cpp/pull/15927)
- PR #15982 was announced as the "last round" of tile-kernel optimisation.
  - Changes: consistent 8/16-byte copies, KQ accumulators written to shared memory only after FP16 compression, and tile sizes fitted to each AMD GPU's shared memory.
  - MI60/MI50 llama 8B Q4_0 pp16384: ubatch 2048 went 461.60 → 707.96 t/s, and ubatch 16384 went 390.19 → 682.75 t/s.
  - MI60/MI50 llama 1B pp16384, ubatch 2048: 3421.87 t/s.
  - — [llama.cpp PR #15982](https://github.com/ggml-org/llama.cpp/pull/15982)
- PR #16492 added the MMA kernel's GQA optimisations to the tile kernel (less mask I/O, higher arithmetic intensity for small batches) and multiple warps per Q column. The tile kernel is now better than the vec kernel at batch size 1 on AMD. — [llama.cpp PR #16492](https://github.com/ggml-org/llama.cpp/pull/16492)

**Upstream AMD (GCN/CDNA) tile config for DKQ = DV = 256**
Columns are (nthreads, occupancy, nbatch_fa = KQ rows per iteration, nbatch_K = K columns loaded in parallel). — [fattn-tile.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-tile.cuh)

| ncols | nthreads | occupancy | nbatch_fa | nbatch_K |
|---|---|---|---|---|
| 2 | 256 | 2 | 128 | 64 |
| 4 | 256 | 2 | 64 | 128 |
| 8 | 256 | 2 | 64 | 128 |
| 16 | 256 | 2 | 32 | 128 |
| 32 | 256 | 2 | 32 | 128 |

- The RDNA table differs; for example ncols 16 is (256, 5, 32, 256).
- On HIP the 320/256 head uses 32 columns per block, "since we always have enough SRAM".
- The KQ inner loop is `ggml_cuda_mad(float acc, half2 K, half2 Q)`, with a per-thread register tile of (nbatch_fa/(np·warp_size)) KV rows x cpw Q columns.
- — [fattn-tile.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-tile.cuh)

**Other hardware**
- On RDNA3/4 the MMA (WMMA) FA "was not able to get better performance than the tile kernel for head sizes > 128", per the b9158 release notes. — [release b9158 notes](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b9158)
- A gfx906 GQA-shared FA decode kernel was proposed upstream (decode only). The fork runs at 29.9 tok/s vs 18.0 tok/s for a community baseline, with all optimisations combined and not isolated. The issue was closed "as not planned" on 2026-11-06. — [llama.cpp issue #31769](https://github.com/ggml-org/llama.cpp/issues/31769)
- Pascal P40 (FP32 tile path), llama 8B pp16384 at ubatch 512: 497.47 → 499.94 t/s, unchanged by the refactor. — [PR #15769](https://github.com/ggml-org/llama.cpp/pull/15769)
- Volta and Metal sparse FA numbers are under Q2. — [PR #28887](https://github.com/ggml-org/llama.cpp/pull/28887); [PR #28098](https://github.com/ggml-org/llama.cpp/pull/28098)

### Inferences
**Lower bound on dense tile-FA efficiency on MI50** (my arithmetic, from PR #15982):
- llama 8B (32 layers, 32 heads, D = 128): causal attention over 16384 tokens is ≈ 4 x 32 x 128 x 16384²/2 x 32 ≈ 70 TFLOP. 16384/707.96 t/s = 23.1 s.
- Attention FLOP rate is therefore ≥ 3.0 TFLOP/s, even if 100% of runtime were attention. llama 1B gives ≥ 3.7 TFLOP/s.
- These figures are at the tester's stock clocks, which the source does not state; MI50 boost is typically 1.5 to 1.7 GHz (assumption).
- Clock-scaled to about 1.0 GHz, that is roughly ≥ 1.8 to 2.2 TFLOP/s for dense D = 128 FA. It is a strict lower bound, so the true figure is higher.
- The target's 1.2 TFLOP/s for the sparse D = 256 gather kernel sits below that bound. Reaching dense-tile efficiency on the gathered rows is a plausible first target, worth at least about 1.5 to 2x.

**fp16 vs fp32 accumulation:**
- Keep QK^T on v_dot2_f32_f16 (fp16 inputs, fp32 accumulate, same rate as packed FMA) and keep softmax in fp32, as llama.cpp does.
- For P·V, either accept packed-fp16 accumulation (v_pk_fma_f16, a precision risk over 2048 keys), or use dot2 over key pairs: transpose V in LDS into (V[k][d], V[k+1][d]) half2 pairs and multiply with (P[h][k], P[h][k+1]). That keeps fp32 accumulation at full rate (my design inference).

**D = 256 with 64 KB LDS** (my budgeting):
- A gathered chunk of 32 keys costs 32 x 256 x 2 B = 16 KB each for K and V.
- Q for one query's 12 heads (one KV group) costs 6 KB, so B_q = 4 queries cost 24 KB.
- Holding everything in LDS (about 56 KB) forces 1 workgroup per CU. Keep Q and O in VGPRs instead (O = 12 heads x 256 fp32 = 12 KB per query = 48 VGPRs/lane on wave64) and stream only K/V through LDS. That matches llama.cpp's choice of ncols ≥ 16 with nbatch_fa = 32 at D = 256 on GCN.

**Per-lane layout that suits GCN's SGPR broadcast** (my inference): lane = key, 12 heads x D/2 dot2 per lane, with Q values supplied as broadcast operands.
- K half2 values come from LDS or VGPRs. Each one feeds 12 dot2 ops, which is well above GCN's LDS ratio (about 2 FLOP per LDS byte at 256 FLOP/clk/CU vs 128 B/clk/CU).
- The softmax reduction over keys becomes a cross-lane reduction (DPP/ds_swizzle), once per 64-key chunk.

**Gather-specific gfx906 advice** (inference):
- Gather whole 512-byte K rows per KV head with 16-byte loads (32 lanes per row) for full-segment coalescing.
- Prefetch the next chunk's indices and rows. A single-stage gather, as in upstream MMA sparse, exposes HBM latency.
- Use the Volta data (sparse ≈ 29% of dense FLOP efficiency) as a reality check.

### Gaps
- No source gives FA TFLOP/s on MI50 directly, only t/s. The lower bound above is derived, and the tester's clocks are unknown.
- I found no FA-without-tensor-core write-ups for Triton on pre-Volta GPUs, and no Apple metal-flash-attention efficiency data, in this pass.
- No public gfx906 sparse or gather FA kernel exists. The proposed gfx906 FA (#31769) is decode-only and unmerged.

## Q5. Reusing indexer scores or selections across layers or chunks, and caching selections: exact vs. nearly exact

### Takeaway
Exact reuse only seeds or prunes the top-k search; it never replaces it:
- Previous-chunk selections seed LiteTopK's threshold.
- Previous-step indices seed GVR's guess.
- Chunked streaming merges (StreamIndex).
- The indexer is skipped when candidates ≤ k.

Reusing the selections themselves is [LOSSY] but small. IndexCache shares one indexer across up to 4 layers (adjacent layers share 70 to 100% of selections; 1.82x prefill at 200K). LongCat trains cross-layer sharing in with group size 2. HISA prunes coarse-to-fine without training.

### Cited Findings
**Cross-layer reuse**
- IndexCache:
  - Splits layers into Full (own indexer) and Shared (reuse the nearest Full layer's indices). Across 47 DSA layers, adjacent layers share 70 to 100% of selected tokens.
  - Removes up to 75% of indexer computations (index_topk_freq = 4).
  - Variants: training-free greedy pattern search on calibration LM loss, or training-aware multi-layer distillation.
  - 30B DSA model at 200K, H100: prefill 19.5 → 10.7 s (1.82x), decode 58 → 86 tok/s (1.48x). GLM-5 is about 1.2x end to end.
  - Claims "At 200K context, the indexer consumes 81% of prefill time" and "virtually unchanged" benchmarks, i.e. lossy but negligible.
  - Patches exist for SGLang and vLLM.
  - — [IndexCache GitHub](https://github.com/THUDM/IndexCache); [arXiv 2603.12201](https://arxiv.org/abs/2603.12201)
- LongCat Sparse Attention:
  - Uses Cross-Layer Indexing with cross-layer distillation, a coarse-to-fine Hierarchical Indexing scheme, and Streaming-Aware Indexing that lays scattered KV out contiguously for coalesced HBM access.
  - It is trained natively up to 1M context.
  - Group size N = 2 is the default because N = 4 underperformed and raising top-k to 4K did not recover it.
  - — [LongCat LSA abstract](https://arxiv.org/abs/2608.01662); [PDF](https://arxiv.org/pdf/2608.01662)

**Coarse-to-fine pruning**
- HISA first scores pooled block representations and discards irrelevant blocks, then runs the original indexer only inside the retained blocks. It is training-free on DeepSeek-V3.2 and GLM-5.
- The abstract's speedup value is missing. Secondary summaries say about 2x at 32K, about 4x at 128K, and mean selection IoU > 99%, all unverified.
- — [HISA abstract](https://arxiv.org/abs/2603.28458); [summary](https://papers.cool/arxiv/2603.28458)

**Exact seeding and streaming**
- LiteTopK seeds each chunk's threshold sample with the k' = 3k tokens most frequent in the previous chunk's top-k. Exactness does not depend on sample quality, since a poor sample only loosens the gate. — [LiteTopK](https://arxiv.org/html/2607.11976v3)
- GVR uses the previous decode step's indices as the guess, then verifies and refines. It is decode-only, with prefill falling back to radix. — [GVR](https://arxiv.org/html/2604.22312v1)
- StreamIndex's partition-and-merge top-k over key tiles is exact as a set, with bit-exact parity measured at S = 2K to 8K. — [StreamIndex](https://arxiv.org/html/2605.02568v1)

**Exact skipping**
- TensorRT-LLM skips the indexer and top-k when N ≤ 2048. — [TensorRT-LLM blog 15](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)
- DeepSeek uses masked dense MHA for short prefill. — [DeepSeek-V3.2 paper](https://arxiv.org/html/2512.02556)
- llama.cpp's Qwen4 path still "re-scores the entire kv-cache every time", which the PR author flags as a known inefficiency. — [PR #28770](https://github.com/ggml-org/llama.cpp/pull/28770)

**Numerical sensitivity of "exact" rewrites**
- Even an exact rewrite changes outputs slightly through summation order. Sparse FA on Volta measured KLD 0.0046 and 97.4% top-1 agreement, which the author traces to the model's sensitivity to summation order in its top-k routing. For scale, Q8_0 → Q4_K on that model is KLD 0.0102. — [llama.cpp PR #28887](https://github.com/ggml-org/llama.cpp/pull/28887)

### Inferences
**Exact options, ordered by value on gfx906:**
1. Skip the indexer and top-k for positions with ≤ 2048 candidates, which also covers up to about 8192 in ratio-4 layers.
2. A fused, threshold-gated indexer+top-k seeded from the previous query block's or previous chunk's selections (LiteTopK). This removes the logits round-trip, which is the dominant top-k cost at 200k.
3. Chunked streaming merge to bound memory at 200k (StreamIndex).
4. Cache indexer key projections across chunks, as is standard.

**Exact upper-bound pruning (my idea, not found in the literature).**
- Since ReLU(q·k) ≤ ReLU(Σ_d max(q_d·kmax_d, q_d·kmin_d)), per-key-block min/max vectors (Quest-style) bound each block's best score.
- Blocks whose bound falls below the running threshold can be skipped exactly.
- With only 4 indexer heads x 128 dims the bounds are cheap. How effective they are depends on how concentrated the scores are; LiteTopK observed a narrow range, which hurts pruning.

**Lossy options:**
- IndexCache-style sharing of one indexer between adjacent DSA layers, with 12 DSA layers and freq = 2 or 3, would cut indexer FLOPs by 1/2 to 2/3.
- But IndexCache measured adjacent-layer overlap on 47 consecutive DSA layers. If the target's 12 full-attention layers are interleaved with other layer types, overlap between consecutive DSA layers may be lower. It must be measured, for example as top-k IoU between layer pairs on real 32k to 200k prompts, and validated with KLD.
- HISA-style coarse-to-fine is training-free and targets the quadratic indexer cost. That cost dominates for the target only beyond about 100k tokens (Q1 arithmetic), so it matters for the 150 to 200k use case.

**Measure before porting.** Expect small KLD even from exact rewrites, on the order of 0.004 per the Volta data. Use KLD and top-1 agreement on long prompts as the acceptance test, not bit-equality.

### Gaps
- I found no published technique that reuses indexer scores (rather than selections) across prefill chunks exactly.
- No cross-layer overlap measurements exist for hybrid models whose DSA layers are interleaved with linear or other layers.
- HISA's speedups and IoU are unverified; the abstract omits the number.
- I found no source on how LongCat's streaming-aware layout performs, and none of these methods has published AMD results.
