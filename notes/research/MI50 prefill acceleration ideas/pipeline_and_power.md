# Pipeline-parallel prefill scheduling across two GPUs, and power/clock-aware execution under a fixed power cap (mapped to 2x MI50 gfx906, PCIe 3.0 x16, no P2P, 75 W cap, 27/21 layer split)

Evidence tags used below: [measured] = measured by the source's authors; [vendor] = measured by the system's own developers in docs or blogs; [abstract] = claim taken from an abstract only; [design] = design description without numbers; [community] = single-owner report; [snippet] = taken from a search-result summary of the page, not a direct fetch. In "Inferences", "illustrative model" means my own 2-stage simulation with ASSUMED parameters (not measurements). "Target measurements" are the numbers supplied in the research brief: 16k prompt with default 8192 chunks takes 40-50 s with card 0 idle 8-14 s; the engine's cost-model re-chunking gave 4k +9%, 16k +18%, 32k -6% to -30%.

## 1. Chunk-boundary algorithms for pipeline-parallel prefill (TeraPipe and its 2024-2026 successors): cost models and measured gains

### Takeaway
TeraPipe's dynamic program is the origin. It slices tokens to minimize sum(t_i) + (K-1)*max(t_i), using a profiled cost t(slice length, prefix length). The 2025-2026 inference engines (SGLang dynamic chunking, vLLM-Ascend Dynamic CPP) use a simpler rule. They fit a quadratic latency model and shrink each next chunk so that every chunk takes equal time. They report 3-17% over the best static chunk size, and they guard against too many tiny chunks: a floor of 1/4 of the initial chunk or `min_chunk`, a smoothing factor below 1, larger initial chunks for longer inputs, and online re-calibration. This target has two unequal stages and a large fixed per-chunk cost, so the exact objective is a 2-machine flow-shop makespan. In an illustrative model calibrated to the target numbers, the optimum is a decreasing chunk schedule whose first chunk grows with prompt length: about 2k at 4k, 5-6k at 16k, and 9-11k at 32k, which is larger than the 8192 default. A fixed small-chunk range helps at 4k and 16k but loses at 32k, which matches the newly measured 32k regression. A size-aware rule is therefore needed.

### Cited Findings
#### TeraPipe (ICML 2021; training-only origin)
- [paper] TeraPipe slices one training sequence along the token axis and pipelines the slices across stages. Slice i's forward time is modeled as t_i = t_fwd(l_i, sum_{j<i} l_j), a function of the slice length and the number of preceding context tokens (Eq. 4). — [TeraPipe (ar5iv HTML of arXiv 2102.07988)](https://ar5iv.labs.arxiv.org/html/2102.07988)
- [paper] Objective (Eq. 5): T* = min over slicings of { sum_{i=1..M} t_i + (K-1) * max_j t_j }, with K pipeline stages. It is reformulated by enumerating t_max (Eq. 6): T* = min_{t_max} { S*(L; t_max) + (K-1) * t_max }. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)
- [paper] DP recurrence (Eq. 8): S*(i; t_max) = min_{1<=k<=i} { S*(i-k; t_max) + t_fwd(k, i-k) }, subject to t_fwd(k, i-k) <= t_max, with S*(0) = 0. The argmin is stored for backtracking. Cost is O(L^2) per t_max and O(L^4) in total. Pruning: enumerate t_max in ascending order and stop once K*t_max exceeds the best T found so far. Only t_max values at least epsilon = 0.1 ms apart are evaluated, which bounds the gap to the optimum by K*epsilon; this matched the epsilon = 0 solution in every evaluated setting. The DP finishes within a minute. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)
- [paper] Cost model (Eq. 9): t_fwd(i, j) = t_fwd(i, 0) + t_ctx(i, j). t_fwd(i, 0) is profiled for every length. t_ctx is fitted as a0 + a1*i + a2*j + a3*i*j on a subset of (i, j) pairs, with under 2% relative prediction error. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)
- [measured] DP-chosen non-uniform slicing beat the best uniform slicing by 1.12x (GPT3-44B) and 1.04x (GPT3-175B). Too-fine uniform slicing (128 slices) underutilized the GPU, while too-coarse slicing (4 slices) left large bubbles. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)
- [measured] Against GPipe plus Megatron-LM on AWS p3.16xlarge (8x V100 with NVLink) at L = 2048: GPT3-175B ran 6.75x and 5.02x faster (9.990 s -> 1.481 s and 5.822 s -> 1.160 s per iteration). GPT3-13B ran 2.76x / 4.97x / 7.83x faster at L = 4096 / 6144 / 8192. GPT3-1B gained 1.21x or nothing. The abstract's headline is "5.0x" on 48 instances. The paper evaluates only training, not inference. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)

#### SGLang chunked pipeline parallelism with dynamic chunking (v0.5.7+, January 2026)
- [design] With fixed-size chunks, "As the prefix sequence length grows, the per-chunk processing time increases non-linearly". The resulting stage mismatches compound at higher PP ranks, so the bubble ratio exceeds the theoretical (P-1)/(P-1+M), where P is the PP size and M the number of micro-batches. — [LMSYS blog, 2026-01-15](https://lmsys.org/blog/2026-01-15-chunked-pipeline)
- [design] Rule: profile requests of different lengths, fit the cumulative runtime as a quadratic in sequence length, and choose the next chunk dL so that Runtime(L + dL) - Runtime(L) = Runtime(initial chunk). The result is rounded down to a multiple of max(`--page-size`, 64), and later chunks are kept at no less than 1/4 of the initial size. — [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html); [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline)
- [design] `SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR` defaults to 0.75. A value of 1 follows the model strictly and 0 means fixed chunks; the recommended range is 0.6-0.85. Larger values shrink chunks more aggressively and "can add chunks and produce very small tail chunks". The initial dynamic chunk should be 2-3x the best fixed size (about 4x for extremely long inputs). The docs call it an "experimental feature". — [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html); [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline)
- [vendor] Fixed-size sweep on H20 from 2K to 16K: 4K was best for DeepSeek-V3.1 and 6K for Qwen3-235B-A22B-FP8. The docs advise finding the best fixed size "for your target PP size and input length". — [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html)
- [vendor] DeepSeek-V3.1 with 128K input: PP4 TP8 with dynamic chunking (12K initial, sigma = 0.65) reached 3.31x prefill throughput versus TP8. Static 4K reached 3.20x (about +3.4% for dynamic) and TP32 reached 2.54x. TTFT fell from 48.5 s (PP1 TP8) to 15.5 s (PP4 TP8), -67.9%. Strong-scaling efficiency was 82.8% at PP4. — [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline)
- [vendor] Qwen3-235B-A22B-FP8: strong-scaling efficiency at PP8 was 76.9% with dynamic 18K chunks versus 69.6% with static 6K (about +10% relative). PP8 on 32 GPUs gave 6.14x over PP1 on 4 GPUs. TTFT went from about 55.5 s to about 10.5 s (-81.1%). PP8 TP4 TTFT was 10.54 / 32.68 / 114.33 / 420.91 s at 128K / 256K / 512K / 1M. — [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline)
- [design] For uneven layer splits, "put the larger partition on the higher PP rank": `SGLANG_PP_LAYER_PARTITION=15,15,15,16` usually beats `16,15,15,15` for DeepSeek-V3.1. — [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html); [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline)

#### vLLM-Ascend Dynamic Chunked Pipeline Parallel (CPP)
- [design] At startup it profiles 64 chunk sizes, sampled from `base_chunk_size` down to near 0, with real forward passes. It fits f(l) = a*l^2 + b*l + c by least squares, where a*l^2 is attention, b*l is linear work and c is fixed overhead. The per-chunk target is T = f(base_chunk_size) - f(0). The next chunk x solves f(L + x) - f(L) = T, so x = (-(2aL + b) + sqrt((2aL + b)^2 + 4aT)) / (2a). The result is blended with the base size via `smooth_factor`, rounded up to a multiple of max(page_size, 64), and capped by the remaining length and the token budget. — [vLLM-Ascend design doc](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/dynamic_chunked_pipeline_parallel.html)
- [design] Online calibration uses f(C, H) = a*C*(C + H) + b*C + c, with C the chunk size and H the history length. It is refit by non-negative least squares from 5 up to `max_fit_chunk` (default 30) executed batches. Stated limitation: startup profiling covers only sizes up to `max_num_batched_tokens`, "so predictions for longer contexts depend on online calibration". Profiling adds "tens of seconds" at startup. — [vLLM-Ascend design doc](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/dynamic_chunked_pipeline_parallel.html)
- [vendor] On Atlas 800T A3 (64G x 16) at concurrency 1, comparing static PP with 32k chunks against CPP: DeepSeek-V3.1-W8A8 at 128k went from 27.0 s to 22.5 s TTFT (-16.7%), and Qwen3-235B at 256k went from 61.4 s to 53.5 s (-12.9%). For variable-length input (4k-64k, mean 32k) at concurrency 4, CPP2TP8 reached 22,424 input tok/s per card, versus 16,150 for DP2TP8, 18,197 for PCP2TP8 and 18,875 for TP16. — [vLLM-Ascend CPP tutorial (v0.23.0)](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/features/dynamic_chunked_pipeline_parallel.html)
- [design] `smooth_factor` lies in (0, 1] (the example uses 1.0). `min_chunk` is the floor for dynamic sizes (the example uses 4096 against `max-num-batched-tokens` 32768). `need_timing` toggles online calibration. — [vLLM-Ascend CPP tutorial](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/features/dynamic_chunked_pipeline_parallel.html)

#### Medha: Stream (Sequence) Pipeline Parallelism and adaptive chunking
- [paper] SPP starts chunk i+1 on stage 1 "as soon as chunk i completes the first pipeline stage". Chunk i+1 needs chunk i's KV cache but not its output, "reducing the critical path of the prefill by the pipeline depth". The paper contrasts this with micro-batching other requests to fill bubbles. — [Medha (arXiv 2409.17264v5)](https://arxiv.org/html/2409.17264v5)
- [paper] Adaptive chunking starts with large chunks and shrinks them as the KV cache grows. A packer fills a time budget t_budget = t_target*(1 - rho) - t_current, where rho is the relative slack (capped at rho_max, e.g. 0.4), by binary search for the largest chunk that fits. Prefill times are precomputed at 1K granularity up to 1M tokens with the Vidur simulator (<5% error). The example target is 20 ms, derived from the TPOT SLO. — [Medha](https://arxiv.org/html/2409.17264v5)
- [measured] For Llama-3 70B on H100, chunks of about 40 tokens already saturate compute. At 1M context, 32-token chunks add about 11% overhead versus 2048-token chunks. SPP gives 1.64x lower 1M-token prefill latency than context parallelism (Llama-3 8B) and 85% scaling efficiency at SPP degree 8 (70B). SPP raises decode latency by 16% at degree 8. — [Medha](https://arxiv.org/html/2409.17264v5)

#### Mooncake Chunked Pipeline Parallelism
- [design; no CPP numbers] X prefill nodes form a pipeline group. Inputs above a threshold ("typically larger than 1000 tokens") are split into chunks no longer than `prefill_chunk`, and different chunks run on different nodes at the same time. Only stage-boundary communication is needed, and it can be overlapped with compute. CPP was chosen over sequence parallelism because SP needs at least one cross-node communication per layer and lowered MFU. The paper gives no standalone CPP TTFT or throughput figures. — [Mooncake (arXiv 2407.00079)](https://arxiv.org/html/2407.00079)

#### Multi-request chunked prefill, disaggregation and pipeline-bubble work
- [abstract] Sarathi uses equal-size prefill chunks plus decode-maximal batching. For GPT-3 with PP it reduced pipeline bubbles 6.29x and raised end-to-end throughput 1.91x. For LLaMA-13B on A6000, decode throughput rose up to 10x and end-to-end throughput up to 1.33x. — [Sarathi (arXiv 2308.16369)](https://arxiv.org/abs/2308.16369)
- [abstract] Sarathi-Serve uses near-equal chunks and stall-free scheduling. Its uniform batches "ameliorate the imbalance between iterations resulting in minimal pipeline bubbles". Against vLLM under tail-latency constraints it reports 2.6x serving capacity (Mistral-7B, 1 A100), up to 3.7x (Yi-34B, 2 A100) and up to 5.6x end-to-end (Falcon-180B with PP). — [Sarathi-Serve (arXiv 2403.02310)](https://arxiv.org/abs/2403.02310)
- [abstract] DistServe runs prefill and decode on different GPUs and co-optimizes resource allocation and parallelism per phase for TTFT and TPOT targets, with bandwidth-aware placement. It serves 7.4x more requests or meets a 12.6x tighter SLO, with over 90% of requests within constraints. — [DistServe (arXiv 2401.09670)](https://arxiv.org/abs/2401.09670)
- [abstract] LoongServe uses elastic sequence parallelism, changing the degree of parallelism in real time. It reduces KV-cache migration overhead and overlaps partial-decoding communication with compute. It reports up to 3.85x over chunked prefill and 5.81x over prefill/decode disaggregation. — [LoongServe (arXiv 2404.09526)](https://arxiv.org/abs/2404.09526)
- [abstract] gLLM's Token Throttling regulates prefill and decode token counts per batch independently, to balance PP stages. The authors say Sarathi-Serve's fixed token budget yields much larger token-count volatility. It reports 11%-398% higher maximum throughput. — [gLLM (arXiv 2504.14775)](https://arxiv.org/abs/2504.14775)
- [abstract] TD-Pipe disaggregates prefill and decode in time (many prefills, then many decodes) to remove the PP bubbles caused by phase switching on PCIe-only nodes. It adds AI-based greedy prefill and inter-batch work stealing during decode. It reports up to 1.91x over TP and 2.73x over existing PP. — [TD-Pipe (arXiv 2506.10470)](https://www.arxiv.org/abs/2506.10470)
- [snippet] DéjàVu: prompt processing latency is 1.4x-106x higher than a per-token generation step, which leaves pipeline stages idle in PP serving. It is addressed by prompt/token disaggregation and microbatch swapping (up to 1.8x throughput). — [DéjàVu (ICML 2024, ar5iv)](https://ar5iv.labs.arxiv.org/html/2403.01876)
- [abstract] PipeInfer is asynchronous pipelined speculative decoding (continuous asynchronous speculation and early inference cancellation). It aims to keep PP stages busy in single-request settings and tolerates low-bandwidth interconnects. It reports up to 2.15x generation speed over standard speculative inference. — [PipeInfer (arXiv 2407.11798)](https://arxiv.org/abs/2407.11798)

### Inferences
#### Cost model and objective for the target (derived here)
- **Per-card cost model.** For card s in {0, 1}, a chunk of n tokens at prefix P costs t_s(n, P) = c_s + b_s*n + a_s*n*(P + n/2) [+ d_s*P]. This is vLLM-Ascend's online form a*C(C+H) + b*C + c plus an optional prefix-only term d*P, which captures any per-chunk work that grows with KV length but not with chunk size.
  - Fit the model separately per card, because card 0 has 27 layers and card 1 has 21 plus the output head.
  - Use NNLS on the engine's own per-chunk timings, and include long prefixes (24k-32k). vLLM-Ascend states that long-context predictions depend on calibration beyond the profiled range.
- **The objective is a flow shop.** Each card must process chunks in order, because chunk i+1 on card s needs chunk i's KV or recurrent state for card s's own layers. Hand-offs only go forward. That makes the pipeline a 2-machine flow shop: T = max_k [ sum_{i<=k} t0_i + h_k + sum_{i>=k} t1_i ].
  - For identical stages with no hand-off this reduces exactly to TeraPipe's sum(t_i) + max(t_k) with K = 2. So TeraPipe's DP is exact for a 24/24 split but mis-prices the 27/21 split.
- **Exact DP.** Scan chunk boundaries left to right on a 256-token grid. The state is (position p, lag L = C1 - C0). A chunk n transitions S0' = S0 + t0 and L' = max(L - t0, h) + t1, and the DP minimizes S0 + L at p = N. Keep only the Pareto front of (S0, L) at each position; both quantities are monotone, so this is exact. My Python version runs in seconds for 32k.
- **The hand-off is not the bottleneck.** Activations are n x d_model x bytes, e.g. 8192 x 2048 x 4 B = 64 MiB. That is about 5 ms per direction at about 12 GB/s. (PCIe 3.0 x16 is 15.75 GB/s per direction in theory; that is a spec figure, not sourced here.) Against multi-second chunks this is negligible.

#### Why the default chunks leave card 0 idle
- **The drain is the idle.** With 8192-token chunks, a 16k prompt is only 2 chunks. Card 0's idle time is at least h + t1(last chunk). That drain is also the costliest chunk on card 1, because it has the largest prefix. This matches the measured 8-14 s of idle in 40-50 s.
- **The theoretical bubble shrinks with prompt length.** SGLang's bubble formula with P = 2 gives 1/3 at M = 2 chunks (16k default) and 1/5 at M = 4 (32k default). Long prompts already have a smaller bubble share, so re-chunking has less to win there.
- **Bounds.** Assume per-token work proportional to layer count and ignore fixed costs, and let W be the sequential time.
  - The 2x8192 schedule takes (2*27 + 21)/96 * W = 0.78 W.
  - Perfect pipelining takes 27/48 * W = 0.5625 W at 27/21, or 0.5 W at 24/24.
  - Chunking alone can therefore cut at most about 28% off the 2-chunk time at 27/21. Fixed per-chunk costs consume part of that headroom.
- **Closed form.** Take uniform chunks, card 0 as the bottleneck and no attention growth, with B_s = b_s*N. Then T(M) ≈ M*c0 + B0 + c1 + B1/M, so M* = sqrt(B1/c0), n* = sqrt(c0*N/b1) and T* ≈ B0 + c1 + 2*sqrt(c0*B1).
  - The optimal chunk size grows like sqrt(N).
  - If a prefix-proportional per-chunk term d*P exists, M* tends to the constant sqrt(2*b1/d) and n* grows like N.
  - Either way, longer prompts should get bigger chunks, not a fixed small range.

#### Size-aware chunk rule (addresses the measured 4k +9% / 16k +18% / 32k -6% to -30%)
- **Illustrative model parameters (ASSUMED).** Total per-token work is 3.0 ms/token, split 27:21 between the cards. The attention coefficient is a = 4e-8 s/token^2, about 10% of the work at 16k. The fixed cost is c = 0.5-4 s per chunk per card. The prefix term is d = 0 or 6e-5 s per prefix token per chunk. These values give about 45-50 s and about 13-14 s of card-0 idle for the 16k default, which resembles the target measurements. Results for 27/21:
  - **Exact-DP optimum:**
    - 4k: 2-3 chunks (e.g. [2304, 1792]), +10% to +29% versus the default (a 4k prompt is one 8192-limit chunk, so there is no overlap at all).
    - 16k: 4-6 chunks (e.g. [6144, 4352, 3328, 2560]), +11% to +23%.
    - 32k: 5-9 chunks, with the first chunk at 9-11.5k (larger than 8192) and the last at 1-3k, +7% to +14%.
    - The shape is a geometric decrease with ratio about 0.7-0.75, roughly b1/b0 = 21/27 adjusted for attention growth.
  - **Fixed small chunks** (uniform 3072, standing in for a 2048-5632 range):
    - With c = 0.5-1.5 s: 4k +8% to +20%, 16k +2% to +16%, 32k -5% to +7%.
    - At 32k with c = 2.5-4 s, uniform 3072 gives -11% to -18% and uniform 2048 gives -21% to -30%. That is the same sign and range as the measured 32k regression.
  - **Long-prompt alternatives at 32k:**
    - A geometric plan [10240, 8192, 6144, 4608, 3584] stays at +3% to +7%.
    - A "default body plus small tail" plan [8192, 8192, 8192, 5120, 3072] gives +1% to +5%.
- **Reading of the measured data.**
  - **What the numbers imply.** The pattern (+9% at 4k, +18% at 16k, -6% to -30% at 32k) fits a world where real per-chunk overhead at long prefixes is a few seconds per chunk. That overhead could be fixed cost, small-chunk inefficiency such as fewer tokens per expert, or prefix-proportional work.
  - **Why small chunks lose at 32k.** A fixed small-chunk rule creates many extra chunks at 32k, and they cost more than the drain they remove.
  - **The equal-time rule makes it worse.** The SGLang/vLLM-Ascend equal-time rule shrinks chunks further as the prefix grows, so it would worsen this at 32k unless floored. SGLang floors at 1/4 of the initial chunk and recommends a larger initial chunk for longer inputs.
- **Proposed rule (derived; needs validation on the target):**
  1. Calibrate t_s(n, P) per card, including long prefixes and a d*P term. Measure a few chunk sizes (1024, 2048, 4096, 8192, 12288) at prefixes of 0, 8k, 16k and 24k.
  2. Run the 2-stage DP for each prompt length, or cache plans per length bucket, with a floor n_min. Set n_min to the smallest chunk whose per-token throughput is within about 5-10% of an 8192 chunk at the same prefix.
  3. Accept the plan only if its predicted gain over the default is at least about 3-5%. Otherwise keep the default, because model error at long prefixes is the main risk.
  4. Without calibration, use M ≈ sqrt(B1/c0) and a geometric decrease with r ≈ 0.7-0.75. Set the first chunk to N*(1 - r)/(1 - r^M), which may exceed 8192 for long prompts, and never go below n_min.
  5. Always split prompts of 8192 tokens or fewer into 2-3 chunks; that is where the 4k gain comes from.

#### Mapping of each named system to the target
- **TeraPipe:** the DP and the profiled cost model with a context term transfer directly; only the objective needs the flow-shop form for unequal stages. Its non-uniform gain over the best uniform plan (1.04-1.12x) is similar to the DP-versus-uniform gap in the illustrative model.
- **SGLang and vLLM-Ascend:** the equal-time rule targets many identical stages with small fixed costs, so it is not the right rule here. Their safeguards do apply directly and address the 32k regression: a floor, smoothing below 1, larger initial chunks for longer inputs, NNLS online calibration and alignment.
- **Medha SPP and Mooncake CPP:** these are the same chunk-level pipelining the engine already does. Medha's 11% tiny-chunk overhead on H100 does not transfer in magnitude, because per-chunk overhead on gfx906 with expert passes is much larger.
- **Sarathi, Sarathi-Serve, gLLM, TD-Pipe and DéjàVu:** these fill bubbles across multiple requests. They matter only when a second request is queued, in which case its first chunk can fill card 0's drain idle. For a single long prompt they add nothing beyond chunking.
- **DistServe, Splitwise, Mooncake disaggregation and LoongServe:** disaggregation needs each phase's GPUs to hold the whole model, and elastic sequence parallelism needs per-layer cross-GPU communication. Neither is viable with 2x16 GB and host-bounced PCIe 3.0. Mooncake's own argument against sequence parallelism applies even more strongly without P2P.
- **PipeInfer:** this is decode-side and outside prefill scope. In single-stream PP decode each card idles while the other works, and PipeInfer-style speculation could use that idle time.

### Gaps
- I found no published inference system that optimizes chunk boundaries for exactly two unequal pipeline stages with large fixed per-chunk costs. The flow-shop DP, the closed form and the size-aware rule are derived here, not taken from a paper.
- Mooncake gives no numbers for CPP. The TD-Pipe, gLLM, LoongServe, DistServe, Sarathi, Sarathi-Serve and PipeInfer figures come from abstracts only, and the DéjàVu figures came from search-result summaries of its ar5iv page.
- I found no chunk-size sweeps on AMD gfx906, and none for hybrid linear-attention/MoE models under PP. The illustrative model's c, a and d are assumptions.
- The cause of the target's 32k regression is not established. Candidates:
  - The real per-chunk fixed cost is larger than the engine's cost model assumes.
  - Small chunks lose efficiency, e.g. through fewer tokens per expert GEMM.
  - There is a per-chunk cost proportional to the prefix.
  - The cost model was fitted on short contexts only.

## 2. Asymmetric partitioning: using a different layer split (or work stealing) for prefill than for decode, including migrating the KV cache or recurrent state of boundary layers

### Takeaway
I found no system that uses a different layer split for prefill than for decode within one pipeline pair and then migrates the boundary layers' state. The closest systems:
- **Seesaw** switches from PP for prefill to TP for decode, reloading weights from CPU memory shards and re-sharding KV through CPU shared memory. It reports a 1.29-1.45x geometric mean on PCIe A10/L4 and does not quantify the re-sharding overhead.
- **LoongServe** uses elastic sequence parallelism with KV migration.
- **Bamboo** computes a neighbour stage's layers inside pipeline bubbles (training only).
- **TD-Pipe** steals work between batches during decode.

On the target, migrating boundary-layer KV or recurrent state is cheap: tens of MiB, a few milliseconds. The illustrative model, however, says a 24/24 prefill split adds only about 1-4 percentage points once chunking is optimized. Card 1's slack under 27/21 is exactly what lets a decreasing chunk schedule hide the drain. The real costs of a prefill-only split are VRAM for duplicated boundary-layer weights and the risk of disturbing the decode-optimal placement.

### Cited Findings
- [paper] Seesaw uses PP for prefill, because TP's per-layer all-reduce grows with the tokens processed and "Tensor parallelism performs significantly worse than pipeline parallelism" in prefill. It uses TP for decode, because TP shards weights and cuts per-GPU weight traffic, whereas PP's micro-batches reload weights. All-reduce is most costly on PCIe; the paper cites PCIe 4.0 at "16 GiB/s" versus NVLink at "600 GiB/s". — [Seesaw (arXiv 2503.06433)](https://arxiv.org/html/2503.06433)
- [paper] On a strategy change, Seesaw reloads model weights from CPU memory shards and re-shards the KV cache through CPU shared memory. Tiered KV buffering keeps prefill-produced KV in CPU memory. Transition-minimizing scheduling switches prefill -> decode only when the CPU KV buffer is full, and decode -> prefill only after it has been fully moved to the GPU. Swap-out overlaps prefill compute via pinned memory, swap-in runs in a background prefetcher thread, and the CPU-side KV layout is HND. The paper allocates 80 GiB of CPU memory per GPU. — [Seesaw](https://arxiv.org/html/2503.06433)
- [measured] Against vLLM, Seesaw reports a 1.36x average and up to 1.78x overall. Per platform: A10 (PCIe) 1.45x geometric mean, up to 1.78x; L4 (PCIe) 1.29x, up to 1.52x; A100 with NVLink about +13%; A100 PCIe +46% / +30%. It reports no measured re-sharding or transition overhead. — [Seesaw](https://arxiv.org/html/2503.06433)
- [paper] Seesaw's cost model: throughput^-1 ∝ T_dm^linear / TP + (T_comp^linear + T_dm^attn + T_comp^attn) / (DP*TP*PP) + T_nw(TP) / (PP*DP). Weight movement scales down only with TP. — [Seesaw](https://arxiv.org/html/2503.06433)
- [abstract] LoongServe changes the degree of parallelism in real time, reducing KV-cache migration overhead and overlapping partial-decoding communication with compute. — [LoongServe (arXiv 2404.09526)](https://arxiv.org/abs/2404.09526)
- [abstract] DistServe jointly optimizes resource allocation and parallelism strategy per phase and places the phases according to cluster bandwidth to minimize the communication that disaggregation causes. — [DistServe (arXiv 2401.09670)](https://arxiv.org/abs/2401.09670)
- [paper; training] Bamboo makes each node also run some of its neighbour's layers. The forward redundant computation is scheduled into pipeline bubbles, and the part that does not fit is overlapped with normal computation. It reports 3.7x training throughput over checkpointing and 2.4x lower cost than on-demand instances. — [Bamboo (NSDI 2023)](https://usenix.org/conference/nsdi23/presentation/thorpe)
- [abstract] TD-Pipe uses inter-batch work stealing to rebalance decode workloads between batches and reduce bubbles. — [TD-Pipe (arXiv 2506.10470)](https://www.arxiv.org/abs/2506.10470)
- [design] SGLang supports uneven splits via `SGLANG_PP_LAYER_PARTITION` and advises putting the larger partition on the higher PP rank. The split is a launch parameter, not a per-phase one. — [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html)
- [paper] Medha's KV-Cache Parallelism shards one sequence's KV cache along the sequence dimension. The query is replicated to each device, partial attention is computed locally, and the results are merged with online softmax. This is an alternative to moving KV, but it needs a per-layer exchange in decode. — [Medha](https://arxiv.org/html/2409.17264v5)
- [design] Mooncake's layer-wise prefill launches each layer's KV store asynchronously as soon as that layer's attention finishes, streaming KV off the GPU while later layers compute. — [Mooncake](https://arxiv.org/html/2407.00079)

### Inferences
- **What a prefill-only split needs (derived).** Take, say, 24/24 or 23/25 for prefill and 27/21 for decode:
  - The moved layers' weights must be resident on both cards during prefill, or streamed. If those layers' experts are streamed from host anyway, only their dense/attention weights need a second copy.
  - After the last chunk, the moved layers' state must be migrated to the decode owner through host memory: KV for full-attention layers, which scales with prompt length, and recurrent or conv state for linear-attention layers, which is fixed-size.
  - The decode owner must have the KV space reserved.
- **Migration volume.** A full-attention layer needs 2 * n_kv_heads * head_dim * bytes * N. With example dimensions of 2 KV heads x 256 at fp16 (not the model's confirmed configuration), 16k tokens gives 32 MiB per layer. Recurrent state is megabytes regardless of N.
  - For 3 boundary layers, D2H plus H2D at about 12 GB/s takes roughly 5-20 ms, which is negligible against 8-14 s of idle.
  - It can also be hidden Mooncake-style: stream each chunk's boundary-layer KV to pinned host memory as card 1 produces it, so only the last chunk's slice remains at the end.
- **Value (illustrative model, ASSUMED parameters).** DP-optimized 27/21 versus DP-optimized 24/24:
  - 16k: +13.0% versus +14.2% at c = 1.5 s, and +23.1% versus +26.5% at c = 0.5 s.
  - 32k: +9.1% versus +11.3% at c = 1.5 s.
  - The benefit grows as the per-chunk fixed cost shrinks. As c approaches 0 the bound is 27/48 versus 24/48 of the work, i.e. up to about 11%.
  - Priority order: (1) cut the per-chunk fixed cost (section 3), (2) apply DP chunking, (3) only then try a prefill-specific split.
- **Direction of a prefill split.** When cost depends on position, the heavier stage should be the later one. This is consistent with SGLang's rule.
  - If card 1 is the bottleneck, the exposed non-overlapped piece is the first chunk on card 0, which is the cheapest because its prefix is empty.
  - If card 0 is the bottleneck, the exposed piece is the last chunk on card 1, which is the costliest.
  - So if a split is tried, test 23/25 (card 1 heavier) as well as 24/24.
- **Cheaper variant: drain-phase work stealing (Bamboo-style redundancy).** Keep 27/21, and change only the final chunk.
  - **How it works:** card 0, which is idle during the drain, also runs the first r layers of card 1's range, then hands off at layer 27 + r.
  - **Requirements:** card 0 needs r replicated layers, plus a copy of those layers' accumulated KV/state from card 1. That copy can overlap with card 0's own 27 layers of the last chunk. Afterwards the last chunk's slice is copied back, so decode keeps 27/21 unchanged.
  - **Saving:** about r/21 of the drain; r = 3 gives roughly 14% of the drain.
  - A mirror-image fill-phase variant pays off only if card 1 is the bottleneck.
- **Why 24/24 slowed decode is probably not compute balance.** In single-stream PP decode the two cards run one after the other, so per-token time is roughly the sum regardless of the split. The 12% loss with 24/24 more likely comes from memory placement (what fits resident on each card). Any prefill-only replicas must therefore be evictable before decode.
- **Not applicable:** Seesaw's TP-for-decode and Medha's KVP. Both need per-layer cross-card exchanges, which over host-bounced PCIe 3.0 means two host round trips per layer per token in single-stream decode.

### Gaps
- No published measurement exists of boundary-layer KV/state migration cost for a per-phase layer re-split, and Seesaw does not quantify its re-sharding overhead.
- I found no source on migrating linear-attention (recurrent) state between devices.
- Unknown on the target: the VRAM headroom for replicating 2-3 boundary layers, and whether those layers' experts are resident or streamed.

## 3. Overlap techniques: micro-batching within a chunk, double-buffered hand-offs over host memory, and overlapping the next chunk's expert streaming with current compute

### Takeaway
Activation hand-offs on this box are small (tens of MiB per chunk, about 5-10 ms over PCIe 3.0), so double-buffering them is cheap insurance rather than the main win. The bigger lever is hiding the fixed per-chunk cost (expert passes or streaming) behind compute, because the pipeline overhead above the ideal scales with sqrt(c): T* ≈ B0 + c1 + 2*sqrt(c0*B1). Published mechanisms worth copying:
- SGLang: non-blocking P2P sends with deferred waits and a dedicated D2H copy stream.
- Mooncake: per-layer asynchronous KV load and store.
- Seesaw: pinned-memory asynchronous swap with a background prefetcher.
- llama.cpp: op-offload of CPU-resident expert weights to the GPU for batches of at least 32 tokens.
- Klotski: expert-aware multi-batch I/O-compute planning.

Splitting a chunk into micro-batches for one request is just finer chunking. It pays only if the sub-chunks share a single pass over the experts.

### Cited Findings
- [design] SGLang's `async_send` returns a `P2PWork` handle, and the wait is deferred to `_pp_commit_comm_work`, so the CPU can schedule the next batch while data is in flight. Separate `default_stream`, `forward_stream` and `copy_stream` (for D2H) are used. `_pp_launch_batch` runs the current micro-batch while `_pp_process_batch_result` handles the previous one on the CPU. — [LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline); [SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html)
- [design] Mooncake's per-layer pipeline waits for layer l's KV load, launches the load for layer l+1, launches layer l's KV store asynchronously after attention, and waits for all stores at the end. Prefill time then approaches the larger of the load time and the compute time. — [Mooncake](https://arxiv.org/html/2407.00079)
- [paper] Seesaw overlaps swap-out with prefill compute via pinned memory, runs swap-in in a background prefetcher thread, and uses an HND layout in CPU memory for bandwidth efficiency. — [Seesaw](https://arxiv.org/html/2503.06433)
- [snippet] DéjàVu streams each microbatch's KV cache between GPU and CPU (microbatch swapping) instead of reserving GPU memory for every microbatch, for up to 1.8x throughput. — [DéjàVu (ar5iv)](https://ar5iv.labs.arxiv.org/html/2403.01876)
- [snippet; community guide] llama.cpp's op offload moves CPU-resident weights to the GPU and runs the prompt there once a batch has at least 32 tokens; `GGML_OP_OFFLOAD_MIN_BATCH` overrides this. The physical batch `-ub` (default 512) sets how much data moves per pass. ik_llama.cpp reportedly uses a threshold of 32*total_experts/active_experts. The default and the environment variable were not verified against the source. — [Hugging Face community guide (Jan 2026)](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
- [snippet] Klotski: when MoE experts are offloaded, per-expert compute is often shorter than the I/O to load the expert, which creates bubbles. More batches activate more experts and lengthen loading. Klotski orders work by expert activation across batches, with an I/O-compute planner and an expert prefetcher. Its claimed "up to 85.12x" throughput comes from a secondary site and is unverified. — [Klotski (arXiv 2502.06888)](https://arxiv.org/html/2502.06888v1)
- [measured] Very fine slicing has an efficiency floor. TeraPipe's 128-slice uniform scheme underutilized V100s, and Medha measured about 11% overhead for 32-token versus 2048-token chunks at 1M context on H100. — [TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988); [Medha](https://arxiv.org/html/2409.17264v5)
- [paper] Medha distinguishes SPP, which overlaps chunks of the same request, from micro-batching, which fills bubbles with other requests. — [Medha](https://arxiv.org/html/2409.17264v5)

### Inferences
- **Hand-off budget.** At 8192 tokens a hand-off is 32-64 MiB (fp16 or fp32 at d_model 2048), about 3-6 ms per direction. Double-buffering it is worth doing, but it cannot explain seconds of idle. Implementation checklist:
  - two pinned host slots per direction;
  - D2H on card 0's copy stream, signalled by an event;
  - H2D on card 1's copy stream, or zero-copy reads from pinned memory;
  - card 0's compute stream starts chunk i+1 immediately;
  - no device-wide syncs.
  - Check a trace for any gap between card 0's end of chunk i and its start of chunk i+1. A gap means the hand-off is serialized.
- **Overlapping expert streaming.** If the fixed per-chunk cost is mostly weight streaming, prefetch layer l+1's experts into a second buffer while computing layer l. A chunk then costs sum_l max(compute_l(n), io_l) + c_rest instead of the full sum.
  - This creates a minimum useful chunk size n_bal ≈ io_l / per-token compute_l. Chunks below n_bal are I/O-bound and waste the fixed cost.
  - The DP cost model should use this max form, and n_min (section 1) should be at least n_bal.
  - Cutting c from 1.5 to 0.5 s moves the illustrative 16k optimum from about 42 s to about 36 s. That is a larger effect than any split change.
- **Concurrent streaming from both cards.** Both cards share host memory bandwidth and possibly a root complex. Measure aggregate H2D bandwidth with both cards active before assuming 2 x 12 GB/s.
- **Micro-batching within a chunk.** Processing sub-chunks layer-major (same weights) delays their hand-off until all of them finish, so the next stage gains nothing. Processing them one after another re-pays the fixed cost. It wins only if the experts stay resident or cached across sub-chunks, as in Klotski's expert-aware ordering. Otherwise the DP's chunk sizes are the right granularity.
- **Use the drain idle.** Card 0's drain time can restore the decode-resident expert set or run the first chunk of a queued second request; the latter is the multi-request bubble-filling of Sarathi, SGLang and gLLM.

### Gaps
- I did not retrieve details of MoE-Lightning, FlexGen or MoE-Gen. Klotski's numbers and the llama.cpp op-offload threshold come from secondary sources.
- I found no data on concurrent PCIe 3.0 H2D bandwidth for 2x MI50, or on HIP copy-engine and stream concurrency on gfx906.

## 4. Power-capped execution: DVFS for LLM inference, memory-clock vs core-clock trade-offs, per-phase power steering, and MI50 / Vega 20 controls

### Takeaway
All sources agree that prefill is the compute-bound, power-sensitive phase and decode is nearly insensitive:
- Splitwise saw almost no token-phase latency impact from capping an H100 by more than 50% (700 to 350 W).
- POLCA reclaimed up to 20% of power for at most 7% loss on A100 inference.
- An MI50 owner measured, from 190 to 100 W, token generation at 97.5% and prompt processing at 87%; at 50 W, pp was 58% and tg 70%.

Under a fixed 75 W cap there are four levers:
1. **Undervolt**, so the same watts buy more sclk. On Radeon VII, -135 mV cut load power about 20% at equal clocks. The MI50 VBIOS is RSA-signed, but PowerPlay tables can be edited at runtime with UPP.
2. **Move power in time** from decode to prefill.
3. **Move power away from the non-critical pipeline stage** (card 1 during prefill), the Perseus principle.
4. **Prefer a frequency ceiling** over a reactive power cap for predictable chunk times.

Lowering the HBM clock to fund sclk (the Harmonia idea) is unquantified on Vega 20. MI50 data shows +2-5% pp from a higher mclk on an MoE model, so this one needs an A/B test.

### Cited Findings
#### Phase sensitivity to power and frequency (NVIDIA datacenter studies)
- [measured; A100 only] Prompt-phase power spikes "consistently occur at the start of every inference request, often going beyond GPU's TDP values". Token-phase power is lower and steady. Power caps act mainly on the prompt phase, while frequency caps reduce power in both phases. — [POLCA (arXiv 2308.12908, ar5iv)](https://ar5iv.labs.arxiv.org/html/2308.12908)
- [measured; A100] Frequency capping on inference: "significant power (up to 20%) can be reclaimed for minimal performance loss (maximum up to 7%)". BLOOM lost 5% at a 13% peak-power reduction, GPT-NeoX lost nothing, larger models were more sensitive, and smaller inputs lost less. — [POLCA](https://ar5iv.labs.arxiv.org/html/2308.12908)
- [measured] Production inference clusters peak at 79% of provisioned power, about 21% headroom. POLCA deploys 30% more servers, capping low-priority work at 1275 MHz at T1 = 80% and at 1110/1305 MHz (low/high priority) at T2 = 89%. Low-priority throughput fell by under 2%. This is the work published at ASPLOS 2024 as "Characterizing Power Management Opportunities for LLMs in the Cloud". — [POLCA](https://ar5iv.labs.arxiv.org/html/2308.12908); [ASPLOS'24 paper PDF](https://foci.uw.edu/papers/asplos24-llmpower.pdf); [MSR summary](https://www.microsoft.com/en-us/research/?p=1016907)
- [measured; H100] The token phase showed "almost no latency impact when power capping by over 50% (i.e., 700 to 350W)". The prompt phase is highly sensitive (figure only, no text numbers). Insight VI: "While the prompt phase utilizes the power budget of the GPU efficiently, the token phase does not." — [Splitwise (arXiv 2311.18677, ar5iv)](https://ar5iv.labs.arxiv.org/html/2311.18677)
- [measured] Splitwise-HHcap caps token machines to 70% of rated power (each GPU at 50%) and leaves prompt machines uncapped. At iso-throughput it matches Baseline-H100 at about 25% lower power, although the conclusion cites 15%. Prompt throughput drops beyond 2048 batched prompt tokens, so prompt batching is capped at 2048 tokens. — [Splitwise](https://ar5iv.labs.arxiv.org/html/2311.18677)
- [measured; Llama-2 70B, DGX-H100, sweep 800-1980 MHz] TTFT gets more frequency-sensitive as input length grows, while TBT's frequency response barely changes. Power can drop about 20% for most configurations with no measurable latency or throughput impact. 1.6 GHz instead of "2GHz" gives about the same throughput at "less than 80%" of the energy. Halving frequency cuts throughput by about 20% for small inputs and outputs. — [Towards Greener LLMs (arXiv 2403.20306)](https://arxiv.org/html/2403.20306)
- [measured/claim; H100, Llama2-70B, vLLM] DynamoLLM selects instance count, TP degree and GPU frequency with a MILP. Frequency is set every ~5 s epoch, TP every ~5 min and scaling every ~30 min. Energy-optimal configurations include TP2 at 1.2 GHz (short-short), and "the lowest power configuration that meets SLOs ... is not the energy-optimal one". It claims 53% energy, 38% carbon and 61% cost savings; the excerpt itself shows a 38.5% reduction in server count. — [DynamoLLM (arXiv 2408.00741)](https://arxiv.org/html/2408.00741)
- [measured; A100] throttLL'eM predicts throughput (iterations per second) with a gradient-boosted tree from batch size, KV usage and frequency, then binary-searches the lowest frequency that meets TBT and E2E SLOs, in 15 MHz steps. The energy-efficiency sweet spot is about 1050 MHz (+37.4% efficiency at maximum batch), and below 840 MHz the lower power is offset by lower throughput. It reports up to 43.8% lower energy and at least 1.71x efficiency versus Triton. It does not throttle prefill. — [throttLL'eM (arXiv 2408.05235)](https://arxiv.org/html/2408.05235)
- [paper] TAPAS: prefill is more sensitive to GPU frequency. Lower TP raises per-GPU power (most in prefill) and per-GPU temperature (most in decode). Larger decode batches raise memory temperature. — [TAPAS (arXiv 2501.02600)](https://arxiv.org/html/2501.02600v1)

#### Frequency-control mechanics and overheads
- [paper] Power capping is reactive, so prompt-phase peaks can exceed the cap. Frequency capping is proactive, and the paper recommends it for reliable control at the cost of performance throughout. Out-of-band caps take up to 40 s to take effect, while the powerbrake (288 MHz) takes 5 s. — [POLCA](https://ar5iv.labs.arxiv.org/html/2308.12908)
- [measured] Setting GPU frequency "takes around 50-80ms" versus a 20-30 ms decode iteration, "potentially doubling the latency of individual inference steps". — [DynamoLLM](https://arxiv.org/html/2408.00741)
- [measured] throttLL'eM reports about 8 ms per GPU to set a new frequency, off the critical path. Elsewhere it says frequency switching averages about 200 ms against an average prefill of about 175 ms, which is why it does not raise frequency for single prefills. The paper itself gives both figures, so they conflict. — [throttLL'eM](https://arxiv.org/html/2408.05235)

#### Compute vs memory power balancing
- [paper; AMD Research collaboration] Harmonia (ISCA 2015) builds predictors of an application's sensitivity to compute frequency, number of active CUs and memory bandwidth. A two-level scheme uses them to coordinate GPU and memory power states per phase, measured on a commodity GPU. Its numbers were not retrieved. — [Harmonia (DOI 10.1145/2749469.2750404)](https://doi.org/10.1145/2749469.2750404)
- [measured; Radeon VII, 3DMark] Raising HBM2 from 1100 to 1200 MHz at 1000 mV and 1854 MHz moved GT1 power from 301 to 306 W. The measurement type (card or wall) is not stated. — [Legit Reviews](https://www.legitreviews.com/amd-radeon-vii-16gb-video-card-review_210489/14)
- [community; 4x MI50 32GB, ollama, gpt-oss:120b] At a 178 W cap:
  - Raising mclk from 1000 to 1180 MHz lifted pp from 2562 to 2623 t/s (+2.4%) at sclk 1800, and from 2679 to 2810 t/s (+4.9%) at sclk 2000. tg rose by +4.7% and +5.0% respectively.
  - Raising sclk from 1800 to 2000 MHz at mclk 1000 lifted pp by +4.6%.
  - Caps of 178, 225 and 300 W gave the same pp at 2000/1000 (2679, 2684 and 2682 t/s), so the cards were not power-limited at 178 W or above for this workload.
  — [evilJazz MI50 gist](https://gist.github.com/evilJazz/14a4c82a67f2c52a6bb5f9cea02f5e13)

#### Pipeline-stage-aware power
- [measured; training] Perseus finds "intrinsic energy bloat" from computation imbalance across pipeline stages. It slows each non-critical computation so that the critical path does not change, using a graph-cut time-energy frontier. It saved up to 28.5% energy on real GPUs and 30% in emulation. The code is open source in Zeus. — [Perseus (arXiv 2312.06902)](https://arxiv.org/abs/2312.06902)

#### MI50 / Vega 20 controls and owner reports
- [docs] `pp_od_clk_voltage` on Vega20 shows OD_SCLK (min/max), OD_MCLK (max only on Vega20) and OD_VDDC_CURVE (3 frequency/voltage points), plus OD_RANGE. To edit:
  - set `power_dpm_force_performance_level` to `manual`;
  - write `s 0|1 <MHz>`, `m 1 <MHz>` or `vc <point 0-2> <MHz> <mV>`;
  - commit with `c`, reset with `r`.
  - The whole-curve `vo` offset command applies only to newer ASICs.
  — [Linux amdgpu power docs](https://docs.kernel.org/gpu/amdgpu/thermal.html)
- [docs] `power_dpm_force_performance_level` accepts `auto`, `low`, `high`, `manual`, `profile_standard`, `profile_min_sclk`, `profile_min_mclk` and `profile_peak`. The `pp_dpm_sclk/mclk/socclk/fclk/pcie` files mask the enabled levels in manual mode (fclk exists on Vega20 and later). `pp_power_profile_mode` selects or customizes DPM heuristics. hwmon exposes `power1_average` ("average power used by the SoC", in µW), `power1_cap`, `power1_cap_min` and `power1_cap_max`, plus `temp[1-3]_input/crit/crit_hyst/emergency` (temp2 and temp3 only on SOC15 dGPUs). — [Linux amdgpu power docs](https://docs.kernel.org/gpu/amdgpu/thermal.html)
- [docs] rocm-smi CLI options:
  - `--setslevel` / `--setmlevel` set MHz and mV for a level, and `--setvc` changes "SCLK Voltage Curve (MHz mV) for a specific point".
  - `--setsrange` / `--setmrange` set min/max clocks.
  - `--setpoweroverdrive` sets "the maximum GPU power ... in Watts".
  - `--setperfdeterminism` sets a "clock frequency limit to get minimal performance variation".
  - `--showpower` reports "socket graphics package power".
  - Warnings: "most workstation and server GPUs cannot use OverDrive"; OverDrive needs amdgpu ppfeaturemask bit 14; and "Operating the GPU outside of specifications can cause irreparable damage to your hardware".
  — [ROCm SMI README](https://github.com/ROCm/rocm_smi_lib/blob/develop/python_smi_tools/README.md)
- [community] MI50 32GB VBIOS variants:
  - Original MI50: 225 W, 930/350-1725/1000 MHz (min sclk/mclk - max sclk/mclk), idle 17-21 W.
  - Radeon Pro V420 ROM: 178 W, 925/350-1800/1000 MHz. "The 178 W power cap does cause a negligible 1% performance drop" (vkpeak).
  - VBIOS editing "will not work on the MI50 due to the RSA signature checks", but UPP edits PowerPlay tables at runtime. Editable fields include SmallPowerLimit1/2, BoostPowerLimit, SocketPowerLimitAc0/Dc, the gfx/uclk frequency tables and DcModeMaxFreq. The author warns "THIS WILL DESTROY YOUR CARDS IF USED INCORRECTLY".
  - Writing pp_table raised idle power by about 3 W and disabled dynamic PCIe link switching.
  - A 16 GB section by another contributor: Vcore is 0.743 V at idle and 1.118-1.162 V at 1700 MHz; voltage units are 0.25 mV; SCLK DPM levels are 859-1700 MHz and MCLK levels 350/800/1000 MHz (Pro VII Lenovo BIOS, unverified). No undervolt results are given.
  — [evilJazz MI50 gist](https://gist.github.com/evilJazz/14a4c82a67f2c52a6bb5f9cea02f5e13)
- [community; via AI-written mirror] "MI50 power curve tests" by u/Atretador (r/LocalLLaMA, 2026-07-25). Setup: MI50 16GB, llama.cpp gfx906 Docker image on ROCm 6.3.3, Qwen3.6-35B-A3B IQ4_NL with 21 MoE layers on the CPU, average of 3 runs.

  | Power limit | pp (t/s) | tg (t/s) |
  |---|---|---|
  | 190 W | 691.28 | 32.79 |
  | 100 W | 603.08 (87%) | 31.98 (97.5%) |
  | 50 W | 401.14 (58%) | 22.92 (70%) |
  | "20 W" | 366.05 (53%) | 20.80 (63%) |

  "Real power usage varies wildly": the 20 W setting drew 25-56 W. One of the three 190 W runs failed. — [Prismix mirror](https://prismix.dev/news/afa711088a25) (original: [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1v6ns73/mi50_power_curve_tests/), not fetched directly)
- [measured; Radeon VII, same Vega 20 silicon] At 1801 MHz core and 1000 MHz HBM, cutting voltage from 1069 to 934 mV (with a +20% power limit) dropped GT1 power from 342 to 291 W with the score unchanged (GPU score 26,941 -> 27,240). The review summarizes 1069 -> 934 mV as 342 -> 274 W, about 20% less; the 274 W figure is the 934 mV row at 1854/1100 MHz. AMD reportedly suggested 900 mV. — [Legit Reviews](https://www.legitreviews.com/amd-radeon-vii-16gb-video-card-review_210489/14)
- [snippet; community] Einstein@Home users report 319 W stock versus 251 W at 950 mV / 1750 MHz / 1100 MHz memory on Radeon VII (-21%), and say core voltage and clock drive most of the savings. — [Einstein@Home thread](https://einsteinathome.org/goto/comment/171321)

### Inferences
- **75 W is deep in the power-limited regime.** In the gist's MoE workload the MI50 was not power-limited at 178 W or above, but at 50-100 W prompt processing fell to 58-87% of the 190 W figure. Prefill throughput is concave in power: 50 -> 100 W gave +50% pp, while 100 -> 190 W gave only +15%. So every watt freed elsewhere converts efficiently into prefill sclk at 75 W.
- **The idle floor is a large share of 75 W.** The MI50 32GB idles at 17-21 W, roughly a quarter of a 75 W budget. Savings on non-sclk power (HBM, fabric, SoC clocks) are leveraged.
  - Whether HBM power sits inside the capped "socket" power domain is not documented in the sources; see Gaps.
- **Undervolting.** Dynamic power is roughly proportional to V^2*f. At a fixed cap, lowering V at the operating point frees power that the SMU turns into higher sclk. The frequency gain is smaller than the power saved, because voltage rises along the curve.
  - The Radeon VII result (about -20% power at equal clocks) suggests a prefill gain in the ~10% class at 75 W is plausible but unmeasured on MI50.
  - Route on the target: first `cat pp_od_clk_voltage` to see whether OD_VDDC_CURVE is exposed (requires ppfeaturemask bit 14; server SKUs often hide OD). Otherwise UPP PowerPlay edits are the documented MI50 workaround for limits and clocks.
  - Validate each step with a deterministic-output check, under the existing GPU safety wrapper.
- **Memory clock A/B test (prefill only).** In manual mode, mask `pp_dpm_mclk` to the 800 MHz level during prefill and compare prefill tok/s and sclk at 75 W. Also try fclk and socclk masks (pp_dpm_fclk exists on Vega20).
  - Hypothesis: this helps when large chunks keep the expert GEMMs compute-bound, and hurts small chunks or memory-heavy layers.
  - The +2-5% pp the gist saw from a higher mclk is a warning sign that MoE prefill on MI50 is partly memory-sensitive.
- **Per-phase power steering in time.**
  - **Prefill:** raise the cap, e.g. 85-95 W, but only if the thermal model in section 5 allows it.
  - **Decode:** lower it, since decode is memory-bound. tg held 97.5% at 100 W versus 190 W, but fell to 70% at 50 W, so the decode cap must stay above the decode knee; measure it, likely around 60-75 W.
  - Write `power1_cap` (µW) or use `rocm-smi --setpoweroverdrive` at the phase boundaries. Switching costs tens to hundreds of milliseconds on NVIDIA and is unmeasured on amdgpu, which is negligible next to 40-90 s prefills.
- **Per-stage steering in space (Perseus principle).**
  - **The idea:** in steady-state prefill, card 1 has about 22% slack per chunk (21 vs 27 layers), so its sclk or cap can drop without lengthening the critical path. That reduces heat, and helps card 0 only if the two cards share a power or airflow budget.
  - **The interaction:** the DP's decreasing schedule uses card 1's slack to hide the drain, so slowing card 1 erodes that benefit. Evaluate both together by making b1 depend on card 1's clock in the DP.
- **Frequency ceiling versus power cap.** POLCA found frequency capping more predictable, and the MI50 owner saw actual draw swing widely around a power limit.
  - A fixed sclk ceiling (manual mode with a `pp_dpm_sclk` mask or an OD_SCLK max), chosen so prefill lands at 75 W or below, gives deterministic chunk times, which the cost model needs.
  - Keep `power1_cap` as a backstop.
- **Decode is a low-duty phase per card.** Single-stream PP decode alternates the cards (roughly 27/48 and 21/48 duty), so each card's average decode power is well below its cap. That is natural thermal headroom.
- **Operational note.** Clock, voltage and cap changes on the production cards need the user's explicit OK and should run through the existing GPU safety wrapper.

### Gaps
- I found no MI50/gfx906-specific undervolting results, and it is unknown whether the MI50 exposes OD_VDDC_CURVE in `pp_od_clk_voltage`. ROCm SMI says most server GPUs cannot use OverDrive.
- `power1_cap_min` for the MI50 is unknown.
- No source isolates HBM2 power on Vega 20, or says whether the "socket" power the cap measures includes HBM.
- Frequency and power-cap switching latency on amdgpu is undocumented.
- The kernel docs do not describe the Vega 20 `pp_power_profile_mode` COMPUTE heuristics.
- Harmonia's quantitative results were not retrieved.
- The MI50 power-curve data comes through an AI-written mirror of one Reddit post. That setup has CPU-offloaded MoE layers, and its actual power draw varied widely.

## 5. Thermal-aware scheduling for passively cooled cards (duty cycling, sustained vs burst power)

### Takeaway
LLM-specific thermal scheduling work is datacenter-scale. TAPAS does thermal- and power-aware placement, routing and reconfiguration; it puts GPU throttling at about 85 °C and cuts thermal throttling events by 97%. The classic single-device idea is computational sprinting: briefly exceed sustainable power, relying on thermal capacitance. On this box the user's 80 °C junction watchdog binds before the MI50's own throttling (an owner reports sclk halving above about 95 °C junction). The useful pattern is therefore a predictive per-chunk governor:
- predict prefill duration from the chunk cost model;
- fit a first-order thermal model per card;
- choose a steady cap, or pause at chunk boundaries, so that junction temperature reaches the soft limit no earlier than the end of the prefill;
- treat decode, which is memory-bound and alternates cards, as the cool-down phase.

### Cited Findings
- [paper] TAPAS (ASPLOS 2025) uses historical temperature and power data and SaaS workload flexibility to place VMs, route requests and reconfigure instances. GPUs throttle above about 85 °C. In simulation it cuts maximum temperature by 17% and peak row power by 23% (Section 5.2 says 15% and 24%). It cuts thermal throttling events by 97% and power throttling events by 99%, and supports up to 40% more servers. Its temperature model is a steady-state regression on inlet temperature and load (MAE under 1 °C) using 10-minute telemetry, so transients are not characterized. — [TAPAS (arXiv 2501.02600)](https://arxiv.org/html/2501.02600v1)
- [measured] Inference power spikes last under one second and come at the start of each request (prompt phase), while token-phase power stays stable and low. Spikes are uncorrelated across servers, so cluster peaks are lower than single-server peaks. — [POLCA](https://ar5iv.labs.arxiv.org/html/2308.12908)
- [paper] Computational sprinting (HPCA 2012 Best Paper) runs a chip well above its sustainable thermal budget for short bursts, relying on thermal capacitance. Heat takes time to build, and capacitance, for example phase-change material, sets how long a sprint can last. An ASPLOS 2013 follow-up tested this on real hardware. — [Computational Sprinting (Penn repository)](https://repository.upenn.edu/cis_papers/704); [ASPLOS'13 testbed paper](https://acg.cis.upenn.edu/milom/papers/asplos13_sprinting_testbed.pdf)
- [community] The MI50 16 GB section of the gist reports:
  - junction temperatures above about 95 °C drop SCLK from 1700 MHz to about 860 MHz, "halving throughput";
  - "Proper waterblock TIM is critical";
  - FanTargetTemperature is 95 °C.
  The main gist adds that round-robin inference across GPUs eases hotspot heating. — [evilJazz MI50 gist](https://gist.github.com/evilJazz/14a4c82a67f2c52a6bb5f9cea02f5e13)
- [docs] amdgpu exposes `temp[1-3]_input` (temp2 and temp3 only on SOC15 dGPUs) with `_crit`, `_crit_hyst` and `_emergency` (ASIC shutdown) thresholds, plus `power1_average`. — [Linux amdgpu power docs](https://docs.kernel.org/gpu/amdgpu/thermal.html)
- [measured] Chunked prefill with preemption gives large tail-latency gains. Medha reports 5.7x throughput and 30x / 174x lower median and tail latency than non-preemptive systems, which shows that chunk boundaries work as preemption points. — [Medha](https://arxiv.org/html/2409.17264v5)

### Inferences
- **Thermal model and sprint budget (derived).** Use a first-order model T(t) = T_amb + R*P + (T0 - T_amb - R*P)*e^(-t/tau).
  - Fit R and tau per card from a logged step test under the existing watchdog, e.g. hold 75 W and then 90 W while logging junction temperature at 1 Hz.
  - The longest time at power P before reaching T_lim is t_max = -tau * ln((T_amb + R*P - T_lim) / (T_amb + R*P - T0)), valid when T_amb + R*P > T_lim.
  - If tau is minutes, a 40-90 s prefill at a raised cap can be absorbed. If it is around 10-20 s, sprinting buys little.
- **Prefer steady power to burst-then-throttle.** Prefill speed is concave in power (see the MI50 table in section 4). For a given thermal budget, a steady cap chosen so the temperature just reaches the soft limit at the predicted end of the prefill beats a full-power burst followed by throttling or pauses. The chunk cost model already predicts prefill duration, so a governor can pick that cap per request from (T0, predicted duration, R, tau).
- **Chunk boundaries as safe points (duty cycling).** When junction temperature approaches a soft threshold below 80 °C (e.g. 75 °C), the scheduler should lower the cap or pause between chunks rather than let the watchdog kill the job. KV and recurrent state stay resident, so resuming is free.
- **Placement.** Which physical card hosts the 27-layer stage is a free choice. Put the heavier prefill stage on the better-cooled card (e.g. upstream in the airflow). Decide by logging both cards' junction temperature under identical load.
- **Memory temperature.** TAPAS saw decode batch size raise memory temperature. Include the HBM sensor in the watchdog (on SOC15 dGPUs temp3 is typically the memory sensor; check the `temp*_label` files).
- **Decode as cool-down.** In decode each card runs at about half duty and decode tolerates a lower cap. A reduced decode cap gives thermal recovery between prompts, which supports a higher prefill cap for the next prompt.

### Gaps
- I found no measured thermal time constants or thermal resistance for passively cooled MI50s, and no LLM paper on duty cycling for a passively cooled single box. The sprinting literature is CPU and mobile.
- TAPAS works on 10-minute telemetry, so it does not characterize the second-scale transients that matter here.
- It is undocumented how the Vega 20 SMU's multiple PowerPlay limit fields (SmallPowerLimit1/2, BoostPowerLimit, SocketPowerLimitAc0/Dc) map to short-term versus sustained power limits.
