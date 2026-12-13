# Exact kernels can nearly double MI50 prefill

Getting past **1000 tok/s at 32k** on this box means cutting **card 0's measured 1.79 ms per prompt token to about 0.95 ms**. Card 1's 1.46 ms has to stay under the same figure, and the pipeline drain has to stay near 5%. That is a 1.9x cut, and no single technique delivers it. The ranked exact stack below projects to **0.87-1.21 ms/token on card 0, roughly 770-1100 tok/s**, so 1000 tok/s sits in the upper part of that range, with no margin.

The stack has five main parts:
- Ship the K1 sparse-attention kernel. It measured 2.5-2.7x on its slice with fp16 probabilities, and 1.95x in a variant whose accuracy matches FP32.
- Port mx-llama.cpp's gfx906 plane repack to the K-quant, Q8_0 and IQ4_NL tensors that this GGUF actually uses for its GDN, attention, shared-expert and down-expert weights. mx-llama.cpp measured +12-133% prefill on MI50 for these types.
- Rebuild the IQ2_S/IQ3_XXS/IQ3_S expert tile path around an exact 32-bit sign trick and grids held in LDS.
- Move the BF16-origin hyper-connection GEMMs from rocBLAS's v_fma_mix kernels to v_dot2.
- Replace the engine's `b + a·C` chunk cost model with a plan that knows about prefix growth and unequal stages, and that hides the per-chunk expert re-stream.

Two further reserves exist. A prefill-only layer rebalance adds 5-10% once card 1 has slack. Three lossy levers hold another ~5-12%: W8A8 hyper-connection GEMMs, coarser activation scales, and cross-layer index reuse.

Above ~100k tokens the quadratic lightning indexer adds about 0.1 ms/token per card even when fused, so exact prefill at 200k lands near 730-980 tok/s.

One precondition comes before all of it. NUMA node 1 holds **57.3 GB of its 62.9 GB**. That pressure already costs 10-30% on prefill and decode. It turned parking a 16k-token conversation into a 23.8 s operation, and once into a 60 s stall that killed the engine. The first fixes are a node-aware memory floor and a parking store that never allocates under pressure.

## Reaching 1000 tok/s means halving card 0's 1.79 ms per token

Measured on this box on 2026-11-08 at 32k with FP16 prompt GEMMs, **card 0 spends 1.79 ms per prompt token**:

| Card 0 slice | ms per token |
|---|---|
| Expert GEMMs | 0.56 |
| Sparse attention (gfx906 currently runs the FP32 decode kernel once per query) | 0.31 |
| GDN projections and recurrence | 0.35 |
| Hyper-connection read | 0.18 |
| Everything else | 0.39 |

**Card 1 spends 1.46 ms** per token.

In a two-stage pipeline where card 0 is the slower stage for every chunk, the makespan is card 0's total plus card 1's last chunk. With four 8192-token chunks that is 32,768 × 1.79 ms + 8,192 × 1.46 ms ≈ 58.7 s + 12.0 s ≈ 70.7 s. That is **at best ~460 tok/s**, before per-chunk fixed costs (my arithmetic). It matches the 355-382 tok/s logged at 32k on this box before the FP16 switch, scaled by that switch's +16-31%. A 1000 tok/s prefill of 32k takes 32.8 s. Even with the drain planned down to ~5%, **card 0 must reach about 0.95 ms/token**, and card 1 must not exceed that.

I read the tensor headers of the production GGUF this session ([local GGUF shard 1](file:///root/strata-ab/models/sc117-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf)). They explain the profile's shape and decide which kernels matter.

**Layer placement.** `full_attention_interval = 4` over 48 blocks puts six of the twelve attention layers on each card under the usual every-fourth-index placement. That is why card 1 needs only 18% less time per token despite carrying 22% fewer layers.

**Tensor formats:**
- Expert gate/up: IQ2_S in 20 layers, IQ3_XXS in 17, IQ3_S in 10, IQ4_XS in 1.
- Expert down: **IQ4_NL in 39 layers and Q2_0 in 9**.
- GDN qkv and z, and the attention projections: mostly Q6_K/Q5_K, with some Q4_K and IQ4_XS. Output projections are Q8_0.
- BF16: the router, every hyper-connection (Qwen's "Gated Residual") weight, the indexer projections and GDN α/β.
- A **28.8 GB IQ4_NL per-layer-embedding table** fills shard 2.

**Implied efficiencies** (my arithmetic):
- Expert GEMMs: 2.65 GOP per token in 0.56 ms, about **4.7 TOPS, or 15% of the 30.7 TOPS int8 dot4 peak at 1 GHz**.
- Hyper-connection read: about 0.71 GFLOP in 0.18 ms, about 3.9 TFLOP/s.
- GDN projections: 57.9 M MAC per layer per token. At the 20-27% of dp4a peak that dense MMQ reaches on gfx906 ([exabit tuning guide](https://github.com/exabit-io/llama.cpp-gfx906-tuning)), they account for most of the 0.35 ms GDN slice, leaving the token-sequential recurrence a small remainder.
- About 0.15 ms of the "rest" is attention, shared-expert and router GEMM work. The other ~0.25 ms is elementwise, quantization and routing work.

| Card 0 slice (ms per prompt token, 32k) | Measured 2026-11-08 | Exact-path estimate | Main levers (idea #) |
|---|---|---|---|
| Expert GEMMs (gate/up IQ2_S/IQ3_XXS/IQ3_S; down IQ4_NL/Q2_0) | 0.56 | 0.21-0.35 | 3, 2, 7 |
| Sparse attention (top-2048 gather; low end fp16-P K1, high end FP32-level K1) | 0.31 | 0.12-0.16 | 1 |
| GDN projections + recurrence | 0.35 | 0.19-0.27 | 2, 9 |
| Hyper-connection read | 0.18 | 0.09-0.12 | 6 |
| Rest (projections ~0.15, elementwise/quant/routing ~0.25) | 0.39 | 0.26-0.31 | 2, 6, 8 |
| **Card 0 total** | **1.79** | **0.87-1.21** | |
| **Card 1 total** | **1.46** | **0.71-0.98** | same levers |

Summing the per-idea estimates below gives the totals in the table. With a 5-8% drain, that is **roughly 770-1100 tok/s at 32k**. Card 1's projected slack is what makes a prefill-only rebalance (idea 11) worth another 5-10%.

So **1000 tok/s exact is an upper-range outcome**. It needs card 0 at about 0.95 ms/token, near the optimistic end of 0.87-1.21. That happens only if the repack port and the new IQ kernel land near the top of their ranges, or if the prefill-only rebalance closes the gap. At 200k the indexer's O(N²) work adds about 0.1 ms/token per card beyond its 32k cost, even fused and at an assumed 5 TFLOP/s. That puts exact prefill there at roughly 730-980 tok/s, with the indexer as the swing factor.

## Node 1's memory squeeze taxes every gain by 10-30%

**What was measured (2026-11-08).** The LXC may allocate only from **NUMA node 1, and Strata holds 57.3 GB of its 62.9 GB**. Under that pressure:
- **Prefill and decode ran 10-30% slower.**
- Parking a 16k-token conversation took **23.8 s**.
- One park **stalled for 60 s**. That tripped the engine's no-progress watchdog and forced a restart.

**State at the stall** (the engineer's log, 2026-11-08): node 1 had **244 MB free plus ~1.7 GB of inactive file cache**. About 1 GB was already parked, and a ~550 MB conversation was being added. A 550 MB park in 23.8 s runs at ~23 MB/s. The pinned copies logged on this box run at about 6 GB/s, so the park ran roughly 250x slower. Parking is bound by page reclaim, not by the copy (my inference).

**The guard is blind to node 1.** Strata's free-memory floor reads `MemAvailable` plus cgroup files and never consults `cpuset.mems` ([local conversation_memory.cpp](file:///root/strata-ab/src/Strata/src/core/conversation_memory.cpp)). Inside Docker, `MemAvailable` reports the host's 8.8 GiB, not node 1's real state.

**Prefill is exposed the same way.** Strata's prompt planner explicitly prices file-backed pages it expects the OS page cache to hold. When that "file set" outgrows the cache, each chunk re-reads it from the drive ([local prefill_plan.hpp](file:///root/strata-ab/src/Strata/include/strata/program/prefill_plan.hpp)). The per-layer-embedding rows of the 28.8 GB shard are also read per token through that cache ([local ple_reader.hpp](file:///root/strata-ab/src/Strata/include/strata/ngram/ple_reader.hpp)). Drive reads plus swap-ins of engine pages are therefore the likely mechanism behind the 10-30% slowdown. Confirm the split by counting major faults and drive bytes per prefill, with and without pressure.

**Fixes, in order.** All of these are CPU and configuration work.
1. **Make the floor node-aware.** Read `/sys/devices/system/node/node<N>/meminfo` for every node in `Mems_allowed` and count MemFree plus Inactive(file). The kernel documents that file as the node's memory distribution and utilization ([kernel ABI](https://www.kernel.org/doc/Documentation/ABI/stable/sysfs-devices-node)). The engineer's notes already plan this patch.
2. **Stop allocating at park time.** Reserve the parking pool at startup, sized by `--conversation-cache-mib` (already trimmed from 1536 to 1024 MiB as a mitigation). Alternatively, park into a preallocated NVMe file with O_DIRECT. Either way, parking never enters direct reclaim. Restoring 550 MB from NVMe still beats re-prefilling 16k tokens, which takes about 35 s at current speed.
3. **Give non-DMA memory somewhere else to live.** Only the user can widen the LXC's `cpuset.mems` to `0-1` on the Proxmox host; cpusets override any memory policy set inside the container ([kernel NUMA policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html); [cgroup v2 cpuset](https://docs.kernel.org/admin-guide/cgroup-v2.html)). Node 0 has only about 2.3 of its 15.6 GiB free, so this is relief, not a cure.
   - Keep the expert arena and pinned rings on node 1. Both MI50s hang off node 1's root ports (80:02.0, 80:03.0), and the engine's node-1-pinned to GPU probe measured 12.2-12.3 GB/s.
   - Let only page cache, the API server and parked state prefer node 0, via `MPOL_PREFERRED_MANY` ([set_mempolicy(2)](https://man7.org/linux/man-pages/man2/set_mempolicy.2.html)).
4. **Shrink node 1's resident set.** Audit per-node anonymous, file and shmem usage, and drop the cached pages of shards already copied into the arena.

Until node 1 runs below a fixed fill level, **every A/B test of the ideas below carries 10-30% noise**. That is larger than most of the effects being measured.

Decode adds a second, independent swing. On this box, decode speed moves **about 13% between a fresh engine and one that has just served heavy prompts**. A decode A/B is therefore only valid when both arms replay identical sequences in the same window.

## Fifteen ranked ideas, led by kernels already half-built

**How the ranking works.** Ideas are ranked by expected end-to-end gain times confidence, divided by effort, with exact ideas ahead of lossy ones.

**How to read the numbers.** Savings are card-0 ms per token at 32k unless stated otherwise. Effort is S (days), M (1-3 weeks) or L (a month or more), all my estimates. Speedup estimates are mine unless attributed.

**Validation.** Every exact idea still reorders fp32 sums, so each one ships only after it passes three checks:
- greedy byte-identity;
- KLD on long prompts;
- speculative-decode acceptance. Strata decodes speculatively, and mx-llama.cpp saw draft acceptance shift after its repack ([mx-llama.cpp FEATURES](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)).

Any speed comparison that involves decode must replay identical sequences in the same window, because decode on this box swings about 13% with engine state.

| # | Idea | Card-0 saving (est.) | Exact? | Effort | Evidence base |
|---|---|---|---|---|---|
| 1 | Ship K1 sparse attention (FP32-level or fp16-P) | 0.15-0.19 ms (same on card 1) | FP32-level (3.8e-6) or near-exact (2.8e-4) | S | Measured here: 1.95x / 2.5-2.7x |
| 2 | Port mx-llama.cpp plane repack (K-quants, Q8_0, IQ4_NL) | 0.17-0.24 ms | Exact (byte permutation) | M-L | Measured on MI50: +12-133% by type |
| 3 | Exact 32-bit IQ decode, LDS grids, b128 dot loop, prefetch | 0.11-0.20 ms | Exact | L | Sign step proven on all 3.34M cases; compiled, not yet in a kernel |
| 4 | Chunk planner aware of prefix growth and unequal stages | +5-12% e2e at 32k; +9-18% measured at 4-16k | Exact | S-M | Measured here; DP model |
| 5 | Hide the per-chunk expert re-stream | ~7-8% e2e at 32k if additive | Exact | M | Strata planner comment; needs trace |
| 6 | v_dot2 GEMM + Gated Residual fusions | 0.07-0.11 ms | Exact (sum order) | M | rocBLAS disassembly |
| 7 | Two-class MoE tiles, row-innermost order | 0.03-0.06 ms | Bitwise | S-M | Padding arithmetic; issue #31599 |
| 8 | Profile and fuse the remainder | 0.03-0.07 ms | Exact | M | #25441, halo-box #91 |
| 9 | Packed or chunked GDN recurrence | 0.01-0.05 ms | ≈Exact (fp16 operands) | M-L | #29353, halo-box #128 |
| 10 | Fused exact indexer + top-k | ~0 at 32k; ~0.1+ ms per card at 200k | Exact (as a set) | M-L | LiteTopK 2.9-3.5x |
| 11 | Prefill-only split or drain-phase stealing | +5-10% e2e after 1-3 | Exact | M-L | Bound 27/48 vs 24/48 |
| 12 | sclk ceiling, undervolt, mclk A/B | 0-10% e2e (unmeasured) | Exact | S + owner OK | Radeon VII undervolt data |
| 13 | W8A8 int8 Gated Residual GEMMs | 0.03-0.05 ms | Lossy | M | SmoothQuant, QuaRot |
| 14 | Per-256 activation scales in MMQ | 0.04-0.07 ms | Lossy | M | ISA probe: ceiling 73→86% |
| 15 | Cross-layer index reuse (≥100k) | ~0 at 32k | Lossy | M | IndexCache 1.82x at 200K |

### 1. K1 sparse attention saves 8% of card 0 even at FP32-level accuracy

**Mechanism.** K1 launches one workgroup per (query, KV head), so the 12 query heads of a GQA group share every gathered K/V row.
- QKᵀ runs on v_dot2_f32_f16, with the query split exactly into fp16 hi and lo halves: two dot2 per pair, fp32 accumulation.
- Softmax is online in fp32.
- P·V takes P in fp16 in the fast variant. The FP32-level variant splits P into hi and lo halves the same way K1 splits q.

**Measured on this box:**

| Kernel | µs per query | Max relative error vs fp64 |
|---|---|---|
| Current path (FP32 decode kernel, once per query) | ~60 | FP32 reference |
| K1 v1, fp16 P | 22.6-23.9 | 2.8e-4 |
| K1 v2, software-pipelined, 1 block/CU | 26.2 | as v1 |
| K1 v2, 2 blocks/CU (register spills) | 23.8 | as v1 |
| K1 with P split hi/lo | 30.7 | **3.8e-6** |

**What v2 showed.** Software pipelining bought nothing, so **the kernel is not load-latency-bound**. Upstream's sparse gather is single-stage and exposes HBM latency ([llama.cpp fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu)), but K1 already hides it. K1 is not bandwidth-bound either. It gathers about 4 MiB of K/V per query, roughly 175 GB/s at 23.9 µs (my arithmetic), far below HBM2's ~1 TB/s.

So the remaining headroom is instruction issue: online softmax, conversions, address arithmetic and the P·V product. Splitting P into hi/lo adds about 28% to the kernel's time, which shows how much of the work P·V is. The next lever is cutting non-dot VALU work. One option is the key-pair layout for P·V: transpose V into (V[k][d], V[k+1][d]) half2 pairs, which keeps fp32 accumulation at full dot2 rate and should make the hi/lo-P pass cheaper. Profile VALU against LDS issue before the next rewrite.

**Gain.** Applied to the measured 0.31 ms slice:
- FP32-level variant: card 0 drops to about 0.16 ms, **−0.15 ms or about 8%** of its total.
- fp16-P variant: about 0.12 ms, **−0.19 ms or about 11%**.
- Card 1 saves the same absolute time on its six attention layers, 10-13% of its total.

K1 v1 already runs at about 2.1-2.2 TFLOP/s-equivalent (my arithmetic: 50.3 MFLOP per query-layer at 2048 keys). That matches the ≥1.8-2.2 TFLOP/s lower bound derived for llama.cpp's MI50-tuned dense tile FA clock-scaled to 1 GHz ([PR #15982](https://github.com/ggml-org/llama.cpp/pull/15982); [PR #15927](https://github.com/ggml-org/llama.cpp/pull/15927)). It is also far above the ~29% of dense efficiency a per-query gather kernel reached on Volta ([PR #28887](https://github.com/ggml-org/llama.cpp/pull/28887)).

**Exactness.** The hi/lo-P variant matches FP32 (3.8e-6), so it is the right default for the lossless goal. The fp16-P variant (2.8e-4) can be an opt-in once greedy identity and long-prompt KLD pass.

**Effort.** S: both variants exist.

**Union tiles fall further down the list.** Union-of-query-tile gathers with per-query masks are exact ([PR #28770](https://github.com/ggml-org/llama.cpp/pull/28770); [LiteDSA](https://arxiv.org/html/2607.11976v3), 1.7-1.81x kernel speedup on B200). But they trade masked FLOPs for less HBM traffic, and an issue-bound kernel has little to gain from less traffic. By the union cost model they also need adjacent-query top-k overlap of about 0.85 at 8 queries per tile, while DeepSeek-V3.2 shows only 35-50% in its middle layers ([GVR](https://arxiv.org/html/2604.22312v1)).

### 2. mx-llama.cpp's repack already covers most of this GGUF's dense tensors

**Mechanism.** At load time, stage the canonical bytes and repack each quantized tensor on the device into separate aligned planes for quants, scales and high bits, with power-of-two row strides de-aliased. VRAM stays at canonical size. Kernels gain dwordx4 loads and stop gathering per-block scales ([mx-llama.cpp FEATURES](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)).

This is the gfx906 form of Marlin's offline reshuffle and QServe's compute-aware reordering ([Marlin](https://arxiv.org/html/2408.11743); [QServe](https://arxiv.org/html/2405.04532)). Strata pins upstream ggml at 3cf03257f ([local VERSION.txt](file:///root/strata-ab/src/Strata/third_party/ggml/VERSION.txt)), so the port means rebasing the fork's extra buffer types and kernels.

**Gain.** mx-llama.cpp measured these MI50 prefill gains over canonical layouts:

| Type | 1 GPU | 2 GPUs (tensor split) |
|---|---|---|
| IQ4_NL | **+133%** | +112% |
| Q6_K | +69% | +59% |
| Q5_K_M | +55% | +50% |
| Q8_0 (bit-exact) | +12% to +41% | |
| Q4_K_M | only +2% to +5% | |

A Flash-Next build with 43 Q5_1 tensors gained +11% on four cards.

Mapping those type-level gains onto this GGUF's tensors saves about **0.17-0.24 ms on card 0** (my estimate, 10-13%). The pieces are:
- GDN projections: 0.075-0.11 ms.
- IQ4_NL down experts: 0.07-0.09 ms.
- Attention and shared-expert projections: 0.03-0.04 ms.

IQ4_XS has no published repack. It shares IQ4_NL's 16-entry codebook, so the same layout should carry over (untested).

**Exactness.** Exact: the repack only permutes bytes, though kernel changes reorder fp32 sums. mx-llama.cpp measured IQ4_NL perplexity of 7.4748 vs 7.4741.

**Effort.** M-L.

### 3. An exact 32-bit decode can lift the IQ issue ceiling about 1.5x

**Mechanism.** All eight steps are exact.

(a) **Backport PR #29478.** Strata's pin predates it. The PR replaced HIP's emulated saturating `__vsubss4` with `__vsub4`; the maintainer called the old code "a mistake", and MI50 Q6_K decode gained +12.4% ([PR #29478](https://github.com/ggml-org/llama.cpp/pull/29478)).

(b) **Novel: apply IQ signs with plain 32-bit ops.** With `b4` holding the four sign bits of four weights:

```
m01 = (b4 * 0x204081) & 0x01010101
msk = (m01 << 8) - m01
w   = (g ^ msk) + m01
```

These compile to v_mul_u32_u24, v_and_b32 and v_xad_u32. They replace the per-byte loops that `__vcmpne4` and `__vsub4` become on HIP ([local hip.h](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/vendors/hip.h)). **This step is now proven exact.** On this box it matched llama.cpp's HIP-emulated `__vcmpne4`/`__vsub4` path on **all 3,342,336 (grid word, sign) cases** of the iq2xxs, iq2xs, iq2s, iq3xxs and iq3s tables, none of which contains a zero byte.

(c) **Hold the grids in LDS:** 8 KB for IQ2_S, 1-2 KB for the IQ3 types. Currently each lane gathers from `__device__` tables in global memory.

(d) **Change the int8 x-tile row stride to 68 dwords** (≡ 4 mod 32). Then ds_read_b128 with immediate offsets replaces the 40-42 `v_add_u32` address adds per 128 dp4a that the current odd 65-dword stride forces.

(e) **Fold IQ2_S's integer sub-block scales in int32.** The worst case, about 5.4e6, fits.

(f) **Novel: prefetch the next K-step's compressed bytes into registers.** IQ2_S needs about 6 VGPRs for this, which keeps the kernel at ≤128 VGPRs and 2 waves per SIMD. An LDS double buffer cannot fit beside the 48-52 KB tile.

(g) **Keep at least four independent int32 accumulators.** A dependency-chained dot4 runs at half rate ([skyne98 dot4/dot8 study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-dot4-dot8-exploration.html)).

(h) **Repack the 82/98/110-byte IQ blocks**, which are only 2-byte aligned, into aligned planes as in idea 2.

**Novel variants with no precedent.**
- *IQ3_S as unsigned 4-bit on v_dot8.* Map w = ±g to u = (w+15)/2 ∈ [0, 15], so Σwa = 2Σua − 15Σa. Split the activations into nibbles. This takes the same MAC instruction count as dot4, but halves the LDS weight tile and removes sign decode from the inner loop.
- *Q2_0 with raw codes.* Use the raw codes plus an integer Σa computed as `v_dot4_i32_i8(a, 0x01010101)`. This folds Q2_0's −1 offset exactly for the 9 Q2_0 down-projection layers.

**Gain.** A compiled ISA probe of the current MMQ kernels (static, trip-weighted instruction counts) puts dp4a at only **39.8% (IQ2_S) and 44.7% (IQ3_XXS) of VALU issue**. The rest is two things:
- the dot loop's ~0.96 non-dp4a VALU per dp4a;
- about 8 VALU per weight of decode.

The proposed decode compiled to **63 VALU per 32 weights, vs 268 upstream** ([local mmq-load-tiles.cuh](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq-load-tiles.cuh)). Design arithmetic puts the exact-path ceiling at about 55-60%, roughly 1.5x the current ceiling. The measured ~15% of peak implies only about 38% of that ceiling is realized, and prefetch attacks that gap too. Expect **1.4-2.0x on gate/up** (about 0.40 of the 0.56 ms), i.e. −0.11 to −0.20 ms.

**Risks.**
- milpster reports five failed MMQ inner-loop restructures on gfx906 ([milpster](https://github.com/milpster/gfx906-llama-cpp)).
- By the same arithmetic the LDS is already ~73% busy, so the dot loop must also cut bytes per dp4a, using b128 reads and 4-row × 8-token register blocking.
- An IQ-to-fp16-in-LDS path, like Strata's NVIDIA `gemm_iq_f16_grouped`, halves the peak on gfx906 and is not a clear win.

**Effort.** L.

### 4. Chunk plans must price prefix growth and unequal stages

**What the current planner misses.** Strata's `--prefill-pipe` planner prices a stage-chunk as **b + a·C, with a single calibrated b/a ratio and stages treated as identical** ([local prefill.hpp](file:///root/strata-ab/src/Strata/include/strata/prefill/prefill.hpp)). It cannot see three things:
- attention and indexer cost growing with the prefix;
- card 0's 27-layer stage being the bottleneck;
- each chunk of 1024 tokens or more re-streaming every non-resident expert (idea 5).

**Mechanism.** Two steps:
1. Fit a per-card model t_s(n, P) = c_s + b_s·n + a_s·n(P + n/2) + d_s·P by non-negative least squares on the engine's own chunk timings, including 24-32k prefixes. This is the online form vLLM-Ascend uses ([vLLM-Ascend CPP](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/dynamic_chunked_pipeline_parallel.html)).
2. Solve the exact two-machine flow shop, T = max_k[Σ_{i≤k} t0_i + h_k + Σ_{i≥k} t1_i], with a DP over a 256-token grid that keeps the Pareto front of (card-0 time, lag). This is TeraPipe's DP ([TeraPipe](https://ar5iv.labs.arxiv.org/html/2102.07988)) generalized to unequal stages. The pipeline research prototyped it in Python, and it runs in seconds at 32k.

Keep SGLang's safeguards ([LMSYS chunked PP](https://lmsys.org/blog/2026-01-15-chunked-pipeline)): a chunk floor, larger first chunks for longer prompts, and an accept-only-if-better gate. Strata already has a 3% gate.

**Gain.** The engine's existing chunk options measured **+9% at 4k and +18% at 16k, but −6% to −30% at 32k**. Use them per length bucket now.

At 32k the only bubble left is card 1's drain: about 12 s of the ~71 s schedule with 8192-token chunks. A decreasing schedule ending in a 2-3k chunk can recover 5-12% after paying for the extra chunks; the pipeline research's illustrative model gave +7-14%.

**Exactness.** Exact, as long as the kernels are batch-invariant.

**Effort.** S for the lookup table, M for the DP.

### 5. The per-chunk expert re-stream is the hidden fixed cost

**Mechanism.** For chunks of 1024 tokens or more, Strata streams "EVERY expert the GPU does not hold, once per chunk" through a pinned ring on a copy stream. Its own planner treats that stream as additive with compute. On a 12 GB card the developers measured 1,275 tok/s of compute plus ~1.9 s of streaming per chunk ([local prefill_plan.hpp](file:///root/strata-ab/src/Strata/include/strata/program/prefill_plan.hpp)).

First trace the copy stream against the compute stream on this box. If the stream is additive here too, do two things:
1. Size the ring for at least two layers of non-resident experts, issue layer l+1's copies as layer l starts, and compute resident experts first. This mirrors stream-loading prefill's per-module ON/OFF events ([SLP](https://arxiv.org/html/2606.10493)).
2. Floor the chunk size with MoE-Prefill's rule T = t_EP × F × γ, γ ≈ 1.2, so per-layer compute covers the per-layer transfer ([MoE-Prefill](https://arxiv.org/html/2605.02960v2)).

**Gain.** From the GGUF types, card 0 holds about 28 GB of experts.
- If about 11-12 GB stay resident (an assumption), each chunk re-streams about 16 GB. That is about 1.3 s at the 12.2-12.3 GB/s the engine's probe measured on this box.
- That is **about 7-8% of a 32k prefill with 8192-token chunks**, and double that with 4096-token chunks. It is the most likely reason small chunks lose at 32k.
- Hidden, the stream costs nothing as long as chunks stay above about 1.7k tokens, even at the 0.95 ms/token target. My arithmetic: about 0.6 GB per layer at 12.2 GB/s, against about 0.035 ms of compute per token-layer.

**Exactness.** Exact.

**Effort.** M.

**Rejected alternative: layer-major MoE.** Streaming each layer's experts once per prompt is exact, and it removes the chunked-prefill reload traffic, which reaches up to 39% ([layered prefill](https://arxiv.org/abs/2510.08055)). But it would serialize the two-card pipeline, so it does not fit here.

### 6. FP16 hyper-connection GEMMs still run at the FP32 rate

**Mechanism.** After the FP16 switch, the BF16-origin GEMMs most likely run on rocBLAS fp16 Tensile kernels. These are:
- hyper-connection down (10240 → 320) and up (320 → 10240);
- the router;
- the indexer q/k projections;
- GDN α/β;
- the per-layer-embedding key/value projections.

Static disassembly of ROCm 10.1's gfx906 HS_HPA library (fp16 in, fp32 out) shows **26,512 v_fma_mix_f32 and zero v_dot2_f32_f16**, which means 1 MAC per lane per clock ([local rocBLAS gfx906 libraries](file:///var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots/1131/fs/opt/rocm/core-10.1/lib/rocblas/library/gfx906/)). A purpose-built GEMM on v_dot2_f32_f16 doubles the nominal rate with fp32 accumulation.

**Novel: fold the Gated Residual algebra into that GEMM.** Every step is exact:
- Fold (1/n_r)·diag(γ_i) into the columns of W_d and W_w.
- Stack the 4-row W_w ("inject") under W_d to make one 10240 → 324 GEMM. Both read the same normalized stream ([Qwen3.8-Next](https://arxiv.org/html/2608.30320)).
- Apply 1/rms_i after the matmul, on four per-branch partial accumulators. This is the mHC/xHC norm-after-matmul trick generalized per branch ([mHC](https://arxiv.org/html/2512.24880); [xHC](https://arxiv.org/html/2607.14530)).
- Put SiLU in the down epilogue.
- Put σ(·)⊙R̂_i and the four-branch mean in the up epilogue, with W_u rows reordered so each tile holds one channel's four branches. SGLang's kernels do this bitwise-identically ([LMSYS Flash-Next](https://www.lmsys.org/blog/2026-08-26-qwen-flash-next/)).
- Fuse the write R' = R + s·y with the next module's fp32 Σ(R')².

The K-skinny down GEMM needs 64×64 tiles, or split-K with a reduce in the last-arriving block ([vLLM #65992](https://github.com/vllm-project/vllm/pull/65992)).

**Gain.** At 40-50% of the 15.4 TFLOP/s dot2 peak, the read falls from 0.18 ms to 0.09-0.12 ms. The other BF16-origin GEMMs add 0.015-0.02 ms, for **−0.07 to −0.11 ms** in total. A wave64 persistent-kernel patch logged on 2026-10-22 sped the hyper-connection read by only 1.04-1.21x and was neutral end to end. The win must therefore come from math rate, not launch overhead.

Strata's existing `STRATA_HC_Q8` experiment stores these weights as Q8_0 but dequantizes them to bf16 for prompt GEMMs ([local fused_gr.hpp](file:///root/strata-ab/src/Strata/include/strata/kernels/fused_gr.hpp)). It saves bytes, not math.

**Exactness.** Exact up to summation order.

**Effort.** M. Two first steps:
- Microbenchmark the issue rate of v_dot2_f32_f16 on gfx906; no source has measured it.
- Log which Tensile kernel each GEMM shape hits.

### 7. Two-class tiles cut MoE padding from ~17% to ~2%

**Mechanism.** These are the moves:
- **Novel: two-class tiles.** For each expert, emit floor(n_e/64) full J=64 column tiles plus one remainder tile with J_r = roundup(n_e mod 64, 8). This caps padding at 7 columns per expert. It is the GCN analogue of the TMA-adaptive grouped GEMM's residual-tile pool ([arXiv 2508.16584](https://arxiv.org/abs/2508.16584)), and it pads only indices, never data, as ScatterMoE and vLLM do ([ScatterMoE](https://arxiv.org/html/2403.08245v2); [vLLM moe_align_block_size](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py)).
- **Order work expert-major, with row tiles innermost on GCN.** Upstream's column-innermost change cut MI60 MoE prompt speed from 1488 to 1040 t/s and left some CUs with no work ([issue #31599](https://github.com/ggml-org/llama.cpp/issues/31599)). Strata's pin predates that change, so do not pick it up in a rebase.
- **Merge Strata's per-group launches into fuller ones** where residency allows.

**Gain.** At 8192-token chunks the average is 160 tokens per expert, so J=64 tiles pad about 17%. Routing skew makes it worse; it reached 16x max/min on Qwen3-30B-A3B ([MoE-Prefill](https://arxiv.org/html/2605.02960v2)). Expect 1.1-1.25x on the expert GEMMs, or −0.03 to −0.06 ms after idea 3.

DeepGEMM-style 128-row padding would add about 60% rows here. Stream-K has nothing to fix, with about 15k equal-cost tiles per grouped launch.

**Exactness.** Bitwise exact: same K order.

**Effort.** S-M.

### 8. The 0.39 ms remainder needs a profile, then fusion

**Mechanism.** About 0.25 ms of the remainder is non-GEMM work. Profile it, then apply these fusions:
1. **Confirm the q8_1 dedup is used.** Check that Strata's prompt path calls the q8_1 quantize-and-scatter dedup already present in the pinned ggml ([local mmq.cu](file:///root/strata-ab/src/llama-3cf03257/llama.cpp/ggml/src/ggml-cuda/mmq.cu)). It quantizes each token once and scatters it to its 10 expert slots; upstream measured −61% activation-quant time at 8192 tokens, bit-identical ([PR #25441](https://github.com/ggml-org/llama.cpp/pull/25441)).
2. **Share that copy.** Gate, up and the shared expert can use the same quantized copy. mx-llama.cpp measured +2.2-2.6% from q8_1 reuse, bit-exact.
3. **Fold the router weight into the down-projection epilogue.** Then combine outputs with a deterministic per-token gather-sum instead of fp32 atomics ([SonicMoE](https://arxiv.org/html/2512.14080v1); [vLLM fused_moe](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/fused_moe/)).
4. **Fuse the GDN front end.** Move conv + SiLU + q/k L2 norm + gates into the GDN recurrence's load stage, and fold the gated output norm's (1 + w) into W_o ([halo-box #91](https://github.com/halo-box/strix-llama.cpp/pull/91)).

**Gain.** −0.03 to −0.07 ms (my estimate).

**Exactness.** Exact. Epilogue weighting changes only rounding order.

**Effort.** M.

### 9. GDN chunking buys parallelism, not fewer FLOPs

**Mechanism.** Strata's prompt recurrence walks tokens one by one on this card ([local gdn_chunk.hpp](file:///root/strata-ab/src/Strata/include/strata/prefill/gdn_chunk.hpp)). Two steps:
1. **A wave64 port of MLX's packed kernel** ([mlx-lm gated_delta.py](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/models/gated_delta.py)): 16 value rows per wave, 4 lanes per row, 32 fp32 state elements per lane in VGPRs, DPP reductions, and the three value heads of each key head in one workgroup.
2. **The WY/UT chunked form at C = 32** on v_dot2, with fp16 operands and fp32 state in VGPRs ([Yang et al.](https://arxiv.org/html/2406.06484); [fla chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)). Use 32-column value slices: 192 workgroups and about 24 KB of LDS each. Recompute v_new = T·[(V⊙β) − (K⊙β⊙2^g)·h] so W and U are never stored. Strata's Volta chunked kernel is a structural template.

**Gain.** Without matrix cores, chunking adds FLOPs: 1.21x at C = 32. Its value is parallelism and the use of dot2. By FLOP arithmetic the recurrence is a small share of the 0.35 ms slice, so expect −0.01 to −0.05 ms unless a profile shows it larger.

For scale, chunking delivered +5.2-5.7% on Flash-Next on GB10 ([#29353](https://github.com/ggml-org/llama.cpp/pull/29353)). On RDNA3.5 it gave only +0.2-0.7% end to end, despite a 1.52x speedup on the op itself ([halo-box #128](https://github.com/halo-box/strix-llama.cpp/pull/128)).

**Exactness.** fp16 operands with fp32 state measured NMSE about 2e-7 with unchanged KLD. bf16 operands gave KLD 0.0083 ([#26001](https://github.com/ggml-org/llama.cpp/pull/26001)), so avoid them.

**Effort.** M for the packed kernel, L for the chunked one.

### 10. Above 100k tokens the lightning indexer takes over

**Mechanism.** Five exact pieces:
1. **Skip when there is nothing to select.** For queries with at most 2048 candidates, skip the indexer and top-k and run dense masked attention ([DeepSeek-V3.2](https://arxiv.org/html/2512.02556); [TensorRT-LLM blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)).
2. **Fuse indexer and top-k behind a threshold.** Seed the threshold from the previous query block's selections. This is exact, because a stale or low threshold only admits extra candidates ([LiteTopK](https://arxiv.org/html/2607.11976v3)). Write survivors to packed LDS candidates (12k × 4 B = 48 KB), then run an exact tail selection inside the threshold bin.
3. **Use a per-row radix select.** One 256-thread workgroup per row with wave64 ballot compaction, which is TileLang's ROCm configuration ([TileLang topk_selector](https://github.com/tile-ai/tilelang/blob/main/examples/deepseek_v32/topk_selector.py)).
4. **Score at fp32 accuracy.** Use fp32 accumulation or K1's hi/lo split. fp16 accumulation left only 91.82% of rows with perfect recall ([StreamIndex](https://arxiv.org/html/2605.02568v1)). In K1 the hi/lo split of P cost about 28% for FP32-level accuracy, a fair guide to its cost here.
5. **Emit position-sorted indices** so K1's gathers stay ordered.

**Novel and untested:** exact block bounds. Since ReLU(q·k) ≤ ReLU(Σ_d max(q_d·kmax_d, q_d·kmin_d)), per-block min/max key vectors bound each block's best score. Blocks below the running threshold can be skipped exactly. This is limited by how tightly the scores cluster.

**Gain.**
- At 32k the indexer is about 0.55 TFLOP per layer, roughly 0.02 ms/token per card.
- At 200k it is about 20.5 TFLOP per layer, twice the sparse attention's cost. Materializing fp32 logits would cost about 240 GB of traffic per layer, plus a 1.6 GB buffer per 2048-query chunk.
- LiteTopK measured 2.9x at 256K and 3.5x at 1M on B200.
- Even fully fused, the indexer adds about 0.1 ms/token per card at 200k (my arithmetic).

**Exactness.** Exact as a set.

**Effort.** M-L.

### 11. Card 1's coming slack argues for a prefill-only split

**Mechanism.** Both cards hold six attention layers, but card 0 holds six more GDN+MoE layers. After ideas 1-3, card 1 is about 0.2 ms/token lighter. Two ways to use that slack:
- **A prefill-only split.** Test 24/24, and also 23/25, since SGLang finds the heavier partition belongs on the later rank ([SGLang docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html)). The moved layers' KV (about 32 MiB per attention layer at 16k) and their fixed-size recurrent state migrate to the decode owner through host memory. That takes milliseconds and can be streamed as chunks finish ([Mooncake](https://arxiv.org/html/2407.00079)).
- **Novel: drain-phase work stealing.** During the drain, idle card 0 runs the first r layers of card 1's range for the last chunk, saving about r/21 of the drain. This applies Bamboo's redundant-computation idea to inference ([Bamboo](https://usenix.org/conference/nsdi23/presentation/thorpe)).

**Gain.** Up to about 10% once per-chunk fixed costs shrink; the bound is 27/48 vs 24/48 of the work. Seesaw gained 1.29-1.45x on PCIe GPUs from phase-specific parallelism, but by a different mechanism ([Seesaw](https://arxiv.org/html/2503.06433)).

**Exactness.** Exact.

**Effort.** M-L. The constraints are VRAM for the duplicated weights and keeping decode at 27/21; an earlier 24/24 decode test lost about 12%.

### 12. Clock policy is a 0-10% lever only the owner can pull

**Mechanism.** Three levers:
- **An sclk ceiling.** Pin a ceiling that lands prefill at or below 75 W, rather than relying on a reactive power cap. POLCA found frequency capping more predictable ([POLCA](https://ar5iv.labs.arxiv.org/html/2308.12908)), and deterministic chunk times also feed the planner.
- **Undervolt.** Use OD_VDDC_CURVE if the server VBIOS exposes it, or UPP PowerPlay edits ([amdgpu power docs](https://docs.kernel.org/gpu/amdgpu/thermal.html); [MI50 gist](https://gist.github.com/evilJazz/14a4c82a67f2c52a6bb5f9cea02f5e13)). On Radeon VII, the same Vega 20 silicon, −135 mV cut load power by about 15-20% at equal clocks ([Legit Reviews](https://www.legitreviews.com/amd-radeon-vii-16gb-video-card-review_210489/14)).
- **mclk A/B, 800 vs 1000 MHz.** An MI50 owner saw +2.4-4.9% prompt speed from the higher mclk, so the lower setting may cost speed.

**Gain.** At 75 W, prefill sits deep in the power-limited regime. One owner's report (via a mirror) shows 50 → 100 W giving +50% prompt throughput, while 100 → 190 W gave only +15% ([power-curve mirror](https://prismix.dev/news/afa711088a25)). Expect 0-10%, unmeasured on MI50.

**Exactness.** Exact.

**Effort.** S to test. **Every change needs the user's explicit OK** and must run under `gpu-tune/safe-run.sh`. The logged thermal history explains why:
- The passive coolers sustain only about 72-78 W per card.
- The watchdog trips at 80 °C junction.
- 151 W spikes still occurred under the current 1425 MHz ceiling.

### 13-15. Three lossy levers hold the last 5-12%

**13. W8A8 int8 dot4 for the Gated Residual GEMMs.**
- **Mechanism.** Per-output-channel int8 weights and per-token int8 activations. The per-(token, branch) activation scale merges into the 1/rms_i epilogue.
- **Gain.** −0.03 to −0.05 ms beyond idea 6, since dot4 measured about 1.96x packed fp16 on MI50 ([local probe](file:///root/gfx-build/vllm-src/docs/gfx906/dequant-instructions.md)).
- **Risk.** SmoothQuant and QuaRot report near-lossless 8-bit ([SmoothQuant](https://arxiv.org/abs/2211.10438); [QuaRot](https://arxiv.org/abs/2404.00456)), but nobody has tested int8 on residual-mixing weights that feed every layer.

**14. Per-256 activation scales in MMQ.**
- **Mechanism.** Q8_K-style scales remove most of the per-32 float epilogue.
- **Gain.** The static dot-loop ceiling for Q8_0-layout kernels rises from about 73% to about 86% (ISA-probe arithmetic), roughly 1.05-1.15x on all MMQ GEMMs.
- **Lossiness.** Lossy relative to q8_1.

**15. Cross-layer index reuse for prompts of 100k or more.**
- **Gain elsewhere.** IndexCache removes up to 75% of indexer work and measured 1.82x prefill at 200K with "virtually unchanged" benchmarks ([IndexCache](https://arxiv.org/abs/2603.12201); [repo](https://github.com/THUDM/IndexCache)).
- **Caveat.** This model's attention layers are four apart, and LongCat found sharing across a group of four underperformed ([LongCat](https://arxiv.org/abs/2608.01662)). Measure the top-k IoU between attention layers first.

**Ideas that measure or argue against this hardware.**
- SonicMoE token rounding gives +19.6% forward at the same 10/512 routing ratio, but it changes routing ([SonicMoE](https://arxiv.org/html/2512.14080v1)).
- LUT and Psumbook GEMMs lose at large M; CodeGEMM already loses to cuBLAS from batch 4 ([CodeGEMM](https://arxiv.org/html/2512.17970v1)).
- Decoding experts to int8 at load needs 1.8-3.1x the bytes.
- Ozaki-style exact int8 emulation of FP16 GEMMs needs int8 to vastly outrun the float path ([arXiv 2511.13778](https://arxiv.org/html/2511.13778v1)); here dot4 is only 2x dot2.
- CPU expert compute on this AMX-less Broadwell host is out. Fiddler's own rule prefers copying experts to the GPU for long prefill ([Fiddler](https://arxiv.org/html/2402.07033)).

## Translation layers pay off only at load time and in the inner loop

**Compatibility layers don't add throughput.** None of them gives gfx906 bf16, fp8 or matrix-core speed:
- ZLUDA explicitly excludes Vega and server GPUs ([ZLUDA FAQ](https://zluda.readthedocs.io/latest/faq.html)).
- SCALE lists gfx906 but hands math to the ROCm libraries ([SCALE docs](https://scale-docs.pages.dev/stable/)).
- chipStar targets SPIR-V runtimes ([chipStar](https://github.com/CHIP-SPV/chipStar)).

**The translation that sets speed happens inside the GEMM libraries.** Static disassembly of ROCm 10.1's gfx906 rocBLAS found:
- **bf16 ships only as untuned fallback kernels.** They widen bf16 with shifts and masks and multiply with v_fmac_f32.
- The fp16-in, fp32-out kernels use fma_mix only.
- The fp16-out HH_HPA kernels mix 174,112 fma_mix instructions with 49,744 dot2.
- The plain HH kernels accumulate in fp16 with v_pk_fma_f16.

That is why the FP16 switch gave +16-31% with byte-identical output: the work left untuned code, but it still runs at the FP32 MAC rate. Stock llama.cpp requests COMPUTE_16F for F16 GEMMs on gfx906, which maps to those fp16-accumulating kernels ([ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu)). Check what Strata requests.

**The exactness case is clean.**
- bf16 → fp16 is exact for every |x| in [2^-17, 65280].
- fp16 × fp16 products are exact in fp32.
- So a dot2 GEMM with fp32 accumulation differs from the bf16 reference only in summation order.
- The measured maxima (activations 78.6, GEMM outputs 347, weights 8.56) leave 2^9.7, 2^7.6 and 2^12.9 of headroom respectively.
- A 2^12 weight pre-scale at load, folded into alpha, extends the exact window down to 2^-29.

**Make the range counters permanent.** Run them as fused epilogue max-reductions with a trip rule: if amax exceeds 2^14, rerun that call in fp32. This is an online version of ModelOpt AutoCast's data_max rule ([AutoCast](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-3183/guides/8_autocast.html)), and Qwen-family checkpoints have documented fp16 overflows ([transformers #33312](https://github.com/huggingface/transformers/pull/33312)).

**Future FP8, MXFP4 or NVFP4 checkpoints.** Marlin's decode tricks map one-to-one onto GCN ([vLLM Marlin dequant.h](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h)):
- `(q & 0x000F000F) | 0x64006400` is a single v_and_or_b32.
- E4M3 → fp16 is a shift and mask, with 2^8 folded into the scale.
- FP4 × 2 is exact int8 for dot4.
- E8M0 scales must be applied in fp32.

The codebook formats are themselves a translation layer. Idea 3 is where that translation gets cheaper.

## Twelve gfx906-specific inventions worth prototyping

None of these combinations appears in the sources. Each fits gfx906's mix: fast dot instructions, slow byte-SIMD emulation, 64 KB of LDS and no matrix cores. All are exact or near-exact. The sign trick is proven bit-identical and compiled, and the hi/lo split already runs inside K1. The rest are derived or untested.

| Invention | What it combines | Why it suits gfx906 | Status |
|---|---|---|---|
| Zero-free grid sign trick | Non-zero IQ grid bytes + v_mul_u32_u24 bit-spread + v_xad_u32 | Replaces HIP-emulated byte SIMD with ~6 full-rate ops per 4 weights | Proven identical on all 3,342,336 cases; compiles to 63 vs 268 VALU per 32 weights |
| IQ3_S as unsigned 4-bit on v_dot8 | Σwa = 2Σua − 15Σa + activation nibble split | Uses dot8 (dropped on RDNA3); halves the LDS weight tile | Derived |
| Q2_0 raw codes with integer Σa | v_dot4(a, 0x01010101) + activation-side reorder in the q8_1 quantizer | Removes the per-byte −1 and fp16-rounded d·Σa for 9 down layers | Derived |
| Compressed-byte register prefetch | ~6 VGPRs of raw IQ2_S bytes per K-step | Pipelining without an LDS double buffer that cannot fit | Derived |
| Wave-uniform activations from SGPRs | MMQ's wave-uniform token index + VOP3P SGPR operand | Takes y off the ~73%-busy LDS port | Unverified constant-bus legality |
| hi/lo fp16 split for P and the indexer | K1's exact q split, extended | FP32-level scores with fp16 K/V storage | P split measured: 3.8e-6 error at 30.7 µs/query; indexer untested |
| Key-pair dot2 for P·V | V transposed into (V[k][d], V[k+1][d]) half2 | fp32 accumulation at full dot2 rate | Derived |
| Members-only union streaming | LiteDSA bitmaps + position-sorted gathers | Shares HBM traffic without masked FLOPs at 35-50% overlap | Derived |
| Exact block bounds for the ReLU indexer | Quest-style min/max key vectors + LiteTopK threshold | Prunes O(N²) work exactly | Untested; narrow score bands limit it |
| Two-class MoE tiles | Residual-tile pool idea applied to MMQ J tiles | No TMA on GCN; J capped at 64 | Derived |
| Gated Residual on one dot2 GEMM | Per-branch norm-after-matmul + W_w under W_d + W_u reorder | One K-skinny GEMM; normalized stream never written | Derived |
| Prefix-aware flow-shop DP | TeraPipe DP + MoE-Prefill threshold + unequal stages | Matches the 27/21 split and per-chunk expert stream | Python prototype, seconds at 32k |

**Prototype first: the sign trick, LDS grids and the b128 stride, together.** Its sign step is already proven identical on every case. The LDS grid lookup and the new tile layout can be checked the same way against `dequantize_row_iq2_s` on the CPU before any GPU time is spent. It attacks the largest slice, and no community kernel covers it. The IQ3_S-as-u4 variant is the only way to use dot8 without re-quantizing. It does not raise MAC throughput, but halving the weight tile frees the LDS that J=128 tiles or resident grid tables need.

## Conclusion

The profile changes the work order. On gfx906 this hybrid model's prefill is not primarily an MoE problem. Expert GEMMs are 31% of card 0. Sparse attention, GDN projections and the hyper-connection read together are 47%, and two of those three already have measured fixes: K1 on this box, and mx-llama.cpp's repack for exactly the K-quant, Q8_0 and IQ4_NL tensors the GGUF turned out to use. The IQ2/IQ3 expert formats are the one place with no community kernel to port. That is where original work is required, and where the largest remaining exact gain sits.

The 32k chunking regression and the parking stalls share a root cause: the engine plans with inputs it cannot see. The chunk planner assumes identical stages and no prefix growth, and the memory guard reads host-wide MemAvailable. Fixing those measurements is cheaper than any kernel, and it makes every later A/B trustworthy.

The realistic plan is to target ~900 tok/s exact, treat 1000+ as contingent on the prefill-only rebalance, and hold the lossy levers in reserve. Five cheap measurements settle most of the ranking before any kernel is written:
1. A v_dot2_f32_f16 rate probe.
2. A rocprof split of the GDN and remainder slices.
3. A copy-stream vs compute trace, to see whether expert streaming is additive here.
4. Adjacent-query top-k overlap measured on real prompts.
5. Major-fault and drive-read counts on node 1 during a prefill.

Run all of these GPU measurements under `safe-run.sh`. Whenever decode speed is compared, replay identical sequences in the same window, since decode swings about 13% with engine state. Any step that restarts production waits for the user's explicit OK.
