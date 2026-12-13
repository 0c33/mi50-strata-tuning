# Other inference engines relevant to Qwen3.8-Flash-Next on 2x MI50 16 GB / gfx906

*Companion note to `flashnext_hotspots.md`, `spec_and_scheduling.md`, `gfx906_kernel_wins.md`, `from_scratch_stacks.md`. Research only: no source files changed, no GPU jobs run.*

**Target / baseline.** 2x AMD Instinct MI50 16 GB, gfx906 (Vega 20, 60 CU, wave64, ~1 TB/s HBM2, no MFMA/WMMA/bf16/fp8), no P2P, 90 W/card, 84 GB host RAM. Live `strata-flashnext` baseline supplied by the coordinator: **~50 tok/s short decode, 600–700 tok/s prefill**; local live A/B confirms **699 tok/s prefill / 29 tok/s decode** on a 56,851-token prompt and 48.8–53.7 tok/s short decode after pipelining [M, owner/local]. Production flags include `--spec 2 / mtp_max 2 / lookup 3`, `--kv int8`, `--pipeline-windows 2`.

**Evidence tags.** **[M]** measured (published or local A/B, with hardware/model); **[S]** single-box / single-owner report, not independently reproduced; **[E]** estimate or inference; **[D]** design/code inspection only; **[N]** negative result. Numbers from other stacks are **not** apples-to-apples with 2x16 GB @90 W — relative deltas and mechanisms are what transfer.

**Engine → local ref map.** Infernix → not cloned; NInfer is its parent (`refs/ninfer`, `ninfer-4090`, `ninfer-amd-r9700`). capy-flash → not cloned (fork of Neroued/ninfer tp2, NVIDIA-only). llaminar → not cloned; referenced in `vllm-src/docs/gfx906/{DEVLOG-fa-verify-sq8.md,ROADMAP.md}` as "llama.cpp/llaminar FA". fork-serve → Sebastian Haas's project page + `portfolio/mi50-vllm-lab` (his blog write-up). mx-llama.cpp → `refs/mx-llama.cpp`. milpster → `refs/gfx906-llama-cpp`. vLLM forks → `refs/vllm-gfx906-mobydick`, `refs/gfx906-vllm`, `refs/gfx906-fa-vllm`, `refs/ai-infos-*`, `refs/nlzy-*`.

---

## 1. Infernix (`Wallawalla47/Infernix`)

**(a) What / requirements.** C++/CUDA engine for one **RTX 5090 (sm_120a, 32 GB, PCIe Gen5 x8)**, grown from NInfer; Windows and Linux, CUDA 13.4 [D, README]. Serves Qwen3.8-Flash-Next on one card with 24,576 routed experts (~63 GiB NVFP4) split between a VRAM hot cache and **pinned host RAM**, with an SSD expert tier; 262K context native, 1M with YaRN; n-gram table on NVMe. Needs ~64.4 GiB RAM for experts + 2.8 GiB other + prefix cache (9.8 GiB on a 96 GB machine) at 262K/2 requests [S, HF model card]. One to eight requests with preemption; **hybrid prefix cache** (block tree, sparse state snapshots, GPU/RAM/file tiers, `--prefix-cache-file` persists across restarts); **paged KV context store**; NVFP4/FP8 MMA, TMA, `cp.async`, PDL kernels — all CUDA-only [D]. **Not portable to gfx906**; only its scheduling/caching ideas are candidates.

**(b) Measured numbers [S, one RTX 5090, i9-13900K, 96 GB DDR5, Win11, 84 GiB RAM budget, INT8 KV, 3 seeds].**
- Flash-Next **NVFP4** context sweep (1 request, 1024 output tokens): TTFT Infernix **1.88 / 12.22 / 23.90 s** at ~8K/128K/250K vs Strata v0.2.8 **2.67 / 18.83 / 37.55 s** and Basalt **9.55 / 92.94 / 125.92 s**; decode **183 / 161 / 175 tok/s** vs Strata 159/146/183 and Basalt 202/173/216. Basalt's TTFT is slow because its 50.7 GiB n-gram table spills to SSD (its own A/B: 5x slower at 128K).
- Agentic replay (2 concurrent requests, 53–68 req/seed): Infernix mean TTFT **3.1 s** vs Strata 12.3 s, wall **5.7 vs 12.9 min**, output 149 vs 116 tok/s (batched 149 vs 67). **Prompt tokens from cache: 84.5 % vs Strata 46.1 %**; whole prompts re-prefilled on continuing turns (per seed): **Strata 15–17 of 41, Infernix 1**; cold prefill 7,480–7,689 vs 5,170 tok/s.
- IQ3_S GGUF (same weights, all engines 8-bit activations except Infernix default 16-bit): decode 229/201/250 (Infernix) vs 209/196/223 (Strata) vs **380/298/339 (Basalt)**; replay wall 5.5 / 8.1 / **4.4 min**. Basalt's edge comes from lossy routes (8-bit HC copy, 2-bit head screen).
- DFlash2 vs MTP (same artifact): **+8–11 % greedy, +26 % sampled code**; `--draft-tokens auto` verifies only the worthwhile subset of a 7-token block. Ornith-122B: 2 confidence-gated drafts **+14 % at 1 request but −6 % when two decode together**; Inkling: up to 7 drafts at one request, plain steps when several lanes decode.
- `--embedding-host`: moves 1.18 GiB embedding to pinned RAM → ~37K more INT8 KV tokens; two 185K+100K agent conversations TTFT 0.5 s avg (0.7 worst) vs 2.5 s (16.5 worst) with 4096-token chunk and no option [S].
- PCIe x8→x16 (siganos, 3–5 runs): prompt pp4096 **2,426→4,277 tok/s (1.76x)**, prefill-chunk 1024 **2,170→4,319 (1.99x)**, H2D copy 28.9→57.8 GB/s; decode only +2–7 % [S]. Prompt path is staging-bandwidth bound even on Gen5.
- Controlled measurement methodology: rank by **ms/round** on identical token streams, arms interleaved in one window, std dev <0.02 ms; warns single-side probes and single-kernel rankings mislead [D].

**(c) Transferable into Strata.** (i) **Persistent, snapshot-aware prefix cache** — the largest measured effect here is *not* a kernel but avoiding re-prefill of continuing agent turns (1 vs 15–17 full re-prefills). Strata already has prefix caching; the lab found it drops the last matched block of every hit, re-reading 2.4–2.9k tokens/turn, and that `--prefix-match-unit 16 --enable-mamba-fine-grained-prefix-cache` cut 12–14.5 s → 4.4–5.3 s [M, local]. Gain **high**, effort **medium**, risk **low** if byte-identical replies are gated. (ii) **Adaptive draft budget gated by active slots** (see §9.2) — gain **medium**, effort **low** (existing `--spec-min-p`), risk **low**. (iii) **Embedding-to-pinned-host** to buy KV capacity — gain **medium**, effort **medium**, risk **low** (same output). (iv) Interleaved same-window A/B discipline — gain **n/a (measurement quality)**, effort **low**, risk **none**. Non-transferable: NVFP4/FP8 MMA, TMA, PDL, `cp.async`, Windows VRAM ledger.

---

## 2. capy-flash (`ValerioDolci/capy-flash`, formerly `ninfer-tp2`)

**(a) What / requirements.** Inference server for Qwen3.8-Flash-Next (125B MoE), Qwen3.8-27B and Inkling 2 Mini on **one or two 16 GB RTX 50-series (sm_120) GPUs, no P2P**, 64–96 GB host RAM, CUDA 13.1, AVX2/AVX-512 CPU for the routed experts that do not fit in VRAM (computed on CPU from a page-locked host allocation) [D, README]. Status v0.16.4; tested on one machine. Not gfx906/HIP. Profiles: `--profile flash-next` = TP2, INT8 KV, elastic KV/expert slots, 262,144 ctx, MTP 3, 4 GiB idle KV + 8 conversation states in RAM, embedding in RAM.

**(b) Measured numbers [S, Ryzen 9 9900X, 96 GB DDR5-5600, 2x RTX 5070 Ti 16 GB, PCIe Gen5 x8+x8, Ubuntu, CUDA 13.1].**
- Agentic replay (53 turns, up to 81K tokens, ~90 % prefix reuse): capy-flash v0.6.0 **155 tok/s median decode, 177 s wall, 1.48 s TTFT (p90 2.62 s)**; Strata 0.1.45 same machine/day **98 tok/s, 268 s, 2.35 s**; Strata 3-bit IQ3_S **151 tok/s, 197 s, 1.60 s**. Prefill 3.5k/15k/55k: **2,422 / 4,615 / 4,828** vs Strata NVFP4 1,519/3,513/4,849 and Strata IQ3_S 2,216/3,811/5,233.
- **`--kv-ram-active`** [S, maintainer doc]: K/V code+scale and record planes of text + MTP pools in **page-locked device-mapped host memory** (CUDA VM, 2 MiB granules), growing 8,192 tokens at a time; only QSA indexer block keys stay in VRAM. A per-rank **device staging region**; before each QSA call the selected blocks are copied in. Decode/verify use a **per-layer block cache shared by all lanes** (4,096 slots default, 4 ways/set, 64-bit `atomicCAS` claims so MTP columns of a window share a block); prefill stages visible pages or the union of columns' selections. Attention kernel unchanged; **bit-identical** by construction, with exact-oracle tests.
  - Scattered pinned reads: **gather kernel ~27 GB/s** at 512 B–4 KiB random offsets vs `cudaMemcpyAsync` 0.2–2.8 GB/s and `cudaMemcpyBatchAsync` 1.9–13 GB/s [S]. Cost: cold T=1 step **0.5 ms (tp2) / 1 ms (tp1)**; prefill 15/31/62 ms per 2,048-token chunk at 64k/128k/262k. VRAM freed per GPU at tp2: **0.48 / 1.11 / 2.37 GB** at 64k/128k/262k (→ ~+10 expert slots/layer at 128k).
  - Three concurrent coding agents: **170.7 s vs 274.3 s**, median first token **1.77 vs 2.93 s**. At 4x32k, **43 % of selected blocks are fetched** with the shared 4,096-block cache (24 % at 8,192, 16 % at 16,384 — larger region costs VRAM and is *not* faster).
  - Decode by lanes at 32k: MTP 3 gives 141.3 / 178.2 / 148.9 tok/s at 1/2/4 lanes; **MTP 1 gives 127.7 / 191.1 / 184.0** — four MTP windows (16 columns) exceed the 8-token fast path of the expert kernels, so reducing draft depth **wins from 2 lanes upward** [S]. This is the cleanest "adaptive MTP by active slots" measurement found.
- **`--adaptive-draft N`** [S, v0.16.4]: Flash-Next 64 GB replay −3.7 % → **+0.1 %** vs MTP3, JSON +11–19 %, whole code edit +22 %, quoting +14 %; on 27B DFlash2 JSON +23 %, code edit +37 % but agent session −2.4 %, so the profile keeps 7 fixed drafts.
- Optional prefill switches, all **lossy and off by default**: `--tp-ar-payload int8` +7–8 % prefill (PPL −0.22 %), `--q8-a8 128` +7–8 % (+0.21 % PPL), `--attn-pv-f16acc` **+6 %/18 %/25 % at 16k/64k/128k on 27B** (+1.1 % PPL). Three together +28–29 % prefill with GSM8K 0.9788 vs GB300 vLLM 0.9811 (p 0.38) [S].
- Known limits [S]: prompts prefilled **one lane at a time**; two-request decode only 1.2–1.4x single, four only 1.1–1.2x; RAM (not VRAM) is the binding constraint; moving idle conversations RAM↔GPU shares PCIe and slows other requests.

**(c) Transferable into Strata.** (i) **Shared staging block cache across concurrent decode lanes** — direct analogue of Strata's multi-window pipeline: one cache per layer, claims shared by the W columns of an MTP window, invalidation on every page write/table publication; measured 43 %→16 % bytes fetched and 274→171 s on 3 agents. Gain **high**, effort **medium-high**, risk **medium** (invalidation correctness; capy-flash ships exact tests). (ii) **MTP depth as a function of active slots** — gain **medium-high**, effort **low**, risk **low** (§9.2). (iii) **Pinned host KV + gather kernel instead of per-chunk `cudaMemcpyAsync`** — the 27 GB/s vs 0.2–2.8 GB/s ratio is the reason async staging works; gain **high** on this box, effort **medium**, risk **medium** (§9.3). (iv) **Persistent conversation state/KV snapshots across restarts** — gain **medium**, effort **medium**, risk **low**. (v) INT8 TP prefill payload and Q8-A8 are **not** transferable to gfx906 (no tensor cores), but the *pattern* — quantize the inter-card exchange, validate with paired KLD — is.

---

## 3. llaminar (`Llaminar/llaminar`)

**(a) What / requirements.** C++ LLM inference engine with its own quantized kernels for CPU (AVX-512-VNNI and AVX2 runtime images) **plus CUDA and ROCm backends, usable simultaneously**; tensor/pipeline parallelism and mixed-vendor deployments; alpha 2026 [D, project listing + author's comment in llama.cpp #25618]. No published gfx906/MI50 numbers. Two concrete ideas surface in local refs and upstream discussions.

**(b) Evidence.**
- **Batch invariance** [D + M on other hardware]: the Llaminar developer states MTP requires a batched/grouped decode for M=3 to be **bitwise identical** to three serial decodes; "cosine/KL is not enough. 0.999999999 is not enough" — one ULP flips a near-tie. In llama.cpp issue #25618, quantized-target MTP/DSpark greedy output diverges from vanilla on Vulkan, Metal, CUDA and ROCm/gfx1151; e.g. Qwen3.8-27B Q6_K + MTP on R9700/Vulkan: n_max=1 with Q8_0 V cache BUG, F16 V cache byte-exact **for one prompt but 0/5 other prompts**. Root causes isolated by other commenters: single-token vs multi-token FA kernel choice (VEC f32 Q vs MMA f16 Q), MMVQ warp count 8 vs 2, tile/split_k chosen from N, MMVQ not bitexact across batch size. A CUDA patch keeping batches ≤4 on the vec kernel with a **fixed KV split** made 9/9 and 6/6 answers identical (unpatched 2/3 and 3/6), cost ~12 % for MTP at 67k, **no cost without MTP** [S]. Generic proposal: a CI `test-backend-ops` gate comparing batched vs sequential logits bitwise.
- **Llaminar FA / KV re-read elimination across q-tiles** [D, local vllm-src docs]: ranked as ~6–9 % of the verify step, **weeks-scale rewrite**, and only pays when `grid_x > 1` — "moot at Sq=5 until a tile change lands". The local lab tested a forced `ncols=1` variant: PASS numerically but **+29 % worse (3,588 vs 2,776 µs @120k)** because each q-tile streams the full KV range, doubling DRAM traffic; it was reverted [M, local, `DEVLOG-fa-verify-sq8.md`].

**(c) Transferable into Strata.** (i) **Batch-invariance gate as a correctness invariant, not a speed feature** — highest-priority *guardrail* for any Strata change that alters verify-window shape, pipeline width or quant path. Strata's own PR #5361 already found a race from a shared slice-sum buffer between streams and fixed q8_1 double quantization; this is the same family. Gain: **prevents regressions** (and enables batched windows to be trusted), effort **medium**, risk **low**. (ii) KV re-read elimination: **do not port now** — local measurement says the precondition (`grid_x>1`) is false at the current verify shape [N]. Record as a future item behind a tile change.

---

## 4. fork-serve / Sebastian Haas case study

**(a) What / requirements.** `sebastianhaas.dev/projects/gfx906-inference`: C++/HIP llama.cpp fork plus **fork-serve, a Rust layer around libllama** with scheduling, caching, and MTP/DFlash integration. Hardware: **one or two gfx906 cards** — 2x Radeon Pro VII 16 GiB at ~190 W for the 35B results, MI50 at 150/190 W for others; Q4_0 / Router257 weights; CPU expert offload for some runs; q8 KV. Not the same as `mi50-vllm-lab` (sbm-labs), though both are single-owner gfx906 reports [D].

**(b) Measured numbers [S, development measurements Aug–Sep 2026, private archive, not independently replicated; author notes AI assistance and revised earlier explanations].**
- Qwen3.6-35B-A3B: DFlash code peak **149.8 tok/s** (gate sweep; selected profile ~145); base/Lookup → DFlash selected profile **97→145 (+49 %)**; no-drafter **72→99 (+38 %)**; DFlash at 6k **37→82 (2.2x)**. Workload matters: 145 on code, 90 prose, 88 story vs ~100 base.
- Lightning 30B-A3B DSpark code peak **163 tok/s** short code (2x MI50 @190 W, 16k ctx, NMAX 7, PMIN 0.7); prose 140–143, longer code 112. Qwen3-8B 32k decode **14.9→60.5 (4.1x)** vs upstream b10524's full-KV conversion path; batch16 f16 KV **329→586 (+78 %)**. Lightning 30B 32k **49.4→91.0 (+84 %)**, Q4_0/q8 KV/6 CPU expert blocks.
- Concurrent serving: **375→750 tok/s aggregate** (one→two MI50, 8 streams/card, Qwen3-8B Q4_0; 377+373 on two cards); separate 1,150 tok/s pipeline figure includes prefill and is not decode-only.
- Agent follow-up prefill **706 ms→49 ms (93 % lower)** at turn 4 of a 5-turn test with opt-in **DFlash prefix resume**; best effective agent-loop throughput 97.8 tok/s (not a 14x whole-task speedup).
- **Double-buffered shared-memory staging** in small-batch quantized kernels; PMIN (min draft probability) sweep; 35-model comparison median decode +5.0 % with one slightly negative point. Qwen3.5-35B APEX Mini pp512 120.98→939.04 (7.76x) attributed to a Q2_K register-spilling fix, with a provenance caveat [S].
- Most useful negative lesson [D]: a batch-512 perplexity check passed while a batch-1 test exposed **missing token history across graph boundaries** in the Flash-Next port — both earlier paths passed without exercising the state transition that mattered.

**(c) Transferable into Strata.** (i) **Prefix-resume / DFlash state snapshots for agent follow-up turns** — corroborates §9.1 with gfx906 hardware; gain **high**, effort **medium**, risk **medium** (state across graph boundaries). (ii) **Double-buffered LDS staging for M≤8 verify kernels** — gain **medium**, effort **medium**, risk **low** (output-preserving). (iii) **Workload-stratified reporting and PMIN sweep** — gain **measurement quality**, effort **low**. (iv) **q8 KV to avoid a baseline's full-KV conversion cost** — already partly in Strata (`--kv int8`); gain **low additional**. Caveat: all numbers are single-owner, workload-specific, and full artifacts are unpublished.

---

## 5. mx-llama.cpp (`mxxm-t/mx-llama.cpp`)

**(a) What / requirements.** llama.cpp fork with load-time weight repacking and wave64 GCN kernels; local clone `refs/mx-llama.cpp`. Measured on **1x MI50 and 2x MI50 tensor** with ROCm; GGUF Q8_0/IQ4_NL/Q6_K/Q5_K_M/Q5_1/Q4_K_M. Single-box, pre-GCN-fork numbers [S].

**(b) Measured numbers [S, local FEATURES.md + lab notes].**
- Load-time repack prefill vs canonical: **Q8_0 +12 to +41 % (bit-exact)**, **IQ4_NL +133 %/+112 % (PPL 7.4748 vs 7.4741)**, Q6_K +69 %/+59 %, Q5_K_M +55 %/+50 %, Q5_1 +84 %/+74 %, Q4_K_M only +2 %/+5 %.
- Two-plane Q8_0 layout (de-aliased int8 quant rows + f16 scale, stride padded by one 32-value sub-block at powers of two): **+21…+51 % multi-token GEMM**, single-token matvec −1.1…+6.4 %.
- Adaptive lane count from K: **K≥5120 +13.8 %, K≤2048 −9.5 %**; gated on `RP_NC_MIN_ACCUM=4`, `RP_NC_LANES_WIDE=32`, grid ≥ 2·nsm [D].
- Dedicated single-token GDN decode kernel: **35.7→16 µs** (wave64, 8 lanes/col) [S, kernel timing].
- `__gfx906__` `#pragma unroll 2`: removes 22 % of address adds and 20 % of LDS reads; full unroll spills 686 registers and is ~50 % slower [N].

**(c) Transferable into Strata.** Quant repack is the **single biggest dense-prefill lever** in the fork family (§9.6). Strata's insertion point is `STRATA_DENSE_MMQ=1` (GGUF prompt projections via int8 MMQ through `hip_compat/`), but Strata's docs warn greedy text can diverge after a few dozen tokens from q8_1 rounding, so this is opt-in and needs a paired KLD/greedy gate. Gain **high**, effort **medium-high**, risk **medium**. Adaptive-lane gating and the unroll-2-without-spill rule are cheap kernel-shape ideas with **low** risk.

---

## 6. milpster/gfx906-llama-cpp

**(a) What / requirements.** Production llama.cpp fork for gfx906 (Radeon VII / MI50 / MI60) and mixed ROCm+Vulkan rigs; **2x Radeon VII + 3080** in the reported setup, ROCm 7.1.x, GGUF Q6_K and other types; 250k context on 40 GB VRAM for a 27B [D, local `refs/gfx906-llama-cpp`, FORK-SURVEY / FINDINGS.md]. Last upstream sync 2026-09-03.

**(b) Measured numbers [S].**
- **+23 % PP16384, +11 % TG at 120k**, bit-identical outputs (sha + token-for-token) vs upstream master; Level1Techs update: **+14.1 % PP / +9.3 % fill**, temp0 sha identical across builds.
- FINDINGS: `v_dot4_u32_u8` **2.27 T-instr/s (9.06 TOPS per Radeon VII)**; unoptimized MMQ at ~41 % of theoretical issue rate; tuning tile dimensions/unrolls pushes to **55 % (+34 % prefill)**. Memory wall at 155k: larger draft ubatch → OOM from decoder activation scaling.
- **[N] Five MMQ inner-loop restructure variants failed**; "~41 % issue ceiling is structural on gfx906". What worked: **wave64 kernel tables, including MMQ tiles (Q6_K I=64), plus 1–2 waves (about +20 % PP)**.

**(c) Transferable into Strata.** The **wave64 MMQ tile table + 1–2 wave occupancy** recipe is directly the shape used by Strata's HIP MMQ path; gain **medium-high**, effort **medium**, risk **low**. The five negative inner-loop results and the 41 % ceiling mean **do not spend time on MMQ inner-loop restructuring** [N]. The 155k ubatch/OOM wall argues for capping prefill chunk/ubatch at long context, corroborating capy-flash's "one lane at a time, 4096 default".

---

## 7. vLLM gfx906 forks

**(a) What / requirements.** Family of Python/Triton/HIP forks. `KIntegrated/vllm-gfx906-mobydick` (at HEAD) = dense GEMV M=1, MoE W4A16 GEMM, `max-ilp` twin translation units, gfx906 architecture notes; `ttdxq/gfx906-vllm` = handwritten prefill attention scan, push all-reduce, `mlock` fix; `cassettesgoboom/gfx906-fa-vllm` = foundational paged int8-KV FA kernels; `ai-infos/vllm-gfx906-mobydick` = QSA-FN recon/devlogs and cluster runbooks; `nlzy/*`, `PowerfulGhost|szdxs114514/vllm-mi50` = older/lightweight forks. Hardware ranges **2x MI50 16 GB @90 W** up to **8x MI50 32 GB**; models Qwen3.8-27B-AWQ-INT4, Flash-Next (4x32 GB only), MiniMax-M2.7, Qwen2.5-72B GPTQ.

**(b) Measured numbers.**
- `mi50-vllm-lab`, **2x MI50 16 GB @90 W, Qwen3.8-27B-AWQ-INT4** [M, single box]: DFlash2 k=7 **10.2→73.7 tok/s mean, 85 peak**; MTP k=3 49.9→65.1; prefill cold 63k **90.4→160.4 tok/s**; decode at 61k **29.1→48.2**; TP=2 all-reduce **72→28 µs**; agent follow-up 16k **12.1–14.5 s→4.4–5.3 s** with `--prefix-match-unit 16 --enable-mamba-fine-grained-prefix-cache`, ~60k **~45 s→6.2 s** [M].
- Custom kernels [M]: `fa_pth` prefill FA reading int8 per-token-head KV in place **4.45 TFLOPS, 3.5x tuned Triton / 1.9x**; `pth_dec` split-K decode **3.2–4.5x** Triton (one read of each key for all 24 query rows, fp16 dots, graph-safe); `skinny.cu` lm_head M=7 10.3→3.4 ms; `w4.cu` 1.1–1.7x/layer.
- QSA-FN on **4x MI50 32 GB, TP4, fp16, MTP k=3**: **46.8 tok/s B=1**; fp16 QSA pair ~**3.9x cheaper** than bf16 (sparse kernel 26.5 vs 116.5 ms at T=1024/L=16384/TOPK=2048), top-2048 membership agreement 1.00000; drafter CUDA graphs +6 % decode, cost 2.3 % KV; prefix caching off leaves decode unchanged (26.32 vs 25.76/26.38) but cuts reuse x21.4→x1.35; full CUDA graphs fail (`hipErrorStreamCaptureUnsupported`) because the PLE lookup is a host gather with blocking D2H [M, single box]. The model does **not** fit 2x16 GB (~60 GB W4A16 weights).
- `ttdxq` [S]: handwritten prefill scan **1.75–2.4x** at 16k–131k; ROCm pinned allocations cause KFD queue pauses of seconds from compaction, fixed with `mlock2(MLOCK_ONFAULT)` + `vm.compact_unevictable_allowed=0`.
- `vllm-mi50` 2x MI50 32 GB, ROCm 6.3, vLLM 0.9: Qwen2.5-72B GPTQ **17.77 / 33.53 / 57.47 tok/s at B=1/2/4**, prefill 159.66 tok/s [S]. 8x MI50 MiniMax-M2.7 AWQ ~64 tok/s peak [S].
- `max-ilp` [M, kernel level]: +19–24 % on dense M=1 4-bit GEMMs but −14–23 % on M≥2 and −2.2 % MoE; fixed by compiling a **separate `max-ilp` translation unit only for M=1**. LDS +1 vec4 padding: 1,865→3,974 GB/s.

**(c) Transferable into Strata.** (i) **Q8 paged FA / split-K decode** — already partially realized in Strata's `--kv int8` and k14 kernels; the measured 3.2–4.5x decode gain is the template for further verify-shape work (§9.4). (ii) **`mlock` + reusable pinned staging buffer, host-to-host copies avoided** — directly addresses the 36 % host-idle and 72.6 %-wait profile on this box (§9.3). (iii) **M=1 vs M≥2 split compilation** and **shape-aware launch configs** — low risk, medium gain. (iv) **Prefix-cache fine-grained matching for hybrid/Mamba models** — already identified by the lab as a 2.3–3x TTFT win [M]. (v) **Do not attempt** full CUDA-graph capture of host-gather paths; QSA-FN's failure mode is a direct warning for Strata's graph replays.

---

## 8. Cross-cutting transferable ideas (the six requested levers)

### 9.1 Shared compute steps across concurrent requests — **rank 1**
- *Evidence:* Infernix replay 84.5 % vs 46.1 % prompt tokens from cache, 1 vs 15–17 full re-prefills, 3.1 vs 12.3 s TTFT [S]; capy-flash 4,096-block per-layer shared cache fetches 43 % of selected blocks at 4x32k vs 16 % at 16,384, three agents 274→171 s, TTFT 2.93→1.77 s [S]; `lcpp-mi50-3090` `GGML_EXP_Q8_SHARE` quantizes shared fp32 activations to q8_1 **once** and runs several dependent matvecs over the cached buffer [D]; local lab: 47 % of decode time serial because of per-request repetition penalties (+14–17 % recoverable) [M, local].
- *Strata move:* share the Q8 quantization/router/hyper-connection prefix work across lanes in a window, and share selected-KV blocks across lanes with claims + generation invalidation; audit the penalty-driven serial-decode path. **Gain high / effort medium / risk medium**.

### 9.2 Adaptive MTP limiting by active slots — **rank 2**
- *Evidence:* capy-flash MTP1 vs MTP3 crossover (from 2 lanes: 191/184 vs 178/149 tok/s); `--adaptive-draft` replay −3.7 %→+0.1 %, JSON +11–19 %, code +22 % [S]; Infernix Ornith +14 % at 1 request but −6 % at 2, `auto` draft budgets [S]; Haas PMIN sweep [S]; vLLM dynamic SD lookup table (K=3→1→0 as batch grows) [D]; Strata A770 sweep `--spec-min-p 0.0/0.5/0.7` = 10.4/12.2/11.8 tok/s (0.5 best) [M, local, different card]; local Flash-Next: `--spec 3` loses, `theta` inert [M].
- *Strata move:* gate draft depth on **active lanes**, smoothed acceptance and the measured `t_fresh` penalty, using existing `--spec-min-p` / `mtp_max` knobs; keep verification output-preserving. **Gain medium-high / effort low / risk low**.

### 9.3 Async pinned staging in the prompt pipeline — **rank 3**
- *Evidence:* Strata's own `--adapt-async 1` on a 3060 (IQ3_XXS decode 33.07→38.71, prompt 97.8→104.2, storage reads 1105→717 GB; IQ2_XS 48.71→51.40 / 137.4→141.5; 3 interleaved runs, 120 ShareGPT req) [S, single box]; Strata reusable pinned staging buffer for HIP expert uploads including prompt-cache refills [D]; local profile: 36 % of a decode window GPU-idle on host work, `wait` 72.6 % of 26.80 ms [M, local]; capy-flash gather 27 GB/s vs `cudaMemcpyAsync` 0.2–2.8 GB/s [S]; Infernix x8→x16 prompt 1.76–1.99x [S]; Haas double-buffered LDS staging [S]; ttdxq `mlock2` [S].
- *Strata move:* async stream-ordered gather into a reusable pinned region instead of per-chunk copies; guard with `STRATA_ARENA_PIN_GIB`; pin the compaction sysctl; apply the same staging contract to prompt chunks and prefix-cache refills. **Gain high on this box / effort medium / risk medium** (pageable fallbacks and device-loss reports exist).

### 9.4 Q8 flash attention — **rank 4**
- *Evidence:* `fa_pth` 4.45 TFLOPS, 3.5x Triton; `pth_dec` split-K 3.2–4.5x [M, 2x MI50 16 GB @90 W]; llama.cpp FA PRs #15769/#15927/#15982 on MI50/MI60 8B pp16384 38.35→203.44→508.27→606.21→707.96 tok/s [M]; llama.cpp issue #31769 on **2x MI50 @ROCm 7.2.4, Qwen3.8-27B layer-split 8k**: whole-fork 18.0→29.9 tok/s but the author explicitly says the FA kernel's individual contribution was **not isolated** [S]; gfx906 has no fp8, so "Q8" is int8/q8 or fp16 KV [D]. int8 QSA for Flash-Next on gfx906 is **capacity-only and up to 2.68x slower in prefill** [M, local `from_scratch_stacks.md`].
- *Strata move:* keep `--kv int8`; target the verify-window shape (Sq≈5) with one-read-per-key split-K, fp16 Q dots, fp32 scale products; validate with KLD and greedy windows, not bit-equality. **Gain high at long context / effort medium-high / risk low-medium**. Do **not** chase 6-head GQA packing (measured slower [N]) or `llaminar` q-tile dedup at the current shape (moot/+29 % worse [N]).

### 9.5 Quant repacking — **rank 5**
- *Evidence:* mx-llama.cpp IQ4_NL +133 %, Q8_0 +12–41 % bit-exact [S]; furnace Qwen3.8-27B UD-Q4_K_XL pp512 325 vs 216 tok/s with repack on/off at 225 W [S]; milpster wave64 tile table +34 % [S]; exabit tile table = 89 % of its Q8_0 gain [S]; Strata's `STRATA_DENSE_MMQ=1` is the insertion point but "greedy text can diverge after a few dozen tokens (q8_1 rounding)" [D, Strata docs]. L2 prefetch is a measured **negative** [N].
- *Strata move:* port two/three-plane repack + per-`mmq_x` tile table into the gfx906 MMQ path behind an opt-in flag with a paired greedy/KLD gate; optimize load instructions per dot rather than occupancy. **Gain high for prefill / effort medium-high / risk medium**.

### 9.6 Paged KV / prefix caching — folded into 9.1
- *Evidence:* vLLM QSA-FN prefix caching changes TTFT dramatically while decode stays flat [M]; mi50-vllm-lab's two vLLM flags cut agent TTFT 2.3–3x [M]; Strata fieldnotes show fine-grained block matching matters for hybrid Mamba models [M, local]; capy-flash's host/disk tiers and persistent snapshots [S]. The mechanism is **shared compute**, so it is ranked with 9.1 rather than counted twice.

### Guardrail (not a speed rank): bitwise batch invariance
Before any shared-compute or multi-lane change, add a batched-vs-serial logit gate (fixed prompt, N=1 vs N=2…4, bitwise compare) as llaminar/vLLM/SGLang do. The divergence literature shows a 1-ULP change can flip a greedy token and that high acceptance does not imply invariance [M on CUDA/Vulkan/Metal/ROCm-gfx1151]. Strata PR #5361's stream-slice race is the same bug class [M, local].

---

## 10. Ranked shortlist — top 5 transferable ideas (gain / effort / risk)

| # | Idea | Evidence (M/S, hardware) | Gain | Effort | Risk | Strata hook |
|---|---|---|---|---|---|---|
| 1 | **Share compute & selected-KV blocks across concurrent lanes; persistent prefix/state snapshots** | Infernix 84.5 vs 46.1 % cache reuse, 3.1 vs 12.3 s TTFT [S, 1x RTX 5090]; capy-flash 43 %→16 % blocks fetched, 274→171 s / TTFT 2.93→1.77 s [S, 2x RTX 5070 Ti]; mi50-vllm-lab 12–14.5→4.4–5.3 s [M, 2x MI50 16 GB] | High | Medium | Medium | `--prefix-match-unit 16`, pipeline windows, lane-shared staging cache |
| 2 | **Adaptive MTP depth by active slots + smoothed acceptance** | capy-flash MTP1 vs MTP3 crossover at 2 lanes (191/184 vs 178/149) [S]; Infernix +14 %/−6 % by lane count [S]; Strata `--spec 3` loses, `theta` inert [M, local 2x MI50] | Med-high | Low | Low | `--spec-min-p`, `mtp_max`, controller `choose_window` |
| 3 | **Async pinned staging for prompt chunks / expert refills** | Strata `--adapt-async 1`: IQ3_XXS 33.07→38.71 tok/s, reads 1105→717 GB [S, 1x 3060]; capy-flash gather 27 vs 0.2–2.8 GB/s [S]; local 36 % idle / wait 72.6 % [M, local 2x MI50] | High (this box) | Medium | Medium | `STRATA_ARENA_PIN_GIB`, reusable pinned staging ring, `mlock2` + sysctl |
| 4 | **Q8 paged FA / split-K verify attention** | `fa_pth` 4.45 TFLOPS 3.5x, `pth_dec` 3.2–4.5x [M, 2x MI50 16 GB @90 W]; issue #31769 whole-fork 18→29.9 (not isolated) [S]; llama.cpp MI50 pp16384 38→708 tok/s [M] | High (long ctx) | Med-high | Low-med | `--kv int8`, k14 verify kernels; KLD gate |
| 5 | **Two/three-plane quant repack + wave64 MMQ tile table** | mx-llama.cpp IQ4_NL +133 %, Q8_0 +12–41 % bit-exact [S, MI50]; milpster +34 % [S, 2x Radeon VII]; Strata `STRATA_DENSE_MMQ=1` opt-in [D] | High (prefill) | Med-high | Medium | opt-in flag + greedy/KLD gate; skip L2 prefetch [N] |

*Cross-cutting guardrail: bitwise batch invariance gate before shipping #1/#2 (llaminar definition; llama.cpp #25618 evidence).*

---

## 11. Gaps and cautions
- **No non-Strata end-to-end Flash-Next number on exactly 2x MI50 16 GB @90 W** was found; the closest (vLLM QSA-FN 46.8 tok/s, furnace 62 tok/s) use **4x MI50 32 GB / higher power / larger quants** and are not comparable [E].
- All capy-flash, Infernix, Haas and mx-llama.cpp results are **single-box, single-owner**, often AI-assisted, with unpublished raw artifacts; treat absolute tok/s as box-specific.
- `llaminar` and `capy-flash` are not in the local ref tree; their FA/staging details come from documentation and maintainer notes, not inspected gfx906 source.
- The `llaminar` q-tile KV-reread idea and 6-head GQA packing are **measured negatives/moot** on the current verify shape [N]; do not schedule them before a tile change.
- Nothing here was run on the GPU and no source file was touched; every number is from web or local documentation cited above.
