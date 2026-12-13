# Numeric-format translation layers and integer dot-product exploitation for LLM inference, mapped to gfx906 (MI50)

*Target: 2x MI50 (gfx906, wave64, 60 CU, ~1.0 GHz at 75 W). Native: FP32 FMA, v_fma_mix_f32, v_pk_fma_f16, v_dot2_f32_f16, v_dot4_i32_i8, v_dot8_i32_i4. No bf16, fp8, fp4 or MFMA. "[local: ...]" marks evidence I checked on this machine: Strata's vendored llama.cpp at /root/strata-ab/src/llama-3cf03257/llama.cpp (commit 3cf03257f, 2026-09-20), and a rocBLAS from a ROCm 10.1 container snapshot at /var/lib/containerd/io.containerd.snapshotter.v1.overlayfs/snapshots/1131/fs/opt/rocm/core-10.1/lib/rocblas/library/gfx906/. Strata measurements below come from the coordinator (2026-11-08): bf16->fp16 prompt-path GEMMs gave +16-31% prefill with byte-identical greedy output. FP16 range counters on real prompts: activation max |x| = 78.6, GEMM output max |y| = 347, BF16 weight max |w| = 8.56, zero overflows.*

## 1. How translation layers (ZLUDA, SCALE, chipStar, HIPIFY) and vendor libraries map missing bf16/fp8/matrix-core features onto older hardware: compile vs load vs run time, and cost

### Takeaway
No compatibility layer adds bf16, fp8 or MMA capability to hardware that lacks it. The layers move code between vendors, either at compile time (SCALE) or at load time through LLVM (ZLUDA, chipStar), and they hand GEMMs to vendor libraries. On old GPUs those libraries handle a missing format in one of two ways: they decode it in registers inside the GEMM inner loop and use the widest native FMA, or they repack weights at load time (the Marlin approach).

ZLUDA does not support Vega/gfx906. SCALE does list gfx906.

On MI50, the translation that actually sets the speed happens in rocBLAS and llama.cpp:
- **bf16:** rocBLAS ships only untuned "fallback" bf16 GEMM kernels for gfx906. They expand bf16 to fp32 with shift/mask and then use v_fmac_f32.
- **fp16:** rocBLAS's tuned fp16 high-precision-accumulate (HPA) kernels mostly use v_fma_mix_f32, which runs at the FP32 MAC rate. Only some of them use v_dot2_f32_f16.

This explains Strata's +16-31%. It also suggests about 2x of fp16 math headroom is still unused.

### Cited Findings
**Compatibility layers**
- ZLUDA runs PTX modules through a series of transformation passes that produce LLVM bitcode. That bitcode is "fed into the installed ROCm/HIP driver", which compiles it into a binary for the installed GPU — [ZLUDA Q1 2025 update](https://vosen.github.io/ZLUDA/blog/zluda-update-q1-2025/)
- PTX sets denormal and rounding behaviour per instruction (.ftz, rounding suffixes), while AMD uses global mode registers. ZLUDA now inserts S_DENORM_MODE / S_ROUND_MODE / S_SETREG instructions based on the control-flow graph, and uses integer linear programming (microlp) to minimise how many it inserts.
  - Cost: with ROCm 6.3, a rounding intrinsic such as `__fadd_rz` compiles to a function call plus two register writes, which the author calls "too much overhead to be acceptable".
  - Correctness: hardware-agnostic LLVM passes can still produce incorrect results around the mode-setting instructions.
  - Source: [ZLUDA Q1 2025 update](https://vosen.github.io/ZLUDA/blog/zluda-update-q1-2025/)
- ZLUDA "supports AMD Radeon RX 5000 series and newer GPUs"; "Older consumer GPUs (Polaris, Vega, etc.) and server-class GPUs are not supported", because those architectures "differ significantly from recent desktop GPUs" — [ZLUDA FAQ](https://zluda.readthedocs.io/latest/faq.html)
- The ZLUDA repo has library shims (zluda_blas, zluda_blaslt, zluda_dnn, zluda_fft, zluda_sparse, zluda_ml) and a zluda_cache component. The README does not say which ROCm libraries back them — [ZLUDA GitHub](https://github.com/vosen/ZLUDA)
- SCALE is "a drop-in replacement for NVIDIA nvcc, capable of compiling nvcc-dialect CUDA for AMD & NVIDIA GPUs". For AMD it "provides the CUDA runtime, driver, and math libraries", and the CUDA-X APIs are "wrapper libraries ... delegating to the corresponding ROCm libraries". Its supported-target table lists "MI50 / MI60, GCN 5.1, gfx906" — [SCALE docs](https://scale-docs.pages.dev/stable/)
- SCALE accepts inline PTX asm and "will attempt to compile it for AMD along with the rest of your program". It warns that when code or inline PTX assumes a 32-bit lane mask, it may issue a warning but cannot always fix the intent. (This comes from a search-result excerpt; the page returned 404 on direct fetch.) — [SCALE inline PTX](https://scale-docs.pages.dev/stable/manual/inline-ptx)
- Spectral Compute's paper says the compiler translates CUDA kernel code and PTX inline assembly to AMD machine code — [SCALE talk PDF](https://events.grnet.gr/event/171/contributions/819/attachments/569/914/SCALE%20a%20Cross-Vendor%20extension%20of%20the%20CUDA%20Programming%20Model%20for%20GPUs%20-%20Pavlidakis%2C%20Scale.pdf)
- The SCALE v1.5.0 (2025-11-15) changelog lists gfx906 among newly supported targets (search excerpt) — [SCALE changelog](https://scale-docs.pages.dev/stable/manual/changelogs/v1.5.0/)
- chipStar compiles HIP/CUDA for SPIR-V platforms and runs on OpenCL or Level Zero. The OpenCL runtime builds device-specific binaries from the SPIR-V, and the cache key covers the SPIR-V, the driver option strings and the loaded runtime libraries. Warp primitives need subgroup shuffles, ballots and `cl_intel_required_subgroup_size`. The README admits "known low-performance optimizations that are still to be done" — [chipStar GitHub](https://github.com/CHIP-SPV/chipStar)

**Vendor-library and engine fallbacks**
- vLLM FP8 on GPUs without FP8 hardware:
  - FP8 compute needs compute capability > 8.9. "FP8 models will run on compute capability > 8.0 (Ampere) as weight-only W8A16, utilizing FP8 Marlin" — [vLLM FP8 docs v0.10.0](https://docs.vllm.ai/en/v0.10.0/features/quantization/fp8.html)
  - Current docs: GPUs without native FP8 (Turing/Ampere) "land on weight-only (W8A16) Marlin", and "an explicit backend that is not supported on your hardware raises an error rather than falling back" — [vLLM FP8 docs (latest)](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/)
- gpt-oss (MXFP4) runs on Ampere by default with the TRITON_ATTN backend and "Marlin MXFP4 MoE" — [vLLM GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)
- llama.cpp HIP backend, BF16 GEMMs:
  - `fast_bf16_hardware_available()` is true only for AMD RDNA3+/CDNA and NVIDIA Ampere+.
  - On AMD without fast bf16, BF16 GEMMs with more than 32 columns (`src1->ne[1] > 32`) are computed in F32.
  - Per-op `GGML_PREC_F32` forces F32, and the env var `GGML_CUDA_CUBLAS_COMPUTE_TYPE` (f32/f16/bf16/auto) overrides the choice.
  - Source: [llama.cpp ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu) [local: ggml-cuda.cu L1622-1660; common.cuh L333-336]
- llama.cpp's F16 cuBLAS path uses `CUBLAS_COMPUTE_16F`. It switches to F32 compute and output (`prefer_f32_output`) only for Volta, RDNA4 and CDNA, so not for gfx906 — [llama.cpp ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu) [local: L1397, L1509-1522]
- mx-llama.cpp: on pre-CDNA/pre-RDNA3 AMD, "BF16 matmuls over more than 32 columns compute in F32". This gives +18-19% prefill on UD/`*_XL` quants that keep BF16 tensors; `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` restores the old behaviour — [mx-llama.cpp FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)
- llama.cpp emulates matrix-core MMQ on hardware without MFMA/WMMA/Turing-MMA by switching to a separate dp4a tile layout (`mmq_get_dp4a_tile_x_sizes`) [local: mmq-load-tiles.cuh L1366-1373]
- `ggml_cuda_dp4a` maps to `__builtin_amdgcn_sdot4` on CDNA/RDNA2/gfx906. gfx900/RDNA1 have no dot4, so it is emulated there with SDWA `v_mul_i32_i24` + `v_add3_u32` sequences — [llama.cpp common.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh) [local: common.cuh L720-735]

**What rocBLAS actually runs on gfx906** (local static disassembly of the ROCm 10.1 rocBLAS. Counts are static instruction occurrences over all kernels in each file, not dynamic counts.)
- **Library coverage:** bf16 problem types (`Type_BB_HPA`, `Type_BS_HPA`) exist only as `*_fallback_gfx906.hsaco`, with no tuned assembly `.co`. The fp16 types HH_HPA, HS_HPA and HH, and the int8 type 4xi8I_HPA, all have tuned `.co` libraries [local: .../rocblas/library/gfx906/]
- **BB_HPA fallback (bf16):** 7,192 v_fmac_f32 + 4,116 v_lshlrev_b32 + 1,660 v_and_b32, and no fma_mix or dot2. In other words, bf16 is expanded to fp32 with shift/mask, then multiplied with fp32 FMA [local]
- **HS_HPA tuned (fp16 in, fp32 out):** 26,512 v_fma_mix_f32 and no v_dot2_f32_f16 [local]
- **HH_HPA tuned (fp16 in/out, fp32 accumulate):** 174,112 v_fma_mix_f32 + 49,744 v_dot2_f32_f16 [local]
- **HH (fp16 compute):** 59,356 v_pk_fma_f16 + 4,622 v_pk_mul_f16, so these kernels accumulate in fp16 [local]
- **4xi8I_HPA (int8x4 in, int32 compute):** 31,734 v_dot4_i32_i8 [local]

### Inferences
- **Which translation stage matters on gfx906.** Only compile-time paths apply: HIP, or SCALE for CUDA sources. ZLUDA is ruled out by its hardware support, and chipStar needs a SPIR-V driver path. The cost that matters is not the translation layer itself. It is (a) the per-element conversion work in GEMM inner loops (the bf16 fallback spends about 2 extra ALU ops per element pair) and (b) which tuned kernels exist for each type.
- **Why Strata gained +16-31%.** The gain fits a move from rocBLAS's untuned bf16 fallback (shift/mask + v_fmac_f32) to tuned fp16-HPA assembly. Both run at the FP32 MAC rate (v_fma_mix_f32 is 1 MAC/lane/clk), so the speedup came from tuning, fewer conversion ops and fewer bytes, not from more arithmetic throughput.
- **Remaining headroom.** A GEMM built on v_dot2_f32_f16 (2 MACs/lane/clk, fp32 accumulate) has about 2x the nominal math rate of the fma_mix kernels, and these prompt GEMMs are compute-bound.
  - Illustration at M = 2048 tokens, K = 10240, N = 320: about 13.4 GFLOP. That is about 1.75 ms at the fma_mix rate (7.7 TFLOPS at 1.0 GHz) and about 0.87 ms at the dot2 rate.
  - Weight, activation and output traffic is about 51 MB, roughly 0.05-0.06 ms at 0.8-1 TB/s, so memory is not the limit.
- **Check before going further.**
  - Confirm that Strata's translated GEMMs request fp32 compute (HS_HPA or HH_HPA).
  - Stock llama.cpp F16 GEMMs on gfx906 request COMPUTE_16F, which maps to the HH kernels that accumulate in fp16 (v_pk_fma_f16). That is lossy at K = 10240.
  - Use a rocprof kernel trace or rocBLAS logging to see which Tensile kernel runs for each shape, and whether it is a dot2 variant or an fma_mix variant.
- **Convert once at load, not in the loop.** Run-time conversion inside the inner loop is the pattern to avoid. Converting once at weight load (exact conversion plus repack) costs nothing per call. vLLM does the same when it folds the FP8/FP4 exponent-bias multiplier into the scales "at weight loading".

### Gaps
- I found no public description of how ZLUDA translates `mma.sync`/`wmma`. ZLUDA cannot run on gfx906 anyway.
- SCALE's "warp size options" page, which would explain how warpSize==32 code runs on wave64-only gfx906, returned 404. The fetched pages do not cover SCALE's handling of mma/wmma, bf16 or fp8 on GCN.
- I did not retrieve the HIPIFY documentation, so these notes make no claims about it.
- The fetched sources do not say whether v_dot2_f32_f16 issues at full rate on gfx906; this needs a microbenchmark. I did not measure the dynamic (executed) instruction mix of the rocBLAS kernels for Strata's shapes.
- I did not research the PyTorch/Triton bf16 and fp8 emulation paths.

## 2. bf16 -> fp16 (and fp8 / fp4 / MXFP4 / NVFP4) translation: exactness, range/overflow, scaling, accumulation, monitoring

### Takeaway
Converting bf16 to fp16 changes only the encoding; the value is exactly preserved for every |x| in [2^-17, 65280]. The product of two fp16 numbers is exact in fp32. So an fp16 GEMM with fp32 accumulation equals the bf16 GEMM except for summation order, which matches Strata's byte-identical greedy output.

Strata's measured maxima leave headroom of 2^7.6 for outputs, 2^9.7 for activations and 2^12.9 for weights. Pre-scaling each weight tensor by a power of two at load, and folding the inverse into the GEMM's alpha, makes the weight conversion exact down to 2^-29.

FP8 (E4M3, E5M2), FP4 E2M1 and MX/NVFP4 element values are all exactly representable in fp16, and FP4 values times 2 are exact int8. The range risks are in the block scales (E8M0 spans 2^-127 to 2^127) and in fp16 accumulation, not in converting the elements.

### Cited Findings
- IEEE binary16 has 1 sign, 5 exponent and 10 fraction bits. Its max is 65504, its smallest normal is 2^-14 (about 6.10e-5) and its smallest subnormal is 2^-24 (about 5.96e-8) — [Wikipedia: Half-precision](https://en.wikipedia.org/wiki/Half-precision_floating-point_format) (standard facts, not re-fetched)
- bfloat16 has 1 sign, 8 exponent and 7 fraction bits, with the same exponent range as fp32 — [Wikipedia: bfloat16](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) (not re-fetched)
- In RL fine-tuning, BF16 "introduces large rounding errors that breaks the consistency between training and inference". Reverting to FP16 "effectively eliminates this mismatch" with a few lines of code — [Qi et al. 2025, arXiv 2510.26788](https://arxiv.org/abs/2510.26788)
- In LLMs, "very few activations exhibit significantly larger values than others (e.g., 100,000 times larger)". These values are roughly independent of the input and act as "indispensable bias terms" — [Sun et al. 2024, Massive Activations, arXiv 2402.17762](https://arxiv.org/abs/2402.17762)
- Known fp16 failures in Qwen models:
  - Qwen2-VL produced inf in attention weights under fp16, which became NaN after softmax. The contributor notes that Qwen's docs say fp16 is not recommended — [transformers PR #33312](https://github.com/huggingface/transformers/pull/33312)
  - Qwen3-Embedding-8B produced NaN embeddings in fp16 on some code tasks, so those runs were redone in bf16 — [hakari-bench discussion](https://huggingface.co/datasets/hakari-bench/results/discussions/18)
- vLLM's Marlin dequantization routines (all from [vLLM csrc/quantization/marlin/dequant.h](https://github.com/vllm-project/vllm/blob/main/csrc/quantization/marlin/dequant.h)):
  - FP8 E4M3 to fp16: `(q & 0x80008000) | ((q & 0x7F007F00) >> 1)`, then multiply by 2^BIAS_OFFSET with BIAS_OFFSET = 8. To bf16: shift by 4 and multiply by 2^120.
  - FP4 E2M1 to fp16: mask `0x70007000`, shift by 3, multiply by 2^14. To bf16: shift by 6 and multiply by 2^126.
  - The header notes that `scale_factor * multiplier` "can be computed at weight loading". That turns scale(flop(bit_op(w))) into mul(bit_op(w), scale*multiplier).
  - E8M0 scales are converted to bf16 with `(q & 0xFF00FF00) >> 1`, and a comment notes "2 ** -127 in FP8E8M0 would become 0 in BF16".
- Marlin's int4-to-fp16 conversion, adapted from FasterTransformer (from the [Marlin kernel](https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu)):
  - Constants `LO = 0x000f000f`, `HI = 0x00f000f0` and `EX = 0x64006400` are combined with a LOP3 that computes `(a & b) | c`.
  - Low halves: subtract `SUB = 0x64086408` (1024 + 8, which also applies the -8 zero point).
  - High halves: fma with `MUL = 0x2c002c00` (1/16) and `ADD = 0xd480d480` (-72).
- llama.cpp MXFP4 (from [vecdotq.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh) and [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) [local: vecdotq.cuh L321-327; ggml-common.h L219, L1126-1129]):
  - The element table is `kvalues_fp4 = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}`, i.e. the E2M1 values times 2, stored as int8.
  - Elements are looked up with `get_int_from_table_16` and fed to dp4a against q8_1 activations.
  - The block scale is `d = e8m0_to_fp32(e) * 0.5 * d_q8`, computed in fp32.
  - `block_mxfp4` is a 1-byte E8M0 scale plus 16 bytes of nibbles per 32 values.
- gfx906 forks and MXFP4:
  - The iacopPBK gfx906 fork does the MXFP4 lookup with "two permutes plus arithmetic sign handling" and has an "MXFP4 load pipeline with an e8m0 conversion optimization" — [iacopPBK/llama.cpp-gfx906](https://github.com/iacopPBK/llama.cpp-gfx906)
  - mx-llama.cpp's MXFP4 repack keeps perplexity within 0.02% — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)
- Format definitions:
  - MX formats combine "a per-block scaling factor with narrow floating-point and integer types". The paper presents them as a "drop-in replacement for baseline FP32 for AI inference and training" — [Rouhani et al., arXiv 2310.10537](https://arxiv.org/abs/2310.10537)
  - In the OCP MX v1.0 spec, blocks of 32 elements share one E8M0 scale — [OCP MX spec](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (not re-fetched)
  - NVFP4 uses E2M1 elements, an FP8 E4M3 scale per 16-element micro-block, and an FP32 per-tensor scale — [NVIDIA: Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (not re-fetched)
  - FP8 E4M3 has a max of 448 and E5M2 a max of 57344 — [Micikevicius et al., arXiv 2209.05433](https://arxiv.org/abs/2209.05433) (not re-fetched)
- Ampere has no FP4 hardware, so FP4 there only saves memory — [insiderllm guide (secondary)](https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/)

### Inferences
These are derived from the format definitions. Every conversion described here is exact unless noted as lossy.

- **The exact window.**
  - A normal bf16 value is ±m·2^(e-7), with m an integer in [128, 255].
  - In fp16's normal range (e in [-14, 15]), bf16's 7 fraction bits fit inside fp16's 10, so conversion is exact.
  - The largest bf16 value below 65504 is 255·2^8 = 65280. Any bf16 value of 65536 or more overflows to inf.
  - In fp16's subnormal range the grid step is 2^-24, so a bf16 value is exact only if e - 7 >= -24, i.e. e >= -17.
  - So bf16 to fp16 is exact for every |x| in [2^-17 (about 7.63e-6), 65280], a span of about 33 binades. Values below 2^-17 round onto the subnormal grid with absolute error <= 2^-25. Values below about 2^-25 round to zero.
- **Why the GEMM result is unchanged.** fp16 significands are 11 bits, so a product needs at most 22 bits, which fits in fp32's 24. Every product is therefore exact in fp32. With fp32 accumulation (v_fma_mix_f32, v_dot2_f32_f16 or fp32 FMA), a translated GEMM equals the bf16-to-fp32 reference except for summation order and fused rounding. That is exactly the byte-identical greedy behaviour Strata observed.
- **Headroom from Strata's measured maxima.**
  - Weights: 8.56, so 65280/8.56 is about 7,600, or 2^12.9.
  - Activations: 78.6, about 830 or 2^9.7.
  - Outputs: 347, about 189 or 2^7.6.
- **Making weight conversion exact for practically every weight.**
  - At load, multiply each bf16 weight tensor by 2^12 (8.56·4096 = 35,062, which is <= 65,280) and pass alpha = 2^-12 to the GEMM.
  - Both multiplications are by powers of two, so both are exact. The exact window moves to [2^-29, 15.9] in original units.
  - At load, count the weights with |w| < 2^-17 to decide whether this pre-scale is needed at all.
- **Activation pre-scale limits.** Pre-scaling activations by up to 2^7 still keeps an fp16 output below 65504 (347·128 = 44,416). A 2^8 pre-scale would overflow an fp16 output (88,832) unless the output or epilogue stays in fp32.
- **Rounding source matters.** If the old bf16 GEMM was fed fp32 activations rounded to bf16, then rounding them to fp16 instead is strictly more precise within range (3 extra bits). The output would then differ from the bf16 path, but it would be closer to the fp32 reference.
- **Keep fp32 accumulation.** Accumulating in fp16 (v_pk_fma_f16, as rocBLAS's HH kernels do) over K = 10240 loses precision, because the accumulator has only 11 significant bits. Keep fp32 accumulation; dot2 also removes the per-pair fp16-to-fp32 conversion work.
- **Monitoring.**
  - Strata's range counters are the right mechanism. Keep them always on: a max-reduction fused into the producing kernel's epilogue costs almost nothing.
  - Add a trip rule. For example, if amax(x) > 2^14 or amax(y) > 2^14, re-run that GEMM through the bf16-to-fp32 path, or apply a 2^-k pre-scale.
  - The known risk is massive activations (up to 1e5 times typical) in residual-stream inputs, here the 10240-wide hyper-connection streams. fp16 inf/NaN failures in attention are documented for Qwen-family checkpoints.
- **FP8 weights on gfx906 (an FP8-Marlin-style W8A16 path).**
  - E4M3 to fp16: v_and_b32 + v_lshrrev_b32, plus v_and_or_b32 or v_perm_b32 to place the bytes, with the 2^8 factor folded into the per-channel scale. Exact for every finite E4M3 value. (NaN 0x7F would decode to a finite 480, which does not matter for weights.)
  - E5M2 to fp16: just place the byte in the high half (v_perm_b32 or v_lshlrev_b32). Exact.
  - Then compute with v_dot2_f32_f16.
- **FP4 / MXFP4 / NVFP4 weights on gfx906.**
  - Integer path: decode E2M1 to int8 (value times 2) with the v_perm_b32 16-entry LUT, then use v_dot4_i32_i8 with q8_1 activations. The weights are exact; only the activation quantization is lossy.
  - fp16 path (lossless W4A16): decode E2M1 to fp16 by shift/mask with 2^14 folded into the scales, then use v_dot2_f32_f16.
  - E8M0 scales: apply them in fp32, either by building the float from (e << 23) for e in [1, 254] or with v_ldexp_f32. Never apply them in fp16, because E8M0 spans 2^-127 to 2^127.
  - NVFP4: the E4M3 block scale times an E2M1 element still fits fp16 (the max is 448·6 = 2688 and the smallest is 2^-9·0.5 = 2^-10), so even an all-fp16 W4A16 decode is exact. Apply the FP32 tensor scale in the epilogue.
- **Marlin's int4 trick ports directly to gfx906.** `(q & 0x000F000F) | 0x64006400` is a single v_and_or_b32, since GCN's 3-input AND-OR does the job of LOP3. Follow it with v_pk_add_f16 / v_pk_fma_f16 using Marlin's constants. Exact.

### Gaps
- I found no published error analysis of bf16-to-fp16 conversion for LLM weights or activations. The analysis above is derived from the format definitions.
- Unknown: the fraction of Qwen3.8 bf16 weights below 2^-17, and the activation maxima on long-context or adversarial prompts. Strata's counters cover only the prompts measured so far.
- I did not fetch Machete (Hopper/wgmma pre-packing). It targets wgmma register layouts and has no gfx906 equivalent.
- The fetched sources do not document how vLLM's NVFP4/MX "emulation" path works internally; the release notes only mention an "NVFP4/OCP MX MoE emulation fix" — [vLLM v0.24.0 notes](https://newreleases.io/project/pypi/vllm/release/0.24.0)

## 3. Load-time weight re-layout ("repacking") for coalesced loads and cheaper decode

### Takeaway
On gfx906, the best-measured prefill lever is load-time repacking into separate, aligned planes: quants, scales and high bits stored separately, with rows de-aliased. mx-llama.cpp reports gains from +12-41% (Q8_0, with bit-exact prefill) up to +133% (IQ4_NL), with no extra VRAM and essentially unchanged perplexity. The same principle is behind Marlin's offline shuffle, QServe's compute-aware reordering and Intel's SYCL reorder.

Strata's IQ2_S, IQ3_XXS and IQ3_S blocks are 82, 98 and 110 bytes, so they are only 2-byte aligned. They are read with 16-bit loads and decoded with emulated byte-SIMD. Nobody has published an IQ2/IQ3 repack, so this is an open opportunity.

### Cited Findings
- mx-llama.cpp's gfx906 repack (all from [mx-llama.cpp FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)):
  - It is on by default on gfx906; `--no-repack` / `-nr 1` disables it. It is carried by extra buffer types, like upstream's CPU repack.
  - The loader stages the canonical bytes and repacks them on the device at load time. VRAM use stays at the canonical size.
  - Load time matches the vanilla loader under `-sm layer` and is within about 1.4x under tensor parallel.
  - The general layout is "quants and scales in separate planes, with rows de-aliased".
- Per-type results, prefill vs canonical. "1 GPU" means one MI50; "2 GPU tensor" means two MI50 with `-sm tensor`. The K-quant rows were measured on Qwen3-14B with pp512/tg128 — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md):

  | Type | Repacked layout | Prefill | Generation | Numerics |
  |---|---|---|---|---|
  | Q8_0 | int8 plane + f16 scale plane | +12 to +41% (dense and MoE, 2x MI50) | within a couple % | prefill bit-exact, PPL unchanged |
  | MXFP4 | nibbles + 1-byte E8M0 plane | +24% (35B MoE, 1 GPU); +34% (gpt-oss-120b, 2 GPU layer); +28% (2 GPU tensor) | +19% (27B dense) | PPL within 0.02% |
  | IQ4_NL | nibble plane + f16 scale plane + k-value table | +133% (1 GPU); +112% (2 GPU tensor) | +5% / -2% | PPL 7.4748 vs 7.4741 |
  | Q6_K | — | +69% / +59% | — | — |
  | Q5_K_M | — | +55% / +50% | — | — |
  | Q4_K_M | — | +2% / +5% | — | — |
  | Q5_1 | — | +84% / +74% | — | — |

  - A Qwen3.8-Flash-Next MoE with 43 Q5_1 tensors gained +11% prefill on 4 cards with `-sm tensor`.
  - "Greedy generation can differ from canonical kernels within floating-point reassociation on every type."
  - In a DeepSeek-V4 speculative setup, leaving the target model unrepacked raised draft acceptance from 63.8% to 83.5%.
- Other mx-llama.cpp gains:
  - Q8_1 activation reuse (quantize once, reuse across matmuls): +2.2-2.6% prefill and decode — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)
  - Fused up/gate mat-vec for K-quant and IQ4_NL experts: +5.9-8.4% token generation on Qwen3.6-35B-A3B, with prefill unchanged — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)
  - A community build describes "Q4_K/Q5_K/Q6_K/Q8_0 weight repack and fused MoE up/gate mat-vec" — [zenth815 image](https://hub.docker.com/r/zenth815/mx-llama-rocm10-gfx906)
  - The repo is github.com/mxxm-t/mx-llama.cpp; I found no "exabit" organisation.
- iacopPBK/llama.cpp-gfx906 — [iacopPBK README](https://github.com/iacopPBK/llama.cpp-gfx906):
  - The README says the fork is no longer updated and points to mx-llama.cpp instead.
  - Changes: DPP-based warp reductions, vectorized MMQ loads and prefetch helpers, software pipelining of Q8_0 MMQ loads, an LDS-conflict-avoiding need_check path, fast memcpy Q8_0 loads, warp-cooperative MMVQ for Q4_0/Q4_1/Q8_0, half-warp (32-thread) dispatch for small MoE matrices, a wave64 sub-warp shuffle fix in mmq/mmid, and a Q8 cross-op cache.
  - Its benchmark numbers exist only as images.
  - A Level1Techs thread describes it as the primary MI50/MI60 fork — [Level1Techs thread](https://forum.level1techs.com/t/glm-and-i-created-a-llama-cpp-fork-optimized-for-amd-gfx906-mi50-mi60-radeon-vii-gcn-hip/254257)
- Marlin — [Marlin README](https://github.com/IST-DASLab/marlin), [kernel source](https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu):
  - "both quantized weights and group scales are reshuffled offline" so they dequantize straight into tensor-core fragment order.
  - Weights are streamed with async copies that carry an L2 "evict_first" policy, because each weight is read only once. Activations are reused from L2 and registers.
  - Other techniques: double-buffered shared memory, maximum-width vector loads, conflict-free shared-memory layouts, "striped" partitioning across SMs, and fp32 accumulators reduced through an L2-resident output.
  - Results: close to the ideal 4x over FP16 (3.87x theoretical at group size 128) up to batch 16-32.
  - The MARLIN paper reports up to 2.8x end-to-end in vLLM at batch 16 (search summary) — [arXiv 2408.11743](https://arxiv.org/html/2408.11743v1)
- QServe compute-aware reordering — [QServe, arXiv 2405.04532](https://arxiv.org/html/2405.04532):
  - Weights are stored in the order threads consume them. For example, thread 0's channels 0-3 and 16-19 share one 128-bit word.
  - This enables 128-bit loads and cuts pointer arithmetic.
  - `ldmatrix` cannot be used when the storage type differs from the compute type.
  - Scales and zero points are reordered the same way.
- Intel SYCL reorder in llama.cpp:
  - Scales are separated from the weight data for coalesced access, first for Q4_0, Q4_K and Q6_K, later for Q8_0 — [commit mirror](https://app.semanticdiff.com/gh/ngxson/llama.cpp/commit/0988accf824e817d0e3db55c05f5f2954fbfe505)
  - +21-87% token rate on Intel GPUs, e.g. A770 with Llama-2-7B Q4_0 going from 42 to 55 tok/s — [SYCL.md mirror](https://git.mitjafelicijan.com/llmnpc/plain/llama.cpp/docs/backend/SYCL.md)
  - Q8_0 token generation on Arc Pro B70 went from 4.88 to 15.24 tok/s — [commit mirror](https://app.semanticdiff.com/gh/ngxson/llama.cpp/commit/0988accf824e817d0e3db55c05f5f2954fbfe505)
  - Primed prefill +6.4-7.3% (pp512/pp2048, Q4_0) — [release b11979](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11979)
- Strata's expert block sizes, from llama.cpp's static_asserts — [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) [local: L269, L402-452]:
  - `block_iq2_s` = 2 + 64 + 16 = 82 bytes per 256 weights (2.5625 bpw)
  - `block_iq3_xxs` = 2 + 96 = 98 bytes (3.0625 bpw)
  - `block_iq3_s` = 2 + 13·8 + 4 = 110 bytes (3.4375 bpw)
  - `block_iq4_nl` = 2 + 16 = 18 bytes per 32 weights (4.5 bpw)
  - `block_q8_1` = 4 + 32 bytes
- How the IQ3_S MMQ tile loader decodes — [llama.cpp mmq](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cuh) [local: mmq-load-tiles.cuh L1387-1407]:
  - It reads qs and signs with `get_int_b2` (16-bit-aligned access).
  - It indexes `iq3s_grid` (512 x uint32) with qs combined with the high bit from qh.
  - It expands the sign bits with `__vcmpne4` and applies them with `__vsub4`.
- On HIP, `__vcmpne4` is a 4-iteration per-byte loop, and `__vsub4` maps to the saturating `__vsubss4` — [llama.cpp vendors/hip.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vendors/hip.h) [local: hip.h L279-305]
- llama.cpp already ships a 128-entry uint64 sign-mask table (`ksigns64`) for IQ2 [local: ggml-common.h L524]
- gfx906 offers SDWA byte/word selects, v_perm_b32, v_bfe_i32, v_lshl_or_b32, DPP and ds_bpermute. The packed ops listed are fp16 (v_pk_add/mul/fma_f16) — [skyne98 gfx906 special-ISA study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-special-isa-quant-dequant.html)

### Inferences
- **Why IQ blocks load slowly on gfx906.** Every one of Strata's IQ block sizes is 2 more than a multiple of 4 bytes. So each 32-bit field costs two 16-bit loads plus a v_lshl_or (that is what `get_int_b2` does), and wide coalesced (dwordx4) loads are impossible in the canonical layout.
- **Proposed repack.** At load time, split each expert matrix into a qs plane, a combined qh+signs plane, and a scale/d plane, each 16-byte aligned with rows padded. That allows buffer_load_dwordx4 for the dominant qs stream. This is the same kind of change that gave IQ4_NL +133% in mx-llama.cpp. It is lossless, because it only permutes bytes.
- **An exact, cheaper sign step for IQ grids** (derived, untested):
  - All grid bytes are non-zero and at most 62: iq3s uses {1, 3, ..., 15}, iq3xxs uses {4, 12, ..., 52, 62}, iq2s uses {8, 25, 43} [local: ggml-common.h].
  - Let m be a per-byte mask of 0x00 (positive) or 0xFF (negative). Then `(g ^ m) + (m & 0x01010101)` gives exactly the same result per byte as the current `__vsubss4(g ^ m, m)`. There are no carries between bytes, because ~g + 1 <= 0xFF whenever g != 0.
  - That is 3 full-width VALU ops per 4 weights, replacing the emulated `__vcmpne4` / `__vsubss4` byte loops.
  - The masks can come from a 256-entry uint64 table (2 KB; ksigns64 is the 128-entry IQ2 analogue) or from bit-spreading multiplies.
- **Pre-decoding experts to int8 is not viable.** It is exact, but it needs 1.8-3.1x the bytes (8 bpw instead of 2.56-4.5 bpw), which does not fit in 2x16 GB.
- **Better: keep the packed codes and improve access.** Keep the codes packed, repack the layout, and try putting the grids in LDS for divergent lookups (iq3s 2 KB, iq3xxs 1 KB, iq2s 8 KB). This is a hypothesis: the current loader indexes global/constant tables.
- **Translated bf16-to-fp16 weights.** Do the conversion and a layout change in the same load-time pass, for example K-major with K padded to a multiple of 8 halves for dwordx4 loads. Exact, with zero run-time cost.
- **Numerics validation.** The repack itself is exact, but any kernel change reorders fp32 reductions. Validate with a greedy-identity check plus speculative-decoding acceptance, since mx-llama.cpp saw acceptance change with repack.

### Gaps
- I found no published IQ2_S / IQ3_XXS / IQ3_S repack measurements, on gfx906 or elsewhere.
- mx-llama.cpp reports only relative percentages (no absolute tok/s) and gives no byte-level spec of its layouts.
- I did not measure whether Strata's MMQ on IQ3_S is limited by global-load efficiency, decode VALU, LDS or dp4a at its per-expert token counts. This needs rocprof counters.

## 4. Exploiting int8 dot4 / int4 dot8: W8A8 / W4A8 / W4A4 schemes, accuracy, and exact integer reformulations

### Takeaway
On gfx906, v_dot4_i32_i8 delivers 2x the MACs of v_dot2_f32_f16 / v_pk_fma_f16 and 4x those of v_fma_mix_f32 / FP32. v_dot8_i32_i4 doubles dot4 again: measured at about 43 vs about 86 TOPS at boost clock, with at least 4 independent accumulators.

Integer arithmetic is exact. Codebook formats (IQ4_NL, MXFP4 times 2, the IQ grids) and affine zero-points (handled through activation block sums) make the weight side exact, so only activation quantization is lossy.

Exactly emulating bf16/fp16 GEMMs with int8 slices (the Ozaki approach) cannot pay off on gfx906, because int8 is only 2x faster than fp16 there.

W8A8 with smoothing or rotation is close to lossless (QuaRot reports "lossless" 8-bit with round-to-nearest). W4A8 (QServe, QQQ) and W4A4 (QuaRot, SpinQuant, Atom, QuIK) gain more speed at a measurable accuracy cost.

### Cited Findings
**gfx906 instructions and throughput**
- gfx906 supports v_dot4_i32_i8, v_dot4_u32_u8, v_dot8_i32_i4 and v_dot8_u32_u4 (intrinsics llvm.amdgcn.sdot4/udot4/sdot8/udot8, whose 4th operand is clamp), plus v_dot2_f32_f16. It does not support the accumulate-in-place dot4c/dot8c forms, and it has no v_mfma — [skyne98 dot4/dot8 study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-dot4-dot8-exploration.html), [skyne98 special-ISA study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-special-isa-quant-dequant.html), [LLVM gfx906 syntax](https://llvm.org/docs/AMDGPU/AMDGPUAsmGFX906.html), [LLVM sdot8 test](https://llvm.googlesource.com/llvm-project/+/315a5cce89d8f15da5c47d85abbc8155b9c0f0b0/llvm/test/CodeGen/AMDGPU/GlobalISel/llvm.amdgcn.sdot8.ll)
- RDNA3 dropped v_dot8_i32_i4 in favour of v_dot4_i32_iu4, which takes explicit signedness operands. gfx906's integer dot instructions are same-signedness only (i8·i8, u8·u8, i4·i4, u4·u4) (search summary) — [LLVM gfx11 sdot patch](https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20230821/1193722.html)
- Measured integer dot throughput — [skyne98 dot4/dot8 study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-dot4-dot8-exploration.html):
  - Theoretical peak at 60 CU and 1725 MHz: dot4 52.992 TOPS, dot8 105.984 TOPS.
  - Measured on 4 GPUs, one dependency-chained accumulator: sdot4 about 21.7-22.3 TOPS, sdot8 about 43.5-44.4.
  - With 4 independent accumulators: sdot4 about 43.0-44.4 TOPS, sdot8 about 85.3-86.2 TOPS (about 81% of peak).
  - Without clamp, overflow wraps; with clamp, it saturates.
- Compiler idioms on gfx906 — [skyne98 special-ISA study](https://skyne98.github.io/wiki-gfx906/studies/2026-02-21/gfx906-special-isa-quant-dequant.html):
  - fp32 to int8 pack: v_rndne_f32, v_cvt_i32_f32, v_med3_i32, v_lshlrev_b32, v_perm_b32, v_or3_b32
  - int8 unpack: v_cvt_f32_i32_sdwa with BYTE_n
  - int4 unpack: v_bfe_i32
- llama.cpp on HIP — [vecdotq.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh), [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) [local: vecdotq.cuh L34-56; ggml-common.h L1120-1122]:
  - It looks up 8 nibbles in a 16-entry int8 table with 6 v_perm_b32: two 8-entry halves, then a select on each index's top bit. This is used for IQ4_NL and MXFP4.
  - The IQ4_NL codebook is {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
- llama.cpp's fp16 dot helper on gfx906 issues inline `v_dot2_f32_f16` (half2 × half2 + fp32 accumulator) — [common.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh) [local: L768-776]
- mx-llama.cpp's K-quant repacks "carry the affine scale and min pair and fold the activation sum through the q8_1 block sums" — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)

**W8A8 / W4A8 / W4A4 schemes**
- **SmoothQuant** — [arXiv 2211.10438](https://arxiv.org/abs/2211.10438):
  - Training-free. It "smooths the activation outliers by offline migrating the quantization difficulty from activations to weights with a mathematically equivalent transformation".
  - INT8 for all matmuls, on OPT, BLOOM, GLM, MT-NLG, Llama-1/2, Falcon, Mistral and Mixtral.
  - Up to 1.56x speedup and 2x memory reduction, with "negligible loss in accuracy".
- **LLM.int8()** uses vector-wise int8 plus a mixed-precision decomposition: outlier feature dimensions stay in 16-bit, while more than 99.9% of values are multiplied in 8-bit — [arXiv 2208.07339](https://arxiv.org/abs/2208.07339) (not re-fetched)
- **QuaRot** — [arXiv 2404.00456](https://arxiv.org/abs/2404.00456):
  - It removes outliers by rotating the hidden state, the FFN activations, parts of attention, and the KV cache.
  - W4A4KV4 LLaMa2-70B loses at most 0.47 WikiText-2 perplexity and keeps 99% of zero-shot performance.
  - It gives "lossless 6 and 8 bit LLaMa2 models without any calibration data" using round-to-nearest.
- **SpinQuant** — [arXiv 2405.16406](https://arxiv.org/abs/2405.16406):
  - Uses learned rotations.
  - W4A4KV4 LLaMA-2 7B has a 2.9-point zero-shot gap to full precision, 19.1 points better than LLM-QAT and 25.0 points better than SmoothQuant.
  - On LLaMA-3 8B it reduces the gap by up to 45.1% relative to QuaRot.
  - Random rotations differ in quality by up to 13 points.
- **QServe (W4A8KV4, the QoQ algorithm)** — [arXiv 2405.04532](https://arxiv.org/abs/2405.04532), [HTML](https://arxiv.org/html/2405.04532):
  - Problem: existing INT4 methods suffer "20-90%" run-time overhead from dequantizing weights or partial sums.
  - Progressive quantization: first per-channel INT8 with FP16 scales, then per-group UINT4 with 8-bit group scales and 4-bit zero points.
  - A protective INT8 range of [-119, 119], derived from a maximum group scale of 17, prevents overflow when dequantizing back to INT8. Using saturating arithmetic instead costs up to 67% of the speed.
  - "Subtraction after multiplication" keeps intermediates within INT8, so four INT8 ops can share one 32-bit register (vadd4).
  - The per-channel zero-point subtraction moves to the epilogue, using activation row sums.
  - On A100, "a CUDA core operation is as expensive as 50 INT4 tensor core operations". The W4A16 vs W8A8 roofline crossover is at batch m ≈ 78. The per-group W4A8 GEMM is 1.5x cuBLAS W8A8.
  - Serving throughput vs TensorRT-LLM: Llama-3-8B 1.2x (A100) / 1.4x (L40S); Qwen1.5-72B 2.4x / 3.5x.
  - WikiText-2 perplexity, as extracted from the paper's table:

    | Model | FP16 | W4A8KV4 | W4A8KV4 g128 |
    |---|---|---|---|
    | Llama-3-8B | 6.14 | 6.81 | 6.70 |
    | Llama-2-7B | 5.47 | 5.75 | 5.67 |
    | Llama-2-13B | 4.88 | 5.11 | 5.06 |
    | Llama-2-70B | 3.32 | 3.50 | 3.46 |

- **QQQ (W4A8)** converts INT4 weights to INT8 to run on INT8 tensor cores, with fused dequant/requant. Reported: up to 2.24x vs FP16 and 1.25x vs Marlin end-to-end, and GEMMs up to 3.67x faster. These figures come from a secondary summary; verify them in the paper — [QQQ arXiv 2406.09904](https://arxiv.org/abs/2406.09904), [review](https://www.themoonlight.io/review/qqq-quality-quattuor-bit-quantization-for-large-language-models)
- **Integer Scale** — [arXiv 2405.14597](https://arxiv.org/abs/2405.14597), [PDF](https://arxiv.org/pdf/2405.14597):
  - Plug-and-play integer group scales for fine-grained quantization, with no extra calibration.
  - Up to 1.85x end-to-end over its float-scale counterpart; 2.13x (Mixtral-8x7B) and 2.31x (LLaMA-3) vs FP16.
  - Its group-size-128 W4A8 kernel is reported up to 1.53x faster than QServe's (search summary of the PDF).
- **Atom (W4A4, mixed-precision and fine-grained):** up to 7.7x tokens/s vs FP16 and 2.5x vs INT8 at the same latency target, with "negligible accuracy loss" — [arXiv 2310.19102](https://arxiv.org/abs/2310.19102)
- **QuIK (W4A4, keeping some outlier weights and activations in higher precision):** up to 3.4x end-to-end vs FP16 on LLaMA-2, OPT and Falcon — [arXiv 2310.09259](https://arxiv.org/abs/2310.09259)

**Exact integer emulation of floating-point GEMM (the Ozaki family)**
- The accuracy of INT8-slice DGEMM emulation is limited by the number of splits and by the accumulation length — [arXiv 2306.11975](https://arxiv.org/pdf/2306.11975)
- An exponent-span estimator that chooses the slice count gives componentwise accuracy indistinguishable from FP64 with under 10% overhead. In favourable cases it is 2.3x faster than cuBLAS DGEMM on GB200 and 13.2x on RTX Pro 6000 Blackwell Server — [arXiv 2511.13778](https://arxiv.org/html/2511.13778v1)
- Ozaki-II accuracy degrades when input exponents are widely spread, which then needs more low-precision multiplications — [arXiv 2602.02549](https://arxiv.org/html/2602.02549v1)
- On A100, which has strong FP64 tensor cores, INT8 Ozaki variants run 3-5x slower than cuBLAS DGEMM — [HPCwire 2025-04-17](https://www.hpcwire.com/2025/04/17/have-you-heard-about-)

### Inferences
- **gfx906 peak rates at about 1.0 GHz** (derived from 60 CU x 64 lanes):

  | Instruction | MACs per lane per clock | Peak |
  |---|---|---|
  | FP32 FMA, v_fma_mix_f32 | 1 | 3.84 TMAC/s (7.7 TFLOPS) |
  | v_pk_fma_f16, v_dot2_f32_f16 | 2 | 7.7 TMAC/s (dot2 assumed full rate, unverified) |
  | v_dot4_i32_i8 | 4 | 15.4 TMAC/s (30.7 TOPS) |
  | v_dot8_i32_i4 | 8 | 30.7 TMAC/s (61.4 TOPS) |

  If clock-proportional, skyne98's measured ~81% efficiency implies about 25 TOPS sustained for dot4 and about 50 TOPS for dot8 at the 75 W clock (unverified).
- **Exact integer reformulations that work on gfx906:**
  1. **Affine zero-point.** Σ(q - z)a = Σqa - zΣa, which is exact. llama.cpp already handles Q4_1/Q5_1/K-quant mins this way through the q8_1 block sums. However, q8_1 stores d·Σq rounded to fp16, so for bit-exactness use an integer Σa instead, e.g. `v_dot4_i32_i8(a, 0x01010101)`.
  2. **Codebooks are integers.**
     - The codebooks: IQ4_NL is an int8 table; MXFP4 times 2 is in {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}; the grids are iq3s {odd 1..15}, iq3xxs {4..62} and iq2s {8, 25, 43}.
     - So these weights map exactly to int8 and run on v_dot4_i32_i8.
     - Within a block, int32 never overflows (32·127·128 ≈ 5.2e5). Even a whole K=10240 int8 x int8 row (about 1.67e8) fits in int32.
     - So a W8A8 GEMM with per-channel weight scales and per-token activation scales can accumulate a full row exactly in int32 and apply both scales once in the epilogue.
  3. **IQ3_S to u4** (derived, exact):
     - Each weight is w = ±g with g odd in [1, 15], so u = (w + 15)/2 is in [0, 15], and Σwa = 2Σua - 15Σa.
     - Shift the activations to unsigned: a_u = a + 128 = 16h + l with h, l in [0, 15]. Then Σua = 16Σuh + Σul - 128Σu.
     - That is 2 v_dot8_u32_u4 per 8 weights. Σu over 8 weights is one `v_dot8_u32_u4(u, 0x11111111)`.
     - It uses the same number of MAC instructions as the dot4 path (2 per 8 weights). The gains are only that sign/grid decode leaves the inner loop and the LDS weight tile halves (u4 instead of int8). The cost is splitting activations into nibbles, once per token row.
     - IQ3_XXS (where 62 breaks the odd-multiple pattern) and IQ2_S ({8, 25, 43} is not affine) cannot be mapped exactly to 4 bits, so they stay on dot4.
  4. **dot8 only beats dot4 when both operands are truly 4-bit (W4A4).** That is lossy and needs QuaRot/SpinQuant-style rotations, so it is not a lossless option.
- **Exact int8 emulation of the bf16 projections does not pay on gfx906.**
  - A bf16 significand has 8 bits, plus the exponent spread within a row. Exactness therefore needs at least 2 int8 slices per operand, i.e. at least 4 dot4 per 4 MACs, which is 1 MAC per instruction. v_dot2_f32_f16 already gives 2.
  - Ozaki pays only where int8 throughput far exceeds the native float path (the 13.2x Blackwell case). On gfx906, int8 is only 2x fp16.
- **A lossy candidate for the bf16 hyper-connection projections: W8A8.**
  - Use per-output-channel int8 weights. With a tensor max |w| of 8.56, per-row scales are needed.
  - Use dynamic per-token int8 activations (|x| <= 78.6).
  - Optionally fold SmoothQuant-style smoothing (α about 0.5) into the previous op.
  - It would run on v_dot4_i32_i8, at a nominal 2x dot2 and 4x fma_mix.
  - SmoothQuant and QuaRot suggest the loss would be "negligible". But these projections feed the residual mixing of every layer, so validate with KL/perplexity plus a greedy diff before production.
- **QServe-style W4A8 on gfx906.**
  - Unpack nibbles with v_and_b32 0x0F0F0F0F, and v_lshrrev_b32 4 plus another v_and: about 3 VALU ops per 8 weights, then 2 v_dot4.
  - Move zero-points to the epilogue through Σa (exact). That removes QServe's need for the protective range; as far as I know, gfx906 has no packed int8 add anyway.
  - Keep at least 4 independent int32 accumulators per lane, since a single chained dot4 was measured at half rate.
- **Integer Scale maps directly.** Keep group scales as small integers, so per-group int32 partial sums can be combined with integer v_mad_i32_i24 / v_mad_u32_u24 and converted to float only once per output.

### Gaps
- None of the fetched sources measure v_dot2_f32_f16 or v_fma_mix_f32 throughput on gfx906.
- No W8A8/W4A8 accuracy data exists for hyper-connection projections, Gated DeltaNet projections, or Qwen3.8-Flash-Next specifically.
- The QQQ figures come from a secondary summary, and the Integer Scale vs QServe 1.53x figure from a search summary.
- I did not measure where MMQ's time goes on gfx906 for IQ3_S, which is needed to decide whether the u4/dot8 reformulation would help.

## 5. Automatic per-tensor precision translation (automatic mixed precision for inference)

### Takeaway
Existing tools choose precision per node from measured magnitudes or measured accuracy:
- **ModelOpt AutoCast** (fp16 or bf16) keeps a node in FP32 if an activation exceeds data_max = 512, an initializer exceeds 65504, or the reduction depth is too high.
- **ONNX Runtime's `auto_convert_mixed_precision`** searches for the smallest set of FP32 nodes that meets rtol/atol, and ORT has a tool that dumps nodes likely to overflow.
- **ModelOpt `auto_quantize`** searches a per-layer format assignment under an effective-bits budget.

llama.cpp's rules are static: based on shape and architecture, plus per-op PREC_F32 hints. Strata's range counters are already the core of such a system. The natural next step is a per-GEMM precision plan with an online trip-wire.

### Cited Findings
- ModelOpt AutoCast (ONNX) — [ModelOpt AutoCast guide](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-3183/guides/8_autocast.html):
  - `--low_precision_type` is fp16 by default, or bf16.
  - `data_max` defaults to 512. Nodes whose inputs or outputs exceed it stay FP32, because the fp16 ULP is 0.5 at 512 and 1.0 at 1024.
  - `init_max` defaults to 6.55e4 and keeps large initializers in FP32.
  - `max_depth_of_reduction` (off by default) keeps deep reductions such as large MatMul/Conv in FP32.
  - Magnitudes come from a reference run on `--calibration_data` (NPZ or Polygraphy JSON), or on random inputs if none is given.
  - Regex `nodes_to_exclude` / `op_types_to_exclude` lists and force-include lists are supported. The tool inserts Cast nodes and converts the initializers.
- ONNX Runtime:
  - `auto_convert_mixed_precision(model, feed_dict, validate_fn, rtol, atol, keep_io_types)` finds "a minimal set of ops to skip while retaining a certain level of accuracy" and must run on a GPU. The float16 converter takes `node_block_list` / `op_block_list` (default `DEFAULT_OP_BLOCK_LIST`) — [ORT float16 docs](https://onnxruntime.ai/docs/performance/model-optimizations/float16.html)
  - A 2024 commit added a tool that dumps nodes likely to overflow during half conversion (using a debug build and an overflow-threshold env var), to build `node_block_list` for SD3.x/Flux — [ORT commit mirror](https://app.semanticdiff.com/gh/microsoft/onnxruntime/commit/5735e1bce012c896746018b246346f00da15add0)
- ModelOpt `auto_quantize` — [ModelOpt model_quant reference](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-2995/reference/generated/modelopt.torch.quantization.model_quant.html):
  - Ranks per-layer formats by sensitivity score (gradient-based by default, or kl_div, or aumann_shapley) and searches a per-layer assignment under an `effective_bits` constraint (default 4.8; cost_model "weight" or "active_moe").
  - Always includes a "do not quantize" choice. `module_search_spaces` sets per-module candidates, and `num_score_steps` trades search time.
- llama.cpp and mx-llama.cpp rules:
  - llama.cpp's per-op rules are static: BF16 GEMMs with more than 32 columns on AMD without fast bf16 run in F32; the `GGML_PREC_F32` op hint forces F32; `GGML_CUDA_CUBLAS_COMPUTE_TYPE` is a global override — [ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/ggml-cuda.cu) [local]
  - mx-llama.cpp enables repack per type through kernel traits, and always loads draft models with canonical weights — [FEATURES.md](https://github.com/mxxm-t/mx-llama.cpp/blob/master/FEATURES.md)
- vLLM dynamic FP8 computes activation min/max on every forward pass to get a dynamic per-tensor scale — [vLLM FP8 docs](https://docs.vllm.ai/en/v0.10.0/features/quantization/fp8.html) (statement not re-verified in this session)

### Inferences
- **Strata's ranges pass AutoCast's default rules** for these GEMMs: |x| 78.6 and |y| 347 are below data_max 512, and |w| 8.56 is below init_max 65504. That agrees with fp16 being "free" here.
  - AutoCast's 512 rule is about fp16 *storage* precision. With fp32 accumulation and fp32 output, the limits that actually matter are the exact-conversion window (2^-17 to 65280) and fp16 output overflow (65504).
- **A per-call-site "precision plan" for Strata.**
  1. Offline, over calibration prompts, record amax(x), amax(y), amax(w), the fraction of |w| < 2^-17, and per-channel activation maxima.
  2. Choose fp16-dot2 if every amax·2^k fits with at least 2^4 margin; otherwise use the bf16-to-fp32 SGEMM path. Allow int8 W8A8 only where a KL/greedy-match test passes, with an auto_quantize-style "do not quantize" fallback.
  3. Online, keep the counters as trip-wires that switch a call site back to the fp32 path (or a 2^-k pre-scale) on the first near-overflow.
  - This is cheap, because the max-reduction is fused, and it keeps output byte-identical unless a trip-wire fires.
- **If a future tensor goes NaN/inf**, bisect ORT-style: flip GEMMs to fp32 one at a time or in groups until the outputs match the reference.

### Gaps
- I found no production LLM engine that switches a GEMM's precision at run time based on live range counters. Dynamic scaling, as in vLLM FP8, is the closest.
- AutoCast's docs do not say which magnitude statistic it uses (max or percentile).
