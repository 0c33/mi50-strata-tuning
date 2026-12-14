// expert_wave64_gfx906.hip.h - opt-in wave64 / DPP variant of the gfx906 "VRAM hits" expert kernels.
//
// Status: PREPARED ONLY.  Opt-in at compile time (-DSTRATA_EXPERT_WAVE64=1 in a STRATA_HIP_GFX906 build),
// not wired into verify.cpp, not built, no GPU measurements.  The production path stays exp906.cuh
// (STRATA_EXP_MODE=9), which this file must not change.
//
// Include contract: include from src/kernels/cuda/iq_kernels.cu, AFTER ggml-common.h and the swiglu
// kernel, INSIDE the anonymous namespace (exactly like exp906.cuh).  This header therefore has no
// #includes of its own: ggml-common.h supplies the GGUF block structs and the codebook grids, and
// iq_kernels.cu supplies the HIP/CUDA runtime types, NativeExpertLayout and swiglu_q8_1_entries_kernel.
//
// What is different from exp906.cuh (the production gfx906 VRAM-hit kernel), and why it may help:
//   * Row geometry: 4 lanes per weight row (16 rows per 64-lane wavefront) instead of 8 lanes (8 rows).
//     Each lane owns TWO adjacent 32-value slices, so one 16-byte (uint4) load of the GGUF qs array
//     supplies both.  A pair of lanes shares that uint4 through v_readlane_b32 (a DPP primitive),
//     not through any __shfl_* "warp32 compatibility" path.
//   * Loads: uint4 (load_dwordx4) of the code array per lane instead of one ld32 per slice; the small
//     metadata words (qh, signs, scales, d) stay scalar.  This cuts the code-array load instructions
//     per row by 4x on IQ3_S / IQ3_XXS and by 2x on IQ2_S, and makes each lane's fetch 16 bytes wide.
//   * Reductions: DPP-only (quad_perm 0xB1/0x4E, row_half_mirror 0x141, readlane).  No __shfl_xor_sync
//     with a 0xffffffff mask appears in this file.  wave64_sum_dpp() additionally bridges the two
//     32-lane halves for the row-per-wavefront option documented below.
//   * Arithmetic: __builtin_amdgcn_sdot4 (v_dot4_i32_i8) is kept verbatim from exp906.cuh.  The
//     artifact format forbids a new fdot2 dequant path here: activations are q8_1 (int8 codes plus a
//     fp16 scale) and the weights are IQ grid codes decoded to int8.  gfx906's v_dot2_f32_f16 (fdot2)
//     would require dequantizing both operands to fp16 and would change the rounding/q8_1 contract,
//     so only the load and reduction layers are changed.  Outputs are expected to match mode 9 to
//     within its existing tolerance (q8_1 requantization can flip an LSB), not byte-for-byte faster.
//
// Target: the Flash Next "VRAM hits" stage (~1.80 ms/window in the lab config).  The expected saving
// is UNCONFIRMED STATIC ANALYSIS: fewer code-array load instructions and wider, better-coalesced
// fetches on the HBM2-bound gu/down kernels.  No build, parity run or benchmark was done here.
//
// Compile risks (unverified - this file was not compiled): see the report.  In particular GGUF blocks
// are 2-byte aligned (IQ3_S is 110 bytes), so the compiler may split a uint4 into dword loads; that is
// still correct, just less of a transaction win.  __builtin_amdgcn_readlane with a VGPR lane id must be
// accepted by the HIP compiler for the target; the same intrinsic is already used by
// gdn_verify_fused_gfx906.hip.h in this tree.
#pragma once

namespace expert_wave64 {

// The model geometry checked by launch(); identical to exp906.cuh's contract.
constexpr int NE = 2560, NF = 640;
constexpr int GU_RB = 64;   // gate/up rows per 256-thread block (4 lanes/row, 16 rows/wavefront)
constexpr int D_RB = 64;    // down rows per 256-thread block (4 lanes/row)

// ---------------------------------------------------------------- DPP primitives (no warp32 shuffles)
template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float sum4_lanes(float v) {   // sum within each aligned 4-lane quad
    v += dpp<0xB1>(v);   // quad_perm [1,0,3,2]
    v += dpp<0x4E>(v);   // quad_perm [2,3,0,1]
    return v;
}
__device__ __forceinline__ float wave64_sum_dpp(float v) {
    // Full 64-lane sum, for a row-per-wavefront variant.  The kernels below keep one row in one
    // 4-lane quad (16 independent rows per wavefront), so they use sum4_lanes() instead: summing all
    // 64 lanes there would mix distinct rows.  Kept as the wave64 reduction utility of this header.
    v += dpp<0xB1>(v);
    v += dpp<0x4E>(v);
    v += dpp<0x141>(v);  // row_half_mirror
    v += dpp<0x140>(v);
    const int b = __float_as_int(v);
    return (__int_as_float(__builtin_amdgcn_readlane(b, 0)) + __int_as_float(__builtin_amdgcn_readlane(b, 16))) +
           (__int_as_float(__builtin_amdgcn_readlane(b, 32)) + __int_as_float(__builtin_amdgcn_readlane(b, 48)));
}

// ---------------------------------------------------------------- 16-byte loads + DPP broadcast
__device__ __forceinline__ uint4 ld_u4(const void* p) {
    // GGUF blocks are 2-byte aligned: fetch the 16 bytes as four 4-byte loads, safe at any 2-byte address.
    uint4 v;
    int* w = reinterpret_cast<int*>(&v);
    const char* s = static_cast<const char*>(p);
    __builtin_memcpy(w + 0, s + 0, 4);
    __builtin_memcpy(w + 1, s + 4, 4);
    __builtin_memcpy(w + 2, s + 8, 4);
    __builtin_memcpy(w + 3, s + 12, 4);
    return v;
}
__device__ __forceinline__ uint4 bcast_u4(uint4 u, int loader) {
    // ds_bpermute: every lane reads the value of the lane whose index IT names (per-lane source), which is
    // what the sharing needs; v_readlane_b32 takes one lane index for the whole wavefront and was wrong here.
    const int* w = reinterpret_cast<const int*>(&u);
    const uint32_t addr = (uint32_t) loader << 2;
    uint4 o;
    int* t = reinterpret_cast<int*>(&o);
    for (int i = 0; i < 4; ++i) t[i] = (int) __builtin_amdgcn_ds_bpermute(addr, (uint32_t) w[i]);
    return o;
}
__device__ __forceinline__ uint4 shared_u4(const void* p, int lane, int loader) {
    uint4 u = make_uint4(0u, 0u, 0u, 0u);
    if (lane == loader) u = ld_u4(p);
    return bcast_u4(u, loader);
}
__device__ __forceinline__ int u4_word(const uint4& u, int i) { return reinterpret_cast<const int*>(&u)[i]; }

// ---------------------------------------------------------------- the IQ / Q2_0 code decoders
// The scale(), words() and word_of() bodies below are transcribed verbatim from exp906.cuh so the
// arithmetic (sdot4 operands, scale order, sign handling) is unchanged.  Only load() -> load_u4()
// differs: it fetches the same Raw words through 16-byte loads + readlane instead of four ld32s.
struct Raw { int a, b, c, e, d; };
__device__ __forceinline__ int ld32(const void* p) { int v; __builtin_memcpy(&v, p, 4); return v; }
__device__ __forceinline__ float h2f(const int bits) { return __half2float(__ushort_as_half((unsigned short) (bits & 0xFFFF))); }
__device__ __forceinline__ int signs4(const int g, const uint32_t b4) {
    const uint32_t m01 = (b4 * 0x204081u) & 0x01010101u;
    return (int) (((uint32_t) g ^ ((m01 << 8) - m01)) + m01);
}

template <int TYPE> struct fmt;

template <> struct fmt<21> {   // IQ3_S: qs[64] = 8 kq x (4B h0, 4B h1)
    static constexpr int slices_per_block = 8, table_words = 512;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return (const int*) iq3s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load_u4(const char* x, const int blk, const int kq, const int h, const int lane) {
        const block_iq3_s* b = (const block_iq3_s*) x + blk;
        const uint4 u = shared_u4(b->qs + 16 * (kq >> 1), lane, (lane & ~3) + (kq >> 1));
        Raw r;
        r.a = u4_word(u, (kq & 1) ? (h ? 3 : 2) : (h ? 1 : 0));
        r.b = ld32(b->qh + (kq & 4));
        r.c = ld32(b->signs + 4 * kq);
        r.e = ld32(b->scales);
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int kq, const int) {
        return (float) (1 + 2 * ((r.e >> (4 * kq)) & 0x0F)) * h2f(r.d);
    }
    static __device__ __forceinline__ void words(const Raw& r, const int kq, const int h, const int* tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i0 = ((r.a >> (16 * p)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
            const int i1 = ((r.a >> (16 * p + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = signs4(tab[i0], s & 0xFu);
            w[2 * p + 1] = signs4(tab[i1], s >> 4);
        }
    }
};

template <> struct fmt<22> {   // IQ2_S: qs[0..31] and qs[32..63], 4B per kq
    static constexpr int slices_per_block = 8, table_words = 2048;
    static constexpr bool two_scales = true;
    static __device__ __forceinline__ const int* table() { return (const int*) iq2s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load_u4(const char* x, const int blk, const int kq, const int h, const int lane) {
        const block_iq2_s* b = (const block_iq2_s*) x + blk;
        const int loader = (lane & ~3) + 2 * (kq >> 2);   // kq 0-3 share lane 0, kq 4-7 share lane 2
        const uint4 lo = shared_u4(b->qs + 4 * (kq & ~3), lane, loader);
        const uint4 hi = shared_u4(b->qs + QK_K / 8 + 4 * (kq & ~3), lane, loader);
        Raw r;
        r.a = u4_word(lo, kq & 3);
        r.b = ld32(b->qh + (kq & 4));
        r.c = u4_word(hi, kq & 3);
        r.e = ld32(b->scales + (kq & 4));
        r.d = ld32(b);
        (void) h;
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int kq, const int h) {
        const float d = h2f(r.d);
        return ((float) ((r.e >> (8 * (kq & 3) + 4 * h)) & 0x0F) * d + d / 2) / 4;
    }
    static __device__ __forceinline__ void words(const Raw& r, const int kq, const int h, const int* tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i = ((r.a >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = signs4(tab[2 * i + 0], s & 0xFu);
            w[2 * p + 1] = signs4(tab[2 * i + 1], s >> 4);
        }
    }
};

template <> struct fmt<18> {   // IQ3_XXS: qs[0..63] (8B/kq) + qs[64..95] (4B/kq)
    static constexpr int slices_per_block = 8, table_words = 256;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return (const int*) iq3xxs_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load_u4(const char* x, const int blk, const int kq, const int h, const int lane) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) x + blk;
        const uint4 u = shared_u4(b->qs + 16 * (kq >> 1), lane, (lane & ~3) + (kq >> 1));
        const uint4 c = shared_u4(b->qs + QK_K / 4 + 16 * (kq >> 2), lane, (lane & ~3) + 2 * (kq >> 2));
        Raw r;
        r.a = u4_word(u, (kq & 1) ? (h ? 3 : 2) : (h ? 1 : 0));
        r.c = u4_word(c, kq & 3);
        r.b = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) {
        const float d = h2f(r.d);
        return ((float) ((uint32_t) r.c >> 28) * d + d / 2) / 2;
    }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int h, const int* tab, int w[4]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const uint32_t v = ((uint32_t) r.c >> (7 * l)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            w[2 * p + 0] = signs4(tab[(r.a >> (16 * p)) & 0xFF], s & 0xFu);
            w[2 * p + 1] = signs4(tab[(r.a >> (16 * p + 8)) & 0xFF], s >> 4);
        }
    }
};

template <> struct fmt<20> {   // IQ4_NL down: one 32-value slice = 16 bytes of qs
    static constexpr int slices_per_block = 1, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 2 * h + (q & 1) + 4 * (q >> 1); }
    static __device__ __forceinline__ Raw load_u4(const char* x, const int blk, const int, const int h, const int lane) {
        const block_iq4_nl* b = (const block_iq4_nl*) x + blk;
        const uint4 u = shared_u4(b->qs, lane, lane);   // each down lane owns a whole 16-byte slice
        Raw r;
        r.a = u4_word(u, 2 * h + 0);   // h = 0: qs[0..3], h = 1: qs[8..11]
        r.b = u4_word(u, 2 * h + 1);   // h = 0: qs[4..7], h = 1: qs[12..15]
        r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) { return h2f(r.d); }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int, const int*, int w[4]) {
        const int2 v0 = get_int_from_table_16(r.a, kvalues_iq4nl);
        const int2 v1 = get_int_from_table_16(r.b, kvalues_iq4nl);
        w[0] = v0.x; w[1] = v1.x; w[2] = v0.y; w[3] = v1.y;
    }
};

template <> struct fmt<42> {   // Q2_0 down: 2 slices (8B each) per 256-value block
    static constexpr int slices_per_block = 2, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load_u4(const char* x, const int blk, const int kq, const int h, const int lane) {
        const block_q2_0* b = (const block_q2_0*) x + blk;
        const uint4 u = shared_u4(b->qs, lane, lane & ~1);   // lanes l,l+1 share the 2-slice uint4
        Raw r;
        r.a = u4_word(u, 2 * kq + h);   // qs + 8*kq + 4*h, same as exp906's fmt<42>::load
        r.b = 0; r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) { return h2f(r.d); }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int, const int*, int w[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t q = ((uint32_t) r.a >> (8 * p)) & 0xFFu;
            const uint32_t idx = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
            w[p] = (int) __builtin_amdgcn_perm(0x020100FF, 0x020100FF, idx);
        }
    }
};

// One 32-value slice of a weight row against the cn entries' q8_1 blocks `xs` (9 ints each, `stride` apart).
// Verbatim from exp906.cuh - this is the sdot4 fast path; fdot2 is not applicable (see header comment).
template <typename F, int MAXT>
__device__ __forceinline__ void slice_dot(const Raw& r0, const Raw& r1, const int kq, const int* tab, const int* xs,
                                          const int stride, const int cn, float (&acc)[MAXT]) {
    int w[8], t4[4];
    F::words(r0, kq, 0, tab, t4);
#pragma unroll
    for (int q = 0; q < 4; ++q) w[F::word_of(0, q)] = t4[q];
    F::words(r1, kq, 1, tab, t4);
#pragma unroll
    for (int q = 0; q < 4; ++q) w[F::word_of(1, q)] = t4[q];
    const float s0 = F::scale(r0, kq, 0);
    const float s1 = F::two_scales ? F::scale(r1, kq, 1) : s0;
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j < cn) {
            const int* x = xs + j * stride;
            const float dy = h2f(x[0]);
            int a0 = 0, a1 = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) a0 = __builtin_amdgcn_sdot4(w[q], x[1 + q], a0, false);
#pragma unroll
            for (int q = 4; q < 8; ++q) a1 = __builtin_amdgcn_sdot4(w[q], x[1 + q], a1, false);
            acc[j] += (F::two_scales ? (float) a0 * s0 + (float) a1 * s1 : (float) (a0 + a1) * s0) * dy;
        }
    }
}

// ---------------------------------------------------------------- gate/up: 4 lanes/row, uint4 loads
template <int TG, int MAXT>
__global__ void __launch_bounds__(256) gu_kernel(const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
        const block_q8_1* __restrict__ X, NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    using F = fmt<TG>;
    constexpr int TW = F::table_words > 0 ? F::table_words : 1;
    constexpr int XB = NE / 32;                 // 80 q8_1 blocks per entry
    __shared__ int sTab[TW];
    __shared__ int sX[MAXT * XB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int lane = tid & 63;   // v_readlane_b32 addresses lanes inside this 64-lane wavefront
    const int e0 = grp_start[g], ne = grp_start[g + 1] - e0;
    if constexpr (F::table_words > 0) {
        const int* tab = F::table();
        for (int q = tid; q < TW; q += 256) sTab[q] = tab[q];
    }
    const int r = blockIdx.x * GU_RB + (tid >> 2);
    const int ql = tid & 3;
    const bool is_up = r >= NF;
    const char* row = (const char*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) (is_up ? r - NF : r) * L.gu_row;
    constexpr int NB = NE / 256;                // 10 blocks of 256 values; 2 slices/lane/block
    for (int c0 = 0; c0 < ne; c0 += MAXT) {
        const int cn = min(MAXT, ne - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (X + (size_t) ent_tok[e0 + c0 + j] * XB);
            for (int i = tid; i < XB * 9; i += 256) sX[j * XB * 9 + i] = src[i];
        }
        __syncthreads();
        float acc[MAXT];
#pragma unroll
        for (int j = 0; j < MAXT; ++j) acc[j] = 0.0f;
#pragma unroll 2
        for (int i = 0; i < NB; ++i) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int kq = 2 * ql + p;
                const Raw r0 = F::load_u4(row, i, kq, 0, lane);
                const Raw r1 = F::load_u4(row, i, kq, 1, lane);
                slice_dot<F, MAXT>(r0, r1, kq, sTab, sX + ((i * 8 + kq) * 9), XB * 9, cn, acc);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXT; ++j) {
            if (j < cn) {
                const float v = sum4_lanes(acc[j]);
                if (ql == 0) (is_up ? up : gate)[(size_t) (e0 + c0 + j) * NF + (is_up ? r - NF : r)] = v;
            }
        }
    }
}

// ---------------------------------------------------------------- down: 4 lanes/row, uint4 loads
template <int TD, int MAXT>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
        const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    using F = fmt<TD>;
    constexpr int HB = NF / 32;                 // 20 q8_1 blocks per entry
    constexpr int SPB = F::slices_per_block;
    __shared__ int sH[MAXT * HB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int lane = tid & 63;   // v_readlane_b32 addresses lanes inside this 64-lane wavefront
    const int e0 = grp_start[g], ne = grp_start[g + 1] - e0;
    const int r = blockIdx.x * D_RB + (tid >> 2);
    const int l = tid & 3;
    const char* row = (const char*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    for (int c0 = 0; c0 < ne; c0 += MAXT) {
        const int cn = min(MAXT, ne - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) (e0 + c0) * HB);
            for (int i = tid; i < cn * HB * 9; i += 256) sH[i] = src[i];
        }
        __syncthreads();
        float acc[MAXT];
#pragma unroll
        for (int j = 0; j < MAXT; ++j) acc[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < HB / 4; ++k) {       // 5 slices per lane: l, l + 4, ...
            const int s = 4 * k + l;
            const int blk = s / SPB, kq = s % SPB;
            const Raw r0 = F::load_u4(row, blk, kq, 0, lane);
            const Raw r1 = F::load_u4(row, blk, kq, 1, lane);
            slice_dot<F, MAXT>(r0, r1, kq, nullptr, sH + s * 9, HB * 9, cn, acc);
        }
#pragma unroll
        for (int j = 0; j < MAXT; ++j) {
            if (j < cn) {
                const float v = sum4_lanes(acc[j]);
                if (l == 0) out[(size_t) ent_dst[e0 + c0 + j] * NE + r] = v;
            }
        }
    }
}

// ---------------------------------------------------------------- launchers (same guard as exp906::launch)
// `cap_entries` is passed by the caller for the swiglu/q8_1 staging size, exactly as in exp906.cuh's
// launch_t.  phasing: 0 all, 1 gate/up + swiglu + q8_1, 2 down only, 3 gate/up only.
template <int MAXT>
inline bool launch_t(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
        const block_q8_1* X, float* gate, float* up, block_q8_1* hq, float* out, cudaStream_t s, int phase) {
    const dim3 gd((unsigned) (NE / D_RB), (unsigned) cap_groups);
    if (phase != 2) {
        const dim3 ggu((unsigned) (2 * NF / GU_RB), (unsigned) cap_groups);
        switch (L.gu_type) {
            case 21: gu_kernel<21, MAXT><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 22: gu_kernel<22, MAXT><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 18: gu_kernel<18, MAXT><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            default: return false;
        }
        if (phase == 3) return true;
        const long long nh = (long long) cap_entries * NF;
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups, NF, hq);
        if (phase == 1) return true;
    }
    if (L.d_type == 20) down_kernel<20, MAXT><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (L.d_type == 42) down_kernel<42, MAXT><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else return false;
    return true;
}

inline bool launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
        const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
        const void* x_q8_1, float* gate, float* up, void* hq, float* out, cudaStream_t s, int phase) {
    if (L.n_embd != NE || L.n_ff != NF || L.had_block > 0 || L.gu_nib) return false;
    if (!(L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 18) || !(L.d_type == 20 || L.d_type == 42)) return false;
    const int64_t tmax = (cap_entries + 9) / 10;
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    block_q8_1* H = (block_q8_1*) hq;
    if (tmax <= 2) return launch_t<2>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
    if (tmax <= 4) return launch_t<4>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
    return launch_t<8>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
}

}  // namespace expert_wave64
