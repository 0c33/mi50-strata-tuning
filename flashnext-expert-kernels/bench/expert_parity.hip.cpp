// expert_parity.hip.cpp - standalone gfx906 parity check + micro-benchmark for the production VRAM-hit
// expert kernels exp906.cuh (STRATA_EXP_MODE=9): gate/up IQ3_XXS(18) IQ3_S(21) IQ2_S(22), down IQ4_NL(20)
// Q2_0(42), at the model geometry n_embd 2560 / n_ff 640.  The kernels are included unmodified and
// launched directly; the reference is a scalar dequantize + double dot product on the host.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

// Verbatim: strata::kernels::NativeExpertLayout (include/strata/kernels/iq_kernels.hpp:44-57).  exp906.cuh takes it by value.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t tail_off = 0;
    int had_block = 0;
    bool gu_nib = false;
    const float* d_signs = nullptr;
};

// Verbatim: iq_kernels.cu:58-69, the STRATA_HIP_GFX906 branch (the only branch compiled for gfx906).
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
}

// Stub declaration (include/type fix only): launch_t references the engine's SwiGLU kernel, which the harness never launches.
__global__ void swiglu_q8_1_entries_kernel(const float* __restrict__ gate,
                                           const float* __restrict__ up,
                                           const int32_t* __restrict__ grp_start,
                                           const int32_t* __restrict__ n_groups, int n_ff,
                                           block_q8_1* __restrict__ hq);

namespace {
#include "exp906.cuh"
}

namespace {
#include "exp906_pipe_local.hip.h"   // local copy of exp906.cuh: the gate/up loop loads one block ahead
}

namespace {
#include "expert_wave64_local.hip.h"   // local copy of the wave64 variant: ld_u4 as four 4-byte loads
}

namespace {

constexpr int NE = 2560, NF = 640;      // the geometry exp906::launch requires
constexpr int XB = NE / 32, HB = NF / 32;   // q8_1 blocks per gate/up row (80) and per down row (20)
constexpr double TOL = 1e-5;

static uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
static float h2f(uint16_t h) {     // IEEE binary16 -> float
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (1024 + m), (int) e - 25);
    return (h & 0x8000) ? -v : v;
}
static int sb(uint32_t w, int k) { return (int) (int8_t) (w >> (8 * k)); }
static int sgn(int v, int bit) { return bit ? -v : v; }

static uint32_t t_xxs[256], t_s[512];   // iq3xxs_grid, iq3s_grid (4 int8 per word)
static uint64_t t_2s[1024];             // iq2s_grid (8 int8 per entry)
static int8_t T_NL[16];                 // kvalues_iq4nl

// The format codebooks (data, not code under test) for the host reference.  Each table is referenced by
// name inside the kernel: an address of a device constant taken on the host is not a valid device pointer
// here (that copy faulted on gfx906); a symbol referenced in device code always is.
__global__ void dump_tables(uint32_t* o) {   // 256 iq3xxs | 512 iq3s | 2048 iq2s (as u32) | 16 kvalues_iq4nl
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) o[i] = iq3xxs_grid[i];
    if (i < 512) o[256 + i] = iq3s_grid[i];
    if (i < 2048) o[768 + i] = ((const uint32_t*) iq2s_grid)[i];
    if (i < 16) o[2816 + i] = (uint32_t) (int) kvalues_iq4nl[i];
}
static void load_tables() {
    uint32_t buf[2832], * d = nullptr;
    HIP_CHECK(hipMalloc(&d, sizeof(buf)));
    dump_tables<<<9, 256>>>(d);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(buf, d, sizeof(buf), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d));
    std::memcpy(t_xxs, buf, 1024);
    std::memcpy(t_s, buf + 256, 2048);
    std::memcpy(t_2s, buf + 768, 8192);
    for (int i = 0; i < 16; ++i) T_NL[i] = (int8_t) (int) buf[2816 + i];
}

static size_t blk(int t) {
    switch (t) {
        case 18: return sizeof(block_iq3_xxs);
        case 21: return sizeof(block_iq3_s);
        case 22: return sizeof(block_iq2_s);
        default: return sizeof(block_iq4_nl);   // 20 and 42 are both 18 bytes (block_q2_0 == half + 16)
    }
}
static int vpb(int t) { return t == 20 ? 32 : (t == 42 ? 64 : 256); }   // values per block

// value i of one block of type t (i < vpb(t))
static float dq(int t, const uint8_t* B, int i, float d) {
    const uint8_t* qs = B + 2;
    if (t == 20) return d * (float) T_NL[i < 16 ? (qs[i] & 15) : (qs[i - 16] >> 4)];
    if (t == 42) return (float) (((qs[i >> 2] >> (2 * (i & 3))) & 3) - 1) * d;
    const int kq = i >> 5, j = i & 31, l = j >> 3, p = l & 1, h = l >> 1, k = j & 3;
    const bool hi = (j & 7) >= 4;
    const int idx_lo = qs[8 * kq + 4 * h + 2 * p], idx_hi = qs[8 * kq + 4 * h + 2 * p + 1];
    if (t == 18) {
        const uint32_t w = rd32(qs + 64 + 4 * kq);
        const uint32_t sv = (w >> (7 * l)) & 0x7Fu, s = sv | ((uint32_t) (__builtin_popcount(sv) & 1) << 7);
        const uint32_t g = hi ? t_xxs[idx_hi] : t_xxs[idx_lo];
        const float v = (float) sgn(sb(g, k), (int) ((s >> (4 * hi + k)) & 1u));
        return v * (((float) (int) (w >> 28)) * d + d / 2) / 2;
    }
    const uint8_t qhb = B[66 + kq];
    const uint32_t sgnb = (t == 21 ? rd32(B + 74 + 4 * kq) : rd32(qs + 32 + 4 * kq)) >> (8 * l);
    const int bit = (int) ((sgnb >> (4 * hi + k)) & 1u);
    if (t == 21) {
        const int idx = (hi ? idx_hi : idx_lo) | (int) (((qhb >> (2 * l + hi)) & 1u) << 8);
        const float sc = (float) (1 + 2 * (int) ((rd32(B + 106) >> (4 * kq)) & 0xFu));
        return sc * d * (float) sgn(sb(t_s[idx], k), bit);
    }
    const int idx = (int) ((rd32(qs + 4 * kq) >> (8 * l)) & 0xFFu) | (int) (((qhb >> (2 * l)) & 0x3u) << 8);
    const uint64_t g8 = t_2s[idx];
    const uint32_t g = hi ? (uint32_t) (g8 >> 32) : (uint32_t) g8;
    const float sc = (float) (int) ((B[74 + kq] >> (4 * h)) & 0xF);
    return ((sc * d + d / 2) / 4) * (float) sgn(sb(g, k), bit);
}

static void dequant_row(int t, const uint8_t* row, int n, float* w) {
    const size_t bk = blk(t), vp = (size_t) vpb(t);
    for (int i = 0; i < n; ++i) {
        const uint8_t* B = row + (size_t) (i / (int) vp) * bk;
        w[i] = dq(t, B, (int) ((size_t) i % vp), h2f(rd16(B)));
    }
}
static std::vector<float> dequant_q81(const uint8_t* X, int n_blocks) {   // 32 values per block
    std::vector<float> v((size_t) n_blocks * 32);
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* B = X + (size_t) b * sizeof(block_q8_1);
        const float d = h2f(rd16(B));
        for (int i = 0; i < 32; ++i) v[(size_t) b * 32 + i] = d * (float) (int8_t) B[4 + i];
    }
    return v;
}

struct Dev {
    unsigned long long* grp = nullptr;
    int32_t *start = nullptr, *ng = nullptr, *ent = nullptr;
    uint8_t *blob = nullptr, *X = nullptr, *hq = nullptr;
    float *gate = nullptr, *up = nullptr, *out = nullptr;
};
static void dev_free(Dev& d) {
    hipFree(d.grp); hipFree(d.start); hipFree(d.ng); hipFree(d.ent); hipFree(d.blob); hipFree(d.X);
    hipFree(d.hq); hipFree(d.gate); hipFree(d.up); hipFree(d.out);
}

struct Case {
    int gu, dn, G, E;
    NativeExpertLayout L;
    Dev d;
    std::vector<uint8_t> blob, X, hq;
};

static uint16_t pick_half(std::mt19937& rng) {   // finite fp16 scale values 0.5 .. 2.0
    static const uint16_t h[6] = {0x3C00, 0x3800, 0x4000, 0x3E00, 0x3A00, 0x3D00};
    return h[rng() % 6];
}
static void wr16(std::vector<uint8_t>& v, size_t off, uint16_t x) { v[off] = (uint8_t) x; v[off + 1] = (uint8_t) (x >> 8); }

// random weights / activations: every byte random, every block scale forced finite
static void build(Case& C, int gu, int dn, int G, std::mt19937& rng) {
    C.gu = gu; C.dn = dn; C.G = G; C.E = 2 * G;
    NativeExpertLayout& L = C.L;
    L.gu_type = gu; L.d_type = dn; L.n_embd = NE; L.n_ff = NF;
    L.gu_row = (size_t) (NE / vpb(gu)) * blk(gu);
    L.d_row = (size_t) (NF / vpb(dn)) * blk(dn);
    L.up_off = (size_t) NF * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) NE * L.d_row;
    C.blob.resize((size_t) G * L.bytes);
    C.X.resize((size_t) (C.E + 1) * XB * sizeof(block_q8_1));
    C.hq.resize((size_t) C.E * HB * sizeof(block_q8_1));
    for (auto& b : C.blob) b = (uint8_t) rng();
    for (auto& b : C.X) b = (uint8_t) rng();
    for (auto& b : C.hq) b = (uint8_t) rng();
    const int gnb = NE / vpb(gu), dnb = NF / vpb(dn);
    for (int g = 0; g < G; ++g) {
        uint8_t* base = C.blob.data() + (size_t) g * L.bytes;
        for (int r = 0; r < 2 * NF; ++r)
            for (int ib = 0; ib < gnb; ++ib) wr16(C.blob, (size_t) (base - C.blob.data()) + (size_t) r * L.gu_row + ib * blk(gu), pick_half(rng));
        for (int r = 0; r < NE; ++r)
            for (int ib = 0; ib < dnb; ++ib) wr16(C.blob, (size_t) (base - C.blob.data()) + L.down_off + (size_t) r * L.d_row + ib * blk(dn), pick_half(rng));
    }
    for (size_t b = 0; b < C.X.size(); b += sizeof(block_q8_1)) { wr16(C.X, b, pick_half(rng)); wr16(C.X, b + 2, pick_half(rng)); }
    for (size_t b = 0; b < C.hq.size(); b += sizeof(block_q8_1)) { wr16(C.hq, b, pick_half(rng)); wr16(C.hq, b + 2, pick_half(rng)); }

    Dev& d = C.d;
    HIP_CHECK(hipMalloc(&d.blob, C.blob.size()));
    HIP_CHECK(hipMalloc(&d.X, C.X.size()));
    HIP_CHECK(hipMalloc(&d.hq, C.hq.size()));
    HIP_CHECK(hipMalloc(&d.gate, (size_t) C.E * NF * 4));
    HIP_CHECK(hipMalloc(&d.up, (size_t) C.E * NF * 4));
    HIP_CHECK(hipMalloc(&d.out, (size_t) C.E * NE * 4));
    HIP_CHECK(hipMalloc(&d.grp, (size_t) G * 8));
    HIP_CHECK(hipMalloc(&d.start, (size_t) (G + 1) * 4));
    HIP_CHECK(hipMalloc(&d.ng, 4));
    HIP_CHECK(hipMalloc(&d.ent, (size_t) C.E * 4));
    HIP_CHECK(hipMemcpy(d.blob, C.blob.data(), C.blob.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.X, C.X.data(), C.X.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.hq, C.hq.data(), C.hq.size(), hipMemcpyHostToDevice));
    std::vector<unsigned long long> grp((size_t) G);
    std::vector<int32_t> start((size_t) G + 1), ent((size_t) C.E);
    for (int g = 0; g < G; ++g) {
        grp[(size_t) g] = (unsigned long long) ((uintptr_t) d.blob + (size_t) g * L.bytes);
        start[(size_t) g] = 2 * g;
        ent[(size_t) 2 * g] = 2 * g; ent[(size_t) 2 * g + 1] = 2 * g + 1;   // entry e reads token e / writes token e
    }
    start[(size_t) G] = C.E;
    int32_t ng = G;
    HIP_CHECK(hipMemcpy(d.grp, grp.data(), grp.size() * 8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.start, start.data(), start.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.ng, &ng, 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.ent, ent.data(), ent.size() * 4, hipMemcpyHostToDevice));
}

// exp906::launch_t's grid and template choice (exp906.cuh:349-363, 374-379), 8 lanes per gate/up row.
template <int MAXT>
static void launch_gu_t(const Case& C, int gu, const block_q8_1* X) {
    const dim3 grid((unsigned) (2 * NF / 32), (unsigned) C.G);
    const Dev& d = C.d;
    switch (gu) {
        case 21: exp906::gu_kernel<21, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
        case 22: exp906::gu_kernel<22, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
        default: exp906::gu_kernel<18, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
    }
}
template <int MAXT>
static void launch_down_t(const Case& C) {
    const dim3 grid((unsigned) (NE / 64), (unsigned) C.G);
    const Dev& d = C.d;
    if (C.dn == 20) exp906::down_kernel<20, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
    else exp906::down_kernel<42, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
}
static int maxt_for(int cap_entries) { const int t = (cap_entries + 9) / 10; return t <= 2 ? 2 : (t <= 4 ? 4 : 8); }
static void launch_gu(const Case& C, const block_q8_1* X = nullptr) {
    const block_q8_1* xp = X ? X : (const block_q8_1*) C.d.X;
    if (maxt_for(C.E) == 2) launch_gu_t<2>(C, C.gu, xp); else if (maxt_for(C.E) == 4) launch_gu_t<4>(C, C.gu, xp); else launch_gu_t<8>(C, C.gu, xp);
}
static void launch_down(const Case& C) {
    if (maxt_for(C.E) == 2) launch_down_t<2>(C); else if (maxt_for(C.E) == 4) launch_down_t<4>(C); else launch_down_t<8>(C);
}

// ---- the rejected wave64 variant (expert_wave64_gfx906.hip.h), unmodified, under test: same arguments and
// grids as its own launch_t (4 lanes per row)
static std::vector<float> fetch(const float* d, size_t n);
template <int MAXT>
static void w64_gu_t(const Case& C, const block_q8_1* X) {
    const dim3 grid((unsigned) (2 * NF / 64), (unsigned) C.G);
    const Dev& d = C.d;
    switch (C.gu) {
        case 21: expert_wave64::gu_kernel<21, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
        case 22: expert_wave64::gu_kernel<22, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
        default: expert_wave64::gu_kernel<18, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, X, C.L, d.gate, d.up); break;
    }
}
template <int MAXT>
static void w64_down_t(const Case& C) {
    const dim3 grid((unsigned) (NE / 64), (unsigned) C.G);
    const Dev& d = C.d;
    if (C.dn == 20) expert_wave64::down_kernel<20, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
    else expert_wave64::down_kernel<42, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
}
// runs the wave64 kernel (gu: gate/up, else down) on the case's data and reports its error against the reference
static void w64_check(const Case& C, const std::vector<double>& ref, const std::vector<double>& den, const bool gu) {
    const int mt = maxt_for(C.E);
    if (gu) {
        if (mt == 2) w64_gu_t<2>(C, (const block_q8_1*) C.d.X); else if (mt == 4) w64_gu_t<4>(C, (const block_q8_1*) C.d.X); else w64_gu_t<8>(C, (const block_q8_1*) C.d.X);
    } else {
        if (mt == 2) w64_down_t<2>(C); else if (mt == 4) w64_down_t<4>(C); else w64_down_t<8>(C);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> y;
    if (gu) {
        const std::vector<float> gate = fetch(C.d.gate, (size_t) C.E * NF), up = fetch(C.d.up, (size_t) C.E * NF);
        y.assign((size_t) C.E * 2 * NF, 0.0f);
        for (int e = 0; e < C.E; ++e)
            for (int r = 0; r < NF; ++r) {
                y[(size_t) e * 2 * NF + r] = gate[(size_t) e * NF + r];             // gate row r: reference index e*2*NF + r
                y[(size_t) e * 2 * NF + NF + r] = up[(size_t) e * NF + r];         // up row r:   reference index e*2*NF + NF + r
            }
    } else {
        y = fetch(C.d.out, (size_t) C.E * NE);
    }
    double m = 0;
    long long off = 0, nb = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite(y[i])) ++nb;
        const double er = std::fabs((double) y[i] - ref[i]) / (den[i] + 1e-300);
        m = std::max(m, er);
        if (er > 1e-3) ++off;
    }
    std::printf("wave64 G=%-2d %s=%d: max_rel=%.3e frac_off=%.4f nonfinite=%lld\n", C.G, gu ? "gu" : "dn", gu ? C.gu : C.dn,
                m, (double) off / (double) y.size(), nb);
}

// launches only (for timing): the wave64 kernel for this case's data
static void w64_run(const Case& C, const bool gu) {
    const int mt = maxt_for(C.E);
    if (gu) {
        if (mt == 2) w64_gu_t<2>(C, (const block_q8_1*) C.d.X); else if (mt == 4) w64_gu_t<4>(C, (const block_q8_1*) C.d.X); else w64_gu_t<8>(C, (const block_q8_1*) C.d.X);
    } else {
        if (mt == 2) w64_down_t<2>(C); else if (mt == 4) w64_down_t<4>(C); else w64_down_t<8>(C);
    }
}

// Interleaved timing: 40 warm-up launches of `warm`, then 60 rounds of (fa, fb), each launch timed on its
// own.  Both kernels therefore see the same GPU state; the result is the median of each kernel's last 30 rounds.
template <class H, class F, class G>
static void pair_med(H&& warm, F&& fa, G&& fb, double& ta, double& tb) {
    hipEvent_t e0, e1, e2;
    HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1)); HIP_CHECK(hipEventCreate(&e2));
    for (int i = 0; i < 40; ++i) warm();
    HIP_CHECK(hipDeviceSynchronize());
    float va[60], vb[60];
    for (int i = 0; i < 60; ++i) {
        HIP_CHECK(hipEventRecord(e0)); fa(); HIP_CHECK(hipEventRecord(e1)); fb(); HIP_CHECK(hipEventRecord(e2));
        HIP_CHECK(hipEventSynchronize(e2));
        HIP_CHECK(hipEventElapsedTime(&va[i], e0, e1)); HIP_CHECK(hipEventElapsedTime(&vb[i], e1, e2));
    }
    HIP_CHECK(hipEventDestroy(e0)); HIP_CHECK(hipEventDestroy(e1)); HIP_CHECK(hipEventDestroy(e2));
    std::sort(va + 30, va + 60); std::sort(vb + 30, vb + 60);
    ta = 1000.0 * va[45]; tb = 1000.0 * vb[45];
}

// the pipelined copy's gate/up kernel: same arguments and grid as the production launcher (8 lanes per row)
template <int MAXT>
static void pg_gu_t(const Case& C) {
    const dim3 grid((unsigned) (2 * NF / 32), (unsigned) C.G);
    const Dev& d = C.d;
    switch (C.gu) {
        case 21: exp906p::gu_kernel<21, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (const block_q8_1*) d.X, C.L, d.gate, d.up); break;
        case 22: exp906p::gu_kernel<22, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (const block_q8_1*) d.X, C.L, d.gate, d.up); break;
        default: exp906p::gu_kernel<18, MAXT, 8><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (const block_q8_1*) d.X, C.L, d.gate, d.up); break;
    }
}
static void pg_run(const Case& C) {
    const int mt = maxt_for(C.E);
    if (mt == 2) pg_gu_t<2>(C); else if (mt == 4) pg_gu_t<4>(C); else pg_gu_t<8>(C);
}
// the pipelined copy's gate/up kernel against the gate/up reference
static void pg_check(const Case& C, const std::vector<double>& ref, const std::vector<double>& den) {
    pg_run(C);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    const std::vector<float> gate = fetch(C.d.gate, (size_t) C.E * NF), up = fetch(C.d.up, (size_t) C.E * NF);
    std::vector<float> y((size_t) C.E * 2 * NF);
    for (int e = 0; e < C.E; ++e)
        for (int r = 0; r < NF; ++r) {
            y[(size_t) e * 2 * NF + r] = gate[(size_t) e * NF + r];
            y[(size_t) e * 2 * NF + NF + r] = up[(size_t) e * NF + r];
        }
    double m = 0;
    long long nb = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite(y[i])) ++nb;
        m = std::max(m, std::fabs((double) y[i] - ref[i]) / (den[i] + 1e-300));
    }
    std::printf("pipe G=%-2d gu=%d: max_rel=%.3e nonfinite=%lld\n", C.G, C.gu, m, nb);
}
// the pipelined copy's down kernel: same arguments and grid as the production launcher
template <int MAXT>
static void pg_down_t(const Case& C) {
    const dim3 grid((unsigned) (NE / 64), (unsigned) C.G);
    const Dev& d = C.d;
    if (C.dn == 20) exp906p::down_kernel<20, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
    else exp906p::down_kernel<42, MAXT><<<grid, 256, 0, 0>>>(d.grp, d.start, d.ng, d.ent, (block_q8_1*) d.hq, C.L, d.out);
}
static void pg_down(const Case& C) {
    const int mt = maxt_for(C.E);
    if (mt == 2) pg_down_t<2>(C); else if (mt == 4) pg_down_t<4>(C); else pg_down_t<8>(C);
}
// the pipelined copy's down kernel against the down reference
static void pg_down_check(const Case& C, const std::vector<double>& ref, const std::vector<double>& den) {
    pg_down(C);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    const std::vector<float> y = fetch(C.d.out, (size_t) C.E * NE);
    double m = 0;
    long long nb = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite(y[i])) ++nb;
        m = std::max(m, std::fabs((double) y[i] - ref[i]) / (den[i] + 1e-300));
    }
    std::printf("pipe G=%-2d dn=%d: max_rel=%.3e nonfinite=%lld\n", C.G, C.dn, m, nb);
}

// host reference of gate/up: per entry e (in group e/2) and row r < 1280 (0..639 gate, 640..1279 up)
static void ref_gu(const Case& C, std::vector<double>& ref, std::vector<double>& den) {
    ref.assign((size_t) C.E * 2 * NF, 0.0); den.assign((size_t) C.E * 2 * NF, 0.0);
    std::vector<float> w(NE);
    for (int e = 0; e < C.E; ++e) {
        const std::vector<float> xf = dequant_q81(C.X.data() + (size_t) e * XB * sizeof(block_q8_1), XB);
        const uint8_t* base = C.blob.data() + (size_t) (e / 2) * C.L.bytes;
        for (int r = 0; r < 2 * NF; ++r) {
            dequant_row(C.gu, base + (r < NF ? (size_t) r * C.L.gu_row : C.L.up_off + (size_t) (r - NF) * C.L.gu_row), NE, w.data());
            double a = 0, s = 0;
            for (int i = 0; i < NE; ++i) { a += (double) w[i] * xf[i]; s += std::fabs((double) w[i] * xf[i]); }
            ref[(size_t) e * 2 * NF + r] = a; den[(size_t) e * 2 * NF + r] = s;
        }
    }
}
static void ref_down(const Case& C, std::vector<double>& ref, std::vector<double>& den) {
    ref.assign((size_t) C.E * NE, 0.0); den.assign((size_t) C.E * NE, 0.0);
    std::vector<float> w(NF);
    for (int e = 0; e < C.E; ++e) {
        const std::vector<float> h = dequant_q81(C.hq.data() + (size_t) e * HB * sizeof(block_q8_1), HB);
        const uint8_t* base = C.blob.data() + (size_t) (e / 2) * C.L.bytes + C.L.down_off;
        for (int r = 0; r < NE; ++r) {
            dequant_row(C.dn, base + (size_t) r * C.L.d_row, NF, w.data());
            double a = 0, s = 0;
            for (int i = 0; i < NF; ++i) { a += (double) w[i] * h[i]; s += std::fabs((double) w[i] * h[i]); }
            ref[(size_t) e * NE + r] = a; den[(size_t) e * NE + r] = s;
        }
    }
}
// largest |y - ref| / den over the outputs, and the number of non-finite outputs
static double compare(const std::vector<float>& y, const std::vector<double>& ref, const std::vector<double>& den, int* nbad) {
    double m = 0;
    *nbad = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite(y[i])) ++*nbad;
        m = std::max(m, std::fabs((double) y[i] - ref[i]) / (den[i] + 1e-300));
    }
    return m;
}
static std::vector<float> fetch(const float* d, size_t n) {
    std::vector<float> v(n);
    HIP_CHECK(hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost));
    return v;
}

static int run_case(int gu, int dn, int G, std::mt19937& rng, bool control, bool bench) {
    Case C;
    build(C, gu, dn, G, rng);
    int fail = 0;
    std::vector<double> ref, den;
    ref_gu(C, ref, den);
    launch_gu(C);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> gate = fetch(C.d.gate, (size_t) C.E * NF), up = fetch(C.d.up, (size_t) C.E * NF), y((size_t) C.E * 2 * NF);
    for (int e = 0; e < C.E; ++e) {
        std::copy(gate.begin() + (size_t) e * NF, gate.begin() + (size_t) (e + 1) * NF, y.begin() + (size_t) e * 2 * NF);
        std::copy(up.begin() + (size_t) e * NF, up.begin() + (size_t) (e + 1) * NF, y.begin() + (size_t) e * 2 * NF + NF);
    }
    int nb = 0;
    const double eg = compare(y, ref, den, &nb);
    std::printf("parity G=%-2d gu=%d: max_rel=%.3e nonfinite=%d -> %s\n", G, gu, eg, nb, (eg <= TOL && nb == 0) ? "ok" : "FAIL");
    if (!(eg <= TOL && nb == 0)) ++fail;

    pg_check(C, ref, den);
    w64_check(C, ref, den, true);
    if (control) {   // the same weights against the next token's activations: the error must be large
        launch_gu(C, (const block_q8_1*) C.d.X + 1);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        gate = fetch(C.d.gate, (size_t) C.E * NF); up = fetch(C.d.up, (size_t) C.E * NF);
        for (int e = 0; e < C.E; ++e) {
            std::copy(gate.begin() + (size_t) e * NF, gate.begin() + (size_t) (e + 1) * NF, y.begin() + (size_t) e * 2 * NF);
            std::copy(up.begin() + (size_t) e * NF, up.begin() + (size_t) (e + 1) * NF, y.begin() + (size_t) e * 2 * NF + NF);
        }
        const double ec = compare(y, ref, den, &nb);
        std::printf("control gu=%d (activations shifted by one token): max_rel=%.3e -> %s\n", gu, ec, ec > 1e-3 ? "detected" : "NOT DETECTED");
        if (!(ec > 1e-3)) ++fail;
    }

    ref_down(C, ref, den);
    launch_down(C);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> out = fetch(C.d.out, (size_t) C.E * NE);
    const double ed = compare(out, ref, den, &nb);
    std::printf("parity G=%-2d dn=%d: max_rel=%.3e nonfinite=%d -> %s\n", G, dn, ed, nb, (ed <= TOL && nb == 0) ? "ok" : "FAIL");
    if (!(ed <= TOL && nb == 0)) ++fail;

    pg_down_check(C, ref, den);
    w64_check(C, ref, den, false);
    if (bench) {
        const double gbytes = (double) G * 2 * NF * C.L.gu_row, dbytes = (double) G * NE * C.L.d_row;
        const auto med = [](auto&& f) {
            hipEvent_t a, b;
            HIP_CHECK(hipEventCreate(&a)); HIP_CHECK(hipEventCreate(&b));
            for (int i = 0; i < 3; ++i) f();
            float t[30];
            for (int i = 0; i < 30; ++i) {
                HIP_CHECK(hipEventRecord(a)); f(); HIP_CHECK(hipEventRecord(b));
                HIP_CHECK(hipEventSynchronize(b)); HIP_CHECK(hipEventElapsedTime(&t[i], a, b));
            }
            HIP_CHECK(hipEventDestroy(a)); HIP_CHECK(hipEventDestroy(b));
            std::sort(t, t + 30);
            return 1000.f * t[15];
        };
        const double tg = med([&] { launch_gu(C); }), td = med([&] { launch_down(C); });
        const double twg = med([&] { w64_run(C, true); });
        const double td2 = med([&] { launch_down(C); });     // production down again, right after the wave64 gate/up kernel
        const double twd = med([&] { w64_run(C, false); });
        const double td3 = med([&] { launch_down(C); });     // production down again, right after the wave64 down kernel
        HIP_CHECK(hipDeviceSynchronize());
        std::printf("bench G=%d entries=%d gu=%d: %.1f us (%.0f GB/s)  dn=%d: %.1f us (%.0f GB/s)\n", G, C.E, gu, tg, gbytes / tg / 1e3,
                    dn, td, dbytes / td / 1e3);
        std::printf("bench-wave64 G=%d entries=%d gu=%d: %.1f us  dn=%d: %.1f us  (production down measured again: %.1f us after the wave64 gate/up, %.1f us after the wave64 down)\n", G, C.E, gu, twg, dn, twd, td2, td3);
        double pg, wg, pd, wd;
        pair_med([&] { w64_run(C, true); }, [&] { launch_gu(C); }, [&] { w64_run(C, true); }, pg, wg);
        pair_med([&] { w64_run(C, true); }, [&] { launch_down(C); }, [&] { w64_run(C, false); }, pd, wd);
        std::printf("bench-interleaved G=%d entries=%d gu=%d: production %.1f us, wave64 %.1f us  dn=%d: production %.1f us, wave64 %.1f us\n", G, C.E, gu, pg, wg, dn, pd, wd);
        double pr, pw;
        pair_med([&] { launch_gu(C); }, [&] { launch_gu(C); }, [&] { pg_run(C); }, pr, pw);
        std::printf("bench-pipe G=%d entries=%d gu=%d: production %.1f us, pipelined %.1f us\n", G, C.E, gu, pr, pw);
        double pdr, pdw;
        pair_med([&] { launch_down(C); }, [&] { launch_down(C); }, [&] { pg_down(C); }, pdr, pdw);
        std::printf("bench-pipe-down G=%d entries=%d dn=%d: production %.1f us, pipelined %.1f us\n", G, C.E, dn, pdr, pdw);
    }
    dev_free(C.d);
    return fail;
}

}  // namespace

int main() {
    load_tables();
    std::printf("tables: xxs=%u s=%u iq2s=%llu nl=%d nl0=%d\n", t_xxs[1], t_s[1], (unsigned long long) t_2s[1], (int) T_NL[1], (int) T_NL[0]);
    int fail = 0;
    // every gate/up type with each down type: G=4 (2-entry template, plus the negative control) and
    // G=14 x 2 entries (4-entry template, the decode shape, plus the timing)
    std::mt19937 rng(12345);
    static const int gus[3] = {18, 21, 22};
    for (int i = 0; i < 3; ++i) {
        fail += run_case(gus[i], 42, 4, rng, true, false);
        fail += run_case(gus[i], 20, 14, rng, false, true);
    }
    std::printf("RESULT: %s (%d failed check%s)\n", fail == 0 ? "PASS" : "FAIL", fail, fail == 1 ? "" : "s");
    return fail == 0 ? 0 : 1;
}
