// gdn_fused_parity.hip.cpp - standalone gfx906 HIP parity check for the opt-in fused GDN verify kernel.
//
//   FUSED  : gdn_verify_fused_wave64_kernel
//            portfolio/mi50-strata/engine/src/kernels/cuda/gdn_verify_fused_gfx906.hip.h
//   PROD   : gdn_step_norm_multi_kernel
//            portfolio/mi50-strata/src/kernels/cuda/verify_kernels.cu:317-414 (signature/buffers also in
//            include/strata/kernels/verify_kernels.hpp:53-67)
//
// Build (in a ROCm container with a hipcc that targets gfx906; compiling needs no GPU):
//   hipcc -O3 --offload-arch=gfx906 -I/strata/include -I/strata/engine/src/kernels/cuda \
//         gdn_fused_parity.hip.cpp -o gdn_fused_parity
// In this checkout the equivalent include path is
//   -I/root/gfx-build/portfolio/mi50-strata/engine/src/kernels/cuda
// Do NOT add -ffast-math: both kernels' arithmetic is order-sensitive.
//
// The production kernel is transcribed verbatim below (same shared buffers, same fma/exp/rsqrt order,
// same __shfl_xor_sync reduction) because verify_kernels.cu is a whole engine TU with many dependencies.
// Only <ALL_OUT=true, Q=false> (verify: y, no state write) and <ALL_OUT=false, Q=false> (commit: state
// write, no y) are used - exactly the two instantiations gdn_step_norm_multi() picks for these cases.
// Nothing in the repository is modified by this file.
#include <hip/hip_runtime.h>

#include "gdn_verify_fused_gfx906.hip.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kS = 128;
constexpr int kRG = 4;             // row groups of the production kernel
constexpr int kRPG = kS / kRG;     // 32 state rows per (column, row-group) thread

// Mirrors strata::kernels::GdnGroups / GdnQ81 (verify_kernels.hpp and verify_kernels.cu:300).
// grp.n == 0 in both launches, so the group branch of the reference kernel never runs.
// Q == false in both launches, so the q8_1 store is never instantiated.
struct GdnGroups {
    float* state[8] = {};
    const int32_t* keep[8] = {};
    int first[8] = {};
    int ntok[8] = {};
    int n = 0;
};
struct GdnQ81 {};

// ---------------------------------------------------------------------------
// Verbatim transcription of gdn_step_norm_multi_kernel (verify_kernels.cu:317-414).
// Buffer layout (all strides in floats):
//   state [S][HV][S] column contiguous: state[row][head][col], row stride = HV*S
//   hbuf  [T][C] with q [0,S*HK), k [S*HK,2*S*HK), v [2*S*HK,C) per row
//   gate/beta [T][HV]   z/y [T][HV*S]   gamma [S]
// ---------------------------------------------------------------------------
template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(kS * kRG) gdn_ref_step_norm_multi_kernel(
    float* __restrict__ state,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ z,
    const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ n_keep, int t_out_begin,
    GdnQ81* __restrict__ xq, GdnGroups grp = {}) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * kS * h_v;
        y += (size_t) f * kS * h_v;
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
    __shared__ float sk[2][kS], sq[2][kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = kS * h_k;
    const int value_dim = kS * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0) {
        if (rg == 0) sk[0][col] = hbuf[qk + qh * kS + col];
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin)) sq[0][col] = hbuf[qh * kS + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    float s[kRPG];
    float* base = state + ((size_t) (rg * kRPG) * h_v + head) * kS + col;
    const size_t row_stride = (size_t) h_v * kS;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * kS + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * kS + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * kS + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * kRPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * kRPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) kS);
            sq_part = oc * oc;
        }
        // Every thread takes the shuffles (hipcc on gfx1151 rounded differently for 3% of outputs otherwise).
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffffffffffull, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) kS + eps);
            const float zz = z[(size_t) t * value_dim + head * kS + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * kS + col] = yv;
        }
        if constexpr (Q) { /* q8_1 store omitted: not used by this parity test */ }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) base[r * row_stride] = s[r];
    }
}

// ---------------------------------------------------------------------------
// Deterministic synthetic inputs (stateless hash: independent of allocation order).
// q/k are L2-normalized-scale (~1/sqrt(S)), v is conv+SiLU scale, gate is a log decay
// (both kernels apply __expf to it), beta is a sigmoid, z a sigmoid logit, gamma ~1,
// state small so four tokens cannot overflow.
// ---------------------------------------------------------------------------
inline float u01(uint32_t i) {
    uint32_t x = i * 747796405u + 2891336453u;
    x = (x ^ (x >> 16)) * 2246822519u;
    x = (x ^ (x >> 13)) * 3266489917u;
    x ^= x >> 16;
    return (float) (x & 0x00ffffffu) * (1.0f / 16777216.0f);
}
inline float sym(uint32_t i) { return 2.0f * u01(i) - 1.0f; }

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* device_alloc(size_t n) {
    T* p = nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "hipMalloc");
    return p;
}

template <typename T>
void to_device(T* d, const std::vector<T>& v) {
    check(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
}

template <typename T>
void from_device(std::vector<T>& h, const T* d) {
    check(hipMemcpy(h.data(), d, h.size() * sizeof(T), hipMemcpyDeviceToHost), "D2H");
}

struct Cmp {
    size_t n = 0, mism = 0, bitwise = 0, first = 0;
    double max_abs = 0.0;
    float a = 0.0f, b = 0.0f;
};

Cmp compare(const float* a, const float* b, size_t n, float tol) {
    Cmp r;
    r.n = n;
    for (size_t i = 0; i < n; ++i) {
        const bool bw = std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
        r.bitwise += bw ? 1 : 0;
        bool bad = false;
        if (std::isfinite(a[i]) && std::isfinite(b[i])) {
            const double d = std::fabs((double) a[i] - (double) b[i]);
            if (d > r.max_abs) r.max_abs = d;
            bad = d > (double) tol;
        } else {
            bad = bw;   // NaN/Inf agree only when their bit patterns agree
        }
        if (bad) {
            if (r.mism == 0) { r.first = i; r.a = a[i]; r.b = b[i]; }
            ++r.mism;
        }
    }
    return r;
}

void print_cmp(const char* tag, const Cmp& c, float tol) {
    std::printf("%-26s n=%-8zu max_abs=% .9g mismatch(>%.1e)=%-8zu bitwise_diff=%zu",
                tag, c.n, c.max_abs, tol, c.mism, c.bitwise);
    if (c.mism) std::printf(" first[%zu]=% .9g vs % .9g", c.first, c.a, c.b);
    std::printf("\n");
}

}  // namespace

int main() {
    constexpr int S = kS, HV = 48, HK = 16, C = 10240, W = 4;   // C = 2*S*HK + S*HV
    constexpr int QK = S * HK, VD = S * HV;
    constexpr float EPS = 1e-6f;          // the engine's GDN norm epsilon
    constexpr float TOL = 1e-4f;          // absolute tolerance for PASS
    static_assert(C == 2 * QK + VD, "C must hold q|k|v");

    std::printf("GDN fused parity: S=%d HV=%d HK=%d C=%d W=%d eps=%g tol=%g\n",
                S, HV, HK, C, W, EPS, TOL);

    std::vector<float> h((size_t) W * C), gate((size_t) W * HV), beta((size_t) W * HV);
    std::vector<float> z((size_t) W * VD), gamma(S), state0((size_t) S * HV * S);
    for (int t = 0; t < W; ++t)
        for (int c = 0; c < C; ++c)
            h[(size_t) t * C + c] = sym((uint32_t) (t * C + c) + 0x1000u) * (c < 2 * QK ? 0.08f : 0.20f);
    for (int t = 0; t < W; ++t)
        for (int head = 0; head < HV; ++head) {
            const uint32_t id = (uint32_t) (t * HV + head) + 0x20000u;
            gate[(size_t) t * HV + head] = -0.05f - 0.35f * u01(id);
            beta[(size_t) t * HV + head] = 1.0f / (1.0f + std::exp(-2.0f * sym(id + 7777u)));
        }
    for (size_t i = 0; i < z.size(); ++i) z[i] = 1.5f * sym((uint32_t) i + 0x30000u);
    for (int c = 0; c < S; ++c) gamma[c] = 1.0f + 0.1f * sym((uint32_t) c + 0x40000u);
    for (size_t i = 0; i < state0.size(); ++i) state0[i] = 0.02f * sym((uint32_t) i + 0x50000u);

    float *d_h = device_alloc<float>(h.size()), *d_gate = device_alloc<float>(gate.size());
    float *d_beta = device_alloc<float>(beta.size()), *d_z = device_alloc<float>(z.size());
    float *d_gamma = device_alloc<float>(gamma.size());
    int32_t* d_nkeep = device_alloc<int32_t>(1);
    to_device(d_h, h); to_device(d_gate, gate); to_device(d_beta, beta);
    to_device(d_z, z); to_device(d_gamma, gamma);

    // One state copy per kernel per case: both must see the SAME initial state.
    float *d_st_pv = device_alloc<float>(state0.size()), *d_st_fv = device_alloc<float>(state0.size());
    float *d_st_pc = device_alloc<float>(state0.size()), *d_st_fc = device_alloc<float>(state0.size());
    to_device(d_st_pv, state0); to_device(d_st_fv, state0);
    to_device(d_st_pc, state0); to_device(d_st_fc, state0);

    float *d_y_pv = device_alloc<float>(VD * W), *d_y_fv = device_alloc<float>(VD * W);
    float *d_y_pc = device_alloc<float>(VD * W), *d_y_fc = device_alloc<float>(VD * W);

    const int32_t nkeep = W;   // commit all four tokens
    check(hipMemcpy(d_nkeep, &nkeep, sizeof(int32_t), hipMemcpyHostToDevice), "nkeep H2D");

    // ---- verify: y for all W tokens, neither kernel writes state ----
    const dim3 grid(HV), block(S, kRG);
    gdn_ref_step_norm_multi_kernel<true, false><<<grid, block, 0, nullptr>>>(
        d_st_pv, d_h, C, d_gate, d_beta, d_z, d_gamma, EPS,
        d_y_pv, HK, HV, W, nullptr, 0, nullptr, GdnGroups{});
    check(hipGetLastError(), "prod verify launch");

    gdn_verify_fused_wave64_kernel<128, 8><<<dim3(HV), 512, 0, nullptr>>>(
        d_h, d_gate, d_beta, d_z, d_gamma, d_st_fv, d_y_fv, nullptr,
        W, HV, HK, C, EPS, false);
    check(hipGetLastError(), "fused verify launch");

    // ---- commit: state after W tokens, no y used from the production kernel ----
    gdn_ref_step_norm_multi_kernel<false, false><<<grid, block, 0, nullptr>>>(
        d_st_pc, d_h, C, d_gate, d_beta, d_z, d_gamma, EPS,
        d_y_pc, HK, HV, W, d_nkeep, W, nullptr, GdnGroups{});
    check(hipGetLastError(), "prod commit launch");

    gdn_verify_fused_wave64_kernel<128, 8><<<dim3(HV), 512, 0, nullptr>>>(
        d_h, d_gate, d_beta, d_z, d_gamma, d_st_fc, d_y_fc, nullptr,
        W, HV, HK, C, EPS, true);
    check(hipGetLastError(), "fused commit launch");

    check(hipDeviceSynchronize(), "sync");

    std::vector<float> y_pv(VD * W), y_fv(VD * W);
    std::vector<float> st_pv(state0.size()), st_fv(state0.size());
    std::vector<float> st_pc(state0.size()), st_fc(state0.size());
    from_device(y_pv, d_y_pv); from_device(y_fv, d_y_fv);
    from_device(st_pv, d_st_pv); from_device(st_fv, d_st_fv);
    from_device(st_pc, d_st_pc); from_device(st_fc, d_st_fc);

    const Cmp cy = compare(y_pv.data(), y_fv.data(), y_pv.size(), TOL);
    const Cmp cs = compare(st_pc.data(), st_fc.data(), st_pc.size(), TOL);
    const Cmp cv = compare(st_pv.data(), st_fv.data(), st_pv.size(), TOL);
    const Cmp cp = compare(state0.data(), st_pv.data(), state0.size(), TOL);
    const Cmp cf = compare(state0.data(), st_fv.data(), state0.size(), TOL);

    print_cmp("y (verify, prod vs fused)", cy, TOL);
    print_cmp("state (commit writeback)", cs, TOL);
    print_cmp("state (verify, vs fused)", cv, TOL);
    std::printf("%-26s prod=%s fused=%s\n", "state (verify, unchanged)",
                cp.mism == 0 && cp.bitwise == 0 ? "identical" : "CHANGED",
                cf.mism == 0 && cf.bitwise == 0 ? "identical" : "CHANGED");
    std::printf("bitwise: y %s, state %s\n",
                cy.bitwise ? "DIFFERS" : "IDENTICAL", cs.bitwise ? "DIFFERS" : "IDENTICAL");

    const bool ok = cy.mism == 0 && cs.mism == 0 && cv.mism == 0 && cp.mism == 0 && cf.mism == 0;
    std::printf("RESULT: %s (tolerance %.1e absolute)\n", ok ? "PASS" : "FAIL", TOL);

    hipFree(d_h); hipFree(d_gate); hipFree(d_beta); hipFree(d_z); hipFree(d_gamma); hipFree(d_nkeep);
    hipFree(d_st_pv); hipFree(d_st_fv); hipFree(d_st_pc); hipFree(d_st_fc);
    hipFree(d_y_pv); hipFree(d_y_fv); hipFree(d_y_pc); hipFree(d_y_fc);
    return ok ? 0 : 1;
}
