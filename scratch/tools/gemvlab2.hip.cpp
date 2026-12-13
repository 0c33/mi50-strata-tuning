// gemvlab2.hip.cpp - k_gemv906_m1 (sk_gemv906.hip.h) vs the engine's M=1 GEMV (k_gemv<FMT,1,1,4,4096>, HY4_GEMV906=1):
// 1) exhaustive-ish pattern test of pat906 vs q_from_raw, 2) bitwise output equality + timing on the Hy4 trunk shapes.
#include "skgemm.hip.h"
#include "skfast.hip.h"
#include "sk_gemv906.hip.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
using namespace hy4;
using namespace hy4::skd;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s:%d %s\n", #x, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

template <int FMT>
__global__ void k_pattest(uint32_t seed, unsigned* bad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = (i * 2654435761u) ^ seed;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    uint32_t g = h * 1103515245u + 12345u;
    const uint32_t a = h, b = (FMT == FMT_S5) ? (g & 0xFFu) : (FMT == FMT_S6) ? (g & 0xFFFFu) : (FMT == FMT_S8) ? g : 0u;
    uint32_t q[8], ref[4], got[4];
    q_from_raw<FMT>(a, b, q);
    for (int k = 0; k < 4; ++k) ref[k] = 0x64006400u | q[2 * k] | (q[2 * k + 1] << 16);
    pat906<FMT>(a, b, got);
    for (int k = 0; k < 4; ++k) if (ref[k] != got[k]) atomicAdd(bad, 1u);
}

__global__ void k_fill(uint8_t* p, size_t nsb, int SB, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsb) return;
    uint8_t* b = p + i * SB;
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    for (int j = 0; j < SB; ++j) { h = h * 1664525u + 1013904223u; b[j] = (uint8_t)(h >> 24); }
    const uint16_t d = (uint16_t)(0x1c00 + (h & 0x7ff));
    b[0] = (uint8_t)d; b[1] = (uint8_t)(d >> 8);
}

struct Shape { const char* name; int N, K; };
using Launch = std::function<void(const uint8_t*, int, int, const __half*, float*)>;
template <int FMT> Launch mk_ref() {
    return [](const uint8_t* W, int N, int K, const __half* X, float* Y) { hipLaunchKernelGGL((k_gemv<FMT, 1, 1, 4, 4096>), dim3((N + 3) / 4), dim3(128), 0, 0, W, N, K, X, Y, 1); };
}
template <int FMT, int NW, int PF> Launch mk_new() {
    return [](const uint8_t* W, int N, int K, const __half* X, float* Y) {
        hipLaunchKernelGGL((k_gemv906_m1<FMT, NW, PF>), dim3((N + NW - 1) / NW), dim3(NW * 32), (size_t)K * 2, 0, W, N, K, X, Y);
    };
}

template <int FMT, int NW, int PF> Launch mk_b() {
    return [](const uint8_t* W, int N, int K, const __half* X, float* Y) {
        hipLaunchKernelGGL((k_gemv906b_m1<FMT, NW, PF>), dim3((N + NW - 1) / NW), dim3(NW * 32), (size_t)K * 2, 0, W, N, K, X, Y);
    };
}
template <int FMT>
void run_shape(const char* fname, const Shape& sh, uint8_t* pool, size_t pool_bytes, const __half* d_x) {
    if (const char* only = getenv("GL_ONLY")) if (!strstr(sh.name, only)) return;
    const size_t wb = weight_bytes(FMT, sh.N, sh.K), stride = (wb + 4095) & ~(size_t)4095;
    const int nmat = (int)std::min<size_t>(16, pool_bytes / stride);
    hipLaunchKernelGGL(k_fill, dim3((unsigned)((pool_bytes / sk_sb_bytes(FMT) + 255) / 256)), dim3(256), 0, 0, pool, pool_bytes / sk_sb_bytes(FMT), sk_sb_bytes(FMT), 777u);
    CK(hipDeviceSynchronize());
    float* d_y; CK(hipMalloc(&d_y, (size_t)sh.N * 4));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<std::pair<const char*, Launch>> vs = {
        {"ref k_gemv RW1 NW4 KC4096", mk_ref<FMT>()},
        {"906 NW4 PF2", mk_new<FMT, 4, 2>()},  {"906 NW4 PF4", mk_new<FMT, 4, 4>()},  {"906 NW8 PF2", mk_new<FMT, 8, 2>()},
        {"906 NW8 PF4", mk_new<FMT, 8, 4>()},  {"906 NW8 PF8", mk_new<FMT, 8, 8>()},  {"906 NW16 PF4", mk_new<FMT, 16, 4>()},
        {"906 NW16 PF8", mk_new<FMT, 16, 8>()},
        {"906b NW4 PF3", mk_b<FMT, 4, 3>()}, {"906b NW8 PF2", mk_b<FMT, 8, 2>()}, {"906b NW8 PF3", mk_b<FMT, 8, 3>()},
        {"906b NW8 PF4", mk_b<FMT, 8, 4>()}, {"906b NW16 PF3", mk_b<FMT, 16, 3>()}, {"906b NW4 PF4", mk_b<FMT, 4, 4>()}};
    std::vector<float> ref(sh.N), got(sh.N);
    for (size_t vi = 0; vi < vs.size(); ++vi) {
        auto& L = vs[vi].second;
        CK(hipMemset(d_y, 0xff, (size_t)sh.N * 4));
        L(pool, sh.N, sh.K, d_x, d_y);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
        if (vi == 0) ref = got;
        const bool same = std::memcmp(ref.data(), got.data(), got.size() * 4) == 0;
        // back-to-back (no host sync between launches, like the engine's stream): 3 rounds of 48 launches over distinct matrices, best round
        std::vector<float> ms;
        for (int w = 0; w < 8; ++w) L(pool + (size_t)(w % nmat) * stride, sh.N, sh.K, d_x, d_y);
        for (int round = 0; round < 3; ++round) {
            CK(hipEventRecord(a));
            for (int it = 0; it < 48; ++it) L(pool + (size_t)(it % nmat) * stride, sh.N, sh.K, d_x, d_y);
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
            float m; CK(hipEventElapsedTime(&m, a, b)); ms.push_back(m / 48);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[0];
        printf("%s %-24s %-27s %7.1f us %6.1f GB/s %s\n", fname, sh.name, vs[vi].first, med * 1e3, wb / (med * 1e-3) / 1e9, same ? "same" : "DIFF");
    }
    hipFree(d_y);
}

int main() {
    unsigned* d_bad; CK(hipMalloc(&d_bad, 4));
    auto pt = [&](const char* n, void (*k)(uint32_t, unsigned*)) {
        CK(hipMemset(d_bad, 0, 4));
        for (uint32_t s = 0; s < 64; ++s) hipLaunchKernelGGL(k, dim3(1 << 14), dim3(256), 0, 0, s * 0x9e3779b9u, d_bad);
        unsigned bad; CK(hipMemcpy(&bad, d_bad, 4, hipMemcpyDeviceToHost));
        printf("pattern test %s: %u mismatches in %u words\n", n, bad, 64u * (1u << 22));
    };
    if (!getenv("GL_ONLY")) { pt("S4", k_pattest<FMT_S4>); pt("S5", k_pattest<FMT_S5>); pt("S6", k_pattest<FMT_S6>); pt("S8", k_pattest<FMT_S8>); }
    const size_t pool_bytes = (size_t)1 << 30;
    uint8_t* pool; CK(hipMalloc(&pool, pool_bytes));
    std::vector<__half> hx((size_t)16384);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i * 2654435761u >> 8) & 1023) / 512.0f - 1.0f);
    __half* d_x; CK(hipMalloc(&d_x, hx.size() * 2));
    CK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    const Shape s5[] = {{"o_proj [3072,16384]", 3072, 16384}, {"lin_gate [16384,3072]", 16384, 3072}, {"q_b [16384,1024]", 16384, 1024},
                        {"kv_b [28672,512]", 28672, 512}, {"q_a [1024,3072]", 1024, 3072}};
    const Shape s8[] = {{"latent [1536,3072]", 1536, 3072}, {"latent up [3072,1536]", 3072, 1536}, {"lm_head [120832,3072]", 120832, 3072}};
    const Shape s4[] = {{"s4 [3072,1536]", 3072, 1536}, {"s4 [8192,3072]", 8192, 3072}};
    for (const auto& s : s5) run_shape<FMT_S5>("S5", s, pool, pool_bytes, d_x);
    for (const auto& s : s8) run_shape<FMT_S8>("S8", s, pool, pool_bytes, d_x);
    for (const auto& s : s4) run_shape<FMT_S4>("S4", s, pool, pool_bytes, d_x);
    return 0;
}
