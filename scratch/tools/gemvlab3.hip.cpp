// gemvlab3: k_gemv906b (M = 2..8) vs the engine's k_gemv<FMT, MT, 1, 8, 0> (MT >= 5) / <FMT, MT, 1, 8, 0> - bitwise + back-to-back timing
#include "skgemm.hip.h"
#include "skfast.hip.h"
#include "sk_gemv906.hip.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
using namespace hy4; using namespace hy4::skd;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s:%d %s\n", #x, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
__global__ void k_fill(uint8_t* p, size_t nsb, int SB, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= nsb) return;
    uint8_t* b = p + i * SB; uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    for (int j = 0; j < SB; ++j) { h = h * 1664525u + 1013904223u; b[j] = (uint8_t)(h >> 24); }
    const uint16_t d = (uint16_t)(0x1c00 + (h & 0x7ff)); b[0] = (uint8_t)d; b[1] = (uint8_t)(d >> 8);
}
struct Shape { const char* name; int N, K; };
using L = std::function<void(const uint8_t*, int, int, const __half*, float*, int)>;
template <int FMT, int MT> L ref() { return [](const uint8_t* W, int N, int K, const __half* X, float* Y, int M) { hipLaunchKernelGGL((k_gemv<FMT, MT, 1, 8, 0>), dim3((N + 7) / 8), dim3(256), 0, 0, W, N, K, X, Y, M); }; }
template <int FMT, int MT, int KC> L nb() { return [](const uint8_t* W, int N, int K, const __half* X, float* Y, int M) { hipLaunchKernelGGL((k_gemv906b<FMT, MT, KC>), dim3((N + 7) / 8), dim3(256), 0, 0, W, N, K, X, Y, M); }; }
template <int FMT>
void run(const char* fn, const Shape& sh, uint8_t* pool, size_t pb, const __half* dx) {
    const size_t wb = weight_bytes(FMT, sh.N, sh.K), stride = (wb + 4095) & ~(size_t)4095; const int nmat = (int)std::min<size_t>(16, pb / stride);
    hipLaunchKernelGGL(k_fill, dim3((unsigned)((pb / sk_sb_bytes(FMT) + 255) / 256)), dim3(256), 0, 0, pool, pb / sk_sb_bytes(FMT), sk_sb_bytes(FMT), 99u); CK(hipDeviceSynchronize());
    float* dy; CK(hipMalloc(&dy, (size_t)8 * sh.N * 4)); hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int M : {5, 6, 8}) {
        std::vector<std::pair<const char*, L>> vs;
        if (M <= 6) vs = {{"ref k_gemv<6,1,8,0>", ref<FMT, 6>()}, {"906b MT6 KC1024", nb<FMT, 6, 1024>()}, {"906b MT6 KC2048", nb<FMT, 6, 2048>()}};
        else vs = {{"ref k_gemv<8,1,8,0>", ref<FMT, 8>()}, {"906b MT8 KC1024", nb<FMT, 8, 1024>()}, {"906b MT8 KC2048", nb<FMT, 8, 2048>()}};
        std::vector<float> r0((size_t)M * sh.N), g((size_t)M * sh.N);
        for (size_t vi = 0; vi < vs.size(); ++vi) {
            CK(hipMemset(dy, 0xff, (size_t)M * sh.N * 4)); vs[vi].second(pool, sh.N, sh.K, dx, dy, M); CK(hipDeviceSynchronize());
            CK(hipMemcpy(g.data(), dy, g.size() * 4, hipMemcpyDeviceToHost)); if (vi == 0) r0 = g;
            const bool same = std::memcmp(r0.data(), g.data(), g.size() * 4) == 0;
            for (int w = 0; w < 8; ++w) vs[vi].second(pool + (size_t)(w % nmat) * stride, sh.N, sh.K, dx, dy, M);
            float best = 1e9f;
            for (int round = 0; round < 3; ++round) {
                CK(hipEventRecord(a)); for (int it = 0; it < 48; ++it) vs[vi].second(pool + (size_t)(it % nmat) * stride, sh.N, sh.K, dx, dy, M);
                CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float m; CK(hipEventElapsedTime(&m, a, b)); best = std::min(best, m / 48);
            }
            printf("%s %-22s M=%d %-20s %7.1f us %6.1f GB/s %s\n", fn, sh.name, M, vs[vi].first, best * 1e3, wb / (best * 1e-3) / 1e9, same ? "same" : "DIFF");
        }
    }
    hipFree(dy);
}
int main() {
    const size_t pb = (size_t)1 << 30; uint8_t* pool; CK(hipMalloc(&pool, pb));
    std::vector<__half> hx((size_t)8 * 16384); for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i * 2654435761u >> 8) & 1023) / 512.0f - 1.0f);
    __half* dx; CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    const Shape s5[] = {{"o_proj [3072,16384]", 3072, 16384}, {"lin_gate [16384,3072]", 16384, 3072}, {"q_b [16384,1024]", 16384, 1024}, {"kv_b [28672,512]", 28672, 512}, {"q_a [1024,3072]", 1024, 3072}};
    const Shape s8[] = {{"latent [1536,3072]", 1536, 3072}, {"latent up [3072,1536]", 3072, 1536}};
    const Shape s4[] = {{"s4 [8192,3072]", 8192, 3072}, {"s4 [3072,1536]", 3072, 1536}};
    for (auto& s : s5) run<FMT_S5>("S5", s, pool, pb, dx);
    for (auto& s : s8) run<FMT_S8>("S8", s, pool, pb, dx);
    for (auto& s : s4) run<FMT_S4>("S4", s, pool, pb, dx);
    return 0;
}
