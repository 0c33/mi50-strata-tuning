// gemvlab.hip.cpp - sweep the k_gemv template knobs (RW rows per 32-lane group, NW groups per block, KC chunk, REG x-in-registers) on the
// Hy4 trunk shapes, M = 1 and M = 6. Same per-row arithmetic in every variant -> outputs must match the reference variant bit for bit.
#include "skgemm.hip.h"
#include "skfast.hip.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
using namespace hy4;
using namespace hy4::skd;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s:%d %s\n", #x, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

__global__ void k_fill(uint8_t* p, size_t nsb, int SB, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsb) return;
    uint8_t* b = p + i * SB;
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    for (int j = 0; j < SB; ++j) { h = h * 1664525u + 1013904223u; b[j] = (uint8_t)(h >> 24); }
    const uint16_t d = (uint16_t)(0x1c00 + (h & 0x7ff));  // small positive half scale
    b[0] = (uint8_t)d; b[1] = (uint8_t)(d >> 8);
}

struct Shape { const char* name; int fmt, N, K; };
using Launch = std::function<void(const uint8_t*, int, int, const __half*, float*, int)>;

template <int FMT, int MT, int RW, int NW, int KCO, bool REG>
Launch mk() {
    return [](const uint8_t* W, int N, int K, const __half* X, float* Y, int M) {
        const int rows_per_block = NW * RW;
        hipLaunchKernelGGL((k_gemv<FMT, MT, RW, NW, KCO, REG>), dim3((N + rows_per_block - 1) / rows_per_block), dim3(NW * 32), 0, 0, W, N, K, X, Y, M);
    };
}

template <int FMT>
void run_shape(const Shape& sh, uint8_t* pool, size_t pool_bytes, const __half* d_x) {
    const size_t wb = weight_bytes(FMT, sh.N, sh.K), stride = (wb + 4095) & ~(size_t)4095;
    const int nmat = (int)std::min<size_t>(16, pool_bytes / stride);
    hipLaunchKernelGGL(k_fill, dim3((unsigned)((pool_bytes / sk_sb_bytes(FMT) + 255) / 256)), dim3(256), 0, 0, pool, pool_bytes / sk_sb_bytes(FMT), sk_sb_bytes(FMT), 777u);
    CK(hipDeviceSynchronize());
    float *d_y, *d_ref;
    CK(hipMalloc(&d_y, (size_t)8 * sh.N * 4));
    CK(hipMalloc(&d_ref, (size_t)8 * sh.N * 4));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int M : {1, 6}) {
        std::vector<std::pair<const char*, Launch>> vs;
        if (M == 1) {
            vs = {{"ref  RW1 NW4 KC4096", mk<FMT, 1, 1, 4, 4096, false>()},
                  {"     RW2 NW4 KC4096", mk<FMT, 1, 2, 4, 4096, false>()},
                  {"     RW4 NW4 KC4096", mk<FMT, 1, 4, 4, 4096, false>()},
                  {"     RW2 NW8 KC4096", mk<FMT, 1, 2, 8, 4096, false>()},
                  {"     RW4 NW2 KC4096", mk<FMT, 1, 4, 2, 4096, false>()},
                  {"     RW1 NW8 KC4096", mk<FMT, 1, 1, 8, 4096, false>()},
                  {"     RW1 NW16 KC16384", mk<FMT, 1, 1, 16, 16384, false>()},
                  {"     RW2 NW16 KC16384", mk<FMT, 1, 2, 16, 16384, false>()},
                  {"     RW2 NW4 KC2048", mk<FMT, 1, 2, 4, 2048, false>()}};
        } else {
            vs = {{"ref  RW1 NW8 KC1024", mk<FMT, 6, 1, 8, 0, false>()},
                  {"     RW1 NW8 KC2048", mk<FMT, 6, 1, 8, 2048, false>()},
                  {"     RW2 NW8 KC1024 reg", mk<FMT, 6, 2, 8, 1024, true>()},
                  {"     RW2 NW8 KC2048 reg", mk<FMT, 6, 2, 8, 2048, true>()},
                  {"     RW4 NW4 KC2048 reg", mk<FMT, 6, 4, 4, 2048, true>()},
                  {"     RW4 NW8 KC1024 reg", mk<FMT, 6, 4, 8, 1024, true>()},
                  {"     RW2 NW16 KC1024 reg", mk<FMT, 6, 2, 16, 1024, true>()},
                  {"     RW1 NW16 KC2048", mk<FMT, 6, 1, 16, 2048, false>()}};
        }
        std::vector<float> ref((size_t)M * sh.N), got((size_t)M * sh.N);
        for (size_t vi = 0; vi < vs.size(); ++vi) {
            auto& L = vs[vi].second;
            CK(hipMemset(d_y, 0, (size_t)M * sh.N * 4));
            L(pool, sh.N, sh.K, d_x, d_y, M);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(got.data(), d_y, got.size() * 4, hipMemcpyDeviceToHost));
            if (vi == 0) ref = got;
            const bool same = std::memcmp(ref.data(), got.data(), got.size() * 4) == 0;
            std::vector<float> ms;
            for (int it = 0; it < 5 * nmat; ++it) {
                const uint8_t* W = pool + (size_t)(it % nmat) * stride;
                CK(hipEventRecord(a));
                L(W, sh.N, sh.K, d_x, d_y, M);
                CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
                float m; CK(hipEventElapsedTime(&m, a, b)); if (it >= nmat) ms.push_back(m);
            }
            std::sort(ms.begin(), ms.end());
            const float med = ms[ms.size() / 2];
            printf("%-34s M=%d %-24s %7.1f us %6.1f GB/s %s\n", sh.name, M, vs[vi].first, med * 1e3, wb / (med * 1e-3) / 1e9, same ? "same" : "DIFF");
        }
    }
    hipFree(d_y); hipFree(d_ref);
}

int main() {
    const size_t pool_bytes = (size_t)1 << 30;
    uint8_t* pool; CK(hipMalloc(&pool, pool_bytes));
    std::vector<__half> hx((size_t)8 * 16384);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i * 2654435761u >> 8) & 1023) / 512.0f - 1.0f);
    __half* d_x; CK(hipMalloc(&d_x, hx.size() * 2));
    CK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    const Shape s5[] = {{"o_proj swa S5 [3072,16384]", FMT_S5, 3072, 16384}, {"linear_gate swa S5 [16384,3072]", FMT_S5, 16384, 3072},
                        {"q_b swa S5 [16384,1024]", FMT_S5, 16384, 1024}, {"kv_b swa S5 [28672,512]", FMT_S5, 28672, 512}};
    const Shape s8[] = {{"shared/latent S8 [1536,3072]", FMT_S8, 1536, 3072}, {"latent up S8 [3072,1536]", FMT_S8, 3072, 1536}};
    for (const auto& s : s5) run_shape<FMT_S5>(s, pool, pool_bytes, d_x);
    for (const auto& s : s8) run_shape<FMT_S8>(s, pool, pool_bytes, d_x);
    return 0;
}
