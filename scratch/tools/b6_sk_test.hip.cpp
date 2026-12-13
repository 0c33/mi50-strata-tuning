// Verify that repacked B6 S_K weights are consumable by the engine's
// linear_h_multi path: load model.b6sk, run one q_a GEMV on GPU, compare
// against an independent CPU decode of the same S_K bytes.
#include "hy4_b6_sk.hip.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace hy4;

static float h16f(uint16_t h) {
    uint32_t e = (h >> 10) & 31, m = h & 1023;
    if (!e) return (float)m * (1.f / 16777216.f);
    uint32_t b = ((uint32_t)(h & 0x8000u) << 16) | ((e + 112u) << 23) | (m << 13);
    float v; std::memcpy(&v, &b, 4); return v;
}

static float decode_w(const uint8_t* blk, int i, int fmt) {
    const float D = h16f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    const float eff = D * ((float)blk[2 + (i >> 6)] * (1.f / 255.f));
    const uint8_t* pl = blk + 6;
    int q;
    if (fmt == 4) q = (pl[i >> 1] >> ((i & 1) * 4)) & 15;
    else if (fmt == 5) q = ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
    else q = 0;
    return ((float)q - (float)((1 << fmt) - 1) * 0.5f) * eff;
}

int main() {
    b6sk::Loader ld;
    std::string err;
    if (!ld.load("/scratch/models/hy4-dfly2-b6/model.b6sk", 0, err)) {
        std::printf("LOAD FAILED: %s\n", err.c_str()); return 1;
    }
    const char* name = "model.layers.0.self_attn.q_a_proj.weight";
    const uint8_t* W = ld.w(name);
    const int fmt = ld.fmt(name);
    const int N = 1024, K = 3072;
    if (!W || fmt != FMT_S5) { std::printf("BAD TENSOR fmt=%d\n", fmt); return 1; }

    std::vector<__half> hx(K);
    for (int k = 0; k < K; ++k) hx[k] = __float2half(0.01f * (float)(k % 17 - 8));
    __half* dX = nullptr; float* dY = nullptr;
    hipMalloc(&dX, (size_t)K * 2); hipMalloc(&dY, (size_t)N * 4);
    hipMemcpy(dX, hx.data(), (size_t)K * 2, hipMemcpyHostToDevice);
    const char* names[1] = {name};
    float* Y[1] = {dY};
    int Ns[1] = {N};
    LinMulti lm = ld.build(K, 1, names, Y, Ns, err);
    if (!err.empty()) { std::printf("BUILD FAILED: %s\n", err.c_str()); return 1; }
    linear_h_multi(ld.st, lm, dX, 1);
    std::vector<float> y(N);
    hipMemcpy(y.data(), dY, (size_t)N * 4, hipMemcpyDeviceToHost);

    const size_t sbb = 166, nsb = (size_t)N * K / 256;
    std::vector<uint8_t> wh(nsb * sbb);
    hipMemcpy(wh.data(), W, wh.size(), hipMemcpyDeviceToHost);
    double mx = 0, se = 0, sw = 0;
    for (int n = 0; n < N; ++n) {
        double ref = 0;
        for (int k = 0; k < K; ++k) {
            const size_t s = (size_t)n * (K / 256) + (k >> 8);
            ref += (double)decode_w(wh.data() + s * sbb, k & 255, fmt) * (double)__half2float(hx[k]);
        }
        const double e = y[n] - ref;
        mx = std::max(mx, std::fabs(e)); se += e * e; sw += ref * ref;
    }
    std::printf("[b6-sk] fmt=S5 N=%d K=%d maxerr=%.6g rel=%.4g sqnr=%.1f dB %s\n",
                N, K, mx, std::sqrt(se / sw), 10.0 * std::log10(sw / std::max(se, 1e-30)),
                (std::sqrt(se / sw) < 0.02f) ? "PASS" : "FAIL");
    hipFree(dX); hipFree(dY); ld.destroy();
    return std::sqrt(se / sw) < 0.02f ? 0 : 2;
}
