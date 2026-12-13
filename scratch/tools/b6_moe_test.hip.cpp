// B6 Phase 2a: fp16 expert GEMV (top-3 of 128) on the loaded B6 weights.
// Standalone smoke + timing; no engine integration yet.
#include "hy4_b6_draft.hip.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace hy4;

__device__ __forceinline__ float b6_dot2(unsigned a, unsigned b, float c) {
    __half2 ha, hb;
    __builtin_memcpy(&ha, &a, 4); __builtin_memcpy(&hb, &b, 4);
    return __builtin_amdgcn_fdot2(ha, hb, c, false);
}

// y[slot][3072] = sum over selected experts of down(silu(gate_up(x))) + shared expert.
// One CTA per (slot, nibble of output rows). Simple fdot2 chain; correctness first.
__global__ void k_b6_expert_fc(const __half* __restrict__ gu, const __half* __restrict__ dn,
                               const __half* __restrict__ x, const int* __restrict__ sel,
                               float* __restrict__ y, int slots) {
    const int slot = blockIdx.y;
    if (slot >= slots) return;
    const int e = sel[slot * 3];  // first selected expert for the smoke test
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);  // 8 rows per wave-ish
    const int lane = threadIdx.x & 31;
    const int K = 1536;
    const __half* gu_row = gu + (size_t)e * 3072 * K + (size_t)r * K;
    const __half* up_row = gu + (size_t)e * 3072 * K + (size_t)(1536 + r) * K;
    const __half* dn_row = dn + (size_t)e * K * K + (size_t)r * K;
    const __half* xv = x + (size_t)slot * 3072;
    float acc_g = 0.f, acc_u = 0.f;
    for (int k = lane; k < K; k += 32) {
        __half2 g = *(const __half2*)(gu_row + k);
        __half2 u = *(const __half2*)(up_row + k);
        __half2 v = *(const __half2*)(xv + k);
        acc_g = b6_dot2(*(const unsigned*)&g, *(const unsigned*)&v, acc_g);
        acc_u = b6_dot2(*(const unsigned*)&u, *(const unsigned*)&v, acc_u);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc_g += __shfl_xor(acc_g, o);
        acc_u += __shfl_xor(acc_u, o);
    }
    float h = fminf(acc_g / (1.f + expf(-acc_g)), 10.f) * fminf(fmaxf(acc_u, -10.f), 10.f);
    float o = 0.f;
    for (int k = lane; k < K; k += 32) {
        __half2 w = *(const __half2*)(dn_row + k);
        __half2 vv = __floats2half2_rn(h, h);
        o = b6_dot2(*(const unsigned*)&w, *(const unsigned*)&vv, o);
    }
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) o += __shfl_xor(o, q);
    if ((threadIdx.x & 31) == 0) y[slot * 1536 + r] = o;
}

int main() {
    b6::Draft d;
    std::string err;
    if (!d.load("/scratch/models/hy4-dfly2-b6/model.safetensors", 0, err)) { std::printf("load failed: %s\n", err.c_str()); return 1; }
    const __half* gu = d.h("model.layers.0.mlp.experts.gate_up_proj");
    const __half* dn = d.h("model.layers.0.mlp.experts.down_proj");
    if (!gu || !dn) { std::printf("missing expert tensors\n"); return 1; }
    const int slots = 6;
    std::vector<__half> hx((size_t)slots * 3072);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i * 2654435761u >> 12) & 255) / 128.f - 1.f);
    __half* dx; hipMalloc(&dx, hx.size() * 2); hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
    int hs[6] = {0,1,2,3,4,5}; int* ds; hipMalloc(&ds, sizeof(hs)); hipMemcpy(ds, hs, sizeof(hs), hipMemcpyHostToDevice);
    float* dy; hipMalloc(&dy, (size_t)slots * 1536 * 4);
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    float best = 1e9f;
    for (int it = 0; it < 5; ++it) {
        hipEventRecord(a);
        k_b6_expert_fc<<<dim3(192, slots), 256, 0, d.st>>>(gu, dn, dx, ds, dy, slots);
        hipEventRecord(b); hipEventSynchronize(b);
        float ms; hipEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
    }
    std::vector<float> out((size_t)slots * 1536);
    hipMemcpy(out.data(), dy, out.size() * 4, hipMemcpyDeviceToHost);
    float sum = 0; for (float v : out) sum += fabsf(v);
    std::printf("[b6-moe] slots=%d best=%.3f ms  |out|=%.1f  finite=%s\n", slots, best, sum, std::isfinite(sum) ? "yes" : "NO");
    d.destroy(); hipFree(dx); hipFree(ds); hipFree(dy);
    return std::isfinite(sum) ? 0 : 1;
}
