// ldpat.hip.cpp - gfx906 load-pattern probe for the Hy4 S4 expert rows (804 B = 6 super-blocks of 134 B; q payload at +6, so every other
// super-block's payload is only 2-byte aligned). Compares the engine's ld16 pattern with dword / shuffle / b128 variants, same bytes read.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP %s:%d %s\n", #x, __LINE__, hipGetErrorString(e)); return 1; } } while (0)
constexpr int SB = 134, NSB = 6, ROWB = SB * NSB;
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }

// V=0 engine: d ld16, ub u8, q 2x ld16      V=1: q dword (aligned sb) / 2 aligned dwords + alignbit (odd sb)
// V=2: q dword / 1 dword + shfl from lane+1   V=3: V=1 + header via lanes 0..5 + shfl     V=4: b128 row read (bound)
template <int V>
__global__ void __launch_bounds__(256) k_rows(const uint8_t* __restrict__ p, int nrows, float* out) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= nrows) return;
    const uint8_t* r = p + (size_t)row * ROWB;
    float acc = 0.f;
    if (V == 4) {
        uint32_t x = 0;
        for (int o = lane * 16; o + 16 <= ROWB; o += 512) { uint4 v = *(const uint4*)(r + o); x ^= v.x ^ v.y ^ v.z ^ v.w; }
        if (lane < 2) x ^= *(const uint16_t*)(r + 800 + lane * 2);
        acc = (float)__popc(x);
    } else {
        uint32_t hd = 0, hu = 0;
        if (V == 3 && lane < NSB) { const uint8_t* b = r + lane * SB; hd = ld16(b); hu = ld16(b + 2) | (ld16(b + 4) << 16); }
#pragma unroll
        for (int s = 0; s < NSB; ++s) {
            const uint8_t* blk = r + s * SB;
            uint32_t d, ub, q;
            if (V == 3) { d = __shfl(hd, s, 32); ub = (__shfl(hu, s, 32) >> (8 * (lane >> 3))) & 255u; }
            else { d = ld16(blk); ub = blk[2 + (lane >> 3)]; }
            const uint8_t* pl = blk + 6;
            if (V == 0) q = ld16(pl + 4 * lane) | (ld16(pl + 4 * lane + 2) << 16);
            else if ((s & 1) == 0) q = *(const uint32_t*)(pl + 4 * lane);  // rows are 4-aligned: even sb payload at +6 -> 2 mod 4?  handled below
            else q = 0;
            if (V != 0) {
                const uintptr_t a = (uintptr_t)(pl + 4 * lane);
                if ((a & 3) == 0) q = *(const uint32_t*)(pl + 4 * lane);
                else {
                    const uint32_t* al = (const uint32_t*)(a & ~(uintptr_t)3);
                    const uint32_t lo = al[0];
                    uint32_t hi;
                    if (V == 2) { hi = __shfl_down(lo, 1, 32); if (lane == 31) hi = al[1]; }
                    else hi = al[1];
                    q = __builtin_amdgcn_alignbyte(hi, lo, (uint32_t)(a & 3));
                }
            }
            acc += (float)(d & 0x3ff) * (float)ub * (float)__popc(q);
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0 && acc == -1.f) out[row] = acc;
}

int main() {
    const int E = 8, rows_e = 3072, nrows = E * rows_e, REG = 12;
    const size_t bytes = (size_t)nrows * ROWB;
    uint8_t* d; float* o;
    CK(hipMalloc(&d, bytes * REG));
    CK(hipMalloc(&o, (size_t)nrows * 4));
    std::vector<uint8_t> h(bytes * REG);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t)(i * 2654435761u >> 13);
    CK(hipMemcpy(d, h.data(), h.size(), hipMemcpyHostToDevice));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    auto run = [&](const char* nm, void (*k)(const uint8_t*, int, float*)) -> int {
        std::vector<float> ms;
        for (int it = 0; it < 3 * REG; ++it) {
            const uint8_t* src = d + (size_t)(it % REG) * bytes;
            CK(hipEventRecord(a));
            hipLaunchKernelGGL(k, dim3(nrows / 8), dim3(256), 0, 0, src, nrows, o);
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
            float m; CK(hipEventElapsedTime(&m, a, b)); if (it >= REG) ms.push_back(m);
        }
        std::sort(ms.begin(), ms.end());
        printf("%-28s %7.1f us  %6.1f GB/s\n", nm, ms[ms.size() / 2] * 1e3, bytes / (ms[ms.size() / 2] * 1e-3) / 1e9);
        return 0;
    };
    printf("%d experts x %d rows x %d B = %.1f MB per launch\n", E, rows_e, ROWB, bytes / 1e6);
    run("V0 engine ld16", k_rows<0>);
    run("V1 dword + 2nd dword", k_rows<1>);
    run("V2 dword + shfl", k_rows<2>);
    run("V3 V1 + shfl header", k_rows<3>);
    run("V4 b128 bound", k_rows<4>);
    return 0;
}
