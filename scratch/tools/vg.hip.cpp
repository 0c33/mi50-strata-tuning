// VGPR probe: which path of k_moe_gu_dec1_wl drives its register count
#include "skgemm.hip.h"
#include "skmoe.hip.h"
namespace hy4 { namespace skd {
template <int FMT>
__global__ void __launch_bounds__(256) k_gu1_only(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
    const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1, __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y]; const int base = off[e]; const int tok = pairs[base] >> 4; const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    uint4 zv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) zv = load_z8(z ? z + (size_t)tok * MOE_D : nullptr, zf ? zf + (size_t)tok * MOE_D : nullptr, threadIdx.x);
    const int wave = threadIdx.x >> 5; const int r = blockIdx.x * 8 + wave;
    const uint8_t* body = sec4 + ed.body_off;
    gu1_fmt<FMT>(body + 3072, r, base, zv, xs, h2, (const __half*)body);
}
__global__ void __launch_bounds__(256) k_gu1_generic(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
    const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1, __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y]; const int base = off[e]; const int tok = pairs[base] >> 4; const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    s125_lut_init();
    if (threadIdx.x < 192) xs[threadIdx.x] = load_z8(z ? z + (size_t)tok * MOE_D : nullptr, zf ? zf + (size_t)tok * MOE_D : nullptr, threadIdx.x);
    __syncthreads();
    gu_dec_rows<1>(ed, sec4 + ed.body_off, blockIdx.x * 8 + (threadIdx.x >> 5), xs, threadIdx.x & 31, 1, base, h2);
}
template __global__ void k_gu1_only<FMT_S2>(const uint8_t*, const ExpertDev*, const __half*, const int*, const int*, const int*, const int*, __half*, const float*);
template __global__ void k_gu1_only<FMT_S3>(const uint8_t*, const ExpertDev*, const __half*, const int*, const int*, const int*, const int*, __half*, const float*);
template __global__ void k_gu1_only<FMT_S4>(const uint8_t*, const ExpertDev*, const __half*, const int*, const int*, const int*, const int*, __half*, const float*);
template __global__ void k_gu1_only<FMT_S6>(const uint8_t*, const ExpertDev*, const __half*, const int*, const int*, const int*, const int*, __half*, const float*);
template __global__ void k_gu1_only<FMT_S8>(const uint8_t*, const ExpertDev*, const __half*, const int*, const int*, const int*, const int*, __half*, const float*);
}}
