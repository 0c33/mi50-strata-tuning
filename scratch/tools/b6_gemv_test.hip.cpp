#include "hy4_b6_draft.hip.h"
#include "hy4_b6_kernels.hip.h"
#include <cstdio>
#include <vector>
int main() {
    hy4::b6::Draft d; std::string err;
    if (!d.load("/scratch/models/hy4-dfly2-b6/model.safetensors", 0, err)) { std::printf("load failed\n"); return 1; }
    const __half* W = d.h("model.layers.0.self_attn.q_a_proj.weight");
    if (!W) { std::printf("missing W\n"); return 1; }
    const int M = 6, N = 1024, K = 3072;
    std::vector<__half> hx((size_t)M * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2half(((i * 2654435761u >> 12) & 255) / 128.f - 1.f);
    __half* dx; float* dy; hipMalloc(&dx, hx.size()*2); hipMalloc(&dy, (size_t)M*N*4);
    hipMemcpy(dx, hx.data(), hx.size()*2, hipMemcpyHostToDevice);
    hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
    float best=1e9f;
    for (int i=0;i<5;++i){hipEventRecord(a);hy4::b6k::gemv16(d.st,W,dx,dy,N,K,M);hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);if(ms<best)best=ms;}
    std::vector<float> y((size_t)M*N); hipMemcpy(y.data(),dy,y.size()*4,hipMemcpyDeviceToHost);
    float* dy2; hipMalloc(&dy2,(size_t)M*N*4); float best2=1e9f;
    for(int i=0;i<5;++i){hipEventRecord(a);hy4::b6k::gemv16x8(d.st,W,dx,dy2,N,K,M);hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);if(ms<best2)best2=ms;}
    std::vector<float> y2((size_t)M*N); hipMemcpy(y2.data(),dy2,y2.size()*4,hipMemcpyDeviceToHost);
    int diff=0; for(size_t i=0;i<y.size();++i) if(y[i]!=y2[i]) ++diff;
    std::printf("[b6-gemv8] best=%.3f ms bitdiff=%zu/%zu\n",best2,diff,y.size());
    float s=0; for(float v:y)s+=fabsf(v);
    std::printf("[b6-gemv] q_a %dx%dx%d best=%.3f ms |y|=%.1f finite=%s\n",M,N,K,best,s,std::isfinite(s)?"yes":"NO");
    d.destroy(); hipFree(dx); hipFree(dy); hipFree(dy2); return std::isfinite(s)?0:1;
}
