#include <hip/hip_runtime.h>
__global__ void k(const unsigned char* p, unsigned* o, int n) {
    __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)p, (short)0, n, 0x00027000);
    unsigned v = __builtin_amdgcn_raw_buffer_load_b32(r, threadIdx.x * 2 + 2, 16, 0);
    unsigned short h = __builtin_amdgcn_raw_buffer_load_b16(r, threadIdx.x, 0, 0);
    unsigned char c = __builtin_amdgcn_raw_buffer_load_b8(r, threadIdx.x, 0, 0);
    o[threadIdx.x] = v + h + c;
}
