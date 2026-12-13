#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const size_t B = (size_t)64 << 20;
    void* h; if (hipHostMalloc(&h, B, hipHostMallocDefault) != hipSuccess) { printf("pin fail\n"); return 1; }
    for (int g = 0; g < 2; ++g) {
        hipSetDevice(g); void* d; hipMalloc(&d, B);
        std::vector<double> t;
        for (int i = 0; i < 16; ++i) { double t0 = now(); hipMemcpy(d, h, B, hipMemcpyHostToDevice); t.push_back(now() - t0); }
        std::sort(t.begin(), t.end());
        printf("gpu%d H2D 64MB x16: min %.2f GB/s  median %.2f GB/s  max-time %.1f ms\n", g, B / t[0] / 1e9, B / t[8] / 1e9, t[15] * 1e3);
        hipFree(d);
    }
    return 0;
}
