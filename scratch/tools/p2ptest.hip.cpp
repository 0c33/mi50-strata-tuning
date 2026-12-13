// p2ptest: pinned H2D to each GPU, D2H back, peer access + hipMemcpyPeer both ways; prints GB/s, flushes after each step
#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %s:%d %s\n", #x, __LINE__, hipGetErrorString(e_)); fflush(stdout); return 1; } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    int n = 0; CK(hipGetDeviceCount(&n)); printf("devices %d\n", n); fflush(stdout);
    const size_t B = (size_t)512 << 20;
    void* h; CK(hipHostMalloc(&h, B, hipHostMallocDefault)); printf("pinned host %zu MB ok\n", B >> 20); fflush(stdout);
    void* d[2] = {nullptr, nullptr};
    for (int g = 0; g < n && g < 2; ++g) {
        CK(hipSetDevice(g)); CK(hipMalloc(&d[g], B));
        double t = now(); CK(hipMemcpy(d[g], h, B, hipMemcpyHostToDevice)); double dt = now() - t;
        printf("H2D gpu%d %.2f GB/s\n", g, B / dt / 1e9); fflush(stdout);
        t = now(); CK(hipMemcpy(h, d[g], B, hipMemcpyDeviceToHost)); dt = now() - t;
        printf("D2H gpu%d %.2f GB/s\n", g, B / dt / 1e9); fflush(stdout);
    }
    if (n >= 2) {
        int can01 = 0, can10 = 0; CK(hipDeviceCanAccessPeer(&can01, 0, 1)); CK(hipDeviceCanAccessPeer(&can10, 1, 0));
        printf("can access peer 0->1 %d, 1->0 %d\n", can01, can10); fflush(stdout);
        CK(hipSetDevice(0)); hipError_t e0 = hipDeviceEnablePeerAccess(1, 0); printf("enable peer 0->1: %s\n", hipGetErrorString(e0)); fflush(stdout);
        CK(hipSetDevice(1)); hipError_t e1 = hipDeviceEnablePeerAccess(0, 0); printf("enable peer 1->0: %s\n", hipGetErrorString(e1)); fflush(stdout);
        double t = now(); CK(hipMemcpyPeer(d[1], 1, d[0], 0, B)); double dt = now() - t; printf("peer copy 0->1 %.2f GB/s\n", B / dt / 1e9); fflush(stdout);
        t = now(); CK(hipMemcpyPeer(d[0], 0, d[1], 1, B)); dt = now() - t; printf("peer copy 1->0 %.2f GB/s\n", B / dt / 1e9); fflush(stdout);
    }
    printf("done\n");
    return 0;
}
