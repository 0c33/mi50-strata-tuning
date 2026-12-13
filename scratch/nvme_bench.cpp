// nvme_bench.cpp - bounded NVMe -> pinned host -> VRAM bandwidth probe (gfx906, 10 GiB).
// Run through lab/gpurun -p strata. Reports sequential read GB/s and pipelined read+copy GB/s.
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <ctime>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/scratch/nvme10.bin";
    const size_t GB = 1024ull * 1024 * 1024;
    const size_t total = 10 * GB;              // exactly the requested 10 GiB test
    const size_t chunk = 64ull * 1024 * 1024;
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { std::perror("open"); return 1; }
    void* hp = nullptr;
    void* dv = nullptr;
    hipStream_t st = nullptr;
    if (hipHostMalloc(&hp, chunk, hipHostMallocDefault) != hipSuccess ||
        hipMalloc(&dv, chunk) != hipSuccess || hipStreamCreate(&st) != hipSuccess) {
        std::fprintf(stderr, "HIP allocation failed\n"); return 2;
    }
    // O_DIRECT needs aligned buffer and sizes; hipHostMalloc is page-aligned.
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t done = 0;
    while (done < total) {
        size_t n = chunk < total - done ? chunk : total - done;
        n &= ~(size_t(4095));
        ssize_t r = pread(fd, hp, n, (off_t) done);
        if (r <= 0) { std::perror("pread"); return 3; }
        if (hipMemcpyAsync(dv, hp, (size_t) r, hipMemcpyHostToDevice, st) != hipSuccess) { std::fprintf(stderr,"copy failed\n"); return 4; }
        done += (size_t) r;
    }
    hipStreamSynchronize(st);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    std::printf("10 GiB NVMe->pinned->VRAM pipelined: %.2f s = %.2f GB/s (%.0f MiB read)\n",
                sec, (double) total / sec / 1e9, (double) done / 1048576.0);
    // Pure pinned read (no GPU copy) for comparison.
    clock_gettime(CLOCK_MONOTONIC, &t0);
    done = 0;
    while (done < total) {
        size_t n = chunk < total - done ? chunk : total - done;
        n &= ~(size_t(4095));
        ssize_t r = pread(fd, hp, n, (off_t) done);
        if (r <= 0) break;
        done += (size_t) r;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sec = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    std::printf("10 GiB NVMe->pinned only:           %.2f s = %.2f GB/s\n", sec, (double) done / sec / 1e9);
    hipStreamDestroy(st); hipFree(dv); hipHostFree(hp); close(fd);
    return 0;
}
