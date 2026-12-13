// suffix_gpu_gfx906_test.hip.cpp - standalone harness for the opt-in gfx906 GPU suffix-drafter.
// NOT built or run as part of this task (no build / no GPU jobs).  To build and run later:
//   hipcc -O3 --offload-arch=gfx906 -std=c++17 suffix_gpu_gfx906_test.hip.cpp -o suffix_gpu_gfx906_test
//   ./suffix_gpu_gfx906_test
//
// Tests: 2-gram match, 4-gram full extension, no-match (-1), pending-draft suffix, and hipGraph replay
// stability (build + probe captured together, no allocation/sync inside the captured region).
#include "../../portfolio/mi50-strata/engine/src/kernels/cuda/suffix_gpu_gfx906.hip.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::kernels::suffix906::SuffixGpuBuffers;
using strata::kernels::suffix906::SuffixGpuPlan;
using strata::kernels::suffix906::suffix_gpu_build;
using strata::kernels::suffix906::suffix_gpu_init;
using strata::kernels::suffix906::suffix_gpu_probe;

static void chk(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %d at %s\n", (int) e, what);
        std::exit(2);
    }
}

struct Fixture {
    SuffixGpuPlan plan;
    SuffixGpuBuffers buf;
    hipStream_t stream = nullptr;

    Fixture(int cap, int max_k) {
        plan.capacity_tokens = cap;
        plan.buckets = 1;
        while (plan.buckets < 2 * cap) plan.buckets <<= 1;
        plan.max_k = max_k;
        chk(hipStreamCreate(&stream), "hipStreamCreate");
        chk(hipMalloc(&buf.hist, (size_t) plan.capacity_tokens * 4), "hist");
        chk(hipMalloc(&buf.keys2, (size_t) plan.buckets * 4), "keys2");
        chk(hipMalloc(&buf.keys4, (size_t) plan.buckets * 4), "keys4");
        chk(hipMalloc(&buf.pos2, (size_t) plan.buckets * 4 * 4), "pos2");
        chk(hipMalloc(&buf.pos4, (size_t) plan.buckets * 4 * 4), "pos4");
        chk(hipMalloc(&buf.ctl, 2 * 4), "ctl");
        chk(hipMalloc(&buf.out, (size_t) plan.max_k * 4), "out");
        chk(hipMalloc(&buf.result, 2 * 4), "result");
        suffix_gpu_init(plan, buf, stream);
        chk(hipStreamSynchronize(stream), "init sync");
    }
    ~Fixture() {
        hipFree(buf.hist); hipFree(buf.keys2); hipFree(buf.keys4);
        hipFree(buf.pos2); hipFree(buf.pos4); hipFree(buf.ctl);
        hipFree(buf.out); hipFree(buf.result);
        hipStreamDestroy(stream);
    }
    void append(const std::vector<int32_t>& tokens) {
        int32_t* d = nullptr;
        chk(hipMalloc(&d, tokens.size() * 4), "append tokens");
        chk(hipMemcpyAsync(d, tokens.data(), tokens.size() * 4, hipMemcpyHostToDevice, stream), "append H2D");
        suffix_gpu_build(plan, buf, d, nullptr, (int) tokens.size(), stream);
        chk(hipStreamSynchronize(stream), "append sync");
        hipFree(d);
    }
    bool probe(const std::vector<int32_t>& tail, int pending,
               int& match, std::vector<int32_t>& drafts) {
        int32_t* d = nullptr;
        chk(hipMalloc(&d, tail.size() * 4), "probe tail");
        chk(hipMemcpyAsync(d, tail.data(), tail.size() * 4, hipMemcpyHostToDevice, stream), "probe H2D");
        suffix_gpu_probe(plan, buf, d, nullptr, (int) tail.size(), nullptr, pending, stream);
        chk(hipStreamSynchronize(stream), "probe sync");
        int32_t hres[2] = {99, 99};
        chk(hipMemcpy(hres, buf.result, 8, hipMemcpyDeviceToHost), "result D2H");
        match = hres[0];
        drafts.clear();
        if (hres[0] >= 0 && hres[1] > 0) {
            std::vector<int32_t> hout((size_t) hres[1]);
            chk(hipMemcpy(hout.data(), buf.out, hout.size() * 4, hipMemcpyDeviceToHost), "out D2H");
            drafts.assign(hout.begin(), hout.end());
        }
        hipFree(d);
        return hres[0] >= 0;
    }
};

static bool expect(const char* name, bool ok, int match, int count, int want_match,
                   const std::vector<int32_t>& want) {
    std::printf("[%s] match=%d count=%d %s\n", name, match, count, ok ? "PASS" : "FAIL");
    if (!ok) {
        std::printf("  want match=%d drafts:", want_match);
        for (int32_t t : want) std::printf(" %d", t);
        std::printf("\n");
    }
    return ok;
}

int main() {
    const std::vector<int32_t> hist = {10, 20, 30, 40, 10, 20, 30, 40, 50, 60};
    Fixture f(1024, 8);
    f.append(hist);
    bool ok = true;

    // The whole 8-token suffix occurs at history[0..7]; continuation is [50, 60].
    {
        std::vector<int32_t> d; int m = 0;
        f.probe({10, 20, 30, 40, 10, 20, 30, 40}, 0, m, d);
        ok &= expect("4gram-full", m == 8 && d == std::vector<int32_t>({50, 60}), m, (int) d.size(), 8, {50, 60});
    }
    // A 2-gram-only suffix anchors at the most recent {10,20} (end 5), then extends by 2.
    {
        std::vector<int32_t> d; int m = 0;
        f.probe({10, 20}, 0, m, d);
        const std::vector<int32_t> want = {30, 40, 10, 20, 30, 40, 50, 60};
        ok &= expect("2gram", m == 2 && d == want, m, (int) d.size(), 2, want);
    }
    // No anchor: -1, no drafts.
    {
        std::vector<int32_t> d; int m = 0;
        f.probe({99, 98, 97, 96}, 0, m, d);
        ok &= expect("no-match", m == -1 && d.empty(), m, (int) d.size(), -1, {});
    }
    // The last two tail tokens are unverified drafts; the anchored grams include them, so no hit.
    {
        std::vector<int32_t> d; int m = 0;
        f.probe({10, 20, 30, 40, 10, 20, 30, 40, 77, 88}, 2, m, d);
        ok &= expect("pending", m == -1 && d.empty(), m, (int) d.size(), -1, {});
    }

    // Capture build(2 new tokens) + probe in one graph; replay twice and check identical results.
    {
        const std::vector<int32_t> add = {70, 80};
        int32_t* dadd = nullptr;
        chk(hipMalloc(&dadd, add.size() * 4), "graph tokens");
        chk(hipMemcpyAsync(dadd, add.data(), add.size() * 4, hipMemcpyHostToDevice, f.stream), "graph H2D");
        const std::vector<int32_t> tail = {10, 20, 30, 40, 10, 20, 30, 40};
        int32_t* dtail = nullptr;
        chk(hipMalloc(&dtail, tail.size() * 4), "graph tail");
        chk(hipMemcpyAsync(dtail, tail.data(), tail.size() * 4, hipMemcpyHostToDevice, f.stream), "graph tail H2D");
        chk(hipStreamSynchronize(f.stream), "graph setup sync");

        hipGraph_t graph = nullptr;
        chk(hipStreamBeginCapture(f.stream, hipStreamCaptureModeGlobal), "begin capture");
        suffix_gpu_build(f.plan, f.buf, dadd, nullptr, (int) add.size(), f.stream);
        suffix_gpu_probe(f.plan, f.buf, dtail, nullptr, (int) tail.size(), nullptr, 0, f.stream);
        chk(hipStreamEndCapture(f.stream, &graph), "end capture");
        hipGraphExec_t exec = nullptr;
        chk(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        const std::vector<int32_t> want = {50, 60, 70, 80};
        for (int r = 0; r < 2; ++r) {
            chk(hipGraphLaunch(exec, f.stream), "graph launch");
            chk(hipStreamSynchronize(f.stream), "graph sync");
            int32_t hres[2] = {0, 0};
            chk(hipMemcpy(hres, f.buf.result, 8, hipMemcpyDeviceToHost), "graph result");
            std::vector<int32_t> d((size_t) hres[1]);
            if (!d.empty()) chk(hipMemcpy(d.data(), f.buf.out, d.size() * 4, hipMemcpyDeviceToHost), "graph out");
            char name[32];
            std::snprintf(name, sizeof name, "graph-replay-%d", r);
            ok &= expect(name, hres[0] == 8 && d == want, hres[0], (int) d.size(), 8, want);
        }
        hipGraphDestroy(graph);
        hipGraphExecDestroy(exec);
        hipFree(dadd); hipFree(dtail);
    }

    std::printf("[suffix-gpu-gfx906] %s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
