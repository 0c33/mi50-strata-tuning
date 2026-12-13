// loop_adapter_parity.hip.cpp - gfx906 parity check for the opt-in trained loop-adapter device math.
//
// Header under test:
//   portfolio/mi50-strata/engine/src/kernels/cuda/loop_adapter_gfx906.hip.h
// Loader under test:
//   portfolio/mi50-strata/src/core/loop_adapter.{hpp,cpp} (real ckpt_final.safetensors)
//
// Build (inside the lab container, ROCm 7.14; compiling needs no GPU). Do NOT add -ffast-math:
// the kernels' fp32 reduction order is part of what is being checked.
//   hipcc -O3 --offload-arch=gfx906 -std=c++17 -I/strata/include \
//         -I/strata/engine/src/kernels/cuda \
//         /work/tools/loop_adapter_parity.hip.cpp \
//         /strata/src/core/loop_adapter.cpp -o /work/tools/loop_adapter_parity
// (host paths: /root/gfx-build/portfolio/mi50-strata and /root/gfx-build/strata-scratch)
//
// Run (GPU ONLY via the broker):
//   gpurun -p strata -g 1 -t 600 -- /work/tools/loop_adapter_parity
//
// What is checked (all against a double-precision CPU reference):
//   1. launch_entry_norms()      grouped RMS + rms output
//   2. launch_workspace_entry()  entry_a/entry_b + state/mix gates, real checkpoint tensors
//   3. launch_mixer_norm() + launch_cross_pass_mixer()   real mixer tensors
//   4. launch_lora_rank16()      real core-step LoRA A/B/pass/rem tensors
//   5. launch_loopcd()           extrapolation + RMS match
//   6. bypass/active identity paths are bit-exact
//
// No repository file is modified by this program. Nothing is committed or deployed.
#include <hip/hip_runtime.h>

#include "loop_adapter_gfx906.hip.h"
#include "strata/core/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace lad = strata::kernels::gfx906::loop_adapter;
using strata::core::LoopAdapter;

namespace {

int failures = 0;

void report(const char* name, const float* got, const double* ref, size_t n, double tol) {
    double max_abs = 0.0, max_rel = 0.0, se = 0.0, sr = 0.0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], d = std::fabs(g - ref[i]);
        finite = finite && std::isfinite(g);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(ref[i])));
        se += d * d;
        sr += ref[i] * ref[i];
    }
    const double rms_rel = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
    const bool ok = finite && rms_rel <= tol && max_rel <= 20.0 * tol;
    if (!ok) ++failures;
    std::printf("%-28s %s  n=%zu max_abs=%.3g max_rel=%.3g rel_rms=%.3g (tol=%.1g)\n",
                name, ok ? "PASS" : "FAIL", n, max_abs, max_rel, rms_rel, tol);
}

void report_exact(const char* name, const float* got, const float* ref, size_t n) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i) ok = ok && got[i] == ref[i];
    if (!ok) ++failures;
    std::printf("%-28s %s  n=%zu (bit-exact)\n", name, ok ? "PASS" : "FAIL", n);
}

// Deterministic input generator (no rand(), reproducible across runs).
float lcg_value(uint64_t* state) {
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = (uint32_t) (*state >> 33);
    return ((float) (int32_t) u / 2147483648.0f) * 0.37f;
}

struct HipOps final : strata::core::DeviceOps {
    bool alloc(size_t bytes, void** out, std::string* err) override {
        if (hipMalloc(out, bytes) != hipSuccess) { *err = "hipMalloc failed"; return false; }
        return true;
    }
    bool copy_h2d(void* dst, const void* src, size_t bytes, std::string* err) override {
        if (hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
            *err = "hipMemcpy H2D failed"; return false;
        }
        return true;
    }
    bool free(void* p, std::string* err) override {
        if (hipFree(p) != hipSuccess) { *err = "hipFree failed"; return false; }
        return true;
    }
};

template <typename T>
std::vector<T> d2h(const void* d, size_t count) {
    std::vector<T> v(count);
    if (hipMemcpy(v.data(), d, count * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess)
        std::fprintf(stderr, "WARN: D2H copy failed\n");
    return v;
}

void check_hip(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error after %s: %s\n", what, hipGetErrorString(e));
        ++failures;
    }
}

// The GPU broker mounts the scratch tree at /scratch; direct host runs use the /root/gfx-build path.
std::string existing_or(const std::string& in_container, const std::string& on_host) {
    std::ifstream f(in_container, std::ios::binary);
    return f.good() ? in_container : on_host;
}
const std::string default_safetensors = existing_or(
    "/scratch/models/looped-flashnext/ckpt_final.safetensors",
    "/root/gfx-build/strata-scratch/models/looped-flashnext/ckpt_final.safetensors");
const std::string default_config = existing_or(
    "/scratch/models/looped-flashnext/ckpt_final.json",
    "/root/gfx-build/strata-scratch/models/looped-flashnext/ckpt_final.json");

// ---- CPU references -------------------------------------------------------------------------
// Grouped RMS: per (token, stream) row of `hidden` values, weight indexed by stream.
void ref_grouped_rms(const std::vector<float>& x, const float* weight, std::vector<float>& y,
                     std::vector<float>& rms, int n_tokens, int hidden, int hc_count, float eps) {
    const int group = hidden * hc_count;
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < hc_count; ++s) {
            double sum = 0.0;
            const size_t base = (size_t) t * group + (size_t) s * hidden;
            for (int i = 0; i < hidden; ++i) { const double v = x[base + i]; sum += v * v; }
            const double root = std::sqrt(sum / hidden + eps);
            rms[(size_t) t * hc_count + s] = (float) root;
            for (int i = 0; i < hidden; ++i)
                y[base + i] = (float) (x[base + i] / root * (weight ? weight[(size_t) s * hidden + i] : 1.0));
        }
    }
}

// A [R,K], u [K] -> h [R], with optional rank gates (pi,ri rows of R).
std::vector<double> ref_project(const float* a, const std::vector<float>& u, int R, int K,
                                const float* rank_gate, int pi, int ri,
                                const float* rem_gate = nullptr) {
    std::vector<double> h(R, 0.0);
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += (double) u[k] * (double) a[(size_t) r * K + k];
        double g = 1.0;
        if (rank_gate) g += rank_gate[(size_t) pi * R + r];
        if (rem_gate)  g += rem_gate[(size_t) ri * R + r];
        h[r] = acc * g;
    }
    return h;
}

double ref_dot(const float* brow, const std::vector<double>& h, int R) {
    double acc = 0.0;
    for (int r = 0; r < R; ++r) acc += (double) brow[r] * h[r];
    return acc;
}

int slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots > 0 ? n_slots - 1 : 0;
    if (max_slot >= 0 && max_slot < cap) cap = max_slot;
    if (cap < 0) cap = 0;
    return idx < 0 ? 0 : (idx > cap ? cap : idx);
}

double gate(const float* base, const float* pass_v, const float* rem_v, int i, int stride, int pi, int ri) {
    double v = base ? base[i] : 0.0;
    if (pass_v) v += pass_v[(size_t) pi * stride + i];
    if (rem_v) v += rem_v[(size_t) ri * stride + i];
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string st = argc > 1 ? argv[1] : default_safetensors;
    const std::string cfg = argc > 2 ? argv[2] : default_config;

    int dev = 0;
    if (hipGetDeviceCount(&dev) != hipSuccess || dev < 1) {
        std::fprintf(stderr, "no HIP device\n");
        return 2;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 2;

    LoopAdapter adapter;
    std::string err;
    strata::core::LoadOptions opts;
    opts.print_summary = false;
    if (!adapter.load(st, cfg, &err, opts)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 2;
    }
    std::printf("loaded %zu tensors, %zu bytes, FNV1a64 0x%016llx, config core %d..%d max_passes %d\n",
                adapter.report().tensor_count, adapter.report().data_bytes,
                (unsigned long long) adapter.report().data_fnv1a64,
                adapter.config().core_start, adapter.config().core_end, adapter.config().max_passes);
    HipOps ops;
    if (!adapter.upload(ops, &err)) { std::fprintf(stderr, "upload failed: %s\n", err.c_str()); return 2; }

    const int hidden = lad::kHidden, hc = lad::kHcCount, hch = lad::kHcHidden;
    const int n_tokens = 2;
    const float eps = 1e-6f;
    const int n_slots = (int) adapter.config().max_passes - 1;   // 7
    const int max_slot = n_slots - 1;
    const int p_idx = 1, rem_idx = 1;
    const int pi = slot(p_idx, n_slots, max_slot), ri = slot(rem_idx, n_slots, max_slot);
    uint64_t seed = 0x123456789abcdefULL;

    // Host inputs.
    std::vector<float> prev((size_t) n_tokens * hch), anchor((size_t) n_tokens * hch);
    std::vector<float> xin((size_t) n_tokens * hch), mprev((size_t) n_tokens * hch);
    std::vector<float> mf((size_t) n_tokens * hch), ref((size_t) n_tokens * hch);
    for (size_t i = 0; i < prev.size(); ++i) prev[i] = lcg_value(&seed);
    for (size_t i = 0; i < anchor.size(); ++i) anchor[i] = lcg_value(&seed);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = lcg_value(&seed);
    for (size_t i = 0; i < mprev.size(); ++i) mprev[i] = lcg_value(&seed);
    for (size_t i = 0; i < mf.size(); ++i) mf[i] = lcg_value(&seed);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = lcg_value(&seed);

    // Device scratch. All caller-owned; the header never allocates.
    void *d_prev = nullptr, *d_anchor = nullptr, *d_x = nullptr, *d_mprev = nullptr;
    void *d_mf = nullptr, *d_ref = nullptr, *d_cat = nullptr, *d_rms = nullptr, *d_u = nullptr;
    void *d_entry_out = nullptr, *d_mix_out = nullptr, *d_lora_out = nullptr, *d_cd_out = nullptr;
    auto dev_alloc = [&](void** p, size_t bytes) {
        if (hipMalloc(p, bytes) != hipSuccess) { std::fprintf(stderr, "scratch hipMalloc failed\n"); std::exit(2); }
    };
    const size_t hbytes = prev.size() * sizeof(float);
    dev_alloc(&d_prev, hbytes); dev_alloc(&d_anchor, hbytes); dev_alloc(&d_x, hbytes);
    dev_alloc(&d_mprev, hbytes); dev_alloc(&d_mf, hbytes); dev_alloc(&d_ref, hbytes);
    dev_alloc(&d_cat, (size_t) n_tokens * lad::kCatElems * sizeof(float));
    dev_alloc(&d_rms, (size_t) n_tokens * hc * sizeof(float));
    dev_alloc(&d_u, hbytes);
    dev_alloc(&d_entry_out, hbytes); dev_alloc(&d_mix_out, hbytes);
    dev_alloc(&d_cd_out, hbytes);
    hipMemcpy(d_prev, prev.data(), hbytes, hipMemcpyHostToDevice);
    hipMemcpy(d_anchor, anchor.data(), hbytes, hipMemcpyHostToDevice);
    hipMemcpy(d_x, xin.data(), hbytes, hipMemcpyHostToDevice);
    hipMemcpy(d_mprev, mprev.data(), hbytes, hipMemcpyHostToDevice);
    hipMemcpy(d_mf, mf.data(), hbytes, hipMemcpyHostToDevice);
    hipMemcpy(d_ref, ref.data(), hbytes, hipMemcpyHostToDevice);

    // Device pointers to the real adapter tensors (one allocation, checked offsets).
    auto dev_tensor = [&](const strata::core::TensorView* v, const char* what) -> const float* {
        const float* p = v ? adapter.device_as<float>(*v) : nullptr;
        if (!p) { std::fprintf(stderr, "missing/null adapter tensor: %s\n", what); std::exit(2); }
        return p;
    };
    const auto E = adapter.entry();
    const float* entry_a = dev_tensor(E.entry_a, "workspace_entry.entry_a");
    const float* entry_b = dev_tensor(E.entry_b, "workspace_entry.entry_b");
    const float* gs_base = dev_tensor(E.g_state_base, "g_state_base");
    const float* gm_base = dev_tensor(E.g_mix_base, "g_mix_base");
    const float* gs_pass = dev_tensor(E.g_state_pass, "g_state_pass");
    const float* gs_rem  = dev_tensor(E.g_state_rem, "g_state_rem");
    const float* gm_pass = dev_tensor(E.g_mix_pass, "g_mix_pass");
    const float* gm_rem  = dev_tensor(E.g_mix_rem, "g_mix_rem");
    const float* norm_s  = dev_tensor(E.norm_s, "norm_s.weight");
    const float* norm_a  = dev_tensor(E.norm_a, "norm_a.weight");
    const auto M = adapter.mixer(0);
    const float* mix_a = dev_tensor(M.mix_a, "core_steps.0.mixer.mix_a");
    const float* mix_b = dev_tensor(M.mix_b, "core_steps.0.mixer.mix_b");
    const float* gamma = dev_tensor(M.gamma, "gamma");
    const float* dk = dev_tensor(M.delta_kappa, "delta_kappa");
    const float* gamma_pass = dev_tensor(M.gamma_pass, "gamma_pass");
    const float* gamma_rem = dev_tensor(M.gamma_rem, "gamma_rem");
    const float* dk_pass = dev_tensor(M.dkappa_pass, "dkappa_pass");
    const float* dk_rem = dev_tensor(M.dkappa_rem, "dkappa_rem");
    const float* norm_m = dev_tensor(M.norm_weight, "mixer.norm.weight");

    // --------------------------------------------------------------- 1. grouped RMS
    std::vector<float> ref_cat((size_t) n_tokens * lad::kCatElems), ref_rms((size_t) n_tokens * hc);
    {
        std::vector<float> rprev((size_t) n_tokens * hch), ranchor((size_t) n_tokens * hch);
        ref_grouped_rms(prev, norm_s, rprev, ref_rms, n_tokens, hidden, hc, eps);
        ref_grouped_rms(anchor, norm_a, ranchor, ref_rms, n_tokens, hidden, hc, eps);
        for (int t = 0; t < n_tokens; ++t) {
            std::memcpy(ref_cat.data() + (size_t) t * lad::kCatElems, rprev.data() + (size_t) t * hch, hch * 4);
            std::memcpy(ref_cat.data() + (size_t) t * lad::kCatElems + hch, ranchor.data() + (size_t) t * hch, hch * 4);
        }
        if (!lad::launch_entry_norms<float>((const float*) d_prev, (const float*) d_anchor,
                                            (float*) d_cat, (float*) d_rms, norm_s, norm_a,
                                            n_tokens, hidden, hc, eps, stream)) {
            std::fprintf(stderr, "launch_entry_norms rejected inputs\n"); return 2;
        }
        check_hip("entry_norms");
        auto got_cat = d2h<float>(d_cat, ref_cat.size());
        auto got_rms = d2h<float>(d_rms, ref_rms.size());
        std::vector<double> rcat(ref_cat.begin(), ref_cat.end()), rms(ref_rms.begin(), ref_rms.end());
        report("entry_norms/cat", got_cat.data(), rcat.data(), rcat.size(), 2e-5);
        report("entry_norms/rms", got_rms.data(), rms.data(), rms.size(), 2e-5);
    }

    // --------------------------------------------------------------- 2. workspace entry
    {
        if (!lad::launch_workspace_entry<float>((const float*) d_anchor, (const float*) d_cat, (const float*) d_rms,
                                                entry_a, entry_b, gs_base, gm_base, gs_pass, gs_rem, gm_pass, gm_rem,
                                                (float*) d_entry_out, n_tokens, hidden, hc,
                                                n_slots, max_slot, p_idx, rem_idx, true, false, stream)) {
            std::fprintf(stderr, "launch_workspace_entry rejected inputs\n"); return 2;
        }
        check_hip("workspace_entry");
        std::vector<double> ref((size_t) n_tokens * hch);
        const size_t K = (size_t) lad::kCatElems;
        for (int t = 0; t < n_tokens; ++t) {
            const std::vector<float> cat(ref_cat.begin() + (size_t) t * K, ref_cat.begin() + (size_t) t * K + K);
            const auto h = ref_project(entry_a, cat, lad::kEntryRank, (int) K, nullptr, 0, 0);
            for (int i = 0; i < hch; ++i) {
                const int s = i / hidden, inner = i - s * hidden;
                const double a = anchor[(size_t) t * hch + i];
                const double s_hat = cat[(size_t) s * hidden + inner] * ref_rms[(size_t) t * hc + s];
                const double delta = ref_dot(entry_b + (size_t) i * lad::kEntryRank, h, lad::kEntryRank);
                const double g_s = gate(gs_base, gs_pass, gs_rem, i, hch, pi, ri);
                const double g_m = gate(gm_base, gm_pass, gm_rem, i, hch, pi, ri);
                ref[(size_t) t * hch + i] = a + std::tanh(g_s) * (s_hat - a) + g_m * delta;
            }
        }
        auto got = d2h<float>(d_entry_out, ref.size());
        report("workspace_entry", got.data(), ref.data(), ref.size(), 3e-4);
        // Identity: bypass must copy the anchor bit-for-bit.
        if (!lad::launch_workspace_entry<float>((const float*) d_anchor, (const float*) d_cat, (const float*) d_rms,
                                                entry_a, entry_b, gs_base, gm_base, gs_pass, gs_rem, gm_pass, gm_rem,
                                                (float*) d_entry_out, n_tokens, hidden, hc,
                                                n_slots, max_slot, p_idx, rem_idx, true, true, stream)) return 2;
        auto got_id = d2h<float>(d_entry_out, anchor.size());
        report_exact("entry/bypass identity", got_id.data(), anchor.data(), anchor.size());
    }

    // --------------------------------------------------------------- 3. mixer norm + cross-pass mixer
    {
        if (!lad::launch_mixer_norm<float>((const float*) d_mprev, (float*) d_u, norm_m,
                                           n_tokens, hidden, hc, eps, stream)) return 2;
        if (!lad::launch_cross_pass_mixer<float>((const float*) d_x, (const float*) d_u,
                                                 mix_a, mix_b, gamma, dk, gamma_pass, gamma_rem, dk_pass, dk_rem,
                                                 (float*) d_mix_out, n_tokens, hidden, hc,
                                                 n_slots, max_slot, p_idx, rem_idx, true, false, stream)) return 2;
        check_hip("cross_pass_mixer");
        std::vector<float> ref_u((size_t) n_tokens * hch);
        std::vector<float> ignored_rms((size_t) n_tokens * hc);
        ref_grouped_rms(mprev, norm_m, ref_u, ignored_rms, n_tokens, hidden, hc, eps);
        auto got_u = d2h<float>(d_u, ref_u.size());
        std::vector<double> rd(ref_u.begin(), ref_u.end());
        report("mixer_norm", got_u.data(), rd.data(), rd.size(), 2e-5);
        std::vector<double> ref((size_t) n_tokens * hch);
        for (int t = 0; t < n_tokens; ++t) {
            const std::vector<float> u(ref_u.begin() + (size_t) t * hch, ref_u.begin() + (size_t) t * hch + hch);
            const auto h = ref_project(mix_a, u, lad::kMixerRank, hch, nullptr, 0, 0);
            for (int i = 0; i < hch; ++i) {
                const double xi = xin[(size_t) t * hch + i];
                const double delta = ref_dot(mix_b + (size_t) i * lad::kMixerRank, h, lad::kMixerRank);
                const double g = gate(gamma, gamma_pass, gamma_rem, i, hch, pi, ri);
                const double dk_v = gate(dk, dk_pass, dk_rem, i, hch, pi, ri);
                ref[(size_t) t * hch + i] = xi + dk_v * xi + g * delta;
            }
        }
        auto got = d2h<float>(d_mix_out, ref.size());
        report("cross_pass_mixer", got.data(), ref.data(), ref.size(), 3e-4);
        // Identity: bypass must copy x bit-for-bit.
        if (!lad::launch_cross_pass_mixer<float>((const float*) d_x, (const float*) d_u,
                                                 mix_a, mix_b, gamma, dk, gamma_pass, gamma_rem, dk_pass, dk_rem,
                                                 (float*) d_mix_out, n_tokens, hidden, hc,
                                                 n_slots, max_slot, p_idx, rem_idx, true, true, stream)) return 2;
        auto got_id = d2h<float>(d_mix_out, xin.size());
        report_exact("mixer/bypass identity", got_id.data(), xin.data(), xin.size());
    }

    // --------------------------------------------------------------- 4. rank-16 LoRA
    {
        strata::core::LoraTensors L;
        for (const auto& mod : adapter.core_modules(0)) {
            auto l = adapter.lora(0, mod);
            if (l.lora_a && l.lora_b && l.lora_a->rank() == 2 && l.lora_b->rank() == 2 &&
                l.lora_a->dim(0) == lad::kLoraRank && l.lora_b->dim(1) == lad::kLoraRank &&
                l.lora_a->dim(1) > 0 && l.lora_b->dim(0) > 0) { L = l; break; }
        }
        if (!L.lora_a || !L.lora_b) { std::fprintf(stderr, "no usable core LoRA pair\n"); return 2; }
        const int in_dim = (int) L.lora_a->dim(1), out_dim = (int) L.lora_b->dim(0);
        std::printf("lora module: in=%d out=%d scale=2 (alpha 32 / rank 16)\n", in_dim, out_dim);
        const float* a = dev_tensor(L.lora_a, "lora_a");
        const float* b = dev_tensor(L.lora_b, "lora_b");
        const float* pd = L.pass_delta ? adapter.device_as<float>(*L.pass_delta) : nullptr;
        const float* rd = L.rem_delta ? adapter.device_as<float>(*L.rem_delta) : nullptr;
        void* d_lx = nullptr; void* d_lbase = nullptr;
        dev_alloc(&d_lx, (size_t) n_tokens * in_dim * sizeof(float));
        dev_alloc(&d_lbase, (size_t) n_tokens * out_dim * sizeof(float));
        dev_alloc(&d_lora_out, (size_t) n_tokens * out_dim * sizeof(float));
        std::vector<float> lx((size_t) n_tokens * in_dim), lbase((size_t) n_tokens * out_dim);
        for (size_t i = 0; i < lx.size(); ++i) lx[i] = lcg_value(&seed);
        for (size_t i = 0; i < lbase.size(); ++i) lbase[i] = lcg_value(&seed);
        hipMemcpy(d_lx, lx.data(), lx.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(d_lbase, lbase.data(), lbase.size() * 4, hipMemcpyHostToDevice);
        if (!lad::launch_lora_rank16<float>((const float*) d_lx, a, b, pd, rd, (const float*) d_lbase,
                                            (float*) d_lora_out, n_tokens, in_dim, out_dim,
                                            L.pass_delta ? n_slots : 0, max_slot, p_idx, rem_idx,
                                            L.pass_delta != nullptr, true, 2.0f, stream)) return 2;
        check_hip("lora_rank16");
        std::vector<double> ref((size_t) n_tokens * out_dim);
        const float* pd_h = L.pass_delta ? L.pass_delta->host : nullptr;
        const float* rd_h = L.rem_delta ? L.rem_delta->host : nullptr;
        for (int t = 0; t < n_tokens; ++t) {
            const std::vector<float> u(lx.begin() + (size_t) t * in_dim, lx.begin() + (size_t) t * in_dim + in_dim);
            const auto h = ref_project(a, u, lad::kLoraRank, in_dim, pd_h, pi, ri, rd_h);
            // gate = 1 + pass_delta[pi*R+r] + rem_delta[ri*R+r] (the rank-16 LoRA contract).
            for (int o = 0; o < out_dim; ++o)
                ref[(size_t) t * out_dim + o] = lbase[(size_t) t * out_dim + o] +
                                                 2.0 * ref_dot(b + (size_t) o * lad::kLoraRank, h, lad::kLoraRank);
        }
        auto got = d2h<float>(d_lora_out, ref.size());
        report("lora_rank16", got.data(), ref.data(), ref.size(), 3e-4);
        // active=false must copy base_y exactly.
        if (!lad::launch_lora_rank16<float>((const float*) d_lx, a, b, pd, rd, (const float*) d_lbase,
                                            (float*) d_lora_out, n_tokens, in_dim, out_dim,
                                            L.pass_delta ? n_slots : 0, max_slot, p_idx, rem_idx,
                                            L.pass_delta != nullptr, false, 2.0f, stream)) return 2;
        auto got_id = d2h<float>(d_lora_out, lbase.size());
        report_exact("lora/inactive identity", got_id.data(), lbase.data(), lbase.size());
    }

    // --------------------------------------------------------------- 5. LoopCD
    {
        const float omega = 0.15f;
        if (!lad::launch_loopcd<float>((const float*) d_mf, (const float*) d_ref, (float*) d_cd_out,
                                       n_tokens, hch, omega, eps, stream)) return 2;
        check_hip("loopcd");
        std::vector<double> ref_cd((size_t) n_tokens * hch);
        for (int t = 0; t < n_tokens; ++t) {
            double sf = 0.0, se = 0.0;
            std::vector<double> e(hch);
            for (int i = 0; i < hch; ++i) {
                const double f = mf[(size_t) t * hch + i], r = ref[(size_t) t * hch + i];
                e[i] = f + omega * (f - r);
                sf += f * f;
                se += e[i] * e[i];
            }
            const double scale = std::sqrt((sf + (double) hch * eps) / (se + (double) hch * eps));
            for (int i = 0; i < hch; ++i) ref_cd[(size_t) t * hch + i] = e[i] * scale;
        }
        auto got = d2h<float>(d_cd_out, ref_cd.size());
        report("loopcd", got.data(), ref_cd.data(), ref_cd.size(), 2e-5);
    }

    if (hipStreamSynchronize(stream) != hipSuccess) { std::fprintf(stderr, "stream sync failed\n"); return 2; }
    hipStreamDestroy(stream);
    adapter.release_device(&err);
    std::printf("loop_adapter parity: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
