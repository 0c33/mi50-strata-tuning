// loop_adapter_test.cpp - host-only CLI check for strata::core::LoopAdapter.
//
// Loads the real trained adapter and verifies:
//   * ckpt_final.json loop_config values
//   * tensor count, byte count and a checksum over the whole data section
//   * first/last tensor values, both by name order and by data-offset order
//   * typed accessors (entry, mixer, LoRA A/B/pass_delta, coda, bridges)
//   * the single host->device allocation path (HostDeviceOps, no GPU needed)
//
// Compile (no GPU, no torch/numpy, no build-system changes):
//   g++ -std=c++17 -O2 -I/root/gfx-build/portfolio/mi50-strata/include \
//       /root/gfx-build/strata-scratch/tools/loop_adapter_test.cpp \
//       /root/gfx-build/portfolio/mi50-strata/src/core/loop_adapter.cpp \
//       -o /root/gfx-build/strata-scratch/tools/loop_adapter_test
// Run:
//   /root/gfx-build/strata-scratch/tools/loop_adapter_test [ckpt_final.safetensors] [ckpt_final.json]
#include "strata/core/loop_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& label) {
    if (ok) {
        std::cout << "ok   " << label << '\n';
    } else {
        ++g_failures;
        std::cout << "FAIL " << label << '\n';
    }
}

bool close_enough(float a, float b) {
    return std::fabs(a - b) <= 1e-6f * std::fmax(1.0f, std::fabs(b));
}

void check_values(const float* got, const float* expected, size_t n, const std::string& label) {
    if (!got) {
        check(false, label + " (null view)");
        return;
    }
    bool ok = true;
    for (size_t i = 0; i < n; ++i) ok = ok && close_enough(got[i], expected[i]);
    check(ok, label);
    if (!ok) {
        std::cout << "       got: ";
        for (size_t i = 0; i < n; ++i) std::cout << got[i] << ' ';
        std::cout << "\n       exp: ";
        for (size_t i = 0; i < n; ++i) std::cout << expected[i] << ' ';
        std::cout << '\n';
    }
}

constexpr const char* kDefaultSafetensors =
    "/root/gfx-build/strata-scratch/models/looped-flashnext/ckpt_final.safetensors";
constexpr const char* kDefaultConfig =
    "/root/gfx-build/strata-scratch/models/looped-flashnext/ckpt_final.json";

// Reference values below were extracted from ckpt_final.safetensors (F32, little-endian).
// First/last by tensor NAME (sorted order, which is also the header order).
constexpr float kFirstByName[] = {0.00928710587322712f, 0.020525837317109108f,
                                  -0.016362972557544708f, -0.007886786013841629f};
constexpr float kFirstByNameEnd[] = {-0.015800101682543755f, 0.005671304650604725f,
                                     -0.011290562339127064f, -0.004050040151923895f};
constexpr float kLastByName[] = {0.9890276789665222f, 0.9902864694595337f,
                                 0.9919867515563965f, 1.0054525136947632f};
constexpr float kLastByNameEnd[] = {0.9899246692657471f, 0.9969721436500549f,
                                    1.0004814863204956f, 0.9815540313720703f};
// First/last by DATA OFFSET.
constexpr float kFirstByOffset[] = {-0.0010808033403009176f, 0.01815837435424328f,
                                    0.015184846706688404f, 0.015947729349136353f};
constexpr float kFirstByOffsetEnd[] = {-0.00795824360102415f, 0.013186359778046608f,
                                       0.006686472799628973f, 0.04927686229348183f};
constexpr float kLastByOffset[] = {0.006879366934299469f, 0.005787751637399197f,
                                   0.008114914409816265f, 0.00909622572362423f};
constexpr float kLastByOffsetEnd[] = {7.106742123141885e-05f, -0.0010000900365412235f,
                                      -0.000242169204284437f, -0.002991200890392065f};

template <size_t N>
void check_ends(const strata::core::TensorView* v, const float (&first)[N], const float (&last)[N],
                const std::string& label) {
    if (!v) {
        check(false, label + " (tensor not found)");
        return;
    }
    check_values(v->f32(), first, N, label + " first " + std::to_string(N));
    check_values(v->f32() + v->numel - N, last, N, label + " last " + std::to_string(N));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string st_path = argc > 1 ? argv[1] : kDefaultSafetensors;
    const std::string cfg_path = argc > 2 ? argv[2] : kDefaultConfig;
    using strata::core::LoopAdapter;
    using strata::core::LoopConfig;

    std::cout << "loop_adapter_test\n  safetensors: " << st_path << "\n  config:      " << cfg_path << "\n";

    // 1. Config can be parsed on its own.
    LoopConfig cfg;
    std::string err;
    check(LoopAdapter::parse_loop_config(cfg_path, &cfg, &err), "parse loop_config" + (err.empty() ? "" : ": " + err));
    check(cfg.core_start == 16 && cfg.core_end == 32 && cfg.max_passes == 8,
          "loop_config core 16..32 / max_passes 8");
    check(cfg.mixer_rank == 128 && cfg.entry_rank == 128 && cfg.lora_rank == 16,
          "loop_config ranks 128/128/16");
    check(cfg.num_passes == 4 && cfg.coda_lora_layers == 8 && cfg.dflash_tap_layers.size() == 5,
          "loop_config optional fields");

    // 2. Load the real file (prints the loader summary).
    LoopAdapter adapter;
    const bool loaded = adapter.load(st_path, cfg_path, &err);
    if (!loaded) {
        std::cout << "FAIL load: " << err << '\n';
        return 1;
    }
    check(adapter.loaded(), "adapter loaded");
    const auto& r = adapter.report();
    check(r.tensor_count == LoopAdapter::kExpectedTensors && r.tensor_count == 863,
          "tensor count 863");
    check(r.data_bytes == 280891904u && adapter.host_bytes() == r.data_bytes,
          "data bytes 280891904 in one host vector");
    check(r.data_fnv1a64 == 0xa001aed9d01da9a3ULL, "whole-blob FNV1a64 0xa001aed9d01da9a3");
    check(r.entry_tensors == 10 && r.core_tensors == 704 && r.coda_tensors == 140 &&
              r.bridge_tensors == 9,
          "group tensor counts 10/704/140/9");
    check(r.core_steps == 16 && r.coda_layers == 8 && r.bridge_layers == 3 && r.pass_rows == 7,
          "group sizes 16/8/3, pass rows 7");
    check(r.core_start == 16 && r.core_end == 32 && r.max_passes == 8 && r.mixer_rank == 128 &&
              r.entry_rank == 128 && r.lora_rank == 16,
          "summary echoes loop_config");

    // 3. First/last tensor values.  By name (the header's first/last key) ...
    check(r.first_name == "coda.0.linear_attn.in_proj_a.lora_a" &&
              r.last_name == "workspace_entry.norm_s.weight",
          "first/last tensor names");
    check_ends(adapter.find(r.first_name), kFirstByName, kFirstByNameEnd, "first by name");
    check_ends(adapter.find(r.last_name), kLastByName, kLastByNameEnd, "last by name");
    // ... and by data offset (the vector's first/last element).
    const auto& tensors = adapter.tensors();
    check(!tensors.empty() && tensors.front().offset_bytes == 0 &&
              tensors.back().offset_bytes + tensors.back().bytes == r.data_bytes,
          "blob covers the data section end to end");
    check_ends(&tensors.front(), kFirstByOffset, kFirstByOffsetEnd, "first by offset");
    check_ends(&tensors.back(), kLastByOffset, kLastByOffsetEnd, "last by offset");

    // 4. Typed accessors and shape/rank consistency.
    const auto entry = adapter.entry();
    check(entry.entry_a && entry.entry_b && entry.norm_a && entry.norm_s, "entry group present");
    check(entry.entry_a && entry.entry_a->dim(0) == cfg.entry_rank && entry.entry_a->dim(1) == 20480 &&
              entry.entry_b && entry.entry_b->dim(1) == cfg.entry_rank,
          "entry shapes match entry_rank");
    const auto mix0 = adapter.mixer(0);
    check(mix0 && mix0.mix_a && mix0.mix_b && mix0.delta_kappa && mix0.gamma,
          "core step 0 mixer present");
    check(mix0.mix_a && mix0.mix_a->dim(0) == cfg.mixer_rank && mix0.mix_b &&
              mix0.mix_b->dim(1) == cfg.mixer_rank,
          "mixer shapes match mixer_rank");
    check(adapter.mixer(15).mix_a != nullptr && adapter.mixer(16).mix_a == nullptr,
          "mixer bounds (0..15)");
    const auto l0 = adapter.lora(0, "layer.linear_attn.in_proj_a");
    check(l0.has_a() && l0.has_b() && l0.has_pass() && l0.has_rem(),
          "core LoRA A/B/pass_delta/rem_delta");
    check(l0.lora_a && l0.lora_a->dim(0) == cfg.lora_rank && l0.lora_b &&
              l0.lora_b->dim(1) == cfg.lora_rank && l0.pass_delta &&
              l0.pass_delta->dim(0) == size_t(cfg.max_passes - 1),
          "LoRA shapes match lora_rank and max_passes");
    const auto l3 = adapter.lora(3, "layer.self_attn.q_proj");
    check(l3.has_a() && l3.has_b() && l3.has_pass(), "self_attn LoRA on step 3");
    check(adapter.core_modules(0).size() == 9 && adapter.core_modules(3).size() == 8,
          "core module enumeration (9 linear_attn / 8 self_attn)");
    const auto c0 = adapter.coda_module(0, "mlp.gate");
    check(c0.has_a() && c0.has_b() && !c0.has_rem(), "coda LoRA has no rem_delta");
    check(adapter.coda_modules(0).size() == 9 && adapter.coda_modules(3).size() == 8,
          "coda module enumeration");
    const auto b35 = adapter.bridge(35);
    check(b35 && b35.norm && b35.proj_a && b35.proj_b && b35.proj_a->dim(0) == 64 &&
              b35.proj_b->dim(1) == 64,
          "dflash bridge layer 35 shapes");
    check(adapter.bridge_layers() == std::vector<int>({25, 35, 45}), "bridge layers 25/35/45");
    const float* row = LoopAdapter::pass_row(l0.pass_delta, 0);
    check(row == l0.pass_delta->f32() && LoopAdapter::pass_row(l0.pass_delta, 7) == nullptr,
          "pass_row bounds");

    // 5. One host -> device allocation, no GPU required.
    strata::core::HostDeviceOps ops;
    std::string upload_err;
    check(adapter.upload(ops, &upload_err), "upload to one allocation" +
                                                (upload_err.empty() ? "" : ": " + upload_err));
    check(adapter.on_device() && adapter.device().bytes == adapter.host_bytes() &&
              adapter.device().bytes == 280891904u,
          "device allocation covers whole blob");
    const auto* dev_first = adapter.device_as<float>(*adapter.find(r.first_name));
    const auto* dev_last = adapter.device_as<float>(*adapter.find(r.last_name));
    check_values(dev_first, kFirstByName, 4, "device copy first tensor");
    {
        const auto* lv = adapter.find(r.last_name);
        const float* dev_last_end = dev_last + (lv->numel - 4);
        check_values(dev_last, kLastByName, 4, "device copy last tensor start");
        check_values(dev_last_end, kLastByNameEnd, 4, "device copy last tensor end");
    }
    check(adapter.release_device(&upload_err) && !adapter.on_device(), "release device allocation");

    std::cout << (g_failures == 0 ? "PASS all loop_adapter checks\n"
                                  : "FAIL " + std::to_string(g_failures) + " check(s)\n");
    return g_failures == 0 ? 0 : 1;
}
