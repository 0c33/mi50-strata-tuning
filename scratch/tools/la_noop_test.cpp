#include "strata/kernels/loop_adapter.hpp"
#include <cstdio>
#include <string>
int main() {
    std::string e;
    bool ok = true;
    ok &= strata::kernels::fn_adapter_lora(20, 1, 2, "layer.linear_attn.in_proj_qkv",
                                           nullptr, nullptr, 2560, 10240, 1, nullptr, e);
    ok &= strata::kernels::fn_adapter_entry_norms(nullptr, nullptr, nullptr, nullptr, 1, nullptr, e);
    ok &= strata::kernels::fn_adapter_workspace_entry(nullptr, nullptr, nullptr, nullptr, 1, 1, 2, nullptr, e);
    ok &= strata::kernels::fn_adapter_mixer_norm(nullptr, nullptr, 20, 1, nullptr, e);
    ok &= strata::kernels::fn_adapter_cross_pass_mixer(nullptr, nullptr, nullptr, 20, 1, 1, 2, nullptr, e);
    ok &= strata::kernels::fn_adapter_loopcd(nullptr, nullptr, nullptr, 1, 1, nullptr, e);
    std::printf("no-op default path: %s (err='%s')\n", ok ? "PASS" : "FAIL", e.c_str());
    return ok ? 0 : 1;
}
