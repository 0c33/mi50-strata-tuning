#include "hy4_b6_draft.hip.h"
#include <cstdio>
int main() {
    hy4::b6::Draft d;
    std::string err;
    if (!d.load("/scratch/models/hy4-dfly2-b6/model.safetensors", 0, err)) {
        std::printf("LOAD FAILED: %s\n", err.c_str()); return 1;
    }
    const char* names[] = {
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.experts.down_proj",
        "model.layers.1.self_attn.q_a_proj.weight",
        "model.mtp_fusion.eh_proj.weight",
        "model.layers.0.mlp.expert_bias"
    };
    for (auto n : names) {
        const __half* hp = d.h(n);
        const float* fp = d.f(n);
        if (!hp && !fp) { std::printf("MISSING %s\n", n); continue; }
        size_t cnt = 0;
        for (int i = 0; i < hy4::b6::kNTensors; ++i)
            if (!std::string(hy4::b6::kTensors[i].name).compare(n)) cnt = hy4::b6::kTensors[i].ne;
        std::printf("%-52s ne=%zu %s=", n, cnt, hp ? "f16" : "f32");
        if (hp) {
            __half ha = hp[0], hb = hp[cnt/2];
            float va = __half2float(ha), vb = __half2float(hb);
            std::printf("%.4f %.4f\n", va, vb);
        } else std::printf("%.4f %.4f\n", fp[0], fp[cnt/2]);
    }
    d.destroy();
    std::printf("OK\n");
    return 0;
}
