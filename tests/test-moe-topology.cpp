#include "../src/llama-arch.h"
#include "../src/llama-model.h"
#include "../src/models/models.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <chrono>
#include <vector>

namespace {

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void write_file(const std::filesystem::path & path, const std::string & contents) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(contents.data(), (std::streamsize) contents.size());
    require(stream.good(), "failed to write test fixture");
}

std::string manifest_json() {
    std::string entries;
    for (int layer = 1; layer <= 3; ++layer) {
        const char * families[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        for (int family = 0; family < 3; ++family) {
            if (!entries.empty()) {
                entries += ",";
            }
            entries += "{"
                "\"layer\":" + std::to_string(layer) + ","
                "\"tensor_family\":\"" + families[family] + "\","
                "\"tensor_name\":\"blk." + std::to_string(layer) + "." + families[family] + ".weight\","
                "\"quant_type\":\"F32\","
                "\"repacked_file\":\"layer_" + std::to_string(layer) + ".bin\","
                "\"repacked_offset\":" + std::to_string(family * 4) + ","
                "\"exact_byte_length\":8,"
                "\"bytes_per_expert\":4,"
                "\"expert_stride\":12,"
                "\"expert_count\":2"
                "}";
        }
    }
    return "{"
        "\"schema_version\":1,"
        "\"experts_kind\":\"omni_moe_gguf\","
        "\"layout\":\"layer_major_expert\","
        "\"model\":{\"expert_count\":2,\"expert_used_count\":1},"
        "\"entries\":[" + entries + "]"
        "}";
}

} // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() /
        ("moeshift-moe-topology-test-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code error;
    require(std::filesystem::create_directory(root, error) && !error,
            "failed to create unique test fixture directory");

    for (int layer = 1; layer <= 3; ++layer) {
        write_file(root / ("layer_" + std::to_string(layer) + ".bin"), std::string(24, '\0'));
    }
    write_file(root / "manifest.json", manifest_json());

    try {
        llama_model_params params = llama_model_default_params();
        const std::string manifest = (root / "manifest.json").string();
        params.moe_experts_path = manifest.c_str();
        params.moe_slot_bank = 16;

        llama_model_minicpm5_moe model(params);
        model.arch = LLM_ARCH_MINICPM5_MOE;
        model.hparams.n_layer = 4;
        model.hparams.n_layer_dense_lead = 1;
        model.hparams.n_expert = 2;
        model.hparams.n_expert_used = 1;

        require(model.moe_experts_layer_count() == 3, "manifest should contribute three MoE layers");
        require(model.moe_physical_layer(0) == 1, "first MoE slot should map to physical layer 1");
        require(model.moe_physical_layer(2) == 3, "last MoE slot should map to physical layer 3");

        model.slot_layers.resize(3);
        require(&model.moe_slot_layers() == &model.slot_layers, "MiniCPM5 should expose its routed-layer list");
        require(model.moe_slot_layers().size() == 3, "MiniCPM5 should expose three routed slots");

        set_env("LLAMA_MOE_DECODE_WINDOW", "8");
        set_env("LLAMA_MOE_LAYER_WINDOWS", "0:12,1:2,2:20,3:99");
        const std::vector<int32_t> windows = model.moe_layer_windows();
        require(windows == std::vector<int32_t>({ 12, 2, 20 }), "overrides should use compact MoE slot indices");
        require(model.moe_layer_windows_total() == 34, "window total should sum the overridden values");
        set_env("LLAMA_MOE_LAYER_WINDOWS", "0:2048");
        require(model.moe_layer_windows() == std::vector<int32_t>({ 1024, 8, 8 }),
                "per-layer windows should be capped at the Metal tensor limit");
        set_env("LLAMA_MOE_DECODE_WINDOW", nullptr);
        set_env("LLAMA_MOE_LAYER_WINDOWS", nullptr);
        require(model.moe_layer_windows() == std::vector<int32_t>({ 0, 0, 0 }), "disabled windows should stay zero");

        set_env("LLAMA_MOE_DECODE_WINDOW", "auto");
        require(model.moe_layer_windows() == std::vector<int32_t>({ 5, 5, 5 }), "auto window should divide by MoE layers");
        set_env("LLAMA_MOE_DECODE_WINDOW", nullptr);

        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "0");
        require(model.moe_prefetch_slots() == 0, "prefetch depth 0 should disable reserved slots");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "16");
        require(model.moe_prefetch_slots() == 16, "prefetch depth 16 should be accepted");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "17");
        require(model.moe_prefetch_slots() == 8, "prefetch depth 17 should use runtime default");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "-1");
        require(model.moe_prefetch_slots() == 8, "negative prefetch depth should use runtime default");
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH", nullptr);
        set_env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", nullptr);

        // Existing topologies keep their identity mapping and slot-layer list.
        llama_model_params plain_params = llama_model_default_params();
        {
            llama_model_qwen4exp qwen(plain_params);
            qwen.arch = LLM_ARCH_QWEN4EXP;
            qwen.layers.resize(5);
            require(qwen.moe_physical_layer(2) == 2, "Qwen4 should keep physical layer indices");
            require(&qwen.moe_slot_layers() == &qwen.layers, "Qwen4 should expose its model layers");
        }
        {
            llama_model_qwen35moe qwen(plain_params);
            qwen.arch = LLM_ARCH_QWEN35MOE;
            qwen.layers.resize(5);
            require(qwen.moe_physical_layer(2) == 2, "Qwen35 should keep physical layer indices");
            require(&qwen.moe_slot_layers() == &qwen.layers, "Qwen35 should expose its model layers");
        }
        {
            llama_model_inkling2_loop inkling(plain_params);
            inkling.arch = LLM_ARCH_INKLING2_LOOP;
            inkling.slot_layers.resize(4);
            require(&inkling.moe_slot_layers() == &inkling.slot_layers, "Inkling should expose its visit layers");
        }
    } catch (...) {
        std::filesystem::remove_all(root, error);
        throw;
    }

    std::filesystem::remove_all(root, error);
    return 0;
}
