#pragma once

#include "../src/llama-model.h"
#include "ggml-cpp.h"
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void write_moe_fixture(const llama_model & model, const gguf_context * metadata,
        const std::filesystem::path & root) {
    namespace fs = std::filesystem;
    using nlohmann::json;
    if (!fs::is_directory(root) || fs::directory_iterator(root) != fs::directory_iterator())
        throw std::runtime_error("MoE fixture root must be an existing empty directory");

    gguf_context_ptr output(gguf_init_empty());
    if (!output) throw std::runtime_error("failed to create fixture GGUF context");
    gguf_set_kv(output.get(), metadata);
    for (const auto & item : model.tensors_by_name) {
        if (gguf_find_tensor(output.get(), item.first.c_str()) < 0) gguf_add_tensor(output.get(), item.second);
    }
    const fs::path model_path = root / "model.gguf";
    if (!gguf_write_to_file(output.get(), model_path.c_str(), false))
        throw std::runtime_error("failed to write fixture model GGUF");

    const int32_t experts = model.hparams.n_expert;
    const int32_t used = model.hparams.n_expert_used;
    if (experts <= 0 || used <= 0 || used > experts)
        throw std::runtime_error("invalid expert counts for fixture");

    json entries = json::array();
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & layer = model.layers[il];
        std::vector<std::pair<std::string, ggml_tensor *>> families;
        if (layer.ffn_gate_up_exps) {
            families.emplace_back("ffn_gate_up_exps", layer.ffn_gate_up_exps);
        } else {
            if (layer.ffn_gate_exps) families.emplace_back("ffn_gate_exps", layer.ffn_gate_exps);
            if (layer.ffn_up_exps) families.emplace_back("ffn_up_exps", layer.ffn_up_exps);
        }
        if (layer.ffn_down_exps) families.emplace_back("ffn_down_exps", layer.ffn_down_exps);
        if (families.empty()) continue;

        std::vector<size_t> sizes;
        size_t stride = 0;
        for (const auto & family : families) {
            ggml_tensor * tensor = family.second;
            if (!tensor->data || ggml_nbytes(tensor) % (size_t) experts != 0)
                throw std::runtime_error("fixture routed tensor is not CPU resident or has invalid expert size");
            const size_t bytes = ggml_nbytes(tensor) / (size_t) experts;
            sizes.push_back(bytes);
            stride += bytes;
        }
        const fs::path expert_path = root / ("layer_" + std::to_string(il) + ".bin");
        std::ofstream expert_file(expert_path, std::ios::binary);
        if (!expert_file) throw std::runtime_error("failed to create fixture expert file");
        for (int32_t expert = 0; expert < experts; ++expert) {
            for (size_t fi = 0; fi < families.size(); ++fi) {
                const auto & family = families[fi];
                const size_t bytes = sizes[fi];
                const auto * data = static_cast<const char *>(family.second->data) + (size_t) expert * bytes;
                expert_file.write(data, (std::streamsize) bytes);
                if (!expert_file) throw std::runtime_error("failed writing fixture expert bytes");
            }
        }
        size_t offset = 0;
        for (size_t fi = 0; fi < families.size(); ++fi) {
            const auto & family = families[fi];
            const size_t bytes = sizes[fi];
            entries.push_back({
                {"layer", il}, {"tensor_family", family.first},
                {"tensor_name", ggml_get_name(family.second)},
                {"quant_type", ggml_type_name(family.second->type)},
                {"repacked_file", expert_path.filename().string()},
                {"repacked_offset", offset}, {"exact_byte_length", bytes * (size_t) experts},
                {"bytes_per_expert", bytes}, {"expert_stride", stride},
                {"expert_count", experts},
            });
            offset += bytes;
        }
    }
    json manifest = {
        {"schema_version", 1}, {"experts_kind", "omni_moe_gguf"},
        {"layout", "layer_major_expert"},
        {"model", {{"expert_count", experts}, {"expert_used_count", used}}},
        {"entries", std::move(entries)},
    };
    std::ofstream manifest_file(root / "manifest.json");
    if (!manifest_file || !(manifest_file << manifest.dump(2) << '\n'))
        throw std::runtime_error("failed to write fixture manifest");
}
