#pragma once

#include "llama-model.h"

// One known token and up to two MTP proposals, verified by the target.
namespace qwen4_verify {
constexpr int proposals  = 2;
constexpr int rows       = proposals + 1;
constexpr int experts    = 8;
constexpr int max_routes = rows*experts;

inline bool supported(const llama_model & model) {
    const auto & h = model.hparams;
    return model.arch == LLM_ARCH_QWEN4EXP && h.n_embd == 2048 && h.n_expert == 256 &&
           h.n_expert_used == experts && h.n_layer == 41 && h.nextn_predict_layers == 1 &&
           model.moe_slot_bank_size() == 256;
}
} // namespace qwen4_verify
