// MoEShift Hot/Cold Mixed-Precision + Co-Activation Expert Repacker
//
// Rebuilds an existing MoEShift experts directory (`layer_XXX.bin` + `manifest.json`):
// 1. Optional routing-trace co-activation permutation (`--sweep` from LLAMA_MOE_SWEEP):
//    greedily chains hot and co-activated experts into contiguous disk slots and stores
//    `layer_perms` in `manifest.json` (applied to router rows at load time — exact identity).
// 2. Boundary-preserving mixed precision (`--keep-head`, `--keep-tail`, `--mid-gu`, `--mid-down`):
//    preserves sensitive first/last layers at full precision while compressing middle layers so
//    the active working set fits comfortably inside macOS RAM page cache on 16-24 GB Macs.

#include "ggml.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

static ggml_type parse_type(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    for (int v = 0; v < GGML_TYPE_COUNT; ++v) {
        const char * tn = ggml_type_name((ggml_type)v);
        if (!tn) continue;
        std::string cand(tn);
        std::transform(cand.begin(), cand.end(), cand.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (cand == name) return (ggml_type)v;
    }
    throw std::runtime_error("Unknown ggml type: " + name);
}

static std::string upper_type_name(ggml_type t) {
    std::string s(ggml_type_name(t));
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::toupper(c); });
    return s;
}

struct CoactStats {
    std::vector<uint64_t> freq;
    std::vector<uint64_t> coact;
    int n_expert = 0;
    uint64_t n_steps = 0;

    void init(int n) {
        n_expert = n;
        freq.assign(n, 0);
        coact.assign((size_t)n * n, 0);
    }
};

static std::unordered_map<int, std::vector<int32_t>> compute_coact_perms(const std::string & sweep_path, int n_layers, int n_expert) {
    std::vector<CoactStats> stats(n_layers);
    for (int l = 0; l < n_layers; ++l) stats[l].init(n_expert);

    std::ifstream in(sweep_path);
    if (!in.is_open()) {
        std::fprintf(stderr, "[repack] sweep file '%s' not found; keeping identity expert order\n", sweep_path.c_str());
        return {};
    }

    std::string line;
    uint64_t parsed_lines = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] != 'L') continue;
        char * end = nullptr;
        long layer = std::strtol(line.c_str() + 1, &end, 10);
        if (layer < 0 || layer >= n_layers) continue;
        size_t epos = line.find("E:");
        if (epos == std::string::npos) continue;
        size_t ppos = line.find("P:", epos);
        std::string sub = line.substr(epos + 2, (ppos == std::string::npos) ? std::string::npos : (ppos - (epos + 2)));
        for (char & c : sub) {
            if (c == ',' || c == ';' || c == '|') c = ' ';
        }
        std::istringstream iss(sub);
        std::vector<int> exps;
        int e = 0;
        while (iss >> e) {
            if (e >= 0 && e < n_expert) exps.push_back(e);
        }
        if (exps.empty()) continue;
        auto & st = stats[layer];
        st.n_steps++;
        for (size_t i = 0; i < exps.size(); ++i) {
            st.freq[exps[i]]++;
            for (size_t j = i + 1; j < exps.size(); ++j) {
                st.coact[(size_t)exps[i] * n_expert + exps[j]]++;
                st.coact[(size_t)exps[j] * n_expert + exps[i]]++;
            }
        }
        parsed_lines++;
    }
    std::fprintf(stderr, "[repack] parsed %llu layer-step routing records\n", (unsigned long long)parsed_lines);

    std::unordered_map<int, std::vector<int32_t>> perms;
    double avg_top25_share = 0.0;
    int counted = 0;
    for (int l = 0; l < n_layers; ++l) {
        const auto & st = stats[l];
        if (st.n_steps == 0) continue;

        std::vector<uint64_t> sf = st.freq;
        std::sort(sf.begin(), sf.end(), std::greater<uint64_t>());
        uint64_t tot = 0, top_q = 0;
        for (int i = 0; i < n_expert; ++i) {
            tot += sf[i];
            if (i < n_expert / 4) top_q += sf[i];
        }
        if (tot > 0) {
            avg_top25_share += (double)top_q / (double)tot;
            counted++;
        }

        // Greedy co-activation chain starting from hottest expert
        std::vector<int32_t> perm;
        perm.reserve(n_expert);
        std::vector<uint8_t> used(n_expert, 0);
        int cur = 0;
        for (int i = 1; i < n_expert; ++i) {
            if (st.freq[i] > st.freq[cur]) cur = i;
        }
        perm.push_back(cur);
        used[cur] = 1;
        for (int step = 1; step < n_expert; ++step) {
            int best = -1;
            int64_t best_score = -1;
            for (int cand = 0; cand < n_expert; ++cand) {
                if (used[cand]) continue;
                int64_t score = (int64_t)st.coact[(size_t)cur * n_expert + cand] * 4 + (int64_t)st.freq[cand];
                if (score > best_score) {
                    best_score = score;
                    best = cand;
                }
            }
            perm.push_back(best);
            used[best] = 1;
            cur = best;
        }
        perms[l] = std::move(perm);
    }
    if (counted > 0) {
        std::fprintf(stderr, "[repack] routing skew: top 25%% hottest experts capture %.1f%% of activations\n",
                     100.0 * avg_top25_share / counted);
    }
    return perms;
}

int main(int argc, char ** argv) {
    fs::path in_dir, out_dir;
    std::string sweep_path;
    int keep_head = 4;
    int keep_tail = 4;
    int active_layers = 40;
    std::string mid_gu_str = "Q2_K";
    std::string mid_down_str = "Q3_K";
    int n_threads = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing argument after " + a);
            return argv[++i];
        };
        if (a == "--in-dir") in_dir = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--sweep") sweep_path = next();
        else if (a == "--keep-head") keep_head = std::stoi(next());
        else if (a == "--keep-tail") keep_tail = std::stoi(next());
        else if (a == "--active-layers") active_layers = std::stoi(next());
        else if (a == "--mid-gu") mid_gu_str = next();
        else if (a == "--mid-down") mid_down_str = next();
        else if (a == "--threads") n_threads = std::stoi(next());
    }
    if (in_dir.empty() || out_dir.empty()) {
        std::fprintf(stderr,
                     "Usage: %s --in-dir <experts> --out-dir <out> [--sweep <file>] "
                     "[--keep-head 4] [--keep-tail 4] [--active-layers 40] "
                     "[--mid-gu Q2_K] [--mid-down Q3_K] [--threads 8]\n",
                     argv[0]);
        return 1;
    }

    const ggml_type mid_gu_type   = parse_type(mid_gu_str);
    const ggml_type mid_down_type = parse_type(mid_down_str);
    ggml_time_init();

    json manifest;
    {
        std::ifstream mf(in_dir / "manifest.json");
        if (!mf.is_open()) {
            std::fprintf(stderr, "Cannot open %s/manifest.json\n", in_dir.c_str());
            return 1;
        }
        mf >> manifest;
    }

    const int n_expert = manifest.at("model").at("expert_count").get<int>();
    std::unordered_map<int, std::vector<int32_t>> perms;
    if (!sweep_path.empty()) {
        perms = compute_coact_perms(sweep_path, active_layers, n_expert);
    }

    std::map<int, std::vector<size_t>> by_layer;
    auto & entries = manifest.at("entries");
    for (size_t i = 0; i < entries.size(); ++i) {
        by_layer[entries[i].at("layer").get<int>()].push_back(i);
    }

    fs::create_directories(out_dir);
    std::vector<int> layer_ids;
    for (const auto & kv : by_layer) layer_ids.push_back(kv.first);

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_l{0};
    std::atomic<size_t> done_l{0};
    std::atomic<uint64_t> orig_bytes_total{0};
    std::atomic<uint64_t> new_bytes_total{0};
    std::vector<json> updated_entries(entries.size());

    auto worker = [&]() {
        std::vector<float> f32_buf;
        for (;;) {
            size_t li = next_l.fetch_add(1);
            if (li >= layer_ids.size()) break;
            int layer = layer_ids[li];
            const auto & idxs = by_layer.at(layer);

            const bool is_middle = (layer >= keep_head && layer < active_layers - keep_tail);
            const auto pit = perms.find(layer);
            const std::vector<int32_t> * perm = (pit != perms.end()) ? &pit->second : nullptr;

            const fs::path src_file = in_dir / entries[idxs[0]].at("repacked_file").get<std::string>();
            const fs::path dst_file = out_dir / entries[idxs[0]].at("repacked_file").get<std::string>();

            std::ifstream fin(src_file, std::ios::binary | std::ios::ate);
            if (!fin.is_open()) throw std::runtime_error("cannot open " + src_file.string());
            const size_t src_size = (size_t)fin.tellg();
            fin.seekg(0);
            std::vector<uint8_t> src_buf(src_size);
            fin.read((char *)src_buf.data(), (std::streamsize)src_size);
            fin.close();
            orig_bytes_total.fetch_add(src_size);

            struct FamSpec {
                size_t entry_idx;
                ggml_type src_type;
                ggml_type dst_type;
                int64_t ncols;
                int64_t nrows;
                size_t src_off;
                size_t src_bpe;
                size_t src_stride;
                size_t dst_off;
                size_t dst_bpe;
            };
            std::vector<FamSpec> fams;
            size_t dst_stride = 0;
            for (size_t ei : idxs) {
                const auto & e = entries[ei];
                const std::string fam = e.at("tensor_family").get<std::string>();
                const ggml_type st = parse_type(e.at("quant_type").get<std::string>());
                ggml_type dt = st;
                if (is_middle) {
                    if (fam == "ffn_gate_exps" || fam == "ffn_up_exps" || fam == "ffn_gate_up_exps") {
                        dt = mid_gu_type;
                    } else if (fam == "ffn_down_exps") {
                        dt = mid_down_type;
                    }
                }
                const auto & sh = e.at("shape");
                int64_t ncols = sh[0].get<int64_t>();
                int64_t nrows = sh[1].get<int64_t>();
                size_t dst_bpe = (size_t)nrows * ggml_row_size(dt, ncols);
                fams.push_back(FamSpec{
                    ei, st, dt, ncols, nrows,
                    e.at("repacked_offset").get<size_t>(),
                    e.at("bytes_per_expert").get<size_t>(),
                    e.at("expert_stride").get<size_t>(),
                    dst_stride, dst_bpe,
                });
                dst_stride += dst_bpe;
            }

            std::vector<uint8_t> dst_buf((size_t)n_expert * dst_stride);
            for (int new_e = 0; new_e < n_expert; ++new_e) {
                const int old_e = perm ? (*perm)[new_e] : new_e;
                for (const auto & f : fams) {
                    const uint8_t * sptr = src_buf.data() + (size_t)old_e * f.src_stride + f.src_off;
                    uint8_t * dptr = dst_buf.data() + (size_t)new_e * dst_stride + f.dst_off;
                    if (f.src_type == f.dst_type) {
                        std::memcpy(dptr, sptr, f.dst_bpe);
                    } else {
                        const int64_t n_elems = f.nrows * f.ncols;
                        if ((int64_t)f32_buf.size() < n_elems) f32_buf.resize((size_t)n_elems);
                        const auto * traits = ggml_get_type_traits(f.src_type);
                        if (!traits || !traits->to_float) {
                            throw std::runtime_error("missing to_float for " + std::string(ggml_type_name(f.src_type)));
                        }
                        traits->to_float(sptr, f32_buf.data(), n_elems);
                        const size_t written = ggml_quantize_chunk(f.dst_type, f32_buf.data(), dptr, 0, f.nrows, f.ncols, nullptr);
                        if (written != f.dst_bpe) {
                            throw std::runtime_error("quantized byte count mismatch");
                        }
                    }
                }
            }

            std::ofstream fout(dst_file, std::ios::binary | std::ios::trunc);
            fout.write((const char *)dst_buf.data(), (std::streamsize)dst_buf.size());
            fout.close();
            new_bytes_total.fetch_add(dst_buf.size());

            for (const auto & f : fams) {
                json ne = entries[f.entry_idx];
                ne["quant_type"] = upper_type_name(f.dst_type);
                ne["block_size"] = ggml_blck_size(f.dst_type);
                ne["bytes_per_expert"] = f.dst_bpe;
                ne["exact_byte_length"] = f.dst_bpe * (size_t)n_expert;
                ne["repacked_offset"] = f.dst_off;
                ne["expert_stride"] = dst_stride;
                updated_entries[f.entry_idx] = std::move(ne);
            }

            size_t d = done_l.fetch_add(1) + 1;
            if (d % 10 == 0 || d == layer_ids.size()) {
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "  [%zu/%zu] layers repacked (%.1fs)\n", d, layer_ids.size(), sec);
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
    for (auto & th : threads) th.join();

    manifest["entries"] = updated_entries;
    if (!perms.empty()) {
        json lp = json::object();
        for (const auto & kv : perms) {
            lp[std::to_string(kv.first)] = kv.second;
        }
        manifest["layer_perms"] = lp;
    }
    manifest["hotcold_profile"] = {
        {"keep_head", keep_head},
        {"keep_tail", keep_tail},
        {"mid_gu", mid_gu_str},
        {"mid_down", mid_down_str},
        {"coact_permuted_layers", perms.size()},
    };

    std::ofstream omf(out_dir / "manifest.json", std::ios::trunc);
    omf << manifest.dump(2) << "\n";
    omf.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[repack] done in %.1fs: %.2f GiB -> %.2f GiB (%.1f%% saved) in %s\n",
                 sec,
                 orig_bytes_total.load() / (1024.0 * 1024.0 * 1024.0),
                 new_bytes_total.load() / (1024.0 * 1024.0 * 1024.0),
                 100.0 * (1.0 - (double)new_bytes_total.load() / (double)orig_bytes_total.load()),
                 out_dir.c_str());
    return 0;
}
