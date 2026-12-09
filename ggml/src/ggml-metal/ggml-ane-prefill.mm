#import "ggml-ane-prefill.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_ane_async_job {
    dispatch_semaphore_t done_sem;
    std::vector<float> scratch;
    float * dst;
    size_t n_elems;
    bool ok;
    double wall_ms;
};

namespace {

struct AneModelEntry {
    std::string name;
    std::string kind; // "mul_mat" | "shexp_fused"
    std::string model_path;
    int layer = -1;
    int64_t c_in = 0;
    int64_t c_out = 0;
    int64_t tile = 1024;
    MLModel * model = nil;
};

struct PingPongBuffers {
    MLMultiArray * arr[2] = { nil, nil };
    MLDictionaryFeatureProvider * prov[2] = { nil, nil };
    int64_t stride[2] = { 0, 0 };
};

struct AnePrefillState {
    bool initialized = false;
    bool enabled = false;
    bool verbose = false;
    bool release_on_decode = true;
    bool enable_shexp = true;
    bool thermal_guard = false;
    int64_t min_tokens = 256;
    std::atomic<bool> models_loaded{false};

    std::unordered_map<std::string, AneModelEntry> entries;
    std::unordered_map<int, std::string> shexp_by_layer;
    std::unordered_map<int, std::string> ffn_by_layer;
    std::unordered_map<int64_t, PingPongBuffers> pp_buffers; // keyed by (c_in << 16) | tile

    dispatch_queue_t ane_exec_q = nil;
    dispatch_queue_t shexp_async_q = nil;
    dispatch_queue_t release_q = nil;

    std::mutex load_mu;
    std::mutex run_mu;
    std::mutex scratch_mu;
    std::vector<std::vector<float>> scratch_pool;
};

static AnePrefillState & ane_state() {
    static AnePrefillState s;
    return s;
}

static void ane_init_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto & s = ane_state();
        s.initialized = true;
        const char * dir = std::getenv("LLAMA_ANE_PREFILL_DIR");
        if (!dir || !*dir) {
            return;
        }
        if (const char * mt = std::getenv("LLAMA_ANE_MIN_TOKENS")) {
            const int v = std::atoi(mt);
            if (v > 0) s.min_tokens = v;
        }
        if (const char * vb = std::getenv("LLAMA_ANE_VERBOSE")) {
            s.verbose = (vb[0] != '\0' && vb[0] != '0');
        }
        if (const char * rd = std::getenv("LLAMA_ANE_RELEASE_ON_DECODE")) {
            s.release_on_decode = (rd[0] != '0');
        }
        if (const char * ns = std::getenv("LLAMA_ANE_NO_SHEXP")) {
            if (ns[0] != '\0' && ns[0] != '0') s.enable_shexp = false;
        }
        if (const char * tg = std::getenv("LLAMA_ANE_THERMAL_GUARD")) {
            if (tg[0] != '\0' && tg[0] != '0') s.thermal_guard = true;
        }
        const char * quiet = std::getenv("LLAMA_MOE_QUIET");
        if (quiet && std::strcmp(quiet, "0") == 0) {
            s.verbose = true;
        }

        @autoreleasepool {
            NSString * dirPath = [NSString stringWithUTF8String:dir];
            NSString * manifestPath = [dirPath stringByAppendingPathComponent:@"manifest.json"];
            NSData * data = [NSData dataWithContentsOfFile:manifestPath];
            if (!data) {
                std::fprintf(stderr, "[ane-prefill] manifest not found: %s\n", [manifestPath UTF8String]);
                return;
            }
            NSError * err = nil;
            id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
            if (![root isKindOfClass:[NSDictionary class]]) {
                std::fprintf(stderr, "[ane-prefill] invalid manifest JSON\n");
                return;
            }
            NSArray * models = [(NSDictionary *)root objectForKey:@"models"];
            if (![models isKindOfClass:[NSArray class]] || models.count == 0) {
                return;
            }

            size_t n_proj = 0, n_shexp = 0, n_ffn = 0;
            for (NSDictionary * item in models) {
                if (![item isKindOfClass:[NSDictionary class]]) continue;
                NSString * name = item[@"name"];
                NSString * rel = item[@"model"];
                NSNumber * ci = item[@"c_in"];
                NSNumber * co = item[@"c_out"];
                NSNumber * tl = item[@"tile"];
                NSString * kind = item[@"kind"] ? item[@"kind"] : @"mul_mat";
                NSNumber * layer = item[@"layer"];
                if (!name || !rel || !ci || !co || !tl) continue;

                AneModelEntry e;
                e.name = [name UTF8String];
                e.kind = [kind UTF8String];
                e.model_path = [[dirPath stringByAppendingPathComponent:rel] UTF8String];
                e.c_in = [ci longLongValue];
                e.c_out = [co longLongValue];
                e.tile = [tl longLongValue];
                e.layer = layer ? [layer intValue] : -1;

                if (e.kind == "shexp_fused") {
                    if (s.enable_shexp && e.layer >= 0) {
                        s.shexp_by_layer[e.layer] = e.name;
                        s.entries.emplace(e.name, std::move(e));
                        ++n_shexp;
                    }
                } else if (e.kind == "ffn_fused") {
                    if (e.layer >= 0) {
                        s.ffn_by_layer[e.layer] = e.name;
                        s.entries.emplace(e.name, std::move(e));
                        ++n_ffn;
                    }
                } else {
                    s.entries.emplace(e.name, std::move(e));
                    ++n_proj;
                }
            }

            if (n_proj > 0 || n_shexp > 0 || n_ffn > 0) {
                s.ane_exec_q = dispatch_queue_create("com.moeshift.ane.exec", DISPATCH_QUEUE_SERIAL);
                s.shexp_async_q = dispatch_queue_create("com.moeshift.ane.shexp", DISPATCH_QUEUE_SERIAL);
                s.release_q = dispatch_queue_create("com.moeshift.ane.release", DISPATCH_QUEUE_SERIAL);
                s.enabled = true;
                std::fprintf(stderr,
                             "[ane-prefill] manifest ready: %zu projections + %zu dense FFNs + %zu shared experts (INT8, min_tokens=%lld, release_on_decode=%d, thermal_guard=%d)\n",
                             n_proj, n_ffn, n_shexp, (long long) s.min_tokens, s.release_on_decode ? 1 : 0, s.thermal_guard ? 1 : 0);
            }
        }
    });
}

// Cache-friendly L1-tiled NEON transpose + F32->FP16
static void transpose_f32_to_fp16_ane(
    const float * src,
    __fp16 * dst,
    int64_t K,
    int64_t tile_n,
    int64_t tile,
    int64_t dst_stride) {

    const int64_t BLOCK = 32;
    const int64_t n_k_blocks = (K + BLOCK - 1) / BLOCK;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply((size_t) n_k_blocks, q, ^(size_t kb) {
        alignas(64) __fp16 buf[32][32];
        const int64_t k0 = (int64_t) kb * BLOCK;
        const int64_t k1 = std::min(k0 + BLOCK, K);
        const int64_t nk = k1 - k0;

        for (int64_t t0 = 0; t0 < tile_n; t0 += BLOCK) {
            const int64_t t1 = std::min(t0 + BLOCK, tile_n);
            const int64_t nt = t1 - t0;
            for (int64_t dt = 0; dt < nt; ++dt) {
                const float * srow = src + (t0 + dt) * K + k0;
                int64_t dk = 0;
                for (; dk + 4 <= nk; dk += 4) {
                    float16x4_t h = vcvt_f16_f32(vld1q_f32(srow + dk));
                    buf[dk + 0][dt] = vget_lane_f16(h, 0);
                    buf[dk + 1][dt] = vget_lane_f16(h, 1);
                    buf[dk + 2][dt] = vget_lane_f16(h, 2);
                    buf[dk + 3][dt] = vget_lane_f16(h, 3);
                }
                for (; dk < nk; ++dk) {
                    buf[dk][dt] = (__fp16) srow[dk];
                }
            }
            const size_t row_bytes = (size_t) nt * sizeof(__fp16);
            for (int64_t dk = 0; dk < nk; ++dk) {
                std::memcpy(dst + (k0 + dk) * dst_stride + t0, buf[dk], row_bytes);
            }
        }
        if (tile_n < tile) {
            const size_t pad_bytes = (size_t) (tile - tile_n) * sizeof(__fp16);
            for (int64_t k = k0; k < k1; ++k) {
                std::memset(dst + k * dst_stride + tile_n, 0, pad_bytes);
            }
        }
    });
}

// Cache-friendly L1-tiled NEON transpose + FP16->F32
static void transpose_fp16_to_f32_ggml(
    const __fp16 * src,
    float * dst,
    int64_t M,
    int64_t tile_n,
    int64_t src_stride) {

    const int64_t BLOCK = 32;
    const int64_t n_t_blocks = (tile_n + BLOCK - 1) / BLOCK;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply((size_t) n_t_blocks, q, ^(size_t tb) {
        alignas(64) float buf[32][32];
        const int64_t t0 = (int64_t) tb * BLOCK;
        const int64_t t1 = std::min(t0 + BLOCK, tile_n);
        const int64_t nt = t1 - t0;

        for (int64_t m0 = 0; m0 < M; m0 += BLOCK) {
            const int64_t m1 = std::min(m0 + BLOCK, M);
            const int64_t nm = m1 - m0;
            for (int64_t dm = 0; dm < nm; ++dm) {
                const __fp16 * srow = src + (m0 + dm) * src_stride + t0;
                int64_t dt = 0;
                for (; dt + 4 <= nt; dt += 4) {
                    float32x4_t f = vcvt_f32_f16(vld1_f16((const float16_t *)(srow + dt)));
                    buf[dt + 0][dm] = vgetq_lane_f32(f, 0);
                    buf[dt + 1][dm] = vgetq_lane_f32(f, 1);
                    buf[dt + 2][dm] = vgetq_lane_f32(f, 2);
                    buf[dt + 3][dm] = vgetq_lane_f32(f, 3);
                }
                for (; dt < nt; ++dt) {
                    buf[dt][dm] = (float) srow[dt];
                }
            }
            const size_t row_bytes = (size_t) nm * sizeof(float);
            for (int64_t dt = 0; dt < nt; ++dt) {
                std::memcpy(dst + (t0 + dt) * M + m0, buf[dt], row_bytes);
            }
        }
    });
}

static PingPongBuffers * get_pp_buffers(AnePrefillState & s, int64_t K, int64_t tile) {
    const int64_t key = (K << 16) | tile;
    auto it = s.pp_buffers.find(key);
    if (it != s.pp_buffers.end()) {
        return &it->second;
    }
    PingPongBuffers pp;
    for (int i = 0; i < 2; ++i) {
        NSError * err = nil;
        MLMultiArray * arr = [[MLMultiArray alloc] initWithShape:@[@1, @(K), @1, @(tile)]
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                           error:&err];
        if (!arr) {
            for (int j = 0; j < i; ++j) {
                [pp.prov[j] release];
                [pp.arr[j] release];
            }
            return nullptr;
        }
        MLFeatureValue * fv = [MLFeatureValue featureValueWithMultiArray:arr];
        MLDictionaryFeatureProvider * prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": fv} error:&err];
        if (!prov) {
            [arr release];
            for (int j = 0; j < i; ++j) {
                [pp.prov[j] release];
                [pp.arr[j] release];
            }
            return nullptr;
        }
        pp.arr[i] = arr;
        pp.prov[i] = prov;
        pp.stride[i] = arr.strides[1].longLongValue;
    }
    auto res = s.pp_buffers.emplace(key, pp);
    return &res.first->second;
}

// Double-buffered ping-pong tiled execution on ANE:
// Overlaps CPU NEON transpose_out(t-1) + transpose_in(t+1) with ANE(t)!
static bool run_entry_pipelined(
    AnePrefillState & s,
    const AneModelEntry & e,
    int64_t N,
    const float * x_f32,
    float * y_f32,
    double * out_ane_ms,
    double * out_xpose_ms) {

    if (e.model == nil) {
        return false;
    }
    const int64_t K = e.c_in;
    const int64_t M = e.c_out;
    const int64_t tile = e.tile;
    const int64_t n_tiles = (N + tile - 1) / tile;

    @autoreleasepool {
        PingPongBuffers * pp = get_pp_buffers(s, K, tile);
        if (!pp) {
            return false;
        }
        MLPredictionOptions * opts = [[MLPredictionOptions alloc] init];
        double ane_ms_total = 0.0;
        double xpose_ms_total = 0.0;

        if (n_tiles == 1) {
            auto tx0 = std::chrono::steady_clock::now();
            transpose_f32_to_fp16_ane(x_f32, (__fp16 *) pp->arr[0].dataPointer, K, N, tile, pp->stride[0]);
            auto tx1 = std::chrono::steady_clock::now();
            xpose_ms_total += std::chrono::duration<double, std::milli>(tx1 - tx0).count();

            NSError * perr = nil;
            auto ta0 = std::chrono::steady_clock::now();
            id<MLFeatureProvider> outProv = [e.model predictionFromFeatures:pp->prov[0] options:opts error:&perr];
            auto ta1 = std::chrono::steady_clock::now();
            ane_ms_total += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

            if (!outProv) {
                if (s.verbose) {
                    std::fprintf(stderr, "[ane-prefill-v2] prediction failed (n_tiles=1) on %s: %s\n",
                                 e.name.c_str(), perr ? [[perr localizedDescription] UTF8String] : "nil");
                }
                [opts release];
                return false;
            }
            MLMultiArray * outArr = [outProv featureValueForName:@"y"].multiArrayValue;
            if (!outArr) {
                [opts release];
                return false;
            }
            auto ty0 = std::chrono::steady_clock::now();
            transpose_fp16_to_f32_ggml((const __fp16 *) outArr.dataPointer, y_f32, M, N, outArr.strides[1].longLongValue);
            auto ty1 = std::chrono::steady_clock::now();
            xpose_ms_total += std::chrono::duration<double, std::milli>(ty1 - ty0).count();

            [opts release];
            if (out_ane_ms) *out_ane_ms += ane_ms_total;
            if (out_xpose_ms) *out_xpose_ms += xpose_ms_total;
            return true;
        }

        // Ping-pong pipeline for n_tiles >= 2
        auto t_init0 = std::chrono::steady_clock::now();
        const int64_t n0 = std::min(tile, N);
        transpose_f32_to_fp16_ane(x_f32, (__fp16 *) pp->arr[0].dataPointer, K, n0, tile, pp->stride[0]);
        auto t_init1 = std::chrono::steady_clock::now();
        xpose_ms_total += std::chrono::duration<double, std::milli>(t_init1 - t_init0).count();

        id<MLFeatureProvider> prev_out_prov = nil;
        int64_t prev_t_off = 0;
        int64_t prev_tile_n = 0;

        MLModel * model_ref = e.model;

        for (int64_t ti = 0; ti < n_tiles; ++ti) {
            const int slot = (int)(ti & 1);
            const int64_t cur_t_off = ti * tile;
            const int64_t cur_tile_n = std::min(tile, N - cur_t_off);

            __block id<MLFeatureProvider> cur_out_prov = nil;
            __block double cur_ane_ms = 0.0;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MLDictionaryFeatureProvider * in_prov = pp->prov[slot];

            dispatch_async(s.ane_exec_q, ^{
                @autoreleasepool {
                    NSError * perr = nil;
                    auto ta0 = std::chrono::steady_clock::now();
                    id<MLFeatureProvider> res = [model_ref predictionFromFeatures:in_prov options:opts error:&perr];
                    auto ta1 = std::chrono::steady_clock::now();
                    cur_ane_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
                    if (res) {
                        cur_out_prov = (id<MLFeatureProvider>)[(NSObject *)res retain];
                    }
                    dispatch_semaphore_signal(sem);
                }
            });

            // Overlap CPU work with ANE execution of tile `ti`!
            if (prev_out_prov != nil) {
                MLMultiArray * prevArr = [prev_out_prov featureValueForName:@"y"].multiArrayValue;
                if (prevArr) {
                    transpose_fp16_to_f32_ggml(
                        (const __fp16 *) prevArr.dataPointer,
                        y_f32 + prev_t_off * M,
                        M,
                        prev_tile_n,
                        prevArr.strides[1].longLongValue);
                }
                [(NSObject *)prev_out_prov release];
                prev_out_prov = nil;
            }

            if (ti + 1 < n_tiles) {
                const int next_slot = (int)((ti + 1) & 1);
                const int64_t next_t_off = (ti + 1) * tile;
                const int64_t next_tile_n = std::min(tile, N - next_t_off);
                transpose_f32_to_fp16_ane(
                    x_f32 + next_t_off * K,
                    (__fp16 *) pp->arr[next_slot].dataPointer,
                    K,
                    next_tile_n,
                    tile,
                    pp->stride[next_slot]);
            }

            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            dispatch_release(sem);
            ane_ms_total += cur_ane_ms;

            if (!cur_out_prov) {
                [opts release];
                return false;
            }
            prev_out_prov = cur_out_prov;
            prev_t_off = cur_t_off;
            prev_tile_n = cur_tile_n;
        }

        // Drain final tile output transpose
        if (prev_out_prov != nil) {
            auto tf0 = std::chrono::steady_clock::now();
            MLMultiArray * lastArr = [prev_out_prov featureValueForName:@"y"].multiArrayValue;
            if (lastArr) {
                transpose_fp16_to_f32_ggml(
                    (const __fp16 *) lastArr.dataPointer,
                    y_f32 + prev_t_off * M,
                    M,
                    prev_tile_n,
                    lastArr.strides[1].longLongValue);
            }
            auto tf1 = std::chrono::steady_clock::now();
            xpose_ms_total += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            [(NSObject *)prev_out_prov release];
        }

        [opts release];
        if (out_ane_ms) *out_ane_ms += ane_ms_total;
        if (out_xpose_ms) *out_xpose_ms += xpose_ms_total;
    }
    return true;
}

} // namespace

bool ggml_ane_prefill_enabled(void) {
    ane_init_once();
    return ane_state().enabled;
}

bool ggml_ane_prefill_thermal_ok(void) {
    ane_init_once();
    const auto & s = ane_state();
    if (!s.enabled) return false;
    if (!s.thermal_guard) return true;
    static std::atomic<int64_t> last_check_ms{0};
    static std::atomic<int> cached_state{0};
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t prev_ms = last_check_ms.load(std::memory_order_relaxed);
    int st = cached_state.load(std::memory_order_relaxed);
    if (now_ms - prev_ms >= 500) {
        st = (int) [[NSProcessInfo processInfo] thermalState];
        cached_state.store(st, std::memory_order_relaxed);
        last_check_ms.store(now_ms, std::memory_order_relaxed);
        static int last_logged = -1;
        if (s.verbose && st != last_logged) {
            last_logged = st;
            std::fprintf(stderr, "[ane-prefill] thermal_guard: thermalState=%d (%s)\n",
                         st, st == 0 ? "ANE active" : "Metal fallback");
        }
    }
    return st == 0;
}

int64_t ggml_ane_prefill_min_tokens(void) {
    ane_init_once();
    return ane_state().min_tokens;
}

bool ggml_ane_prefill_can_run(const struct ggml_tensor * op) {
    ane_init_once();
    const auto & s = ane_state();
    if (!s.enabled || !op || op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * x = op->src[1];
    if (!w || !x) return false;
    if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) return false;
    if (op->ne[2] != 1 || op->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (op->ne[1] < s.min_tokens) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(op)) return false;
    if (!w->name[0]) return false;
    auto it = s.entries.find(w->name);
    if (it == s.entries.end() || it->second.kind != "mul_mat") return false;
    const auto & e = it->second;
    return (w->ne[0] == e.c_in && w->ne[1] == e.c_out && x->ne[0] == e.c_in && op->ne[0] == e.c_out);
}

bool ggml_ane_prefill_has_shexp(int layer) {
    ane_init_once();
    const auto & s = ane_state();
    return s.enabled && s.enable_shexp && (s.shexp_by_layer.find(layer) != s.shexp_by_layer.end());
}

bool ggml_ane_prefill_has_ffn(int layer) {
    ane_init_once();
    const auto & s = ane_state();
    return s.enabled && (s.ffn_by_layer.find(layer) != s.ffn_by_layer.end());
}

bool ggml_ane_prefill_run_ffn(
    int layer,
    int64_t n_tokens,
    const float * x_f32,
    float * y_f32,
    double * out_ane_ms,
    double * out_xpose_ms) {

    auto & s = ane_state();
    if (!s.enabled || !x_f32 || !y_f32 || n_tokens < s.min_tokens) {
        return false;
    }
    auto lit = s.ffn_by_layer.find(layer);
    if (lit == s.ffn_by_layer.end()) {
        return false;
    }
    ggml_ane_prefill_ensure_loaded();
    auto eit = s.entries.find(lit->second);
    if (eit == s.entries.end() || eit->second.model == nil) {
        return false;
    }
    std::lock_guard<std::mutex> lk(s.run_mu);
    return run_entry_pipelined(s, eit->second, n_tokens, x_f32, y_f32, out_ane_ms, out_xpose_ms);
}

void ggml_ane_prefill_ensure_loaded(void) {
    ane_init_once();
    auto & s = ane_state();
    if (!s.enabled || s.models_loaded.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(s.load_mu);
    if (s.models_loaded.load(std::memory_order_relaxed)) {
        return;
    }
    // Wait for any pending async release to finish first
    dispatch_sync(s.release_q, ^{});

    std::vector<AneModelEntry *> to_load;
    to_load.reserve(s.entries.size());
    for (auto & kv : s.entries) {
        if (kv.second.model == nil) {
            to_load.push_back(&kv.second);
        }
    }
    if (!to_load.empty()) {
        auto t0 = std::chrono::steady_clock::now();
        AneModelEntry ** ptrs = to_load.data();
        const size_t n = to_load.size();
        // Limit concurrent CoreML/aned loads to 4 to avoid IPC/ANE-compiler thrashing on large models
        const size_t n_workers = std::min<size_t>(4, n);
        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> * next_ptr = &next_idx;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(n_workers, q, ^(size_t) {
            for (;;) {
                size_t idx = next_ptr->fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                @autoreleasepool {
                    AneModelEntry * e = ptrs[idx];
                    NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:e->model_path.c_str()]];
                    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    NSError * err = nil;
                    MLModel * m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
                    if (m) {
                        e->model = [m retain];
                    } else {
                        std::fprintf(stderr, "[ane-prefill] failed to load %s: %s\n",
                                     e->name.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
                    }
                    [cfg release];
                }
            }
        });
        auto t1 = std::chrono::steady_clock::now();
        if (s.verbose) {
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::fprintf(stderr, "[ane-prefill] loaded %zu INT8 models on ANE in %.0f ms\n", n, ms);
        }
    }
    s.models_loaded.store(true, std::memory_order_release);
}

bool ggml_ane_prefill_has_loaded_models(void) {
    return ane_state().models_loaded.load(std::memory_order_acquire);
}

void ggml_ane_prefill_release_models_async(void) {
    auto & s = ane_state();
    if (!s.enabled || !s.release_on_decode || !s.models_loaded.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(s.load_mu);
    if (!s.models_loaded.load(std::memory_order_relaxed)) {
        return;
    }
    std::vector<MLModel *> old_models;
    old_models.reserve(s.entries.size());
    for (auto & kv : s.entries) {
        if (kv.second.model != nil) {
            old_models.push_back(kv.second.model);
            kv.second.model = nil;
        }
    }
    s.models_loaded.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> slk(s.scratch_mu);
        s.scratch_pool.clear();
        s.scratch_pool.shrink_to_fit();
    }
    if (old_models.empty()) {
        return;
    }
    auto * bag = new std::vector<MLModel *>(std::move(old_models));
    dispatch_async(s.release_q, ^{
        @autoreleasepool {
            for (MLModel * m : *bag) {
                [m release];
            }
            delete bag;
        }
    });
    if (s.verbose) {
        std::fprintf(stderr, "[ane-prefill] released ANE models for decode (page cache restored)\n");
    }
}

bool ggml_ane_prefill_run(
    const struct ggml_tensor * op,
    const float * x_f32,
    float * y_f32,
    double * out_ane_ms,
    double * out_xpose_ms) {

    auto & s = ane_state();
    if (!s.enabled || !op || !op->src[0] || !x_f32 || !y_f32) {
        return false;
    }
    ggml_ane_prefill_ensure_loaded();
    auto it = s.entries.find(op->src[0]->name);
    if (it == s.entries.end() || it->second.model == nil) {
        return false;
    }
    std::lock_guard<std::mutex> lk(s.run_mu);
    return run_entry_pipelined(s, it->second, op->ne[1], x_f32, y_f32, out_ane_ms, out_xpose_ms);
}

ggml_ane_async_job_t ggml_ane_prefill_start_shexp_async(
    int layer,
    int64_t n_tokens,
    const float * x_f32,
    float * y_f32) {

    auto & s = ane_state();
    if (!s.enabled || !s.enable_shexp || !x_f32 || !y_f32 || n_tokens < s.min_tokens) {
        return nullptr;
    }
    auto lit = s.shexp_by_layer.find(layer);
    if (lit == s.shexp_by_layer.end()) {
        return nullptr;
    }
    ggml_ane_prefill_ensure_loaded();
    auto eit = s.entries.find(lit->second);
    if (eit == s.entries.end() || eit->second.model == nil) {
        return nullptr;
    }
    const AneModelEntry * entry = &eit->second;
    const size_t n_elems = (size_t) n_tokens * (size_t) entry->c_out;
    auto * job = new ggml_ane_async_job();
    job->done_sem = dispatch_semaphore_create(0);
    job->dst = y_f32;
    job->n_elems = n_elems;
    job->ok = false;
    job->wall_ms = 0.0;
    {
        std::lock_guard<std::mutex> slk(s.scratch_mu);
        if (!s.scratch_pool.empty()) {
            job->scratch = std::move(s.scratch_pool.back());
            s.scratch_pool.pop_back();
        }
    }
    if (job->scratch.size() < n_elems) {
        job->scratch.resize(n_elems);
    }
    float * scratch_ptr = job->scratch.data();

    dispatch_async(s.shexp_async_q, ^{
        auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(ane_state().run_mu);
            ok = run_entry_pipelined(ane_state(), *entry, n_tokens, x_f32, scratch_ptr, nullptr, nullptr);
        }
        auto t1 = std::chrono::steady_clock::now();
        job->ok = ok;
        job->wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        dispatch_semaphore_signal(job->done_sem);
    });
    return job;
}

bool ggml_ane_prefill_wait_shexp(ggml_ane_async_job_t job, double * out_wall_ms) {
    if (!job) return false;
    dispatch_semaphore_wait(job->done_sem, DISPATCH_TIME_FOREVER);
    const bool ok = job->ok;
    if (ok && job->dst && job->n_elems > 0) {
        std::memcpy(job->dst, job->scratch.data(), job->n_elems * sizeof(float));
    }
    if (out_wall_ms) *out_wall_ms += job->wall_ms;
    {
        auto & s = ane_state();
        std::lock_guard<std::mutex> slk(s.scratch_mu);
        if (s.models_loaded.load(std::memory_order_acquire) && s.scratch_pool.size() < 4) {
            s.scratch_pool.push_back(std::move(job->scratch));
        }
    }
    dispatch_release(job->done_sem);
    delete job;
    return ok;
}
