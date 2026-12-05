#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-ane-prefill.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include "bridge.h"

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy; // for async copies

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_fusion;
    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;
    int debug_fusion;

    // how many times a given op was fused
    uint64_t fuse_cnt[GGML_OP_COUNT];

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers
    int n_nodes_0;      // number of nodes submitted by the main thread
    int n_nodes_1;      // remaining number of nodes submitted by the n_cb threads
    int n_nodes_per_cb;

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
    // Show all the Metal device instances in the system
    NSArray * devices = MTLCopyAllDevices();
    for (id<MTLDevice> device in devices) {
        GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
    }
    [devices release]; // since it was created by a *Copy* C method
#endif

    // init context
    ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
    if (queue == nil) {
        GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
        return NULL;
    }

    res->dev = dev;
    res->lib = ggml_metal_device_get_library(dev);
    if (res->lib == NULL) {
        GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
        GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

        res->lib = ggml_metal_library_init(dev);
        if (res->lib == NULL) {
            GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

            free(res);

            return NULL;
        }
    }

    res->ev_cpy = ggml_metal_device_event_init(dev);

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

    res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

    res->use_fusion      = getenv("GGML_METAL_FUSION_DISABLE") == nil;
    res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

    {
        const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
        res->debug_graph = val ? atoi(val) : 0;
    }

    {
        const char * val = getenv("GGML_METAL_FUSION_DEBUG");
        res->debug_fusion = val ? atoi(val) : 0;
    }

    res->use_graph_optimize = true;

    if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
        res->use_graph_optimize = false;
    }

    memset(res->fuse_cnt, 0, sizeof(res->fuse_cnt));

    GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, res->use_fusion         ? "true" : "false");
    GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
    GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

    res->capture_compute = 0;
    res->capture_started = false;
    res->capture_scope = nil;

    {
        const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
        if (val) {
            res->capture_compute = atoi(val);
        }
    }

    res->has_error = false;

    res->gf = nil;
    res->encode_async = nil;
    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        res->cmd_bufs[i].obj = nil;
    }

    res->cmd_bufs_ext = [[NSMutableArray alloc] init];

    res->cmd_buf_last = nil;

    res->pipelines_ext = ggml_metal_pipelines_init();

    return res;
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->debug_fusion > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);
        for (int i = 0; i < GGML_OP_COUNT; i++) {
            if (ctx->fuse_cnt[i] == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_op_name((enum ggml_op) i), ctx->fuse_cnt[i]);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

struct ane_shexp_plan {
    int layer;
    int launch_idx;
    int join_idx;
    const struct ggml_tensor * cur;
    const struct ggml_tensor * out;
    ggml_ane_async_job_t job;
};

struct ane_ffn_plan {
    int layer;
    int out_idx;
    const struct ggml_tensor * cur;
    const struct ggml_tensor * out;
};

static int ane_parse_blk_layer_suffix(const char * name, const char * suffix) {
    if (!name || strncmp(name, "blk.", 4) != 0) return -1;
    char * end = NULL;
    long il = strtol(name + 4, &end, 10);
    if (end == name + 4 || il < 0 || !end || strcmp(end, suffix) != 0) return -1;
    return (int) il;
}

static bool ane_collect_ffn_plans(
    const struct ggml_cgraph * gf,
    struct ane_ffn_plan * plans,
    int max_plans,
    int * out_n_plans,
    uint8_t * skip_node) {

    *out_n_plans = 0;
    const int64_t min_tok = ggml_ane_prefill_min_tokens();

    for (int g = 0; g < gf->n_nodes && *out_n_plans < max_plans; ++g) {
        const struct ggml_tensor * out = gf->nodes[g];
        if (!out || out->op != GGML_OP_MUL_MAT || !out->src[0] || !out->src[1]) continue;
        if (out->type != GGML_TYPE_F32 || out->ne[1] < min_tok || out->ne[2] != 1 || out->ne[3] != 1) continue;
        if (!ggml_is_contiguous(out)) continue;

        int layer = ane_parse_blk_layer_suffix(out->src[0]->name, ".ffn_down.weight");
        if (layer < 0 || !ggml_ane_prefill_has_ffn(layer)) continue;

        const struct ggml_tensor * act = out->src[1];
        const struct ggml_tensor * gate = NULL;
        const struct ggml_tensor * up = NULL;
        const struct ggml_tensor * silu_node = NULL;

        if (act->op == GGML_OP_GLU && ggml_get_glu_op(act) == GGML_GLU_OP_SWIGLU && act->src[0] && act->src[1]) {
            gate = act->src[0];
            up   = act->src[1];
        } else if (act->op == GGML_OP_MUL && act->src[0] && act->src[1]) {
            if (act->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(act->src[0]) == GGML_UNARY_OP_SILU) {
                silu_node = act->src[0];
                gate = silu_node->src[0];
                up   = act->src[1];
            } else if (act->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(act->src[1]) == GGML_UNARY_OP_SILU) {
                silu_node = act->src[1];
                gate = silu_node->src[0];
                up   = act->src[0];
            }
        }
        if (!gate || !up) continue;
        if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT) continue;
        if (!gate->src[0] || !gate->src[1] || !up->src[0] || !up->src[1]) continue;
        if (ane_parse_blk_layer_suffix(gate->src[0]->name, ".ffn_gate.weight") != layer) continue;
        if (ane_parse_blk_layer_suffix(up->src[0]->name, ".ffn_up.weight") != layer) continue;
        if (gate->src[1] != up->src[1]) continue;

        const struct ggml_tensor * cur = gate->src[1];
        if (cur->type != GGML_TYPE_F32 || cur->ne[0] != out->ne[0] || cur->ne[1] != out->ne[1] ||
            cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(cur)) continue;

        const struct ggml_tensor * sub_ptrs[4] = { act, gate, up, silu_node };
        int n_sub = silu_node ? 4 : 3;

        bool valid = true;
        for (int i = 0; i < gf->n_nodes && valid; ++i) {
            const struct ggml_tensor * nd = gf->nodes[i];
            if (nd == out) continue;
            bool is_sub = false;
            for (int q = 0; q < n_sub; ++q) {
                if (nd == sub_ptrs[q]) { is_sub = true; break; }
            }
            if (is_sub) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (!nd->src[s]) continue;
                for (int q = 0; q < n_sub; ++q) {
                    if (nd->src[s] == sub_ptrs[q]) { valid = false; break; }
                }
            }
        }
        if (!valid) continue;

        struct ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(cur);
        struct ggml_metal_buffer_id bid_y = ggml_metal_get_buffer_id(out);
        id<MTLBuffer> bx = (id<MTLBuffer>) bid_x.metal;
        id<MTLBuffer> by = (id<MTLBuffer>) bid_y.metal;
        if (bx == nil || bx.storageMode != MTLStorageModeShared ||
            by == nil || by.storageMode != MTLStorageModeShared) continue;

        for (int i = 0; i < g; ++i) {
            for (int q = 0; q < n_sub; ++q) {
                if (gf->nodes[i] == sub_ptrs[q]) {
                    skip_node[i] = 1;
                    break;
                }
            }
        }
        struct ane_ffn_plan * p = &plans[(*out_n_plans)++];
        p->layer   = layer;
        p->out_idx = g;
        p->cur     = cur;
        p->out     = out;
    }
    return (*out_n_plans > 0);
}

static bool ane_collect_shexp_plans(
    const struct ggml_cgraph * gf,
    struct ane_shexp_plan * plans,
    int max_plans,
    int * out_n_plans,
    uint8_t * skip_node) {

    *out_n_plans = 0;
    const int64_t min_tok = ggml_ane_prefill_min_tokens();

    for (int g = 0; g < gf->n_nodes && *out_n_plans < max_plans; ++g) {
        const struct ggml_tensor * out = gf->nodes[g];
        if (!out || out->op != GGML_OP_MUL) continue;
        if (strncmp(out->name, "ffn_shexp_gated-", 16) != 0) continue;
        if (out->type != GGML_TYPE_F32 || out->ne[2] != 1 || out->ne[3] != 1) continue;
        if (out->ne[1] < min_tok || !ggml_is_contiguous(out)) continue;

        int layer = atoi(out->name + 16);
        if (!ggml_ane_prefill_has_shexp(layer)) continue;

        const struct ggml_tensor * down = out->src[0];
        const struct ggml_tensor * sg_sig = out->src[1];
        if (!down || !sg_sig || sg_sig->op != GGML_OP_UNARY) continue;
        const struct ggml_tensor * sg = sg_sig->src[0];
        if (!sg || sg->op != GGML_OP_MUL_MAT || !sg->src[1]) continue;
        const struct ggml_tensor * cur = sg->src[1];
        if (cur->type != GGML_TYPE_F32 || cur->ne[0] != out->ne[0] || cur->ne[1] != out->ne[1] ||
            cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(cur)) continue;

        const struct ggml_tensor * sub_ptrs[32];
        int n_sub = 0;
        sub_ptrs[n_sub++] = out;
        bool valid = true;
        for (int head = 0; head < n_sub && valid; ++head) {
            const struct ggml_tensor * t = sub_ptrs[head];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const struct ggml_tensor * src = t->src[s];
                if (!src || src == cur) continue;
                bool in_gf = false;
                for (int j = 0; j < g; ++j) {
                    if (gf->nodes[j] == src) { in_gf = true; break; }
                }
                if (!in_gf) continue;
                bool seen = false;
                for (int q = 0; q < n_sub; ++q) {
                    if (sub_ptrs[q] == src) { seen = true; break; }
                }
                if (!seen) {
                    if (n_sub >= 32) { valid = false; break; }
                    sub_ptrs[n_sub++] = src;
                }
            }
        }
        if (!valid || n_sub < 4) continue;

        int join_idx = gf->n_nodes;
        for (int i = 0; i < gf->n_nodes && valid; ++i) {
            const struct ggml_tensor * nd = gf->nodes[i];
            bool is_sub = false;
            for (int q = 0; q < n_sub; ++q) {
                if (sub_ptrs[q] == nd) { is_sub = true; break; }
            }
            if (is_sub) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (!nd->src[s]) continue;
                if (nd->src[s] == out) {
                    if (i < join_idx) join_idx = i;
                } else {
                    for (int q = 1; q < n_sub; ++q) {
                        if (nd->src[s] == sub_ptrs[q]) { valid = false; break; }
                    }
                }
            }
        }
        if (!valid) continue;

        int launch_idx = 0;
        for (int i = 0; i < g; ++i) {
            if (gf->nodes[i] == cur) {
                launch_idx = i + 1;
                break;
            }
        }
        if (launch_idx >= join_idx) continue;

        struct ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(cur);
        struct ggml_metal_buffer_id bid_y = ggml_metal_get_buffer_id(out);
        id<MTLBuffer> bx = (id<MTLBuffer>) bid_x.metal;
        id<MTLBuffer> by = (id<MTLBuffer>) bid_y.metal;
        if (bx == nil || bx.storageMode != MTLStorageModeShared ||
            by == nil || by.storageMode != MTLStorageModeShared) continue;

        for (int i = 0; i <= g; ++i) {
            for (int q = 0; q < n_sub; ++q) {
                if (gf->nodes[i] == sub_ptrs[q]) {
                    skip_node[i] = 1;
                    break;
                }
            }
        }
        struct ane_shexp_plan * p = &plans[(*out_n_plans)++];
        p->layer = layer;
        p->launch_idx = launch_idx;
        p->join_idx = join_idx;
        p->cur = cur;
        p->out = out;
        p->job = NULL;
    }
    return (*out_n_plans > 0);
}

static enum ggml_status ggml_metal_graph_compute_ane_hybrid(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    ggml_metal_device_rsets_keep_alive(ctx->dev);
    ggml_ane_prefill_ensure_loaded();

    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        if (ctx->cmd_buf_last) {
            [ctx->cmd_buf_last waitUntilCompleted];
            if ([ctx->cmd_buf_last status] != MTLCommandBufferStatusCompleted) {
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
        }

        uint8_t * skip_node = (uint8_t *) calloc((size_t) gf->n_nodes + 1, sizeof(uint8_t));
        struct ane_shexp_plan shexp_plans[64];
        int n_shexp = 0;
        ane_collect_shexp_plans(gf, shexp_plans, 64, &n_shexp, skip_node);

        struct ane_ffn_plan ffn_plans[128];
        int n_ffn = 0;
        ane_collect_ffn_plans(gf, ffn_plans, 128, &n_ffn, skip_node);

        int ane_ops = 0;
        int ffn_ops = 0;
        int shexp_ops = 0;
        int64_t ane_n_tokens = 0;
        double ane_ms = 0.0;
        double xpose_ms = 0.0;
        double shexp_ms = 0.0;

        __block bool metal_err = false;
        void (^submit_metal)(int, int, BOOL) = ^(int a, int b, BOOL wait_done) {
            if (a >= b || metal_err) return;
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            if (ctx->cmd_bufs[0].obj) {
                [ctx->cmd_bufs[0].obj release];
            }
            ctx->cmd_bufs[0].obj = cmd_buf;
            ctx->cmd_buf_last = cmd_buf;

            void * previous = NULL;
            for (int i = a; i < b; ++i) {
                const struct ggml_tensor * op = gf->nodes[i];
                if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
                    uint64_t value = 0;
                    void * ticket = les_io_lookup(op->src[0]->data, &value);
                    if (ticket && ticket != previous) {
                        les_io_encode_wait(ticket, value, cmd_buf);
                        previous = ticket;
                    }
                }
            }

            ggml_metal_op_t ctx_op = ggml_metal_op_init(
                ctx->dev, cmd_buf, gf, a, b,
                ctx->use_fusion, ctx->use_concurrency,
                ctx->capture_compute, ctx->debug_graph, ctx->debug_fusion);
            for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                const int res = ggml_metal_op_encode(ctx_op, idx);
                if (res == 0) break;
                idx += res - 1;
            }
            ggml_metal_op_free(ctx_op);

            [cmd_buf commit];
            if (wait_done) {
                [cmd_buf waitUntilCompleted];
                if ([cmd_buf status] != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "[ane-prefill] Metal segment [%d..%d) failed (status=%lu, err=%s)\n",
                            a, b, (unsigned long)[cmd_buf status],
                            [cmd_buf error] ? [[[cmd_buf error] localizedDescription] UTF8String] : "none");
                    ctx->has_error = true;
                    metal_err = true;
                }
            }
        };

        int seg_start = 0;
        for (int i = 0; i <= gf->n_nodes && !metal_err; ++i) {
            bool need_launch = false;
            bool need_join = false;
            for (int p = 0; p < n_shexp; ++p) {
                if (shexp_plans[p].launch_idx == i) need_launch = true;
                if (shexp_plans[p].join_idx == i && shexp_plans[p].job != NULL) need_join = true;
            }
            bool is_skip = (i < gf->n_nodes) && (skip_node[i] != 0);
            int ffn_idx = -1;
            if (i < gf->n_nodes && !is_skip && n_ffn > 0) {
                for (int p = 0; p < n_ffn; ++p) {
                    if (ffn_plans[p].out_idx == i) { ffn_idx = p; break; }
                }
            }
            bool is_ffn  = (ffn_idx >= 0);
            bool is_ane  = (i < gf->n_nodes) && !is_skip && !is_ffn && ggml_ane_prefill_can_run(gf->nodes[i]);
            bool is_end  = (i == gf->n_nodes);

            if (!need_launch && !need_join && !is_skip && !is_ffn && !is_ane && !is_end) {
                continue;
            }

            if (i > seg_start) {
                BOOL wait_now = (need_launch || need_join || is_ffn || is_ane) ? YES : NO;
                submit_metal(seg_start, i, wait_now);
                if (metal_err) break;
            }
            if ((need_launch || need_join || is_ffn || is_ane) && ctx->cmd_buf_last != nil) {
                [ctx->cmd_buf_last waitUntilCompleted];
                if ([ctx->cmd_buf_last status] != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "[ane-prefill] Metal sync at node %d failed (status=%lu, err=%s)\n",
                            i, (unsigned long)[ctx->cmd_buf_last status],
                            [ctx->cmd_buf_last error] ? [[[ctx->cmd_buf_last error] localizedDescription] UTF8String] : "none");
                    ctx->has_error = true;
                    metal_err = true;
                    break;
                }
            }

            if (need_launch) {
                for (int p = 0; p < n_shexp; ++p) {
                    if (shexp_plans[p].launch_idx == i) {
                        struct ggml_metal_buffer_id bx_id = ggml_metal_get_buffer_id(shexp_plans[p].cur);
                        struct ggml_metal_buffer_id by_id = ggml_metal_get_buffer_id(shexp_plans[p].out);
                        const float * xp = (const float *)((const uint8_t *)((id<MTLBuffer>)bx_id.metal).contents + bx_id.offs);
                        float * yp = (float *)((uint8_t *)((id<MTLBuffer>)by_id.metal).contents + by_id.offs);
                        shexp_plans[p].job = ggml_ane_prefill_start_shexp_async(
                            shexp_plans[p].layer, shexp_plans[p].cur->ne[1], xp, yp);
                    }
                }
            }

            if (need_join) {
                for (int p = 0; p < n_shexp; ++p) {
                    if (shexp_plans[p].join_idx == i && shexp_plans[p].job != NULL) {
                        bool ok = ggml_ane_prefill_wait_shexp(shexp_plans[p].job, &shexp_ms);
                        shexp_plans[p].job = NULL;
                        if (ok) {
                            ++shexp_ops;
                            ane_n_tokens = shexp_plans[p].cur->ne[1];
                        }
                    }
                }
            }

            if (is_end) {
                seg_start = i;
                break;
            }
            if (is_skip) {
                seg_start = i + 1;
                continue;
            }
            if (is_ffn) {
                const struct ane_ffn_plan * fp = &ffn_plans[ffn_idx];
                struct ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(fp->cur);
                struct ggml_metal_buffer_id bid_y = ggml_metal_get_buffer_id(fp->out);
                id<MTLBuffer> buf_x = (id<MTLBuffer>) bid_x.metal;
                id<MTLBuffer> buf_y = (id<MTLBuffer>) bid_y.metal;
                bool ok = false;
                if (buf_x != nil && buf_x.storageMode == MTLStorageModeShared &&
                    buf_y != nil && buf_y.storageMode == MTLStorageModeShared) {
                    const float * x_ptr = (const float *)((const uint8_t *)buf_x.contents + bid_x.offs);
                    float * y_ptr = (float *)((uint8_t *)buf_y.contents + bid_y.offs);
                    ok = ggml_ane_prefill_run_ffn(fp->layer, fp->out->ne[1], x_ptr, y_ptr, &ane_ms, &xpose_ms);
                }
                if (ok) {
                    ++ffn_ops;
                    ane_n_tokens = fp->out->ne[1];
                } else {
                    fprintf(stderr, "[ane-prefill] ffn_fused failed on layer %d\n", fp->layer);
                    ctx->has_error = true;
                    metal_err = true;
                }
                seg_start = i + 1;
                continue;
            }
            if (is_ane) {
                const struct ggml_tensor * op = gf->nodes[i];
                struct ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(op->src[1]);
                struct ggml_metal_buffer_id bid_y = ggml_metal_get_buffer_id(op);
                id<MTLBuffer> buf_x = (id<MTLBuffer>) bid_x.metal;
                id<MTLBuffer> buf_y = (id<MTLBuffer>) bid_y.metal;
                bool ok = false;
                if (buf_x != nil && buf_x.storageMode == MTLStorageModeShared &&
                    buf_y != nil && buf_y.storageMode == MTLStorageModeShared) {
                    const float * x_ptr = (const float *)((const uint8_t *)buf_x.contents + bid_x.offs);
                    float * y_ptr = (float *)((uint8_t *)buf_y.contents + bid_y.offs);
                    ok = ggml_ane_prefill_run(op, x_ptr, y_ptr, &ane_ms, &xpose_ms);
                }
                if (ok) {
                    ++ane_ops;
                    ane_n_tokens = op->ne[1];
                } else {
                    submit_metal(i, i + 1, (i + 1 < gf->n_nodes) ? YES : NO);
                }
                seg_start = i + 1;
                continue;
            }
            seg_start = i;
        }

        for (int p = 0; p < n_shexp; ++p) {
            if (shexp_plans[p].job != NULL) {
                ggml_ane_prefill_wait_shexp(shexp_plans[p].job, NULL);
                shexp_plans[p].job = NULL;
            }
        }
        free(skip_node);

        if (metal_err) {
            return GGML_STATUS_FAILED;
        }

        if (ane_ops > 0 || ffn_ops > 0 || shexp_ops > 0) {
            const char * quiet = getenv("LLAMA_MOE_QUIET");
            const char * vb = getenv("LLAMA_ANE_VERBOSE");
            if ((vb && vb[0] != '\0' && vb[0] != '0') || (quiet && strcmp(quiet, "0") == 0)) {
                fprintf(stderr, "[ane-prefill] N=%lld proj=%d ffn=%d shexp_async=%d ane=%.1fms xpose=%.1fms shexp_bg=%.1fms\n",
                        (long long) ane_n_tokens, ane_ops, ffn_ops, shexp_ops, ane_ms, xpose_ms, shexp_ms);
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (ggml_ane_prefill_enabled()) {
        if (!ggml_ane_prefill_thermal_ok()) {
            if (ggml_ane_prefill_has_loaded_models()) {
                ggml_ane_prefill_release_models_async();
            }
        } else {
            bool has_ane = false;
            int64_t max_batch = 0;
            const int64_t min_tok = ggml_ane_prefill_min_tokens();
            for (int i = 0; i < gf->n_nodes; ++i) {
                const struct ggml_tensor * nd = gf->nodes[i];
                if (!nd) continue;
                if (nd->op == GGML_OP_MUL_MAT || nd->op == GGML_OP_MUL_MAT_ID) {
                    if (nd->ne[1] > max_batch) max_batch = nd->ne[1];
                }
                if (ggml_ane_prefill_can_run(nd)) {
                    has_ane = true;
                    break;
                }
                if (nd->op == GGML_OP_MUL && nd->ne[1] >= min_tok && strncmp(nd->name, "ffn_shexp_gated-", 16) == 0) {
                    if (ggml_ane_prefill_has_shexp(atoi(nd->name + 16))) {
                        has_ane = true;
                        break;
                    }
                }
                if (nd->op == GGML_OP_MUL_MAT && nd->ne[1] >= min_tok && nd->src[0]) {
                    int fl = ane_parse_blk_layer_suffix(nd->src[0]->name, ".ffn_down.weight");
                    if (fl >= 0 && ggml_ane_prefill_has_ffn(fl)) {
                        has_ane = true;
                        break;
                    }
                }
            }
            if (has_ane) {
                return ggml_metal_graph_compute_ane_hybrid(ctx, gf);
            }
            if (max_batch > 0 && max_batch <= 8 && ggml_ane_prefill_has_loaded_models()) {
                ggml_ane_prefill_release_models_async();
            }
        }
    }

    // number of nodes encoded by the main thread (empirically determined)

    int n_main = MAX(64, 0.1*gf->n_nodes);
    // Keep the shared-expert prefix in a command buffer without an I/O dependency.
    bool ready_prefix = false;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (strstr(gf->nodes[i]->name, "ffn_shexp") != NULL) ready_prefix = true;
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
            if (ready_prefix && i > 0) n_main = i;
            break;
        }
    }

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_nodes_0 are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        ctx->n_nodes_0 = MIN(n_main, gf->n_nodes);
        ctx->n_nodes_1 = gf->n_nodes - ctx->n_nodes_0;

        ctx->n_nodes_per_cb = (ctx->n_nodes_1 + ctx->n_cb - 1) / ctx->n_cb;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            ctx->capture_compute = -1;

            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error]) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s'\n", __func__, [[error localizedDescription] UTF8String]);
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    return GGML_STATUS_FAILED;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    return GGML_STATUS_ABORTED;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            ctx->capture_started = false;
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {

        // Readiness is an external dependency: the generic memory-only reorder
        // cannot move late kernels into the ready prefix's command buffer.
        int boundary = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID && gf->nodes[i]->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) {
                boundary = i;
                break;
            }
        }
        if (boundary > 0) {
            struct ggml_cgraph ready = ggml_graph_view(gf, 0, boundary);
            struct ggml_cgraph late = ggml_graph_view(gf, boundary, gf->n_nodes);
            ggml_graph_optimize(&ready);
            ggml_graph_optimize(&late);
        } else {
            ggml_graph_optimize(gf);
        }
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        const int n_nodes_0 = ctx->n_nodes_0;
        const int n_nodes_1 = ctx->n_nodes_1;

        const int n_nodes_per_cb = ctx->n_nodes_per_cb;

        int idx_start = 0;
        int idx_end   = n_nodes_0;

        if (cb_idx < n_cb_l) {
            idx_start = n_nodes_0 + (                                         (cb_idx + 0) * n_nodes_per_cb);
            idx_end   = n_nodes_0 + (MIN((cb_idx == n_cb_l - 1) ? n_nodes_1 : (cb_idx + 1) * n_nodes_per_cb, n_nodes_1));
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;


        // Queue a GPU-side dependency before creating the compute encoder.
        // Host encoding and later independent work can proceed immediately.
        void * previous = NULL;
        for (int i = idx_start; i < idx_end; ++i) {
            const struct ggml_tensor * op = ctx->gf->nodes[i];
            if (op->op == GGML_OP_MUL_MAT_ID && op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_RESIDENT) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(op->src[0]->data, &value);
                if (ticket && ticket != previous) {
                    les_io_encode_wait(ticket, value, cmd_buf);
                    previous = ticket;
                }
            }
        }

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            idx_start,
            idx_end,
            ctx->use_fusion,
            ctx->use_concurrency,
            ctx->capture_compute,
            ctx->debug_graph,
            ctx->debug_fusion);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
