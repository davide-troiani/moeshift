#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#if defined(GGML_USE_ACCELERATE) && defined(__aarch64__)
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#endif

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

    id<MTLBuffer> panels;
    id<MTLBuffer> router;
    id<MTLSharedEvent> mapped;
    uint64_t router_value;
    int decode_rows;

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
    [ctx->panels release];
    [ctx->router release];
    [ctx->mapped release];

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

// Keep published IDs, CPU-mapped slots and GPU-resolved hits in three
// separate regions, away from graph scratch still in use by Metal.
enum { QWEN4_ROUTER_WORDS = 64, QWEN4_ROUTER_BYTES = QWEN4_ROUTER_WORDS * sizeof(uint32_t) };

static bool is_decode_map(const struct ggml_tensor * t) {
    return (t->op == GGML_OP_MAP_CUSTOM1 || t->op == GGML_OP_MAP_CUSTOM2) &&
           t->op_params[GGML_MOE_SLOT_MARKER_PARAM] == GGML_MOE_SLOT_MARKER &&
           t->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_MOE_PIPELINE;
}

static int next_decode_map(struct ggml_cgraph * gf, int from) {
    for (int i = from; i < gf->n_nodes; ++i) {
        if (is_decode_map(gf->nodes[i])) return i;
    }
    return gf->n_nodes;
}

static int next_missing(struct ggml_cgraph * gf, int from, int end) {
    for (int i = from; i < end; ++i) {
        struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT_ID && t->op_params[GGML_MOE_PHASE_PARAM] == GGML_MOE_PHASE_MISSING) return i;
    }
    return end;
}

static void encode_ops(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end,
                       id<MTLCommandBuffer> cmd, size_t offset) {
    ggml_metal_op_t ops = ggml_metal_op_init(ctx->dev, cmd, gf, first, end, ctx->use_fusion,
            ctx->use_concurrency, ctx->capture_started, ctx->debug_graph, ctx->debug_fusion);
    if (offset) ggml_metal_op_qwen4(ops, (struct ggml_metal_buffer_id) { ctx->router, offset }, ctx->decode_rows);
    for (int i = 0; i < ggml_metal_op_n_nodes(ops);) {
        const int n = ggml_metal_op_encode(ops, i);
        GGML_ASSERT(n > 0);
        i += n;
    }
    ggml_metal_op_free(ops);
}

static id<MTLCommandBuffer> encode_range(ggml_metal_t ctx, struct ggml_cgraph * gf, int first, int end, bool ahead) {
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
    if (first > 0 && is_decode_map(gf->nodes[first-1])) {
        [cmd encodeWaitForEvent:ctx->mapped value:ctx->router_value];
    }
    const int missing = next_missing(gf, first, end);
    if (missing < end) {
        uint64_t value = 0;
        void * ticket = les_io_lookup(gf->nodes[missing]->src[0]->data, &value);
        if (ticket) les_io_encode_wait(ticket, value + ahead, cmd);
    }
    encode_ops(ctx, gf, first, end, cmd, QWEN4_ROUTER_BYTES);
    return cmd;
}

// Prepare the shared and resident work while the previous router runs.
// Only the small ID mapping needs the router result on the CPU.
static enum ggml_status decode_layers(ggml_metal_t ctx, struct ggml_cgraph * gf, int map) {
    @autoreleasepool {
        [ctx->panels release];
        ctx->panels = nil;
        ctx->decode_rows = gf->nodes[map]->ne[1];
        if (!ctx->router) {
            id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
            ctx->router = [device newBufferWithLength:3*QWEN4_ROUTER_BYTES options:MTLResourceStorageModeShared];
            if (ctx->router) ctx->mapped = [device newSharedEvent];
        }
        if (!ctx->router || !ctx->mapped) {
            GGML_LOG_ERROR("%s: failed to allocate router synchronization resources\n", __func__);
            return GGML_STATUS_ALLOC_FAILED;
        }
        const char * name = "kernel_qwen4_publish";
        struct ggml_metal_pipeline_with_params pub = ggml_metal_library_get_pipeline(ctx->lib, name);
        if (!pub.pipeline) pub = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
        if (!pub.pipeline) return GGML_STATUS_FAILED;
        id<MTLCommandBuffer> prev = encode_range(ctx, gf, 0, map, false);
        while (map < gf->n_nodes) {
            struct ggml_tensor * t = gf->nodes[map];
            struct ggml_tensor * src = t->src[0];
            struct ggml_tensor * pred = t->op == GGML_OP_MAP_CUSTOM2 ? t->src[1] : NULL;
            uint32_t n = ggml_nelements(src);
            uint32_t count = n + (pred ? ggml_nelements(pred) : 0);
            GGML_ASSERT(count <= QWEN4_ROUTER_WORDS && ggml_nbytes(t) <= QWEN4_ROUTER_BYTES);
            const int end = next_decode_map(gf, map + 1);
            const int split = next_missing(gf, map + 1, end);
            int32_t * table = NULL;
            if (t->op_params[8] == GGML_QWEN4_HITS && split < end) {
                memcpy(&table, t->op_params + 9, sizeof(table));
            }
            // One atomic word per ID. The generation and ID are observed together,
            // so the host never reads the router's temporary graph buffers.
            // NemoChonk selects among 512 experts. Reserve nine low bits for the ID.
            const uint32_t id_mask = 511u;
            uint32_t args[2] = { n, (uint32_t)(++ctx->router_value << 9) };
            struct ggml_metal_buffer_id mailbox = {ctx->router, 0};
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(prev, false);
            ggml_metal_encoder_set_pipeline(enc, pub);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(pred ? pred : src), 1);
            ggml_metal_encoder_set_buffer(enc, mailbox, 2);
            ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 3);
            int32_t none = -1;
            const size_t experts = t->op_params[11] == 512 ? 512 : 256;
            ggml_metal_encoder_set_bytes(enc, table ? table : &none, table ? experts*sizeof(int32_t) : sizeof(none), 4);
            uint32_t hits = table != NULL;
            ggml_metal_encoder_set_bytes(enc, &hits, sizeof(hits), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, count, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            if (table) {
                encode_ops(ctx, gf, map + 1, split, prev, 2*QWEN4_ROUTER_BYTES);
            }
            [prev commit];
            [ctx->cmd_bufs_ext addObject:[prev retain]];
            id<MTLCommandBuffer> ready = prev;
            if (!table) {
                ready = encode_range(ctx, gf, map + 1, split, false);
                [ready commit];
                [ctx->cmd_bufs_ext addObject:[ready retain]];
            }
            uint64_t epoch = 0;
            void * data = split < end ? gf->nodes[split]->src[0]->data : NULL;
            void * ticket = les_io_lookup(data, &epoch);
            // A demand read advances its layer's event once. On an all-hit
            // layer we signal that same value ourselves after mapping the IDs.
            id<MTLCommandBuffer> late = ticket ? encode_range(ctx, gf, split, end, true) : nil;
            const int64_t start = ggml_time_us();
            int32_t ids[QWEN4_ROUTER_WORDS];
            uint32_t * words = ctx->router.contents;
            struct ggml_tensor slots = *t;
            // A standalone router graph returns its map as a regular tensor.
            // In split decode, both expert phases read the shared slot list.
            if (split < end) {
                slots.buffer = NULL;
                slots.data = words + QWEN4_ROUTER_WORDS;
            }
            for (int j = 0; j < (int) count;) {
                uint32_t word = __atomic_load_n(words + j, __ATOMIC_ACQUIRE);
                if ((word & ~id_mask) == args[1]) {
                    ids[j++] = word & id_mask;
                    continue;
                }
                if (ggml_time_us() - start > 3000) {
                    [prev waitUntilCompleted];
                    if (prev.status != MTLCommandBufferStatusCompleted ||
                            (__atomic_load_n(words + j, __ATOMIC_ACQUIRE) & ~id_mask) != args[1]) {
                        GGML_LOG_ERROR("%s: failed to read router IDs, Metal status %d\n", __func__, (int) prev.status);
                        memset(slots.data, 0, ggml_nbytes(t));
                        ctx->mapped.signaledValue = ctx->router_value;
                        ctx->cmd_buf_last = ready;
                        ctx->has_error = true;
                        return GGML_STATUS_FAILED;
                    }
                }
            }
            struct ggml_tensor input = *src;
            input.buffer = NULL;
            input.data = ids;
            if (t->op == GGML_OP_MAP_CUSTOM1) {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                p.fun(&slots, &input, 0, 1, p.userdata);
            } else {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, t->op_params, sizeof(p));
                struct ggml_tensor prediction = *pred;
                prediction.buffer = NULL;
                prediction.data = ids + n;
                p.fun(&slots, &input, &prediction, 0, 1, p.userdata);
            }
            if (!table) ctx->mapped.signaledValue = ctx->router_value;
            if (ticket) {
                uint64_t next;
                les_io_lookup(data, &next);
                if (epoch == next) les_io_signal(ticket, les_io_begin(ticket));
            }
            prev = late ? late : encode_range(ctx, gf, split, end, false);
            map = end;
        }
        [prev commit];
        [ctx->cmd_bufs_ext addObject:[prev retain]];
        ctx->cmd_buf_last = prev;
    }
    return GGML_STATUS_SUCCESS;
}

#if defined(GGML_USE_ACCELERATE) && defined(__aarch64__)
static bool nemo_project(const struct ggml_tensor * t) {
    const bool routed = t->op == GGML_OP_MUL_MAT_ID && t->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_QWEN4_TILES &&
        t->src[0]->type == GGML_TYPE_MXFP4 && t->src[0]->ne[2] == 512 && t->ne[1] == 10 &&
        t->ne[2] >= 2048 && t->ne[2] <= 8192 && t->src[1]->type == GGML_TYPE_F32 &&
        (t->src[1]->ne[1] == 1 || t->src[1]->ne[1] == 10) && ggml_is_contiguous(t->src[2]) &&
        ggml_backend_buffer_is_host_addressable(t->src[2]->buffer) && ggml_is_contiguous(t->src[1]) &&
        ((t->ne[0] == 4096 && t->src[0]->ne[0] == 768) || (t->ne[0] == 768 && t->src[0]->ne[0] == 4096));
    return (routed || (t->op == GGML_OP_MUL_MAT && t->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_NEMO_PROJECT)) &&
        ggml_backend_buffer_is_host_addressable(t->buffer) &&
        ggml_backend_buffer_is_host_addressable(t->src[0]->buffer) &&
        ggml_backend_buffer_is_host_addressable(t->src[1]->buffer);
}

static void nemo_sgemm(const struct ggml_tensor * op, int first, float * temp) {
    const int m = op->ne[1] - first;
    const int n = op->ne[0];
    const int k = op->src[0]->ne[0];
    const float * src = (const float *) op->src[1]->data + (size_t) first*k;
    float * dst = (float *) op->data + (size_t) first*n;
    float * a = temp;
    float * b = a + (size_t) m*k;
    const uint8_t * w = op->src[0]->data;
    dispatch_apply(24, DISPATCH_APPLY_AUTO, ^(size_t ith) {
        const int n0 = n*ith/24;
        const int n1 = n*(ith+1)/24;
        for (int i = n0*k/32; i < n1*k/32; ++i) {
            const uint8_t * q = w + i*34;
            const float16x8_t d = vld1q_dup_f16((const __fp16 *)q);
            for (int j = 0; j < 32; j += 8) {
                int16x8_t v = vmovl_s8(vld1_s8((const int8_t *)q + j + 2));
                float16x8_t y = vmulq_f16(vcvtq_f16_s16(v), d);
                vst1q_f32(b + i*32 + j, vcvt_f32_f16(vget_low_f16(y)));
                vst1q_f32(b + i*32 + j + 4, vcvt_f32_f16(vget_high_f16(y)));
            }
        }
        // Match the half inputs of the Metal matrix kernel.
        const int lo = m*ith/24*k, hi = m*(ith+1)/24*k;
        for (int i = lo; i < hi; i += 4) {
            vst1q_f32(a + i, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(src + i))));
        }
    });
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, a, k, b, k, 0, dst, n);
}

// The densest experts have enough rows to amortize a CPU matrix multiplication.
// Fill the existing compact Metal tile list with the remaining routes.
struct nemo_expert {
    int id, count, start;
};

static int nemo_routes(struct ggml_tensor * t, struct nemo_expert * experts, int * routes) {
    const int * ids = (const int *) t->src[2]->data;
    const int n = t->ne[2]*10;
    int pos[512] = {0};
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT((unsigned) ids[i] < 512);
        ++pos[ids[i]];
    }
    int begin = 0;
    for (int e = 0; e < 512; ++e) {
        experts[e] = (struct nemo_expert){e, pos[e], begin};
        pos[e] = begin;
        begin += experts[e].count;
    }
    for (int i = 0; i < n; ++i) routes[pos[ids[i]]++] = i;
    qsort_b(experts, 512, sizeof(*experts), ^int(const void * a, const void * b) {
        return ((const struct nemo_expert *) b)->count - ((const struct nemo_expert *) a)->count;
    });
    int cpu = 0, rows = 0;
    while (cpu < 512 && rows < n*3/10 && experts[cpu].count >= 256 && experts[cpu].count <= t->ne[2]) {
        rows += experts[cpu++].count;
    }
    int * used = (int *) ((char *) t->data + ggml_nbytes(t));
    int * tiles = (int *) ((char *) used + ggml_metal_op_mul_mat_id_extra_tpe(t));
    int nt = 0;
    for (int e = cpu; e < 512; ++e) {
        for (int i = 0; i < experts[e].count; i += 32) {
            const int count = MIN(32, experts[e].count-i);
            tiles[nt*33] = (count<<9) | experts[e].id;
            memcpy(tiles + nt*33 + 1, routes + experts[e].start + i, count*sizeof(int));
            ++nt;
        }
    }
    *used = nt;
    return cpu;
}

static void nemo_sgemm_id(const struct ggml_tensor * t, const struct nemo_expert * experts, int cpu,
                          const int * routes, float * temp) {
    const int n = t->ne[0], k = t->src[0]->ne[0];
    const int stride = t->src[1]->ne[1] == 1 ? 10 : 1;
    const float * src = (const float *) t->src[1]->data;
    float * dst = (float *)t->data;
    for (int e = 0; e < cpu; ++e) {
        const int m = experts[e].count;
        const int * ids = routes + experts[e].start;
        float * a = temp;
        float * b = a + m*k;
        float * c = b + n*k;
        const uint8_t * w = (const uint8_t *) t->src[0]->data + experts[e].id*t->src[0]->nb[2];
        dispatch_apply(24, DISPATCH_APPLY_AUTO, ^(size_t ith) {
            const int8x16_t table = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            const int lo = n*k/32*ith/24, hi = n*k/32*(ith+1)/24;
            for (int i = lo; i < hi; ++i) {
                const uint8_t * block = w + i*17;
                const uint8x16_t data = vld1q_u8(block+1);
                const float32x4_t scale = vdupq_n_f32(GGML_E8M0_TO_FP32_HALF(*block));
                for (int j = 0; j < 2; ++j) {
                    const int8x16_t v = vqtbl1q_s8(table, j ? vshrq_n_u8(data, 4) : vandq_u8(data, vdupq_n_u8(15)));
                    for (int p = 0; p < 2; ++p) {
                        const int16x8_t s = vmovl_s8(p ? vget_high_s8(v) : vget_low_s8(v));
                        for (int r = 0; r < 2; ++r) {
                            const int32x4_t z = vmovl_s16(r ? vget_high_s16(s) : vget_low_s16(s));
                            const float32x4_t y = vmulq_f32(scale, vcvtq_f32_s32(z));
                            vst1q_f32(b+i*32+j*16+p*8+r*4, vcvt_f32_f16(vcvt_f16_f32(y)));
                        }
                    }
                }
            }
            const int r0 = m*ith/24, r1 = m*(ith+1)/24;
            for (int i = r0; i < r1; ++i) {
                const float * x = src + (ids[i]/stride)*k;
                for (int j = 0; j < k; j+=4) vst1q_f32(a + i*k+j, vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(x+j))));
            }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, a, k, b, k, 0, c, n);
        dispatch_apply(16, DISPATCH_APPLY_AUTO, ^(size_t ith) {
            const int r0 = m*ith/16, r1 = m*(ith+1)/16;
            for (int i = r0; i < r1; ++i) memcpy(dst + ids[i]*n, c + i*n, n*sizeof(float));
        });
    }
}

static enum ggml_status nemo_graph(ggml_metal_t ctx, struct ggml_cgraph * gf, float * temp) {
    ggml_metal_synchronize(ctx);
    if (ctx->has_error) return GGML_STATUS_FAILED;
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    for (int first = 0; first < gf->n_nodes;) {
        if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) return GGML_STATUS_ABORTED;
        struct ggml_tensor * t = gf->nodes[first];
        const bool split = nemo_project(t);
        int end = first + 1;
        while (!split && end < gf->n_nodes && !nemo_project(gf->nodes[end])) ++end;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
            struct ggml_tensor gpu, x;
            struct ggml_cgraph part = *gf;
            struct ggml_tensor * list[] = { &gpu };
            const bool routed = split && t->op == GGML_OP_MUL_MAT_ID;
            struct nemo_expert experts[512];
            int cpu_experts = 0;
            if (split) {
                gpu = *t;
                if (routed) {
                    cpu_experts = nemo_routes(t, experts, (int *)temp);
                    gpu.op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_ROUTED;
                } else {
                    x = *t->src[1];
                    x.ne[1] = gpu.ne[1] = (t->ne[1]*2/3 + 31)/32*32;
                    gpu.src[1] = &x;
                }
                part.nodes = list;
                part.n_nodes = 1;
            }
            ggml_metal_op_t ops = ggml_metal_op_init(ctx->dev, cmd, &part, split ? 0 : first, split ? 1 : end,
                    ctx->use_fusion, ctx->use_concurrency, 0, ctx->debug_graph, ctx->debug_fusion);
            for (int i = 0; i < ggml_metal_op_n_nodes(ops);) {
                const int n = ggml_metal_op_encode(ops, i);
                GGML_ASSERT(n > 0);
                i += n;
            }
            ggml_metal_op_free(ops);
            [cmd commit];
            if (routed) nemo_sgemm_id(t, experts, cpu_experts, (int *)temp, temp + t->ne[2]*10);
            else if (split) nemo_sgemm(t, gpu.ne[1], temp);
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: Metal prefill failed: %s\n", __func__, cmd.error.localizedDescription.UTF8String);
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
        }
        first = end;
    }
    return GGML_STATUS_SUCCESS;
}
#endif

static enum ggml_status compute_graph(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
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

#if defined(GGML_USE_ACCELERATE) && defined(__aarch64__)
    // Split large Nano projections on unified memory. Reuse a single temporary
    // across the graph and release it before the decode windows become active.
    size_t scratch = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (nemo_project(t)) {
            size_t bytes = t->op == GGML_OP_MUL_MAT_ID ?
                sizeof(float)*(4096*768 + (4096 + 768 + 10)*t->ne[2]) :
                sizeof(float)*t->src[0]->ne[0]*(t->ne[0] + (t->ne[1]+2)/3);
            scratch = MAX(scratch, bytes);
        }
    }
    if (scratch) {
        float * tmp = malloc(scratch);
        if (tmp) {
            enum ggml_status status = nemo_graph(ctx, gf, tmp);
            free(tmp);
            return status;
        }
    }
#endif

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

#if defined(__aarch64__) && TARGET_OS_OSX && __has_include(<arm_sme.h>)
#include <arm_sme.h>
#include <arm_neon.h>
#include <stdatomic.h>
#include <sys/sysctl.h>

__attribute__((target("sme"))) __arm_locally_streaming
static bool sme_512(void) {
    return svcntw() == 16;
}

// These partitions are tuned for M4 Pro with shared, CPU-visible storage.
// HY splits up to 13/32 of its 16 routes. Nano can skip zero down activations.
enum { SME_EXPERTS = 16 };
static int sme_tiles(const struct ggml_tensor * op) {
    const int rows = (int)op->ne[2];
    if (op->ne[1] == 16) return rows*13/64;
    return op->ne[1] != 10 ? rows*7/64 : op->ne[0] == 768 ? rows*22/128 : rows*17/128;
}
static int sme_experts(int active) { return active == 16 ? 64 : active == 10 ? 32 : SME_EXPERTS; }

static bool sme_device(ggml_metal_device_t dev) {
    const struct ggml_metal_device_props * props = ggml_metal_device_get_props(dev);
    if (props->device_id != GGML_METAL_DEVICE_M4_PRO || !props->has_simdgroup_mm ||
            !props->use_shared_buffers || props->has_tensor) return false;

    static dispatch_once_t once;
    static bool supported;
    dispatch_once(&once, ^{
        int sme = 0;
        size_t size = sizeof(sme);
        supported = sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, NULL, 0) == 0 && sme && sme_512();
    });
    return supported;
}

static bool compact_sme(const struct ggml_tensor * op) {
    if (op->op == GGML_OP_MUL_MAT_ID) return op->ne[1] == 10 || op->ne[1] == 16;
    return op->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_HY_PREFILL ||
           op->src[0]->ne[0] == 3072 || op->ne[0] == 3072;
}

static int sme_columns(const struct ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return 0;
    const bool routed = op->op == GGML_OP_MUL_MAT_ID;
    const int64_t n = op->ne[routed ? 2 : 1];
    const bool compact = compact_sme(op);
    const int kind = op->op_params[GGML_MOE_PIPELINE_PARAM];
    if (kind != GGML_QWEN4_TILES && kind != GGML_NEMO_PROJECT && kind != GGML_HY_PREFILL) return 0;
    const bool q8 = op->src[0]->type == GGML_TYPE_Q8_0 &&
            (routed ? op->ne[1] == 8 : kind == GGML_NEMO_PROJECT || op->src[0]->ne[0] == 2048);
    if (n < 1024 || n > (compact || q8 ? 8192 : 4096) ||
            op->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[1]) ||
            !ggml_is_contiguous_rows(op->src[0]) || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
            op->src[0]->nb[1] != ggml_row_size(op->src[0]->type, op->src[0]->ne[0])) return 0;
    const int64_t k = op->src[0]->ne[0], m = op->ne[0];
    if (routed) {
        const bool hy = op->ne[1] == 16;
        const int experts = compact ? 512 : 256;
        const int used = hy ? 16 : compact ? 10 : 8;
        const int hidden = hy ? 1536 : compact ? 4096 : 512;
        const int latent = hy ? 1536 : compact ? 768 : 2048;
        if (op->src[0]->ne[2] != experts || op->ne[1] != used || op->ne[3] != 1 ||
                op->op_params[GGML_MOE_PHASE_PARAM] != GGML_MOE_PHASE_ALL ||
                op->src[2]->type != GGML_TYPE_I32 || op->src[2]->ne[0] != used || !ggml_is_contiguous(op->src[2]) ||
                op->src[0]->nb[2] > UINT32_MAX/experts ||
                !((k == latent && m == hidden && op->src[1]->ne[1] == 1) ||
                  (k == hidden && m == latent && op->src[1]->ne[1] == used))) return 0;
    } else if (kind == GGML_HY_PREFILL) {
        if (!ggml_is_matrix(op) || !(((k == 3072 || k == 1024) && (m == 8192 || m == 16384)) ||
                ((k == 8192 || k == 16384) && m == 3072))) return 0;
    } else if (!ggml_is_matrix(op) ||
            !((k == 3072 && (m == 1536 || m == 3072 || m == 4096 || m == 4608 || m == 9216 || m == 12288)) ||
              ((k == 1536 || k == 12288 || k == 4096) && m == 3072) ||
              (k == 2048 && (m == 12288 || m == 8192 || (q8 && m == 4096))) || (k == 4096 && m == 2048) ||
              (k == 8192 && m == 260 && op->src[0]->type == GGML_TYPE_Q8_0))) return 0;
    switch (op->src[0]->type) {
        case GGML_TYPE_Q1_0: return routed && op->ne[1] == 16 ? (int)m : 0;
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q8_0: break;
        default: return 0;
    }
    if (routed) return (int)m;
    if (compact) return (int)((m*25 + 4096)/8192)*128;
    // Leave whole 64-column tiles on Metal. The final HC panel contains
    // four valid columns after the two complete 32-column SME panels.
    if (m == 260) return 96;
    if (m == 4096) return 1664;
    if (k == 4096) return 896;
    return m == 12288 ? 5120 : 3328;
}

size_t ggml_metal_sme_scratch(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    int cols = sme_columns(op);
    if (!cols || compact_sme(op) || !sme_device(dev)) return 0;
    int rows = (int)op->ne[1];
    if (op->op == GGML_OP_MUL_MAT_ID) {
        cols *= SME_EXPERTS;
        rows = sme_tiles(op)*32;
    }
    return sizeof(__fp16)*op->src[0]->ne[0]*(cols + GGML_PAD(rows, 32));
}

// Send full tiles from the busiest experts to SME. The existing compact
// Metal kernel handles the tails and the other experts in the same pass.
static int split_routes(const uint32_t * ids, int n, int experts, int active, int limit, uint32_t * table, uint32_t * cpu, int * packed) {
    uint32_t * gpu = table + experts;
    int count[512] = {0}, take[512] = {0}, start[512], base[512];
    for (int i = 0; i < active*n; ++i) {
        if (ids[i] >= (unsigned) experts) return -1;
        ++count[ids[i]];
    }
    int used = 0;
    *packed = 0;
    for (int j = 0; j < sme_experts(active) && used < limit; ++j) {
        int best = -1;
        for (int i = 0; i < experts; ++i) {
            if (!take[i] && count[i] >= 32 && (best < 0 || count[i] > count[best])) best = i;
        }
        if (best < 0) break;
        table[1 + j] = best;
        *packed = j+1;
        start[best] = used;
        take[best] = MIN(count[best]/32, limit-used)*32;
        for (int t = 0; t < take[best]; t += 32) cpu[33*used++] = (32 << 8) | j;
    }
    int tiles = 0;
    for (int i = 0; i < experts; ++i) {
        base[i] = tiles;
        for (int j = take[i]; j < count[i]; j += 32) gpu[33*tiles++] = (MIN(32, count[i]-j) << 9) | i;
        count[i] = 0;
    }
    table[0] = tiles;
    for (int i = 0; i < active*n; ++i) {
        const int e = ids[i], j = count[e]++;
        if (j < take[e]) cpu[(start[e] + j/32)*33 + j%32 + 1] = i;
        else gpu[(base[e] + (j-take[e])/32)*33 + j%32 + 1] = i;
    }
    return used;
}

// Each 32x32 tile keeps one FP32 accumulator per output. The widening
// FP16 outer product groups pairs of terms and changes the rounding.
// With steps, only those n_steps columns of x are multiplied: the others are zero.
__attribute__((target("sme"))) __arm_new("za") __arm_locally_streaming
static void sme_rows(const __fp16 * a, const __fp16 * w, float * dst, int k, int cols, int column, int rows, int stride, const uint32_t * routes, const uint16_t * steps, int n_steps) {
    const svbool_t all = svptrue_b32();
    for (int j = column; j < MIN(cols, column + 128); j += 32) {
        const __fp16 * b = w + (size_t)j*k;
        svzero_za();
        for (int q = 0; q < n_steps; ++q) {
            const int p = steps ? steps[q] : q;
            const svfloat16_t xx = svld1_f16(svptrue_b16(), a + p*32);
            const svfloat16_t ww = svld1_f16(svptrue_b16(), b + p*32);
            const svfloat32_t x0 = svcvt_f32_f16_x(all, xx);
            const svfloat32_t x1 = svcvtlt_f32_f16_x(all, xx);
            const svfloat32_t w0 = svcvt_f32_f16_x(all, ww);
            const svfloat32_t w1 = svcvtlt_f32_f16_x(all, ww);
            svmopa_za32_f32_m(0, all, all, x0, w0);
            svmopa_za32_f32_m(1, all, all, x0, w1);
            svmopa_za32_f32_m(2, all, all, x1, w0);
            svmopa_za32_f32_m(3, all, all, x1, w1);
        }
        for (int r = 0; r < MIN(16, rows); ++r) {
            float * y = dst + (size_t)(routes ? routes[r] : r)*stride + j;
            if (cols == 96 && j == 64) {
                const svbool_t tail = svwhilelt_b32((uint32_t)0, (uint32_t)4);
                svst1_hor_za32(0, r, tail, y);
                if (r+16 < rows) svst1_hor_za32(2, r, tail, y+16*stride);
                continue;
            }
            svst1_hor_za32(0, r, all, y);
            svst1_hor_za32(1, r, all, y + 16);
            if (r+16 < rows) {
                float * z = dst + (size_t)(routes ? routes[16+r] : r+16)*stride + j;
                svst1_hor_za32(2, r, all, z);
                svst1_hor_za32(3, r, all, z + 16);
            }
        }
    }
}

// Columns of a 32-row panel with at least one nonzero activation.
static int sme_steps(const __fp16 * x, int k, uint16_t * steps) {
    int n = 0;
    for (int p = 0; p < k; ++p) {
        const uint16x8x4_t v = vld1q_u16_x4((const uint16_t *)(x + p*32));
        steps[n] = (uint16_t)p;
        n += vmaxvq_u16(vorrq_u16(vorrq_u16(v.val[0], v.val[1]), vorrq_u16(v.val[2], v.val[3]))) != 0;
    }
    return n;
}

static void sme_part(const __fp16 * x, const __fp16 * w, float * dst, int k, int cols, int rows, int stride, int part, const uint32_t * tiles, bool compact, bool sparse) {
    const int height = cols < 128 ? 64 : 256;
    const int panel = part/((cols+127)/128)*height;
    const int column = part%((cols+127)/128)*128;
    uint16_t steps[12288];
    GGML_ASSERT(!sparse || k <= 12288);
    for (int i = panel; i < MIN(rows, panel + height); i += 32) {
        const uint32_t * tile = tiles ? tiles + i/32*33 : NULL;
        const __fp16 * a = x + (size_t)i*k;
        const int n = sparse ? sme_steps(a, k, steps) : k;
        const bool direct = tile && !compact;
        sme_rows(a, w + (size_t)(tile ? (tile[0] & 255) : 0)*cols*k, direct ? dst : dst + (size_t)i*stride,
                k, cols, column, rows-i, stride, direct ? tile + 1 : NULL, sparse ? steps : NULL, n);
    }
}

static enum ggml_status compute_prefill(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    int start = 0;
    if (ctx->has_error || ctx->capture_compute >= 0 || !sme_device(ctx->dev)) {
        return compute_graph(ctx, gf);
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        int cols = sme_columns(t);
        if (!cols || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        const bool routed = t->op == GGML_OP_MUL_MAT_ID;
        const int n = (int)t->ne[routed ? 2 : 1], stride = (int)t->ne[0], k = (int)t->src[0]->ne[0];
        // The output gate uses the same input as V and is independent of the recurrent update.
        int gate = 0;
        if (!routed && k == 3072 && stride == 1536) {
            int j = i + 1;
            if (j+2 < gf->n_nodes && gf->nodes[j]->op == GGML_OP_MUL_MAT &&
                    gf->nodes[j]->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_NEMO_HC &&
                    gf->nodes[j+1]->op == GGML_OP_RESHAPE) j += 2;
            if (j < gf->n_nodes && gf->nodes[j]->op == GGML_OP_CUSTOM &&
                    gf->nodes[j]->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_NEMO_GDP) {
                gate = j - i;
                cols = stride - 128;
            }
        }
        int rows = n, packed = 1, mapped = 0;
        const int first = stride == 260 ? 192 : stride - cols;
        struct ggml_metal_buffer_id out = ggml_metal_get_buffer_id(t);
        id<MTLBuffer> buffer = out.metal;
        if (!buffer || buffer.storageMode != MTLStorageModeShared) continue;
        float * dst = (float *) ((uint8_t *)buffer.contents + out.offs) + first;
        out.offs += ggml_nbytes(t);
        struct ggml_metal_buffer_id table = out, routes = out, slots = {0};
        if (routed) {
            slots = ggml_metal_get_buffer_id(t->src[2]);
            if (!slots.metal || [(id<MTLBuffer>)slots.metal storageMode] != MTLStorageModeShared) continue;
            out.offs += ggml_metal_op_mul_mat_id_extra_tpe(t);
            // Both tile lists fit in the existing ID scratch.
            routes.offs = out.offs + ((n*t->ne[1] + 31)/32 + t->src[0]->ne[2])*33*sizeof(uint32_t);
            out.offs += ggml_metal_op_mul_mat_id_extra_ids(t);
            GGML_ASSERT(routes.offs + sme_tiles(t)*33*sizeof(uint32_t) <= out.offs);
        }
        const bool compact = compact_sme(t);
        size_t panel_bytes = 0;
        struct ggml_metal_pipeline_with_params scatter = {0};
        if (compact) {
            const int limit = routed ? sme_tiles(t)*32 : n;
            panel_bytes = sizeof(__fp16)*k*(cols*(routed ? sme_experts((int)t->ne[1]) : 1) + GGML_PAD(limit,32));
            const size_t bytes = panel_bytes + sizeof(float)*cols*limit;
            if (ctx->panels.length < bytes) {
                [ctx->panels release];
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->panels = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            }
            if (!ctx->panels) continue;
            const char * name = "kernel_nemo_scatter";
            scatter = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!scatter.pipeline) scatter = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
            if (!scatter.pipeline) continue;
            out = (struct ggml_metal_buffer_id){ctx->panels, 0};
            dst = (float *) ((uint8_t *)ctx->panels.contents + panel_bytes);
        } else if (out.offs + ggml_metal_sme_scratch(ctx->dev, t) > buffer.length) continue;
        @autoreleasepool {
            char name[80];
            snprintf(name, sizeof(name), "kernel_qwen4_panels_%s", ggml_type_name(t->src[0]->type));
            struct ggml_metal_pipeline_with_params pack = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!pack.pipeline) pack = ggml_metal_library_compile_pipeline(ctx->lib, name, name, NULL);
            if (!pack.pipeline) continue;
            if (compact && ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) return GGML_STATUS_ABORTED;
            if (compact && start < i) {
                id<MTLCommandBuffer> head = [(id<MTLCommandQueue>)ggml_metal_device_get_queue(ctx->dev) commandBufferWithUnretainedReferences];
                encode_ops(ctx, gf, start, i, head, 0);
                [head commit];
                ctx->cmd_buf_last = head;
                [ctx->cmd_bufs_ext addObject:[head retain]];
            } else if (start < i) {
                struct ggml_cgraph head = ggml_graph_view(gf, start, i);
                enum ggml_status status = compute_graph(ctx, &head);
                ctx->gf = gf;
                if (status != GGML_STATUS_SUCCESS) return status;
            }
            uint32_t * map = (uint32_t *) ((uint8_t *)buffer.contents + table.offs);
            uint32_t * tiles = NULL;
            if (routed) {
                ggml_metal_synchronize(ctx);
                if (ctx->has_error) return GGML_STATUS_FAILED;
                const uint32_t * ids = (const uint32_t *) ((uint8_t *)[(id<MTLBuffer>)slots.metal contents] + slots.offs);
                tiles = (uint32_t *) ((uint8_t *)buffer.contents + routes.offs);
                rows = split_routes(ids, n, (int)t->src[0]->ne[2], (int)t->ne[1], sme_tiles(t), map, tiles, &packed)*32;
                if (rows == 0) {
                    // A valid 512-expert batch may have fewer than 32 rows per expert.
                    start = i;
                    continue;
                }
                if (rows < 0 || !map[0]) {
                    GGML_LOG_ERROR("%s: invalid expert tile list for %s\n", __func__, t->name);
                    return GGML_STATUS_FAILED;
                }
                mapped = (int) map[0];
            }
            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            id<MTLCommandBuffer> prep = [queue commandBuffer];
            if (routed) {
                uint64_t value = 0;
                void * ticket = les_io_lookup(t->src[0]->data, &value);
                if (ticket) les_io_encode_wait(ticket, value, prep);
            }
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(prep, false);
            struct ggml_metal_buffer_id w = ggml_metal_get_buffer_id(t->src[0]);
            w.offs += first*t->src[0]->nb[1];
            uint32_t dims[] = { k, rows, cols*packed, (uint32_t)t->src[0]->nb[1] };
            uint32_t moe[] = { routed ? cols : 0, (uint32_t)t->src[0]->nb[2], (uint32_t)t->src[1]->ne[1], routed ? (int)t->ne[1] : stride - first };
            ggml_metal_encoder_set_pipeline(enc, pack);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, w, 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(t->src[1]), 2);
            ggml_metal_encoder_set_buffer(enc, out, 3);
            ggml_metal_encoder_set_bytes(enc, moe, sizeof(moe), 4);
            ggml_metal_encoder_set_buffer(enc, routed ? table : out, 5);
            ggml_metal_encoder_set_buffer(enc, routed ? routes : out, 6);
            ggml_metal_encoder_dispatch_threadgroups(enc, k/64, (rows + cols*packed + 31)/32, 1, 128, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            [prep commit];

            id<MTLCommandBuffer> mm = [queue commandBuffer];
            const bool relu = compact && routed && i+1 < gf->n_nodes && ctx->use_fusion &&
                gf->nodes[i+1]->op == GGML_OP_CUSTOM && gf->nodes[i+1]->src[0] == t &&
                gf->nodes[i+1]->op_params[GGML_MOE_PIPELINE_PARAM] == GGML_NEMO_RELU_SQR;
            // Read the input before the gated nodes can reuse its memory.
            ggml_metal_op_t op = ggml_metal_op_init(ctx->dev, mm, gf, i, i+1, false, false, false, 0, 0);
            if (routed) ggml_metal_op_mul_mat_id(op, 0, mapped, relu);
            else ggml_metal_op_mul_mat(op, 0, stride-first);
            ggml_metal_op_free(op);
            if (gate) encode_ops(ctx, gf, i+1, i+gate+1, mm, 0);
            [mm commit];
            [prep waitUntilCompleted];
            ggml_metal_synchronize(ctx);
            if (ctx->has_error || prep.status != MTLCommandBufferStatusCompleted) {
                [mm waitUntilCompleted];
                GGML_LOG_ERROR("%s: panel preparation failed for %s\n", __func__, t->name);
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
            const __fp16 * panels = (const __fp16 *) ((uint8_t *)[(id<MTLBuffer>)out.metal contents] + out.offs);
            // These inputs come from a squared ReLU.
            const bool sparse = compact && k == (routed ? 4096 : 12288);
            const int jobs = cols < 128 ? (rows+63)/64 : (cols/128)*((rows+255)/256);
            __block atomic_int next = 0;
            dispatch_apply(5, DISPATCH_APPLY_AUTO, ^(size_t worker) {
                GGML_UNUSED(worker);
                for (;;) {
                    const int part = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed);
                    if (part >= jobs) break;
                    sme_part(panels + packed*cols*k, panels, dst, k, cols, rows, compact ? cols : stride, part, tiles, compact, sparse);
                }
            });
            if (compact) {
                id<MTLCommandBuffer> copy = [queue commandBuffer];
                enc = ggml_metal_encoder_init(copy, false);
                struct ggml_metal_buffer_id target = ggml_metal_get_buffer_id(t);
                target.offs += first*sizeof(float);
                out.offs += panel_bytes;
                uint32_t args[] = { stride/4, routed, relu };
                ggml_metal_encoder_set_pipeline(enc, scatter);
                ggml_metal_encoder_set_buffer(enc, out, 0);
                ggml_metal_encoder_set_buffer(enc, target, 1);
                ggml_metal_encoder_set_buffer(enc, routed ? routes : out, 2);
                ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, cols/128, rows, 1, 32, 1, 1);
                ggml_metal_encoder_end_encoding(enc);
                ggml_metal_encoder_free(enc);
                [copy commit];
                [ctx->cmd_bufs_ext addObject:[mm retain]];
                [ctx->cmd_bufs_ext addObject:[copy retain]];
                ctx->cmd_buf_last = copy;
                i += gate + relu;
                start = i+1;
                continue;
            }
            [mm waitUntilCompleted];
            if (mm.status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: Metal projection failed for %s\n", __func__, t->name);
                ctx->has_error = true;
                return GGML_STATUS_FAILED;
            }
            start = i+1;
        }
    }
    if (start == 0) return compute_graph(ctx, gf);
    if (start == gf->n_nodes) return GGML_STATUS_SUCCESS;
    struct ggml_cgraph tail = ggml_graph_view(gf, start, gf->n_nodes);
    enum ggml_status status = compute_graph(ctx, &tail);
    ctx->gf = gf;
    return status;
}
#else
size_t ggml_metal_sme_scratch(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    return 0;
}
static enum ggml_status compute_prefill(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    return compute_graph(ctx, gf);
}
#endif

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (!ctx->has_error) {
        const int map = next_decode_map(gf, 0);
        if (map < gf->n_nodes) {
            ggml_metal_device_rsets_keep_alive(ctx->dev);
            return decode_layers(ctx, gf, map);
        }
    }
    return compute_prefill(ctx, gf);
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    // The CPU writes these IDs before the preceding command buffer retires.
    // Keep them out of GPU scratch for the entire graph, even without reordering.
    for (int i = next_decode_map(gf, 0); i < gf->n_nodes; i = next_decode_map(gf, i + 1)) {
        ggml_set_input(gf->nodes[i]);
        ggml_set_output(gf->nodes[i]);
    }

    if (ctx->use_graph_optimize) {

        int map = next_decode_map(gf, 0);
        if (map < gf->n_nodes) {
            struct ggml_cgraph head = ggml_graph_view(gf, 0, map);
            ggml_graph_optimize(&head);
            while (map < gf->n_nodes) {
                const int end = next_decode_map(gf, map + 1);
                const int split = next_missing(gf, map + 1, end);
                struct ggml_cgraph ready = ggml_graph_view(gf, map + 1, split);
                struct ggml_cgraph late = ggml_graph_view(gf, split, end);
                ggml_graph_optimize(&ready);
                ggml_graph_optimize(&late);
                map = end;
            }
            return;
        }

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
            ctx->capture_started,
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
