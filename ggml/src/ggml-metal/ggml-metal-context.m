#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"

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
            ctx->use_concurrency, ctx->capture_compute, ctx->debug_graph, ctx->debug_fusion);
    ggml_metal_op_qwen4(ops, (struct ggml_metal_buffer_id) { ctx->router, offset }, ctx->decode_rows);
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
            const int32_t * table = NULL;
            if (t->op_params[8] == GGML_QWEN4_HITS && split < end) {
                memcpy(&table, t->op_params + 9, sizeof(table));
            }
            // One atomic word per ID. The generation and ID are observed together,
            // so the host never reads the router's temporary graph buffers.
            uint32_t args[2] = { n, (uint32_t)(++ctx->router_value << 8) };
            struct ggml_metal_buffer_id mailbox = {ctx->router, 0};
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(prev, false);
            ggml_metal_encoder_set_pipeline(enc, pub);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(pred ? pred : src), 1);
            ggml_metal_encoder_set_buffer(enc, mailbox, 2);
            ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 3);
            int32_t none = -1;
            ggml_metal_encoder_set_bytes(enc, table ? table : &none, table ? 256*sizeof(int32_t) : sizeof(none), 4);
            uint32_t hits = table != NULL;
            ggml_metal_encoder_set_bytes(enc, &hits, sizeof(hits), 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, count, 1, 1);
            ggml_metal_encoder_end_encoding(enc);
            ggml_metal_encoder_free(enc);
            [prev commit];
            [ctx->cmd_bufs_ext addObject:[prev retain]];
            id<MTLCommandBuffer> ready;
            if (table) {
                id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
                ready = [queue commandBufferWithUnretainedReferences];
                encode_ops(ctx, gf, map + 1, split, ready, 2*QWEN4_ROUTER_BYTES);
            } else {
                ready = encode_range(ctx, gf, map + 1, split, false);
            }
            [ready commit];
            [ctx->cmd_bufs_ext addObject:[ready retain]];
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
                if ((word & ~255u) == args[1]) {
                    ids[j++] = word & 255;
                    continue;
                }
                if (ggml_time_us() - start > 3000) {
                    [prev waitUntilCompleted];
                    if (prev.status != MTLCommandBufferStatusCompleted ||
                            (__atomic_load_n(words + j, __ATOMIC_ACQUIRE) & ~255u) != args[1]) {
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

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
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

    const int map = next_decode_map(gf, 0);
    if (map < gf->n_nodes) return decode_layers(ctx, gf, map);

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
