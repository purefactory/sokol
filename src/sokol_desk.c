/* sokol_desk.c — Unified hardware capability probe, backend registry,
 * automatic priority selection, and context lifecycle for libsokol.
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(DESK_OS_EWOKOS)
#include <ewoksys/kernel_tic.h>
#include <g2dclient/g2dclient.h>
#else
#include <time.h>
#endif

#include "sokol/sokol_desk.h"
#include "backends/backend_iface.h"
#include "frame_cache.h"

#define SDESK_MAX_PENDING 2u

typedef struct {
    uint64_t            submit_us;
    sdesk_frame_stats_t stats;
    sdesk_frame_use_t   frame_use;
} sdesk_pending_slot_t;

struct sdesk_ctx {
    const sdesk_backend_ops_t* ops;
    void*                      backend_state;
    sdesk_hw_caps_t            hw_caps;
    uint32_t                   width;
    uint32_t                   height;
    uint32_t                   target_fps;
    bool                       enable_sokol_gfx;
    uint32_t*                  fb_pixels;
    uint32_t                   fb_cap;
    sdesk_pending_slot_t       pending[SDESK_MAX_PENDING];
    uint32_t                   pending_head;
    uint32_t                   pending_count;
    uint32_t                   pipeline_depth;
    bool                       acquired;
    sdesk_frame_cache_t        cache;
    ssc_present_target_t       present;   /* optional direct-present canvas rect */
};

static uint32_t effective_pipeline_depth(const sdesk_ctx_t* ctx) {
    if (!ctx || !ctx->ops) return 1u;
    uint32_t cap = ctx->ops->max_in_flight > 1u ? ctx->ops->max_in_flight : 1u;
    if (cap > SDESK_MAX_PENDING) cap = SDESK_MAX_PENDING;
    uint32_t want = ctx->pipeline_depth > 1u ? ctx->pipeline_depth : 1u;
    return want < cap ? want : cap;
}

/* Ordered by preferred hardware capability when SDESK_BACKEND_AUTO is used. */
static const sdesk_backend_ops_t* const k_backends[] = {
#ifdef SDESK_NATIVE_GPU
    &sdesk_backend_webgpu,
    &sdesk_backend_vulkan,
    &sdesk_backend_gles3,
    &sdesk_backend_metal,
#endif
#if defined(DESK_OS_EWOKOS) && defined(SDESK_EWOK_GLES)
    &sdesk_backend_ewok_gles,
#endif
    &sdesk_backend_sw_neon,
    &sdesk_backend_dummy,
};

static const size_t k_backend_count = sizeof(k_backends) / sizeof(k_backends[0]);

static const sdesk_backend_ops_t* find_backend(sdesk_backend_kind_t kind) {
    for (size_t i = 0; i < k_backend_count; ++i) {
        if (k_backends[i]->kind == kind) {
            return k_backends[i];
        }
    }
    return NULL;
}

static bool ascii_ieq(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

uint64_t sdesk_now_us(void) {
#if defined(DESK_OS_EWOKOS)
    uint64_t ns = 0;
    if (kernel_tic_nsec(&ns) == 0) return ns / 1000ull;
    return kernel_tic_ms(0) * 1000ull;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
#endif
}

const char* sdesk_backend_id(sdesk_backend_kind_t kind) {
    switch (kind) {
        case SDESK_BACKEND_AUTO:    return "auto";
        case SDESK_BACKEND_WEBGPU:  return "webgpu";
        case SDESK_BACKEND_VULKAN:  return "vulkan";
        case SDESK_BACKEND_GLES3:   return "gles3";
        case SDESK_BACKEND_METAL:   return "metal";
        case SDESK_BACKEND_SW_NEON: return "sw";
        case SDESK_BACKEND_DUMMY:   return "dummy";
        default:                    return "unknown";
    }
}

const char* sdesk_backend_label(sdesk_backend_kind_t kind) {
    const sdesk_backend_ops_t* ops = find_backend(kind);
    if (ops) return ops->display_name;
    switch (kind) {
        case SDESK_BACKEND_AUTO:  return "Auto (Best Available)";
        case SDESK_BACKEND_WEBGPU: return "WebGPU";
        case SDESK_BACKEND_VULKAN: return "Vulkan";
        case SDESK_BACKEND_GLES3: return "OpenGL ES 3";
        case SDESK_BACKEND_METAL: return "Metal";
        default:                  return "Unknown Backend";
    }
}

sdesk_backend_kind_t sdesk_parse_backend(const char* name) {
    if (!name || !name[0] || ascii_ieq(name, "auto")) return SDESK_BACKEND_AUTO;
    if (ascii_ieq(name, "webgpu") || ascii_ieq(name, "wgpu")) return SDESK_BACKEND_WEBGPU;
    if (ascii_ieq(name, "vulkan") || ascii_ieq(name, "vk")) return SDESK_BACKEND_VULKAN;
    if (ascii_ieq(name, "gles3") || ascii_ieq(name, "gles") ||
        ascii_ieq(name, "webgl") || ascii_ieq(name, "webgl2") ||
        ascii_ieq(name, "gl")) return SDESK_BACKEND_GLES3;
    if (ascii_ieq(name, "metal")) return SDESK_BACKEND_METAL;
    if (ascii_ieq(name, "sw") || ascii_ieq(name, "neon") ||
        ascii_ieq(name, "cpu") || ascii_ieq(name, "software")) return SDESK_BACKEND_SW_NEON;
    if (ascii_ieq(name, "dummy")) return SDESK_BACKEND_DUMMY;
    return SDESK_BACKEND_AUTO;
}

void sdesk_probe_hardware(sdesk_hw_caps_t* out_caps) {
    if (!out_caps) return;
    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->recommended_backend = SDESK_BACKEND_SW_NEON;

    sdesk_probe_platform(out_caps);

#if defined(DESK_OS_EWOKOS)
    if (has_g2d() == 0) {
        out_caps->caps_mask |= SDESK_CAP_G2D_2D;
        uint32_t ver = 0;
        if (g2d_get_version(&ver) == G2D_OK) {
            out_caps->gpu_ver = ver;
            /* ver == 21 is VideoCore IV (Pi3 / Pi Zero 2 W, no 3D CSD offload). */
            if (ver > 0u && ver != 21u) out_caps->caps_mask |= SDESK_CAP_G2D_PGL3D;
        }
        uint32_t clk = 0;
        if (g2d_get_clock(&clk) == G2D_OK) {
            out_caps->gpu_clock_mhz = (clk >= 1000000u) ? (clk / 1000000u) : clk;
        }
    }
#endif

    /* One adapter enumeration for all native API selections. */
    for (size_t i = 0; i < k_backend_count; ++i) {
        const sdesk_backend_ops_t* ops = k_backends[i];
        if (ops->probe) (void)ops->probe(out_caps);
        if (ops->gpu_accelerated && (out_caps->caps_mask & ops->required_cap) &&
            out_caps->recommended_backend == SDESK_BACKEND_SW_NEON)
            out_caps->recommended_backend = ops->kind;
    }

    snprintf(out_caps->driver_summary, sizeof(out_caps->driver_summary),
             "rec=%s caps=0x%x%s%s%s%s%s",
             sdesk_backend_id(out_caps->recommended_backend),
             out_caps->caps_mask,
             (out_caps->caps_mask & SDESK_CAP_WEBGPU) ? " +webgpu" : "",
             (out_caps->caps_mask & (SDESK_CAP_VULKAN_HW | SDESK_CAP_VULKAN_SW)) ? " +vulkan" : "",
             (out_caps->caps_mask & SDESK_CAP_GLES3_EGL) ? " +gles3" : "",
             (out_caps->caps_mask & SDESK_CAP_G2D_2D) ? " +g2d" : "",
             (out_caps->caps_mask & SDESK_CAP_SW_NEON) ? " +neon" : "");
}

bool sdesk_backend_available(sdesk_backend_kind_t kind) {
    if (kind == SDESK_BACKEND_AUTO) return true;
    const sdesk_backend_ops_t* ops = find_backend(kind);
    if (!ops) return false;
    sdesk_hw_caps_t tmp = {0};
    if (ops->probe) return ops->probe(&tmp);
    sdesk_probe_platform(&tmp);
    return (tmp.caps_mask & ops->required_cap) != 0;
}

static bool sdesk_ensure_fb(sdesk_ctx_t* ctx, uint32_t w, uint32_t h) {
    /* SW bins store signed 16-bit coordinates, including 2x SSAA targets. */
    if (!w || !h || w > 16384u || h > 16384u || (uint64_t)w * h > SIZE_MAX / 16u) return false;
    uint32_t pixels = w * h;
    if (pixels <= ctx->fb_cap && ctx->fb_pixels) return true;
    uint32_t* nb = (uint32_t*)realloc(ctx->fb_pixels, (size_t)pixels * sizeof(uint32_t));
    if (!nb) return false;
    ctx->fb_pixels = nb;
    ctx->fb_cap = pixels;
    return true;
}

static bool try_backend(sdesk_ctx_t* ctx, const sdesk_backend_ops_t* ops) {
    if (!ops) return false;
    if (ctx->ops == ops) return true;
    if (ops->required_cap && !(ctx->hw_caps.caps_mask & ops->required_cap)) return false;
    void* st = ops->create(ctx->width, ctx->height, ctx->enable_sokol_gfx);
    if (!st) return false;
    if (ctx->ops) ctx->ops->destroy(ctx->backend_state);
    ctx->ops = ops;
    ctx->backend_state = st;
    sdesk_frame_invalidate(&ctx->cache);
    return true;
}

static bool sdesk_activate_backend(sdesk_ctx_t* ctx, sdesk_backend_kind_t want) {
    if (want != SDESK_BACKEND_AUTO) return try_backend(ctx, find_backend(want));
    want = sdesk_parse_backend(getenv("SDESK_BACKEND"));
    if (want != SDESK_BACKEND_AUTO) {
        return try_backend(ctx, find_backend(want)) || try_backend(ctx, &sdesk_backend_sw_neon);
    }
    for (size_t i = 0; i < k_backend_count; ++i) {
        const sdesk_backend_ops_t* ops = k_backends[i];
        if (ops->kind != SDESK_BACKEND_DUMMY && try_backend(ctx, ops)) return true;
    }
    return false;
}

sdesk_ctx_t* sdesk_create(const sdesk_config_t* cfg) {
    sdesk_ctx_t* ctx = (sdesk_ctx_t*)calloc(1, sizeof(sdesk_ctx_t));
    if (!ctx) return NULL;

    ctx->width = (cfg && cfg->width > 0u) ? cfg->width : 560u;
    ctx->height = (cfg && cfg->height > 0u) ? cfg->height : 380u;
    ctx->target_fps = cfg ? cfg->target_fps : 60u;
    ctx->enable_sokol_gfx = cfg ? cfg->enable_sokol_gfx : true;
    ctx->pipeline_depth = 1u;

    sdesk_probe_hardware(&ctx->hw_caps);
    if (!sdesk_ensure_fb(ctx, ctx->width, ctx->height)) {
        free(ctx);
        return NULL;
    }

    sdesk_backend_kind_t req = cfg ? cfg->requested_backend : SDESK_BACKEND_AUTO;
    if (!sdesk_activate_backend(ctx, req) && !try_backend(ctx, &sdesk_backend_sw_neon)) {
        free(ctx->fb_pixels);
        free(ctx);
        return NULL;
    }
    return ctx;
}

bool sdesk_switch_backend(sdesk_ctx_t* ctx, sdesk_backend_kind_t kind) {
    if (!ctx || ctx->pending_count != 0u) return false;
    if (kind != SDESK_BACKEND_SW_NEON && kind != SDESK_BACKEND_DUMMY)
        sdesk_probe_hardware(&ctx->hw_caps);
    return sdesk_activate_backend(ctx, kind);
}

bool sdesk_resize(sdesk_ctx_t* ctx, uint32_t width, uint32_t height) {
    if (!ctx || ctx->pending_count != 0u || width == 0u || height == 0u) return false;
    if (!sdesk_ensure_fb(ctx, width, height)) return false;
    if (ctx->ops->resize && !ctx->ops->resize(ctx->backend_state, width, height)) return false;
    ctx->width = width;
    ctx->height = height;
    return true;
}

void sdesk_destroy(sdesk_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->ops && ctx->backend_state) {
        ctx->ops->destroy(ctx->backend_state);
    }
    sdesk_frame_free(&ctx->cache);
    free(ctx->fb_pixels);
    free(ctx);
}

void sdesk_get_info(const sdesk_ctx_t* ctx, sdesk_backend_info_t* out_info) {
    if (!ctx || !out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    if (ctx->ops) {
        out_info->kind = ctx->ops->kind;
        out_info->id = ctx->ops->id;
        out_info->display_name = ctx->ops->display_name;
        out_info->gpu_accelerated = ctx->ops->gpu_accelerated;
        if (ctx->ops->driver)
            snprintf(out_info->driver, sizeof(out_info->driver), "%s", ctx->ops->driver(ctx->backend_state));
        out_info->sokol_gfx_active =
            ctx->ops->is_sokol_gfx_active ? ctx->ops->is_sokol_gfx_active(ctx->backend_state) : false;
    }
    out_info->width = ctx->width;
    out_info->height = ctx->height;
}

void sdesk_get_hw_caps(const sdesk_ctx_t* ctx, sdesk_hw_caps_t* out_caps) {
    if (!ctx || !out_caps) return;
    *out_caps = ctx->hw_caps;
}

uint32_t* sdesk_framebuffer_pixels(sdesk_ctx_t* ctx) {
    return ctx ? ctx->fb_pixels : NULL;
}

int sdesk_format_caps_json(const sdesk_ctx_t* ctx, char* buf, uint32_t buf_cap) {
    if (!ctx || !buf || buf_cap == 0u) return 0;
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    uint32_t m = ctx->hw_caps.caps_mask;
    return snprintf(buf, buf_cap,
        "\"backendId\":\"%s\",\"backend\":\"%s\",\"gpuAccel\":%s,\"sokolGfx\":%s,"
        "\"gpuDriver\":\"%s\",\"capsMask\":%u,\"hwCaps\":{\"webgpu\":%s,\"vulkan\":%s,\"gles3\":%s,"
        "\"metal\":%s,\"g2d\":%s,\"neon\":%s,\"kwvk\":%s,\"drm\":%s}",
        info.id ? info.id : "sw",
        info.display_name ? info.display_name : "Sokol SW",
        info.gpu_accelerated ? "true" : "false",
        info.sokol_gfx_active ? "true" : "false",
        info.driver, m,
        (m & SDESK_CAP_WEBGPU) ? "true" : "false",
        (m & (SDESK_CAP_VULKAN_HW | SDESK_CAP_VULKAN_SW)) ? "true" : "false",
        (m & SDESK_CAP_GLES3_EGL) ? "true" : "false",
        (m & SDESK_CAP_METAL) ? "true" : "false",
        (m & SDESK_CAP_G2D_2D) ? "true" : "false",
        (m & SDESK_CAP_SW_NEON) ? "true" : "false",
        (m & SDESK_CAP_KWVK_ICD) ? "true" : "false",
        (m & SDESK_CAP_DRM_RENDER) ? "true" : "false");
}

/* Publish a rendered frame into the direct-present canvas rectangle.
 * Used on the REUSE path (the server may have rebuilt and cleared the
 * canvas) and whenever the active backend has no native present support
 * (SW NEON), so a present-target caller never sees an empty window. */
static void present_copy_rows(const ssc_present_target_t* t, const uint32_t* pixels,
                              uint32_t width) {
    if (!t->base || !pixels || t->off_x < 0 || t->off_y < 0 ||
        (uint32_t)t->off_x + t->w > t->canvas_w ||
        (uint32_t)t->off_y + t->h > t->canvas_h) return;
    for (uint32_t y = 0; y < t->h; ++y)
        memcpy(t->base + (size_t)(t->off_y + (int32_t)y) * (size_t)t->canvas_w +
                   (size_t)t->off_x,
               pixels + (size_t)y * width, (size_t)width * sizeof(uint32_t));
}

static bool dispatch(sdesk_ctx_t* ctx, const ssc_scene_t* scene,
                     uint32_t* dst, sdesk_frame_stats_t* out_stats,
                     sdesk_frame_use_t* out_use, bool copy_reused, bool allow_pipelined) {
    if (!ctx || !scene || !scene->nodes ||
        scene->node_count > scene->node_capacity || scene->node_count > SSC_NODE_LIMIT) return false;
    if (allow_pipelined) {
        if (ctx->acquired || ctx->pending_count >= effective_pipeline_depth(ctx)) return false;
    } else if (ctx->pending_count != 0u) {
        return false;
    }
    for (uint32_t i = 0; i < scene->node_count; ++i) {
        const ssc_node_t* n = &scene->nodes[i];
        if (!n->visible || !n->active || !n->mesh) continue;
        const ssc_texture_t* t = n->material.texture;
        if (t && (!t->pixels || !t->width || !t->height || t->width > 16384 || t->height > 16384))
            return false;
        const ssc_mesh_t* m = n->mesh;
        if ((m->vertex_count && !m->vertices) ||
            (m->index_count && (!!m->indices == !!m->indices32))) return false;
    }
    const uint64_t start = sdesk_now_us();
    const bool present = ctx->present.valid &&
                         ctx->present.w == ctx->width && ctx->present.h == ctx->height;
    /* Native present goes straight into the canvas via the backend; without
     * it the frame is rendered to memory and published with a row copy. */
    const bool gpu_present = present && ctx->ops->set_present_target;
    sdesk_frame_use_t frame_use = sdesk_frame_begin(&ctx->cache, scene, ctx->width, ctx->height);
    if (out_use) *out_use = frame_use;
    if (frame_use == SDESK_FRAME_REUSE) {
        if (present) {
            /* The window canvas may have been rebuilt (new shm, cleared to 0)
             * since the last render — a resize drag triggers this on every
             * event while the scene is still identical. Blit the cached frame
             * into the present target so the canvas is never left empty. */
            present_copy_rows(&ctx->present, ctx->cache.pixels, ctx->width);
        } else if (copy_reused) {
            uint32_t* reuse_dst = dst ? dst : ctx->fb_pixels;
            memcpy(reuse_dst, ctx->cache.pixels, (size_t)ctx->width * ctx->height * sizeof(*reuse_dst));
        }
        *out_stats = ctx->cache.stats;
        out_stats->draw_us = (uint32_t)(sdesk_now_us() - start);
        return true;
    }
    *out_stats = (sdesk_frame_stats_t){0};
    uint32_t* render_dst = dst;
    if (!render_dst && !ctx->ops->acquire && !gpu_present) render_dst = ctx->fb_pixels;
    if (gpu_present) ctx->ops->set_present_target(ctx->backend_state, &ctx->present);
    bool ok = ctx->ops->render_scene(ctx->backend_state, scene, render_dst, ctx->width, ctx->height, out_stats);
    if (!ok) {
        /* A lost device, failed map or unsupported target must never publish a
         * partial frame. Stay on CPU until an explicit switch retries the GPU. */
        if (gpu_present) ctx->ops->set_present_target(ctx->backend_state, NULL);
        sdesk_frame_invalidate(&ctx->cache);
        if (out_use) *out_use = SDESK_FRAME_RENDER;
        if (ctx->pending_count != 0u) return false;
        if (!ctx->ops->gpu_accelerated || !try_backend(ctx, &sdesk_backend_sw_neon)) return false;
        *out_stats = (sdesk_frame_stats_t){0};
        render_dst = dst ? dst : ctx->fb_pixels;
        if (!ctx->ops->render_scene(ctx->backend_state, scene, render_dst,
                                    ctx->width, ctx->height, out_stats)) return false;
        /* The software fallback has no native present: publish the frame
         * into the requested canvas rectangle ourselves. */
        if (present && !ctx->ops->set_present_target)
            present_copy_rows(&ctx->present, render_dst, ctx->width);
        return true;
    }
    if (present && !gpu_present && render_dst)
        present_copy_rows(&ctx->present, render_dst, ctx->width);
    /* Without a destination the pixels arrive in ssc_acquire. */
    if (render_dst && frame_use == SDESK_FRAME_RETAIN)
        sdesk_frame_store(&ctx->cache, render_dst, ctx->width, out_stats);
    return true;
}

void ssc_set_present_target(sdesk_ctx_t* ctx, const ssc_present_target_t* target) {
    if (!ctx) return;
    if (target && target->valid) ctx->present = *target;
    else memset(&ctx->present, 0, sizeof(ctx->present));
}

uint32_t ssc_set_pipeline_depth(sdesk_ctx_t* ctx, uint32_t depth) {
    if (!ctx) return 1u;
    if (ctx->pending_count == 0u) {
        if (depth < 1u) depth = 1u;
        if (depth > SDESK_MAX_PENDING) depth = SDESK_MAX_PENDING;
        ctx->pipeline_depth = depth;
    }
    return effective_pipeline_depth(ctx);
}

bool sdesk_internal_render_scene(sdesk_ctx_t* ctx, const ssc_scene_t* scene,
                                 uint32_t* out_argb, sdesk_frame_stats_t* out_stats) {
    sdesk_frame_stats_t stats;
    if (!ctx) return false;
    uint32_t* dst = out_argb;
    bool present = ctx->present.valid &&
                   ctx->present.w == ctx->width && ctx->present.h == ctx->height;
    /* Legacy contract: a NULL out_argb renders into the internal framebuffer
     * unless a direct-present target can take the frame instead. */
    if (!dst && !present) dst = ctx->fb_pixels;
    if (!dispatch(ctx, scene, dst, &stats, NULL, true, false)) return false;
    if (out_stats) *out_stats = stats;
    return true;
}

bool ssc_render_if_changed(sdesk_ctx_t* ctx, const ssc_scene_t* scene, uint32_t* out_argb,
                           sdesk_frame_stats_t* out_stats) {
    return out_argb && out_stats && dispatch(ctx, scene, out_argb, out_stats, NULL, false, false);
}

bool ssc_submit(sdesk_ctx_t* ctx, const ssc_scene_t* scene) {
    if (!ctx || ctx->acquired || ctx->pending_count >= effective_pipeline_depth(ctx)) return false;
    uint32_t idx = (ctx->pending_head + ctx->pending_count) % SDESK_MAX_PENDING;
    sdesk_pending_slot_t* slot = &ctx->pending[idx];
    slot->submit_us = sdesk_now_us();
    slot->frame_use = SDESK_FRAME_RENDER;
    if (!dispatch(ctx, scene, NULL, &slot->stats, &slot->frame_use, false, true)) return false;
    ctx->pending_count++;
    return true;
}

bool ssc_acquire(sdesk_ctx_t* ctx, ssc_frame_view_t* view, sdesk_frame_stats_t* stats) {
    if (!ctx || !view || ctx->pending_count == 0u || ctx->acquired) return false;
    sdesk_pending_slot_t* slot = &ctx->pending[ctx->pending_head];
    *view = (ssc_frame_view_t){ctx->fb_pixels, ctx->width, ctx->height, ctx->width};
    if (slot->frame_use == SDESK_FRAME_REUSE) {
        view->pixels = ctx->cache.pixels;
    } else if (ctx->ops->acquire) {
        if (!ctx->ops->acquire(ctx->backend_state, view)) {
            /* The caller may already have changed the scene. Never replay
             * it for a different frame after async device loss. */
            ctx->pending_count = 0u;
            ctx->pending_head = 0u;
            ctx->acquired = false;
            *view = (ssc_frame_view_t){0};
            (void)try_backend(ctx, &sdesk_backend_sw_neon);
            return false;
        }
        slot->stats.draw_us = (uint32_t)(sdesk_now_us() - slot->submit_us);
        if (slot->frame_use == SDESK_FRAME_RETAIN)
            sdesk_frame_store(&ctx->cache, view->pixels, view->stride_pixels, &slot->stats);
    }
    ctx->acquired = true;
    if (stats) *stats = slot->stats;
    return true;
}

void ssc_release(sdesk_ctx_t* ctx) {
    if (!ctx || !ctx->acquired || ctx->pending_count == 0u) return;
    sdesk_pending_slot_t* slot = &ctx->pending[ctx->pending_head];
    if (ctx->ops->release && slot->frame_use != SDESK_FRAME_REUSE) ctx->ops->release(ctx->backend_state);
    ctx->pending_head = (ctx->pending_head + 1u) % SDESK_MAX_PENDING;
    ctx->pending_count--;
    ctx->acquired = false;
}

bool sdesk_enable_external_present(sdesk_ctx_t* ctx) {
    if (!ctx || !ctx->ops || !ctx->ops->enable_external || ctx->pending_count != 0u)
        return false;
    return ctx->ops->enable_external(ctx->backend_state);
}

bool ssc_set_external_overlay(sdesk_ctx_t* ctx, const ssc_texture_t* overlay) {
    if (!ctx || !ctx->ops || !ctx->ops->set_external_overlay || ctx->pending_count)
        return false;
    if (overlay && (!overlay->pixels || !overlay->width || !overlay->height))
        return false;
    return ctx->ops->set_external_overlay(ctx->backend_state, overlay);
}

bool ssc_render_external(sdesk_ctx_t* ctx, const ssc_scene_t* scene,
                         sdesk_external_frame_t* out_frame,
                         sdesk_frame_stats_t* out_stats) {
    if (!ctx || !scene || !scene->nodes || !out_frame ||
        !ctx->ops || !ctx->ops->render_external || ctx->pending_count != 0u)
        return false;
    if (scene->node_count > scene->node_capacity || scene->node_count > SSC_NODE_LIMIT)
        return false;
    sdesk_frame_stats_t stats = {0};
    if (!ctx->ops->render_external(ctx->backend_state, scene, ctx->width, ctx->height,
                                   out_frame, &stats))
        return false;
    if (out_stats) *out_stats = stats;
    return true;
}
