/* Platform hints and the explicit Sokol dummy test backend. Only adapter
 * enumeration in backend_gpu.c can promote a hardware backend. */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sokol_gfx.h"
#include "sokol_log.h"
#include "backends/backend_iface.h"

void sdesk_probe_platform(sdesk_hw_caps_t* caps) {
    (void)caps;
#if defined(__linux__)
    if (!access("/dev/dri/renderD128", R_OK) || !access("/dev/dri/card0", R_OK))
        caps->caps_mask |= SDESK_CAP_DRM_RENDER;
    if (getenv("KWVK_LINK") || !access("/usr/lib/kw/libvulkan_kw.so", R_OK) ||
        !access("/usr/lib/libvulkan_kw.so", R_OK) ||
        !access("/usr/local/lib/libvulkan_kw.so", R_OK) ||
        !access("/usr/share/vulkan/icd.d/kw_icd.json", R_OK))
        caps->caps_mask |= SDESK_CAP_KWVK_ICD;
#endif
#ifdef SDESK_NATIVE_GPU
    sdesk_probe_gpu(caps);
#endif
}

typedef struct sokol_bridge_state {
    bool      sg_initialized;
    bool      owns_sg;
    uint32_t  width;
    uint32_t  height;
    void*     sw_fallback; /* Ensures pixel output even during dummy/headless runs */
} sokol_bridge_state_t;

/* Track global sokol_gfx singleton state cleanly across switches/tests. */
static int g_sg_refcount = 0;

static bool bridge_init_sg(sokol_bridge_state_t* st) {
    if (g_sg_refcount == 0) {
        sg_desc desc;
        memset(&desc, 0, sizeof(desc));
        desc.logger.func = slog_func;
        sg_setup(&desc);
    }
    if (!sg_isvalid()) {
        return false;
    }
    g_sg_refcount++;
    st->sg_initialized = true;
    st->owns_sg = true;
    return true;
}

static void bridge_shutdown_sg(sokol_bridge_state_t* st) {
    if (!st || !st->owns_sg) return;
    if (g_sg_refcount > 0) {
        g_sg_refcount--;
        if (g_sg_refcount == 0 && sg_isvalid()) {
            sg_shutdown();
        }
    }
    st->owns_sg = false;
    st->sg_initialized = false;
}

static void* bridge_create_common(uint32_t width, uint32_t height, bool init_sg) {
    sokol_bridge_state_t* st = (sokol_bridge_state_t*)calloc(1, sizeof(sokol_bridge_state_t));
    if (!st) return NULL;
    st->width = width ? width : 64u;
    st->height = height ? height : 64u;
    st->sw_fallback = sdesk_backend_sw_neon.create(st->width, st->height, false);
    if (!st->sw_fallback) {
        free(st);
        return NULL;
    }
    if (init_sg) {
        (void)bridge_init_sg(st);
    }
    return st;
}

static bool bridge_resize_common(void* state, uint32_t width, uint32_t height) {
    sokol_bridge_state_t* st = (sokol_bridge_state_t*)state;
    if (!st || width == 0u || height == 0u) return false;
    st->width = width;
    st->height = height;
    return st->sw_fallback ? sdesk_backend_sw_neon.resize(st->sw_fallback, width, height) : true;
}

static bool bridge_render_common(void* state, const ssc_scene_t* scene,
                                 uint32_t* dst_argb, uint32_t width, uint32_t height,
                                 sdesk_frame_stats_t* out_stats) {
    sokol_bridge_state_t* st = (sokol_bridge_state_t*)state;
    if (!st) return false;
    if (st->sg_initialized && sg_isvalid()) {
        sg_pass pass;
        memset(&pass, 0, sizeof(pass));
        pass.swapchain.width = (int)width;
        pass.swapchain.height = (int)height;
        pass.swapchain.sample_count = 1;
        pass.action.colors[0].load_action = SG_LOADACTION_CLEAR;
        sg_begin_pass(&pass);
        sg_end_pass();
        sg_commit();
    }
    if (st->sw_fallback && dst_argb) {
        return sdesk_backend_sw_neon.render_scene(st->sw_fallback, scene, dst_argb,
                                                  width, height, out_stats);
    }
    return true;
}

static bool bridge_is_sg_active(void* state) {
    sokol_bridge_state_t* st = (sokol_bridge_state_t*)state;
    return st && st->sg_initialized && sg_isvalid();
}

static void bridge_destroy_common(void* state) {
    sokol_bridge_state_t* st = (sokol_bridge_state_t*)state;
    if (!st) return;
    bridge_shutdown_sg(st);
    if (st->sw_fallback) {
        sdesk_backend_sw_neon.destroy(st->sw_fallback);
    }
    free(st);
}

/* Sokol Dummy Backend (Headless CI & sokol_gfx API verification) */

static bool dummy_probe(sdesk_hw_caps_t* caps) {
#if defined(SOKOL_DUMMY_BACKEND)
    if (caps) caps->caps_mask |= SDESK_CAP_SOKOL_GFX;
    return true;
#else
    (void)caps;
    return false;
#endif
}

static void* dummy_create(uint32_t width, uint32_t height, bool enable_sokol_gfx) {
#if defined(SOKOL_DUMMY_BACKEND)
    return bridge_create_common(width, height, enable_sokol_gfx);
#else
    (void)width;
    (void)height;
    (void)enable_sokol_gfx;
    return NULL;
#endif
}

const sdesk_backend_ops_t sdesk_backend_dummy = {
    .kind               = SDESK_BACKEND_DUMMY,
    .id                 = "dummy",
    .display_name       = "Sokol Dummy + SW Verification",
    .gpu_accelerated    = false,
    .probe              = dummy_probe,
    .create             = dummy_create,
    .resize             = bridge_resize_common,
    .render_scene       = bridge_render_common,
    .is_sokol_gfx_active = bridge_is_sg_active,
    .destroy            = bridge_destroy_common,
};
