/* sokol_desk.h — Offscreen contexts, device discovery and backend selection.
 * The sdesk_* names are retained for source compatibility. Applications own
 * presentation, pacing and window-system integration. No desktop SDK needed.
 */
#ifndef SOKOL_DESK_H
#define SOKOL_DESK_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Supported rendering backends (ordered by preferred hardware tier). */
typedef enum sdesk_backend_kind {
    SDESK_BACKEND_AUTO    = 0, /* Probe hardware and select best available */
    SDESK_BACKEND_WEBGPU  = 1, /* Native WebGPU, automatically choose physical API */
    SDESK_BACKEND_VULKAN  = 2, /* Require Vulkan adapter */
    SDESK_BACKEND_GLES3   = 3, /* Require EGL / OpenGL ES 3 adapter */
    SDESK_BACKEND_METAL   = 4, /* Apple Metal (macOS host) */
    SDESK_BACKEND_SW_NEON = 5, /* Built-in AArch64 NEON / portable C Z-buffered PBR */
    SDESK_BACKEND_DUMMY   = 6, /* Headless Sokol dummy backend (CI / unit tests) */
    SDESK_BACKEND_COUNT
} sdesk_backend_kind_t;

/* Bitmask flags describing probed hardware capabilities on the current device. */
enum sdesk_hw_cap_bits {
    SDESK_CAP_SW_NEON       = 1u << 0,  /* AArch64 NEON SIMD available */
    SDESK_CAP_G2D_2D        = 1u << 1,  /* EwokOS /dev/g2d 2D hardware blit */
    SDESK_CAP_G2D_PGL3D     = 1u << 2,  /* EwokOS V3D/Adreno PGL 3D offload */
    SDESK_CAP_VULKAN_SW     = 1u << 3,  /* Software Vulkan device (EwokOS libvulkan) */
    SDESK_CAP_VULKAN_HW     = 1u << 4,  /* Hardware/ICD Vulkan (Unkernel kwvk / Linux / Raspi5) */
    SDESK_CAP_GLES3_EGL     = 1u << 5,  /* EGL + GLES3 (Unkernel virgl WebGL2 / Mesa DRI) */
    SDESK_CAP_WEBGPU        = 1u << 6,  /* Native WebGPU runtime or Unkernel kwvk WebGPU */
    SDESK_CAP_METAL         = 1u << 7,  /* Apple Metal (macOS host) */
    SDESK_CAP_DRM_RENDER    = 1u << 8,  /* Linux /dev/dri/renderD128 present */
    SDESK_CAP_KWVK_ICD      = 1u << 9,  /* Unkernel kwvk WebGPU-Vulkan ICD present */
    SDESK_CAP_SOKOL_GFX     = 1u << 10, /* sokol_gfx.h runtime initialized */
    SDESK_CAP_SUBSURFACE    = 1u << 11, /* Desk Protocol v1.1 DOUBLE_BUFFER subsurface */
};

typedef struct sdesk_hw_caps {
    uint32_t caps_mask;
    uint32_t gpu_ver;
    uint32_t gpu_clock_mhz;
    sdesk_backend_kind_t recommended_backend;
    char     driver_summary[128];
} sdesk_hw_caps_t;

typedef struct sdesk_config {
    uint32_t             width;
    uint32_t             height;
    sdesk_backend_kind_t requested_backend; /* SDESK_BACKEND_AUTO or explicit */
    uint32_t             target_fps;        /* 0 = uncapped, 60, 120 */
    bool                 enable_sokol_gfx;  /* Initialize sokol_gfx.h (default true) */
    bool                 headless;          /* Compatibility flag; all contexts are offscreen */
} sdesk_config_t;

typedef struct sdesk_backend_info {
    sdesk_backend_kind_t kind;
    const char*          id;           /* "webgpu", "vulkan", "gles3", "metal", "sw", "dummy" */
    const char*          display_name; /* Human-readable backend name */
    bool                 gpu_accelerated;
    bool                 sokol_gfx_active;
    uint32_t             width;
    uint32_t             height;
    char                 driver[80];   /* Physical API and adapter, empty for CPU */
} sdesk_backend_info_t;

typedef struct sdesk_frame_stats {
    uint32_t draw_us;
    uint32_t triangles_submitted;
    uint32_t triangles_rendered; /* GPU: issued triangles before hardware clipping */
    uint32_t vertices_submitted;
    uint32_t draw_calls;
    uint32_t triangles_reused; /* reused CPU bins or GPU mesh buffers */
    uint32_t indirect_draws;   /* subset of draw_calls using GPU-generated counts */
    bool     frame_reused;     /* scene unchanged: retained pixels, no backend work;
                                * the counts above still describe that image */
} sdesk_frame_stats_t;

typedef struct sdesk_external_frame {
    uint64_t ext_id;   /* opaque 64-bit GPU handle (e.g. kwvk token<<32 | export_id) */
    uint32_t width;    /* GPU texture width in pixels */
    uint32_t height;   /* GPU texture height in pixels */
    uint32_t fourcc;   /* DRM fourcc (e.g. 'XR24', 'AR24') */
    uint32_t flags;    /* bit 0 = y_invert */
} sdesk_external_frame_t;

typedef struct sdesk_ctx sdesk_ctx_t;

/* ---- Hardware probe & backend discovery ---------------------------------- */

/* Probe hardware & OS runtime capabilities (safe to call before sdesk_create). */
void sdesk_probe_hardware(sdesk_hw_caps_t* out_caps);

/* Parse backend name ("auto", "webgpu", "vulkan", "gles3", "webgl", "metal",
 * "sw", "neon", "dummy"). Returns SDESK_BACKEND_AUTO on unknown input. */
sdesk_backend_kind_t sdesk_parse_backend(const char* name);

/* Canonical short identifier for a backend kind. */
const char* sdesk_backend_id(sdesk_backend_kind_t kind);

/* Human-readable name for a backend kind. */
const char* sdesk_backend_label(sdesk_backend_kind_t kind);

/* Returns true if the backend is compiled in and runnable on this device. */
bool sdesk_backend_available(sdesk_backend_kind_t kind);

/* ---- Context lifecycle --------------------------------------------------- */

/* Create an offscreen rendering context. Query sdesk_get_info for the actual driver. */
sdesk_ctx_t* sdesk_create(const sdesk_config_t* cfg);

/* Explicit switches are strict: failure leaves the current backend intact. */
bool sdesk_switch_backend(sdesk_ctx_t* ctx, sdesk_backend_kind_t kind);

/* Resize render target buffers (color + depth). Returns true on success. */
bool sdesk_resize(sdesk_ctx_t* ctx, uint32_t width, uint32_t height);

/* Destroy context and release all GPU/CPU resources. */
void sdesk_destroy(sdesk_ctx_t* ctx);

/* Query active backend metadata and probed hardware caps. */
void sdesk_get_info(const sdesk_ctx_t* ctx, sdesk_backend_info_t* out_info);
void sdesk_get_hw_caps(const sdesk_ctx_t* ctx, sdesk_hw_caps_t* out_caps);

/* ARGB8888 framebuffer populated by synchronous ssc_render with out_argb == NULL. */
uint32_t* sdesk_framebuffer_pixels(sdesk_ctx_t* ctx);

/* Format a JSON capabilities snippet suitable for ewok.subsurface.status. */
int sdesk_format_caps_json(const sdesk_ctx_t* ctx, char* buf, uint32_t buf_cap);

/* Monotonic microsecond clock (portable across EwokOS, Linux, macOS). */
uint64_t sdesk_now_us(void);

#ifdef __cplusplus
}
#endif

#endif /* SOKOL_DESK_H */
