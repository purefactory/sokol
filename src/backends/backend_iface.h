/* backend_iface.h — Internal pluggable backend vtable for libsokol.
 *
 * Adding a new graphics backend (WebGPU, Vulkan, GLES3/WebGL2, Metal,
 * Filament, custom hardware rasterizer) only requires implementing this
 * vtable in a dedicated file under `src/backends/` and registering it in
 * `sokol_desk.c`.
 */
#ifndef SOKOL_DESK_BACKEND_IFACE_H
#define SOKOL_DESK_BACKEND_IFACE_H

#include <stdbool.h>
#include <stdint.h>
#include "sokol/sokol_desk.h"
#include "sokol/sokol_scene.h"
#include "simd4.h"

typedef struct sdesk_backend_ops {
    sdesk_backend_kind_t kind;
    const char*          id;
    const char*          display_name;
    bool                 gpu_accelerated;
    uint32_t             required_cap;
    uint32_t             max_in_flight; /* 0 or 1 = single pending frame; >1 = pipelined submit/acquire */
    const char* (*driver)(void* state);

    /* Probe whether this backend can run on the current machine/OS. */
    bool (*probe)(sdesk_hw_caps_t* caps);

    /* Create backend instance for an initial viewport size. */
    void* (*create)(uint32_t width, uint32_t height, bool enable_sokol_gfx);

    /* Resize internal color/depth targets. */
    bool (*resize)(void* state, uint32_t width, uint32_t height);

    /* Render into ARGB8888. Backends with acquire/release also accept NULL
     * to defer the wait and borrow the mapped frame without a CPU copy. */
    bool (*render_scene)(void* state, const ssc_scene_t* scene,
                         uint32_t* dst_argb, uint32_t width, uint32_t height,
                         sdesk_frame_stats_t* out_stats);
    bool (*acquire)(void* state, ssc_frame_view_t* view);
    void (*release)(void* state);

    /* Optional direct-present hook: backend may blit its render target into
     * this canvas instead of reading it back into a caller buffer. Passing
     * NULL clears the target. render_scene is called with dst_argb == NULL
     * when the target matches the view; it returns false if it cannot
     * present directly, and the caller then renders into its own buffer. */
    void (*set_present_target)(void* state, const ssc_present_target_t* target);

    /* Optional Desk-GPU zero-readback external present hooks. */
    bool (*enable_external)(void* state);
    bool (*set_external_overlay)(void* state, const ssc_texture_t* overlay);
    bool (*render_external)(void* state, const ssc_scene_t* scene,
                            uint32_t width, uint32_t height,
                            sdesk_external_frame_t* out_frame,
                            sdesk_frame_stats_t* out_stats);

    /* Returns true if `sokol_gfx.h` is active inside this backend. */
    bool (*is_sokol_gfx_active)(void* state);

    /* Tear down and free backend state. */
    void (*destroy)(void* state);
} sdesk_backend_ops_t;

/* Built-in backend registrations. */
extern const sdesk_backend_ops_t sdesk_backend_sw_neon;
#if defined(DESK_OS_EWOKOS) && defined(SDESK_EWOK_GLES)
extern const sdesk_backend_ops_t sdesk_backend_ewok_gles;
#endif
#ifdef SDESK_NATIVE_GPU
extern const sdesk_backend_ops_t sdesk_backend_vulkan;
extern const sdesk_backend_ops_t sdesk_backend_gles3;
extern const sdesk_backend_ops_t sdesk_backend_webgpu;
extern const sdesk_backend_ops_t sdesk_backend_metal;
void sdesk_probe_gpu(sdesk_hw_caps_t* caps);
#endif
void sdesk_probe_platform(sdesk_hw_caps_t* caps);
extern const sdesk_backend_ops_t sdesk_backend_dummy;

/* Shared camera and bounds conventions for CPU and hardware paths. */
static inline sm_mat4_t node_matrix(const ssc_node_t* n) {
    return n->use_custom_matrix ? n->world_matrix : sm_m4_trs(n->position, n->rotation, n->scale);
}

static inline v4f column_mul(const v4f a[4], const float* b) {
    const v4f v = v4_load(b);
    return a[0] * v4_lane(v, 0) + a[1] * v4_lane(v, 1) + a[2] * v4_lane(v, 2) + a[3] * v4_lane(v, 3);
}

/* sm_m4_mul for the per-node path. */
static inline sm_mat4_t matrix_mul(const sm_mat4_t* a, const sm_mat4_t* b) {
    const v4f col[4] = {v4_load(a->m), v4_load(a->m + 4), v4_load(a->m + 8), v4_load(a->m + 12)};
    sm_mat4_t out;
    for (int i = 0; i < 4; ++i) v4_store(out.m + 4 * i, column_mul(col, b->m + 4 * i));
    return out;
}

static inline sm_mat4_t scene_vp(const ssc_camera_t* cam, uint32_t w, uint32_t h) {
    sm_mat4_t view = sm_m4_look_at(cam->position, cam->target, cam->up);
    sm_mat4_t proj = sm_m4_perspective(cam->fov_deg * (SM_PI / 180.0f), (float)w / h,
                                       cam->znear, cam->zfar);
    return sm_m4_mul(proj, view);
}

static inline void expand_node_aabb(const ssc_mesh_t* mesh, const sm_mat4_t* m,
                                    sm_vec3_t* lo, sm_vec3_t* hi) {
    if (mesh->bounds_valid) {
        /* An affine extremum selects one endpoint per input axis. Keep
         * x/y/z in parallel, including negative scales and sheared nodes. */
        const sm_vec3_t a = mesh->bounds_min, b = mesh->bounds_max;
        const v4f x = v4_load(m->m), y = v4_load(m->m+4), z = v4_load(m->m+8);
        const v4f tx = v4_load(m->m+12);
        const v4f xa = x*v4_splat(a.x), xb = x*v4_splat(b.x);
        const v4f ya = y*v4_splat(a.y), yb = y*v4_splat(b.y);
        const v4f za = z*v4_splat(a.z), zb = z*v4_splat(b.z);
        const v4f l = v4_min((v4f){lo->x,lo->y,lo->z,0}, v4_min(xa,xb)+v4_min(ya,yb)+v4_min(za,zb)+tx);
        const v4f h = v4_max((v4f){hi->x,hi->y,hi->z,0}, v4_max(xa,xb)+v4_max(ya,yb)+v4_max(za,zb)+tx);
        *lo = sm_v3(l[0], l[1], l[2]);
        *hi = sm_v3(h[0], h[1], h[2]);
        return;
    }
    for (uint32_t i = 0; i < mesh->vertex_count; i++) {
        sm_vec3_t v = sm_m4_mul_point(*m, mesh->vertices[i].pos);
        if (v.x < lo->x) lo->x = v.x;
        if (v.y < lo->y) lo->y = v.y;
        if (v.z < lo->z) lo->z = v.z;
        if (v.x > hi->x) hi->x = v.x;
        if (v.y > hi->y) hi->y = v.y;
        if (v.z > hi->z) hi->z = v.z;
    }
}

static inline bool node_frustum_culled(const ssc_mesh_t* mesh, const sm_mat4_t* mvp) {
    if (!mesh->bounds_valid) return false;
    const sm_vec3_t lo = mesh->bounds_min, hi = mesh->bounds_max;
    const v4f cx = v4_load(mvp->m), cy = v4_load(mvp->m + 4), cz = v4_load(mvp->m + 8);
    const v4f x[2] = {cx * v4_splat(lo.x), cx * v4_splat(hi.x)};
    const v4f y[2] = {cy * v4_splat(lo.y), cy * v4_splat(hi.y)};
    const v4f z[2] = {cz * v4_splat(lo.z) + v4_load(mvp->m + 12), cz * v4_splat(hi.z) + v4_load(mvp->m + 12)};
    /* Lanes x, y, z: every corner is beyond that side of the clip volume. */
    v4i below = {-1, -1, -1, 0}, above = below;
    for (unsigned i = 0; i < 8; ++i) {
        const v4f c = x[i & 1] + y[i >> 1 & 1] + z[i >> 2], w = v4_lane(c, 3);
        below &= c < -w;
        above &= c > w;
    }
    return v4_bits(below | above) != 0u;
}

#endif /* SOKOL_DESK_BACKEND_IFACE_H */
