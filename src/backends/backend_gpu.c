/* Native WebGPU scene encoder. Driver selection is the only API-specific
 * decision here; shaders, targets, cache and submission live in gpu/src/. */
#ifdef SDESK_NATIVE_GPU
#include <float.h>
#include <stdlib.h>
#include "backends/backend_iface.h"

/* Private ABI mirrored in gpu/src/lib.rs. Keep scene pointers on the C side. */
typedef struct {
    sm_mat4_t vp, shadow;
    sm_vec4_t eye_time, sky, ground, top, bottom;
    sm_vec4_t directions[SSC_MAX_LIGHTS], colors[SSC_MAX_LIGHTS], viewport;
} gpu_globals_t;

typedef struct {
    sm_mat4_t model;
    sm_vec4_t color, emission, params;
    const ssc_vertex_t* vertices;
    const void* indices;
    const ssc_texture_t* texture;
    uintptr_t key;
    uint32_t generation, vertex_count, index_count, flags;
} gpu_draw_t;

_Static_assert(sizeof(gpu_globals_t) == 736 && SSC_MAX_LIGHTS == 16, "GPU globals layout");
_Static_assert(sizeof(ssc_vertex_t) == 44 && sizeof(gpu_draw_t) == 128 + 4*sizeof(void*), "GPU draw layout");
enum { TWO_SIDED = 1, BLEND = 2, ADD = 4, WIRE = 8, CAST = 16, SHADOW_ONLY = 256, INDEX32 = 512 };

extern uint32_t sdesk_gpu_probe(void);
extern void* sdesk_gpu_create(uint32_t kind, uint32_t w, uint32_t h, char* name, size_t cap);
extern bool sdesk_gpu_render(void* gpu, const gpu_globals_t* globals, const gpu_draw_t* draws,
                             uint32_t count, const sm_vec4_t* bounds, uint32_t stats[2]);
extern bool sdesk_gpu_compute(const void* gpu);
extern const uint32_t* sdesk_gpu_acquire(void* gpu, uint32_t* stride);
extern void sdesk_gpu_release(void* gpu);
extern bool sdesk_gpu_enable_external(void* gpu);
extern bool sdesk_gpu_set_external_overlay(void* gpu, const ssc_texture_t* overlay);
extern bool sdesk_gpu_render_external(void* gpu, const gpu_globals_t* globals,
                                      const gpu_draw_t* draws, uint32_t count,
                                      const sm_vec4_t* bounds,
                                      sdesk_external_frame_t* out_frame,
                                      uint32_t stats[2]);
extern void sdesk_gpu_destroy(void* gpu);

typedef struct {
    uintptr_t mesh, texture;
    uint32_t flags, index;
} sort_key_t;

typedef struct {
    void* gpu;
    char driver[80];
    sort_key_t* order;
    gpu_draw_t* draws;
    uint32_t capacity;
} gpu_state_t;

static void* gpu_create(uint32_t kind, uint32_t w, uint32_t h) {
    gpu_state_t* st = calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->gpu = sdesk_gpu_create(kind, w, h, st->driver, sizeof(st->driver));
    if (!st->gpu) { free(st); return NULL; }
    return st;
}

static const char* gpu_driver(void* state) {
    return ((gpu_state_t*)state)->driver;
}

static void gpu_destroy(void* state) {
    gpu_state_t* st = state;
    sdesk_gpu_destroy(st->gpu);
    free(st->order);
    free(st->draws);
    free(st);
}

static bool gpu_acquire(void* state, ssc_frame_view_t* view) {
    view->pixels = sdesk_gpu_acquire(((gpu_state_t*)state)->gpu, &view->stride_pixels);
    return view->pixels != NULL;
}

static void gpu_release(void* state) {
    sdesk_gpu_release(((gpu_state_t*)state)->gpu);
}

static sm_vec4_t vec(sm_vec3_t v, float w) {
    return sm_v4(v.x, v.y, v.z, w);
}

static sm_vec4_t rgb(uint32_t c) {
    return sm_v4(((c >> 16) & 255)/255.f, ((c >> 8) & 255)/255.f, (c & 255)/255.f, 1);
}

/* Orthographic light camera, WebGPU depth [0,1]. Include off-camera casters. */
static sm_mat4_t shadow_vp(sm_vec3_t dir, sm_vec3_t lo, sm_vec3_t hi) {
    sm_vec3_t mid = sm_v3_mul(sm_v3_add(lo, hi), 0.5f);
    float r = fmaxf(0.01f, 0.52f * sm_v3_len(sm_v3_sub(hi, lo)));
    sm_vec3_t up = fabsf(dir.y) > 0.98f ? sm_v3(1,0,0) : sm_v3(0,1,0);
    sm_mat4_t view = sm_m4_look_at(sm_v3_add(mid, sm_v3_mul(dir, r)), mid, up);
    return sm_m4_mul(sm_m4_scale(sm_v3(1/r, 1/r, -0.5f/r)), view);
}

/* Batch opaque meshes by state. Keep alpha/additive and wire order stable. */
static int compare_draws(const void* a, const void* b) {
    const sort_key_t *x = a, *y = b;
    int px = x->flags & WIRE ? 2 : !!(x->flags & BLEND);
    int py = y->flags & WIRE ? 2 : !!(y->flags & BLEND);
    if (px != py) return px - py;
    if (!px) {
        if (x->flags != y->flags) return (int)x->flags - (int)y->flags;
        if (x->texture != y->texture) return x->texture < y->texture ? -1 : 1;
        if (x->mesh != y->mesh) return x->mesh < y->mesh ? -1 : 1;
    }
    return (int)x->index - (int)y->index;
}

static bool gpu_enable_external(void* state) {
    return sdesk_gpu_enable_external(((gpu_state_t*)state)->gpu);
}

static bool gpu_overlay(void* state, const ssc_texture_t* overlay) {
    return sdesk_gpu_set_external_overlay(((gpu_state_t*)state)->gpu, overlay);
}

static bool gpu_prepare_scene(gpu_state_t* st, const ssc_scene_t* s,
                              uint32_t w, uint32_t h,
                              gpu_globals_t* out_g, sm_vec4_t out_bounds[2],
                              uint32_t* out_used, uint32_t* out_verts,
                              uint32_t* out_tris, bool* out_indirect) {
    if (!st->capacity || s->node_count > st->capacity) {
        uint32_t capacity = st->capacity ? st->capacity : 256;
        while (capacity < s->node_count) capacity *= 2;
        sort_key_t* order = realloc(st->order, sizeof(*order) * capacity);
        if (!order) return false;
        st->order = order;
        gpu_draw_t* draws = realloc(st->draws, sizeof(*draws) * capacity);
        if (!draws) return false;
        st->draws = draws;
        st->capacity = capacity;
    }
    gpu_globals_t g = {
        .vp = scene_vp(&s->camera, w, h),
        .eye_time = vec(s->camera.position, s->time_sec),
        .sky = vec(s->ambient_sky, 0), .ground = vec(s->ambient_ground, 0),
        .top = rgb(s->bg_top_argb), .bottom = rgb(s->bg_bottom_argb),
        .viewport = sm_v4(w, h, s->antialias, s->show_grid)
    };
    unsigned lights = 0;
    for (int i = 0; i < SSC_MAX_LIGHTS; ++i) {
        const ssc_light_t* l = &s->lights[i];
        if (!l->enabled) continue;
        g.directions[lights] = vec(sm_v3_norm(l->direction), 0);
        g.colors[lights++] = vec(sm_v3_mul(l->color, l->intensity), 0);
    }
    g.ground.w = (float)lights;
    bool casts = false, receives = false, sorted = true;
    uint32_t count = 0;
    for (uint32_t i = 0; i < s->node_count; ++i) {
        const ssc_node_t* n = &s->nodes[i];
        const ssc_mesh_t* m = n->mesh;
        if (!n->active || !n->visible || !m || !m->vertices || (!m->indices && !m->indices32) ||
            !m->vertex_count || m->index_count < 3) continue;
        const ssc_material_t* mat = &n->material;
        uint32_t flags = (mat->double_sided || mat->shade == SSC_SHADE_HOLOGRAM ? TWO_SIDED : 0) |
                         (mat->blend ? BLEND : 0) | (mat->blend && mat->additive ? ADD : 0) |
                         (mat->shade == SSC_SHADE_WIREFRAME ? WIRE : 0) | (mat->cast_shadow ? CAST : 0);
        casts |= mat->cast_shadow;
        receives |= mat->receive_shadow || mat->shade == SSC_SHADE_CATCHER;
        st->order[count] = (sort_key_t){ (uintptr_t)m, (uintptr_t)mat->texture, flags, i };
        if (sorted && count && compare_draws(&st->order[count-1], &st->order[count]) > 0)
            sorted = false;
        ++count;
    }
    bool shadows = casts && receives && s->lights[0].enabled && sm_v3_len(s->lights[0].direction) > 1e-6f;
    bool indirect = s->gpu_culling && !shadows && count >= 256 && sorted &&
                    !(st->order[0].flags & (BLEND | WIRE)) &&
                    st->order[0].flags == st->order[count-1].flags &&
                    st->order[0].mesh == st->order[count-1].mesh &&
                    st->order[0].texture == st->order[count-1].texture &&
                    sdesk_gpu_compute(st->gpu);
    if (indirect) {
        const ssc_mesh_t* m = s->nodes[st->order[0].index].mesh;
        indirect = m->bounds_valid;
        if (indirect) {
            out_bounds[0] = vec(m->bounds_min, 1);
            out_bounds[1] = vec(m->bounds_max, 1);
        }
    }
    sm_vec3_t lo = sm_v3(FLT_MAX,FLT_MAX,FLT_MAX), hi = sm_v3_mul(lo,-1);
    if (!sorted) qsort(st->order, count, sizeof(sort_key_t), compare_draws);
    uint32_t used = 0, tris = 0, verts = 0;
    for (uint32_t i = 0; i < count; ++i) {
        sort_key_t k = st->order[i];
        const ssc_node_t* n = &s->nodes[k.index];
        const ssc_material_t* mat = &n->material;
        const ssc_mesh_t* m = n->mesh;
        bool catcher = mat->shade == SSC_SHADE_CATCHER;
        if (catcher && !shadows) continue;
        sm_mat4_t model = node_matrix(n);
        bool outside = false;
        if (!indirect) {
            sm_mat4_t mvp = matrix_mul(&g.vp, &model);
            outside = node_frustum_culled(m, &mvp);
        }
        if (shadows && mat->cast_shadow) {
            expand_node_aabb(m, &model, &lo, &hi);
            if (outside) k.flags |= SHADOW_ONLY;
        } else if (outside) continue;
        if (m->indices32) k.flags |= INDEX32;
        unsigned opts = mat->use_vertex_color | (mat->linear_rgb << 1) | (mat->flat << 2) |
                        ((mat->receive_shadow || catcher) << 3) | ((mat->texture != NULL) << 4);
        st->draws[used++] = (gpu_draw_t){
            .model = model, .color = vec(mat->albedo, mat->blend ? mat->opacity : 1),
            .emission = vec(mat->emissive, mat->shade),
            .params = sm_v4(mat->metallic, mat->roughness, mat->rim_strength, opts),
            .vertices = m->vertices, .indices = m->indices32 ? (const void*)m->indices32 : m->indices,
            .texture = mat->texture, .key = k.mesh, .generation = m->generation,
            .vertex_count = m->vertex_count, .index_count = m->index_count,
            .flags = shadows ? k.flags : k.flags & ~CAST
        };
        if (!outside) {
            tris += m->index_count / 3;
            verts += m->vertex_count;
        }
    }
    if (shadows) {
        g.sky.w = 1;
        g.shadow = shadow_vp(sm_v3_norm(s->lights[0].direction), lo, hi);
    }
    *out_g = g;
    *out_used = used;
    *out_verts = verts;
    *out_tris = tris;
    *out_indirect = indirect && used >= 256;
    return true;
}

static bool gpu_render_external(void* state, const ssc_scene_t* s,
                                uint32_t w, uint32_t h,
                                sdesk_external_frame_t* out_frame,
                                sdesk_frame_stats_t* stats) {
    uint64_t start = sdesk_now_us();
    gpu_state_t* st = state;
    gpu_globals_t g;
    sm_vec4_t bounds[2];
    uint32_t used = 0, verts = 0, tris = 0;
    bool indirect = false;
    if (!gpu_prepare_scene(st, s, w, h, &g, bounds, &used, &verts, &tris, &indirect))
        return false;
    uint32_t counters[2] = {0, 0};
    if (!sdesk_gpu_render_external(st->gpu, &g, st->draws, used,
                                   indirect ? bounds : NULL, out_frame, counters))
        return false;
    if (stats) *stats = (sdesk_frame_stats_t){
        .draw_us = (uint32_t)(sdesk_now_us() - start), .vertices_submitted = verts,
        .triangles_submitted = tris, .triangles_rendered = tris,
        .draw_calls = counters[0], .triangles_reused = counters[1], .indirect_draws = indirect
    };
    return true;
}

static bool gpu_render(void* state, const ssc_scene_t* s, uint32_t* dst,
                       uint32_t w, uint32_t h, sdesk_frame_stats_t* stats) {
    uint64_t start = sdesk_now_us();
    gpu_state_t* st = state;
    gpu_globals_t g;
    sm_vec4_t bounds[2];
    uint32_t used = 0, verts = 0, tris = 0;
    bool indirect = false;
    if (!gpu_prepare_scene(st, s, w, h, &g, bounds, &used, &verts, &tris, &indirect))
        return false;
    uint32_t counters[2];
    if (!sdesk_gpu_render(st->gpu, &g, st->draws, used, indirect ? bounds : NULL, counters)) return false;
    if (dst) {
        ssc_frame_view_t view;
        if (!gpu_acquire(st, &view)) return false;
        if (view.stride_pixels == w) memcpy(dst, view.pixels, (size_t)w*h*4);
        else for (uint32_t y = 0; y < h; ++y)
            memcpy(dst + (size_t)y*w, view.pixels + (size_t)y*view.stride_pixels, (size_t)w*4);
        gpu_release(st);
    }
    if (stats) *stats = (sdesk_frame_stats_t){
        .draw_us = (uint32_t)(sdesk_now_us() - start), .vertices_submitted = verts,
        .triangles_submitted = tris, .triangles_rendered = tris,
        .draw_calls = counters[0], .triangles_reused = counters[1], .indirect_draws = indirect
    };
    return true;
}

/* Targets are allocated lazily on first draw or viewport/AA change. */
#define GPU_BACKEND(tag, api, label, cap) \
    static void* tag##_create(uint32_t w, uint32_t h, bool sg) { \
        (void)sg; return gpu_create(SDESK_BACKEND_##api, w, h); \
    } \
    const sdesk_backend_ops_t sdesk_backend_##tag = { \
        .kind = SDESK_BACKEND_##api, .id = #tag, .display_name = label, \
        .gpu_accelerated = true, .required_cap = cap, .max_in_flight = 2u, .driver = gpu_driver, \
        .create = tag##_create, .render_scene = gpu_render, .destroy = gpu_destroy, \
        .acquire = gpu_acquire, .release = gpu_release, \
        .enable_external = gpu_enable_external, .render_external = gpu_render_external, \
        .set_external_overlay = gpu_overlay \
    }
GPU_BACKEND(webgpu, WEBGPU, "WebGPU (wgpu)", SDESK_CAP_WEBGPU);
GPU_BACKEND(vulkan, VULKAN, "Vulkan", SDESK_CAP_VULKAN_HW);
GPU_BACKEND(gles3, GLES3, "OpenGL ES 3", SDESK_CAP_GLES3_EGL);
GPU_BACKEND(metal, METAL, "Metal", SDESK_CAP_METAL);

void sdesk_probe_gpu(sdesk_hw_caps_t* caps) {
    uint32_t mask = sdesk_gpu_probe();
    if (mask & (1u << SDESK_BACKEND_WEBGPU)) caps->caps_mask |= SDESK_CAP_WEBGPU;
    if (mask & (1u << SDESK_BACKEND_VULKAN)) caps->caps_mask |= SDESK_CAP_VULKAN_HW;
    if (mask & (1u << SDESK_BACKEND_GLES3)) caps->caps_mask |= SDESK_CAP_GLES3_EGL;
    if (mask & (1u << SDESK_BACKEND_METAL)) caps->caps_mask |= SDESK_CAP_METAL;
}
#endif
