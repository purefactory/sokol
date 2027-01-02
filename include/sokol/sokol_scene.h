/* sokol_scene.h — High-level, Three.js-ergonomic 3D Scene API over libsokol.
 *
 * Shared native scene interface for hardware and portable C renderers.
 * Meshes and textures are borrowed by nodes and must outlive submission.
 *
 * Procedural meshes integrate directly with Sokol's `util/sokol_shape.h`.
 */
#ifndef SOKOL_DESK_SCENE_H
#define SOKOL_DESK_SCENE_H

#include <stdbool.h>
#include <stdint.h>
#include "sokol_desk.h"
#include "sokol_math.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SSC_MAX_LIGHTS 16 /* slot 0 owns the directional shadow map */
#define SSC_MAX_NODES  2048 /* default inline capacity; also the legacy bridge limit */
#define SSC_NODE_LIMIT 65535u

typedef enum ssc_shade_mode {
    SSC_SHADE_PBR_SOLID = 0, /* Blinn-Phong / metallic-roughness PBR + rim light */
    SSC_SHADE_WIREFRAME = 1, /* Crisp antialiased/Bresenham wireframe overlay */
    SSC_SHADE_NORMALS   = 2, /* World-space normal visualization */
    SSC_SHADE_HOLOGRAM  = 3, /* Fresnel rim + scanline hologram */
    SSC_SHADE_UNLIT     = 4, /* Flat vertex/albedo color */
    SSC_SHADE_LAMBERT   = 5,
    SSC_SHADE_GLOW      = 6, /* XY billboard, unit diameter */
    SSC_SHADE_RUNE      = 7, /* XZ unit disc */
    SSC_SHADE_RANGE     = 8,
    SSC_SHADE_SHOCK     = 9,
    SSC_SHADE_WATER     = 10,
    SSC_SHADE_VORTEX    = 11,
    SSC_SHADE_BEACON    = 12,
    SSC_SHADE_CATCHER   = 13,
    SSC_SHADE_POOL      = 14,
    SSC_SHADE_OCEAN     = 15, /* Physical GPU Gerstner waves + GGX/Fresnel/SSS/caustics/foam + PCF shadows */
    SSC_SHADE_SKY       = 16, /* Physical Rayleigh/Mie atmospheric sky dome + sun disk + clouds */
} ssc_shade_mode_t;

typedef struct ssc_vertex {
    sm_vec3_t pos;
    sm_vec3_t normal;
    float     u, v;
    float     r, g, b;
} ssc_vertex_t;

typedef struct ssc_mesh {
    ssc_vertex_t* vertices;
    uint16_t*     indices;
    uint32_t*     indices32; /* optional, mutually exclusive with indices */
    uint32_t      vertex_count;
    uint32_t      index_count; /* multiple of 3 (triangle list) */
    uint32_t      vertex_cap;
    uint32_t      index_cap;
    bool          owns_memory;
    uint32_t      generation;  /* bumped whenever vertex/index data changes */
    sm_vec3_t     bounds_min;
    sm_vec3_t     bounds_max;
    bool          bounds_valid;
} ssc_mesh_t;

static inline uint32_t ssc_mesh_index(const ssc_mesh_t* mesh, uint32_t i) {
    return mesh->indices32 ? mesh->indices32[i] : mesh->indices[i];
}

/* Tightly packed 0xAARRGGBB. RGB modulates shaded color in the material's
 * color space. Alpha is reserved; opacity continues to control blending. */
typedef struct ssc_texture {
    const uint32_t* pixels;
    uint32_t width, height, generation;
} ssc_texture_t;

static inline sm_vec3_t ssc_texture_sample(const ssc_texture_t* t, float u, float v) {
    uint32_t x = !(u > 0) ? 0 : u >= 1 ? t->width - 1 : (uint32_t)(u * t->width);
    uint32_t y = !(v > 0) ? 0 : v >= 1 ? t->height - 1 : (uint32_t)(v * t->height);
    uint32_t c = t->pixels[y * t->width + x];
    return sm_v3(((c >> 16) & 255) / 255.f, ((c >> 8) & 255) / 255.f, (c & 255) / 255.f);
}

typedef struct ssc_material {
    ssc_shade_mode_t shade;
    sm_vec3_t        albedo;
    sm_vec3_t        emissive;
    float            metallic;    /* 0..1 */
    float            roughness;   /* 0.05..1 */
    float            rim_strength;
    bool             double_sided;
    bool             use_vertex_color;
    bool             linear_rgb, flat, cast_shadow, receive_shadow;
    bool             blend, additive;
    float            opacity;
    const ssc_texture_t* texture;
} ssc_material_t;

typedef struct ssc_light {
    bool      enabled;
    sm_vec3_t direction; /* world-space vector toward light */
    sm_vec3_t color;
    float     intensity;
} ssc_light_t;

typedef struct ssc_camera {
    sm_vec3_t position;
    sm_vec3_t target;
    sm_vec3_t up;
    float     fov_deg;
    float     znear;
    float     zfar;
} ssc_camera_t;

typedef struct ssc_node {
    bool           active;
    bool           visible;
    const ssc_mesh_t* mesh;
    ssc_material_t material;
    sm_vec3_t      position;
    sm_vec3_t      rotation; /* Euler XYZ radians */
    sm_vec3_t      scale;
    sm_mat4_t      world_matrix;
    bool           use_custom_matrix;
} ssc_node_t;

typedef enum {
    SSC_AA_NONE,
    SSC_AA_EDGE,
    SSC_AA_SSAA_4X
} ssc_antialias_t;

typedef struct ssc_scene {
    ssc_camera_t camera;
    ssc_light_t  lights[SSC_MAX_LIGHTS];
    sm_vec3_t    ambient_sky;
    sm_vec3_t    ambient_ground;
    uint32_t     bg_top_argb;
    uint32_t     bg_bottom_argb;
    bool         show_grid;
    ssc_antialias_t antialias;
    float        time_sec;
    /* Opt-in for large, order-independent opaque instance sets. Unsupported
     * devices and mixed batches retain CPU frustum culling. */
    bool         gpu_culling;
    ssc_node_t*  nodes;
    uint32_t     node_count, node_capacity;
    ssc_node_t   inline_nodes[SSC_MAX_NODES];
} ssc_scene_t;

/* ---- Mesh lifecycle & procedural geometry (backed by sokol_shape.h) ------
 * Front faces wind counterclockwise when viewed from outside (before the
 * viewport Y flip). Borrowed and procedural meshes use the same convention. */

void ssc_mesh_init(ssc_mesh_t* mesh);
void ssc_mesh_free(ssc_mesh_t* mesh);
void ssc_mesh_clear(ssc_mesh_t* mesh);
/* Bind caller-owned buffers without copying. Exactly one index stream must
 * be provided. No reallocations or frees of borrowed buffers are performed. */
bool ssc_mesh_bind(ssc_mesh_t* mesh, ssc_vertex_t* vertices, uint32_t vertex_count,
                   uint16_t* indices, uint32_t* indices32, uint32_t index_count);
void ssc_mesh_touch(ssc_mesh_t* mesh);
bool ssc_texture_bind(ssc_texture_t* texture, const uint32_t* pixels, uint32_t width, uint32_t height);
bool ssc_mesh_reserve(ssc_mesh_t* mesh, uint32_t max_verts, uint32_t max_indices);
uint16_t ssc_mesh_push_vertex(ssc_mesh_t* mesh, sm_vec3_t pos, sm_vec3_t nrm,
                              float u, float v, float r, float g, float b);
bool ssc_mesh_push_tri(ssc_mesh_t* mesh, uint16_t a, uint16_t b, uint16_t c);

/* Build meshes using Sokol's official `util/sokol_shape.h` generators. */
bool ssc_mesh_build_box(ssc_mesh_t* mesh, float w, float h, float d, uint16_t tiles, sm_vec3_t color);
bool ssc_mesh_build_sphere(ssc_mesh_t* mesh, float radius, uint16_t slices, uint16_t stacks, sm_vec3_t color);
bool ssc_mesh_build_torus(ssc_mesh_t* mesh, float radius, float ring_radius, uint16_t sides, uint16_t rings, sm_vec3_t color);
bool ssc_mesh_build_cylinder(ssc_mesh_t* mesh, float radius, float height, uint16_t slices, uint16_t stacks, sm_vec3_t color);
bool ssc_mesh_build_plane(ssc_mesh_t* mesh, float w, float d, uint16_t tiles, sm_vec3_t color);

/* Built-in artistic showcase meshes (matching Studio 3D presets). */
bool ssc_mesh_build_torus_knot(ssc_mesh_t* mesh, uint32_t segs, uint32_t sides);
bool ssc_mesh_build_crystal(ssc_mesh_t* mesh);
bool ssc_mesh_build_wave_field(ssc_mesh_t* mesh, uint32_t grid_n, float time_sec);

/* ---- Scene, camera, material & lighting helpers -------------------------- */

ssc_material_t ssc_material_default(void);
void ssc_scene_init(ssc_scene_t* scene);
/* Do not shallow-copy initialized scenes. Reserve explicitly before adding
 * more than SSC_MAX_NODES. Growth invalidates pointers but not node indices. */
bool ssc_scene_reserve(ssc_scene_t* scene, uint32_t capacity);
void ssc_scene_free(ssc_scene_t* scene);
void ssc_scene_apply_light_preset(ssc_scene_t* scene, int preset_id);
void ssc_camera_set_orbit(ssc_camera_t* cam, sm_vec3_t target, float yaw, float pitch, float dist);

/* Add a node to the scene; returns node index or -1 if full. */
int ssc_scene_add_node(ssc_scene_t* scene, const ssc_mesh_t* mesh, ssc_material_t mat);
void ssc_scene_clear_nodes(ssc_scene_t* scene);

/* Hardware present target: a sub-rectangle of a shared-memory canvas that a
 * GPU backend may blit directly from its render target, skipping the CPU
 * readback/convert pass. Set on a context with ssc_set_present_target; the
 * next ssc_render presents into it when the backend supports direct present
 * and the requested view size matches the target rectangle. */
typedef struct ssc_present_target {
    uint32_t* base;       /* top-left of the whole canvas */
    int32_t   shm_id;     /* canvas shared-memory id (> 0 when blittable) */
    uint32_t  canvas_w, canvas_h;
    int32_t   off_x, off_y; /* target rectangle inside the canvas */
    uint32_t  w, h;         /* target rectangle size */
    bool      valid;
} ssc_present_target_t;

void ssc_set_present_target(sdesk_ctx_t* ctx, const ssc_present_target_t* target);

/* Render the scene using the context's active backend into `out_argb`
 * (or ctx's internal framebuffer when `out_argb == NULL`). */
bool ssc_render(sdesk_ctx_t* ctx, const ssc_scene_t* scene, uint32_t* out_argb,
                sdesk_frame_stats_t* out_stats);

/* For presenters that still display the previous frame from this context.
 * Both outputs are required. On success with frame_reused set, out_argb is
 * untouched: keep the front buffer and do not swap. Use ssc_render after a
 * failed presentation or when the previous image is no longer displayed. */
bool ssc_render_if_changed(sdesk_ctx_t* ctx, const ssc_scene_t* scene, uint32_t* out_argb,
                           sdesk_frame_stats_t* out_stats);

/* Optional split-phase path. One pending frame per context. Submit consumes
 * inputs synchronously but does not wait for GPU readback. Acquire waits for
 * that exact frame and borrows its storage until release or context destruction.
 * Do not resize, switch backends or render again while a frame is pending.
 * CPU backends complete inline. Stride may include GPU row padding. */
typedef struct ssc_frame_view {
    const uint32_t* pixels;
    uint32_t width, height, stride_pixels;
} ssc_frame_view_t;

bool ssc_submit(sdesk_ctx_t* ctx, const ssc_scene_t* scene);
bool ssc_acquire(sdesk_ctx_t* ctx, ssc_frame_view_t* view, sdesk_frame_stats_t* stats);
void ssc_release(sdesk_ctx_t* ctx);
/* Opt-in pipelined submit/acquire queue depth (1 = default, 2 = overlap GPU
 * work of frame N+1 with readback/present of frame N). Must be called with no
 * frames pending. Returns the active depth supported by the current backend. */
uint32_t ssc_set_pipeline_depth(sdesk_ctx_t* ctx, uint32_t depth);

/* Desk-GPU v1.4: zero-readback external swapchain present. */
bool sdesk_enable_external_present(sdesk_ctx_t* ctx);
/* Cache straight-alpha ARGB8888 for external resolve. Pixels are borrowed
 * only during this call. NULL disables the overlay. */
bool ssc_set_external_overlay(sdesk_ctx_t* ctx, const ssc_texture_t* overlay);
bool ssc_render_external(sdesk_ctx_t* ctx, const ssc_scene_t* scene,
                         sdesk_external_frame_t* out_frame,
                         sdesk_frame_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* SOKOL_DESK_SCENE_H */
