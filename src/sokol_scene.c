/* sokol_scene.c — High-level Three.js-ergonomic 3D Scene API + Sokol
 * `util/sokol_shape.h` procedural mesh integration.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sokol_gfx.h"
#include "util/sokol_shape.h"
#include "sokol/sokol_scene.h"

/* Implemented in sokol_desk.c. */
extern bool sdesk_internal_render_scene(sdesk_ctx_t* ctx, const ssc_scene_t* scene,
                                        uint32_t* out_argb, sdesk_frame_stats_t* out_stats);

void ssc_mesh_init(ssc_mesh_t* mesh) {
    if (!mesh) return;
    /* A freed mesh can be reconstructed at exactly the same address. Keep
     * distinct generation ranges so retained draw/shadow data cannot alias. */
    static uint32_t next_generation;
    memset(mesh, 0, sizeof(*mesh));
    mesh->generation = __atomic_add_fetch(&next_generation, 65536u, __ATOMIC_RELAXED);
}

void ssc_mesh_free(ssc_mesh_t* mesh) {
    if (!mesh) return;
    if (mesh->owns_memory) {
        free(mesh->vertices);
        free(mesh->indices);
    }
    memset(mesh, 0, sizeof(*mesh));
}

void ssc_mesh_clear(ssc_mesh_t* mesh) {
    if (!mesh) return;
    if (!mesh->owns_memory) {
        mesh->vertices = NULL;
        mesh->indices = NULL;
        mesh->indices32 = NULL;
        mesh->vertex_cap = mesh->index_cap = 0;
    }
    mesh->vertex_count = 0u;
    mesh->index_count = 0u;
    mesh->bounds_valid = false;
    mesh->generation++;
}

bool ssc_texture_bind(ssc_texture_t* texture, const uint32_t* pixels, uint32_t width, uint32_t height) {
    if (!texture || !pixels || !width || !height || width > 16384 || height > 16384) return false;
    static uint32_t serial;
    *texture = (ssc_texture_t){pixels, width, height, __atomic_add_fetch(&serial, 1, __ATOMIC_RELAXED)};
    return true;
}

void ssc_mesh_touch(ssc_mesh_t* mesh) {
    if (!mesh) return;
    ++mesh->generation;
    mesh->bounds_valid = mesh->vertices && mesh->vertex_count;
    if (!mesh->bounds_valid) return;
    sm_vec3_t lo = mesh->vertices[0].pos, hi = lo;
    for (uint32_t i = 1; i < mesh->vertex_count; ++i) {
        sm_vec3_t p = mesh->vertices[i].pos;
        if (p.x < lo.x) lo.x = p.x;
        if (p.y < lo.y) lo.y = p.y;
        if (p.z < lo.z) lo.z = p.z;
        if (p.x > hi.x) hi.x = p.x;
        if (p.y > hi.y) hi.y = p.y;
        if (p.z > hi.z) hi.z = p.z;
    }
    mesh->bounds_min = lo;
    mesh->bounds_max = hi;
}

bool ssc_mesh_bind(ssc_mesh_t* mesh, ssc_vertex_t* vertices, uint32_t vertex_count,
                   uint16_t* indices, uint32_t* indices32, uint32_t index_count) {
    if (!mesh || !vertices || !vertex_count || !!indices == !!indices32 ||
        !index_count || index_count % 3 || (indices && vertex_count > 65536u) ||
        (uint64_t)vertex_count * sizeof(*vertices) > PTRDIFF_MAX ||
        (uint64_t)index_count * sizeof(uint32_t) > PTRDIFF_MAX) return false;
    if (mesh->owns_memory && (vertices == mesh->vertices || (indices && indices == mesh->indices)))
        return false;
    for (uint32_t i = 0; i < index_count; ++i)
        if ((indices ? indices[i] : indices32[i]) >= vertex_count) return false;
    uint32_t generation = mesh->generation;
    ssc_mesh_free(mesh);
    mesh->generation = generation;
    mesh->vertices = vertices;
    mesh->vertex_count = mesh->vertex_cap = vertex_count;
    mesh->indices = indices;
    mesh->indices32 = indices32;
    mesh->index_count = mesh->index_cap = index_count;
    ssc_mesh_touch(mesh);
    return true;
}

bool ssc_mesh_reserve(ssc_mesh_t* mesh, uint32_t max_verts, uint32_t max_indices) {
    if (!mesh || (!mesh->owns_memory && mesh->vertices) || max_verts > 65536u ||
        (uint64_t)max_indices * sizeof(uint16_t) > PTRDIFF_MAX) return false;
    if (max_verts > mesh->vertex_cap) {
        ssc_vertex_t* nv = (ssc_vertex_t*)realloc(
            mesh->owns_memory ? mesh->vertices : NULL,
            (size_t)max_verts * sizeof(ssc_vertex_t));
        if (!nv) return false;
        mesh->vertices = nv;
        mesh->vertex_cap = max_verts;
        mesh->owns_memory = true;
    }
    if (max_indices > mesh->index_cap) {
        uint16_t* ni = (uint16_t*)realloc(
            mesh->owns_memory ? mesh->indices : NULL,
            (size_t)max_indices * sizeof(uint16_t));
        if (!ni) return false;
        mesh->indices = ni;
        mesh->index_cap = max_indices;
        mesh->owns_memory = true;
    }
    return true;
}

uint16_t ssc_mesh_push_vertex(ssc_mesh_t* mesh, sm_vec3_t pos, sm_vec3_t nrm,
                              float u, float v, float r, float g, float b) {
    if (!mesh || mesh->vertex_count >= 65536u || (!mesh->owns_memory && mesh->vertices)) return 0u;
    if (mesh->vertex_count >= mesh->vertex_cap) {
        uint32_t next_cap = mesh->vertex_cap ? mesh->vertex_cap * 2u : 256u;
        if (next_cap > 65536u) next_cap = 65536u;
        if (!ssc_mesh_reserve(mesh, next_cap, mesh->index_cap)) return 0u;
    }
    uint32_t id = mesh->vertex_count++;
    ssc_vertex_t* dst = &mesh->vertices[id];
    dst->pos = pos;
    dst->normal = sm_v3_norm(nrm);
    dst->u = u;
    dst->v = v;
    dst->r = r;
    dst->g = g;
    dst->b = b;
    if (!mesh->bounds_valid) {
        mesh->bounds_min = pos;
        mesh->bounds_max = pos;
        mesh->bounds_valid = true;
    } else {
        if (pos.x < mesh->bounds_min.x) mesh->bounds_min.x = pos.x;
        if (pos.y < mesh->bounds_min.y) mesh->bounds_min.y = pos.y;
        if (pos.z < mesh->bounds_min.z) mesh->bounds_min.z = pos.z;
        if (pos.x > mesh->bounds_max.x) mesh->bounds_max.x = pos.x;
        if (pos.y > mesh->bounds_max.y) mesh->bounds_max.y = pos.y;
        if (pos.z > mesh->bounds_max.z) mesh->bounds_max.z = pos.z;
    }
    return (uint16_t)id;
}

bool ssc_mesh_push_tri(ssc_mesh_t* mesh, uint16_t a, uint16_t b, uint16_t c) {
    if (!mesh || (!mesh->owns_memory && mesh->vertices) || mesh->index_count > UINT32_MAX-3) return false;
    if (mesh->index_count + 3u > mesh->index_cap) {
        if (mesh->index_cap > UINT32_MAX/2) return false;
        uint32_t next_cap = mesh->index_cap ? mesh->index_cap * 2u : 512u;
        while (next_cap < mesh->index_count + 3u) next_cap *= 2u;
        if (!ssc_mesh_reserve(mesh, mesh->vertex_cap, next_cap)) return false;
    }
    mesh->indices[mesh->index_count++] = a;
    mesh->indices[mesh->index_count++] = b;
    mesh->indices[mesh->index_count++] = c;
    return true;
}

typedef struct sshape_full_vertex {
    float    x, y, z;
    uint32_t normal;
    uint16_t u, v;
    uint32_t color;
} sshape_full_vertex_t;

/* Convert a sokol_shape.h generated buffer into our backend-agnostic ssc_mesh_t. */
static bool import_sshape_state(ssc_mesh_t* mesh, const sshape_state_t* st,
                                const sshape_full_vertex_t* sverts, const uint16_t* sidx,
                                sm_vec3_t color) {
    if (!mesh || !st || !st->valid) return false;
    uint32_t vcount = (uint32_t)(st->vertices.data_size / sizeof(sshape_full_vertex_t));
    uint32_t icount = (uint32_t)(st->indices.data_size / sizeof(uint16_t));
    if (vcount == 0u || icount < 3u) return false;

    ssc_mesh_clear(mesh);
    if (!ssc_mesh_reserve(mesh, vcount, icount)) return false;

    for (uint32_t i = 0; i < vcount; ++i) {
        const sshape_full_vertex_t* sv = &sverts[i];
        /* Unpack sokol_shape BYTE4N packed normal (signed int8 x,y,z,w). */
        int8_t nx = (int8_t)( sv->normal        & 0xFFu);
        int8_t ny = (int8_t)((sv->normal >> 8)  & 0xFFu);
        int8_t nz = (int8_t)((sv->normal >> 16) & 0xFFu);
        sm_vec3_t nrm = sm_v3_norm(sm_v3((float)nx / 127.0f, (float)ny / 127.0f, (float)nz / 127.0f));
        float u = (float)sv->u / 32767.0f;
        float v = (float)sv->v / 32767.0f;
        (void)ssc_mesh_push_vertex(mesh, sm_v3(sv->x, sv->y, sv->z), nrm,
                                   u, v, color.x, color.y, color.z);
    }
    /* sokol_shape emits clockwise faces. Both scene backends (and borrowed
     * Three.js meshes) use CCW. Convert once, never in the draw loop. */
    for (uint32_t i = 0; i < icount; i += 3u) {
        mesh->indices[i] = sidx[i];
        mesh->indices[i + 1u] = sidx[i + 2u];
        mesh->indices[i + 2u] = sidx[i + 1u];
    }
    mesh->index_count = icount;
    mesh->generation++;
    return true;
}

static size_t sshape_full_vtx_size(void) {
    sshape_optional_components_t comps = { true, true, true };
    return sshape_vertex_size(&comps);
}

static bool build_sshape_common(ssc_mesh_t* mesh, sshape_sizes_t sizes,
                                void (*builder)(sshape_state_t*, const void*),
                                const void* shape_desc, sm_vec3_t color) {
    if (!mesh || sizes.vertices.num == 0u || sizes.vertices.num > 65536u || sizes.indices.num == 0u) return false;
    sshape_full_vertex_t* sverts = (sshape_full_vertex_t*)malloc(sizes.vertices.size);
    uint16_t* sidx = (uint16_t*)malloc(sizes.indices.size);
    if (!sverts || !sidx) {
        free(sverts);
        free(sidx);
        return false;
    }

    sshape_state_t st;
    memset(&st, 0, sizeof(st));
    st.vertices.buffer.ptr = sverts;
    st.vertices.buffer.size = sizes.vertices.size;
    st.indices.buffer.ptr = sidx;
    st.indices.buffer.size = sizes.indices.size;

    builder(&st, shape_desc);
    bool ok = import_sshape_state(mesh, &st, sverts, sidx, color);
    free(sverts);
    free(sidx);
    return ok;
}

static void box_trampoline(sshape_state_t* s, const void* d) {
    sshape_build_box(s, (const sshape_box_t*)d);
}
static void sphere_trampoline(sshape_state_t* s, const void* d) {
    sshape_build_sphere(s, (const sshape_sphere_t*)d);
}
static void torus_trampoline(sshape_state_t* s, const void* d) {
    sshape_build_torus(s, (const sshape_torus_t*)d);
}
static void cylinder_trampoline(sshape_state_t* s, const void* d) {
    sshape_build_cylinder(s, (const sshape_cylinder_t*)d);
}
static void plane_trampoline(sshape_state_t* s, const void* d) {
    sshape_build_plane(s, (const sshape_plane_t*)d);
}

bool ssc_mesh_build_box(ssc_mesh_t* mesh, float w, float h, float d, uint16_t tiles, sm_vec3_t color) {
    sshape_box_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.width = w;
    desc.height = h;
    desc.depth = d;
    desc.tiles = tiles ? tiles : 1u;
    desc.transform = sshape_mat4(sm_m4_identity().m);
    return build_sshape_common(mesh, sshape_box_sizes(desc.tiles, sshape_full_vtx_size()), box_trampoline, &desc, color);
}

bool ssc_mesh_build_sphere(ssc_mesh_t* mesh, float radius, uint16_t slices, uint16_t stacks, sm_vec3_t color) {
    sshape_sphere_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.radius = radius;
    desc.slices = slices >= 6u ? slices : 16u;
    desc.stacks = stacks >= 4u ? stacks : 12u;
    desc.transform = sshape_mat4(sm_m4_identity().m);
    return build_sshape_common(mesh, sshape_sphere_sizes(desc.slices, desc.stacks, sshape_full_vtx_size()), sphere_trampoline, &desc, color);
}

bool ssc_mesh_build_torus(ssc_mesh_t* mesh, float radius, float ring_radius, uint16_t sides, uint16_t rings, sm_vec3_t color) {
    sshape_torus_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.radius = radius;
    desc.ring_radius = ring_radius;
    desc.sides = sides >= 6u ? sides : 16u;
    desc.rings = rings >= 6u ? rings : 24u;
    desc.transform = sshape_mat4(sm_m4_identity().m);
    return build_sshape_common(mesh, sshape_torus_sizes(desc.sides, desc.rings, sshape_full_vtx_size()), torus_trampoline, &desc, color);
}

bool ssc_mesh_build_cylinder(ssc_mesh_t* mesh, float radius, float height, uint16_t slices, uint16_t stacks, sm_vec3_t color) {
    sshape_cylinder_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.radius = radius;
    desc.height = height;
    desc.slices = slices >= 6u ? slices : 16u;
    desc.stacks = stacks >= 1u ? stacks : 4u;
    desc.transform = sshape_mat4(sm_m4_identity().m);
    return build_sshape_common(mesh, sshape_cylinder_sizes(desc.slices, desc.stacks, sshape_full_vtx_size()), cylinder_trampoline, &desc, color);
}

bool ssc_mesh_build_plane(ssc_mesh_t* mesh, float w, float d, uint16_t tiles, sm_vec3_t color) {
    sshape_plane_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.width = w;
    desc.depth = d;
    desc.tiles = tiles ? tiles : 4u;
    desc.transform = sshape_mat4(sm_m4_identity().m);
    return build_sshape_common(mesh, sshape_plane_sizes(desc.tiles, sshape_full_vtx_size()), plane_trampoline, &desc, color);
}

bool ssc_mesh_build_torus_knot(ssc_mesh_t* mesh, uint32_t segs, uint32_t sides) {
    if (!mesh) return false;
    if (segs < 16u) segs = 64u;
    if (sides < 6u) sides = 12u;
    ssc_mesh_clear(mesh);
    if (!ssc_mesh_reserve(mesh, segs * sides, segs * sides * 6u)) return false;

    const float p = 2.0f, q = 3.0f, tube = 0.24f;
    for (uint32_t i = 0; i < segs; ++i) {
        float t = (float)i / (float)segs * 2.0f * SM_PI;
        float tn = (float)(i + 1u) / (float)segs * 2.0f * SM_PI;

        float r0 = 0.72f + 0.36f * cosf(q * t);
        sm_vec3_t c0 = sm_v3(r0 * cosf(p * t), 0.38f * sinf(q * t), r0 * sinf(p * t));
        float r1 = 0.72f + 0.36f * cosf(q * tn);
        sm_vec3_t c1 = sm_v3(r1 * cosf(p * tn), 0.38f * sinf(q * tn), r1 * sinf(p * tn));

        sm_vec3_t T = sm_v3_norm(sm_v3_sub(c1, c0));
        sm_vec3_t N = sm_v3_norm(sm_v3_cross(T, sm_v3(0.0f, 1.0f, 0.0f)));
        if (sm_v3_len(N) < 0.01f) N = sm_v3(1.0f, 0.0f, 0.0f);
        sm_vec3_t B = sm_v3_cross(T, N);

        float hue = (float)i / (float)segs;
        float cr = 0.38f + 0.56f * sinf(hue * 6.283f + 0.0f);
        float cg = 0.44f + 0.48f * sinf(hue * 6.283f + 2.1f);
        float cb = 0.54f + 0.42f * sinf(hue * 6.283f + 4.2f);

        for (uint32_t j = 0; j < sides; ++j) {
            float a = (float)j / (float)sides * 2.0f * SM_PI;
            float ca = cosf(a), sa = sinf(a);
            sm_vec3_t nrm = sm_v3_add(sm_v3_mul(N, ca), sm_v3_mul(B, sa));
            sm_vec3_t pos = sm_v3_add(c0, sm_v3_mul(nrm, tube));
            (void)ssc_mesh_push_vertex(mesh, pos, nrm, hue, (float)j / (float)sides, cr, cg, cb);
        }
    }
    for (uint32_t i = 0; i < segs; ++i) {
        uint32_t ni = (i + 1u) % segs;
        for (uint32_t j = 0; j < sides; ++j) {
            uint32_t nj = (j + 1u) % sides;
            uint16_t a = (uint16_t)(i * sides + j);
            uint16_t b = (uint16_t)(ni * sides + j);
            uint16_t c = (uint16_t)(ni * sides + nj);
            uint16_t d = (uint16_t)(i * sides + nj);
            ssc_mesh_push_tri(mesh, a, c, b);
            ssc_mesh_push_tri(mesh, a, d, c);
        }
    }
    mesh->generation++;
    return true;
}

bool ssc_mesh_build_crystal(ssc_mesh_t* mesh) {
    if (!mesh) return false;
    ssc_mesh_clear(mesh);
    const uint32_t sides = 8u;
    if (!ssc_mesh_reserve(mesh, sides * 12u, sides * 12u)) return false;

    sm_vec3_t top = sm_v3(0.0f, 1.35f, 0.0f);
    sm_vec3_t bot = sm_v3(0.0f, -1.35f, 0.0f);
    for (uint32_t i = 0; i < sides; ++i) {
        float a0 = (float)i / (float)sides * 2.0f * SM_PI;
        float a1 = (float)(i + 1u) / (float)sides * 2.0f * SM_PI;
        sm_vec3_t u0 = sm_v3(0.85f * cosf(a0),  0.32f, 0.85f * sinf(a0));
        sm_vec3_t u1 = sm_v3(0.85f * cosf(a1),  0.32f, 0.85f * sinf(a1));
        sm_vec3_t l0 = sm_v3(0.72f * cosf(a0), -0.32f, 0.72f * sinf(a0));
        sm_vec3_t l1 = sm_v3(0.72f * cosf(a1), -0.32f, 0.72f * sinf(a1));

        float cr = 0.25f + 0.35f * (float)(i & 1u);
        float cg = 0.78f;
        float cb = 0.96f;

        sm_vec3_t nt = sm_v3_norm(sm_v3_cross(sm_v3_sub(u1, top), sm_v3_sub(u0, top)));
        uint16_t v0 = ssc_mesh_push_vertex(mesh, top, nt, 0.5f, 0.0f, cr, cg, cb);
        uint16_t v1 = ssc_mesh_push_vertex(mesh, u1,  nt, 1.0f, 0.5f, cr, cg, cb);
        uint16_t v2 = ssc_mesh_push_vertex(mesh, u0,  nt, 0.0f, 0.5f, cr, cg, cb);
        ssc_mesh_push_tri(mesh, v0, v1, v2);

        sm_vec3_t nm = sm_v3_norm(sm_v3_cross(sm_v3_sub(u1, u0), sm_v3_sub(l1, u0)));
        uint16_t m0 = ssc_mesh_push_vertex(mesh, u0, nm, 0.0f, 0.0f, cr * 0.85f, cg * 0.92f, cb);
        uint16_t m1 = ssc_mesh_push_vertex(mesh, u1, nm, 1.0f, 0.0f, cr * 0.85f, cg * 0.92f, cb);
        uint16_t m2 = ssc_mesh_push_vertex(mesh, l1, nm, 1.0f, 1.0f, cr * 0.75f, cg * 0.82f, cb);
        uint16_t m3 = ssc_mesh_push_vertex(mesh, l0, nm, 0.0f, 1.0f, cr * 0.75f, cg * 0.82f, cb);
        ssc_mesh_push_tri(mesh, m0, m1, m2);
        ssc_mesh_push_tri(mesh, m0, m2, m3);

        sm_vec3_t nb = sm_v3_norm(sm_v3_cross(sm_v3_sub(l0, bot), sm_v3_sub(l1, bot)));
        uint16_t b0 = ssc_mesh_push_vertex(mesh, bot, nb, 0.5f, 1.0f, cr * 0.6f, cg * 0.7f, cb);
        uint16_t b1 = ssc_mesh_push_vertex(mesh, l0,  nb, 0.0f, 0.5f, cr * 0.6f, cg * 0.7f, cb);
        uint16_t b2 = ssc_mesh_push_vertex(mesh, l1,  nb, 1.0f, 0.5f, cr * 0.6f, cg * 0.7f, cb);
        ssc_mesh_push_tri(mesh, b0, b1, b2);
    }
    mesh->generation++;
    return true;
}

bool ssc_mesh_build_wave_field(ssc_mesh_t* mesh, uint32_t grid_n, float time_sec) {
    if (!mesh) return false;
    if (grid_n < 8u) grid_n = 20u;
    if (grid_n > 40u) grid_n = 40u;
    ssc_mesh_clear(mesh);
    uint32_t verts = (grid_n + 1u) * (grid_n + 1u);
    uint32_t tris = grid_n * grid_n * 2u;
    if (!ssc_mesh_reserve(mesh, verts, tris * 3u)) return false;

    for (uint32_t z = 0; z <= grid_n; ++z) {
        float vz = ((float)z / (float)grid_n - 0.5f) * 2.8f;
        for (uint32_t x = 0; x <= grid_n; ++x) {
            float vx = ((float)x / (float)grid_n - 0.5f) * 2.8f;
            float dist = sqrtf(vx * vx + vz * vz);
            float vy = 0.34f * sinf(dist * 3.8f - time_sec * 2.4f) * expf(-dist * 0.25f);
            float dydr = 0.34f * 3.8f * cosf(dist * 3.8f - time_sec * 2.4f) * expf(-dist * 0.25f);
            float nx = dist > 1e-4f ? -(vx / dist) * dydr : 0.0f;
            float nz = dist > 1e-4f ? -(vz / dist) * dydr : 0.0f;
            sm_vec3_t nrm = sm_v3_norm(sm_v3(nx, 1.0f, nz));
            float h01 = (vy + 0.35f) / 0.70f;
            if (h01 < 0.0f) h01 = 0.0f; else if (h01 > 1.0f) h01 = 1.0f;
            (void)ssc_mesh_push_vertex(mesh, sm_v3(vx, vy, vz), nrm,
                                       (float)x / (float)grid_n, (float)z / (float)grid_n,
                                       0.16f + 0.65f * h01, 0.55f + 0.35f * h01, 0.96f - 0.25f * h01);
        }
    }
    uint32_t stride = grid_n + 1u;
    for (uint32_t z = 0; z < grid_n; ++z) {
        for (uint32_t x = 0; x < grid_n; ++x) {
            uint16_t a = (uint16_t)(z * stride + x);
            uint16_t b = (uint16_t)(a + 1u);
            uint16_t c = (uint16_t)((z + 1u) * stride + x);
            uint16_t d = (uint16_t)(c + 1u);
            ssc_mesh_push_tri(mesh, a, c, b);
            ssc_mesh_push_tri(mesh, b, c, d);
        }
    }
    mesh->generation++;
    return true;
}

ssc_material_t ssc_material_default(void) {
    ssc_material_t m;
    memset(&m, 0, sizeof(m));
    m.shade = SSC_SHADE_PBR_SOLID;
    m.albedo = sm_v3(1.0f, 1.0f, 1.0f);
    m.emissive = sm_v3(0.0f, 0.0f, 0.0f);
    m.metallic = 0.35f;
    m.roughness = 0.32f;
    m.rim_strength = 0.42f;
    m.double_sided = false;
    m.use_vertex_color = true;
    return m;
}

void ssc_scene_apply_light_preset(ssc_scene_t* scene, int preset_id) {
    if (!scene) return;
    memset(scene->lights, 0, sizeof(scene->lights));

    if (preset_id == 1) {
        /* Sunset Neon */
        scene->bg_top_argb = 0xFF1D1328u;
        scene->bg_bottom_argb = 0xFF0A0812u;
        scene->ambient_sky = sm_v3(0.32f, 0.16f, 0.38f);
        scene->ambient_ground = sm_v3(0.14f, 0.08f, 0.12f);
        scene->lights[0] = (ssc_light_t){ true, sm_v3( 0.7f, 0.6f, 0.5f), sm_v3(1.00f, 0.48f, 0.32f), 1.15f };
        scene->lights[1] = (ssc_light_t){ true, sm_v3(-0.7f, 0.3f, 0.6f), sm_v3(0.55f, 0.35f, 1.00f), 0.75f };
    } else if (preset_id == 2) {
        /* Emerald Cyber */
        scene->bg_top_argb = 0xFF0C1F1Cu;
        scene->bg_bottom_argb = 0xFF060C0Du;
        scene->ambient_sky = sm_v3(0.14f, 0.34f, 0.30f);
        scene->ambient_ground = sm_v3(0.06f, 0.10f, 0.10f);
        scene->lights[0] = (ssc_light_t){ true, sm_v3( 0.6f, 0.8f, 0.5f), sm_v3(0.32f, 1.00f, 0.76f), 1.10f };
        scene->lights[1] = (ssc_light_t){ true, sm_v3(-0.8f, 0.2f, 0.4f), sm_v3(0.28f, 0.62f, 1.00f), 0.72f };
    } else {
        /* Studio Cyan / Amber */
        scene->bg_top_argb = 0xFF141B29u;
        scene->bg_bottom_argb = 0xFF090D14u;
        scene->ambient_sky = sm_v3(0.20f, 0.28f, 0.42f);
        scene->ambient_ground = sm_v3(0.09f, 0.10f, 0.13f);
        scene->lights[0] = (ssc_light_t){ true, sm_v3( 0.65f, 0.75f, 0.55f), sm_v3(0.85f, 0.96f, 1.00f), 1.10f };
        scene->lights[1] = (ssc_light_t){ true, sm_v3(-0.75f, 0.25f, 0.50f), sm_v3(1.00f, 0.68f, 0.36f), 0.68f };
    }
}

void ssc_camera_set_orbit(ssc_camera_t* cam, sm_vec3_t target, float yaw, float pitch, float dist) {
    if (!cam) return;
    if (pitch >  1.45f) pitch =  1.45f;
    if (pitch < -1.45f) pitch = -1.45f;
    if (dist < 1.2f) dist = 1.2f;
    if (dist > 25.0f) dist = 25.0f;
    float cp = cosf(pitch);
    cam->target = target;
    cam->position = sm_v3(
        target.x + dist * cp * sinf(yaw),
        target.y + dist * sinf(pitch),
        target.z + dist * cp * cosf(yaw));
    cam->up = sm_v3(0.0f, 1.0f, 0.0f);
}

void ssc_scene_init(ssc_scene_t* scene) {
    if (!scene) return;
    memset(scene, 0, sizeof(*scene));
    scene->nodes = scene->inline_nodes;
    scene->node_capacity = SSC_MAX_NODES;
    scene->camera.fov_deg = 48.0f;
    scene->camera.znear = 0.1f;
    scene->camera.zfar = 100.0f;
    ssc_camera_set_orbit(&scene->camera, sm_v3(0.0f, 0.0f, 0.0f), 0.45f, 0.35f, 4.2f);
    ssc_scene_apply_light_preset(scene, 0);
    scene->show_grid = true;
}

bool ssc_scene_reserve(ssc_scene_t* scene, uint32_t capacity) {
    if (!scene || !scene->nodes || capacity > SSC_NODE_LIMIT) return false;
    if (capacity <= scene->node_capacity) return true;
    bool embedded = scene->nodes == scene->inline_nodes;
    ssc_node_t* nodes = realloc(embedded ? NULL : scene->nodes, (size_t)capacity * sizeof(*nodes));
    if (!nodes) return false;
    if (embedded) memcpy(nodes, scene->nodes, scene->node_count * sizeof(*nodes));
    scene->nodes = nodes;
    scene->node_capacity = capacity;
    return true;
}

void ssc_scene_free(ssc_scene_t* scene) {
    if (!scene) return;
    if (scene->nodes != scene->inline_nodes) free(scene->nodes);
    scene->nodes = NULL;
    scene->node_count = scene->node_capacity = 0;
}

int ssc_scene_add_node(ssc_scene_t* scene, const ssc_mesh_t* mesh, ssc_material_t mat) {
    if (!scene || !mesh || scene->node_count >= scene->node_capacity) return -1;
    int idx = (int)scene->node_count++;
    ssc_node_t* n = &scene->nodes[idx];
    memset(n, 0, sizeof(*n));
    n->active = true;
    n->visible = true;
    n->mesh = mesh;
    n->material = mat;
    n->scale = sm_v3(1.0f, 1.0f, 1.0f);
    n->world_matrix = sm_m4_identity();
    return idx;
}

void ssc_scene_clear_nodes(ssc_scene_t* scene) {
    if (!scene) return;
    scene->node_count = 0u;
}

bool ssc_render(sdesk_ctx_t* ctx, const ssc_scene_t* scene, uint32_t* out_argb,
                sdesk_frame_stats_t* out_stats) {
    if (!ctx || !scene) return false;
    return sdesk_internal_render_scene(ctx, scene, out_argb, out_stats);
}
