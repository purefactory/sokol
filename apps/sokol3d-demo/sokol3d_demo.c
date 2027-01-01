/* sokol3d-demo — Pure-C Interactive 3D Showcase & Capability Verifier for libsokol.
 *
 * Zero desktop / NSH / JS dependency: runs natively on EwokOS (/dev/x via libx,
 * libgraph, libfont) as well as inside ewokos-desktop (via xdeskd), and runs
 * headless CLI verification / screenshot capture on macOS / Linux / EwokOS.
 *
 * Showcases 4 procedural 3D scenes covering the full libsokol C API:
 *   Scene 0 (PBR + Shadows): Procedural sokol_shape meshes (torus knot, spheres,
 *           boxes, cylinder, textured floor), directional shadow map, PBR
 *           metallic/roughness, additive glow billboards & rune disc.
 *   Scene 1 (Shaders & FX):  Dynamic vertex wave field, holographic crystal,
 *           normals-shaded torus, wireframe ring.
 *   Scene 2 (Skinning+TRS):  5-joint linear-blend skeletal skinning
 *           (ssc_joint_matrices + ssc_skin_mesh) with real-time shadows and
 *           keyframed TRS cube (ssc_sample_trs).
 *   Scene 3 (BVH + LOD):     24x24 (576) sphere field with 3-tier distance LODs,
 *           BVH frustum culling (ssc_world_create/collect), and optional GPU
 *           compute + indirect culling (scene.gpu_culling).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "sokol/sokol_desk.h"
#include "sokol/sokol_math.h"
#include "sokol/sokol_scene.h"
#include "sokol/sokol_world.h"

#if defined(__ewokos__) && !defined(SOKOL3D_DEMO_STANDALONE)
#define SOKOL3D_HAS_EWOK_XWIN 1
#include <ewoksys/kernel_tic.h>
#include <font/font.h>
#include <graph/graph.h>
#include <mouse/mouse.h>
#include <x/x.h>
#include <x/xwin.h>
#endif

#define SCENE_COUNT    4
#define TEX_SIZE       64
#define SKIN_JOINTS    5
#define SKIN_SEGMENTS  20
#define SKIN_SIDES     12
#define BVH_GRID_N     24 /* 24x24 = 576 objects */
#define BVH_OBJ_COUNT  (BVH_GRID_N * BVH_GRID_N)
#define TOOLBAR_H      36
#define STATUSBAR_H    28
#define XAPP_TARGET_PERIOD_US 6000ull

typedef struct {
    int32_t x, y, w, h;
} ui_rect_t;

typedef struct {
    /* Procedural meshes */
    ssc_mesh_t m_knot;
    ssc_mesh_t m_sphere_hi;
    ssc_mesh_t m_sphere_mid;
    ssc_mesh_t m_sphere_lo;
    ssc_mesh_t m_box;
    ssc_mesh_t m_cyl;
    ssc_mesh_t m_torus;
    ssc_mesh_t m_floor;
    ssc_mesh_t m_quad;
    ssc_mesh_t m_crystal;
    ssc_mesh_t m_wave;

    /* Procedural texture (64x64 ARGB checkerboard + studio grid) */
    uint32_t      tex_pixels[TEX_SIZE * TEX_SIZE];
    ssc_texture_t floor_tex;

    /* Skeletal skinning data (Scene 2) */
    ssc_mesh_t     m_skin;
    ssc_vertex_t*  skin_bind;
    ssc_weights_t* skin_weights;
    sm_mat4_t      skin_inv_bind[SKIN_JOINTS];
    int32_t        skin_parents[SKIN_JOINTS];
    ssc_trs_key_t  skin_keys[3];

    /* BVH + 3-tier LOD world (Scene 3) */
    ssc_scene_t       bvh_source;
    ssc_world_t*      bvh_world;
    ssc_lod_level_t   lod_levels[2];
    ssc_lod_chain_t   lod_chains[BVH_OBJ_COUNT + 1];
    ssc_world_stats_t world_stats;

    /* Active render scene & state */
    ssc_scene_t          scene;
    sdesk_ctx_t*         ctx;
    sdesk_backend_info_t binfo;
    sdesk_hw_caps_t      hwcaps;
    sdesk_frame_stats_t  last_stats;

    int             scene_id;
    int             shade_override; /* 0=Auto, 1=PBR, 2=Wireframe, 3=Normals, 4=Hologram */
    int             light_preset;
    ssc_antialias_t aa;
    bool            gpu_culling;
    bool            paused;
    bool            auto_orbit;
    float           yaw;
    float           pitch;
    float           dist;
    float           time_sec;

    uint32_t view_w;
    uint32_t view_h;
    uint32_t fps;
    uint32_t fps_frames;
    uint64_t fps_t0_us;
} demo_t;

static const char* k_scene_names[SCENE_COUNT] = {
    "1:PBR+Shadow",
    "2:FX+Wave",
    "3:Skin+TRS",
    "4:BVH+LOD"
};

#if defined(SOKOL3D_HAS_EWOK_XWIN)
static const char* k_shade_names[5] = {
    "Auto", "PBR", "Wire", "Norm", "Holo"
};

static const char* k_aa_names[3] = {
    "None", "Edge", "SSAA4x"
};
#endif

/* ---- Procedural asset builders ------------------------------------------- */

static void build_floor_texture(demo_t* d) {
    for (int y = 0; y < TEX_SIZE; ++y) {
        for (int x = 0; x < TEX_SIZE; ++x) {
            int cx = (x >> 3) & 1;
            int cy = (y >> 3) & 1;
            bool border = (x % 8 == 0) || (y % 8 == 0);
            uint32_t r, g, b;
            if (border) {
                r = 78; g = 104; b = 138;
            } else if ((cx ^ cy) == 0) {
                r = 46; g = 58; b = 78;
            } else {
                r = 62; g = 76; b = 100;
            }
            d->tex_pixels[y * TEX_SIZE + x] = 0xFF000000u | (r << 16) | (g << 8) | b;
        }
    }
    ssc_texture_bind(&d->floor_tex, d->tex_pixels, TEX_SIZE, TEX_SIZE);
}

static bool build_unit_quad(ssc_mesh_t* m) {
    ssc_mesh_init(m);
    if (!ssc_mesh_reserve(m, 4, 6)) return false;
    sm_vec3_t n = sm_v3(0.0f, 0.0f, 1.0f);
    uint16_t v0 = ssc_mesh_push_vertex(m, sm_v3(-0.5f, -0.5f, 0.0f), n, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    uint16_t v1 = ssc_mesh_push_vertex(m, sm_v3( 0.5f, -0.5f, 0.0f), n, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    uint16_t v2 = ssc_mesh_push_vertex(m, sm_v3( 0.5f,  0.5f, 0.0f), n, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
    uint16_t v3 = ssc_mesh_push_vertex(m, sm_v3(-0.5f,  0.5f, 0.0f), n, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f);
    return ssc_mesh_push_tri(m, v0, v1, v2) && ssc_mesh_push_tri(m, v0, v2, v3);
}

static bool build_skinned_pillar(demo_t* d) {
    const uint32_t rings = SKIN_SEGMENTS + 1u;
    const uint32_t vcount = rings * SKIN_SIDES;
    const uint32_t icount = SKIN_SEGMENTS * SKIN_SIDES * 6u;
    ssc_mesh_init(&d->m_skin);
    if (!ssc_mesh_reserve(&d->m_skin, vcount, icount)) return false;
    d->skin_bind = (ssc_vertex_t*)calloc(vcount, sizeof(ssc_vertex_t));
    d->skin_weights = (ssc_weights_t*)calloc(vcount, sizeof(ssc_weights_t));
    if (!d->skin_bind || !d->skin_weights) return false;

    const float total_h = 2.6f;
    for (uint32_t r = 0; r < rings; ++r) {
        float t = (float)r / (float)SKIN_SEGMENTS;
        float y = t * total_h;
        float rad = 0.42f * (1.0f - 0.55f * t) + 0.06f * sinf(t * SM_PI * 4.0f);
        float jf = t * (float)(SKIN_JOINTS - 1);
        uint16_t j0 = (uint16_t)jf;
        if (j0 >= SKIN_JOINTS - 1) j0 = SKIN_JOINTS - 2;
        uint16_t j1 = (uint16_t)(j0 + 1);
        float w1 = jf - (float)j0;
        if (w1 < 0.0f) w1 = 0.0f;
        if (w1 > 1.0f) w1 = 1.0f;
        float w0 = 1.0f - w1;

        for (uint32_t s = 0; s < SKIN_SIDES; ++s) {
            float ang = (float)s * (2.0f * SM_PI / (float)SKIN_SIDES);
            float ca = cosf(ang), sa = sinf(ang);
            sm_vec3_t pos = sm_v3(rad * ca, y, rad * sa);
            sm_vec3_t nrm = sm_v3_norm(sm_v3(ca, 0.18f, sa));
            float cr = 0.25f + 0.70f * t;
            float cg = 0.85f - 0.35f * t;
            float cb = 0.95f - 0.55f * t;
            uint16_t idx = ssc_mesh_push_vertex(&d->m_skin, pos, nrm,
                    (float)s / (float)SKIN_SIDES, t, cr, cg, cb);
            d->skin_bind[idx] = d->m_skin.vertices[idx];
            d->skin_weights[idx].joint[0] = j0;
            d->skin_weights[idx].joint[1] = j1;
            d->skin_weights[idx].weight[0] = w0;
            d->skin_weights[idx].weight[1] = w1;
        }
    }
    for (uint32_t r = 0; r < SKIN_SEGMENTS; ++r) {
        for (uint32_t s = 0; s < SKIN_SIDES; ++s) {
            uint32_t s1 = (s + 1u) % SKIN_SIDES;
            uint16_t a = (uint16_t)(r * SKIN_SIDES + s);
            uint16_t b = (uint16_t)(r * SKIN_SIDES + s1);
            uint16_t c = (uint16_t)((r + 1u) * SKIN_SIDES + s1);
            uint16_t e = (uint16_t)((r + 1u) * SKIN_SIDES + s);
            /* Outward-facing CCW winding */
            ssc_mesh_push_tri(&d->m_skin, a, c, b);
            ssc_mesh_push_tri(&d->m_skin, a, e, c);
        }
    }

    const float seg_h = total_h / (float)(SKIN_JOINTS - 1);
    for (int j = 0; j < SKIN_JOINTS; ++j) {
        d->skin_parents[j] = j - 1;
        d->skin_inv_bind[j] = sm_m4_translate(sm_v3(0.0f, -seg_h * (float)j, 0.0f));
    }

    d->skin_keys[0] = (ssc_trs_key_t){ 0.0f, sm_v3( 1.5f, 1.3f, 0.0f), sm_v3(0.0f, 0.0f, 0.0f), sm_v3(0.32f, 0.32f, 0.32f) };
    d->skin_keys[1] = (ssc_trs_key_t){ 2.0f, sm_v3(-1.5f, 2.0f, 0.6f), sm_v3(0.6f, 3.14f, 0.4f), sm_v3(0.46f, 0.46f, 0.46f) };
    d->skin_keys[2] = (ssc_trs_key_t){ 4.0f, sm_v3( 1.5f, 1.3f, 0.0f), sm_v3(0.0f, 6.28f, 0.0f), sm_v3(0.32f, 0.32f, 0.32f) };
    return true;
}

static bool build_bvh_world(demo_t* d) {
    ssc_scene_init(&d->bvh_source);
    if (!ssc_scene_reserve(&d->bvh_source, BVH_OBJ_COUNT + 4u)) return false;

    d->lod_levels[0] = (ssc_lod_level_t){ 6.5f, &d->m_sphere_mid };
    d->lod_levels[1] = (ssc_lod_level_t){ 11.5f, &d->m_sphere_lo };

    /* Floor */
    ssc_material_t fm = ssc_material_default();
    fm.albedo = sm_v3(0.85f, 0.90f, 0.96f);
    fm.roughness = 0.78f;
    fm.receive_shadow = true;
    fm.texture = &d->floor_tex;
    int fi = ssc_scene_add_node(&d->bvh_source, &d->m_floor, fm);
    if (fi >= 0) {
        d->bvh_source.nodes[fi].position = sm_v3(0.0f, -0.55f, 0.0f);
        d->bvh_source.nodes[fi].scale = sm_v3(3.8f, 1.0f, 3.8f);
        d->lod_chains[fi] = (ssc_lod_chain_t){ NULL, 0 };
    }

    /* 24x24 = 576 metallic/ceramic spheres with 3-tier distance LOD */
    const float spacing = 0.96f;
    const float half = 0.5f * (float)(BVH_GRID_N - 1) * spacing;
    for (int gz = 0; gz < BVH_GRID_N; ++gz) {
        for (int gx = 0; gx < BVH_GRID_N; ++gx) {
            float fx = (float)gx / (float)(BVH_GRID_N - 1);
            float fz = (float)gz / (float)(BVH_GRID_N - 1);
            ssc_material_t m = ssc_material_default();
            m.albedo = sm_v3(0.25f + 0.70f * fx, 0.35f + 0.55f * (1.0f - fz), 0.90f - 0.55f * fx);
            m.metallic = ((gx + gz) & 1) ? 0.75f : 0.15f;
            m.roughness = ((gx + gz) & 1) ? 0.25f : 0.55f;
            m.cast_shadow = (gx >= 9 && gx <= 14 && gz >= 9 && gz <= 14);
            m.receive_shadow = true;
            int ni = ssc_scene_add_node(&d->bvh_source, &d->m_sphere_hi, m);
            if (ni >= 0) {
                float px = (float)gx * spacing - half;
                float pz = (float)gz * spacing - half;
                float py = 0.35f * sinf(px * 0.65f) * cosf(pz * 0.65f);
                d->bvh_source.nodes[ni].position = sm_v3(px, py, pz);
                d->bvh_source.nodes[ni].scale = sm_v3(0.34f, 0.34f, 0.34f);
                d->lod_chains[ni] = (ssc_lod_chain_t){ d->lod_levels, 2 };
            }
        }
    }

    d->bvh_world = ssc_world_create(&d->bvh_source, d->lod_chains);
    return d->bvh_world != NULL;
}

static bool demo_init_assets(demo_t* d) {
    build_floor_texture(d);
    if (!ssc_mesh_build_torus_knot(&d->m_knot, 96, 16)) return false;
    if (!ssc_mesh_build_sphere(&d->m_sphere_hi, 1.0f, 24, 16, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_sphere(&d->m_sphere_mid, 1.0f, 12, 8, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_sphere(&d->m_sphere_lo, 1.0f, 7, 5, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_box(&d->m_box, 1.0f, 1.0f, 1.0f, 2, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_cylinder(&d->m_cyl, 0.45f, 1.0f, 20, 4, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_torus(&d->m_torus, 1.0f, 0.22f, 18, 36, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!ssc_mesh_build_plane(&d->m_floor, 8.0f, 8.0f, 8, sm_v3(1.0f, 1.0f, 1.0f))) return false;
    if (!build_unit_quad(&d->m_quad)) return false;
    if (!ssc_mesh_build_crystal(&d->m_crystal)) return false;
    if (!ssc_mesh_build_wave_field(&d->m_wave, 28, 0.0f)) return false;
    if (!build_skinned_pillar(d)) return false;
    if (!build_bvh_world(d)) return false;
    return true;
}

static void demo_free_assets(demo_t* d) {
    if (d->bvh_world) {
        ssc_world_destroy(d->bvh_world);
        d->bvh_world = NULL;
    }
    ssc_scene_free(&d->bvh_source);
    ssc_scene_free(&d->scene);
    free(d->skin_bind);
    free(d->skin_weights);
    ssc_mesh_free(&d->m_skin);
    ssc_mesh_free(&d->m_wave);
    ssc_mesh_free(&d->m_crystal);
    ssc_mesh_free(&d->m_quad);
    ssc_mesh_free(&d->m_floor);
    ssc_mesh_free(&d->m_torus);
    ssc_mesh_free(&d->m_cyl);
    ssc_mesh_free(&d->m_box);
    ssc_mesh_free(&d->m_sphere_lo);
    ssc_mesh_free(&d->m_sphere_mid);
    ssc_mesh_free(&d->m_sphere_hi);
    ssc_mesh_free(&d->m_knot);
}

/* ---- Scene update (4 capability scenes) ---------------------------------- */

static ssc_shade_mode_t resolve_shade(const demo_t* d, ssc_shade_mode_t natural) {
    if (d->shade_override == 0) return natural;
    switch (d->shade_override) {
    case 1: return SSC_SHADE_PBR_SOLID;
    case 2: return SSC_SHADE_WIREFRAME;
    case 3: return SSC_SHADE_NORMALS;
    case 4: return SSC_SHADE_HOLOGRAM;
    default: return natural;
    }
}

static void apply_common_scene_settings(demo_t* d, ssc_scene_t* sc, sm_vec3_t target) {
    ssc_scene_apply_light_preset(sc, d->light_preset);
    sc->bg_top_argb = 0xFF0A1324u;
    sc->bg_bottom_argb = 0xFF1A2D4Cu;
    sc->show_grid = (d->scene_id == 1);
    sc->antialias = d->aa;
    sc->time_sec = d->time_sec;
    sc->gpu_culling = d->gpu_culling;
    sc->camera.fov_deg = 46.0f;
    sc->camera.znear = 0.1f;
    sc->camera.zfar = 80.0f;
    ssc_camera_set_orbit(&sc->camera, target, d->yaw, d->pitch, d->dist);
}

static void update_scene_pbr(demo_t* d) {
    ssc_scene_t* sc = &d->scene;
    ssc_scene_clear_nodes(sc);
    apply_common_scene_settings(d, sc, sm_v3(0.0f, 0.45f, 0.0f));
    const float t = d->time_sec;

    ssc_material_t floor_m = ssc_material_default();
    floor_m.albedo = sm_v3(0.95f, 0.96f, 1.0f);
    floor_m.roughness = 0.72f;
    floor_m.receive_shadow = true;
    floor_m.texture = &d->floor_tex;
    int ni = ssc_scene_add_node(sc, &d->m_floor, floor_m);
    if (ni >= 0) sc->nodes[ni].position = sm_v3(0.0f, -0.75f, 0.0f);

    ssc_material_t ped_m = ssc_material_default();
    ped_m.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
    ped_m.albedo = sm_v3(0.86f, 0.70f, 0.34f);
    ped_m.metallic = 0.85f;
    ped_m.roughness = 0.28f;
    ped_m.cast_shadow = true;
    ped_m.receive_shadow = true;
    ni = ssc_scene_add_node(sc, &d->m_cyl, ped_m);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, -0.58f, 0.0f);
        sc->nodes[ni].scale = sm_v3(2.4f, 0.34f, 2.4f);
    }

    ssc_material_t knot_m = ssc_material_default();
    knot_m.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
    knot_m.use_vertex_color = true;
    knot_m.metallic = 0.65f;
    knot_m.roughness = 0.24f;
    knot_m.rim_strength = 0.45f;
    knot_m.cast_shadow = true;
    knot_m.receive_shadow = true;
    ni = ssc_scene_add_node(sc, &d->m_knot, knot_m);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, 0.68f + 0.10f * sinf(t * 2.1f), 0.0f);
        sc->nodes[ni].rotation = sm_v3(t * 0.55f, t * 0.85f, t * 0.25f);
        sc->nodes[ni].scale = sm_v3(0.62f, 0.62f, 0.62f);
    }

    const sm_vec3_t cols[4] = {
        { 0.94f, 0.36f, 0.34f },
        { 0.24f, 0.82f, 0.68f },
        { 0.36f, 0.66f, 0.98f },
        { 0.96f, 0.78f, 0.26f }
    };
    const float mets[4]   = { 0.05f, 0.35f, 0.92f, 0.85f };
    const float roughs[4] = { 0.65f, 0.38f, 0.14f, 0.26f };
    for (int i = 0; i < 4; ++i) {
        float a = t * 0.45f + (float)i * (0.5f * SM_PI);
        float px = cosf(a) * 2.15f;
        float pz = sinf(a) * 2.15f;

        ssc_material_t sm = ssc_material_default();
        sm.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
        sm.albedo = cols[i];
        sm.metallic = mets[i];
        sm.roughness = roughs[i];
        sm.rim_strength = 0.25f;
        sm.cast_shadow = true;
        sm.receive_shadow = true;
        ni = ssc_scene_add_node(sc, (i & 1) ? &d->m_box : &d->m_sphere_hi, sm);
        if (ni >= 0) {
            sc->nodes[ni].position = sm_v3(px, 0.15f + 0.18f * sinf(t * 2.4f + (float)i), pz);
            sc->nodes[ni].rotation = sm_v3(t * 0.4f, a, t * 0.3f);
            float scv = (i & 1) ? 0.62f : 0.38f;
            sc->nodes[ni].scale = sm_v3(scv, scv, scv);
        }
    }

    ssc_material_t rune_m = ssc_material_default();
    rune_m.shade = SSC_SHADE_RUNE;
    rune_m.albedo = sm_v3(0.32f, 0.80f, 1.0f);
    rune_m.blend = true;
    rune_m.additive = true;
    rune_m.opacity = 0.65f;
    rune_m.double_sided = true;
    ni = ssc_scene_add_node(sc, &d->m_floor, rune_m);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, -0.73f, 0.0f);
        sc->nodes[ni].scale = sm_v3(0.32f, 1.0f, 0.32f);
    }

    sm_vec3_t fwd = sm_v3_norm(sm_v3_sub(sc->camera.position, sc->camera.target));
    sm_vec3_t right = sm_v3_norm(sm_v3_cross(sc->camera.up, fwd));
    sm_vec3_t up = sm_v3_cross(fwd, right);
    for (int i = 0; i < 12; ++i) {
        float a = t * 1.4f + (float)i * (2.0f * SM_PI / 12.0f);
        float r = 1.45f + 0.20f * sinf(t * 3.0f + (float)i);
        sm_vec3_t pos = sm_v3(cosf(a) * r, 0.65f + 0.45f * sinf(a * 2.0f), sinf(a) * r);
        ssc_material_t gm = ssc_material_default();
        gm.shade = SSC_SHADE_GLOW;
        gm.albedo = (i & 1) ? sm_v3(0.35f, 0.85f, 1.0f) : sm_v3(1.0f, 0.65f, 0.28f);
        gm.blend = true;
        gm.additive = true;
        gm.opacity = 0.85f;
        gm.double_sided = true;
        ni = ssc_scene_add_node(sc, &d->m_quad, gm);
        if (ni >= 0) {
            float sz = 0.38f;
            sm_mat4_t bm = sm_m4_identity();
            bm.m[0] = right.x * sz; bm.m[1] = right.y * sz; bm.m[2] = right.z * sz;
            bm.m[4] = up.x * sz;    bm.m[5] = up.y * sz;    bm.m[6] = up.z * sz;
            bm.m[8] = fwd.x * sz;   bm.m[9] = fwd.y * sz;   bm.m[10] = fwd.z * sz;
            bm.m[12] = pos.x;       bm.m[13] = pos.y;       bm.m[14] = pos.z;
            sc->nodes[ni].world_matrix = bm;
            sc->nodes[ni].use_custom_matrix = true;
        }
    }
}

static void update_scene_fx(demo_t* d) {
    ssc_scene_t* sc = &d->scene;
    ssc_scene_clear_nodes(sc);
    apply_common_scene_settings(d, sc, sm_v3(0.0f, 0.35f, 0.0f));
    const float t = d->time_sec;

    ssc_mesh_build_wave_field(&d->m_wave, 28, t);
    ssc_material_t wm = ssc_material_default();
    wm.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
    wm.use_vertex_color = true;
    wm.metallic = 0.35f;
    wm.roughness = 0.30f;
    wm.double_sided = true;
    int ni = ssc_scene_add_node(sc, &d->m_wave, wm);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, -0.55f, 0.0f);
        sc->nodes[ni].scale = sm_v3(1.15f, 0.85f, 1.15f);
    }

    ssc_material_t cm = ssc_material_default();
    cm.shade = resolve_shade(d, SSC_SHADE_HOLOGRAM);
    cm.use_vertex_color = true;
    cm.albedo = sm_v3(0.32f, 0.90f, 1.0f);
    cm.rim_strength = 0.85f;
    ni = ssc_scene_add_node(sc, &d->m_crystal, cm);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, 0.70f + 0.12f * sinf(t * 2.3f), 0.0f);
        sc->nodes[ni].rotation = sm_v3(0.18f * sinf(t), t * 0.9f, 0.15f * cosf(t));
        sc->nodes[ni].scale = sm_v3(0.58f, 0.58f, 0.58f);
    }

    ssc_material_t tm = ssc_material_default();
    tm.shade = resolve_shade(d, SSC_SHADE_NORMALS);
    ni = ssc_scene_add_node(sc, &d->m_torus, tm);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, 0.70f, 0.0f);
        sc->nodes[ni].rotation = sm_v3(t * 0.7f, t * 0.5f, 0.4f);
        sc->nodes[ni].scale = sm_v3(0.95f, 0.95f, 0.95f);
    }

    ssc_material_t wire_m = ssc_material_default();
    wire_m.shade = SSC_SHADE_WIREFRAME;
    wire_m.albedo = sm_v3(0.45f, 0.92f, 1.0f);
    ni = ssc_scene_add_node(sc, &d->m_torus, wire_m);
    if (ni >= 0) {
        sc->nodes[ni].position = sm_v3(0.0f, 0.70f, 0.0f);
        sc->nodes[ni].rotation = sm_v3(-t * 0.4f, t * 0.9f, 1.1f);
        sc->nodes[ni].scale = sm_v3(1.28f, 1.28f, 1.28f);
    }
}

static void update_scene_skinning(demo_t* d) {
    ssc_scene_t* sc = &d->scene;
    ssc_scene_clear_nodes(sc);
    apply_common_scene_settings(d, sc, sm_v3(0.0f, 1.1f, 0.0f));
    const float t = d->time_sec;

    const float seg_h = 2.6f / (float)(SKIN_JOINTS - 1);
    sm_mat4_t local[SKIN_JOINTS], world[SKIN_JOINTS], palette[SKIN_JOINTS];
    for (int j = 0; j < SKIN_JOINTS; ++j) {
        sm_mat4_t tr = (j == 0) ? sm_m4_identity() : sm_m4_translate(sm_v3(0.0f, seg_h, 0.0f));
        float bend_z = 0.28f * sinf(t * 2.2f - (float)j * 0.55f);
        float bend_x = 0.22f * cosf(t * 1.7f - (float)j * 0.45f);
        float twist_y = 0.24f * sinf(t * 1.3f + (float)j * 0.4f);
        sm_mat4_t rot = sm_m4_mul(sm_m4_rot_y(twist_y), sm_m4_mul(sm_m4_rot_z(bend_z), sm_m4_rot_x(bend_x)));
        local[j] = sm_m4_mul(tr, rot);
    }
    ssc_joint_matrices(d->skin_parents, local, SKIN_JOINTS, world);
    for (int j = 0; j < SKIN_JOINTS; ++j) {
        palette[j] = sm_m4_mul(world[j], d->skin_inv_bind[j]);
    }
    ssc_skin_mesh(&d->m_skin, d->skin_bind, d->skin_weights, palette, SKIN_JOINTS);

    ssc_material_t fm = ssc_material_default();
    fm.albedo = sm_v3(0.92f, 0.94f, 0.98f);
    fm.roughness = 0.75f;
    fm.receive_shadow = true;
    fm.texture = &d->floor_tex;
    int ni = ssc_scene_add_node(sc, &d->m_floor, fm);
    if (ni >= 0) sc->nodes[ni].position = sm_v3(0.0f, -0.02f, 0.0f);

    ssc_material_t sk_m = ssc_material_default();
    sk_m.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
    sk_m.use_vertex_color = true;
    sk_m.metallic = 0.55f;
    sk_m.roughness = 0.28f;
    sk_m.rim_strength = 0.45f;
    sk_m.cast_shadow = true;
    sk_m.receive_shadow = true;
    ssc_scene_add_node(sc, &d->m_skin, sk_m);

    for (int j = 0; j < SKIN_JOINTS; ++j) {
        ssc_material_t jm = ssc_material_default();
        jm.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
        jm.albedo = sm_v3(1.0f, 0.76f, 0.24f);
        jm.emissive = sm_v3(0.22f, 0.12f, 0.02f);
        jm.metallic = 0.88f;
        jm.roughness = 0.20f;
        ni = ssc_scene_add_node(sc, &d->m_torus, jm);
        if (ni >= 0) {
            float r = 0.48f - 0.06f * (float)j;
            sc->nodes[ni].world_matrix = sm_m4_mul(world[j],
                    sm_m4_mul(sm_m4_rot_x(0.5f * SM_PI), sm_m4_scale(sm_v3(r, r, r))));
            sc->nodes[ni].use_custom_matrix = true;
        }
    }

    sm_mat4_t trs_mat;
    if (ssc_sample_trs(d->skin_keys, 3, t, true, &trs_mat)) {
        ssc_material_t km = ssc_material_default();
        km.shade = resolve_shade(d, SSC_SHADE_PBR_SOLID);
        km.albedo = sm_v3(0.95f, 0.38f, 0.58f);
        km.metallic = 0.70f;
        km.roughness = 0.20f;
        km.cast_shadow = true;
        ni = ssc_scene_add_node(sc, &d->m_box, km);
        if (ni >= 0) {
            sc->nodes[ni].world_matrix = trs_mat;
            sc->nodes[ni].use_custom_matrix = true;
        }
    }
}

static void update_scene_bvh(demo_t* d) {
    apply_common_scene_settings(d, &d->bvh_source, sm_v3(0.0f, 0.0f, 0.0f));
    d->bvh_source.camera.fov_deg = 52.0f;
    ssc_camera_set_orbit(&d->bvh_source.camera, sm_v3(0.0f, 0.0f, 0.0f),
                         d->yaw, d->pitch, d->dist * 1.65f);
    memset(&d->world_stats, 0, sizeof(d->world_stats));
    ssc_world_collect(d->bvh_world, d->view_w, d->view_h, &d->scene, &d->world_stats);
    if (d->gpu_culling) {
        for (uint32_t i = 0; i < d->scene.node_count; ++i) {
            d->scene.nodes[i].material.cast_shadow = false;
            d->scene.nodes[i].material.receive_shadow = false;
        }
    }
    if (d->shade_override != 0) {
        ssc_shade_mode_t ov = resolve_shade(d, SSC_SHADE_PBR_SOLID);
        for (uint32_t i = 1; i < d->scene.node_count; ++i) {
            d->scene.nodes[i].material.shade = ov;
        }
    }
}

static void demo_update_scene(demo_t* d) {
    switch (d->scene_id) {
    case 0: update_scene_pbr(d); break;
    case 1: update_scene_fx(d); break;
    case 2: update_scene_skinning(d); break;
    case 3: update_scene_bvh(d); break;
    default: update_scene_pbr(d); break;
    }
}

#if defined(SOKOL3D_HAS_EWOK_XWIN)
static void demo_cycle_backend(demo_t* d) {
    static const sdesk_backend_kind_t order[] = {
        SDESK_BACKEND_VULKAN,
        SDESK_BACKEND_METAL,
        SDESK_BACKEND_WEBGPU,
        SDESK_BACKEND_GLES3,
        SDESK_BACKEND_SW_NEON
    };
    const int n = (int)(sizeof(order) / sizeof(order[0]));
    int cur = -1;
    for (int i = 0; i < n; ++i) {
        if (order[i] == d->binfo.kind) { cur = i; break; }
    }
    for (int step = 1; step <= n; ++step) {
        sdesk_backend_kind_t cand = order[(cur + step) % n];
        if (cand == d->binfo.kind) break;
        if (sdesk_backend_available(cand) && sdesk_switch_backend(d->ctx, cand)) {
            sdesk_get_info(d->ctx, &d->binfo);
            return;
        }
    }
}
#endif

/* ---- PPM image writer & pixel coverage check ----------------------------- */

static bool write_ppm(const char* path, const uint32_t* argb, uint32_t w, uint32_t h) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    uint8_t* row = (uint8_t*)malloc((size_t)w * 3u);
    if (!row) { fclose(f); return false; }
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t* src = argb + (size_t)y * w;
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t c = src[x];
            row[x * 3 + 0] = (uint8_t)((c >> 16) & 0xFFu);
            row[x * 3 + 1] = (uint8_t)((c >> 8)  & 0xFFu);
            row[x * 3 + 2] = (uint8_t)( c        & 0xFFu);
        }
        fwrite(row, 1, (size_t)w * 3u, f);
    }
    free(row);
    fclose(f);
    return true;
}

static uint32_t count_nonbg_pixels(const uint32_t* argb, uint32_t w, uint32_t h) {
    uint32_t count = 0;
    for (uint32_t y = 0; y < h; ++y) {
        float t = (h > 1u) ? (float)y / (float)(h - 1u) : 0.0f;
        int br = (int)(10.0f + 16.0f * t);
        int bg = (int)(19.0f + 26.0f * t);
        int bb = (int)(36.0f + 40.0f * t);
        const uint32_t* row = argb + (size_t)y * w;
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t c = row[x];
            int dr = abs((int)((c >> 16) & 0xFFu) - br);
            int dg = abs((int)((c >> 8)  & 0xFFu) - bg);
            int db = abs((int)( c        & 0xFFu) - bb);
            if (dr + dg + db > 24) ++count;
        }
    }
    return count;
}

/* ---- Standalone CLI verification & screenshot runner --------------------- */

static int run_cli_verify(demo_t* d, const char* req_backend, int only_scene,
                          int frames, const char* shot_prefix) {
    sdesk_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.width = d->view_w;
    cfg.height = d->view_h;
    cfg.requested_backend = req_backend ? sdesk_parse_backend(req_backend) : SDESK_BACKEND_AUTO;
    cfg.target_fps = 0;
    cfg.enable_sokol_gfx = false;
    cfg.headless = true;

    d->ctx = sdesk_create(&cfg);
    if (!d->ctx) {
        fprintf(stderr, "sokol3d-demo: sdesk_create failed\n");
        return 1;
    }
    sdesk_get_info(d->ctx, &d->binfo);
    sdesk_get_hw_caps(d->ctx, &d->hwcaps);

    char caps_json[512];
    sdesk_format_caps_json(d->ctx, caps_json, sizeof(caps_json));
    printf("sokol3d-demo: %s\n", caps_json);

    if (req_backend && cfg.requested_backend != SDESK_BACKEND_AUTO &&
        d->binfo.kind != cfg.requested_backend) {
        fprintf(stderr, "sokol3d-demo: requested backend '%s' unavailable (active='%s')\n",
                req_backend, d->binfo.id);
        sdesk_destroy(d->ctx);
        d->ctx = NULL;
        return 2;
    }

    uint32_t* fb = (uint32_t*)malloc((size_t)d->view_w * d->view_h * sizeof(uint32_t));
    if (!fb) {
        sdesk_destroy(d->ctx);
        d->ctx = NULL;
        return 1;
    }

    int start_sc = (only_scene >= 0 && only_scene < SCENE_COUNT) ? only_scene : 0;
    int end_sc   = (only_scene >= 0 && only_scene < SCENE_COUNT) ? only_scene : (SCENE_COUNT - 1);
    int rc = 0;

    for (int sid = start_sc; sid <= end_sc; ++sid) {
        d->scene_id = sid;
        d->yaw = 0.62f;
        d->pitch = 0.44f;
        d->dist = (sid == 3) ? 6.8f : 4.4f;
        d->time_sec = 0.85f;

        uint64_t sum_us = 0;
        uint32_t min_us = UINT32_MAX, max_us = 0;
        sdesk_frame_stats_t st;
        memset(&st, 0, sizeof(st));

        for (int f = 0; f < frames; ++f) {
            d->time_sec = 0.85f + (float)f * 0.04f;
            d->yaw = 0.62f + (float)f * 0.03f;
            demo_update_scene(d);
            if (!ssc_render(d->ctx, &d->scene, fb, &st)) {
                fprintf(stderr, "sokol3d-demo: ssc_render failed on scene %d\n", sid);
                rc = 1;
                break;
            }
            sum_us += st.draw_us;
            if (st.draw_us < min_us) min_us = st.draw_us;
            if (st.draw_us > max_us) max_us = st.draw_us;
        }
        if (rc != 0) break;

        sdesk_frame_stats_t reuse_st;
        memset(&reuse_st, 0, sizeof(reuse_st));
        for (int rf = 0; rf < 4 && !reuse_st.frame_reused; ++rf) {
            if (!ssc_render_if_changed(d->ctx, &d->scene, fb, &reuse_st)) {
                rc = 1;
                break;
            }
        }
        if (rc != 0 || !reuse_st.frame_reused) {
            fprintf(stderr, "sokol3d-demo: frame reuse failed on scene %d\n", sid);
            rc = 1;
            break;
        }

        uint32_t nonbg = count_nonbg_pixels(fb, d->view_w, d->view_h);
        if (nonbg < 1000u) {
            fprintf(stderr, "sokol3d-demo: scene %d produced too few lit pixels (%u)\n", sid, nonbg);
            rc = 1;
            break;
        }

        double avg_us = (double)sum_us / (double)(frames > 0 ? frames : 1);
        printf("  scene=%d (%s) backend=%s size=%ux%u tris=%u calls=%u indirect=%u "
               "avg_us=%.0f min_us=%u max_us=%u nonbg=%u reuse=ok",
               sid, k_scene_names[sid], d->binfo.id, d->view_w, d->view_h,
               st.triangles_submitted, st.draw_calls, st.indirect_draws,
               avg_us, min_us, max_us, nonbg);
        if (sid == 3) {
            printf(" bvh=(boxes=%u cand=%u sub=%u lod=%u)",
                   d->world_stats.boxes_tested, d->world_stats.candidates,
                   d->world_stats.submitted, d->world_stats.lod_nodes);
        }
        printf(" PASS\n");

        if (shot_prefix && shot_prefix[0]) {
            char path[512];
            if (only_scene >= 0) {
                snprintf(path, sizeof(path), "%s", shot_prefix);
            } else {
                snprintf(path, sizeof(path), "%s_scene%d.ppm", shot_prefix, sid);
            }
            if (write_ppm(path, fb, d->view_w, d->view_h)) {
                printf("  wrote %s\n", path);
            } else {
                fprintf(stderr, "  failed to write %s\n", path);
            }
        }
    }

    free(fb);
    sdesk_destroy(d->ctx);
    d->ctx = NULL;
    if (rc == 0) {
        printf("sokol3d-demo: ALL SCENES PASSED (%s)\n",
               d->binfo.driver[0] ? d->binfo.driver : d->binfo.display_name);
    }
    return rc;
}

/* ---- Native EwokOS libx Window Mode (no ewokos-desktop dependency!) ------ */

#if defined(SOKOL3D_HAS_EWOK_XWIN)

typedef struct {
    demo_t*   demo;
    x_t*      x;
    xwin_t*   xwin;
    font_t*   font;
    x_theme_t theme;
    int32_t   w, h;
    int32_t   toolbar_h;
    int32_t   statusbar_h;
    uint32_t  font_sz;
    uint32_t  stat_sz;
    uint64_t  prev_us;
    bool      dragging;
    bool      closed;
    int32_t   drag_x, drag_y;
    ui_rect_t btn_scene[SCENE_COUNT];
    ui_rect_t btn_shade;
    ui_rect_t btn_aa;
    ui_rect_t btn_backend;
    ui_rect_t btn_pause;
    /* HUD caching: ws_g is the persistent client canvas and the GPU present
       only blits the view rect, so unchanged toolbar/status pixels survive
       between repaints.  Redraw the toolbar only when its state or the canvas
       changes, and the telemetry line at most a few times per second. */
    int32_t   hud_shm;
    int32_t   hud_w, hud_h;
    uint64_t  hud_tool_sig;
    uint64_t  hud_stat_us;
} xapp_t;

static xapp_t g_xapp;

static bool pt_in(const ui_rect_t* r, int32_t x, int32_t y) {
    return r->w > 0 && r->h > 0 &&
           x >= r->x && x < r->x + r->w &&
           y >= r->y && y < r->y + r->h;
}

static void draw_pill(graph_t* g, xapp_t* a, ui_rect_t r, const char* label, bool active) {
    uint32_t bg = active ? 0xFF2563EBu : 0xFF1E293Bu;
    uint32_t bd = active ? 0xFF60A5FAu : 0xFF334155u;
    uint32_t fg = active ? 0xFFFFFFFFu : 0xFFCBD5E1u;
    int32_t rad = x_hidpi_size(6);
    graph_fill_round(g, r.x, r.y, r.w, r.h, rad, bg);
    graph_round(g, r.x, r.y, r.w, r.h, rad, 1, bd);
    if (a->font) {
        graph_draw_text_font_align(g, r.x + 2, r.y, r.w - 4, r.h,
                                   label, a->font, a->font_sz, fg, FONT_ALIGN_CENTER);
    }
}

/* Layout the toolbar button rects (used for hit-testing even when the cached
 * toolbar pixels are not redrawn). */
static void xapp_layout_hud(xapp_t* a, graph_t* g) {
    const int32_t w = g->w;
    const int32_t th = a->toolbar_h;
    int32_t pad = x_hidpi_size(6);
    int32_t gap = x_hidpi_size(5);
    int32_t x = pad;
    int32_t py = pad;
    int32_t ph = th - pad * 2;
    static const int32_t k_scene_pw[SCENE_COUNT] = { 108, 88, 92, 92 };
    bool wide = (w >= x_hidpi_size(740));

    for (int i = 0; i < SCENE_COUNT; ++i) {
        int32_t pw = x_hidpi_size(wide ? k_scene_pw[i] : 74);
        a->btn_scene[i] = (ui_rect_t){ x, py, pw, ph };
        x += pw + gap;
    }
    int32_t scene_end = x;

    int32_t rx = w - pad;
    int32_t bw_pause = x_hidpi_size(54);
    a->btn_pause = (ui_rect_t){ rx - bw_pause, py, bw_pause, ph };
    rx -= bw_pause + gap;

    int32_t bw_api = x_hidpi_size(72);
    a->btn_backend = (ui_rect_t){ rx - bw_api, py, bw_api, ph };
    rx -= bw_api + gap;

    int32_t bw_aa = x_hidpi_size(70);
    a->btn_aa = (ui_rect_t){ rx - bw_aa, py, bw_aa, ph };
    rx -= bw_aa + gap;

    int32_t bw_sh = x_hidpi_size(64);
    a->btn_shade = (ui_rect_t){ rx - bw_sh, py, bw_sh, ph };
    if (a->btn_shade.x <= scene_end + gap)
        a->btn_shade = (ui_rect_t){ 0, 0, 0, 0 };
}

static void xapp_draw_toolbar(graph_t* g, xapp_t* a) {
    demo_t* d = a->demo;
    const int32_t w = g->w;
    const int32_t th = a->toolbar_h;

    graph_fill_rect(g, 0, 0, w, th, 0xFF0F172Au);
    graph_fill_rect(g, 0, th - 1, w, 1, 0xFF1E293Bu);

    for (int i = 0; i < SCENE_COUNT; ++i) {
        draw_pill(g, a, a->btn_scene[i], k_scene_names[i], d->scene_id == i);
    }

    char buf[64];
    draw_pill(g, a, a->btn_pause, d->paused ? "Play" : "Pause", d->paused);
    snprintf(buf, sizeof(buf), "API:%s", d->binfo.id);
    draw_pill(g, a, a->btn_backend, buf, d->binfo.gpu_accelerated);
    snprintf(buf, sizeof(buf), "AA:%s", k_aa_names[d->aa]);
    draw_pill(g, a, a->btn_aa, buf, d->aa != SSC_AA_NONE);
    snprintf(buf, sizeof(buf), "Sh:%s", k_shade_names[d->shade_override]);
    if (a->btn_shade.w > 0)
        draw_pill(g, a, a->btn_shade, buf, d->shade_override != 0);
}

static void xapp_format_stat(xapp_t* a, char* stat, size_t stat_sz) {
    demo_t* d = a->demo;
    if (d->scene_id == 3) {
        snprintf(stat, stat_sz,
                 "%s | %u FPS (%.2fms) | %u tris | %u calls | BVH %u LOD %u | Drag:Orbit 1-4:Scene",
                 d->binfo.driver[0] ? d->binfo.driver : d->binfo.display_name,
                 d->fps, (double)d->last_stats.draw_us * 0.001,
                 d->last_stats.triangles_submitted, d->last_stats.draw_calls,
                 d->world_stats.submitted, d->world_stats.lod_nodes);
    } else {
        snprintf(stat, stat_sz,
                 "%s | %u FPS (%.2fms) | %u tris | %u calls | %ux%u | Drag:Orbit 1-4:Scene",
                 d->binfo.driver[0] ? d->binfo.driver : d->binfo.display_name,
                 d->fps, (double)d->last_stats.draw_us * 0.001,
                 d->last_stats.triangles_submitted, d->last_stats.draw_calls,
                 d->view_w, d->view_h);
    }
}

static void xapp_draw_status(graph_t* g, xapp_t* a, const char* stat) {
    const int32_t w = g->w;
    const int32_t sh = a->statusbar_h;
    int32_t pad = x_hidpi_size(6);
    int32_t sy = g->h - sh;

    graph_fill_rect(g, 0, sy, w, sh, 0xFF0F172Au);
    graph_fill_rect(g, 0, sy, w, 1, 0xFF1E293Bu);
    if (a->font) {
        graph_draw_text_font_align(g, pad + 2, sy, w - (pad + 2) * 2, sh,
                                   stat, a->font, a->stat_sz, 0xFF94A3B8u,
                                   FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
    }
}

static uint64_t xapp_hud_tool_sig(xapp_t* a, graph_t* g) {
    demo_t* d = a->demo;
    uint64_t h = 1469598103934665603ull;
    uint32_t vals[8] = {
        (uint32_t)g->shm_id, (uint32_t)g->w, (uint32_t)g->h,
        (uint32_t)d->scene_id, (uint32_t)d->paused, (uint32_t)d->aa,
        (uint32_t)d->shade_override, (uint32_t)d->binfo.gpu_accelerated
    };
    for (int i = 0; i < 8; ++i) {
        h ^= (uint64_t)vals[i];
        h *= 1099511628211ull;
    }
    for (const char* p = d->binfo.id; *p; ++p) {
        h ^= (uint64_t)(uint8_t)*p;
        h *= 1099511628211ull;
    }
    return h;
}

static void xapp_sync_hud(graph_t* g, xapp_t* a) {
    uint64_t now = sdesk_now_us();
    bool fresh = (g->shm_id != a->hud_shm || g->w != a->hud_w || g->h != a->hud_h);
    uint64_t sig = xapp_hud_tool_sig(a, g);
    char stat[220];

    if (fresh) {
        a->hud_shm = g->shm_id;
        a->hud_w = g->w;
        a->hud_h = g->h;
    }
    if (fresh || sig != a->hud_tool_sig) {
        xapp_layout_hud(a, g);
        xapp_draw_toolbar(g, a);
        xapp_format_stat(a, stat, sizeof(stat));
        xapp_draw_status(g, a, stat);
        a->hud_tool_sig = sig;
        a->hud_stat_us = now;
    } else if (now - a->hud_stat_us >= 250000ull) {
        xapp_format_stat(a, stat, sizeof(stat));
        xapp_draw_status(g, a, stat);
        a->hud_stat_us = now;
    }
}

static void xapp_on_repaint(xwin_t* xwin, graph_t* g) {
    (void)xwin;
    xapp_t* a = &g_xapp;
    demo_t* d = a->demo;
    if (!g || !g->buffer || g->w < 64 || g->h < a->toolbar_h + a->statusbar_h + 32) return;

    uint32_t vw = (uint32_t)g->w;
    uint32_t vh = (uint32_t)(g->h - a->toolbar_h - a->statusbar_h);
    if (vw != d->view_w || vh != d->view_h) {
        if (sdesk_resize(d->ctx, vw, vh)) {
            d->view_w = vw;
            d->view_h = vh;
        }
    }
    a->w = g->w;
    a->h = g->h;

    demo_update_scene(d);
    /* Present straight from the GPU render target into this window's canvas
     * when the backend can blit it (no CPU readback/convert). */
    ssc_present_target_t pt = {
        .base = g->buffer, .shm_id = g->shm_id,
        .canvas_w = (uint32_t)g->w, .canvas_h = (uint32_t)g->h,
        .off_x = 0, .off_y = (int32_t)a->toolbar_h,
        .w = vw, .h = vh,
        .valid = (g->shm_id > 0)
    };
    ssc_set_present_target(d->ctx, &pt);
    ssc_render(d->ctx, &d->scene, NULL, &d->last_stats);

    uint64_t now_us = sdesk_now_us();
    d->fps_frames++;
    if (now_us - d->fps_t0_us >= 1000000ull) {
        d->fps = (uint32_t)((uint64_t)d->fps_frames * 1000000ull / (now_us - d->fps_t0_us));
        d->fps_frames = 0;
        d->fps_t0_us = now_us;
    }

    xapp_sync_hud(g, a);
}

static void xapp_on_event(xwin_t* xwin, xevent_t* ev) {
    xapp_t* a = &g_xapp;
    demo_t* d = a->demo;
    if (!ev) return;

    if (ev->type == XEVT_WIN && ev->value.window.event == XEVT_WIN_CLOSE) {
        a->closed = true;
        xwin_close(xwin);
        return;
    }

    if (ev->type == XEVT_MOUSE) {
        gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
        if (ev->state == MOUSE_STATE_DOWN) {
            if (ev->value.mouse.button == MOUSE_BUTTON_SCROLL_UP) {
                d->dist -= 0.4f;
                if (d->dist < 1.8f) d->dist = 1.8f;
                return;
            }
            if (ev->value.mouse.button == MOUSE_BUTTON_SCROLL_DOWN) {
                d->dist += 0.4f;
                if (d->dist > 14.0f) d->dist = 14.0f;
                return;
            }
            if (pos.y < a->toolbar_h) {
                for (int i = 0; i < SCENE_COUNT; ++i) {
                    if (pt_in(&a->btn_scene[i], pos.x, pos.y)) { d->scene_id = i; return; }
                }
                if (pt_in(&a->btn_shade, pos.x, pos.y))   { d->shade_override = (d->shade_override + 1) % 5; return; }
                if (pt_in(&a->btn_aa, pos.x, pos.y))      { d->aa = (ssc_antialias_t)((d->aa + 1) % 3); return; }
                if (pt_in(&a->btn_backend, pos.x, pos.y)) { demo_cycle_backend(d); return; }
                if (pt_in(&a->btn_pause, pos.x, pos.y))   { d->paused = !d->paused; return; }
            } else if (pos.y < a->h - a->statusbar_h) {
                a->dragging = true;
                a->drag_x = pos.x;
                a->drag_y = pos.y;
                d->auto_orbit = false;
            }
        } else if (ev->state == MOUSE_STATE_DRAG || (ev->state == MOUSE_STATE_MOVE && a->dragging)) {
            if (a->dragging) {
                d->yaw   += (float)(pos.x - a->drag_x) * 0.008f;
                d->pitch += (float)(pos.y - a->drag_y) * 0.007f;
                if (d->pitch < -1.1f) d->pitch = -1.1f;
                if (d->pitch >  1.35f) d->pitch = 1.35f;
                a->drag_x = pos.x;
                a->drag_y = pos.y;
            }
        } else if (ev->state == MOUSE_STATE_UP) {
            a->dragging = false;
        }
        return;
    }

    if (ev->type == XEVT_IM && ev->state == XIM_STATE_PRESS) {
        int ch = ev->value.im.value;
        switch (ch) {
        case '1': d->scene_id = 0; break;
        case '2': d->scene_id = 1; break;
        case '3': d->scene_id = 2; break;
        case '4': d->scene_id = 3; break;
        case 's': case 'S': d->scene_id = (d->scene_id + 1) % SCENE_COUNT; break;
        case 'm': case 'M': d->shade_override = (d->shade_override + 1) % 5; break;
        case 'l': case 'L': d->light_preset = (d->light_preset + 1) % 3; break;
        case 'a': case 'A': d->aa = (ssc_antialias_t)((d->aa + 1) % 3); break;
        case 'b': case 'B': demo_cycle_backend(d); break;
        case 'c': case 'C': d->gpu_culling = !d->gpu_culling; break;
        case ' ': d->paused = !d->paused; break;
        case 'r': case 'R':
            d->yaw = 0.62f; d->pitch = 0.44f; d->dist = 4.4f; d->auto_orbit = true;
            break;
        case '+': case '=':
            d->dist -= 0.4f; if (d->dist < 1.8f) d->dist = 1.8f;
            break;
        case '-': case '_':
            d->dist += 0.4f; if (d->dist > 14.0f) d->dist = 14.0f;
            break;
        case 'q': case 'Q': case 27:
            a->closed = true;
            xwin_close(xwin);
            break;
        default: break;
        }
    }
}

static void xapp_on_loop(void* p) {
    xwin_t* xwin = (xwin_t*)p;
    xapp_t* a = &g_xapp;
    demo_t* d = a->demo;
    if (a->closed) return;

    uint64_t now_us = sdesk_now_us();
    float dt = (float)(now_us - a->prev_us) * 1e-6f;
    a->prev_us = now_us;
    if (dt > 0.1f) dt = 0.1f;

    if (!d->paused) {
        d->time_sec += dt;
        if (d->auto_orbit) d->yaw += dt * 0.35f;
    }

    uint64_t t_rep = sdesk_now_us();
    xwin_repaint(xwin);
    uint64_t t_aft = sdesk_now_us();
    /* Adaptive pacing: fill the remaining time up to the target frame period
       instead of a fixed sleep, so the frame rate tracks the render cost
       without busy-spinning a core. */
    uint64_t spent = t_aft - t_rep;
    if (spent < XAPP_TARGET_PERIOD_US)
        usleep((uint32_t)(XAPP_TARGET_PERIOD_US - spent));
}

static int run_ewok_xwin(demo_t* d, const char* req_backend) {
    memset(&g_xapp, 0, sizeof(g_xapp));
    g_xapp.demo = d;

    x_t x;
    x_init(&x, NULL);
    g_xapp.x = &x;
    x_get_theme(&g_xapp.theme);
    g_xapp.font = font_new(g_xapp.theme.fontName, true);
    if (!g_xapp.font) g_xapp.font = font_new(DEFAULT_SYSTEM_FONT, true);

    g_xapp.toolbar_h = x_hidpi_size(TOOLBAR_H);
    g_xapp.statusbar_h = x_hidpi_size(STATUSBAR_H);
    g_xapp.font_sz = (uint32_t)x_hidpi_size(12);
    g_xapp.stat_sz = (uint32_t)x_hidpi_size(11);

    int32_t win_w = x_hidpi_size(800);
    int32_t win_h = x_hidpi_size(480);
    int32_t win_x = x_hidpi_size(48);
    int32_t win_y = x_hidpi_size(48);
    xscreen_info_t scr;
    memset(&scr, 0, sizeof(scr));
    if (x_screen_info(&scr, 0) == 0 && scr.size.w > 0 && scr.size.h > 0) {
        if (win_w > scr.size.w - x_hidpi_size(40)) win_w = scr.size.w - x_hidpi_size(40);
        if (win_h > scr.size.h - x_hidpi_size(100)) win_h = scr.size.h - x_hidpi_size(100);
        win_x = (scr.size.w - win_w) / 2;
        win_y = (scr.size.h - win_h) / 2;
        if (win_x < 0) win_x = 0;
        if (win_y < x_hidpi_size(28)) win_y = x_hidpi_size(28);
    }
    if (win_w < 320) win_w = 320;
    if (win_h < 220) win_h = 220;

    d->view_w = (uint32_t)win_w;
    d->view_h = (uint32_t)(win_h - g_xapp.toolbar_h - g_xapp.statusbar_h);

    sdesk_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.width = d->view_w;
    cfg.height = d->view_h;
    cfg.requested_backend = req_backend ? sdesk_parse_backend(req_backend) : SDESK_BACKEND_AUTO;
    cfg.target_fps = 60;
    cfg.enable_sokol_gfx = false;
    cfg.headless = false;
    d->ctx = sdesk_create(&cfg);
    if (!d->ctx) {
        fprintf(stderr, "sokol3d-demo: sdesk_create failed\n");
        if (g_xapp.font) font_free(g_xapp.font);
        return 1;
    }
    sdesk_get_info(d->ctx, &d->binfo);
    sdesk_get_hw_caps(d->ctx, &d->hwcaps);

    x.on_loop = xapp_on_loop;
    xwin_t* xwin = xwin_open(&x, -1, win_x, win_y,
                             win_w, win_h, "Sokol 3D Showcase", XWIN_STYLE_NORMAL);
    if (!xwin) {
        fprintf(stderr, "sokol3d-demo: xwin_open failed (use --verify for headless mode)\n");
        sdesk_destroy(d->ctx);
        d->ctx = NULL;
        if (g_xapp.font) font_free(g_xapp.font);
        return 1;
    }
    g_xapp.xwin = xwin;
    g_xapp.prev_us = sdesk_now_us();
    d->fps_t0_us = g_xapp.prev_us;

    xwin->on_event = xapp_on_event;
    xwin->on_repaint = xapp_on_repaint;
    xwin_set_visible(xwin, true);

    x_run(&x, xwin);

    xwin_destroy(xwin);
    sdesk_destroy(d->ctx);
    d->ctx = NULL;
    if (g_xapp.font) font_free(g_xapp.font);
    return 0;
}

#endif /* SOKOL3D_HAS_EWOK_XWIN */

static void print_usage(void) {
    printf("Usage: sokol3d-demo [options]\n"
           "  --verify                 Run automated 4-scene Sokol 3D verification\n"
           "  --screenshot <prefix>    Write PPM screenshot(s) during --verify\n"
           "  --backend <id>           auto | vulkan | metal | webgpu | gles3 | sw\n"
           "  --scene <0..3>           Select initial/only scene (0=PBR 1=FX 2=Skin 3=BVH)\n"
           "  --width <px> --height <px>  Offscreen resolution (default 960x540)\n"
           "  --frames <N>             Frames per scene in --verify (default 15)\n"
           "  --aa <none|edge|ssaa4x>  Antialiasing mode\n"
           "  --gpu-cull               Enable GPU compute + indirect culling\n");
}

int main(int argc, char** argv) {
    static demo_t d;
    memset(&d, 0, sizeof(d));
    ssc_scene_init(&d.scene);
    d.scene_id = 0;
    d.light_preset = 0;
#ifdef SDESK_SW_NO_DEFAULT_AA
    d.aa = SSC_AA_NONE;
#else
    d.aa = SSC_AA_EDGE;
#endif
    d.auto_orbit = true;
    d.yaw = 0.62f;
    d.pitch = 0.44f;
    d.dist = 4.4f;
    d.view_w = 960u;
    d.view_h = 540u;

    bool verify = false;
    int only_scene = -1;
    int frames = 15;
    const char* req_backend = getenv("SDESK_BACKEND");
    const char* shot_prefix = NULL;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage();
            return 0;
        } else if (!strcmp(argv[i], "--verify") || !strcmp(argv[i], "--headless")) {
            verify = true;
        } else if (!strcmp(argv[i], "--screenshot") && i + 1 < argc) {
            shot_prefix = argv[++i];
            verify = true;
        } else if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
            req_backend = argv[++i];
        } else if (!strcmp(argv[i], "--scene") && i + 1 < argc) {
            only_scene = atoi(argv[++i]);
            if (only_scene >= 0 && only_scene < SCENE_COUNT) d.scene_id = only_scene;
        } else if (!strcmp(argv[i], "--width") && i + 1 < argc) {
            d.view_w = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--height") && i + 1 < argc) {
            d.view_h = (uint32_t)atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--frames") && i + 1 < argc) {
            frames = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--aa") && i + 1 < argc) {
            const char* a = argv[++i];
            if (!strcmp(a, "none")) d.aa = SSC_AA_NONE;
            else if (!strcmp(a, "ssaa4x")) d.aa = SSC_AA_SSAA_4X;
            else d.aa = SSC_AA_EDGE;
        } else if (!strcmp(argv[i], "--gpu-cull")) {
            d.gpu_culling = true;
        }
    }

    if (!demo_init_assets(&d)) {
        fprintf(stderr, "sokol3d-demo: asset init failed\n");
        demo_free_assets(&d);
        return 1;
    }

    int rc = 0;
#if defined(SOKOL3D_HAS_EWOK_XWIN)
    if (verify) {
        rc = run_cli_verify(&d, req_backend, only_scene, frames, shot_prefix);
    } else {
        rc = run_ewok_xwin(&d, req_backend);
    }
#else
    (void)verify;
    rc = run_cli_verify(&d, req_backend, only_scene, frames, shot_prefix);
#endif

    demo_free_assets(&d);
    return rc;
}
