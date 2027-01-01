/* test_sokol.c — Strict host C11 unit & integration tests for libsokol.
 *
 * Covers:
 *   1. sokol_math.h (identity, TRS, lookAt, perspective, dot/cross/norm)
 *   2. Hardware capability probing & backend parser / priority fallback
 *   3. Runtime backend switching (SW_NEON <-> Sokol Dummy with real sg_isvalid)
 *   4. All 5 upstream sokol_shape.h procedural generators + showcase meshes
 *   5. Full rendering across all 5 shade modes, Z-buffer depth occlusion,
 *      dynamic viewport resize, and JSON hardware telemetry formatting
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sokol/sokol_desk.h"
#include "sokol/sokol_math.h"
#include "sokol/sokol_scene.h"
#include "sokol/sokol_matrix.h"

static bool approx(float a, float b, float eps) {
    return fabsf(a - b) <= eps;
}

static void test_math(void) {
    sm_mat4_t id = sm_m4_identity();
    sm_vec3_t p = sm_m4_mul_point(id, sm_v3(1.5f, -2.0f, 3.25f));
    assert(approx(p.x, 1.5f, 1e-5f));
    assert(approx(p.y, -2.0f, 1e-5f));
    assert(approx(p.z, 3.25f, 1e-5f));

    sm_mat4_t t = sm_m4_translate(sm_v3(2.0f, 3.0f, -1.0f));
    sm_mat4_t s = sm_m4_scale(sm_v3(2.0f, 2.0f, 2.0f));
    sm_mat4_t ts = sm_m4_mul(t, s);
    sm_vec3_t q = sm_m4_mul_point(ts, sm_v3(1.0f, 1.0f, 1.0f));
    assert(approx(q.x, 4.0f, 1e-5f));
    assert(approx(q.y, 5.0f, 1e-5f));
    assert(approx(q.z, 1.0f, 1e-5f));

    sm_vec3_t c = sm_v3_cross(sm_v3(1.0f, 0.0f, 0.0f), sm_v3(0.0f, 1.0f, 0.0f));
    assert(approx(c.x, 0.0f, 1e-5f) && approx(c.y, 0.0f, 1e-5f) && approx(c.z, 1.0f, 1e-5f));

    sm_mat4_t view = sm_m4_look_at(sm_v3(0.0f, 0.0f, 5.0f), sm_v3(0.0f, 0.0f, 0.0f), sm_v3(0.0f, 1.0f, 0.0f));
    sm_mat4_t proj = sm_m4_perspective(60.0f * (SM_PI / 180.0f), 1.5f, 0.1f, 100.0f);
    sm_vec4_t clip = sm_m4_mul_v4(sm_m4_mul(proj, view), sm_v4(0.0f, 0.0f, 0.0f, 1.0f));
    assert(clip.w > 4.0f);
    assert(approx(clip.x / clip.w, 0.0f, 1e-5f));
    assert(approx(clip.y / clip.w, 0.0f, 1e-5f));
}

static void test_probe_and_backend_parse(void) {
    assert(sdesk_parse_backend("auto") == SDESK_BACKEND_AUTO);
    assert(sdesk_parse_backend("webgpu") == SDESK_BACKEND_WEBGPU);
    assert(sdesk_parse_backend("wgpu") == SDESK_BACKEND_WEBGPU);
    assert(sdesk_parse_backend("vulkan") == SDESK_BACKEND_VULKAN);
    assert(sdesk_parse_backend("vk") == SDESK_BACKEND_VULKAN);
    assert(sdesk_parse_backend("gles3") == SDESK_BACKEND_GLES3);
    assert(sdesk_parse_backend("webgl2") == SDESK_BACKEND_GLES3);
    assert(sdesk_parse_backend("metal") == SDESK_BACKEND_METAL);
    assert(sdesk_parse_backend("sw") == SDESK_BACKEND_SW_NEON);
    assert(sdesk_parse_backend("neon") == SDESK_BACKEND_SW_NEON);
    assert(sdesk_parse_backend("dummy") == SDESK_BACKEND_DUMMY);
    assert(sdesk_parse_backend("unknown") == SDESK_BACKEND_AUTO);

    sdesk_hw_caps_t caps;
    sdesk_probe_hardware(&caps);
    assert(caps.driver_summary[0] != '\0');
    assert(sdesk_backend_available(SDESK_BACKEND_SW_NEON));
#ifndef SDESK_NATIVE_GPU
    /* Neither OS names nor driver hints count as GPU support in a static build. */
    assert(!(caps.caps_mask & (SDESK_CAP_WEBGPU | SDESK_CAP_VULKAN_HW | SDESK_CAP_GLES3_EGL | SDESK_CAP_METAL)));
    assert(caps.recommended_backend == SDESK_BACKEND_SW_NEON);
    sdesk_config_t cfg = {.width=64, .height=48, .requested_backend=SDESK_BACKEND_VULKAN};
    sdesk_ctx_t* ctx = sdesk_create(&cfg);
    assert(ctx);
    for (int kind = SDESK_BACKEND_WEBGPU; kind <= SDESK_BACKEND_METAL; ++kind) {
        assert(!sdesk_backend_available((sdesk_backend_kind_t)kind));
        assert(!sdesk_switch_backend(ctx, (sdesk_backend_kind_t)kind));
    }
    assert(!sdesk_resize(ctx, UINT32_MAX, 2));
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    assert(info.kind == SDESK_BACKEND_SW_NEON && !info.gpu_accelerated && !info.driver[0]);
    assert(info.width == 64 && info.height == 48);
    sdesk_destroy(ctx);
#endif
}

static void check_orientation(const ssc_mesh_t* mesh) {
    for (uint32_t i = 0; i < mesh->index_count; i += 3u) {
        const ssc_vertex_t* a = &mesh->vertices[mesh->indices[i]];
        const ssc_vertex_t* b = &mesh->vertices[mesh->indices[i + 1u]];
        const ssc_vertex_t* c = &mesh->vertices[mesh->indices[i + 2u]];
        sm_vec3_t face = sm_v3_cross(sm_v3_sub(b->pos, a->pos), sm_v3_sub(c->pos, a->pos));
        sm_vec3_t normal = sm_v3_add(a->normal, sm_v3_add(b->normal, c->normal));
        assert(sm_v3_dot(face, normal) > 0.0f);
    }
}

static void test_sokol_shapes(void) {
    ssc_mesh_t m;
    ssc_mesh_init(&m);

    assert(ssc_mesh_build_box(&m, 1.0f, 1.0f, 1.0f, 1u, sm_v3(1.0f, 0.5f, 0.2f)));
    assert(m.vertex_count >= 24u && m.index_count >= 36u);
    check_orientation(&m);

    assert(ssc_mesh_build_sphere(&m, 0.8f, 12u, 8u, sm_v3(0.2f, 0.8f, 1.0f)));
    assert(m.vertex_count > 50u && m.index_count >= 180u);
    check_orientation(&m);

    assert(ssc_mesh_build_torus(&m, 0.9f, 0.25f, 10u, 16u, sm_v3(0.5f, 1.0f, 0.5f)));
    assert(m.vertex_count > 100u && m.index_count >= 300u);
    check_orientation(&m);

    assert(ssc_mesh_build_cylinder(&m, 0.5f, 1.2f, 12u, 2u, sm_v3(1.0f, 0.9f, 0.3f)));
    assert(m.vertex_count > 30u && m.index_count >= 100u);
    check_orientation(&m);

    assert(ssc_mesh_build_plane(&m, 2.0f, 2.0f, 4u, sm_v3(0.5f, 0.5f, 0.6f)));
    assert(m.vertex_count == 25u && m.index_count == 96u);
    check_orientation(&m);

    assert(ssc_mesh_build_torus_knot(&m, 32u, 8u));
    assert(m.vertex_count == 256u && m.index_count == 1536u);
    check_orientation(&m);

    assert(ssc_mesh_build_crystal(&m));
    assert(m.vertex_count > 40u && m.index_count > 60u);
    check_orientation(&m);

    assert(ssc_mesh_build_wave_field(&m, 12u, 1.5f));
    assert(m.vertex_count == 169u && m.index_count == 864u);
    check_orientation(&m);

    ssc_mesh_free(&m);
}

static void test_render_occlusion_and_modes(void) {
    sdesk_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.width = 160u;
    cfg.height = 120u;
    cfg.requested_backend = SDESK_BACKEND_AUTO;
    cfg.enable_sokol_gfx = true;
    cfg.headless = true;

    sdesk_ctx_t* ctx = sdesk_create(&cfg);
    assert(ctx != NULL);

    /* Verify runtime switch to Sokol Dummy exercises real sokol_gfx.h lifecycle. */
    assert(sdesk_switch_backend(ctx, SDESK_BACKEND_DUMMY));
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    assert(info.kind == SDESK_BACKEND_DUMMY);
    assert(info.sokol_gfx_active == true);

    /* Switch back to SW_NEON and resize. */
    assert(sdesk_switch_backend(ctx, SDESK_BACKEND_SW_NEON));
    assert(sdesk_resize(ctx, 192u, 144u));
    sdesk_get_info(ctx, &info);
    assert(info.width == 192u && info.height == 144u);

    /* Build two overlapping boxes at different Z depths to validate Z-buffer occlusion:
     * Farther box (z = -1.5) is pure blue; nearer box (z = +0.5) is pure red. */
    ssc_mesh_t far_box, near_box;
    ssc_mesh_init(&far_box);
    ssc_mesh_init(&near_box);
    assert(ssc_mesh_build_box(&far_box, 1.6f, 1.6f, 0.2f, 1u, sm_v3(0.0f, 0.0f, 1.0f)));
    assert(ssc_mesh_build_box(&near_box, 0.9f, 0.9f, 0.2f, 1u, sm_v3(1.0f, 0.0f, 0.0f)));

    ssc_scene_t scene;
    ssc_scene_init(&scene);
    scene.show_grid = false;
    scene.bg_top_argb = 0xFF000000u;
    scene.bg_bottom_argb = 0xFF000000u;
    scene.camera.position = sm_v3(0.0f, 0.0f, 3.5f);
    scene.camera.target = sm_v3(0.0f, 0.0f, 0.0f);

    ssc_material_t unlit = ssc_material_default();
    unlit.shade = SSC_SHADE_UNLIT;

    /* Submit nearer box FIRST, farther box SECOND: Z-buffer must keep center pixel RED. */
    int n_near = ssc_scene_add_node(&scene, &near_box, unlit);
    int n_far = ssc_scene_add_node(&scene, &far_box, unlit);
    assert(n_near >= 0 && n_far >= 0);
    scene.nodes[n_near].position = sm_v3(0.0f, 0.0f, 0.5f);
    scene.nodes[n_far].position = sm_v3(0.0f, 0.0f, -1.5f);

    sdesk_frame_stats_t stats;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    assert(stats.draw_calls == 2u);
    /* Two axis-aligned boxes viewed head on: only the two front quads. */
    assert(stats.triangles_rendered == 4u);

    uint32_t* fb = sdesk_framebuffer_pixels(ctx);
    assert(fb != NULL);
    uint32_t center = fb[(144u / 2u) * 192u + (192u / 2u)];
    uint32_t cr = (center >> 16) & 0xFFu;
    uint32_t cb = center & 0xFFu;
    assert(cr > 200u && cb < 40u);

    /* A translucent foreground must not occlude an opaque node submitted later. */
    const unsigned mid = 72u*192u + 96u;
    ssc_material_t* front = &scene.nodes[n_near].material;
    front->blend = true;
    front->opacity = .5f;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    assert((fb[mid] & 255u) == 128u && ((fb[mid]>>16)&255u) == 128u);
    front->additive = true;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    assert((fb[mid] & 255u) == 255u && ((fb[mid]>>16)&255u) == 128u);
    *front = unlit;
    front->linear_rgb = true;
    front->albedo.x = .18f;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    cr = (fb[mid]>>16)&255u;
    assert(cr >= 116 && cr <= 119);
    *front = unlit;

    /* Opaque diagonal edges get partial coverage, not a blur of the interior. */
    scene.nodes[n_far].scale = sm_v3(1.6f, 1.6f, 1.0f);
    scene.nodes[n_near].rotation.z = .37f;
    scene.antialias = SSC_AA_SSAA_4X;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    assert(fb[mid] == 0xffff0000u && fb[0] == 0xff000000u);
    unsigned mixed = 0;
    for (unsigned i = 0; i < 192u*144u; ++i) {
        unsigned red = (fb[i] >> 16) & 255u, blue = fb[i] & 255u;
        if (red && blue) {
            assert(red == 64 || red == 128 || red == 191);
            assert(red+blue == 255 || red+blue == 256);
            ++mixed;
        }
    }
    assert(mixed > 32 && stats.draw_calls == 2);
    scene.antialias = SSC_AA_EDGE;
    assert(ssc_render(ctx, &scene, NULL, &stats));
    assert(fb[mid] == 0xffff0000u && fb[0] == 0xff000000u);
    mixed = 0;
    for (unsigned i = 0; i < 192u*144u; ++i) {
        if ((fb[i] & 255u) && (fb[i] & 0xff0000u)) ++mixed;
    }
    assert(mixed > 32);
    scene.antialias = SSC_AA_NONE;
    scene.nodes[n_far].scale = sm_v3(1, 1, 1);
    scene.nodes[n_near].rotation.z = 0;

    /* Exercise every shade mode and verify non-empty rendering. */
    for (int mode = 0; mode <= (int)SSC_SHADE_UNLIT; ++mode) {
        scene.nodes[n_near].material.shade = (ssc_shade_mode_t)mode;
        scene.nodes[n_far].material.shade = (ssc_shade_mode_t)mode;
        assert(ssc_render(ctx, &scene, NULL, &stats));
        uint32_t lit_pixels = 0u;
        for (uint32_t i = 0; i < 192u * 144u; ++i) {
            if ((fb[i] & 0x00FFFFFFu) != 0u) lit_pixels++;
        }
        assert(lit_pixels > 100u);
    }

    /* Verify JSON capabilities serialization. */
    char json[512];
    int n = sdesk_format_caps_json(ctx, json, sizeof(json));
    assert(n > 20 && strstr(json, "\"backendId\":\"sw\"") != NULL);
    assert(strstr(json, "\"hwCaps\"") != NULL);

    ssc_mesh_free(&far_box);
    ssc_mesh_free(&near_box);
    sdesk_destroy(ctx);
}

static void test_matrix_3d_rain_and_dof(void) {
    smx_state_t mx;
    smx_init(&mx, 0x19990331u);
    for (int f = 0; f < 45; ++f) {
        smx_step(&mx, 0.033f);
    }

    const uint32_t w = 320u, h = 200u;
    uint32_t* fb_dof = (uint32_t*)calloc((size_t)w * h, sizeof(uint32_t));
    uint32_t* fb_sharp = (uint32_t*)calloc((size_t)w * h, sizeof(uint32_t));
    assert(fb_dof && fb_sharp);

    sdesk_frame_stats_t stats;
    mx.cfg.dof_strength = 1.35f;
    mx.cfg.focus_z = 6.2f;
    smx_render(&mx, fb_dof, w, h, &stats);
    assert(stats.draw_calls >= 30u);
    assert(stats.triangles_rendered >= 200u);

    /* Render again with DoF disabled and verify optical DoF visibly transforms pixels. */
    mx.cfg.dof_strength = 0.0f;
    smx_render(&mx, fb_sharp, w, h, &stats);

    uint32_t bright_px = 0u, diff_px = 0u;
    for (uint32_t i = 0; i < w * h; ++i) {
        uint32_t g = (fb_dof[i] >> 8) & 0xFFu;
        if (g > 90u) bright_px++;
        if (fb_dof[i] != fb_sharp[i]) diff_px++;
    }
    assert(bright_px > 600u);
    assert(diff_px > 800u);

    /* Optional high-res visual preview dump for inspection. */
    const char* dump_path = getenv("MATRIX_DUMP_PPM");
    if (dump_path && dump_path[0]) {
        const uint32_t pw = 960u, ph = 560u;
        uint32_t* pfb = (uint32_t*)calloc((size_t)pw * ph, sizeof(uint32_t));
        assert(pfb != NULL);
        mx.cfg.dof_strength = 1.15f;
        mx.cfg.focus_z = 6.0f;
        mx.cfg.stream_count = 224u;
        smx_render(&mx, pfb, pw, ph, &stats);
        FILE* fp = fopen(dump_path, "wb");
        assert(fp != NULL);
        fprintf(fp, "P6\n%u %u\n255\n", pw, ph);
        for (uint32_t i = 0; i < pw * ph; ++i) {
            uint8_t rgb[3] = {
                (uint8_t)((pfb[i] >> 16) & 0xFFu),
                (uint8_t)((pfb[i] >> 8)  & 0xFFu),
                (uint8_t)( pfb[i]        & 0xFFu),
            };
            fwrite(rgb, 1, 3, fp);
        }
        fclose(fp);
        free(pfb);
    }

    free(fb_dof);
    free(fb_sharp);
}

static void test_retained_bins(void) {
    sdesk_config_t cfg = {.width = 128, .height = 96, .headless = true,
                          .requested_backend = SDESK_BACKEND_SW_NEON};
    sdesk_ctx_t* ctx = sdesk_create(&cfg);
    assert(ctx);
    ssc_scene_t* scene = calloc(1, sizeof(*scene));
    assert(scene);
    ssc_scene_init(scene);
    ssc_mesh_t mesh;
    ssc_mesh_init(&mesh);
    assert(ssc_mesh_build_box(&mesh, 1, 1, 1, 8, sm_v3(1, 1, 1)));
    ssc_material_t mat = ssc_material_default();
    mat.shade = SSC_SHADE_LAMBERT;
    mat.cast_shadow = mat.receive_shadow = true;
    assert(ssc_scene_add_node(scene, &mesh, mat) == 0);
    sdesk_frame_stats_t stats;
    uint32_t first[128 * 96];
    assert(ssc_render(ctx, scene, first, &stats) && stats.triangles_reused == 0);
    /* Allow shadow bounds to settle before comparing a cached render. */
    assert(ssc_render(ctx, scene, first, &stats));
    scene->time_sec += 1;
    assert(ssc_render(ctx, scene, NULL, &stats));
    assert(stats.triangles_reused == mesh.index_count / 3 && stats.triangles_reused > 0);
    assert(memcmp(first, sdesk_framebuffer_pixels(ctx), sizeof(first)) == 0);
    /* A moving caster that stays in the projection must not invalidate the
     * stationary receiver, but escaping the map must trigger a refit. */
    assert(ssc_scene_add_node(scene, &mesh, mat) == 1);
    scene->nodes[1].position.x = .02f;
    assert(ssc_render(ctx, scene, NULL, &stats));
    scene->nodes[1].position.x = .03f;
    assert(ssc_render(ctx, scene, NULL, &stats));
    assert(stats.triangles_reused == mesh.index_count / 3);
    scene->nodes[1].position.x = 20.f;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    scene->node_count = 1;
    assert(ssc_render(ctx, scene, first, &stats));
    scene->nodes[0].material.albedo.x = 0;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    assert(memcmp(first, sdesk_framebuffer_pixels(ctx), sizeof(first)) != 0);
    scene->nodes[0].position.x += .1f;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    scene->camera.position.y += .1f;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    scene->ambient_sky.y += .1f;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    scene->antialias = SSC_AA_SSAA_4X;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    assert(ssc_render(ctx, scene, NULL, &stats) && stats.triangles_reused);
    mesh.generation++;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    scene->nodes[0].material.shade = SSC_SHADE_HOLOGRAM;
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    assert(ssc_render(ctx, scene, NULL, &stats) && !stats.triangles_reused);
    for (int i = 1; i < SSC_MAX_NODES; ++i) {
        assert(ssc_scene_add_node(scene, &mesh, mat) == i);
        scene->nodes[i].visible = false;
    }
    scene->nodes[0].visible = false;
    scene->nodes[SSC_MAX_NODES - 1].visible = true;
    assert(ssc_render(ctx, scene, NULL, &stats) && stats.draw_calls == 1);
    ssc_mesh_free(&mesh);
    free(scene);
    sdesk_destroy(ctx);
}

static int luma(uint32_t c) {
    return (5 * ((c >> 16) & 255) + 9 * ((c >> 8) & 255) + 2 * (c & 255)) >> 2;
}

/* Independent per-channel reference for SIMD lanes, borders and scalar tail. */
static uint32_t edge_reference(const uint32_t* p, int width) {
    int m = luma(*p);
    int l = luma(p[-1]) - m, r = luma(p[1]) - m;
    int u = luma(p[-width]) - m, d = luma(p[width]) - m;
    int dx = abs(l) > abs(r) ? l : r, dy = abs(u) > abs(d) ? u : d;
    if (dx * dy <= 0 || abs(dx) < 52 || abs(dy) < 52) return *p;
    uint32_t a = dx == l ? p[-1] : p[1], b = dy == u ? p[-width] : p[width];
    uint32_t result = 0xff000000u;
    for (int shift = 0; shift < 24; shift += 8) {
        uint32_t channel = 10 * ((*p >> shift) & 255)
                         + 3 * ((a >> shift) & 255) + 3 * ((b >> shift) & 255);
        result |= ((channel + 8) >> 4) << shift;
    }
    return result;
}

static void test_cached_receivers(void) {
    const sdesk_config_t cfg = {.width=257, .height=157, .headless=true,
                                .requested_backend=SDESK_BACKEND_SW_NEON};
    sdesk_ctx_t* cached = sdesk_create(&cfg);
    sdesk_ctx_t* reference = sdesk_create(&cfg);
    ssc_scene_t* scene = calloc(1, sizeof(*scene));
    assert(cached && reference && scene);
    ssc_scene_init(scene);
    scene->camera.position = sm_v3(0, 3, 4);
    scene->camera.target = sm_v3(0, 0, 0);
    scene->lights[0].direction = sm_v3(0.8f, 1, 0.25f);
    scene->antialias = SSC_AA_EDGE;
    ssc_mesh_t plane, cube;
    ssc_mesh_init(&plane);
    ssc_mesh_init(&cube);
    assert(ssc_mesh_build_plane(&plane, 6, 6, 96, sm_v3(.7f,.6f,.5f)));
    assert(ssc_mesh_build_box(&cube, 1, 1, 1, 4, sm_v3(1,1,1)));
    ssc_material_t mat = ssc_material_default();
    mat.shade = SSC_SHADE_LAMBERT;
    mat.cast_shadow = true;
    /* Keep the shadow projection stable with a base beneath the receiver. */
    assert(ssc_scene_add_node(scene, &cube, mat) == 0);
    scene->nodes[0].scale = sm_v3(6, .1f, 6);
    scene->nodes[0].position.y = -.2f;
    assert(ssc_scene_add_node(scene, &cube, mat) == 1);
    scene->nodes[1].position.y = .8f;
    mat.cast_shadow = false;
    mat.receive_shadow = mat.double_sided = true;
    assert(ssc_scene_add_node(scene, &plane, mat) == 2);
    ssc_mesh_t fresh = plane;
    sdesk_frame_stats_t stats;
    size_t bytes = cfg.width * cfg.height * sizeof(uint32_t);
    for (int frame = 0; frame < 20; ++frame) {
        scene->nodes[1].position.x = -.95f + .1f * frame;
        if (frame == 7) scene->nodes[2].material.linear_rgb = true;
        if (frame == 11) scene->camera.position.x += .2f;
        if (frame == 15) scene->antialias = SSC_AA_SSAA_4X;
        scene->nodes[2].mesh = &plane;
        assert(ssc_render(cached, scene, NULL, &stats));
        if (frame == 6) assert(stats.triangles_reused >= plane.index_count / 3);
        /* Same geometry, but a new revision forces full rasterization. */
        fresh.generation++;
        scene->nodes[2].mesh = &fresh;
        bool check_edge = scene->antialias == SSC_AA_EDGE;
        if (check_edge) scene->antialias = SSC_AA_NONE;
        assert(ssc_render(reference, scene, NULL, &stats));
        assert(stats.triangles_reused == 0);
        uint32_t* actual = sdesk_framebuffer_pixels(cached);
        uint32_t* expected = sdesk_framebuffer_pixels(reference);
        if (check_edge) {
            scene->antialias = SSC_AA_EDGE;
            for (unsigned y = 0; y < cfg.height; ++y) {
                for (unsigned x = 0; x < cfg.width; ++x) {
                    unsigned i = y * cfg.width + x;
                    bool border = !x || !y || x+1 == cfg.width || y+1 == cfg.height;
                    assert(actual[i] == (border ? expected[i] : edge_reference(expected+i, cfg.width)));
                }
            }
        } else {
            assert(!memcmp(actual, expected, bytes));
        }
    }
    scene->nodes[2].material.receive_shadow = false;
    assert(ssc_render(reference, scene, NULL, &stats));
    assert(memcmp(sdesk_framebuffer_pixels(cached), sdesk_framebuffer_pixels(reference), bytes));
    sdesk_destroy(cached);
    sdesk_destroy(reference);
    ssc_mesh_free(&plane);
    ssc_mesh_free(&cube);
    free(scene);
}

int main(void) {
    test_math();
    test_probe_and_backend_parse();
    test_sokol_shapes();
    test_render_occlusion_and_modes();
    test_retained_bins();
    test_cached_receivers();
    test_matrix_3d_rain_and_dof();
    printf("test_sokol: ALL PASSED\n");
    return 0;
}
