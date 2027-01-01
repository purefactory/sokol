/* Whole-frame reuse. Runs on any backend selected by SDESK_BACKEND. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sokol/sokol_scene.h"

enum { W = 131, H = 97, SETTLE = 8 };

static ssc_scene_t scene;
static sdesk_ctx_t* ctx;
static sdesk_frame_stats_t stats;
static uint32_t image[4 * W * H], expected[4 * W * H];
static uint32_t width = W, height = H;

static bool draw(void) {
    memset(image, 0x5a, sizeof(image));
    assert(ssc_render(ctx, &scene, image, &stats));
    return stats.frame_reused;
}

static bool draw_split(void) {
    ssc_frame_view_t view;
    assert(ssc_submit(ctx, &scene));
    assert(!ssc_submit(ctx, &scene));
    assert(ssc_acquire(ctx, &view, &stats));
    assert(view.width == width && view.height == height);
    for (uint32_t y = 0; y < height; ++y)
        memcpy(image + y * width, view.pixels + (size_t)y * view.stride_pixels, width * sizeof(*image));
    ssc_release(ctx);
    return stats.frame_reused;
}

/* The first submission after a change must render, later ones must settle on
 * reuse, and every one of them must show the same pixels. */
static void settle(bool (*frame)(void)) {
    const size_t bytes = (size_t)width * height * sizeof(*image);
    assert(!frame());
    memcpy(expected, image, bytes);
    int reused = 0;
    for (int i = 0; i < SETTLE; ++i) {
        bool hit = frame();
        assert(hit || !reused);
        reused += hit;
        assert(!memcmp(image, expected, bytes));
        if (hit) assert(stats.triangles_submitted && stats.triangles_reused == stats.triangles_submitted);
    }
    assert(reused >= SETTLE - 3);
}

/* A cache can reproduce a blank image perfectly. Check actual pixels on
 * both sides of a single-sided ground plane, on every backend. */
static void check_ground(void) {
    ssc_mesh_t ground;
    ssc_mesh_init(&ground);
    assert(ssc_mesh_build_plane(&ground, 4, 4, 4, sm_v3(1, 1, 1)));
    ssc_scene_init(&scene);
    scene.show_grid = false;
    scene.bg_top_argb = scene.bg_bottom_argb = 0xff000000;
    scene.camera.position = sm_v3(0, 3, 1);
    scene.camera.target = sm_v3(0, 0, 0);
    ssc_material_t mat = ssc_material_default();
    mat.shade = SSC_SHADE_UNLIT;
    assert(ssc_scene_add_node(&scene, &ground, mat) == 0);
    assert(!draw());
    assert((image[W * H / 2] & 0xffffff) != 0);
    scene.camera.position.y = -3;
    assert(!draw_split());
    assert((image[W * H / 2] & 0xffffff) == 0);

    /* The caster stays in place. Only its projected shadow may change
     * when reception is enabled on the ground. */
    scene.camera.position.y = 3;
    scene.lights[0].direction = sm_v3(1, 1, 0);
    scene.nodes[0].material.shade = SSC_SHADE_LAMBERT;
    ssc_mesh_t cube;
    ssc_mesh_init(&cube);
    assert(ssc_mesh_build_box(&cube, .6f, .6f, .6f, 1, sm_v3(1, 1, 1)));
    mat.cast_shadow = true;
    assert(ssc_scene_add_node(&scene, &cube, mat) == 1);
    scene.nodes[1].position.y = .8f;
    assert(!draw());
    memcpy(expected, image, W * H * sizeof(*image));
    scene.nodes[0].material.receive_shadow = true;
    assert(!draw_split());
    unsigned darker = 0;
    for (unsigned i = 0; i < W * H; ++i)
        if ((image[i] & 255u) + 16u < (expected[i] & 255u)) ++darker;
    assert(darker > 50);
    ssc_scene_free(&scene);
    ssc_mesh_free(&cube);
    ssc_mesh_free(&ground);
}

int main(void) {
    sdesk_config_t cfg = {.width = W, .height = H, .headless = true};
    ctx = sdesk_create(&cfg);
    assert(ctx);
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    check_ground();

    static uint32_t texels[4] = {0xffff0000, 0xff00ff00, 0xff0000ff, 0xffffffff};
    ssc_texture_t texture = {0};
    assert(ssc_texture_bind(&texture, texels, 2, 2));
    ssc_mesh_t mesh;
    ssc_mesh_init(&mesh);
    assert(ssc_mesh_build_box(&mesh, 1, 1, 1, 1, sm_v3(1, 1, 1)));

    ssc_scene_init(&scene);
    scene.camera.position = sm_v3(2, 2, 3);
    ssc_material_t mat = ssc_material_default();
    for (int i = 0; i < 5; ++i) {
        assert(ssc_scene_add_node(&scene, &mesh, mat) == i);
        scene.nodes[i].position.x = (float)i * 0.4f - 0.8f;
    }
    settle(draw);
    /* Both entry points share one cache. */
    assert(draw_split() && draw());

    /* A presenter keeps its front buffer, even if the back buffer is stale. */
    memset(image, 0x5a, sizeof(image));
    assert(ssc_render_if_changed(ctx, &scene, image, &stats) && stats.frame_reused);
    for (unsigned i = 0; i < W * H; ++i) assert(image[i] == 0x5a5a5a5a);
    scene.nodes[0].position.y += 1.0f;
    assert(ssc_render_if_changed(ctx, &scene, image, &stats) && !stats.frame_reused);
    memcpy(expected, image, W * H * sizeof(*image));
    draw();
    assert(!memcmp(image, expected, W * H * sizeof(*image)));

    /* Every input of the image invalidates it, wherever the node is. */
    for (uint32_t i = 0; i < scene.node_count; ++i) {
        scene.nodes[i].rotation.y += 0.3f;
        settle(i & 1 ? draw : draw_split);
    }
    scene.camera.fov_deg += 1.0f;                                 settle(draw);
    scene.lights[0].intensity += 0.25f;                           settle(draw);
    scene.ambient_sky.x += 0.1f;                                  settle(draw);
    scene.bg_top_argb ^= 0x00ffffffu;                             settle(draw);
    scene.antialias = SSC_AA_SSAA_4X;                             settle(draw);
    scene.antialias = SSC_AA_EDGE;                                settle(draw);
    scene.nodes[3].material.albedo.y = 0.1f;                      settle(draw);
    scene.nodes[3].material.flat = !scene.nodes[3].material.flat; settle(draw);
    scene.nodes[2].visible = false;                               settle(draw);
    scene.nodes[2].visible = true;                                settle(draw);
    mesh.vertices[0].pos.x *= 1.5f; ssc_mesh_touch(&mesh);            settle(draw);
    scene.nodes[4].material.texture = &texture;                   settle(draw);
    texels[0] = 0xff00ffff;
    assert(ssc_texture_bind(&texture, texels, 2, 2));             settle(draw);
    scene.node_count--;                                           settle(draw);

    /* Time alone is not a change until a visible material is animated. */
    for (int i = 0; i < SETTLE; ++i) { scene.time_sec += 0.1f; assert(draw()); }
    scene.nodes[0].material.shade = SSC_SHADE_HOLOGRAM;           settle(draw);
    for (int i = 0; i < SETTLE; ++i) { scene.time_sec += 0.1f; assert(!draw()); }
    scene.nodes[0].material.shade = SSC_SHADE_LAMBERT;
    bool hit = false;
    for (int i = 0; i < SETTLE; ++i) { scene.time_sec += 0.1f; hit = draw(); }
    assert(hit);

    /* Continuous motion never reuses and recovers once it stops. */
    for (int i = 0; i < SETTLE; ++i) { scene.nodes[i % 4].position.y += 0.01f; assert(!draw()); }
    scene.nodes[1].position.y += 0.01f;                           settle(draw_split);

    width = 2 * W; height = 2 * H;
    assert(sdesk_resize(ctx, width, height));                     settle(draw);
    width = W; height = H;
    assert(sdesk_resize(ctx, width, height));                     settle(draw_split);

    /* Another backend must not show pixels of the previous one. */
    if (info.gpu_accelerated) {
        assert(sdesk_switch_backend(ctx, SDESK_BACKEND_SW_NEON)); settle(draw);
        assert(sdesk_switch_backend(ctx, info.kind));             settle(draw_split);
        /* A rejected mesh forces the device-loss path of ssc_render. */
        mesh.indices[0] = UINT16_MAX; ssc_mesh_touch(&mesh);      settle(draw);
        sdesk_get_info(ctx, &info);
        assert(info.kind == SDESK_BACKEND_SW_NEON);
    }

    sdesk_destroy(ctx);
    ssc_scene_free(&scene);
    ssc_mesh_free(&mesh);
    puts("frame reuse: ok");
    return 0;
}
