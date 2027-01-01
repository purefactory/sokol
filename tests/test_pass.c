#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "sokol/sokol_pass.h"

static uint32_t quadrant(float u, float v, const void* arg) {
    const uint32_t* palette = arg;
    return palette[(v >= .5f) * 2 + (u >= .5f)];
}

static bool filter(uint32_t i, float t, sm_mat4_t* m, ssc_material_t* mat, const void* arg) {
    (void)mat;
    m->m[12] += t;
    return i == *(const uint32_t*)arg;
}

static void expect_backend(sdesk_ctx_t* ctx) {
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
#ifdef SDESK_NATIVE_GPU
    sdesk_backend_kind_t wanted = sdesk_parse_backend(getenv("SDESK_BACKEND"));
    assert(info.gpu_accelerated && (wanted == SDESK_BACKEND_AUTO || info.kind == wanted));
#else
    assert(!info.gpu_accelerated);
#endif
}

int main(void) {
    enum { W = 131, H = 97, N = 65537, INSTANCES = 2304 };
    sdesk_config_t config = {.width = W, .height = H, .headless = true};
    sdesk_ctx_t* ctx = sdesk_create(&config);
    assert(ctx);
    expect_backend(ctx);
    ssc_scene_t* scene = malloc(sizeof(*scene));
    ssc_vertex_t* v = calloc(N, sizeof(*v));
    sm_mat4_t* models = malloc(INSTANCES * sizeof(*models));
    assert(scene && v && models);
    ssc_scene_init(scene);
    assert(!ssc_scene_reserve(scene, SSC_NODE_LIMIT + 1u));
    scene->camera.position = sm_v3(0,0,3);
    scene->show_grid = false;
    ssc_mesh_t mesh;
    ssc_mesh_init(&mesh);
    uint32_t ids[] = {0,1,2, 2,1,N-1};
    for (unsigned j = 0; j < 4; ++j) {
        ssc_vertex_t* p = &v[j == 3 ? N-1 : j];
        p->u = (float)(j & 1u);
        p->v = (float)(1u - j/2);
        p->pos = sm_v3(2*p->u-1, 1-2*p->v, 0);
        p->normal = sm_v3(0,0,1);
    }
    assert(ssc_mesh_bind(&mesh, v, N, NULL, ids, 6));
    assert(!ssc_mesh_bind(&mesh, v, N-1, NULL, ids, 6));
    assert(!ssc_mesh_reserve(&mesh, 10, 10));
    assert(mesh.vertex_count == N && mesh.bounds_valid);
    ssc_texture_t texture;
    uint32_t texels[4], colors[] = {0xffff0000,0xff00ff00,0xff0000ff,0xffaa33cc};
    assert(!ssc_texture_bind(&texture, texels, 0, 2));
    assert(ssc_bake_texture(&texture, texels, 2, 2, quadrant, colors));
    uint32_t keep = 3;
    ssc_pipeline_t pipeline = {ssc_material_default(), filter, &keep};
    pipeline.material.shade = SSC_SHADE_UNLIT;
    pipeline.material.use_vertex_color = false;
    pipeline.material.texture = &texture;
    for (unsigned i = 0; i < INSTANCES; ++i) models[i] = sm_m4_identity();
    ssc_draw_cmd_t cmd = {&mesh, &pipeline, 0, INSTANCES};
    ssc_draw_buffer_t buffer = {models, INSTANCES, &cmd, 1};
    assert(ssc_record_pass(scene, &buffer));
    assert(scene->node_count == 1 && scene->node_capacity >= INSTANCES);
    cmd.first_instance = UINT32_MAX;
    assert(!ssc_record_pass(scene, &buffer) && scene->node_count == 1);
    cmd.first_instance = 0;

    ssc_frame_view_t view;
    sdesk_frame_stats_t stats;
    assert(!ssc_acquire(ctx, &view, NULL));
    for (unsigned frame = 0; frame < 3; ++frame) {
        assert(ssc_submit(ctx, scene));
        assert(!ssc_submit(ctx, scene) && !ssc_render(ctx, scene, NULL, NULL));
        assert(!sdesk_switch_backend(ctx, SDESK_BACKEND_SW_NEON) && !sdesk_resize(ctx, 1, 1));
        /* Mutate source pixels before waiting. The pending frame must not change. */
        colors[3] ^= 0x0000ffff;
        assert(ssc_bake_texture(&texture, texels, 2, 2, quadrant, colors));
        assert(ssc_acquire(ctx, &view, &stats));
        assert(view.width == W && view.height == H && view.stride_pixels >= W);
        assert(!ssc_acquire(ctx, &view, NULL));
        for (unsigned j = 0; j < 4; ++j) {
            unsigned x = W/2 - 15 + 30*(j&1u), y = H/2 - 15 + 30*(j/2);
            assert(view.pixels[y * view.stride_pixels + x] == (colors[j] ^ (j == 3 ? 0x0000ffffu : 0)));
        }
        ssc_release(ctx);
        expect_backend(ctx);
    }
    /* Sparse light slots must not be truncated to the old four-light ABI. */
    scene->nodes[0].material.texture = NULL;
    scene->nodes[0].material.shade = SSC_SHADE_LAMBERT;
    scene->nodes[0].material.rim_strength = 0;
    scene->ambient_sky = scene->ambient_ground = sm_v3(0,0,0);
    memset(scene->lights, 0, sizeof(scene->lights));
    scene->lights[SSC_MAX_LIGHTS-1] = (ssc_light_t){true, {0,0,1}, {0,1,0}, 1};
    assert(ssc_render(ctx, scene, NULL, &stats));
    uint32_t center = sdesk_framebuffer_pixels(ctx)[H/2*W + W/2];
    assert((center & 0xff00ff) == 0 && (center & 0xff00) > 0x8000);
    /* Exercise backend growth with many small instances, not 2304 giant meshes. */
    ssc_mesh_clear(&mesh);
    assert(ssc_mesh_build_box(&mesh, .035f, .035f, .035f, 1, sm_v3(1,1,1)));
    pipeline.instance_shader = NULL;
    pipeline.material.texture = NULL;
    for (unsigned i = 0; i < INSTANCES; ++i)
        models[i] = sm_m4_translate(sm_v3(((int)(i%48)-24)*.05f, ((int)(i/48)-24)*.05f, 0));
    assert(ssc_record_pass(scene, &buffer) && scene->node_count == INSTANCES);
    assert(ssc_render(ctx, scene, NULL, &stats));
    assert(stats.triangles_submitted == INSTANCES * 12u);
#ifdef SDESK_NATIVE_GPU
    assert(stats.draw_calls == 1);
#endif
    for (unsigned i = 0; i < INSTANCES; i += 2)
        scene->nodes[i].world_matrix.m[12] += 100;
    uint32_t expected[W * H];
    assert(ssc_render(ctx, scene, expected, &stats) && !stats.indirect_draws);
    scene->gpu_culling = true;
    assert(ssc_render(ctx, scene, NULL, &stats));
    assert(memcmp(expected, sdesk_framebuffer_pixels(ctx), sizeof(expected)) == 0);
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    if (strstr(info.driver, "Metal:")) assert(stats.indirect_draws == 1);
    printf("instance culling: %s\n", stats.indirect_draws ? "compute + indirect" : "CPU");
    /* A fully culled run must reset the indirect count, even when repeated. */
    for (unsigned i = 1; i < INSTANCES; i += 2)
        scene->nodes[i].world_matrix.m[12] += 100;
    assert(ssc_render(ctx, scene, expected, NULL));
    scene->gpu_culling = false;
    assert(ssc_render(ctx, scene, NULL, NULL));
    assert(memcmp(expected, sdesk_framebuffer_pixels(ctx), sizeof(expected)) == 0);
    expect_backend(ctx);
    assert(ssc_scene_reserve(scene, 4096) && scene->nodes[INSTANCES-1].mesh == &mesh);
    ssc_scene_free(scene);
    ssc_mesh_free(&mesh);
    sdesk_destroy(ctx);
    free(models);
    free(v);
    free(scene);
    puts("sokol: native pass, textures, uint32, large scenes and mapped frames OK");
}
