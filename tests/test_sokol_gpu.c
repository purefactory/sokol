/* Hardware integration test. Deliberately fail, never pass via SW fallback. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sokol/sokol_scene.h"

static ssc_scene_t scene;
static sdesk_frame_stats_t stats;

static uint32_t draw(sdesk_ctx_t* ctx) {
    assert(ssc_render(ctx, &scene, NULL, &stats));
    sdesk_backend_info_t info;
    sdesk_get_info(ctx, &info);
    assert(info.gpu_accelerated && !info.sokol_gfx_active && info.driver[0]);
    return sdesk_framebuffer_pixels(ctx)[(info.height/2)*info.width + info.width/2];
}

static int compare(const void* a, const void* b) {
    return (int)*(const uint32_t*)a - (int)*(const uint32_t*)b;
}

static void benchmark(sdesk_ctx_t* ctx, ssc_mesh_t* mesh) {
    assert(sdesk_resize(ctx, 960, 540));
    ssc_scene_init(&scene);
    scene.camera.position = sm_v3(0,0,6);
    scene.antialias = SSC_AA_EDGE;
    ssc_material_t mat = ssc_material_default();
    mat.shade = SSC_SHADE_LAMBERT;
    mat.rim_strength = 0;
    assert(ssc_mesh_build_sphere(mesh, 0.14f, 16, 12, sm_v3(0.9f,0.5f,0.4f)));
    for (int i=0; i<256; ++i) {
        int j = ssc_scene_add_node(&scene, mesh, mat);
        scene.nodes[j].position = sm_v3((i%16-7.5f)*0.32f, (i/16-7.5f)*0.32f, 0);
    }
    for (int cpu=0; cpu<2; ++cpu) {
        if (cpu) assert(sdesk_switch_backend(ctx, SDESK_BACKEND_SW_NEON));
        uint32_t timings[31];
        for (int i=-4; i<31; ++i) {
            for (unsigned j=0; j<scene.node_count; ++j) scene.nodes[j].rotation.y = i*0.03f;
            assert(ssc_render(ctx, &scene, NULL, &stats));
            if (i>=0) timings[i] = stats.draw_us;
        }
        sdesk_backend_info_t info;
        sdesk_get_info(ctx,&info);
        assert(info.gpu_accelerated == !cpu);
        if (!cpu) assert(stats.draw_calls == 1 && stats.triangles_reused == stats.triangles_submitted);
        qsort(timings,31,sizeof(*timings),compare);
        printf("%s 960x540 Edge: %u triangles, %u draws, median %u us, p95 %u us\n",
               info.id, stats.triangles_submitted, stats.draw_calls, timings[15], timings[29]);
    }
}

int main(void) {
    sdesk_config_t config = {.width=131, .height=97, .headless=true};
    sdesk_ctx_t* ctx = sdesk_create(&config);
    assert(ctx);
    sdesk_backend_info_t info;
    sdesk_get_info(ctx,&info);
    char caps[384];
    int len = sdesk_format_caps_json(ctx,caps,sizeof(caps));
    assert(len>0 && (size_t)len<sizeof(caps));
    fprintf(stderr,"{%s}\n",caps);
    sdesk_backend_kind_t requested = sdesk_parse_backend(getenv("SDESK_BACKEND"));
    assert(info.gpu_accelerated && (requested == SDESK_BACKEND_AUTO || info.kind == requested));
    ssc_scene_init(&scene);
    scene.show_grid = false;
    scene.bg_top_argb = 0xff112233;
    scene.bg_bottom_argb = 0xff774455;
    scene.camera.position = sm_v3(0,0,3);
    draw(ctx);
    assert(sdesk_framebuffer_pixels(ctx)[0] == scene.bg_top_argb);
    assert(sdesk_framebuffer_pixels(ctx)[131*97-1] == scene.bg_bottom_argb);

    ssc_mesh_t mesh;
    ssc_mesh_init(&mesh);
    const sm_vec3_t n = sm_v3(0,0,1);
    ssc_mesh_push_vertex(&mesh,sm_v3(-1,-1,0),n,0,0,1,1,1);
    ssc_mesh_push_vertex(&mesh,sm_v3(1,-1,0),n,0,0,1,1,1);
    ssc_mesh_push_vertex(&mesh,sm_v3(0,1,0),n,0,0,1,1,1);
    assert(ssc_mesh_push_tri(&mesh,0,1,2));
    ssc_material_t mat = ssc_material_default();
    mat.shade = SSC_SHADE_UNLIT;
    mat.albedo = sm_v3(1,0,0);
    assert(ssc_scene_add_node(&scene,&mesh,mat)==0);
    assert(draw(ctx)==0xffff0000 && stats.triangles_reused==0);
    mat.albedo = sm_v3(0,0,1);
    assert(ssc_scene_add_node(&scene,&mesh,mat)==1);
    scene.nodes[1].position.z = -0.5f;
    assert(draw(ctx)==0xffff0000 && stats.draw_calls==1 && stats.triangles_reused==2);
    scene.nodes[1].position.z = 0.5f;
    scene.nodes[1].material.blend = true;
    scene.nodes[1].material.opacity = 0.5f;
    uint32_t mixed = draw(ctx);
    assert((mixed & 0xff00ff00)==0xff000000 && (mixed&255)>=127 && (mixed&255)<=128);
    scene.nodes[1].material.additive = true;
    assert((draw(ctx)&0xffffff00)==0xffff0000);
    scene.nodes[1].visible = false;
    for (int i=0; i<3; i++) mesh.vertices[i].g=0;
    mesh.generation++;
    scene.nodes[0].material.albedo = sm_v3(1,1,1);
    assert(draw(ctx)==0xffff00ff && stats.triangles_reused==0);
    scene.nodes[0].visible = false;
    draw(ctx);
    scene.nodes[0].visible = true;
    assert(draw(ctx)==0xffff00ff && stats.triangles_reused==1);
    scene.nodes[0].visible = false;
    /* Unchanged frames never reach the GPU, so age the cache with new ones. */
    for (int i=0; i<31; ++i) { scene.camera.fov_deg += 0.01f; draw(ctx); }
    scene.nodes[0].visible = true;
    assert(draw(ctx)==0xffff00ff && stats.triangles_reused==0);
    assert(sdesk_resize(ctx,257,193));
    for (int aa=SSC_AA_EDGE; aa<=SSC_AA_SSAA_4X; aa++) {
        scene.antialias = (ssc_antialias_t)aa;
        assert(draw(ctx)==0xffff00ff);
    }
    scene.nodes[1].visible = true;
    scene.nodes[1].material.cast_shadow = true;
    scene.nodes[0].material.receive_shadow = true;
    scene.nodes[0].material.flat = true;
    scene.nodes[0].material.linear_rgb = true;
    for (int i=0; i<=SSC_SHADE_POOL; ++i) {
        scene.nodes[0].material.shade = (ssc_shade_mode_t)i;
        assert((draw(ctx)>>24)==255 && stats.draw_calls==(i==0 ? 3u : 2u));
    }
    scene.nodes[1].position.x += 0.1f;
    draw(ctx);
    assert(stats.draw_calls==3);
    draw(ctx);
    assert(stats.draw_calls==2);
    mesh.generation++;
    draw(ctx);
    assert(stats.draw_calls==3);
    assert(!sdesk_switch_backend(ctx,SDESK_BACKEND_COUNT));
    draw(ctx);
    benchmark(ctx,&mesh);
    assert(sdesk_switch_backend(ctx,SDESK_BACKEND_WEBGPU));
    draw(ctx);
    /* A rejected index stream forces the same production error/fallback path
     * as device loss. SW ignores that triangle and still renders the frame. */
    mesh.indices[0] = UINT16_MAX;
    mesh.generation++;
    assert(ssc_render(ctx,&scene,NULL,&stats));
    sdesk_get_info(ctx,&info);
    assert(info.kind==SDESK_BACKEND_SW_NEON && !info.gpu_accelerated && !info.driver[0]);
    sdesk_destroy(ctx);
    ssc_mesh_free(&mesh);
    puts("sokol GPU integration OK");
}
