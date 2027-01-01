#include "sokol/sokol_world.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        abort(); \
    } \
} while (0)

/* Keep the two inline node buffers off small thread stacks. */
static ssc_scene_t source, output;
static const ssc_mesh_t unit = {
    .bounds_valid = true, .bounds_min = {-0.5f, -0.5f, -0.5f},
    .bounds_max = {0.5f, 0.5f, 0.5f}
};

static void setup(void) {
    ssc_scene_init(&source);
    ssc_scene_init(&output);
    source.camera = (ssc_camera_t){
        .target = {0, 0, -1}, .up = {0, 1, 0},
        .fov_deg = 90, .znear = 0.1f, .zfar = 100
    };
}

static void teardown(ssc_world_t* w) {
    ssc_world_destroy(w);
    ssc_scene_free(&source);
    ssc_scene_free(&output);
}

static void test_partition(void) {
    setup();
    const uint32_t count = 4099;
    CHECK(ssc_scene_reserve(&source, count));
    ssc_material_t mat = ssc_material_default();
    mat.blend = true;
    for (uint32_t i = 0; i < count; ++i) {
        mat.albedo.x = (float)i;
        CHECK(ssc_scene_add_node(&source, &unit, mat) == (int)i);
        source.nodes[i].position = sm_v3(i % 2 ? -1000 : 1000, 0, -10);
    }
    source.nodes[0].material.cast_shadow = true;
    source.nodes[1].position.x = 5;
    source.nodes[2].position.x = -5;
    source.nodes[2].material.additive = true;
    source.nodes[3].position = sm_v3(0, 0, 10);
    source.nodes[4].position.x = 0;
    source.nodes[4].active = false;
    source.nodes[5].position.x = 0;
    source.nodes[5].visible = false;
    source.nodes[count - 1].position.x = 1;
    source.time_sec = 42;
    source.bg_top_argb = 0xff112233;
    source.antialias = SSC_AA_EDGE;
    source.gpu_culling = true;

    ssc_world_t* w = ssc_world_create(&source, NULL);
    ssc_world_stats_t stats;
    CHECK(w && ssc_world_collect(w, 800, 800, &output, &stats));
    CHECK(stats.boxes_tested > 1 && stats.candidates < count / 8);
    CHECK(output.node_count == 4 && stats.submitted == 4 && stats.lod_nodes == 0);
    CHECK(output.nodes != source.nodes && output.nodes[0].material.cast_shadow);
    CHECK(output.nodes[1].material.albedo.x == 1);
    CHECK(output.nodes[2].material.albedo.x == 2 && output.nodes[2].material.additive);
    CHECK(output.nodes[3].material.albedo.x == count - 1);
    CHECK(output.camera.fov_deg == 90 && output.time_sec == 42);
    CHECK(output.bg_top_argb == 0xff112233 && output.antialias == SSC_AA_EDGE);
    CHECK(output.gpu_culling);
    CHECK(!ssc_world_collect(w, 0, 800, &output, NULL) && output.node_count == 4);
    CHECK(!ssc_world_collect(w, 800, 800, &source, NULL) && source.node_count == count);

    source.camera.target.z = 1;
    CHECK(ssc_world_collect(w, 800, 800, &output, NULL));
    CHECK(output.node_count == 2 && output.nodes[1].material.albedo.x == 3);
    source.nodes[0].visible = false;
    CHECK(ssc_world_collect(w, 800, 800, &output, NULL) && output.node_count == 1);

    for (uint32_t i = 0; i < count; ++i) {
        source.nodes[i].active = source.nodes[i].visible = true;
        source.nodes[i].position = sm_v3(0, 0, 10);
    }
    CHECK(ssc_world_refit(w));
    CHECK(ssc_world_collect(w, 800, 800, &output, NULL));
    CHECK(output.node_count == count && output.node_capacity >= count);
    for (uint32_t i = 0; i < count; ++i) CHECK(output.nodes[i].material.albedo.x == i);
    ssc_scene_clear_nodes(&source);
    CHECK(!ssc_world_refit(w) && !ssc_world_collect(w, 800, 800, &output, NULL));
    CHECK(output.node_count == count);
    ssc_world_destroy(w);
    w = ssc_world_create(&source, NULL);
    CHECK(w && ssc_world_collect(w, 800, 800, &output, &stats));
    CHECK(output.node_count == 0 && stats.candidates == 0);
    teardown(w);
}

static void test_lod(void) {
    setup();
    ssc_mesh_t base = unit, medium = unit, far = unit;
    base.bounds_min.x += 2;
    base.bounds_max.x += 2;
    CHECK(ssc_scene_add_node(&source, &base, ssc_material_default()) == 0);
    ssc_node_t* n = &source.nodes[0];
    n->position = sm_v3(100, 100, 100);
    n->use_custom_matrix = true;
    n->world_matrix = sm_m4_trs(sm_v3(4, 0, -10), sm_v3(0, 0, 0), sm_v3(-2, 1, 1));
    ssc_lod_level_t levels[] = {{10, &medium}, {9, &far}};
    ssc_lod_chain_t chain = {levels, 2};
    CHECK(!ssc_world_create(&source, &chain));
    levels[1].min_distance = 10.25f;
    ssc_world_t* w = ssc_world_create(&source, &chain);
    ssc_world_stats_t stats;
    CHECK(w && ssc_world_collect(w, 500, 500, &output, &stats));
    CHECK(output.node_count == 1 && output.nodes[0].mesh == &medium && stats.lod_nodes == 1);
    CHECK(output.nodes[0].use_custom_matrix && output.nodes[0].world_matrix.m[0] == -2);
    CHECK(n->mesh == &base);
    source.camera.position.z = 1;
    CHECK(ssc_world_collect(w, 500, 500, &output, NULL));
    CHECK(output.node_count == 1 && output.nodes[0].mesh == &far);
    source.camera.position.z = -0.5f;
    CHECK(ssc_world_collect(w, 500, 500, &output, NULL));
    CHECK(output.node_count == 1 && output.nodes[0].mesh == &base);

    /* Only the selected LOD overlaps the frustum. */
    n->use_custom_matrix = false;
    n->position = sm_v3(20, 0, -5);
    far.bounds_min.x -= 20;
    far.bounds_max.x -= 20;
    CHECK(ssc_world_refit(w) && ssc_world_collect(w, 500, 500, &output, NULL));
    CHECK(output.node_count == 1 && output.nodes[0].mesh == &far);
    far.bounds_valid = false;
    CHECK(ssc_world_refit(w) && ssc_world_collect(w, 500, 500, &output, NULL));
    CHECK(output.node_count == 1);
    far = unit;
    CHECK(ssc_world_refit(w) && ssc_world_collect(w, 500, 500, &output, NULL));
    CHECK(output.node_count == 0);
    teardown(w);
}

static void test_rotation(void) {
    setup();
    CHECK(ssc_scene_add_node(&source, &unit, ssc_material_default()) == 0);
    ssc_node_t* n = &source.nodes[0];
    n->position = sm_v3(7, 0, -5);
    n->scale = sm_v3(1, 6, 1);
    n->rotation.z = SM_PI * 0.5f;
    ssc_world_t* w = ssc_world_create(&source, NULL);
    CHECK(w && ssc_world_collect(w, 100, 100, &output, NULL) && output.node_count == 1);
    n->rotation.z = 0;
    CHECK(ssc_world_refit(w));
    CHECK(ssc_world_collect(w, 100, 100, &output, NULL) && output.node_count == 0);
    CHECK(ssc_world_collect(w, 200, 100, &output, NULL) && output.node_count == 1);
    teardown(w);
}

static void test_animation(void) {
    const ssc_trs_key_t keys[] = {
        {1, {0, 0, 0}, {0, 0, 0}, {1, 1, 1}},
        {3, {2, 0, 0}, {0, 0, SM_PI}, {3, 1, 1}},
        {4, {8, 0, 0}, {0, 0, SM_PI}, {1, 1, 1}}
    };
    sm_mat4_t pose[3];
    CHECK(!ssc_sample_trs(keys, 0, 1, false, pose));
    CHECK(ssc_sample_trs(keys, 1, 8, true, pose) && pose[0].m[12] == 0);
    CHECK(ssc_sample_trs(keys, 3, 9, false, pose) && pose[0].m[12] == 8);
    CHECK(ssc_sample_trs(keys, 3, 4, true, pose) && pose[0].m[12] == 0);
    CHECK(ssc_sample_trs(keys, 3, 3.5f, false, pose) && pose[0].m[12] == 5);
    CHECK(ssc_sample_trs(keys, 3, -1, true, pose) && pose[0].m[12] == 1);
    pose[1] = sm_m4_translate(sm_v3(1, 0, 0));
    pose[2] = sm_m4_translate(sm_v3(0, 1, 0));
    int32_t parents[] = {-1, 0, 2};
    CHECK(!ssc_joint_matrices(parents, pose, 3, pose));
    parents[2] = 1;
    CHECK(ssc_joint_matrices(parents, pose, 3, pose));
    CHECK(fabsf(pose[1].m[12] - 1) < 1e-5f && fabsf(pose[1].m[13] - 2) < 1e-5f);
    CHECK(fabsf(pose[2].m[12]) < 1e-5f && fabsf(pose[2].m[13] - 2) < 1e-5f);
    ssc_vertex_t bind[2] = {{.normal={1,0,0}}, {.pos={-1,0,0}}}, vertices[2];
    ssc_weights_t weights[2] = {{.joint={0,1}, .weight={1,3}}, {.weight={0}}};
    ssc_mesh_t mesh = {.vertices=vertices, .vertex_count=2};
    sm_mat4_t palette[] = {sm_m4_identity(), sm_m4_translate(sm_v3(4,0,0))};
    CHECK(ssc_skin_mesh(&mesh, bind, weights, palette, 2));
    CHECK(mesh.bounds_valid && mesh.bounds_min.x == -1 && mesh.bounds_max.x == 3);
    CHECK(mesh.generation == 1 && vertices[0].normal.x == 1 && bind[0].pos.x == 0);
    weights[1].weight[0] = 1;
    weights[1].joint[0] = 2;
    palette[1].m[12] = 10;
    CHECK(!ssc_skin_mesh(&mesh, bind, weights, palette, 2));
    CHECK(vertices[0].pos.x == 3 && mesh.generation == 1);
}

int main(void) {
    test_partition();
    test_lod();
    test_rotation();
    test_animation();
    puts("sokol_world: ok");
    return 0;
}
