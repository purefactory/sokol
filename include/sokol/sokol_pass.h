/* Native C command streams. No window system, NSH or driver types. */
#ifndef SSC_PASS_H
#define SSC_PASS_H

#include "sokol_scene.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional application code runs once per submitted instance on the CPU,
 * before backend selection. Return false to cull the instance. */
typedef bool (*ssc_instance_shader_t)(uint32_t instance, float time_sec,
                                      sm_mat4_t* model, ssc_material_t* material,
                                      const void* uniforms);
typedef struct {
    ssc_material_t material;
    ssc_instance_shader_t instance_shader;
    const void* uniforms;
} ssc_pipeline_t;

typedef struct {
    const ssc_mesh_t* mesh;
    const ssc_pipeline_t* pipeline;
    uint32_t first_instance, instance_count;
} ssc_draw_cmd_t;

typedef struct {
    const sm_mat4_t* transforms;
    uint32_t transform_count;
    const ssc_draw_cmd_t* commands;
    uint32_t command_count;
} ssc_draw_buffer_t;

/* Expand into a reusable scene, retaining camera, lights and background.
 * Invalid command ranges leave the previous scene intact. The command
 * arrays and pipeline can be reused immediately; meshes/textures are borrowed.
 * The output can go to either ssc_render or ssc_submit. */
bool ssc_record_pass(ssc_scene_t* scene, const ssc_draw_buffer_t* buffer);

/* Bake an application-defined procedural shader once into caller storage.
 * Coordinates are texel centers. Re-baking invalidates GPU texture caches. */
typedef uint32_t (*ssc_texel_shader_t)(float u, float v, const void* uniforms);
bool ssc_bake_texture(ssc_texture_t* texture, uint32_t* pixels, uint32_t width,
                      uint32_t height, ssc_texel_shader_t shader, const void* uniforms);

#ifdef __cplusplus
}
#endif
#endif
