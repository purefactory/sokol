#include "sokol/sokol_pass.h"

bool ssc_record_pass(ssc_scene_t* scene, const ssc_draw_buffer_t* buffer) {
    if (!scene || !buffer || (buffer->command_count && !buffer->commands) ||
        (buffer->transform_count && !buffer->transforms)) return false;
    uint32_t required = 0;
    for (uint32_t i = 0; i < buffer->command_count; ++i) {
        const ssc_draw_cmd_t* cmd = &buffer->commands[i];
        if (!cmd->mesh || !cmd->pipeline || cmd->first_instance > buffer->transform_count ||
            cmd->instance_count > buffer->transform_count - cmd->first_instance ||
            cmd->instance_count > SSC_NODE_LIMIT - required) return false;
        required += cmd->instance_count;
    }
    if (!ssc_scene_reserve(scene, required)) return false;
    ssc_scene_clear_nodes(scene);
    for (uint32_t i = 0; i < buffer->command_count; ++i) {
        const ssc_draw_cmd_t* cmd = &buffer->commands[i];
        const ssc_pipeline_t* pipeline = cmd->pipeline;
        for (uint32_t j = 0; j < cmd->instance_count; ++j) {
            uint32_t id = cmd->first_instance + j;
            sm_mat4_t model = buffer->transforms[id];
            ssc_material_t material = pipeline->material;
            if (pipeline->instance_shader &&
                !pipeline->instance_shader(id, scene->time_sec, &model, &material, pipeline->uniforms))
                continue;
            ssc_node_t* n = &scene->nodes[scene->node_count++];
            *n = (ssc_node_t){.active = true, .visible = true, .mesh = cmd->mesh,
                              .material = material, .scale = {1,1,1},
                              .use_custom_matrix = true, .world_matrix = model};
        }
    }
    return true;
}

bool ssc_bake_texture(ssc_texture_t* texture, uint32_t* pixels, uint32_t width,
                      uint32_t height, ssc_texel_shader_t shader, const void* uniforms) {
    if (!shader || !ssc_texture_bind(texture, pixels, width, height)) return false;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            pixels[y * width + x] = shader((x + .5f) / width, (y + .5f) / height, uniforms);
        }
    }
    return true;
}
