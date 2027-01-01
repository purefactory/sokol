/* Static scene acceleration and allocation-free animation helpers. */
#ifndef SOKOL_WORLD_H
#define SOKOL_WORLD_H

#include "sokol_scene.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ssc_world ssc_world_t;

/* The source mesh is level zero. Each additional level takes effect at
 * distance >= min_distance from the camera to the transformed base mesh
 * bounds center (model origin if unbounded). Use increasing positive
 * distances and meshes in the same model space. */
typedef struct ssc_lod_level {
    float min_distance;
    const ssc_mesh_t* mesh;
} ssc_lod_level_t;

typedef struct ssc_lod_chain {
    const ssc_lod_level_t* levels;
    uint32_t count;
} ssc_lod_chain_t;

typedef struct ssc_world_stats {
    uint32_t boxes_tested;
    uint32_t candidates; /* before exact per-mesh culling */
    uint32_t submitted;  /* includes off-screen shadow casters */
    uint32_t lod_nodes;  /* submitted with a non-base level */
} ssc_world_stats_t;

/* Build a median-split BVH. lods is NULL or one chain per source node;
 * zero-initialize chains for nodes without LOD. Chains can share levels.
 * The source scene, immutable LOD arrays and meshes are borrowed, not
 * copied or freed. Recreate the index after adding/removing/reordering nodes. */
ssc_world_t* ssc_world_create(const ssc_scene_t* source, const ssc_lod_chain_t* lods);
void ssc_world_destroy(ssc_world_t* world);

/* Call after changing transforms, mesh references/bounds or cast_shadow.
 * Reuses the partition and updates all bounds without allocating. Camera,
 * visibility, active flags and lighting changes do not require a refit. */
bool ssc_world_refit(ssc_world_t* world);

/* Replace an initialized, distinct output scene with source settings and
 * visible nodes in original draw order. Output borrows meshes/textures.
 * Reuses scratch space and grows out only as needed; not reentrant on the
 * same world. stats is optional. Returns false without replacing out on
 * invalid arguments, changed node count or allocation failure. */
bool ssc_world_collect(ssc_world_t* world, uint32_t width, uint32_t height,
                       ssc_scene_t* out, ssc_world_stats_t* stats);

typedef struct ssc_trs_key {
    float time_sec;
    sm_vec3_t position;
    sm_vec3_t rotation; /* unwrapped Euler radians, as in sm_m4_trs */
    sm_vec3_t scale;
} ssc_trs_key_t;

/* Linearly interpolate TRS channels of strictly time-ordered keys into
 * a node's world_matrix or a joint's local matrix. Clamp at endpoints or
 * loop over [first, last), including negative times. One key is constant. */
bool ssc_sample_trs(const ssc_trs_key_t* keys, uint32_t count, float time_sec,
                    bool loop, sm_mat4_t* out);

/* Parent-first hierarchy: parents[i] is -1 for roots or in [0, i).
 * world[i] = world[parent] * local[i]. local and world may be identical. */
bool ssc_joint_matrices(const int32_t* parents, const sm_mat4_t* local,
                        uint32_t count, sm_mat4_t* world);

typedef struct ssc_weights {
    uint16_t joint[4];
    float weight[4];
} ssc_weights_t;

/* CPU linear blend skinning. Output must already have vertex_count writable
 * vertices matching the unmodified bind pose. Supply joint_world * inverse_bind
 * matrices. Positive weights are normalized; zero total preserves the vertex.
 * Updates bounds and the mesh revision for both hardware and software caches. */
bool ssc_skin_mesh(ssc_mesh_t* output, const ssc_vertex_t* bind_pose,
                   const ssc_weights_t* weights, const sm_mat4_t* palette,
                   uint32_t joint_count);

#ifdef __cplusplus
}
#endif
#endif /* SOKOL_WORLD_H */
