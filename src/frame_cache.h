/* frame_cache.h — Backend-independent reuse of an unchanged frame.
 *
 * Comparison is exact (no hashes) and covers every scene input. Mesh and
 * texture contents are tracked by generation, as documented for
 * ssc_mesh_touch and ssc_texture_bind.
 *
 * A moving scene only compares its globals and the one node that changed
 * last time. Nodes are snapshotted once that probe stops changing, and
 * pixels are retained after another full match, so animation pays neither.
 */
#ifndef SOKOL_FRAME_CACHE_H
#define SOKOL_FRAME_CACHE_H

#include "sokol/sokol_scene.h"

typedef enum {
    SDESK_FRAME_RENDER, /* new or still changing */
    SDESK_FRAME_RETAIN, /* render, then pass the result to sdesk_frame_store */
    SDESK_FRAME_REUSE   /* cache->pixels and cache->stats are current */
} sdesk_frame_use_t;

typedef struct {
    ssc_node_t node;
    const void *vertices, *indices, *indices32, *texels;
    uint32_t vertex_count, index_count, mesh_generation;
    uint32_t tex_width, tex_height, tex_generation;
    bool drawn;
} sdesk_node_snap_t;

typedef struct {
    sdesk_node_snap_t* nodes;
    uint32_t*    pixels;
    size_t       pixel_cap;
    sdesk_frame_stats_t stats;
    /* Scene globals of the previous submission. */
    ssc_camera_t camera;
    ssc_light_t  lights[SSC_MAX_LIGHTS];
    sm_vec3_t    ambient[2];
    uint32_t     background[2];
    float        time_sec;
    ssc_antialias_t antialias;
    bool         show_grid, gpu_culling;
    uint32_t     width, height, node_count, node_cap;
    uint32_t     probe;      /* node that changed most recently */
    bool         timed;      /* time_sec affects the image */
    uint32_t     timed_node; /* a node that makes it so */
    bool         globals_valid, nodes_valid, pixels_valid;
} sdesk_frame_cache_t;

/* Classify the next submission and remember its inputs. */
sdesk_frame_use_t sdesk_frame_begin(sdesk_frame_cache_t* cache, const ssc_scene_t* scene,
                                    uint32_t width, uint32_t height);
/* Keep the finished frame. Allocation failure only disables reuse. */
void sdesk_frame_store(sdesk_frame_cache_t* cache, const uint32_t* pixels,
                       uint32_t stride_pixels, const sdesk_frame_stats_t* stats);
void sdesk_frame_invalidate(sdesk_frame_cache_t* cache);
void sdesk_frame_free(sdesk_frame_cache_t* cache);

#endif /* SOKOL_FRAME_CACHE_H */
