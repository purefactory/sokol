/* frame_cache.c — Exact comparison and retention of an unchanged frame. */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "frame_cache.h"

/* Compare runs of fields without reading structure padding. */
#define FIELD_RUN(type, first, last) \
    (offsetof(type, last) + sizeof(((type*)0)->last) - offsetof(type, first))
#define SAME_RUN(a, b, type, first, last) \
    (!memcmp(&(a)->first, &(b)->first, FIELD_RUN(type, first, last)))

_Static_assert(sizeof(ssc_camera_t) == 12 * sizeof(float), "camera has padding");
_Static_assert(FIELD_RUN(ssc_light_t, direction, intensity) == 7 * sizeof(float),
               "light run has padding");
_Static_assert(FIELD_RUN(ssc_material_t, albedo, opacity) == 10 * sizeof(float) + 8 * sizeof(bool),
               "material run has padding");
_Static_assert(FIELD_RUN(ssc_node_t, position, world_matrix) == 25 * sizeof(float),
               "transform run has padding");

static bool node_drawn(const ssc_node_t* n) {
    return n->active && n->visible && n->mesh;
}

static bool node_timed(const ssc_node_t* n) {
    ssc_shade_mode_t s = n->material.shade;
    return s == SSC_SHADE_HOLOGRAM || (s >= SSC_SHADE_GLOW && s != SSC_SHADE_CATCHER);
}

static void snap_node(sdesk_node_snap_t* s, const ssc_node_t* n) {
    s->drawn = node_drawn(n);
    if (!s->drawn) return;
    const ssc_mesh_t* m = n->mesh;
    const ssc_texture_t* t = n->material.texture;
    s->node = *n;
    s->vertices = m->vertices;
    s->indices = m->indices;
    s->indices32 = m->indices32;
    s->vertex_count = m->vertex_count;
    s->index_count = m->index_count;
    s->mesh_generation = m->generation;
    s->texels = t ? t->pixels : NULL;
    s->tex_width = t ? t->width : 0;
    s->tex_height = t ? t->height : 0;
    s->tex_generation = t ? t->generation : 0;
}

static bool same_node(const sdesk_node_snap_t* s, const ssc_node_t* n) {
    if (s->drawn != node_drawn(n)) return false;
    if (!s->drawn) return true;
    const ssc_node_t* p = &s->node;
    const ssc_mesh_t* m = n->mesh;
    const ssc_texture_t* t = n->material.texture;
    return p->mesh == m && p->use_custom_matrix == n->use_custom_matrix &&
           SAME_RUN(p, n, ssc_node_t, position, world_matrix) &&
           p->material.shade == n->material.shade && p->material.texture == t &&
           SAME_RUN(&p->material, &n->material, ssc_material_t, albedo, opacity) &&
           s->vertices == m->vertices && s->indices == m->indices && s->indices32 == m->indices32 &&
           s->vertex_count == m->vertex_count && s->index_count == m->index_count &&
           s->mesh_generation == m->generation &&
           (!t || (s->texels == t->pixels && s->tex_width == t->width &&
                   s->tex_height == t->height && s->tex_generation == t->generation));
}

static bool same_globals(const sdesk_frame_cache_t* c, const ssc_scene_t* s, uint32_t w, uint32_t h) {
    if (!c->globals_valid || c->width != w || c->height != h || c->node_count != s->node_count ||
        memcmp(&c->camera, &s->camera, sizeof(c->camera)) ||
        memcmp(&c->ambient[0], &s->ambient_sky, sizeof(c->ambient[0])) ||
        memcmp(&c->ambient[1], &s->ambient_ground, sizeof(c->ambient[1])) ||
        c->background[0] != s->bg_top_argb || c->background[1] != s->bg_bottom_argb ||
        c->antialias != s->antialias || c->show_grid != s->show_grid ||
        c->gpu_culling != s->gpu_culling) return false;
    for (unsigned i = 0; i < SSC_MAX_LIGHTS; ++i) {
        const ssc_light_t *a = &c->lights[i], *b = &s->lights[i];
        if (a->enabled != b->enabled ||
            (a->enabled && !SAME_RUN(a, b, ssc_light_t, direction, intensity))) return false;
    }
    return true;
}

static void snap_globals(sdesk_frame_cache_t* c, const ssc_scene_t* s, uint32_t w, uint32_t h) {
    c->camera = s->camera;
    memcpy(c->lights, s->lights, sizeof(c->lights));
    c->ambient[0] = s->ambient_sky;
    c->ambient[1] = s->ambient_ground;
    c->background[0] = s->bg_top_argb;
    c->background[1] = s->bg_bottom_argb;
    c->antialias = s->antialias;
    c->show_grid = s->show_grid;
    c->gpu_culling = s->gpu_culling;
    c->width = w;
    c->height = h;
    c->node_count = s->node_count;
    c->globals_valid = true;
}

static bool reserve_nodes(sdesk_frame_cache_t* c, uint32_t count) {
    if (count <= c->node_cap) return true;
    sdesk_node_snap_t* p = malloc((size_t)count * sizeof(*p));
    if (!p) return false;
    free(c->nodes);
    c->nodes = p;
    c->node_cap = count;
    return true;
}

sdesk_frame_use_t sdesk_frame_begin(sdesk_frame_cache_t* c, const ssc_scene_t* s,
                                    uint32_t w, uint32_t h) {
    const uint32_t count = s->node_count;
    bool same = same_globals(c, s, w, h);
    if (!same) snap_globals(c, s, w, h);
    /* Time matters only while an animated material is still drawn. */
    const bool tick = c->timed && c->timed_node < count &&
                      node_drawn(&s->nodes[c->timed_node]) && node_timed(&s->nodes[c->timed_node]) &&
                      memcmp(&c->time_sec, &s->time_sec, sizeof(float));
    c->time_sec = s->time_sec;
    same &= !tick;

    if (same && c->nodes_valid) {
        uint32_t i = 0;
        while (i < count && same_node(&c->nodes[i], &s->nodes[i])) ++i;
        if (i == count) return c->pixels_valid ? SDESK_FRAME_REUSE : SDESK_FRAME_RETAIN;
        c->probe = i;
        same = false;
    }
    c->pixels_valid = false;

    if (!reserve_nodes(c, count)) {
        sdesk_frame_invalidate(c);
        return SDESK_FRAME_RENDER;
    }
    if (c->probe >= count) c->probe = 0;
    if (same && (!count || same_node(&c->nodes[c->probe], &s->nodes[c->probe]))) {
        c->timed = false;
        for (uint32_t i = 0; i < count; ++i) {
            snap_node(&c->nodes[i], &s->nodes[i]);
            if (!c->timed && c->nodes[i].drawn && node_timed(&s->nodes[i])) {
                c->timed = true;
                c->timed_node = i;
            }
        }
        c->nodes_valid = true;
    } else {
        if (count) snap_node(&c->nodes[c->probe], &s->nodes[c->probe]);
        c->nodes_valid = false;
    }
    return SDESK_FRAME_RENDER;
}

void sdesk_frame_store(sdesk_frame_cache_t* c, const uint32_t* pixels,
                       uint32_t stride, const sdesk_frame_stats_t* stats) {
    size_t count = (size_t)c->width * c->height;
    if (!c->nodes_valid || !pixels) return;
    if (count > c->pixel_cap) {
        uint32_t* p = malloc(count * sizeof(*p));
        if (!p) return;
        free(c->pixels);
        c->pixels = p;
        c->pixel_cap = count;
    }
    for (uint32_t y = 0; y < c->height; ++y)
        memcpy(c->pixels + (size_t)y * c->width, pixels + (size_t)y * stride,
               c->width * sizeof(*pixels));
    c->stats = *stats;
    c->stats.triangles_reused = stats->triangles_submitted;
    c->stats.frame_reused = true;
    c->pixels_valid = true;
}

void sdesk_frame_invalidate(sdesk_frame_cache_t* c) {
    c->globals_valid = c->nodes_valid = c->pixels_valid = false;
}

void sdesk_frame_free(sdesk_frame_cache_t* c) {
    free(c->nodes);
    free(c->pixels);
    memset(c, 0, sizeof(*c));
}
