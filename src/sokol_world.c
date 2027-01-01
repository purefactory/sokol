#include "sokol/sokol_world.h"
#include "backends/backend_iface.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { LEAF_SIZE = 8 };

typedef struct {
    sm_vec3_t lo, hi;
} box_t;

/* Only needed during the initial partition. */
typedef struct {
    sm_vec3_t center;
    float key;
    uint16_t id;
} item_t;

struct ssc_world {
    const ssc_scene_t* source;
    const ssc_lod_chain_t* lods;
    uint32_t count;
    box_t* boxes;      /* root at 1, children at 2i and 2i+1 */
    uint16_t* order;   /* leaf ranges index this permutation */
    uint8_t* always;   /* shadow casters and unbounded models */
    uint8_t* marked;   /* candidate bits in source order */
};

static uint32_t mask_bytes(uint32_t count) {
    return (count + 7u) / 8u;
}

static void mark(uint8_t* mask, uint32_t id) {
    mask[id / 8] |= (uint8_t)(1u << (id % 8));
}

static sm_vec3_t model_center(const ssc_mesh_t* mesh, sm_mat4_t model) {
    sm_vec3_t p = sm_v3(0, 0, 0);
    if (mesh && mesh->bounds_valid)
        p = sm_v3_mul(sm_v3_add(mesh->bounds_min, mesh->bounds_max), 0.5f);
    return sm_m4_mul_point(model, p);
}

static box_t empty_box(void) {
    sm_vec3_t hi = sm_v3(FLT_MAX, FLT_MAX, FLT_MAX);
    return (box_t){hi, sm_v3_mul(hi, -1)};
}

static void include_point(box_t* b, sm_vec3_t p) {
    if (p.x < b->lo.x) b->lo.x = p.x;
    if (p.y < b->lo.y) b->lo.y = p.y;
    if (p.z < b->lo.z) b->lo.z = p.z;
    if (p.x > b->hi.x) b->hi.x = p.x;
    if (p.y > b->hi.y) b->hi.y = p.y;
    if (p.z > b->hi.z) b->hi.z = p.z;
}

static int compare_key(const void* a, const void* b) {
    const item_t *x = a, *y = b;
    return (x->key > y->key) - (x->key < y->key);
}

static void partition_items(item_t* items, uint32_t count) {
    box_t b = empty_box();
    for (uint32_t i = 0; i < count; ++i) include_point(&b, items[i].center);
    sm_vec3_t span = sm_v3_sub(b.hi, b.lo);
    bool x = span.x >= span.y && span.x >= span.z;
    for (uint32_t i = 0; i < count; ++i) {
        sm_vec3_t p = items[i].center;
        items[i].key = x ? p.x : (span.y >= span.z ? p.y : p.z);
    }
    qsort(items, count, sizeof(*items), compare_key);
}

static void include_model(ssc_world_t* w, box_t* box, uint32_t id) {
    const ssc_node_t* n = &w->source->nodes[id];
    if (!n->mesh) return;
    sm_mat4_t m = node_matrix(n);
    /* Projective matrices cannot use the affine world-space AABB shortcut. */
    if (n->material.cast_shadow || !n->mesh->bounds_valid ||
        m.m[3] || m.m[7] || m.m[11] || m.m[15] != 1.0f) {
        mark(w->always, id);
        return;
    }
    const ssc_lod_chain_t* chain = w->lods ? &w->lods[id] : NULL;
    if (chain) {
        for (uint32_t i = 0; i < chain->count; ++i) {
            const ssc_mesh_t* mesh = chain->levels[i].mesh;
            if (!mesh->bounds_valid) {
                mark(w->always, id);
                return;
            }
            expand_node_aabb(mesh, &m, &box->lo, &box->hi);
        }
    }
    expand_node_aabb(n->mesh, &m, &box->lo, &box->hi);
}

/* Refit follows exactly the same balanced ranges without sorting again. */
static void fit(ssc_world_t* w, uint32_t index, uint32_t first, uint32_t count,
                item_t* items) {
    box_t* box = &w->boxes[index];
    *box = empty_box();
    if (count <= LEAF_SIZE) {
        for (uint32_t i = first; i < first + count; ++i) {
            if (items) w->order[i] = items[i].id;
            include_model(w, box, w->order[i]);
        }
        return;
    }
    if (items) partition_items(items + first, count);
    uint32_t half = count / 2;
    fit(w, index * 2, first, half, items);
    fit(w, index * 2 + 1, first + half, count - half, items);
    for (uint32_t i = index * 2; i <= index * 2 + 1; ++i) {
        const box_t* child = &w->boxes[i];
        if (child->lo.x > child->hi.x) continue;
        include_point(box, child->lo);
        include_point(box, child->hi);
    }
}

void ssc_world_destroy(ssc_world_t* w) {
    if (!w) return;
    free(w->boxes);
    free(w->order);
    free(w->always);
    free(w->marked);
    free(w);
}

ssc_world_t* ssc_world_create(const ssc_scene_t* source, const ssc_lod_chain_t* lods) {
    if (!source || !source->nodes || source->node_count > source->node_capacity ||
        source->node_count > SSC_NODE_LIMIT) return NULL;
    uint32_t count = source->node_count;
    for (uint32_t i = 0; lods && i < count; ++i) {
        if (lods[i].count && !lods[i].levels) return NULL;
        float last = 0;
        for (uint32_t j = 0; j < lods[i].count; ++j) {
            const ssc_lod_level_t* level = &lods[i].levels[j];
            if (!level->mesh || !isfinite(level->min_distance) ||
                level->min_distance <= last) return NULL;
            last = level->min_distance;
        }
    }
    ssc_world_t* w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->source = source;
    w->lods = lods;
    w->count = count;
    if (!count) return w;

    uint32_t leaves = 1;
    while (leaves * LEAF_SIZE < count) leaves *= 2;
    w->boxes = malloc(2 * leaves * sizeof(*w->boxes));
    w->order = malloc(count * sizeof(*w->order));
    w->always = calloc(mask_bytes(count), 1);
    w->marked = malloc(mask_bytes(count));
    item_t* items = malloc(count * sizeof(*items));
    if (!w->boxes || !w->order || !w->always || !w->marked || !items) {
        free(items);
        ssc_world_destroy(w);
        return NULL;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const ssc_node_t* n = &source->nodes[i];
        items[i].id = (uint16_t)i;
        items[i].center = model_center(n->mesh, node_matrix(n));
    }
    fit(w, 1, 0, count, items);
    free(items);
    return w;
}

bool ssc_world_refit(ssc_world_t* w) {
    if (!w || !w->source->nodes || w->source->node_count != w->count) return false;
    if (w->count) {
        memset(w->always, 0, mask_bytes(w->count));
        fit(w, 1, 0, w->count, NULL);
    }
    return true;
}

static void visit(ssc_world_t* w, const sm_mat4_t* vp, uint32_t index,
                  uint32_t first, uint32_t count, ssc_world_stats_t* stats) {
    const box_t* b = &w->boxes[index];
    if (b->lo.x > b->hi.x) return;
    ++stats->boxes_tested;
    const ssc_mesh_t bounds = {
        .bounds_valid = true, .bounds_min = b->lo, .bounds_max = b->hi
    };
    if (node_frustum_culled(&bounds, vp)) return;
    if (count <= LEAF_SIZE) {
        for (uint32_t i = first; i < first + count; ++i) mark(w->marked, w->order[i]);
        return;
    }
    uint32_t half = count / 2;
    visit(w, vp, index * 2, first, half, stats);
    visit(w, vp, index * 2 + 1, first + half, count - half, stats);
}

static const ssc_mesh_t* select_mesh(const ssc_mesh_t* base, const ssc_lod_chain_t* chain,
                                     sm_mat4_t model, sm_vec3_t eye) {
    if (!chain || !chain->count) return base;
    sm_vec3_t delta = sm_v3_sub(model_center(base, model), eye);
    float distance_sq = sm_v3_dot(delta, delta);
    const ssc_mesh_t* mesh = base;
    for (uint32_t i = 0; i < chain->count; ++i) {
        float d = chain->levels[i].min_distance;
        if (distance_sq < d * d) break;
        mesh = chain->levels[i].mesh;
    }
    return mesh;
}

bool ssc_world_collect(ssc_world_t* w, uint32_t width, uint32_t height,
                       ssc_scene_t* out, ssc_world_stats_t* stats) {
    if (!w || !out || !out->nodes || !width || !height || out == w->source ||
        !w->source->nodes || w->source->node_count != w->count) return false;
    const ssc_scene_t* src = w->source;
    sm_mat4_t vp = scene_vp(&src->camera, width, height);
    ssc_world_stats_t s = {0};
    uint32_t bytes = mask_bytes(w->count);
    if (bytes) {
        memcpy(w->marked, w->always, bytes);
        visit(w, &vp, 1, 0, w->count, &s);
        for (uint32_t i = 0; i < bytes; ++i) {
            for (unsigned bits = w->marked[i]; bits; bits &= bits - 1) ++s.candidates;
        }
        if (s.candidates > out->node_capacity && !ssc_scene_reserve(out, s.candidates))
            return false;
    }

    /* Copy render state explicitly: scene storage stays with its owner. */
    out->camera = src->camera;
    memcpy(out->lights, src->lights, sizeof(out->lights));
    out->ambient_sky = src->ambient_sky;
    out->ambient_ground = src->ambient_ground;
    out->bg_top_argb = src->bg_top_argb;
    out->bg_bottom_argb = src->bg_bottom_argb;
    out->show_grid = src->show_grid;
    out->antialias = src->antialias;
    out->gpu_culling = src->gpu_culling;
    out->time_sec = src->time_sec;
    for (uint32_t i = 0; i < bytes; ++i) {
        /* Scan set bits in ascending order, regardless of BVH traversal. */
        for (unsigned bits = w->marked[i], id = i * 8; bits; bits >>= 1, ++id) {
            if (!(bits & 1)) continue;
            const ssc_node_t* n = &src->nodes[id];
            if (!n->active || !n->visible || !n->mesh) continue;
            sm_mat4_t model = node_matrix(n);
            const ssc_mesh_t* mesh = select_mesh(n->mesh, w->lods ? &w->lods[id] : NULL,
                                                 model, src->camera.position);
            if (!n->material.cast_shadow) {
                sm_mat4_t mvp = sm_m4_mul(vp, model);
                if (node_frustum_culled(mesh, &mvp)) continue;
            }
            ssc_node_t* result = &out->nodes[s.submitted++];
            *result = *n;
            result->mesh = mesh;
            if (mesh != n->mesh) ++s.lod_nodes;
        }
    }
    out->node_count = s.submitted;
    if (stats) *stats = s;
    return true;
}

static sm_vec3_t lerp(sm_vec3_t a, sm_vec3_t b, float t) {
    return sm_v3_add(a, sm_v3_mul(sm_v3_sub(b, a), t));
}

bool ssc_sample_trs(const ssc_trs_key_t* keys, uint32_t count, float time_sec,
                    bool loop, sm_mat4_t* out) {
    if (!keys || !count || !isfinite(time_sec) || !out) return false;
    uint32_t lo = 0, hi = count - 1;
    float first = keys[lo].time_sec, last = keys[hi].time_sec;
    if (!isfinite(first) || !isfinite(last) || (count > 1 && last <= first)) return false;
    if (loop && count > 1) {
        float offset = fmodf(time_sec - first, last - first);
        time_sec = (offset < 0 ? last : first) + offset;
    }
    if (count == 1 || time_sec <= first || time_sec >= last) {
        const ssc_trs_key_t* k = &keys[time_sec <= first ? lo : hi];
        *out = sm_m4_trs(k->position, k->rotation, k->scale);
        return true;
    }
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (keys[mid].time_sec <= time_sec) lo = mid;
        else hi = mid;
    }
    const ssc_trs_key_t *a = &keys[lo], *b = &keys[hi];
    float t = (time_sec - a->time_sec) / (b->time_sec - a->time_sec);
    *out = sm_m4_trs(lerp(a->position, b->position, t),
                     lerp(a->rotation, b->rotation, t),
                     lerp(a->scale, b->scale, t));
    return true;
}

bool ssc_joint_matrices(const int32_t* parents, const sm_mat4_t* local,
                        uint32_t count, sm_mat4_t* world) {
    if (!parents || !local || !world) return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (parents[i] < -1 || (parents[i] >= 0 && (uint32_t)parents[i] >= i)) return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        int32_t p = parents[i];
        world[i] = p < 0 ? local[i] : sm_m4_mul(world[p], local[i]);
    }
    return true;
}

bool ssc_skin_mesh(ssc_mesh_t* output, const ssc_vertex_t* bind_pose,
                   const ssc_weights_t* weights, const sm_mat4_t* palette,
                   uint32_t joint_count) {
    if (!output || !bind_pose || !weights || !palette || !joint_count ||
        !output->vertices || output->vertices == bind_pose) return false;
    /* Reject malformed animations without partially updating a live mesh. */
    for (uint32_t i = 0; i < output->vertex_count; ++i) {
        float total = 0;
        for (unsigned k = 0; k < 4; ++k) {
            float w = weights[i].weight[k];
            if (w < 0 || (w > 0 && weights[i].joint[k] >= joint_count)) return false;
            total += w;
        }
        if (!isfinite(total)) return false;
    }
    for (uint32_t i = 0; i < output->vertex_count; ++i) {
        ssc_vertex_t* v = &output->vertices[i];
        *v = bind_pose[i];
        sm_mat4_t m = {0};
        float total = 0;
        for (unsigned k = 0; k < 4; ++k) {
            float w = weights[i].weight[k];
            if (w == 0) continue;
            const sm_mat4_t* joint = &palette[weights[i].joint[k]];
            for (int j = 0; j < 16; ++j) m.m[j] += joint->m[j] * w;
            total += w;
        }
        if (total == 0) continue;
        for (int j = 0; j < 16; ++j) m.m[j] /= total;
        v->pos = sm_m4_mul_point(m, v->pos);
        /* Inverse-transpose up to normalization, including reflected joints. */
        sm_vec3_t x = sm_v3(m.m[0], m.m[1], m.m[2]);
        sm_vec3_t y = sm_v3(m.m[4], m.m[5], m.m[6]);
        sm_vec3_t z = sm_v3(m.m[8], m.m[9], m.m[10]);
        sm_vec3_t nx = sm_v3_cross(y, z);
        sm_vec3_t n = sm_v3_add(sm_v3_mul(nx, v->normal.x),
            sm_v3_add(sm_v3_mul(sm_v3_cross(z,x), v->normal.y),
                      sm_v3_mul(sm_v3_cross(x,y), v->normal.z)));
        if (sm_v3_dot(n,n) > 0) v->normal = sm_v3_norm(sm_v3_dot(nx,x) < 0 ? sm_v3_mul(n,-1) : n);
    }
    ssc_mesh_touch(output);
    return true;
}
