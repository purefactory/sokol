/* backend_sw_neon.c — High-speed multi-core AArch64 NEON + portable C11
 * Z-buffered PBR/Lambert software rasterizer backend for libsokol.
 *
 * Key optimizations (generic across all Three.js Core & Sokol scenes):
 *   1. Persistent worker pool sized to the CPU (at most 8 threads) with
 *      horizontal strip-binned rasterization and dynamic work-stealing.
 *   2. Exact 28.4 subpixel integer edge equations (top-left tie-breaker) +
 *      4-wide AArch64 NEON inside/Z-test fast paths + convex scanline early exit.
 *   3. Cached per-mesh local AABBs for view-frustum culling & 8-corner shadow
 *      bounds, plus automatic static shadow-map caching across frames.
 *   4. 4096-entry L1-resident linear-to-sRGB LUT (eliminates 9 sqrtf/pixel).
 *   5. Parallel NEON edge detection, color blending & 2x2 SSAA resolve.
 *   6. Retained opaque receivers with tile-based shadow invalidation.
 *   7. Geometry in blocks: cull first, then light only the vertices of the
 *      surviving triangles, four at a time. Vertices and triangles keep
 *      {x,y,z,1/w} and {r,g,b,z} together, so setup and stepping are vectors.
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

#if defined(DESK_OS_EWOKOS)
#include <ewoksys/semaphore.h>
#endif

#include "backends/backend_iface.h"

#ifdef SDESK_SHADOW_SIZE
#define SHADOW_SIZE       SDESK_SHADOW_SIZE
#else
#define SHADOW_SIZE       512
#endif
/* Per-triangle steps with several callers. */
#define SW_HOT static inline __attribute__((always_inline))

#define SW_MAX_THREADS    8
#define SW_WORKERS        (SW_MAX_THREADS - 1)
#define SW_MAX_STRIPS     32
#define SW_CACHE_SLOTS    32u
#define SW_CACHE_TRIS     131072u
#define SW_FACE_BLOCK     256u /* triangles culled, shaded and emitted together */
#ifdef SDESK_NATIVE_CPU
/* Keep workers hot across back-to-back stages (~20-80 us on Cortex-A53) to
 * avoid kernel semaphore syscalls & global klock contention mid-frame. */
#define SW_SPIN_WORKERS   4096
#define SW_SPIN_MAIN      16384
#else
#define SW_SPIN_WORKERS   512
#define SW_SPIN_MAIN      2048
#endif

/* ---- Portable counting semaphore & CPU relax ----------------------------- */

static inline void sw_cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
#endif
}

typedef struct sw_sem {
#if defined(DESK_OS_EWOKOS)
    int32_t         sem_id;
#else
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    uint32_t        count;
#endif
    bool            valid;
} sw_sem_t;

static bool sw_sem_init(sw_sem_t* s) {
    memset(s, 0, sizeof(*s));
#if defined(DESK_OS_EWOKOS)
    s->sem_id = semaphore_alloc_count(0);
    if (s->sem_id <= 0) return false;
#else
    if (pthread_mutex_init(&s->mu, NULL) != 0) return false;
    if (pthread_cond_init(&s->cv, NULL) != 0) {
        pthread_mutex_destroy(&s->mu);
        return false;
    }
    s->count = 0u;
#endif
    s->valid = true;
    return true;
}

static void sw_sem_destroy(sw_sem_t* s) {
    if (!s || !s->valid) return;
#if !defined(DESK_OS_EWOKOS)
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
#endif
    s->valid = false;
}

static void sw_sem_wait(sw_sem_t* s) {
#if defined(DESK_OS_EWOKOS)
    while (semaphore_enter(s->sem_id) != SEM_RES_ACQUIRED) {}
#else
    pthread_mutex_lock(&s->mu);
    while (s->count == 0u) {
        pthread_cond_wait(&s->cv, &s->mu);
    }
    s->count--;
    pthread_mutex_unlock(&s->mu);
#endif
}

static void sw_sem_post(sw_sem_t* s) {
#if defined(DESK_OS_EWOKOS)
    semaphore_quit(s->sem_id);
#else
    pthread_mutex_lock(&s->mu);
    s->count++;
    pthread_cond_signal(&s->cv);
    pthread_mutex_unlock(&s->mu);
#endif
}

/* ---- Linear-to-sRGB 4096-entry L1 LUT ------------------------------------ */

static uint8_t  g_srgb_lut[4097];
static uint32_t g_srgb_lut_ready = 0u;

static void sw_init_srgb_lut(void) {
    if (__atomic_load_n(&g_srgb_lut_ready, __ATOMIC_ACQUIRE) == 2u) return;
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(&g_srgb_lut_ready, &expected, 1u, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (int i = 0; i <= 4096; ++i) {
            float x = (float)i * (1.0f / 4096.0f);
            float s = (x < 0.0031308f) ? (x * 12.92f)
                                       : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
            int v = (int)(s * 255.0f + 0.5f);
            if (v < 0) v = 0; else if (v > 255) v = 255;
            g_srgb_lut[i] = (uint8_t)v;
        }
        __atomic_store_n(&g_srgb_lut_ready, 2u, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_srgb_lut_ready, __ATOMIC_ACQUIRE) != 2u) {
            sw_cpu_relax();
        }
    }
}

static inline float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

static inline uint32_t srgb_u8(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 1.0f) return 255u;
    return g_srgb_lut[(uint32_t)(x * 4096.0f + 0.5f)];
}

static inline uint32_t lin_u8(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 1.0f) return 255u;
    return (uint32_t)(x * 255.0f + 0.5f);
}

static inline uint32_t pack_argb_linear(float r, float g, float b) {
    return 0xFF000000u | (srgb_u8(r) << 16) | (srgb_u8(g) << 8) | srgb_u8(b);
}

static inline uint32_t pack_argb(float r, float g, float b) {
    return 0xFF000000u | (lin_u8(r) << 16) | (lin_u8(g) << 8) | lin_u8(b);
}

/* ---- Core data types ----------------------------------------------------- */

typedef struct sw_pvert {
    float pos[4];    /* screen x, y, depth, 1/w; 1/w is zero in front of the near limit */
    float col[4];    /* r, g, b, depth */
    float shadow[4]; /* shadow map u, v, depth */
    float local[4];
    float world[4];
} sw_pvert_t;

/* Visible triangle between the cull and emit steps of one block. */
typedef struct {
    uint32_t v[3], index;
    int16_t  x0, y0, x1, y1;
    int32_t  area_bits; /* signed area as IEEE-754 bits */
    bool     fits_i32;
} sw_face_t;

typedef struct {
    sw_face_t faces[SW_FACE_BLOCK];
    uint32_t  lit[3u * SW_FACE_BLOCK];
} sw_block_t;

_Static_assert(SSC_NODE_LIMIT <= UINT16_MAX, "software node indices must fit in 16 bits");

typedef struct {
    uint16_t ni;
    uint8_t  cache_slot; /* one-based, zero = transient */
} sw_node_ref_t;

typedef struct {
    uint64_t  sig;
    sm_mat4_t model;
    uint16_t  ni;
    bool      is_static;
} sw_caster_t;

#define SW_LIGHT_TILE 8u
#define SW_LIGHT_COLS (SHADOW_SIZE / SW_LIGHT_TILE)
#define SW_LIGHT_TILES (SW_LIGHT_COLS * SW_LIGHT_COLS)
_Static_assert(SW_LIGHT_TILE == 8 && SHADOW_SIZE % SW_LIGHT_TILE == 0,
               "shadow tile comparison loads two vectors per row");

typedef struct sw_shadow {
    sm_vec3_t x, y, z, origin;
    float     scale, bias;
    sm_mat4_t projection;
    float     depth[SHADOW_SIZE * SHADOW_SIZE];
    float     static_depth[SHADOW_SIZE * SHADOW_SIZE];
    uint64_t  static_key;
    uint64_t  gen;
    uint32_t  prev_dy0, prev_dy1; /* inclusive row range touched by dynamic casters last frame */
    uint32_t  dirty_y0, dirty_y1; /* inclusive row range potentially changed since last frame */
    bool      static_valid;
    sw_caster_t* casters;
    uint32_t  caster_cap, prev_count;
} sw_shadow_t;

typedef struct sw_sh_tri {
    int32_t ax, ay, bx, by, cx, cy;
    float   za, zb, zc;
    int16_t x0, y0, x1, y1;
} sw_sh_tri_t;

/* Compact pre-culled triangle stored in per-worker pools for strip binning. */
enum {
    SW_TF_FLAT_CONST     = 1u << 0,
    SW_TF_AFFINE         = 1u << 1,
    SW_TF_RECEIVE_SHADOW = 1u << 2,
    SW_TF_HAS_EFFECT     = 1u << 3,
    SW_TF_LINEAR_RGB     = 1u << 4,
    SW_TF_BLEND          = 1u << 5,
    SW_TF_ADDITIVE       = 1u << 6,
    SW_TF_CATCHER        = 1u << 7,
    SW_TF_HOLOGRAM       = 1u << 8,
    SW_TF_INT32_EDGE     = 1u << 9,
    SW_TF_SWAP_BC        = 1u << 10,
    SW_TF_WIDE           = 1u << 11, /* plain lit triangle, drawn in groups of four */
};

#ifndef SW_WIDE_MIN
#define SW_WIDE_MIN 12 /* narrower triangles are cheaper pixel by pixel */
#endif

typedef struct sw_tri {
    float    pos[3][4];
    float    col[3][4];
    float    shadow[3][4]; /* written only when shadows are received */
    float    local[3][4];  /* written only for effects */
    union {
        uint32_t flat_argb;
        uint32_t tex_first; /* source index offset; leaves local coordinates for effects */
    };
    uint16_t node_idx;
    uint16_t flags;
    int16_t  x0, y0, x1, y1;
} sw_tri_t;

typedef struct sw_bin {
    uint32_t* items;
    uint32_t  count;
    uint32_t  cap;
} sw_bin_t;

typedef struct sw_worker {
    sw_pvert_t*  pverts;
    uint8_t*     marks;  /* vertex already queued for lighting */
    sw_block_t*  block;
    uint32_t     pverts_cap;
    sw_tri_t*    tris;
    uint32_t     tri_count;
    uint32_t     tri_cap;
    sw_sh_tri_t* sh_tris;
    uint32_t     sh_tri_count;
    uint32_t     sh_tri_cap;
    sw_bin_t     bins[SW_MAX_STRIPS];
    const sw_tri_t** sort_in;
    const sw_tri_t** sort_out;
    float*       sort_z;
    uint8_t*     sort_bkt;
    uint32_t     sort_cap;
    uint32_t     draw_calls;
    uint32_t     verts_submitted;
    uint32_t     tris_submitted;
    uint32_t     tris_rendered;
} sw_worker_t;

typedef struct sw_cached_draw {
    sw_worker_t draw; /* retained triangles and strip lists, no vertex scratch */
    uint64_t key;
    bool valid;
} sw_cached_draw_t;

/* Retain unshadowed lighting alongside resolved pixels. A moving caster
 * only invalidates the pixels whose shadow footprint changed. */
typedef struct {
    float sx, sy, sz;
    float r, g, b;
    uint32_t next;
} sw_receiver_t;

typedef struct {
    float previous[SHADOW_SIZE * SHADOW_SIZE];
    uint64_t last_gen;
    uint32_t head[SW_MAX_STRIPS][SW_LIGHT_TILES];
    bool dirty[SW_LIGHT_TILES];
} sw_light_tiles_t;

#define SW_LAYER_BUDGET (42u * 1024u * 1024u)
#define SW_LAYER_PIXEL_BYTES (sizeof(float) + sizeof(uint32_t) + sizeof(sw_receiver_t))
_Static_assert(sizeof(sw_light_tiles_t) < SW_LAYER_BUDGET, "shadow index exceeds layer budget");
#define SW_LAYER_MAX_PIXELS ((SW_LAYER_BUDGET - sizeof(sw_light_tiles_t)) / SW_LAYER_PIXEL_BYTES)

typedef struct {
    sw_light_tiles_t* tiles;
    float* depth;
    uint32_t* color;
    sw_receiver_t* pixels;
    uint64_t key;
    uint32_t capacity;
    bool valid;
} sw_layer_t;

typedef struct sw_norm_light {
    bool      enabled;
    sm_vec3_t dir;
    sm_vec3_t col_int;
    sm_vec3_t color;
    float     intensity;
    v4f       vdir[3], vcol[3]; /* broadcast copies of dir and col_int */
} sw_norm_light_t;

typedef void (*sw_job_fn)(int tid, int nthreads, void* ctx);

typedef struct sw_state sw_state_t;

typedef struct sw_worker_arg {
    sw_state_t* st;
    int         slot;
} sw_worker_arg_t;

struct sw_state {
    uint32_t       width;
    uint32_t       height;
    float*         zbuf;
    uint32_t       zbuf_cap;
    sw_shadow_t*   shadow;
    uint32_t*      samples;
    uint32_t       sample_cap;

    /* Per-worker opaque pools + ordered transparent pool. */
    sw_worker_t    workers[SW_MAX_THREADS];
    sw_cached_draw_t cache[SW_CACHE_SLOTS];
    sw_layer_t     layer;
    sw_node_ref_t* refs; /* opaque, blend, wire ranges */
    uint32_t       ref_cap;
    sw_tri_t*      blend_tris;
    uint32_t       blend_tri_count;
    uint32_t       blend_tri_cap;
    sw_bin_t       blend_bins[SW_MAX_STRIPS];

    /* Persistent pthread pool (main thread = slot 0). */
    bool            pool_ready;
    bool            pool_shutdown;
    int             nthreads;
    pthread_t       threads[SW_WORKERS];
    sw_worker_arg_t thread_args[SW_WORKERS];
    sw_sem_t        work_sem[SW_MAX_THREADS];
    sw_sem_t        done_sem;
    uint32_t        slot_epoch[SW_MAX_THREADS];
    int32_t         slot_sleeping[SW_MAX_THREADS];
    int32_t         remaining;
    int32_t         done_sleeping;
    sw_job_fn       job_fn;
    void*           job_ctx;
};

/* ---- Worker pool implementation ------------------------------------------ */

static void* sw_worker_main(void* arg) {
    sw_worker_arg_t* wa = (sw_worker_arg_t*)arg;
    sw_state_t* st = wa->st;
    int slot = wa->slot;
    sw_sem_t* my_sem = &st->work_sem[slot];
    uint32_t seen_ep = 0u;

    for (;;) {
        uint32_t cur_ep = __atomic_load_n(&st->slot_epoch[slot], __ATOMIC_ACQUIRE);
        if (cur_ep == seen_ep) {
            for (int iter = 0; iter < SW_SPIN_WORKERS; ++iter) {
                cur_ep = __atomic_load_n(&st->slot_epoch[slot], __ATOMIC_ACQUIRE);
                if (cur_ep != seen_ep) break;
                sw_cpu_relax();
            }
            while ((cur_ep = __atomic_load_n(&st->slot_epoch[slot], __ATOMIC_ACQUIRE)) == seen_ep) {
                __atomic_store_n(&st->slot_sleeping[slot], 1, __ATOMIC_SEQ_CST);
                cur_ep = __atomic_load_n(&st->slot_epoch[slot], __ATOMIC_SEQ_CST);
                if (cur_ep != seen_ep) {
                    __atomic_store_n(&st->slot_sleeping[slot], 0, __ATOMIC_SEQ_CST);
                    break;
                }
                sw_sem_wait(my_sem);
                __atomic_store_n(&st->slot_sleeping[slot], 0, __ATOMIC_SEQ_CST);
            }
        }
        seen_ep = cur_ep;

        if (__atomic_load_n(&st->pool_shutdown, __ATOMIC_ACQUIRE)) {
            break;
        }

        sw_job_fn fn = st->job_fn;
        void* ctx = st->job_ctx;
        if (fn) {
            fn(slot, st->nthreads, ctx);
        }

        if (__atomic_sub_fetch(&st->remaining, 1, __ATOMIC_SEQ_CST) == 0) {
            if (__atomic_load_n(&st->done_sleeping, __ATOMIC_SEQ_CST) != 0) {
                sw_sem_post(&st->done_sem);
            }
        }
    }
    return NULL;
}

/* Use every core of a small device. On larger ones leave room for the
 * compositor and application. SDESK_THREADS overrides the choice. */
static int sw_thread_count(void) {
    const char* env = getenv("SDESK_THREADS");
    long n = env ? atol(env) : 0;
    if (n <= 0) {
        n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n <= 0) n = 4;
        if (n > 4) n = 4 + (n - 4) / 2;
#ifdef SDESK_SW_DEFAULT_THREADS
        if (n > SDESK_SW_DEFAULT_THREADS) n = SDESK_SW_DEFAULT_THREADS;
#endif
    }
    return n > SW_MAX_THREADS ? SW_MAX_THREADS : (int)n;
}

static void sw_pool_init(sw_state_t* st) {
    if (st->pool_ready) return;
    st->nthreads = 1;
    const int want = sw_thread_count() - 1;
    if (want <= 0) return;
    if (!sw_sem_init(&st->done_sem)) return;

    int created = 0;
    for (int i = 0; i < want; ++i) {
        int slot = i + 1;
        if (!sw_sem_init(&st->work_sem[slot])) break;
        st->thread_args[i].st = st;
        st->thread_args[i].slot = slot;
        if (pthread_create(&st->threads[i], NULL, sw_worker_main, &st->thread_args[i]) == 0) {
            created++;
        } else {
            sw_sem_destroy(&st->work_sem[slot]);
            break;
        }
    }
    if (created > 0) {
        st->nthreads = created + 1;
        st->pool_ready = true;
    } else {
        sw_sem_destroy(&st->done_sem);
    }
}

static void sw_pool_destroy(sw_state_t* st) {
    if (!st->pool_ready) return;
    int workers = st->nthreads - 1;
    __atomic_store_n(&st->pool_shutdown, true, __ATOMIC_RELEASE);
    for (int i = 0; i < workers; ++i) {
        int slot = i + 1;
        __atomic_add_fetch(&st->slot_epoch[slot], 1u, __ATOMIC_SEQ_CST);
        sw_sem_post(&st->work_sem[slot]);
    }
    for (int i = 0; i < workers; ++i) {
        pthread_join(st->threads[i], NULL);
        sw_sem_destroy(&st->work_sem[i + 1]);
    }
    sw_sem_destroy(&st->done_sem);
    st->pool_ready = false;
    st->nthreads = 1;
}

static void sw_parallel_run(sw_state_t* st, sw_job_fn fn, void* ctx) {
    if (!st->pool_ready || st->nthreads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    int workers = st->nthreads - 1;
    st->job_fn = fn;
    st->job_ctx = ctx;
    __atomic_store_n(&st->remaining, workers, __ATOMIC_RELEASE);

    for (int slot = 1; slot <= workers; ++slot) {
        __atomic_add_fetch(&st->slot_epoch[slot], 1u, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&st->slot_sleeping[slot], __ATOMIC_SEQ_CST) != 0) {
            sw_sem_post(&st->work_sem[slot]);
        }
    }

    fn(0, st->nthreads, ctx);

    if (__atomic_load_n(&st->remaining, __ATOMIC_ACQUIRE) > 0) {
        for (int iter = 0; iter < SW_SPIN_MAIN; ++iter) {
            if (__atomic_load_n(&st->remaining, __ATOMIC_ACQUIRE) == 0) break;
            sw_cpu_relax();
        }
        while (__atomic_load_n(&st->remaining, __ATOMIC_ACQUIRE) > 0) {
            __atomic_store_n(&st->done_sleeping, 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&st->remaining, __ATOMIC_SEQ_CST) == 0) {
                __atomic_store_n(&st->done_sleeping, 0, __ATOMIC_SEQ_CST);
                break;
            }
            sw_sem_wait(&st->done_sem);
            __atomic_store_n(&st->done_sleeping, 0, __ATOMIC_SEQ_CST);
        }
    }
}

/* ---- Buffer helpers ------------------------------------------------------ */

static inline void fill_u32_span(uint32_t* dst, uint32_t count, uint32_t val) {
    uint32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32x4_t v = vdupq_n_u32(val);
    for (; i + 4u <= count; i += 4u) {
        vst1q_u32(dst + i, v);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = val;
    }
}

static inline void fill_f32_span(float* dst, uint32_t count, float val) {
    uint32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t v = vdupq_n_f32(val);
    for (; i + 4u <= count; i += 4u) {
        vst1q_f32(dst + i, v);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = val;
    }
}

/* Counts are bounded by SSC_NODE_LIMIT; the shadow table also needs a power of two. */
static uint32_t sw_node_capacity(uint32_t count) {
    uint32_t cap = 16u;
    while (cap < count) cap *= 2u;
    return cap;
}

static bool sw_ensure_pverts(sw_worker_t* wk, uint32_t verts) {
    if (verts <= wk->pverts_cap) return true;
    uint32_t cap = verts < 512u ? 512u : verts;
    if ((uint64_t)cap * sizeof(sw_pvert_t) > SIZE_MAX) return false;
    if (!wk->block && !(wk->block = malloc(sizeof(*wk->block)))) return false;
    sw_pvert_t* np = (sw_pvert_t*)realloc(wk->pverts, (size_t)cap * sizeof(sw_pvert_t));
    if (!np) return false;
    wk->pverts = np;
    uint8_t* marks = (uint8_t*)realloc(wk->marks, cap);
    if (!marks) return false;
    wk->marks = marks;
    wk->pverts_cap = cap;
    return true;
}

static inline sw_tri_t* sw_push_tri_slot(sw_tri_t** arr, uint32_t* count, uint32_t* cap) {
    if (*count >= *cap) {
        uint32_t next = *cap ? (*cap * 2u) : 256u;
        if (!next || (uint64_t)next * sizeof(sw_tri_t) > SIZE_MAX) return NULL;
        sw_tri_t* n = (sw_tri_t*)realloc(*arr, (size_t)next * sizeof(sw_tri_t));
        if (!n) return NULL;
        *arr = n;
        *cap = next;
    }
    return &(*arr)[(*count)++];
}

static inline sw_sh_tri_t* sw_push_sh_tri_slot(sw_sh_tri_t** arr, uint32_t* count, uint32_t* cap) {
    if (*count >= *cap) {
        uint32_t next = *cap ? (*cap * 2u) : 256u;
        if (!next || (uint64_t)next * sizeof(sw_sh_tri_t) > SIZE_MAX) return NULL;
        sw_sh_tri_t* n = (sw_sh_tri_t*)realloc(*arr, (size_t)next * sizeof(sw_sh_tri_t));
        if (!n) return NULL;
        *arr = n;
        *cap = next;
    }
    return &(*arr)[(*count)++];
}

static inline bool sw_bin_push(sw_bin_t* bin, uint32_t idx) {
    if (bin->count >= bin->cap) {
        uint32_t next = bin->cap ? (bin->cap * 2u) : 32u;
        if (!next || (uint64_t)next * sizeof(uint32_t) > SIZE_MAX) return false;
        uint32_t* n = (uint32_t*)realloc(bin->items, (size_t)next * sizeof(uint32_t));
        if (!n) return false;
        bin->items = n;
        bin->cap = next;
    }
    bin->items[bin->count++] = idx;
    return true;
}

static bool sw_ensure_buffers(sw_state_t* st, uint32_t w, uint32_t h) {
    if ((uint64_t)w * h > UINT32_MAX || (uint64_t)w * h > SIZE_MAX / sizeof(float)) return false;
    uint32_t pixels = w * h;
    if (pixels > st->zbuf_cap) {
        float* nb = (float*)realloc(st->zbuf, (size_t)pixels * sizeof(float));
        if (!nb) return false;
        st->zbuf = nb;
        st->zbuf_cap = pixels;
    }
    st->width = w;
    st->height = h;
    return true;
}

/* ---- Parallel background & Z clear --------------------------------------- */

typedef struct sw_clear_ctx {
    uint32_t* fb;
    float*    zbuf;
    uint32_t  w, h;
    uint32_t  top_argb, bot_argb;
    bool      show_grid;
} sw_clear_ctx_t;

static void sw_clear_strip(const sw_clear_ctx_t* c, uint32_t y0, uint32_t y1) {
    fill_f32_span(c->zbuf + (size_t)y0 * c->w, (y1 - y0) * c->w, 1e9f);

    if (c->top_argb == c->bot_argb && !c->show_grid) {
        uint32_t col = 0xFF000000u | (c->top_argb & 0x00FFFFFFu);
        fill_u32_span(c->fb + (size_t)y0 * c->w, (y1 - y0) * c->w, col);
        return;
    }

    int tr = (int)((c->top_argb >> 16) & 0xFFu);
    int tg = (int)((c->top_argb >> 8)  & 0xFFu);
    int tb = (int)( c->top_argb        & 0xFFu);
    int br = (int)((c->bot_argb >> 16) & 0xFFu);
    int bg = (int)((c->bot_argb >> 8)  & 0xFFu);
    int bb = (int)( c->bot_argb        & 0xFFu);
    uint32_t denom = c->h > 1u ? (c->h - 1u) : 1u;

    for (uint32_t y = y0; y < y1; ++y) {
        uint32_t r = (uint32_t)(tr + ((br - tr) * (int)y) / (int)denom);
        uint32_t g = (uint32_t)(tg + ((bg - tg) * (int)y) / (int)denom);
        uint32_t b = (uint32_t)(tb + ((bb - tb) * (int)y) / (int)denom);
        uint32_t row_col = 0xFF000000u | (r << 16) | (g << 8) | b;
        uint32_t* row = c->fb + (size_t)y * c->w;
        fill_u32_span(row, c->w, row_col);
        if (c->show_grid && (y % 32u == 0u)) {
            uint32_t gcol = 0xFF000000u | ((r + 10u) << 16) | ((g + 12u) << 8) | (b + 16u);
            for (uint32_t x = 0; x < c->w; x += 2u) {
                row[x] = gcol;
            }
        }
    }
}

static void sw_draw_line(uint32_t* fb, uint32_t w, uint32_t h,
                         const sw_pvert_t* a, const sw_pvert_t* b,
                         const ssc_material_t* mat, sm_vec3_t rgb) {
    int x0 = (int16_t)a->pos[0], y0 = (int16_t)a->pos[1];
    int x1 = (int16_t)b->pos[0], y1 = (int16_t)b->pos[1];
    uint32_t col = pack_argb(rgb.x, rgb.y, rgb.z);
    int dx = abs(x1 - x0);
    int sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0);
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int span = dx > -dy ? dx : -dy;
    int steps = dx - dy + 1;
    if (steps > (int)(w + h) * 2) steps = (int)(w + h) * 2;
    for (int i = 0; i < steps; ++i) {
        if ((uint32_t)x0 < w && (uint32_t)y0 < h) {
            if (mat->texture) {
                float wa = (float)(span ? span - i : 1) * a->pos[3];
                float wb = (float)i * b->pos[3];
                float inv = 1.0f / (wa + wb);
                sm_vec3_t c = ssc_texture_sample(mat->texture,
                    (wa * a->local[0] + wb * b->local[0]) * inv,
                    (wa * a->local[1] + wb * b->local[1]) * inv);
                c.x *= rgb.x; c.y *= rgb.y; c.z *= rgb.z;
                col = mat->linear_rgb ? pack_argb_linear(c.x, c.y, c.z) : pack_argb(c.x, c.y, c.z);
            }
            fb[(size_t)y0 * w + (uint32_t)x0] = col;
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

/* ---- Vertex lighting & procedural UV shaders ----------------------------- */

static void sw_shade_vertex(const ssc_scene_t* scene, const sw_norm_light_t* lights,
                            const ssc_material_t* mat,
                            const ssc_vertex_t* v, sm_vec3_t world_pos,
                            sm_vec3_t world_nrm, sm_vec3_t cam_pos,
                            float* out_r, float* out_g, float* out_b) {
    float br = mat->use_vertex_color ? (v->r * mat->albedo.x) : mat->albedo.x;
    float bg = mat->use_vertex_color ? (v->g * mat->albedo.y) : mat->albedo.y;
    float bb = mat->use_vertex_color ? (v->b * mat->albedo.z) : mat->albedo.z;

    if (mat->shade == SSC_SHADE_UNLIT ||
        (mat->shade >= SSC_SHADE_GLOW && mat->shade != SSC_SHADE_OCEAN && mat->shade != SSC_SHADE_SKY)) {
        *out_r = clamp01(br + mat->emissive.x);
        *out_g = clamp01(bg + mat->emissive.y);
        *out_b = clamp01(bb + mat->emissive.z);
        return;
    }

    if (mat->shade == SSC_SHADE_NORMALS) {
        *out_r = clamp01(world_nrm.x * 0.5f + 0.5f);
        *out_g = clamp01(world_nrm.y * 0.5f + 0.5f);
        *out_b = clamp01(world_nrm.z * 0.5f + 0.5f);
        return;
    }

    /* Fast Lambert path (90%+ of Three.js MeshLambertMaterial vertices). */
    if (mat->shade == SSC_SHADE_LAMBERT && mat->rim_strength <= 0.001f) {
        float hemi = world_nrm.y * 0.5f + 0.5f;
        float lr = scene->ambient_ground.x * (1.0f - hemi) + scene->ambient_sky.x * hemi;
        float lg = scene->ambient_ground.y * (1.0f - hemi) + scene->ambient_sky.y * hemi;
        float lb = scene->ambient_ground.z * (1.0f - hemi) + scene->ambient_sky.z * hemi;
        float diff_scale = 1.0f - 0.45f * mat->metallic;
        for (int li = 0; li < SSC_MAX_LIGHTS; ++li) {
            if (!lights[li].enabled) break;
            float ndl = sm_v3_dot(world_nrm, lights[li].dir);
            if (ndl > 0.0f) {
                float d = ndl * diff_scale;
                lr += lights[li].col_int.x * d;
                lg += lights[li].col_int.y * d;
                lb += lights[li].col_int.z * d;
            }
        }
        float rr = br * lr + mat->emissive.x;
        float gg = bg * lg + mat->emissive.y;
        float bb_acc = bb * lb + mat->emissive.z;
        if (mat->linear_rgb) {
            *out_r = rr; *out_g = gg; *out_b = bb_acc;
        } else {
            *out_r = clamp01(rr / (1.0f + 0.18f * rr));
            *out_g = clamp01(gg / (1.0f + 0.18f * gg));
            *out_b = clamp01(bb_acc / (1.0f + 0.18f * bb_acc));
        }
        return;
    }

    /* The ocean and sky use the perspective-correct RGB lanes as varyings.
     * Interpolating already-lit colors smears the entire solar reflection. */
    if (mat->shade == SSC_SHADE_OCEAN) {
        *out_r = world_nrm.x;
        *out_g = world_nrm.z;
        *out_b = v->r;
        return;
    }
    if (mat->shade == SSC_SHADE_SKY) {
        sm_vec3_t dir = sm_v3_sub(world_pos, cam_pos);
        *out_r = dir.x; *out_g = dir.y; *out_b = dir.z;
        return;
    }
    sm_vec3_t view_dir = sm_v3_norm(sm_v3_sub(cam_pos, world_pos));
    float ndv = sm_v3_dot(world_nrm, view_dir);
    if (ndv < 0.0f) ndv = -ndv;

    if (mat->shade == SSC_SHADE_HOLOGRAM) {
        float fresnel = powf(clamp01(1.0f - ndv), 2.1f);
        float pulse = 0.72f + 0.28f * sinf(world_pos.y * 16.0f - scene->time_sec * 5.0f);
        *out_r = clamp01((0.12f + 0.70f * fresnel) * pulse + br * 0.25f);
        *out_g = clamp01((0.68f + 0.35f * fresnel) * pulse + bg * 0.25f);
        *out_b = clamp01((0.95f + 0.20f * fresnel) * pulse + bb * 0.20f);
        return;
    }

    float hemi = world_nrm.y * 0.5f + 0.5f;
    float ar = scene->ambient_ground.x * (1.0f - hemi) + scene->ambient_sky.x * hemi;
    float ag = scene->ambient_ground.y * (1.0f - hemi) + scene->ambient_sky.y * hemi;
    float ab = scene->ambient_ground.z * (1.0f - hemi) + scene->ambient_sky.z * hemi;

    float rr = br * ar + mat->emissive.x;
    float gg = bg * ag + mat->emissive.y;
    float b_acc = bb * ab + mat->emissive.z;

    float rough = mat->roughness < 0.06f ? 0.06f : (mat->roughness > 1.0f ? 1.0f : mat->roughness);
    float shininess = 4.0f + (1.0f - rough) * (1.0f - rough) * 96.0f;
    float spec_scale = (0.18f + 0.72f * mat->metallic) * (1.15f - 0.65f * rough);
    float diff_scale = 1.0f - 0.45f * mat->metallic;

    for (int li = 0; li < SSC_MAX_LIGHTS; ++li) {
        const sw_norm_light_t* L = &lights[li];
        if (!L->enabled) break;
        float ndl = sm_v3_dot(world_nrm, L->dir);
        if (ndl <= 0.0f) continue;

        float d = ndl * diff_scale;
        rr    += br * L->col_int.x * d;
        gg    += bg * L->col_int.y * d;
        b_acc += bb * L->col_int.z * d;
        if (mat->shade == SSC_SHADE_LAMBERT) continue;

        sm_vec3_t hvec = sm_v3_norm(sm_v3_add(L->dir, view_dir));
        float ndh = sm_v3_dot(world_nrm, hvec);
        if (ndh > 0.0f) {
            float sp = powf(ndh, shininess) * spec_scale * L->intensity;
            float sr = (1.0f - mat->metallic) * 1.0f + mat->metallic * br;
            float sg = (1.0f - mat->metallic) * 1.0f + mat->metallic * bg;
            float sb = (1.0f - mat->metallic) * 1.0f + mat->metallic * bb;
            rr    += L->color.x * sr * sp;
            gg    += L->color.y * sg * sp;
            b_acc += L->color.z * sb * sp;
        }
    }

    if (mat->rim_strength > 0.001f) {
        float rim = powf(clamp01(1.0f - ndv), 2.8f) * mat->rim_strength;
        rr    += scene->ambient_sky.x * rim * 1.4f;
        gg    += scene->ambient_sky.y * rim * 1.4f;
        b_acc += scene->ambient_sky.z * rim * 1.4f;
    }

    if (mat->linear_rgb) {
        *out_r = rr; *out_g = gg; *out_b = b_acc;
        return;
    }
    *out_r = clamp01(rr / (1.0f + 0.18f * rr));
    *out_g = clamp01(gg / (1.0f + 0.18f * gg));
    *out_b = clamp01(b_acc / (1.0f + 0.18f * b_acc));
}

static inline float smooth_unit(float t) {
    t = clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

static inline float noise_hash(int x, int y) {
    uint32_t v = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
    v = (v ^ (v >> 13)) * 1274126177u;
    return (float)(v >> 8) * (1.0f / 16777216.0f);
}

static inline float flow_noise(float x, float y) {
    int i = (int)floorf(x), j = (int)floorf(y);
    float u = smooth_unit(x - (float)i), v = smooth_unit(y - (float)j);
    return (1.0f - v) * ((1.0f - u) * noise_hash(i, j) + u * noise_hash(i + 1, j)) +
           v * ((1.0f - u) * noise_hash(i, j + 1) + u * noise_hash(i + 1, j + 1));
}

/* Linear-light approximation of the WGSL sky and ocean for targets without
 * a 3D device. All noise is anchored to the water or the sky, never pixels. */
static inline sm_vec3_t sw_mix3(sm_vec3_t a, sm_vec3_t b, float k) {
    return sm_v3_add(a, sm_v3_mul(sm_v3_sub(b, a), k));
}

static inline sm_vec3_t sw_sky_rgb(uint32_t argb) {
    float r = ((argb >> 16) & 255u) / 255.f, g = ((argb >> 8) & 255u) / 255.f, b = (argb & 255u) / 255.f;
    return sm_v3(r*r, g*g, b*b);
}

static inline float sw_film(float c) {
    return clamp01(c * (2.51f*c + 0.03f) / (c * (2.43f*c + 0.59f) + 0.14f));
}

static inline sm_vec3_t sw_marine_sky(sm_vec3_t ray, sm_vec3_t sun, sm_vec3_t light,
                                      sm_vec3_t top, sm_vec3_t horizon, float t, bool clouds) {
    float y = clamp01(ray.y);
    sm_vec3_t sky = sw_mix3(horizon, top, 1.f - 1.f / (1.f + y * 10.f));
    float d = 1.f - clamp01(sm_v3_dot(ray, sun));
    float halo = 0.13f / (1.f + 28.f*d) + 0.42f / (1.f + 480.f*d);
    if (clouds) {
        halo += 6.f * smooth_unit((0.00011f - d) * 18000.f);
        if (y > 0.015f) {
            float u = ray.x * 1.25f / (y + 0.085f) - t * 0.014f;
            float v = ray.z * 2.1f / (y + 0.085f) - t * 0.005f;
            float mass = 0.52f * flow_noise(u, v) + 0.31f * flow_noise(2.1f*u + v, 2.f*v - u)
                       + 0.17f * flow_noise(7.f*u, 7.f*v);
            float cover = smooth_unit((mass - 0.51f) * 5.f) * smooth_unit((y - 0.015f) * 10.f);
            sm_vec3_t cloud = sw_mix3(top, light, clamp01((0.81f - mass) * (0.8f + sun.y)));
            sky = sw_mix3(sky, cloud, 0.82f * cover);
        }
    }
    return sm_v3_add(sky, sm_v3_mul(light, halo));
}

static sm_vec3_t sw_marine_pixel(const ssc_scene_t* scene, const sw_norm_light_t* lights,
                                 const ssc_material_t* mat, v4f attr, v4f local, float visibility) {
    sm_vec3_t sun = lights[0].enabled ? lights[0].dir : sm_v3(0.5f, 0.35f, -0.78f);
    sm_vec3_t light = lights[0].enabled ? lights[0].col_int : sm_v3(1.2f, 0.9f, 0.6f);
    sm_vec3_t top = sw_sky_rgb(scene->bg_top_argb), horizon = sw_sky_rgb(scene->bg_bottom_argb);
    float t = scene->time_sec;
    if (mat->shade == SSC_SHADE_SKY) {
        sm_vec3_t dir = sm_v3_norm(sm_v3(attr[0], attr[1], attr[2]));
        return sw_marine_sky(dir, sun, light, top, horizon, t, true);
    }
    sm_vec3_t pos = sm_v3(local[0], local[1], local[2]);
    sm_vec3_t eye = sm_v3_sub(scene->camera.position, pos);
    float dist = sm_v3_len(eye);
    sm_vec3_t view = sm_v3_mul(eye, 1.f / fmaxf(dist, 0.001f));
    float x = pos.x, z = pos.z;
    float a = flow_noise(3.8f*x + 2.5f*z - 2.6f*t, 1.5f*z - x) - 0.5f;
    float b = flow_noise(2.3f*x + 9.4f*z - 4.f*t, 3.7f*x - z) - 0.5f;
    float fine = 1.f - smooth_unit((dist - 12.f) / 35.f);
    float c = fine * (flow_noise(18.f*x - 9.f*z - 5.3f*t, 6.f*x + 9.f*z) - 0.5f);
    float offshore = smooth_unit((dist - 40.f) / 54.f);
    if (offshore > 0.f) {
        float k = 1.f / (1.f + 0.006f*dist);
        a += offshore * (flow_noise(0.49f*x*k - 0.32f*t, 0.49f*z*k - 0.32f*t) - 0.5f - a);
        b += offshore * (flow_noise(0.76f*x*k + 0.24f*t, 0.76f*z*k + 0.24f*t) - 0.5f - b);
    }
    float chop = mat->emissive.y * (0.08f + 0.18f * fine + 0.20f * offshore);
    sm_vec3_t n = sm_v3_norm(sm_v3(attr[0] + chop * (a + 0.65f*c),
        sqrtf(fmaxf(0.01f, 1.f - attr[0]*attr[0] - attr[1]*attr[1])), attr[1] + chop * (b + 0.45f*a)));
    float nv = clamp01(sm_v3_dot(n, view)), edge = 1.f - nv;
    float fresnel = 0.02f + 0.94f * edge*edge*edge*edge*edge;
    sm_vec3_t ray = sm_v3_sub(sm_v3_mul(n, 2.f*nv), view);
    sm_vec3_t sky = sw_marine_sky(ray, sun, light, top, horizon, t, false);
    sky = sm_v3_mul(sky, (0.43f + 0.47f*visibility) * (0.26f + 0.74f*smooth_unit(ray.y*6.f + 0.55f))
                    * (1.f - 0.49f*offshore));
    float depth = fmaxf(attr[2] + pos.y, 0.05f);
    float shallow = 1.f / (1.f + 0.24f * depth * depth);
    float nl = clamp01(sm_v3_dot(n, sun));
    sm_vec3_t body = sw_mix3(mat->albedo, sm_v3(0.022f, 0.165f, 0.145f), shallow);
    float scatter = smooth_unit((pos.y + local[3] * 0.38f) * 1.2f);
    body = sm_v3_mul(body, 0.2f + visibility * (0.29f + nl*0.64f) * clamp01(light.y));
    body = sm_v3_add(body, sm_v3_mul(sm_v3(0.008f, 0.041f, 0.037f), scatter * visibility * light.y));
    float half_dot = clamp01(sm_v3_dot(n, sm_v3_norm(sm_v3_add(view, sun))));
    float glint = 1.f / (1.f + (1.f - half_dot) * (450.f + 1450.f * fine));
    sm_vec3_t rgb = sw_mix3(body, sky, fresnel);
    rgb = sm_v3_add(rgb, sm_v3_mul(light, visibility * glint * glint * clamp01(nl * 12.f) * 3.5f));
    float shore = clamp01(1.f - depth * 0.53f);
    float strength = fmaxf(shore, local[3] * mat->emissive.z);
    if (strength > 0.08f) {
        float bubbles = flow_noise(15.f*x - 4.2f*t, 15.f*z - 1.8f*t);
        float foam = smooth_unit((strength + 0.7f*a + 0.24f*bubbles - 0.39f) * 2.6f)
                   * clamp01(0.37f + b + 0.58f*bubbles - 1.35f*fabsf(c));
        sm_vec3_t froth = sm_v3_add(sm_v3_mul(scene->ambient_sky, 0.48f),
                                    sm_v3_mul(light, (0.18f + 0.7f*nl)*visibility));
        rgb = sw_mix3(rgb, froth, foam);
    }
    sm_vec3_t haze = sw_marine_sky(sm_v3(-view.x, 0.f, -view.z), sun, light, top, horizon, t, false);
    return sw_mix3(rgb, sm_v3_mul(haze, 0.66f), smooth_unit((dist - 24.f) / 180.f) * 0.67f);
}

static float sw_effect(ssc_shade_mode_t mode, sm_vec3_t p, float t,
                       float* r, float* g, float* b) {
    if (mode == SSC_SHADE_GLOW) {
        float k = clamp01(1.0f - 4.0f * (p.x * p.x + p.y * p.y));
        return k * k * k * k;
    }
    if (mode == SSC_SHADE_WATER) {
        float n = flow_noise(p.x * 9.0f, p.y * 7.0f - t * p.z);
        float m = flow_noise(p.x * 21.0f + 3.0f, p.y * 15.0f - t * p.z * 1.7f);
        float streak = smooth_unit((n * 0.6f + m * 0.5f - 0.42f) / 0.48f);
        float k = streak * 0.85f + 0.12f;
        float foam = smooth_unit(1.0f - p.y * 10.0f) * 0.6f;
        *r = (0.05f + 0.73f * k) * (1.0f - foam) + foam;
        *g = (0.32f + 0.66f * k) * (1.0f - foam) + foam;
        *b = (0.45f + 0.55f * k) * (1.0f - foam) + foam;
        float edge = smooth_unit(fminf(p.x, 1.0f - p.x) * 5.0f);
        float fade = p.z > 2.0f ? smooth_unit((1.0f - p.y) / 0.28f) : 1.0f;
        return (0.5f + 0.45f * streak) * edge * fade;
    }
    if (mode == SSC_SHADE_BEACON) {
        float k = clamp01(1.0f - p.y * 1.6f);
        return 0.22f * k * k;
    }
    if (mode == SSC_SHADE_VORTEX) {
        float d = sqrtf(p.x * p.x + p.y * p.y) / 0.085f;
        float v = 0.5f + 0.5f * sinf(atan2f(p.y, p.x) * 3.0f + 18.0f * d - 5.0f * t);
        *r = 0.35f + 0.65f * v; *g = 0.008f + 0.09f * v; *b = 0.055f + 0.14f * v;
        return clamp01((1.0f - d) * 12.0f);
    }
    float d = sqrtf(p.x * p.x + p.z * p.z);
    if (mode == SSC_SHADE_POOL) {
        float v = 0.5f + 0.5f * sinf(380.0f * d - 5.0f * t);
        *r = 0.055f + 0.17f * v; *g = 0.44f + 0.33f * v; *b = 0.78f;
        return clamp01((0.095f - d) * 56.0f);
    }
    if (mode == SSC_SHADE_SHOCK) return clamp01((d - 0.72f) * 4.0f) * clamp01((1.0f - d) * 18.0f);
    if (mode == SSC_SHADE_RUNE) {
        float dash = sinf(12.0f * atan2f(p.z, p.x) + t * 2.0f);
        float ring = clamp01(1.7f - fabsf(d - 0.67f) * 26.0f);
        float marks = clamp01(2.0f - fabsf(d - 0.9f) * 20.0f) * clamp01(1.0f + dash * 4.0f);
        return 0.15f + ring + 1.35f * marks;
    }
    float a = atan2f(p.z, p.x);
    float sweep = clamp01(1.0f - 14.0f * (1.0f - cosf(a - 1.8f * t)));
    float edge = clamp01(1.45f - fabsf(d - 0.975f) * 44.0f);
    return edge * (sinf(a * 60.0f + 2.0f * t) > 0.0f ? 1.0f : 0.45f) + d * (0.07f + 0.28f * sweep);
}

static void sw_reset_draw(sw_worker_t* wk, uint32_t strips) {
    wk->tri_count = 0u;
    wk->sh_tri_count = 0u;
    wk->draw_calls = 0u;
    wk->verts_submitted = 0u;
    wk->tris_submitted = 0u;
    wk->tris_rendered = 0u;
    for (uint32_t s = 0; s < strips; ++s) {
        wk->bins[s].count = 0u;
    }
}

/* ---- Triangle setup and constant-color/depth rasterizer (28.4 fixed point) - */

/* Snap a vertex to 28.4 fixed point (the rasterizer's sample grid). */
static inline v4i sw_snap(v4f pos) { return v4_round(pos * v4_splat(16.0f)); }

/* Edge functions at pixel (x0, y0), with the top-left rule folded into `w`. */
typedef struct {
    int32_t w[3], dx[3], dy[3], bias[3];
} sw_edges_t;

/* Returns twice the area in 28.4 units squared, positive for valid winding.
 * Callers guarantee that the products fit (SW_TF_INT32_EDGE). */
static inline int32_t sw_edges(v4i a, v4i b, v4i c, int x0, int y0, sw_edges_t* e) {
    const int32_t ax = a[0], ay = a[1], bx = b[0], by = b[1], cx = c[0], cy = c[1];
    const int32_t px = x0 * 16 + 8, py = y0 * 16 + 8;
    const int32_t ex0 = cy - by, ey0 = bx - cx;
    const int32_t ex1 = ay - cy, ey1 = cx - ax;
    const int32_t ex2 = by - ay, ey2 = ax - bx;
    e->bias[0] = (ex0 > 0 || (ex0 == 0 && ey0 > 0)) ? 0 : -1;
    e->bias[1] = (ex1 > 0 || (ex1 == 0 && ey1 > 0)) ? 0 : -1;
    e->bias[2] = (ex2 > 0 || (ex2 == 0 && ey2 > 0)) ? 0 : -1;
    e->w[0] = (px - bx) * ex0 + (py - by) * ey0 + e->bias[0];
    e->w[1] = (px - cx) * ex1 + (py - cy) * ey1 + e->bias[1];
    e->w[2] = (px - ax) * ex2 + (py - ay) * ey2 + e->bias[2];
    e->dx[0] = ex0 * 16; e->dy[0] = ey0 * 16;
    e->dx[1] = ex1 * 16; e->dy[1] = ey1 * 16;
    e->dx[2] = ex2 * 16; e->dy[2] = ey2 * 16;
    return ey1 * ex2 - ex1 * ey2;
}

/* Cull one projected triangle against its winding and the sample grid of a
 * target. `lo` is the component-wise minimum of the corners. `limit` holds
 * the last column and row in lanes 2 and 3. */
SW_HOT bool sw_cull(v4f a, v4f b, v4f c, v4f lo, bool double_side, v4i limit, sw_face_t* f) {
    const v4f e1 = b - a, e2 = c - a;
    const v4f cross = e2 * __builtin_shufflevector(e1, e1, 1, 0, 3, 2);
    const int32_t bits = ((v4i)(cross - __builtin_shufflevector(cross, cross, 1, 0, 3, 2)))[0];
    const int32_t size = bits & INT32_MAX;
    if (size < 0x3C23D70A || size >= 0x7F800000) return false; /* < 0.01, infinite, NaN */
    if (bits < 0 && !double_side) return false;

    /* Snapped bounds {min x, min y, max x, max y}, then the sample centers
     * between them. Far off-screen corners are clamped first. */
    const v4f hi = v4_max(v4_max(a, b), c);
    v4f box = __builtin_shufflevector(lo, hi, 0, 1, 4, 5);
    box = v4_min(v4_max(box, v4_splat(-2e5f)), v4_splat(2e5f));
    const v4i snapped = sw_snap(box), least = {0, 0, INT32_MIN, INT32_MIN};
    v4i r = (snapped + (v4i){7, 7, -8, -8}) >> 4;
    r = (v4i)v4_select(r < least, (v4f)least, (v4f)r);
    r = (v4i)v4_select(r > limit, (v4f)limit, (v4f)r);
    const int x0 = r[0], y0 = r[1], x1 = r[2], y1 = r[3];
    if (x0 > x1 || y0 > y1) return false;

    const v4i extent = __builtin_shufflevector(snapped, snapped, 2, 3, 2, 3) - snapped;
    const v4i fits = (extent < 16000) &
                     (snapped > (v4i){-16000, -16000, INT32_MIN, INT32_MIN}) &
                     (snapped < (v4i){INT32_MAX, INT32_MAX, 49152, 49152});
    f->fits_i32 = v4_bits(fits) == UINT64_MAX;
    f->area_bits = bits;
    f->x0 = (int16_t)x0; f->y0 = (int16_t)y0;
    f->x1 = (int16_t)x1; f->y1 = (int16_t)y1;
    return true;
}

/* Does a triangle of at most 2x2 candidate samples cover any of them? Dense
 * meshes are full of triangles that fall between samples; dropping them here
 * saves their lighting, storage and raster setup. */
SW_HOT bool sw_covers_any(v4f a, v4f b, v4f c, int x0, int y0) {
    sw_edges_t e;
    if (sw_edges(sw_snap(a), sw_snap(b), sw_snap(c), x0, y0, &e) <= 0) return false;
    int32_t w0 = e.w[0], w1 = e.w[1], w2 = e.w[2];
    int32_t s0 = w0 | w1 | w2;
    int32_t s1 = (w0 + e.dx[0]) | (w1 + e.dx[1]) | (w2 + e.dx[2]);
    w0 += e.dy[0]; w1 += e.dy[1]; w2 += e.dy[2];
    int32_t s2 = w0 | w1 | w2;
    int32_t s3 = (w0 + e.dx[0]) | (w1 + e.dx[1]) | (w2 + e.dx[2]);
    return (s0 & s1 & s2 & s3) >= 0;
}

/* True when a culled face with int32 edges spans at most 2x2 samples and
 * misses all of them. */
SW_HOT bool sw_misses_samples(v4f a, v4f b, v4f c, const sw_face_t* f) {
    if (!f->fits_i32 || f->x1 - f->x0 > 1 || f->y1 - f->y0 > 1) return false;
    return f->area_bits < 0 ? !sw_covers_any(a, c, b, f->x0, f->y0)
                            : !sw_covers_any(a, b, c, f->x0, f->y0);
}

static inline v4i sw_limit(uint32_t w, uint32_t h) {
    return (v4i){INT32_MAX, INT32_MAX, (int32_t)w - 1, (int32_t)h - 1};
}

SW_HOT bool sw_bin_rows_y(sw_bin_t* bins, uint32_t strips, uint32_t strip_h,
                          int16_t y0, int16_t y1, uint32_t idx) {
    uint32_t s1 = (uint32_t)y1 / strip_h;
    if (s1 >= strips) s1 = strips - 1u;
    for (uint32_t s = (uint32_t)y0 / strip_h; s <= s1; ++s)
        if (!sw_bin_push(&bins[s], idx)) return false;
    return true;
}

SW_HOT bool sw_bin_rows(sw_bin_t* bins, uint32_t strips, uint32_t strip_h,
                               const sw_tri_t* t, uint32_t idx) {
    return sw_bin_rows_y(bins, strips, strip_h, t->y0, t->y1, idx);
}

/* Barycentric weights at the first sample and their screen derivatives.
 * They derive from the snapped edges, so covered samples never extrapolate. */
typedef struct {
    v4f at, dx, dy;
} sw_bary_t;

/* Exact int32 -> float for |n| <= 4194303 without slow SCVTF on JIT targets. */
static inline v4f v4_from_small_i(v4i v) {
    return (v4f)(v + v4_splat_i(0x4B400000)) - v4_splat(V4_ROUND_BIAS);
}

static inline sw_bary_t sw_bary(const sw_edges_t* e, int32_t area) {
    v4f inv = v4_splat(1.0f / (float)area);
    const int32_t w0 = e->w[0] - e->bias[0];
    const int32_t w1 = e->w[1] - e->bias[1];
    const int32_t w2 = e->w[2] - e->bias[2];
    const v4i w  = {w0, w1, w2, 0};
    const v4i dx = {e->dx[0], e->dx[1], e->dx[2], 0};
    const v4i dy = {e->dy[0], e->dy[1], e->dy[2], 0};
    const uint32_t chk = (uint32_t)(w0 + 0x400000) | (uint32_t)(w1 + 0x400000) | (uint32_t)(w2 + 0x400000);
    const v4f wf = (chk < 0x800000u) ? v4_from_small_i(w) : v4_from_i(w);
    return (sw_bary_t){wf * inv, v4_from_small_i(dx) * inv, v4_from_small_i(dy) * inv};
}

static inline v4f sw_mix(const float v[3][4], v4f l) {
    return v4_load(v[0]) * v4_lane(l, 0) + v4_load(v[1]) * v4_lane(l, 1) + v4_load(v[2]) * v4_lane(l, 2);
}

static inline uint32_t sw_pack(v4f c, bool linear) {
    c = v4_min(v4_mask(c > v4_splat(0.0f), c), v4_splat(1.0f)); /* NaN becomes zero */
    v4i i = v4_round(c * v4_splat(linear ? 4096.0f : 255.0f));
    uint32_t r = (uint32_t)i[0], g = (uint32_t)i[1], b = (uint32_t)i[2];
    if (linear) { r = g_srgb_lut[r]; g = g_srgb_lut[g]; b = g_srgb_lut[b]; }
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

/* First sample of a row that all three edges can cover, or `count`. */
static inline int sw_first_covered(const int32_t w[3], const int32_t dx[3], int count) {
    int skip = 0;
    for (int i = 0; i < 3; ++i) {
        if (w[i] >= 0) continue;
        if (dx[i] <= 0) return count;
        int n = 1 + (-1 - w[i]) / dx[i];
        if (n > skip) skip = n;
    }
    return skip < count ? skip : count;
}

/* Depth-only rasterizer for shadow map triangles (pre-snapped 44-byte input). */
static void sw_raster_shadow_i32(float* zbuf, uint32_t w, int sy0, int sy1, const sw_sh_tri_t* t) {
    int x0 = t->x0, x1 = t->x1;
    int y0 = t->y0 < sy0 ? sy0 : t->y0;
    int y1 = t->y1 > sy1 - 1 ? sy1 - 1 : t->y1;
    if (y0 > y1 || x0 > x1) return;

    const int32_t ax = t->ax, ay = t->ay, bx = t->bx, by = t->by, cx = t->cx, cy = t->cy;
    const int32_t ex0 = cy - by, ey0 = bx - cx;
    const int32_t ex1 = ay - cy, ey1 = cx - ax;
    const int32_t ex2 = by - ay, ey2 = ax - bx;
    const int32_t area = ey1 * ex2 - ex1 * ey2;
    if (area <= 0) return;

    const int32_t px = x0 * 16 + 8, py = y0 * 16 + 8;
    const int32_t b0 = (ex0 > 0 || (ex0 == 0 && ey0 > 0)) ? 0 : -1;
    const int32_t b1 = (ex1 > 0 || (ex1 == 0 && ey1 > 0)) ? 0 : -1;
    const int32_t b2 = (ex2 > 0 || (ex2 == 0 && ey2 > 0)) ? 0 : -1;
    int32_t ew0_r = (px - bx) * ex0 + (py - by) * ey0 + b0;
    int32_t ew1_r = (px - cx) * ex1 + (py - cy) * ey1 + b1;
    int32_t ew2_r = (px - ax) * ex2 + (py - ay) * ey2 + b2;
    const int32_t dx0 = ex0 * 16, dy0 = ey0 * 16;
    const int32_t dx1 = ex1 * 16, dy1 = ey1 * 16;
    const int32_t dx2 = ex2 * 16, dy2 = ey2 * 16;

    const float inv_area = 1.0f / (float)area;
    const float za = t->za, zb = t->zb, zc = t->zc;
    float z_row = ((float)(ew0_r - b0) * za + (float)(ew1_r - b1) * zb + (float)(ew2_r - b2) * zc) * inv_area;
    const float z_dx = ((float)dx0 * za + (float)dx1 * zb + (float)dx2 * zc) * inv_area;
    const float z_dy = ((float)dy0 * za + (float)dy1 * zb + (float)dy2 * zc) * inv_area;

    if (x1 - x0 < 4) {
        for (int y = y0; y <= y1; ++y) {
            float* zrow = zbuf + (size_t)y * w;
            int32_t w0 = ew0_r, w1 = ew1_r, w2 = ew2_r;
            float z = z_row;
            bool hit = false;
            for (int x = x0; x <= x1; ++x) {
                if ((w0 | w1 | w2) >= 0) {
                    hit = true;
                    if (z < zrow[x]) zrow[x] = z;
                } else if (hit) {
                    break;
                }
                w0 += dx0; w1 += dx1; w2 += dx2;
                z += z_dx;
            }
            ew0_r += dy0; ew1_r += dy1; ew2_r += dy2;
            z_row += z_dy;
        }
        return;
    }

    const v4f ramp = {0.0f, 1.0f, 2.0f, 3.0f};
    const v4i ramp_i = {0, 1, 2, 3};
    const v4f zdx_v = v4_splat(z_dx), zdy_v = v4_splat(z_dy);
    const v4f zstep = zdx_v * v4_splat(4.0f);
    const v4i off0 = ramp_i * v4_splat_i(dx0), step0 = v4_splat_i(dx0 * 4);
    const v4i off1 = ramp_i * v4_splat_i(dx1), step1 = v4_splat_i(dx1 * 4);
    const v4i off2 = ramp_i * v4_splat_i(dx2), step2 = v4_splat_i(dx2 * 4);
    v4f zv_row = v4_splat(z_row) + ramp * zdx_v;
    const int32_t dxs[3] = {dx0, dx1, dx2};

    for (int y = y0; y <= y1; ++y) {
        float* zrow = zbuf + (size_t)y * w;
        int x = x0;
        int32_t ew0 = ew0_r, ew1 = ew1_r, ew2 = ew2_r;
        v4f z = zv_row;
        if (x1 - x0 >= 8 && (ew0 | ew1 | ew2) < 0) {
            const int32_t ews[3] = {ew0, ew1, ew2};
            const int skip = sw_first_covered(ews, dxs, x1 - x0 + 1);
            x += skip;
            ew0 += dx0 * skip; ew1 += dx1 * skip; ew2 += dx2 * skip;
            z = zv_row + zdx_v * v4_splat((float)skip);
        }
        v4i w0 = v4_splat_i(ew0) + off0, w1 = v4_splat_i(ew1) + off1, w2 = v4_splat_i(ew2) + off2;
        bool hit = false;
        for (; x <= x1; x += 4) {
            v4i inside = (w0 | w1 | w2) >= 0;
            if ((uint32_t)x + 3u < w) {
                if (v4_bits(inside)) {
                    hit = true;
                    v4f cur = v4_load(zrow + x);
                    v4i pass = inside & (z < cur);
                    if (v4_bits(pass)) v4_store(zrow + x, v4_select(pass, z, cur));
                } else if (hit) {
                    break;
                }
            } else {
                for (int i = 0; x + i <= x1; ++i) {
                    if (inside[i] && z[i] < zrow[x + i]) zrow[x + i] = z[i];
                }
            }
            w0 += step0; w1 += step1; w2 += step2;
            z += zstep;
        }
        ew0_r += dy0; ew1_r += dy1; ew2_r += dy2;
        zv_row += zdy_v;
    }
}

/* Constant-color opaque triangle, or depth only when `fb` is NULL. */
static void sw_raster_flat_const_i32(uint32_t* fb, float* zbuf, uint32_t w,
                                     int sy0, int sy1, const sw_tri_t* t) {
    int x0 = t->x0, x1 = t->x1;
    int y0 = t->y0 < sy0 ? sy0 : t->y0;
    int y1 = t->y1 > sy1 - 1 ? sy1 - 1 : t->y1;
    if (y0 > y1 || x0 > x1) return;

    sw_edges_t e;
    int32_t area = sw_edges(sw_snap(v4_load(t->pos[0])), sw_snap(v4_load(t->pos[1])),
                            sw_snap(v4_load(t->pos[2])), x0, y0, &e);
    if (area <= 0) return;
    sw_bary_t l = sw_bary(&e, area);
    v4f zv_row = v4_lane(sw_mix(t->pos, l.at), 2);
    const v4f zdx = v4_lane(sw_mix(t->pos, l.dx), 2), zdy = v4_lane(sw_mix(t->pos, l.dy), 2);
    const v4f ramp = {0.0f, 1.0f, 2.0f, 3.0f};
    const v4i ramp_i = {0, 1, 2, 3};
    const v4f zstep = zdx * v4_splat(4.0f);
    const v4i off0 = ramp_i * v4_splat_i(e.dx[0]), step0 = v4_splat_i(e.dx[0] * 4);
    const v4i off1 = ramp_i * v4_splat_i(e.dx[1]), step1 = v4_splat_i(e.dx[1] * 4);
    const v4i off2 = ramp_i * v4_splat_i(e.dx[2]), step2 = v4_splat_i(e.dx[2] * 4);
    const uint32_t col = fb ? t->flat_argb : 0u;
    const v4f colv = (v4f)v4_splat_i((int32_t)col);
    zv_row = zv_row + ramp * zdx;

    for (int y = y0; y <= y1; ++y) {
        uint32_t* frow = fb ? fb + (size_t)y * w : NULL;
        float*    zrow = zbuf + (size_t)y * w;
        v4i w0 = v4_splat_i(e.w[0]) + off0, w1 = v4_splat_i(e.w[1]) + off1, w2 = v4_splat_i(e.w[2]) + off2;
        v4f z = zv_row;
        bool hit = false;
        for (int x = x0; x <= x1; x += 4) {
            v4i inside = (w0 | w1 | w2) >= 0;
            /* The edge mask already excludes lanes beyond the triangle.
             * Only the framebuffer boundary requires a scalar tail. */
            if ((uint32_t)x + 3u < w) {
                if (v4_bits(inside)) {
                    hit = true;
                    v4f cur = v4_load(zrow + x);
                    v4i pass = inside & (z < cur);
                    if (v4_bits(pass)) {
                        v4_store(zrow + x, v4_select(pass, z, cur));
                        if (frow) {
                            v4f dst;
                            memcpy(&dst, frow + x, sizeof(dst));
                            dst = v4_select(pass, colv, dst);
                            memcpy(frow + x, &dst, sizeof(dst));
                        }
                    }
                } else if (hit) {
                    break;
                }
            } else {
                for (int i = 0; x + i <= x1; ++i) {
                    if (inside[i] && z[i] < zrow[x + i]) {
                        zrow[x + i] = z[i];
                        if (frow) frow[x + i] = col;
                    }
                }
            }
            w0 += step0; w1 += step1; w2 += step2;
            z += zstep;
        }
        for (int i = 0; i < 3; ++i) e.w[i] += e.dy[i];
        zv_row += zdy;
    }
}

/* ---- Shadow projection, hashing & fast depth-only rasterizer ------------- */

static inline uint64_t sw_fnv1a(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static inline uint64_t sw_caster_sig(const ssc_node_t* n, const sm_mat4_t* m) {
    uint64_t h = 14695981039346656037ull;
    uintptr_t ptr = (uintptr_t)n->mesh;
    uint32_t gen = n->mesh->generation;
    h = sw_fnv1a(h, &ptr, sizeof(ptr));
    h = sw_fnv1a(h, &n->mesh->vertices, sizeof(n->mesh->vertices));
    h = sw_fnv1a(h, &n->mesh->indices32, sizeof(n->mesh->indices32));
    if (!n->mesh->indices32) h = sw_fnv1a(h, &n->mesh->indices, sizeof(n->mesh->indices));
    h = sw_fnv1a(h, &gen, sizeof(gen));
    h = sw_fnv1a(h, &n->mesh->vertex_count, sizeof(n->mesh->vertex_count));
    h = sw_fnv1a(h, &n->mesh->index_count, sizeof(n->mesh->index_count));
    h = sw_fnv1a(h, m->m, sizeof(m->m));
    return h ? h : 1ull;
}

/* At most half full; zero is reserved by sw_caster_sig. */
static inline uint64_t* sw_ht_slot(uint64_t* ht, uint32_t mask, uint64_t key) {
    uint32_t idx = (uint32_t)key & mask;
    while (ht[idx] && ht[idx] != key) idx = (idx + 1u) & mask;
    return &ht[idx];
}

/* Matrix columns; the last lane of `v` may be anything. */
typedef struct sw_mat {
    v4f col[4];
} sw_mat_t;

static inline sw_mat_t sw_mat(const sm_mat4_t* m) {
    return (sw_mat_t){{v4_load(m->m), v4_load(m->m + 4), v4_load(m->m + 8), v4_load(m->m + 12)}};
}

static inline v4f sw_transform(const sw_mat_t* m, const ssc_vertex_t* v) {
    v4f p = v4_load(&v->pos.x);
    return m->col[3] + m->col[0] * v4_lane(p, 0) + m->col[1] * v4_lane(p, 1) + m->col[2] * v4_lane(p, 2);
}

/* Build the world-to-shadow projection once for all casters and receivers. */
static sm_mat4_t sw_light_projection(const sw_shadow_t* s) {
    const sm_vec3_t x = sm_v3_mul(s->x, s->scale), y = sm_v3_mul(s->y, s->scale);
    const float mid = SHADOW_SIZE * 0.5f;
    return (sm_mat4_t){ .m = {
        x.x, y.x, s->z.x, 0, x.y, y.y, s->z.y, 0, x.z, y.z, s->z.z, 0,
        mid - sm_v3_dot(x, s->origin), mid - sm_v3_dot(y, s->origin),
        -sm_v3_dot(s->z, s->origin), 0
    }};
}

static inline sw_mat_t sw_make_light_mat(const sw_shadow_t* s, const sm_mat4_t* model) {
    const sm_mat4_t m = matrix_mul(&s->projection, model);
    return sw_mat(&m);
}

static inline float sw_occlusion(const sw_shadow_t* map, float px, float py, float pz) {
    int x = (int)(px - 0.5f), y = (int)(py - 0.5f);
    if ((unsigned)x >= (unsigned)(SHADOW_SIZE - 1) || (unsigned)y >= (unsigned)(SHADOW_SIZE - 1)) {
        return 0.0f;
    }
    const float* d = map->depth + y * SHADOW_SIZE + x;
    float z = pz - map->bias;
    /* Most 2x2 footprints lie entirely inside or outside a shadow. */
    bool a = d[0] < z, b = d[1] < z;
    bool c = d[SHADOW_SIZE] < z, e = d[SHADOW_SIZE + 1] < z;
    if ((a | b | c | e) == (a & b & c & e)) return (float)a;
    float u = px - 0.5f - (float)x, v = py - 0.5f - (float)y;
    return ((float)a * (1.0f - u) + (float)b * u) * (1.0f - v) +
           ((float)c * (1.0f - u) + (float)e * u) * v;
}

/* Depth-only pass over one set of casters, in the same two stages as color:
 * transform and bin casters in parallel, then let each worker own a strip. */
#define SW_SHADOW_STRIPS  16u
#define SW_SHADOW_STRIP_H (SHADOW_SIZE / SW_SHADOW_STRIPS)
_Static_assert(SW_SHADOW_STRIPS <= SW_MAX_STRIPS, "shadow strips share the worker bins");

typedef struct {
    sw_state_t*        st;
    const ssc_scene_t* scene;
    uint32_t           count, next_caster, next_strip;
    bool               statics;
    bool               failed[SW_MAX_THREADS];
    uint32_t           y0[SW_MAX_THREADS];
    uint32_t           y1[SW_MAX_THREADS];
} sw_shadow_ctx_t;

static bool sw_bin_caster(sw_worker_t* wk, const ssc_mesh_t* mesh, const sw_mat_t* lm,
                          uint32_t* out_y0, uint32_t* out_y1) {
    if (!sw_ensure_pverts(wk, mesh->vertex_count)) return false;
    sw_pvert_t* v = wk->pverts;
    for (uint32_t j = 0; j < mesh->vertex_count; ++j)
        v4_store(v[j].pos, sw_transform(lm, &mesh->vertices[j]));
    const v4i limit = sw_limit(SHADOW_SIZE, SHADOW_SIZE);
    uint32_t min_y = *out_y0, max_y = *out_y1;
    for (uint32_t ti = 0; ti < mesh->index_count / 3u; ++ti) {
        uint32_t ia = ssc_mesh_index(mesh, ti * 3u);
        uint32_t ib = ssc_mesh_index(mesh, ti * 3u + 1u);
        uint32_t ic = ssc_mesh_index(mesh, ti * 3u + 2u);
        if (ia >= mesh->vertex_count || ib >= mesh->vertex_count || ic >= mesh->vertex_count) continue;
        v4f a = v4_load(v[ia].pos), b = v4_load(v[ib].pos), c = v4_load(v[ic].pos);
        sw_face_t f;
        /* The projection contains every caster, so the edges always fit. */
        if (!sw_cull(a, b, c, v4_min(v4_min(a, b), c), true, limit, &f) || !f.fits_i32 ||
            sw_misses_samples(a, b, c, &f)) continue;
        uint32_t idx = wk->sh_tri_count;
        sw_sh_tri_t* t = sw_push_sh_tri_slot(&wk->sh_tris, &wk->sh_tri_count, &wk->sh_tri_cap);
        if (!t) return false;
        const v4f vb = f.area_bits < 0 ? c : b;
        const v4f vc = f.area_bits < 0 ? b : c;
        const v4i sa = sw_snap(a), sb = sw_snap(vb), sc = sw_snap(vc);
        t->ax = sa[0]; t->ay = sa[1];
        t->bx = sb[0]; t->by = sb[1];
        t->cx = sc[0]; t->cy = sc[1];
        t->za = a[2];  t->zb = vb[2]; t->zc = vc[2];
        t->x0 = f.x0; t->y0 = f.y0;
        t->x1 = f.x1; t->y1 = f.y1;
        uint32_t ty0 = t->y0 < 0 ? 0u : (uint32_t)t->y0;
        uint32_t ty1 = t->y1 >= SHADOW_SIZE ? (uint32_t)(SHADOW_SIZE - 1) : (uint32_t)t->y1;
        if (ty0 < min_y) min_y = ty0;
        if (ty1 > max_y) max_y = ty1;
        if (!sw_bin_rows_y(wk->bins, SW_SHADOW_STRIPS, SW_SHADOW_STRIP_H, t->y0, t->y1, idx)) return false;
    }
    *out_y0 = min_y;
    *out_y1 = max_y;
    return true;
}

static void sw_shadow_bin_job(int tid, int nthreads, void* raw) {
    (void)nthreads;
    sw_shadow_ctx_t* c = (sw_shadow_ctx_t*)raw;
    const sw_shadow_t* s = c->st->shadow;
    sw_worker_t* wk = &c->st->workers[tid];
    sw_reset_draw(wk, SW_SHADOW_STRIPS);
    uint32_t my_y0 = SHADOW_SIZE, my_y1 = 0u;
    for (;;) {
        uint32_t k = __atomic_fetch_add(&c->next_caster, 1u, __ATOMIC_RELAXED);
        if (k >= c->count) break;
        const sw_caster_t* caster = &s->casters[k];
        if (caster->is_static != c->statics) continue;
        sw_mat_t lm = sw_make_light_mat(s, &caster->model);
        if (!sw_bin_caster(wk, c->scene->nodes[caster->ni].mesh, &lm, &my_y0, &my_y1)) {
            c->failed[tid] = true;
            break;
        }
    }
    c->y0[tid] = my_y0;
    c->y1[tid] = my_y1;
}

static void sw_shadow_raster_job(int tid, int nthreads, void* raw) {
    (void)tid;
    sw_shadow_ctx_t* c = (sw_shadow_ctx_t*)raw;
    for (;;) {
        uint32_t strip = __atomic_fetch_add(&c->next_strip, 1u, __ATOMIC_RELAXED);
        if (strip >= SW_SHADOW_STRIPS) break;
        int y0 = (int)(strip * SW_SHADOW_STRIP_H), y1 = y0 + (int)SW_SHADOW_STRIP_H;
        for (int t = 0; t < nthreads; ++t) {
            const sw_worker_t* wk = &c->st->workers[t];
            const sw_bin_t* bin = &wk->bins[strip];
            for (uint32_t i = 0; i < bin->count; ++i)
                sw_raster_shadow_i32(c->st->shadow->depth, SHADOW_SIZE, y0, y1,
                                     &wk->sh_tris[bin->items[i]]);
        }
    }
}

static bool sw_raster_casters(sw_state_t* st, const ssc_scene_t* scene, uint32_t count,
                              bool statics, uint32_t* out_y0, uint32_t* out_y1) {
    sw_shadow_ctx_t c = {.st = st, .scene = scene, .count = count, .statics = statics};
    for (int t = 0; t < SW_MAX_THREADS; ++t) { c.y0[t] = SHADOW_SIZE; c.y1[t] = 0u; }
    sw_parallel_run(st, sw_shadow_bin_job, &c);
    uint32_t min_y = SHADOW_SIZE, max_y = 0u;
    int nt = st->nthreads > 0 ? st->nthreads : 1;
    for (int t = 0; t < nt; ++t) {
        if (c.failed[t]) return false;
        if (c.y0[t] <= c.y1[t]) {
            if (c.y0[t] < min_y) min_y = c.y0[t];
            if (c.y1[t] > max_y) max_y = c.y1[t];
        }
    }
    if (out_y0) *out_y0 = min_y;
    if (out_y1) *out_y1 = max_y;
    if (min_y > max_y) return true; /* no visible shadow triangles: skip raster barrier */
    sw_parallel_run(st, sw_shadow_raster_job, &c);
    return true;
}

/* Test the full projected AABB against a retained shadow-map axis. This
 * includes the two-texel guard band used for filtered shadow lookups. */
static bool sw_shadow_axis_fits(sm_vec3_t axis, sm_vec3_t offset, sm_vec3_t half, float scale) {
    float radius = fabsf(axis.x) * half.x + fabsf(axis.y) * half.y + fabsf(axis.z) * half.z;
    return (fabsf(sm_v3_dot(axis, offset)) + radius) * scale <= (SHADOW_SIZE - 4) * 0.5f;
}

static sw_shadow_t* sw_shadow_pass(sw_state_t* st, const ssc_scene_t* scene, uint32_t count) {
    if (!count) {
        if (st->shadow && scene->lights[0].enabled) st->shadow->prev_count = 0;
        return NULL;
    }
    if (!st->shadow) {
        st->shadow = (sw_shadow_t*)calloc(1, sizeof(sw_shadow_t));
        if (!st->shadow) return NULL;
    }
    sw_shadow_t* s = st->shadow;

    /* Rebuild one table from last frame's signatures before overwriting them.
     * Growing the shared allocation preserves the previous caster records. */
    if (count > s->caster_cap) {
        uint32_t cap = sw_node_capacity(count);
        sw_caster_t* p = realloc(s->casters, cap * (sizeof(*p) + 2u * sizeof(uint64_t)));
        if (!p) return NULL;
        s->casters = p;
        s->caster_cap = cap;
    }
    sw_caster_t* casters = s->casters;
    uint64_t* ht = (uint64_t*)(casters + s->caster_cap);
    uint32_t ht_size = 2u * sw_node_capacity(s->prev_count);
    memset(ht, 0, ht_size * sizeof(*ht));
    for (uint32_t i = 0; i < s->prev_count; ++i)
        *sw_ht_slot(ht, ht_size - 1u, casters[i].sig) = casters[i].sig;

    uint32_t n_casters = 0u;
    uint32_t n_static = 0u;
    uint64_t sig_xor = 0ull, sig_sum = 0ull;

    sm_vec3_t slo = sm_v3(1e9f, 1e9f, 1e9f), shi = sm_v3(-1e9f, -1e9f, -1e9f);
    sm_vec3_t dlo = sm_v3(1e9f, 1e9f, 1e9f), dhi = sm_v3(-1e9f, -1e9f, -1e9f);

    for (uint32_t i = 0; i < scene->node_count; ++i) {
        const ssc_node_t* n = &scene->nodes[i];
        if (!n->active || !n->visible || !n->mesh || !n->material.cast_shadow) continue;
        sm_mat4_t m = node_matrix(n);
        uint64_t sig = sw_caster_sig(n, &m);
        bool is_st = *sw_ht_slot(ht, ht_size - 1u, sig) != 0;
        casters[n_casters] = (sw_caster_t){sig, m, (uint16_t)i, is_st};
        if (is_st) {
            sig_xor ^= sig;
            sig_sum += sig;
            expand_node_aabb(n->mesh, &m, &slo, &shi);
            n_static++;
        } else {
            expand_node_aabb(n->mesh, &m, &dlo, &dhi);
        }
        n_casters++;
    }
    s->prev_count = n_casters;

    /* Stabilize shadow frustum on the static set (padded 4%) so moving actors
     * inside the arena do not cause shadow swimming or invalidate static_depth. */
    sm_vec3_t lo, hi;
    if (n_static > 0u) {
        sm_vec3_t mid = sm_v3_mul(sm_v3_add(slo, shi), 0.5f);
        sm_vec3_t ext = sm_v3_mul(sm_v3_sub(shi, slo), 0.52f);
        lo = sm_v3_sub(mid, ext);
        hi = sm_v3_add(mid, ext);
        if (dhi.x >= dlo.x) {
            if (dlo.x < lo.x) lo.x = dlo.x;
            if (dlo.y < lo.y) lo.y = dlo.y;
            if (dlo.z < lo.z) lo.z = dlo.z;
            if (dhi.x > hi.x) hi.x = dhi.x;
            if (dhi.y > hi.y) hi.y = dhi.y;
            if (dhi.z > hi.z) hi.z = dhi.z;
        }
    } else {
        lo = dlo; hi = dhi;
    }

    s->z = sm_v3_mul(sm_v3_norm(scene->lights[0].direction), -1.0f);
    sm_vec3_t up = fabsf(s->z.y) > 0.98f ? sm_v3(1.0f, 0.0f, 0.0f) : sm_v3(0.0f, 1.0f, 0.0f);
    s->x = sm_v3_norm(sm_v3_cross(s->z, up));
    s->y = sm_v3_cross(s->x, s->z);
    sm_vec3_t center = sm_v3_mul(sm_v3_add(lo, hi), 0.5f);
    sm_vec3_t diag = sm_v3_sub(hi, lo);
    sm_vec3_t half = sm_v3_mul(diag, 0.5f);
    sm_vec3_t offset = sm_v3_sub(center, s->origin);
    float scale = (float)(SHADOW_SIZE - 4) / fmaxf(0.001f, sqrtf(sm_v3_dot(diag, diag)));
    /* A moving extreme (e.g. swaying foliage) need not move all shadow UVs.
     * Refit on escape or significant shrink, but always rasterize moving casters. */
    if (scale > s->scale * 1.05f ||
        !sw_shadow_axis_fits(s->x, offset, half, s->scale) ||
        !sw_shadow_axis_fits(s->y, offset, half, s->scale)) {
        s->origin = center;
        s->scale = scale;
    }
    s->bias = 1.65f / s->scale;
    s->projection = sw_light_projection(s);

    uint64_t key = 14695981039346656037ull;
    key = sw_fnv1a(key, &s->z, sizeof(s->z));
    key = sw_fnv1a(key, &s->origin, sizeof(s->origin));
    key = sw_fnv1a(key, &s->scale, sizeof(s->scale));
    key = sw_fnv1a(key, &n_static, sizeof(n_static));
    key = sw_fnv1a(key, &sig_xor, sizeof(sig_xor));
    key = sw_fnv1a(key, &sig_sum, sizeof(sig_sum));

    bool reused_static = false;
    uint32_t restored_y0 = SHADOW_SIZE, restored_y1 = 0u;
    if (n_static > 0u && s->static_valid && s->static_key == key) {
        reused_static = true;
        if (s->prev_dy0 <= s->prev_dy1 && s->prev_dy1 < SHADOW_SIZE) {
            size_t off = (size_t)s->prev_dy0 * SHADOW_SIZE;
            size_t rows = (size_t)(s->prev_dy1 - s->prev_dy0 + 1u);
            memcpy(s->depth + off, s->static_depth + off, rows * SHADOW_SIZE * sizeof(float));
            restored_y0 = s->prev_dy0;
            restored_y1 = s->prev_dy1;
        }
    } else {
        fill_f32_span(s->depth, SHADOW_SIZE * SHADOW_SIZE, 1e9f);
        if (n_static > 0u) {
            s->static_valid = false;
            if (!sw_raster_casters(st, scene, n_casters, true, NULL, NULL)) return NULL;
            memcpy(s->static_depth, s->depth, sizeof(s->depth));
            s->static_key = key;
            s->static_valid = true;
        } else {
            s->static_valid = false;
        }
    }

    uint32_t cur_y0 = SHADOW_SIZE, cur_y1 = 0u;
    if (n_static < n_casters && !sw_raster_casters(st, scene, n_casters, false, &cur_y0, &cur_y1))
        return NULL;
    s->prev_dy0 = cur_y0;
    s->prev_dy1 = cur_y1;
    if (reused_static) {
        uint32_t dy0 = restored_y0 < cur_y0 ? restored_y0 : cur_y0;
        uint32_t dy1 = restored_y1 > cur_y1 ? restored_y1 : cur_y1;
        s->dirty_y0 = dy0;
        s->dirty_y1 = dy1;
    } else {
        s->dirty_y0 = 0u;
        s->dirty_y1 = SHADOW_SIZE - 1u;
    }
    ++s->gen;
    return s;
}

/* ---- Color rasterizers ---------------------------------------------------- */

static inline v4f sw_load_pairs(const float* a, const float* b) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return (v4f)vcombine_f32(vld1_f32(a), vld1_f32(b));
#else
    v4f v;
    memcpy(&v, a, 2u * sizeof(float));
    memcpy((float*)&v + 2, b, 2u * sizeof(float));
    return v;
#endif
}

/* Four bilinear shadow comparisons; the vector form of sw_occlusion. */
static inline v4f sw_occlusion4(const sw_shadow_t* map, v4f px, v4f py, v4f pz) {
    const v4f half = v4_splat(0.5f), one = v4_splat(1.0f);
    const v4f lo = v4_splat(-1.0f), hi = v4_splat((float)SHADOW_SIZE);
    const v4f bias = v4_splat(V4_ROUND_BIAS);
    const v4i bias_i = v4_splat_i(0x4B400000);
    const v4i last = v4_splat_i(SHADOW_SIZE - 1);
    const v4f u = v4_min(v4_max(px - half, lo), hi), v = v4_min(v4_max(py - half, lo), hi);
    const v4f ub = u + bias, vb = v + bias;
    v4i x = (v4i)ub - bias_i, y = (v4i)vb - bias_i;
    const v4f fx0 = ub - bias, fy0 = vb - bias;
    const v4i ox = fx0 > u, oy = fy0 > v;
    x += ox; y += oy;
    const v4i ok = (x >= 0) & (x < last) & (y >= 0) & (y < last);
    const v4i at = (y * v4_splat_i(SHADOW_SIZE) + x) & ok;
    const float *d0 = map->depth + at[0], *d1 = map->depth + at[1];
    const float *d2 = map->depth + at[2], *d3 = map->depth + at[3];
    const v4f t01 = sw_load_pairs(d0, d1), t23 = sw_load_pairs(d2, d3);
    const v4f b01 = sw_load_pairs(d0 + SHADOW_SIZE, d1 + SHADOW_SIZE);
    const v4f b23 = sw_load_pairs(d2 + SHADOW_SIZE, d3 + SHADOW_SIZE);
    const v4f z = pz - v4_splat(map->bias);
    const v4i a = __builtin_shufflevector(t01, t23, 0, 2, 4, 6) < z;
    const v4i b = __builtin_shufflevector(t01, t23, 1, 3, 5, 7) < z;
    const v4i c = __builtin_shufflevector(b01, b23, 0, 2, 4, 6) < z;
    const v4i d = __builtin_shufflevector(b01, b23, 1, 3, 5, 7) < z;
    const v4i all = a & b & c & d & ok;
    /* Most footprints lie entirely inside or outside a shadow. */
    if (!v4_bits(((a | b | c | d) & ok) ^ all)) return v4_mask(all, one);
    const v4f fu = u - (fx0 - v4_mask(ox, one));
    const v4f fv = v - (fy0 - v4_mask(oy, one));
    const v4f top = v4_mask(a, one - fu) + v4_mask(b, fu);
    const v4f bottom = v4_mask(c, one - fu) + v4_mask(d, fu);
    return v4_mask(ok, top * (one - fv) + bottom * fv);
}

/* ARGB of four pixels, channel by channel. */
static inline v4i sw_pack4(const v4f c[3], bool linear) {
    v4i q[3];
    for (int k = 0; k < 3; ++k) {
        v4f v = v4_min(v4_mask(c[k] > v4_splat(0.0f), c[k]), v4_splat(1.0f));
        q[k] = v4_round(v * v4_splat(linear ? 4096.0f : 255.0f));
        if (linear) q[k] = (v4i){g_srgb_lut[q[k][0]], g_srgb_lut[q[k][1]], g_srgb_lut[q[k][2]], g_srgb_lut[q[k][3]]};
    }
    return v4_splat_i((int32_t)0xFF000000u) | (q[0] << 16) | (q[1] << 8) | q[2];
}

/* Opaque lit triangle, four pixels at a time. Groups start at multiples of
 * four, and the integer edges reject the lanes outside of the triangle. */
SW_HOT void sw_raster_wide(
    uint32_t* fb, float* zbuf, uint32_t w, int sy0, int sy1, const sw_tri_t* t,
    const sw_shadow_t* map, sw_receiver_t* capture, bool perspective) {
    const int x0 = t->x0 & ~3, x1 = t->x1;
    const int y0 = t->y0 < sy0 ? sy0 : t->y0, y1 = t->y1 > sy1 - 1 ? sy1 - 1 : t->y1;
    if (y0 > y1) return;

    sw_edges_t e;
    const int32_t area = sw_edges(sw_snap(v4_load(t->pos[0])), sw_snap(v4_load(t->pos[1])),
                                  sw_snap(v4_load(t->pos[2])), x0, y0, &e);
    if (area <= 0) return;
    const bool shadowed = map && (t->flags & SW_TF_RECEIVE_SHADOW);
    const bool lin = (t->flags & SW_TF_LINEAR_RGB) != 0u;
    const sw_bary_t l = sw_bary(&e, area);

    /* Attributes over w are linear on screen. */
    float col[3][4], sh[3][4];
    for (int i = 0; i < 3; ++i) {
        const v4f iw = perspective ? v4_splat(t->pos[i][3]) : v4_splat(1.0f);
        v4_store(col[i], v4_load(t->col[i]) * iw);
        if (shadowed) v4_store(sh[i], v4_load(t->shadow[i]) * iw);
    }
    v4f prow = sw_mix(t->pos, l.at), crow = sw_mix(col, l.at), srow = shadowed ? sw_mix(sh, l.at) : prow;
    const v4f pdx = sw_mix(t->pos, l.dx), cdx = sw_mix(col, l.dx), sdx = shadowed ? sw_mix(sh, l.dx) : pdx;
    const v4f pdy = sw_mix(t->pos, l.dy), cdy = sw_mix(col, l.dy), sdy = shadowed ? sw_mix(sh, l.dy) : pdy;
    const v4f zdx = v4_lane(pdx, 2), wdx = perspective ? v4_lane(pdx, 3) : v4_splat(0.0f);
    const v4f cd0 = v4_lane(cdx, 0), cd1 = v4_lane(cdx, 1), cd2 = v4_lane(cdx, 2);
    const v4f sd0 = shadowed ? v4_lane(sdx, 0) : zdx;
    const v4f sd1 = shadowed ? v4_lane(sdx, 1) : zdx;
    const v4f sd2 = shadowed ? v4_lane(sdx, 2) : zdx;
    const v4i ramp = {0, 1, 2, 3};
    const v4i edge[3] = {ramp * v4_splat_i(e.dx[0]), ramp * v4_splat_i(e.dx[1]), ramp * v4_splat_i(e.dx[2])};
    const v4i step[3] = {v4_splat_i(e.dx[0] * 4), v4_splat_i(e.dx[1] * 4), v4_splat_i(e.dx[2] * 4)};
    const v4f four = v4_splat(4.0f), one = v4_splat(1.0f);
    const v4f zstep4 = zdx * four;

    for (int y = y0; y <= y1; ++y, e.w[0] += e.dy[0], e.w[1] += e.dy[1], e.w[2] += e.dy[2],
         prow += pdy, crow += cdy, srow += sdy) {
        int x = x0;
        int32_t w0 = e.w[0], w1 = e.w[1], w2 = e.w[2];
        if (x1 - x0 >= 8 && (w0 | w1 | w2) < 0) {
            const int skip = sw_first_covered(e.w, e.dx, x1 - x0 + 1) & ~3;
            x += skip;
            w0 += e.dx[0] * skip; w1 += e.dx[1] * skip; w2 += e.dx[2] * skip;
        }
        /* Hoist all lane broadcasts out of the horizontal span loop (v4_lane is opaque). */
        const v4f zrow = v4_lane(prow, 2);
        const v4f wrow = perspective ? v4_lane(prow, 3) : one;
        const v4f cr0 = v4_lane(crow, 0), cr1 = v4_lane(crow, 1), cr2 = v4_lane(crow, 2);
        const v4f sr0 = shadowed ? v4_lane(srow, 0) : zrow;
        const v4f sr1 = shadowed ? v4_lane(srow, 1) : zrow;
        const v4f sr2 = shadowed ? v4_lane(srow, 2) : zrow;
        v4i v0 = v4_splat_i(w0) + edge[0], v1 = v4_splat_i(w1) + edge[1], v2 = v4_splat_i(w2) + edge[2];
        v4f off = v4_splat((float)(x - x0)) + (v4f){0.0f, 1.0f, 2.0f, 3.0f};
        v4f z = zrow + zdx * off;
        const size_t line = (size_t)y * w;
        bool hit = false;
        for (; x <= x1; x += 4, v0 += step[0], v1 += step[1], v2 += step[2], off += four, z += zstep4) {
            const v4i inside = (v0 | v1 | v2) >= 0;
            if (!v4_bits(inside)) {
                if (hit) break;
                continue;
            }
            hit = true;
            /* The last group of a row may reach past the right border. */
            float zedge[4];
            uint32_t cedge[4];
            const size_t lanes = w - (uint32_t)x;
            const bool whole = lanes >= 4u;
            float* zp = zbuf + line + x;
            uint32_t* cp = fb + line + x;
            if (!whole) {
                memset(zedge, 0, sizeof(zedge));
                memset(cedge, 0, sizeof(cedge));
                memcpy(zedge, zp, lanes * sizeof(*zp));
                memcpy(cedge, cp, lanes * sizeof(*cp));
                zp = zedge; cp = cedge;
            }
            const v4f old = v4_load(zp);
            const v4i pass = inside & (z < old);
            if (!v4_bits(pass)) continue;
            v4_store(zp, v4_select(pass, z, old));

            const v4f persp = perspective ? one / (wrow + wdx * off) : one;
            v4f c[3] = {cr0 + cd0 * off, cr1 + cd1 * off, cr2 + cd2 * off};
            if (perspective) { c[0] *= persp; c[1] *= persp; c[2] *= persp; }
            if (shadowed) {
                v4f m0 = sr0 + sd0 * off, m1 = sr1 + sd1 * off, m2 = sr2 + sd2 * off;
                if (perspective) { m0 *= persp; m1 *= persp; m2 *= persp; }
                if (capture) {
                    for (int i = 0; i < 4; ++i)
                        if (pass[i]) capture[line + (size_t)(x + i)] =
                            (sw_receiver_t){m0[i], m1[i], m2[i], c[0][i], c[1][i], c[2][i], 0};
                } else {
                    const v4f k = one - v4_splat(0.67f) * sw_occlusion4(map, m0, m1, m2);
                    c[0] *= k; c[1] *= k; c[2] *= k;
                }
            }
            if (!capture) {
                v4i dst;
                memcpy(&dst, cp, sizeof(dst));
                dst = (v4i)v4_select(pass, (v4f)sw_pack4(c, lin), (v4f)dst);
                memcpy(cp, &dst, sizeof(dst));
            }
            if (!whole) {
                memcpy(zbuf + line + x, zedge, lanes * sizeof(*zp));
                memcpy(fb + line + x, cedge, lanes * sizeof(*cp));
            }
        }
    }
}

/* Opaque triangle with screen-linear color, optionally shadowed. */
static void sw_raster_affine_opaque_i32(uint32_t* fb, float* zbuf, uint32_t w,
                                        int sy0, int sy1, const sw_tri_t* t,
                                        const sw_shadow_t* map, sw_receiver_t* capture) {
    int x0 = t->x0, x1 = t->x1;
    int y0 = t->y0 < sy0 ? sy0 : t->y0;
    int y1 = t->y1 > sy1 - 1 ? sy1 - 1 : t->y1;
    if (y0 > y1 || x0 > x1) return;

    sw_edges_t e;
    int32_t area = sw_edges(sw_snap(v4_load(t->pos[0])), sw_snap(v4_load(t->pos[1])),
                            sw_snap(v4_load(t->pos[2])), x0, y0, &e);
    if (area <= 0) return;
    const sw_bary_t l = sw_bary(&e, area);
    v4f crow = sw_mix(t->col, l.at);
    const v4f cdx = sw_mix(t->col, l.dx), cdy = sw_mix(t->col, l.dy);
    const bool rec_sh = (map != NULL) && ((t->flags & SW_TF_RECEIVE_SHADOW) != 0u);
    const bool lin    = (t->flags & SW_TF_LINEAR_RGB) != 0u;

    if (!rec_sh) {
        for (int y = y0; y <= y1; ++y) {
            uint32_t* frow = fb + (size_t)y * w;
            float*    zrow = zbuf + (size_t)y * w;
            int32_t w0 = e.w[0], w1 = e.w[1], w2 = e.w[2];
            v4f c = crow;
            bool hit = false;
            for (int x = x0; x <= x1; ++x) {
                if ((w0 | w1 | w2) >= 0) {
                    hit = true;
                    if (c[3] < zrow[x]) {
                        zrow[x] = c[3];
                        frow[x] = sw_pack(c, lin);
                    }
                } else if (hit) {
                    break;
                }
                w0 += e.dx[0]; w1 += e.dx[1]; w2 += e.dx[2];
                c += cdx;
            }
            e.w[0] += e.dy[0]; e.w[1] += e.dy[1]; e.w[2] += e.dy[2];
            crow += cdy;
        }
        return;
    }

    v4f srow = sw_mix(t->shadow, l.at);
    const v4f sdx = sw_mix(t->shadow, l.dx), sdy = sw_mix(t->shadow, l.dy);
    for (int y = y0; y <= y1; ++y) {
        uint32_t* frow = fb + (size_t)y * w;
        float*    zrow = zbuf + (size_t)y * w;
        int32_t w0 = e.w[0], w1 = e.w[1], w2 = e.w[2];
        v4f c = crow, sh = srow;
        bool hit = false;
        for (int x = x0; x <= x1; ++x) {
            if ((w0 | w1 | w2) >= 0) {
                hit = true;
                if (c[3] < zrow[x]) {
                    zrow[x] = c[3];
                    if (capture) {
                        capture[(size_t)y * w + x] = (sw_receiver_t){sh[0], sh[1], sh[2], c[0], c[1], c[2], 0};
                    } else {
                        float k = 1.0f - 0.67f * sw_occlusion(map, sh[0], sh[1], sh[2]);
                        frow[x] = sw_pack(c * v4_splat(k), lin);
                    }
                }
            } else if (hit) {
                break;
            }
            w0 += e.dx[0]; w1 += e.dx[1]; w2 += e.dx[2];
            c += cdx;
            sh += sdx;
        }
        e.w[0] += e.dy[0]; e.w[1] += e.dy[1]; e.w[2] += e.dy[2];
        crow += cdy;
        srow += sdy;
    }
}

/* General exact perspective-correct / effect / translucent / large-span rasterizer. */
static void sw_raster_general(uint32_t* fb, float* zbuf, uint32_t w,
                              int sy0, int sy1, const sw_tri_t* t,
                              const ssc_node_t* node, const sw_shadow_t* map,
                              const ssc_scene_t* scene, const sw_norm_light_t* lights,
                              sw_receiver_t* capture) {
    const float time_sec = scene->time_sec;
    int x0 = t->x0, x1 = t->x1;
    int y0 = t->y0 < sy0 ? sy0 : t->y0;
    int y1 = t->y1 > sy1 - 1 ? sy1 - 1 : t->y1;
    if (y0 > y1 || x0 > x1) return;

    int64_t ax = (int64_t)llroundf(t->pos[0][0] * 16.0f), ay = (int64_t)llroundf(t->pos[0][1] * 16.0f);
    int64_t bx = (int64_t)llroundf(t->pos[1][0] * 16.0f), by = (int64_t)llroundf(t->pos[1][1] * 16.0f);
    int64_t cx = (int64_t)llroundf(t->pos[2][0] * 16.0f), cy = (int64_t)llroundf(t->pos[2][1] * 16.0f);
    int64_t area_i = (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    if (area_i <= 0) return;

    int64_t dx0 = (cy - by) * 16, dy0 = (bx - cx) * 16;
    int64_t dx1 = (ay - cy) * 16, dy1 = (cx - ax) * 16;
    int64_t dx2 = (by - ay) * 16, dy2 = (ax - bx) * 16;
    int64_t b0 = (dx0 > 0 || (dx0 == 0 && dy0 > 0)) ? 0 : -1;
    int64_t b1 = (dx1 > 0 || (dx1 == 0 && dy1 > 0)) ? 0 : -1;
    int64_t b2 = (dx2 > 0 || (dx2 == 0 && dy2 > 0)) ? 0 : -1;

    int64_t px0 = (int64_t)x0 * 16 + 8, py0 = (int64_t)y0 * 16 + 8;
    int64_t w0_row = (px0 - bx) * (cy - by) - (py0 - by) * (cx - bx) + b0;
    int64_t w1_row = (px0 - cx) * (ay - cy) - (py0 - cy) * (ax - cx) + b1;
    int64_t w2_row = (px0 - ax) * (by - ay) - (py0 - ay) * (bx - ax) + b2;

    const v4f inv_area = v4_splat(1.0f / (float)area_i);
    const bool hologram = (t->flags & SW_TF_HOLOGRAM) != 0u;
    const bool blend    = (t->flags & SW_TF_BLEND) != 0u;
    const bool additive = (t->flags & SW_TF_ADDITIVE) != 0u;
    const bool rec_sh   = (map != NULL) && ((t->flags & SW_TF_RECEIVE_SHADOW) != 0u);
    const bool catcher  = (t->flags & SW_TF_CATCHER) != 0u;
    const bool effect   = (t->flags & SW_TF_HAS_EFFECT) != 0u;
    const bool lin      = (t->flags & SW_TF_LINEAR_RGB) != 0u;
    const int  holo_off = hologram ? (int)(time_sec * 30.0f) : 0;
    const ssc_material_t* mat = &node->material;
    const ssc_texture_t* tex = mat->texture;

    /* Interpolating a constant through 1/w can round e.g. 50% red down to
     * 127 instead of 128. The fourth lane holds depth, not a color. */
    const v4f base = v4_load(t->col[0]);
    const v4i same_rgb = (base == v4_load(t->col[1])) & (base == v4_load(t->col[2]));
    const bool constant = v4_bits(same_rgb | (v4i){0, 0, 0, -1}) == UINT64_MAX;

    /* Fast path for constant-color blended quads & camera-facing glow billboards
     * (particles, HP bars, rings, flashes): hoists sRGB conversion out of the
     * pixel loop and eliminates per-pixel 1/w division. */
    if (blend && constant && !rec_sh && !tex && !hologram &&
        (!effect || mat->shade == SSC_SHADE_GLOW)) {
        bool can_fast = !effect;
        if (effect) {
            float w0v = t->pos[0][3], w1v = t->pos[1][3], w2v = t->pos[2][3];
            float wmin = fminf(fminf(w0v, w1v), w2v);
            float wmax = fmaxf(fmaxf(w0v, w1v), w2v);
            can_fast = (wmin > 0.0f && wmax <= wmin * 1.05f);
        }
        if (can_fast) {
            const float sr = lin ? (float)srgb_u8(base[0]) : clamp01(base[0]) * 255.0f;
            const float sg = lin ? (float)srgb_u8(base[1]) : clamp01(base[1]) * 255.0f;
            const float sb = lin ? (float)srgb_u8(base[2]) : clamp01(base[2]) * 255.0f;
            const float inv_a = 1.0f / (float)area_i;
            const float l0dx = (float)dx0 * inv_a, l1dx = (float)dx1 * inv_a, l2dx = (float)dx2 * inv_a;
            const float zdx = t->pos[0][2] * l0dx + t->pos[1][2] * l1dx + t->pos[2][2] * l2dx;
            if (!effect) {
                const float alpha = clamp01(mat->opacity);
                if (alpha <= 0.001f) return;
                const float sa_r = sr * alpha, sa_g = sg * alpha, sa_b = sb * alpha;
                const float k_bg = additive ? 1.0f : (1.0f - alpha);
                for (int y = y0; y <= y1; ++y, w0_row += dy0, w1_row += dy1, w2_row += dy2) {
                    int64_t w0 = w0_row, w1 = w1_row, w2 = w2_row;
                    int start = x0;
                    if (x1 - x0 >= 96 && (w0 | w1 | w2) < 0) {
                        int64_t skip = 0;
                        const int64_t edges[] = {w0, w1, w2}, steps[] = {dx0, dx1, dx2};
                        for (int i = 0; i < 3; ++i) {
                            if (edges[i] >= 0) continue;
                            if (steps[i] <= 0) { skip = x1 - x0 + 1; break; }
                            int64_t n = 1 + (-1 - edges[i]) / steps[i];
                            if (n > skip) skip = n;
                        }
                        if (skip > x1 - x0) continue;
                        start += (int)skip;
                        w0 += dx0 * skip; w1 += dx1 * skip; w2 += dx2 * skip;
                    }
                    uint32_t* frow = fb + (size_t)y * w;
                    float*    zrow = zbuf + (size_t)y * w;
                    float z = ((float)(w0 - b0) * t->pos[0][2] +
                               (float)(w1 - b1) * t->pos[1][2] +
                               (float)(w2 - b2) * t->pos[2][2]) * inv_a;
                    bool hit = false;
                    for (int x = start; x <= x1; ++x, w0 += dx0, w1 += dx1, w2 += dx2, z += zdx) {
                        if ((w0 | w1 | w2) < 0) { if (hit) break; continue; }
                        hit = true;
                        if (!(z < zrow[x])) continue;
                        uint32_t bg = frow[x];
                        float or_ = sa_r + (float)((bg >> 16) & 255u) * k_bg;
                        float og_ = sa_g + (float)((bg >> 8)  & 255u) * k_bg;
                        float ob_ = sa_b + (float)( bg        & 255u) * k_bg;
                        uint32_t ur = or_ >= 255.0f ? 255u : (uint32_t)(or_ + 0.5f);
                        uint32_t ug = og_ >= 255.0f ? 255u : (uint32_t)(og_ + 0.5f);
                        uint32_t ub = ob_ >= 255.0f ? 255u : (uint32_t)(ob_ + 0.5f);
                        frow[x] = 0xFF000000u | (ur << 16) | (ug << 8) | ub;
                    }
                }
                return;
            }
            /* SSC_SHADE_GLOW affine billboard particle */
            const float base_op = mat->opacity;
            if (base_op <= 0.001f) return;
            const float lxdx = t->local[0][0] * l0dx + t->local[1][0] * l1dx + t->local[2][0] * l2dx;
            const float lydx = t->local[0][1] * l0dx + t->local[1][1] * l1dx + t->local[2][1] * l2dx;
            for (int y = y0; y <= y1; ++y, w0_row += dy0, w1_row += dy1, w2_row += dy2) {
                int64_t w0 = w0_row, w1 = w1_row, w2 = w2_row;
                int start = x0;
                if (x1 - x0 >= 96 && (w0 | w1 | w2) < 0) {
                    int64_t skip = 0;
                    const int64_t edges[] = {w0, w1, w2}, steps[] = {dx0, dx1, dx2};
                    for (int i = 0; i < 3; ++i) {
                        if (edges[i] >= 0) continue;
                        if (steps[i] <= 0) { skip = x1 - x0 + 1; break; }
                        int64_t n = 1 + (-1 - edges[i]) / steps[i];
                        if (n > skip) skip = n;
                    }
                    if (skip > x1 - x0) continue;
                    start += (int)skip;
                    w0 += dx0 * skip; w1 += dx1 * skip; w2 += dx2 * skip;
                }
                uint32_t* frow = fb + (size_t)y * w;
                float*    zrow = zbuf + (size_t)y * w;
                const float f0 = (float)(w0 - b0) * inv_a;
                const float f1 = (float)(w1 - b1) * inv_a;
                const float f2 = (float)(w2 - b2) * inv_a;
                float z  = f0 * t->pos[0][2]   + f1 * t->pos[1][2]   + f2 * t->pos[2][2];
                float lx = f0 * t->local[0][0] + f1 * t->local[1][0] + f2 * t->local[2][0];
                float ly = f0 * t->local[0][1] + f1 * t->local[1][1] + f2 * t->local[2][1];
                bool hit = false;
                for (int x = start; x <= x1; ++x, w0 += dx0, w1 += dx1, w2 += dx2, z += zdx, lx += lxdx, ly += lydx) {
                    if ((w0 | w1 | w2) < 0) { if (hit) break; continue; }
                    hit = true;
                    float r2 = lx * lx + ly * ly;
                    if (r2 >= 0.25f) continue;
                    if (!(z < zrow[x])) continue;
                    float k = 1.0f - 4.0f * r2;
                    float k2 = k * k;
                    float alpha = base_op * k2 * k2;
                    if (alpha <= 0.001f) continue;
                    if (alpha > 1.0f) alpha = 1.0f;
                    uint32_t bg = frow[x];
                    float k_bg = additive ? 1.0f : (1.0f - alpha);
                    float or_ = sr * alpha + (float)((bg >> 16) & 255u) * k_bg;
                    float og_ = sg * alpha + (float)((bg >> 8)  & 255u) * k_bg;
                    float ob_ = sb * alpha + (float)( bg        & 255u) * k_bg;
                    uint32_t ur = or_ >= 255.0f ? 255u : (uint32_t)(or_ + 0.5f);
                    uint32_t ug = og_ >= 255.0f ? 255u : (uint32_t)(og_ + 0.5f);
                    uint32_t ub = ob_ >= 255.0f ? 255u : (uint32_t)(ob_ + 0.5f);
                    frow[x] = 0xFF000000u | (ur << 16) | (ug << 8) | ub;
                }
            }
            return;
        }
    }

    /* Attributes over w are linear on screen. Every row restarts from exact
     * integer weights and the pixel offset is exact, so nothing accumulates. */
    float col[3][4], shadow[3][4], local[3][4], uv[3][4];
    for (uint32_t i = 0; i < 3; ++i) {
        v4f iw = v4_splat(t->pos[i][3]);
        v4_store(col[i], v4_load(t->col[i]) * iw);
        if (rec_sh) v4_store(shadow[i], v4_load(t->shadow[i]) * iw);
        if (effect) v4_store(local[i], v4_load(t->local[i]) * iw);
        if (tex) {
            const ssc_mesh_t* mesh = node->mesh;
            uint32_t j = (i && (t->flags & SW_TF_SWAP_BC)) ? 3u - i : i;
            const ssc_vertex_t* src = &mesh->vertices[ssc_mesh_index(mesh, t->tex_first + j)];
            v4_store(uv[i], (v4f){src->u, src->v, 0.0f, 0.0f} * iw);
        }
    }
    const v4f ldx = (v4f){(float)dx0, (float)dx1, (float)dx2, 0.0f} * inv_area;
    const v4f pdx = sw_mix(t->pos, ldx), cdx = sw_mix(col, ldx);
    const v4f sdx = rec_sh ? sw_mix(shadow, ldx) : pdx;

    for (int y = y0; y <= y1; ++y, w0_row += dy0, w1_row += dy1, w2_row += dy2) {
        if (hologram && (((y + holo_off) & 3) == 0)) continue;
        int64_t w0 = w0_row, w1 = w1_row, w2 = w2_row;
        int start = x0;
        /* For broad triangles (notably shadow catchers), jump to the first
         * possible covered sample using the same biased integer edges. */
        if (x1 - x0 >= 96 && (w0 | w1 | w2) < 0) {
            int64_t skip = 0;
            const int64_t edges[] = {w0, w1, w2}, steps[] = {dx0, dx1, dx2};
            for (int i = 0; i < 3; ++i) {
                if (edges[i] >= 0) continue;
                if (steps[i] <= 0) { skip = x1 - x0 + 1; break; }
                int64_t n = 1 + (-1 - edges[i]) / steps[i];
                if (n > skip) skip = n;
            }
            if (skip > x1 - x0) continue;
            start += (int)skip;
            w0 += dx0 * skip; w1 += dx1 * skip; w2 += dx2 * skip;
        }
        uint32_t* frow = fb + (size_t)y * w;
        float*    zrow = zbuf + (size_t)y * w;
        const v4f lrow = (v4f){(float)(w0 - b0), (float)(w1 - b1), (float)(w2 - b2), 0.0f} * inv_area;
        const v4f prow = sw_mix(t->pos, lrow), crow = sw_mix(col, lrow);
        const v4f shrow = rec_sh ? sw_mix(shadow, lrow) : prow;
        const v4f one = v4_splat(1.0f);
        v4f off = v4_splat(0.0f);
        bool hit = false;

        for (int x = start; x <= x1; ++x, w0 += dx0, w1 += dx1, w2 += dx2, off += one) {
            if ((w0 | w1 | w2) < 0) {
                if (hit) break;
                continue;
            }
            hit = true;
            v4f p = prow + pdx * off; /* screen x, y, depth, 1/w */
            if (!(p[2] < zrow[x])) continue;
            if (!blend) zrow[x] = p[2];
            const v4f persp = one / v4_lane(p, 3);
            v4f c = constant ? base : (crow + cdx * off) * persp;

            if (mat->shade == SSC_SHADE_OCEAN || mat->shade == SSC_SHADE_SKY) {
                float visibility = 1.f;
                if (rec_sh) {
                    v4f sh = (shrow + sdx * off) * persp;
                    visibility -= sw_occlusion(map, sh[0], sh[1], sh[2]);
                }
                v4f coord = effect ? sw_mix(local, (lrow + ldx * off) * persp) : v4_splat(0.f);
                sm_vec3_t rgb = sw_marine_pixel(scene, lights, mat, c, coord, visibility);
                frow[x] = pack_argb_linear(sw_film(rgb.x), sw_film(rgb.y), sw_film(rgb.z));
                continue;
            }
            float alpha = mat->opacity;
            if (rec_sh) {
                v4f sh = (shrow + sdx * off) * persp;
                if (catcher) {
                    alpha *= sw_occlusion(map, sh[0], sh[1], sh[2]);
                    if (blend && alpha <= 0.001f) continue;
                }
                if (capture) {
                    capture[(size_t)y * w + x] = (sw_receiver_t){sh[0], sh[1], sh[2], c[0], c[1], c[2], 0};
                    continue;
                }
                if (!catcher) c *= v4_splat(1.0f - 0.67f * sw_occlusion(map, sh[0], sh[1], sh[2]));
            }
            if (!blend && !effect && !tex) {
                frow[x] = sw_pack(c, lin);
                continue;
            }
            float r = c[0], g = c[1], bl = c[2];
            const v4f bary = (lrow + ldx * off) * persp;
            if (effect) {
                v4f lp = sw_mix(local, bary);
                alpha *= sw_effect(mat->shade, sm_v3(lp[0], lp[1], lp[2]), time_sec, &r, &g, &bl);
            }
            if (tex) {
                v4f st = sw_mix(uv, bary);
                sm_vec3_t rgb = ssc_texture_sample(tex, st[0], st[1]);
                r *= rgb.x; g *= rgb.y; bl *= rgb.z;
            }
            if (!blend) {
                frow[x] = lin ? pack_argb_linear(r, g, bl) : pack_argb(r, g, bl);
                continue;
            }
            alpha = clamp01(alpha);
            if (alpha > 0.001f) {
                float sr = lin ? ((float)srgb_u8(r)  * (1.0f / 255.0f)) : clamp01(r);
                float sg = lin ? ((float)srgb_u8(g)  * (1.0f / 255.0f)) : clamp01(g);
                float sb = lin ? ((float)srgb_u8(bl) * (1.0f / 255.0f)) : clamp01(bl);
                uint32_t bg = frow[x];
                float k = (additive ? 1.0f : (1.0f - alpha)) * (1.0f / 255.0f);
                float or_ = sr * alpha + (float)((bg >> 16) & 255u) * k;
                float og_ = sg * alpha + (float)((bg >> 8)  & 255u) * k;
                float ob_ = sb * alpha + (float)( bg        & 255u) * k;
                frow[x] = pack_argb(or_, og_, ob_);
            }
        }
    }
}

/* ---- Parallel Vertex Transform + Frustum/Backface Cull + Strip Binning --- */

typedef struct sw_prep_ctx {
    sw_state_t*            st;
    const ssc_scene_t*     scene;
    const sw_shadow_t*     shadow;
    const sw_norm_light_t* lights;
    sm_mat4_t              vp;
    float                  half_w, half_h;
    uint32_t               width, height;
    uint32_t               num_strips, strip_h;
    uint32_t               opaque_count;
    uint32_t               next_opaque;
    uint32_t               next_strip;
    uint64_t               view_key, shadow_key;
    uint32_t               cache_count;
    uint32_t               layer_begin, layer_end;
    bool                   layer_build, layer_linear;
    bool                   failed[SW_MAX_THREADS];
    uint32_t               reused[SW_MAX_THREADS];
    uint32_t*              dst_argb;
} sw_prep_ctx_t;

/* Per-node constants for lighting four vertices at once. */
typedef struct {
    const sw_norm_light_t* lights;
    const ssc_material_t*  mat;
    v4f normal[3];            /* inverse-transpose columns, sign applied */
    v4f eye[3], sky[3], ground[3], albedo[3], emissive[3], rim[3];
    v4f diffuse, specular, shininess, metallic;
    bool view, pbr, rim_on;
} sw_lighting_t;

static inline v4f sw_dot4(const v4f a[3], const v4f b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void sw_splat3(v4f out[3], sm_vec3_t v) {
    out[0] = v4_splat(v.x);
    out[1] = v4_splat(v.y);
    out[2] = v4_splat(v.z);
}

static void sw_lighting_init(sw_lighting_t* s, const ssc_scene_t* scene,
                             const sw_norm_light_t* lights, const ssc_material_t* mat,
                             const sm_vec3_t normal[3]) {
    s->lights = lights;
    s->mat = mat;
    s->pbr = mat->shade != SSC_SHADE_LAMBERT;
    s->rim_on = mat->rim_strength > 0.001f;
    s->view = s->pbr || s->rim_on;
    for (int i = 0; i < 3; ++i) s->normal[i] = (v4f){normal[i].x, normal[i].y, normal[i].z, 0.0f};
    sw_splat3(s->eye, scene->camera.position);
    sw_splat3(s->sky, scene->ambient_sky);
    sw_splat3(s->ground, scene->ambient_ground);
    sw_splat3(s->albedo, mat->albedo);
    sw_splat3(s->emissive, mat->emissive);
    sw_splat3(s->rim, sm_v3_mul(scene->ambient_sky, 1.4f * mat->rim_strength));
    float rough = mat->roughness < 0.06f ? 0.06f : (mat->roughness > 1.0f ? 1.0f : mat->roughness);
    s->diffuse = v4_splat(1.0f - 0.45f * mat->metallic);
    s->specular = v4_splat((0.18f + 0.72f * mat->metallic) * (1.15f - 0.65f * rough));
    s->shininess = v4_splat(4.0f + (1.0f - rough) * (1.0f - rough) * 96.0f);
    s->metallic = v4_splat(mat->metallic);
}

/* Lambert and PBR lighting, equivalent to sw_shade_vertex. */
static void sw_light_vertices(const sw_lighting_t* s, const ssc_vertex_t* const src[4],
                              sw_pvert_t* const dst[4]) {
    const v4f zero = v4_splat(0.0f), one = v4_splat(1.0f);
    v4f n[4], base[3], view[3] = {zero, zero, zero}, ndv = zero;
    for (int i = 0; i < 4; ++i) {
        v4f v = v4_load(&src[i]->normal.x);
        n[i] = s->normal[0] * v4_lane(v, 0) + s->normal[1] * v4_lane(v, 1) + s->normal[2] * v4_lane(v, 2);
    }
    v4_transpose(&n[0], &n[1], &n[2], &n[3]);
    v4f len = v4_sqrt(sw_dot4(n, n));
    v4i degenerate = len < v4_splat(1e-6f);
    v4f inv = one / v4_max(len, v4_splat(1e-6f));
    n[0] = v4_select(degenerate, zero, n[0] * inv);
    n[1] = v4_select(degenerate, one, n[1] * inv);
    n[2] = v4_select(degenerate, zero, n[2] * inv);

    for (int k = 0; k < 3; ++k) base[k] = s->albedo[k];
    if (s->mat->use_vertex_color) {
        /* Start at v so that the last vertex is never overread. */
        v4f c[4];
        for (int i = 0; i < 4; ++i) c[i] = v4_load(&src[i]->v);
        v4_transpose(&c[0], &c[1], &c[2], &c[3]);
        for (int k = 0; k < 3; ++k) base[k] *= c[k + 1];
    }
    if (s->view) {
        v4f w[4];
        for (int i = 0; i < 4; ++i) w[i] = v4_load(dst[i]->world);
        v4_transpose(&w[0], &w[1], &w[2], &w[3]);
        for (int k = 0; k < 3; ++k) view[k] = s->eye[k] - w[k];
        v4f il = one / v4_max(v4_sqrt(sw_dot4(view, view)), v4_splat(1e-6f));
        for (int k = 0; k < 3; ++k) view[k] *= il;
        ndv = sw_dot4(n, view);
        ndv = v4_max(ndv, -ndv);
    }

    const v4f hemi = n[1] * v4_splat(0.5f) + v4_splat(0.5f);
    v4f light[3], spec[3] = {zero, zero, zero};
    for (int k = 0; k < 3; ++k) light[k] = s->ground[k] + (s->sky[k] - s->ground[k]) * hemi;
    for (int li = 0; li < SSC_MAX_LIGHTS && s->lights[li].enabled; ++li) {
        const sw_norm_light_t* L = &s->lights[li];
        v4f ndl = sw_dot4(n, L->vdir);
        v4i facing = ndl > zero;
        if (!v4_bits(facing)) continue;
        v4f d = v4_mask(facing, ndl) * s->diffuse;
        for (int k = 0; k < 3; ++k) light[k] += L->vcol[k] * d;
        if (!s->pbr) continue;
        v4f h[3];
        for (int k = 0; k < 3; ++k) h[k] = L->vdir[k] + view[k];
        v4f ndh = sw_dot4(n, h) / v4_max(v4_sqrt(sw_dot4(h, h)), v4_splat(1e-6f));
        ndh = v4_min(v4_max(ndh, zero), one);
        v4f sp = v4_mask(facing, v4_pow01(ndh, s->shininess) * s->specular);
        for (int k = 0; k < 3; ++k) spec[k] += L->vcol[k] * sp;
    }

    v4f out[4];
    for (int k = 0; k < 3; ++k) {
        out[k] = base[k] * light[k] + s->emissive[k];
        if (s->pbr) out[k] += spec[k] * (one + s->metallic * (base[k] - one));
    }
    if (s->rim_on) {
        v4f rim = v4_pow01(v4_max(one - ndv, zero), v4_splat(2.8f));
        for (int k = 0; k < 3; ++k) out[k] += s->rim[k] * rim;
    }
    if (!s->mat->linear_rgb) {
        for (int k = 0; k < 3; ++k) {
            v4f c = out[k] / (one + v4_splat(0.18f) * out[k]);
            out[k] = v4_min(v4_max(c, zero), one);
        }
    }
    out[3] = zero;
    v4_transpose(&out[0], &out[1], &out[2], &out[3]);
    for (int i = 0; i < 4; ++i) v4_store(dst[i]->col, out[i]);
}

static inline v4f sw_dot3(v4f a, v4f b) {
    const v4f p = a * b;
    return v4_lane(p, 0) + v4_lane(p, 1) + v4_lane(p, 2);
}

static inline v4f sw_vertex_rgb(const ssc_mesh_t* mesh, uint32_t i) {
    const ssc_vertex_t* v = &mesh->vertices[i];
    return (v4f){v->r, v->g, v->b, 0.0f};
}

/* Albedo times the Lambert light on a face, before emission. */
static inline v4f sw_face_lambert(const ssc_scene_t* scene, const sw_norm_light_t* lights,
                                  const ssc_material_t* mat, const sw_pvert_t* a,
                                  const sw_pvert_t* b, const sw_pvert_t* c, bool double_side) {
    const v4f pa = v4_load(a->world), u = v4_load(b->world) - pa, v = v4_load(c->world) - pa;
    const v4f k = u * __builtin_shufflevector(v, v, 1, 2, 0, 3) - __builtin_shufflevector(u, u, 1, 2, 0, 3) * v;
    v4f n = __builtin_shufflevector(k, k, 1, 2, 0, 3);
    n *= v4_splat(1.0f) / v4_max(v4_sqrt(sw_dot3(n, n)), v4_splat(1e-20f));
    if (double_side) {
        const v4f eye = {scene->camera.position.x, scene->camera.position.y, scene->camera.position.z, 0.0f};
        n = v4_select(sw_dot3(n, eye - pa) < v4_splat(0.0f), -n, n);
    }
    const v4f sky = {scene->ambient_sky.x, scene->ambient_sky.y, scene->ambient_sky.z, 0.0f};
    const v4f ground = {scene->ambient_ground.x, scene->ambient_ground.y, scene->ambient_ground.z, 0.0f};
    v4f l = ground + (sky - ground) * (v4_lane(n, 1) * v4_splat(0.5f) + v4_splat(0.5f));
    for (int i = 0; i < SSC_MAX_LIGHTS && lights[i].enabled; ++i) {
        const v4f dir = {lights[i].dir.x, lights[i].dir.y, lights[i].dir.z, 0.0f};
        const v4f color = {lights[i].col_int.x, lights[i].col_int.y, lights[i].col_int.z, 0.0f};
        l += color * v4_max(sw_dot3(n, dir), v4_splat(0.0f));
    }
    return l * (v4f){mat->albedo.x, mat->albedo.y, mat->albedo.z, 0.0f};
}

static bool sw_process_node(const sw_prep_ctx_t* pc, uint16_t ni,
                            sw_worker_t* scratch,
                            sw_tri_t** tri_arr, uint32_t* tri_count, uint32_t* tri_cap,
                            sw_bin_t* bins,
                            uint32_t* out_draws, uint32_t* out_verts,
                            uint32_t* out_sub_tris, uint32_t* out_ren_tris) {
    const ssc_scene_t* scene = pc->scene;
    const ssc_node_t* node = &scene->nodes[ni];
    const ssc_mesh_t* mesh = node->mesh;
    const ssc_material_t* mat = &node->material;
    if (mesh->vertex_count == 0u || mesh->index_count < 3u) return true;

    sm_mat4_t model = node_matrix(node);
    sm_mat4_t mvp = matrix_mul(&pc->vp, &model);

    const uint32_t tri_total = mesh->index_count / 3u, vert_total = mesh->vertex_count;
    (*out_draws)++;
    (*out_verts) += vert_total;
    (*out_sub_tris) += tri_total;

    if (node_frustum_culled(mesh, &mvp)) return true;
    /* A single large mesh need not allocate its vertex pool on every thread. */
    if (!sw_ensure_pverts(scratch, vert_total)) return false;
    sw_pvert_t* pverts = scratch->pverts;
    uint8_t* marks = scratch->marks;

    const bool wire        = (mat->shade == SSC_SHADE_WIREFRAME);
    const bool hologram    = (mat->shade == SSC_SHADE_HOLOGRAM);
    const bool ocean       = (mat->shade == SSC_SHADE_OCEAN);
    const bool sky_dome    = (mat->shade == SSC_SHADE_SKY);
    const bool double_side = mat->double_sided || hologram || sky_dome;
    const bool flat        = mat->flat;
    const bool need_shadow = (pc->shadow != NULL) && mat->receive_shadow;
    const bool has_effect  = (mat->shade >= SSC_SHADE_GLOW && mat->shade != SSC_SHADE_CATCHER && !sky_dome);
    const bool need_wnrm   = !flat && mat->shade != SSC_SHADE_UNLIT && (mat->shade < SSC_SHADE_GLOW || ocean);
    const bool need_wpos   = flat || ocean || sky_dome || (!flat && mat->shade != SSC_SHADE_UNLIT &&
                                      mat->shade != SSC_SHADE_NORMALS && mat->shade < SSC_SHADE_GLOW &&
                                      !(mat->shade == SSC_SHADE_LAMBERT && mat->rim_strength <= 0.001f));
    const bool lit4        = need_wnrm && !hologram && !ocean && !sky_dome && mat->shade != SSC_SHADE_NORMALS;
    /* Opaque triangles with plain interpolated color use the 32-bit rasterizers. */
    const bool simple      = !wire && !mat->texture && !mat->blend && !has_effect && !hologram && !ocean && !sky_dome;

    /* Inverse-transpose columns, with the sign of the determinant. */
    sm_vec3_t normal[3] = {sm_v3(1, 0, 0), sm_v3(0, 1, 0), sm_v3(0, 0, 1)};
    if (need_wnrm) {
        sm_vec3_t x = sm_m4_mul_dir(model, sm_v3(1, 0, 0));
        sm_vec3_t y = sm_m4_mul_dir(model, sm_v3(0, 1, 0));
        sm_vec3_t z = sm_m4_mul_dir(model, sm_v3(0, 0, 1));
        normal[0] = sm_v3_cross(y, z);
        normal[1] = sm_v3_cross(z, x);
        normal[2] = sm_v3_cross(x, y);
        if (sm_v3_dot(x, normal[0]) < 0.0f)
            for (int i = 0; i < 3; ++i) normal[i] = sm_v3_mul(normal[i], -1.0f);
    }
    sw_lighting_t lighting = {0};
    if (lit4) sw_lighting_init(&lighting, scene, pc->lights, mat, normal);

    const sw_mat_t clip_mat = sw_mat(&mvp), world_mat = sw_mat(&model);
    sw_mat_t light_mat = {0};
    if (need_shadow) light_mat = sw_make_light_mat(pc->shadow, &model);
    const sm_vec3_t cam_pos = scene->camera.position;

    /* Step 1: project every vertex. */
    {
        const v4f scale = {pc->half_w, -pc->half_h, 1.0f, 0.0f}, center = {pc->half_w, pc->half_h, 0.0f, 0.0f};
        const v4f one = v4_splat(1.0f), near_w = v4_splat(0.05f);
        const v4i last = {0, 0, 0, -1};
        for (uint32_t vi = 0; vi < vert_total; ++vi) {
            v4f clip = sw_transform(&clip_mat, &mesh->vertices[vi]);
            v4f cw = v4_lane(clip, 3), inv_w = one / cw;
            v4f pos = center + clip * inv_w * scale;
            v4_store(pverts[vi].pos, v4_mask(cw > near_w, v4_select(last, inv_w, pos)));
        }
        memset(marks, 0, vert_total);
    }

    const uint16_t base_flags =
        (need_shadow ? SW_TF_RECEIVE_SHADOW : 0u) |
        (has_effect ? SW_TF_HAS_EFFECT : 0u) |
        (mat->linear_rgb ? SW_TF_LINEAR_RGB : 0u) |
        (mat->blend ? SW_TF_BLEND : 0u) |
        (mat->additive ? SW_TF_ADDITIVE : 0u) |
        ((mat->shade == SSC_SHADE_CATCHER) ? SW_TF_CATCHER : 0u) |
        (hologram ? SW_TF_HOLOGRAM : 0u);
    const bool fast_flat_lambert = flat && mat->shade == SSC_SHADE_LAMBERT && mat->linear_rgb;
    const v4i limit = sw_limit(pc->width, pc->height);

    for (uint32_t first = 0; first < tri_total; first += SW_FACE_BLOCK) {
        sw_face_t* faces = scratch->block->faces;
        uint32_t* lit = scratch->block->lit;
        uint32_t nfaces = 0u, nlit = 0u;
        const uint32_t end = tri_total - first < SW_FACE_BLOCK ? tri_total : first + SW_FACE_BLOCK;

        /* Step 2: cull, and queue each vertex of a visible triangle once. */
        for (uint32_t ti = first; ti < end; ++ti) {
            const uint32_t ia = ssc_mesh_index(mesh, ti * 3u);
            const uint32_t ib = ssc_mesh_index(mesh, ti * 3u + 1u);
            const uint32_t ic = ssc_mesh_index(mesh, ti * 3u + 2u);
            if (ia >= vert_total || ib >= vert_total || ic >= vert_total) continue;
            const v4f a = v4_load(pverts[ia].pos), b = v4_load(pverts[ib].pos), c = v4_load(pverts[ic].pos);
            const v4f lo = v4_min(v4_min(a, b), c);
            if (((v4i)lo)[3] <= 0) continue; /* behind the near limit */

            sw_face_t* f = &faces[nfaces];
            f->v[0] = ia; f->v[1] = ib; f->v[2] = ic;
            f->index = ti;
            if (!wire) {
                if (!sw_cull(a, b, c, lo, double_side, limit, f)) continue;
                if (simple && sw_misses_samples(a, b, c, f)) continue;
            }
            ++nfaces;
            for (int i = 0; i < 3; ++i) {
                uint32_t vi = f->v[i];
                if (!marks[vi]) { marks[vi] = 1u; lit[nlit++] = vi; }
            }
        }

        /* Step 3: attributes and lighting for queued vertices, in fours. */
        for (uint32_t k = 0; k < nlit; k += 4u) {
            const ssc_vertex_t* src[4];
            sw_pvert_t* dst[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                /* Repeat the last vertex to fill a partial group. */
                uint32_t vi = lit[k + i < nlit ? k + i : nlit - 1u];
                const ssc_vertex_t* v = src[i] = &mesh->vertices[vi];
                sw_pvert_t* pv = dst[i] = &pverts[vi];
                if (need_wpos) v4_store(pv->world, sw_transform(&world_mat, v));
                if (need_shadow) v4_store(pv->shadow, sw_transform(&light_mat, v));
                if (ocean) {
                    v4_store(pv->local, v4_load(pv->world));
                    pv->local[3] = v->u;
                } else if (has_effect) {
                    sm_vec3_t p = (mat->shade == SSC_SHADE_WATER) ? sm_v3(v->r, v->g, v->b) : v->pos;
                    v4_store(pv->local, (v4f){p.x, p.y, p.z, 0.0f});
                } else if (wire && mat->texture) {
                    v4_store(pv->local, (v4f){v->u, v->v, 0.0f, 0.0f});
                }
            }
            if (flat) continue;
            if (lit4) { sw_light_vertices(&lighting, src, dst); continue; }
            for (uint32_t i = 0; i < 4u && k + i < nlit; ++i) {
                const ssc_vertex_t* v = src[i];
                float* col = dst[i]->col;
                sm_vec3_t wnrm = sm_v3(0, 1, 0), wpos = sm_v3(0, 0, 0);
                if (need_wpos) wpos = sm_v3(dst[i]->world[0], dst[i]->world[1], dst[i]->world[2]);
                if (need_wnrm)
                    wnrm = sm_v3_norm(sm_v3_add(sm_v3_mul(normal[0], v->normal.x),
                                      sm_v3_add(sm_v3_mul(normal[1], v->normal.y), sm_v3_mul(normal[2], v->normal.z))));
                sw_shade_vertex(scene, pc->lights, mat, v, wpos, wnrm, cam_pos, &col[0], &col[1], &col[2]);
            }
        }

        /* Step 4: store visible triangles and bin them by strip. */
        for (uint32_t fi = 0; fi < nfaces; ++fi) {
            const sw_face_t* f = &faces[fi];
            const sw_pvert_t *a = &pverts[f->v[0]], *b = &pverts[f->v[1]], *c = &pverts[f->v[2]];
            v4f ca, cb, cc;
            if (!flat) {
                ca = v4_load(a->col); cb = v4_load(b->col); cc = v4_load(c->col);
            } else if (fast_flat_lambert) {
                ca = cb = cc = sw_face_lambert(scene, pc->lights, mat, a, b, c, double_side);
                if (mat->use_vertex_color) {
                    const v4f em = {mat->emissive.x, mat->emissive.y, mat->emissive.z, 0.0f};
                    ca = ca * sw_vertex_rgb(mesh, f->v[0]) + em;
                    cb = cb * sw_vertex_rgb(mesh, f->v[1]) + em;
                    cc = cc * sw_vertex_rgb(mesh, f->v[2]) + em;
                } else {
                    ca += (v4f){mat->emissive.x, mat->emissive.y, mat->emissive.z, 0.0f};
                    cb = cc = ca;
                }
            } else {
                const ssc_vertex_t *va = &mesh->vertices[f->v[0]], *vb = &mesh->vertices[f->v[1]], *vc = &mesh->vertices[f->v[2]];
                sm_vec3_t pa = sm_v3(a->world[0], a->world[1], a->world[2]);
                sm_vec3_t pb = sm_v3(b->world[0], b->world[1], b->world[2]);
                sm_vec3_t pd = sm_v3(c->world[0], c->world[1], c->world[2]);
                sm_vec3_t n = sm_v3_norm(sm_v3_cross(sm_v3_sub(pb, pa), sm_v3_sub(pd, pa)));
                if (double_side && sm_v3_dot(n, sm_v3_sub(cam_pos, pa)) < 0.0f) n = sm_v3_mul(n, -1.0f);
                float o[3][4] = {{0}};
                sw_shade_vertex(scene, pc->lights, mat, va, pa, n, cam_pos, &o[0][0], &o[0][1], &o[0][2]);
                sw_shade_vertex(scene, pc->lights, mat, vb, pb, n, cam_pos, &o[1][0], &o[1][1], &o[1][2]);
                sw_shade_vertex(scene, pc->lights, mat, vc, pd, n, cam_pos, &o[2][0], &o[2][1], &o[2][2]);
                ca = v4_load(o[0]); cb = v4_load(o[1]); cc = v4_load(o[2]);
            }

            if (wire) {
                v4f m = (ca + cb + cc) * v4_splat(0.333f);
                sm_vec3_t rgb = sm_v3(clamp01(m[0] + 0.15f), clamp01(m[1] + 0.25f), clamp01(m[2] + 0.30f));
                sw_draw_line(pc->dst_argb, pc->width, pc->height, a, b, mat, rgb);
                sw_draw_line(pc->dst_argb, pc->width, pc->height, b, c, mat, rgb);
                sw_draw_line(pc->dst_argb, pc->width, pc->height, c, a, mat, rgb);
                (*out_ren_tris)++;
                continue;
            }

            /* Swap B and C of a backface so stored winding is always positive. */
            const bool swapped = f->area_bits < 0;
            if (swapped) {
                const sw_pvert_t* tmp = b; b = c; c = tmp;
                v4f tc = cb; cb = cc; cc = tc;
            }

            const uint32_t idx = *tri_count;
            sw_tri_t* dst = sw_push_tri_slot(tri_arr, tri_count, tri_cap);
            if (!dst) return false;
            const v4f pa = v4_load(a->pos), pb = v4_load(b->pos), pd = v4_load(c->pos);
            v4_store(dst->pos[0], pa); v4_store(dst->pos[1], pb); v4_store(dst->pos[2], pd);
            /* Depth travels with the color in the unused lane. */
            v4_store(dst->col[0], ca); memcpy(&dst->col[0][3], &a->pos[2], sizeof(float));
            v4_store(dst->col[1], cb); memcpy(&dst->col[1][3], &b->pos[2], sizeof(float));
            v4_store(dst->col[2], cc); memcpy(&dst->col[2][3], &c->pos[2], sizeof(float));
            if (need_shadow) {
                v4_store(dst->shadow[0], v4_load(a->shadow));
                v4_store(dst->shadow[1], v4_load(b->shadow));
                v4_store(dst->shadow[2], v4_load(c->shadow));
            }
            if (has_effect) {
                v4_store(dst->local[0], v4_load(a->local));
                v4_store(dst->local[1], v4_load(b->local));
                v4_store(dst->local[2], v4_load(c->local));
            }
            dst->node_idx = ni;
            dst->x0 = f->x0; dst->y0 = f->y0;
            dst->x1 = f->x1; dst->y1 = f->y1;

            uint16_t tflags = base_flags;
            if (f->fits_i32) tflags |= SW_TF_INT32_EDGE;
            if (mat->texture) {
                dst->tex_first = f->index * 3u;
                if (swapped) tflags |= SW_TF_SWAP_BC;
            } else if (simple && f->fits_i32) {
                const v4i color_lanes = {0, 0, 0, -1};
                if (!need_shadow && v4_bits(((ca == cb) & (cb == cc)) | color_lanes) == UINT64_MAX) {
                    tflags |= SW_TF_FLAT_CONST;
                    dst->flat_argb = sw_pack(ca, mat->linear_rgb);
                } else if (f->x1 - f->x0 < 24 && f->y1 - f->y0 < 24) {
                    tflags |= SW_TF_AFFINE;
                } else {
                    v4f wmin = v4_min(v4_min(pa, pb), pd), wmax = v4_max(v4_max(pa, pb), pd);
                    if (wmax[3] <= wmin[3] * 1.05f) tflags |= SW_TF_AFFINE;
                }
                if (!(tflags & SW_TF_FLAT_CONST) && f->x1 - f->x0 >= SW_WIDE_MIN) tflags |= SW_TF_WIDE;
            }
            dst->flags = tflags;

            if (!sw_bin_rows(bins, pc->num_strips, pc->strip_h, dst, idx)) return false;
            (*out_ren_tris)++;
        }
    }
    return true;
}

static void sw_free_draw(sw_worker_t* wk) {
    free(wk->pverts);
    free(wk->marks);
    free(wk->block);
    free(wk->tris);
    free(wk->sh_tris);
    free(wk->sort_in);
    free(wk->sort_out);
    free(wk->sort_z);
    free(wk->sort_bkt);
    for (int s = 0; s < SW_MAX_STRIPS; ++s) free(wk->bins[s].items);
    memset(wk, 0, sizeof(*wk));
}

static void sw_prep_opaque_job(int tid, int nthreads, void* raw) {
    sw_prep_ctx_t* pc = (sw_prep_ctx_t*)raw;
    sw_worker_t* wk = &pc->st->workers[tid];
    sw_reset_draw(wk, pc->num_strips);

    /* Runs of neighbouring nodes keep the merge in the raster stage short. */
    uint32_t batch = pc->opaque_count / (16u * (uint32_t)nthreads);
    batch = batch < 1u ? 1u : (batch > 16u ? 16u : batch);
    uint32_t idx = 0u, end = 0u;
    for (;; ++idx) {
        if (idx == end) {
            idx = __atomic_fetch_add(&pc->next_opaque, batch, __ATOMIC_RELAXED);
            if (idx >= pc->opaque_count) break;
            end = pc->opaque_count - idx < batch ? pc->opaque_count : idx + batch;
        }
        uint16_t ni = pc->st->refs[idx].ni;
        uint8_t slot = pc->st->refs[idx].cache_slot;
        sw_worker_t* out = wk;
        sw_cached_draw_t* entry = NULL;
        if (slot) {
            /* Each slot is owned by exactly one job until the raster barrier.
             * Shadow depth is sampled live; only its projection enters the key. */
            entry = &pc->st->cache[slot - 1u];
            const ssc_node_t* node = &pc->scene->nodes[ni];
            sm_mat4_t model = node_matrix(node);
            uint64_t key = node->material.receive_shadow ? pc->shadow_key : pc->view_key;
            uint64_t geometry = sw_caster_sig(node, &model);
            key = sw_fnv1a(key, &geometry, sizeof(geometry));
            key = sw_fnv1a(key, &ni, sizeof(ni));
            key = sw_fnv1a(key, &node->material, sizeof(node->material));
            out = &entry->draw;
            if (entry->valid && entry->key == key) {
                pc->reused[tid] += out->tris_submitted;
                continue;
            }
            entry->key = key;
            sw_reset_draw(out, pc->num_strips);
        }
        bool ok = sw_process_node(pc, ni, wk,
                        &out->tris, &out->tri_count, &out->tri_cap,
                        out->bins,
                        &out->draw_calls, &out->verts_submitted,
                        &out->tris_submitted, &out->tris_rendered);
        if (entry) entry->valid = ok;
        if (!ok) { pc->failed[tid] = true; break; }
    }
}

static const sw_worker_t* sw_draw_at(const sw_state_t* st, uint32_t i, uint32_t cached) {
    return i < cached ? &st->cache[i].draw : &st->workers[i - cached];
}

/* A 2x2 shadow lookup can also read the right/bottom neighbour of its
 * tile. Mark the previous row/column too when an 8x8 depth tile changes. */
static void sw_changed_tiles(sw_light_tiles_t* tiles, const sw_shadow_t* shadow, bool build) {
    const float* depth = shadow->depth;
    memset(tiles->dirty, 0, sizeof(tiles->dirty));
    if (build) {
        memcpy(tiles->previous, depth, sizeof(tiles->previous));
        tiles->last_gen = shadow->gen;
        return;
    }
    uint32_t y_begin = 0u, y_end = SHADOW_SIZE;
    if (tiles->last_gen + 1ull == shadow->gen) {
        if (shadow->dirty_y0 > shadow->dirty_y1) {
            tiles->last_gen = shadow->gen;
            return;
        }
        y_begin = shadow->dirty_y0;
        y_end = shadow->dirty_y1 + 1u;
        if (y_end > SHADOW_SIZE) y_end = SHADOW_SIZE;
    }
    tiles->last_gen = shadow->gen;
    for (uint32_t y = y_begin; y < y_end; ++y) {
        for (uint32_t x = 0; x < SHADOW_SIZE; x += SW_LIGHT_TILE) {
            uint32_t off = y * SHADOW_SIZE + x;
            float* prev = tiles->previous + off;
            const float* curr = depth + off;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t a = vld1q_f32(curr), b = vld1q_f32(curr+4);
            uint32x4_t same = vandq_u32(vceqq_f32(a, vld1q_f32(prev)),
                                         vceqq_f32(b, vld1q_f32(prev+4)));
            if (v4_bits((v4i)same) == UINT64_MAX) continue;
            vst1q_f32(prev, a);
            vst1q_f32(prev+4, b);
#else
            if (!memcmp(prev, curr, SW_LIGHT_TILE*sizeof(float))) continue;
            memcpy(prev, curr, SW_LIGHT_TILE*sizeof(float));
#endif
            uint32_t tile = y / SW_LIGHT_TILE * SW_LIGHT_COLS + x / SW_LIGHT_TILE;
            tiles->dirty[tile] = true;
            if (x) tiles->dirty[tile-1] = true;
            if (y && y % SW_LIGHT_TILE == 0) {
                tiles->dirty[tile-SW_LIGHT_COLS] = true;
                if (x) tiles->dirty[tile-SW_LIGHT_COLS-1] = true;
            }
        }
    }
}

/* Keep a single contiguous run in the original draw order (including
 * equal-depth tie breaks). Only build after two identical submissions.
 * Bound the optional allocation to 42 MiB, even for large SSAA targets. */
static void sw_plan_layer(sw_prep_ctx_t* pc) {
    sw_state_t* st = pc->st;
    sw_layer_t* layer = &st->layer;
    const uint32_t count = pc->width * pc->height;
    uint32_t first = 0, last = 0, best = 0;
    bool linear = false;
    if (pc->shadow && count <= SW_LAYER_MAX_PIXELS) {
        for (uint32_t i = 0; i < pc->cache_count; ) {
            uint32_t start = i, tris = 0;
            bool lin = false;
            while (i < pc->cache_count) {
                const sw_cached_draw_t* e = &st->cache[i];
                const sw_worker_t* d = &e->draw;
                if (!e->valid || !d->tri_count || d->tris_submitted < 4096u) break;
                const ssc_material_t* m = &pc->scene->nodes[d->tris[0].node_idx].material;
                if (m->texture || !m->receive_shadow || m->shade >= SSC_SHADE_GLOW ||
                    (i != start && m->linear_rgb != lin)) break;
                lin = m->linear_rgb;
                tris += d->tris_submitted;
                i++;
            }
            if (tris > best) { best = tris; first = start; last = i; linear = lin; }
            if (i == start) ++i;
        }
    }
    if (best < 16384u) {
        layer->valid = false;
        layer->key = 0;
        return;
    }
    uint64_t key = pc->shadow_key;
    for (uint32_t i = first; i < last; ++i)
        key = sw_fnv1a(key, &st->cache[i].key, sizeof(uint64_t));
    if (key != layer->key) {
        layer->key = key;
        layer->valid = false;
        return;
    }
    if (count > layer->capacity) {
        free(layer->tiles);
        layer->capacity = 0;
        layer->valid = false;
        layer->tiles = malloc(sizeof(*layer->tiles) + count * SW_LAYER_PIXEL_BYTES);
        if (!layer->tiles) return;
        layer->depth = (float*)(layer->tiles + 1);
        layer->color = (uint32_t*)(layer->depth + count);
        layer->pixels = (sw_receiver_t*)(layer->color + count);
        layer->capacity = count;
    }
    pc->layer_begin = first;
    pc->layer_end = last;
    pc->layer_build = !layer->valid;
    pc->layer_linear = linear;
    sw_changed_tiles(layer->tiles, pc->shadow, pc->layer_build);
}

static inline uint32_t sw_receiver_color(const sw_prep_ctx_t* pc, const sw_receiver_t* p) {
    float k = 1.0f - 0.67f * sw_occlusion(pc->shadow, p->sx, p->sy, p->sz);
    return pc->layer_linear ? pack_argb_linear(p->r*k, p->g*k, p->b*k)
                            : pack_argb(p->r*k, p->g*k, p->b*k);
}

static void sw_apply_layer(const sw_prep_ctx_t* pc, uint32_t strip, uint32_t begin, uint32_t end) {
    const sw_layer_t* layer = &pc->st->layer;
    float* zbuf = pc->st->zbuf;
    uint32_t* head = layer->tiles->head[strip];
    if (pc->layer_build) {
        /* Each strip owns its reverse index, so no cross-worker atomics.
         * Index every receiver even when a moving foreground occludes it. */
        memset(head, 0, SW_LIGHT_TILES * sizeof(*head));
        for (uint32_t i = begin; i < end; ++i) {
            if (layer->depth[i] >= 1e9f) { layer->color[i] = 0; continue; }
            sw_receiver_t* p = &layer->pixels[i];
            layer->color[i] = sw_receiver_color(pc, p);
            unsigned x = (unsigned)(int)(p->sx - 0.5f), y = (unsigned)(int)(p->sy - 0.5f);
            if (x >= SHADOW_SIZE-1 || y >= SHADOW_SIZE-1) continue;
            unsigned tile = y / SW_LIGHT_TILE * SW_LIGHT_COLS + x / SW_LIGHT_TILE;
            p->next = head[tile];
            head[tile] = i + 1u;
        }
    } else {
        for (uint32_t t = 0; t < SW_LIGHT_TILES; ++t) {
            if (!layer->tiles->dirty[t]) continue;
            for (uint32_t j = head[t]; j; j = layer->pixels[j-1].next)
                layer->color[j-1] = sw_receiver_color(pc, &layer->pixels[j-1]);
        }
    }
    uint32_t i = begin;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4u <= end; i += 4u) {
        float32x4_t src = vld1q_f32(layer->depth+i), dst = vld1q_f32(zbuf+i);
        uint32x4_t mask = vcltq_f32(src, dst);
        if (!v4_bits((v4i)mask)) continue;
        vst1q_f32(zbuf+i, vbslq_f32(mask, src, dst));
        vst1q_u32(pc->dst_argb+i, vbslq_u32(mask, vld1q_u32(layer->color+i), vld1q_u32(pc->dst_argb+i)));
    }
#endif
    for (; i < end; ++i) {
        if (layer->depth[i] >= zbuf[i]) continue;
        zbuf[i] = layer->depth[i];
        pc->dst_argb[i] = layer->color[i];
    }
}

/* Out of line, so the loop over small triangles stays compact. */
static __attribute__((noinline)) void sw_raster_wide_affine(const sw_prep_ctx_t* pc, float* depth, int sy0, int sy1,
                                                            const sw_tri_t* t, sw_receiver_t* capture) {
    sw_raster_wide(pc->dst_argb, depth, pc->width, sy0, sy1, t, pc->shadow, capture, false);
}

static __attribute__((noinline)) void sw_raster_wide_exact(const sw_prep_ctx_t* pc, float* depth, int sy0, int sy1,
                                                           const sw_tri_t* t, sw_receiver_t* capture) {
    sw_raster_wide(pc->dst_argb, depth, pc->width, sy0, sy1, t, pc->shadow, capture, true);
}

SW_HOT void sw_raster_opaque(const sw_prep_ctx_t* pc, int sy0, int sy1,
                                    const sw_tri_t* t, bool retained) {
    sw_state_t* st = pc->st;
    float* depth = retained ? st->layer.depth : st->zbuf;
    sw_receiver_t* capture = retained ? st->layer.pixels : NULL;
    if (t->flags & SW_TF_FLAT_CONST) {
        sw_raster_flat_const_i32(pc->dst_argb, st->zbuf, pc->width, sy0, sy1, t);
    } else if (t->flags & SW_TF_WIDE) {
        if (t->flags & SW_TF_AFFINE)
            sw_raster_wide_affine(pc, depth, sy0, sy1, t, capture);
        else
            sw_raster_wide_exact(pc, depth, sy0, sy1, t, capture);
    } else if (t->flags & SW_TF_AFFINE) {
        sw_raster_affine_opaque_i32(pc->dst_argb, depth, pc->width, sy0, sy1, t, pc->shadow, capture);
    } else {
        sw_raster_general(pc->dst_argb, depth, pc->width, sy0, sy1, t,
                          &pc->scene->nodes[t->node_idx], pc->shadow, pc->scene, pc->lights, capture);
    }
}

/* Node of the i-th triangle in a strip, UINT32_MAX past the end. */
static inline uint32_t sw_bin_node(const sw_worker_t* wk, uint32_t strip, uint32_t i) {
    const sw_bin_t* bin = &wk->bins[strip];
    return i < bin->count ? wk->tris[bin->items[i]].node_idx : UINT32_MAX;
}

static bool sw_ensure_sort_scratch(sw_worker_t* wk, uint32_t need) {
    if (need <= wk->sort_cap) return true;
    uint32_t cap = wk->sort_cap ? wk->sort_cap : 1024u;
    while (cap < need) cap *= 2u;
    const sw_tri_t** a = (const sw_tri_t**)realloc(wk->sort_in,  (size_t)cap * sizeof(*a));
    if (!a) return false;
    wk->sort_in = a;
    const sw_tri_t** b = (const sw_tri_t**)realloc(wk->sort_out, (size_t)cap * sizeof(*b));
    if (!b) return false;
    wk->sort_out = b;
    float* z = (float*)realloc(wk->sort_z, (size_t)cap * sizeof(*z));
    if (!z) return false;
    wk->sort_z = z;
    uint8_t* k = (uint8_t*)realloc(wk->sort_bkt, (size_t)cap * sizeof(*k));
    if (!k) return false;
    wk->sort_bkt = k;
    wk->sort_cap = cap;
    return true;
}

static void sw_raster_strip_job(int tid, int nthreads, void* raw) {
    sw_prep_ctx_t* pc = (sw_prep_ctx_t*)raw;
    sw_state_t* st = pc->st;
    sw_worker_t* my_wk = &st->workers[tid];
    const ssc_scene_t* scene = pc->scene;
    uint32_t* fb = pc->dst_argb;
    float* zbuf = st->zbuf;
    const uint32_t w = pc->width, h = pc->height;
    const sw_shadow_t* shadow = pc->shadow;
    const bool has_layer = pc->layer_begin < pc->layer_end;
    const sw_clear_ctx_t clear = {
        .fb = fb, .zbuf = zbuf, .w = w, .h = h,
        .top_argb = scene->bg_top_argb, .bot_argb = scene->bg_bottom_argb,
        .show_grid = scene->show_grid
    };

    for (;;) {
        uint32_t s = __atomic_fetch_add(&pc->next_strip, 1u, __ATOMIC_RELAXED);
        if (s >= pc->num_strips) break;
        int sy0 = (int)(s * pc->strip_h);
        int sy1 = (int)((s + 1u) * pc->strip_h);
        if (sy1 > (int)h) sy1 = (int)h;
        if (sy0 >= sy1) continue;
        /* This worker owns the strip until blending finishes. Clear it
         * locally to avoid a separate dispatch and full-frame barrier. */
        sw_clear_strip(&clear, sy0, sy1);

        /* Pass 0: opaque triangles.
         * When a retained receiver layer is active, preserve its capture/apply
         * order; otherwise unify cached and dynamic draws into one adaptive
         * 64-bucket front-to-back pass (preserving submission order within
         * each depth band) so foreground geometry rejects background shading
         * and shadow lookups via Early-Z. */
        uint32_t total_tris = 0u;
        for (int t = 0; t < nthreads; ++t) total_tris += st->workers[t].bins[s].count;
        uint32_t cache_tris = 0u;
        if (!has_layer) {
            for (uint32_t ci = 0; ci < pc->cache_count; ++ci)
                cache_tris += st->cache[ci].draw.bins[s].count;
        }
        const bool sort_all = !has_layer && (total_tris + cache_tris > 16u) &&
                              sw_ensure_sort_scratch(my_wk, total_tris + cache_tris);

        if (has_layer || !sort_all) {
            for (uint32_t ci = 0; ci < pc->cache_count; ++ci) {
                bool retained = ci >= pc->layer_begin && ci < pc->layer_end;
                if (retained && !pc->layer_build) {
                    sw_apply_layer(pc, s, sy0*w, sy1*w);
                    ci = pc->layer_end - 1;
                    continue;
                }
                if (retained && ci == pc->layer_begin)
                    fill_f32_span(st->layer.depth + sy0*w, (sy1-sy0)*w, 1e9f);
                const sw_worker_t* wk = &st->cache[ci].draw;
                const sw_bin_t* bin = &wk->bins[s];
                for (uint32_t bi = 0; bi < bin->count; ++bi)
                    sw_raster_opaque(pc, sy0, sy1, &wk->tris[bin->items[bi]], retained);
                if (retained && ci+1 == pc->layer_end) sw_apply_layer(pc, s, sy0*w, sy1*w);
            }
        }

        uint32_t next[SW_MAX_THREADS] = {0}, node[SW_MAX_THREADS];
        for (int t = 0; t < nthreads; ++t) node[t] = sw_bin_node(&st->workers[t], s, 0u);
        if (sort_all || (total_tris > 16u && sw_ensure_sort_scratch(my_wk, total_tris))) {
            const sw_tri_t** ordered = my_wk->sort_in;
            const sw_tri_t** sorted  = my_wk->sort_out;
            float* zkey = my_wk->sort_z;
            uint8_t* bkt = my_wk->sort_bkt;
            uint32_t counts[64] = {0};
            uint32_t n = 0u;
            float z_lo = 1e9f, z_hi = -1e9f;
            uint32_t ci = sort_all ? 0u : pc->cache_count;
            uint32_t cnode = UINT32_MAX;
            while (ci < pc->cache_count && st->cache[ci].draw.bins[s].count == 0u) ++ci;
            if (ci < pc->cache_count) cnode = sw_bin_node(&st->cache[ci].draw, s, 0u);

            for (;;) {
                int pick = 0;
                uint32_t limit = cnode;
                for (int t = 1; t < nthreads; ++t) {
                    if (node[t] < node[pick]) {
                        if (node[pick] < limit) limit = node[pick];
                        pick = t;
                    } else if (node[t] < limit) {
                        limit = node[t];
                    }
                }
                if (cnode < node[pick]) {
                    const sw_worker_t* wk = &st->cache[ci].draw;
                    const sw_bin_t* bin = &wk->bins[s];
                    for (uint32_t bi = 0; bi < bin->count; ++bi) {
                        const sw_tri_t* tri = &wk->tris[bin->items[bi]];
                        const float zm = (tri->pos[0][2] + tri->pos[1][2] + tri->pos[2][2]) * 0.33333334f;
                        ordered[n] = tri; zkey[n] = zm;
                        if (zm < z_lo) z_lo = zm;
                        if (zm > z_hi) z_hi = zm;
                        ++n;
                    }
                    ++ci;
                    while (ci < pc->cache_count && st->cache[ci].draw.bins[s].count == 0u) ++ci;
                    cnode = (ci < pc->cache_count) ? sw_bin_node(&st->cache[ci].draw, s, 0u) : UINT32_MAX;
                    continue;
                }
                if (node[pick] == UINT32_MAX) break;
                const sw_worker_t* wk = &st->workers[pick];
                do {
                    const sw_tri_t* tri = &wk->tris[wk->bins[s].items[next[pick]]];
                    const float zm = (tri->pos[0][2] + tri->pos[1][2] + tri->pos[2][2]) * 0.33333334f;
                    ordered[n] = tri; zkey[n] = zm;
                    if (zm < z_lo) z_lo = zm;
                    if (zm > z_hi) z_hi = zm;
                    ++n;
                    node[pick] = sw_bin_node(wk, s, ++next[pick]);
                } while (node[pick] < limit);
            }
            const float span = z_hi - z_lo;
            if (span > 1e-6f) {
                const float inv_span = 63.0f / span;
                for (uint32_t i = 0; i < n; ++i) {
                    int b = (int)((zkey[i] - z_lo) * inv_span);
                    if (b < 0) b = 0; else if (b > 63) b = 63;
                    bkt[i] = (uint8_t)b;
                    counts[b]++;
                }
                uint32_t off[64];
                uint32_t acc = 0u;
                for (int b = 0; b < 64; ++b) { off[b] = acc; acc += counts[b]; }
                for (uint32_t i = 0; i < n; ++i) sorted[off[bkt[i]]++] = ordered[i];
                for (uint32_t i = 0; i < n; ++i)
                    sw_raster_opaque(pc, sy0, sy1, sorted[i], false);
            } else {
                for (uint32_t i = 0; i < n; ++i)
                    sw_raster_opaque(pc, sy0, sy1, ordered[i], false);
            }
        } else {
            for (;;) {
                /* Stay on one worker until another one holds an earlier node. */
                int pick = 0;
                uint32_t limit = UINT32_MAX;
                for (int t = 1; t < nthreads; ++t) {
                    if (node[t] < node[pick]) { limit = node[pick]; pick = t; }
                    else if (node[t] < limit) limit = node[t];
                }
                if (node[pick] == UINT32_MAX) break;
                const sw_worker_t* wk = &st->workers[pick];
                do {
                    sw_raster_opaque(pc, sy0, sy1, &wk->tris[wk->bins[s].items[next[pick]]], false);
                    node[pick] = sw_bin_node(wk, s, ++next[pick]);
                } while (node[pick] < limit);
            }
        }

        /* Pass 1: ordered transparent/blended triangles. */
        const sw_bin_t* bbin = &st->blend_bins[s];
        const sw_tri_t* btris = st->blend_tris;
        for (uint32_t bi = 0; bi < bbin->count; ++bi) {
            const sw_tri_t* t = &btris[bbin->items[bi]];
            sw_raster_general(fb, zbuf, w, sy0, sy1, t,
                              &scene->nodes[t->node_idx], shadow, scene, pc->lights, NULL);
        }
    }
}

/* ---- Parallel NEON Edge Smoothing & 2x2 SSAA Resolve --------------------- */

static inline int sw_luma4(uint32_t c) {
    return (int)((5u * ((c >> 16) & 255u) + 9u * ((c >> 8) & 255u) + 2u * (c & 255u)) >> 2);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline int32x4_t sw_luma4_neon(uint32x4_t c) {
    const uint32x4_t mask = vdupq_n_u32(255);
    uint32x4_t v = vshlq_n_u32(vandq_u32(c, mask), 1);
    v = vmlaq_n_u32(v, vandq_u32(vshrq_n_u32(c, 8), mask), 9);
    v = vmlaq_n_u32(v, vandq_u32(vshrq_n_u32(c, 16), mask), 5);
    return vreinterpretq_s32_u32(vshrq_n_u32(v, 2));
}

static inline int32x4_t sw_edge_delta(int32x4_t m, uint32x4_t a, uint32x4_t b, uint32x4_t* color) {
    int32x4_t da = vsubq_s32(sw_luma4_neon(a), m), db = vsubq_s32(sw_luma4_neon(b), m);
    int32x4_t d = vbslq_s32(vcgtq_s32(vabsq_s32(da), vabsq_s32(db)), da, db);
    /* Match the scalar choice of the first color for identical deltas. */
    *color = vbslq_u32(vceqq_s32(d, da), a, b);
    return d;
}

static inline uint32x4_t sw_edge_mix(uint32x4_t c, uint32x4_t a, uint32x4_t b, uint32_t mask) {
    uint32x4_t channels = vdupq_n_u32(mask);
    uint32x4_t sum = vaddq_u32(vandq_u32(a, channels), vandq_u32(b, channels));
    uint32x4_t v = vmlaq_n_u32(vmulq_n_u32(vandq_u32(c, channels), 10), sum, 3);
    uint32x4_t bias = vdupq_n_u32(mask & 0x08080808u);
    return vandq_u32(vshrq_n_u32(vaddq_u32(v, bias), 4), channels);
}
#endif

typedef struct sw_post_ctx {
    uint32_t*       dst;
    const uint32_t* src;
    uint32_t        w, h;
} sw_post_ctx_t;

static void sw_smooth_edges_job(int tid, int nthreads, void* raw) {
    const sw_post_ctx_t* pc = (const sw_post_ctx_t*)raw;
    const uint32_t w = pc->w, h = pc->h;
    uint32_t y0 = (uint32_t)(((uint64_t)h * (uint64_t)tid) / (uint64_t)nthreads);
    uint32_t y1 = (uint32_t)(((uint64_t)h * (uint64_t)(tid + 1)) / (uint64_t)nthreads);

    for (uint32_t y = y0; y < y1; ++y) {
        const uint32_t* src = pc->src + (size_t)y * w;
        uint32_t* dst = pc->dst + (size_t)y * w;
        if (y == 0u || y + 1u == h) {
            memcpy(dst, src, (size_t)w * sizeof(uint32_t));
            continue;
        }
        dst[0] = src[0];
        uint32_t x = 1u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; x + 4u < w; x += 4u) {
            const uint32_t* p = src + x;
            uint32x4_t c = vld1q_u32(p);
            uint32x4_t l = vld1q_u32(p - 1);
            uint32x4_t r = vld1q_u32(p + 1);
            uint32x4_t u = vld1q_u32(p - (ptrdiff_t)w);
            uint32x4_t d = vld1q_u32(p + (ptrdiff_t)w);
            uint32x4_t skip = vorrq_u32(
                vandq_u32(vceqq_u32(l, c), vceqq_u32(r, c)),
                vandq_u32(vceqq_u32(u, c), vceqq_u32(d, c)));
            if (v4_bits((v4i)skip) == UINT64_MAX) {
                vst1q_u32(dst + x, c);
                continue;
            }
            uint32x4_t a, b;
            int32x4_t m = sw_luma4_neon(c);
            int32x4_t dx = sw_edge_delta(m, l, r, &a), dy = sw_edge_delta(m, u, d, &b);
            uint32x4_t edge = vandq_u32(vcgtq_s32(vmulq_s32(dx, dy), vdupq_n_s32(0)),
                                        vcgeq_s32(vminq_s32(vabsq_s32(dx), vabsq_s32(dy)), vdupq_n_s32(52)));
            if (v4_bits((v4i)edge)) {
                uint32x4_t rb = sw_edge_mix(c, a, b, 0x00ff00ffu);
                uint32x4_t green = sw_edge_mix(c, a, b, 0x0000ff00u);
                uint32x4_t mixed = vorrq_u32(vorrq_u32(rb, green), vdupq_n_u32(0xff000000u));
                c = vbslq_u32(edge, mixed, c);
            }
            vst1q_u32(dst + x, c);
        }
#endif
        for (; x + 1u < w; ++x) {
            const uint32_t* p = src + x;
            uint32_t c = *p, l = p[-1], r = p[1], u = p[-(ptrdiff_t)w], d = p[w];
            dst[x] = c;
            if ((l == c && r == c) || (u == c && d == c)) continue;
            int m = sw_luma4(c);
            int dl = sw_luma4(l) - m, dr = sw_luma4(r) - m;
            int du = sw_luma4(u) - m, dd = sw_luma4(d) - m;
            int dx = abs(dl) > abs(dr) ? dl : dr;
            int dy = abs(du) > abs(dd) ? du : dd;
            if (dx * dy <= 0 || abs(dx) < 52 || abs(dy) < 52) continue;
            uint32_t a = dx == dl ? l : r, b = dy == du ? u : d;
            const uint32_t mask = 0x00FF00FFu;
            uint32_t rb = 10u * (c & mask) + 3u * ((a & mask) + (b & mask)) + 0x00080008u;
            uint32_t g  = 10u * (c & 0xFF00u) + 3u * ((a & 0xFF00u) + (b & 0xFF00u)) + 0x800u;
            dst[x] = 0xFF000000u | ((rb >> 4) & mask) | ((g >> 4) & 0xFF00u);
        }
        dst[w - 1u] = src[w - 1u];
    }
}

static void sw_resolve_2x2_job(int tid, int nthreads, void* raw) {
    const sw_post_ctx_t* pc = (const sw_post_ctx_t*)raw;
    const uint32_t w = pc->w, h = pc->h;
    uint32_t y0 = (uint32_t)(((uint64_t)h * (uint64_t)tid) / (uint64_t)nthreads);
    uint32_t y1 = (uint32_t)(((uint64_t)h * (uint64_t)(tid + 1)) / (uint64_t)nthreads);

    for (uint32_t y = y0; y < y1; ++y) {
        const uint32_t* a = pc->src + (size_t)4u * y * w;
        const uint32_t* b = a + 2u * w;
        uint32_t* dst = pc->dst + (size_t)y * w;
        uint32_t x = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; x + 1u < w; x += 2u) {
            uint32x2x2_t top = vld2_u32(a + 2u * x), bottom = vld2_u32(b + 2u * x);
            uint16x8_t sum = vaddl_u8(vreinterpret_u8_u32(top.val[0]), vreinterpret_u8_u32(top.val[1]));
            sum = vaddw_u8(sum, vreinterpret_u8_u32(bottom.val[0]));
            sum = vaddw_u8(sum, vreinterpret_u8_u32(bottom.val[1]));
            vst1_u32(dst + x, vreinterpret_u32_u8(vrshrn_n_u16(sum, 2)));
        }
#endif
        for (; x < w; ++x) {
            uint32_t p = a[2u * x], q = a[2u * x + 1u], r = b[2u * x], s = b[2u * x + 1u];
            const uint32_t mask = 0x00FF00FFu;
            uint32_t rb = (p & mask) + (q & mask) + (r & mask) + (s & mask) + 0x00020002u;
            uint32_t ag = ((p >> 8) & mask) + ((q >> 8) & mask) + ((r >> 8) & mask) + ((s >> 8) & mask) + 0x00020002u;
            dst[x] = ((rb >> 2) & mask) | (((ag >> 2) & mask) << 8);
        }
    }
}

/* ---- Main scene render entry point --------------------------------------- */

bool sdesk_sw_render_scene_into(void* state_ptr, const ssc_scene_t* scene,
                                uint32_t* dst_argb, uint32_t width, uint32_t height,
                                sdesk_frame_stats_t* out_stats) {
    sw_state_t* st = (sw_state_t*)state_ptr;
    if (!st || !scene || !dst_argb || width == 0u || height == 0u) return false;
    if (scene->node_count > SSC_NODE_LIMIT || (scene->node_count && !scene->nodes) ||
        (scene->node_capacity && scene->node_count > scene->node_capacity)) return false;

    uint64_t t0 = sdesk_now_us();

    /* Step 1: Size only the visible node ranges and shadow scratch. */
    uint32_t visible = 0u, blends = 0u, wires = 0u, casters = 0u;
    for (uint32_t i = 0; i < scene->node_count; ++i) {
        const ssc_node_t* n = &scene->nodes[i];
        if (!n->active || !n->visible || !n->mesh) continue;
        if ((n->mesh->vertex_count && !n->mesh->vertices) ||
            (n->mesh->index_count && !n->mesh->indices32 && !n->mesh->indices)) return false;
        const ssc_texture_t* tex = n->material.texture;
        if (tex && (!tex->pixels || !tex->width || !tex->height ||
                    (uint64_t)tex->width * tex->height > UINT32_MAX)) return false;
        ++visible;
        if (n->material.shade == SSC_SHADE_WIREFRAME) ++wires;
        else if (n->material.blend) ++blends;
        if (scene->lights[0].enabled && n->material.cast_shadow) ++casters;
    }
    if (visible > st->ref_cap) {
        uint32_t cap = sw_node_capacity(visible);
        sw_node_ref_t* refs = realloc(st->refs, cap * sizeof(*refs));
        if (!refs) return false;
        st->refs = refs;
        st->ref_cap = cap;
    }

    uint32_t* output = dst_argb;
    const uint32_t out_w = width, out_h = height;
    bool ssaa = (scene->antialias == SSC_AA_SSAA_4X);
    if (scene->antialias != SSC_AA_NONE && (uint64_t)width * height <= 1280u * 1280u) {
        uint32_t scale = ssaa ? 2u : 1u;
        uint32_t count = scale * scale * width * height;
        if (count > st->sample_cap) {
            uint32_t* buf = (uint32_t*)realloc(st->samples, (size_t)count * sizeof(*buf));
            if (buf) {
                st->samples = buf;
                st->sample_cap = count;
            }
        }
        if (count <= st->sample_cap && sw_ensure_buffers(st, scale * width, scale * height)) {
            dst_argb = st->samples;
            width *= scale;
            height *= scale;
        } else {
            free(st->samples);
            st->samples = NULL;
            st->sample_cap = 0u;
        }
    }
    if (dst_argb == output && !sw_ensure_buffers(st, width, height)) return false;

    /* Step 2: Camera VP, pre-normalized lights & cached shadow pass. */
    sm_mat4_t vp = scene_vp(&scene->camera, width, height);

    /* Compact once, so sparse scenes do not scan 16 slots per vertex. */
    sw_norm_light_t norm_lights[SSC_MAX_LIGHTS];
    unsigned enabled = 0;
    for (int li = 0; li < SSC_MAX_LIGHTS; ++li) {
        const ssc_light_t* L = &scene->lights[li];
        if (!L->enabled) continue;
        sw_norm_light_t* light = &norm_lights[enabled++];
        light->enabled = true;
        light->dir = sm_v3_norm(L->direction);
        light->color = L->color;
        light->intensity = L->intensity;
        light->col_int = sm_v3_mul(L->color, L->intensity);
        light->vdir[0] = v4_splat(light->dir.x);
        light->vdir[1] = v4_splat(light->dir.y);
        light->vdir[2] = v4_splat(light->dir.z);
        light->vcol[0] = v4_splat(light->col_int.x);
        light->vcol[1] = v4_splat(light->col_int.y);
        light->vcol[2] = v4_splat(light->col_int.z);
    }
    if (enabled < SSC_MAX_LIGHTS) norm_lights[enabled].enabled = false;

    const sw_shadow_t* shadow = sw_shadow_pass(st, scene, casters);
    if (casters && !shadow) return false;

    /* Partition active nodes into opaque (parallelizable) and blended/wireframe. */
    const uint32_t wire_begin = visible - wires, blend_begin = wire_begin - blends;
    uint32_t cache_count = 0u, budget = SW_CACHE_TRIS;
    uint32_t opaque_count = 0u, blend_count = 0u, wire_count = 0u;
    for (uint32_t ni = 0; ni < scene->node_count; ++ni) {
        const ssc_node_t* node = &scene->nodes[ni];
        if (!node->active || !node->visible || !node->mesh) continue;
        if (!shadow && node->material.shade == SSC_SHADE_CATCHER) continue;
        if (node->material.shade == SSC_SHADE_WIREFRAME) {
            st->refs[wire_begin + wire_count++].ni = (uint16_t)ni;
        } else if (node->material.blend) {
            st->refs[blend_begin + blend_count++].ni = (uint16_t)ni;
        } else {
            sw_node_ref_t* ref = &st->refs[opaque_count++];
            *ref = (sw_node_ref_t){(uint16_t)ni, 0};
            uint32_t tris = node->mesh->index_count / 3u;
            if (cache_count < SW_CACHE_SLOTS && tris >= 256u && tris <= budget &&
                node->material.shade != SSC_SHADE_HOLOGRAM) {
                sw_cached_draw_t* entry = &st->cache[cache_count];
                if (entry->draw.tri_cap > 2u * tris) {
                    sw_free_draw(&entry->draw);
                    entry->valid = false;
                }
                ref->cache_slot = (uint8_t)++cache_count;
                budget -= tris;
            }
        }
    }
    for (uint32_t i = cache_count; i < SW_CACHE_SLOTS; ++i) {
        if (st->cache[i].draw.tri_cap) sw_free_draw(&st->cache[i].draw);
        st->cache[i].valid = false;
    }

    uint32_t num_strips = (height < 128u) ? 4u : ((height < 360u) ? 16u : 32u);
    uint32_t strip_h = (height + num_strips - 1u) / num_strips;
    if (strip_h < 8u) {
        strip_h = 8u;
        num_strips = (height + strip_h - 1u) / strip_h;
    }
    if (num_strips > SW_MAX_STRIPS) {
        num_strips = SW_MAX_STRIPS;
        strip_h = (height + num_strips - 1u) / num_strips;
    }

    sw_prep_ctx_t pc;
    memset(&pc, 0, sizeof(pc));
    pc.st           = st;
    pc.scene        = scene;
    pc.shadow       = shadow;
    pc.lights       = norm_lights;
    pc.vp           = vp;
    pc.half_w       = 0.5f * (float)width;
    pc.half_h       = 0.5f * (float)height;
    pc.width        = width;
    pc.height       = height;
    pc.num_strips   = num_strips;
    pc.strip_h      = strip_h;
    pc.opaque_count = opaque_count;
    pc.dst_argb     = dst_argb;
    pc.cache_count  = cache_count;
    uint64_t key = sw_fnv1a(14695981039346656037ull, &width, sizeof(width));
    key = sw_fnv1a(key, &height, sizeof(height));
    key = sw_fnv1a(key, &scene->camera, sizeof(scene->camera));
    key = sw_fnv1a(key, scene->lights, sizeof(scene->lights));
    key = sw_fnv1a(key, &scene->ambient_sky, sizeof(scene->ambient_sky));
    pc.view_key = sw_fnv1a(key, &scene->ambient_ground, sizeof(scene->ambient_ground));
    pc.shadow_key = shadow ? sw_fnv1a(pc.view_key, shadow, offsetof(sw_shadow_t, depth)) : pc.view_key;

    /* Step 3: Parallel opaque vertex transform, cull, lighting & strip binning. */
    sw_parallel_run(st, sw_prep_opaque_job, &pc);
    for (int t = 0; t < SW_MAX_THREADS; ++t) if (pc.failed[t]) return false;

    /* Step 4: Ordered transparent node binning on the main thread. */
    sdesk_frame_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    int nt = st->nthreads > 0 ? st->nthreads : 1;
    for (int t = 0; t < nt; ++t) stats.triangles_reused += pc.reused[t];
    for (uint32_t t = 0; t < cache_count + (uint32_t)nt; ++t) {
        const sw_worker_t* draw = sw_draw_at(st, t, cache_count);
        stats.draw_calls          += draw->draw_calls;
        stats.vertices_submitted  += draw->verts_submitted;
        stats.triangles_submitted += draw->tris_submitted;
        stats.triangles_rendered  += draw->tris_rendered;
    }

    st->blend_tri_count = 0u;
    for (uint32_t s = 0; s < num_strips; ++s) st->blend_bins[s].count = 0u;
    for (uint32_t bi = 0; bi < blend_count; ++bi) {
        if (!sw_process_node(&pc, st->refs[blend_begin + bi].ni, &st->workers[0],
                        &st->blend_tris, &st->blend_tri_count, &st->blend_tri_cap,
                        st->blend_bins,
                        &stats.draw_calls, &stats.vertices_submitted,
                        &stats.triangles_submitted, &stats.triangles_rendered)) return false;
    }

    /* Step 5: Parallel strip rasterization (Pass 0 opaque + Pass 1 ordered blend). */
    sw_plan_layer(&pc);
    pc.next_strip = 0u;
    sw_parallel_run(st, sw_raster_strip_job, &pc);
    if (pc.layer_build) st->layer.valid = true;

    /* Draw overlays directly while projected vertices and UVs are available. */
    for (uint32_t wi = 0; wi < wire_count; ++wi) {
        if (!sw_process_node(&pc, st->refs[wire_begin + wi].ni, &st->workers[0],
                        NULL, NULL, NULL, NULL,
                        &stats.draw_calls, &stats.vertices_submitted,
                        &stats.triangles_submitted, &stats.triangles_rendered)) return false;
    }

    /* Step 6: Parallel NEON edge smoothing or 2x2 SSAA resolve. */
    if (dst_argb != output) {
        sw_post_ctx_t post = { .dst = output, .src = dst_argb, .w = out_w, .h = out_h };
        sw_parallel_run(st, ssaa ? sw_resolve_2x2_job : sw_smooth_edges_job, &post);
    }

    stats.draw_us = (uint32_t)(sdesk_now_us() - t0);
    if (out_stats) *out_stats = stats;
    return true;
}

/* ---- Backend lifecycle --------------------------------------------------- */

static bool sw_probe(sdesk_hw_caps_t* caps) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (caps) caps->caps_mask |= SDESK_CAP_SW_NEON;
#else
    (void)caps;
#endif
    return true;
}

static void* sw_create(uint32_t width, uint32_t height, bool enable_sokol_gfx) {
    (void)enable_sokol_gfx;
    sw_init_srgb_lut();
    sw_state_t* st = (sw_state_t*)calloc(1, sizeof(sw_state_t));
    if (!st) return NULL;
    st->nthreads = 1;
    sw_pool_init(st);
    if (!sw_ensure_buffers(st, width ? width : 64u, height ? height : 64u)) {
        sw_pool_destroy(st);
        free(st);
        return NULL;
    }
    return st;
}

static bool sw_resize(void* state, uint32_t width, uint32_t height) {
    sw_state_t* st = (sw_state_t*)state;
    if (!st || width == 0u || height == 0u) return false;
    return sw_ensure_buffers(st, width, height);
}

static bool sw_is_sg_active(void* state) {
    (void)state;
    return false;
}

static void sw_destroy(void* state) {
    sw_state_t* st = (sw_state_t*)state;
    if (!st) return;
    sw_pool_destroy(st);
    free(st->zbuf);
    free(st->layer.tiles);
    free(st->refs);
    if (st->shadow) free(st->shadow->casters);
    free(st->shadow);
    free(st->samples);
    for (int t = 0; t < SW_MAX_THREADS; ++t) sw_free_draw(&st->workers[t]);
    for (uint32_t i = 0; i < SW_CACHE_SLOTS; ++i) sw_free_draw(&st->cache[i].draw);
    free(st->blend_tris);
    for (int s = 0; s < SW_MAX_STRIPS; ++s) {
        free(st->blend_bins[s].items);
    }
    free(st);
}

const sdesk_backend_ops_t sdesk_backend_sw_neon = {
    .kind               = SDESK_BACKEND_SW_NEON,
    .id                 = "sw",
#if defined(__aarch64__) && defined(__ARM_NEON)
    .display_name       = "Sokol SW (AArch64 NEON)",
#else
    .display_name       = "Sokol SW (Portable C11)",
#endif
    .gpu_accelerated    = false,
    .probe              = sw_probe,
    .create             = sw_create,
    .resize             = sw_resize,
    .render_scene       = sdesk_sw_render_scene_into,
    .is_sokol_gfx_active = sw_is_sg_active,
    .destroy            = sw_destroy,
};
