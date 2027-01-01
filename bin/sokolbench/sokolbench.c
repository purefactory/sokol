/* Headless 3D benchmark. Time synchronous rendering (including GPU readback),
 * not presentation, animation updates, framebuffer checks or scene setup. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sokol/sokol_scene.h"

enum { WARMUP = 3, GRID = 10, TRIS_PER_TILE = 2 * GRID * GRID };
static const uint32_t targets[] = { 100000, 500000, 1000000 };
static ssc_scene_t scene; /* Keep inline node storage off the application stack. */

static void usage(void) {
    printf("Usage: sokolbench [--backend auto|sw|webgpu|vulkan|gles3|metal]\n"
           "                  [--size WxH] [--frames N] [--static] [--gpu-cull]\n"
           "                  [--triangles 100000|500000|1000000]\n"
           "Defaults: SDESK_BACKEND or auto, 1280x720, 21 measured frames per scene.\n"
           "--static adds a repeat of each scene with its last pose frozen.\n"
           "--gpu-cull requires hardware compute and indexed indirect draws.\n");
}

/* Parse bounded decimal fields without getopt, sscanf or partial matches. */
static bool number(const char** p, uint32_t max, uint32_t* out) {
    uint32_t n = 0;
    while (**p >= '0' && **p <= '9') {
        n = 10 * n + (uint32_t)(**p - '0');
        if (n > max) return false;
        ++*p;
    }
    *out = n;
    return n != 0;
}

static bool arrange(const ssc_mesh_t* mesh, uint32_t count, float aspect) {
    ssc_scene_clear_nodes(&scene);
    if (!ssc_scene_reserve(&scene, count)) return false;
    uint32_t cols = (uint32_t)(sqrtf(count * aspect) + 0.5f);
    uint32_t rows = (count + cols - 1) / cols;

    /* One world unit per cell. Fit both dimensions at z=0 and limit the
     * angle to even the outer tiles so their raised surfaces stay in view. */
    float height = (float)rows;
    if (cols / aspect > height) height = cols / aspect;
    float fov = 18.0f / (aspect > 1.0f ? aspect : 1.0f);
    float distance = 0.5f * height / tanf(fov * SM_PI / 360.0f);
    scene.camera = (ssc_camera_t){
        .position = {0, 0, distance}, .up = {0, 1, 0},
        .fov_deg = fov, .znear = 0.5f * distance, .zfar = 2.0f * distance
    };
    scene.show_grid = false;
    scene.bg_top_argb = scene.bg_bottom_argb = 0xff000000u;
    scene.antialias = SSC_AA_NONE;
    ssc_material_t mat = ssc_material_default();
    float scale = 0.85f / (mesh->bounds_max.x - mesh->bounds_min.x);
    for (uint32_t i = 0; i < count; ++i) {
        int idx = ssc_scene_add_node(&scene, mesh, mat);
        if (idx < 0) return false;
        ssc_node_t* node = &scene.nodes[idx];
        node->position = sm_v3(i % cols - 0.5f * (cols - 1),
                               i / cols - 0.5f * (rows - 1), 0);
        node->scale = sm_v3(scale, 0.65f * scale, scale);
    }
    return true;
}

static void animate(uint32_t frame) {
    scene.time_sec = frame / 60.0f;
    for (uint32_t i = 0; i < scene.node_count; ++i) {
        ssc_node_t* n = &scene.nodes[i];
        float phase = frame * 0.13f + n->position.x * 0.31f + n->position.y * 0.47f;
        /* Rotate the XZ wave patch toward +Z, then rock it on both axes. */
        n->rotation.x = 0.5f * SM_PI + 0.16f * sinf(phase);
        n->rotation.y = 0.16f * cosf(phase);
    }
}

static uint32_t inspect_pixels(sdesk_ctx_t* ctx, uint32_t count, uint32_t* hash) {
    const uint32_t* pixels = sdesk_framebuffer_pixels(ctx);
    uint32_t lit = 0, h = 2166136261u;
    if (!pixels) return 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t rgb = pixels[i] & 0xffffffu;
        lit += rgb != 0;
        h = (h ^ rgb) * 16777619u;
    }
    *hash = h;
    return lit;
}

static int compare_us(const void* a, const void* b) {
    uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
    return (x > y) - (x < y);
}

static bool measure(sdesk_ctx_t* ctx, const sdesk_backend_info_t* backend,
                    uint32_t target, uint32_t frames, uint32_t* samples, bool frozen) {
    sdesk_frame_stats_t stats = {0};
    uint64_t total_us = 0, submitted = 0;
    uint32_t pixels = backend->width * backend->height;
    uint32_t before = 0, after = 0;
    for (uint32_t i = 0; i < WARMUP + frames; ++i) {
        if (!frozen) animate(i);
        uint64_t start = sdesk_now_us();
        bool ok = ssc_render(ctx, &scene, NULL, &stats);
        uint64_t elapsed = sdesk_now_us() - start;

        /* Creation and a failed GPU readback can both select software.
         * Never mix two drivers in one set of samples, even in auto mode. */
        sdesk_backend_info_t current;
        sdesk_get_info(ctx, &current);
        if (current.kind != backend->kind) {
            fprintf(stderr, "Backend changed from %s to %s; discarding run\n",
                    backend->id, current.id);
            return false;
        }
        if (scene.gpu_culling && !stats.indirect_draws) {
            fprintf(stderr, "No indirect draws on %s; refusing fallback\n", current.id);
            return false;
        }
        if (!ok || elapsed > UINT32_MAX || stats.triangles_submitted != target ||
            !stats.triangles_rendered || !stats.draw_calls) {
            fprintf(stderr, "Invalid frame %u: target=%u submitted=%u rendered=%u draws=%u\n",
                    i, target, stats.triangles_submitted, stats.triangles_rendered, stats.draw_calls);
            return false;
        }
        if (i == WARMUP - 1) inspect_pixels(ctx, pixels, &before);
        if (i < WARMUP) continue;
        samples[i - WARMUP] = (uint32_t)elapsed;
        total_us += elapsed;
        submitted += stats.triangles_submitted;
    }
    uint32_t lit = inspect_pixels(ctx, pixels, &after);
    if (!total_us || lit < pixels / 4 || lit == pixels || (!frozen && before == after)) {
        fprintf(stderr, "Invalid timing or image: target=%u lit=%u/%u changed=%u\n",
                target, lit, pixels, (unsigned)(before != after));
        return false;
    }

    qsort(samples, frames, sizeof(*samples), compare_us);
    uint64_t twice_median = (uint64_t)samples[(frames - 1) / 2] + samples[frames / 2];
    uint32_t p95 = samples[(95 * frames - 1) / 100]; /* nearest rank */
    /* Fixed point for libcs without floating-point printf. Rates use the
     * aggregate measured duration, not the reciprocal of the median. */
    uint64_t rate = frames * 1000000000ull / total_us;
    uint64_t mtris = submitted * 1000ull / total_us;
    printf("mode=%s objects=%u submitted=%u vertices=%u rendered=%u draw_calls=%u "
           "indirect=%u reused=%u median_us=%u.%u p95_us=%u renders/s=%u.%03u "
           "submitted_Mtri/s=%u.%03u nonempty_pixels=%u/%u PASS\n",
           frozen ? "static" : "moving", scene.node_count, stats.triangles_submitted,
           stats.vertices_submitted, stats.triangles_rendered, stats.draw_calls,
           stats.indirect_draws, stats.triangles_reused, (unsigned)(twice_median / 2),
           (unsigned)(twice_median % 2) * 5, p95,
           (unsigned)(rate / 1000), (unsigned)(rate % 1000),
           (unsigned)(mtris / 1000), (unsigned)(mtris % 1000), lit, pixels);
    return true;
}

int main(int argc, char** argv) {
    sdesk_config_t cfg = { .width = 1280, .height = 720, .headless = true };
    const char* name = getenv("SDESK_BACKEND");
    if (!name || !*name) name = "auto";
    uint32_t frames = 21, selected = 0;
    bool compare_static = false, gpu_cull = false;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            usage();
            return 0;
        }
        if (!strcmp(arg, "--static")) {
            compare_static = true;
            continue;
        }
        if (!strcmp(arg, "--gpu-cull")) {
            gpu_cull = true;
            continue;
        }
        if (++i == argc) goto invalid;
        const char* value = argv[i];
        if (!strcmp(arg, "--backend")) {
            name = value;
        } else if (!strcmp(arg, "--size")) {
            if (!number(&value, 4096, &cfg.width) || *value++ != 'x' ||
                !number(&value, 4096, &cfg.height) || *value ||
                cfg.width < 128 || cfg.height < 128) goto invalid;
        } else if (!strcmp(arg, "--frames")) {
            if (!number(&value, 10000, &frames) || *value) goto invalid;
        } else if (!strcmp(arg, "--triangles")) {
            if (!number(&value, 1000000, &selected) || *value ||
                (selected != 100000 && selected != 500000 && selected != 1000000)) goto invalid;
        } else goto invalid;
    }
    cfg.requested_backend = sdesk_parse_backend(name);
    if ((cfg.requested_backend == SDESK_BACKEND_AUTO && strcmp(name, "auto")) ||
        cfg.requested_backend == SDESK_BACKEND_DUMMY) goto invalid;

    sdesk_ctx_t* ctx = sdesk_create(&cfg);
    if (!ctx) {
        fprintf(stderr, "Cannot create %s context\n", name);
        return 1;
    }
    sdesk_backend_info_t backend;
    sdesk_get_info(ctx, &backend);
    if (cfg.requested_backend != SDESK_BACKEND_AUTO && cfg.requested_backend != backend.kind) {
        fprintf(stderr, "Requested %s, got %s; refusing fallback\n", name, backend.id);
        sdesk_destroy(ctx);
        return 1;
    }
    printf("sokolbench requested=%s backend=%s driver=\"%s\" size=%ux%u warmup=%u frames=%u\n"
           "Synchronous offscreen render throughput, not display FPS. "
           "GPU rendered count is before hardware clipping.\n",
           name, backend.id, backend.driver[0] ? backend.driver : backend.display_name,
           backend.width, backend.height, WARMUP, frames);

    int result = 1;
    uint32_t* samples = malloc(frames * sizeof(*samples));
    ssc_mesh_t mesh;
    ssc_mesh_init(&mesh);
    ssc_scene_init(&scene);
    scene.gpu_culling = gpu_cull;
    if (!samples || !ssc_mesh_build_wave_field(&mesh, GRID, 0) ||
        mesh.index_count != TRIS_PER_TILE * 3 || !mesh.bounds_valid) {
        fprintf(stderr, "Cannot allocate timing samples or build wave mesh\n");
        goto done;
    }
    for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); ++i) {
        uint32_t target = targets[i];
        if (selected && selected != target) continue;
        if (!arrange(&mesh, target / TRIS_PER_TILE, (float)backend.width / backend.height)) {
            fprintf(stderr, "Cannot build %u-triangle scene\n", target);
            goto done;
        }
        if (!measure(ctx, &backend, target, frames, samples, false)) goto done;
        if (compare_static && !measure(ctx, &backend, target, frames, samples, true)) goto done;
    }
    result = 0;
done:
    sdesk_destroy(ctx);
    ssc_scene_free(&scene);
    ssc_mesh_free(&mesh);
    free(samples);
    return result;

invalid:
    usage();
    return 2;
}
