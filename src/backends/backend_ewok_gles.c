/* backend_ewok_gles.c — Native EwokOS Hardware GPU Backend (EGL + GLES2 / PGL_G3D).
 *
 * Automatically engages the board's real 3D GPU on EwokOS hardware targets that
 * expose PGL_G3D through libEGL.a + libGLESv2.a (Raspberry Pi 4 V3D 4.2,
 * Raspberry Pi 5 V3D 7.1, Qualcomm 8gen3 Adreno, NVIDIA Orin Nano/NX GA10B,
 * Moore Threads MTT E300, AMD Strix Halo).
 *
 * Hardware gate & zero-surprise fallback:
 *   1. probe() queries g2d_get_version(): boards without 3D GPU offload
 *      (QEMU virt ver=0, Raspberry Pi Zero 2 W / Pi 3 VC4 ver=21) immediately
 *      decline with zero EGL overhead so SDESK_BACKEND_AUTO picks Sokol SW NEON.
 *   2. create() initializes an offscreen EGL pbuffer surface, compiles GLSL ES
 *      1.00 shaders matching EwokOS libGLESv2's hardware-accelerated geometry
 *      contracts (gouraud color + texcol), and verifies glGpuActiveEWOK() != 0.
 *      If the board's GPU declines (e.g. Orin without GA10B_ENABLE=1), create()
 *      cleans up and returns NULL so sdesk_create() falls back to Sokol SW NEON.
 *   3. Same-state triangles are coalesced into large world-space batches
 *      (uMVP = VP, up to G2D_PGL_MAX_VERTS per dispatch) to minimize g2dd IPC
 *      round-trips on hardware tile/compute rasterizers.
 */
#if defined(DESK_OS_EWOKOS) && defined(SDESK_EWOK_GLES)

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <g2dclient/g2dclient.h>
#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <graph/graph.h>
#include <graph/graph_g2d.h>

#include "backends/backend_iface.h"

/* Engine backbuffer accessors exported by libGLESv2 (gles_engine.h is not
 * part of the staged SDK headers). */
extern void* gles_engine_backbuffer(void);
extern void  gles_engine_backbuffer_size(int* w, int* h);
extern int   gles_engine_bitdepth(void);
extern int   gles_engine_backbuffer_shm(void);

#define EWOK_GLES_MAX_BATCH_VERTS 60000u /* <= PGL_DEF_MAX_VERTICES (100000) & G2D_PGL_MAX_VERTS */
#define EWOK_GLES_TEX_CACHE_SLOTS 16u

/* ---- Hardware GPU version identification -------------------------------- */

static bool ewok_allow_sw_gles(void) {
    const char* v = getenv("SDESK_ALLOW_SW_GLES");
    return v && v[0] == '1' && v[1] == '\0';
}

static bool ewok_gpu_ver_has_3d(uint32_t ver) {
    /* ver == 0: no GPU; ver == 21: VideoCore IV (Pi3 / Pi Zero 2 W, no CSD 3D). */
    return ver > 0u && ver != 21u;
}

static const char* ewok_gpu_name_for_ver(uint32_t ver) {
    switch (ver) {
        case 42u:   return "VideoCore VI (V3D 4.2)";
        case 71u:   return "VideoCore VII (V3D 7.1)";
        case 690u:  return "Qualcomm Adreno (690)";
        case 1000u: return "Moore Threads MTT (M1)";
        default:
            if (ver >= 1080u && ver < 1100u) return "NVIDIA Orin (GA10B)";
            if (ver >= 1150u && ver < 1200u) return "AMD Radeon (RDNA 3.5)";
            if (ver > 0u) return "EwokOS Hardware GPU";
            return "EwokOS GLES2";
    }
}

/* ---- GLSL ES 1.00 shaders matching pgl_engine.c GPU-eligible contracts --- */

/* Contract 1 (gouraud_color): attr0=aPosition, attr1=aColor, uniform uMVP.
 * GPU-accelerated for opaque, SRC_ALPHA/ONE_MINUS_SRC_ALPHA, and SRC_ALPHA/ONE. */
static const char* const k_color_vs =
    "attribute vec4 aPosition;\n"
    "attribute vec4 aColor;\n"
    "uniform mat4 uMVP;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vColor = aColor;\n"
    "    gl_Position = uMVP * aPosition;\n"
    "}\n";

static const char* const k_color_fs =
    "precision mediump float;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    gl_FragColor = vColor;\n"
    "}\n";

/* Contract 2 (texcol): attr0=aPosition, attr1=aTexCoord, attr2=aColor,
 * uniform uMVP, uniform sampler2D uTex, FS contains `* texture2D`. */
static const char* const k_texcol_vs =
    "attribute vec4 aPosition;\n"
    "attribute vec2 aTexCoord;\n"
    "attribute vec4 aColor;\n"
    "uniform mat4 uMVP;\n"
    "varying vec2 vTexCoord;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vTexCoord = aTexCoord;\n"
    "    vColor = aColor;\n"
    "    gl_Position = uMVP * aPosition;\n"
    "}\n";

static const char* const k_texcol_fs =
    "precision mediump float;\n"
    "uniform sampler2D uTex;\n"
    "varying vec2 vTexCoord;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    gl_FragColor = vColor * texture2D(uTex, vTexCoord);\n"
    "}\n";

/* ---- Staging buffers & texture cache ------------------------------------ */

typedef struct {
    float x, y, z, w;
    float r, g, b, a;
} gles_col_vert_t;

typedef struct {
    float x, y, z, w;
    float u, v;
    float r, g, b, a;
} gles_tex_vert_t;

typedef struct {
    const uint32_t* pixels;
    uint32_t        width;
    uint32_t        height;
    uint32_t        generation;
    GLuint          gl_tex;
    uint64_t        last_used;
} gles_tex_slot_t;

typedef struct {
    gles_col_vert_t* data;
    uint32_t         count;
    uint32_t         cap;
} col_batch_t;

typedef struct {
    gles_tex_vert_t* verts;
    uint16_t*        indices;
    uint32_t         vcount, vcap;
    uint32_t         icount, icap;
} tex_batch_t;

/* Per-node shaded-vertex scratch: shared mesh vertices are shaded once per
 * node instead of once per referencing triangle (~5x fewer shade calls). */
typedef struct {
    sm_vec3_t pos;
    sm_vec3_t nrm;
    sm_vec3_t col;
} gles_shaded_vert_t;

/* Light directions normalized once per frame, not once per vertex. */
typedef struct {
    sm_vec3_t dir;
    sm_vec3_t color;
    float     intensity;
} gles_norm_light_t;

typedef struct {
    EGLDisplay       dpy;
    EGLConfig        cfg;
    EGLSurface       surf;
    EGLContext       ctx;
    uint32_t         width;
    uint32_t         height;
    uint32_t         gpu_ver;
    bool             hw_active;
    bool             texcol_ok;
    char             driver_str[80];

    GLuint           prog_color;
    GLint            loc_color_mvp;
    GLuint           prog_texcol;
    GLint            loc_texcol_mvp;
    GLint            loc_texcol_tex;

    /* Batches by pipeline state to minimize g2dd GPU dispatches. */
    col_batch_t      opaque_cull;
    col_batch_t      opaque_nocull;
    col_batch_t      alpha_batch;
    col_batch_t      add_batch;
    tex_batch_t      tex_batch;

    /* Readback & texture conversion scratch buffers. */
    uint8_t*         read_rgba;
    uint32_t         read_cap;
    uint8_t*         tex_rgba;
    uint32_t         tex_rgba_cap;

    /* Direct-present canvas rectangle (zero CPU readback when blittable). */
    ssc_present_target_t present;

    /* Per-node shaded-vertex scratch (reused across nodes each frame). */
    gles_shaded_vert_t* shade_scratch;
    uint32_t            shade_cap;

    gles_tex_slot_t  tex_cache[EWOK_GLES_TEX_CACHE_SLOTS];
    uint64_t         frame_seq;
} ewok_gles_state_t;

/* ---- Batch helpers ------------------------------------------------------ */

static bool col_batch_reserve(col_batch_t* b, uint32_t extra) {
    uint32_t need = b->count + extra;
    if (need <= b->cap) return true;
    uint32_t ncap = b->cap ? b->cap : 4096u;
    while (ncap < need) ncap *= 2u;
    gles_col_vert_t* p = (gles_col_vert_t*)realloc(b->data, (size_t)ncap * sizeof(*p));
    if (!p) return false;
    b->data = p;
    b->cap = ncap;
    return true;
}

static bool tex_batch_reserve(tex_batch_t* b, uint32_t extra_v, uint32_t extra_i) {
    uint32_t nv = b->vcount + extra_v;
    if (nv > b->vcap) {
        uint32_t ncap = b->vcap ? b->vcap : 2048u;
        while (ncap < nv) ncap *= 2u;
        gles_tex_vert_t* p = (gles_tex_vert_t*)realloc(b->verts, (size_t)ncap * sizeof(*p));
        if (!p) return false;
        b->verts = p;
        b->vcap = ncap;
    }
    uint32_t ni = b->icount + extra_i;
    if (ni > b->icap) {
        uint32_t ncap = b->icap ? b->icap : 4096u;
        while (ncap < ni) ncap *= 2u;
        uint16_t* p = (uint16_t*)realloc(b->indices, (size_t)ncap * sizeof(*p));
        if (!p) return false;
        b->indices = p;
        b->icap = ncap;
    }
    return true;
}

static void col_batch_free(col_batch_t* b) {
    free(b->data);
    b->data = NULL;
    b->count = b->cap = 0;
}

static void tex_batch_free(tex_batch_t* b) {
    free(b->verts);
    free(b->indices);
    b->verts = NULL;
    b->indices = NULL;
    b->vcount = b->vcap = b->icount = b->icap = 0;
}

/* ---- Shader compilation ------------------------------------------------- */

static GLuint compile_shader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    if (!sh) return 0;
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint link_program(const char* vs_src, const char* fs_src,
                           const char* attr0, const char* attr1, const char* attr2) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    if (!vs) return 0;
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!fs) {
        glDeleteShader(vs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    if (!prog) {
        glDeleteShader(vs);
        glDeleteShader(fs);
        return 0;
    }
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    if (attr0) glBindAttribLocation(prog, 0, attr0);
    if (attr1) glBindAttribLocation(prog, 1, attr1);
    if (attr2) glBindAttribLocation(prog, 2, attr2);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

/* ---- Texture upload cache ----------------------------------------------- */

static GLuint ewok_gles_get_texture(ewok_gles_state_t* st, const ssc_texture_t* tex) {
    if (!tex || !tex->pixels || tex->width == 0u || tex->height == 0u) return 0;

    uint32_t victim = 0u;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < EWOK_GLES_TEX_CACHE_SLOTS; ++i) {
        gles_tex_slot_t* s = &st->tex_cache[i];
        if (s->gl_tex && s->pixels == tex->pixels &&
            s->width == tex->width && s->height == tex->height &&
            s->generation == tex->generation) {
            s->last_used = st->frame_seq;
            return s->gl_tex;
        }
        if (!s->gl_tex) {
            victim = i;
            oldest = 0u;
        } else if (s->last_used < oldest) {
            oldest = s->last_used;
            victim = i;
        }
    }

    uint32_t npix = tex->width * tex->height;
    uint32_t nbytes = npix * 4u;
    if (nbytes > st->tex_rgba_cap) {
        uint8_t* p = (uint8_t*)realloc(st->tex_rgba, nbytes);
        if (!p) return 0;
        st->tex_rgba = p;
        st->tex_rgba_cap = nbytes;
    }
    /* Convert 0xAARRGGBB -> GL_RGBA bytes [R, G, B, A]. */
    for (uint32_t i = 0; i < npix; ++i) {
        uint32_t c = tex->pixels[i];
        st->tex_rgba[i * 4u + 0u] = (uint8_t)((c >> 16) & 0xFFu);
        st->tex_rgba[i * 4u + 1u] = (uint8_t)((c >> 8) & 0xFFu);
        st->tex_rgba[i * 4u + 2u] = (uint8_t)(c & 0xFFu);
        st->tex_rgba[i * 4u + 3u] = 0xFFu;
    }

    gles_tex_slot_t* slot = &st->tex_cache[victim];
    if (!slot->gl_tex) {
        glGenTextures(1, &slot->gl_tex);
        if (!slot->gl_tex) return 0;
    }
    glBindTexture(GL_TEXTURE_2D, slot->gl_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA,
                 (GLsizei)tex->width, (GLsizei)tex->height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, st->tex_rgba);

    slot->pixels = tex->pixels;
    slot->width = tex->width;
    slot->height = tex->height;
    slot->generation = tex->generation;
    slot->last_used = st->frame_seq;
    return slot->gl_tex;
}

/* ---- Shading helpers (matches backend_sw_neon / Three.js aesthetics) ---- */

static inline float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Fast x^e for x in [0,1], e >= 0 (specular/fresnel terms): split x into
 * mantissa+exponent, log2 via the atanh series on t=(m-1)/(m+1) (|t| <= 1/3)
 * and 2^f via a degree-5 polynomial.  ~1e-4 relative error, no libm call. */
static inline float fast_pow01(float x, float e) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t k = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float t = (v.f - 1.0f) / (v.f + 1.0f);
    float t2 = t * t;
    float log2m = 2.8853900817779268f * t *
        (1.0f + t2 * (0.3333333333f + t2 * (0.2f + t2 * (0.1428571429f +
                                                       t2 * 0.1111111111f))));
    float y = e * ((float)k + log2m);
    if (y < -126.0f) return 0.0f;
    int32_t ki = (int32_t)y;
    if ((float)ki > y) ki--;
    float f = y - (float)ki;
    float p = 1.0f + f * (0.6931471805599453f + f * (0.2402265069591007f +
               f * (0.05550410866482158f + f * (0.009618129107628477f +
               f * 0.0013333558146428443f))));
    union { float f; uint32_t u; } r;
    r.u = (uint32_t)(ki + 127) << 23;
    return p * r.f;
}

static inline float srgb_encode(float v) {
    if (v <= 0.0f) return 0.0f;
    if (v >= 1.0f) return 1.0f;
    /* sqrt-based fit of v^(1/2.2): <=1% error over [0.15,1], avoids powf. */
    return sqrtf(v) * (1.1373f + v * (-0.284f + 0.1467f * v));
}

static inline sm_vec3_t transform_normal(const sm_mat4_t* m, sm_vec3_t n) {
    sm_vec3_t r = {
        m->m[0] * n.x + m->m[4] * n.y + m->m[8]  * n.z,
        m->m[1] * n.x + m->m[5] * n.y + m->m[9]  * n.z,
        m->m[2] * n.x + m->m[6] * n.y + m->m[10] * n.z
    };
    return sm_v3_norm(r);
}

static inline float mat3_det(const sm_mat4_t* m) {
    return m->m[0] * (m->m[5] * m->m[10] - m->m[9] * m->m[6]) -
           m->m[4] * (m->m[1] * m->m[10] - m->m[9] * m->m[2]) +
           m->m[8] * (m->m[1] * m->m[6]  - m->m[5] * m->m[2]);
}

static sm_vec3_t shade_vertex(const ssc_scene_t* scene, const ssc_material_t* mat,
                              const gles_norm_light_t* lights, int nlights,
                              sm_vec3_t wp, sm_vec3_t wn, const ssc_vertex_t* v,
                              bool sample_tex_cpu) {
    sm_vec3_t base = mat->albedo;
    if (mat->use_vertex_color) {
        base.x *= v->r;
        base.y *= v->g;
        base.z *= v->b;
    }
    if (sample_tex_cpu && mat->texture && mat->texture->pixels &&
        mat->texture->width > 0u && mat->texture->height > 0u) {
        sm_vec3_t tc = ssc_texture_sample(mat->texture, v->u, v->v);
        base.x *= tc.x;
        base.y *= tc.y;
        base.z *= tc.z;
    }

    if (mat->shade == SSC_SHADE_UNLIT || mat->shade == SSC_SHADE_GLOW ||
        mat->shade == SSC_SHADE_RUNE || mat->shade == SSC_SHADE_RANGE ||
        mat->shade == SSC_SHADE_SHOCK || mat->shade == SSC_SHADE_VORTEX ||
        mat->shade == SSC_SHADE_BEACON || mat->shade == SSC_SHADE_POOL) {
        return sm_v3(clamp01(base.x + mat->emissive.x),
                     clamp01(base.y + mat->emissive.y),
                     clamp01(base.z + mat->emissive.z));
    }

    if (mat->shade == SSC_SHADE_NORMALS) {
        return sm_v3(wn.x * 0.5f + 0.5f, wn.y * 0.5f + 0.5f, wn.z * 0.5f + 0.5f);
    }

    sm_vec3_t V = sm_v3_norm(sm_v3_sub(scene->camera.position, wp));
    float ndv = sm_v3_dot(wn, V);
    if (ndv < 0.0f) {
        if (mat->double_sided) {
            wn = sm_v3(-wn.x, -wn.y, -wn.z);
            ndv = -ndv;
        } else {
            ndv = 0.0f;
        }
    }

    if (mat->shade == SSC_SHADE_HOLOGRAM) {
        float fresnel = fast_pow01(1.0f - clamp01(ndv), 2.2f);
        float scan = 0.72f + 0.28f * sinf(wp.y * 18.0f - scene->time_sec * 6.0f);
        float gain = (0.32f + 0.95f * fresnel) * scan;
        return sm_v3(clamp01(base.x * gain + mat->emissive.x),
                     clamp01(base.y * gain + mat->emissive.y),
                     clamp01(base.z * gain + mat->emissive.z));
    }

    if (mat->shade == SSC_SHADE_SKY) {
        sm_vec3_t dir = sm_v3_norm(sm_v3_sub(wp, scene->camera.position));
        float y = dir.y > 0.0f ? dir.y : 0.0f;
        float tr = (float)((scene->bg_top_argb >> 16) & 255u) / 255.0f;
        float tg = (float)((scene->bg_top_argb >> 8)  & 255u) / 255.0f;
        float tb = (float)( scene->bg_top_argb        & 255u) / 255.0f;
        float br0 = (float)((scene->bg_bottom_argb >> 16) & 255u) / 255.0f;
        float bg0 = (float)((scene->bg_bottom_argb >> 8)  & 255u) / 255.0f;
        float bb0 = (float)( scene->bg_bottom_argb        & 255u) / 255.0f;
        float g = fast_pow01(clamp01(y), 0.50f);
        float sr = br0 + (tr - br0) * g;
        float sg = bg0 + (tg - bg0) * g;
        float sb = bb0 + (tb - bb0) * g;
        if (nlights > 0) {
            float sd = clamp01(sm_v3_dot(dir, lights[0].dir));
            float mie = fast_pow01(sd, 6.0f) * 0.40f + fast_pow01(sd, 48.0f) * 0.55f;
            sr += lights[0].color.x * lights[0].intensity * mie;
            sg += lights[0].color.y * lights[0].intensity * mie;
            sb += lights[0].color.z * lights[0].intensity * mie;
        }
        return sm_v3(clamp01(sr / (1.0f + 0.25f * sr)),
                     clamp01(sg / (1.0f + 0.25f * sg)),
                     clamp01(sb / (1.0f + 0.25f * sb)));
    }

    if (mat->shade == SSC_SHADE_OCEAN) {
        float depth = v->r > 0.05f ? v->r : 0.05f;
        float shore = clamp01(v->g);
        float crest = clamp01(v->u);
        float foam_gain = mat->emissive.z > 0.0f ? mat->emissive.z : 0.9f;
        sm_vec3_t sun_dir = nlights > 0 ? lights[0].dir : sm_v3(0.5f, 0.35f, -0.78f);
        sm_vec3_t sun_col = nlights > 0 ? sm_v3_mul(lights[0].color, lights[0].intensity) : sm_v3(1.2f, 0.9f, 0.6f);
        float fresnel = 0.02f + 0.98f * fast_pow01(1.0f - clamp01(ndv), 5.0f);
        sm_vec3_t refl = sm_v3_sub(sm_v3_mul(wn, 2.0f * sm_v3_dot(wn, V)), V);
        float ry = refl.y > 0.02f ? refl.y : 0.02f;
        float tr = (float)((scene->bg_top_argb >> 16) & 255u) / 255.0f;
        float tg = (float)((scene->bg_top_argb >> 8)  & 255u) / 255.0f;
        float tb = (float)( scene->bg_top_argb        & 255u) / 255.0f;
        float br0 = (float)((scene->bg_bottom_argb >> 16) & 255u) / 255.0f;
        float bg0 = (float)((scene->bg_bottom_argb >> 8)  & 255u) / 255.0f;
        float bb0 = (float)( scene->bg_bottom_argb        & 255u) / 255.0f;
        float rg = fast_pow01(clamp01(ry), 0.50f);
        float sd = clamp01(sm_v3_dot(refl, sun_dir));
        float mie = fast_pow01(sd, 6.0f) * 0.40f + fast_pow01(sd, 48.0f) * 0.55f;
        float sky_r = br0 + (tr - br0) * rg + sun_col.x * mie;
        float sky_g = bg0 + (tg - bg0) * rg + sun_col.y * mie;
        float sky_b = bb0 + (tb - bb0) * rg + sun_col.z * mie;
        float shallow = expf(-depth * 0.30f);
        float w_ndl = clamp01(sm_v3_dot(wn, sun_dir) * 0.6f + 0.4f);
        float wb_r = (mat->albedo.x * (1.0f - shallow) + 0.05f * shallow) * (scene->ambient_sky.x * 0.85f + sun_col.x * w_ndl * 0.42f);
        float wb_g = (mat->albedo.y * (1.0f - shallow) + 0.36f * shallow) * (scene->ambient_sky.y * 0.85f + sun_col.y * w_ndl * 0.42f);
        float wb_b = (mat->albedo.z * (1.0f - shallow) + 0.40f * shallow) * (scene->ambient_sky.z * 0.85f + sun_col.z * w_ndl * 0.42f);
        sm_vec3_t H = sm_v3_norm(sm_v3_add(sun_dir, V));
        float ndh = clamp01(sm_v3_dot(wn, H));
        float spec = fast_pow01(ndh, 140.0f) * 2.0f + fast_pow01(ndh, 24.0f) * 0.25f;
        float cr = wb_r * (1.0f - fresnel) + sky_r * fresnel + sun_col.x * spec;
        float cg = wb_g * (1.0f - fresnel) + sky_g * fresnel + sun_col.y * spec;
        float cb = wb_b * (1.0f - fresnel) + sky_b * fresnel + sun_col.z * spec;
        float foam = clamp01((crest * 0.75f + shore * 0.85f) * foam_gain);
        if (foam > 0.02f) {
            float fl = 0.55f + 0.45f * w_ndl;
            cr = cr * (1.0f - foam) + 0.95f * fl * foam;
            cg = cg * (1.0f - foam) + 0.97f * fl * foam;
            cb = cb * (1.0f - foam) + 1.00f * fl * foam;
        }
        return sm_v3(clamp01(cr / (1.0f + 0.28f * cr)),
                     clamp01(cg / (1.0f + 0.28f * cg)),
                     clamp01(cb / (1.0f + 0.28f * cb)));
    }

    /* Hemisphere ambient (sky / ground). */
    float hemi = wn.y * 0.5f + 0.5f;
    sm_vec3_t amb = {
        scene->ambient_ground.x + (scene->ambient_sky.x - scene->ambient_ground.x) * hemi,
        scene->ambient_ground.y + (scene->ambient_sky.y - scene->ambient_ground.y) * hemi,
        scene->ambient_ground.z + (scene->ambient_sky.z - scene->ambient_ground.z) * hemi
    };

    float metallic = clamp01(mat->metallic);
    float rough = mat->roughness < 0.05f ? 0.05f : (mat->roughness > 1.0f ? 1.0f : mat->roughness);
    float diff_k = (1.0f - metallic * 0.72f);
    float spec_exp = (mat->shade == SSC_SHADE_LAMBERT) ? 0.0f : (4.0f + (1.0f - rough) * 60.0f);
    float spec_k = (mat->shade == SSC_SHADE_LAMBERT) ? 0.0f : (0.18f + (1.0f - rough) * 0.65f + metallic * 0.35f);

    sm_vec3_t col = {
        base.x * amb.x * diff_k + mat->emissive.x,
        base.y * amb.y * diff_k + mat->emissive.y,
        base.z * amb.z * diff_k + mat->emissive.z
    };

    sm_vec3_t f0 = {
        0.04f + (base.x - 0.04f) * metallic,
        0.04f + (base.y - 0.04f) * metallic,
        0.04f + (base.z - 0.04f) * metallic
    };

    for (int li = 0; li < nlights; ++li) {
        const gles_norm_light_t* lt = &lights[li];
        sm_vec3_t L = lt->dir;
        float ndl = sm_v3_dot(wn, L);
        if (ndl <= 0.0f) continue;
        float d = ndl * lt->intensity;
        col.x += base.x * lt->color.x * d * diff_k;
        col.y += base.y * lt->color.y * d * diff_k;
        col.z += base.z * lt->color.z * d * diff_k;

        if (spec_k > 0.0f && spec_exp > 0.0f) {
            sm_vec3_t H = sm_v3_norm(sm_v3_add(L, V));
            float ndh = sm_v3_dot(wn, H);
            if (ndh > 0.0f) {
                float s = fast_pow01(ndh, spec_exp) * spec_k * lt->intensity;
                col.x += (0.55f + f0.x) * lt->color.x * s;
                col.y += (0.55f + f0.y) * lt->color.y * s;
                col.z += (0.55f + f0.z) * lt->color.z * s;
            }
        }
    }

    if (mat->rim_strength > 0.001f) {
        float t = 1.0f - clamp01(ndv);
        float rim = t * t * t * mat->rim_strength;
        col.x += scene->ambient_sky.x * rim;
        col.y += scene->ambient_sky.y * rim;
        col.z += scene->ambient_sky.z * rim;
    }

    if (mat->linear_rgb) {
        /* Gentle Reinhard tone-map + sRGB encode. */
        col.x = srgb_encode(col.x / (1.0f + col.x));
        col.y = srgb_encode(col.y / (1.0f + col.y));
        col.z = srgb_encode(col.z / (1.0f + col.z));
    }

    return sm_v3(clamp01(col.x), clamp01(col.y), clamp01(col.z));
}

/* ---- Flush helpers ------------------------------------------------------ */

static void flush_col_batch(ewok_gles_state_t* st, col_batch_t* b, const sm_mat4_t* mvp,
                            bool cull_back, bool depth_write, bool blend, bool additive,
                            sdesk_frame_stats_t* stats) {
    if (b->count == 0u) return;

    glUseProgram(st->prog_color);
    glUniformMatrix4fv(st->loc_color_mvp, 1, GL_FALSE, mvp->m);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(depth_write ? GL_TRUE : GL_FALSE);

    if (cull_back) {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glFrontFace(GL_CCW);
    } else {
        glDisable(GL_CULL_FACE);
    }

    if (blend || additive) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, additive ? GL_ONE : GL_ONE_MINUS_SRC_ALPHA);
    } else {
        glDisable(GL_BLEND);
    }

    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glDisableVertexAttribArray(2);

    uint32_t offset = 0u;
    while (offset < b->count) {
        uint32_t chunk = b->count - offset;
        if (chunk > EWOK_GLES_MAX_BATCH_VERTS) {
            chunk = (EWOK_GLES_MAX_BATCH_VERTS / 3u) * 3u;
        }
        const gles_col_vert_t* ptr = b->data + offset;
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_col_vert_t), &ptr->x);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_col_vert_t), &ptr->r);
        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)chunk);
        offset += chunk;
        stats->draw_calls++;
    }

    stats->vertices_submitted += b->count;
    stats->triangles_submitted += b->count / 3u;
    stats->triangles_rendered += b->count / 3u;
    b->count = 0u;
}

static void draw_bg_and_grid(ewok_gles_state_t* st, const ssc_scene_t* scene,
                             const sm_mat4_t* vp, sdesk_frame_stats_t* stats) {
    /* Fullscreen gradient background quad in NDC (uMVP = identity). */
    float tr = (float)((scene->bg_top_argb >> 16) & 0xFFu) / 255.0f;
    float tg = (float)((scene->bg_top_argb >> 8) & 0xFFu) / 255.0f;
    float tb = (float)(scene->bg_top_argb & 0xFFu) / 255.0f;
    float br = (float)((scene->bg_bottom_argb >> 16) & 0xFFu) / 255.0f;
    float bg = (float)((scene->bg_bottom_argb >> 8) & 0xFFu) / 255.0f;
    float bb = (float)(scene->bg_bottom_argb & 0xFFu) / 255.0f;

    glClearColor(br, bg, bb, 1.0f);
    glClearDepthf(1.0f);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (scene->bg_top_argb != scene->bg_bottom_argb) {
        /* Split the fullscreen gradient quad into horizontal bands.  The
         * gradient is linear in screen y (colors depend only on the top/bottom
         * row), so lerped band edges reproduce the 2-triangle quad exactly.
         * On tile-per-triangle rasterizers a single screen-filling triangle
         * only engages one workgroup (measured ~7ms for the 2-tri bg quad);
         * 32 bands give 64 independent workgroups instead.
         * Pixel-ordered rasterizers (Apple9 kind-7 pixord/pixfast) are the
         * opposite: every pixel walks the candidates binned to its tile, so
         * MORE bands = MORE candidates per tile = slower.  There a single
         * quad (2 tris, 2 candidates everywhere) is optimal. */
        enum { BG_BANDS_MAX = 32 };
        const int bands = (st->gpu_ver == 8132u) ? 1 : BG_BANDS_MAX;
        gles_col_vert_t quad[BG_BANDS_MAX * 6];
        gles_col_vert_t* q = quad;
        for (int b = 0; b < bands; ++b) {
            float t0 = (float)b / (float)bands;
            float t1 = (float)(b + 1) / (float)bands;
            float y0 = 1.0f - 2.0f * t0;
            float y1 = 1.0f - 2.0f * t1;
            float r0 = tr + (br - tr) * t0, g0 = tg + (bg - tg) * t0, b0 = tb + (bb - tb) * t0;
            float r1 = tr + (br - tr) * t1, g1 = tg + (bg - tg) * t1, b1 = tb + (bb - tb) * t1;
            q[0] = (gles_col_vert_t){ -1.0f, y0, 0.999f, 1.0f, r0, g0, b0, 1.0f };
            q[1] = (gles_col_vert_t){ -1.0f, y1, 0.999f, 1.0f, r1, g1, b1, 1.0f };
            q[2] = (gles_col_vert_t){  1.0f, y1, 0.999f, 1.0f, r1, g1, b1, 1.0f };
            q[3] = q[0];
            q[4] = q[2];
            q[5] = (gles_col_vert_t){  1.0f, y0, 0.999f, 1.0f, r0, g0, b0, 1.0f };
            q += 6;
        }
        sm_mat4_t ident = sm_m4_identity();
        glUseProgram(st->prog_color);
        glUniformMatrix4fv(st->loc_color_mvp, 1, GL_FALSE, ident.m);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glDisableVertexAttribArray(2);
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_col_vert_t), &quad[0].x);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_col_vert_t), &quad[0].r);
        glDrawArrays(GL_TRIANGLES, 0, bands * 6);
        stats->draw_calls++;
    }

    /* Optional subtle ground grid (thin ribbons on y = -0.002). */
    if (scene->show_grid) {
        const int half = 6;
        const float w = 0.012f;
        const float y = -0.002f;
        col_batch_t* gb = &st->opaque_nocull;
        for (int i = -half; i <= half; ++i) {
            float c = (float)i;
            bool axis = (i == 0);
            float r = axis ? 0.30f : 0.16f;
            float g = axis ? 0.42f : 0.23f;
            float b = axis ? 0.62f : 0.36f;
            if (!col_batch_reserve(gb, 12u)) break;
            /* Line along X at z = c */
            gles_col_vert_t* v = gb->data + gb->count;
            v[0] = (gles_col_vert_t){ -(float)half, y, c - w, 1.0f, r, g, b, 1.0f };
            v[1] = (gles_col_vert_t){  (float)half, y, c - w, 1.0f, r, g, b, 1.0f };
            v[2] = (gles_col_vert_t){  (float)half, y, c + w, 1.0f, r, g, b, 1.0f };
            v[3] = v[0]; v[4] = v[2];
            v[5] = (gles_col_vert_t){ -(float)half, y, c + w, 1.0f, r, g, b, 1.0f };
            /* Line along Z at x = c */
            v[6]  = (gles_col_vert_t){ c - w, y, -(float)half, 1.0f, r, g, b, 1.0f };
            v[7]  = (gles_col_vert_t){ c + w, y, -(float)half, 1.0f, r, g, b, 1.0f };
            v[8]  = (gles_col_vert_t){ c + w, y,  (float)half, 1.0f, r, g, b, 1.0f };
            v[9]  = v[6]; v[10] = v[8];
            v[11] = (gles_col_vert_t){ c - w, y,  (float)half, 1.0f, r, g, b, 1.0f };
            gb->count += 12u;
        }
        (void)vp;
    }
}

/* ---- Backend vtable methods --------------------------------------------- */

static bool ewok_gles_probe(sdesk_hw_caps_t* caps) {
    uint32_t ver = 0u;
    if (has_g2d() == 0 && g2d_get_version(&ver) == G2D_OK) {
        if (caps) caps->gpu_ver = ver;
    }
    if (ewok_gpu_ver_has_3d(ver) || ewok_allow_sw_gles()) {
        if (caps) {
            caps->caps_mask |= SDESK_CAP_GLES3_EGL;
            if (ewok_gpu_ver_has_3d(ver)) caps->caps_mask |= SDESK_CAP_G2D_PGL3D;
        }
        return true;
    }
    return false;
}

static const char* ewok_gles_driver(void* state) {
    ewok_gles_state_t* st = (ewok_gles_state_t*)state;
    return (st && st->driver_str[0]) ? st->driver_str : "EwokOS GPU (GLES2)";
}

static void ewok_gles_destroy(void* state) {
    ewok_gles_state_t* st = (ewok_gles_state_t*)state;
    if (!st) return;

    if (st->dpy != EGL_NO_DISPLAY) {
        if (st->ctx != EGL_NO_CONTEXT && st->surf != EGL_NO_SURFACE) {
            eglMakeCurrent(st->dpy, st->surf, st->surf, st->ctx);
            for (uint32_t i = 0; i < EWOK_GLES_TEX_CACHE_SLOTS; ++i) {
                if (st->tex_cache[i].gl_tex) {
                    glDeleteTextures(1, &st->tex_cache[i].gl_tex);
                }
            }
            if (st->prog_color) glDeleteProgram(st->prog_color);
            if (st->prog_texcol) glDeleteProgram(st->prog_texcol);
        }
        eglMakeCurrent(st->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (st->ctx != EGL_NO_CONTEXT) eglDestroyContext(st->dpy, st->ctx);
        if (st->surf != EGL_NO_SURFACE) eglDestroySurface(st->dpy, st->surf);
        eglTerminate(st->dpy);
    }

    col_batch_free(&st->opaque_cull);
    col_batch_free(&st->opaque_nocull);
    col_batch_free(&st->alpha_batch);
    col_batch_free(&st->add_batch);
    tex_batch_free(&st->tex_batch);
    free(st->read_rgba);
    free(st->tex_rgba);
    free(st->shade_scratch);
    free(st);
}

static void* ewok_gles_create(uint32_t width, uint32_t height, bool enable_sokol_gfx) {
    (void)enable_sokol_gfx;
    uint32_t ver = 0u;
    if (has_g2d() == 0) (void)g2d_get_version(&ver);
    bool allow_sw = ewok_allow_sw_gles();
    if (!ewok_gpu_ver_has_3d(ver) && !allow_sw) return NULL;

    ewok_gles_state_t* st = (ewok_gles_state_t*)calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->dpy = EGL_NO_DISPLAY;
    st->surf = EGL_NO_SURFACE;
    st->ctx = EGL_NO_CONTEXT;
    st->width = width ? width : 64u;
    st->height = height ? height : 64u;
    st->gpu_ver = ver;

    st->dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (st->dpy == EGL_NO_DISPLAY) { ewok_gles_destroy(st); return NULL; }
    EGLint maj = 0, min = 0;
    if (!eglInitialize(st->dpy, &maj, &min)) { ewok_gles_destroy(st); return NULL; }

    static const EGLint cfg_attr[] = {
        EGL_SURFACE_TYPE,    EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE,        8,
        EGL_GREEN_SIZE,      8,
        EGL_BLUE_SIZE,       8,
        EGL_ALPHA_SIZE,      8,
        EGL_DEPTH_SIZE,      16,
        EGL_NONE
    };
    EGLint ncfg = 0;
    if (!eglChooseConfig(st->dpy, cfg_attr, &st->cfg, 1, &ncfg) || ncfg < 1) {
        ewok_gles_destroy(st);
        return NULL;
    }

    EGLint pb_attr[] = {
        EGL_WIDTH,  (EGLint)st->width,
        EGL_HEIGHT, (EGLint)st->height,
        EGL_NONE
    };
    st->surf = eglCreatePbufferSurface(st->dpy, st->cfg, pb_attr);
    if (st->surf == EGL_NO_SURFACE) { ewok_gles_destroy(st); return NULL; }

    static const EGLint ctx_attr[] = {
        EGL_CONTEXT_CLIENT_VERSION, 2,
        EGL_NONE
    };
    st->ctx = eglCreateContext(st->dpy, st->cfg, EGL_NO_CONTEXT, ctx_attr);
    if (st->ctx == EGL_NO_CONTEXT) { ewok_gles_destroy(st); return NULL; }

    if (!eglMakeCurrent(st->dpy, st->surf, st->surf, st->ctx)) {
        ewok_gles_destroy(st);
        return NULL;
    }

    st->prog_color = link_program(k_color_vs, k_color_fs, "aPosition", "aColor", NULL);
    if (!st->prog_color) { ewok_gles_destroy(st); return NULL; }
    st->loc_color_mvp = glGetUniformLocation(st->prog_color, "uMVP");

    /* Confirm the real board GPU accepted our geometry kernel (PGL_G3D).
     * If not (e.g. Orin without GA10B_ENABLE=1 or non-GPU board), decline
     * cleanly so sdesk_create() falls back to Sokol SW (AArch64 NEON). */
    glUseProgram(st->prog_color);
    st->hw_active = (glGpuActiveEWOK() != 0);
    if (!st->hw_active && !allow_sw) {
        ewok_gles_destroy(st);
        return NULL;
    }

    st->prog_texcol = link_program(k_texcol_vs, k_texcol_fs, "aPosition", "aTexCoord", "aColor");
    if (st->prog_texcol) {
        st->loc_texcol_mvp = glGetUniformLocation(st->prog_texcol, "uMVP");
        st->loc_texcol_tex = glGetUniformLocation(st->prog_texcol, "uTex");
        glUseProgram(st->prog_texcol);
        st->texcol_ok = (glGpuActiveEWOK() != 0) || allow_sw;
    }

    if (st->hw_active) {
        snprintf(st->driver_str, sizeof(st->driver_str),
                 "EwokOS GPU (%s · GLES2)", ewok_gpu_name_for_ver(ver));
    } else {
        const char* ren = (const char*)glGetString(GL_RENDERER);
        snprintf(st->driver_str, sizeof(st->driver_str),
                 "EwokOS GLES2 (%s)", (ren && ren[0]) ? ren : "SW Test");
    }

    glViewport(0, 0, (GLsizei)st->width, (GLsizei)st->height);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    return st;
}

static bool ewok_gles_resize(void* state, uint32_t width, uint32_t height) {
    ewok_gles_state_t* st = (ewok_gles_state_t*)state;
    if (!st || width == 0u || height == 0u) return false;
    if (width == st->width && height == st->height) return true;

    EGLint pb_attr[] = {
        EGL_WIDTH,  (EGLint)width,
        EGL_HEIGHT, (EGLint)height,
        EGL_NONE
    };
    EGLSurface ns = eglCreatePbufferSurface(st->dpy, st->cfg, pb_attr);
    if (ns == EGL_NO_SURFACE) return false;
    if (!eglMakeCurrent(st->dpy, ns, ns, st->ctx)) {
        eglDestroySurface(st->dpy, ns);
        return false;
    }
    eglDestroySurface(st->dpy, st->surf);
    st->surf = ns;
    st->width = width;
    st->height = height;
    glViewport(0, 0, (GLsizei)width, (GLsizei)height);
    return true;
}

/* Blit the engine's rendered backbuffer directly into the present target's
 * canvas rectangle on the 2D engine.  The GPU framebuffer is top-down
 * 0xAARRGGBB shm with opaque alpha (all raster kernels force alpha 255), so
 * copying it verbatim is pixel-identical to the former readback + flip. */
static bool ewok_gles_present_blt(ewok_gles_state_t* st, uint32_t width, uint32_t height) {
    const ssc_present_target_t* t = &st->present;
    if (!t->valid || !t->base || t->shm_id <= 0 ||
        t->w != width || t->h != height ||
        t->off_x < 0 || t->off_y < 0 ||
        (uint32_t)t->off_x + width > t->canvas_w ||
        (uint32_t)t->off_y + height > t->canvas_h) {
        return false;
    }

    int bw = 0, bh = 0;
    uint32_t* bb = (uint32_t*)gles_engine_backbuffer();
    gles_engine_backbuffer_size(&bw, &bh);
    int bb_shm = gles_engine_backbuffer_shm();
    if (!bb || bw <= 0 || bh <= 0 ||
        (uint32_t)bw != width || (uint32_t)bh != height ||
        gles_engine_bitdepth() != 32 || bb_shm <= 0) {
        return false;
    }

    graph_t src, dst;
    graph_init(&src, bb, (int32_t)bw, (int32_t)bh);
    src.shm_id = bb_shm;
    graph_init(&dst, t->base, (int32_t)t->canvas_w, (int32_t)t->canvas_h);
    dst.shm_id = t->shm_id;
    int br = G2D_ERR_NOT_SUPPORTED;
    if (graph_g2d_avaliable(&src) == 0 && graph_g2d_avaliable(&dst) == 0) {
        br = graph_blt_g2d(&src, 0, 0, (int32_t)width, (int32_t)height, &dst,
                           t->off_x, t->off_y, (int32_t)width, (int32_t)height);
        if (br == G2D_OK) return true;
    }
    /* Terminal results: submitted GPU work may still own the surfaces, so
     * the CPU must not touch them (g2dclient already quiesced us). */
    if (br == G2D_ERR_TIMEOUT || br == G2D_ERR_MMU_FAULT) return false;
    /* FAILED / NOT_SUPPORTED are replayable on the CPU. The A2D blitter
     * declines packed pitches not aligned to 64 bytes (width not a multiple
     * of 16), which every drag-resize produces; both shm canvases are mapped
     * here, so publish the frame with a plain row copy instead of failing
     * the render (which would drop the whole context to software). */
    for (uint32_t y = 0; y < height; ++y)
        memcpy(t->base + ((size_t)t->off_y + y) * (size_t)t->canvas_w + (size_t)t->off_x,
               bb + (size_t)y * (size_t)bw, (size_t)width * sizeof(uint32_t));
    return true;
}

static void ewok_gles_set_present_target(void* state, const ssc_present_target_t* target) {
    ewok_gles_state_t* st = (ewok_gles_state_t*)state;
    if (!st) return;
    if (target) st->present = *target;
    else memset(&st->present, 0, sizeof(st->present));
}

static bool ewok_gles_render_scene(void* state, const ssc_scene_t* scene,
                                   uint32_t* dst_argb, uint32_t width, uint32_t height,
                                   sdesk_frame_stats_t* out_stats) {
    ewok_gles_state_t* st = (ewok_gles_state_t*)state;
    if (!st || !scene || width == 0u || height == 0u) return false;
    /* dst_argb == NULL requests direct present into the target canvas. */
    const bool direct_present = (dst_argb == NULL);
    if (direct_present &&
        (!st->present.valid || st->present.w != width || st->present.h != height))
        return false;
    if (width != st->width || height != st->height) {
        if (!ewok_gles_resize(st, width, height)) return false;
    }

    uint64_t t0 = sdesk_now_us();
    sdesk_frame_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    st->frame_seq++;

    eglMakeCurrent(st->dpy, st->surf, st->surf, st->ctx);
    glViewport(0, 0, (GLsizei)width, (GLsizei)height);

    st->opaque_cull.count = 0u;
    st->opaque_nocull.count = 0u;
    st->alpha_batch.count = 0u;
    st->add_batch.count = 0u;

    sm_mat4_t vp = scene_vp(&scene->camera, width, height);
    draw_bg_and_grid(st, scene, &vp, &stats);

    /* Normalize light directions once per frame, not once per vertex. */
    gles_norm_light_t norm_lights[SSC_MAX_LIGHTS];
    int nlights = 0;
    for (int li = 0; li < SSC_MAX_LIGHTS; ++li) {
        const ssc_light_t* lt = &scene->lights[li];
        if (!lt->enabled || lt->intensity <= 0.0f) continue;
        norm_lights[nlights].dir = sm_v3_norm(lt->direction);
        norm_lights[nlights].color = lt->color;
        norm_lights[nlights].intensity = lt->intensity;
        ++nlights;
    }

    const ssc_node_t* nodes = scene->nodes ? scene->nodes : scene->inline_nodes;
    uint32_t ncount = scene->node_count;

    /* Pass 1: Stage untextured meshes into coalesced GPU batches, and draw
     * textured opaque meshes directly via the GPU texcol kernel. */
    for (uint32_t ni = 0; ni < ncount; ++ni) {
        const ssc_node_t* n = &nodes[ni];
        if (!n->active || !n->visible || !n->mesh) continue;
        const ssc_mesh_t* mesh = n->mesh;
        if (!mesh->vertices || (!mesh->indices && !mesh->indices32) || mesh->index_count < 3u) continue;

        sm_mat4_t world = node_matrix(n);
        sm_mat4_t mvp = sm_m4_mul(vp, world);
        if (node_frustum_culled(mesh, &mvp)) continue;

        const ssc_material_t* mat = &n->material;
        float opacity = clamp01(mat->opacity > 0.0f ? mat->opacity : 1.0f);
        bool is_add = mat->additive;
        bool is_alpha = (!is_add) && (mat->blend || opacity < 0.999f);
        bool neg_det = mat3_det(&world) < 0.0f;
        bool use_texcol = st->texcol_ok &&
                          mat->texture && mat->texture->pixels &&
                          mat->texture->width > 0u && mat->texture->height > 0u;

        if (use_texcol && !is_alpha && !is_add) {
            GLuint gl_tex = ewok_gles_get_texture(st, mat->texture);
            if (gl_tex) {
                st->tex_batch.vcount = 0u;
                st->tex_batch.icount = 0u;
                uint32_t tris = mesh->index_count / 3u;
                if (tex_batch_reserve(&st->tex_batch, mesh->vertex_count, tris * 3u)) {
                    for (uint32_t vi = 0; vi < mesh->vertex_count; ++vi) {
                        const ssc_vertex_t* sv = &mesh->vertices[vi];
                        sm_vec3_t wp = sm_m4_mul_point(world, sv->pos);
                        sm_vec3_t wn = transform_normal(&world, sv->normal);
                        sm_vec3_t lc = shade_vertex(scene, mat, norm_lights, nlights, wp, wn, sv, false);
                        st->tex_batch.verts[vi] = (gles_tex_vert_t){
                            wp.x, wp.y, wp.z, 1.0f,
                            sv->u, sv->v,
                            lc.x, lc.y, lc.z, opacity
                        };
                    }
                    st->tex_batch.vcount = mesh->vertex_count;
                    if (mesh->vertex_count <= 65535u) {
                        for (uint32_t ti = 0; ti < tris; ++ti) {
                            uint32_t i0 = ssc_mesh_index(mesh, ti * 3u + 0u);
                            uint32_t i1 = ssc_mesh_index(mesh, ti * 3u + (neg_det ? 2u : 1u));
                            uint32_t i2 = ssc_mesh_index(mesh, ti * 3u + (neg_det ? 1u : 2u));
                            st->tex_batch.indices[ti * 3u + 0u] = (uint16_t)i0;
                            st->tex_batch.indices[ti * 3u + 1u] = (uint16_t)i1;
                            st->tex_batch.indices[ti * 3u + 2u] = (uint16_t)i2;
                        }
                        st->tex_batch.icount = tris * 3u;

                        glUseProgram(st->prog_texcol);
                        glUniformMatrix4fv(st->loc_texcol_mvp, 1, GL_FALSE, vp.m);
                        glActiveTexture(GL_TEXTURE0);
                        glBindTexture(GL_TEXTURE_2D, gl_tex);
                        glUniform1i(st->loc_texcol_tex, 0);
                        /* The fixed texcol raster kernel only implements imgui's
                         * state: SRC_ALPHA over blend, no depth test, no culling.
                         * This path is opaque-only (alpha=1), so SRC_ALPHA over is
                         * a plain copy; matching that state keeps the draw on the
                         * GPU instead of declining to the CPU interpreter. The
                         * floor is the farthest surface and is staged first, so
                         * painter's order holds without a depth buffer. */
                        glDisable(GL_DEPTH_TEST);
                        glDepthMask(GL_FALSE);
                        glDisable(GL_CULL_FACE);
                        glEnable(GL_BLEND);
                        glBlendEquation(GL_FUNC_ADD);
                        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
                                            GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                        glEnableVertexAttribArray(0);
                        glEnableVertexAttribArray(1);
                        glEnableVertexAttribArray(2);
                        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_tex_vert_t), &st->tex_batch.verts[0].x);
                        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_tex_vert_t), &st->tex_batch.verts[0].u);
                        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, (GLsizei)sizeof(gles_tex_vert_t), &st->tex_batch.verts[0].r);
                        glDrawElements(GL_TRIANGLES, (GLsizei)st->tex_batch.icount, GL_UNSIGNED_SHORT, st->tex_batch.indices);
                        stats.draw_calls++;
                        stats.vertices_submitted += st->tex_batch.icount;
                        stats.triangles_submitted += tris;
                        stats.triangles_rendered += tris;
                        continue;
                    }
                }
            }
        }

        col_batch_t* target = is_add ? &st->add_batch
                            : is_alpha ? &st->alpha_batch
                            : mat->double_sided ? &st->opaque_nocull
                            : &st->opaque_cull;

        /* Procedural radial FX billboards/rings: emit smooth radial alpha fans
         * directly into the coalesced GPU batch (zero extra draw calls). */
        if (mat->shade == SSC_SHADE_GLOW) {
            const uint32_t segs = 16u;
            if (col_batch_reserve(target, segs * 3u)) {
                sm_vec3_t c = sm_m4_mul_point(world, sm_v3(0.0f, 0.0f, 0.0f));
                sm_vec3_t ax = sm_v3_sub(sm_m4_mul_point(world, sm_v3(0.5f, 0.0f, 0.0f)), c);
                sm_vec3_t ay = sm_v3_sub(sm_m4_mul_point(world, sm_v3(0.0f, 0.5f, 0.0f)), c);
                float rad = 0.5f * (sm_v3_len(ax) + sm_v3_len(ay));
                sm_vec3_t fwd = sm_v3_norm(sm_v3_sub(scene->camera.position, c));
                sm_vec3_t right = sm_v3_norm(sm_v3_cross(scene->camera.up, fwd));
                sm_vec3_t up = sm_v3_cross(fwd, right);
                sm_vec3_t gc = sm_v3(clamp01(mat->albedo.x + mat->emissive.x),
                                     clamp01(mat->albedo.y + mat->emissive.y),
                                     clamp01(mat->albedo.z + mat->emissive.z));
                gles_col_vert_t* out = target->data + target->count;
                for (uint32_t s = 0; s < segs; ++s) {
                    float a0 = (float)s * (2.0f * SM_PI / (float)segs);
                    float a1 = (float)(s + 1u) * (2.0f * SM_PI / (float)segs);
                    sm_vec3_t p0 = sm_v3_add(c, sm_v3_add(sm_v3_mul(right, cosf(a0) * rad),
                                                          sm_v3_mul(up,    sinf(a0) * rad)));
                    sm_vec3_t p1 = sm_v3_add(c, sm_v3_add(sm_v3_mul(right, cosf(a1) * rad),
                                                          sm_v3_mul(up,    sinf(a1) * rad)));
                    out[0] = (gles_col_vert_t){ c.x,  c.y,  c.z,  1.0f, gc.x, gc.y, gc.z, opacity };
                    out[1] = (gles_col_vert_t){ p0.x, p0.y, p0.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    out[2] = (gles_col_vert_t){ p1.x, p1.y, p1.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    out += 3;
                }
                target->count += segs * 3u;
            }
            continue;
        }
        if (mat->shade == SSC_SHADE_RUNE || mat->shade == SSC_SHADE_RANGE ||
            mat->shade == SSC_SHADE_SHOCK) {
            const uint32_t segs = 28u;
            if (col_batch_reserve(target, segs * 12u)) {
                sm_vec3_t gc = sm_v3(clamp01(mat->albedo.x + mat->emissive.x),
                                     clamp01(mat->albedo.y + mat->emissive.y),
                                     clamp01(mat->albedo.z + mat->emissive.z));
                const float r_in = 0.34f, r_mid = 0.43f, r_out = 0.50f;
                gles_col_vert_t* out = target->data + target->count;
                for (uint32_t s = 0; s < segs; ++s) {
                    float a0 = (float)s * (2.0f * SM_PI / (float)segs);
                    float a1 = (float)(s + 1u) * (2.0f * SM_PI / (float)segs);
                    float c0 = cosf(a0), s0 = sinf(a0);
                    float c1 = cosf(a1), s1 = sinf(a1);
                    sm_vec3_t pi0 = sm_m4_mul_point(world, sm_v3(c0 * r_in,  0.0f, s0 * r_in));
                    sm_vec3_t pi1 = sm_m4_mul_point(world, sm_v3(c1 * r_in,  0.0f, s1 * r_in));
                    sm_vec3_t pm0 = sm_m4_mul_point(world, sm_v3(c0 * r_mid, 0.0f, s0 * r_mid));
                    sm_vec3_t pm1 = sm_m4_mul_point(world, sm_v3(c1 * r_mid, 0.0f, s1 * r_mid));
                    sm_vec3_t po0 = sm_m4_mul_point(world, sm_v3(c0 * r_out, 0.0f, s0 * r_out));
                    sm_vec3_t po1 = sm_m4_mul_point(world, sm_v3(c1 * r_out, 0.0f, s1 * r_out));
                    gles_col_vert_t vi0 = { pi0.x, pi0.y, pi0.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    gles_col_vert_t vi1 = { pi1.x, pi1.y, pi1.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    gles_col_vert_t vm0 = { pm0.x, pm0.y, pm0.z, 1.0f, gc.x, gc.y, gc.z, opacity * 0.9f };
                    gles_col_vert_t vm1 = { pm1.x, pm1.y, pm1.z, 1.0f, gc.x, gc.y, gc.z, opacity * 0.9f };
                    gles_col_vert_t vo0 = { po0.x, po0.y, po0.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    gles_col_vert_t vo1 = { po1.x, po1.y, po1.z, 1.0f, gc.x, gc.y, gc.z, 0.0f };
                    out[0] = vi0; out[1] = vm0; out[2] = vm1;
                    out[3] = vi0; out[4] = vm1; out[5] = vi1;
                    out[6] = vm0; out[7] = vo0; out[8] = vo1;
                    out[9] = vm0; out[10] = vo1; out[11] = vm1;
                    out += 12;
                }
                target->count += segs * 12u;
            }
            continue;
        }

        uint32_t tris = mesh->index_count / 3u;
        if (!col_batch_reserve(target, tris * 3u)) continue;

        /* Smooth-shaded meshes: transform + shade each unique vertex once,
         * then assemble triangles from the cache (shared vertices used to
         * be re-shaded for every referencing triangle). Flat shading needs
         * per-face normals and keeps the inline path. */
        gles_shaded_vert_t* cache = NULL;
        if (!mat->flat && mesh->vertex_count > 0u) {
            if (mesh->vertex_count > st->shade_cap) {
                uint32_t ncap = st->shade_cap ? st->shade_cap : 1024u;
                while (ncap < mesh->vertex_count) ncap *= 2u;
                gles_shaded_vert_t* p = (gles_shaded_vert_t*)realloc(
                    st->shade_scratch, (size_t)ncap * sizeof(*p));
                if (p) { st->shade_scratch = p; st->shade_cap = ncap; }
            }
            if (mesh->vertex_count <= st->shade_cap) {
                cache = st->shade_scratch;
                for (uint32_t vi = 0; vi < mesh->vertex_count; ++vi) {
                    const ssc_vertex_t* sv = &mesh->vertices[vi];
                    gles_shaded_vert_t* cv = &cache[vi];
                    cv->pos = sm_m4_mul_point(world, sv->pos);
                    cv->nrm = transform_normal(&world, sv->normal);
                    cv->col = shade_vertex(scene, mat, norm_lights, nlights,
                                           cv->pos, cv->nrm, sv, true);
                }
            }
        }

        gles_col_vert_t* out = target->data + target->count;
        for (uint32_t ti = 0; ti < tris; ++ti) {
            uint32_t idx[3];
            idx[0] = ssc_mesh_index(mesh, ti * 3u + 0u);
            idx[1] = ssc_mesh_index(mesh, ti * 3u + (neg_det ? 2u : 1u));
            idx[2] = ssc_mesh_index(mesh, ti * 3u + (neg_det ? 1u : 2u));
            if (idx[0] >= mesh->vertex_count || idx[1] >= mesh->vertex_count || idx[2] >= mesh->vertex_count) {
                continue;
            }
            if (cache) {
                const gles_shaded_vert_t* a = &cache[idx[0]];
                const gles_shaded_vert_t* b = &cache[idx[1]];
                const gles_shaded_vert_t* c = &cache[idx[2]];
                out[0] = (gles_col_vert_t){ a->pos.x, a->pos.y, a->pos.z, 1.0f, a->col.x, a->col.y, a->col.z, opacity };
                out[1] = (gles_col_vert_t){ b->pos.x, b->pos.y, b->pos.z, 1.0f, b->col.x, b->col.y, b->col.z, opacity };
                out[2] = (gles_col_vert_t){ c->pos.x, c->pos.y, c->pos.z, 1.0f, c->col.x, c->col.y, c->col.z, opacity };
            } else {
                const ssc_vertex_t* sv0 = &mesh->vertices[idx[0]];
                const ssc_vertex_t* sv1 = &mesh->vertices[idx[1]];
                const ssc_vertex_t* sv2 = &mesh->vertices[idx[2]];

                sm_vec3_t wp0 = sm_m4_mul_point(world, sv0->pos);
                sm_vec3_t wp1 = sm_m4_mul_point(world, sv1->pos);
                sm_vec3_t wp2 = sm_m4_mul_point(world, sv2->pos);

                sm_vec3_t fn = sm_v3_norm(sm_v3_cross(sm_v3_sub(wp1, wp0), sm_v3_sub(wp2, wp0)));

                sm_vec3_t c0 = shade_vertex(scene, mat, norm_lights, nlights, wp0, fn, sv0, true);
                sm_vec3_t c1 = shade_vertex(scene, mat, norm_lights, nlights, wp1, fn, sv1, true);
                sm_vec3_t c2 = shade_vertex(scene, mat, norm_lights, nlights, wp2, fn, sv2, true);

                out[0] = (gles_col_vert_t){ wp0.x, wp0.y, wp0.z, 1.0f, c0.x, c0.y, c0.z, opacity };
                out[1] = (gles_col_vert_t){ wp1.x, wp1.y, wp1.z, 1.0f, c1.x, c1.y, c1.z, opacity };
                out[2] = (gles_col_vert_t){ wp2.x, wp2.y, wp2.z, 1.0f, c2.x, c2.y, c2.z, opacity };
            }
            out += 3;
            target->count += 3u;
        }
    }

    /* Flush coalesced batches in proper depth/blend order. */
    flush_col_batch(st, &st->opaque_cull,   &vp, true,  true,  false, false, &stats);
    flush_col_batch(st, &st->opaque_nocull, &vp, false, true,  false, false, &stats);
    flush_col_batch(st, &st->alpha_batch,   &vp, false, false, true,  false, &stats);
    flush_col_batch(st, &st->add_batch,     &vp, false, false, true,  true,  &stats);

    glFinish();

    if (direct_present) {
        if (!ewok_gles_present_blt(st, width, height)) return false;
    } else {
        /* Read back into caller's top-down 0xAARRGGBB buffer. */
        uint32_t need_bytes = width * height * 4u;
        if (need_bytes > st->read_cap) {
            uint8_t* p = (uint8_t*)realloc(st->read_rgba, need_bytes);
            if (!p) return false;
            st->read_rgba = p;
            st->read_cap = need_bytes;
        }
        glReadPixels(0, 0, (GLsizei)width, (GLsizei)height, GL_RGBA, GL_UNSIGNED_BYTE, st->read_rgba);

        const uint32_t row_bytes = width * 4u;
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* src = st->read_rgba + (size_t)(height - 1u - y) * row_bytes;
            uint32_t* dst = dst_argb + (size_t)y * width;
            for (uint32_t x = 0; x < width; ++x) {
                uint32_t r = src[x * 4u + 0u];
                uint32_t g = src[x * 4u + 1u];
                uint32_t b = src[x * 4u + 2u];
                dst[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
            }
        }
    }

    stats.draw_us = (uint32_t)(sdesk_now_us() - t0);
    if (out_stats) *out_stats = stats;
    return true;
}

static bool ewok_gles_is_sg_active(void* state) {
    (void)state;
    return false;
}

const sdesk_backend_ops_t sdesk_backend_ewok_gles = {
    .kind                = SDESK_BACKEND_GLES3,
    .id                  = "gles3",
    .display_name        = "EwokOS Hardware GPU (GLES2)",
    .gpu_accelerated     = true,
    .required_cap        = SDESK_CAP_GLES3_EGL,
    .driver              = ewok_gles_driver,
    .probe               = ewok_gles_probe,
    .create              = ewok_gles_create,
    .resize              = ewok_gles_resize,
    .render_scene        = ewok_gles_render_scene,
    .acquire             = NULL,
    .release             = NULL,
    .set_present_target  = ewok_gles_set_present_target,
    .is_sokol_gfx_active = ewok_gles_is_sg_active,
    .destroy             = ewok_gles_destroy,
};

#endif /* DESK_OS_EWOKOS && SDESK_EWOK_GLES */
