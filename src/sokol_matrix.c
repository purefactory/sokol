/* sokol_matrix.c — Authentic 1999 "The Matrix" 3D Digital Rain with Optical DoF.
 *
 * Faithful to Simon Whiteley's original 1999 film code:
 *   1. High-resolution 8x11 thin-stroke glyph atlas: horizontally MIRRORED
 *      half-width Katakana + Arabic numerals + classic Matrix symbols (: . = * + - ¦ Z).
 *   2. True quantized grid cell stepping: every glyph sits at a FIXED 3D grid cell
 *      (never slides smoothly!). Only the bright scan cursor advances downward cell-by-cell,
 *      igniting stationary characters into incandescent white-mint phosphor that decays
 *      exponentially with sporadic stationary glyph mutations & occasional bright "hot" glyphs.
 *   3. Pure black cinema void with authentic 1999 Wachowski P31 CRT phosphor green curve,
 *      horizontal-biased CRT halation glow, and subtle CRT scanline texture.
 *   4. True 3D volumetric layering (216-240 dense columns across 5 depth strata) +
 *      optical Circle-of-Confusion Depth-of-Field (crisp focal plane, large soft foreground
 *      cinema bokeh, atmospheric far-field defocus).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "sokol/sokol_math.h"
#include "sokol/sokol_matrix.h"

/* 56 authentic thin-stroke 8x11 glyphs (Katakana + numerals + Matrix symbols).
 * Katakana glyphs (indices 16..55) are rendered HORIZONTALLY MIRRORED at draw time,
 * strictly reproducing Simon Whiteley's iconic 1999 film title & monitor design! */
#define SMX_GLYPH_COUNT   56
#define SMX_KATAKANA_FROM 16

static const uint8_t k_glyphs[SMX_GLYPH_COUNT][11] = {
    /* 0..9: Authentic tall narrow Matrix numerals (8x11) */
    {0x3C,0x66,0x66,0x6E,0x76,0x66,0x66,0x66,0x66,0x66,0x3C}, /* 0 */
    {0x18,0x38,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x7E}, /* 1 */
    {0x3C,0x66,0x06,0x06,0x0C,0x18,0x30,0x60,0x60,0x66,0x7E}, /* 2 */
    {0x3C,0x66,0x06,0x06,0x1C,0x06,0x06,0x06,0x06,0x66,0x3C}, /* 3 */
    {0x0C,0x1C,0x2C,0x4C,0x4C,0x7E,0x0C,0x0C,0x0C,0x0C,0x0C}, /* 4 */
    {0x7E,0x60,0x60,0x7C,0x06,0x06,0x06,0x06,0x06,0x66,0x3C}, /* 5 */
    {0x3C,0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x66,0x66,0x3C}, /* 6 */
    {0x7E,0x06,0x06,0x0C,0x0C,0x18,0x18,0x18,0x18,0x18,0x18}, /* 7 */
    {0x3C,0x66,0x66,0x66,0x3C,0x66,0x66,0x66,0x66,0x66,0x3C}, /* 8 */
    {0x3C,0x66,0x66,0x66,0x66,0x3E,0x06,0x06,0x06,0x0C,0x38}, /* 9 */

    /* 10..15: Original 1999 Matrix non-kana symbols (: = * + ¦ Z) */
    {0x00,0x00,0x18,0x18,0x00,0x00,0x00,0x18,0x18,0x00,0x00}, /* : */
    {0x00,0x00,0x00,0x7E,0x00,0x00,0x7E,0x00,0x00,0x00,0x00}, /* = */
    {0x00,0x18,0x18,0x7E,0x3C,0x66,0x00,0x00,0x00,0x00,0x00}, /* * */
    {0x00,0x00,0x18,0x18,0x18,0x7E,0x18,0x18,0x18,0x00,0x00}, /* + */
    {0x18,0x18,0x18,0x18,0x00,0x00,0x18,0x18,0x18,0x18,0x00}, /* ¦ */
    {0x7E,0x06,0x0C,0x0C,0x18,0x18,0x30,0x30,0x60,0x60,0x7E}, /* Z */

    /* 16..55: 40 authentic thin-stroke half-width Katakana (mirrored when drawn!) */
    {0x7E,0x02,0x04,0x08,0x18,0x18,0x18,0x18,0x18,0x30,0x60}, /* ア */
    {0x04,0x08,0x18,0x38,0x68,0x18,0x18,0x18,0x18,0x18,0x18}, /* イ */
    {0x18,0x18,0x7E,0x42,0x42,0x02,0x04,0x08,0x10,0x20,0x40}, /* ウ */
    {0x00,0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x7E,0x00}, /* エ */
    {0x0C,0x0C,0x7E,0x1C,0x2C,0x4C,0x0C,0x0C,0x0C,0x1C,0x38}, /* オ */
    {0x18,0x18,0x7E,0x1A,0x1A,0x1A,0x1A,0x32,0x32,0x64,0x48}, /* カ */
    {0x18,0x18,0x7E,0x18,0x18,0x7E,0x0C,0x0C,0x0C,0x06,0x06}, /* キ */
    {0x18,0x18,0x3E,0x62,0x42,0x04,0x04,0x08,0x10,0x20,0x40}, /* ク */
    {0x30,0x30,0x7E,0x38,0x38,0x18,0x18,0x18,0x10,0x20,0x40}, /* ケ */
    {0x00,0x7E,0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x7E,0x00}, /* コ */
    {0x24,0x24,0x7E,0x24,0x24,0x24,0x04,0x04,0x08,0x10,0x20}, /* サ */
    {0x60,0x10,0x00,0x60,0x10,0x02,0x04,0x08,0x10,0x60,0x40}, /* シ */
    {0x00,0x7E,0x02,0x04,0x08,0x18,0x2C,0x46,0x02,0x00,0x00}, /* ス */
    {0x18,0x18,0x7E,0x1A,0x1C,0x18,0x18,0x18,0x18,0x1E,0x00}, /* セ */
    {0x42,0x42,0x22,0x22,0x04,0x04,0x08,0x10,0x20,0x40,0x00}, /* ソ */
    {0x18,0x18,0x7E,0x42,0x62,0x1C,0x04,0x08,0x10,0x20,0x40}, /* タ */
    {0x0E,0x38,0x18,0x18,0x7E,0x18,0x18,0x18,0x10,0x20,0x40}, /* チ */
    {0x52,0x52,0x52,0x02,0x02,0x04,0x08,0x10,0x20,0x40,0x00}, /* ツ */
    {0x3C,0x00,0x00,0x7E,0x18,0x18,0x18,0x18,0x10,0x20,0x40}, /* テ */
    {0x30,0x30,0x30,0x38,0x34,0x32,0x30,0x30,0x30,0x30,0x30}, /* ト */
    {0x18,0x18,0x7E,0x18,0x18,0x18,0x18,0x10,0x10,0x20,0x40}, /* ナ */
    {0x00,0x00,0x3C,0x00,0x00,0x00,0x00,0x00,0x7E,0x00,0x00}, /* ニ */
    {0x00,0x7E,0x02,0x04,0x28,0x18,0x1C,0x26,0x42,0x00,0x00}, /* ヌ */
    {0x18,0x18,0x7E,0x04,0x08,0x18,0x3C,0x5A,0x18,0x18,0x18}, /* ネ */
    {0x02,0x02,0x04,0x04,0x08,0x08,0x10,0x10,0x20,0x40,0x00}, /* ノ */
    {0x00,0x00,0x24,0x24,0x24,0x42,0x42,0x42,0x42,0x00,0x00}, /* ハ */
    {0x60,0x60,0x66,0x78,0x60,0x60,0x60,0x60,0x60,0x7E,0x00}, /* ヒ */
    {0x00,0x7E,0x02,0x02,0x04,0x04,0x08,0x10,0x20,0x40,0x00}, /* フ */
    {0x00,0x00,0x00,0x18,0x24,0x42,0x02,0x00,0x00,0x00,0x00}, /* ヘ */
    {0x18,0x18,0x7E,0x18,0x18,0x5A,0x5A,0x5A,0x18,0x38,0x00}, /* ホ */
    {0x00,0x7E,0x02,0x04,0x08,0x18,0x30,0x18,0x0C,0x04,0x00}, /* マ */
    {0x00,0x3C,0x02,0x00,0x3C,0x02,0x00,0x00,0x7C,0x02,0x00}, /* ミ */
    {0x18,0x18,0x18,0x20,0x20,0x40,0x44,0x7E,0x02,0x00,0x00}, /* ム */
    {0x02,0x04,0x04,0x48,0x38,0x1C,0x22,0x20,0x40,0x40,0x00}, /* メ */
    {0x00,0x3C,0x18,0x18,0x7E,0x18,0x18,0x18,0x18,0x1E,0x00}, /* モ */
    {0x18,0x18,0x7E,0x1A,0x1C,0x18,0x0C,0x0C,0x0C,0x06,0x00}, /* ヤ */
    {0x00,0x3C,0x04,0x04,0x04,0x04,0x04,0x04,0x7E,0x00,0x00}, /* ユ */
    {0x00,0x7E,0x02,0x02,0x02,0x7E,0x02,0x02,0x02,0x7E,0x00}, /* ヨ */
    {0x00,0x3C,0x00,0x00,0x7E,0x02,0x04,0x08,0x10,0x20,0x40}, /* ラ */
    {0x42,0x42,0x42,0x42,0x42,0x42,0x02,0x04,0x08,0x10,0x20}, /* リ */
};

static inline uint32_t smx_rand(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x ? x : 0x9E3779B9u;
    return *s;
}

static inline float smx_frand(uint32_t* s) {
    return (float)(smx_rand(s) & 0xFFFFu) / 65535.0f;
}

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Saturating additive phosphor blend (emulates real CRT electron-beam phosphor accumulation). */
static inline void blend_add_pixel(uint32_t* dst, int add_r, int add_g, int add_b) {
    uint32_t p = *dst;
    int r = (int)((p >> 16) & 0xFFu) + add_r;
    int g = (int)((p >> 8)  & 0xFFu) + add_g;
    int b = (int)( p        & 0xFFu) + add_b;
    if (r > 255) r = 255;
    if (g > 255) g = 255;
    if (b > 255) b = 255;
    *dst = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

typedef struct smx_colors {
    uint32_t bg_argb;
    float    head_rgb[3];      /* Incandescent P31 white-mint leading cell */
    float    hot_rgb[3];       /* Signature 1999 mid-trail bright flash glyph */
    float    upper_rgb[3];     /* Freshly energized vivid Matrix emerald */
    float    mid_rgb[3];       /* Classic 1999 film body phosphor green */
    float    tail_rgb[3];      /* Deep dark emerald phosphor decay */
} smx_colors_t;

static smx_colors_t get_palette(smx_palette_t pal) {
    smx_colors_t c;
    if (pal == SMX_PALETTE_ZION_CYAN) {
        c.bg_argb = 0xFF000306u;
        c.head_rgb[0]  = 0.88f; c.head_rgb[1]  = 0.99f; c.head_rgb[2]  = 1.00f;
        c.hot_rgb[0]   = 0.52f; c.hot_rgb[1]   = 0.97f; c.hot_rgb[2]   = 1.00f;
        c.upper_rgb[0] = 0.16f; c.upper_rgb[1] = 0.90f; c.upper_rgb[2] = 0.98f;
        c.mid_rgb[0]   = 0.03f; c.mid_rgb[1]   = 0.54f; c.mid_rgb[2]   = 0.78f;
        c.tail_rgb[0]  = 0.01f; c.tail_rgb[1]  = 0.11f; c.tail_rgb[2]  = 0.22f;
    } else if (pal == SMX_PALETTE_SENTINEL_RED) {
        c.bg_argb = 0xFF050101u;
        c.head_rgb[0]  = 1.00f; c.head_rgb[1]  = 0.94f; c.head_rgb[2]  = 0.84f;
        c.hot_rgb[0]   = 1.00f; c.hot_rgb[1]   = 0.58f; c.hot_rgb[2]   = 0.34f;
        c.upper_rgb[0] = 0.98f; c.upper_rgb[1] = 0.26f; c.upper_rgb[2] = 0.14f;
        c.mid_rgb[0]   = 0.68f; c.mid_rgb[1]   = 0.08f; c.mid_rgb[2]   = 0.05f;
        c.tail_rgb[0]  = 0.18f; c.tail_rgb[1]  = 0.01f; c.tail_rgb[2]  = 0.01f;
    } else {
        /* Authentic 1999 Wachowski / Bill Pope P31 CRT Green Phosphor */
        c.bg_argb = 0xFF000201u;
        c.head_rgb[0]  = 0.86f; c.head_rgb[1]  = 1.00f; c.head_rgb[2]  = 0.90f;
        c.hot_rgb[0]   = 0.55f; c.hot_rgb[1]   = 1.00f; c.hot_rgb[2]   = 0.68f;
        c.upper_rgb[0] = 0.16f; c.upper_rgb[1] = 0.95f; c.upper_rgb[2] = 0.36f;
        c.mid_rgb[0]   = 0.04f; c.mid_rgb[1]   = 0.58f; c.mid_rgb[2]   = 0.18f;
        c.tail_rgb[0]  = 0.01f; c.tail_rgb[1]  = 0.13f; c.tail_rgb[2]  = 0.04f;
    }
    return c;
}

static uint8_t pick_matrix_glyph(uint32_t* rng) {
    /* Authentic 1999 ratio: ~78% mirrored Katakana, ~16% Arabic numerals, ~6% symbols. */
    uint32_t r = smx_rand(rng) % 100u;
    if (r < 78u) {
        return (uint8_t)(SMX_KATAKANA_FROM + (smx_rand(rng) % (SMX_GLYPH_COUNT - SMX_KATAKANA_FROM)));
    } else if (r < 94u) {
        return (uint8_t)(smx_rand(rng) % 10u);
    } else {
        return (uint8_t)(10u + (smx_rand(rng) % 6u));
    }
}

static void init_stream(smx_stream_t* s, uint32_t idx, uint32_t* rng) {
    /* 5 deliberate 3D depth planes with stratified X placement (zero empty gaps!)
     * so the viewport becomes a lush, cinema-dense cathedral of falling code. */
    uint8_t layer;
    float z_min, z_max, x_spread;
    uint32_t bucket = idx % 12u;
    uint32_t group  = idx / 12u; /* 0..19 */
    float strata_u;
    if (bucket == 0u) {
        layer = 0u; z_min = 2.2f;  z_max = 3.7f;  x_spread = 6.0f;  /* Foreground cinema bokeh */
        strata_u = ((float)group + smx_frand(rng)) / 20.0f;
    } else if (bucket <= 4u) {
        layer = 1u; z_min = 4.5f;  z_max = 7.4f;  x_spread = 9.6f;  /* Crisp focal-plane hero curtain */
        strata_u = ((float)(group * 4u + (bucket - 1u)) + smx_frand(rng)) / 80.0f;
    } else if (bucket <= 8u) {
        layer = 2u; z_min = 7.6f;  z_max = 11.8f; x_spread = 14.5f; /* Dense mid-ground curtain */
        strata_u = ((float)(group * 4u + (bucket - 5u)) + smx_frand(rng)) / 80.0f;
    } else if (bucket <= 10u) {
        layer = 3u; z_min = 12.0f; z_max = 16.8f; x_spread = 19.5f; /* Deep volumetric wall */
        strata_u = ((float)(group * 2u + (bucket - 9u)) + smx_frand(rng)) / 40.0f;
    } else {
        layer = 4u; z_min = 17.0f; z_max = 22.0f; x_spread = 24.5f; /* Far horizon code haze */
        strata_u = ((float)group + smx_frand(rng)) / 20.0f;
    }

    s->layer = layer;
    s->z = z_min + smx_frand(rng) * (z_max - z_min);
    s->x = (strata_u * 2.0f - 1.0f) * x_spread;

    /* Tight vertical cell height (~14% gap between glyphs, just like 1999 title screen). */
    s->cell_h = 0.31f + (float)layer * 0.022f;
    s->grid_rows = 52u;
    s->y_top = 8.4f + (float)layer * 1.1f;
    /* Long, lush 1999 Matrix trails (18..35 characters long!). */
    s->trail_len = (uint8_t)(18u + (smx_rand(rng) % (SMX_MAX_TRAIL - 18u)));
    s->head_pos = 4.0f + smx_frand(rng) * (float)(s->grid_rows + 10u);
    /* Authentic 1999 pacing: varied column scan rates (7..19 cells/sec). */
    s->speed = 6.8f + smx_frand(rng) * 12.5f;
    s->brightness = 0.78f + smx_frand(rng) * 0.30f;
    s->hot_slot = (uint8_t)(4u + (smx_rand(rng) % 12u));
    s->rng = smx_rand(rng);

    for (uint32_t j = 0; j < 64u; ++j) {
        s->glyphs[j] = pick_matrix_glyph(&s->rng);
    }
}

void smx_init(smx_state_t* st, uint32_t seed) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->rng = seed ? seed : 0x19990331u;

    st->cfg.cam_mode = SMX_CAM_CLASSIC_1999;
    st->cfg.palette = SMX_PALETTE_CLASSIC_GREEN;
    st->cfg.focus_z = 6.0f;
    st->cfg.dof_strength = 1.15f;
    st->cfg.rain_speed = 1.0f;
    st->cfg.stream_count = 216u;
    st->cfg.show_grid = true; /* Subtle CRT scanline micro-texture */
    st->cfg.frozen = false;
    st->cfg.yaw = 0.0f;
    st->cfg.pitch = 0.0f;
    st->cfg.zoom = 1.0f;

    for (uint32_t i = 0; i < SMX_MAX_STREAMS; ++i) {
        init_stream(&st->streams[i], i, &st->rng);
    }
}

void smx_step(smx_state_t* st, float dt_sec) {
    if (!st) return;
    if (dt_sec < 0.0f) dt_sec = 0.0f;
    if (dt_sec > 0.08f) dt_sec = 0.08f;

    st->time_sec += dt_sec;

    float time_scale = st->cfg.frozen ? 0.0f : st->cfg.rain_speed;
    if (st->cfg.cam_mode == SMX_CAM_BULLET_TIME && !st->cfg.frozen) {
        time_scale *= 0.08f;
    }

    if (st->cfg.cam_mode == SMX_CAM_FLYTHROUGH) {
        st->cam_fly_z += dt_sec * 2.1f;
    } else if (st->cfg.cam_mode == SMX_CAM_CLASSIC_1999) {
        /* Very slow hypnotic 3D push-in like the 1999 opening sequence */
        st->cam_fly_z += dt_sec * 0.42f;
    }

    uint32_t count = st->cfg.stream_count;
    if (count > SMX_MAX_STREAMS) count = SMX_MAX_STREAMS;

    for (uint32_t i = 0; i < count; ++i) {
        smx_stream_t* s = &st->streams[i];
        if (time_scale <= 0.0f) continue;

        int prev_cell = (int)floorf(s->head_pos);
        s->head_pos += s->speed * time_scale * dt_sec;
        int cur_cell = (int)floorf(s->head_pos);

        /* When the scan head steps onto a new fixed grid cell, ignite a fresh glyph at that cell. */
        if (cur_cell != prev_cell && cur_cell >= 0 && cur_cell < 64) {
            s->glyphs[cur_cell] = pick_matrix_glyph(&s->rng);
        }

        /* Wrap column seamlessly once tail clears bottom of grid. */
        if (s->head_pos - (float)s->trail_len > (float)s->grid_rows) {
            s->head_pos = -smx_frand(&s->rng) * 8.0f;
            s->trail_len = (uint8_t)(12u + (smx_rand(&s->rng) % (SMX_MAX_TRAIL - 12u)));
            s->speed = 6.5f + smx_frand(&s->rng) * 14.0f;
            s->hot_slot = (uint8_t)(3u + (smx_rand(&s->rng) % 10u));
        }

        /* Signature 1999 detail: stationary glyphs in the active trail sporadically mutate IN PLACE! */
        if ((smx_rand(&s->rng) & 7u) == 0u) {
            uint32_t off = smx_rand(&s->rng) % s->trail_len;
            int cell = cur_cell - (int)off;
            if (cell >= 0 && cell < 64) {
                s->glyphs[cell] = pick_matrix_glyph(&s->rng);
            }
        }
        /* Occasionally shift the bright "hot" glitch character along the trail. */
        if ((smx_rand(&s->rng) & 63u) == 0u) {
            s->hot_slot = (uint8_t)(2u + (smx_rand(&s->rng) % 12u));
        }
    }
}

/* Stamp a single 8x11 thin-stroke Matrix glyph with:
 *   - Horizontal mirroring for Katakana (authentic 1999 film design!)
 *   - Horizontal-biased CRT / 35mm halation glow on bright cells
 *   - Razor-sharp focal-plane rendering vs. smooth optical DoF cinema bokeh */
static void draw_matrix_glyph(uint32_t* fb, uint32_t w, uint32_t h,
                              uint8_t glyph_id, float cx, float cy,
                              float px_w, float px_h, float blur_px,
                              int r, int g, int b, bool is_head, bool is_hot) {
    if (r + g + b < 4) return;
    const uint8_t idx = glyph_id % SMX_GLYPH_COUNT;
    const uint8_t* rows = k_glyphs[idx];
    const bool mirror_x = (idx >= SMX_KATAKANA_FROM);

    float glyph_w = 8.0f * px_w;
    float glyph_h = 11.0f * px_h;
    float x_start = cx - 0.5f * glyph_w;
    float y_start = cy - 0.5f * glyph_h;

    float pad = blur_px + (is_head ? glyph_h * 0.95f : glyph_w * 0.55f);
    if (x_start + glyph_w + pad < 0.0f || x_start - pad >= (float)w ||
        y_start + glyph_h + pad < 0.0f || y_start - pad >= (float)h) {
        return;
    }

    /* 1. Authentic P31 CRT halation bloom: crisp emerald-tinted aura (NOT grey-white fog balls!). */
    if ((is_head || is_hot || g > 95 || r > 95) && px_h >= 0.40f) {
        float mul_rx = is_head ? 1.15f : (is_hot ? 0.95f : 0.78f);
        float mul_ry = is_head ? 0.95f : (is_hot ? 0.80f : 0.65f);
        float strength = is_head ? 0.36f : (is_hot ? 0.22f : 0.11f);
        int rx = clamp_i((int)(glyph_w * mul_rx + blur_px * 1.1f), 2, 18);
        int ry = clamp_i((int)(glyph_h * mul_ry + blur_px * 1.0f), 2, 16);
        int x0 = clamp_i((int)cx - rx, 0, (int)w - 1);
        int x1 = clamp_i((int)cx + rx, 0, (int)w - 1);
        int y0 = clamp_i((int)cy - ry, 0, (int)h - 1);
        int y1 = clamp_i((int)cy + ry, 0, (int)h - 1);
        float inv_rx2 = 1.0f / ((float)(rx * rx) + 1.0f);
        float inv_ry2 = 1.0f / ((float)(ry * ry) + 1.0f);
        /* Tint outer halation toward rich phosphor color so white heads radiate pure green light! */
        int hr = is_head ? (r * 35 / 100) : r;
        int hg = g;
        int hb = is_head ? (b * 55 / 100) : b;
        for (int py = y0; py <= y1; ++py) {
            float dy = (float)py - cy;
            float dy2 = dy * dy * inv_ry2;
            uint32_t* frow = fb + (size_t)py * w;
            for (int px = x0; px <= x1; ++px) {
                float dx = (float)px - cx;
                float d2 = dx * dx * inv_rx2 + dy2;
                if (d2 >= 1.0f) continue;
                float falloff = (1.0f - d2) * (1.0f - d2) * strength;
                blend_add_pixel(&frow[px],
                                (int)((float)hr * falloff),
                                (int)((float)hg * falloff),
                                (int)((float)hb * falloff));
            }
        }
    }

    /* 2. Razor-sharp focal-plane glyph (exact non-overlapping spans, thin calligraphic strokes). */
    if (blur_px < 0.85f) {
        for (int gy = 0; gy < 11; ++gy) {
            uint8_t bits = rows[gy];
            if (!bits) continue;
            int py0 = (int)floorf(y_start + (float)gy * px_h);
            int py1 = (int)floorf(y_start + (float)(gy + 1) * px_h);
            if (py1 <= py0) py1 = py0 + 1;
            int y_lo = clamp_i(py0, 0, (int)h);
            int y_hi = clamp_i(py1, 0, (int)h);
            if (y_lo >= y_hi) continue;

            for (int gx = 0; gx < 8; ++gx) {
                int bit_pos = mirror_x ? gx : (7 - gx);
                if ((bits & (1u << bit_pos)) == 0u) continue;
                int px0 = (int)floorf(x_start + (float)gx * px_w);
                int px1 = (int)floorf(x_start + (float)(gx + 1) * px_w);
                if (px1 <= px0) px1 = px0 + 1;
                int x_lo = clamp_i(px0, 0, (int)w);
                int x_hi = clamp_i(px1, 0, (int)w);
                if (x_lo >= x_hi) continue;

                for (int py = y_lo; py < y_hi; ++py) {
                    uint32_t* frow = fb + (size_t)py * w;
                    for (int px = x_lo; px < x_hi; ++px) {
                        blend_add_pixel(&frow[px], r, g, b);
                    }
                }
            }
        }
        return;
    }

    /* 3. Out-of-focus Optical Depth-of-Field Bokeh mode:
     *    Subsample smoothly over the 8x11 glyph skeleton so large foreground bokeh
     *    renders silky circular defocus at 120 FPS without dotted artifacts. */
    float eff_blur = blur_px;
    if (eff_blur < px_h * 0.85f) eff_blur = px_h * 0.85f;
    int br = clamp_i((int)ceilf(eff_blur), 2, 10);
    float inv_br2 = 1.0f / ((float)(br * br) + 0.65f);
    int step = (px_h > 1.4f) ? 2 : 1;
    float energy = (step == 2 ? 1.15f : 0.68f) / (1.0f + 0.78f * eff_blur);

    for (int gy = 0; gy < 11; gy += step) {
        uint8_t bits = rows[gy];
        if (!bits) continue;
        float sy = y_start + ((float)gy + 0.5f) * px_h;
        for (int gx = 0; gx < 8; gx += step) {
            int bit_pos = mirror_x ? gx : (7 - gx);
            if ((bits & (1u << bit_pos)) == 0u) continue;
            float sx = x_start + ((float)gx + 0.5f) * px_w;
            int x0 = clamp_i((int)sx - br, 0, (int)w - 1);
            int x1 = clamp_i((int)sx + br, 0, (int)w - 1);
            int y0 = clamp_i((int)sy - br, 0, (int)h - 1);
            int y1 = clamp_i((int)sy + br, 0, (int)h - 1);
            for (int py = y0; py <= y1; ++py) {
                float dy = (float)py - sy;
                uint32_t* frow = fb + (size_t)py * w;
                for (int px = x0; px <= x1; ++px) {
                    float dx = (float)px - sx;
                    float d2 = (dx * dx + dy * dy) * inv_br2;
                    if (d2 >= 1.0f) continue;
                    float wgt = (1.0f - d2) * (1.0f - 0.45f * d2) * energy;
                    blend_add_pixel(&frow[px],
                                    (int)((float)r * wgt),
                                    (int)((float)g * wgt),
                                    (int)((float)b * wgt));
                }
            }
        }
    }
}

typedef struct smx_sort_item {
    uint32_t idx;
    float    cam_z;
    float    world_x;
    float    world_z;
} smx_sort_item_t;

static int cmp_sort_desc(const void* a, const void* b) {
    float za = ((const smx_sort_item_t*)a)->cam_z;
    float zb = ((const smx_sort_item_t*)b)->cam_z;
    return (za < zb) ? 1 : ((za > zb) ? -1 : 0);
}

static void clear_pure_void(uint32_t* fb, uint32_t w, uint32_t h, uint32_t bg_argb) {
    size_t n = (size_t)w * h;
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32x4_t v = vdupq_n_u32(bg_argb);
    for (; i + 4u <= n; i += 4u) vst1q_u32(fb + i, v);
#endif
    for (; i < n; ++i) fb[i] = bg_argb;
}

/* Subtle authentic CRT monitor scanline darkening (~14% on odd rows) when enabled. */
static void apply_crt_scanlines(uint32_t* fb, uint32_t w, uint32_t h) {
    for (uint32_t y = 1u; y < h; y += 2u) {
        uint32_t* row = fb + (size_t)y * w;
        for (uint32_t x = 0u; x < w; ++x) {
            uint32_t p = row[x];
            uint32_t r = (((p >> 16) & 0xFFu) * 218u) >> 8;
            uint32_t g = (((p >> 8)  & 0xFFu) * 218u) >> 8;
            uint32_t b = (( p        & 0xFFu) * 218u) >> 8;
            row[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
        }
    }
}

void smx_render(const smx_state_t* st, uint32_t* dst_argb,
                uint32_t width, uint32_t height,
                sdesk_frame_stats_t* out_stats) {
    if (!st || !dst_argb || width == 0u || height == 0u) return;

    uint64_t t0 = sdesk_now_us();
    smx_colors_t pal = get_palette(st->cfg.palette);
    clear_pure_void(dst_argb, width, height, pal.bg_argb);

    float aspect = (float)width / (float)height;
    float fov_deg = clamp_f(52.0f / clamp_f(st->cfg.zoom, 0.55f, 2.2f), 26.0f, 78.0f);
    sm_mat4_t proj = sm_m4_perspective(fov_deg * (SM_PI / 180.0f), aspect, 0.4f, 45.0f);

    sm_vec3_t eye, target;
    float yaw = st->cfg.yaw;
    float pitch = clamp_f(st->cfg.pitch, -0.75f, 0.75f);

    if (st->cfg.cam_mode == SMX_CAM_ORBIT) {
        float a = st->time_sec * 0.24f + yaw;
        float dist = 9.4f / clamp_f(st->cfg.zoom, 0.6f, 2.0f);
        eye = sm_v3(sinf(a) * dist, 1.1f * sinf(st->time_sec * 0.30f) + pitch * 4.0f, cosf(a) * dist);
        target = sm_v3(0.0f, 0.0f, 0.0f);
    } else if (st->cfg.cam_mode == SMX_CAM_BULLET_TIME) {
        float a = st->time_sec * 0.68f + yaw;
        float dist = 7.2f;
        eye = sm_v3(sinf(a) * dist, 0.6f * sinf(a * 0.6f) + pitch * 3.5f, cosf(a) * dist);
        target = sm_v3(0.0f, 0.0f, 0.0f);
    } else if (st->cfg.cam_mode == SMX_CAM_FLYTHROUGH) {
        float sx = 0.55f * sinf(st->time_sec * 0.38f);
        float sy = 0.32f * cosf(st->time_sec * 0.28f);
        eye = sm_v3(sx, sy, 0.0f);
        target = sm_v3(sx + sinf(yaw) * 6.0f, sy + sinf(pitch) * 4.0f, -10.0f);
    } else {
        /* SMX_CAM_CLASSIC_1999: dead-level cinema framing with ultra-subtle organic parallax sway. */
        float sx = 0.24f * sinf(st->time_sec * 0.25f);
        float sy = 0.10f * cosf(st->time_sec * 0.19f);
        eye = sm_v3(sx, sy, 0.0f);
        target = sm_v3(sx + sinf(yaw) * 6.0f, sy + sinf(pitch) * 4.0f, -10.0f);
    }

    sm_mat4_t view = sm_m4_look_at(eye, target, sm_v3(0.0f, 1.0f, 0.0f));
    sm_mat4_t vp = sm_m4_mul(proj, view);

    uint32_t count = st->cfg.stream_count;
    if (count > SMX_MAX_STREAMS) count = SMX_MAX_STREAMS;

    smx_sort_item_t items[SMX_MAX_STREAMS];
    uint32_t vis_count = 0u;
    const float z_span = 21.0f;

    for (uint32_t i = 0; i < count; ++i) {
        const smx_stream_t* s = &st->streams[i];
        float wx, wz;
        if (st->cfg.cam_mode == SMX_CAM_CLASSIC_1999 || st->cfg.cam_mode == SMX_CAM_FLYTHROUGH) {
            float z_rel = fmodf(s->z - st->cam_fly_z, z_span);
            if (z_rel < 0.0f) z_rel += z_span;
            wx = s->x;
            wz = -(1.7f + z_rel);
        } else {
            wx = s->x * 0.60f;
            wz = (s->z - 12.0f) * 0.60f;
        }

        sm_vec4_t vpos = sm_m4_mul_v4(view, sm_v4(wx, 0.0f, wz, 1.0f));
        float cam_z = -vpos.z;
        if (cam_z < 1.2f || cam_z > 27.0f) continue;

        items[vis_count].idx = i;
        items[vis_count].cam_z = cam_z;
        items[vis_count].world_x = wx;
        items[vis_count].world_z = wz;
        vis_count++;
    }

    qsort(items, vis_count, sizeof(smx_sort_item_t), cmp_sort_desc);

    float hw = 0.5f * (float)width;
    float hh = 0.5f * (float)height;
    float focal_px = 0.5f * (float)height / tanf(fov_deg * (SM_PI / 360.0f));
    uint32_t glyphs_drawn = 0u;

    for (uint32_t si = 0; si < vis_count; ++si) {
        const smx_stream_t* s = &st->streams[items[si].idx];
        float cam_z = items[si].cam_z;

        /* Exponential depth attenuation so distant curtains recede naturally into black void. */
        float fog = expf(-0.068f * (cam_z - 1.6f));
        if (fog < 0.09f) continue;

        /* Optical Circle of Confusion (景深) around configurable focal plane `focus_z`. */
        float coc_norm = fabsf(cam_z - st->cfg.focus_z) / (cam_z + 0.50f);
        float near_boost = (cam_z < st->cfg.focus_z) ? 1.50f : 0.85f;
        float blur_px = coc_norm * st->cfg.dof_strength * near_boost * ((float)height / 360.0f) * 3.6f;
        if (blur_px > 6.8f) blur_px = 6.8f;

        /* Authentic tall narrow aspect ratio of 1999 Matrix glyphs (~8x11 cell). */
        float glyph_world_h = s->cell_h * 0.86f;
        float px_h = ((glyph_world_h / 11.0f) * focal_px) / cam_z;
        if (px_h < 0.30f) continue;
        if (px_h > 5.0f) px_h = 5.0f;
        float px_w = px_h * 0.90f;

        /* Quantized head grid index: stationary glyphs NEVER slide between rows! */
        int head_cell = (int)floorf(s->head_pos);

        for (uint32_t j = 0; j < s->trail_len; ++j) {
            int cell = head_cell - (int)j;
            if (cell < 0 || cell >= (int)s->grid_rows || cell >= 64) continue;

            float wy = s->y_top - (float)cell * s->cell_h;
            sm_vec4_t clip = sm_m4_mul_v4(vp, sm_v4(items[si].world_x, wy, items[si].world_z, 1.0f));
            if (clip.w <= 0.35f) continue;
            float inv_w = 1.0f / clip.w;
            float sx = (clip.x * inv_w + 1.0f) * hw;
            float sy = (1.0f - clip.y * inv_w) * hh;
            if (sx < -36.0f || sx > (float)width + 36.0f ||
                sy < -36.0f || sy > (float)height + 36.0f) {
                continue;
            }

            /* Authentic 1999 cinema persistence: long, lush legible emerald curtain tapering gently! */
            float t = (float)j / (float)s->trail_len;
            float decay = powf(1.0f - t, 1.18f);
            bool is_head = (j == 0u);
            bool is_hot  = (!is_head && j == s->hot_slot && t < 0.72f);

            float intensity = s->brightness * fog * (is_hot ? clamp_f(decay * 1.65f, 0.55f, 1.25f) : decay);
            if (cam_z < 3.4f) {
                intensity *= 0.65f + 0.35f * (cam_z / 3.4f);
            }

            float fr, fg, fb_c;
            if (is_head) {
                fr = pal.head_rgb[0] * intensity * 1.38f;
                fg = pal.head_rgb[1] * intensity * 1.38f;
                fb_c = pal.head_rgb[2] * intensity * 1.38f;
            } else if (is_hot) {
                fr = pal.hot_rgb[0] * intensity * 1.28f;
                fg = pal.hot_rgb[1] * intensity * 1.28f;
                fb_c = pal.hot_rgb[2] * intensity * 1.28f;
            } else if (j <= 4u) {
                fr = pal.upper_rgb[0] * intensity * 1.28f;
                fg = pal.upper_rgb[1] * intensity * 1.28f;
                fb_c = pal.upper_rgb[2] * intensity * 1.28f;
            } else {
                float mix = clamp_f((t - 0.14f) * 1.15f, 0.0f, 1.0f);
                fr = (pal.upper_rgb[0] * (1.0f - mix) + pal.mid_rgb[0] * mix) * intensity * 1.22f;
                fg = (pal.upper_rgb[1] * (1.0f - mix) + pal.mid_rgb[1] * mix) * intensity * 1.22f;
                fb_c = (pal.upper_rgb[2] * (1.0f - mix) + pal.mid_rgb[2] * mix) * intensity * 1.22f;
            }

            draw_matrix_glyph(dst_argb, width, height, s->glyphs[cell],
                              sx, sy, px_w, px_h, blur_px,
                              clamp_i((int)(fr * 255.0f), 0, 255),
                              clamp_i((int)(fg * 255.0f), 0, 255),
                              clamp_i((int)(fb_c * 255.0f), 0, 255),
                              is_head, is_hot);
            glyphs_drawn++;
        }
    }

    if (st->cfg.show_grid) {
        apply_crt_scanlines(dst_argb, width, height);
    }

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->draw_us = (uint32_t)(sdesk_now_us() - t0);
        out_stats->draw_calls = vis_count;
        out_stats->vertices_submitted = glyphs_drawn * 4u;
        out_stats->triangles_submitted = glyphs_drawn * 2u;
        out_stats->triangles_rendered = glyphs_drawn * 2u;
    }
}
