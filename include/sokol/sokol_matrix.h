/* sokol_matrix.h — Authentic 1999 "The Matrix" 3D Digital Rain with Optical DoF.
 *
 * Strictly modeled after Simon Whiteley's original 1999 film code:
 *   - 56 high-resolution 8x11 thin-stroke HORIZONTALLY MIRRORED half-width
 *     Katakana, Arabic numerals, and original Matrix symbols
 *   - True quantized vertical grid stepping: glyphs stay locked on fixed 3D
 *     cell positions while the incandescent scan head steps cell-by-cell
 *     downward, leaving exponential CRT P31 phosphor afterglow, in-place
 *     glyph mutation, and signature mid-trail "hot" bright characters
 *   - Pure black cinema void with horizontal-biased CRT / 35mm halation bloom
 *   - 240 dense 3D volumetric columns across 5 depth planes + optical CoC DoF
 */
#ifndef SOKOL_DESK_MATRIX_H
#define SOKOL_DESK_MATRIX_H

#include <stdbool.h>
#include <stdint.h>
#include "sokol_desk.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SMX_MAX_STREAMS 240
#define SMX_MAX_TRAIL   36

typedef enum smx_cam_mode {
    SMX_CAM_CLASSIC_1999 = 0, /* Original 1999 cinema framing: slow hypnotic 3D push & parallax */
    SMX_CAM_FLYTHROUGH   = 1, /* Continuous forward fly-through into infinite 3D code */
    SMX_CAM_ORBIT        = 2, /* 360-degree 3D orbit around volumetric code curtain */
    SMX_CAM_BULLET_TIME  = 3, /* Slow-motion code freeze + sweeping camera arc */
} smx_cam_mode_t;

typedef enum smx_palette {
    SMX_PALETTE_CLASSIC_GREEN = 0, /* Authentic 1999 Wachowski P31 CRT phosphor green */
    SMX_PALETTE_ZION_CYAN     = 1, /* Zion operator cyan */
    SMX_PALETTE_SENTINEL_RED  = 2, /* Sentinel crimson */
} smx_palette_t;

typedef struct smx_stream {
    float    x;
    float    y_top;      /* World Y of grid cell 0 (top anchor) */
    float    z;          /* World Z depth */
    float    head_pos;   /* Continuous head cursor in grid cells (quantized on draw!) */
    float    speed;      /* Cells per second */
    float    cell_h;     /* Tight vertical cell spacing in world units */
    float    brightness; /* Per-stream luminance variation */
    uint8_t  layer;      /* Depth stratum 0 (near bokeh) .. 4 (far horizon) */
    uint8_t  trail_len;  /* Trail length in grid cells */
    uint8_t  grid_rows;  /* Total cells in vertical column before wrap */
    uint8_t  hot_slot;   /* Signature 1999 mid-trail bright "hot" glyph offset */
    uint8_t  glyphs[64]; /* Fixed-cell glyph buffer so stationary glyphs stay pinned! */
    uint32_t rng;
} smx_stream_t;

typedef struct smx_config {
    smx_cam_mode_t cam_mode;
    smx_palette_t  palette;
    float          focus_z;       /* Focal plane distance in camera space (2.0..20.0) */
    float          dof_strength;  /* Optical aperture blur strength (0.0..2.5, default 1.15) */
    float          rain_speed;    /* Global rain speed multiplier (0.1..3.0, default 1.0) */
    uint32_t       stream_count;  /* Active 3D streams (60..240, default 216) */
    bool           show_grid;     /* Optional subtle CRT scanline texture (default true) */
    bool           frozen;        /* Freeze rain while keeping 3D camera movable */
    float          yaw;           /* Interactive camera yaw (radians) */
    float          pitch;         /* Interactive camera pitch (radians) */
    float          zoom;          /* Camera distance / FOV zoom factor */
} smx_config_t;

typedef struct smx_state {
    smx_config_t cfg;
    smx_stream_t streams[SMX_MAX_STREAMS];
    float        time_sec;
    float        cam_fly_z;
    uint32_t     rng;
} smx_state_t;

void smx_init(smx_state_t* st, uint32_t seed);
void smx_step(smx_state_t* st, float dt_sec);
void smx_render(const smx_state_t* st, uint32_t* dst_argb,
                uint32_t width, uint32_t height,
                sdesk_frame_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* SOKOL_DESK_MATRIX_H */
