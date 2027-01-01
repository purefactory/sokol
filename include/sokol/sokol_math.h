/* sokol_math.h — Header-only C11 3D linear algebra for libsokol.
 *
 * Column-major 4x4 matrices matching OpenGL / Vulkan / WebGPU / Sokol shader
 * conventions. Zero dynamic allocation, strict C11/C++ compatible.
 */
#ifndef SOKOL_DESK_MATH_H
#define SOKOL_DESK_MATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef SM_PI
#define SM_PI 3.14159265358979323846f
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sm_vec3 {
    float x, y, z;
} sm_vec3_t;

typedef struct sm_vec4 {
    float x, y, z, w;
} sm_vec4_t;

/* Column-major 4x4 matrix: m[col * 4 + row]. */
typedef struct sm_mat4 {
    float m[16];
} sm_mat4_t;

static inline sm_vec3_t sm_v3(float x, float y, float z) {
    sm_vec3_t v = { x, y, z };
    return v;
}

static inline sm_vec4_t sm_v4(float x, float y, float z, float w) {
    sm_vec4_t v = { x, y, z, w };
    return v;
}

static inline sm_vec3_t sm_v3_add(sm_vec3_t a, sm_vec3_t b) {
    return sm_v3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static inline sm_vec3_t sm_v3_sub(sm_vec3_t a, sm_vec3_t b) {
    return sm_v3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static inline sm_vec3_t sm_v3_mul(sm_vec3_t a, float s) {
    return sm_v3(a.x * s, a.y * s, a.z * s);
}

static inline float sm_v3_dot(sm_vec3_t a, sm_vec3_t b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline sm_vec3_t sm_v3_cross(sm_vec3_t a, sm_vec3_t b) {
    return sm_v3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

static inline float sm_v3_len(sm_vec3_t a) {
    return sqrtf(sm_v3_dot(a, a));
}

static inline sm_vec3_t sm_v3_norm(sm_vec3_t a) {
    float l = sm_v3_len(a);
    if (l < 1e-6f) {
        return sm_v3(0.0f, 1.0f, 0.0f);
    }
    float il = 1.0f / l;
    return sm_v3(a.x * il, a.y * il, a.z * il);
}

static inline sm_mat4_t sm_m4_identity(void) {
    sm_mat4_t r;
    memset(&r, 0, sizeof(r));
    r.m[0] = 1.0f;
    r.m[5] = 1.0f;
    r.m[10] = 1.0f;
    r.m[15] = 1.0f;
    return r;
}

static inline sm_mat4_t sm_m4_mul(sm_mat4_t a, sm_mat4_t b) {
    sm_mat4_t r;
    for (int c = 0; c < 4; ++c) {
        const float b0 = b.m[c * 4 + 0];
        const float b1 = b.m[c * 4 + 1];
        const float b2 = b.m[c * 4 + 2];
        const float b3 = b.m[c * 4 + 3];
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b0 +
                a.m[1 * 4 + row] * b1 +
                a.m[2 * 4 + row] * b2 +
                a.m[3 * 4 + row] * b3;
        }
    }
    return r;
}

static inline sm_vec4_t sm_m4_mul_v4(sm_mat4_t m, sm_vec4_t v) {
    return sm_v4(
        m.m[0] * v.x + m.m[4] * v.y + m.m[8]  * v.z + m.m[12] * v.w,
        m.m[1] * v.x + m.m[5] * v.y + m.m[9]  * v.z + m.m[13] * v.w,
        m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z + m.m[14] * v.w,
        m.m[3] * v.x + m.m[7] * v.y + m.m[11] * v.z + m.m[15] * v.w
    );
}

static inline sm_vec3_t sm_m4_mul_point(sm_mat4_t m, sm_vec3_t p) {
    return sm_v3(
        m.m[0] * p.x + m.m[4] * p.y + m.m[8]  * p.z + m.m[12],
        m.m[1] * p.x + m.m[5] * p.y + m.m[9]  * p.z + m.m[13],
        m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]
    );
}

static inline sm_vec3_t sm_m4_mul_dir(sm_mat4_t m, sm_vec3_t d) {
    return sm_v3(
        m.m[0] * d.x + m.m[4] * d.y + m.m[8]  * d.z,
        m.m[1] * d.x + m.m[5] * d.y + m.m[9]  * d.z,
        m.m[2] * d.x + m.m[6] * d.y + m.m[10] * d.z
    );
}

static inline sm_mat4_t sm_m4_translate(sm_vec3_t t) {
    sm_mat4_t r = sm_m4_identity();
    r.m[12] = t.x;
    r.m[13] = t.y;
    r.m[14] = t.z;
    return r;
}

static inline sm_mat4_t sm_m4_scale(sm_vec3_t s) {
    sm_mat4_t r = sm_m4_identity();
    r.m[0] = s.x;
    r.m[5] = s.y;
    r.m[10] = s.z;
    return r;
}

static inline sm_mat4_t sm_m4_rot_x(float rad) {
    sm_mat4_t r = sm_m4_identity();
    float c = cosf(rad), s = sinf(rad);
    r.m[5] = c;  r.m[9]  = -s;
    r.m[6] = s;  r.m[10] = c;
    return r;
}

static inline sm_mat4_t sm_m4_rot_y(float rad) {
    sm_mat4_t r = sm_m4_identity();
    float c = cosf(rad), s = sinf(rad);
    r.m[0] = c;  r.m[8]  = s;
    r.m[2] = -s; r.m[10] = c;
    return r;
}

static inline sm_mat4_t sm_m4_rot_z(float rad) {
    sm_mat4_t r = sm_m4_identity();
    float c = cosf(rad), s = sinf(rad);
    r.m[0] = c;  r.m[4] = -s;
    r.m[1] = s;  r.m[5] = c;
    return r;
}

static inline sm_mat4_t sm_m4_trs(sm_vec3_t pos, sm_vec3_t euler_xyz, sm_vec3_t scale) {
    sm_mat4_t t = sm_m4_translate(pos);
    sm_mat4_t ry = sm_m4_rot_y(euler_xyz.y);
    sm_mat4_t rx = sm_m4_rot_x(euler_xyz.x);
    sm_mat4_t rz = sm_m4_rot_z(euler_xyz.z);
    sm_mat4_t sc = sm_m4_scale(scale);
    return sm_m4_mul(t, sm_m4_mul(ry, sm_m4_mul(rx, sm_m4_mul(rz, sc))));
}

static inline sm_mat4_t sm_m4_look_at(sm_vec3_t eye, sm_vec3_t target, sm_vec3_t up) {
    sm_vec3_t f = sm_v3_norm(sm_v3_sub(target, eye));
    sm_vec3_t s = sm_v3_norm(sm_v3_cross(f, up));
    sm_vec3_t u = sm_v3_cross(s, f);

    sm_mat4_t r = sm_m4_identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -sm_v3_dot(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -sm_v3_dot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] =  sm_v3_dot(f, eye);
    return r;
}

static inline sm_mat4_t sm_m4_perspective(float fov_rad, float aspect, float znear, float zfar) {
    sm_mat4_t r;
    memset(&r, 0, sizeof(r));
    float f = 1.0f / tanf(fov_rad * 0.5f);
    float inv_nf = 1.0f / (znear - zfar);
    r.m[0] = f / (aspect > 1e-4f ? aspect : 1.0f);
    r.m[5] = f;
    r.m[10] = (zfar + znear) * inv_nf;
    r.m[11] = -1.0f;
    r.m[14] = (2.0f * zfar * znear) * inv_nf;
    return r;
}

#ifdef __cplusplus
}
#endif

#endif /* SOKOL_DESK_MATH_H */
