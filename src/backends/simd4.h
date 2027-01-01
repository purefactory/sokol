/* simd4.h — Four-lane vectors shared by the software geometry and raster stages.
 *
 * GCC/Clang vector types give one implementation for AArch64 and other CPUs.
 * Only operations without a generic operator have a NEON variant.
 *
 * Also keep translated AArch64 (Unkernel's WASM JIT, QEMU TCG) in mind: plain
 * lane-wise arithmetic maps to one host instruction, but FCVT*, FRINT*,
 * by-element FMUL and across-vector reductions call helpers that are 10-50x
 * slower. Hence the bias-based rounding and the barrier in v4_splat.
 */
#ifndef SOKOL_SIMD4_H
#define SOKOL_SIMD4_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define V4_NEON 1
#if defined(SDESK_NATIVE_CPU)
/* Real AArch64 hardware (e.g. Cortex-A53): let GCC fuse by-element FMUL/FMLA
 * and CSE broadcasts across inner loops without artificial register barriers. */
#define V4_OPAQUE(v) ((void)0)
#else
/* Stop the compiler folding a broadcast into a by-element multiply on translated
 * AArch64 (Unkernel's WASM JIT / QEMU TCG). */
#define V4_OPAQUE(v) __asm__("" : "+w"(v))
#endif
#else
#define V4_OPAQUE(v) ((void)0)
#endif

typedef float    v4f __attribute__((vector_size(16)));
typedef int32_t  v4i __attribute__((vector_size(16)));
typedef uint32_t v4u __attribute__((vector_size(16)));

static inline v4f v4_load(const float* p) { v4f v; memcpy(&v, p, sizeof(v)); return v; }
static inline void v4_store(float* p, v4f v) { memcpy(p, &v, sizeof(v)); }

static inline v4f v4_splat(float x) {
    v4f v = {x, x, x, x};
    V4_OPAQUE(v);
    return v;
}

static inline v4i v4_splat_i(int32_t x) { return (v4i){x, x, x, x}; }

#ifdef V4_NEON
#define v4_lane(v, i) __extension__({ \
    v4f v4_lane_ = (v4f)vdupq_laneq_f32((float32x4_t)(v), i); V4_OPAQUE(v4_lane_); v4_lane_; })
#else
#define v4_lane(v, i) v4_splat((v)[i])
#endif

/* Results with NaN inputs are unspecified. */
static inline v4f v4_min(v4f a, v4f b) {
#ifdef V4_NEON
    return (v4f)vminq_f32((float32x4_t)a, (float32x4_t)b);
#else
    v4i m = a < b;
    return (v4f)(((v4i)a & m) | ((v4i)b & ~m));
#endif
}

static inline v4f v4_max(v4f a, v4f b) {
#ifdef V4_NEON
    return (v4f)vmaxq_f32((float32x4_t)a, (float32x4_t)b);
#else
    v4i m = a > b;
    return (v4f)(((v4i)a & m) | ((v4i)b & ~m));
#endif
}

static inline v4f v4_select(v4i mask, v4f a, v4f b) {
#ifdef V4_NEON
    return (v4f)vbslq_f32((uint32x4_t)mask, (float32x4_t)a, (float32x4_t)b);
#else
    return (v4f)(((v4i)a & mask) | ((v4i)b & ~mask));
#endif
}

static inline v4f v4_mask(v4i mask, v4f a) { return (v4f)((v4i)a & mask); }

static inline v4f v4_sqrt(v4f a) {
#ifdef V4_NEON
    return (v4f)vsqrtq_f32((float32x4_t)a);
#else
    return (v4f){sqrtf(a[0]), sqrtf(a[1]), sqrtf(a[2]), sqrtf(a[3])};
#endif
}

/* One 16-bit group per lane, all ones where the comparison holds. */
static inline uint64_t v4_bits(v4i mask) {
#ifdef V4_NEON
    return vget_lane_u64(vreinterpret_u64_u16(vmovn_u32((uint32x4_t)mask)), 0);
#else
    return ((uint64_t)(uint16_t)mask[0]) | ((uint64_t)(uint16_t)mask[1] << 16) |
           ((uint64_t)(uint16_t)mask[2] << 32) | ((uint64_t)(uint16_t)mask[3] << 48);
#endif
}

#define V4_ROUND_BIAS 12582912.0f /* 1.5 * 2^23 */

/* Round to nearest integer, ties to even. Requires |x| < 2^22. */
static inline v4i v4_round(v4f x) {
    return (v4i)(x + v4_splat(V4_ROUND_BIAS)) - v4_splat_i(0x4B400000);
}

static inline v4f v4_from_i(v4i x) { return __builtin_convertvector(x, v4f); }

/* Rows <-> columns; also gathers x, y, z from four vertices. */
static inline void v4_transpose(v4f* a, v4f* b, v4f* c, v4f* d) {
    v4f t0 = __builtin_shufflevector(*a, *b, 0, 4, 1, 5);
    v4f t1 = __builtin_shufflevector(*a, *b, 2, 6, 3, 7);
    v4f t2 = __builtin_shufflevector(*c, *d, 0, 4, 1, 5);
    v4f t3 = __builtin_shufflevector(*c, *d, 2, 6, 3, 7);
    *a = __builtin_shufflevector(t0, t2, 0, 1, 4, 5);
    *b = __builtin_shufflevector(t0, t2, 2, 3, 6, 7);
    *c = __builtin_shufflevector(t1, t3, 0, 1, 4, 5);
    *d = __builtin_shufflevector(t1, t3, 2, 3, 6, 7);
}

/* x^y for x in [0, 1] and y >= 0. Relative error is below 3e-5 for y <= 100,
 * i.e. under 1% of one 8-bit color step. */
static inline v4f v4_pow01(v4f x, v4f y) {
    /* log2: x = m * 2^e with m in [sqrt(1/2), sqrt(2)), odd series in s. */
    v4i bits = (v4i)x;
    v4i e = (bits - v4_splat_i(0x3F3504F3)) >> 23;
    v4f m = (v4f)(bits - (e << 23));
    v4f s = (m - v4_splat(1.0f)) / (m + v4_splat(1.0f));
    v4f q = s * s;
    v4f p = v4_splat(0.4121985831f) + q * v4_splat(0.3205988980f);
    p = v4_splat(0.5770780164f) + q * p;
    p = v4_splat(0.9617966939f) + q * p;
    p = v4_splat(2.8853900818f) + q * p;
    v4f t = v4_max(y * (v4_from_i(e) + s * p), v4_splat(-126.0f));
    /* exp2: integer part into the exponent, fraction in [-1/2, 1/2]. */
    v4i n = v4_round(t);
    v4f r = t - v4_from_i(n);
    v4f z = v4_splat(0.0013333558f) + r * v4_splat(0.0001540353f);
    z = v4_splat(0.0096181291f) + r * z;
    z = v4_splat(0.0555041087f) + r * z;
    z = v4_splat(0.2402265070f) + r * z;
    z = v4_splat(0.6931471806f) + r * z;
    z = v4_splat(1.0f) + r * z;
    return (v4f)((v4i)z + (n << 23));
}

#endif /* SOKOL_SIMD4_H */
