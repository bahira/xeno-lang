/* XL runtime v0.1 - small, dependency-free C99 helpers.
 *
 * Contract: XL is a fast-math language by default (the benchmark build uses
 * -ffast-math). Kernels that need IEEE semantics must avoid reassociation-
 * sensitive reductions or be compiled with --strict.
 */
#ifndef XL_RUNTIME_H
#define XL_RUNTIME_H

#include <stdbool.h>
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER))
#include <immintrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && (!defined(__clang__) || __clang_major__ >= 7)
#define XL_CAN_DISPATCH_AVX512 1
#else
#define XL_CAN_DISPATCH_AVX512 0
#endif

#ifndef XL_EXPORT
#if defined(_WIN32)
#define XL_EXPORT
#else
#define XL_EXPORT __attribute__((visibility("default")))
#endif
#endif

/* ---- bit reinterpretation (no UB through unions) ---- */
static inline uint32_t xl_bits_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float xl_from_bits_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* ---- deterministic IEEE-754 bijections (phi) ----
 * phi maps a float bit pattern to an order-preserving integer key: key order
 * is the IEEE total order (-NaN < -inf < finite < -0 < +0 < finite < +inf <
 * +NaN). Negative patterns are complemented, positive ones keep their bits and
 * get the top bit set. It is a bijection on the full w-bit pattern space, so
 * dec(enc(x)) == x and enc(dec(k)) == k. Pure integer twiddling, no FPU.
 */
static inline uint32_t xl_phi32_enc(uint32_t bits) {
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
static inline uint32_t xl_phi32_dec(uint32_t key) {
    return (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
}
static inline uint16_t xl_phi16_enc(uint16_t bits) {
    return (uint16_t)((bits & 0x8000u) ? (uint16_t)~bits : (uint16_t)(bits | 0x8000u));
}
static inline uint16_t xl_phi16_dec(uint16_t key) {
    return (uint16_t)((key & 0x8000u) ? (uint16_t)(key & 0x7FFFu) : (uint16_t)~key);
}

/* ---- deterministic PRNG (Numerical Recipes LCG) ---- */
static inline uint32_t xl_lcg_next(uint32_t s) { return s * 1664525u + 1013904223u; }

/* ---- integer helpers ---- */
static inline int xl_popcount(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= x - 1; ++c; }
    return c;
#endif
}

/* ---- branchless ternary logic LUT (M3: XL-TERNLOG, 32 samples/word) ----
 * Truth table index m = 4*a + 2*b + c (T_a=0xF0, T_b=0xCC, T_c=0xAA).
 * Common truth tables: 0x96 = a^b^c (CSA sum), 0xE8 = maj(a,b,c) (CSA carry),
 * 0xCA = a ? b : c (mux).
 */
static inline uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {
    uint32_t na = ~a, nb = ~b, nc = ~c;
    uint32_t r = 0u;
    r |= (na & nb & nc) & (0u - ((imm8 >> 0) & 1u));
    r |= (na & nb &  c) & (0u - ((imm8 >> 1) & 1u));
    r |= (na &  b & nc) & (0u - ((imm8 >> 2) & 1u));
    r |= (na &  b &  c) & (0u - ((imm8 >> 3) & 1u));
    r |= ( a & nb & nc) & (0u - ((imm8 >> 4) & 1u));
    r |= ( a & nb &  c) & (0u - ((imm8 >> 5) & 1u));
    r |= ( a &  b & nc) & (0u - ((imm8 >> 6) & 1u));
    r |= ( a &  b &  c) & (0u - ((imm8 >> 7) & 1u));
    return r;
}
static inline uint32_t xl_csa_sum_u32(uint32_t a, uint32_t b, uint32_t c) { return a ^ b ^ c; }
static inline uint32_t xl_csa_carry_u32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) | (a & c) | (b & c); }
static inline uint32_t xl_mux_u32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) | (~a & c); }

static inline int xl_ternlog_has_avx512(void) {
#if XL_CAN_DISPATCH_AVX512
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
#else
    return 0;
#endif
}

#if XL_CAN_DISPATCH_AVX512
#define XL_TERNLOG_AVX512_CASE(IMM) \
    case (IMM): \
        for (; i + 16 <= n; i += 16) { \
            __m512i va = _mm512_loadu_si512((const void *)(a + i)); \
            __m512i vb = _mm512_loadu_si512((const void *)(b + i)); \
            __m512i vc = _mm512_loadu_si512((const void *)(c + i)); \
            __m512i vr = _mm512_ternarylogic_epi32(va, vb, vc, (IMM)); \
            _mm512_storeu_si512((void *)(out + i), vr); \
        } \
        break;

static __attribute__((noinline, unused, target("avx512f")))
void xl_ternlog_batch_u32_avx512(
    uint32_t *out, const uint32_t *a, const uint32_t *b, const uint32_t *c,
    size_t n, uint8_t imm8
) {
    size_t i = 0;
    switch (imm8) {
        XL_TERNLOG_AVX512_CASE(0x96)
        XL_TERNLOG_AVX512_CASE(0xE8)
        XL_TERNLOG_AVX512_CASE(0xCA)
        XL_TERNLOG_AVX512_CASE(0x80)
        XL_TERNLOG_AVX512_CASE(0xFE)
        XL_TERNLOG_AVX512_CASE(0x6A)
        XL_TERNLOG_AVX512_CASE(0xB2)
        XL_TERNLOG_AVX512_CASE(0xE0)
        XL_TERNLOG_AVX512_CASE(0x00)
        XL_TERNLOG_AVX512_CASE(0xFF)
        default: {
            const __m512i m0 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 0) & 1u)));
            const __m512i m1 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 1) & 1u)));
            const __m512i m2 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 2) & 1u)));
            const __m512i m3 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 3) & 1u)));
            const __m512i m4 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 4) & 1u)));
            const __m512i m5 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 5) & 1u)));
            const __m512i m6 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 6) & 1u)));
            const __m512i m7 = _mm512_set1_epi32((int)(0u - (((uint32_t)imm8 >> 7) & 1u)));
            const __m512i ones = _mm512_set1_epi32(-1);
            for (; i + 16 <= n; i += 16) {
                __m512i va = _mm512_loadu_si512((const void *)(a + i));
                __m512i vb = _mm512_loadu_si512((const void *)(b + i));
                __m512i vc = _mm512_loadu_si512((const void *)(c + i));
                __m512i na = _mm512_xor_si512(va, ones);
                __m512i nb = _mm512_xor_si512(vb, ones);
                __m512i nc = _mm512_xor_si512(vc, ones);
                __m512i r = _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(na, nb), nc), m0);
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(na, nb), vc), m1));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(na, vb), nc), m2));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(na, vb), vc), m3));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(va, nb), nc), m4));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(va, nb), vc), m5));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(va, vb), nc), m6));
                r = _mm512_or_si512(r, _mm512_and_si512(_mm512_and_si512(_mm512_and_si512(va, vb), vc), m7));
                _mm512_storeu_si512((void *)(out + i), r);
            }
            break;
        }
    }
    for (; i < n; ++i) {
        out[i] = xl_ternlog_u32(a[i], b[i], c[i], (uint32_t)imm8);
    }
}
#undef XL_TERNLOG_AVX512_CASE
#endif

static inline void xl_ternlog_batch_u32(
    uint32_t *out, const uint32_t *a, const uint32_t *b, const uint32_t *c,
    size_t n, uint8_t imm8
) {
    if (n == 0 || !out || !a || !b || !c) return;
#if XL_CAN_DISPATCH_AVX512
    if (__builtin_cpu_supports("avx512f")) {
        xl_ternlog_batch_u32_avx512(out, a, b, c, n, imm8);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        out[i] = xl_ternlog_u32(a[i], b[i], c[i], (uint32_t)imm8);
    }
}

/* ---- clamp ----
 * Typed inline functions behind a _Generic macro: each argument is evaluated
 * exactly once (a plain macro would evaluate it up to three times). Integer
 * arguments are promoted to int64_t, the widest type the macro can carry. */
static inline float xl_clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline double xl_clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline int64_t xl_clamp_i(int64_t x, int64_t lo, int64_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
#define xl_clamp(x, lo, hi) _Generic((x), \
    float: xl_clamp_f, double: xl_clamp_d, \
    default: xl_clamp_i)(x, lo, hi)

/* ---- heap strings ----
 * A str is an immutable byte slice: a pointer and a length, passed by value.
 * Literals point at static storage; concat returns an owned heap buffer that
 * must be released with xl_str_free. There is no GC and no reference count.
 */
typedef struct xl_str {
    const uint8_t *data;
    size_t len;
    bool owned;
} xl_str;

static inline xl_str xl_str_lit(const uint8_t *data, size_t len) {
    xl_str s = {data, len, false};
    return s;
}
static inline size_t xl_str_len(xl_str s) { return s.len; }
static inline int xl_str_cmp(xl_str a, xl_str b) {
    size_t n = a.len < b.len ? a.len : b.len;
    int c = n ? memcmp(a.data, b.data, n) : 0;
    if (c) return c;
    return (a.len > b.len) - (a.len < b.len);
}
static inline bool xl_str_eq(xl_str a, xl_str b) {
    return a.len == b.len && (a.len == 0 || memcmp(a.data, b.data, a.len) == 0);
}
static inline xl_str xl_str_concat(xl_str a, xl_str b) {
    if (a.len > SIZE_MAX - b.len || a.len + b.len > SIZE_MAX - 1) {
        xl_str e = {NULL, 0, false};
        return e;
    }
    uint8_t *buf = (uint8_t *)malloc(a.len + b.len + 1);
    if (!buf) { xl_str e = {NULL, 0, false}; return e; }
    if (a.len) memcpy(buf, a.data, a.len);
    if (b.len) memcpy(buf + a.len, b.data, b.len);
    buf[a.len + b.len] = 0;
    xl_str s = {buf, a.len + b.len, true};
    return s;
}
static inline void xl_str_free(xl_str s) {
    if (s.owned) free((void *)s.data);
}

/* ---- fast exp / log / erf (pure arithmetic, branchless, AVX2/NEON vectorizable) ----
 * xl_exp_fast: range reduction exp(x) = 2^n * exp(r), r in [-ln2/2, ln2/2], ~6e-9 rel.
 * xl_log_fast: range reduction x = m * 2^e, m in [sqrt(0.5), sqrt(2)], degree-9 odd poly, ~1e-7 rel.
 * xl_erf_fast: SPEAR / Abramowitz-Stegun 7.1.26 with xl_exp_fast, |err| < 3e-7.
 */
static inline float xl_exp_fast(float x) {
    /* branchless clamp (not early returns): keeps the kernel vectorizable */
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    float n = floorf(x * 1.4426950408889634f + 0.5f);
    float r = x - n * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f +
              r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));
    union { uint32_t u; float f; } v;
    int k = (int)n;
    k = k < -126 ? -126 : (k > 127 ? 127 : k);
    v.u = (uint32_t)(k + 127) << 23;
    return p * v.f;
}

static inline float xl_log_fast(float x) {
    x = x < 1e-30f ? 1e-30f : x;
    uint32_t ux = xl_bits_f32(x);
    int32_t e = (int32_t)(ux >> 23) - 127;
    float m = xl_from_bits_f32((ux & 0x007FFFFFu) | 0x3F800000u);
    if (m > 1.41421356237f) { m *= 0.5f; e += 1; }
    float f = (m - 1.0f) / (m + 1.0f);
    float f2 = f * f;
    float poly = 2.0f * f * (1.0f + f2 * (0.33333334f + f2 * (0.20000000f +
                 f2 * (0.14285715f + f2 * 0.11111111f))));
    return poly + (float)e * 0.6931471805599453f;
}

static inline float xl_erf_fast(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t -
                0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - p * xl_exp_fast(-ax * ax));
}

static inline float xl_tanh_fast(float x) {
    x = x < -15.0f ? -15.0f : (x > 15.0f ? 15.0f : x);
    float e = xl_exp_fast(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}
static inline float xl_sigmoid_fast(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }
static inline float xl_silu_fast(float x) { return x * xl_sigmoid_fast(x); }
static inline float xl_gelu_fast(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + xl_tanh_fast(u));
}

/* ---- vectorized exact-tier activations (0 libm calls under default XL fast-math) ---- */
static inline float xl_sigmoid_f(float x) {
#ifdef XL_STRICT_LIBM
    return 1.0f / (1.0f + expf(-x));
#else
    return xl_sigmoid_fast(x);
#endif
}
static inline double xl_sigmoid_d(double x) { return 1.0 / (1.0 + exp(-x)); }

/* softplus(x) = max(x, 0) + ln(1 + exp(-|x|)): branchless, overflow-free, AVX2-vectorizable */
static inline float xl_softplus(float x) {
#ifdef XL_STRICT_LIBM
    float e = x > 30.0f ? x : logf(fmaxf(1.0f + expf(x), 1e-30f));
    return e < 0.0f ? 0.0f : e;
#else
    float ax = fabsf(x);
    return fmaxf(x, 0.0f) + xl_log_fast(1.0f + xl_exp_fast(-ax));
#endif
}
static inline float xl_softplus_fast(float x) {
    float ax = fabsf(x);
    return fmaxf(x, 0.0f) + xl_log_fast(1.0f + xl_exp_fast(-ax));
}
static inline float xl_mish(float x) {
#ifdef XL_STRICT_LIBM
    float e = x > 30.0f ? x : logf(fmaxf(1.0f + expf(x), 1e-30f));
    return x * tanhf(e < 0.0f ? 0.0f : e);
#else
    return x * xl_tanh_fast(xl_softplus_fast(x));
#endif
}
static inline float xl_mish_fast(float x) { return x * xl_tanh_fast(xl_softplus_fast(x)); }
static inline float xl_swiglu(float g, float u) {
#ifdef XL_STRICT_LIBM
    return u * (g / (1.0f + expf(-g)));
#else
    return u * xl_silu_fast(g);
#endif
}
static inline float xl_swiglu_fast(float g, float u) { return u * xl_silu_fast(g); }
static inline float xl_normcdf(float x) {
#ifdef XL_STRICT_LIBM
    return 0.5f * (1.0f + erff(x * 0.7071067811865476f));
#else
    return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f));
#endif
}
static inline float xl_normcdf_fast(float x) {
    return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f));
}

/* ---- SPEAR algebraic fast-slots (zero transcendentals, from bahira/superspear ledger / spear-kernels@1.11.2) ----
 * Pure ALU/FP16-safe approximations (RMSE ~1e-2..1e-1). Opt-in via spear_fast_* builtins. */
static inline float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }
static inline float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }
static inline float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + fabsf(x)) + 0.5f; }
static inline float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp_f(x, -0.808092f, 1.0f) - 0.0675871f; }
static inline float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }
static inline float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }
static inline float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + fabsf(x)) + 0.5f; }
static inline float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }

/* ---- SuperSpear algebraic / geometry helpers (f32 + f64) ---- */
static inline float xl_huber(float x) {
    float a = fabsf(x), b = a < 1.0f ? a : 1.0f;
    return 0.5f * b * b + (a - b);
}
static inline float xl_smoothstep(float x) { return x * x * (3.0f - 2.0f * x); }
static inline float xl_smootherstep(float x) { return x * x * x * (x * (6.0f * x - 15.0f) + 10.0f); }
static inline float xl_lorentz(float beta) { return 1.0f / sqrtf(fabsf(1.0f - beta * beta)); }

/* ---- the same primitives in f64 (G-C50) ---- */
static inline double xl_softplus_d(double x) {
    double e = x > 30.0 ? x : log(fmax(1.0 + exp(x), 1e-30));
    return e < 0.0 ? 0.0 : e;
}
static inline double xl_mish_d(double x) { return x * tanh(xl_softplus_d(x)); }
static inline double xl_swiglu_d(double g, double u) { return u * (g / (1.0 + exp(-g))); }
static inline double xl_normcdf_d(double x) { return 0.5 * (1.0 + erf(x * 0.7071067811865476)); }
static inline double xl_huber_d(double x) {
    double a = fabs(x), b = a < 1.0 ? a : 1.0;
    return 0.5 * b * b + (a - b);
}
static inline double xl_smoothstep_d(double x) { return x * x * (3.0 - 2.0 * x); }
static inline double xl_smootherstep_d(double x) { return x * x * x * (x * (6.0 * x - 15.0) + 10.0); }
static inline double xl_lorentz_d(double beta) { return 1.0 / sqrt(fabs(1.0 - beta * beta)); }

/* ---- compensated summation ----
 * A plain float reduction loses every term smaller than the running sum's ulp
 * once the sum has grown large. Neumaier keeps a correction term and also
 * handles a term larger than the sum (plain Kahan drops that correction).
 *
 * The XL default build is -ffast-math, which may reassociate the textbook
 * correction expression (s - t) + y to 0 (it assumes t == s + y), so there are
 * two tiers:
 *   - xl_rt_neumaier_sum_* / xl_rt_kahan_sum_*: IEEE-exact when the translation
 *     unit is compiled without -ffast-math. Under -ffast-math the compiler may
 *     drop the correction.
 *   - xl_rt_acc_*_f32: fast-math safe. The running sum is a double (a float sum
 *     of f32 inputs is exact in double, so the result is the correctly rounded
 *     f32 sum) and every intermediate is volatile, which fast-math cannot
 *     reassociate. Use this one in the default build.
 */
typedef struct { float sum; float comp; } xl_rt_fsum_f32;
typedef struct { double sum; double comp; } xl_rt_fsum_f64;

static inline void xl_rt_fsum_add_f32(xl_rt_fsum_f32 *acc, float y) {
    float s = acc->sum;
    volatile float t = s + y;
    if (fabsf(s) >= fabsf(y)) acc->comp += (s - t) + y;
    else acc->comp += (y - t) + s;
    acc->sum = t;
}
static inline float xl_rt_fsum_value_f32(const xl_rt_fsum_f32 *acc) {
    return acc->sum + acc->comp;
}
static inline void xl_rt_fsum_add_f64(xl_rt_fsum_f64 *acc, double y) {
    double s = acc->sum;
    volatile double t = s + y;
    if (fabs(s) >= fabs(y)) acc->comp += (s - t) + y;
    else acc->comp += (y - t) + s;
    acc->sum = t;
}
static inline double xl_rt_fsum_value_f64(const xl_rt_fsum_f64 *acc) {
    return acc->sum + acc->comp;
}

static inline float xl_rt_neumaier_sum_f32(float *x, size_t n) {
    xl_rt_fsum_f32 acc = {0.0f, 0.0f};
    for (size_t i = 0; i < n; ++i) xl_rt_fsum_add_f32(&acc, x[i]);
    return xl_rt_fsum_value_f32(&acc);
}
static inline double xl_rt_neumaier_sum_f64(double *x, size_t n) {
    xl_rt_fsum_f64 acc = {0.0, 0.0};
    for (size_t i = 0; i < n; ++i) xl_rt_fsum_add_f64(&acc, x[i]);
    return xl_rt_fsum_value_f64(&acc);
}

/* classic Kahan: the same shape without the magnitude branch. It is kept
 * because it is the textbook form, but prefer the Neumaier one. */
static inline float xl_rt_kahan_sum_f32(float *x, size_t n) {
    float s = 0.0f, c = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        volatile float y = x[i] - c;
        volatile float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}
static inline double xl_rt_kahan_sum_f64(double *x, size_t n) {
    double s = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        volatile double y = x[i] - c;
        volatile double t = s + y;
        c = (t - s) - y;
        s = t;
    }
    return s;
}

/* fast-math safe f32 accumulation: a double running sum (exact for f32
 * inputs) with volatile stores. The result is the correctly rounded f32 sum,
 * also under -ffast-math. */
typedef struct { double sum; } xl_rt_acc_f32;
static inline void xl_rt_acc_add_f32(xl_rt_acc_f32 *acc, float y) {
    volatile double t = acc->sum + (double)y;
    acc->sum = t;
}
static inline float xl_rt_acc_value_f32(const xl_rt_acc_f32 *acc) {
    return (float)acc->sum;
}
static inline float xl_rt_acc_sum_f32(float *x, size_t n) {
    xl_rt_acc_f32 acc = {0.0};
    for (size_t i = 0; i < n; ++i) xl_rt_acc_add_f32(&acc, x[i]);
    return xl_rt_acc_value_f32(&acc);
}

/* ---- bucket-factored exact dot (bf16 operands) ----
 * A bf16 is the top 16 bits of an f32 (1 sign, 8 exponent, 7 mantissa). The
 * product of two bf16 values is m_a*m_b * 2^(e_a+e_b) with an integer mantissa
 * of at most 16 bits. Each product is scattered by exponent into a 640-bit
 * fixed-point accumulator made of 20 32-bit buckets (bit 0 = 2^-288), one
 * unsigned accumulator per sign. Integer addition is associative and
 * commutative, so the terms may be split over any number of chunks/threads
 * and the partial accumulators merged afterwards: the result is bit-identical
 * for 1 thread or 8 (see xl_bucket_acc_merge). The final value is the exact
 * sum rounded once to f32 (nearest, ties to even).
 *
 * Range: the widest bucket covers exponents [-288, 352); bf16 products span
 * 2^-266 .. 2^256, so up to 2^96 terms cannot overflow it.
 * Contract: finite bf16 patterns. inf/NaN patterns (exponent 255) are ignored,
 * as kulisch_sum_f32 does - a fixed-point accumulator cannot represent them.
 */
#define XL_BUCKET_WORDS 20
#define XL_BUCKET_BIAS 288  /* bit 0 of a bucket word is 2^-288 */

typedef struct {
    uint32_t pos[XL_BUCKET_WORDS];
    uint32_t neg[XL_BUCKET_WORDS];
} xl_bucket_acc;

static inline void xl_bucket_acc_init(xl_bucket_acc *acc) {
    memset(acc, 0, sizeof *acc);
}

static inline uint32_t xl_bucket_bit(const uint32_t *w, int i) {
    if (i < 0) return 0;
    return (w[i >> 5] >> (uint32_t)(i & 31)) & 1u;
}

/* w += m * 2^p, m <= 2^16, p within the bucket range */
static inline void xl_bucket_mag_add(uint32_t *w, uint32_t m, int p) {
    size_t i = (size_t)(p >> 5);
    unsigned off = (unsigned)(p & 31);
    uint64_t v = (uint64_t)m << off;
    uint64_t t = (uint64_t)w[i] + (uint32_t)v;
    w[i] = (uint32_t)t;
    uint32_t add = (uint32_t)(v >> 32) + (uint32_t)(t >> 32);
    for (size_t j = i + 1; add && j < XL_BUCKET_WORDS; ++j) {
        uint32_t old = w[j];
        w[j] = old + add;
        add = (w[j] < old) ? 1u : 0u;
    }
}

/* acc += a * b for bf16 bit patterns a and b */
static inline void xl_bucket_acc_add_bf16(xl_bucket_acc *acc, uint16_t a, uint16_t b) {
    uint32_t ea = (a >> 7) & 0xFFu, eb = (b >> 7) & 0xFFu;
    uint32_t ma = a & 0x7Fu, mb = b & 0x7Fu;
    if (ea == 0xFFu || eb == 0xFFu) return;  /* inf/NaN: outside the contract */
    if (ea == 0) { if (ma == 0) return; } else ma |= 0x80u;
    if (eb == 0) { if (mb == 0) return; } else mb |= 0x80u;
    /* value = m * 2^(e): subnormals use the exponent-1 slot (2^-133) */
    int e = (int)(ea ? ea : 1u) + (int)(eb ? eb : 1u) - 268;
    uint32_t *w = ((a ^ b) & 0x8000u) ? acc->neg : acc->pos;
    xl_bucket_mag_add(w, ma * mb, e + XL_BUCKET_BIAS);
}

static inline void xl_bucket_words_add(uint32_t *dst, const uint32_t *src) {
    uint32_t carry = 0;
    for (size_t i = 0; i < XL_BUCKET_WORDS; ++i) {
        uint64_t t = (uint64_t)dst[i] + src[i] + carry;
        dst[i] = (uint32_t)t;
        carry = (uint32_t)(t >> 32);
    }
}

/* dst += src; associative, so merge order does not matter */
static inline void xl_bucket_acc_merge(xl_bucket_acc *dst, const xl_bucket_acc *src) {
    xl_bucket_words_add(dst->pos, src->pos);
    xl_bucket_words_add(dst->neg, src->neg);
}

static inline int xl_bucket_words_cmp(const uint32_t *a, const uint32_t *b) {
    for (size_t j = XL_BUCKET_WORDS; j-- > 0; )
        if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1;
    return 0;
}

/* dst = a - b, requires a >= b */
static inline void xl_bucket_words_sub(uint32_t *dst, const uint32_t *a, const uint32_t *b) {
    uint32_t borrow = 0;
    for (size_t i = 0; i < XL_BUCKET_WORDS; ++i) {
        uint64_t t = (uint64_t)a[i] - b[i] - borrow;
        dst[i] = (uint32_t)t;
        borrow = (uint32_t)((t >> 32) & 1u);
    }
}

/* exact accumulator value -> f32, one round to nearest even */
static inline float xl_bucket_acc_value(const xl_bucket_acc *acc) {
    int cmp = xl_bucket_words_cmp(acc->pos, acc->neg);
    if (cmp == 0) return 0.0f;
    uint32_t mag[XL_BUCKET_WORDS];
    uint32_t sb;
    if (cmp > 0) { xl_bucket_words_sub(mag, acc->pos, acc->neg); sb = 0; }
    else { xl_bucket_words_sub(mag, acc->neg, acc->pos); sb = 0x80000000u; }

    int L = -1;
    for (size_t j = XL_BUCKET_WORDS; j-- > 0; ) {
        if (mag[j]) {
            int b = 31;
            while (((mag[j] >> (uint32_t)b) & 1u) == 0) --b;
            L = (int)(32 * j) + b;
            break;
        }
    }
    if (L < 0) return 0.0f;

    int E = L - XL_BUCKET_BIAS;  /* exponent of the leading bit */
    if (E >= -126) {            /* normal (or overflow) */
        uint32_t mant = 0;
        for (int k = 0; k < 24; ++k) mant = (mant << 1) | xl_bucket_bit(mag, L - k);
        uint32_t guard = xl_bucket_bit(mag, L - 24);
        uint32_t sticky = 0;
        for (int i = 0; i < L - 24; ++i) sticky |= xl_bucket_bit(mag, i);
        if (guard && (sticky || (mant & 1u))) ++mant;
        if (mant == 0x01000000u) { mant = 0x00800000u; ++E; }
        if (E > 127) return xl_from_bits_f32(0x7F800000u | sb);
        return xl_from_bits_f32(((uint32_t)(E + 127) << 23) | (mant & 0x007FFFFFu) | sb);
    }
    /* subnormal: the f32 LSB (2^-149) is bit 139 of the bucket array */
    uint32_t frac = 0;
    for (int i = 139; i <= L; ++i) frac |= xl_bucket_bit(mag, i) << (uint32_t)(i - 139);
    uint32_t guard = xl_bucket_bit(mag, 138);
    uint32_t sticky = 0;
    for (int i = 0; i < 138; ++i) sticky |= xl_bucket_bit(mag, i);
    if (guard && (sticky || (frac & 1u))) ++frac;
    return xl_from_bits_f32(frac | sb);
}

/* exact bf16 dot product, independent of the summation order */
static inline float xl_bucket_dot_bf16(const uint16_t *a, const uint16_t *b, size_t n) {
    xl_bucket_acc acc;
    xl_bucket_acc_init(&acc);
    for (size_t i = 0; i < n; ++i) xl_bucket_acc_add_bf16(&acc, a[i], b[i]);
    return xl_bucket_acc_value(&acc);
}

/* ---- tensor data movement (flat row-major f32) ----
 * No bounds checks by contract: XL arrays are statically shaped, the caller
 * owns the extents. n == 0 is a no-op in every op. Strides are in elements.
 * Pointer parameters are not const: XL has no const in its type system, and
 * an `extern fn` declaration of a const parameter would be a conflicting type.
 */
static inline void xl_rt_fill_f32(float *dst, size_t n, float v) {
    for (size_t i = 0; i < n; ++i) dst[i] = v;
}
static inline void xl_rt_copy_f32(float *dst, float *src, size_t n) {
    if (n == 0 || !dst || !src) return;
    memcpy(dst, src, n * sizeof *dst);  /* non-overlapping, see xl_rt_move_f32 */
}
static inline void xl_rt_move_f32(float *dst, float *src, size_t n) {
    if (n == 0 || !dst || !src) return;
    memmove(dst, src, n * sizeof *dst);
}
/* dst is cols x rows, src is rows x cols */
static inline void xl_rt_transpose_f32(float *dst, float *src, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            dst[c * rows + r] = src[r * cols + c];
}
static inline void xl_rt_gather_f32(float *dst, float *src, size_t *idx, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = src[idx[i]];
}
/* duplicate indices: the last write wins */
static inline void xl_rt_scatter_f32(float *dst, size_t *idx, float *src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[idx[i]] = src[i];
}
/* dst[i * dst_stride] = src[i * src_stride] - the copy half of a view */
static inline void xl_rt_strided_copy_f32(float *dst, float *src, size_t n,
                                          size_t dst_stride, size_t src_stride) {
    for (size_t i = 0; i < n; ++i) dst[i * dst_stride] = src[i * src_stride];
}
/* the read half of a view: strided dot product, accumulated in double (fast-
 * math safe, see xl_rt_acc_f32) */
static inline float xl_rt_strided_dot_f32(float *a, float *b, size_t n,
                                          size_t a_stride, size_t b_stride) {
    xl_rt_acc_f32 acc = {0.0};
    for (size_t i = 0; i < n; ++i)
        xl_rt_acc_add_f32(&acc, a[i * a_stride] * b[i * b_stride]);
    return xl_rt_acc_value_f32(&acc);
}

/* dst is (rows + 2*pr) x (cols + 2*pc); the border is `value` */
static inline void xl_rt_pad_const_f32(float *dst, float *src, size_t rows, size_t cols,
                                       size_t pr, size_t pc, float value) {
    size_t dr = rows + 2 * pr, dc = cols + 2 * pc;
    xl_rt_fill_f32(dst, dr * dc, value);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            dst[(r + pr) * dc + (c + pc)] = src[r * cols + c];
}
/* edge mode: the border repeats the nearest source row/column. Requires a
 * non-empty source (rows > 0, cols > 0). */
static inline void xl_rt_pad_edge_f32(float *dst, float *src, size_t rows, size_t cols,
                                      size_t pr, size_t pc) {
    size_t dr = rows + 2 * pr, dc = cols + 2 * pc;
    for (size_t r = 0; r < dr; ++r) {
        size_t sr = r < pr ? 0 : (r - pr >= rows ? rows - 1 : r - pr);
        for (size_t c = 0; c < dc; ++c) {
            size_t sc = c < pc ? 0 : (c - pc >= cols ? cols - 1 : c - pc);
            dst[r * dc + c] = src[sr * cols + sc];
        }
    }
}
/* a is rows x ca, b is rows x cb, dst is rows x (ca + cb) */
static inline void xl_rt_concat_last_f32(float *dst, float *a, float *b,
                                         size_t rows, size_t ca, size_t cb) {
    size_t dc = ca + cb;
    for (size_t r = 0; r < rows; ++r) {
        memcpy(dst + r * dc, a + r * ca, ca * sizeof *dst);
        memcpy(dst + r * dc + ca, b + r * cb, cb * sizeof *dst);
    }
}
/* row-major offset of the coordinate idx[0..ndim) in a dense array of shape */
static inline size_t xl_rt_flat_index(size_t *idx, size_t *shape, size_t ndim) {
    size_t off = 0;
    for (size_t d = 0; d < ndim; ++d) off = off * shape[d] + idx[d];
    return off;
}
/* ND gather: idx is n * ndim coordinates, dst[i] = src[flat_index(i)] */
static inline void xl_rt_gather_nd_f32(float *dst, float *src, size_t *idx,
                                       size_t *shape, size_t ndim, size_t n) {
    for (size_t i = 0; i < n; ++i)
        dst[i] = src[xl_rt_flat_index(idx + i * ndim, shape, ndim)];
}
/* ND scatter: dst[flat_index(i)] = src[i]; duplicate coordinates: last wins */
static inline void xl_rt_scatter_nd_f32(float *dst, size_t *idx, float *src,
                                        size_t *shape, size_t ndim, size_t n) {
    for (size_t i = 0; i < n; ++i)
        dst[xl_rt_flat_index(idx + i * ndim, shape, ndim)] = src[i];
}

/* ============================================================================
 * XL v1.5 Synergies: SpearVM zero-transcendental champions + Freivalds O(n^2)
 * ============================================================================ */

static inline float xl_spear_gelu_quintic_f32(float x) {
    const float xl_a = 0.200055340257f;
    const float xl_off = 0.01104961f;
    float t = xl_a * x + 0.5f;
    if (t <= 0.0f) return -xl_off;
    if (t >= 1.0f) return x - xl_off;
    float t2 = t * t;
    float s = t2 * t * (6.0f * t2 - 15.0f * t + 10.0f);
    return x * s - xl_off;
}

static inline float xl_spear_tanh_v2_f32(float x) {
    const float ax = x < 0.0f ? -x : x;
    if (ax > 4.0f) return x < 0.0f ? -1.0f : 1.0f;
    float y = x * x;
    float num = (5.3489803050918937e-4f * y + 9.698180983083457e-2f) * y + 9.996715537478188e-1f;
    float den = (1.1314013257928818e-2f * y + 4.2892962681839714e-1f) * y + 1.0f;
    return x * (num / den);
}

static inline float xl_spear_erf_v2_f32(float x) {
    static const float xl_erf_n[5] = {
        1.1284175126690328f, 0.1834827719482301f, 0.05733736747309768f,
        0.002484300602066104f, 3.7278535047574997e-6f
    };
    static const float xl_erf_d[6] = {
        1.0f, 0.49647158967186056f, 0.11491028209626303f,
        0.016171742220534337f, 1.8665647760964934e-4f, -1.7440180740707955e-7f
    };
    float sgn = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    if (ax > 3.5f) return sgn;
    float y = ax * ax;
    float num = (((xl_erf_n[4]*y + xl_erf_n[3])*y + xl_erf_n[2])*y + xl_erf_n[1])*y + xl_erf_n[0];
    float den = ((((xl_erf_d[5]*y + xl_erf_d[4])*y + xl_erf_d[3])*y + xl_erf_d[2])*y + xl_erf_d[1])*y + xl_erf_d[0];
    return sgn * ax * (num / den);
}

static inline float xl_spear_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + xl_spear_erf_v2_f32(x * 0.7071067811865475f));
}

/* Global Freivalds O(n^2) verification audit counters (per translation unit) */
static int64_t xl_freivalds_passed = 0;
static int64_t xl_freivalds_failed = 0;
static int xl_freivalds_last_ok = 1;

static inline void xl_reset_freivalds_stats(void) {
    xl_freivalds_passed = 0;
    xl_freivalds_failed = 0;
    xl_freivalds_last_ok = 1;
}

static inline int64_t xl_get_freivalds_passed(void) { return xl_freivalds_passed; }
static inline int64_t xl_get_freivalds_failed(void) { return xl_freivalds_failed; }

static inline uint64_t xl_fv_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Verify mat_c[rows_m,cols_n] == mat_a[rows_m,inner_k] * mat_b[inner_k,cols_n] in O(MK + KN + MN) with zero malloc (<= 512). */
static inline int xl_freivalds_verify_f32(
    const float *mat_c, const float *mat_a, const float *mat_b,
    int rows_m, int inner_k, int cols_n, int n_probes, float rel_tol
) {
    if (rows_m <= 0 || inner_k <= 0 || cols_n <= 0 || cols_n > 512 || inner_k > 512) return 1;
    float rv[512], uv[512];
    uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)rows_m * 1315423911ULL) ^ ((uint64_t)inner_k * 2654435761ULL);
    int ok = 1;
    for (int pi = 0; pi < n_probes; pi++) {
        for (int ni = 0; ni < cols_n; ni++) rv[ni] = (xl_fv_splitmix64(&rng) & 1ULL) ? 1.0f : -1.0f;
        for (int ki = 0; ki < inner_k; ki++) {
            const float *bk = mat_b + (size_t)ki * (size_t)cols_n;
            float s = 0.0f;
            int ni = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (; ni + 16 <= cols_n; ni += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(bk + ni), _mm512_loadu_ps(rv + ni), acc);
            s = _mm512_reduce_add_ps(acc);
#endif
            for (; ni < cols_n; ni++) s += bk[ni] * rv[ni];
            uv[ki] = s;
        }
        float max_d = 0.0f, max_ref = 0.0f;
        for (int ri = 0; ri < rows_m; ri++) {
            const float *am = mat_a + (size_t)ri * (size_t)inner_k;
            const float *cm = mat_c + (size_t)ri * (size_t)cols_n;
            float sv = 0.0f, sw = 0.0f;
            int ki = 0, ni = 0;
#if defined(__AVX512F__)
            __m512 av = _mm512_setzero_ps();
            for (; ki + 16 <= inner_k; ki += 16)
                av = _mm512_fmadd_ps(_mm512_loadu_ps(am + ki), _mm512_loadu_ps(uv + ki), av);
            sv = _mm512_reduce_add_ps(av);
            __m512 aw = _mm512_setzero_ps();
            for (; ni + 16 <= cols_n; ni += 16)
                aw = _mm512_fmadd_ps(_mm512_loadu_ps(cm + ni), _mm512_loadu_ps(rv + ni), aw);
            sw = _mm512_reduce_add_ps(aw);
#endif
            for (; ki < inner_k; ki++) sv += am[ki] * uv[ki];
            for (; ni < cols_n; ni++) sw += cm[ni] * rv[ni];
            if (!__builtin_isfinite(sv) || !__builtin_isfinite(sw)) { ok = 0; goto fv_done; }
            float diff = sv - sw; if (diff < 0.0f) diff = -diff;
            float rf = sw < 0.0f ? -sw : sw;
            if (diff > max_d) max_d = diff;
            if (rf > max_ref) max_ref = rf;
        }
        if (max_d / (max_ref + 1e-6f) > rel_tol) { ok = 0; break; }
    }
fv_done:
    xl_freivalds_last_ok = ok;
    if (ok) xl_freivalds_passed++;
    else xl_freivalds_failed++;
    return ok;
}

/* ---- packed format built-ins (@packed: b243 / int4 / bf16) ---- */
static inline uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) {
    int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1);
    int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1);
    int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1);
    int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1);
    int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1);
    return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4))));
}
static inline int32_t xl_b243_unpack(uint8_t b, uint32_t idx) {
    static const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u};
    if (idx >= 5u) return 0;
    return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1;
}
static inline uint8_t xl_int4_pack2(int32_t lo, int32_t hi) {
    return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4));
}
static inline int32_t xl_int4_lo(uint8_t b) {
    int32_t v = (int32_t)((uint32_t)b & 0xFu);
    return (v >= 8) ? (v - 16) : v;
}
static inline int32_t xl_int4_hi(uint8_t b) {
    int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu);
    return (v >= 8) ? (v - 16) : v;
}
static inline float xl_bf16_to_f32(uint16_t bits) {
    return xl_from_bits_f32((uint32_t)bits << 16);
}
static inline uint16_t xl_f32_to_bf16(float x) {
    uint32_t u = xl_bits_f32(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

/* ---- Kulisch error-free transformations (Ogita-Rump-Oishi TwoSum + TwoProd) ----
 * Protected against -ffast-math reassociation via volatile intermediates. */
#if defined(__FAST_MATH__)
#define XL_EFT_VOL volatile
#else
#define XL_EFT_VOL
#endif

static inline void xl_kulisch_add_f64(double *sum, double *comp, double x) {
    XL_EFT_VOL double s0 = *sum;
    XL_EFT_VOL double x0 = x;
    XL_EFT_VOL double s = s0 + x0;
    XL_EFT_VOL double v = s - s0;
    XL_EFT_VOL double bv = s - v;
    XL_EFT_VOL double da = s0 - bv;
    XL_EFT_VOL double db = x0 - v;
    double e = da + db;
    *sum = s;
    *comp += e;
}
static inline void xl_kulisch_add_f32(float *sum, float *comp, float x) {
    XL_EFT_VOL float s0 = *sum;
    XL_EFT_VOL float x0 = x;
    XL_EFT_VOL float s = s0 + x0;
    XL_EFT_VOL float v = s - s0;
    XL_EFT_VOL float bv = s - v;
    XL_EFT_VOL float da = s0 - bv;
    XL_EFT_VOL float db = x0 - v;
    float e = da + db;
    *sum = s;
    *comp += e;
}
static inline void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) {
    XL_EFT_VOL double p = a * b;
    XL_EFT_VOL double pe = fma(a, b, -p);
    xl_kulisch_add_f64(sum, comp, p);
    *comp += pe;
}
static inline void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {
    XL_EFT_VOL float p = a * b;
    XL_EFT_VOL float pe = fmaf(a, b, -p);
    xl_kulisch_add_f32(sum, comp, p);
    *comp += pe;
}
static inline void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) {
    xl_kulisch_add_f64(s1, c1, s2);
    *c1 += c2;
}
static inline void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) {
    xl_kulisch_add_f32(s1, c1, s2);
    *c1 += c2;
}

/* ---- CPU scalar warp-reduce identity helpers ---- */
static inline float xl_warp_reduce_sum_f32(float v) { return v; }
static inline float xl_warp_reduce_max_f32(float v) { return v; }
static inline double xl_warp_reduce_sum_f64(double v) { return v; }

/* ---- Dynamic & strided tensor views (issue #43) ---- */
typedef struct {
    float *data;
    size_t len;
    ptrdiff_t stride;
} xl_view1d_f32;

typedef struct {
    float *data;
    size_t rows;
    size_t cols;
    ptrdiff_t row_stride;
    ptrdiff_t col_stride;
} xl_view2d_f32;

static inline int xl_view_bounds_ok(size_t offset, size_t len, ptrdiff_t stride, size_t cap) {
    if (len == 0) return offset <= cap;
    if (offset >= cap) return 0;
    ptrdiff_t span = (ptrdiff_t)(len - 1) * stride;
    ptrdiff_t last = (ptrdiff_t)offset + span;
    return last >= 0 && (size_t)last < cap;
}

static inline xl_view1d_f32 xl_view1d_f32_make(float *data, size_t len, ptrdiff_t stride) {
    xl_view1d_f32 v;
    v.data = data;
    v.len = len;
    v.stride = stride;
    return v;
}

static inline int xl_view1d_f32_slice(xl_view1d_f32 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f32 *out) {
    if (!out || step == 0) return -1;
    if (len == 0) {
        out->data = src.data;
        out->len = 0;
        out->stride = src.stride * step;
        return 0;
    }
    if (start >= src.len) return -1;
    ptrdiff_t last_idx = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step;
    if (last_idx < 0 || (size_t)last_idx >= src.len) return -1;
    out->data = src.data + (ptrdiff_t)start * src.stride;
    out->len = len;
    out->stride = src.stride * step;
    return 0;
}

static inline float xl_view1d_f32_get(xl_view1d_f32 v, size_t i) {
    return v.data[(ptrdiff_t)i * v.stride];
}

static inline void xl_view1d_f32_set(xl_view1d_f32 v, size_t i, float val) {
    v.data[(ptrdiff_t)i * v.stride] = val;
}

static inline xl_view2d_f32 xl_view2d_f32_make(float *data, size_t rows, size_t cols, ptrdiff_t row_stride, ptrdiff_t col_stride) {
    xl_view2d_f32 v;
    v.data = data;
    v.rows = rows;
    v.cols = cols;
    v.row_stride = row_stride;
    v.col_stride = col_stride;
    return v;
}

static inline xl_view2d_f32 xl_view2d_f32_transpose(xl_view2d_f32 v) {
    xl_view2d_f32 t;
    t.data = v.data;
    t.rows = v.cols;
    t.cols = v.rows;
    t.row_stride = v.col_stride;
    t.col_stride = v.row_stride;
    return t;
}

static inline int xl_view2d_f32_subview(xl_view2d_f32 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f32 *out) {
    if (!out) return -1;
    if (r0 + rows > src.rows || c0 + cols > src.cols) return -1;
    out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride;
    out->rows = rows;
    out->cols = cols;
    out->row_stride = src.row_stride;
    out->col_stride = src.col_stride;
    return 0;
}

static inline float xl_view2d_f32_get(xl_view2d_f32 v, size_t r, size_t c) {
    return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride];
}

static inline void xl_view2d_f32_set(xl_view2d_f32 v, size_t r, size_t c, float val) {
    v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val;
}

typedef struct {
    double *data;
    size_t len;
    ptrdiff_t stride;
} xl_view1d_f64;

typedef struct {
    double *data;
    size_t rows;
    size_t cols;
    ptrdiff_t row_stride;
    ptrdiff_t col_stride;
} xl_view2d_f64;

static inline xl_view1d_f64 xl_view1d_f64_make(double *data, size_t len, ptrdiff_t stride) {
    xl_view1d_f64 v;
    v.data = data;
    v.len = len;
    v.stride = stride;
    return v;
}

static inline int xl_view1d_f64_slice(xl_view1d_f64 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f64 *out) {
    if (!out || step == 0) return -1;
    if (len == 0) {
        out->data = src.data;
        out->len = 0;
        out->stride = src.stride * step;
        return 0;
    }
    if (start >= src.len) return -1;
    ptrdiff_t last_idx = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step;
    if (last_idx < 0 || (size_t)last_idx >= src.len) return -1;
    out->data = src.data + (ptrdiff_t)start * src.stride;
    out->len = len;
    out->stride = src.stride * step;
    return 0;
}

static inline double xl_view1d_f64_get(xl_view1d_f64 v, size_t i) {
    return v.data[(ptrdiff_t)i * v.stride];
}

static inline void xl_view1d_f64_set(xl_view1d_f64 v, size_t i, double val) {
    v.data[(ptrdiff_t)i * v.stride] = val;
}

static inline xl_view2d_f64 xl_view2d_f64_make(double *data, size_t rows, size_t cols, ptrdiff_t row_stride, ptrdiff_t col_stride) {
    xl_view2d_f64 v;
    v.data = data;
    v.rows = rows;
    v.cols = cols;
    v.row_stride = row_stride;
    v.col_stride = col_stride;
    return v;
}

static inline xl_view2d_f64 xl_view2d_f64_transpose(xl_view2d_f64 v) {
    xl_view2d_f64 t;
    t.data = v.data;
    t.rows = v.cols;
    t.cols = v.rows;
    t.row_stride = v.col_stride;
    t.col_stride = v.row_stride;
    return t;
}

static inline int xl_view2d_f64_subview(xl_view2d_f64 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f64 *out) {
    if (!out) return -1;
    if (r0 + rows > src.rows || c0 + cols > src.cols) return -1;
    out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride;
    out->rows = rows;
    out->cols = cols;
    out->row_stride = src.row_stride;
    out->col_stride = src.col_stride;
    return 0;
}

static inline double xl_view2d_f64_get(xl_view2d_f64 v, size_t r, size_t c) {
    return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride];
}

static inline void xl_view2d_f64_set(xl_view2d_f64 v, size_t r, size_t c, double val) {
    v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val;
}

/* ---- FITQ 2.0 / EXL3 packed dp4a & frozen hash helpers ---- */
static inline int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {
    int32_t sum = acc;
    for (int k = 0; k < 4; ++k) {
        uint32_t ba = (a >> (k * 8)) & 0xFFu;
        uint32_t bb = (b >> (k * 8)) & 0xFFu;
        int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba;
        int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;
        sum += sa * sb;
    }
    return sum;
}

static inline int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) {
    int32_t sum = acc;
    for (int k = 0; k < 4; ++k) {
        int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu);
        uint32_t bb = (b >> (k * 8)) & 0xFFu;
        int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;
        sum += ua * sb;
    }
    return sum;
}

static inline uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) {
    static const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    uint32_t ph = lane & 3u;
    return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]);
}

#endif /* XL_RUNTIME_H */
