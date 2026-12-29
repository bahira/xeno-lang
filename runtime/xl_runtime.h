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

#if !defined(__wasm__)
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <errno.h>
#if defined(__has_include)
#if __has_include(<sys/random.h>)
#include <sys/random.h>
#define XL_RT_HAVE_GETRANDOM 1
#endif
#endif
#endif
#endif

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
 * Typed inline functions behind a C11 _Generic macro (or C++ overloads): each
 * argument is evaluated exactly once in C11/C++. Integer arguments widen to
 * int64_t (signed) or uint64_t (unsigned) so UINT64_MAX never wraps to 0. */
static inline float xl_clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline double xl_clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline int64_t xl_clamp_i(int64_t x, int64_t lo, int64_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline uint64_t xl_clamp_u64(uint64_t x, uint64_t lo, uint64_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
#ifdef __cplusplus
static inline float xl_clamp(float x, float lo, float hi) { return xl_clamp_f(x, lo, hi); }
static inline double xl_clamp(double x, double lo, double hi) { return xl_clamp_d(x, lo, hi); }
static inline int64_t xl_clamp(signed char x, int64_t lo, int64_t hi) { return xl_clamp_i(x, lo, hi); }
static inline int64_t xl_clamp(short x, int64_t lo, int64_t hi) { return xl_clamp_i(x, lo, hi); }
static inline int64_t xl_clamp(int x, int64_t lo, int64_t hi) { return xl_clamp_i(x, lo, hi); }
static inline int64_t xl_clamp(long x, int64_t lo, int64_t hi) { return xl_clamp_i(x, lo, hi); }
static inline int64_t xl_clamp(long long x, int64_t lo, int64_t hi) { return xl_clamp_i(x, lo, hi); }
static inline uint64_t xl_clamp(unsigned char x, uint64_t lo, uint64_t hi) { return xl_clamp_u64(x, lo, hi); }
static inline uint64_t xl_clamp(unsigned short x, uint64_t lo, uint64_t hi) { return xl_clamp_u64(x, lo, hi); }
static inline uint64_t xl_clamp(unsigned int x, uint64_t lo, uint64_t hi) { return xl_clamp_u64(x, lo, hi); }
static inline uint64_t xl_clamp(unsigned long x, uint64_t lo, uint64_t hi) { return xl_clamp_u64(x, lo, hi); }
static inline uint64_t xl_clamp(unsigned long long x, uint64_t lo, uint64_t hi) { return xl_clamp_u64(x, lo, hi); }
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define xl_clamp(x, lo, hi) _Generic((x), \
    float: xl_clamp_f, double: xl_clamp_d, \
    unsigned char: xl_clamp_u64, \
    unsigned short: xl_clamp_u64, \
    unsigned int: xl_clamp_u64, \
    unsigned long: xl_clamp_u64, \
    unsigned long long: xl_clamp_u64, \
    default: xl_clamp_i)(x, lo, hi)
#else
#define xl_clamp(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))
#endif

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
    float r = (x - n * 0.693145751953125f) - n * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f +
              r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));
    int k = (int)n;
    k = k < -126 ? -126 : (k > 127 ? 127 : k);
    return p * xl_from_bits_f32((uint32_t)(k + 127) << 23);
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

/* Global Freivalds O(n^2) verification audit counters (per translation unit, atomic on GCC/Clang) */
static int64_t xl_freivalds_passed = 0;
static int64_t xl_freivalds_failed = 0;
static int xl_freivalds_last_ok = 1;
static uint64_t xl_freivalds_nonce = 1ULL;

static inline void xl_reset_freivalds_stats(void) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&xl_freivalds_passed, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&xl_freivalds_failed, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&xl_freivalds_last_ok, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&xl_freivalds_nonce, 1ULL, __ATOMIC_RELAXED);
#else
    xl_freivalds_passed = 0;
    xl_freivalds_failed = 0;
    xl_freivalds_last_ok = 1;
    xl_freivalds_nonce = 1ULL;
#endif
}

static inline int64_t xl_get_freivalds_passed(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&xl_freivalds_passed, __ATOMIC_RELAXED);
#else
    return xl_freivalds_passed;
#endif
}
static inline int64_t xl_get_freivalds_failed(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&xl_freivalds_failed, __ATOMIC_RELAXED);
#else
    return xl_freivalds_failed;
#endif
}

static inline uint64_t xl_fv_next_nonce(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_fetch_add(&xl_freivalds_nonce, 1ULL, __ATOMIC_RELAXED);
#else
    return xl_freivalds_nonce++;
#endif
}

/* OS CSPRNG helper (integrity challenge seeding). Never adds WASM imports.
 * Returns 0 on success with *source_out set; returns -1 on __wasm__ or OS entropy failure. */
static inline int xl_fv_os_csprng_u64(uint64_t *out, const char **source_out) {
    if (!out) return -1;
#if defined(__wasm__)
    (void)source_out;
    return -1;
#elif defined(_WIN32)
    typedef LONG (WINAPI *xl_bcrypt_fn_t)(void *, unsigned char *, unsigned long, unsigned long);
    HMODULE hmod = LoadLibraryA("bcrypt.dll");
    if (!hmod) return -1;
    FARPROC sym = GetProcAddress(hmod, "BCryptGenRandom");
    xl_bcrypt_fn_t fn = NULL;
    memcpy(&fn, &sym, sizeof(fn));
    if (!fn) { FreeLibrary(hmod); return -1; }
    unsigned char buf[8];
    /* BCRYPT_USE_SYSTEM_PREFERRED_RNG = 0x00000002 */
    LONG st = fn(NULL, buf, 8u, 2u);
    FreeLibrary(hmod);
    if (st != 0) return -1;
    uint64_t val = 0ULL;
    for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);
    *out = val;
    if (source_out) *source_out = "windows_BCryptGenRandom";
    return 0;
#else
    unsigned char buf[8];
#if defined(__linux__) && defined(XL_RT_HAVE_GETRANDOM)
    size_t got = 0u;
    while (got < 8u) {
        ssize_t rc = getrandom(buf + got, 8u - got, 0u);
        if (rc > 0) { got += (size_t)rc; continue; }
        if (rc < 0 && errno == EINTR) continue;
        break; /* fall back to /dev/urandom */
    }
    if (got == 8u) {
        uint64_t val = 0ULL;
        for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);
        *out = val;
        if (source_out) *source_out = "linux_getrandom";
        return 0;
    }
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(buf, 8u);
    uint64_t val = 0ULL;
    for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);
    *out = val;
    if (source_out) *source_out = "bsd_arc4random_buf";
    return 0;
#endif
    FILE *fp = fopen("/dev/urandom", "rb");
    if (!fp) return -1;
    size_t rd = fread(buf, 1u, 8u, fp);
    fclose(fp);
    if (rd != 8u) return -1;
    uint64_t val = 0ULL;
    for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);
    *out = val;
    if (source_out) *source_out = "posix_dev_urandom";
    return 0;
#endif
}

/* Return fresh 64-bit OS CSPRNG seed; falls back to atomic nonce ONLY on __wasm__ or OS failure. */
static inline uint64_t xl_fv_csprng_u64(void) {
    uint64_t val = 0ULL;
    if (xl_fv_os_csprng_u64(&val, NULL) == 0) return val;
#if defined(__wasm__)
    return xl_fv_next_nonce() * UINT64_C(0x9e3779b97f4a7c15);
#else
    return (xl_fv_next_nonce() * UINT64_C(0x9e3779b97f4a7c15)) ^ (uint64_t)(uintptr_t)&val;
#endif
}

static inline void xl_fv_record_result(int ok) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&xl_freivalds_last_ok, ok, __ATOMIC_RELAXED);
    if (ok) __atomic_fetch_add(&xl_freivalds_passed, 1, __ATOMIC_RELAXED);
    else __atomic_fetch_add(&xl_freivalds_failed, 1, __ATOMIC_RELAXED);
#else
    xl_freivalds_last_ok = ok;
    if (ok) xl_freivalds_passed++;
    else xl_freivalds_failed++;
#endif
}

static inline uint64_t xl_fv_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if defined(__AVX2__)
static inline float xl_rt_hadd_ps_256(__m256 vec) {
    __m128 vlo = _mm256_castps256_ps128(vec);
    __m128 vhi = _mm256_extractf128_ps(vec, 1);
    __m128 vsum = _mm_add_ps(vlo, vhi);
    vsum = _mm_add_ps(vsum, _mm_movehl_ps(vsum, vsum));
    vsum = _mm_add_ss(vsum, _mm_shuffle_ps(vsum, vsum, 1));
    return _mm_cvtss_f32(vsum);
}
static inline double xl_rt_hadd_pd_256(__m256d vec) {
    __m128d vlo = _mm256_castpd256_pd128(vec);
    __m128d vhi = _mm256_extractf128_pd(vec, 1);
    __m128d vsum = _mm_add_pd(vlo, vhi);
    vsum = _mm_add_sd(vsum, _mm_unpackhi_pd(vsum, vsum));
    return _mm_cvtsd_f64(vsum);
}
#endif

/* Verify mat_c[rows_m,cols_n] == mat_a[rows_m,inner_k] * mat_b[inner_k,cols_n] in O(MK + KN + MN).
 * Uses stack storage for cols_n, inner_k <= 512 and malloc fallback beyond 512. */
static inline int xl_freivalds_verify_f32(
    const float *mat_c, const float *mat_a, const float *mat_b,
    int rows_m, int inner_k, int cols_n, int n_probes, float rel_tol
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (rows_m <= 0 || inner_k <= 0 || cols_n <= 0 || n_probes <= 0) return 1;
    if (!mat_c || !mat_a || !mat_b || !(rel_tol >= 0.0f)) {
        xl_fv_record_result(0);
        return 0;
    }
    float rv_stk[512], uv_stk[512];
    float *rv = rv_stk, *uv = uv_stk;
    float *rv_heap = NULL, *uv_heap = NULL;
    if (cols_n > 512) {
        if ((size_t)cols_n > SIZE_MAX / sizeof(float)) { xl_fv_record_result(0); return 0; }
        rv_heap = (float *)malloc((size_t)cols_n * sizeof(float));
        if (!rv_heap) { xl_fv_record_result(0); return 0; }
        rv = rv_heap;
    }
    if (inner_k > 512) {
        if ((size_t)inner_k > SIZE_MAX / sizeof(float)) { free(rv_heap); xl_fv_record_result(0); return 0; }
        uv_heap = (float *)malloc((size_t)inner_k * sizeof(float));
        if (!uv_heap) { free(rv_heap); xl_fv_record_result(0); return 0; }
        uv = uv_heap;
    }
    uint64_t rng = UINT64_C(0x517cc1b727220a95)
                 ^ ((uint64_t)rows_m * UINT64_C(1315423911))
                 ^ ((uint64_t)inner_k * UINT64_C(2654435761))
                 ^ (xl_fv_csprng_u64() * UINT64_C(0x9e3779b97f4a7c15));
    int ok = 1;
    for (int pi = 0; pi < n_probes; pi++) {
        if (pi > 0) rng ^= xl_fv_csprng_u64() * UINT64_C(0x9e3779b97f4a7c15);
        for (int ni = 0; ni < cols_n; ni++) rv[ni] = (xl_fv_splitmix64(&rng) & 1ULL) ? 1.0f : -1.0f;
        for (int ki = 0; ki < inner_k; ki++) {
            const float *bk = mat_b + (size_t)ki * (size_t)cols_n;
            float s = 0.0f;
            int ni = 0;
#if defined(__AVX512F__)
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (; ni <= cols_n - 32; ni += 32) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(bk + ni), _mm512_loadu_ps(rv + ni), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(bk + ni + 16), _mm512_loadu_ps(rv + ni + 16), acc1);
            }
            for (; ni <= cols_n - 16; ni += 16)
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(bk + ni), _mm512_loadu_ps(rv + ni), acc0);
            s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; ni <= cols_n - 16; ni += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(bk + ni), _mm256_loadu_ps(rv + ni), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(bk + ni + 8), _mm256_loadu_ps(rv + ni + 8), acc1);
            }
            for (; ni <= cols_n - 8; ni += 8)
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(bk + ni), _mm256_loadu_ps(rv + ni), acc0);
            s = xl_rt_hadd_ps_256(_mm256_add_ps(acc0, acc1));
#endif
            for (; ni < cols_n; ni++) s += bk[ni] * rv[ni];
            uv[ki] = s;
        }
        double max_d = 0.0, max_ref = 0.0;
        for (int ri = 0; ri < rows_m; ri++) {
            const float *am = mat_a + (size_t)ri * (size_t)inner_k;
            const float *cm = mat_c + (size_t)ri * (size_t)cols_n;
            float sv = 0.0f, sw = 0.0f;
            int ki = 0, ni = 0;
#if defined(__AVX512F__)
            __m512 av0 = _mm512_setzero_ps(), av1 = _mm512_setzero_ps();
            for (; ki <= inner_k - 32; ki += 32) {
                av0 = _mm512_fmadd_ps(_mm512_loadu_ps(am + ki), _mm512_loadu_ps(uv + ki), av0);
                av1 = _mm512_fmadd_ps(_mm512_loadu_ps(am + ki + 16), _mm512_loadu_ps(uv + ki + 16), av1);
            }
            for (; ki <= inner_k - 16; ki += 16)
                av0 = _mm512_fmadd_ps(_mm512_loadu_ps(am + ki), _mm512_loadu_ps(uv + ki), av0);
            sv = _mm512_reduce_add_ps(_mm512_add_ps(av0, av1));
            __m512 aw0 = _mm512_setzero_ps(), aw1 = _mm512_setzero_ps();
            for (; ni <= cols_n - 32; ni += 32) {
                aw0 = _mm512_fmadd_ps(_mm512_loadu_ps(cm + ni), _mm512_loadu_ps(rv + ni), aw0);
                aw1 = _mm512_fmadd_ps(_mm512_loadu_ps(cm + ni + 16), _mm512_loadu_ps(rv + ni + 16), aw1);
            }
            for (; ni <= cols_n - 16; ni += 16)
                aw0 = _mm512_fmadd_ps(_mm512_loadu_ps(cm + ni), _mm512_loadu_ps(rv + ni), aw0);
            sw = _mm512_reduce_add_ps(_mm512_add_ps(aw0, aw1));
#elif defined(__AVX2__) && defined(__FMA__)
            __m256 av0 = _mm256_setzero_ps(), av1 = _mm256_setzero_ps();
            for (; ki <= inner_k - 16; ki += 16) {
                av0 = _mm256_fmadd_ps(_mm256_loadu_ps(am + ki), _mm256_loadu_ps(uv + ki), av0);
                av1 = _mm256_fmadd_ps(_mm256_loadu_ps(am + ki + 8), _mm256_loadu_ps(uv + ki + 8), av1);
            }
            for (; ki <= inner_k - 8; ki += 8)
                av0 = _mm256_fmadd_ps(_mm256_loadu_ps(am + ki), _mm256_loadu_ps(uv + ki), av0);
            sv = xl_rt_hadd_ps_256(_mm256_add_ps(av0, av1));
            __m256 aw0 = _mm256_setzero_ps(), aw1 = _mm256_setzero_ps();
            for (; ni <= cols_n - 16; ni += 16) {
                aw0 = _mm256_fmadd_ps(_mm256_loadu_ps(cm + ni), _mm256_loadu_ps(rv + ni), aw0);
                aw1 = _mm256_fmadd_ps(_mm256_loadu_ps(cm + ni + 8), _mm256_loadu_ps(rv + ni + 8), aw1);
            }
            for (; ni <= cols_n - 8; ni += 8)
                aw0 = _mm256_fmadd_ps(_mm256_loadu_ps(cm + ni), _mm256_loadu_ps(rv + ni), aw0);
            sw = xl_rt_hadd_ps_256(_mm256_add_ps(aw0, aw1));
#endif
            for (; ki < inner_k; ki++) sv += am[ki] * uv[ki];
            for (; ni < cols_n; ni++) sw += cm[ni] * rv[ni];
            if (!isfinite(sv) || !isfinite(sw)) { ok = 0; goto fv_done; }
            double diff = fabs((double)sv - (double)sw);
            double rf = fabs((double)sw);
            if (diff > max_d) max_d = diff;
            if (rf > max_ref) max_ref = rf;
        }
        if (!(max_d / (max_ref + 1e-6) <= (double)rel_tol)) { ok = 0; break; }
    }
fv_done:
    free(rv_heap);
    free(uv_heap);
    xl_fv_record_result(ok);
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
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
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
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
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
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    XL_EFT_VOL double p = a * b;
    XL_EFT_VOL double pe = fma(a, b, -p);
    xl_kulisch_add_f64(sum, comp, p);
    *comp += pe;
}
static inline void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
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
    if (r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1;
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
    if (r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1;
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

/* ============================================================================
 * XL v2.0 Runtime Bounds Check & Clean-Room Algebraic Jewels (MIT)
 * ============================================================================ */

static inline size_t xl_bounds_check(size_t idx, size_t bound, const char *loc) {
    if (idx >= bound) {
        fprintf(stderr, "xl: bounds check failed at %s: index %zu >= %zu\n",
                loc ? loc : "?", idx, bound);
        abort();
    }
    return idx;
}

static inline uint64_t xl_bits_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}
static inline double xl_from_bits_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, 8);
    return x;
}

/* Portable 64x64 -> 128 multiply */
static inline void xl_mul64_to_128(uint64_t a, uint64_t b, uint64_t *hi_out, uint64_t *lo_out) {
#if defined(__SIZEOF_INT128__)
    __uint128_t p = (__uint128_t)a * (__uint128_t)b;
    *lo_out = (uint64_t)p;
    *hi_out = (uint64_t)(p >> 64);
#else
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo_out = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi_out = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

/* ---- Mersenne-61 finite field F_{2^61 - 1} ---- */
#define XL_MERSENNE61 ((1ULL << 61) - 1ULL)

static inline uint64_t xl_add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return s >= XL_MERSENNE61 ? s - XL_MERSENNE61 : s;
}

static inline uint64_t xl_sub_m61(uint64_t a, uint64_t b) {
    return a >= b ? a - b : a + XL_MERSENNE61 - b;
}

static inline uint64_t xl_mul_m61(uint64_t a, uint64_t b) {
    uint64_t hi = 0, lo = 0;
    xl_mul64_to_128(a, b, &hi, &lo);
    uint64_t p_lo = lo & XL_MERSENNE61;
    uint64_t p_hi = (hi << 3) | (lo >> 61);
    uint64_t s = p_lo + p_hi;
    if (s >= XL_MERSENNE61) s -= XL_MERSENNE61;
    if (s >= XL_MERSENNE61) s -= XL_MERSENNE61;
    return s;
}

static inline uint64_t xl_i64_to_m61(int64_t v) {
    if (v >= 0) {
        return (uint64_t)v % XL_MERSENNE61;
    }
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t r = mag % XL_MERSENNE61;
    return r == 0ULL ? 0ULL : (XL_MERSENNE61 - r);
}

static inline uint64_t xl_bf16_to_m61(uint16_t bits) {
    return xl_i64_to_m61((int64_t)bits);
}

static inline uint64_t xl_rand_m61(uint64_t *rng) {
    uint64_t v = xl_fv_splitmix64(rng) & XL_MERSENNE61;
    if (v == XL_MERSENNE61) v = 0ULL;
    return v;
}

/* Exact Freivalds verification over F_{2^61-1}: C[m,n] == A[m,k] * B[k,n] in O(mk + kn + mn).
 * Stack buffer up to 512, malloc fallback beyond 512. Returns 1 on pass, 0 on mismatch/OOM. */
static inline int xl_freivalds_matmul_m61(
    const int64_t *mat_c, const int64_t *mat_a, const int64_t *mat_b,
    size_t m, size_t k, size_t n, uint64_t seed
) {
    if (m == 0 || k == 0 || n == 0) return 1;
    if (!mat_c || !mat_a || !mat_b) { xl_fv_record_result(0); return 0; }
    uint64_t r_stk[512], u_stk[512];
    uint64_t *r = r_stk, *u = u_stk;
    uint64_t *r_heap = NULL, *u_heap = NULL;
    if (n > 512) {
        if (n > SIZE_MAX / sizeof(uint64_t)) { xl_fv_record_result(0); return 0; }
        r_heap = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (!r_heap) { xl_fv_record_result(0); return 0; }
        r = r_heap;
    }
    if (k > 512) {
        if (k > SIZE_MAX / sizeof(uint64_t)) { free(r_heap); xl_fv_record_result(0); return 0; }
        u_heap = (uint64_t *)malloc(k * sizeof(uint64_t));
        if (!u_heap) { free(r_heap); xl_fv_record_result(0); return 0; }
        u = u_heap;
    }
    uint64_t rng = seed ? seed : (
        0x9e3779b97f4a7c15ULL
        ^ ((uint64_t)m * 1315423911ULL)
        ^ ((uint64_t)k * 2654435761ULL)
        ^ ((uint64_t)n * 2246822519ULL)
        ^ (xl_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL)
    );
    int ok = 1;
    for (int probe = 0; probe < 2 && ok; ++probe) {
        if (seed == 0ULL && probe > 0) rng ^= xl_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL;
        for (size_t j = 0; j < n; ++j) r[j] = xl_rand_m61(&rng);
        for (size_t t = 0; t < k; ++t) {
            const int64_t *bt = mat_b + t * n;
            uint64_t acc = 0ULL;
            for (size_t j = 0; j < n; ++j) {
                acc = xl_add_m61(acc, xl_mul_m61(xl_i64_to_m61(bt[j]), r[j]));
            }
            u[t] = acc;
        }
        for (size_t i = 0; i < m; ++i) {
            const int64_t *ai = mat_a + i * k;
            const int64_t *ci = mat_c + i * n;
            uint64_t lhs = 0ULL, rhs = 0ULL;
            for (size_t t = 0; t < k; ++t) {
                lhs = xl_add_m61(lhs, xl_mul_m61(xl_i64_to_m61(ai[t]), u[t]));
            }
            for (size_t j = 0; j < n; ++j) {
                rhs = xl_add_m61(rhs, xl_mul_m61(xl_i64_to_m61(ci[j]), r[j]));
            }
            if (lhs != rhs) { ok = 0; break; }
        }
    }
    free(r_heap);
    free(u_heap);
    xl_fv_record_result(ok);
    return ok;
}

/* Exact Freivalds verification over F_{2^61-1}: y[m] == A[m,n] * x[n] in O(mn). */
static inline int xl_freivalds_matvec_m61(
    const int64_t *y, const int64_t *mat_a, const int64_t *x,
    size_t m, size_t n, uint64_t seed
) {
    if (m == 0 || n == 0) return 1;
    if (!y || !mat_a || !x) { xl_fv_record_result(0); return 0; }
    uint64_t r_stk[512];
    uint64_t *r = r_stk, *r_heap = NULL;
    if (m > 512) {
        if (m > SIZE_MAX / sizeof(uint64_t)) { xl_fv_record_result(0); return 0; }
        r_heap = (uint64_t *)malloc(m * sizeof(uint64_t));
        if (!r_heap) { xl_fv_record_result(0); return 0; }
        r = r_heap;
    }
    uint64_t rng = seed ? seed : (
        0x517cc1b727220a95ULL
        ^ ((uint64_t)m * 1315423911ULL)
        ^ ((uint64_t)n * 2654435761ULL)
        ^ (xl_fv_csprng_u64() * 0x94d049bb133111ebULL)
    );
    int ok = 1;
    for (int probe = 0; probe < 2 && ok; ++probe) {
        if (seed == 0ULL && probe > 0) rng ^= xl_fv_csprng_u64() * 0x94d049bb133111ebULL;
        uint64_t ry = 0ULL;
        for (size_t i = 0; i < m; ++i) {
            r[i] = xl_rand_m61(&rng);
            ry = xl_add_m61(ry, xl_mul_m61(r[i], xl_i64_to_m61(y[i])));
        }
        uint64_t rAx = 0ULL;
        for (size_t j = 0; j < n; ++j) {
            uint64_t col = 0ULL;
            for (size_t i = 0; i < m; ++i) {
                col = xl_add_m61(col, xl_mul_m61(r[i], xl_i64_to_m61(mat_a[i * n + j])));
            }
            rAx = xl_add_m61(rAx, xl_mul_m61(col, xl_i64_to_m61(x[j])));
        }
        if (ry != rAx) ok = 0;
    }
    free(r_heap);
    xl_fv_record_result(ok);
    return ok;
}

/* Exact dyadic BF16 -> F_{2^61-1} homomorphism (since 2^61 == 1 mod M61: 1.0 -> 1, 2.0 -> 2, 0.5 -> 2^60). */
static inline uint64_t xl_bf16_dyadic_to_m61(uint16_t bits) {
    uint64_t sign = (uint64_t)(bits >> 15);
    int exp = (int)((bits >> 7) & 0xFFu);
    uint64_t frac = (uint64_t)(bits & 0x7Fu);
    if (exp == 0xFF) return 0ULL;
    uint64_t mant;
    int e;
    if (exp == 0) {
        if (frac == 0ULL) return 0ULL;
        mant = frac;
        e = -133;
    } else {
        mant = 128ULL + frac;
        e = exp - 134;
    }
    int emod = ((e % 61) + 61) % 61;
    uint64_t v = xl_mul_m61(mant, 1ULL << (unsigned)emod);
    if (sign && v != 0ULL) return XL_MERSENNE61 - v;
    return v;
}

/* Exact Freivalds verification for BF16 dyadic matvec y_m61[rows] == W_bf16[rows,cols] * x_bf16[cols] mod M61. */
static inline int xl_freivalds_bf16_matvec_m61(
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed
) {
    if (rows == 0 || cols == 0) return 1;
    if (!W_bf16 || !x_bf16 || !y_m61) { xl_fv_record_result(0); return 0; }
    uint64_t r_stk[512];
    uint64_t *r = r_stk, *r_heap = NULL;
    if (rows > 512) {
        if (rows > SIZE_MAX / sizeof(uint64_t)) { xl_fv_record_result(0); return 0; }
        r_heap = (uint64_t *)malloc(rows * sizeof(uint64_t));
        if (!r_heap) { xl_fv_record_result(0); return 0; }
        r = r_heap;
    }
    uint64_t rng = seed ? seed : (
        0x728f2f5c31e9a4d7ULL
        ^ ((uint64_t)rows * 1315423911ULL)
        ^ ((uint64_t)cols * 2654435761ULL)
        ^ (xl_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL)
    );
    int ok = 1;
    for (int probe = 0; probe < 2 && ok; ++probe) {
        if (seed == 0ULL && probe > 0) rng ^= xl_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL;
        uint64_t ry = 0ULL;
        for (size_t i = 0; i < rows; ++i) {
            r[i] = xl_rand_m61(&rng);
            ry = xl_add_m61(ry, xl_mul_m61(r[i], y_m61[i] % XL_MERSENNE61));
        }
        uint64_t rWx = 0ULL;
        for (size_t j = 0; j < cols; ++j) {
            uint64_t col = 0ULL;
            for (size_t i = 0; i < rows; ++i) {
                col = xl_add_m61(col, xl_mul_m61(r[i], xl_bf16_dyadic_to_m61(W_bf16[i * cols + j])));
            }
            rWx = xl_add_m61(rWx, xl_mul_m61(col, xl_bf16_dyadic_to_m61(x_bf16[j])));
        }
        if (ry != rWx) ok = 0;
    }
    free(r_heap);
    xl_fv_record_result(ok);
    return ok;
}

/* Exact O(nx + nw) Freivalds verification for valid 1D conv y[t] == sum_{k=0..nw-1} x[t+k]*w[k] mod M61. */
static inline int xl_freivalds_conv1d_m61(
    const int64_t *x, size_t nx, const int64_t *w, size_t nw,
    const int64_t *y, uint64_t seed
) {
    if (nw == 0) return 1;
    if (!x || !w || !y || nx < nw) { xl_fv_record_result(0); return 0; }
    size_t ny = nx - nw + 1;
    uint64_t rng = seed ? seed : (
        0x3c6ef372fe94f82aULL
        ^ ((uint64_t)nx * 1315423911ULL)
        ^ ((uint64_t)nw * 2654435761ULL)
        ^ (xl_fv_csprng_u64() * 0x9e3779b97f4a7c15ULL)
    );
    int ok = 1;
    for (int probe = 0; probe < 2 && ok; ++probe) {
        if (seed == 0ULL && probe > 0) rng ^= xl_fv_csprng_u64() * 0x9e3779b97f4a7c15ULL;
        uint64_t r = xl_rand_m61(&rng);
        if (r == 0ULL) r = 1ULL;
        uint64_t rpow = 1ULL;
        uint64_t py = 0ULL;
        for (size_t t = 0; t < ny; ++t) {
            py = xl_add_m61(py, xl_mul_m61(xl_i64_to_m61(y[t]), rpow));
            rpow = xl_mul_m61(rpow, r);
        }
        uint64_t r_ny = rpow;
        uint64_t s = 0ULL;
        uint64_t pxw = 0ULL;
        for (size_t i = 0; i < nx; ++i) {
            s = xl_mul_m61(s, r);
            if (i < nw) s = xl_add_m61(s, xl_i64_to_m61(w[i]));
            if (i >= ny) {
                uint64_t drop = xl_mul_m61(xl_i64_to_m61(w[i - ny]), r_ny);
                s = xl_sub_m61(s, drop);
            }
            pxw = xl_add_m61(pxw, xl_mul_m61(xl_i64_to_m61(x[i]), s));
        }
        if (py != pxw) ok = 0;
    }
    xl_fv_record_result(ok);
    return ok;
}

/* Exact O((nq+nk)*dim + nq*nk) Freivalds verification for squared L2 matrix D[i,j] == ||Q[i]-K[j]||^2 mod M61. */
static inline int xl_freivalds_dist2_m61(
    const int64_t *q_mat, const int64_t *k_mat, const int64_t *d_mat,
    size_t nq, size_t nk, size_t dim, uint64_t seed
) {
    if (nq == 0 || nk == 0 || dim == 0) return 1;
    if (!q_mat || !k_mat || !d_mat) { xl_fv_record_result(0); return 0; }
    uint64_t u_stk[512];
    uint64_t *u = u_stk, *u_heap = NULL;
    if (dim > 512) {
        if (dim > SIZE_MAX / sizeof(uint64_t)) { xl_fv_record_result(0); return 0; }
        u_heap = (uint64_t *)malloc(dim * sizeof(uint64_t));
        if (!u_heap) { xl_fv_record_result(0); return 0; }
        u = u_heap;
    }
    uint64_t rng = seed ? seed : (
        0xa54ff53a5f1d36f1ULL
        ^ ((uint64_t)nq * 1315423911ULL)
        ^ ((uint64_t)nk * 2654435761ULL)
        ^ ((uint64_t)dim * 2246822519ULL)
        ^ (xl_fv_csprng_u64() * 0x94d049bb133111ebULL)
    );
    int ok = 1;
    for (int probe = 0; probe < 2 && ok; ++probe) {
        if (seed == 0ULL && probe > 0) rng ^= xl_fv_csprng_u64() * 0x94d049bb133111ebULL;
        uint64_t probe_seed = xl_fv_splitmix64(&rng);
        uint64_t r1 = probe_seed;
        uint64_t sum_r = 0ULL, s_knorm = 0ULL;
        for (size_t d = 0; d < dim; ++d) u[d] = 0ULL;
        for (size_t j = 0; j < nk; ++j) {
            uint64_t rj = xl_rand_m61(&r1);
            sum_r = xl_add_m61(sum_r, rj);
            const int64_t *kj = k_mat + j * dim;
            uint64_t kn = 0ULL;
            for (size_t d = 0; d < dim; ++d) {
                uint64_t kv = xl_i64_to_m61(kj[d]);
                kn = xl_add_m61(kn, xl_mul_m61(kv, kv));
                u[d] = xl_add_m61(u[d], xl_mul_m61(rj, kv));
            }
            s_knorm = xl_add_m61(s_knorm, xl_mul_m61(rj, kn));
        }
        for (size_t i = 0; i < nq; ++i) {
            uint64_t r2 = probe_seed;
            const int64_t *qi = q_mat + i * dim;
            const int64_t *di = d_mat + i * nk;
            uint64_t qn = 0ULL, qu = 0ULL;
            for (size_t d = 0; d < dim; ++d) {
                uint64_t qv = xl_i64_to_m61(qi[d]);
                qn = xl_add_m61(qn, xl_mul_m61(qv, qv));
                qu = xl_add_m61(qu, xl_mul_m61(qv, u[d]));
            }
            uint64_t rhs = xl_add_m61(xl_mul_m61(qn, sum_r), s_knorm);
            rhs = xl_sub_m61(rhs, xl_add_m61(qu, qu));
            uint64_t lhs = 0ULL;
            for (size_t j = 0; j < nk; ++j) {
                uint64_t rj = xl_rand_m61(&r2);
                lhs = xl_add_m61(lhs, xl_mul_m61(xl_i64_to_m61(di[j]), rj));
            }
            if (lhs != rhs) { ok = 0; break; }
        }
    }
    free(u_heap);
    xl_fv_record_result(ok);
    return ok;
}

/* ---- Part 2: Sign-safe error bounds & exact box dot-product bounds (0 false negatives) ---- */
static inline double xl_up_signsafe(double x, double eta_rel, double delta_abs) {
    return x + fabs(x) * eta_rel + delta_abs;
}

static inline double xl_down_signsafe(double x, double eta_rel, double delta_abs) {
    return x - fabs(x) * eta_rel - delta_abs;
}

static inline double xl_box_dot_ub(const float *q, const float *lo_box, const float *hi_box, size_t dim) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!q || !lo_box || !hi_box || dim == 0) return 0.0;
    double hi = 0.0, abs_sum = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    {
        const size_t n8 = dim & ~(size_t)7;
        __m512d vhi = _mm512_setzero_pd(), vabs = _mm512_setzero_pd();
        const __m512d vzero = _mm512_setzero_pd();
        const __m512i vsign = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
        for (; i < n8; i += 8) {
            __m512d vq = _mm512_cvtps_pd(_mm256_loadu_ps(q + i));
            __m512d vlo = _mm512_cvtps_pd(_mm256_loadu_ps(lo_box + i));
            __m512d vhb = _mm512_cvtps_pd(_mm256_loadu_ps(hi_box + i));
            __mmask8 mge = _mm512_cmp_pd_mask(vq, vzero, _CMP_GE_OQ);
            __m512d vb = _mm512_mask_mov_pd(vlo, mge, vhb);
            __m512d vt = _mm512_mul_pd(vq, vb);
            vhi = _mm512_add_pd(vhi, vt);
            vabs = _mm512_add_pd(vabs, _mm512_castsi512_pd(_mm512_andnot_si512(vsign, _mm512_castpd_si512(vt))));
        }
        hi = _mm512_reduce_add_pd(vhi);
        abs_sum = _mm512_reduce_add_pd(vabs);
    }
#elif defined(__AVX2__)
    {
        const size_t n4 = dim & ~(size_t)3;
        __m256d vhi = _mm256_setzero_pd(), vabs = _mm256_setzero_pd();
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vsign = _mm256_set1_pd(-0.0);
        for (; i < n4; i += 4) {
            __m256d vq = _mm256_cvtps_pd(_mm_loadu_ps(q + i));
            __m256d vlo = _mm256_cvtps_pd(_mm_loadu_ps(lo_box + i));
            __m256d vhb = _mm256_cvtps_pd(_mm_loadu_ps(hi_box + i));
            __m256d mge = _mm256_cmp_pd(vq, vzero, _CMP_GE_OQ);
            __m256d vb = _mm256_blendv_pd(vlo, vhb, mge);
            __m256d vt = _mm256_mul_pd(vq, vb);
            vhi = _mm256_add_pd(vhi, vt);
            vabs = _mm256_add_pd(vabs, _mm256_andnot_pd(vsign, vt));
        }
        hi = xl_rt_hadd_pd_256(vhi);
        abs_sum = xl_rt_hadd_pd_256(vabs);
    }
#endif
    for (; i < dim; ++i) {
        double qi = (double)q[i];
        double t = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i];
        hi += t;
        abs_sum += fabs(t);
    }
    double eta = (double)(dim + 2) * 4.440892098500626e-16;
    return hi + abs_sum * eta;
}

static inline double xl_box_abs_lb(const float *q, const float *lo_box, const float *hi_box, size_t dim) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!q || !lo_box || !hi_box || dim == 0) return 0.0;
    double lo = 0.0, hi = 0.0, abs_lo = 0.0, abs_hi = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    {
        const size_t n8 = dim & ~(size_t)7;
        __m512d vlo_acc = _mm512_setzero_pd(), vhi_acc = _mm512_setzero_pd();
        __m512d vabs_lo = _mm512_setzero_pd(), vabs_hi = _mm512_setzero_pd();
        const __m512d vzero = _mm512_setzero_pd();
        const __m512i vsign = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
        for (; i < n8; i += 8) {
            __m512d vq = _mm512_cvtps_pd(_mm256_loadu_ps(q + i));
            __m512d vlo = _mm512_cvtps_pd(_mm256_loadu_ps(lo_box + i));
            __m512d vhb = _mm512_cvtps_pd(_mm256_loadu_ps(hi_box + i));
            __mmask8 mge = _mm512_cmp_pd_mask(vq, vzero, _CMP_GE_OQ);
            __m512d vt_lo = _mm512_mul_pd(vq, _mm512_mask_mov_pd(vhb, mge, vlo));
            __m512d vt_hi = _mm512_mul_pd(vq, _mm512_mask_mov_pd(vlo, mge, vhb));
            vlo_acc = _mm512_add_pd(vlo_acc, vt_lo);
            vhi_acc = _mm512_add_pd(vhi_acc, vt_hi);
            vabs_lo = _mm512_add_pd(vabs_lo, _mm512_castsi512_pd(_mm512_andnot_si512(vsign, _mm512_castpd_si512(vt_lo))));
            vabs_hi = _mm512_add_pd(vabs_hi, _mm512_castsi512_pd(_mm512_andnot_si512(vsign, _mm512_castpd_si512(vt_hi))));
        }
        lo = _mm512_reduce_add_pd(vlo_acc);
        hi = _mm512_reduce_add_pd(vhi_acc);
        abs_lo = _mm512_reduce_add_pd(vabs_lo);
        abs_hi = _mm512_reduce_add_pd(vabs_hi);
    }
#elif defined(__AVX2__)
    {
        const size_t n4 = dim & ~(size_t)3;
        __m256d vlo_acc = _mm256_setzero_pd(), vhi_acc = _mm256_setzero_pd();
        __m256d vabs_lo = _mm256_setzero_pd(), vabs_hi = _mm256_setzero_pd();
        const __m256d vzero = _mm256_setzero_pd();
        const __m256d vsign = _mm256_set1_pd(-0.0);
        for (; i < n4; i += 4) {
            __m256d vq = _mm256_cvtps_pd(_mm_loadu_ps(q + i));
            __m256d vlo = _mm256_cvtps_pd(_mm_loadu_ps(lo_box + i));
            __m256d vhb = _mm256_cvtps_pd(_mm_loadu_ps(hi_box + i));
            __m256d mge = _mm256_cmp_pd(vq, vzero, _CMP_GE_OQ);
            __m256d vt_lo = _mm256_mul_pd(vq, _mm256_blendv_pd(vhb, vlo, mge));
            __m256d vt_hi = _mm256_mul_pd(vq, _mm256_blendv_pd(vlo, vhb, mge));
            vlo_acc = _mm256_add_pd(vlo_acc, vt_lo);
            vhi_acc = _mm256_add_pd(vhi_acc, vt_hi);
            vabs_lo = _mm256_add_pd(vabs_lo, _mm256_andnot_pd(vsign, vt_lo));
            vabs_hi = _mm256_add_pd(vabs_hi, _mm256_andnot_pd(vsign, vt_hi));
        }
        lo = xl_rt_hadd_pd_256(vlo_acc);
        hi = xl_rt_hadd_pd_256(vhi_acc);
        abs_lo = xl_rt_hadd_pd_256(vabs_lo);
        abs_hi = xl_rt_hadd_pd_256(vabs_hi);
    }
#endif
    for (; i < dim; ++i) {
        double qi = (double)q[i];
        double t_lo = qi >= 0.0 ? qi * (double)lo_box[i] : qi * (double)hi_box[i];
        double t_hi = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i];
        lo += t_lo;
        hi += t_hi;
        abs_lo += fabs(t_lo);
        abs_hi += fabs(t_hi);
    }
    double eta = (double)(dim + 2) * 4.440892098500626e-16;
    double lb = lo - abs_lo * eta;
    double ub = hi + abs_hi * eta;
    if (lb <= 0.0 && ub >= 0.0) return 0.0;
    return lb > 0.0 ? lb : -ub;
}

/* ---- Exact Kulisch-92 superaccumulator (92 x 48-bit = 4416 bits, zero malloc, 0 ULP f64) ---- */
#define XL_K92_LIMBS 92
#define XL_K92_BIAS  2160 /* 45 * 48: covers [-2160, +2256), f64*f64 spans [-2148, +2048) */
#define XL_K_MASK48  ((1ULL << 48) - 1ULL)

typedef struct {
    uint64_t pos[XL_K92_LIMBS];
    uint64_t neg[XL_K92_LIMBS];
    int has_nan;
    int pos_inf;
    int neg_inf;
} xl_k92_acc;

static inline void xl_k92_init(xl_k92_acc *acc) {
    memset(acc, 0, sizeof *acc);
}

static inline void xl_k_add_u128_at(uint64_t *limbs, size_t nlimbs, uint64_t hi, uint64_t lo, int pos) {
    size_t idx = (size_t)(pos / 48);
    unsigned off = (unsigned)(pos % 48);
    uint64_t v0 = lo & XL_K_MASK48;
    uint64_t v1 = (lo >> 48) | ((hi & 0xFFFFFFFFULL) << 16);
    uint64_t v2 = hi >> 32;
    uint64_t add[4];
    if (off == 0u) {
        add[0] = v0;
        add[1] = v1;
        add[2] = v2;
        add[3] = 0ULL;
    } else {
        add[0] = (v0 << off) & XL_K_MASK48;
        add[1] = ((v1 << off) | (v0 >> (48u - off))) & XL_K_MASK48;
        add[2] = ((v2 << off) | (v1 >> (48u - off))) & XL_K_MASK48;
        add[3] = v2 >> (48u - off);
    }
    uint64_t carry = 0ULL;
    for (int j = 0; j < 4 && idx + (size_t)j < nlimbs; ++j) {
        uint64_t s = limbs[idx + (size_t)j] + add[j] + carry;
        limbs[idx + (size_t)j] = s & XL_K_MASK48;
        carry = s >> 48;
    }
    for (size_t j = idx + 4; carry && j < nlimbs; ++j) {
        uint64_t s = limbs[j] + carry;
        limbs[j] = s & XL_K_MASK48;
        carry = s >> 48;
    }
}

static inline uint32_t xl_k_limb_bit(const uint64_t *limbs, int i) {
    if (i < 0) return 0u;
    return (uint32_t)((limbs[i / 48] >> (unsigned)(i % 48)) & 1ULL);
}

static inline int xl_k_limbs_cmp(const uint64_t *a, const uint64_t *b, size_t n) {
    for (size_t j = n; j-- > 0; ) {
        if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1;
    }
    return 0;
}

static inline void xl_k_limbs_sub(uint64_t *dst, const uint64_t *a, const uint64_t *b, size_t n) {
    uint64_t borrow = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t bi = b[i] + borrow;
        if (a[i] >= bi) {
            dst[i] = a[i] - bi;
            borrow = 0ULL;
        } else {
            dst[i] = (a[i] + (1ULL << 48)) - bi;
            borrow = 1ULL;
        }
    }
}

static inline int xl_k_limbs_msb(const uint64_t *mag, size_t n) {
    for (size_t j = n; j-- > 0; ) {
        if (mag[j] != 0ULL) {
            int b = 47;
            while (b > 0 && ((mag[j] >> (unsigned)b) & 1ULL) == 0ULL) --b;
            return (int)(j * 48) + b;
        }
    }
    return -1;
}

static inline int xl_k_limbs_sticky(const uint64_t *mag, int top_exclusive) {
    if (top_exclusive <= 0) return 0;
    int full = top_exclusive / 48;
    int rem = top_exclusive % 48;
    for (int i = 0; i < full; ++i) {
        if (mag[i] != 0ULL) return 1;
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << (unsigned)rem) - 1ULL;
        if ((mag[full] & mask) != 0ULL) return 1;
    }
    return 0;
}

static inline void xl_k92_add_prod(xl_k92_acc *acc, double a, double b) {
    uint64_t ua = xl_bits_f64(a);
    uint64_t ub = xl_bits_f64(b);
    uint64_t ea = (ua >> 52) & 0x7FFULL;
    uint64_t eb = (ub >> 52) & 0x7FFULL;
    uint64_t fa = ua & 0x000FFFFFFFFFFFFFULL;
    uint64_t fb = ub & 0x000FFFFFFFFFFFFFULL;
    uint64_t sgn = (ua ^ ub) >> 63;

    int a_nan = (ea == 0x7FFULL && fa != 0ULL);
    int b_nan = (eb == 0x7FFULL && fb != 0ULL);
    int a_inf = (ea == 0x7FFULL && fa == 0ULL);
    int b_inf = (eb == 0x7FFULL && fb == 0ULL);
    int a_zero = (ea == 0ULL && fa == 0ULL);
    int b_zero = (eb == 0ULL && fb == 0ULL);

    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        acc->has_nan = 1;
        return;
    }
    if (a_inf || b_inf) {
        if (sgn) acc->neg_inf = 1;
        else acc->pos_inf = 1;
        return;
    }
    if (a_zero || b_zero) return;

    uint64_t ma = (ea == 0ULL) ? fa : ((1ULL << 52) | fa);
    uint64_t mb = (eb == 0ULL) ? fb : ((1ULL << 52) | fb);
    int pa = (ea == 0ULL) ? -1074 : ((int)ea - 1075);
    int pb = (eb == 0ULL) ? -1074 : ((int)eb - 1075);
    uint64_t hi = 0ULL, lo = 0ULL;
    xl_mul64_to_128(ma, mb, &hi, &lo);
    int pos = pa + pb + XL_K92_BIAS;
    xl_k_add_u128_at(sgn ? acc->neg : acc->pos, XL_K92_LIMBS, hi, lo, pos);
}

static inline double xl_k_round_to_f64(const uint64_t *pos_limbs, const uint64_t *neg_limbs, size_t nlimbs, int bias) {
    int cmp = xl_k_limbs_cmp(pos_limbs, neg_limbs, nlimbs);
    if (cmp == 0) return 0.0;
    uint64_t mag[XL_K92_LIMBS];
    uint64_t sbit = 0ULL;
    if (cmp > 0) {
        xl_k_limbs_sub(mag, pos_limbs, neg_limbs, nlimbs);
    } else {
        xl_k_limbs_sub(mag, neg_limbs, pos_limbs, nlimbs);
        sbit = 1ULL << 63;
    }
    int msb_bit = xl_k_limbs_msb(mag, nlimbs);
    if (msb_bit < 0) return 0.0;
    int exp_val = msb_bit - bias;
    if (exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit);
    if (exp_val >= -1022) {
        uint64_t mant = 0ULL;
        for (int k = 0; k < 53; ++k) {
            mant = (mant << 1) | (uint64_t)xl_k_limb_bit(mag, msb_bit - k);
        }
        uint32_t guard = xl_k_limb_bit(mag, msb_bit - 53);
        int sticky = xl_k_limbs_sticky(mag, msb_bit - 53);
        if (guard && (sticky || (mant & 1ULL))) ++mant;
        if (mant == (1ULL << 53)) {
            mant = 1ULL << 52;
            ++exp_val;
            if (exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit);
        }
        return xl_from_bits_f64(sbit | ((uint64_t)(exp_val + 1023) << 52) | (mant & 0x000FFFFFFFFFFFFFULL));
    }
    /* Subnormal: LSB is 2^-1074 at bit (bias - 1074) */
    int lsb = bias - 1074;
    if (msb_bit < lsb - 1) return xl_from_bits_f64(sbit);
    uint64_t frac = 0ULL;
    for (int i = lsb + 51; i >= lsb; --i) {
        frac = (frac << 1) | (uint64_t)xl_k_limb_bit(mag, i);
    }
    uint32_t guard = xl_k_limb_bit(mag, lsb - 1);
    int sticky = xl_k_limbs_sticky(mag, lsb - 1);
    if (guard && (sticky || (frac & 1ULL))) ++frac;
    return xl_from_bits_f64(sbit | frac);
}

static inline double xl_k92_to_double(const xl_k92_acc *acc) {
    if (acc->has_nan || (acc->pos_inf && acc->neg_inf)) return (double)NAN;
    if (acc->pos_inf) return (double)INFINITY;
    if (acc->neg_inf) return -(double)INFINITY;
    return xl_k_round_to_f64(acc->pos, acc->neg, XL_K92_LIMBS, XL_K92_BIAS);
}

static inline double xl_kulisch92_dot_f64(const double *a, const double *b, size_t n) {
    xl_k92_acc acc;
    xl_k92_init(&acc);
    for (size_t i = 0; i < n; ++i) {
        xl_k92_add_prod(&acc, a[i], b[i]);
    }
    return xl_k92_to_double(&acc);
}

/* ---- Exact Kulisch-32 superaccumulator (16 x 48-bit = 768 bits, zero malloc, 0 ULP f32) ---- */
#define XL_K16_LIMBS 16
#define XL_K16_BIAS  336 /* 7 * 48: covers [-336, +432), f32*f32 spans [-298, +256) */

typedef struct {
    uint64_t pos[XL_K16_LIMBS];
    uint64_t neg[XL_K16_LIMBS];
    int has_nan;
    int pos_inf;
    int neg_inf;
} xl_k16_acc;

static inline void xl_k16_init(xl_k16_acc *acc) {
    memset(acc, 0, sizeof *acc);
}

static inline void xl_k16_add_f32(xl_k16_acc *acc, float x) {
    uint32_t u = xl_bits_f32(x);
    uint32_t e = (u >> 23) & 0xFFu;
    uint32_t f = u & 0x007FFFFFu;
    uint32_t sgn = u >> 31;
    if (e == 0xFFu) {
        if (f != 0u) acc->has_nan = 1;
        else if (sgn) acc->neg_inf = 1;
        else acc->pos_inf = 1;
        return;
    }
    if (e == 0u && f == 0u) return;
    uint64_t m = (e == 0u) ? (uint64_t)f : ((1ULL << 23) | (uint64_t)f);
    int p = (e == 0u) ? -149 : ((int)e - 150);
    xl_k_add_u128_at(sgn ? acc->neg : acc->pos, XL_K16_LIMBS, 0ULL, m, p + XL_K16_BIAS);
}

static inline void xl_k16_add_prod_f32(xl_k16_acc *acc, float a, float b) {
    uint32_t ua = xl_bits_f32(a), ub = xl_bits_f32(b);
    uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
    uint32_t fa = ua & 0x007FFFFFu, fb = ub & 0x007FFFFFu;
    uint32_t sgn = (ua ^ ub) >> 31;
    int a_nan = (ea == 0xFFu && fa != 0u), b_nan = (eb == 0xFFu && fb != 0u);
    int a_inf = (ea == 0xFFu && fa == 0u), b_inf = (eb == 0xFFu && fb == 0u);
    int a_zero = (ea == 0u && fa == 0u), b_zero = (eb == 0u && fb == 0u);
    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) { acc->has_nan = 1; return; }
    if (a_inf || b_inf) { if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; }
    if (a_zero || b_zero) return;
    uint64_t ma = (ea == 0u) ? (uint64_t)fa : ((1ULL << 23) | (uint64_t)fa);
    uint64_t mb = (eb == 0u) ? (uint64_t)fb : ((1ULL << 23) | (uint64_t)fb);
    int pa = (ea == 0u) ? -149 : ((int)ea - 150);
    int pb = (eb == 0u) ? -149 : ((int)eb - 150);
    xl_k_add_u128_at(sgn ? acc->neg : acc->pos, XL_K16_LIMBS, 0ULL, ma * mb, pa + pb + XL_K16_BIAS);
}

static inline float xl_k16_to_float(const xl_k16_acc *acc) {
    if (acc->has_nan || (acc->pos_inf && acc->neg_inf)) return (float)NAN;
    if (acc->pos_inf) return (float)INFINITY;
    if (acc->neg_inf) return -(float)INFINITY;
    int cmp = xl_k_limbs_cmp(acc->pos, acc->neg, XL_K16_LIMBS);
    if (cmp == 0) return 0.0f;
    uint64_t mag[XL_K16_LIMBS];
    uint32_t sbit = 0u;
    if (cmp > 0) xl_k_limbs_sub(mag, acc->pos, acc->neg, XL_K16_LIMBS);
    else { xl_k_limbs_sub(mag, acc->neg, acc->pos, XL_K16_LIMBS); sbit = 0x80000000u; }
    int msb_bit = xl_k_limbs_msb(mag, XL_K16_LIMBS);
    if (msb_bit < 0) return 0.0f;
    int exp_val = msb_bit - XL_K16_BIAS;
    if (exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit);
    if (exp_val >= -126) {
        uint32_t mant = 0u;
        for (int k = 0; k < 24; ++k) mant = (mant << 1) | xl_k_limb_bit(mag, msb_bit - k);
        uint32_t guard = xl_k_limb_bit(mag, msb_bit - 24);
        int sticky = xl_k_limbs_sticky(mag, msb_bit - 24);
        if (guard && (sticky || (mant & 1u))) ++mant;
        if (mant == 0x01000000u) {
            mant = 0x00800000u;
            ++exp_val;
            if (exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit);
        }
        return xl_from_bits_f32(sbit | ((uint32_t)(exp_val + 127) << 23) | (mant & 0x007FFFFFu));
    }
    int lsb = XL_K16_BIAS - 149;
    if (msb_bit < lsb - 1) return xl_from_bits_f32(sbit);
    uint32_t frac = 0u;
    for (int i = lsb + 22; i >= lsb; --i) frac = (frac << 1) | xl_k_limb_bit(mag, i);
    uint32_t guard = xl_k_limb_bit(mag, lsb - 1);
    int sticky = xl_k_limbs_sticky(mag, lsb - 1);
    if (guard && (sticky || (frac & 1u))) ++frac;
    return xl_from_bits_f32(sbit | frac);
}

static inline float xl_kulisch32_dot_f32(const float *a, const float *b, size_t n) {
    xl_k16_acc acc;
    xl_k16_init(&acc);
    for (size_t i = 0; i < n; ++i) {
        xl_k16_add_prod_f32(&acc, a[i], b[i]);
    }
    return xl_k16_to_float(&acc);
}

/* ---- Zero-malloc Welford-Bucket (16-limb exact mean + 2nd pass into stack 92-limb var) ---- */
static inline void xl_welford_bucket_f32(const float *x, size_t n, double *out_mean, double *out_var) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!x || n == 0) {
        if (out_mean) *out_mean = 0.0;
        if (out_var) *out_var = 0.0;
        return;
    }
    xl_k16_acc s1;
    xl_k16_init(&s1);
    for (size_t i = 0; i < n; ++i) {
        xl_k16_add_f32(&s1, x[i]);
    }
    if (s1.has_nan || (s1.pos_inf && s1.neg_inf)) {
        if (out_mean) *out_mean = (double)NAN;
        if (out_var) *out_var = (double)NAN;
        return;
    }
    if (s1.pos_inf || s1.neg_inf) {
        if (out_mean) *out_mean = s1.pos_inf ? (double)INFINITY : -(double)INFINITY;
        if (out_var) *out_var = (double)NAN;
        return;
    }
    double mean = xl_k_round_to_f64(s1.pos, s1.neg, XL_K16_LIMBS, XL_K16_BIAS) / (double)n;
    xl_k92_acc s2;
    xl_k92_init(&s2);
    for (size_t i = 0; i < n; ++i) {
        XL_EFT_VOL double a = (double)x[i];
        XL_EFT_VOL double b = -mean;
        XL_EFT_VOL double d_hi = a + b;
        XL_EFT_VOL double v = d_hi - a;
        XL_EFT_VOL double d_lo = (a - (d_hi - v)) + (b - v);
        xl_k92_add_prod(&s2, d_hi, d_hi);
        if (d_lo != 0.0) {
            xl_k92_add_prod(&s2, d_hi, d_lo);
            xl_k92_add_prod(&s2, d_hi, d_lo);
            xl_k92_add_prod(&s2, d_lo, d_lo);
        }
    }
    double var = xl_k92_to_double(&s2) / (double)n;
    if (var < 0.0) var = 0.0;
    if (out_mean) *out_mean = mean;
    if (out_var) *out_var = var;
}

static inline double xl_welford_mean_f32(const float *x, size_t n) {
    double m = 0.0;
    xl_welford_bucket_f32(x, n, &m, NULL);
    return m;
}

static inline double xl_welford_var_f32(const float *x, size_t n) {
    double v = 0.0;
    xl_welford_bucket_f32(x, n, NULL, &v);
    return v;
}

/* ---- 0-mul IEEE-754 Valuation RBF prefilter (0 false negatives) ---- */
static inline uint32_t xl_valuation_rbf_ucut(float tau) {
    if (!(tau > 0.0f)) return 0x7F800000u; /* <= 0 or NaN: keep all */
    if (tau >= 1.0f) return 0u;
    double neg_l = -log((double)tau);
    double xt = sqrt(neg_l > 0.0 ? neg_l * (1.0 + 1e-10) : 0.0);
    float xf = (float)xt;
    uint32_t u = xl_bits_f32(xf) & 0x7FFFFFFFu;
    if ((double)xf < xt && u < 0x7F800000u) u += 1u;
    return u;
}

static inline int32_t xl_valuation_rbf_keep_f32(float x, uint32_t u_cut) {
    uint32_t u = xl_bits_f32(x) & 0x7FFFFFFFu;
    return (u <= u_cut || u > 0x7F800000u) ? 1 : 0;
}

/* ---- 256-bin histogram thermodynamic Log-Sum-Exp ---- */
static inline double xl_hist_logsumexp_u8(const uint8_t *codes, size_t n, const float *lut256, double beta) {
    if (!codes || !lut256 || n == 0) return -(double)INFINITY;
    uint32_t hist[256];
    memset(hist, 0, sizeof hist);
    for (size_t i = 0; i < n; ++i) hist[codes[i]]++;
    double m = -(double)INFINITY;
    int seen = 0;
    for (int b = 0; b < 256; ++b) {
        if (!hist[b]) continue;
        double v = beta * (double)lut256[b];
        if (isnan(v)) return (double)NAN;
        if (!seen || v > m) { m = v; seen = 1; }
    }
    if (!seen || isinf(m)) return m;
    double s = 0.0;
    for (int b = 0; b < 256; ++b) {
        if (hist[b]) s += (double)hist[b] * exp(beta * (double)lut256[b] - m);
    }
    return m + log(s);
}

#endif /* XL_RUNTIME_H */
