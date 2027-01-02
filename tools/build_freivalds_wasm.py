#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build deterministic freestanding 0-import WASM32 SIMD128 binary for:
  - docs/assets/xeno_freivalds.wasm (IM020: Mersenne-61 k-round Freivalds)

Uses only the Python 3.10+ standard library plus `xlc_core.wasm`.
Requires `clang` (wasm32 target) and `wasm-ld` on PATH.

Pass `--check` to rebuild into a temporary directory and verify byte-identical
output against `--out-dir/xeno_freivalds.wasm`.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core.wasm import verify_wasm_zero_imports  # noqa: E402

MAX_WASM_BYTES = 16 * 1024  # 16 KiB budget
INITIAL_MEMORY_BYTES = 2 * 1024 * 1024  # 2 MiB (32 WASM pages)

FREIVALDS_EXPORTS = (
    "memory",
    "xl_freivalds_wasm_reset",
    "xl_freivalds_wasm_alloc",
    "xl_freivalds_wasm_verify_mm_f32",
    "xl_freivalds_wasm_verify_mm_u64",
    "xl_freivalds_wasm_hash_f32",
)

SHIM_STDDEF_H = """\
#ifndef XL_FRV_SHIM_STDDEF_H
#define XL_FRV_SHIM_STDDEF_H
typedef unsigned long size_t;
typedef long ptrdiff_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
#endif
"""

SHIM_STDINT_H = """\
#ifndef XL_FRV_SHIM_STDINT_H
#define XL_FRV_SHIM_STDINT_H
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long uintptr_t;
typedef long intptr_t;
#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif
#endif
"""

FREIVALDS_WRAPPER_C = """\
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#define XL_M61 0x1FFFFFFFFFFFFFFFULL
#define XL_FRV_MAX_DIM 1024u

extern unsigned char __heap_base;
static size_t g_xl_frv_bump = 0u;

typedef union {
    uint64_t u[XL_FRV_MAX_DIM];
    double d[XL_FRV_MAX_DIM];
} xl_frv_vec_t;

static xl_frv_vec_t g_xl_r;
static xl_frv_vec_t g_xl_br;
static xl_frv_vec_t g_xl_abr;
static xl_frv_vec_t g_xl_cr;

__attribute__((noinline))
void *memset(void *dst, int val, size_t n) {
    unsigned char *ptr = (unsigned char *)dst;
    unsigned char byte = (unsigned char)val;
    size_t idx = 0u;
    if (n >= 16u) {
        v128_t vec = wasm_i8x16_splat((int8_t)byte);
        while (idx + 16u <= n) {
            wasm_v128_store(ptr + idx, vec);
            idx += 16u;
        }
    }
    while (idx < n) {
        ptr[idx++] = byte;
    }
    return dst;
}

__attribute__((noinline))
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *out = (unsigned char *)dst;
    const unsigned char *inp = (const unsigned char *)src;
    size_t idx = 0u;
    if (n >= 16u) {
        while (idx + 16u <= n) {
            wasm_v128_store(out + idx, wasm_v128_load(inp + idx));
            idx += 16u;
        }
    }
    while (idx < n) {
        out[idx] = inp[idx];
        ++idx;
    }
    return dst;
}

static inline size_t xl_frv_mem_bytes(void) {
    return (size_t)__builtin_wasm_memory_size(0) * 65536u;
}

static inline int xl_frv_range_ok(const void *ptr, size_t count, size_t elem_sz) {
    size_t mem_bytes;
    size_t addr;
    size_t bytes;
    if (!ptr && count > 0u) {
        return 0;
    }
    if (elem_sz > 0u && count > SIZE_MAX / elem_sz) {
        return 0;
    }
    bytes = count * elem_sz;
    addr = (size_t)(uintptr_t)ptr;
    mem_bytes = xl_frv_mem_bytes();
    if (addr > mem_bytes || bytes > mem_bytes - addr) {
        return 0;
    }
    return 1;
}

static inline int xl_frv_mul_ok_sz(uint32_t dim_x, uint32_t dim_y, size_t *out) {
    size_t sx = (size_t)dim_x;
    size_t sy = (size_t)dim_y;
    if (sy != 0u && sx > SIZE_MAX / sy) {
        return 0;
    }
    *out = sx * sy;
    return 1;
}

static inline uint64_t xl_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xl_m61_reduce(uint64_t val) {
    val = (val & XL_M61) + (val >> 61);
    if (val >= XL_M61) {
        val -= XL_M61;
    }
    return val;
}

static inline uint64_t xl_m61_add(uint64_t lhs, uint64_t rhs) {
    uint64_t sum = lhs + rhs;
    if (sum >= XL_M61) {
        sum -= XL_M61;
    }
    return sum;
}

static inline uint64_t xl_m61_mul(uint64_t lhs, uint64_t rhs) {
    uint64_t l_lo = lhs & 0xFFFFFFFFULL;
    uint64_t l_hi = lhs >> 32;
    uint64_t r_lo = rhs & 0xFFFFFFFFULL;
    uint64_t r_hi = rhs >> 32;
    uint64_t p0 = l_lo * r_lo;
    uint64_t p1 = l_lo * r_hi;
    uint64_t p2 = l_hi * r_lo;
    uint64_t p3 = l_hi * r_hi;
    uint64_t mid = p1 + p2;
    uint64_t mid_carry = (mid < p1) ? (1ULL << 32) : 0ULL;
    uint64_t lo = p0 + (mid << 32);
    uint64_t lo_carry = (lo < p0) ? 1ULL : 0ULL;
    uint64_t hi = p3 + (mid >> 32) + mid_carry + lo_carry;
    return xl_m61_add(xl_m61_reduce(lo), xl_m61_reduce(hi << 3));
}

static inline uint32_t xl_f32_to_bits(float val) {
    uint32_t bits;
    __builtin_memcpy(&bits, &val, sizeof(bits));
    return bits;
}

/*
 * Exact ring homomorphism from finite IEEE-754 float32 (a subset of Z[1/2])
 * into F_{2^61 - 1}. Detects even 1-ULP changes on exact matmuls/matvecs.
 */
static inline uint64_t xl_f32_bits_to_m61(uint32_t bits) {
    uint32_t sign = bits >> 31;
    uint32_t exp_bits = (bits >> 23) & 0xFFu;
    uint32_t frac = bits & 0x007FFFFFu;
    uint32_t mant;
    int exp;
    int sh;
    uint64_t mag;

    if (exp_bits == 0u && frac == 0u) {
        return 0ULL;
    }
    if (exp_bits == 0u) {
        mant = frac;
        exp = -149;
    } else {
        mant = (1u << 23) | frac;
        exp = (int)exp_bits - 150;
    }

    sh = exp % 61;
    if (sh < 0) {
        sh += 61;
    }
    if (sh == 0) {
        mag = (uint64_t)mant;
    } else {
        mag = (((uint64_t)mant << sh) & XL_M61) | ((uint64_t)mant >> (61 - sh));
    }
    return sign ? (XL_M61 - mag) : mag;
}

static int xl_frv_all_f32_finite_simd(const float *vals, size_t count) {
    size_t idx = 0u;
    v128_t exp_mask = wasm_i32x4_splat((int32_t)0x7F800000u);
    while (idx + 4u <= count) {
        v128_t lane = wasm_v128_load(vals + idx);
        v128_t exps = wasm_v128_and(lane, exp_mask);
        v128_t bad = wasm_i32x4_eq(exps, exp_mask);
        if (wasm_v128_any_true(bad)) {
            return 0;
        }
        idx += 4u;
    }
    while (idx < count) {
        if ((xl_f32_to_bits(vals[idx]) & 0x7F800000u) == 0x7F800000u) {
            return 0;
        }
        ++idx;
    }
    return 1;
}

__attribute__((export_name("xl_freivalds_wasm_reset")))
void xl_freivalds_wasm_reset(void) {
    g_xl_frv_bump = 0u;
}

__attribute__((export_name("xl_freivalds_wasm_alloc")))
void *xl_freivalds_wasm_alloc(size_t n_bytes) {
    size_t base = (size_t)(uintptr_t)&__heap_base;
    size_t aligned;
    size_t cur = g_xl_frv_bump;
    size_t mem_bytes = xl_frv_mem_bytes();
    if (n_bytes == 0u || n_bytes > SIZE_MAX - 15u) {
        return NULL;
    }
    aligned = (n_bytes + 15u) & ~(size_t)15u;
    if (base > mem_bytes || cur > mem_bytes - base || aligned > mem_bytes - base - cur) {
        return NULL;
    }
    g_xl_frv_bump = cur + aligned;
    return (void *)(uintptr_t)(base + cur);
}

/*
 * Exact Mersenne-61 k-round Freivalds verification for mat_a (m x n) *
 * mat_b (n x p) == mat_c (m x p) mod (2^61 - 1).
 * Returns 1 if all rounds pass, 0 on mismatch, -1 on invalid arguments.
 */
__attribute__((export_name("xl_freivalds_wasm_verify_mm_u64")))
int xl_freivalds_wasm_verify_mm_u64(
    const uint64_t *mat_a,
    const uint64_t *mat_b,
    const uint64_t *mat_c,
    uint32_t dim_m,
    uint32_t dim_n,
    uint32_t dim_p,
    uint32_t rounds,
    uint64_t seed) {
    size_t sz_a;
    size_t sz_b;
    size_t sz_c;
    uint64_t st;
    uint32_t rd;

    if (!mat_a || !mat_b || !mat_c ||
        dim_m == 0u || dim_n == 0u || dim_p == 0u || rounds == 0u ||
        dim_m > XL_FRV_MAX_DIM || dim_n > XL_FRV_MAX_DIM || dim_p > XL_FRV_MAX_DIM) {
        return -1;
    }
    if (!xl_frv_mul_ok_sz(dim_m, dim_n, &sz_a) ||
        !xl_frv_mul_ok_sz(dim_n, dim_p, &sz_b) ||
        !xl_frv_mul_ok_sz(dim_m, dim_p, &sz_c)) {
        return -1;
    }
    if (!xl_frv_range_ok(mat_a, sz_a, sizeof(uint64_t)) ||
        !xl_frv_range_ok(mat_b, sz_b, sizeof(uint64_t)) ||
        !xl_frv_range_ok(mat_c, sz_c, sizeof(uint64_t))) {
        return -1;
    }

    st = seed ? seed : 0xA5A5A5A55A5A5A5AULL;
    for (rd = 0u; rd < rounds; ++rd) {
        uint32_t i_idx;
        uint32_t t_idx;
        uint32_t j_idx;

        for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
            uint64_t rv = xl_m61_reduce(xl_splitmix64(&st));
            g_xl_r.u[j_idx] = rv ? rv : 1ULL;
        }
        for (t_idx = 0u; t_idx < dim_n; ++t_idx) {
            const uint64_t *b_row = mat_b + (size_t)t_idx * (size_t)dim_p;
            uint64_t acc = 0ULL;
            for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                uint64_t bv = xl_m61_reduce(b_row[j_idx]);
                acc = xl_m61_add(acc, xl_m61_mul(bv, g_xl_r.u[j_idx]));
            }
            g_xl_br.u[t_idx] = acc;
        }
        for (i_idx = 0u; i_idx < dim_m; ++i_idx) {
            const uint64_t *a_row = mat_a + (size_t)i_idx * (size_t)dim_n;
            const uint64_t *c_row = mat_c + (size_t)i_idx * (size_t)dim_p;
            uint64_t lhs = 0ULL;
            uint64_t rhs = 0ULL;
            for (t_idx = 0u; t_idx < dim_n; ++t_idx) {
                uint64_t av = xl_m61_reduce(a_row[t_idx]);
                lhs = xl_m61_add(lhs, xl_m61_mul(av, g_xl_br.u[t_idx]));
            }
            for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                uint64_t cv = xl_m61_reduce(c_row[j_idx]);
                rhs = xl_m61_add(rhs, xl_m61_mul(cv, g_xl_r.u[j_idx]));
            }
            if (lhs != rhs) {
                return 0;
            }
        }
    }
    return 1;
}

/*
 * Mersenne-61 k-round Freivalds verification for float32 matrices:
 *   - tol == 0.0f: exact embedding f32 -> Z[1/2] -> F_{2^61-1} (catches any 1-ULP
 *     tamper on exact matmuls/matvecs).
 *   - tol > 0.0f:  SIMD128 f64x2 Rademacher Freivalds checking
 *                  |A*(B*r) - C*r|_inf <= tol.
 * Returns 1 if all rounds pass, 0 on mismatch/NaN/Inf, -1 on invalid arguments.
 */
__attribute__((export_name("xl_freivalds_wasm_verify_mm_f32")))
int xl_freivalds_wasm_verify_mm_f32(
    const float *mat_a,
    const float *mat_b,
    const float *mat_c,
    uint32_t dim_m,
    uint32_t dim_n,
    uint32_t dim_p,
    uint32_t rounds,
    uint64_t seed,
    float tol) {
    size_t sz_a;
    size_t sz_b;
    size_t sz_c;
    uint64_t st;
    uint32_t rd;

    if (!mat_a || !mat_b || !mat_c ||
        dim_m == 0u || dim_n == 0u || dim_p == 0u || rounds == 0u ||
        dim_m > XL_FRV_MAX_DIM || dim_n > XL_FRV_MAX_DIM || dim_p > XL_FRV_MAX_DIM) {
        return -1;
    }
    if (!__builtin_isfinite(tol) || tol < 0.0f) {
        return -1;
    }
    if (!xl_frv_mul_ok_sz(dim_m, dim_n, &sz_a) ||
        !xl_frv_mul_ok_sz(dim_n, dim_p, &sz_b) ||
        !xl_frv_mul_ok_sz(dim_m, dim_p, &sz_c)) {
        return -1;
    }
    if (!xl_frv_range_ok(mat_a, sz_a, sizeof(float)) ||
        !xl_frv_range_ok(mat_b, sz_b, sizeof(float)) ||
        !xl_frv_range_ok(mat_c, sz_c, sizeof(float))) {
        return -1;
    }

    if (!xl_frv_all_f32_finite_simd(mat_a, sz_a) ||
        !xl_frv_all_f32_finite_simd(mat_b, sz_b) ||
        !xl_frv_all_f32_finite_simd(mat_c, sz_c)) {
        return 0;
    }

    st = seed ? seed : 0xD6E8FEB86659FD93ULL;

    if (tol == 0.0f) {
        for (rd = 0u; rd < rounds; ++rd) {
            uint32_t i_idx;
            uint32_t t_idx;
            uint32_t j_idx;

            for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                uint64_t rv = xl_m61_reduce(xl_splitmix64(&st));
                g_xl_r.u[j_idx] = rv ? rv : 1ULL;
            }
            for (t_idx = 0u; t_idx < dim_n; ++t_idx) {
                const float *b_row = mat_b + (size_t)t_idx * (size_t)dim_p;
                uint64_t acc = 0ULL;
                for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                    uint64_t bm = xl_f32_bits_to_m61(xl_f32_to_bits(b_row[j_idx]));
                    acc = xl_m61_add(acc, xl_m61_mul(bm, g_xl_r.u[j_idx]));
                }
                g_xl_br.u[t_idx] = acc;
            }
            for (i_idx = 0u; i_idx < dim_m; ++i_idx) {
                const float *a_row = mat_a + (size_t)i_idx * (size_t)dim_n;
                const float *c_row = mat_c + (size_t)i_idx * (size_t)dim_p;
                uint64_t lhs = 0ULL;
                uint64_t rhs = 0ULL;
                for (t_idx = 0u; t_idx < dim_n; ++t_idx) {
                    uint64_t am = xl_f32_bits_to_m61(xl_f32_to_bits(a_row[t_idx]));
                    lhs = xl_m61_add(lhs, xl_m61_mul(am, g_xl_br.u[t_idx]));
                }
                for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                    uint64_t cm = xl_f32_bits_to_m61(xl_f32_to_bits(c_row[j_idx]));
                    rhs = xl_m61_add(rhs, xl_m61_mul(cm, g_xl_r.u[j_idx]));
                }
                if (lhs != rhs) {
                    return 0;
                }
            }
        }
        return 1;
    }

    {
        double tol_d = (double)tol;
        for (rd = 0u; rd < rounds; ++rd) {
            uint32_t i_idx;
            uint32_t t_idx;
            uint32_t j_idx;

            for (j_idx = 0u; j_idx < dim_p; ++j_idx) {
                g_xl_r.d[j_idx] = (xl_splitmix64(&st) & 1ULL) ? 1.0 : -1.0;
            }
            for (t_idx = 0u; t_idx < dim_n; ++t_idx) {
                const float *b_row = mat_b + (size_t)t_idx * (size_t)dim_p;
                v128_t vacc = wasm_f64x2_splat(0.0);
                double sum = 0.0;
                j_idx = 0u;
                while (j_idx + 2u <= dim_p) {
                    v128_t bv = wasm_f64x2_make((double)b_row[j_idx], (double)b_row[j_idx + 1u]);
                    v128_t rv = wasm_v128_load(g_xl_r.d + j_idx);
                    vacc = wasm_f64x2_add(vacc, wasm_f64x2_mul(bv, rv));
                    j_idx += 2u;
                }
                sum = wasm_f64x2_extract_lane(vacc, 0) + wasm_f64x2_extract_lane(vacc, 1);
                if (j_idx < dim_p) {
                    sum += (double)b_row[j_idx] * g_xl_r.d[j_idx];
                }
                g_xl_br.d[t_idx] = sum;
            }
            for (i_idx = 0u; i_idx < dim_m; ++i_idx) {
                const float *a_row = mat_a + (size_t)i_idx * (size_t)dim_n;
                const float *c_row = mat_c + (size_t)i_idx * (size_t)dim_p;
                v128_t vacc_a = wasm_f64x2_splat(0.0);
                v128_t vacc_c = wasm_f64x2_splat(0.0);
                double lhs;
                double rhs;

                t_idx = 0u;
                while (t_idx + 2u <= dim_n) {
                    v128_t av = wasm_f64x2_make((double)a_row[t_idx], (double)a_row[t_idx + 1u]);
                    v128_t brv = wasm_v128_load(g_xl_br.d + t_idx);
                    vacc_a = wasm_f64x2_add(vacc_a, wasm_f64x2_mul(av, brv));
                    t_idx += 2u;
                }
                lhs = wasm_f64x2_extract_lane(vacc_a, 0) + wasm_f64x2_extract_lane(vacc_a, 1);
                if (t_idx < dim_n) {
                    lhs += (double)a_row[t_idx] * g_xl_br.d[t_idx];
                }

                j_idx = 0u;
                while (j_idx + 2u <= dim_p) {
                    v128_t cv = wasm_f64x2_make((double)c_row[j_idx], (double)c_row[j_idx + 1u]);
                    v128_t rv = wasm_v128_load(g_xl_r.d + j_idx);
                    vacc_c = wasm_f64x2_add(vacc_c, wasm_f64x2_mul(cv, rv));
                    j_idx += 2u;
                }
                rhs = wasm_f64x2_extract_lane(vacc_c, 0) + wasm_f64x2_extract_lane(vacc_c, 1);
                if (j_idx < dim_p) {
                    rhs += (double)c_row[j_idx] * g_xl_r.d[j_idx];
                }

                g_xl_abr.d[i_idx] = lhs;
                g_xl_cr.d[i_idx] = rhs;
                if (__builtin_fabs(lhs - rhs) > tol_d) {
                    return 0;
                }
            }
        }
        return 1;
    }
}

/*
 * SIMD128-loaded Mersenne-61 polynomial rolling hash over raw IEEE-754 float32
 * bit patterns. Any 1-bit / 1-ULP change produces a distinct hash with
 * overwhelming probability.
 */
__attribute__((export_name("xl_freivalds_wasm_hash_f32")))
uint64_t xl_freivalds_wasm_hash_f32(
    const float *vals,
    uint32_t count,
    uint64_t seed) {
    uint64_t st;
    uint64_t base;
    uint64_t acc;
    uint32_t idx = 0u;

    if (!xl_frv_range_ok(vals, (size_t)count, sizeof(float))) {
        return 0ULL;
    }
    st = seed ? seed : 0x9E3779B97F4A7C15ULL;
    base = xl_m61_reduce(xl_splitmix64(&st));
    if (base < 257ULL) {
        base += 257ULL;
    }
    acc = xl_m61_reduce(xl_splitmix64(&st) ^ (uint64_t)count);

    while (idx + 4u <= count) {
        v128_t lane = wasm_v128_load(vals + idx);
        uint32_t b0 = (uint32_t)wasm_i32x4_extract_lane(lane, 0);
        uint32_t b1 = (uint32_t)wasm_i32x4_extract_lane(lane, 1);
        uint32_t b2 = (uint32_t)wasm_i32x4_extract_lane(lane, 2);
        uint32_t b3 = (uint32_t)wasm_i32x4_extract_lane(lane, 3);
        acc = xl_m61_add(xl_m61_mul(acc, base), xl_m61_reduce((uint64_t)b0 + 1ULL));
        acc = xl_m61_add(xl_m61_mul(acc, base), xl_m61_reduce((uint64_t)b1 + 1ULL));
        acc = xl_m61_add(xl_m61_mul(acc, base), xl_m61_reduce((uint64_t)b2 + 1ULL));
        acc = xl_m61_add(xl_m61_mul(acc, base), xl_m61_reduce((uint64_t)b3 + 1ULL));
        idx += 4u;
    }
    while (idx < count) {
        uint32_t bits = xl_f32_to_bits(vals[idx]);
        acc = xl_m61_add(xl_m61_mul(acc, base), xl_m61_reduce((uint64_t)bits + 1ULL));
        ++idx;
    }
    return acc;
}
"""


def _find_tool(candidates: tuple[str, ...], label: str) -> str:
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError(f"{label} not found on PATH (tried: {', '.join(candidates)})")


def build_freivalds_wasm(
    out_path: Path,
    *,
    max_bytes: int = MAX_WASM_BYTES,
) -> dict[str, object]:
    clang = _find_tool(("clang", "clang-18", "clang-19", "clang-17", "clang-20"), "clang")
    wasm_ld = _find_tool(
        ("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20", "wasm-ld-21", "wasm-ld-22"),
        "wasm-ld",
    )

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xl_freivalds_wasm_") as tmp:
        tmp_dir = Path(tmp)
        shim_dir = tmp_dir / "include"
        shim_dir.mkdir(parents=True, exist_ok=True)
        (shim_dir / "stddef.h").write_text(SHIM_STDDEF_H, encoding="utf-8")
        (shim_dir / "stdint.h").write_text(SHIM_STDINT_H, encoding="utf-8")

        c_file = tmp_dir / "freivalds_wrapper.c"
        o_file = tmp_dir / "freivalds_wrapper.o"
        tmp_wasm = tmp_dir / "xeno_freivalds.wasm"
        c_file.write_text(FREIVALDS_WRAPPER_C, encoding="utf-8")

        compile_cmd = [
            clang,
            "--target=wasm32",
            "-O3",
            "-msimd128",
            "-nostdlib",
            "-fno-builtin",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{shim_dir}",
            "-c",
            str(c_file),
            "-o",
            str(o_file),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"clang failed ({res.returncode}) for xeno_freivalds:\n"
                f"cmd: {' '.join(compile_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        link_cmd = [
            wasm_ld,
            "--no-entry",
            "--export-dynamic",
            "--strip-all",
            f"--initial-memory={INITIAL_MEMORY_BYTES}",
            str(o_file),
            "-o",
            str(tmp_wasm),
        ]
        res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"wasm-ld failed ({res.returncode}) for xeno_freivalds:\n"
                f"cmd: {' '.join(link_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        wasm_bytes = tmp_wasm.read_bytes()
        info = verify_wasm_zero_imports(wasm_bytes)
        if info["imports"] != 0:
            raise RuntimeError(f"xeno_freivalds: expected 0 WASM imports, got {info['imports']}")
        if info["bytes"] > max_bytes:
            raise RuntimeError(
                f"xeno_freivalds: WASM binary exceeds size budget: {info['bytes']} B > {max_bytes} B"
            )
        if not info["has_simd128"]:
            raise RuntimeError("xeno_freivalds: expected WASM binary to contain SIMD128 (0xFD) opcodes")
        missing = [exp for exp in FREIVALDS_EXPORTS if exp not in info["exports"]]
        if missing:
            raise RuntimeError(f"xeno_freivalds: missing required WASM exports: {missing}")

        shutil.copyfile(tmp_wasm, out_path)

    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build freestanding 0-import xeno_freivalds.wasm (Mersenne-61 Freivalds)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Output directory (default: docs/assets)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild into a temporary directory and verify byte-identical output in --out-dir",
    )
    args = parser.parse_args(argv)

    if args.check:
        expected_path = args.out_dir.resolve() / "xeno_freivalds.wasm"
        with tempfile.TemporaryDirectory(prefix="xl_freivalds_check_") as tmp:
            rebuilt_path = Path(tmp) / "xeno_freivalds.wasm"
            info = build_freivalds_wasm(rebuilt_path)
            if not expected_path.is_file():
                print(f"ERROR: missing: {expected_path}", file=sys.stderr)
                return 1
            rebuilt_bytes = rebuilt_path.read_bytes()
            if expected_path.read_bytes() != rebuilt_bytes:
                print(
                    f"ERROR: mismatch: {expected_path} "
                    f"(existing={expected_path.stat().st_size} B, rebuilt={len(rebuilt_bytes)} B)",
                    file=sys.stderr,
                )
                return 1
            print(
                f"ok xeno_freivalds.wasm: {info['bytes']} bytes, "
                f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
                f"exports={info['exports']}"
            )
        return 0

    out_path = args.out_dir.resolve() / "xeno_freivalds.wasm"
    info = build_freivalds_wasm(out_path)
    print(
        f"built {out_path}: {info['bytes']} bytes, "
        f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
        f"exports={info['exports']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
