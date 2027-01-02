"""C99 (AVX-512F/AVX2/NEON/scalar) and freestanding 0-import WASM32 SIMD128 codegen."""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any, Optional

from .facts import build_facts_report

from .ast_nodes import (
    CTYPE,
    FAST1,
    FAST2,
    HEAP_FNS,
    MATH1,
    MATH2,
    MATH3,
    SPEAR1,
    SPEAR2,
    STR_FNS,
    AddrOf,
    ArrayLit,
    Assign,
    Bin,
    Block,
    BoolLit,
    Break,
    Call,
    Cast,
    Continue,
    ExprStmt,
    Field,
    Fn,
    For,
    Ident,
    If,
    Index,
    Let,
    Node,
    Num,
    Program,
    Return,
    Slice,
    StaticAssert,
    StrLit,
    StructDecl,
    Ternary,
    Type,
    Un,
    While,
    XLError,
    c_string,
    collect_names,
    cval,
    is_signed_int,
    is_str,
    num_is_float,
    subst_ident,
    walk_stmts,
)
from .certs import cert_verification_mode, emit_cert_c, safe_cert_symbol, verify_cert_payload
from .checker import Checker
from .ir import LoopAnalyzer
from .wasm import verify_wasm_zero_imports

_WASM128_SIMD_HELPERS = [
    "XL_SIMD_FN v128_t xl_vround_wasm128(v128_t v) {",
    "    v128_t h = wasm_v128_or(wasm_v128_and(v, wasm_i32x4_splat((int)0x80000000u)),",
    "                            wasm_f32x4_splat(0.5f));",
    "    return wasm_f32x4_trunc(wasm_f32x4_add(v, h));",
    "}",
    "XL_SIMD_FN v128_t xl_vexp_fast_wasm128(v128_t x) {",
    "    v128_t vlo = wasm_f32x4_splat(-87.0f);",
    "    v128_t vhi = wasm_f32x4_splat(88.0f);",
    "    x = wasm_f32x4_pmax(wasm_f32x4_pmin(x, vhi), vlo);",
    "    v128_t n = wasm_f32x4_floor(wasm_f32x4_add(wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f)), wasm_f32x4_splat(0.5f)));",
    "    v128_t r = wasm_f32x4_sub(wasm_f32x4_sub(x, wasm_f32x4_mul(n, wasm_f32x4_splat(0.693145751953125f))), wasm_f32x4_mul(n, wasm_f32x4_splat(1.428606765330187e-6f)));",
    "    v128_t p = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(0.0001984127f), r), wasm_f32x4_splat(0.0013888889f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.008333333f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.041666667f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.16666667f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.5f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));",
    "    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));",
    "    v128_t ki = wasm_i32x4_trunc_sat_f32x4(n);",
    "    ki = wasm_i32x4_max(wasm_i32x4_splat(-126), wasm_i32x4_min(wasm_i32x4_splat(127), ki));",
    "    v128_t pow2 = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);",
    "    return wasm_f32x4_mul(p, pow2);",
    "}",
    "XL_SIMD_FN v128_t xl_vtanh_fast_wasm128(v128_t x) {",
    "    x = wasm_f32x4_pmax(wasm_f32x4_pmin(x, wasm_f32x4_splat(15.0f)), wasm_f32x4_splat(-15.0f));",
    "    v128_t e = xl_vexp_fast_wasm128(wasm_f32x4_add(x, x));",
    "    v128_t v1 = wasm_f32x4_splat(1.0f);",
    "    return wasm_f32x4_div(wasm_f32x4_sub(e, v1), wasm_f32x4_add(e, v1));",
    "}",
    "XL_SIMD_FN v128_t xl_vsigmoid_fast_wasm128(v128_t x) {",
    "    v128_t v1 = wasm_f32x4_splat(1.0f);",
    "    return wasm_f32x4_div(v1, wasm_f32x4_add(v1, xl_vexp_fast_wasm128(wasm_f32x4_neg(x))));",
    "}",
    "XL_SIMD_FN v128_t xl_vsilu_fast_wasm128(v128_t x) {",
    "    return wasm_f32x4_mul(x, xl_vsigmoid_fast_wasm128(x));",
    "}",
    "XL_SIMD_FN v128_t xl_vgelu_fast_wasm128(v128_t x) {",
    "    v128_t x2 = wasm_f32x4_mul(x, x);",
    "    v128_t u = wasm_f32x4_mul(wasm_f32x4_splat(0.7978845608f), wasm_f32x4_add(x, wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_splat(0.044715f), x), x2)));",
    "    return wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_splat(0.5f), x), wasm_f32x4_add(wasm_f32x4_splat(1.0f), xl_vtanh_fast_wasm128(u)));",
    "}",
    "XL_SIMD_FN v128_t xl_vf32_to_bf16_wasm128(v128_t x) {",
    "    v128_t abs_u = wasm_v128_and(x, wasm_i32x4_splat(0x7FFFFFFF));",
    "    v128_t is_nan = wasm_i32x4_gt(abs_u, wasm_i32x4_splat(0x7F800000));",
    "    v128_t lsb = wasm_v128_and(wasm_u32x4_shr(x, 16), wasm_i32x4_splat(1));",
    "    v128_t bias = wasm_i32x4_add(wasm_i32x4_splat(0x7FFF), lsb);",
    "    v128_t rne = wasm_u32x4_shr(wasm_i32x4_add(x, bias), 16);",
    "    v128_t nan_v = wasm_v128_or(wasm_u32x4_shr(x, 16), wasm_i32x4_splat(0x0040));",
    "    return wasm_v128_bitselect(nan_v, rne, is_nan);",
    "}",
    "XL_SIMD_FN float xl_vhadd_f32_wasm128(v128_t v) {",
    "    v128_t s = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));",
    "    return wasm_f32x4_extract_lane(s, 0);",
    "}",
    "XL_SIMD_FN float xl_vhmax_f32_wasm128(v128_t v) {",
    "    v128_t m = wasm_f32x4_pmax(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    m = wasm_f32x4_pmax(m, wasm_i32x4_shuffle(m, m, 1, 0, 3, 2));",
    "    return wasm_f32x4_extract_lane(m, 0);",
    "}",
    "XL_SIMD_FN float xl_vhmin_f32_wasm128(v128_t v) {",
    "    v128_t m = wasm_f32x4_pmin(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    m = wasm_f32x4_pmin(m, wasm_i32x4_shuffle(m, m, 1, 0, 3, 2));",
    "    return wasm_f32x4_extract_lane(m, 0);",
    "}",
    "XL_SIMD_FN double xl_vhadd_f64_wasm128(v128_t v) {",
    "    return wasm_f64x2_extract_lane(v, 0) + wasm_f64x2_extract_lane(v, 1);",
    "}",
    "XL_SIMD_FN double xl_vhmax_f64_wasm128(v128_t v) {",
    "    double a = wasm_f64x2_extract_lane(v, 0), b = wasm_f64x2_extract_lane(v, 1);",
    "    return b > a ? b : a;",
    "}",
    "XL_SIMD_FN double xl_vhmin_f64_wasm128(v128_t v) {",
    "    double a = wasm_f64x2_extract_lane(v, 0), b = wasm_f64x2_extract_lane(v, 1);",
    "    return b < a ? b : a;",
    "}",
    "XL_SIMD_FN int32_t xl_vhadd_i32_wasm128(v128_t v) {",
    "    v128_t s = wasm_i32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    s = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));",
    "    return wasm_i32x4_extract_lane(s, 0);",
    "}",
    "XL_SIMD_FN int32_t xl_vhmax_i32_wasm128(v128_t v) {",
    "    v128_t m = wasm_i32x4_max(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    m = wasm_i32x4_max(m, wasm_i32x4_shuffle(m, m, 1, 0, 3, 2));",
    "    return wasm_i32x4_extract_lane(m, 0);",
    "}",
    "XL_SIMD_FN int32_t xl_vhmin_i32_wasm128(v128_t v) {",
    "    v128_t m = wasm_i32x4_min(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));",
    "    m = wasm_i32x4_min(m, wasm_i32x4_shuffle(m, m, 1, 0, 3, 2));",
    "    return wasm_i32x4_extract_lane(m, 0);",
    "}",
]

SIMD_PREAMBLE = [
    "#ifndef XL_SIMD_FN",
    "#if defined(__GNUC__) || defined(__clang__)",
    "#define XL_SIMD_FN static inline __attribute__((unused))",
    "#else",
    "#define XL_SIMD_FN static inline",
    "#endif",
    "#endif",
    "#if defined(__AVX512F__)",
    "#include <immintrin.h>",
    "XL_SIMD_FN __m512 xl_vround_ps_512(__m512 v) {",
    "    const __m512 h = _mm512_castsi512_ps(_mm512_or_si512(",
    "        _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32((int)0x80000000u)),",
    "        _mm512_castps_si512(_mm512_set1_ps(0.5f))));",
    "    return _mm512_roundscale_ps(_mm512_add_ps(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);",
    "}",
    "XL_SIMD_FN __m512 xl_vexp_fast_512(__m512 x) {",
    "    x = _mm512_max_ps(_mm512_set1_ps(-87.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), x));",
    "    __m512 n = _mm512_roundscale_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(1.4426950408889634f), _mm512_set1_ps(0.5f)), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);",
    "    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x));",
    "    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(0.0001984127f), r, _mm512_set1_ps(0.0013888889f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.008333333f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041666667f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));",
    "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));",
    "    __m512i ki = _mm512_max_epi32(_mm512_set1_epi32(-126), _mm512_min_epi32(_mm512_set1_epi32(127), _mm512_cvttps_epi32(n)));",
    "    __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));",
    "    return _mm512_mul_ps(p, pow2);",
    "}",
    "XL_SIMD_FN __m512 xl_vtanh_fast_512(__m512 x) {",
    "    x = _mm512_max_ps(_mm512_set1_ps(-15.0f), _mm512_min_ps(_mm512_set1_ps(15.0f), x));",
    "    __m512 e = xl_vexp_fast_512(_mm512_add_ps(x, x));",
    "    __m512 v1 = _mm512_set1_ps(1.0f);",
    "    return _mm512_div_ps(_mm512_sub_ps(e, v1), _mm512_add_ps(e, v1));",
    "}",
    "XL_SIMD_FN __m512 xl_vsigmoid_fast_512(__m512 x) {",
    "    __m512 v1 = _mm512_set1_ps(1.0f);",
    "    __m512 nx = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), _mm512_set1_epi32((int)0x80000000u)));",
    "    return _mm512_div_ps(v1, _mm512_add_ps(v1, xl_vexp_fast_512(nx)));",
    "}",
    "XL_SIMD_FN __m512 xl_vsilu_fast_512(__m512 x) {",
    "    return _mm512_mul_ps(x, xl_vsigmoid_fast_512(x));",
    "}",
    "XL_SIMD_FN __m512 xl_vgelu_fast_512(__m512 x) {",
    "    __m512 x2 = _mm512_mul_ps(x, x);",
    "    __m512 u = _mm512_mul_ps(_mm512_set1_ps(0.7978845608f), _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(0.044715f), x), x2, x));",
    "    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), _mm512_add_ps(_mm512_set1_ps(1.0f), xl_vtanh_fast_512(u)));",
    "}",
    "XL_SIMD_FN __m512i xl_vf32_to_bf16_512(__m512 x) {",
    "    __m512i u = _mm512_castps_si512(x);",
    "    __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));",
    "    __mmask16 is_nan = _mm512_cmpgt_epi32_mask(abs_u, _mm512_set1_epi32(0x7F800000));",
    "    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));",
    "    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);",
    "    __m512i rne = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);",
    "    __m512i nan_v = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));",
    "    return _mm512_mask_mov_epi32(rne, is_nan, nan_v);",
    "}",
    "XL_SIMD_FN __m512 xl_vspear_gelu_quintic_512(__m512 x) {",
    "    const __m512 va = _mm512_set1_ps(0.200055340257f);",
    "    const __m512 vhalf = _mm512_set1_ps(0.5f);",
    "    const __m512 voff = _mm512_set1_ps(0.01104961f);",
    "    const __m512 v0 = _mm512_setzero_ps();",
    "    const __m512 v1 = _mm512_set1_ps(1.0f);",
    "    const __m512 vc6 = _mm512_set1_ps(6.0f);",
    "    const __m512 vc15 = _mm512_set1_ps(15.0f);",
    "    const __m512 vc10 = _mm512_set1_ps(10.0f);",
    "    __m512 t = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(va, x, vhalf), v0), v1);",
    "    __m512 t2 = _mm512_mul_ps(t, t);",
    "    __m512 p = _mm512_fmadd_ps(vc6, t2, _mm512_fnmadd_ps(vc15, t, vc10));",
    "    __m512 s = _mm512_mul_ps(_mm512_mul_ps(t2, t), p);",
    "    return _mm512_fmsub_ps(x, s, voff);",
    "}",
    "#endif",
    "#if defined(__AVX2__)",
    "#include <immintrin.h>",
    "XL_SIMD_FN __m256 xl_vround_ps(__m256 v) {",
    "    const __m256 h = _mm256_or_ps(_mm256_and_ps(v, _mm256_set1_ps(-0.0f)),",
    "                                 _mm256_set1_ps(0.5f));",
    "    return _mm256_round_ps(_mm256_add_ps(v, h), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);",
    "}",
    "XL_SIMD_FN __m256 xl_vfmadd_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmadd_ps(a, b, c);",
    "#else",
    "    return _mm256_add_ps(_mm256_mul_ps(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m256 xl_vfmsub_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmsub_ps(a, b, c);",
    "#else",
    "    return _mm256_sub_ps(_mm256_mul_ps(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m256 xl_vfnmadd_ps_256(__m256 a, __m256 b, __m256 c) {",
    "#ifdef __FMA__",
    "    return _mm256_fnmadd_ps(a, b, c);",
    "#else",
    "    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));",
    "#endif",
    "}",
    "XL_SIMD_FN __m256d xl_vfmadd_pd_256(__m256d a, __m256d b, __m256d c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmadd_pd(a, b, c);",
    "#else",
    "    return _mm256_add_pd(_mm256_mul_pd(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m256d xl_vfmsub_pd_256(__m256d a, __m256d b, __m256d c) {",
    "#ifdef __FMA__",
    "    return _mm256_fmsub_pd(a, b, c);",
    "#else",
    "    return _mm256_sub_pd(_mm256_mul_pd(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m256d xl_vfnmadd_pd_256(__m256d a, __m256d b, __m256d c) {",
    "#ifdef __FMA__",
    "    return _mm256_fnmadd_pd(a, b, c);",
    "#else",
    "    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));",
    "#endif",
    "}",
    "XL_SIMD_FN __m128 xl_vfmadd_ps_128(__m128 a, __m128 b, __m128 c) {",
    "#ifdef __FMA__",
    "    return _mm_fmadd_ps(a, b, c);",
    "#else",
    "    return _mm_add_ps(_mm_mul_ps(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m128 xl_vfmsub_ps_128(__m128 a, __m128 b, __m128 c) {",
    "#ifdef __FMA__",
    "    return _mm_fmsub_ps(a, b, c);",
    "#else",
    "    return _mm_sub_ps(_mm_mul_ps(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN __m128 xl_vfnmadd_ps_128(__m128 a, __m128 b, __m128 c) {",
    "#ifdef __FMA__",
    "    return _mm_fnmadd_ps(a, b, c);",
    "#else",
    "    return _mm_sub_ps(c, _mm_mul_ps(a, b));",
    "#endif",
    "}",
    "XL_SIMD_FN float xl_vhadd_ps_256(__m256 v) {",
    "    __m128 lo = _mm256_castps256_ps128(v);",
    "    __m128 hi = _mm256_extractf128_ps(v, 1);",
    "    __m128 s = _mm_add_ps(lo, hi);",
    "    s = _mm_add_ps(s, _mm_movehl_ps(s, s));",
    "    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));",
    "    return _mm_cvtss_f32(s);",
    "}",
    "XL_SIMD_FN float xl_vhmax_ps_256(__m256 v) {",
    "    __m128 lo = _mm256_castps256_ps128(v);",
    "    __m128 hi = _mm256_extractf128_ps(v, 1);",
    "    __m128 m = _mm_max_ps(lo, hi);",
    "    m = _mm_max_ps(m, _mm_movehl_ps(m, m));",
    "    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));",
    "    return _mm_cvtss_f32(m);",
    "}",
    "XL_SIMD_FN float xl_vhmin_ps_256(__m256 v) {",
    "    __m128 lo = _mm256_castps256_ps128(v);",
    "    __m128 hi = _mm256_extractf128_ps(v, 1);",
    "    __m128 m = _mm_min_ps(lo, hi);",
    "    m = _mm_min_ps(m, _mm_movehl_ps(m, m));",
    "    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));",
    "    return _mm_cvtss_f32(m);",
    "}",
    "XL_SIMD_FN double xl_vhadd_pd_256(__m256d v) {",
    "    __m128d lo = _mm256_castpd256_pd128(v);",
    "    __m128d hi = _mm256_extractf128_pd(v, 1);",
    "    __m128d s = _mm_add_pd(lo, hi);",
    "    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));",
    "    return _mm_cvtsd_f64(s);",
    "}",
    "XL_SIMD_FN double xl_vhmax_pd_256(__m256d v) {",
    "    __m128d lo = _mm256_castpd256_pd128(v);",
    "    __m128d hi = _mm256_extractf128_pd(v, 1);",
    "    __m128d m = _mm_max_pd(lo, hi);",
    "    m = _mm_max_sd(m, _mm_unpackhi_pd(m, m));",
    "    return _mm_cvtsd_f64(m);",
    "}",
    "XL_SIMD_FN double xl_vhmin_pd_256(__m256d v) {",
    "    __m128d lo = _mm256_castpd256_pd128(v);",
    "    __m128d hi = _mm256_extractf128_pd(v, 1);",
    "    __m128d m = _mm_min_pd(lo, hi);",
    "    m = _mm_min_sd(m, _mm_unpackhi_pd(m, m));",
    "    return _mm_cvtsd_f64(m);",
    "}",
    "XL_SIMD_FN int32_t xl_vhadd_epi32_256(__m256i v) {",
    "    __m128i lo = _mm256_castsi256_si128(v);",
    "    __m128i hi = _mm256_extracti128_si256(v, 1);",
    "    __m128i s = _mm_add_epi32(lo, hi);",
    "    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));",
    "    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));",
    "    return _mm_cvtsi128_si32(s);",
    "}",
    "XL_SIMD_FN int32_t xl_vhmax_epi32_256(__m256i v) {",
    "    __m128i lo = _mm256_castsi256_si128(v);",
    "    __m128i hi = _mm256_extracti128_si256(v, 1);",
    "    __m128i m = _mm_max_epi32(lo, hi);",
    "    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4E));",
    "    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xB1));",
    "    return _mm_cvtsi128_si32(m);",
    "}",
    "XL_SIMD_FN int32_t xl_vhmin_epi32_256(__m256i v) {",
    "    __m128i lo = _mm256_castsi256_si128(v);",
    "    __m128i hi = _mm256_extracti128_si256(v, 1);",
    "    __m128i m = _mm_min_epi32(lo, hi);",
    "    m = _mm_min_epi32(m, _mm_shuffle_epi32(m, 0x4E));",
    "    m = _mm_min_epi32(m, _mm_shuffle_epi32(m, 0xB1));",
    "    return _mm_cvtsi128_si32(m);",
    "}",
    "XL_SIMD_FN __m256 xl_vcvtepu32_ps_256(__m256i v) {",
    "    __m256i lo = _mm256_and_si256(v, _mm256_set1_epi32(0xFFFF));",
    "    __m256i hi = _mm256_srli_epi32(v, 16);",
    "    return xl_vfmadd_ps_256(_mm256_cvtepi32_ps(hi), _mm256_set1_ps(65536.0f), _mm256_cvtepi32_ps(lo));",
    "}",
    "XL_SIMD_FN __m256 xl_vexp_fast_256(__m256 x) {",
    "    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));",
    "    __m256 n = _mm256_floor_ps(xl_vfmadd_ps_256(x, _mm256_set1_ps(1.4426950408889634f), _mm256_set1_ps(0.5f)));",
    "    __m256 r = xl_vfnmadd_ps_256(n, _mm256_set1_ps(1.428606765330187e-6f), xl_vfnmadd_ps_256(n, _mm256_set1_ps(0.693145751953125f), x));",
    "    __m256 p = xl_vfmadd_ps_256(_mm256_set1_ps(0.0001984127f), r, _mm256_set1_ps(0.0013888889f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(0.008333333f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(0.041666667f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(0.16666667f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(0.5f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(1.0f));",
    "    p = xl_vfmadd_ps_256(p, r, _mm256_set1_ps(1.0f));",
    "    __m256i ki = _mm256_max_epi32(_mm256_set1_epi32(-126), _mm256_min_epi32(_mm256_set1_epi32(127), _mm256_cvttps_epi32(n)));",
    "    __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));",
    "    return _mm256_mul_ps(p, pow2);",
    "}",
    "XL_SIMD_FN __m256 xl_vtanh_fast_256(__m256 x) {",
    "    x = _mm256_max_ps(_mm256_set1_ps(-15.0f), _mm256_min_ps(_mm256_set1_ps(15.0f), x));",
    "    __m256 e = xl_vexp_fast_256(_mm256_add_ps(x, x));",
    "    __m256 v1 = _mm256_set1_ps(1.0f);",
    "    return _mm256_div_ps(_mm256_sub_ps(e, v1), _mm256_add_ps(e, v1));",
    "}",
    "XL_SIMD_FN __m256 xl_vsigmoid_fast_256(__m256 x) {",
    "    __m256 v1 = _mm256_set1_ps(1.0f);",
    "    __m256 nx = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));",
    "    return _mm256_div_ps(v1, _mm256_add_ps(v1, xl_vexp_fast_256(nx)));",
    "}",
    "XL_SIMD_FN __m256 xl_vsilu_fast_256(__m256 x) {",
    "    return _mm256_mul_ps(x, xl_vsigmoid_fast_256(x));",
    "}",
    "XL_SIMD_FN __m256 xl_vgelu_fast_256(__m256 x) {",
    "    __m256 x2 = _mm256_mul_ps(x, x);",
    "    __m256 u = _mm256_mul_ps(_mm256_set1_ps(0.7978845608f), xl_vfmadd_ps_256(_mm256_mul_ps(_mm256_set1_ps(0.044715f), x), x2, x));",
    "    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_add_ps(_mm256_set1_ps(1.0f), xl_vtanh_fast_256(u)));",
    "}",
    "XL_SIMD_FN __m256i xl_vf32_to_bf16_256(__m256 x) {",
    "    __m256i u = _mm256_castps_si256(x);",
    "    __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));",
    "    __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));",
    "    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));",
    "    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);",
    "    __m256i rne = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);",
    "    __m256i nan_v = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));",
    "    return _mm256_blendv_epi8(rne, nan_v, is_nan);",
    "}",
    "#elif defined(__ARM_NEON)",
    "#include <arm_neon.h>",
    "XL_SIMD_FN float32x4_t xl_vround_f32(float32x4_t v) {",
    "    uint32x4_t h = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x80000000u)),",
    "                             vdupq_n_u32(0x3f000000u));",
    "    return vcvtq_f32_s32(vcvtq_s32_f32(vaddq_f32(v, vreinterpretq_f32_u32(h))));",
    "}",
    "XL_SIMD_FN float32x4_t xl_vfloor_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vrndmq_f32(v);",
    "#else",
    "    float32x4_t t = vcvtq_f32_s32(vcvtq_s32_f32(v));",
    "    uint32x4_t m = vcgtq_f32(t, v);",
    "    return vsubq_f32(t, vreinterpretq_f32_u32(vandq_u32(m, vreinterpretq_u32_f32(vdupq_n_f32(1.0f)))));",
    "#endif",
    "}",
    "XL_SIMD_FN float32x4_t xl_vfmadd_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmaq_f32(c, a, b);",
    "#else",
    "    return vaddq_f32(vmulq_f32(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN float32x4_t xl_vfmsub_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmaq_f32(vnegq_f32(c), a, b);",
    "#else",
    "    return vsubq_f32(vmulq_f32(a, b), c);",
    "#endif",
    "}",
    "XL_SIMD_FN float32x4_t xl_vfnmadd_f32(float32x4_t a, float32x4_t b, float32x4_t c) {",
    "#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)",
    "    return vfmsq_f32(c, a, b);",
    "#else",
    "    return vsubq_f32(c, vmulq_f32(a, b));",
    "#endif",
    "}",
    "XL_SIMD_FN float32x4_t xl_vsqrt_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vsqrtq_f32(v);",
    "#else",
    "    float t[4]; vst1q_f32(t, v);",
    "    for (int k = 0; k < 4; ++k) t[k] = sqrtf(t[k]);",
    "    return vld1q_f32(t);",
    "#endif",
    "}",
    "XL_SIMD_FN float32x4_t xl_vexp_fast_neon(float32x4_t x) {",
    "    x = vmaxq_f32(vdupq_n_f32(-87.0f), vminq_f32(vdupq_n_f32(88.0f), x));",
    "    float32x4_t n = xl_vfloor_f32(xl_vfmadd_f32(x, vdupq_n_f32(1.4426950408889634f), vdupq_n_f32(0.5f)));",
    "    float32x4_t r = xl_vfnmadd_f32(n, vdupq_n_f32(1.428606765330187e-6f), xl_vfnmadd_f32(n, vdupq_n_f32(0.693145751953125f), x));",
    "    float32x4_t p = xl_vfmadd_f32(vdupq_n_f32(0.0001984127f), r, vdupq_n_f32(0.0013888889f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(0.008333333f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(0.041666667f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(0.16666667f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(0.5f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(1.0f));",
    "    p = xl_vfmadd_f32(p, r, vdupq_n_f32(1.0f));",
    "    int32x4_t ki = vmaxq_s32(vdupq_n_s32(-126), vminq_s32(vdupq_n_s32(127), vcvtq_s32_f32(n)));",
    "    float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));",
    "    return vmulq_f32(p, pow2);",
    "}",
    "XL_SIMD_FN float32x4_t xl_vtanh_fast_neon(float32x4_t x) {",
    "    x = vmaxq_f32(vdupq_n_f32(-15.0f), vminq_f32(vdupq_n_f32(15.0f), x));",
    "    float32x4_t e = xl_vexp_fast_neon(vaddq_f32(x, x));",
    "    float32x4_t v1 = vdupq_n_f32(1.0f);",
    "    return vdivq_f32(vsubq_f32(e, v1), vaddq_f32(e, v1));",
    "}",
    "XL_SIMD_FN float32x4_t xl_vsigmoid_fast_neon(float32x4_t x) {",
    "    float32x4_t v1 = vdupq_n_f32(1.0f);",
    "    return vdivq_f32(v1, vaddq_f32(v1, xl_vexp_fast_neon(vnegq_f32(x))));",
    "}",
    "XL_SIMD_FN float32x4_t xl_vsilu_fast_neon(float32x4_t x) {",
    "    return vmulq_f32(x, xl_vsigmoid_fast_neon(x));",
    "}",
    "XL_SIMD_FN float32x4_t xl_vgelu_fast_neon(float32x4_t x) {",
    "    float32x4_t x2 = vmulq_f32(x, x);",
    "    float32x4_t u = vmulq_f32(vdupq_n_f32(0.7978845608f), xl_vfmadd_f32(vmulq_f32(vdupq_n_f32(0.044715f), x), x2, x));",
    "    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), x), vaddq_f32(vdupq_n_f32(1.0f), xl_vtanh_fast_neon(u)));",
    "}",
    "XL_SIMD_FN int32x4_t xl_vload_i8x4_s32(const int8_t *p) {",
    "    uint32_t w; memcpy(&w, p, 4);",
    "    int8x8_t v8 = vreinterpret_s8_u32(vdup_n_u32(w));",
    "    return vmovl_s16(vget_low_s16(vmovl_s8(v8)));",
    "}",
    "XL_SIMD_FN uint32x4_t xl_vf32_to_bf16_neon(float32x4_t x) {",
    "    uint32x4_t u = vreinterpretq_u32_f32(x);",
    "    uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFFu));",
    "    uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000u));",
    "    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));",
    "    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), lsb);",
    "    uint32x4_t rne = vshrq_n_u32(vaddq_u32(u, bias), 16);",
    "    uint32x4_t nan_v = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040u));",
    "    return vbslq_u32(is_nan, nan_v, rne);",
    "}",
    "XL_SIMD_FN float xl_vhadd_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vaddvq_f32(v);",
    "#else",
    "    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));",
    "    return vget_lane_f32(vpadd_f32(s, s), 0);",
    "#endif",
    "}",
    "XL_SIMD_FN float xl_vhmax_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vmaxvq_f32(v);",
    "#else",
    "    float32x2_t m = vmax_f32(vget_low_f32(v), vget_high_f32(v));",
    "    return vget_lane_f32(vpmax_f32(m, m), 0);",
    "#endif",
    "}",
    "XL_SIMD_FN float xl_vhmin_f32(float32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vminvq_f32(v);",
    "#else",
    "    float32x2_t m = vmin_f32(vget_low_f32(v), vget_high_f32(v));",
    "    return vget_lane_f32(vpmin_f32(m, m), 0);",
    "#endif",
    "}",
    "XL_SIMD_FN int32_t xl_vhadd_s32(int32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vaddvq_s32(v);",
    "#else",
    "    int32x2_t s = vadd_s32(vget_low_s32(v), vget_high_s32(v));",
    "    return vget_lane_s32(vpadd_s32(s, s), 0);",
    "#endif",
    "}",
    "XL_SIMD_FN int32_t xl_vhmax_s32(int32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vmaxvq_s32(v);",
    "#else",
    "    int32x2_t m = vmax_s32(vget_low_s32(v), vget_high_s32(v));",
    "    return vget_lane_s32(vpmax_s32(m, m), 0);",
    "#endif",
    "}",
    "XL_SIMD_FN int32_t xl_vhmin_s32(int32x4_t v) {",
    "#if defined(__aarch64__)",
    "    return vminvq_s32(v);",
    "#else",
    "    int32x2_t m = vmin_s32(vget_low_s32(v), vget_high_s32(v));",
    "    return vget_lane_s32(vpmin_s32(m, m), 0);",
    "#endif",
    "}",
    "#if defined(__aarch64__)",
    "XL_SIMD_FN float64x2_t xl_vfmadd_f64(float64x2_t a, float64x2_t b, float64x2_t c) { return vfmaq_f64(c, a, b); }",
    "XL_SIMD_FN float64x2_t xl_vfmsub_f64(float64x2_t a, float64x2_t b, float64x2_t c) { return vfmaq_f64(vnegq_f64(c), a, b); }",
    "XL_SIMD_FN float64x2_t xl_vfnmadd_f64(float64x2_t a, float64x2_t b, float64x2_t c) { return vfmsq_f64(c, a, b); }",
    "XL_SIMD_FN double xl_vhadd_f64(float64x2_t v) { return vaddvq_f64(v); }",
    "XL_SIMD_FN double xl_vhmax_f64(float64x2_t v) { return vmaxvq_f64(v); }",
    "XL_SIMD_FN double xl_vhmin_f64(float64x2_t v) { return vminvq_f64(v); }",
    "#endif",
    "#elif defined(__wasm_simd128__)",
    "#include <wasm_simd128.h>",
    *_WASM128_SIMD_HELPERS,
    "#endif",
]

VLANES = {"avx512": 16, "avx2": 8, "neon": 4, "wasm128": 4}
VLANES_F64 = {"avx512": 8, "avx2": 4, "neon": 2, "wasm128": 2}
VLANES_I8DOT = {"avx512bw": 32, "avx2": 16, "neon": 8, "wasm128": 8}


def _dim_c(d: int | str) -> str:
    return str(d) if isinstance(d, int) else f"(size_t)({d})"


def _stride_expr(dims: tuple[int | str, ...]) -> str:
    if not dims:
        return "1"
    if all(isinstance(d, int) for d in dims):
        p = 1
        for d in dims:
            p *= int(d)
        return str(p)
    parts = [str(d) if isinstance(d, int) else f"(size_t)({d})" for d in dims]
    return "(" + " * ".join(parts) + ")"


class Codegen:
    def __init__(
        self,
        prog: Program,
        checker: Checker,
        *,
        bounds_check: bool = False,
        line_directives: bool = False,
    ):
        self.prog = prog
        self.ck = checker
        self.bounds_check = bounds_check
        self.line_directives = line_directives
        self._cur_file: Optional[str] = None
        self._last_line_loc: tuple[Optional[str], Optional[int]] = (None, None)
        self.analyzer = LoopAnalyzer(prog, checker)
        self.lines: list[str] = []
        self.ind = 0
        self.used = collect_names(prog)
        self.fn_attrs: dict[str, Any] = {}
        self.used_stream = False
        self.simd = False
        self._in_parallel_det = False
        self._freivalds_info: Optional[tuple[str, str, str, str, str, str, str]] = None
        self._fn_ret = Type("void")
        self._kulisch_accs: dict[str, tuple[str, str]] = {}
        self._kulisch_declared: set[str] = set()
        self._kulisch_raw_depth: int = 0
        self._kulisch_exact: bool = False
        self._ren: dict[str, str] = {}
        self.certs: Optional[list[dict[str, Any]]] = None
        self.fn_asts: dict[str, Fn] = {
            d.name: d for d in prog.decls
            if isinstance(d, Fn) and not d.extern and not d.generics
        }
        self.pure_u8_f32: set[str] = {
            name for name, fn in self.fn_asts.items() if self._is_pure_u8_f32(fn)
        }
        self.bf16_rne_fns: set[str] = {
            name for name, fn in self.fn_asts.items() if self._is_bf16_rne_fn(fn)
        }
        self.struct_align: dict[str, int] = {
            d.name: d.align for d in prog.decls if isinstance(d, StructDecl) and d.align
        }
        self.fn_facts: dict[str, dict[str, Any]] = {}
        self._cur_loops: list[dict[str, Any]] = []
        self._cur_while_loops: int = 0
        self._recording_facts: bool = True

    def _record_loop(self, entry: dict[str, Any]) -> None:
        if self._recording_facts:
            self._cur_loops.append(entry)

    def _cond_expr(self, e: Node) -> str:
        s = self.expr(e)
        if isinstance(e, Bin) and s.startswith("(") and s.endswith(")"):
            depth = 0
            balanced = True
            for idx, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(s) - 1:
                        balanced = False
                        break
            if balanced and depth == 0:
                return s[1:-1]
        return s

    def _is_pure_expr(self, e: Optional[Node], seen_calls: Optional[set[str]] = None) -> bool:
        if e is None:
            return True
        if isinstance(e, (Num, BoolLit, StrLit, Ident)):
            return True
        if isinstance(e, (Cast, Un, AddrOf)):
            return self._is_pure_expr(e.expr, seen_calls)
        if isinstance(e, Bin):
            return self._is_pure_expr(e.left, seen_calls) and self._is_pure_expr(e.right, seen_calls)
        if isinstance(e, Ternary):
            return (
                self._is_pure_expr(e.cond, seen_calls)
                and self._is_pure_expr(e.a, seen_calls)
                and self._is_pure_expr(e.b, seen_calls)
            )
        if isinstance(e, Index):
            return self._is_pure_expr(e.base, seen_calls) and all(
                self._is_pure_expr(x, seen_calls) for x in e.indices
            )
        if isinstance(e, Field):
            return self._is_pure_expr(e.base, seen_calls)
        if isinstance(e, Call):
            if e.name in STR_FNS or e.name in HEAP_FNS or e.name in ("print", "newline"):
                return False
            if e.name in self.ck.fns:
                return False
            return all(self._is_pure_expr(a, seen_calls) for a in e.args)
        return False

    def _is_pure_block(self, b: Block, locals_: set[str]) -> bool:
        cur = set(locals_)
        for st in b.stmts:
            if isinstance(st, Let):
                if not self._is_pure_expr(st.expr):
                    return False
                cur.add(st.name)
            elif isinstance(st, Assign):
                t = st.target
                while isinstance(t, (Index, Field)):
                    t = t.base
                if not isinstance(t, Ident) or t.name not in cur:
                    return False
                if not self._is_pure_expr(st.expr):
                    return False
            elif isinstance(st, If):
                if not self._is_pure_expr(st.cond) or not self._is_pure_block(st.then, cur):
                    return False
                if st.otherwise is not None:
                    if isinstance(st.otherwise, If):
                        if not self._is_pure_block(Block([st.otherwise]), cur):
                            return False
                    elif not self._is_pure_block(st.otherwise, cur):
                        return False
            elif isinstance(st, (While, For)):
                return False
            elif isinstance(st, Return):
                if not self._is_pure_expr(st.expr):
                    return False
            elif isinstance(st, (Break, Continue, StaticAssert)):
                continue
            elif isinstance(st, ExprStmt):
                if not self._is_pure_expr(st.expr):
                    return False
            else:
                return False
        return True

    def _is_pure_u8_f32(self, fn: Fn) -> bool:
        sig = self.ck.fns.get(fn.name)
        if sig is None:
            return False
        params, ret = sig
        if len(params) != 1:
            return False
        pt = params[0][1]
        if pt.base != "u8" or pt.is_array or pt.ptr:
            return False
        if ret.base != "f32" or ret.is_array or ret.ptr:
            return False
        return self._is_pure_block(fn.body, {params[0][0]})

    def _is_bf16_rne_fn(self, fn: Fn) -> bool:
        sig = self.ck.fns.get(fn.name)
        if sig is None:
            return False
        params, ret = sig
        if len(params) != 1:
            return False
        pname, pt = params[0]
        if pt.base != "f32" or pt.is_array or pt.ptr:
            return False
        if ret.base not in ("u16", "u32") or ret.is_array or ret.ptr:
            return False
        stmts = fn.body.stmts
        if len(stmts) != 4:
            return False

        def is_int_lit(node: Node, val: int) -> bool:
            return isinstance(node, Num) and not num_is_float(node.raw) and int(node.raw, 0) == val

        def unwrap_u16(node: Node) -> Node:
            if isinstance(node, Cast) and node.type.base == "u16":
                return node.expr
            return node

        def is_rne(node: Node, uname: str) -> bool:
            # (u + 0x7FFF + ((u >> 16) & 1)) >> 16
            if not (isinstance(node, Bin) and node.op == ">>" and is_int_lit(node.right, 16)):
                return False
            add2 = node.left
            if not (isinstance(add2, Bin) and add2.op == "+"):
                return False
            add1, lsb = add2.left, add2.right
            if not (isinstance(add1, Bin) and add1.op == "+" and isinstance(add1.left, Ident) and add1.left.name == uname and is_int_lit(add1.right, 0x7FFF)):
                return False
            if not (isinstance(lsb, Bin) and lsb.op == "&" and is_int_lit(lsb.right, 1)):
                return False
            sh = lsb.left
            return isinstance(sh, Bin) and sh.op == ">>" and isinstance(sh.left, Ident) and sh.left.name == uname and is_int_lit(sh.right, 16)

        def is_nan_cond(node: Node, uname: str) -> bool:
            # ((u & 0x7F800000) == 0x7F800000) && ((u & 0x007FFFFF) != 0)
            if not (isinstance(node, Bin) and node.op == "&&"):
                return False
            c1, c2 = node.left, node.right
            if not (isinstance(c1, Bin) and c1.op == "==" and is_int_lit(c1.right, 0x7F800000)):
                return False
            if not (isinstance(c1.left, Bin) and c1.left.op == "&" and isinstance(c1.left.left, Ident) and c1.left.left.name == uname and is_int_lit(c1.left.right, 0x7F800000)):
                return False
            if not (isinstance(c2, Bin) and c2.op == "!=" and is_int_lit(c2.right, 0)):
                return False
            return isinstance(c2.left, Bin) and c2.left.op == "&" and isinstance(c2.left.left, Ident) and c2.left.left.name == uname and is_int_lit(c2.left.right, 0x007FFFFF)

        def is_nan_val(node: Node, uname: str, rname: Optional[str]) -> bool:
            # ((u >> 16) | 0x0040) or (r | 0x0040)
            if not (isinstance(node, Bin) and node.op == "|" and is_int_lit(node.right, 0x0040)):
                return False
            if rname is not None and isinstance(node.left, Ident) and node.left.name == rname:
                return True
            sh = node.left
            return isinstance(sh, Bin) and sh.op == ">>" and isinstance(sh.left, Ident) and sh.left.name == uname and is_int_lit(sh.right, 16)

        st0 = stmts[0]
        if not (isinstance(st0, Let) and isinstance(st0.expr, Call) and st0.expr.name == "bits_f32" and len(st0.expr.args) == 1 and isinstance(st0.expr.args[0], Ident) and st0.expr.args[0].name == pname):
            return False
        uname = st0.name

        # Form A: let r = rne; let nan = ...; return nan ? nan_val : r
        st1, st2, st3 = stmts[1], stmts[2], stmts[3]
        if isinstance(st1, Let) and st1.expr is not None and is_rne(st1.expr, uname):
            if isinstance(st2, Let) and st2.expr is not None and is_nan_cond(st2.expr, uname):
                if isinstance(st3, Return) and st3.expr is not None:
                    ret_e = unwrap_u16(st3.expr)
                    if (
                        isinstance(ret_e, Ternary)
                        and isinstance(ret_e.cond, Ident) and ret_e.cond.name == st2.name
                        and is_nan_val(ret_e.a, uname, st1.name)
                        and isinstance(ret_e.b, Ident) and ret_e.b.name == st1.name
                    ):
                        return True
        # Form B: let nan = ...; if nan { return u16((u >> 16) | 0x0040) }; return u16(rne)
        if isinstance(st1, Let) and st1.expr is not None and is_nan_cond(st1.expr, uname):
            if (
                isinstance(st2, If) and st2.otherwise is None
                and isinstance(st2.cond, Ident) and st2.cond.name == st1.name
                and len(st2.then.stmts) == 1 and isinstance(st2.then.stmts[0], Return)
                and st2.then.stmts[0].expr is not None
                and is_nan_val(unwrap_u16(st2.then.stmts[0].expr), uname, None)
                and isinstance(st3, Return) and st3.expr is not None
                and is_rne(unwrap_u16(st3.expr), uname)
            ):
                return True
        return False

    def _const_num_or_none(self, e: Node) -> Optional[float]:
        if isinstance(e, Un) and e.op == "-":
            inner = self._const_num_or_none(e.expr)
            return -inner if inner is not None else None
        if isinstance(e, Un) and e.op == "+":
            return self._const_num_or_none(e.expr)
        if isinstance(e, Num):
            try:
                return float(e.raw) if num_is_float(e.raw) else float(int(e.raw, 0))
            except ValueError:
                return None
        try:
            v = self.ck.eval_const(e)
        except XLError:
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return None

    def _is_i8_clamped(self, e: Node, safe_vars: set[str]) -> bool:
        if isinstance(e, Ident):
            return e.name in safe_vars
        if isinstance(e, Num):
            v = self._const_num_or_none(e)
            return v is not None and -128.0 <= v <= 127.0
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type, allow_dynamic=False)
            if t.base in ("i8", "i32", "f32", "f64"):
                return self._is_i8_clamped(e.expr, safe_vars)
            return False
        if isinstance(e, Call) and e.name == "clamp" and len(e.args) == 3:
            lo = self._const_num_or_none(e.args[1])
            hi = self._const_num_or_none(e.args[2])
            return lo is not None and hi is not None and lo >= -128.0 and hi <= 127.0
        if isinstance(e, Call) and e.name == "round" and len(e.args) == 1:
            return self._is_i8_clamped(e.args[0], safe_vars)
        return False

    def _index_base_name(self, e: Index) -> Optional[str]:
        cur: Node = e.base
        while isinstance(cur, (Index, Field)):
            cur = cur.base
        return cur.name if isinstance(cur, Ident) else None

    def _index_key(self, e: Index) -> str:
        return self.expr(e)

    def _body_uses_f64(self, body: Block) -> bool:
        def walk_node(node: Any) -> bool:
            if isinstance(node, Node):
                ty = getattr(node, "ty", None)
                if ty is not None and ty.base == "f64":
                    return True
                if isinstance(node, Let) and node.type_ref is not None and node.type_ref.base == "f64":
                    return True
                if isinstance(node, Cast) and node.type.base == "f64":
                    return True
                for k, v in vars(node).items():
                    if not k.startswith("_") and k != "ty" and walk_node(v):
                        return True
            elif isinstance(node, (list, tuple)):
                return any(walk_node(v) for v in node)
            return False
        return walk_node(body)

    def _match_i8_dot(self, body: Block, var: str) -> Optional[tuple[str, Index, Index]]:
        """Match single-stmt `acc += i32(a[.., var]) * i32(b[.., var])` with i8 inputs and i32 acc."""
        if len(body.stmts) != 1:
            return None
        st = body.stmts[0]
        if not (isinstance(st, Assign) and isinstance(st.target, Ident)):
            return None
        if st.target.ty is None or st.target.ty.base != "i32" or st.target.ty.is_array or st.target.ty.ptr:
            return None
        acc_name = st.target.name
        rhs: Optional[Node] = None
        if st.op == "+=":
            rhs = st.expr
        elif st.op == "=" and isinstance(st.expr, Bin) and st.expr.op == "+":
            if isinstance(st.expr.left, Ident) and st.expr.left.name == acc_name:
                rhs = st.expr.right
            elif isinstance(st.expr.right, Ident) and st.expr.right.name == acc_name:
                rhs = st.expr.left
        if rhs is None or not (isinstance(rhs, Bin) and rhs.op == "*"):
            return None

        def unwrap_i8_index(node: Node) -> Optional[Index]:
            if isinstance(node, Cast) and node.type.base == "i32":
                node = node.expr
            if isinstance(node, Index) and node.ty is not None and node.ty.base == "i8" and not node.ty.is_array and not node.ty.ptr:
                return node
            return None

        ix_a = unwrap_i8_index(rhs.left)
        ix_b = unwrap_i8_index(rhs.right)
        if ix_a is None or ix_b is None:
            return None
        if acc_name == var or acc_name in collect_names(rhs):
            return None
        return (acc_name, ix_a, ix_b)

    def _is_aligned_index(
        self, e: Index, isa: str, var: str, elem_bytes: int, loop_start_const: Optional[int]
    ) -> bool:
        req = 64 if isa == "avx512" else (32 if isa == "avx2" else 0)
        if req == 0 or loop_start_const is None or (loop_start_const * elem_bytes) % req != 0:
            return False
        if not isinstance(e.base, Field):
            return False
        sty = e.base.base.ty
        if sty is None or sty.base not in self.struct_align:
            return False
        if self.struct_align[sty.base] < req:
            return False
        base_ty = e.base.ty
        if base_ty is None or not e.indices:
            return False
        # Check leading dimension strides are constant multiples of req bytes
        for k in range(len(e.indices) - 1):
            stride_dims = base_ty.dims[k + 1:]
            if not all(isinstance(d, int) for d in stride_dims):
                return False
            stride_elems = 1
            for d in stride_dims:
                stride_elems *= int(d)
            if (stride_elems * elem_bytes) % req != 0:
                return False
        # Check last index offset is 0 or constant multiple of req bytes
        last = e.indices[-1]
        if isinstance(last, Ident) and last.name == var:
            return True
        if isinstance(last, Bin) and last.op == "+":
            other = last.left if (isinstance(last.right, Ident) and last.right.name == var) else (
                last.right if (isinstance(last.left, Ident) and last.left.name == var) else None
            )
            if other is None:
                return False
            cv = self._const_int_or_none(other)
            return cv is not None and (cv * elem_bytes) % req == 0
        return False

    def fresh(self, base: str) -> str:
        name, k = base, 0
        while name in self.used:
            k += 1
            name = f"{base}_{k}"
        self.used.add(name)
        return name

    def emit(self, s: str = "") -> None:
        self.lines.append("    " * self.ind + s)

    def ctype(self, t: Type) -> str:
        if t.base in CTYPE:
            base = CTYPE[t.base]
        elif t.base in self.ck.structs:
            base = t.base
        else:
            raise XLError(f"codegen: unknown type {t.base!r}")
        return base + (" *" if t.ptr else "")

    def is_struct_value(self, t: Type) -> bool:
        return not t.ptr and not t.dims and t.base in self.ck.structs

    def param_decl(self, name: str, t: Type, restrict: bool = True) -> str:
        r = "restrict " if restrict else ""
        if t.is_array:
            return f"{self.ctype(t)}{r}{name}" if t.ptr else f"{self.ctype(t)} *{r}{name}"
        return f"{self.ctype(t)} {name}"

    def gen_struct(self, d: StructDecl) -> list[str]:
        if d.packed:
            fmt_comment = f' /* @packed("{d.pack_fmt}") */' if d.pack_fmt else ""
            lines = [f"typedef struct __attribute__((packed)) {d.name} {{{fmt_comment}"]
            for fname, ft in self.ck.structs[d.name].items():
                if ft.is_array:
                    lines.append(f"    {self.ctype(ft)} {fname}[{ft.flat}];")
                else:
                    lines.append(f"    {self.ctype(ft)} {fname};")
            lines.append(f"}} {d.name};")
            return lines
        attr = f" __attribute__((aligned({d.align})))" if d.align else ""
        lines = []
        if d.soa:
            up = d.name.upper()
            lines.append(f"#define XL_SOA_{up}_ROWS {d.soa_rows}u")
            lines.append(f"#define XL_SOA_{up}_ALIGN {d.soa_align}u")
            lines.append(f"typedef struct {d.name} {{ /* @soa(align={d.soa_align}, rows={d.soa_rows}) */")
        else:
            lines.append(f"typedef struct {d.name} {{")
        for fname, ft in self.ck.structs[d.name].items():
            if ft.is_array:
                lines.append(f"    {self.ctype(ft)} {fname}[{ft.flat}]{attr};")
            else:
                lines.append(f"    {self.ctype(ft)} {fname}{attr};")
        lines.append(f"}} {d.name};")
        return lines

    def spec_name(self, fn: Fn, binds: dict[str, int]) -> str:
        return fn.name + "__gen_" + "_".join(f"{g}{binds[g]}" for g in fn.generics)

    def specializations(self) -> list[tuple[Fn, dict[str, int], str, list[tuple[str, Type]], Type]]:
        out = []
        for fn in self.prog.decls:
            if not (isinstance(fn, Fn) and fn.generics):
                continue
            entries = sorted(
                ((k, sig) for k, sig in self.ck.instances.items() if k[0] == fn.name),
                key=lambda kv: kv[0][1],
            )
            for key, sig in entries:
                binds = dict(zip(fn.generics, key[1]))
                out.append((fn, binds, self.spec_name(fn, binds), sig[0], sig[1]))
        return out

    def generate(self) -> str:
        fns: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                fns.extend(self.gen_fn(d))
                fns.append("")
        specs = self.specializations()
        clash = {s[2] for s in specs} & (set(self.ck.fns) | set(self.ck.gfns))
        if clash:
            raise XLError(
                f"function name {sorted(clash)[0]!r} collides with a generated "
                "generic specialization (the `__gen_` suffix is reserved)"
            )
        spec_fns: list[str] = []
        for fn, binds, name, _, _ in specs:
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                spec_fns.extend(self.gen_fn(fn, cname=name, params=params, ret=ret))
            finally:
                self.ck.genv = old
            spec_fns.append("")
        out = [
            "/* generated by xlc v2.0 - do not edit */",
            '#include "xl_runtime.h"',
        ]
        if self.bounds_check:
            out.append("#define XL_BOUNDS_CHECK 1")
        if self.simd:
            out.extend(SIMD_PREAMBLE)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        out.append("")
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t, restrict=False) for n, t in params) or "void"
                out.append(f"extern {self.ctype(ret)} {d.name}({sig});")
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                quals = "XL_EXPORT " if ("export" in d.attrs or "prop" in d.attrs) else "static inline "
                out.append(f"{quals}{self.ctype(ret)} xl_{d.name}({sig});")
        for fn, _, name, params, ret in specs:
            sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
            quals = "XL_EXPORT " if ("export" in fn.attrs or "prop" in fn.attrs) else "static inline "
            out.append(f"{quals}{self.ctype(ret)} xl_{name}({sig});")
        out.append("")
        out.extend(fns)
        out.extend(spec_fns)
        return "\n".join(out) + "\n"

    def _freivalds_spec(
        self, fn: Fn, params: list[tuple[str, Type]]
    ) -> Optional[tuple[str, str, str, str, str, str, str]]:
        if "verify_freivalds" not in fn.attrs:
            return None
        f32_2d = [(n, t) for n, t in params if t.is_array and t.base == "f32" and len(t.dims) == 2]
        i64_2d = [(n, t) for n, t in params if t.is_array and t.base in ("i64", "u64") and len(t.dims) == 2]
        if len(f32_2d) >= 3:
            (cn, ct), (an, at), (bn, bt) = f32_2d[0], f32_2d[1], f32_2d[2]
            mode = "f32"
        elif len(i64_2d) >= 3:
            (cn, ct), (an, at), (bn, bt) = i64_2d[0], i64_2d[1], i64_2d[2]
            mode = i64_2d[0][1].base
        else:
            raise XLError(
                "@verify_freivalds requires 3 2-D f32 or i64/u64 tensor parameters (C, A, B)",
                fn.line, fn.col,
            )
        args = fn.attrs["verify_freivalds"]
        if len(args) == 3:
            m = self.ck.eval_const(args[0])
            k = self.ck.eval_const(args[1])
            n = self.ck.eval_const(args[2])
            if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (m, k, n)):
                raise XLError("@verify_freivalds dimensions must be positive integers", fn.line, fn.col)
            return (cn, an, bn, str(m), str(k), str(n), mode)
        m, n = ct.dims
        m2, k = at.dims
        k2, n2 = bt.dims
        if m != m2 or k != k2 or n != n2:
            raise XLError(
                f"@verify_freivalds shape mismatch: C[{m},{n}] vs A[{m2},{k}] * B[{k2},{n2}]",
                fn.line, fn.col,
            )
        return (cn, an, bn, str(m), str(k), str(n), mode)

    def _persistent_deadline(self, fn: Fn) -> Optional[float]:
        if "persistent" not in fn.attrs:
            return None
        args = fn.attrs["persistent"]
        if len(args) == 0:
            return 86400.0
        val = self.ck.eval_const(args[0])
        if not isinstance(val, (int, float)) or isinstance(val, bool) or float(val) <= 0.0:
            raise XLError("@persistent deadline_s must be a positive number", fn.line, fn.col)
        return float(val)

    def _packed_fmt(self, fn: Fn) -> Optional[str]:
        if "packed" not in fn.attrs:
            return None
        args = fn.attrs["packed"]
        return args[0].value if args else "raw"

    def _warp_reduce_width(self, fn: Fn) -> Optional[int]:
        if "warp_reduce" not in fn.attrs:
            return None
        args = fn.attrs["warp_reduce"]
        return int(self.ck.eval_const(args[0])) if args else 32

    def _match_kulisch_update(self, s: Assign) -> Optional[tuple[str, str, Node]]:
        if not isinstance(s.target, Ident):
            return None
        name = s.target.name
        if s.op == "+=":
            return (name, "+", s.expr)
        if s.op == "-=":
            return (name, "-", s.expr)
        if s.op == "=" and isinstance(s.expr, Bin):
            if s.expr.op == "+":
                if isinstance(s.expr.left, Ident) and s.expr.left.name == name:
                    return (name, "+", s.expr.right)
                if isinstance(s.expr.right, Ident) and s.expr.right.name == name:
                    return (name, "+", s.expr.left)
            elif s.expr.op == "-":
                if isinstance(s.expr.left, Ident) and s.expr.left.name == name:
                    return (name, "-", s.expr.right)
        return None

    def _has_addr_of(self, node: Any, name: str) -> bool:
        if isinstance(node, AddrOf) and isinstance(node.expr, Ident) and node.expr.name == name:
            return True
        if isinstance(node, Node):
            for k, v in vars(node).items():
                if not k.startswith("_") and self._has_addr_of(v, name):
                    return True
        elif isinstance(node, (list, tuple)):
            for v in node:
                if self._has_addr_of(v, name):
                    return True
        return False

    def _find_kulisch_accs(self, fn: Fn) -> dict[str, tuple[str, str]]:
        if "kulisch" not in fn.attrs:
            return {}
        declared: dict[str, str] = {}
        updated: set[str] = set()
        for s in walk_stmts(fn.body):
            if isinstance(s, Let):
                t = (
                    self.ck.resolve(s.type_ref, allow_dynamic=False)
                    if s.type_ref is not None
                    else (s.expr.ty if s.expr is not None else None)
                )
                if t is not None and not t.is_array and not t.ptr and t.base in ("f32", "f64"):
                    declared[s.name] = t.base
            elif isinstance(s, Assign):
                m = self._match_kulisch_update(s)
                if m is not None:
                    updated.add(m[0])
        out: dict[str, tuple[str, str]] = {}
        for name in sorted(updated & set(declared)):
            if self._has_addr_of(fn.body, name):
                continue
            out[name] = (declared[name], self.fresh(f"{name}_kc"))
        return out

    def _block_updates_kulisch(self, b: Block) -> bool:
        if not self._kulisch_accs:
            return False
        for s in walk_stmts(b):
            if isinstance(s, Assign) and isinstance(s.target, Ident) and s.target.name in self._kulisch_accs:
                return True
        return False

    def _emit_kulisch_update(self, name: str, sign: str, rhs: Node) -> None:
        base, kc = self._kulisch_accs[name]
        if isinstance(rhs, Bin) and rhs.op == "*":
            a_str = self.expr(rhs.left)
            b_str = self.expr(rhs.right)
            if sign == "-":
                a_str = f"-({a_str})"
            self.emit(f"xl_kulisch_fma_{base}(&{name}, &{kc}, {a_str}, {b_str});")
        else:
            r_str = self.expr(rhs)
            if sign == "-":
                r_str = f"-({r_str})"
            self.emit(f"xl_kulisch_add_{base}(&{name}, &{kc}, {r_str});")

    def _try_emit_kulisch_exact_dot(self, s: For, env: dict[str, Type]) -> bool:
        """Lower `@kulisch("exact")` `for i in 0..N { acc += a[i] * b[i] }` to Kulisch92/32."""
        if not self._kulisch_exact:
            return False
        if self._const_int_or_none(s.start) != 0 or len(s.body.stmts) != 1:
            return False
        st = s.body.stmts[0]
        if not isinstance(st, Assign):
            return False
        m = self._match_kulisch_update(st)
        if m is None or m[1] != "+":
            return False
        acc, _, rhs = m
        at = env.get(acc)
        if at is None or at.is_array or at.ptr or at.base not in ("f32", "f64"):
            return False
        if not (isinstance(rhs, Bin) and rhs.op == "*"):
            return False
        la, rb = rhs.left, rhs.right
        if not (isinstance(la, Index) and isinstance(rb, Index)):
            return False
        if not (len(la.indices) == 1 and isinstance(la.indices[0], Ident) and la.indices[0].name == s.var):
            return False
        if not (len(rb.indices) == 1 and isinstance(rb.indices[0], Ident) and rb.indices[0].name == s.var):
            return False
        if la.ty is None or rb.ty is None or la.ty.base != rb.ty.base or la.ty.base not in ("f32", "f64"):
            return False
        elem = la.ty.base
        fn_sym = "xl_kulisch92_dot_f64" if elem == "f64" else "xl_kulisch32_dot_f32"
        end_expr = self._safe_loop_end(s.end)
        a_ptr = self.expr(la.base)
        b_ptr = self.expr(rb.base)
        if acc in self._kulisch_accs:
            base, kc = self._kulisch_accs[acc]
            self.emit(f"xl_kulisch_add_{base}(&{acc}, &{kc}, ({self.ctype(at)}){fn_sym}({a_ptr}, {b_ptr}, {end_expr}));")
        else:
            self.emit(f"{acc} += ({self.ctype(at)}){fn_sym}({a_ptr}, {b_ptr}, {end_expr});")
        return True

    def _safe_loop_end(self, e: Node) -> str:
        raw = self.expr(e)
        if e.ty is not None and is_signed_int(e.ty):
            return f"(({raw}) > 0 ? (size_t)({raw}) : (size_t)0)"
        return f"(size_t)({raw})"

    def _emit_loop_bounds(self, s: For) -> tuple[str, str]:
        """Emit safe start/end size_t temporaries (clamping negative signed bounds to 0)."""
        start_v = self.fresh("_start")
        end_v = self.fresh("_end")
        if s.start.ty is not None and is_signed_int(s.start.ty):
            sr = self.fresh("_sr")
            self.emit(f"const ptrdiff_t {sr} = (ptrdiff_t)({self.expr(s.start)});")
            self.emit(f"const size_t {start_v} = ({sr} > 0) ? (size_t){sr} : (size_t)0;")
        else:
            self.emit(f"const size_t {start_v} = (size_t)({self.expr(s.start)});")
        if s.end.ty is not None and is_signed_int(s.end.ty):
            er = self.fresh("_er")
            self.emit(f"const ptrdiff_t {er} = (ptrdiff_t)({self.expr(s.end)});")
            self.emit(f"const size_t {end_v} = ({er} > 0) ? (size_t){er} : (size_t)0;")
        else:
            self.emit(f"const size_t {end_v} = (size_t)({self.expr(s.end)});")
        return start_v, end_v

    def _match_warp_reduce_loop(self, s: For, env: dict[str, Type]) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw) and int(s.start.raw, 0) == 0):
            return None
        if len(s.body.stmts) != 1:
            return None
        st = s.body.stmts[0]
        if isinstance(st, Assign):
            m = self._match_kulisch_update(st)
            if m is not None and m[1] == "+":
                acc, _, rhs = m
                at = env.get(acc)
                if at is not None and not at.is_array and not at.ptr and at.base in ("f32", "f64"):
                    if acc not in collect_names(rhs):
                        return {"kind": "sum", "acc": acc, "base": at.base, "rhs": rhs}
        elif isinstance(st, If) and st.otherwise is None and len(st.then.stmts) == 1:
            c = st.cond
            a = st.then.stmts[0]
            if (
                isinstance(c, Bin) and c.op == ">" and isinstance(c.right, Ident)
                and isinstance(a, Assign) and a.op == "="
                and isinstance(a.target, Ident) and a.target.name == c.right.name
                and a.expr == c.left
            ):
                acc = c.right.name
                at = env.get(acc)
                if at is not None and not at.is_array and not at.ptr and at.base in ("f32", "f64"):
                    if acc not in collect_names(c.left):
                        return {"kind": "max", "acc": acc, "base": at.base, "rhs": c.left}
        return None

    def gen_warp_reduce_for(self, s: For, env: dict[str, Type]) -> bool:
        width = int(self.ck.eval_const(self.fn_attrs["warp_reduce"][0])) if self.fn_attrs.get("warp_reduce") else 32
        info = self._match_warp_reduce_loop(s, env)
        if info is None:
            return False
        var = s.var
        acc = info["acc"]
        base = info["base"]
        ct = "double" if base == "f64" else "float"
        rhs = info["rhs"]
        use_k = acc in self._kulisch_accs and info["kind"] == "sum"
        end = self.fresh("_wend")
        wn = self.fresh("_wn")
        buf = self.fresh("_wbuf")
        wl = self.fresh("_wl")
        ws = self.fresh("_ws")
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
        self.emit(f"/* @warp_reduce({width}): deterministic {width}-lane chunked tree reduction */")
        self.emit("{")
        self.ind += 1
        self.emit(f"size_t {var} = 0;")
        self.emit(f"const size_t {wn} = ({end} / (size_t){width}) * (size_t){width};")
        self.emit(f"for (; {var} < {wn}; {var} += (size_t){width}) {{")
        self.ind += 1
        self.emit(f"{ct} {buf}[{width}];")
        if use_k:
            kbuf = self.fresh("_wkc")
            self.emit(f"{ct} {kbuf}[{width}];")
        self.emit(f"for (size_t {wl} = 0; {wl} < (size_t){width}; ++{wl}) {{")
        self.ind += 1
        sub_env = dict(env)
        sub_env[var] = Type("usize")
        iv = self.fresh("_wi")
        sub_env[iv] = Type("usize")
        rhs_sub = subst_ident(rhs, var, iv)
        self.emit(f"size_t {iv} = {var} + {wl};")
        if use_k:
            self.emit(f"{buf}[{wl}] = ({ct})0; {kbuf}[{wl}] = ({ct})0;")
            if isinstance(rhs_sub, Bin) and rhs_sub.op == "*":
                self.emit(
                    f"xl_kulisch_fma_{base}(&{buf}[{wl}], &{kbuf}[{wl}], "
                    f"{self.expr(rhs_sub.left)}, {self.expr(rhs_sub.right)});"
                )
            else:
                self.emit(f"xl_kulisch_add_{base}(&{buf}[{wl}], &{kbuf}[{wl}], {self.expr(rhs_sub)});")
        else:
            self.emit(f"{buf}[{wl}] = ({ct})({self.expr(rhs_sub)});")
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (size_t {ws} = (size_t){width >> 1}; {ws} > 0; {ws} >>= 1) {{")
        self.ind += 1
        self.emit(f"for (size_t {wl} = 0; {wl} < {ws}; ++{wl}) {{")
        self.ind += 1
        if info["kind"] == "sum":
            if use_k:
                self.emit(
                    f"xl_kulisch_combine_{base}(&{buf}[{wl}], &{kbuf}[{wl}], "
                    f"{buf}[{wl} + {ws}], {kbuf}[{wl} + {ws}]);"
                )
            else:
                self.emit(f"{buf}[{wl}] += {buf}[{wl} + {ws}];")
        else:
            self.emit(f"if ({buf}[{wl} + {ws}] > {buf}[{wl}]) {buf}[{wl}] = {buf}[{wl} + {ws}];")
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        if use_k:
            _, kc = self._kulisch_accs[acc]
            self.emit(f"xl_kulisch_combine_{base}(&{acc}, &{kc}, {buf}[0], {kbuf}[0]);")
        elif info["kind"] == "sum":
            self.emit(f"{acc} += {buf}[0];")
        else:
            self.emit(f"if ({buf}[0] > {acc}) {acc} = {buf}[0];")
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (; {var} < {end}; ++{var}) {{")
        self.ind += 1
        if use_k:
            self._emit_kulisch_update(acc, "+", rhs)
        elif info["kind"] == "sum":
            self.emit(f"{acc} += ({ct})({self.expr(rhs)});")
        else:
            tv = self.fresh("_wt")
            self.emit(f"{ct} {tv} = ({ct})({self.expr(rhs)});")
            self.emit(f"if ({tv} > {acc}) {acc} = {tv};")
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        return True

    def _emit_freivalds_check(self) -> None:
        if self._freivalds_info is None:
            return
        cn, an, bn, m, k, n, mode = self._freivalds_info
        if mode in ("i64", "u64"):
            self.emit(
                f"xl_freivalds_matmul_m61((const int64_t *){cn}, (const int64_t *){an}, "
                f"(const int64_t *){bn}, (size_t)({m}), (size_t)({k}), (size_t)({n}), 0ULL);"
            )
        else:
            ms = m if str(m).isdigit() else f"(int)({m})"
            ks = k if str(k).isdigit() else f"(int)({k})"
            ns = n if str(n).isdigit() else f"(int)({n})"
            self.emit(
                f"xl_freivalds_verify_f32({cn}, {an}, {bn}, "
                f"{ms}, {ks}, {ns}, 2, 2e-6f);"
            )

    def gen_fn(
        self,
        fn: Fn,
        cname: Optional[str] = None,
        params: Optional[list[tuple[str, Type]]] = None,
        ret: Optional[Type] = None,
    ) -> list[str]:
        self.lines = []
        self.ind = 0
        self._cur_file = getattr(fn, "file", None)
        self._last_line_loc = (None, None)
        if params is None or ret is None:
            params, ret = self.ck.fns[fn.name]
        name = cname or fn.name
        deadline = self._persistent_deadline(fn)
        if deadline is not None:
            self.emit(f"#define XL_PERSISTENT_{name.upper()}_DEADLINE_S {deadline:.6g}")
        pfmt = self._packed_fmt(fn)
        if pfmt is not None:
            self.emit(f'#define XL_PACKED_{name.upper()}_FMT "{pfmt}"')
        wwidth = self._warp_reduce_width(fn)
        if wwidth is not None:
            self.emit(f"#define XL_WARP_REDUCE_{name.upper()}_WIDTH {wwidth}")
        if "pure" in fn.attrs:
            self.emit("/* @pure: zero-io zero-alloc */")
        elif "no_alloc" in fn.attrs and "no_io" in fn.attrs:
            self.emit("/* @no_alloc @no_io: zero-io zero-alloc */")
        elif "no_alloc" in fn.attrs:
            self.emit("/* @no_alloc: zero-heap-alloc */")
        elif "no_io" in fn.attrs:
            self.emit("/* @no_io: zero-io */")
        sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
        is_c_export = "export" in fn.attrs or ("prop" in fn.attrs and not isinstance(self, WasmCodegen))
        quals = "XL_EXPORT " if is_c_export else "static inline "
        self.emit(f"{quals}{self.ctype(ret)} xl_{name}({sig}) {{")
        if "kulisch" in fn.attrs:
            self.lines.append("#if defined(__clang__)")
            self.lines.append("#pragma STDC FP_CONTRACT OFF")
            self.lines.append("#endif")
        self.ind += 1
        env = {n: t for n, t in params}
        self.fn_attrs = fn.attrs
        self.used_stream = False
        self._in_parallel_det = False
        self._freivalds_info = self._freivalds_spec(fn, params)
        self._fn_ret = ret
        self._kulisch_exact = (
            "kulisch" in fn.attrs
            and len(fn.attrs["kulisch"]) == 1
            and isinstance(fn.attrs["kulisch"][0], StrLit)
            and fn.attrs["kulisch"][0].value == "exact"
        )
        self._kulisch_accs = self._find_kulisch_accs(fn)
        self._kulisch_declared = set()
        self._kulisch_raw_depth = 0
        self._cur_loops = []
        self._cur_while_loops = 0
        self._recording_facts = True
        self.gen_block(fn.body, env, top=True)
        if self.used_stream:
            self.emit("#if defined(__AVX2__) || defined(__AVX512F__)")
            self.emit("_mm_sfence();")
            self.emit("#endif")
        if ret.base == "void" and self._freivalds_info is not None:
            self._emit_freivalds_check()
        self._freivalds_info = None
        self._kulisch_accs = {}
        self._kulisch_declared = set()
        self._kulisch_exact = False
        self.ind -= 1
        self.emit("}")

        eff = self.ck.fn_effects.get(fn.name, {})
        vec_loops = sum(1 for lp in self._cur_loops if lp.get("vectorized"))
        scalar_loops = len(self._cur_loops) - vec_loops
        max_lanes = 0
        isa_set: set[str] = set()
        for lp in self._cur_loops:
            for isa_name, isa_info in lp.get("isas", {}).items():
                isa_set.add(isa_name)
                lanes = int(isa_info.get("lanes", 0))
                if lanes > max_lanes:
                    max_lanes = lanes
        body_text = "\n".join(self.lines)
        declared_caps = sorted(
            a for a in ("pure", "no_alloc", "no_io") if a in fn.attrs
        )
        self.fn_facts[name] = {
            "name": name,
            "c_symbol": f"xl_{name}",
            "exported": "export" in fn.attrs,
            "is_prop": "prop" in fn.attrs,
            "line": getattr(fn, "line", 0),
            "module": (
                os.path.splitext(os.path.basename(fn.file))[0]
                if getattr(fn, "file", None) else None
            ),
            "attrs": sorted(fn.attrs.keys()),
            "capabilities": {
                "declared": declared_caps,
                "inferred_zero_alloc": bool(eff.get("inferred_zero_alloc", True)),
                "inferred_zero_io": bool(eff.get("inferred_zero_io", True)),
                "inferred_zero_entropy": bool(eff.get("inferred_zero_entropy", True)),
                "inferred_pure": bool(eff.get("inferred_pure", True)),
            },
            "allocates": eff.get("alloc_calls", []),
            "io": eff.get("io_calls", []),
            "entropy": eff.get("entropy_calls", []),
            "writes_params": eff.get("write_param_calls", []),
            "extern_calls": eff.get("extern_calls", []),
            "calls": eff.get("direct_calls", []),
            "transitive_calls": eff.get("transitive_calls", []),
            "simd": {
                "vectorized_loops": vec_loops,
                "scalar_loops": scalar_loops,
                "total_for_loops": len(self._cur_loops),
                "while_loops": self._cur_while_loops,
                "max_lanes": max_lanes,
                "isas": sorted(isa_set),
                "used_stream_stores": bool(self.used_stream),
            },
            "loops": list(self._cur_loops),
            "proofs": list(self.ck.fn_proofs.get(fn.name, [])),
            "c_lines": len(self.lines),
            "c_bytes": len(body_text.encode("utf-8")),
        }
        return self.lines

    def gen_block(self, b: Block, env: dict[str, Type], top: bool = False) -> None:
        for s in b.stmts:
            self.gen_stmt(s, env)

    def gen_stmt(self, s: Node, env: dict[str, Type]) -> None:
        if self.line_directives and getattr(s, "line", None):
            ln = int(s.line)
            fn_file = getattr(s, "file", None) or self._cur_file
            loc = (fn_file, ln)
            if loc != self._last_line_loc:
                self._last_line_loc = loc
                if fn_file:
                    esc = str(fn_file).replace("\\", "/").replace('"', '\\"')
                    self.lines.append(f'#line {ln} "{esc}"')
                else:
                    self.lines.append(f"#line {ln}")
        if isinstance(s, Let):
            t = self.ck.resolve(s.type_ref, allow_dynamic=False) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t
            if t.is_array:
                if t.ptr:
                    init = self.expr(s.expr) if s.expr is not None else "0"
                    self.emit(f"{self.ctype(t)} {s.name} = {init};")
                elif isinstance(s.expr, ArrayLit):
                    vals = ", ".join(self.expr(el) for el in s.expr.elems)
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}] = {{{vals}}};")
                elif s.expr is not None and s.expr.ty is not None and s.expr.ty.is_array:
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}];")
                    self.emit(f"memcpy({s.name}, {self.expr(s.expr)}, sizeof({s.name}));")
                elif s.expr is not None and not self.is_zero(s.expr):
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}];")
                    k = self.fresh("_i")
                    val = self.expr(s.expr)
                    if isinstance(s.expr, (Num, BoolLit, Ident)):
                        self.emit(f"for (size_t {k} = 0; {k} < {t.flat}; ++{k}) {s.name}[{k}] = {val};")
                    else:
                        v = self.fresh("_fill")
                        self.emit(f"{self.ctype(t)} {v} = {val};")
                        self.emit(f"for (size_t {k} = 0; {k} < {t.flat}; ++{k}) {s.name}[{k}] = {v};")
                else:
                    self.emit(f"{self.ctype(t)} {s.name}[{t.flat}] = {{0}};")
            else:
                if s.expr is None:
                    init = "{0}" if self.is_struct_value(t) or is_str(t) else "0"
                    self.emit(f"{self.ctype(t)} {s.name} = {init};")
                else:
                    self.emit(f"{self.ctype(t)} {s.name} = {self.expr(s.expr)};")
                if s.name in self._kulisch_accs:
                    _, kc = self._kulisch_accs[s.name]
                    self.emit(f"{self.ctype(t)} {kc} = ({self.ctype(t)})0;")
                    self._kulisch_declared.add(s.name)
            return
        if isinstance(s, Assign):
            if (
                isinstance(s.target, Ident)
                and s.target.name in self._kulisch_accs
                and s.target.name in self._kulisch_declared
                and s.target.name not in getattr(self, "_ren", {})
            ):
                m = self._match_kulisch_update(s)
                if m is not None:
                    if m[0] not in collect_names(m[2]):
                        self._emit_kulisch_update(m[0], m[1], m[2])
                    else:
                        _, kc = self._kulisch_accs[m[0]]
                        ct = self.ctype(Type(self._kulisch_accs[m[0]][0]))
                        tv = self.fresh("_kt")
                        r_s = self.expr(m[2])
                        if m[1] == "-":
                            r_s = f"-({r_s})"
                        self.emit(f"{ct} {tv} = {r_s};")
                        self.emit(f"xl_kulisch_add_{self._kulisch_accs[m[0]][0]}(&{m[0]}, &{kc}, {tv});")
                    return
                _, kc = self._kulisch_accs[s.target.name]
                ct = self.ctype(Type(self._kulisch_accs[s.target.name][0]))
                if s.op == "=":
                    rhs_s = self.expr(s.expr)
                    self.emit(f"{s.target.name} = {rhs_s}; {kc} = ({ct})0;")
                    return
                # Compound ops (*=, /=, etc.): avoid illegal `(acc + acc_kc) *= rhs;`
                tv = self.fresh("_kt")
                rhs_s = self.expr(s.expr)
                base_op = s.op[:-1]
                self.emit(f"{ct} {tv} = ({s.target.name} + {kc}) {base_op} ({rhs_s});")
                self.emit(f"{s.target.name} = {tv}; {kc} = ({ct})0;")
                return
            lhs = self.expr(s.target)
            self.emit(f"{lhs} {s.op} {self.expr(s.expr)};")
            return
        if isinstance(s, For):
            zf = self.zero_fill(s)
            if zf is not None:
                addr, bt, count = zf
                tmp = self.fresh("_z")
                self.emit(f"{self.ctype(bt)} *{tmp} = {addr};")
                self.emit(f"memset({tmp}, 0, (size_t)({count}) * sizeof(*{tmp}));")
                self._record_loop({
                    "line": getattr(s, "line", 0),
                    "var": s.var,
                    "vectorized": False,
                    "lowering": "memset_zero",
                    "isas": {},
                })
                return
            if self._try_emit_kulisch_exact_dot(s, env):
                self._record_loop({
                    "line": getattr(s, "line", 0),
                    "var": s.var,
                    "vectorized": False,
                    "lowering": "kulisch_exact_dot",
                    "isas": {},
                })
                return
            if "parallel_det" in self.fn_attrs and not self._in_parallel_det:
                if self.gen_parallel_det_for(s, env):
                    return
            if "warp_reduce" in self.fn_attrs:
                if self.gen_warp_reduce_for(s, env):
                    self._record_loop({
                        "line": getattr(s, "line", 0),
                        "var": s.var,
                        "vectorized": False,
                        "lowering": "warp_reduce",
                        "isas": {},
                    })
                    return
            if self.gen_ternlog_vec_for(s, env):
                return
            kulisch_blocked = self._block_updates_kulisch(s.body)
            if not kulisch_blocked and self.gen_vec_for(s, env):
                return
            if self.gen_guarded_call_for(s, env):
                return
            if kulisch_blocked:
                scalar_reason = "kulisch_accumulator"
            else:
                cs = self._const_int_or_none(s.start)
                ce = self._const_int_or_none(s.end)
                if ce is not None and (ce <= 0 or (cs is not None and ce <= max(0, cs))):
                    scalar_reason = "non_positive_bound"
                else:
                    scalar_reason = "not_vectorizable_body"
            self._record_loop({
                "line": getattr(s, "line", 0),
                "var": s.var,
                "vectorized": False,
                "lowering": "scalar",
                "reason": scalar_reason,
                "isas": {},
            })
            v = s.var
            start_v, end_v = self._emit_loop_bounds(s)
            self.emit(f"for (size_t {v} = {start_v}; {v} < {end_v}; ++{v}) {{")
            self.ind += 1
            inner = dict(env)
            inner[v] = Type("usize")
            self.gen_block(s.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, While):
            if self._recording_facts:
                self._cur_while_loops += 1
            self.emit(f"while ({self._cond_expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.body, dict(env))
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, If):
            self.emit(f"if ({self._cond_expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.then, dict(env))
            self.ind -= 1
            if s.otherwise is not None:
                if isinstance(s.otherwise, If):
                    self.emit("} else {")
                    self.gen_else_if(s.otherwise, env)
                else:
                    self.emit("} else {")
                    self.gen_block(s.otherwise, dict(env))
            self.emit("}")
            return
        if isinstance(s, Return):
            if self._freivalds_info is not None:
                if s.expr is not None:
                    rv = self.fresh("_fv_ret")
                    self.emit(f"{self.ctype(self._fn_ret)} {rv} = {self.expr(s.expr)};")
                    self._emit_freivalds_check()
                    self.emit(f"return {rv};")
                else:
                    self._emit_freivalds_check()
                    self.emit("return;")
                return
            self.emit("return" + (f" {self.expr(s.expr)}" if s.expr else "") + ";")
            return
        if isinstance(s, Break):
            self.emit("break;")
            return
        if isinstance(s, Continue):
            self.emit("continue;")
            return
        if isinstance(s, StaticAssert):
            return
        if isinstance(s, ExprStmt):
            self.emit(f"{self.expr(s.expr)};")
            return
        raise XLError(f"codegen: unhandled {type(s).__name__}")

    def gen_else_if(self, s: If, env: dict[str, Type]) -> None:
        self.ind += 1
        self.emit(f"if ({self._cond_expr(s.cond)}) {{")
        self.ind += 1
        self.gen_block(s.then, dict(env))
        self.ind -= 1
        if s.otherwise is not None:
            if isinstance(s.otherwise, If):
                self.emit("} else {")
                self.gen_else_if(s.otherwise, env)
            else:
                self.emit("} else {")
                self.ind += 1
                self.gen_block(s.otherwise, dict(env))
                self.ind -= 1
        self.emit("}")
        self.ind -= 1

    # ---- SIMD codegen ----

    def vtype(self, isa: str, kind: str) -> str:
        if isa in ("avx512", "avx512bw"):
            return {
                "f32": "__m512", "f64": "__m512d",
                "i32": "__m512i", "u32": "__m512i", "u32_pos": "__m512i", "u16_in_i32": "__m512i",
                "f32_n": "__m256", "i32_n": "__m256i",
            }[kind]
        if isa == "avx2":
            return {
                "f32": "__m256", "f64": "__m256d",
                "i32": "__m256i", "u32": "__m256i", "u32_pos": "__m256i", "u16_in_i32": "__m256i",
                "f32_n": "__m128", "i32_n": "__m128i",
            }[kind]
        if isa == "wasm128":
            return "v128_t"
        return {
            "f32": "float32x4_t", "f64": "float64x2_t",
            "i32": "int32x4_t", "u32": "uint32x4_t", "u32_pos": "uint32x4_t", "u16_in_i32": "uint32x4_t",
            "f32_n": "float32x2_t", "i32_n": "int32x2_t",
        }[kind]

    def vset1(self, isa: str, kind: str, s: str) -> str:
        if isa in ("avx512", "avx512bw"):
            if kind == "f32":
                return f"_mm512_set1_ps({s})"
            if kind == "f64":
                return f"_mm512_set1_pd({s})"
            if kind == "f32_n":
                return f"_mm256_set1_ps({s})"
            if kind == "i32_n":
                return f"_mm256_set1_epi32({s})"
            if kind in ("u32", "u32_pos"):
                return f"_mm512_set1_epi32((int)(uint32_t)({s}))"
            return f"_mm512_set1_epi32({s})"
        if isa == "avx2":
            if kind == "f32":
                return f"_mm256_set1_ps({s})"
            if kind == "f64":
                return f"_mm256_set1_pd({s})"
            if kind == "f32_n":
                return f"_mm_set1_ps({s})"
            if kind == "i32_n":
                return f"_mm_set1_epi32({s})"
            if kind in ("u32", "u32_pos"):
                return f"_mm256_set1_epi32((int)(uint32_t)({s}))"
            return f"_mm256_set1_epi32({s})"
        if isa == "wasm128":
            if kind in ("f32", "f32_n"):
                return f"wasm_f32x4_splat({s})"
            if kind == "f64":
                return f"wasm_f64x2_splat({s})"
            if kind in ("u32", "u32_pos"):
                return f"wasm_u32x4_splat((uint32_t)({s}))"
            return f"wasm_i32x4_splat({s})"
        if kind == "f32":
            return f"vdupq_n_f32({s})"
        if kind == "f64":
            return f"vdupq_n_f64({s})"
        if kind == "f32_n":
            return f"vdup_n_f32({s})"
        if kind == "i32_n":
            return f"vdup_n_s32({s})"
        if kind in ("u32", "u32_pos"):
            return f"vdupq_n_u32((uint32_t)({s}))"
        return f"vdupq_n_s32({s})"

    def vbin(self, isa: str, op: str, kind: str, a: str, b: str) -> Optional[str]:
        if kind == "f32":
            if isa == "avx512":
                ops = {"+": "_mm512_add_ps", "-": "_mm512_sub_ps", "*": "_mm512_mul_ps", "/": "_mm512_div_ps"}
            elif isa == "avx2":
                ops = {"+": "_mm256_add_ps", "-": "_mm256_sub_ps", "*": "_mm256_mul_ps", "/": "_mm256_div_ps"}
            elif isa == "wasm128":
                ops = {"+": "wasm_f32x4_add", "-": "wasm_f32x4_sub", "*": "wasm_f32x4_mul", "/": "wasm_f32x4_div"}
            else:
                ops = {"+": "vaddq_f32", "-": "vsubq_f32", "*": "vmulq_f32", "/": "vdivq_f32"}
            fn = ops.get(op)
            return f"{fn}({a}, {b})" if fn else None
        if kind == "f64":
            if isa == "avx512":
                ops = {"+": "_mm512_add_pd", "-": "_mm512_sub_pd", "*": "_mm512_mul_pd", "/": "_mm512_div_pd"}
            elif isa == "avx2":
                ops = {"+": "_mm256_add_pd", "-": "_mm256_sub_pd", "*": "_mm256_mul_pd", "/": "_mm256_div_pd"}
            elif isa == "wasm128":
                ops = {"+": "wasm_f64x2_add", "-": "wasm_f64x2_sub", "*": "wasm_f64x2_mul", "/": "wasm_f64x2_div"}
            else:
                ops = {"+": "vaddq_f64", "-": "vsubq_f64", "*": "vmulq_f64", "/": "vdivq_f64"}
            fn = ops.get(op)
            return f"{fn}({a}, {b})" if fn else None
        if kind == "f32_n":
            if isa == "avx512":
                ops = {"+": "_mm256_add_ps", "-": "_mm256_sub_ps", "*": "_mm256_mul_ps", "/": "_mm256_div_ps"}
            elif isa == "avx2":
                ops = {"+": "_mm_add_ps", "-": "_mm_sub_ps", "*": "_mm_mul_ps", "/": "_mm_div_ps"}
            elif isa == "wasm128":
                ops = {"+": "wasm_f32x4_add", "-": "wasm_f32x4_sub", "*": "wasm_f32x4_mul", "/": "wasm_f32x4_div"}
            else:
                ops = {"+": "vadd_f32", "-": "vsub_f32", "*": "vmul_f32", "/": "vdiv_f32"}
            fn = ops.get(op)
            return f"{fn}({a}, {b})" if fn else None
        if kind == "i32" and op in ("+", "-", "*"):
            if isa in ("avx512", "avx512bw"):
                fn = {"+": "_mm512_add_epi32", "-": "_mm512_sub_epi32", "*": "_mm512_mullo_epi32"}[op]
            elif isa == "avx2":
                fn = {"+": "_mm256_add_epi32", "-": "_mm256_sub_epi32", "*": "_mm256_mullo_epi32"}[op]
            elif isa == "wasm128":
                fn = {"+": "wasm_i32x4_add", "-": "wasm_i32x4_sub", "*": "wasm_i32x4_mul"}[op]
            else:
                fn = {"+": "vaddq_s32", "-": "vsubq_s32", "*": "vmulq_s32"}[op]
            return f"{fn}({a}, {b})"
        return None

    def vfma(self, isa: str, a: str, b: str, c: str, kind: str = "f32") -> str:
        if kind == "f64":
            if isa == "avx512":
                return f"_mm512_fmadd_pd({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfmadd_pd_256({a}, {b}, {c})"
            if isa == "neon":
                return f"xl_vfmadd_f64({a}, {b}, {c})"
            return f"wasm_f64x2_add(wasm_f64x2_mul({a}, {b}), {c})"
        if kind == "f32_n":
            if isa == "avx512":
                return f"xl_vfmadd_ps_256({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfmadd_ps_128({a}, {b}, {c})"
            if isa == "neon":
                return f"vfma_f32({c}, {a}, {b})"
            return f"wasm_f32x4_add(wasm_f32x4_mul({a}, {b}), {c})"
        if isa == "avx512":
            return f"_mm512_fmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_add(wasm_f32x4_mul({a}, {b}), {c})"

    def vfmsub(self, isa: str, a: str, b: str, c: str, kind: str = "f32") -> str:
        if kind == "f64":
            if isa == "avx512":
                return f"_mm512_fmsub_pd({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfmsub_pd_256({a}, {b}, {c})"
            if isa == "neon":
                return f"xl_vfmsub_f64({a}, {b}, {c})"
            return f"wasm_f64x2_sub(wasm_f64x2_mul({a}, {b}), {c})"
        if kind == "f32_n":
            if isa == "avx512":
                return f"xl_vfmsub_ps_256({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfmsub_ps_128({a}, {b}, {c})"
            if isa == "neon":
                return f"vfma_f32(vneg_f32({c}), {a}, {b})"
            return f"wasm_f32x4_sub(wasm_f32x4_mul({a}, {b}), {c})"
        if isa == "avx512":
            return f"_mm512_fmsub_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfmsub_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfmsub_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub(wasm_f32x4_mul({a}, {b}), {c})"

    def vfnmadd(self, isa: str, a: str, b: str, c: str, kind: str = "f32") -> str:
        if kind == "f64":
            if isa == "avx512":
                return f"_mm512_fnmadd_pd({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfnmadd_pd_256({a}, {b}, {c})"
            if isa == "neon":
                return f"xl_vfnmadd_f64({a}, {b}, {c})"
            return f"wasm_f64x2_sub({c}, wasm_f64x2_mul({a}, {b}))"
        if kind == "f32_n":
            if isa == "avx512":
                return f"xl_vfnmadd_ps_256({a}, {b}, {c})"
            if isa == "avx2":
                return f"xl_vfnmadd_ps_128({a}, {b}, {c})"
            if isa == "neon":
                return f"vfms_f32({c}, {a}, {b})"
            return f"wasm_f32x4_sub({c}, wasm_f32x4_mul({a}, {b}))"
        if isa == "avx512":
            return f"_mm512_fnmadd_ps({a}, {b}, {c})"
        if isa == "avx2":
            return f"xl_vfnmadd_ps_256({a}, {b}, {c})"
        if isa == "neon":
            return f"xl_vfnmadd_f32({a}, {b}, {c})"
        return f"wasm_f32x4_sub({c}, wasm_f32x4_mul({a}, {b}))"

    def vload(self, isa: str, kind: str, addr: str, aligned: bool = False) -> str:
        if kind == "i8":
            if isa == "avx512":
                return f"_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)({addr})))"
            if isa == "avx2":
                return f"_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)({addr})))"
            if isa == "wasm128":
                return f"wasm_i32x4_extend_low_i16x8(wasm_i16x8_extend_low_i8x16(wasm_v128_load32_zero({addr})))"
            return f"xl_vload_i8x4_s32({addr})"
        if kind == "f32_n":
            if isa == "avx512":
                return f"_mm256_loadu_ps({addr})"
            if isa == "avx2":
                return f"_mm_loadu_ps({addr})"
            if isa == "wasm128":
                return f"wasm_v128_load64_zero({addr})"
            return f"vld1_f32({addr})"
        if kind == "i32_n":
            if isa == "avx512":
                return f"_mm256_loadu_si256((const __m256i *)({addr}))"
            if isa == "avx2":
                return f"_mm_loadu_si128((const __m128i *)({addr}))"
            if isa == "wasm128":
                return f"wasm_v128_load64_zero({addr})"
            return f"vld1_s32({addr})"
        if isa == "avx512":
            if kind == "f32":
                return f"_mm512_load_ps({addr})" if aligned else f"_mm512_loadu_ps({addr})"
            if kind == "f64":
                return f"_mm512_load_pd({addr})" if aligned else f"_mm512_loadu_pd({addr})"
            return (
                f"_mm512_load_si512((const __m512i *)({addr}))" if aligned
                else f"_mm512_loadu_si512((const __m512i *)({addr}))"
            )
        if isa == "avx2":
            if kind == "f32":
                return f"_mm256_load_ps({addr})" if aligned else f"_mm256_loadu_ps({addr})"
            if kind == "f64":
                return f"_mm256_load_pd({addr})" if aligned else f"_mm256_loadu_pd({addr})"
            return (
                f"_mm256_load_si256((const __m256i *)({addr}))" if aligned
                else f"_mm256_loadu_si256((const __m256i *)({addr}))"
            )
        if isa == "wasm128":
            return f"wasm_v128_load({addr})"
        if kind == "f32":
            return f"vld1q_f32({addr})"
        if kind == "f64":
            return f"vld1q_f64({addr})"
        if kind == "u32":
            return f"vld1q_u32({addr})"
        return f"vld1q_s32({addr})"

    def vstore(
        self,
        isa: str,
        elem: str,
        addr: str,
        v: tuple[str, str],
        *,
        clamped: bool = False,
        aligned: bool = False,
        allow_stream: bool = True,
    ) -> Optional[str]:
        kind, c = v
        stream = allow_stream and isa in ("avx512", "avx2") and "stream" in self.fn_attrs
        if elem == "f32" and kind == "f32":
            if stream:
                self.used_stream = True
                if isa == "avx512":
                    return f"if ((((uintptr_t)({addr})) & 63u) == 0u) _mm512_stream_ps({addr}, {c}); else _mm512_storeu_ps({addr}, {c});"
                return f"if ((((uintptr_t)({addr})) & 31u) == 0u) _mm256_stream_ps({addr}, {c}); else _mm256_storeu_ps({addr}, {c});"
            if isa == "avx512":
                return f"_mm512_store_ps({addr}, {c});" if aligned else f"_mm512_storeu_ps({addr}, {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            if isa == "avx2":
                return f"_mm256_store_ps({addr}, {c});" if aligned else f"_mm256_storeu_ps({addr}, {c});"
            return f"vst1q_f32({addr}, {c});"
        if elem == "f32" and kind == "f32_n":
            if isa == "avx512":
                return f"_mm256_storeu_ps({addr}, {c});"
            if isa == "avx2":
                return f"_mm_storeu_ps({addr}, {c});"
            if isa == "wasm128":
                return f"wasm_v128_store64_lane({addr}, {c}, 0);"
            return f"vst1_f32({addr}, {c});"
        if elem == "f64" and kind == "f64":
            if stream:
                self.used_stream = True
                if isa == "avx512":
                    return f"if ((((uintptr_t)({addr})) & 63u) == 0u) _mm512_stream_pd({addr}, {c}); else _mm512_storeu_pd({addr}, {c});"
                return f"if ((((uintptr_t)({addr})) & 31u) == 0u) _mm256_stream_pd({addr}, {c}); else _mm256_storeu_pd({addr}, {c});"
            if isa == "avx512":
                return f"_mm512_store_pd({addr}, {c});" if aligned else f"_mm512_storeu_pd({addr}, {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            if isa == "avx2":
                return f"_mm256_store_pd({addr}, {c});" if aligned else f"_mm256_storeu_pd({addr}, {c});"
            return f"vst1q_f64({addr}, {c});"
        if elem == "i32" and kind == "i32":
            if stream:
                self.used_stream = True
                if isa == "avx512":
                    return (
                        f"if ((((uintptr_t)({addr})) & 63u) == 0u) _mm512_stream_si512((__m512i *)({addr}), {c}); "
                        f"else _mm512_storeu_si512((__m512i *)({addr}), {c});"
                    )
                return (
                    f"if ((((uintptr_t)({addr})) & 31u) == 0u) _mm256_stream_si256((__m256i *)({addr}), {c}); "
                    f"else _mm256_storeu_si256((__m256i *)({addr}), {c});"
                )
            if isa == "avx512":
                return f"_mm512_store_si512((__m512i *)({addr}), {c});" if aligned else f"_mm512_storeu_si512((__m512i *)({addr}), {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            if isa == "avx2":
                return f"_mm256_store_si256((__m256i *)({addr}), {c});" if aligned else f"_mm256_storeu_si256((__m256i *)({addr}), {c});"
            return f"vst1q_s32({addr}, {c});"
        if elem == "u32" and kind in ("u32", "u32_pos"):
            if isa == "avx512":
                return f"_mm512_store_si512((__m512i *)({addr}), {c});" if aligned else f"_mm512_storeu_si512((__m512i *)({addr}), {c});"
            if isa == "wasm128":
                return f"wasm_v128_store({addr}, {c});"
            if isa == "avx2":
                return f"_mm256_store_si256((__m256i *)({addr}), {c});" if aligned else f"_mm256_storeu_si256((__m256i *)({addr}), {c});"
            return f"vst1q_u32({addr}, {c});"
        if elem == "u16" and kind == "u16_in_i32":
            if isa == "avx512":
                return f"_mm256_storeu_si256((__m256i *)({addr}), _mm512_cvtepi32_epi16({c}));"
            if isa == "avx2":
                return (
                    f"{{ __m256i _bf = {c}; "
                    "__m128i _p16 = _mm_packus_epi32(_mm256_castsi256_si128(_bf), _mm256_extracti128_si256(_bf, 1)); "
                    f"_mm_storeu_si128((__m128i *)({addr}), _p16); }}"
                )
            if isa == "wasm128":
                return (
                    f"{{ v128_t _bf = {c}; "
                    "v128_t _p16 = wasm_u16x8_narrow_i32x4(_bf, _bf); "
                    f"wasm_v128_store64_lane({addr}, _p16, 0); }}"
                )
            return f"vst1_u16({addr}, vmovn_u32({c}));"
        if elem == "i8" and kind in ("i8", "i32"):
            c = v[1]
            if isa == "avx512":
                return f"_mm_storeu_si128((__m128i *)({addr}), _mm512_cvtepi32_epi8({c}));"
            if isa == "avx2":
                if clamped:
                    return (
                        f"{{ __m256i _w = {c}; "
                        "__m128i _p16 = _mm_packs_epi32(_mm256_castsi256_si128(_w), "
                        "_mm256_extracti128_si256(_w, 1)); "
                        "__m128i _p8 = _mm_packs_epi16(_p16, _p16); "
                        f"_mm_storel_epi64((__m128i *)({addr}), _p8); }}"
                    )
                return (
                    f"{{ __m256i _w = {c}; "
                    "_w = _mm256_and_si256(_w, _mm256_set1_epi32(0xFF)); "
                    "_w = _mm256_sub_epi32(_w, _mm256_and_si256("
                    "_mm256_cmpgt_epi32(_w, _mm256_set1_epi32(127)), "
                    "_mm256_set1_epi32(256))); "
                    "__m128i _p16 = _mm_packs_epi32(_mm256_castsi256_si128(_w), "
                    "_mm256_extracti128_si256(_w, 1)); "
                    "__m128i _p8 = _mm_packs_epi16(_p16, _p16); "
                    f"_mm_storel_epi64((__m128i *)({addr}), _p8); }}"
                )
            if isa == "wasm128":
                if clamped:
                    return (
                        f"{{ v128_t _w = {c}; "
                        "v128_t _p16 = wasm_i16x8_narrow_i32x4(_w, _w); "
                        "v128_t _p8 = wasm_i8x16_narrow_i16x8(_p16, _p16); "
                        "int32_t _pk = wasm_i32x4_extract_lane(_p8, 0); "
                        f"memcpy({addr}, &_pk, 4); }}"
                    )
                return (
                    f"{{ v128_t _w = wasm_v128_and({c}, wasm_i32x4_splat(0xFF)); "
                    "_w = wasm_i32x4_sub(_w, wasm_v128_and("
                    "wasm_i32x4_gt(_w, wasm_i32x4_splat(127)), "
                    "wasm_i32x4_splat(256))); "
                    "v128_t _p16 = wasm_i16x8_narrow_i32x4(_w, _w); "
                    "v128_t _p8 = wasm_i8x16_narrow_i16x8(_p16, _p16); "
                    "int32_t _pk = wasm_i32x4_extract_lane(_p8, 0); "
                    f"memcpy({addr}, &_pk, 4); }}"
                )
            return (
                f"{{ int16x4_t _p16 = vmovn_s32({c}); "
                "int8x8_t _p8 = vmovn_s16(vcombine_s16(_p16, _p16)); "
                "int32_t _w = vget_lane_s32(vreinterpret_s32_s8(_p8), 0); "
                f"memcpy({addr}, &_w, 4); }}"
            )
        return None

    def vacc_store(
        self, isa: str, elem: str, addr: str, v: tuple[str, str], op: str = "+=", aligned: bool = False
    ) -> Optional[str]:
        binop = {"+=": "+", "-=": "-", "*=": "*", "/=": "/"}.get(op)
        if binop is None:
            return None
        kind, c = v
        if (elem == "f32" and kind in ("f32", "f32_n")) or (elem == "f64" and kind == "f64") or (elem == "i32" and kind == "i32"):
            old = self.vload(isa, kind, addr, aligned=aligned)
            comb = self.vbin(isa, binop, kind, old, c)
            if comb is None:
                return None
            return self.vstore(isa, elem, addr, (kind, comb), aligned=aligned, allow_stream=False)
        return None

    def vaddr(self, e: Index, var: str, off: str = "0") -> Optional[str]:
        base_ty = e.base.ty
        if base_ty is None or not e.indices or self.bounds_check:
            return None
        last = e.indices[-1]
        sub = "0"
        if isinstance(last, Ident) and last.name == var:
            pass
        elif isinstance(last, Bin) and last.op == "+":
            left, right = last.left, last.right
            if isinstance(right, Ident) and right.name == var:
                other = left
            elif isinstance(left, Ident) and left.name == var:
                other = right
            else:
                return None
            if var in collect_names(other):
                return None
            sub = self.expr(other)
        else:
            return None
        parts = [self.expr(e.base)]
        for k, ix in enumerate(e.indices[:-1]):
            if var in collect_names(ix):
                return None
            stride = _stride_expr(base_ty.dims[k + 1:])
            idx = self.expr(ix)
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            parts.append(idx if stride == "1" else f"({idx})*{stride}")
        addr = " + ".join(parts)
        if sub != "0":
            addr = f"({addr}) + ({sub})"
        if off != "0":
            addr = f"({addr}) + ({off})"
        return f"({addr}) + {var}"

    def _emit_cmp_mask(self, isa: str, op: str, kind: str, l: str, r: str) -> Optional[str]:
        fpreds = {
            "<": "_CMP_LT_OQ", "<=": "_CMP_LE_OQ",
            ">": "_CMP_GT_OQ", ">=": "_CMP_GE_OQ",
            "==": "_CMP_EQ_OQ", "!=": "_CMP_NEQ_UQ",
        }
        ipreds512 = {
            "<": "_MM_CMPINT_LT", "<=": "_MM_CMPINT_LE",
            ">": "_MM_CMPINT_NLE", ">=": "_MM_CMPINT_NLT",
            "==": "_MM_CMPINT_EQ", "!=": "_MM_CMPINT_NE",
        }
        if kind == "f32":
            if isa == "avx512":
                return f"_mm512_cmp_ps_mask({l}, {r}, {fpreds[op]})"
            if isa == "avx2":
                return f"_mm256_cmp_ps({l}, {r}, {fpreds[op]})"
            if isa == "wasm128":
                w = {"<": "wasm_f32x4_lt", "<=": "wasm_f32x4_le", ">": "wasm_f32x4_gt", ">=": "wasm_f32x4_ge", "==": "wasm_f32x4_eq", "!=": "wasm_f32x4_ne"}[op]
                return f"{w}({l}, {r})"
            if op == "!=":
                return f"vmvnq_u32(vceqq_f32({l}, {r}))"
            nc = {"<": "vcltq_f32", "<=": "vcleq_f32", ">": "vcgtq_f32", ">=": "vcgeq_f32", "==": "vceqq_f32"}[op]
            return f"{nc}({l}, {r})"
        if kind == "f64":
            if isa == "avx512":
                return f"_mm512_cmp_pd_mask({l}, {r}, {fpreds[op]})"
            if isa == "avx2":
                return f"_mm256_cmp_pd({l}, {r}, {fpreds[op]})"
            if isa == "wasm128":
                w = {"<": "wasm_f64x2_lt", "<=": "wasm_f64x2_le", ">": "wasm_f64x2_gt", ">=": "wasm_f64x2_ge", "==": "wasm_f64x2_eq", "!=": "wasm_f64x2_ne"}[op]
                return f"{w}({l}, {r})"
            if op == "!=":
                return f"vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64({l}, {r}))))"
            nc = {"<": "vcltq_f64", "<=": "vcleq_f64", ">": "vcgtq_f64", ">=": "vcgeq_f64", "==": "vceqq_f64"}[op]
            return f"{nc}({l}, {r})"
        if kind == "i32":
            if isa == "avx512":
                return f"_mm512_cmp_epi32_mask({l}, {r}, {ipreds512[op]})"
            if isa == "avx2":
                if op == ">":
                    return f"_mm256_cmpgt_epi32({l}, {r})"
                if op == "<":
                    return f"_mm256_cmpgt_epi32({r}, {l})"
                if op == "==":
                    return f"_mm256_cmpeq_epi32({l}, {r})"
                if op == "!=":
                    return f"_mm256_xor_si256(_mm256_cmpeq_epi32({l}, {r}), _mm256_set1_epi32(-1))"
                if op == ">=":
                    return f"_mm256_xor_si256(_mm256_cmpgt_epi32({r}, {l}), _mm256_set1_epi32(-1))"
                return f"_mm256_xor_si256(_mm256_cmpgt_epi32({l}, {r}), _mm256_set1_epi32(-1))"
            if isa == "wasm128":
                w = {"<": "wasm_i32x4_lt", "<=": "wasm_i32x4_le", ">": "wasm_i32x4_gt", ">=": "wasm_i32x4_ge", "==": "wasm_i32x4_eq", "!=": "wasm_i32x4_ne"}[op]
                return f"{w}({l}, {r})"
            if op == "!=":
                return f"vmvnq_u32(vceqq_s32({l}, {r}))"
            nc = {"<": "vcltq_s32", "<=": "vcleq_s32", ">": "vcgtq_s32", ">=": "vcgeq_s32", "==": "vceqq_s32"}[op]
            return f"{nc}({l}, {r})"
        if kind == "i32_n":
            if isa == "avx512":
                return f"_mm512_cmp_epi64_mask(_mm512_cvtepi32_epi64({l}), _mm512_cvtepi32_epi64({r}), {ipreds512[op]})"
            if isa == "avx2":
                l64 = f"_mm256_cvtepi32_epi64({l})"
                r64 = f"_mm256_cvtepi32_epi64({r})"
                if op == ">":
                    return f"_mm256_cmpgt_epi64({l64}, {r64})"
                if op == "<":
                    return f"_mm256_cmpgt_epi64({r64}, {l64})"
                if op == "==":
                    return f"_mm256_cmpeq_epi64({l64}, {r64})"
                if op == "!=":
                    return f"_mm256_xor_si256(_mm256_cmpeq_epi64({l64}, {r64}), _mm256_set1_epi32(-1))"
                if op == ">=":
                    return f"_mm256_xor_si256(_mm256_cmpgt_epi64({r64}, {l64}), _mm256_set1_epi32(-1))"
                return f"_mm256_xor_si256(_mm256_cmpgt_epi64({l64}, {r64}), _mm256_set1_epi32(-1))"
            if isa == "wasm128":
                l64 = f"wasm_i64x2_extend_low_i32x4({l})"
                r64 = f"wasm_i64x2_extend_low_i32x4({r})"
                w = {"<": "wasm_i64x2_lt", "<=": "wasm_i64x2_le", ">": "wasm_i64x2_gt", ">=": "wasm_i64x2_ge", "==": "wasm_i64x2_eq", "!=": "wasm_i64x2_ne"}[op]
                return f"{w}({l64}, {r64})"
            l64 = f"vmovl_s32({l})"
            r64 = f"vmovl_s32({r})"
            if op == "!=":
                return f"vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_s64({l64}, {r64}))))"
            nc = {"<": "vcltq_s64", "<=": "vcleq_s64", ">": "vcgtq_s64", ">=": "vcgeq_s64", "==": "vceqq_s64"}[op]
            return f"{nc}({l64}, {r64})"
        return None

    def vexpr(
        self,
        e: Node,
        isa: str,
        vmap: dict[str, tuple[str, str]],
        var: str,
        off: str = "0",
        pre: Optional[list[str]] = None,
        luts: Optional[dict[str, str]] = None,
        *,
        f64_mode: bool = False,
        loop_start_const: Optional[int] = None,
        store_fwd: Optional[dict[str, tuple[str, str]]] = None,
        written_bases: Optional[set[str]] = None,
        inv_read_bases: Optional[set[str]] = None,
        read_bases: Optional[set[str]] = None,
    ) -> Optional[tuple[str, str]]:
        kw: dict[str, Any] = {
            "f64_mode": f64_mode,
            "loop_start_const": loop_start_const,
            "store_fwd": store_fwd,
            "written_bases": written_bases,
            "inv_read_bases": inv_read_bases,
            "read_bases": read_bases,
        }
        if isinstance(e, Num):
            if e.ty is not None and e.ty.base == "f64":
                kind = "f64"
            elif num_is_float(e.raw):
                kind = "f32_n" if f64_mode else "f32"
            elif e.ty is not None and e.ty.base == "u32" and not f64_mode:
                kind = "u32"
            else:
                kind = "i32_n" if f64_mode else "i32"
            return (kind, self.vset1(isa, kind, self.expr(e)))
        if isinstance(e, Ident):
            if e.name == var:
                return None
            if e.name in vmap:
                return vmap[e.name]
            t = e.ty
            if t is None or t.is_array or t.ptr:
                return None
            if t.base == "f64":
                if not f64_mode:
                    return None
                return ("f64", self.vset1(isa, "f64", self.expr(e)))
            if t.base == "f32":
                k = "f32_n" if f64_mode else "f32"
                return (k, self.vset1(isa, k, self.expr(e)))
            if t.base in ("i32", "usize"):
                k = "i32_n" if f64_mode else "i32"
                return (k, self.vset1(isa, k, self.expr(e)))
            if t.base == "u32" and not f64_mode:
                return ("u32", self.vset1(isa, "u32", self.expr(e)))
            return None
        if isinstance(e, Un) and e.op == "-":
            if isinstance(e.expr, Num):
                if e.ty is not None and e.ty.base == "f64":
                    return ("f64", self.vset1(isa, "f64", f"(-{self.expr(e.expr)})"))
                if num_is_float(e.expr.raw):
                    k = "f32_n" if f64_mode else "f32"
                    return (k, self.vset1(isa, k, f"(-{self.expr(e.expr)})"))
            v = self.vexpr(e.expr, isa, vmap, var, off, pre, luts, **kw)
            if v is None:
                return None
            z = self.vset1(isa, v[0], "0")
            sub = self.vbin(isa, "-", v[0], z, v[1])
            return (v[0], sub) if sub else None
        if isinstance(e, Bin) and e.op == ">>" and not f64_mode:
            sh = self._const_int_or_none(e.right)
            if sh is None or not (0 <= sh < 32):
                return None
            a = self.vexpr(e.left, isa, vmap, var, off, pre, luts, **kw)
            if a is None or a[0] not in ("u32", "u32_pos"):
                return None
            if sh == 0:
                return a
            if isa == "avx512":
                return ("u32_pos", f"_mm512_srli_epi32({a[1]}, {sh})")
            if isa == "avx2":
                return ("u32_pos", f"_mm256_srli_epi32({a[1]}, {sh})")
            if isa == "wasm128":
                return ("u32_pos", f"wasm_u32x4_shr({a[1]}, {sh})")
            return ("u32_pos", f"vshrq_n_u32({a[1]}, {sh})")
        if isinstance(e, Bin) and e.op in ("+", "-", "*", "/"):
            if e.op in ("+", "-"):
                sub_pre: list[str] = []
                sub_luts = dict(luts) if luts is not None else None
                if isinstance(e.left, Bin) and e.left.op == "*":
                    la = self.vexpr(e.left.left, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    lb = self.vexpr(e.left.right, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    rc = self.vexpr(e.right, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    if (
                        la is not None and lb is not None and rc is not None
                        and la[0] == lb[0] == rc[0] and la[0] in ("f32", "f64", "f32_n")
                    ):
                        if pre is not None:
                            pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        fn = self.vfma if e.op == "+" else self.vfmsub
                        return (la[0], fn(isa, la[1], lb[1], rc[1], kind=la[0]))
                sub_pre = []
                sub_luts = dict(luts) if luts is not None else None
                if isinstance(e.right, Bin) and e.right.op == "*":
                    la = self.vexpr(e.left, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    rb = self.vexpr(e.right.left, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    rc = self.vexpr(e.right.right, isa, vmap, var, off, sub_pre, sub_luts, **kw)
                    if (
                        la is not None and rb is not None and rc is not None
                        and la[0] == rb[0] == rc[0] and la[0] in ("f32", "f64", "f32_n")
                    ):
                        if pre is not None:
                            pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        fn = self.vfma if e.op == "+" else self.vfnmadd
                        return (la[0], fn(isa, rb[1], rc[1], la[1], kind=la[0]))
            a = self.vexpr(e.left, isa, vmap, var, off, pre, luts, **kw)
            b = self.vexpr(e.right, isa, vmap, var, off, pre, luts, **kw)
            if a is None or b is None or a[0] != b[0]:
                return None
            c = self.vbin(isa, e.op, a[0], a[1], b[1])
            return (a[0], c) if c else None
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type, allow_dynamic=False)
            if t.base == "f64" and f64_mode:
                # Loop-invariant scalar cast to f64 -> single broadcast
                if (
                    var not in collect_names(e.expr)
                    and not (collect_names(e.expr) & set(vmap))
                    and self._is_pure_expr(e.expr)
                    and not self.bounds_check
                ):
                    if isinstance(e.expr, Index):
                        bn = self._index_base_name(e.expr)
                        if written_bases is not None and bn in written_bases:
                            return None
                        if inv_read_bases is not None and bn is not None:
                            inv_read_bases.add(bn)
                    return ("f64", self.vset1(isa, "f64", f"(double)({self.expr(e.expr)})"))
            v = self.vexpr(e.expr, isa, vmap, var, off, pre, luts, **kw)
            if v is None:
                return None
            kind, c = v
            if t.base == "f64" and f64_mode:
                if kind == "f64":
                    return v
                if kind == "f32_n":
                    if isa == "avx512":
                        return ("f64", f"_mm512_cvtps_pd({c})")
                    if isa == "avx2":
                        return ("f64", f"_mm256_cvtps_pd({c})")
                    if isa == "wasm128":
                        return ("f64", f"wasm_f64x2_promote_low_f32x4({c})")
                    return ("f64", f"vcvt_f64_f32({c})")
                if kind == "i32_n":
                    if isa == "avx512":
                        return ("f64", f"_mm512_cvtepi32_pd({c})")
                    if isa == "avx2":
                        return ("f64", f"_mm256_cvtepi32_pd({c})")
                    if isa == "wasm128":
                        return ("f64", f"wasm_f64x2_convert_low_i32x4({c})")
                    return ("f64", f"vcvtq_f64_s64(vmovl_s32({c}))")
                return None
            if t.base == "f32":
                if kind == "f32" or (f64_mode and kind == "f32_n"):
                    return v
                if kind == "f64" and f64_mode:
                    if isa == "avx512":
                        return ("f32_n", f"_mm512_cvtpd_ps({c})")
                    if isa == "avx2":
                        return ("f32_n", f"_mm256_cvtpd_ps({c})")
                    if isa == "wasm128":
                        return ("f32_n", f"wasm_f32x4_demote_f64x2_zero({c})")
                    return ("f32_n", f"vcvt_f32_f64({c})")
                if kind == "i32" and not f64_mode:
                    if isa == "avx512":
                        return ("f32", f"_mm512_cvtepi32_ps({c})")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_convert_i32x4({c})")
                    return (
                        "f32",
                        f"_mm256_cvtepi32_ps({c})" if isa == "avx2" else f"vcvtq_f32_s32({c})",
                    )
                if kind == "u32_pos" and not f64_mode:
                    if isa == "avx512":
                        return ("f32", f"_mm512_cvtepi32_ps({c})")
                    if isa == "avx2":
                        return ("f32", f"_mm256_cvtepi32_ps({c})")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_convert_u32x4({c})")
                    return ("f32", f"vcvtq_f32_u32({c})")
                if kind == "u32" and not f64_mode:
                    if isa == "avx512":
                        return ("f32", f"_mm512_cvtepu32_ps({c})")
                    if isa == "avx2":
                        return ("f32", f"xl_vcvtepu32_ps_256({c})")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_convert_u32x4({c})")
                    return ("f32", f"vcvtq_f32_u32({c})")
            if t.base == "i32" and not f64_mode:
                if kind == "i32":
                    return v
                if kind == "f32":
                    if isa == "avx512":
                        return ("i32", f"_mm512_cvttps_epi32({c})")
                    if isa == "wasm128":
                        return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                    return (
                        "i32",
                        f"_mm256_cvttps_epi32({c})" if isa == "avx2" else f"vcvtq_s32_f32({c})",
                    )
            if t.base == "u16" and kind == "u16_in_i32":
                return v
            if t.base == "i8" and kind == "f32" and not f64_mode:
                if isa == "avx512":
                    return ("i32", f"_mm512_cvttps_epi32({c})")
                if isa == "wasm128":
                    return ("i32", f"wasm_i32x4_trunc_sat_f32x4({c})")
                return (
                    "i32",
                    f"_mm256_cvttps_epi32({c})" if isa == "avx2" else f"vcvtq_s32_f32({c})",
                )
            if t.base == "i8" and kind == "i32" and not f64_mode:
                return ("i8", c)
            return None
        if isinstance(e, Call):
            n = e.name
            if not f64_mode and (n == "f32_to_bf16" or n in self.bf16_rne_fns) and len(e.args) == 1:
                av = self.vexpr(e.args[0], isa, vmap, var, off, pre, luts, **kw)
                if av is not None and av[0] == "f32":
                    sfx = {"avx512": "512", "avx2": "256", "neon": "neon", "wasm128": "wasm128"}[isa]
                    return ("u16_in_i32", f"xl_vf32_to_bf16_{sfx}({av[1]})")
                return None
            if not f64_mode and n == "bf16_to_f32" and len(e.args) == 1 and isinstance(e.args[0], Index):
                ix = e.args[0]
                if ix.ty is not None and ix.ty.base == "u16" and not ix.ty.is_array and not ix.ty.ptr:
                    bn = self._index_base_name(ix)
                    if not (written_bases is not None and bn in written_bases):
                        addr = self.vaddr(ix, var, off)
                        if addr is not None:
                            if read_bases is not None and bn is not None:
                                read_bases.add(bn)
                            if isa == "avx512":
                                return ("f32", f"_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)({addr}))), 16))")
                            if isa == "avx2":
                                return ("f32", f"_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)({addr}))), 16))")
                            if isa == "wasm128":
                                return ("f32", f"wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero({addr})), 16)")
                            return ("f32", f"vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16({addr})), 16))")
            if (
                not f64_mode
                and luts is not None and pre is not None and n in self.pure_u8_f32
                and len(e.args) == 1 and isinstance(e.args[0], Index)
            ):
                arg_ix = e.args[0]
                if arg_ix.ty is not None and arg_ix.ty.base == "u8" and not arg_ix.ty.is_array and not arg_ix.ty.ptr:
                    addr = self.vaddr(arg_ix, var, off)
                    if addr is not None:
                        lut_var = luts.setdefault(n, self.fresh(f"_lut_{n}"))
                        lp = self.fresh("_lp")
                        lv = self.fresh("_lv")
                        pre.append(f"const uint8_t *{lp} = {addr};")
                        if isa == "avx512":
                            elems = ", ".join(f"{lut_var}[{lp}[{j}]]" for j in range(16))
                            pre.append(f"__m512 {lv} = _mm512_setr_ps({elems});")
                        elif isa == "avx2":
                            pre.append(
                                f"__m256 {lv} = _mm256_setr_ps("
                                f"{lut_var}[{lp}[0]], {lut_var}[{lp}[1]], "
                                f"{lut_var}[{lp}[2]], {lut_var}[{lp}[3]], "
                                f"{lut_var}[{lp}[4]], {lut_var}[{lp}[5]], "
                                f"{lut_var}[{lp}[6]], {lut_var}[{lp}[7]]);"
                            )
                        elif isa == "wasm128":
                            pre.append(
                                f"v128_t {lv} = wasm_f32x4_make("
                                f"{lut_var}[{lp}[0]], {lut_var}[{lp}[1]], "
                                f"{lut_var}[{lp}[2]], {lut_var}[{lp}[3]]);"
                            )
                        else:
                            la = self.fresh("_la")
                            pre.append(
                                f"float {la}[4] = {{{lut_var}[{lp}[0]], "
                                f"{lut_var}[{lp}[1]], {lut_var}[{lp}[2]], "
                                f"{lut_var}[{lp}[3]]}};"
                            )
                            pre.append(f"float32x4_t {lv} = vld1q_f32({la});")
                        return ("f32", lv)
            if not f64_mode and n == "from_bits_f32" and len(e.args) == 1:
                sh = e.args[0]
                if (
                    isinstance(sh, Bin) and sh.op == "<<"
                    and isinstance(sh.right, Num) and not num_is_float(sh.right.raw)
                    and int(sh.right.raw, 0) == 16
                    and isinstance(sh.left, Cast)
                    and self.ck.resolve(sh.left.type, allow_dynamic=False).base == "u32"
                    and isinstance(sh.left.expr, Index)
                ):
                    ix = sh.left.expr
                    if ix.ty is not None and ix.ty.base == "u16" and not ix.ty.is_array and not ix.ty.ptr:
                        bn = self._index_base_name(ix)
                        if not (written_bases is not None and bn in written_bases):
                            addr = self.vaddr(ix, var, off)
                            if addr is not None:
                                if read_bases is not None and bn is not None:
                                    read_bases.add(bn)
                                if isa == "avx512":
                                    return (
                                        "f32",
                                        f"_mm512_castsi512_ps(_mm512_slli_epi32("
                                        f"_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)({addr}))), 16))",
                                    )
                                if isa == "avx2":
                                    return (
                                        "f32",
                                        f"_mm256_castsi256_ps(_mm256_slli_epi32("
                                        f"_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)({addr}))), 16))",
                                    )
                                if isa == "wasm128":
                                    return (
                                        "f32",
                                        f"wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(wasm_v128_load64_zero({addr})), 16)",
                                    )
                                return (
                                    "f32",
                                    f"vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16({addr})), 16))",
                                )
            if n in self.ck.fns:
                return None
            args = [self.vexpr(a, isa, vmap, var, off, pre, luts, **kw) for a in e.args]
            if any(a is None for a in args):
                return None
            kinds = [a[0] for a in args]  # type: ignore[index]
            cs = [a[1] for a in args]  # type: ignore[index]
            if (
                "spear_fast" in self.fn_attrs and isa == "avx512"
                and n in ("gelu_fast", "spear_fast_gelu") and kinds[0] == "f32"
            ):
                return ("f32", f"xl_vspear_gelu_quintic_512({cs[0]})")
            if n in ("exp_fast", "tanh_fast", "sigmoid_fast", "silu_fast", "gelu_fast") and len(kinds) == 1 and kinds[0] == "f32":
                sfx = {"avx512": "512", "avx2": "256", "neon": "neon", "wasm128": "wasm128"}[isa]
                return ("f32", f"xl_v{n}_{sfx}({cs[0]})")
            if n == "swiglu_fast" and len(kinds) == 2 and kinds[0] == "f32" and kinds[1] == "f32":
                sfx = {"avx512": "512", "avx2": "256", "neon": "neon", "wasm128": "wasm128"}[isa]
                prod = self.vbin(isa, "*", "f32", cs[1], f"xl_vsilu_fast_{sfx}({cs[0]})")
                return ("f32", prod) if prod else None
            if n == "fabs" and len(kinds) == 1:
                if kinds[0] == "f32":
                    if isa == "avx512":
                        return (
                            "f32",
                            f"_mm512_castsi512_ps(_mm512_andnot_si512("
                            f"_mm512_set1_epi32((int)0x80000000u), _mm512_castps_si512({cs[0]})))",
                        )
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_abs({cs[0]})")
                    return (
                        "f32",
                        f"_mm256_andnot_ps(_mm256_set1_ps(-0.0f), {cs[0]})"
                        if isa == "avx2" else f"vabsq_f32({cs[0]})",
                    )
                if kinds[0] == "f64":
                    if isa == "avx512":
                        return (
                            "f64",
                            f"_mm512_castsi512_pd(_mm512_andnot_si512("
                            f"_mm512_castpd_si512(_mm512_set1_pd(-0.0)), _mm512_castpd_si512({cs[0]})))",
                        )
                    if isa == "wasm128":
                        return ("f64", f"wasm_f64x2_abs({cs[0]})")
                    return (
                        "f64",
                        f"_mm256_andnot_pd(_mm256_set1_pd(-0.0), {cs[0]})"
                        if isa == "avx2" else f"vabsq_f64({cs[0]})",
                    )
            if n == "round" and len(kinds) == 1 and kinds[0] == "f32":
                if isa == "avx512":
                    return ("f32", f"xl_vround_ps_512({cs[0]})")
                if isa == "wasm128":
                    return ("f32", f"xl_vround_wasm128({cs[0]})")
                return (
                    "f32",
                    f"xl_vround_ps({cs[0]})" if isa == "avx2" else f"xl_vround_f32({cs[0]})",
                )
            if n == "clamp" and len(kinds) == 3:
                if all(k == "f32" for k in kinds):
                    if isa == "avx512":
                        return ("f32", f"_mm512_max_ps({cs[1]}, _mm512_min_ps({cs[2]}, {cs[0]}))")
                    if isa == "wasm128":
                        # Fix NaN propagation: pmax(lo, pmin(hi, x)) keeps x when x is NaN
                        return ("f32", f"wasm_f32x4_pmax(wasm_f32x4_pmin({cs[0]}, {cs[2]}), {cs[1]})")
                    mn = (
                        f"_mm256_min_ps({cs[2]}, {cs[0]})" if isa == "avx2"
                        else f"vminq_f32({cs[2]}, {cs[0]})"
                    )
                    mx = (
                        f"_mm256_max_ps({cs[1]}, {mn})" if isa == "avx2"
                        else f"vmaxq_f32({cs[1]}, {mn})"
                    )
                    return ("f32", mx)
                if all(k == "f64" for k in kinds):
                    if isa == "avx512":
                        return ("f64", f"_mm512_max_pd({cs[1]}, _mm512_min_pd({cs[2]}, {cs[0]}))")
                    if isa == "wasm128":
                        return ("f64", f"wasm_f64x2_pmax(wasm_f64x2_pmin({cs[0]}, {cs[2]}), {cs[1]})")
                    mn = (
                        f"_mm256_min_pd({cs[2]}, {cs[0]})" if isa == "avx2"
                        else f"vminq_f64({cs[2]}, {cs[0]})"
                    )
                    mx = (
                        f"_mm256_max_pd({cs[1]}, {mn})" if isa == "avx2"
                        else f"vmaxq_f64({cs[1]}, {mn})"
                    )
                    return ("f64", mx)
                if all(k == "i32" for k in kinds):
                    if isa == "avx512":
                        return ("i32", f"_mm512_max_epi32(_mm512_min_epi32({cs[0]}, {cs[2]}), {cs[1]})")
                    if isa == "avx2":
                        return ("i32", f"_mm256_max_epi32(_mm256_min_epi32({cs[0]}, {cs[2]}), {cs[1]})")
                    if isa == "wasm128":
                        return ("i32", f"wasm_i32x4_max(wasm_i32x4_min({cs[0]}, {cs[2]}), {cs[1]})")
                    return ("i32", f"vmaxq_s32(vminq_s32({cs[0]}, {cs[2]}), {cs[1]})")
            if n == "fma" and len(kinds) == 3 and kinds[0] == kinds[1] == kinds[2] and kinds[0] in ("f32", "f64"):
                return (kinds[0], self.vfma(isa, cs[0], cs[1], cs[2], kind=kinds[0]))
            if n == "sqrt" and len(kinds) == 1:
                if kinds[0] == "f32":
                    if isa == "avx512":
                        return ("f32", f"_mm512_sqrt_ps({cs[0]})")
                    if isa == "avx2":
                        return ("f32", f"_mm256_sqrt_ps({cs[0]})")
                    if isa == "wasm128":
                        return ("f32", f"wasm_f32x4_sqrt({cs[0]})")
                    return ("f32", f"xl_vsqrt_f32({cs[0]})")
                if kinds[0] == "f64":
                    if isa == "avx512":
                        return ("f64", f"_mm512_sqrt_pd({cs[0]})")
                    if isa == "avx2":
                        return ("f64", f"_mm256_sqrt_pd({cs[0]})")
                    if isa == "wasm128":
                        return ("f64", f"wasm_f64x2_sqrt({cs[0]})")
                    return ("f64", f"vsqrtq_f64({cs[0]})")
            if n in ("fmin", "min", "fmax", "max") and len(kinds) == 2 and kinds[0] == kinds[1]:
                is_min = n in ("fmin", "min")
                if kinds[0] == "f32":
                    if isa == "avx512":
                        fn = "_mm512_min_ps" if is_min else "_mm512_max_ps"
                    elif isa == "avx2":
                        fn = "_mm256_min_ps" if is_min else "_mm256_max_ps"
                    elif isa == "wasm128":
                        fn = "wasm_f32x4_pmin" if is_min else "wasm_f32x4_pmax"
                    else:
                        fn = "vminq_f32" if is_min else "vmaxq_f32"
                    if isa in ("avx512", "avx2") and isinstance(e.args[0], Num) and not isinstance(e.args[1], Num):
                        return ("f32", f"{fn}({cs[1]}, {cs[0]})")
                    return ("f32", f"{fn}({cs[0]}, {cs[1]})")
                if kinds[0] == "f64":
                    if isa == "avx512":
                        fn = "_mm512_min_pd" if is_min else "_mm512_max_pd"
                    elif isa == "avx2":
                        fn = "_mm256_min_pd" if is_min else "_mm256_max_pd"
                    elif isa == "wasm128":
                        fn = "wasm_f64x2_pmin" if is_min else "wasm_f64x2_pmax"
                    else:
                        fn = "vminq_f64" if is_min else "vmaxq_f64"
                    if isa in ("avx512", "avx2") and isinstance(e.args[0], Num) and not isinstance(e.args[1], Num):
                        return ("f64", f"{fn}({cs[1]}, {cs[0]})")
                    return ("f64", f"{fn}({cs[0]}, {cs[1]})")
                if kinds[0] == "i32":
                    if isa == "avx512":
                        fn = "_mm512_min_epi32" if is_min else "_mm512_max_epi32"
                    elif isa == "avx2":
                        fn = "_mm256_min_epi32" if is_min else "_mm256_max_epi32"
                    elif isa == "wasm128":
                        fn = "wasm_i32x4_min" if is_min else "wasm_i32x4_max"
                    else:
                        fn = "vminq_s32" if is_min else "vmaxq_s32"
                    return ("i32", f"{fn}({cs[0]}, {cs[1]})")
            return None
        if isinstance(e, Ternary):
            c = e.cond
            if not (isinstance(c, Bin) and c.op in ("<", "<=", ">", ">=", "==", "!=")):
                return None
            vl = self.vexpr(c.left, isa, vmap, var, off, pre, luts, **kw)
            vr = self.vexpr(c.right, isa, vmap, var, off, pre, luts, **kw)
            va = self.vexpr(e.a, isa, vmap, var, off, pre, luts, **kw)
            vb = self.vexpr(e.b, isa, vmap, var, off, pre, luts, **kw)
            if vl is None or vr is None or va is None or vb is None:
                return None
            if vl[0] != vr[0] or va[0] != vb[0]:
                return None
            ck, rk = vl[0], va[0]
            if not (
                (not f64_mode and ck in ("f32", "i32") and rk in ("f32", "i32"))
                or (f64_mode and ck in ("f64", "i32_n") and rk == "f64")
            ):
                return None
            mask = self._emit_cmp_mask(isa, c.op, ck, vl[1], vr[1])
            if mask is None:
                return None
            if isa == "avx512":
                blend_fn = {"f32": "_mm512_mask_mov_ps", "f64": "_mm512_mask_mov_pd", "i32": "_mm512_mask_mov_epi32"}[rk]
                return (rk, f"{blend_fn}({vb[1]}, {mask}, {va[1]})")
            if isa == "avx2":
                if rk == "f32":
                    m_cast = mask if ck == "f32" else f"_mm256_castsi256_ps({mask})"
                    return ("f32", f"_mm256_blendv_ps({vb[1]}, {va[1]}, {m_cast})")
                if rk == "f64":
                    m_cast = mask if ck == "f64" else f"_mm256_castsi256_pd({mask})"
                    return ("f64", f"_mm256_blendv_pd({vb[1]}, {va[1]}, {m_cast})")
                m_cast = mask if ck == "i32" else f"_mm256_castps_si256({mask})"
                return ("i32", f"_mm256_blendv_epi8({vb[1]}, {va[1]}, {m_cast})")
            if isa == "wasm128":
                return (rk, f"wasm_v128_bitselect({va[1]}, {vb[1]}, {mask})")
            blend_fn = {"f32": "vbslq_f32", "f64": "vbslq_f64", "i32": "vbslq_s32"}[rk]
            return (rk, f"{blend_fn}({mask}, {va[1]}, {vb[1]})")
        if isinstance(e, Index):
            t = e.ty
            if t is None or t.is_array or t.ptr or self.bounds_check:
                return None
            if store_fwd is not None:
                ikey = self._index_key(e)
                if ikey in store_fwd:
                    return store_fwd[ikey]
            bn = self._index_base_name(e)
            # Loop-invariant Index broadcast (e.g. gamma[ch], beta[ch], s[b])
            if var not in collect_names(e):
                if written_bases is not None and bn in written_bases:
                    return None
                if inv_read_bases is not None and bn is not None:
                    inv_read_bases.add(bn)
                if t.base == "f64":
                    if not f64_mode:
                        return None
                    return ("f64", self.vset1(isa, "f64", self.expr(e)))
                if t.base == "f32":
                    k = "f32_n" if f64_mode else "f32"
                    return (k, self.vset1(isa, k, self.expr(e)))
                if t.base == "i32":
                    k = "i32_n" if f64_mode else "i32"
                    return (k, self.vset1(isa, k, self.expr(e)))
                if t.base == "u32" and not f64_mode:
                    return ("u32", self.vset1(isa, "u32", self.expr(e)))
                return None
            if written_bases is not None and bn in written_bases:
                return None
            addr = self.vaddr(e, var, off)
            if addr is None:
                return None
            if read_bases is not None and bn is not None:
                read_bases.add(bn)
            if f64_mode:
                if t.base == "f64":
                    al = self._is_aligned_index(e, isa, var, 8, loop_start_const)
                    return ("f64", self.vload(isa, "f64", addr, aligned=al))
                if t.base == "f32":
                    return ("f32_n", self.vload(isa, "f32_n", addr))
                if t.base == "i32":
                    return ("i32_n", self.vload(isa, "i32_n", addr))
                return None
            if t.base == "f32":
                al = self._is_aligned_index(e, isa, var, 4, loop_start_const)
                return ("f32", self.vload(isa, "f32", addr, aligned=al))
            if t.base == "i32":
                al = self._is_aligned_index(e, isa, var, 4, loop_start_const)
                return ("i32", self.vload(isa, "i32", addr, aligned=al))
            if t.base == "u32":
                al = self._is_aligned_index(e, isa, var, 4, loop_start_const)
                return ("u32", self.vload(isa, "u32", addr, aligned=al))
            if t.base == "i8":
                return ("i32", self.vload(isa, "i8", addr))
            return None
        return None

    def vplan(
        self,
        body: Block,
        isa: str,
        var: str,
        off: str = "0",
        luts: Optional[dict[str, str]] = None,
        *,
        f64_mode: bool = False,
        loop_start_const: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        # Fast-path for i8 * i8 -> i32 dot product via madd_epi16 / vpadalq / wasm_i32x4_dot_i16x8
        if not f64_mode and not luts:
            i8_dot = self._match_i8_dot(body, var)
            if i8_dot is not None:
                acc_name, ix_a, ix_b = i8_dot
                addr_a = self.vaddr(ix_a, var, off)
                addr_b = self.vaddr(ix_b, var, off)
                if addr_a is not None and addr_b is not None:
                    if isa == "avx512bw":
                        ve = (
                            f"_mm512_madd_epi16("
                            f"_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)({addr_a}))), "
                            f"_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)({addr_b}))))"
                        )
                        lanes = VLANES_I8DOT["avx512bw"]
                    elif isa == "avx2":
                        ve = (
                            f"_mm256_madd_epi16("
                            f"_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)({addr_a}))), "
                            f"_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)({addr_b}))))"
                        )
                        lanes = VLANES_I8DOT["avx2"]
                    elif isa == "wasm128":
                        ve = (
                            f"wasm_i32x4_dot_i16x8("
                            f"wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero({addr_a})), "
                            f"wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero({addr_b})))"
                        )
                        lanes = VLANES_I8DOT["wasm128"]
                    elif isa == "neon":
                        ve = f"vmull_s8(vld1_s8({addr_a}), vld1_s8({addr_b}))"
                        lanes = VLANES_I8DOT["neon"]
                    else:
                        ve = ""
                        lanes = 0
                    if ve:
                        red_entry = {
                            "kind": "sum", "dtype": "i32", "acc": acc_name,
                            "vexpr": ve, "i8_dot_neon": (isa == "neon"),
                        }
                        return {
                            "lanes": lanes, "f64_mode": False, "i8_dot": True,
                            "pre": [], "lines": [],
                            "red": red_entry, "reds": [red_entry], "luts": {},
                        }
                return None

        if isa == "avx512bw":
            return None

        vmap: dict[str, tuple[str, str]] = {}
        pre: list[str] = []
        lines: list[str] = []
        reds: list[dict[str, Any]] = []
        red_accs: set[str] = set()
        seen_names: set[str] = set()
        i8_safe_vars: set[str] = set()
        store_fwd: dict[str, tuple[str, str]] = {}
        store_fwd_bases: dict[str, str] = {}
        written_bases: set[str] = set()
        written_ptr = False
        inv_read_bases: set[str] = set()
        red_read_bases: set[str] = set()
        vexpr_kw: dict[str, Any] = {
            "f64_mode": f64_mode,
            "loop_start_const": loop_start_const,
            "store_fwd": store_fwd,
            "written_bases": written_bases,
            "inv_read_bases": inv_read_bases,
        }
        stmts = body.stmts
        for st_idx, st in enumerate(stmts):
            if isinstance(st, Let):
                if st.type_ref is not None and self.ck.resolve(st.type_ref, allow_dynamic=False).is_array:
                    return None
                if st.name in red_accs:
                    return None
                rhs_names = collect_names(st.expr)
                if rhs_names & red_accs:
                    return None
                v = self.vexpr(st.expr, isa, vmap, var, off, pre, luts, **vexpr_kw)
                if v is None:
                    return None
                if st.expr is not None and self._is_i8_clamped(st.expr, i8_safe_vars):
                    i8_safe_vars.add(st.name)
                seen_names |= rhs_names
                tmp = self.fresh(f"_v{st.name}")
                pre.append(f"{self.vtype(isa, v[0])} {tmp} = {v[1]};")
                vmap[st.name] = (v[0], tmp)
                continue
            # Match `acc += expr` / `acc = acc + expr` / `acc = expr + acc`
            add_match = None
            minmax_match = None
            if isinstance(st, Assign) and isinstance(st.target, Ident):
                if st.op == "+=":
                    add_match = (st.target.name, st.expr)
                elif st.op == "=" and isinstance(st.expr, Bin) and st.expr.op == "+":
                    if isinstance(st.expr.left, Ident) and st.expr.left.name == st.target.name:
                        add_match = (st.target.name, st.expr.right)
                    elif isinstance(st.expr.right, Ident) and st.expr.right.name == st.target.name:
                        add_match = (st.target.name, st.expr.left)
                elif st.op == "=" and isinstance(st.expr, Call) and st.expr.name in ("max", "fmax", "min", "fmin") and len(st.expr.args) == 2:
                    a0, a1 = st.expr.args
                    if isinstance(a0, Ident) and a0.name == st.target.name:
                        minmax_match = (
                            "max" if st.expr.name in ("max", "fmax") else "min",
                            st.target.name, a1, st.expr.name in ("fmax", "fmin"),
                        )
                    elif isinstance(a1, Ident) and a1.name == st.target.name:
                        minmax_match = (
                            "max" if st.expr.name in ("max", "fmax") else "min",
                            st.target.name, a0, st.expr.name in ("fmax", "fmin"),
                        )
            if add_match is not None:
                if luts or any(r["kind"] == "argmax" for r in reds):
                    return None
                acc_name, add_rhs = add_match
                if acc_name == var or acc_name in vmap or acc_name in red_accs:
                    return None
                rhs_names = collect_names(add_rhs)
                if acc_name in seen_names or acc_name in rhs_names or (rhs_names & red_accs):
                    return None
                acc_ty = st.target.ty
                if acc_ty is None or acc_ty.is_array or acc_ty.ptr or acc_ty.base not in ("f32", "f64", "i32"):
                    return None
                if f64_mode and acc_ty.base != "f64":
                    return None
                fma_ab: Optional[tuple[str, str]] = None
                v: Optional[tuple[str, str]] = None
                r_reads: set[str] = set()
                if acc_ty.base in ("f32", "f64") and isinstance(add_rhs, Bin) and add_rhs.op == "*":
                    sub_pre: list[str] = []
                    sub_reads: set[str] = set()
                    vl = self.vexpr(add_rhs.left, isa, vmap, var, off, sub_pre, read_bases=sub_reads, **vexpr_kw)
                    vr = self.vexpr(add_rhs.right, isa, vmap, var, off, sub_pre, read_bases=sub_reads, **vexpr_kw)
                    if vl is not None and vr is not None and vl[0] == acc_ty.base and vr[0] == acc_ty.base:
                        pre.extend(sub_pre)
                        r_reads |= sub_reads
                        fma_ab = (vl[1], vr[1])
                        v = (acc_ty.base, self.vbin(isa, "*", acc_ty.base, vl[1], vr[1]) or "")
                if v is None:
                    v = self.vexpr(add_rhs, isa, vmap, var, off, pre, read_bases=r_reads, **vexpr_kw)
                if v is None or v[0] != acc_ty.base:
                    return None
                red_read_bases |= r_reads
                seen_names |= rhs_names
                red_accs.add(acc_name)
                r_entry: dict[str, Any] = {"kind": "sum", "dtype": acc_ty.base, "acc": acc_name, "vexpr": v[1]}
                if fma_ab is not None:
                    r_entry["fma_ab"] = fma_ab
                reds.append(r_entry)
                continue
            if minmax_match is not None:
                if luts or any(r["kind"] == "argmax" for r in reds):
                    return None
                rkind, acc_name, rhs_node, is_fmm = minmax_match
                if acc_name == var or acc_name in vmap or acc_name in red_accs:
                    return None
                rhs_names = collect_names(rhs_node)
                if acc_name in seen_names or acc_name in rhs_names or (rhs_names & red_accs):
                    return None
                acc_ty = st.target.ty
                if acc_ty is None or acc_ty.is_array or acc_ty.ptr or acc_ty.base not in ("f32", "f64", "i32"):
                    return None
                if f64_mode and acc_ty.base != "f64":
                    return None
                r_reads = set()
                v = self.vexpr(rhs_node, isa, vmap, var, off, pre, read_bases=r_reads, **vexpr_kw)
                if v is None or v[0] != acc_ty.base:
                    return None
                red_read_bases |= r_reads
                seen_names |= rhs_names
                red_accs.add(acc_name)
                reds.append({
                    "kind": rkind, "dtype": acc_ty.base, "acc": acc_name,
                    "vexpr": v[1], "is_fminmax": is_fmm,
                })
                continue
            if isinstance(st, Assign) and isinstance(st.target, Index) and st.op in ("=", "+=", "-=", "*=", "/="):
                if any(r["kind"] == "argmax" for r in reds):
                    return None
                addr = self.vaddr(st.target, var, off)
                t = st.target.ty
                if addr is None or t is None or t.is_array or t.ptr:
                    return None
                bn = self._index_base_name(st.target)
                if bn is not None and (bn in inv_read_bases or bn in red_read_bases):
                    return None
                if st.target.base.ty is not None and st.target.base.ty.ptr:
                    written_ptr = True
                elem_bytes = 8 if t.base == "f64" else 4
                al = (
                    t.base in ("f32", "f64", "i32", "u32")
                    and not (f64_mode and t.base != "f64")
                    and self._is_aligned_index(st.target, isa, var, elem_bytes, loop_start_const)
                )
                rhs_names = collect_names(st.expr)
                if rhs_names & red_accs:
                    return None
                if (
                    st.op in ("+=", "-=")
                    and t.base in ("f32", "f64")
                    and isinstance(st.expr, Bin) and st.expr.op == "*"
                ):
                    sub_pre = []
                    sub_luts = dict(luts) if luts is not None else None
                    vl = self.vexpr(st.expr.left, isa, vmap, var, off, sub_pre, sub_luts, **vexpr_kw)
                    vr = self.vexpr(st.expr.right, isa, vmap, var, off, sub_pre, sub_luts, **vexpr_kw)
                    expect_k = "f32_n" if (f64_mode and t.base == "f32") else t.base
                    if vl is not None and vr is not None and vl[0] == expect_k and vr[0] == expect_k:
                        pre.extend(sub_pre)
                        if luts is not None and sub_luts is not None:
                            luts.update(sub_luts)
                        old_v = self.vload(isa, expect_k, addr, aligned=al)
                        fma_fn = self.vfma if st.op == "+=" else self.vfnmadd
                        fma_e = fma_fn(isa, vl[1], vr[1], old_v, kind=expect_k)
                        line = self.vstore(isa, t.base, addr, (expect_k, fma_e), aligned=al, allow_stream=False)
                        if line is None:
                            return None
                        lines.append(line)
                        if bn is not None:
                            for fk in [k for k, b in store_fwd_bases.items() if b == bn]:
                                store_fwd.pop(fk, None)
                                store_fwd_bases.pop(fk, None)
                            written_bases.add(bn)
                        seen_names |= rhs_names
                        continue
                v = self.vexpr(st.expr, isa, vmap, var, off, pre, luts, **vexpr_kw)
                if v is None:
                    return None
                clamped = (t.base == "i8" and st.op == "=" and self._is_i8_clamped(st.expr, i8_safe_vars))
                # If this store's base is referenced later in the loop, hoist RHS into SSA temp for same-index forwarding
                later_uses_base = bn is not None and any(bn in collect_names(later) for later in stmts[st_idx + 1:])
                if st.op == "=" and later_uses_base and v[0] in ("f32", "f64", "i32", "f32_n"):
                    tmp_s = self.fresh("_vs")
                    pre.append(f"{self.vtype(isa, v[0])} {tmp_s} = {v[1]};")
                    v = (v[0], tmp_s)
                    line = self.vstore(isa, t.base, addr, v, clamped=clamped, aligned=al)
                elif st.op == "=":
                    line = self.vstore(isa, t.base, addr, v, clamped=clamped, aligned=al)
                else:
                    line = self.vacc_store(isa, t.base, addr, v, op=st.op, aligned=al)
                if line is None:
                    return None
                lines.append(line)
                if bn is not None:
                    for fk in [k for k, b in store_fwd_bases.items() if b == bn]:
                        store_fwd.pop(fk, None)
                        store_fwd_bases.pop(fk, None)
                    if st.op == "=" and later_uses_base and v[0] in ("f32", "f64", "i32", "f32_n"):
                        tkey = self._index_key(st.target)
                        store_fwd[tkey] = v
                        store_fwd_bases[tkey] = bn
                    written_bases.add(bn)
                seen_names |= rhs_names
                continue
            if isinstance(st, If) and st.otherwise is None:
                c = st.cond
                if not (isinstance(c, Bin) and c.op in (">", "<")):
                    return None
                # Pattern A: `if x > acc { acc = x }` or `if x < acc { acc = x }`
                if isinstance(c.right, Ident) and len(st.then.stmts) == 1:
                    a = st.then.stmts[0]
                    if (
                        isinstance(a, Assign) and a.op == "="
                        and isinstance(a.target, Ident)
                        and a.target.name == c.right.name
                        and a.expr == c.left
                    ):
                        if luts or any(r["kind"] == "argmax" for r in reds):
                            return None
                        acc_name = c.right.name
                        if acc_name == var or acc_name in vmap or acc_name in red_accs:
                            return None
                        rhs_names = collect_names(c.left)
                        if acc_name in seen_names or acc_name in rhs_names or (rhs_names & red_accs):
                            return None
                        acc_ty = a.target.ty
                        if acc_ty is None or acc_ty.is_array or acc_ty.ptr or acc_ty.base not in ("f32", "f64", "i32"):
                            return None
                        if f64_mode and acc_ty.base != "f64":
                            return None
                        r_reads = set()
                        v = self.vexpr(c.left, isa, vmap, var, off, pre, read_bases=r_reads, **vexpr_kw)
                        if v is None or v[0] != acc_ty.base:
                            return None
                        red_read_bases |= r_reads
                        seen_names |= rhs_names
                        red_accs.add(acc_name)
                        reds.append({
                            "kind": "max" if c.op == ">" else "min",
                            "dtype": acc_ty.base, "acc": acc_name,
                            "vexpr": v[1], "is_fminmax": False,
                        })
                        continue
                # Pattern C (1-var argmax): `if a[i] > a[bi] { bi = i }`
                if c.op == ">" and isinstance(c.right, Index) and len(st.then.stmts) == 1:
                    a = st.then.stmts[0]
                    if not (isinstance(a, Assign) and a.op == "=" and isinstance(a.target, Ident)):
                        return None
                    bi_name = a.target.name
                    if bi_name == var or bi_name in vmap:
                        return None
                    idx_cast = ""
                    if isinstance(a.expr, Ident) and a.expr.name == var:
                        pass
                    elif isinstance(a.expr, Cast) and isinstance(a.expr.expr, Ident) and a.expr.expr.name == var:
                        ct = self.ck.resolve(a.expr.type, allow_dynamic=False)
                        if ct.ptr or ct.is_array or ct.base not in ("i32", "usize", "u32", "i64", "u64"):
                            return None
                        idx_cast = f"({self.ctype(ct)})"
                    else:
                        return None
                    r_names = collect_names(c.right)
                    if var in r_names or bi_name not in r_names:
                        return None
                    rhs_names = seen_names | collect_names(c.left)
                    if bi_name in rhs_names:
                        return None
                    if reds or lines or luts:
                        return None
                    rt = c.right.ty
                    if rt is None or rt.is_array or rt.ptr or rt.base not in ("f32", "f64"):
                        return None
                    if f64_mode and rt.base != "f64":
                        return None
                    v = self.vexpr(c.left, isa, vmap, var, off, pre, **vexpr_kw)
                    if v is None or v[0] != rt.base:
                        return None
                    reds.append({
                        "kind": "argmax", "dtype": rt.base,
                        "acc": None, "init_expr": self.expr(c.right),
                        "idx": bi_name, "idx_cast": idx_cast, "vexpr": v[1],
                    })
                    continue
                # Pattern B (2-var argmax): `if x > bv { bv = x; bi = i }`
                if c.op == ">" and isinstance(c.right, Ident) and len(st.then.stmts) == 2:
                    a0, a1 = st.then.stmts[0], st.then.stmts[1]
                    if not (
                        isinstance(a0, Assign) and a0.op == "="
                        and isinstance(a0.target, Ident)
                        and a0.target.name == c.right.name
                        and a0.expr == c.left
                    ):
                        return None
                    if not (
                        isinstance(a1, Assign) and a1.op == "="
                        and isinstance(a1.target, Ident)
                        and a1.target.name != c.right.name
                        and a1.target.name != var
                    ):
                        return None
                    idx_cast = ""
                    if isinstance(a1.expr, Ident) and a1.expr.name == var:
                        pass
                    elif isinstance(a1.expr, Cast) and isinstance(a1.expr.expr, Ident) and a1.expr.expr.name == var:
                        ct = self.ck.resolve(a1.expr.type, allow_dynamic=False)
                        if ct.ptr or ct.is_array or ct.base not in ("i32", "usize", "u32", "i64", "u64"):
                            return None
                        idx_cast = f"({self.ctype(ct)})"
                    else:
                        return None
                    bv_name, bi_name = c.right.name, a1.target.name
                    rhs_names = seen_names | collect_names(c.left)
                    if bv_name in rhs_names or bi_name in rhs_names:
                        return None
                    if reds or lines or luts:
                        return None
                    bvt = a0.target.ty
                    if bvt is None or bvt.is_array or bvt.ptr or bvt.base not in ("f32", "f64"):
                        return None
                    if f64_mode and bvt.base != "f64":
                        return None
                    v = self.vexpr(c.left, isa, vmap, var, off, pre, **vexpr_kw)
                    if v is None or v[0] != bvt.base:
                        return None
                    reds.append({
                        "kind": "argmax", "dtype": bvt.base,
                        "acc": bv_name, "init_expr": None,
                        "idx": bi_name, "idx_cast": idx_cast, "vexpr": v[1],
                    })
                    continue
                return None
            return None
        if not reds and not lines:
            return None
        if written_bases & inv_read_bases:
            return None
        if reds and lines:
            if (
                luts
                or any(r["kind"] == "argmax" for r in reds)
                or written_ptr
                or bool(written_bases & red_read_bases)
            ):
                return None
        red = reds[0] if len(reds) == 1 else None
        plan_lanes = VLANES_F64[isa] if f64_mode else VLANES[isa]
        return {
            "lanes": plan_lanes, "f64_mode": f64_mode, "i8_dot": False,
            "pre": pre, "lines": lines,
            "red": red, "reds": reds,
            "luts": dict(luts) if luts is not None else {},
        }

    def zero_fill(self, s: For) -> Optional[tuple[str, Type, int]]:
        def const_int(e: Node) -> Optional[int]:
            try:
                v = self.ck.eval_const(e)
            except XLError:
                return None
            return v if isinstance(v, int) and not isinstance(v, bool) else None

        vars_: list[str] = []
        cur: Node = s
        while isinstance(cur, For):
            if const_int(cur.start) != 0:
                return None
            vars_.append(cur.var)
            if len(cur.body.stmts) != 1:
                return None
            cur = cur.body.stmts[0]
        if not (isinstance(cur, Assign) and cur.op == "=" and self.is_zero(cur.expr) and isinstance(cur.target, Index)):
            return None
        ix = cur.target
        if len(ix.indices) != len(vars_) or not all(
            isinstance(x, Ident) and x.name == v for x, v in zip(ix.indices, vars_)
        ):
            return None
        bt = ix.base.ty
        if bt is None or not bt.is_array or bt.ptr or bt.base in self.ck.structs or not bt.is_static_shape:
            return None
        cur = s
        for dim in bt.dims:
            if not isinstance(cur, For) or const_int(cur.end) != dim:
                return None
            cur = cur.body.stmts[0]
        return (self.expr(ix.base), bt, bt.flat)

    def _match_guarded_call(self, s: For) -> Optional[dict[str, Any]]:
        if not (isinstance(s.start, Num) and not num_is_float(s.start.raw) and int(s.start.raw, 0) == 0):
            return None
        if len(s.body.stmts) != 1 or not isinstance(s.body.stmts[0], ExprStmt):
            return None
        call = s.body.stmts[0].expr
        if not isinstance(call, Call) or call.name not in self.fn_asts:
            return None
        fn = self.fn_asts[call.name]
        if not fn.body.stmts or not isinstance(fn.body.stmts[0], If):
            return None
        g = fn.body.stmts[0]
        if (
            g.otherwise is not None or len(g.then.stmts) != 1
            or not isinstance(g.then.stmts[0], Return)
            or g.then.stmts[0].expr is not None
        ):
            return None
        c = g.cond
        pval_name: Optional[str] = None
        parr_ref: Optional[Index] = None
        if (
            isinstance(c, Un) and c.op == "!" and isinstance(c.expr, Bin)
            and c.expr.op == ">" and isinstance(c.expr.left, Ident)
            and isinstance(c.expr.right, Index)
        ):
            pval_name, parr_ref = c.expr.left.name, c.expr.right
        elif (
            isinstance(c, Bin) and c.op == "<=" and isinstance(c.left, Ident)
            and isinstance(c.right, Index)
        ):
            pval_name, parr_ref = c.left.name, c.right
        else:
            return None
        if (
            not isinstance(parr_ref.base, Ident) or len(parr_ref.indices) != 1
            or not isinstance(parr_ref.indices[0], Num)
            or num_is_float(parr_ref.indices[0].raw)
        ):
            return None
        parr_name = parr_ref.base.name
        if pval_name == parr_name:
            return None
        pnames = [p.name for p in fn.params]
        if pval_name not in pnames or parr_name not in pnames:
            return None
        iv, ia = pnames.index(pval_name), pnames.index(parr_name)
        if len(call.args) != len(pnames):
            return None
        arr_arg = call.args[ia]
        if not isinstance(arr_arg, Ident) or arr_arg.ty is None or not arr_arg.ty.is_array or arr_arg.ty.base != "f32":
            return None
        out_arr = arr_arg.name
        val_arg = call.args[iv]
        if out_arr in collect_names(val_arg):
            return None
        for idx_k, a in enumerate(call.args):
            if idx_k not in (iv, ia) and out_arr in collect_names(a):
                return None
        return {
            "st": s.body.stmts[0],
            "val_arg": val_arg,
            "thresh_expr": f"{out_arr}[{int(parr_ref.indices[0].raw, 0)}]",
        }

    def _const_int_or_none(self, e: Node) -> Optional[int]:
        try:
            v = self.ck.eval_const(e)
        except XLError:
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def _vexpr_u32_512(self, e: Node, vmap: dict[str, str], var: str, found: list[bool]) -> Optional[str]:
        if isinstance(e, Num):
            v = self._const_int_or_none(e)
            if v is None:
                return None
            return f"_mm512_set1_epi32((int)((uint32_t){v & 0xFFFFFFFF}u))"
        if isinstance(e, Ident):
            if e.name == var:
                return None
            if e.name in vmap:
                return vmap[e.name]
            t = e.ty
            if t is not None and not t.is_array and not t.ptr and t.base in ("u32", "i32"):
                return f"_mm512_set1_epi32((int)((uint32_t)({self.expr(e)})))"
            return None
        if isinstance(e, Index):
            addr = self.vaddr(e, var, "0")
            t = e.ty
            if addr is None or t is None or t.is_array or t.ptr or t.base not in ("u32", "i32"):
                return None
            return f"_mm512_loadu_si512((const __m512i *)({addr}))"
        if isinstance(e, Un) and e.op == "~":
            a = self._vexpr_u32_512(e.expr, vmap, var, found)
            return f"_mm512_xor_si512({a}, _mm512_set1_epi32(-1))" if a else None
        if isinstance(e, Bin) and e.op in ("&", "|", "^"):
            a = self._vexpr_u32_512(e.left, vmap, var, found)
            b = self._vexpr_u32_512(e.right, vmap, var, found)
            if a is None or b is None:
                return None
            fn = {"&": "_mm512_and_si512", "|": "_mm512_or_si512", "^": "_mm512_xor_si512"}[e.op]
            return f"{fn}({a}, {b})"
        if isinstance(e, Call) and e.name == "ternlog_u32" and len(e.args) == 4:
            imm = self._const_int_or_none(e.args[3])
            if imm is None or not (0 <= imm <= 255):
                return None
            va = self._vexpr_u32_512(e.args[0], vmap, var, found)
            vb = self._vexpr_u32_512(e.args[1], vmap, var, found)
            vc = self._vexpr_u32_512(e.args[2], vmap, var, found)
            if va is None or vb is None or vc is None:
                return None
            found[0] = True
            return f"_mm512_ternarylogic_epi32({va}, {vb}, {vc}, {imm})"
        return None

    def gen_ternlog_vec_for(self, s: For, env: dict[str, Type]) -> bool:
        if self._const_int_or_none(s.start) != 0:
            return False
        vmap: dict[str, str] = {}
        pre: list[str] = []
        stores: list[str] = []
        found = [False]
        for st in s.body.stmts:
            if isinstance(st, Let):
                if st.expr is None:
                    return False
                if st.type_ref is not None:
                    lt = self.ck.resolve(st.type_ref, allow_dynamic=False)
                    if lt.is_array or lt.ptr or lt.base not in ("u32", "i32"):
                        return False
                ve = self._vexpr_u32_512(st.expr, vmap, s.var, found)
                if ve is None:
                    return False
                tmp = self.fresh(f"_vt{st.name}")
                pre.append(f"__m512i {tmp} = {ve};")
                vmap[st.name] = tmp
            elif (
                isinstance(st, Assign) and st.op == "="
                and isinstance(st.target, Index) and st.target.ty is not None
                and st.target.ty.base in ("u32", "i32")
            ):
                addr = self.vaddr(st.target, s.var, "0")
                ve = self._vexpr_u32_512(st.expr, vmap, s.var, found)
                if addr is None or ve is None:
                    return False
                stores.append(f"_mm512_storeu_si512((__m512i *)({addr}), {ve});")
            else:
                return False
        if not found[0] or not stores:
            return False
        self.simd = True
        var = s.var
        end = self.fresh("_end")
        vn = self.fresh("_vn")
        inner = dict(env)
        inner[var] = Type("usize")
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
        self.emit("#if defined(__AVX512F__)")
        self.emit("{")
        self.ind += 1
        self.emit(f"size_t {var} = 0;")
        self.emit(f"const size_t {vn} = {end} & ~(size_t)15;")
        self.emit(f"for (; {var} < {vn}; {var} += 16) {{")
        self.ind += 1
        for line in pre + stores:
            self.emit(line)
        self.ind -= 1
        self.emit("}")
        self.emit(f"for (; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        self.emit("#else")
        self.emit(f"for (size_t {var} = 0; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "ternlog_avx512",
            "isas": {"avx512": {"lanes": 16, "unroll": 1, "step": 16}},
        })
        return True

    def _is_parallel_safe_outer(self, s: For, outer_locals: set[str]) -> bool:
        """Delegate soundness check to shared LoopAnalyzer (rejects RAW/WAW & impure calls)."""
        return self.analyzer.is_parallel_safe_outer(s, outer_locals)

    def _emit_shard_f32_sum(
        self, s: For, lo: str, hi: str, sa: str, acc_name: str,
        inner: dict[str, Type], isa: str,
    ) -> int:
        p0 = self.vplan(s.body, isa, s.var)
        lanes = VLANES[isa]
        self.emit(f"size_t {s.var} = {lo};")
        unroll = 1
        if p0 is not None and p0["red"] is not None and p0["red"]["kind"] == "sum" and p0["red"].get("dtype", "f32") == "f32":
            ps = [p0]
            for k in range(1, 4):
                pk = self.vplan(s.body, isa, s.var, str(k * lanes))
                if pk is None or pk["red"] is None or pk["red"]["kind"] != "sum":
                    break
                ps.append(pk)
            unroll = len(ps)
            span = self.fresh("_sspan")
            vn = self.fresh("_svn")
            va0 = self.fresh("_sva")
            self.emit(f"const size_t {span} = ({hi} > {lo}) ? ({hi} - {lo}) : 0;")
            self.emit(f"const size_t {vn} = {lo} + ({span} & ~(size_t){lanes - 1});")
            self.emit(f"{self.vtype(isa, 'f32')} {va0} = {self.vset1(isa, 'f32', '0')};")
            if unroll > 1:
                step = lanes * unroll
                vns = self.fresh("_svns")
                extra = [self.fresh("_svu") for _ in range(1, unroll)]
                all_vas = [va0, *extra]
                self.emit(f"const size_t {vns} = {lo} + ({span} & ~(size_t){step - 1});")
                self.emit(f"if ({vns} > {lo}) {{")
                self.ind += 1
                for ea in extra:
                    self.emit(f"{self.vtype(isa, 'f32')} {ea} = {self.vset1(isa, 'f32', '0')};")
                self.emit(f"for (; {s.var} < {vns}; {s.var} += {step}) {{")
                self.ind += 1
                for av, p in zip(all_vas, ps):
                    for line in p["pre"]:
                        self.emit(line)
                    fma_ab = p["red"].get("fma_ab")
                    if fma_ab is not None:
                        self.emit(f"{av} = {self.vfma(isa, fma_ab[0], fma_ab[1], av)};")
                    else:
                        self.emit(f"{av} = {self.vbin(isa, '+', 'f32', av, p['red']['vexpr'])};")
                self.ind -= 1
                self.emit("}")
                if len(all_vas) == 4:
                    self.emit(f"{all_vas[0]} = {self.vbin(isa, '+', 'f32', all_vas[0], all_vas[1])};")
                    self.emit(f"{all_vas[2]} = {self.vbin(isa, '+', 'f32', all_vas[2], all_vas[3])};")
                    self.emit(f"{all_vas[0]} = {self.vbin(isa, '+', 'f32', all_vas[0], all_vas[2])};")
                else:
                    for ea in extra:
                        self.emit(f"{va0} = {self.vbin(isa, '+', 'f32', va0, ea)};")
                self.ind -= 1
                self.emit("}")
            self.emit(f"for (; {s.var} < {vn}; {s.var} += {lanes}) {{")
            self.ind += 1
            for line in p0["pre"]:
                self.emit(line)
            fma_ab = p0["red"].get("fma_ab")
            if fma_ab is not None:
                self.emit(f"{va0} = {self.vfma(isa, fma_ab[0], fma_ab[1], va0)};")
            else:
                self.emit(f"{va0} = {self.vbin(isa, '+', 'f32', va0, p0['red']['vexpr'])};")
            self.ind -= 1
            self.emit("}")
            if isa == "avx512":
                self.emit(f"{sa} = _mm512_reduce_add_ps({va0});")
            elif isa == "avx2":
                self.emit(f"{sa} = xl_vhadd_ps_256({va0});")
            else:
                self.emit(f"{sa} = xl_vhadd_f32({va0});")
        self.emit(f"for (; {s.var} < {hi}; ++{s.var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            for st in s.body.stmts:
                m = self._match_kulisch_update(st) if isinstance(st, Assign) else None
                if m is not None and m[0] == acc_name and m[1] == "+":
                    self.emit(f"{sa} += {self.expr(m[2])};")
                else:
                    self.gen_stmt(st, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        return unroll

    def gen_parallel_det_for(self, s: For, env: dict[str, Type]) -> bool:
        attr_args = self.fn_attrs["parallel_det"]
        shards = 4
        if len(attr_args) == 1:
            sv = self._const_int_or_none(attr_args[0])
            if sv is None or not (1 <= sv <= 64):
                raise XLError("@parallel_det shard count must be a constant integer in 1..64")
            shards = sv
        inner = dict(env)
        inner[s.var] = Type("usize")

        p512 = self.vplan(s.body, "avx512", s.var)
        p_any = p512 or self.vplan(s.body, "avx2", s.var)
        if (
            p_any is not None and not p_any.get("lines")
            and p_any["red"] is not None and p_any["red"]["kind"] == "sum"
            and p_any["red"].get("dtype", "f32") == "f32"
        ):
            acc_name = p_any["red"]["acc"]
            self.simd = True
            start_v, end_v = self._emit_loop_bounds(s)
            span_v = self.fresh("_pspan")
            sh_acc = self.fresh("_sh_acc")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
            sa_v = self.fresh("_sa")
            self.emit(f"const size_t {span_v} = ({end_v} > {start_v}) ? ({end_v} - {start_v}) : 0;")
            self.emit(f"float {sh_acc}[{shards}] = {{0}};")
            self.emit("#ifdef _OPENMP")
            self.emit("#pragma omp parallel for schedule(static)")
            self.emit("#endif")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {{")
            self.ind += 1
            self.emit(f"const size_t {lo_v} = {start_v} + ((size_t){sh_i} * {span_v}) / {shards};")
            self.emit(f"const size_t {hi_v} = {start_v} + ((size_t)({sh_i} + 1) * {span_v}) / {shards};")
            self.emit(f"float {sa_v} = 0.0f;")
            self._in_parallel_det = True
            u512 = 1
            u256 = 1
            try:
                self.emit("#if defined(__AVX512F__)")
                u512 = self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "avx512")
                self.emit("#elif defined(__AVX2__)")
                u256 = self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "avx2")
                self.emit("#elif defined(__ARM_NEON)")
                self._emit_shard_f32_sum(s, lo_v, hi_v, sa_v, acc_name, inner, "neon")
                self.emit("#else")
                self.emit(f"for (size_t {s.var} = {lo_v}; {s.var} < {hi_v}; ++{s.var}) {{")
                self.ind += 1
                prev_rec = self._recording_facts
                self._recording_facts = False
                try:
                    for st in s.body.stmts:
                        m = self._match_kulisch_update(st) if isinstance(st, Assign) else None
                        if m is not None and m[0] == acc_name and m[1] == "+":
                            self.emit(f"{sa_v} += {self.expr(m[2])};")
                        else:
                            self.gen_stmt(st, inner)
                finally:
                    self._recording_facts = prev_rec
                self.ind -= 1
                self.emit("}")
                self.emit("#endif")
            finally:
                self._in_parallel_det = False
            self.emit(f"{sh_acc}[{sh_i}] = {sa_v};")
            self.ind -= 1
            self.emit("}")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {acc_name} += {sh_acc}[{sh_i}];")
            p_isas: dict[str, Any] = {
                "avx2": {"lanes": VLANES["avx2"], "unroll": u256, "step": VLANES["avx2"] * u256, "shards": shards}
            }
            if p512 is not None:
                p_isas["avx512"] = {"lanes": VLANES["avx512"], "unroll": u512, "step": VLANES["avx512"] * u512, "shards": shards}
            self._record_loop({
                "line": getattr(s, "line", 0),
                "var": s.var,
                "vectorized": True,
                "lowering": "parallel_det_simd",
                "isas": p_isas,
            })
            return True

        if self._is_parallel_safe_outer(s, set(env.keys())):
            start_v, end_v = self._emit_loop_bounds(s)
            span_v = self.fresh("_pspan")
            sh_i = self.fresh("_sh")
            lo_v = self.fresh("_slo")
            hi_v = self.fresh("_shi")
            self.emit(f"const size_t {span_v} = ({end_v} > {start_v}) ? ({end_v} - {start_v}) : 0;")
            self.emit("#ifdef _OPENMP")
            self.emit("#pragma omp parallel for schedule(static)")
            self.emit("#endif")
            self.emit(f"for (int {sh_i} = 0; {sh_i} < {shards}; ++{sh_i}) {{")
            self.ind += 1
            self.emit(f"const size_t {lo_v} = {start_v} + ((size_t){sh_i} * {span_v}) / {shards};")
            self.emit(f"const size_t {hi_v} = {start_v} + ((size_t)({sh_i} + 1) * {span_v}) / {shards};")
            self.emit(f"for (size_t {s.var} = {lo_v}; {s.var} < {hi_v}; ++{s.var}) {{")
            self.ind += 1
            self._in_parallel_det = True
            try:
                self.gen_block(s.body, inner)
            finally:
                self._in_parallel_det = False
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self._record_loop({
                "line": getattr(s, "line", 0),
                "var": s.var,
                "vectorized": False,
                "lowering": "parallel_det_outer",
                "isas": {},
            })
            return True
        return False

    def gen_guarded_call_for(self, s: For, env: dict[str, Type]) -> bool:
        info = self._match_guarded_call(s)
        if info is None:
            return False
        plans: dict[str, list[tuple[list[str], str]]] = {}
        for isa in ("avx512", "avx2", "neon", "wasm128"):
            chunks: list[tuple[list[str], str]] = []
            for k in range(4):
                pre: list[str] = []
                v = self.vexpr(info["val_arg"], isa, {}, s.var, str(k * VLANES[isa]), pre=pre)
                if v is None or v[0] != "f32":
                    break
                chunks.append((pre, v[1]))
            if chunks:
                plans[isa] = chunks
        if not plans:
            return False
        self.simd = True
        var = s.var
        end = self.fresh("_end")
        self.emit(f"const size_t {end} = {self._safe_loop_end(s.end)};")
        inner = dict(env)
        inner[var] = Type("usize")
        isa_macros = {
            "avx512": "__AVX512F__", "avx2": "__AVX2__",
            "neon": "__ARM_NEON", "wasm128": "__wasm_simd128__",
        }
        for k, isa in enumerate([x for x in ("avx512", "avx2", "neon", "wasm128") if x in plans]):
            self.emit(f"#{'if' if k == 0 else 'elif'} defined({isa_macros[isa]})")
            chunks = plans[isa]
            step = VLANES[isa] * len(chunks)
            vns = self.fresh("_vns")
            vth = self.fresh("_vth")
            self.emit("{")
            self.ind += 1
            self.emit(f"size_t {var} = 0;")
            self.emit(f"const size_t {vns} = {end} & ~(size_t){step - 1};")
            self.emit(f"{self.vtype(isa, 'f32')} {vth} = {self.vset1(isa, 'f32', info['thresh_expr'])};")
            self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
            self.ind += 1
            for pre, _ in chunks:
                for line in pre:
                    self.emit(line)
            if isa == "avx512":
                cmps = [f"(unsigned)_mm512_cmp_ps_mask({vc}, {vth}, _CMP_GT_OQ)" for _, vc in chunks]
                mvar = self.fresh("_gm")
                self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
                hit_cond = mvar
            elif isa == "avx2":
                cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({vc}, {vth}, _CMP_GT_OQ))" for _, vc in chunks]
                mvar = self.fresh("_gm")
                self.emit(f"int {mvar} = {' | '.join(cmps)};")
                hit_cond = mvar
            elif isa == "wasm128":
                acc_cmp = None
                for ci, (_, vc) in enumerate(chunks):
                    cvar = self.fresh(f"_gc{ci}")
                    self.emit(f"v128_t {cvar} = wasm_f32x4_gt({vc}, {vth});")
                    acc_cmp = cvar if acc_cmp is None else f"wasm_v128_or({acc_cmp}, {cvar})"
                hit_cond = f"wasm_v128_any_true({acc_cmp})"
            else:
                acc_cmp = None
                for ci, (_, vc) in enumerate(chunks):
                    cvar = self.fresh(f"_gc{ci}")
                    self.emit(f"uint32x4_t {cvar} = vcgtq_f32({vc}, {vth});")
                    acc_cmp = cvar if acc_cmp is None else f"vorrq_u32({acc_cmp}, {cvar})"
                u64var = self.fresh("_gu")
                self.emit(f"uint64x2_t {u64var} = vreinterpretq_u64_u32({acc_cmp});")
                hit_cond = f"(vgetq_lane_u64({u64var}, 0) | vgetq_lane_u64({u64var}, 1)) != 0"
            self.emit(f"if ({hit_cond}) {{")
            self.ind += 1
            gk = self.fresh("_gk")
            si = self.fresh(f"_{var}")
            sub_env = dict(inner)
            sub_env[si] = Type("usize")
            st_sub = subst_ident(info["st"], var, si)
            self.emit(f"for (size_t {gk} = 0; {gk} < {step}; ++{gk}) {{")
            self.ind += 1
            self.emit(f"size_t {si} = {var} + {gk};")
            self.gen_stmt(st_sub, sub_env)
            self.ind -= 1
            self.emit("}")
            self.emit(f"{vth} = {self.vset1(isa, 'f32', info['thresh_expr'])};")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit(f"for (; {var} < {end}; ++{var}) {{")
            self.ind += 1
            prev_rec = self._recording_facts
            self._recording_facts = False
            try:
                self.gen_block(s.body, inner)
            finally:
                self._recording_facts = prev_rec
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
        self.emit("#else")
        self.emit(f"for (size_t {var} = 0; {var} < {end}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "guarded_simd_call",
            "isas": {
                isa: {
                    "lanes": VLANES[isa],
                    "unroll": len(chunks),
                    "step": VLANES[isa] * len(chunks),
                }
                for isa, chunks in plans.items()
            },
        })
        return True

    def _isa_guard(self, isa: str, f64_mode: bool) -> str:
        if isa == "avx512bw":
            return "defined(__AVX512F__) && defined(__AVX512BW__)"
        if isa == "avx512":
            return "defined(__AVX512F__)"
        if isa == "avx2":
            return "defined(__AVX2__)"
        if isa == "neon":
            return "defined(__ARM_NEON) && defined(__aarch64__)" if f64_mode else "defined(__ARM_NEON)"
        return "defined(__wasm_simd128__)"

    def gen_vec_for(self, s: For, env: dict[str, Type]) -> bool:
        const_start = self._const_int_or_none(s.start)
        const_end = self._const_int_or_none(s.end)
        cs_eff = max(0, const_start) if const_start is not None else None
        ce_eff = max(0, const_end) if const_end is not None else None
        if ce_eff is not None and ce_eff <= 0:
            return False
        if cs_eff is not None and ce_eff is not None:
            const_span: Optional[int] = ce_eff - cs_eff
            if const_span < 2:
                return False
        else:
            const_span = None

        is_i8_dot = self._match_i8_dot(s.body, s.var) is not None
        f64_mode = (not is_i8_dot) and self._body_uses_f64(s.body)
        isa_order = ("avx512bw", "avx2", "neon", "wasm128") if is_i8_dot else ("avx512", "avx2", "neon", "wasm128")

        plans: dict[str, list[dict[str, Any]]] = {}
        for isa in isa_order:
            est_lanes = VLANES_I8DOT[isa] if is_i8_dot else (VLANES_F64[isa] if f64_mode else VLANES[isa])
            if const_span is not None and const_span < est_lanes:
                continue
            luts: dict[str, str] = {}
            p = self.vplan(s.body, isa, s.var, luts=luts, f64_mode=f64_mode, loop_start_const=cs_eff)
            if p is None:
                continue
            lanes = p["lanes"]
            if const_span is not None and const_span < lanes:
                continue
            ps = [p]
            reds = p.get("reds", [])
            if not reds or (len(reds) == 1 and reds[0]["kind"] in ("argmax", "sum", "max", "min")):
                max_u = 4 if const_span is None else min(4, max(1, const_span // lanes))
                for k in range(1, max_u):
                    q = self.vplan(
                        s.body, isa, s.var, str(k * lanes),
                        luts=luts, f64_mode=f64_mode, loop_start_const=cs_eff,
                    )
                    if q is None:
                        break
                    ps.append(q)
                p["luts"] = dict(luts)
            plans[isa] = ps
        if not plans:
            return False
        self.simd = True
        if cs_eff == 0:
            start_v = "0"
            end_v = self.fresh("_end")
            self.emit(f"const size_t {end_v} = {self._safe_loop_end(s.end)};")
        else:
            start_v, end_v = self._emit_loop_bounds(s)
        inner = dict(env)
        inner[s.var] = Type("usize")
        active_isas = [x for x in isa_order if x in plans]
        for k, isa in enumerate(active_isas):
            guard = self._isa_guard(isa, f64_mode)
            self.emit(f"#{'if' if k == 0 else 'elif'} {guard}")
            self.emit_plan(plans[isa], s, start_v, end_v, inner, isa)
        self.emit("#else")
        self.emit(f"for (size_t {s.var} = {start_v}; {s.var} < {end_v}; ++{s.var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, inner)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        self.emit("#endif")
        isa_facts: dict[str, Any] = {}
        for isa, ps in plans.items():
            reds = [r["kind"] for r in ps[0].get("reds", [])]
            if not reds and ps[0].get("red") is not None:
                reds = [ps[0]["red"]["kind"]]
            lanes = ps[0]["lanes"]
            isa_facts[isa] = {
                "lanes": lanes,
                "unroll": len(ps),
                "step": lanes * len(ps),
                "reductions": reds,
            }
        self._record_loop({
            "line": getattr(s, "line", 0),
            "var": s.var,
            "vectorized": True,
            "lowering": "simd_vec",
            "isas": isa_facts,
        })
        return True

    def _emit_argmax_step(
        self, chunks: list[dict[str, Any]], var: str, acc: str, bv: str, isa: str, lanes: int
    ) -> None:
        red0 = chunks[0]["red"]
        dtype = red0.get("dtype", "f32")
        bi, idx_cast = red0["idx"], red0["idx_cast"]
        ct = "double" if dtype == "f64" else "float"
        step = lanes * len(chunks)
        for p in chunks:
            for line in p["pre"]:
                self.emit(line)
        if isa == "avx512":
            cmp_fn = "_mm512_cmp_pd_mask" if dtype == "f64" else "_mm512_cmp_ps_mask"
            cmps = [f"(unsigned){cmp_fn}({p['red']['vexpr']}, {acc}, _CMP_GT_OQ)" for p in chunks]
            mvar = self.fresh("_am")
            self.emit(f"unsigned {mvar} = {' | '.join(cmps)};")
            hit_cond = mvar
        elif isa == "avx2":
            if dtype == "f64":
                cmps = [f"_mm256_movemask_pd(_mm256_cmp_pd({p['red']['vexpr']}, {acc}, _CMP_GT_OQ))" for p in chunks]
            else:
                cmps = [f"_mm256_movemask_ps(_mm256_cmp_ps({p['red']['vexpr']}, {acc}, _CMP_GT_OQ))" for p in chunks]
            mvar = self.fresh("_am")
            self.emit(f"int {mvar} = {' | '.join(cmps)};")
            hit_cond = mvar
        elif isa == "wasm128":
            cmp_fn = "wasm_f64x2_gt" if dtype == "f64" else "wasm_f32x4_gt"
            acc_cmp = None
            for ci, p in enumerate(chunks):
                cvar = self.fresh(f"_ac{ci}")
                self.emit(f"v128_t {cvar} = {cmp_fn}({p['red']['vexpr']}, {acc});")
                acc_cmp = cvar if acc_cmp is None else f"wasm_v128_or({acc_cmp}, {cvar})"
            hit_cond = f"wasm_v128_any_true({acc_cmp})"
        else:
            acc_cmp = None
            if dtype == "f64":
                for ci, p in enumerate(chunks):
                    cvar = self.fresh(f"_ac{ci}")
                    self.emit(f"uint64x2_t {cvar} = vcgtq_f64({p['red']['vexpr']}, {acc});")
                    acc_cmp = cvar if acc_cmp is None else f"vorrq_u64({acc_cmp}, {cvar})"
                hit_cond = f"(vgetq_lane_u64({acc_cmp}, 0) | vgetq_lane_u64({acc_cmp}, 1)) != 0"
            else:
                for ci, p in enumerate(chunks):
                    cvar = self.fresh(f"_ac{ci}")
                    self.emit(f"uint32x4_t {cvar} = vcgtq_f32({p['red']['vexpr']}, {acc});")
                    acc_cmp = cvar if acc_cmp is None else f"vorrq_u32({acc_cmp}, {cvar})"
                u64var = self.fresh("_au")
                self.emit(f"uint64x2_t {u64var} = vreinterpretq_u64_u32({acc_cmp});")
                hit_cond = f"(vgetq_lane_u64({u64var}, 0) | vgetq_lane_u64({u64var}, 1)) != 0"
        self.emit(f"if ({hit_cond}) {{")
        self.ind += 1
        chunk_arr = self.fresh("_achk")
        self.emit(f"{ct} {chunk_arr}[{step}];")
        for ci, p in enumerate(chunks):
            off = ci * lanes
            if isa == "avx512":
                st_fn = "_mm512_storeu_pd" if dtype == "f64" else "_mm512_storeu_ps"
                self.emit(f"{st_fn}({chunk_arr} + {off}, {p['red']['vexpr']});")
            elif isa == "wasm128":
                self.emit(f"wasm_v128_store({chunk_arr} + {off}, {p['red']['vexpr']});")
            elif isa == "avx2":
                st_fn = "_mm256_storeu_pd" if dtype == "f64" else "_mm256_storeu_ps"
                self.emit(f"{st_fn}({chunk_arr} + {off}, {p['red']['vexpr']});")
            else:
                st_fn = "vst1q_f64" if dtype == "f64" else "vst1q_f32"
                self.emit(f"{st_fn}({chunk_arr} + {off}, {p['red']['vexpr']});")
        ak = self.fresh("_ak")
        self.emit(f"for (size_t {ak} = 0; {ak} < {step}; ++{ak}) {{")
        self.ind += 1
        self.emit(f"if ({chunk_arr}[{ak}] > {bv}) {{ {bv} = {chunk_arr}[{ak}]; {bi} = {idx_cast}({var} + {ak}); }}")
        self.ind -= 1
        self.emit("}")
        self.emit(f"{acc} = {self.vset1(isa, dtype, bv)};")
        self.ind -= 1
        self.emit("}")

    def _emit_hreduce_expr(self, isa: str, kind: str, dtype: str, acc: str) -> str:
        op_s = {"sum": "add", "max": "max", "min": "min"}[kind]
        if isa in ("avx512", "avx512bw"):
            sfx = {"f32": "ps", "f64": "pd", "i32": "epi32"}[dtype]
            return f"_mm512_reduce_{op_s}_{sfx}({acc})"
        if isa == "avx2":
            sfx = {"f32": "ps_256", "f64": "pd_256", "i32": "epi32_256"}[dtype]
            return f"xl_vh{op_s}_{sfx}({acc})"
        if isa == "wasm128":
            return f"xl_vh{op_s}_{dtype}_wasm128({acc})"
        sfx = {"f32": "f32", "f64": "f64", "i32": "s32"}[dtype]
        return f"xl_vh{op_s}_{sfx}({acc})"

    def _emit_vec_minmax(self, isa: str, kind: str, dtype: str, acc_var: str, val_expr: str) -> str:
        is_min = kind == "min"
        if isa == "avx512":
            sfx = {"f32": "ps", "f64": "pd", "i32": "epi32"}[dtype]
            fn = f"_mm512_{'min' if is_min else 'max'}_{sfx}"
            return f"{fn}({val_expr}, {acc_var})"
        if isa == "avx2":
            sfx = {"f32": "ps", "f64": "pd", "i32": "epi32"}[dtype]
            fn = f"_mm256_{'min' if is_min else 'max'}_{sfx}"
            return f"{fn}({val_expr}, {acc_var})"
        if isa == "wasm128":
            if dtype == "f32":
                fn = "wasm_f32x4_pmin" if is_min else "wasm_f32x4_pmax"
            elif dtype == "f64":
                fn = "wasm_f64x2_pmin" if is_min else "wasm_f64x2_pmax"
            else:
                fn = "wasm_i32x4_min" if is_min else "wasm_i32x4_max"
            return f"{fn}({acc_var}, {val_expr})"
        sfx = {"f32": "f32", "f64": "f64", "i32": "s32"}[dtype]
        fn = f"v{'min' if is_min else 'max'}q_{sfx}"
        return f"{fn}({val_expr}, {acc_var})"

    def emit_plan(
        self,
        plans: list[dict[str, Any]],
        s: For,
        start_v: str,
        end_v: str,
        env: dict[str, Type],
        isa: str,
    ) -> None:
        var = s.var
        lanes = plans[0]["lanes"]
        red = plans[0]["red"]
        reds = plans[0].get("reds") or ([red] if red is not None else [])
        is_argmax = len(reds) == 1 and reds[0]["kind"] == "argmax"
        is_single_red = len(reds) == 1 and reds[0]["kind"] in ("sum", "max", "min")

        def _red_init(rdict: dict[str, Any]) -> str:
            k = rdict["kind"]
            dt = rdict.get("dtype", "f32")
            if k == "sum":
                return "0"
            if k == "max":
                return "-INFINITY" if dt in ("f32", "f64") else "INT32_MIN"
            return "INFINITY" if dt in ("f32", "f64") else "INT32_MAX"

        def _emit_red_update(acc_var: str, rdict: dict[str, Any]) -> None:
            dt = rdict.get("dtype", "f32")
            if rdict["kind"] == "sum":
                if rdict.get("i8_dot_neon"):
                    self.emit(f"{acc_var} = vpadalq_s16({acc_var}, {rdict['vexpr']});")
                elif rdict.get("fma_ab") is not None:
                    fma_ab = rdict["fma_ab"]
                    self.emit(f"{acc_var} = {self.vfma(isa, fma_ab[0], fma_ab[1], acc_var, kind=dt)};")
                else:
                    self.emit(f"{acc_var} = {self.vbin(isa, '+', dt, acc_var, rdict['vexpr'])};")
            else:
                self.emit(f"{acc_var} = {self._emit_vec_minmax(isa, rdict['kind'], dt, acc_var, rdict['vexpr'])};")

        luts = plans[0].get("luts", {})
        self.emit("{")
        self.ind += 1
        if start_v == "0":
            span_v = end_v
        else:
            span_v = self.fresh("_span")
            self.emit(f"const size_t {span_v} = ({end_v} > {start_v}) ? ({end_v} - {start_v}) : 0;")

        def _vn_expr(mask_step: int) -> str:
            if start_v == "0":
                return f"{span_v} & ~(size_t){mask_step - 1}"
            return f"{start_v} + ({span_v} & ~(size_t){mask_step - 1})"

        if luts:
            self.emit(f"if ({span_v} >= 512) {{")
            self.ind += 1
            for fn_name, lut_var in luts.items():
                self.emit(f"float {lut_var}[256];")
                lk = self.fresh("_lk")
                self.emit(f"for (size_t {lk} = 0; {lk} < 256; ++{lk}) {lut_var}[{lk}] = xl_{fn_name}((uint8_t){lk});")
        self.emit(f"size_t {var} = {start_v};")
        vn = self.fresh("_vn")
        self.emit(f"const size_t {vn} = {_vn_expr(lanes)};")

        if is_argmax:
            r0 = reds[0]
            dt0 = r0.get("dtype", "f32")
            ct0 = "double" if dt0 == "f64" else "float"
            self.emit(f"if ({vn} > {start_v}) {{")
            self.ind += 1
            if r0["acc"] is None:
                bv_var = self.fresh("_abv")
                self.emit(f"{ct0} {bv_var} = {r0['init_expr']};")
            else:
                bv_var = r0["acc"]
            acc = self.fresh("_vacc")
            self.emit(f"{self.vtype(isa, dt0)} {acc} = {self.vset1(isa, dt0, bv_var)};")
            if len(plans) > 1:
                step = lanes * len(plans)
                vns = self.fresh("_vns")
                self.emit(f"const size_t {vns} = {_vn_expr(step)};")
                self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
                self.ind += 1
                self._emit_argmax_step(plans, var, acc, bv_var, isa, lanes)
                self.ind -= 1
                self.emit("}")
            self.emit(f"for (; {var} < {vn}; {var} += {lanes}) {{")
            self.ind += 1
            self._emit_argmax_step([plans[0]], var, acc, bv_var, isa, lanes)
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
        else:
            accs: list[str] = []
            for r in reds:
                acc = self.fresh("_vacc")
                dt = r.get("dtype", "f32")
                self.emit(f"{self.vtype(isa, dt)} {acc} = {self.vset1(isa, dt, _red_init(r))};")
                accs.append(acc)
            if (not reds or is_single_red) and len(plans) > 1:
                step = lanes * len(plans)
                vns = self.fresh("_vns")
                self.emit(f"const size_t {vns} = {_vn_expr(step)};")
                if is_single_red:
                    r0 = reds[0]
                    dt0 = r0.get("dtype", "f32")
                    uinit = _red_init(r0)
                    extra_accs = [self.fresh("_vu") for _ in range(1, len(plans))]
                    all_accs = [accs[0], *extra_accs]
                    self.emit(f"if ({vns} > {start_v}) {{")
                    self.ind += 1
                    for ea in extra_accs:
                        self.emit(f"{self.vtype(isa, dt0)} {ea} = {self.vset1(isa, dt0, uinit)};")
                    self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
                    self.ind += 1
                    for av, p in zip(all_accs, plans):
                        for line in p["pre"] + p["lines"]:
                            self.emit(line)
                        p_reds = p.get("reds") or ([p["red"]] if p["red"] is not None else [])
                        _emit_red_update(av, p_reds[0])
                    self.ind -= 1
                    self.emit("}")

                    def _merge_acc(dst: str, src: str) -> None:
                        if r0["kind"] == "sum":
                            self.emit(f"{dst} = {self.vbin(isa, '+', dt0, dst, src)};")
                        else:
                            self.emit(f"{dst} = {self._emit_vec_minmax(isa, r0['kind'], dt0, dst, src)};")

                    if len(all_accs) == 4:
                        _merge_acc(all_accs[0], all_accs[1])
                        _merge_acc(all_accs[2], all_accs[3])
                        _merge_acc(all_accs[0], all_accs[2])
                    else:
                        for ea in all_accs[1:]:
                            _merge_acc(all_accs[0], ea)
                    self.ind -= 1
                    self.emit("}")
                else:
                    self.emit(f"for (; {var} < {vns}; {var} += {step}) {{")
                    self.ind += 1
                    for p in plans:
                        for line in p["pre"] + p["lines"]:
                            self.emit(line)
                    self.ind -= 1
                    self.emit("}")
            self.emit(f"for (; {var} < {vn}; {var} += {lanes}) {{")
            self.ind += 1
            for line in plans[0]["pre"] + plans[0]["lines"]:
                self.emit(line)
            for acc, r in zip(accs, reds):
                _emit_red_update(acc, r)
            self.ind -= 1
            self.emit("}")
            if reds:
                self.emit(f"if ({vn} > {start_v}) {{")
                self.ind += 1
                is_wasm = isinstance(self, WasmCodegen)
                for acc, r in zip(accs, reds):
                    dt = r.get("dtype", "f32")
                    rk = r["kind"]
                    hexpr = self._emit_hreduce_expr(isa, rk, dt, acc)
                    if rk == "sum":
                        self.emit(f"{r['acc']} += {hexpr};")
                    elif r.get("is_fminmax") and dt in ("f32", "f64"):
                        if is_wasm:
                            fn = ("xl_fmax" if rk == "max" else "xl_fmin") + ("" if dt == "f64" else "f")
                        else:
                            fn = ("fmax" if rk == "max" else "fmin") + ("" if dt == "f64" else "f")
                        self.emit(f"{r['acc']} = {fn}({r['acc']}, {hexpr});")
                    else:
                        hv = self.fresh("_hv")
                        ct = CTYPE[dt]
                        cmp_op = ">" if rk == "max" else "<"
                        self.emit(f"{ct} {hv} = {hexpr}; if ({hv} {cmp_op} {r['acc']}) {r['acc']} = {hv};")
                self.ind -= 1
                self.emit("}")

        self.emit(f"for (; {var} < {end_v}; ++{var}) {{")
        self.ind += 1
        prev_rec = self._recording_facts
        self._recording_facts = False
        try:
            self.gen_block(s.body, env)
        finally:
            self._recording_facts = prev_rec
        self.ind -= 1
        self.emit("}")
        if luts:
            self.ind -= 1
            self.emit("} else {")
            self.ind += 1
            self.emit(f"for (size_t {var} = {start_v}; {var} < {end_v}; ++{var}) {{")
            self.ind += 1
            prev_rec = self._recording_facts
            self._recording_facts = False
            try:
                self.gen_block(s.body, env)
            finally:
                self._recording_facts = prev_rec
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
        self.ind -= 1
        self.emit("}")

    def is_zero(self, e: Node) -> bool:
        if not isinstance(e, Num):
            return False
        try:
            return (float(e.raw) if num_is_float(e.raw) else int(e.raw, 0)) == 0
        except ValueError:
            return False

    def expr(self, e: Node) -> str:
        if isinstance(e, Num):
            if num_is_float(e.raw):
                if e.ty and e.ty.base == "f64":
                    return e.raw
                if e.ty and e.ty.base == "f32":
                    return e.raw + "f"
                return e.raw
            val = int(e.raw, 0)
            if e.ty and e.ty.base == "u64":
                return f"{e.raw}ULL"
            if e.ty and e.ty.base == "i64":
                if val == 0x8000000000000000:
                    return "(-9223372036854775807LL - 1LL)"
                return f"{e.raw}LL"
            if e.ty and e.ty.base == "usize" and val > 0x7FFFFFFF:
                return f"{e.raw}ULL"
            if e.ty and e.ty.base == "u32" and val >= 0x80000000:
                return f"{e.raw}U"
            if val > 0x7FFFFFFFFFFFFFFF:
                return f"{e.raw}ULL"
            if val > 0x7FFFFFFF or val < -0x80000000:
                return f"{e.raw}LL"
            return e.raw
        if isinstance(e, BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, StrLit):
            data = c_string(e.value)
            return f"xl_str_lit((const uint8_t *){data}, {len(e.value.encode('utf-8'))})"
        if isinstance(e, Ident):
            if e.name in self.ck.genv:
                return cval(self.ck.genv[e.name])
            if not getattr(e, "_is_local", False) and e.name in self.ck.consts:
                return cval(self.ck.consts[e.name], self.ck.const_types.get(e.name))
            if (
                e.name in self._kulisch_accs
                and e.name in self._kulisch_declared
                and self._kulisch_raw_depth == 0
                and e.name not in getattr(self, "_ren", {})
            ):
                _, kc = self._kulisch_accs[e.name]
                return f"({e.name} + {kc})"
            return e.name
        if isinstance(e, Cast):
            t = self.ck.resolve(e.type, allow_dynamic=False)
            return f"(({self.ctype(t)})({self.expr(e.expr)}))"
        if isinstance(e, Un):
            if (
                e.op == "-"
                and isinstance(e.expr, Num)
                and not num_is_float(e.expr.raw)
                and int(e.expr.raw, 0) == 0x8000000000000000
            ):
                return "(-9223372036854775807LL - 1LL)"
            return f"({e.op}{self.expr(e.expr)})"
        if isinstance(e, Bin):
            op = e.op
            if op in ("==", "!=") and e.left.ty is not None and is_str(e.left.ty):
                eq = f"xl_str_eq({self.expr(e.left)}, {self.expr(e.right)})"
                return eq if op == "==" else f"(!{eq})"
            return f"({self.expr(e.left)} {op} {self.expr(e.right)})"
        if isinstance(e, Ternary):
            return f"({self.expr(e.cond)} ? {self.expr(e.a)} : {self.expr(e.b)})"
        if isinstance(e, Call):
            return self.call(e)
        if isinstance(e, AddrOf):
            return f"&({self.expr(e.expr)})"
        if isinstance(e, Field):
            base = self.expr(e.base)
            if e.base.ty is not None and e.base.ty.ptr:
                return f"({base})->{e.name}"
            return f"{base}.{e.name}"
        if isinstance(e, Index):
            ptr, off, _dims = self.index_parts(e)
            if e.ty and e.ty.is_array:
                return f"({ptr} + {off})"
            return f"({ptr})[{off}]"
        if isinstance(e, Slice):
            bt = e.base.ty
            stride = _stride_expr(bt.dims[1:]) if bt is not None else "1"
            off = self.expr(e.lo) if stride == "1" else f"({self.expr(e.lo)})*{stride}"
            return f"({self.expr(e.base)} + {off})"
        raise XLError(f"codegen: unhandled expr {type(e).__name__}")

    def index_parts(self, e: Index) -> tuple[str, str, tuple[int | str, ...]]:
        base_ty = e.base.ty
        assert base_ty is not None
        ptr = self.expr(e.base) if base_ty.is_array else ""
        if isinstance(e.base, Ident):
            ptr = e.base.name
        elif isinstance(e.base, Index):
            ptr = self.expr(e.base)
        elif base_ty.ptr and not base_ty.dims:
            ptr = self.expr(e.base)
        terms = []
        loc = f"{os.path.basename(e.file or 'module.xl')}:{e.line}"
        for k, ix in enumerate(e.indices):
            stride = _stride_expr(base_ty.dims[k + 1:])
            idx = self.expr(ix)
            if not isinstance(ix, Num) and not (ix.ty and ix.ty.base == "usize"):
                idx = f"(size_t)({idx})"
            if self.bounds_check and base_ty.is_array and k < len(base_ty.dims):
                dim_expr = _dim_c(base_ty.dims[k])
                idx = f'xl_bounds_check((size_t)({idx}), {dim_expr}, "{loc}")'
            terms.append(idx if stride == "1" else f"({idx})*{stride}")
        off = " + ".join(terms) if terms else "0"
        return ptr, off, base_ty.dims[len(e.indices):]

    def call(self, e: Call) -> str:
        n = e.name
        args = [self.expr(a) for a in e.args]
        if n in self.ck.gfns:
            fn = self.ck.gfns[n]
            binds = getattr(e, "binds", None)
            if binds is None:
                raise XLError(f"codegen: unbound generic call {n!r}")
            return f"xl_{self.spec_name(fn, binds)}({', '.join(args)})"
        if n in self.ck.fns:
            pre = "" if n in self.ck.externs else "xl_"
            return f"{pre}{n}({', '.join(args)})"
        f64 = any(a.ty and a.ty.base == "f64" for a in e.args)
        f32 = any(a.ty and a.ty.base == "f32" for a in e.args)
        suff = "" if f64 else ("f" if f32 else "")
        if n in MATH1:
            if "spear_fast" in self.fn_attrs and not f64:
                if n == "tanh":
                    return f"xl_spear_tanh_v2_f32({args[0]})"
                if n == "erf":
                    return f"xl_spear_erf_v2_f32({args[0]})"
            if n == "rsqrt":
                return f"(1.0f/({('sqrtf' if suff else 'sqrt')}({args[0]})))" if suff == "f" else f"(1.0/(sqrt({args[0]})))"
            if n == "sigmoid":
                return f"xl_sigmoid_f({args[0]})" if suff == "f" else f"xl_sigmoid_d({args[0]})"
            if n == "abs":
                if suff or f64:
                    return f"fabs{suff}({args[0]})"
                b = e.args[0].ty.base if e.args[0].ty else "i32"
                if b in ("u64", "usize"):
                    return f"({args[0]})"
                return f"llabs((long long)({args[0]}))" if b == "i64" else f"abs({args[0]})"
            return f"{n}{suff}({args[0]})"
        if n in MATH2:
            if n in ("fmin", "fmax"):
                return f"{n}{suff}({args[0]}, {args[1]})"
            return f"{n}{suff}({', '.join(args)})"
        if n in MATH3:
            if n == "clamp":
                return f"xl_clamp({args[0]}, {args[1]}, {args[2]})"
            return f"fma{suff}({', '.join(args)})"
        if n in SPEAR1 or n in SPEAR2:
            return f"xl_{n}{'_d' if f64 else ''}({', '.join(args)})"
        if n in FAST1 or n in FAST2:
            if "spear_fast" in self.fn_attrs and not f64 and n in ("gelu_fast", "spear_fast_gelu"):
                return f"xl_spear_gelu_quintic_f32({args[0]})"
            return f"xl_{n}({', '.join(args)})"
        if n in ("min", "max"):
            op = "<" if n == "min" else ">"
            a, b = args
            return f"(({a}) {op} ({b}) ? ({a}) : ({b}))"
        if n == "select":
            return f"(({args[0]}) ? ({args[1]}) : ({args[2]}))"
        if n == "bits_f32":
            return f"xl_bits_f32({args[0]})"
        if n == "from_bits_f32":
            return f"xl_from_bits_f32({args[0]})"
        if n == "lcg_next":
            return f"xl_lcg_next({args[0]})"
        if n == "popcount":
            return f"xl_popcount({args[0]})"
        if n == "ternlog_u32":
            return (
                f"xl_ternlog_u32((uint32_t)({args[0]}), (uint32_t)({args[1]}), "
                f"(uint32_t)({args[2]}), (uint32_t)({args[3]}))"
            )
        if n == "b243_pack5":
            return (
                f"xl_b243_pack5((int32_t)({args[0]}), (int32_t)({args[1]}), "
                f"(int32_t)({args[2]}), (int32_t)({args[3]}), (int32_t)({args[4]}))"
            )
        if n == "b243_unpack":
            return f"xl_b243_unpack((uint8_t)({args[0]}), (uint32_t)({args[1]}))"
        if n == "int4_pack2":
            return f"xl_int4_pack2((int32_t)({args[0]}), (int32_t)({args[1]}))"
        if n in ("int4_lo", "int4_hi"):
            return f"xl_{n}((uint8_t)({args[0]}))"
        if n == "bf16_to_f32":
            return f"xl_bf16_to_f32((uint16_t)({args[0]}))"
        if n == "f32_to_bf16":
            return f"xl_f32_to_bf16((float)({args[0]}))"
        if n in ("dp4a_s8", "dp4a_u8s8"):
            return f"xl_{n}((uint32_t)({args[0]}), (uint32_t)({args[1]}), (int32_t)({args[2]}))"
        if n == "fitq2_hash_u32":
            return f"xl_fitq2_hash_u32((uint32_t)({args[0]}), (uint32_t)({args[1]}))"
        # ---- Algebraic Jewels builtins ----
        if n in ("add_m61", "sub_m61", "mul_m61"):
            return f"xl_{n}((uint64_t)({args[0]}) % XL_MERSENNE61, (uint64_t)({args[1]}) % XL_MERSENNE61)"
        if n == "freivalds_matmul_m61":
            return (
                f"xl_freivalds_matmul_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), "
                f"(size_t)({args[5]}), (uint64_t)({args[6]}))"
            )
        if n == "freivalds_matvec_m61":
            return (
                f"xl_freivalds_matvec_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), "
                f"(uint64_t)({args[5]}))"
            )
        if n == "kulisch92_dot_f64":
            return f"xl_kulisch92_dot_f64({args[0]}, {args[1]}, (size_t)({args[2]}))"
        if n == "kulisch32_dot_f32":
            return f"xl_kulisch32_dot_f32({args[0]}, {args[1]}, (size_t)({args[2]}))"
        if n == "welford_mean_f32":
            return f"xl_welford_mean_f32({args[0]}, (size_t)({args[1]}))"
        if n == "welford_var_f32":
            return f"xl_welford_var_f32({args[0]}, (size_t)({args[1]}))"
        if n == "valuation_rbf_ucut":
            return f"xl_valuation_rbf_ucut((float)({args[0]}))"
        if n == "valuation_rbf_keep_f32":
            return f"xl_valuation_rbf_keep_f32((float)({args[0]}), (uint32_t)({args[1]}))"
        if n == "hist_logsumexp_u8":
            return f"xl_hist_logsumexp_u8({args[0]}, (size_t)({args[1]}), {args[2]}, (double)({args[3]}))"
        if n == "freivalds_bf16_matvec_m61":
            return (
                f"xl_freivalds_bf16_matvec_m61((const uint16_t *)({args[0]}), (const uint16_t *)({args[1]}), "
                f"(const uint64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), (uint64_t)({args[5]}))"
            )
        if n == "freivalds_conv1d_m61":
            return (
                f"xl_freivalds_conv1d_m61((const int64_t *)({args[0]}), (size_t)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (const int64_t *)({args[4]}), (uint64_t)({args[5]}))"
            )
        if n == "freivalds_dist2_m61":
            return (
                f"xl_freivalds_dist2_m61((const int64_t *)({args[0]}), (const int64_t *)({args[1]}), "
                f"(const int64_t *)({args[2]}), (size_t)({args[3]}), (size_t)({args[4]}), (size_t)({args[5]}), (uint64_t)({args[6]}))"
            )
        if n in ("up_signsafe", "down_signsafe"):
            return f"xl_{n}((double)({args[0]}), (double)({args[1]}), (double)({args[2]}))"
        if n in ("box_dot_ub", "box_abs_lb"):
            return f"xl_{n}({args[0]}, {args[1]}, {args[2]}, (size_t)({args[3]}))"
        # ---- Cert / Views / Warp / IO / Heap ----
        if n == "cert_eval":
            sym = safe_cert_symbol(e.args[0].value)
            sfx = "f64" if (e.args[1].ty is not None and e.args[1].ty.base == "f64") else "f32"
            ct = "double" if sfx == "f64" else "float"
            return f"xl_cert_eval_{sym}_{sfx}(({ct})({args[1]}))"
        if n == "view1d_make":
            elem = "f64" if (e.args[0].ty is not None and e.args[0].ty.base == "f64") else "f32"
            return f"xl_view1d_{elem}_make({args[0]}, (size_t)({args[1]}), (ptrdiff_t)({args[2]}))"
        if n == "view1d_slice":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            return f"xl_{vb}_slice({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), (ptrdiff_t)({args[3]}), {args[4]})"
        if n == "view1d_get":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            return f"xl_{vb}_get({args[0]}, (size_t)({args[1]}))"
        if n == "view1d_set":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view1d_f32"
            ct = "double" if vb.endswith("f64") else "float"
            return f"xl_{vb}_set({args[0]}, (size_t)({args[1]}), ({ct})({args[2]}))"
        if n == "view2d_make":
            elem = "f64" if (e.args[0].ty is not None and e.args[0].ty.base == "f64") else "f32"
            return (
                f"xl_view2d_{elem}_make({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                f"(ptrdiff_t)({args[3]}), (ptrdiff_t)({args[4]}))"
            )
        if n == "view2d_transpose":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return f"xl_{vb}_transpose({args[0]})"
        if n == "view2d_subview":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return (
                f"xl_{vb}_subview({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), "
                f"(size_t)({args[3]}), (size_t)({args[4]}), {args[5]})"
            )
        if n == "view2d_get":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            return f"xl_{vb}_get({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}))"
        if n == "view2d_set":
            vb = e.args[0].ty.base if e.args[0].ty is not None else "view2d_f32"
            ct = "double" if vb.endswith("f64") else "float"
            return f"xl_{vb}_set({args[0]}, (size_t)({args[1]}), (size_t)({args[2]}), ({ct})({args[3]}))"
        if n in ("warp_reduce_sum_f32", "warp_reduce_max_f32"):
            return f"xl_{n}((float)({args[0]}))"
        if n == "warp_reduce_sum_f64":
            return f"xl_warp_reduce_sum_f64((double)({args[0]}))"
        if n == "print":
            t = e.args[0].ty
            a = args[0]
            if t is not None and is_str(t):
                return f"fwrite(({a}).data, 1, ({a}).len, stdout)"
            b = t.base if t is not None else "i32"
            if b == "f32":
                return f'printf("%.9g", (double)({a}))'
            if b == "f64":
                return f'printf("%.17g", (double)({a}))'
            if b in ("u64", "usize"):
                return f'printf("%llu", (unsigned long long)({a}))'
            if b == "bool":
                return f'printf("%d", (int)({a}))'
            return f'printf("%lld", (long long)({a}))'
        if n == "newline":
            return "putchar('\\n')"
        if n == "alloc":
            return f"((uint8_t *)malloc((size_t)({args[0]})))"
        if n == "free":
            return f"free((void *)({args[0]}))"
        if n in STR_FNS:
            return f"xl_{n}({', '.join(args)})"
        raise XLError(f"codegen: unknown call {n!r}")


# --------------------------------------------------------------------------
# Freestanding WASM32 SIMD128 backend (0 imports)
# --------------------------------------------------------------------------

WASM_PREAMBLE = [
    "/* generated by xlc v2.0 --target wasm (freestanding, 0 imports) - do not edit */",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#define XL_MERSENNE61 ((1ULL << 61) - 1ULL)",
    "#define XL_EFT_VOL volatile",
    "#ifndef XL_SIMD_FN",
    "#if defined(__GNUC__) || defined(__clang__)",
    "#define XL_SIMD_FN static inline __attribute__((unused))",
    "#else",
    "#define XL_SIMD_FN static inline",
    "#endif",
    "#endif",
    "#if defined(__wasm_simd128__)",
    "#include <wasm_simd128.h>",
    *_WASM128_SIMD_HELPERS,
    "#endif",
    "",
    "#ifndef INFINITY",
    "#define INFINITY (__builtin_inff())",
    "#endif",
    "",
    "/* freestanding memory ops (zero libc imports) */",
    "__attribute__((noinline)) void *xl_wasm_memcpy(void *dst, const void *src, size_t n) {",
    "    unsigned char *d = (unsigned char *)dst;",
    "    const unsigned char *s = (const unsigned char *)src;",
    "    for (size_t i = 0; i < n; ++i) d[i] = s[i];",
    "    return dst;",
    "}",
    "__attribute__((noinline)) void *xl_wasm_memset(void *dst, int v, size_t n) {",
    "    unsigned char *d = (unsigned char *)dst;",
    "    for (size_t i = 0; i < n; ++i) d[i] = (unsigned char)v;",
    "    return dst;",
    "}",
    "#if defined(__wasm__)",
    "void *memcpy(void *dst, const void *src, size_t n) { return xl_wasm_memcpy(dst, src, n); }",
    "void *memset(void *dst, int v, size_t n) { return xl_wasm_memset(dst, v, n); }",
    "#endif",
    "",
    "/* overflow- and OOM-safe bump allocator over linear memory */",
    "#if defined(__wasm__)",
    "extern unsigned char __heap_base;",
    "static size_t _xl_wasm_top = 0;",
    '__attribute__((export_name("xl_wasm_reset")))',
    "void xl_wasm_reset(void) { _xl_wasm_top = (size_t)&__heap_base; }",
    '__attribute__((export_name("xl_wasm_alloc")))',
    "uint32_t xl_wasm_alloc(uint32_t bytes) {",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    if (_xl_wasm_top > (size_t)UINT32_MAX - 15u) return 0u;",
    "    size_t aligned = (_xl_wasm_top + 15u) & ~(size_t)15u;",
    "    if ((size_t)bytes > (size_t)UINT32_MAX - aligned) return 0u;",
    "    size_t next = aligned + (size_t)bytes;",
    "    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;",
    "    if (next > mem_bytes) {",
    "        size_t delta = next - mem_bytes;",
    "        if (delta > (size_t)UINT32_MAX - 65535u) return 0u;",
    "        size_t need = (delta + 65535u) / 65536u;",
    "        size_t prev = __builtin_wasm_memory_grow(0, need);",
    "        if (prev == (size_t)-1) return 0u;",
    "    }",
    "    _xl_wasm_top = next;",
    "    return (uint32_t)aligned;",
    "}",
    "#endif",
    "",
    "/* bit reinterpretation */",
    "static inline uint32_t xl_bits_f32(float x) { uint32_t u; xl_wasm_memcpy(&u, &x, 4); return u; }",
    "static inline float xl_from_bits_f32(uint32_t u) { float x; xl_wasm_memcpy(&x, &u, 4); return x; }",
    "static inline uint64_t xl_bits_f64(double x) { uint64_t u; xl_wasm_memcpy(&u, &x, 8); return u; }",
    "static inline double xl_from_bits_f64(uint64_t u) { double x; xl_wasm_memcpy(&x, &u, 8); return x; }",
    "static inline uint32_t xl_lcg_next(uint32_t s) { return s * 1664525u + 1013904223u; }",
    "static inline int xl_popcount(uint64_t x) { return __builtin_popcountll(x); }",
    "static inline float xl_clamp_f(float x, float lo, float hi) { return x != x ? x : (x < lo ? lo : (x > hi ? hi : x)); }",
    "static inline double xl_clamp_d(double x, double lo, double hi) { return x != x ? x : (x < lo ? lo : (x > hi ? hi : x)); }",
    "static inline int64_t xl_clamp_i(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "static inline uint64_t xl_clamp_u64(uint64_t x, uint64_t lo, uint64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }",
    "#define xl_clamp(x, lo, hi) _Generic((x), float: xl_clamp_f, double: xl_clamp_d, unsigned char: xl_clamp_u64, unsigned short: xl_clamp_u64, unsigned int: xl_clamp_u64, unsigned long: xl_clamp_u64, unsigned long long: xl_clamp_u64, default: xl_clamp_i)(x, lo, hi)",
    "",
    "/* freestanding math (zero libm imports) */",
    "static inline float xl_fabsf(float x) { return __builtin_fabsf(x); }",
    "static inline double xl_fabs(double x) { return __builtin_fabs(x); }",
    "static inline int32_t xl_i32_abs(int32_t x) { return x < 0 ? (int32_t)(0u - (uint32_t)x) : x; }",
    "static inline int64_t xl_i64_abs(int64_t x) { return x < 0 ? (int64_t)(0ULL - (uint64_t)x) : x; }",
    "static inline float xl_fmaxf(float a, float b) { return a > b ? a : (b == b ? b : a); }",
    "static inline float xl_fminf(float a, float b) { return a < b ? a : (b == b ? b : a); }",
    "static inline double xl_fmax(double a, double b) { return a > b ? a : (b == b ? b : a); }",
    "static inline double xl_fmin(double a, double b) { return a < b ? a : (b == b ? b : a); }",
    "static inline float xl_roundf(float x) { return __builtin_truncf(x + (x >= 0.0f ? 0.5f : -0.5f)); }",
    "static inline double xl_round(double x) { return __builtin_trunc(x + (x >= 0.0 ? 0.5 : -0.5)); }",
    "static inline float xl_exp_fast(float x) {",
    "    if (x != x) return x;",
    "    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);",
    "    float n = __builtin_floorf(x * 1.4426950408889634f + 0.5f);",
    "    float r = (x - n * 0.693145751953125f) - n * 1.428606765330187e-6f;",
    "    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f + r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));",
    "    int k = (int)n;",
    "    k = k < -126 ? -126 : (k > 127 ? 127 : k);",
    "    return p * xl_from_bits_f32((uint32_t)(k + 127) << 23);",
    "}",
    "static inline float xl_exp_f32(float x) {",
    "    if (x != x) return x;",
    "    if (x > 88.7f) return INFINITY;",
    "    if (x < -87.3f) return 0.0f;",
    "    float k = __builtin_floorf(x * 1.4426950408889634f + 0.5f);",
    "    float r = (x - k * 0.693145751953125f) - k * 1.428606765330187e-6f;",
    "    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f + r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));",
    "    int ki = (int)k + 127;",
    "    if (ki <= 0) return 0.0f;",
    "    if (ki >= 255) return INFINITY;",
    "    return p * xl_from_bits_f32((uint32_t)ki << 23);",
    "}",
    "static inline double xl_exp_d(double x) {",
    "    if (x != x) return x;",
    "    if (x > 709.78) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    if (x < -708.0) return 0.0;",
    "    double k = __builtin_floor(x * 1.4426950408889634 + 0.5);",
    "    double r = x - k * 0.6931471805599453;",
    "    double p = 1.0 + r * (1.0 + r * (0.5 + r * ((1.0/6.0) + r * ((1.0/24.0) + r * ((1.0/120.0) + r * ((1.0/720.0) + r * ((1.0/5040.0) + r * ((1.0/40320.0) + r * ((1.0/362880.0) + r * ((1.0/3628800.0) + r * ((1.0/39916800.0) + r * ((1.0/479001600.0) + r * (1.0/6227020800.0)))))))))))));",
    "    int ki = (int)k + 1023;",
    "    if (ki <= 0) return 0.0;",
    "    if (ki >= 2047) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    return p * xl_from_bits_f64((uint64_t)ki << 52);",
    "}",
    "static inline float xl_exp2_f32(float x) { return xl_exp_f32(x * 0.6931471805599453f); }",
    "static inline double xl_expm1_d(double x) {",
    "    if (x != x) return x;",
    "    if (xl_fabs(x) < 1e-4) {",
    "        return x * (1.0 + x * (0.5 + x * ((1.0/6.0) + x * ((1.0/24.0) + x * ((1.0/120.0) + x * (1.0/720.0))))));",
    "    }",
    "    return xl_exp_d(x) - 1.0;",
    "}",
    "static inline float xl_expm1_f32(float x) { return (float)xl_expm1_d((double)x); }",
    "static inline float xl_log_fast(float x) {",
    "    if (x != x) return x;",
    "    if (x <= 0.0f) return -INFINITY;",
    "    uint32_t u = xl_bits_f32(x);",
    "    int e = (int)((u >> 23) & 0xFFu) - 127;",
    "    float m = xl_from_bits_f32((u & 0x007FFFFFu) | 0x3F800000u);",
    "    if (m > 1.41421356f) { m *= 0.5f; e += 1; }",
    "    float t = (m - 1.0f) / (m + 1.0f);",
    "    float t2 = t * t;",
    "    float l = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * (0.14285715f + t2 * 0.11111111f))));",
    "    return l + (float)e * 0.6931471805599453f;",
    "}",
    "static inline double xl_log_d(double x) {",
    "    if (x != x) return x;",
    "    if (x <= 0.0) return -xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    uint64_t u = xl_bits_f64(x);",
    "    int e = (int)((u >> 52) & 0x7FFu) - 1023;",
    "    double m = xl_from_bits_f64((u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);",
    "    if (m > 1.4142135623730951) { m *= 0.5; e += 1; }",
    "    double t = (m - 1.0) / (m + 1.0);",
    "    double t2 = t * t;",
    "    double l = 2.0 * t * (1.0 + t2 * (1.0/3.0 + t2 * (1.0/5.0 + t2 * (1.0/7.0 + t2 * (1.0/9.0 + t2 * (1.0/11.0 + t2 * (1.0/13.0 + t2 * (1.0/15.0 + t2 * (1.0/17.0 + t2 * (1.0/19.0))))))))));",
    "    return l + (double)e * 0.6931471805599453;",
    "}",
    "static inline double xl_log1p_d(double x) {",
    "    if (x != x || x < -1.0) return __builtin_nan(\"\");",
    "    if (x == -1.0) return -xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    if (xl_fabs(x) < 1e-4) {",
    "        return x * (1.0 + x * (-0.5 + x * ((1.0/3.0) + x * (-0.25 + x * (0.2 + x * ((-1.0/6.0) + x * (1.0/7.0)))))));",
    "    }",
    "    return xl_log_d(1.0 + x);",
    "}",
    "static inline float xl_log1p_f32(float x) { return (float)xl_log1p_d((double)x); }",
    "static inline float xl_log2_f32(float x) { return xl_log_fast(x) * 1.4426950408889634f; }",
    "static inline double xl_pow_d(double a, double b) {",
    "    if (b == 0.0) return 1.0;",
    "    if (a != a || b != b) return __builtin_nan(\"\");",
    "    if (a == 0.0) return b > 0.0 ? 0.0 : xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    double bt = __builtin_trunc(b);",
    "    int is_int = (b == bt);",
    "    if (a < 0.0 && !is_int) return __builtin_nan(\"\");",
    "    double neg = 1.0;",
    "    if (a < 0.0) {",
    "        double ab = xl_fabs(bt);",
    "        if (ab - 2.0 * __builtin_floor(ab * 0.5) == 1.0) neg = -1.0;",
    "    }",
    "    double aa = xl_fabs(a);",
    "    if (is_int && xl_fabs(bt) <= 64.0) {",
    "        int e = (int)(bt < 0.0 ? -bt : bt);",
    "        double r = 1.0, base = aa;",
    "        while (e > 0) { if (e & 1) r *= base; base *= base; e >>= 1; }",
    "        if (bt < 0.0) r = 1.0 / r;",
    "        return neg * r;",
    "    }",
    "    return neg * xl_exp_d(b * xl_log_d(aa));",
    "}",
    "static inline float xl_pow_f32(float a, float b) { return (float)xl_pow_d((double)a, (double)b); }",
    "static inline void xl_sincos_d(double x, double *out_s, double *out_c) {",
    "    if (x != x || xl_fabs(x) == xl_from_bits_f64(0x7FF0000000000000ULL)) {",
    "        double qn = __builtin_nan(\"\"); *out_s = qn; *out_c = qn; return;",
    "    }",
    "    const double inv_pio2 = 0.6366197723675814;",
    "    const double pio2_1 = 1.57079632673412561417;",
    "    const double pio2_2 = 6.07710050630396597660e-11;",
    "    const double pio2_3 = 2.02226624871116645580e-21;",
    "    double qd = __builtin_floor(x * inv_pio2 + 0.5);",
    "    double r = ((x - qd * pio2_1) - qd * pio2_2) - qd * pio2_3;",
    "    double r2 = r * r;",
    "    double sr = r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0 + r2 * (-1.0/1307674368000.0))))))));",
    "    double cr = 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 + r2 * (-1.0/87178291200.0 + r2 * (1.0/20922789888000.0))))))));",
    "    int q = (int)(qd - 4.0 * __builtin_floor(qd * 0.25));",
    "    if (q == 0) { *out_s = sr; *out_c = cr; }",
    "    else if (q == 1) { *out_s = cr; *out_c = -sr; }",
    "    else if (q == 2) { *out_s = -sr; *out_c = -cr; }",
    "    else { *out_s = -cr; *out_c = sr; }",
    "}",
    "static inline double xl_sin_d(double x) { double s, c; xl_sincos_d(x, &s, &c); return s; }",
    "static inline double xl_cos_d(double x) { double s, c; xl_sincos_d(x, &s, &c); return c; }",
    "static inline double xl_tan_d(double x) { double s, c; xl_sincos_d(x, &s, &c); return s / c; }",
    "static inline float xl_sin_f32(float x) { return (float)xl_sin_d((double)x); }",
    "static inline float xl_cos_f32(float x) { return (float)xl_cos_d((double)x); }",
    "static inline float xl_tan_f32(float x) { return (float)xl_tan_d((double)x); }",
    "static inline double xl_atan_d(double x) {",
    "    if (x != x) return x;",
    "    double s = x < 0.0 ? -1.0 : 1.0;",
    "    double ax = xl_fabs(x);",
    "    int inv = 0;",
    "    if (ax > 1.0) { ax = 1.0 / ax; inv = 1; }",
    "    double off = 0.0;",
    "    if (ax > 0.2679491924311227) {",
    "        const double s3 = 1.7320508075688772;",
    "        ax = (s3 * ax - 1.0) / (s3 + ax);",
    "        off = 0.5235987755982989;",
    "    }",
    "    double t2 = ax * ax;",
    "    double p = ax;",
    "    double num = ax;",
    "    for (int k = 1; k <= 13; ++k) { num *= -t2; p += num / (double)(2 * k + 1); }",
    "    double r = off + p;",
    "    if (inv) r = 1.5707963267948966 - r;",
    "    return s * r;",
    "}",
    "static inline float xl_atan_f32(float x) { return (float)xl_atan_d((double)x); }",
    "static inline double xl_atan2_d(double y, double x) {",
    "    if (y != y || x != x) return __builtin_nan(\"\");",
    "    const double pi = 3.14159265358979323846, pio2 = 1.57079632679489661923;",
    "    const double inf = xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    double ax = xl_fabs(x), ay = xl_fabs(y);",
    "    if (ay == inf && ax == inf) {",
    "        double a = (x > 0.0) ? 0.7853981633974483 : 2.356194490192345;",
    "        return (xl_bits_f64(y) >> 63) ? -a : a;",
    "    }",
    "    if (x > 0.0) return xl_atan_d(y / x);",
    "    if (x < 0.0) return xl_atan_d(y / x) + ((xl_bits_f64(y) >> 63) ? -pi : pi);",
    "    if (y > 0.0) return pio2;",
    "    if (y < 0.0) return -pio2;",
    "    return ((xl_bits_f64(x) >> 63) ? ((xl_bits_f64(y) >> 63) ? -pi : pi) : y);",
    "}",
    "static inline float xl_atan2_f32(float y, float x) { return (float)xl_atan2_d((double)y, (double)x); }",
    "static inline double xl_asin_d(double x) {",
    "    if (x != x || x < -1.0 || x > 1.0) return __builtin_nan(\"\");",
    "    if (x == 1.0) return 1.57079632679489661923;",
    "    if (x == -1.0) return -1.57079632679489661923;",
    "    return xl_atan2_d(x, __builtin_sqrt((1.0 - x) * (1.0 + x)));",
    "}",
    "static inline float xl_asin_f32(float x) { return (float)xl_asin_d((double)x); }",
    "static inline double xl_acos_d(double x) {",
    "    if (x != x || x < -1.0 || x > 1.0) return __builtin_nan(\"\");",
    "    if (x == 1.0) return 0.0;",
    "    if (x == -1.0) return 3.14159265358979323846;",
    "    return xl_atan2_d(__builtin_sqrt((1.0 - x) * (1.0 + x)), x);",
    "}",
    "static inline float xl_acos_f32(float x) { return (float)xl_acos_d((double)x); }",
    "static inline double xl_sinh_d(double x) {",
    "    if (x != x) return x;",
    "    double ax = xl_fabs(x);",
    "    if (ax < 0.5) { double e = xl_expm1_d(x); return 0.5 * (e + e / (e + 1.0)); }",
    "    if (ax > 709.78) { double h = xl_exp_d(ax * 0.5); double v = 0.5 * h * h; return x < 0.0 ? -v : v; }",
    "    return 0.5 * (xl_exp_d(x) - xl_exp_d(-x));",
    "}",
    "static inline float xl_sinh_f32(float x) { return (float)xl_sinh_d((double)x); }",
    "static inline double xl_cosh_d(double x) {",
    "    if (x != x) return x;",
    "    double ax = xl_fabs(x);",
    "    if (ax > 709.78) { double h = xl_exp_d(ax * 0.5); return 0.5 * h * h; }",
    "    return 0.5 * (xl_exp_d(x) + xl_exp_d(-x));",
    "}",
    "static inline float xl_cosh_f32(float x) { return (float)xl_cosh_d((double)x); }",
    "static inline float xl_sigmoid_f(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }",
    "static inline double xl_sigmoid_d(double x) { return 1.0 / (1.0 + xl_exp_d(-x)); }",
    "static inline float xl_sigmoid_fast(float x) { return xl_sigmoid_f(x); }",
    "static inline float xl_silu_fast(float x) { return x * xl_sigmoid_f(x); }",
    "static inline float xl_tanh_fast(float x) {",
    "    if (x != x) return x;",
    "    if (x > 15.0f) return 1.0f;",
    "    if (x < -15.0f) return -1.0f;",
    "    float e2 = xl_exp_fast(2.0f * x);",
    "    return (e2 - 1.0f) / (e2 + 1.0f);",
    "}",
    "static inline double xl_tanh_d(double x) {",
    "    if (x != x) return x;",
    "    if (x > 20.0) return 1.0;",
    "    if (x < -20.0) return -1.0;",
    "    double e2 = xl_exp_d(2.0 * x);",
    "    return (e2 - 1.0) / (e2 + 1.0);",
    "}",
    "static inline float xl_gelu_fast(float x) {",
    "    return 0.5f * x * (1.0f + xl_tanh_fast(0.7978845608f * (x + 0.044715f * x * x * x)));",
    "}",
    "static inline float xl_softplus(float x) { float ax = xl_fabsf(x); return xl_fmaxf(x, 0.0f) + xl_log_fast(1.0f + xl_exp_fast(-ax)); }",
    "static inline float xl_softplus_fast(float x) { return xl_softplus(x); }",
    "static inline float xl_mish(float x) { return x * xl_tanh_fast(xl_softplus(x)); }",
    "static inline float xl_mish_fast(float x) { return xl_mish(x); }",
    "static inline float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
    "static inline float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
    "static inline float xl_huber(float x) { float a = xl_fabsf(x), b = a < 1.0f ? a : 1.0f; return 0.5f * b * b + (a - b); }",
    "static inline double xl_huber_d(double x) { double a = xl_fabs(x), b = a < 1.0 ? a : 1.0; return 0.5 * b * b + (a - b); }",
    "static inline float xl_smoothstep(float x) { return x * x * (3.0f - 2.0f * x); }",
    "static inline double xl_smoothstep_d(double x) { return x * x * (3.0 - 2.0 * x); }",
    "static inline float xl_smootherstep(float x) { return x * x * x * (x * (6.0f * x - 15.0f) + 10.0f); }",
    "static inline double xl_smootherstep_d(double x) { return x * x * x * (x * (6.0 * x - 15.0) + 10.0); }",
    "static inline float xl_lorentz(float beta) { return 1.0f / __builtin_sqrtf(xl_fabsf(1.0f - beta * beta)); }",
    "static inline double xl_lorentz_d(double beta) { return 1.0 / __builtin_sqrt(xl_fabs(1.0 - beta * beta)); }",
    "static inline float xl_erf_fast(float x) {",
    "    float ax = xl_fabsf(x);",
    "    float t = 1.0f / (1.0f + 0.3275911f * ax);",
    "    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * xl_exp_fast(-ax * ax);",
    "    return x < 0.0f ? -y : y;",
    "}",
    "static inline double xl_erf_series_d(double x) {",
    "    double x2 = x * x, term = 1.0, sum = 1.0;",
    "    for (int k = 1; k < 60; ++k) { term *= (2.0 * x2) / (double)(2 * k + 1); sum += term; if (term <= sum * 1e-17) break; }",
    "    return 1.1283791670955126 * x * xl_exp_d(-x2) * sum;",
    "}",
    "static inline double xl_erfc_cf_d(double ax) {",
    "    if (ax > 27.0) return 0.0;",
    "    double f = ax, c = ax, d = 0.0;",
    "    for (int k = 1; k <= 60; ++k) {",
    "        double ak = 0.5 * (double)k;",
    "        d = ax + ak * d; if (xl_fabs(d) < 1e-300) d = 1e-300;",
    "        c = ax + ak / c; if (xl_fabs(c) < 1e-300) c = 1e-300;",
    "        d = 1.0 / d;",
    "        double delta = c * d;",
    "        f *= delta;",
    "        if (xl_fabs(delta - 1.0) < 1e-16) break;",
    "    }",
    "    return (xl_exp_d(-ax * ax) * 0.5641895835477563) / f;",
    "}",
    "static inline double xl_erf_d(double x) {",
    "    if (x != x) return x;",
    "    double ax = xl_fabs(x);",
    "    if (ax <= 2.0) return xl_erf_series_d(x);",
    "    if (ax > 6.0) return x < 0.0 ? -1.0 : 1.0;",
    "    double v = 1.0 - xl_erfc_cf_d(ax);",
    "    return x < 0.0 ? -v : v;",
    "}",
    "static inline double xl_erfc_d(double x) {",
    "    if (x != x) return x;",
    "    if (x < 0.0) return 2.0 - xl_erfc_d(-x);",
    "    if (x <= 2.0) return 1.0 - xl_erf_series_d(x);",
    "    return xl_erfc_cf_d(x);",
    "}",
    "static inline float xl_erfc_f32(float x) { return (float)xl_erfc_d((double)x); }",
    "static inline float xl_normcdf(float x) { return 0.5f * (1.0f + xl_erf_fast(x * 0.7071067811865476f)); }",
    "static inline float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
    "static inline float xl_spear_gelu_quintic_f32(float x) {",
    "    const float xl_a = 0.200055340257f, xl_off = 0.01104961f;",
    "    float t = xl_a * x + 0.5f;",
    "    if (t <= 0.0f) return -xl_off;",
    "    if (t >= 1.0f) return x - xl_off;",
    "    float t2 = t * t;",
    "    return x * (t2 * t * (6.0f * t2 - 15.0f * t + 10.0f)) - xl_off;",
    "}",
    "static inline float xl_spear_tanh_v2_f32(float x) {",
    "    float ax = x < 0.0f ? -x : x;",
    "    if (ax > 4.0f) return x < 0.0f ? -1.0f : 1.0f;",
    "    float y = x * x;",
    "    float num = (5.3489803050918937e-4f * y + 9.698180983083457e-2f) * y + 9.996715537478188e-1f;",
    "    float den = (1.1314013257928818e-2f * y + 4.2892962681839714e-1f) * y + 1.0f;",
    "    return x * (num / den);",
    "}",
    "static inline float xl_spear_erf_v2_f32(float x) {",
    "    static const float en[5] = {1.1284175126690328f,0.1834827719482301f,0.05733736747309768f,0.002484300602066104f,3.7278535047574997e-6f};",
    "    static const float ed[6] = {1.0f,0.49647158967186056f,0.11491028209626303f,0.016171742220534337f,1.8665647760964934e-4f,-1.7440180740707955e-7f};",
    "    float sgn = x < 0.0f ? -1.0f : 1.0f, ax = x < 0.0f ? -x : x;",
    "    if (ax > 3.5f) return sgn;",
    "    float y = ax * ax;",
    "    float num = (((en[4]*y + en[3])*y + en[2])*y + en[1])*y + en[0];",
    "    float den = ((((ed[5]*y + ed[4])*y + ed[3])*y + ed[2])*y + ed[1])*y + ed[0];",
    "    return sgn * ax * (num / den);",
    "}",
    "static inline float xl_spear_fast_silu(float x) { return 1.016356f * xl_fmaxf(0.0f, x) - 0.1584898f; }",
    "static inline float xl_spear_fast_gelu(float x) { return 1.0107188f * xl_fmaxf(0.0f, x) - 0.0576841f; }",
    "static inline float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + xl_fabsf(x)) + 0.5f; }",
    "static inline float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp_f(x, -0.808092f, 1.0f) - 0.0675871f; }",
    "static inline float xl_spear_fast_softplus(float x) { return 0.940496f * xl_fmaxf(0.0f, x) + 0.2599381f; }",
    "static inline float xl_spear_fast_mish(float x) { return 1.0300377f * xl_fmaxf(0.0f, x) - 0.1372095f; }",
    "static inline float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + xl_fabsf(x)) + 0.5f; }",
    "static inline float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * xl_fmaxf(0.0f, g) - 0.198136f); }",
    "static inline uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {",
    "    uint32_t na = ~a, nb = ~b, nc = ~c, r = 0u;",
    "    r |= (na & nb & nc) & (0u - ((imm8 >> 0) & 1u));",
    "    r |= (na & nb &  c) & (0u - ((imm8 >> 1) & 1u));",
    "    r |= (na &  b & nc) & (0u - ((imm8 >> 2) & 1u));",
    "    r |= (na &  b &  c) & (0u - ((imm8 >> 3) & 1u));",
    "    r |= ( a & nb & nc) & (0u - ((imm8 >> 4) & 1u));",
    "    r |= ( a & nb &  c) & (0u - ((imm8 >> 5) & 1u));",
    "    r |= ( a &  b & nc) & (0u - ((imm8 >> 6) & 1u));",
    "    r |= ( a &  b &  c) & (0u - ((imm8 >> 7) & 1u));",
    "    return r;",
    "}",
    "static inline uint64_t xl_add_m61(uint64_t a, uint64_t b) { uint64_t s = a + b; return s >= XL_MERSENNE61 ? s - XL_MERSENNE61 : s; }",
    "static inline uint64_t xl_sub_m61(uint64_t a, uint64_t b) { return a >= b ? a - b : a + XL_MERSENNE61 - b; }",
    "static inline uint64_t xl_mul_m61(uint64_t a, uint64_t b) { uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL); uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32); uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); uint64_t s = (lo & XL_MERSENNE61) + ((hi << 3) | (lo >> 61)); if (s >= XL_MERSENNE61) s -= XL_MERSENNE61; if (s >= XL_MERSENNE61) s -= XL_MERSENNE61; return s; }",
    "static inline uint32_t xl_valuation_rbf_ucut(float tau) { if (!(tau > 0.0f)) return 0x7F800000u; if (tau >= 1.0f) return 0u; double neg_l = -xl_log_d((double)tau); double xt = __builtin_sqrt(neg_l > 0.0 ? neg_l * (1.0 + 1e-10) : 0.0); float xf = (float)xt; uint32_t u = xl_bits_f32(xf) & 0x7FFFFFFFu; if ((double)xf < xt && u < 0x7F800000u) u += 1u; return u; }",
    "static inline int32_t xl_valuation_rbf_keep_f32(float x, uint32_t u_cut) { uint32_t u = xl_bits_f32(x) & 0x7FFFFFFFu; return (u <= u_cut || u > 0x7F800000u) ? 1 : 0; }",
    "static inline double xl_up_signsafe(double x, double eta_rel, double delta_abs) { return x + xl_fabs(x) * eta_rel + delta_abs; }",
    "static inline double xl_down_signsafe(double x, double eta_rel, double delta_abs) { return x - xl_fabs(x) * eta_rel - delta_abs; }",
    "static inline double xl_box_dot_ub(const float *q, const float *lo_box, const float *hi_box, size_t dim) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    if (!q || !lo_box || !hi_box || dim == 0) { return 0.0; }",
    "    double hi = 0.0, abs_sum = 0.0;",
    "    for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double t = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; hi += t; abs_sum += xl_fabs(t); }",
    "    return hi + abs_sum * ((double)(dim + 2) * 4.440892098500626e-16);",
    "}",
    "static inline double xl_box_abs_lb(const float *q, const float *lo_box, const float *hi_box, size_t dim) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    if (!q || !lo_box || !hi_box || dim == 0) { return 0.0; }",
    "    double lo = 0.0, hi = 0.0, abs_lo = 0.0, abs_hi = 0.0;",
    "    for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double tl = qi >= 0.0 ? qi * (double)lo_box[i] : qi * (double)hi_box[i]; double th = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; lo += tl; hi += th; abs_lo += xl_fabs(tl); abs_hi += xl_fabs(th); }",
    "    double eta = (double)(dim + 2) * 4.440892098500626e-16; double lb = lo - abs_lo * eta; double ub = hi + abs_hi * eta;",
    "    if (lb <= 0.0 && ub >= 0.0) { return 0.0; }",
    "    return lb > 0.0 ? lb : -ub;",
    "}",
    "static inline double xl_hist_logsumexp_u8(const uint8_t *codes, size_t n, const float *lut256, double beta) { const double ninf = xl_from_bits_f64(0xFFF0000000000000ULL), pinf = xl_from_bits_f64(0x7FF0000000000000ULL); if (!codes || !lut256 || n == 0) return ninf; uint32_t hist[256] = {0}; for (size_t i = 0; i < n; ++i) hist[codes[i]]++; double m = ninf; int seen = 0; for (int b = 0; b < 256; ++b) if (hist[b]) { double v = beta * (double)lut256[b]; if (v != v) return xl_from_bits_f64(0x7FF8000000000000ULL); if (!seen || v > m) { m = v; seen = 1; } } if (!seen || m == pinf || m == ninf) return m; double s = 0.0; for (int b = 0; b < 256; ++b) if (hist[b]) s += (double)hist[b] * xl_exp_d(beta * (double)lut256[b] - m); return m + xl_log_d(s); }",
    "/* packed format built-ins */",
    "static inline uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) { int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1); int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1); int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1); int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1); int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1); return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4)))); }",
    "static inline int32_t xl_b243_unpack(uint8_t b, uint32_t idx) { static const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u}; if (idx >= 5u) return 0; return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1; }",
    "static inline uint8_t xl_int4_pack2(int32_t lo, int32_t hi) { return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4)); }",
    "static inline int32_t xl_int4_lo(uint8_t b) { int32_t v = (int32_t)((uint32_t)b & 0xFu); return (v >= 8) ? (v - 16) : v; }",
    "static inline int32_t xl_int4_hi(uint8_t b) { int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu); return (v >= 8) ? (v - 16) : v; }",
    "static inline float xl_bf16_to_f32(uint16_t bits) { return xl_from_bits_f32((uint32_t)bits << 16); }",
    "static inline uint16_t xl_f32_to_bf16(float x) { uint32_t u = xl_bits_f32(x); if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }",
    "/* Kulisch EFT with volatile intermediates + pure Veltkamp TwoProd (zero libm fma import) */",
    "static inline void xl_kulisch_add_f64(double *sum, double *comp, double x) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    XL_EFT_VOL double s0 = *sum; XL_EFT_VOL double x0 = x; XL_EFT_VOL double s = s0 + x0; XL_EFT_VOL double v = s - s0; XL_EFT_VOL double bv = s - v; XL_EFT_VOL double da = s0 - bv; XL_EFT_VOL double db = x0 - v; *sum = s; *comp += da + db; }",
    "static inline void xl_kulisch_add_f32(float *sum, float *comp, float x) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    XL_EFT_VOL float s0 = *sum; XL_EFT_VOL float x0 = x; XL_EFT_VOL float s = s0 + x0; XL_EFT_VOL float v = s - s0; XL_EFT_VOL float bv = s - v; XL_EFT_VOL float da = s0 - bv; XL_EFT_VOL float db = x0 - v; *sum = s; *comp += da + db; }",
    "static inline void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    XL_EFT_VOL double p = a * b; XL_EFT_VOL double ca = 134217729.0 * a; XL_EFT_VOL double ah = ca - (ca - a); XL_EFT_VOL double al = a - ah; XL_EFT_VOL double cb = 134217729.0 * b; XL_EFT_VOL double bh = cb - (cb - b); XL_EFT_VOL double bl = b - bh; XL_EFT_VOL double pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl; xl_kulisch_add_f64(sum, comp, p); *comp += pe; }",
    "static inline void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    XL_EFT_VOL float p = a * b; XL_EFT_VOL float ca = 4097.0f * a; XL_EFT_VOL float ah = ca - (ca - a); XL_EFT_VOL float al = a - ah; XL_EFT_VOL float cb = 4097.0f * b; XL_EFT_VOL float bh = cb - (cb - b); XL_EFT_VOL float bl = b - bh; XL_EFT_VOL float pe = ((ah * bh - p) + ah * bl + al * bh) + al * bl; xl_kulisch_add_f32(sum, comp, p); *comp += pe; }",
    "static inline void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) { xl_kulisch_add_f64(s1, c1, s2); *c1 += c2; }",
    "static inline void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) { xl_kulisch_add_f32(s1, c1, s2); *c1 += c2; }",
    "static inline float xl_warp_reduce_sum_f32(float v) { return v; }",
    "static inline float xl_warp_reduce_max_f32(float v) { return v; }",
    "static inline double xl_warp_reduce_sum_f64(double v) { return v; }",
    "static inline int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) { int32_t sum = acc; for (int k = 0; k < 4; ++k) { uint32_t ba = (a >> (k * 8)) & 0xFFu; uint32_t bb = (b >> (k * 8)) & 0xFFu; int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba; int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb; sum += sa * sb; } return sum; }",
    "static inline int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) { int32_t sum = acc; for (int k = 0; k < 4; ++k) { int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu); uint32_t bb = (b >> (k * 8)) & 0xFFu; int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb; sum += ua * sb; } return sum; }",
    "static inline uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) { static const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}; static const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u}; uint32_t ph = lane & 3u; return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]); }",
    "/* dynamic & strided views (overflow-safe, freestanding) */",
    "typedef struct { float *data; size_t len; ptrdiff_t stride; } xl_view1d_f32;",
    "typedef struct { float *data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride; } xl_view2d_f32;",
    "static inline xl_view1d_f32 xl_view1d_f32_make(float *data, size_t len, ptrdiff_t stride) { xl_view1d_f32 v = {data, len, stride}; return v; }",
    "static inline int xl_view1d_f32_slice(xl_view1d_f32 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f32 *out) { if (!out || step == 0) return -1; if (len == 0) { out->data = src.data; out->len = 0; out->stride = src.stride * step; return 0; } if (start >= src.len) return -1; ptrdiff_t last = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step; if (last < 0 || (size_t)last >= src.len) return -1; out->data = src.data + (ptrdiff_t)start * src.stride; out->len = len; out->stride = src.stride * step; return 0; }",
    "static inline float xl_view1d_f32_get(xl_view1d_f32 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }",
    "static inline void xl_view1d_f32_set(xl_view1d_f32 v, size_t i, float val) { v.data[(ptrdiff_t)i * v.stride] = val; }",
    "static inline xl_view2d_f32 xl_view2d_f32_make(float *data, size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) { xl_view2d_f32 v = {data, rows, cols, rs, cs}; return v; }",
    "static inline xl_view2d_f32 xl_view2d_f32_transpose(xl_view2d_f32 v) { xl_view2d_f32 t = {v.data, v.cols, v.rows, v.col_stride, v.row_stride}; return t; }",
    "static inline int xl_view2d_f32_subview(xl_view2d_f32 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f32 *out) { if (!out || r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
    "static inline float xl_view2d_f32_get(xl_view2d_f32 v, size_t r, size_t c) { return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride]; }",
    "static inline void xl_view2d_f32_set(xl_view2d_f32 v, size_t r, size_t c, float val) { v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val; }",
    "typedef struct { double *data; size_t len; ptrdiff_t stride; } xl_view1d_f64;",
    "typedef struct { double *data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride; } xl_view2d_f64;",
    "static inline xl_view1d_f64 xl_view1d_f64_make(double *data, size_t len, ptrdiff_t stride) { xl_view1d_f64 v = {data, len, stride}; return v; }",
    "static inline int xl_view1d_f64_slice(xl_view1d_f64 src, size_t start, size_t len, ptrdiff_t step, xl_view1d_f64 *out) { if (!out || step == 0) return -1; if (len == 0) { out->data = src.data; out->len = 0; out->stride = src.stride * step; return 0; } if (start >= src.len) return -1; ptrdiff_t last = (ptrdiff_t)start + (ptrdiff_t)(len - 1) * step; if (last < 0 || (size_t)last >= src.len) return -1; out->data = src.data + (ptrdiff_t)start * src.stride; out->len = len; out->stride = src.stride * step; return 0; }",
    "static inline double xl_view1d_f64_get(xl_view1d_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }",
    "static inline void xl_view1d_f64_set(xl_view1d_f64 v, size_t i, double val) { v.data[(ptrdiff_t)i * v.stride] = val; }",
    "static inline xl_view2d_f64 xl_view2d_f64_make(double *data, size_t rows, size_t cols, ptrdiff_t rs, ptrdiff_t cs) { xl_view2d_f64 v = {data, rows, cols, rs, cs}; return v; }",
    "static inline xl_view2d_f64 xl_view2d_f64_transpose(xl_view2d_f64 v) { xl_view2d_f64 t = {v.data, v.cols, v.rows, v.col_stride, v.row_stride}; return t; }",
    "static inline int xl_view2d_f64_subview(xl_view2d_f64 src, size_t r0, size_t c0, size_t rows, size_t cols, xl_view2d_f64 *out) { if (!out || r0 > src.rows || rows > src.rows - r0 || c0 > src.cols || cols > src.cols - c0) return -1; out->data = src.data + (ptrdiff_t)r0 * src.row_stride + (ptrdiff_t)c0 * src.col_stride; out->rows = rows; out->cols = cols; out->row_stride = src.row_stride; out->col_stride = src.col_stride; return 0; }",
    "static inline double xl_view2d_f64_get(xl_view2d_f64 v, size_t r, size_t c) { return v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride]; }",
    "static inline void xl_view2d_f64_set(xl_view2d_f64 v, size_t r, size_t c, double val) { v.data[(ptrdiff_t)r * v.row_stride + (ptrdiff_t)c * v.col_stride] = val; }",
    "",
]

_WASM_JEWELS_EXT_SYMS = (
    "xl_kulisch92_dot_f64",
    "xl_kulisch32_dot_f32",
    "xl_welford_mean_f32",
    "xl_welford_var_f32",
    "xl_freivalds_matmul_m61",
    "xl_freivalds_matvec_m61",
    "xl_freivalds_bf16_matvec_m61",
    "xl_freivalds_conv1d_m61",
    "xl_freivalds_dist2_m61",
    "xl_freivalds_verify_f32",
)

WASM_JEWELS_EXTENDED: list[str] = [
    "/* Lazy freestanding Algebraic Jewels (0 libc imports, 0 __multi3, arena scratch > 512) */",
    "#if !defined(__wasm__)",
    "#  if defined(_WIN32)",
    "#    ifndef WIN32_LEAN_AND_MEAN",
    "#      define WIN32_LEAN_AND_MEAN",
    "#    endif",
    "#    ifndef NOMINMAX",
    "#      define NOMINMAX",
    "#    endif",
    "#    include <windows.h>",
    "#  elif defined(__linux__)",
    "#    include <errno.h>",
    "#    include <stdio.h>",
    "#    if defined(__has_include)",
    "#      if __has_include(<sys/random.h>)",
    "#        include <sys/random.h>",
    "#        define XL_W_HAVE_GETRANDOM 1",
    "#      endif",
    "#    endif",
    "#  elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)",
    "#    include <stdlib.h>",
    "#    include <stdio.h>",
    "#  else",
    "#    include <stdio.h>",
    "#  endif",
    "#endif",
    "static uint64_t _xl_w_fv_nonce = 0ULL;",
    "static inline uint64_t xl_w_fv_next_nonce(void) {",
    "#if defined(__GNUC__) || defined(__clang__)",
    "    return __atomic_fetch_add(&_xl_w_fv_nonce, 1ULL, __ATOMIC_RELAXED) + 1ULL;",
    "#else",
    "    return ++_xl_w_fv_nonce;",
    "#endif",
    "}",
    "static inline int xl_w_fv_os_csprng_u64(uint64_t *out, const char **source_out) {",
    "    if (!out) return -1;",
    "#if defined(__wasm__)",
    "    (void)source_out;",
    "    return -1;",
    "#elif defined(_WIN32)",
    "    typedef LONG (WINAPI *xl_w_bcrypt_fn_t)(void *, unsigned char *, unsigned long, unsigned long);",
    "    HMODULE hmod = LoadLibraryA(\"bcrypt.dll\");",
    "    if (!hmod) return -1;",
    "    FARPROC sym = GetProcAddress(hmod, \"BCryptGenRandom\");",
    "    xl_w_bcrypt_fn_t fn = (xl_w_bcrypt_fn_t)0;",
    "    xl_wasm_memcpy(&fn, &sym, sizeof(fn));",
    "    if (!fn) { FreeLibrary(hmod); return -1; }",
    "    unsigned char buf[8];",
    "    LONG st = fn((void *)0, buf, 8u, 2u);",
    "    FreeLibrary(hmod);",
    "    if (st != 0) return -1;",
    "    uint64_t val = 0ULL; for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);",
    "    *out = val; if (source_out) *source_out = \"windows_BCryptGenRandom\"; return 0;",
    "#else",
    "    unsigned char buf[8];",
    "#if defined(__linux__) && defined(XL_W_HAVE_GETRANDOM)",
    "    size_t got = 0u;",
    "    while (got < 8u) {",
    "        ssize_t rc = getrandom(buf + got, 8u - got, 0u);",
    "        if (rc > 0) { got += (size_t)rc; continue; }",
    "        if (rc < 0 && errno == EINTR) continue;",
    "        break;",
    "    }",
    "    if (got == 8u) {",
    "        uint64_t val = 0ULL; for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);",
    "        *out = val; if (source_out) *source_out = \"linux_getrandom\"; return 0;",
    "    }",
    "#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)",
    "    arc4random_buf(buf, 8u);",
    "    uint64_t val = 0ULL; for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);",
    "    *out = val; if (source_out) *source_out = \"bsd_arc4random_buf\"; return 0;",
    "#endif",
    "    FILE *fp = fopen(\"/dev/urandom\", \"rb\");",
    "    if (!fp) return -1;",
    "    size_t rd = fread(buf, 1u, 8u, fp); fclose(fp);",
    "    if (rd != 8u) return -1;",
    "    uint64_t val = 0ULL; for (unsigned idx = 0u; idx < 8u; ++idx) val |= ((uint64_t)buf[idx]) << (idx * 8u);",
    "    *out = val; if (source_out) *source_out = \"posix_dev_urandom\"; return 0;",
    "#endif",
    "}",
    "static inline uint64_t xl_w_fv_csprng_u64(void) {",
    "    uint64_t val = 0ULL;",
    "    if (xl_w_fv_os_csprng_u64(&val, (const char **)0) == 0) return val;",
    "#if defined(__wasm__)",
    "    return xl_w_fv_next_nonce() * UINT64_C(0x9e3779b97f4a7c15);",
    "#else",
    "    return (xl_w_fv_next_nonce() * UINT64_C(0x9e3779b97f4a7c15)) ^ (uint64_t)(uintptr_t)&val;",
    "#endif",
    "}",
    "static inline uint64_t xl_w_fv_splitmix64(uint64_t *st) { uint64_t z = (*st += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }",
    "static inline uint64_t xl_w_rand_m61(uint64_t *rng) { uint64_t v = xl_w_fv_splitmix64(rng) & XL_MERSENNE61; return v == XL_MERSENNE61 ? 0ULL : v; }",
    "static inline void xl_w_mul64_128(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) { uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32; uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1; uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL); *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32); *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32); }",
    "static inline uint64_t xl_w_i64_to_m61(int64_t v) { if (v >= 0) return (uint64_t)v % XL_MERSENNE61; uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL; uint64_t r = mag % XL_MERSENNE61; return r == 0ULL ? 0ULL : (XL_MERSENNE61 - r); }",
    "static inline uint64_t xl_w_bf16_dyadic_to_m61(uint16_t bits) { uint64_t sign = (uint64_t)(bits >> 15); int exp = (int)((bits >> 7) & 0xFFu); uint64_t frac = (uint64_t)(bits & 0x7Fu); if (exp == 0xFF) return 0ULL; uint64_t mant; int e; if (exp == 0) { if (frac == 0ULL) return 0ULL; mant = frac; e = -133; } else { mant = 128ULL + frac; e = exp - 134; } int emod = ((e % 61) + 61) % 61; uint64_t v = xl_mul_m61(mant, 1ULL << (unsigned)emod); return (sign && v != 0ULL) ? (XL_MERSENNE61 - v) : v; }",
    "static inline uint64_t *xl_w_scratch_u64(size_t n, uint64_t *stk, size_t *saved_top, int *used_arena) {",
    "    if (n <= 512) return stk;",
    "#if defined(__wasm__)",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    *saved_top = _xl_wasm_top;",
    "    if (n > (size_t)UINT32_MAX / 8u) return (uint64_t *)0;",
    "    uint32_t ptr = xl_wasm_alloc((uint32_t)(n * 8u));",
    "    if (!ptr) { _xl_wasm_top = *saved_top; return (uint64_t *)0; }",
    "    *used_arena = 1;",
    "    return (uint64_t *)(uintptr_t)ptr;",
    "#else",
    "    (void)saved_top; (void)used_arena;",
    "    return (uint64_t *)0;",
    "#endif",
    "}",
    "static inline float *xl_w_scratch_f32(size_t n, float *stk, size_t *saved_top, int *used_arena) {",
    "    if (n <= 512) return stk;",
    "#if defined(__wasm__)",
    "    if (_xl_wasm_top == 0) _xl_wasm_top = (size_t)&__heap_base;",
    "    *saved_top = _xl_wasm_top;",
    "    if (n > (size_t)UINT32_MAX / 4u) return (float *)0;",
    "    uint32_t ptr = xl_wasm_alloc((uint32_t)(n * 4u));",
    "    if (!ptr) { _xl_wasm_top = *saved_top; return (float *)0; }",
    "    *used_arena = 1;",
    "    return (float *)(uintptr_t)ptr;",
    "#else",
    "    (void)saved_top; (void)used_arena;",
    "    return (float *)0;",
    "#endif",
    "}",
    "static inline void xl_w_scratch_restore(size_t saved_top, int used_arena) {",
    "#if defined(__wasm__)",
    "    if (used_arena) _xl_wasm_top = saved_top;",
    "#else",
    "    (void)saved_top; (void)used_arena;",
    "#endif",
    "}",
    "static inline int xl_w_isfinite_f32(float x) { return (xl_bits_f32(x) & 0x7F800000u) != 0x7F800000u; }",
    "static inline int xl_freivalds_verify_f32(const float *mat_c, const float *mat_a, const float *mat_b, int rows_m, int inner_k, int cols_n, int n_probes, float rel_tol) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    if (rows_m <= 0 || inner_k <= 0 || cols_n <= 0 || n_probes <= 0) return 1;",
    "    if (!mat_c || !mat_a || !mat_b || !(rel_tol >= 0.0f)) return 0;",
    "    float rv_stk[512], uv_stk[512]; size_t s1 = 0, s2 = 0; int a1 = 0, a2 = 0;",
    "    float *rv = xl_w_scratch_f32((size_t)cols_n, rv_stk, &s1, &a1); if (!rv) return 0;",
    "    float *uv = xl_w_scratch_f32((size_t)inner_k, uv_stk, &s2, &a2); if (!uv) { xl_w_scratch_restore(s1, a1); return 0; }",
    "    uint64_t rng = UINT64_C(0x517cc1b727220a95) ^ ((uint64_t)rows_m * UINT64_C(1315423911)) ^ ((uint64_t)inner_k * UINT64_C(2654435761)) ^ (xl_w_fv_csprng_u64() * UINT64_C(0x9e3779b97f4a7c15));",
    "    int ok = 1;",
    "    for (int pi = 0; pi < n_probes && ok; ++pi) {",
    "        if (pi > 0) rng ^= xl_w_fv_csprng_u64() * UINT64_C(0x9e3779b97f4a7c15);",
    "        for (int ni = 0; ni < cols_n; ++ni) rv[ni] = (xl_w_fv_splitmix64(&rng) & 1ULL) ? 1.0f : -1.0f;",
    "        for (int ki = 0; ki < inner_k; ++ki) { const float *bk = mat_b + (size_t)ki * (size_t)cols_n; float s = 0.0f; for (int ni = 0; ni < cols_n; ++ni) s += bk[ni] * rv[ni]; uv[ki] = s; }",
    "        double max_d = 0.0, max_ref = 0.0;",
    "        for (int ri = 0; ri < rows_m; ++ri) {",
    "            const float *am = mat_a + (size_t)ri * (size_t)inner_k; const float *cm = mat_c + (size_t)ri * (size_t)cols_n;",
    "            float sv = 0.0f, sw = 0.0f;",
    "            for (int ki = 0; ki < inner_k; ++ki) sv += am[ki] * uv[ki];",
    "            for (int ni = 0; ni < cols_n; ++ni) sw += cm[ni] * rv[ni];",
    "            if (!xl_w_isfinite_f32(sv) || !xl_w_isfinite_f32(sw)) { ok = 0; break; }",
    "            double diff = xl_fabs((double)sv - (double)sw); double rf = xl_fabs((double)sw);",
    "            if (diff > max_d) max_d = diff;",
    "            if (rf > max_ref) max_ref = rf;",
    "        }",
    "        if (ok && !(max_d / (max_ref + 1e-6) <= (double)rel_tol)) ok = 0;",
    "    }",
    "    xl_w_scratch_restore(s2, a2); xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_matmul_m61(const int64_t *mat_c, const int64_t *mat_a, const int64_t *mat_b, size_t m, size_t k, size_t n, uint64_t seed) {",
    "    if (m == 0 || k == 0 || n == 0) return 1;",
    "    if (!mat_c || !mat_a || !mat_b) return 0;",
    "    uint64_t r_stk[512], u_stk[512]; size_t s1 = 0, s2 = 0; int a1 = 0, a2 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(n, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t *u = xl_w_scratch_u64(k, u_stk, &s2, &a2); if (!u) { xl_w_scratch_restore(s1, a1); return 0; }",
    "    uint64_t rng = seed ? seed : (0x9e3779b97f4a7c15ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)k * 2654435761ULL) ^ ((uint64_t)n * 2246822519ULL) ^ (xl_w_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        if (seed == 0ULL && probe > 0) rng ^= xl_w_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL;",
    "        for (size_t j = 0; j < n; ++j) r[j] = xl_w_rand_m61(&rng);",
    "        for (size_t t = 0; t < k; ++t) { const int64_t *bt = mat_b + t * n; uint64_t acc = 0ULL; for (size_t j = 0; j < n; ++j) acc = xl_add_m61(acc, xl_mul_m61(xl_w_i64_to_m61(bt[j]), r[j])); u[t] = acc; }",
    "        for (size_t i = 0; i < m; ++i) { const int64_t *ai = mat_a + i * k; const int64_t *ci = mat_c + i * n; uint64_t lhs = 0ULL, rhs = 0ULL; for (size_t t = 0; t < k; ++t) lhs = xl_add_m61(lhs, xl_mul_m61(xl_w_i64_to_m61(ai[t]), u[t])); for (size_t j = 0; j < n; ++j) rhs = xl_add_m61(rhs, xl_mul_m61(xl_w_i64_to_m61(ci[j]), r[j])); if (lhs != rhs) { ok = 0; break; } }",
    "    }",
    "    xl_w_scratch_restore(s2, a2); xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_matvec_m61(const int64_t *y, const int64_t *mat_a, const int64_t *x, size_t m, size_t n, uint64_t seed) {",
    "    if (m == 0 || n == 0) return 1;",
    "    if (!y || !mat_a || !x) return 0;",
    "    uint64_t r_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(m, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t rng = seed ? seed : (0x517cc1b727220a95ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)n * 2654435761ULL) ^ (xl_w_fv_csprng_u64() * 0x94d049bb133111ebULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        if (seed == 0ULL && probe > 0) rng ^= xl_w_fv_csprng_u64() * 0x94d049bb133111ebULL;",
    "        uint64_t ry = 0ULL; for (size_t i = 0; i < m; ++i) { r[i] = xl_w_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], xl_w_i64_to_m61(y[i]))); }",
    "        uint64_t rAx = 0ULL; for (size_t j = 0; j < n; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < m; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_w_i64_to_m61(mat_a[i * n + j]))); rAx = xl_add_m61(rAx, xl_mul_m61(col, xl_w_i64_to_m61(x[j]))); }",
    "        if (ry != rAx) ok = 0;",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_bf16_matvec_m61(const uint16_t *w_bf16, const uint16_t *x, const uint64_t *y, size_t rows, size_t cols, uint64_t seed) {",
    "    if (rows == 0 || cols == 0) return 1;",
    "    if (!w_bf16 || !x || !y) return 0;",
    "    uint64_t r_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *r = xl_w_scratch_u64(rows, r_stk, &s1, &a1); if (!r) return 0;",
    "    uint64_t rng = seed ? seed : (0x728f2f5c31e9a4d7ULL ^ ((uint64_t)rows * 1315423911ULL) ^ ((uint64_t)cols * 2654435761ULL) ^ (xl_w_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        if (seed == 0ULL && probe > 0) rng ^= xl_w_fv_csprng_u64() * 0xbf58476d1ce4e5b9ULL;",
    "        uint64_t ry = 0ULL; for (size_t i = 0; i < rows; ++i) { r[i] = xl_w_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], y[i] % XL_MERSENNE61)); }",
    "        uint64_t rWx = 0ULL; for (size_t j = 0; j < cols; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < rows; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_w_bf16_dyadic_to_m61(w_bf16[i * cols + j]))); rWx = xl_add_m61(rWx, xl_mul_m61(col, xl_w_bf16_dyadic_to_m61(x[j]))); }",
    "        if (ry != rWx) ok = 0;",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_conv1d_m61(const int64_t *x, size_t nx, const int64_t *w, size_t nw, const int64_t *y, uint64_t seed) {",
    "    if (nw == 0) return 1;",
    "    if (!x || !w || !y || nx < nw) return 0;",
    "    size_t ny = nx - nw + 1;",
    "    uint64_t rng = seed ? seed : (0x3c6ef372fe94f82aULL ^ ((uint64_t)nx * 1315423911ULL) ^ ((uint64_t)nw * 2654435761ULL) ^ (xl_w_fv_csprng_u64() * 0x9e3779b97f4a7c15ULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        if (seed == 0ULL && probe > 0) rng ^= xl_w_fv_csprng_u64() * 0x9e3779b97f4a7c15ULL;",
    "        uint64_t r = xl_w_rand_m61(&rng); if (r == 0ULL) r = 1ULL;",
    "        uint64_t rpow = 1ULL, py = 0ULL;",
    "        for (size_t t = 0; t < ny; ++t) { py = xl_add_m61(py, xl_mul_m61(xl_w_i64_to_m61(y[t]), rpow)); rpow = xl_mul_m61(rpow, r); }",
    "        uint64_t r_ny = rpow, s = 0ULL, pxw = 0ULL;",
    "        for (size_t i = 0; i < nx; ++i) { s = xl_mul_m61(s, r); if (i < nw) s = xl_add_m61(s, xl_w_i64_to_m61(w[i])); if (i >= ny) s = xl_sub_m61(s, xl_mul_m61(xl_w_i64_to_m61(w[i - ny]), r_ny)); pxw = xl_add_m61(pxw, xl_mul_m61(xl_w_i64_to_m61(x[i]), s)); }",
    "        if (py != pxw) ok = 0;",
    "    }",
    "    return ok;",
    "}",
    "static inline int xl_freivalds_dist2_m61(const int64_t *q_mat, const int64_t *k_mat, const int64_t *d_mat, size_t nq, size_t nk, size_t dim, uint64_t seed) {",
    "    if (nq == 0 || nk == 0 || dim == 0) return 1;",
    "    if (!q_mat || !k_mat || !d_mat) return 0;",
    "    uint64_t u_stk[512]; size_t s1 = 0; int a1 = 0;",
    "    uint64_t *u = xl_w_scratch_u64(dim, u_stk, &s1, &a1); if (!u) return 0;",
    "    uint64_t rng = seed ? seed : (0xa54ff53a5f1d36f1ULL ^ ((uint64_t)nq * 1315423911ULL) ^ ((uint64_t)nk * 2654435761ULL) ^ ((uint64_t)dim * 2246822519ULL) ^ (xl_w_fv_csprng_u64() * 0x94d049bb133111ebULL));",
    "    int ok = 1;",
    "    for (int probe = 0; probe < 2 && ok; ++probe) {",
    "        if (seed == 0ULL && probe > 0) rng ^= xl_w_fv_csprng_u64() * 0x94d049bb133111ebULL;",
    "        uint64_t ps = xl_w_fv_splitmix64(&rng), r1 = ps, sum_r = 0ULL, s_kn = 0ULL;",
    "        for (size_t d = 0; d < dim; ++d) u[d] = 0ULL;",
    "        for (size_t j = 0; j < nk; ++j) { uint64_t rj = xl_w_rand_m61(&r1); sum_r = xl_add_m61(sum_r, rj); const int64_t *kj = k_mat + j * dim; uint64_t kn = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t kv = xl_w_i64_to_m61(kj[d]); kn = xl_add_m61(kn, xl_mul_m61(kv, kv)); u[d] = xl_add_m61(u[d], xl_mul_m61(rj, kv)); } s_kn = xl_add_m61(s_kn, xl_mul_m61(rj, kn)); }",
    "        for (size_t i = 0; i < nq; ++i) { uint64_t r2 = ps; const int64_t *qi = q_mat + i * dim; const int64_t *di = d_mat + i * nk; uint64_t qn = 0ULL, qu = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t qv = xl_w_i64_to_m61(qi[d]); qn = xl_add_m61(qn, xl_mul_m61(qv, qv)); qu = xl_add_m61(qu, xl_mul_m61(qv, u[d])); } uint64_t rhs = xl_sub_m61(xl_add_m61(xl_mul_m61(qn, sum_r), s_kn), xl_add_m61(qu, qu)); uint64_t lhs = 0ULL; for (size_t j = 0; j < nk; ++j) lhs = xl_add_m61(lhs, xl_mul_m61(xl_w_i64_to_m61(di[j]), xl_w_rand_m61(&r2))); if (lhs != rhs) { ok = 0; break; } }",
    "    }",
    "    xl_w_scratch_restore(s1, a1);",
    "    return ok;",
    "}",
    "#define XL_WK92_LIMBS 92",
    "#define XL_WK92_BIAS 2160",
    "#define XL_WK16_LIMBS 16",
    "#define XL_WK16_BIAS 336",
    "#define XL_WK_MASK48 ((1ULL << 48) - 1ULL)",
    "typedef struct { uint64_t pos[XL_WK92_LIMBS]; uint64_t neg[XL_WK92_LIMBS]; int has_nan, pos_inf, neg_inf; } xl_wk92_acc;",
    "typedef struct { uint64_t pos[XL_WK16_LIMBS]; uint64_t neg[XL_WK16_LIMBS]; int has_nan, pos_inf, neg_inf; } xl_wk16_acc;",
    "static inline void xl_wk_add_u128(uint64_t *limbs, size_t nl, uint64_t hi, uint64_t lo, int pos) {",
    "    size_t idx = (size_t)(pos / 48); unsigned off = (unsigned)(pos % 48);",
    "    uint64_t v0 = lo & XL_WK_MASK48, v1 = (lo >> 48) | ((hi & 0xFFFFFFFFULL) << 16), v2 = hi >> 32, add[4];",
    "    if (off == 0u) { add[0] = v0; add[1] = v1; add[2] = v2; add[3] = 0ULL; }",
    "    else { add[0] = (v0 << off) & XL_WK_MASK48; add[1] = ((v1 << off) | (v0 >> (48u - off))) & XL_WK_MASK48; add[2] = ((v2 << off) | (v1 >> (48u - off))) & XL_WK_MASK48; add[3] = v2 >> (48u - off); }",
    "    uint64_t carry = 0ULL;",
    "    for (int j = 0; j < 4 && idx + (size_t)j < nl; ++j) { uint64_t s = limbs[idx + (size_t)j] + add[j] + carry; limbs[idx + (size_t)j] = s & XL_WK_MASK48; carry = s >> 48; }",
    "    for (size_t j = idx + 4; carry && j < nl; ++j) { uint64_t s = limbs[j] + carry; limbs[j] = s & XL_WK_MASK48; carry = s >> 48; }",
    "}",
    "static inline uint32_t xl_wk_bit(const uint64_t *l, int i) { return i < 0 ? 0u : (uint32_t)((l[i / 48] >> (unsigned)(i % 48)) & 1ULL); }",
    "static inline int xl_wk_cmp(const uint64_t *a, const uint64_t *b, size_t n) { for (size_t j = n; j-- > 0; ) if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1; return 0; }",
    "static inline void xl_wk_sub(uint64_t *dst, const uint64_t *a, const uint64_t *b, size_t n) { uint64_t br = 0ULL; for (size_t i = 0; i < n; ++i) { uint64_t bi = b[i] + br; if (a[i] >= bi) { dst[i] = a[i] - bi; br = 0ULL; } else { dst[i] = (a[i] + (1ULL << 48)) - bi; br = 1ULL; } } }",
    "static inline int xl_wk_msb(const uint64_t *m, size_t n) { for (size_t j = n; j-- > 0; ) if (m[j]) { int b = 47; while (b > 0 && !((m[j] >> (unsigned)b) & 1ULL)) --b; return (int)(j * 48) + b; } return -1; }",
    "static inline int xl_wk_sticky(const uint64_t *m, int top) { if (top <= 0) return 0; int full = top / 48, rem = top % 48; for (int i = 0; i < full; ++i) if (m[i]) return 1; if (rem > 0 && (m[full] & ((1ULL << (unsigned)rem) - 1ULL))) return 1; return 0; }",
    "static inline double xl_wk_round_f64(const uint64_t *pos, const uint64_t *neg, size_t nl, int bias) {",
    "    int cmp = xl_wk_cmp(pos, neg, nl); if (cmp == 0) return 0.0;",
    "    uint64_t mag[XL_WK92_LIMBS]; uint64_t sbit = 0ULL;",
    "    if (cmp > 0) xl_wk_sub(mag, pos, neg, nl); else { xl_wk_sub(mag, neg, pos, nl); sbit = 1ULL << 63; }",
    "    int msb_bit = xl_wk_msb(mag, nl); if (msb_bit < 0) return 0.0; int exp_val = msb_bit - bias;",
    "    if (exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit);",
    "    if (exp_val >= -1022) { uint64_t mant = 0ULL; for (int k = 0; k < 53; ++k) mant = (mant << 1) | (uint64_t)xl_wk_bit(mag, msb_bit - k); uint32_t g = xl_wk_bit(mag, msb_bit - 53); int st = xl_wk_sticky(mag, msb_bit - 53); if (g && (st || (mant & 1ULL))) ++mant; if (mant == (1ULL << 53)) { mant = 1ULL << 52; if (++exp_val > 1023) return xl_from_bits_f64(0x7FF0000000000000ULL | sbit); } return xl_from_bits_f64(sbit | ((uint64_t)(exp_val + 1023) << 52) | (mant & 0x000FFFFFFFFFFFFFULL)); }",
    "    int lsb = bias - 1074; if (msb_bit < lsb - 1) return xl_from_bits_f64(sbit);",
    "    uint64_t frac = 0ULL; for (int i = lsb + 51; i >= lsb; --i) frac = (frac << 1) | (uint64_t)xl_wk_bit(mag, i);",
    "    if (xl_wk_bit(mag, lsb - 1) && (xl_wk_sticky(mag, lsb - 1) || (frac & 1ULL))) ++frac;",
    "    return xl_from_bits_f64(sbit | frac);",
    "}",
    "static inline void xl_wk92_add_prod(xl_wk92_acc *acc, double a, double b) {",
    "    uint64_t ua = xl_bits_f64(a), ub = xl_bits_f64(b);",
    "    uint64_t ea = (ua >> 52) & 0x7FFULL, eb = (ub >> 52) & 0x7FFULL;",
    "    uint64_t fa = ua & 0x000FFFFFFFFFFFFFULL, fb = ub & 0x000FFFFFFFFFFFFFULL, sgn = (ua ^ ub) >> 63;",
    "    int an = (ea == 0x7FFULL && fa != 0ULL), bn = (eb == 0x7FFULL && fb != 0ULL), ai = (ea == 0x7FFULL && fa == 0ULL), bi = (eb == 0x7FFULL && fb == 0ULL), az = (ea == 0ULL && fa == 0ULL), bz = (eb == 0ULL && fb == 0ULL);",
    "    if (an || bn || (ai && bz) || (bi && az)) { acc->has_nan = 1; return; }",
    "    if (ai || bi) { if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; }",
    "    if (az || bz) return;",
    "    uint64_t ma = ea ? ((1ULL << 52) | fa) : fa, mb = eb ? ((1ULL << 52) | fb) : fb;",
    "    int pa = ea ? ((int)ea - 1075) : -1074, pb = eb ? ((int)eb - 1075) : -1074;",
    "    uint64_t hi = 0ULL, lo = 0ULL; xl_w_mul64_128(ma, mb, &hi, &lo);",
    "    xl_wk_add_u128(sgn ? acc->neg : acc->pos, XL_WK92_LIMBS, hi, lo, pa + pb + XL_WK92_BIAS);",
    "}",
    "static inline double xl_kulisch92_dot_f64(const double *a, const double *b, size_t n) {",
    "    xl_wk92_acc acc; xl_wasm_memset(&acc, 0, sizeof acc);",
    "    for (size_t i = 0; i < n; ++i) xl_wk92_add_prod(&acc, a[i], b[i]);",
    "    if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return __builtin_nan(\"\");",
    "    if (acc.pos_inf) return xl_from_bits_f64(0x7FF0000000000000ULL);",
    "    if (acc.neg_inf) return xl_from_bits_f64(0xFFF0000000000000ULL);",
    "    return xl_wk_round_f64(acc.pos, acc.neg, XL_WK92_LIMBS, XL_WK92_BIAS);",
    "}",
    "static inline void xl_wk16_add_f32(xl_wk16_acc *acc, float x) {",
    "    uint32_t u = xl_bits_f32(x), e = (u >> 23) & 0xFFu, f = u & 0x007FFFFFu, sgn = u >> 31;",
    "    if (e == 0xFFu) { if (f) acc->has_nan = 1; else if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; }",
    "    if (!e && !f) return;",
    "    xl_wk_add_u128(sgn ? acc->neg : acc->pos, XL_WK16_LIMBS, 0ULL, e ? ((1ULL << 23) | (uint64_t)f) : (uint64_t)f, (e ? ((int)e - 150) : -149) + XL_WK16_BIAS);",
    "}",
    "static inline float xl_kulisch32_dot_f32(const float *a, const float *b, size_t n) {",
    "    xl_wk16_acc acc; xl_wasm_memset(&acc, 0, sizeof acc);",
    "    for (size_t i = 0; i < n; ++i) {",
    "        uint32_t ua = xl_bits_f32(a[i]), ub = xl_bits_f32(b[i]);",
    "        uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu, fa = ua & 0x007FFFFFu, fb = ub & 0x007FFFFFu, sgn = (ua ^ ub) >> 31;",
    "        int an = (ea == 0xFFu && fa), bn = (eb == 0xFFu && fb), ai = (ea == 0xFFu && !fa), bi = (eb == 0xFFu && !fb), az = (!ea && !fa), bz = (!eb && !fb);",
    "        if (an || bn || (ai && bz) || (bi && az)) { acc.has_nan = 1; continue; }",
    "        if (ai || bi) { if (sgn) acc.neg_inf = 1; else acc.pos_inf = 1; continue; }",
    "        if (az || bz) continue;",
    "        uint64_t ma = ea ? ((1ULL << 23) | (uint64_t)fa) : (uint64_t)fa, mb = eb ? ((1ULL << 23) | (uint64_t)fb) : (uint64_t)fb;",
    "        xl_wk_add_u128(sgn ? acc.neg : acc.pos, XL_WK16_LIMBS, 0ULL, ma * mb, (ea ? ((int)ea - 150) : -149) + (eb ? ((int)eb - 150) : -149) + XL_WK16_BIAS);",
    "    }",
    "    if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return __builtin_nanf(\"\");",
    "    if (acc.pos_inf) return INFINITY;",
    "    if (acc.neg_inf) return -INFINITY;",
    "    int cmp = xl_wk_cmp(acc.pos, acc.neg, XL_WK16_LIMBS); if (cmp == 0) return 0.0f;",
    "    uint64_t mag[XL_WK16_LIMBS]; uint32_t sbit = 0u;",
    "    if (cmp > 0) xl_wk_sub(mag, acc.pos, acc.neg, XL_WK16_LIMBS); else { xl_wk_sub(mag, acc.neg, acc.pos, XL_WK16_LIMBS); sbit = 0x80000000u; }",
    "    int msb_bit = xl_wk_msb(mag, XL_WK16_LIMBS); if (msb_bit < 0) return 0.0f; int exp_val = msb_bit - XL_WK16_BIAS;",
    "    if (exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit);",
    "    if (exp_val >= -126) { uint32_t mant = 0u; for (int k = 0; k < 24; ++k) mant = (mant << 1) | xl_wk_bit(mag, msb_bit - k); if (xl_wk_bit(mag, msb_bit - 24) && (xl_wk_sticky(mag, msb_bit - 24) || (mant & 1u))) ++mant; if (mant == 0x01000000u) { mant = 0x00800000u; if (++exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit); } return xl_from_bits_f32(sbit | ((uint32_t)(exp_val + 127) << 23) | (mant & 0x007FFFFFu)); }",
    "    int lsb = XL_WK16_BIAS - 149; if (msb_bit < lsb - 1) return xl_from_bits_f32(sbit);",
    "    uint32_t frac = 0u; for (int i = lsb + 22; i >= lsb; --i) frac = (frac << 1) | xl_wk_bit(mag, i);",
    "    if (xl_wk_bit(mag, lsb - 1) && (xl_wk_sticky(mag, lsb - 1) || (frac & 1u))) ++frac;",
    "    return xl_from_bits_f32(sbit | frac);",
    "}",
    "static inline void xl_welford_bucket_f32(const float *x, size_t n, double *out_mean, double *out_var) {",
    "#if defined(__clang__)",
    "#pragma STDC FP_CONTRACT OFF",
    "#endif",
    "    if (!x || n == 0) { if (out_mean) *out_mean = 0.0; if (out_var) *out_var = 0.0; return; }",
    "    xl_wk16_acc s1; xl_wasm_memset(&s1, 0, sizeof s1);",
    "    for (size_t i = 0; i < n; ++i) xl_wk16_add_f32(&s1, x[i]);",
    "    if (s1.has_nan || (s1.pos_inf && s1.neg_inf)) { if (out_mean) *out_mean = __builtin_nan(\"\"); if (out_var) *out_var = __builtin_nan(\"\"); return; }",
    "    if (s1.pos_inf || s1.neg_inf) { if (out_mean) *out_mean = s1.pos_inf ? xl_from_bits_f64(0x7FF0000000000000ULL) : xl_from_bits_f64(0xFFF0000000000000ULL); if (out_var) *out_var = __builtin_nan(\"\"); return; }",
    "    double mean = xl_wk_round_f64(s1.pos, s1.neg, XL_WK16_LIMBS, XL_WK16_BIAS) / (double)n;",
    "    xl_wk92_acc s2; xl_wasm_memset(&s2, 0, sizeof s2);",
    "    for (size_t i = 0; i < n; ++i) { XL_EFT_VOL double a = (double)x[i], b = -mean, dh = a + b, v = dh - a, dl = (a - (dh - v)) + (b - v); xl_wk92_add_prod(&s2, dh, dh); if (dl != 0.0) { xl_wk92_add_prod(&s2, dh, dl); xl_wk92_add_prod(&s2, dh, dl); xl_wk92_add_prod(&s2, dl, dl); } }",
    "    double var = (s2.has_nan || (s2.pos_inf && s2.neg_inf)) ? __builtin_nan(\"\") : xl_wk_round_f64(s2.pos, s2.neg, XL_WK92_LIMBS, XL_WK92_BIAS) / (double)n;",
    "    if (var < 0.0) var = 0.0;",
    "    if (out_mean) *out_mean = mean;",
    "    if (out_var) *out_var = var;",
    "}",
    "static inline double xl_welford_mean_f32(const float *x, size_t n) { double m = 0.0; xl_welford_bucket_f32(x, n, &m, (double *)0); return m; }",
    "static inline double xl_welford_var_f32(const float *x, size_t n) { double v = 0.0; xl_welford_bucket_f32(x, n, (double *)0, &v); return v; }",
    "",
]


class WasmCodegen(Codegen):
    """Emit freestanding, zero-import C99 tailored for clang --target=wasm32 -msimd128."""

    def gen_fn(
        self,
        fn: Fn,
        cname: Optional[str] = None,
        params: Optional[list[tuple[str, Type]]] = None,
        ret: Optional[Type] = None,
    ) -> list[str]:
        lines = super().gen_fn(fn, cname=cname, params=params, ret=ret)
        name = cname or fn.name
        if "export" in fn.attrs:
            out = []
            for ln in lines:
                if ln.startswith("XL_EXPORT "):
                    out.append(f'__attribute__((export_name("xl_{name}")))')
                    out.append(ln[len("XL_EXPORT "):])
                else:
                    out.append(ln)
            return out
        return lines

    def generate(self) -> str:
        fns: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                fns.extend(self.gen_fn(d))
                fns.append("")
        spec_fns: list[str] = []
        specs = self.specializations()
        for fn, binds, name, _, _ in specs:
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                spec_fns.extend(self.gen_fn(fn, cname=name, params=params, ret=ret))
            finally:
                self.ck.genv = old
            spec_fns.append("")
        body_text = "\n".join(fns + spec_fns)
        need_jewels_ext = any(sym in body_text for sym in _WASM_JEWELS_EXT_SYMS)
        out = list(WASM_PREAMBLE)
        if need_jewels_ext:
            out.extend(WASM_JEWELS_EXTENDED)
        if getattr(self, "certs", None):
            out.append(emit_cert_c(self.certs, cuda=False))
        for d in self.prog.decls:
            if isinstance(d, StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        for d in self.prog.decls:
            if isinstance(d, Fn) and d.extern:
                raise XLError(
                    f"wasm target: extern function {d.name!r} would require a host import (0-import invariant)",
                    d.line, d.col,
                )
        for d in self.prog.decls:
            if isinstance(d, Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                if "export" in d.attrs:
                    out.append(f'__attribute__((export_name("xl_{d.name}")))')
                    out.append(f"{self.ctype(ret)} xl_{d.name}({sig});")
                else:
                    out.append(f"static inline {self.ctype(ret)} xl_{d.name}({sig});")
        for fn, _, name, params, ret in specs:
            sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
            if "export" in fn.attrs:
                out.append(f'__attribute__((export_name("xl_{name}")))')
                out.append(f"{self.ctype(ret)} xl_{name}({sig});")
            else:
                out.append(f"static inline {self.ctype(ret)} xl_{name}({sig});")
        out.append("")
        out.extend(fns)
        out.extend(spec_fns)
        return "\n".join(out) + "\n"

    def call(self, e: Call) -> str:
        n = e.name
        if n in ("print", "newline", "alloc", "free") or n in STR_FNS:
            raise XLError(
                f"wasm target: builtin {n!r} requires host/libc imports (violates 0-import invariant)",
                e.line, e.col,
            )
        args = [self.expr(a) for a in e.args]
        f64 = any(a.ty and a.ty.base == "f64" for a in e.args)
        if n == "fabs":
            return f"xl_fabs({args[0]})" if f64 else f"xl_fabsf({args[0]})"
        if n == "abs":
            if f64:
                return f"xl_fabs({args[0]})"
            b = e.args[0].ty.base if e.args[0].ty else "i32"
            if b == "f32":
                return f"xl_fabsf({args[0]})"
            if b in ("u8", "u16", "u32", "u64", "usize"):
                return f"({args[0]})"
            return f"xl_i64_abs({args[0]})" if b == "i64" else f"xl_i32_abs({args[0]})"
        if n == "sqrt":
            return f"__builtin_sqrt({args[0]})" if f64 else f"__builtin_sqrtf({args[0]})"
        if n == "round":
            return f"xl_round({args[0]})" if f64 else f"xl_roundf({args[0]})"
        if n in ("floor", "ceil", "trunc"):
            sfx = "" if f64 else "f"
            return f"__builtin_{n}{sfx}({args[0]})"
        if n == "copysign":
            sfx = "" if f64 else "f"
            return f"__builtin_copysign{sfx}({args[0]}, {args[1]})"
        if n == "fmax":
            return f"xl_fmax({args[0]}, {args[1]})" if f64 else f"xl_fmaxf({args[0]}, {args[1]})"
        if n == "fmin":
            return f"xl_fmin({args[0]}, {args[1]})" if f64 else f"xl_fminf({args[0]}, {args[1]})"
        if n == "exp":
            return f"xl_exp_d({args[0]})" if f64 else f"xl_exp_f32({args[0]})"
        if n == "exp2":
            return f"xl_exp_d((double)({args[0]}) * 0.6931471805599453)" if f64 else f"xl_exp2_f32({args[0]})"
        if n == "expm1":
            return f"xl_expm1_d({args[0]})" if f64 else f"xl_expm1_f32({args[0]})"
        if n == "log":
            return f"xl_log_d({args[0]})" if f64 else f"xl_log_fast({args[0]})"
        if n == "log1p":
            return f"xl_log1p_d({args[0]})" if f64 else f"xl_log1p_f32({args[0]})"
        if n == "log2":
            return f"(xl_log_d({args[0]}) * 1.4426950408889634)" if f64 else f"xl_log2_f32({args[0]})"
        if n == "pow":
            return f"xl_pow_d({args[0]}, {args[1]})" if f64 else f"xl_pow_f32({args[0]}, {args[1]})"
        if n == "sin":
            return f"xl_sin_d({args[0]})" if f64 else f"xl_sin_f32({args[0]})"
        if n == "cos":
            return f"xl_cos_d({args[0]})" if f64 else f"xl_cos_f32({args[0]})"
        if n == "tan":
            return f"xl_tan_d({args[0]})" if f64 else f"xl_tan_f32({args[0]})"
        if n == "atan":
            return f"xl_atan_d({args[0]})" if f64 else f"xl_atan_f32({args[0]})"
        if n == "atan2":
            return f"xl_atan2_d({args[0]}, {args[1]})" if f64 else f"xl_atan2_f32({args[0]}, {args[1]})"
        if n == "asin":
            return f"xl_asin_d({args[0]})" if f64 else f"xl_asin_f32({args[0]})"
        if n == "acos":
            return f"xl_acos_d({args[0]})" if f64 else f"xl_acos_f32({args[0]})"
        if n == "sinh":
            return f"xl_sinh_d({args[0]})" if f64 else f"xl_sinh_f32({args[0]})"
        if n == "cosh":
            return f"xl_cosh_d({args[0]})" if f64 else f"xl_cosh_f32({args[0]})"
        if n == "tanh":
            if "spear_fast" in self.fn_attrs and not f64:
                return f"xl_spear_tanh_v2_f32({args[0]})"
            return f"xl_tanh_d({args[0]})" if f64 else f"xl_tanh_fast({args[0]})"
        if n == "erf":
            if "spear_fast" in self.fn_attrs and not f64:
                return f"xl_spear_erf_v2_f32({args[0]})"
            return f"xl_erf_d({args[0]})" if f64 else f"xl_erf_fast({args[0]})"
        if n == "erfc":
            return f"xl_erfc_d({args[0]})" if f64 else f"xl_erfc_f32({args[0]})"
        if n in ("huber", "smoothstep", "smootherstep", "lorentz"):
            return f"xl_{n}_d({args[0]})" if f64 else f"xl_{n}({args[0]})"
        if n == "fma":
            return f"(({args[0]}) * ({args[1]}) + ({args[2]}))"
        if n == "rsqrt":
            return f"(1.0/(__builtin_sqrt({args[0]})))" if f64 else f"(1.0f/(__builtin_sqrtf({args[0]})))"
        return super().call(e)


# --------------------------------------------------------------------------
# Shared driver helpers
# --------------------------------------------------------------------------

def validate_program_certs(
    ck: Checker,
    certs: Optional[list[dict[str, Any]]],
    *,
    require_if_used: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    by_sym: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(
                raw,
                error_cls=XLError,
                expected_pubkey=expected_pubkey,
                require_signature=require_signature,
            )
            sym = safe_cert_symbol(vc["name"])
            if sym in by_sym:
                raise XLError(f"duplicate certificate name {vc['name']!r}")
            by_sym[sym] = vc
            verified.append(vc)
    has_cert_attr = bool(ck.fn_cert_names)
    has_cert_eval = bool(ck.used_certs)
    if require_if_used and (has_cert_attr or has_cert_eval) and not verified:
        raise XLError("@certified / cert_eval requires at least one verified --cert-json")
    if verified or require_if_used:
        for sym in sorted(ck.used_certs):
            if sym not in by_sym:
                raise XLError(f"missing verified --cert-json for certificate {sym!r}")
    return verified


def manifest_entries(
    prog: Program,
    ck: Checker,
    cg: Codegen,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    cert_map: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = verify_cert_payload(raw, error_cls=XLError)
            cert_map[safe_cert_symbol(vc["name"])] = vc
    manifest = []

    def entry(name: str, params: list[tuple[str, Type]], ret: Type, d: Fn) -> dict[str, Any]:
        e: dict[str, Any] = {
            "name": name,
            "target": target,
            "ret": str(ret),
            "ret_base": ret.base,
            "args": [
                {
                    "name": n,
                    "type": str(t),
                    "base": t.base,
                    "dims": list(t.dims),
                    "len": t.flat if (t.is_array and t.is_static_shape) else (None if t.is_dynamic else 1),
                    "array": t.is_array,
                    "dynamic": t.is_dynamic,
                    "ptr": t.ptr,
                }
                for n, t in params
            ],
        }
        if getattr(d, "file", None):
            e["module"] = os.path.splitext(os.path.basename(d.file))[0]
        if "persistent" in d.attrs:
            e["persistent"] = {"deadline_s": cg._persistent_deadline(d)}
        pfmt = cg._packed_fmt(d)
        if pfmt is not None:
            e["packed"] = pfmt
        wwidth = cg._warp_reduce_width(d)
        if wwidth is not None:
            e["warp_reduce"] = wwidth
        if "kulisch" in d.attrs:
            kargs = d.attrs["kulisch"]
            e["kulisch"] = kargs[0].value if kargs else True
        if "pure" in d.attrs:
            e["pure"] = True
        if "no_alloc" in d.attrs:
            e["no_alloc"] = True
        if "no_io" in d.attrs:
            e["no_io"] = True
        if "prop" in d.attrs:
            e["prop"] = True
        if "certified" in d.attrs and cert_map:
            cname = ck.fn_cert_names.get(d.name)
            if cname is not None:
                vc = cert_map[safe_cert_symbol(cname)]
            elif len(cert_map) == 1:
                vc = next(iter(cert_map.values()))
            else:
                vc = None
            if vc is not None:
                e["certified"] = {
                    "name": vc["name"],
                    "sha256": vc["sha256"],
                    "sup_bound": vc["sup_bound"],
                    "domain": vc["domain"],
                    "verification": cert_verification_mode(vc),
                }
                if vc.get("ed25519_pubkey"):
                    e["certified"]["ed25519_pubkey"] = vc["ed25519_pubkey"]
        return e

    for d in prog.decls:
        if not (isinstance(d, Fn) and "export" in d.attrs):
            continue
        if d.generics:
            for fn, _, name, params, ret in cg.specializations():
                if fn is d:
                    manifest.append(entry(name, params, ret, d))
        else:
            params, ret = ck.fns[d.name]
            manifest.append(entry(d.name, params, ret, d))
    return manifest


def _checker_only_facts(
    prog: Program,
    ck: Checker,
    *,
    target: str,
    source_name: Optional[str] = None,
    compiler_version: str = "2.9.0",
) -> dict[str, Any]:
    """Build factual capability/call report for GPU targets without CPU SIMD claims."""
    fn_facts: list[dict[str, Any]] = []
    for d in prog.decls:
        if not (isinstance(d, Fn) and not d.extern):
            continue
        eff = ck.fn_effects.get(d.name, {})
        fn_facts.append({
            "name": d.name,
            "c_symbol": f"xl_{d.name}",
            "exported": "export" in d.attrs,
            "is_prop": "prop" in d.attrs,
            "line": getattr(d, "line", 0),
            "module": (
                os.path.splitext(os.path.basename(d.file))[0]
                if getattr(d, "file", None) else None
            ),
            "attrs": sorted(d.attrs.keys()),
            "capabilities": {
                "declared": sorted(a for a in ("pure", "no_alloc", "no_io") if a in d.attrs),
                "inferred_zero_alloc": bool(eff.get("inferred_zero_alloc", True)),
                "inferred_zero_io": bool(eff.get("inferred_zero_io", True)),
                "inferred_zero_entropy": bool(eff.get("inferred_zero_entropy", True)),
                "inferred_pure": bool(eff.get("inferred_pure", True)),
            },
            "allocates": eff.get("alloc_calls", []),
            "io": eff.get("io_calls", []),
            "entropy": eff.get("entropy_calls", []),
            "writes_params": eff.get("write_param_calls", []),
            "extern_calls": eff.get("extern_calls", []),
            "calls": eff.get("direct_calls", []),
            "transitive_calls": eff.get("transitive_calls", []),
            "simd": {
                "vectorized_loops": 0,
                "scalar_loops": 0,
                "total_for_loops": 0,
                "while_loops": 0,
                "max_lanes": 0,
                "isas": [],
                "used_stream_stores": False,
            },
            "loops": [],
            "proofs": list(ck.fn_proofs.get(d.name, [])),
            "c_lines": 0,
            "c_bytes": 0,
        })
    return build_facts_report(
        fn_facts, target=target, compiler_version=compiler_version, source_name=source_name
    )


def generate_with_facts(
    prog: Program,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    strict_types: bool = False,
    source_name: Optional[str] = None,
    compiler_version: str = "2.9.0",
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Check a merged program and return ``(code, manifest, signed_facts_report)``."""
    ck = Checker(prog, strict_types=strict_types)
    ck.check()
    verified = validate_program_certs(
        ck, certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    if target == "wasm":
        c: Codegen = WasmCodegen(prog, ck, bounds_check=bounds_check)
    else:
        c = Codegen(prog, ck, bounds_check=bounds_check, line_directives=line_directives)
    c.certs = verified
    code = c.generate()
    manifest = manifest_entries(prog, ck, c, target=target, certs=verified)
    facts = build_facts_report(
        list(c.fn_facts.values()),
        target=target,
        compiler_version=compiler_version,
        source_name=source_name,
    )
    return code, manifest, facts


def compile_source_with_facts(
    src: str,
    *,
    target: str = "c",
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    strict_types: bool = False,
    compiler_version: str = "2.9.0",
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Compile an XL source string and return ``(code, manifest, signed_facts_report)``."""
    from .ast_nodes import Import
    from .lexer import lex
    from .parser import Parser

    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError(
                "import needs a file to resolve against: compile the file",
                d.line, d.col,
            )
    return generate_with_facts(
        prog,
        target=target,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
        strict_types=strict_types,
        compiler_version=compiler_version,
    )


def compile_wasm_program(
    prog: Program,
    out_wasm: str,
    *,
    clang: str = "clang",
    extra_flags: tuple[str, ...] = (),
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    strict_types: bool = False,
) -> dict[str, Any]:
    """Compile a resolved XL Program (supports imports!) -> freestanding 0-import wasm32 binary."""
    ck = Checker(prog, strict_types=strict_types)
    ck.check()
    verified = validate_program_certs(
        ck, certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    cg = WasmCodegen(prog, ck, bounds_check=bounds_check)
    cg.certs = verified
    c_code = cg.generate()
    manifest = manifest_entries(prog, ck, cg, target="wasm", certs=verified)

    with tempfile.TemporaryDirectory() as tmp:
        c_path = os.path.join(tmp, "module.c")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_code)
        cmd = [
            clang, "--target=wasm32", "-O3", "-msimd128", "-mbulk-memory",
            "-fno-math-errno", "-ffreestanding", "-nostdlib",
            "-Wl,--no-entry", "-Wl,--export-memory",
            *extra_flags, c_path, "-o", out_wasm,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise XLError(f"wasm32 clang failed:\n{r.stderr}")
    with open(out_wasm, "rb") as f:
        info = verify_wasm_zero_imports(f.read(), error_cls=XLError)
    if info["imports"] != 0:
        raise XLError(f"wasm32 binary has {info['imports']} imports (expected 0)")
    info["manifest"] = manifest
    return info
