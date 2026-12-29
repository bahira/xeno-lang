#!/usr/bin/env python3
"""xlc_gpu v2.0 - GPU backends (WGSL / CUDA) for the XL compiler.

Provides:
  - WGSLCodegen: WebGPU compute shaders (@compute @workgroup_size(64)) with
    static & dynamic storage/uniform buffers, structs, scalar helpers,
    monomorphized generics, 1D/2D grid-stride parallelism, and sound reductions.
  - CUDACodegen: extern "C" __global__ CUDA kernels with 1D/2D/outer parallelism,
    non-pow2 & multi-warp reductions, generics, dynamic shapes, CUDA Graphs,
    host launchers, and Algebraic Jewels device helpers.
  - compile_gpu_source: standalone entrypoint & CLI (`xlc-gpu`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional

import xlc
from xlc_core.ir import LoopAnalyzer, _reads_of_excluding_write_targets

WGSL_TYPE = {
    "f32": "f32",
    "i8": "i32", "i16": "i32", "i32": "i32",
    "u8": "u32", "u16": "u32", "u32": "u32",
    "usize": "u32", "bool": "bool", "void": "void",
}

_PURE_BUILTINS = {
    "fabs", "abs", "fmax", "fmin", "sqrt", "exp", "log", "sin", "cos", "tan",
    "tanh", "sinh", "cosh", "asin", "acos", "atan", "atan2", "floor", "ceil",
    "round", "trunc", "pow", "exp_fast", "tanh_fast", "silu_fast", "gelu_fast",
    "sigmoid_fast", "sigmoid", "mish", "mish_fast", "softplus", "softplus_fast",
    "swiglu", "swiglu_fast", "normcdf", "normcdf_fast", "log_fast", "erf_fast",
    "clamp", "select", "spear_fast_silu", "spear_fast_gelu",
    "spear_fast_sigmoid", "spear_fast_tanh", "spear_fast_softplus",
    "spear_fast_mish", "spear_fast_normcdf", "spear_fast_swiglu", "ternlog_u32",
    "b243_pack5", "b243_unpack", "int4_pack2", "int4_lo", "int4_hi",
    "bf16_to_f32", "f32_to_bf16", "dp4a_s8", "dp4a_u8s8", "fitq2_hash_u32",
    "warp_reduce_sum_f32", "warp_reduce_max_f32", "warp_reduce_sum_f64",
    "cert_eval",
    # Algebraic Jewels
    "add_m61", "sub_m61", "mul_m61",
    "freivalds_matmul_m61", "freivalds_matvec_m61",
    "freivalds_bf16_matvec_m61", "freivalds_conv1d_m61", "freivalds_dist2_m61",
    "kulisch92_dot_f64", "kulisch32_dot_f32",
    "welford_mean_f32", "welford_var_f32",
    "valuation_rbf_ucut", "valuation_rbf_keep_f32",
    "hist_logsumexp_u8",
    "up_signsafe", "down_signsafe", "box_dot_ub", "box_abs_lb",
}

_CUDA_JEWELS_EXT_SYMS = (
    "xl_kulisch92_dot_f64",
    "xl_kulisch32_dot_f32",
    "xl_welford_mean_f32",
    "xl_welford_var_f32",
    "xl_hist_logsumexp_u8",
    "xl_freivalds_matmul_m61",
    "xl_freivalds_matmul_m61_ws",
    "xl_freivalds_matvec_m61",
    "xl_freivalds_matvec_m61_ws",
    "xl_freivalds_bf16_matvec_m61",
    "xl_freivalds_bf16_matvec_m61_ws",
    "xl_freivalds_conv1d_m61",
    "xl_freivalds_dist2_m61",
    "xl_freivalds_dist2_m61_ws",
)

_CUDA_JEWELS_EXTENDED: list[str] = [
    "#ifndef XL_CUDA_JEWELS_EXTENDED",
    "#define XL_CUDA_JEWELS_EXTENDED",
    "/* Workspace variants (*_ws) support arbitrary dims with caller-supplied global scratch (returns 1=pass, 0=mismatch, -1=invalid args/insufficient ws).",
    " * Legacy wrappers keep original signatures with stack bound dim <= 512 and return 0 (never -1) when exceeded. */",
    "static __device__ __forceinline__ uint64_t xl_d_splitmix64(uint64_t *st) { uint64_t z = (*st += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }",
    "static __device__ __forceinline__ uint64_t xl_d_rand_m61(uint64_t *rng) { uint64_t v = xl_d_splitmix64(rng) & XL_MERSENNE61; return v == XL_MERSENNE61 ? 0ULL : v; }",
    "static __device__ __forceinline__ uint64_t xl_d_i64_to_m61(int64_t v) { if (v >= 0) return (uint64_t)v % XL_MERSENNE61; uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL; uint64_t r = mag % XL_MERSENNE61; return r == 0ULL ? 0ULL : (XL_MERSENNE61 - r); }",
    "static __device__ __forceinline__ uint64_t xl_d_bf16_dyadic_to_m61(uint16_t bits) { uint64_t sign = (uint64_t)(bits >> 15); int exp = (int)((bits >> 7) & 0xFFu); uint64_t frac = (uint64_t)(bits & 0x7Fu); if (exp == 0xFF) return 0ULL; uint64_t mant = exp ? (128ULL + frac) : frac; if (!mant) return 0ULL; int e = exp ? (exp - 134) : -133; int emod = ((e % 61) + 61) % 61; uint64_t v = xl_mul_m61(mant, 1ULL << (unsigned)emod); return (sign && v != 0ULL) ? (XL_MERSENNE61 - v) : v; }",
    "static __device__ __forceinline__ int xl_freivalds_matmul_m61_ws(const int64_t *mat_c, const int64_t *mat_a, const int64_t *mat_b, size_t m, size_t k, size_t n, uint64_t seed, uint64_t *ws, size_t ws_len) { if (m == 0 || k == 0 || n == 0) return 1; if (!mat_c || !mat_a || !mat_b || !ws || n > ws_len || k > ws_len - n) return -1; uint64_t *r = ws, *u = ws + n; uint64_t rng = seed ? seed : (0x9e3779b97f4a7c15ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)k * 2654435761ULL) ^ ((uint64_t)n * 2246822519ULL)); for (int probe = 0; probe < 2; ++probe) { for (size_t j = 0; j < n; ++j) r[j] = xl_d_rand_m61(&rng); for (size_t t = 0; t < k; ++t) { const int64_t *bt = mat_b + t * n; uint64_t acc = 0ULL; for (size_t j = 0; j < n; ++j) acc = xl_add_m61(acc, xl_mul_m61(xl_d_i64_to_m61(bt[j]), r[j])); u[t] = acc; } for (size_t i = 0; i < m; ++i) { const int64_t *ai = mat_a + i * k; const int64_t *ci = mat_c + i * n; uint64_t lhs = 0ULL, rhs = 0ULL; for (size_t t = 0; t < k; ++t) lhs = xl_add_m61(lhs, xl_mul_m61(xl_d_i64_to_m61(ai[t]), u[t])); for (size_t j = 0; j < n; ++j) rhs = xl_add_m61(rhs, xl_mul_m61(xl_d_i64_to_m61(ci[j]), r[j])); if (lhs != rhs) return 0; } } return 1; }",
    "static __device__ __forceinline__ int xl_freivalds_matmul_m61(const int64_t *mat_c, const int64_t *mat_a, const int64_t *mat_b, size_t m, size_t k, size_t n, uint64_t seed) { if (m == 0 || k == 0 || n == 0) return 1; if (!mat_c || !mat_a || !mat_b || n > 512 || k > 512) return 0; uint64_t ws[1024]; return xl_freivalds_matmul_m61_ws(mat_c, mat_a, mat_b, m, k, n, seed, ws, n + k) == 1 ? 1 : 0; }",
    "static __device__ __forceinline__ int xl_freivalds_matvec_m61_ws(const int64_t *y, const int64_t *mat_a, const int64_t *x, size_t m, size_t n, uint64_t seed, uint64_t *ws, size_t ws_len) { if (m == 0 || n == 0) return 1; if (!y || !mat_a || !x || !ws || ws_len < m) return -1; uint64_t *r = ws; uint64_t rng = seed ? seed : (0x517cc1b727220a95ULL ^ ((uint64_t)m * 1315423911ULL) ^ ((uint64_t)n * 2654435761ULL)); for (int probe = 0; probe < 2; ++probe) { uint64_t ry = 0ULL; for (size_t i = 0; i < m; ++i) { r[i] = xl_d_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], xl_d_i64_to_m61(y[i]))); } uint64_t rAx = 0ULL; for (size_t j = 0; j < n; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < m; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_d_i64_to_m61(mat_a[i * n + j]))); rAx = xl_add_m61(rAx, xl_mul_m61(col, xl_d_i64_to_m61(x[j]))); } if (ry != rAx) return 0; } return 1; }",
    "static __device__ __forceinline__ int xl_freivalds_matvec_m61(const int64_t *y, const int64_t *mat_a, const int64_t *x, size_t m, size_t n, uint64_t seed) { if (m == 0 || n == 0) return 1; if (!y || !mat_a || !x || m > 512) return 0; uint64_t ws[512]; return xl_freivalds_matvec_m61_ws(y, mat_a, x, m, n, seed, ws, m) == 1 ? 1 : 0; }",
    "static __device__ __forceinline__ int xl_freivalds_bf16_matvec_m61_ws(const uint16_t *w_bf16, const uint16_t *x, const uint64_t *y, size_t rows, size_t cols, uint64_t seed, uint64_t *ws, size_t ws_len) { if (rows == 0 || cols == 0) return 1; if (!w_bf16 || !x || !y || !ws || ws_len < rows) return -1; uint64_t *r = ws; uint64_t rng = seed ? seed : (0x728f2f5c31e9a4d7ULL ^ ((uint64_t)rows * 1315423911ULL) ^ ((uint64_t)cols * 2654435761ULL)); for (int probe = 0; probe < 2; ++probe) { uint64_t ry = 0ULL; for (size_t i = 0; i < rows; ++i) { r[i] = xl_d_rand_m61(&rng); ry = xl_add_m61(ry, xl_mul_m61(r[i], y[i] % XL_MERSENNE61)); } uint64_t rWx = 0ULL; for (size_t j = 0; j < cols; ++j) { uint64_t col = 0ULL; for (size_t i = 0; i < rows; ++i) col = xl_add_m61(col, xl_mul_m61(r[i], xl_d_bf16_dyadic_to_m61(w_bf16[i * cols + j]))); rWx = xl_add_m61(rWx, xl_mul_m61(col, xl_d_bf16_dyadic_to_m61(x[j]))); } if (ry != rWx) return 0; } return 1; }",
    "static __device__ __forceinline__ int xl_freivalds_bf16_matvec_m61(const uint16_t *w_bf16, const uint16_t *x, const uint64_t *y, size_t rows, size_t cols, uint64_t seed) { if (rows == 0 || cols == 0) return 1; if (!w_bf16 || !x || !y || rows > 512) return 0; uint64_t ws[512]; return xl_freivalds_bf16_matvec_m61_ws(w_bf16, x, y, rows, cols, seed, ws, rows) == 1 ? 1 : 0; }",
    "static __device__ __forceinline__ int xl_freivalds_conv1d_m61(const int64_t *x, size_t nx, const int64_t *w, size_t nw, const int64_t *y, uint64_t seed) { if (nw == 0) return 1; if (!x || !w || !y || nx < nw) return 0; size_t ny = nx - nw + 1; uint64_t rng = seed ? seed : (0x3c6ef372fe94f82aULL ^ ((uint64_t)nx * 1315423911ULL) ^ ((uint64_t)nw * 2654435761ULL)); for (int probe = 0; probe < 2; ++probe) { uint64_t r = xl_d_rand_m61(&rng); if (!r) r = 1ULL; uint64_t rpow = 1ULL, py = 0ULL; for (size_t t = 0; t < ny; ++t) { py = xl_add_m61(py, xl_mul_m61(xl_d_i64_to_m61(y[t]), rpow)); rpow = xl_mul_m61(rpow, r); } uint64_t r_ny = rpow, s = 0ULL, pxw = 0ULL; for (size_t i = 0; i < nx; ++i) { s = xl_mul_m61(s, r); if (i < nw) s = xl_add_m61(s, xl_d_i64_to_m61(w[i])); if (i >= ny) s = xl_sub_m61(s, xl_mul_m61(xl_d_i64_to_m61(w[i - ny]), r_ny)); pxw = xl_add_m61(pxw, xl_mul_m61(xl_d_i64_to_m61(x[i]), s)); } if (py != pxw) return 0; } return 1; }",
    "static __device__ __forceinline__ int xl_freivalds_dist2_m61_ws(const int64_t *q_mat, const int64_t *k_mat, const int64_t *d_mat, size_t nq, size_t nk, size_t dim, uint64_t seed, uint64_t *ws, size_t ws_len) { if (nq == 0 || nk == 0 || dim == 0) return 1; if (!q_mat || !k_mat || !d_mat || !ws || ws_len < dim) return -1; uint64_t *u = ws; uint64_t rng = seed ? seed : (0xa54ff53a5f1d36f1ULL ^ ((uint64_t)nq * 1315423911ULL) ^ ((uint64_t)nk * 2654435761ULL) ^ ((uint64_t)dim * 2246822519ULL)); for (int probe = 0; probe < 2; ++probe) { uint64_t ps = xl_d_splitmix64(&rng), r1 = ps, sum_r = 0ULL, s_kn = 0ULL; for (size_t d = 0; d < dim; ++d) u[d] = 0ULL; for (size_t j = 0; j < nk; ++j) { uint64_t rj = xl_d_rand_m61(&r1); sum_r = xl_add_m61(sum_r, rj); const int64_t *kj = k_mat + j * dim; uint64_t kn = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t kv = xl_d_i64_to_m61(kj[d]); kn = xl_add_m61(kn, xl_mul_m61(kv, kv)); u[d] = xl_add_m61(u[d], xl_mul_m61(rj, kv)); } s_kn = xl_add_m61(s_kn, xl_mul_m61(rj, kn)); } for (size_t i = 0; i < nq; ++i) { uint64_t r2 = ps; const int64_t *qi = q_mat + i * dim; const int64_t *di = d_mat + i * nk; uint64_t qn = 0ULL, qu = 0ULL; for (size_t d = 0; d < dim; ++d) { uint64_t qv = xl_d_i64_to_m61(qi[d]); qn = xl_add_m61(qn, xl_mul_m61(qv, qv)); qu = xl_add_m61(qu, xl_mul_m61(qv, u[d])); } uint64_t rhs = xl_sub_m61(xl_add_m61(xl_mul_m61(qn, sum_r), s_kn), xl_add_m61(qu, qu)); uint64_t lhs = 0ULL; for (size_t j = 0; j < nk; ++j) lhs = xl_add_m61(lhs, xl_mul_m61(xl_d_i64_to_m61(di[j]), xl_d_rand_m61(&r2))); if (lhs != rhs) return 0; } } return 1; }",
    "static __device__ __forceinline__ int xl_freivalds_dist2_m61(const int64_t *q_mat, const int64_t *k_mat, const int64_t *d_mat, size_t nq, size_t nk, size_t dim, uint64_t seed) { if (nq == 0 || nk == 0 || dim == 0) return 1; if (!q_mat || !k_mat || !d_mat || dim > 512) return 0; uint64_t ws[512]; return xl_freivalds_dist2_m61_ws(q_mat, k_mat, d_mat, nq, nk, dim, seed, ws, dim) == 1 ? 1 : 0; }",
    "#define XL_DK92_LIMBS 92",
    "#define XL_DK92_BIAS 2160",
    "#define XL_DK16_LIMBS 16",
    "#define XL_DK16_BIAS 336",
    "#define XL_DK_MASK48 ((1ULL << 48) - 1ULL)",
    "struct xl_dk92_acc { uint64_t pos[XL_DK92_LIMBS]; uint64_t neg[XL_DK92_LIMBS]; int has_nan, pos_inf, neg_inf; };",
    "struct xl_dk16_acc { uint64_t pos[XL_DK16_LIMBS]; uint64_t neg[XL_DK16_LIMBS]; int has_nan, pos_inf, neg_inf; };",
    "static __device__ __forceinline__ void xl_dk_add_u128(uint64_t *limbs, size_t nl, uint64_t hi, uint64_t lo, int pos) { size_t idx = (size_t)(pos / 48); unsigned off = (unsigned)(pos % 48); uint64_t v0 = lo & XL_DK_MASK48, v1 = (lo >> 48) | ((hi & 0xFFFFFFFFULL) << 16), v2 = hi >> 32, add[4]; if (!off) { add[0] = v0; add[1] = v1; add[2] = v2; add[3] = 0ULL; } else { add[0] = (v0 << off) & XL_DK_MASK48; add[1] = ((v1 << off) | (v0 >> (48u - off))) & XL_DK_MASK48; add[2] = ((v2 << off) | (v1 >> (48u - off))) & XL_DK_MASK48; add[3] = v2 >> (48u - off); } uint64_t carry = 0ULL; for (int j = 0; j < 4 && idx + (size_t)j < nl; ++j) { uint64_t s = limbs[idx + (size_t)j] + add[j] + carry; limbs[idx + (size_t)j] = s & XL_DK_MASK48; carry = s >> 48; } for (size_t j = idx + 4; carry && j < nl; ++j) { uint64_t s = limbs[j] + carry; limbs[j] = s & XL_DK_MASK48; carry = s >> 48; } }",
    "static __device__ __forceinline__ uint32_t xl_dk_bit(const uint64_t *l, int i) { return i < 0 ? 0u : (uint32_t)((l[i / 48] >> (unsigned)(i % 48)) & 1ULL); }",
    "static __device__ __forceinline__ int xl_dk_cmp(const uint64_t *a, const uint64_t *b, size_t n) { for (size_t j = n; j-- > 0; ) if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1; return 0; }",
    "static __device__ __forceinline__ void xl_dk_sub(uint64_t *dst, const uint64_t *a, const uint64_t *b, size_t n) { uint64_t br = 0ULL; for (size_t i = 0; i < n; ++i) { uint64_t bi = b[i] + br; if (a[i] >= bi) { dst[i] = a[i] - bi; br = 0ULL; } else { dst[i] = (a[i] + (1ULL << 48)) - bi; br = 1ULL; } } }",
    "static __device__ __forceinline__ int xl_dk_msb(const uint64_t *m, size_t n) { for (size_t j = n; j-- > 0; ) if (m[j]) { int b = 47; while (b > 0 && !((m[j] >> (unsigned)b) & 1ULL)) --b; return (int)(j * 48) + b; } return -1; }",
    "static __device__ __forceinline__ uint64_t xl_d_bits_f64(double x) {",
    "#if defined(__CUDA_ARCH__)",
    "  return (uint64_t)__double_as_longlong(x);",
    "#else",
    "  uint64_t u; memcpy(&u, &x, 8); return u;",
    "#endif",
    "}",
    "static __device__ __forceinline__ double xl_d_from_bits_f64(uint64_t u) {",
    "#if defined(__CUDA_ARCH__)",
    "  return __longlong_as_double((long long)u);",
    "#else",
    "  double x; memcpy(&x, &u, 8); return x;",
    "#endif",
    "}",
    "static __device__ __forceinline__ double xl_d_add_rn(double a, double b) {",
    "#if defined(__CUDA_ARCH__)",
    "  return __dadd_rn(a, b);",
    "#else",
    "  return a + b;",
    "#endif",
    "}",
    "static __device__ __forceinline__ double xl_d_sub_rn(double a, double b) {",
    "#if defined(__CUDA_ARCH__)",
    "  return __dsub_rn(a, b);",
    "#else",
    "  return a - b;",
    "#endif",
    "}",
    "static __device__ __forceinline__ int xl_dk_sticky(const uint64_t *m, int top) { if (top <= 0) return 0; int full = top / 48, rem = top % 48; for (int i = 0; i < full; ++i) if (m[i]) return 1; if (rem > 0 && (m[full] & ((1ULL << (unsigned)rem) - 1ULL))) return 1; return 0; }",
    "static __device__ __forceinline__ double xl_dk_round_f64(const uint64_t *pos, const uint64_t *neg, size_t nl, int bias) { int cmp = xl_dk_cmp(pos, neg, nl); if (!cmp) return 0.0; uint64_t mag[XL_DK92_LIMBS]; uint64_t sbit = 0ULL; if (cmp > 0) xl_dk_sub(mag, pos, neg, nl); else { xl_dk_sub(mag, neg, pos, nl); sbit = 1ULL << 63; } int msb_bit = xl_dk_msb(mag, nl); if (msb_bit < 0) return 0.0; int exp_val = msb_bit - bias; if (exp_val > 1023) return xl_d_from_bits_f64(0x7FF0000000000000ULL | sbit); if (exp_val >= -1022) { uint64_t mant = 0ULL; for (int k = 0; k < 53; ++k) mant = (mant << 1) | (uint64_t)xl_dk_bit(mag, msb_bit - k); if (xl_dk_bit(mag, msb_bit - 53) && (xl_dk_sticky(mag, msb_bit - 53) || (mant & 1ULL))) ++mant; if (mant == (1ULL << 53)) { mant = 1ULL << 52; if (++exp_val > 1023) return xl_d_from_bits_f64(0x7FF0000000000000ULL | sbit); } return xl_d_from_bits_f64(sbit | ((uint64_t)(exp_val + 1023) << 52) | (mant & 0x000FFFFFFFFFFFFFULL)); } int lsb = bias - 1074; if (msb_bit < lsb - 1) return xl_d_from_bits_f64(sbit); uint64_t frac = 0ULL; for (int i = lsb + 51; i >= lsb; --i) frac = (frac << 1) | (uint64_t)xl_dk_bit(mag, i); if (xl_dk_bit(mag, lsb - 1) && (xl_dk_sticky(mag, lsb - 1) || (frac & 1ULL))) ++frac; return xl_d_from_bits_f64(sbit | frac); }",
    "static __device__ __forceinline__ void xl_dk92_add_prod(xl_dk92_acc *acc, double a, double b) { uint64_t ua = xl_d_bits_f64(a), ub = xl_d_bits_f64(b); uint64_t ea = (ua >> 52) & 0x7FFULL, eb = (ub >> 52) & 0x7FFULL, fa = ua & 0x000FFFFFFFFFFFFFULL, fb = ub & 0x000FFFFFFFFFFFFFULL, sgn = (ua ^ ub) >> 63; int an = (ea == 0x7FFULL && fa), bn = (eb == 0x7FFULL && fb), ai = (ea == 0x7FFULL && !fa), bi = (eb == 0x7FFULL && !fb), az = (!ea && !fa), bz = (!eb && !fb); if (an || bn || (ai && bz) || (bi && az)) { acc->has_nan = 1; return; } if (ai || bi) { if (sgn) acc->neg_inf = 1; else acc->pos_inf = 1; return; } if (az || bz) return; uint64_t ma = ea ? ((1ULL << 52) | fa) : fa, mb = eb ? ((1ULL << 52) | fb) : fb; uint64_t hi = 0ULL, lo = 0ULL; xl_d_mul64_128(ma, mb, &hi, &lo); xl_dk_add_u128(sgn ? acc->neg : acc->pos, XL_DK92_LIMBS, hi, lo, (ea ? ((int)ea - 1075) : -1074) + (eb ? ((int)eb - 1075) : -1074) + XL_DK92_BIAS); }",
    "static __device__ __forceinline__ double xl_kulisch92_dot_f64(const double *a, const double *b, size_t n) { xl_dk92_acc acc; memset(&acc, 0, sizeof acc); for (size_t i = 0; i < n; ++i) xl_dk92_add_prod(&acc, a[i], b[i]); if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return (double)NAN; if (acc.pos_inf) return (double)INFINITY; if (acc.neg_inf) return -(double)INFINITY; return xl_dk_round_f64(acc.pos, acc.neg, XL_DK92_LIMBS, XL_DK92_BIAS); }",
    "static __device__ __forceinline__ float xl_kulisch32_dot_f32(const float *a, const float *b, size_t n) { xl_dk16_acc acc; memset(&acc, 0, sizeof acc); for (size_t i = 0; i < n; ++i) { uint32_t ua = xl_bits_f32(a[i]), ub = xl_bits_f32(b[i]); uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu, fa = ua & 0x007FFFFFu, fb = ub & 0x007FFFFFu, sgn = (ua ^ ub) >> 31; int an = (ea == 0xFFu && fa), bn = (eb == 0xFFu && fb), ai = (ea == 0xFFu && !fa), bi = (eb == 0xFFu && !fb), az = (!ea && !fa), bz = (!eb && !fb); if (an || bn || (ai && bz) || (bi && az)) { acc.has_nan = 1; continue; } if (ai || bi) { if (sgn) acc.neg_inf = 1; else acc.pos_inf = 1; continue; } if (az || bz) continue; uint64_t ma = ea ? ((1ULL << 23) | (uint64_t)fa) : (uint64_t)fa, mb = eb ? ((1ULL << 23) | (uint64_t)fb) : (uint64_t)fb; xl_dk_add_u128(sgn ? acc.neg : acc.pos, XL_DK16_LIMBS, 0ULL, ma * mb, (ea ? ((int)ea - 150) : -149) + (eb ? ((int)eb - 150) : -149) + XL_DK16_BIAS); } if (acc.has_nan || (acc.pos_inf && acc.neg_inf)) return (float)NAN; if (acc.pos_inf) return (float)INFINITY; if (acc.neg_inf) return -(float)INFINITY; int cmp = xl_dk_cmp(acc.pos, acc.neg, XL_DK16_LIMBS); if (!cmp) return 0.0f; uint64_t mag[XL_DK16_LIMBS]; uint32_t sbit = 0u; if (cmp > 0) xl_dk_sub(mag, acc.pos, acc.neg, XL_DK16_LIMBS); else { xl_dk_sub(mag, acc.neg, acc.pos, XL_DK16_LIMBS); sbit = 0x80000000u; } int msb_bit = xl_dk_msb(mag, XL_DK16_LIMBS); if (msb_bit < 0) return 0.0f; int exp_val = msb_bit - XL_DK16_BIAS; if (exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit); if (exp_val >= -126) { uint32_t mant = 0u; for (int k = 0; k < 24; ++k) mant = (mant << 1) | xl_dk_bit(mag, msb_bit - k); if (xl_dk_bit(mag, msb_bit - 24) && (xl_dk_sticky(mag, msb_bit - 24) || (mant & 1u))) ++mant; if (mant == 0x01000000u) { mant = 0x00800000u; if (++exp_val > 127) return xl_from_bits_f32(0x7F800000u | sbit); } return xl_from_bits_f32(sbit | ((uint32_t)(exp_val + 127) << 23) | (mant & 0x007FFFFFu)); } int lsb = XL_DK16_BIAS - 149; if (msb_bit < lsb - 1) return xl_from_bits_f32(sbit); uint32_t frac = 0u; for (int i = lsb + 22; i >= lsb; --i) frac = (frac << 1) | xl_dk_bit(mag, i); if (xl_dk_bit(mag, lsb - 1) && (xl_dk_sticky(mag, lsb - 1) || (frac & 1u))) ++frac; return xl_from_bits_f32(sbit | frac); }",
    "static __device__ __forceinline__ void xl_d_welford_bucket_f32(const float *x, size_t n, double *out_mean, double *out_var) { if (!x || n == 0) { if (out_mean) *out_mean = 0.0; if (out_var) *out_var = 0.0; return; } xl_dk16_acc s1; memset(&s1, 0, sizeof s1); for (size_t i = 0; i < n; ++i) { uint32_t u = xl_bits_f32(x[i]), e = (u >> 23) & 0xFFu, f = u & 0x007FFFFFu, sgn = u >> 31; if (e == 0xFFu) { if (f) s1.has_nan = 1; else if (sgn) s1.neg_inf = 1; else s1.pos_inf = 1; continue; } if (!e && !f) continue; xl_dk_add_u128(sgn ? s1.neg : s1.pos, XL_DK16_LIMBS, 0ULL, e ? ((1ULL << 23) | (uint64_t)f) : (uint64_t)f, (e ? ((int)e - 150) : -149) + XL_DK16_BIAS); } if (s1.has_nan || (s1.pos_inf && s1.neg_inf)) { if (out_mean) *out_mean = (double)NAN; if (out_var) *out_var = (double)NAN; return; } if (s1.pos_inf || s1.neg_inf) { if (out_mean) *out_mean = s1.pos_inf ? (double)INFINITY : -(double)INFINITY; if (out_var) *out_var = (double)NAN; return; } double mean = xl_dk_round_f64(s1.pos, s1.neg, XL_DK16_LIMBS, XL_DK16_BIAS) / (double)n; xl_dk92_acc s2; memset(&s2, 0, sizeof s2); for (size_t i = 0; i < n; ++i) { double a = (double)x[i], b = -mean, dh = xl_d_add_rn(a, b), v = xl_d_sub_rn(dh, a), dl = xl_d_add_rn(xl_d_sub_rn(a, xl_d_sub_rn(dh, v)), xl_d_sub_rn(b, v)); xl_dk92_add_prod(&s2, dh, dh); if (dl != 0.0) { xl_dk92_add_prod(&s2, dh, dl); xl_dk92_add_prod(&s2, dh, dl); xl_dk92_add_prod(&s2, dl, dl); } } double var = xl_dk_round_f64(s2.pos, s2.neg, XL_DK92_LIMBS, XL_DK92_BIAS) / (double)n; if (var < 0.0) var = 0.0; if (out_mean) *out_mean = mean; if (out_var) *out_var = var; }",
    "static __device__ __forceinline__ double xl_welford_mean_f32(const float *x, size_t n) { double m = 0.0; xl_d_welford_bucket_f32(x, n, &m, NULL); return m; }",
    "static __device__ __forceinline__ double xl_welford_var_f32(const float *x, size_t n) { double v = 0.0; xl_d_welford_bucket_f32(x, n, NULL, &v); return v; }",
    "static __device__ __forceinline__ double xl_hist_logsumexp_u8(const uint8_t *codes, size_t n, const float *lut256, double beta) { if (!codes || !lut256 || n == 0) return -(double)INFINITY; uint32_t hist[256]; memset(hist, 0, sizeof hist); for (size_t i = 0; i < n; ++i) hist[codes[i]]++; double m = -(double)INFINITY; int seen = 0; for (int b = 0; b < 256; ++b) { if (!hist[b]) continue; double v = beta * (double)lut256[b]; if (isnan(v)) return (double)NAN; if (!seen || v > m) { m = v; seen = 1; } } if (!seen || isinf(m)) return m; double s = 0.0; for (int b = 0; b < 256; ++b) if (hist[b]) s += (double)hist[b] * exp(beta * (double)lut256[b] - m); return m + log(s); }",
    "#endif",
    "",
]

_WGSL_MISSING_BUILTINS = {
    "erff", "log1pf",
}

WGSL_WG = 64  # @workgroup_size


# --------------------------------------------------------------------------
# Shared parallel-loop analysis
# --------------------------------------------------------------------------

class ParInfo:
    """Classification of one top-level loop."""

    def __init__(
        self,
        kind: str,
        loop: "xlc.For",
        acc: Optional[str] = None,
        op: Optional[str] = None,
        acc_type: Optional["xlc.Type"] = None,
        inner_loop: Optional["xlc.For"] = None,
    ) -> None:
        self.kind = kind          # "elementwise" | "elementwise_2d" | "reduction"
        self.loop = loop
        self.inner_loop = inner_loop
        self.acc = acc            # reduction accumulator name
        self.op = op              # "+", "*", "max", "min"
        self.acc_type = acc_type


def _is_node(v: Any) -> bool:
    return hasattr(v, "__dataclass_fields__")


def _stmts(b) -> list:
    return b.stmts if hasattr(b, "stmts") else b


def _children(n: xlc.Node) -> list[xlc.Node]:
    out = []
    for v in getattr(n, "__dict__", {}).values():
        if _is_node(v):
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if _is_node(x))
    return out


def _names_in(e: Optional[xlc.Node]) -> set[str]:
    if e is None:
        return set()
    out = set()
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, xlc.Ident):
            out.add(n.name)
        stack.extend(_children(n))
    return out


def _expr_key(e: Optional[xlc.Node]) -> str:
    return repr(e)


def _reads_of(node: xlc.Node, name: str) -> list[tuple[Optional[xlc.Node], str]]:
    """(index expression or None, key) for every read of array `name`."""
    out = []
    stack: list[Any] = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, xlc.Index) and isinstance(n.base, xlc.Ident) and n.base.name == name:
            ix = n.indices[0] if len(n.indices) == 1 else None
            out.append((ix, _expr_key(ix)))
            stack.extend(n.indices)
            continue
        if isinstance(n, xlc.Ident) and n.name == name:
            out.append((None, ""))
            continue
        stack.extend(_children(n))
    return out


def _red_expr(op: str, is_float: bool, dialect: str, base: str = "f32") -> str:
    if op == "+":
        return "(_a) + (_b)"
    if op == "*":
        return "(_a) * (_b)"
    if dialect == "wgsl":
        return "max(_a, _b)" if op == "max" else "min(_a, _b)"
    if is_float:
        if base == "f64":
            return "fmax(_a, _b)" if op == "max" else "fmin(_a, _b)"
        return "fmaxf(_a, _b)" if op == "max" else "fminf(_a, _b)"
    return "(_a > _b ? _a : _b)" if op == "max" else "(_a < _b ? _a : _b)"


def _red_ident_for_type(op: str, at: xlc.Type, dialect: str) -> Optional[str]:
    """Identity literal for `+`/`*`; None for idempotent `max`/`min`."""
    is_flt = xlc.is_float(at)
    is_u = at.base in ("u8", "u16", "u32", "u64", "usize")
    if op == "+":
        if is_flt:
            return "0.0" if (dialect == "wgsl" or at.base == "f64") else "0.0f"
        return "0u" if (dialect == "wgsl" and is_u) else "0"
    if op == "*":
        if is_flt:
            return "1.0" if (dialect == "wgsl" or at.base == "f64") else "1.0f"
        return "1u" if (dialect == "wgsl" and is_u) else "1"
    return None


class ParMapper:
    """Mixin: classify top-level loops of an @export kernel using LoopAnalyzer."""

    prog: "xlc.Program"
    ck: "xlc.Checker"

    def _analyzer(self) -> LoopAnalyzer:
        la = getattr(self, "_loop_analyzer", None)
        if la is None or getattr(la, "prog", None) is not self.prog or getattr(la, "ck", None) is not self.ck:
            la = LoopAnalyzer(self.prog, self.ck)
            self._loop_analyzer = la
        return la

    def _user_fn(self, name: str) -> Optional["xlc.Fn"]:
        for d in self.prog.decls:
            if isinstance(d, xlc.Fn) and d.name == name and not d.extern:
                return d
        return None

    def _pos_const_int(self, e: xlc.Node) -> Optional[int]:
        if isinstance(e, xlc.Num) and not xlc.num_is_float(e.raw):
            v = int(e.raw, 0)
            return v if v > 0 else None
        if isinstance(e, xlc.Ident) and e.name in getattr(self, "ck", object()).__dict__.get("consts", {}):
            v = self.ck.consts[e.name]
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return v
        return None

    def _is_loop_invariant_scalar(self, e: xlc.Node, lv: str, mutated: set[str]) -> bool:
        return self._analyzer()._is_loop_invariant_scalar(e, lv, mutated)

    def _is_injective_index(self, ix: xlc.Node, lv: str, mutated: set[str]) -> bool:
        return self._analyzer().is_injective_index(ix, lv, mutated)

    def _fn_writes_params(self, fn: "xlc.Fn", seen: Optional[set[str]] = None) -> bool:
        return self._analyzer().fn_writes_params(fn, seen)

    def _call_is_pure(self, name: str) -> bool:
        return self._analyzer().call_is_pure(name)

    def _has_control_escape(self, body: xlc.Block) -> bool:
        stack: list[Any] = list(_stmts(body))
        while stack:
            n = stack.pop()
            if isinstance(n, (xlc.Return, xlc.Break, xlc.Continue)):
                return True
            if isinstance(n, (xlc.For, xlc.While)):
                continue
            if isinstance(n, xlc.If):
                stack.extend(_stmts(n.then))
                if isinstance(n.otherwise, xlc.If):
                    stack.append(n.otherwise)
                elif n.otherwise is not None:
                    stack.extend(_stmts(n.otherwise))
        return False

    def _acc_used_outside_updates(
        self,
        body: xlc.Block,
        acc: str,
        updates: list[tuple[xlc.Assign, Optional[xlc.If]]],
    ) -> bool:
        """True if reduction accumulator `acc` is referenced outside its reduction updates."""
        upd_assigns = {id(a) for a, _ in updates}
        upd_guards = {id(g) for _, g in updates if g is not None}

        def walk(stmts: Any) -> bool:
            for s in _stmts(stmts):
                if isinstance(s, xlc.Let):
                    if acc in _names_in(s.expr):
                        return True
                elif isinstance(s, xlc.Assign):
                    if id(s) not in upd_assigns:
                        if acc in _names_in(s.target) or acc in _names_in(s.expr):
                            return True
                elif isinstance(s, xlc.If):
                    if id(s) not in upd_guards and acc in _names_in(s.cond):
                        return True
                    if walk(s.then):
                        return True
                    if isinstance(s.otherwise, xlc.If):
                        if walk([s.otherwise]):
                            return True
                    elif s.otherwise is not None and walk(s.otherwise):
                        return True
                elif isinstance(s, xlc.For):
                    if acc in _names_in(s.start) or acc in _names_in(s.end):
                        return True
                    if walk(s.body):
                        return True
                elif isinstance(s, xlc.While):
                    if acc in _names_in(s.cond):
                        return True
                    if walk(s.body):
                        return True
                elif isinstance(s, xlc.ExprStmt):
                    if acc in _names_in(s.expr):
                        return True
                elif isinstance(s, xlc.Return):
                    if acc in _names_in(s.expr):
                        return True
            return False

        return walk(body)

    def _classify_1d_strict(self, loop: "xlc.For", types: dict[str, "xlc.Type"]) -> Optional[ParInfo]:
        lv = loop.var
        local: set[str] = set()
        mutated: set[str] = set()
        acc_updates: dict[str, list[tuple[xlc.Assign, Optional[xlc.If]]]] = {}
        write_nodes: list[tuple[str, Optional[xlc.Node]]] = []
        writes: dict[str, list[str]] = {}
        bad = [False]

        def check_calls(e: Optional[xlc.Node]) -> None:
            if e is None:
                return
            stack = [e]
            while stack:
                n = stack.pop()
                if isinstance(n, xlc.Call) and not self._call_is_pure(n.name):
                    bad[0] = True
                stack.extend(_children(n))

        def visit(s, guard=None):
            if isinstance(s, xlc.Let):
                local.add(s.name)
                check_calls(s.expr)
            elif isinstance(s, xlc.Assign):
                check_calls(s.expr)
                t = s.target
                if isinstance(t, xlc.Ident):
                    mutated.add(t.name)
                    if t.name in local:
                        return
                    acc_updates.setdefault(t.name, []).append((s, guard))
                elif isinstance(t, xlc.Index) and isinstance(t.base, xlc.Ident):
                    check_calls(t)
                    ix = t.indices[0] if len(t.indices) == 1 else None
                    write_nodes.append((t.base.name, ix))
                    writes.setdefault(t.base.name, []).append(_expr_key(ix))
                else:
                    bad[0] = True
            elif isinstance(s, xlc.Return):
                bad[0] = True
            elif isinstance(s, xlc.ExprStmt):
                check_calls(s.expr)
            elif isinstance(s, xlc.Call):
                if not self._call_is_pure(s.name):
                    bad[0] = True
            elif isinstance(s, xlc.If):
                check_calls(s.cond)

        def visit_block(stmts, guard=None):
            for s in _stmts(stmts):
                visit(s, guard)
                if isinstance(s, (xlc.For, xlc.While)):
                    visit_block(s.body)
                elif isinstance(s, xlc.If):
                    then = _stmts(s.then)
                    g = s if (len(then) == 1 and isinstance(then[0], xlc.Assign)) else None
                    visit_block(then, g)
                    if isinstance(s.otherwise, xlc.If):
                        visit_block([s.otherwise])
                    elif s.otherwise:
                        visit_block(s.otherwise)

        visit_block(loop.body)
        if bad[0]:
            return None

        for _, ix in write_nodes:
            if ix is None or not self._is_injective_index(ix, lv, mutated):
                return None

        for name, wkeys in writes.items():
            if len(set(wkeys)) > 1:
                return None
            for ix, key in _reads_of(loop.body, name):
                if ix is None or key not in wkeys:
                    return None

        kparams = getattr(self, "_kernel_params", set())
        if not acc_updates and writes:
            return ParInfo("elementwise", loop)
        if len(acc_updates) == 1:
            acc, updates = next(iter(acc_updates.items()))
            if acc in kparams:
                return None
            op = self._reduction_op(acc, updates)
            if op is None:
                return None
            if self._acc_used_outside_updates(loop.body, acc, updates):
                return None
            if not writes:
                return ParInfo("reduction", loop, acc, op, types.get(acc))
            # Fused store + reduction (e.g. `out[i] = e; s += e`):
            # safe when every written array is injective in `lv` and NOT read in the loop body
            if all(not _reads_of_excluding_write_targets(loop.body, wname) for wname in writes):
                return ParInfo("reduction", loop, acc, op, types.get(acc))
        return None

    def _is_2d_disjoint(self, outer: "xlc.For", inner: "xlc.For", private_arrays: set[str]) -> bool:
        """True if nested `for i { for j { ... } }` can be flattened into 2D grid-stride."""
        if outer.var in _names_in(inner.start) or outer.var in _names_in(inner.end):
            return False
        if self._has_control_escape(outer.body) or self._has_control_escape(inner.body):
            return False
        la = self._analyzer()
        has_outer_dep, outer_writes = la._analyze_loop_deps(outer, private_arrays=private_arrays)
        if has_outer_dep or not outer_writes:
            return False
        # Also verify every non-local write is disjoint in inner.var OR in the pair (outer.var, inner.var)
        has_inner_dep, inner_writes = la._analyze_loop_deps(inner, private_arrays=private_arrays)
        if has_inner_dep or not inner_writes:
            return False
        # Reject writes that depend on inner iteration order via shared mutable scalars outside inner
        for st in _stmts(inner.body):
            if isinstance(st, xlc.Assign) and isinstance(st.target, xlc.Ident):
                if st.target.name in (outer.var, inner.var):
                    return False
        return True

    def classify_loop(
        self,
        loop: "xlc.For",
        types: dict[str, "xlc.Type"],
        private_arrays: Optional[set[str]] = None,
    ) -> Optional[ParInfo]:
        """Return a ParInfo if the loop is provably parallel, else None."""
        priv = private_arrays if private_arrays is not None else getattr(self, "_private_arrays", set())
        # 1. Exact 1D elementwise or reduction (preserves 1D naming contracts)
        if not priv:
            strict = self._classify_1d_strict(loop, types)
            if strict is not None:
                return strict
        # 2. Flattened 2D grid-stride: `for i { for j { ... } }` with disjoint (i, j) writes
        stmts = _stmts(loop.body)
        if len(stmts) == 1 and isinstance(stmts[0], xlc.For):
            inner = stmts[0]
            if self._is_2d_disjoint(loop, inner, priv):
                return ParInfo("elementwise_2d", loop, inner_loop=inner)
        # 3. General outer-parallel loop (multi-D writes, local scratch arrays, disjoint-slice helper calls)
        la = self._analyzer()
        kparams = getattr(self, "_kernel_params", set())
        if la.is_parallel_safe_outer(loop, kparams, private_arrays=priv):
            return ParInfo("elementwise", loop)
        return None

    def _reduction_op(self, acc: str, updates: list[tuple[xlc.Assign, Optional[xlc.If]]]) -> Optional[str]:
        op: Optional[str] = None
        for a, guard in updates:
            if a.op in ("+=", "*="):
                if acc in _names_in(a.expr):
                    return None
                cur = {"+=": "+", "*=": "*"}[a.op]
            elif a.op == "=":
                e = a.expr
                if isinstance(e, xlc.Bin) and e.op in ("+", "*") and (
                        (isinstance(e.left, xlc.Ident) and e.left.name == acc and acc not in _names_in(e.right))
                        or (isinstance(e.right, xlc.Ident) and e.right.name == acc and acc not in _names_in(e.left))):
                    cur = e.op
                elif (isinstance(e, xlc.Call) and e.name in ("max", "fmax", "min", "fmin")
                        and len(e.args) == 2 and (
                            (isinstance(e.args[0], xlc.Ident) and e.args[0].name == acc and acc not in _names_in(e.args[1]))
                            or (isinstance(e.args[1], xlc.Ident) and e.args[1].name == acc and acc not in _names_in(e.args[0]))
                        )):
                    cur = "max" if e.name in ("max", "fmax") else "min"
                elif guard is not None and isinstance(guard.cond, xlc.Bin) and guard.cond.op in (">", "<"):
                    c = guard.cond
                    if acc in _names_in(a.expr):
                        return None
                    if isinstance(c.right, xlc.Ident) and c.right.name == acc and acc not in _names_in(c.left):
                        cur = "max" if c.op == ">" else "min"
                    elif isinstance(c.left, xlc.Ident) and c.left.name == acc and acc not in _names_in(c.right):
                        cur = "max" if c.op == "<" else "min"
                    else:
                        return None
                else:
                    return None
            else:
                return None
            if op is None:
                op = cur
            elif op != cur:
                return None
        return op

    def _is_uniform_expr(self, e: Optional[xlc.Node], uniform_vars: set[str]) -> bool:
        """True iff `e` depends only on uniform scalar/dim params/consts (no array reads/writes/calls)."""
        if e is None:
            return False
        if isinstance(e, (xlc.Num, xlc.BoolLit)):
            return True
        if isinstance(e, xlc.Ident):
            return (
                e.name in uniform_vars
                or e.name in getattr(self.ck, "consts", {})
                or e.name in getattr(self.ck, "genv", {})
            )
        if isinstance(e, xlc.Un):
            return self._is_uniform_expr(e.expr, uniform_vars)
        if isinstance(e, xlc.Bin):
            return self._is_uniform_expr(e.left, uniform_vars) and self._is_uniform_expr(e.right, uniform_vars)
        if isinstance(e, xlc.Cast):
            return self._is_uniform_expr(e.expr, uniform_vars)
        if isinstance(e, xlc.Ternary):
            return (
                self._is_uniform_expr(e.cond, uniform_vars)
                and self._is_uniform_expr(e.a, uniform_vars)
                and self._is_uniform_expr(e.b, uniform_vars)
            )
        if isinstance(e, xlc.Call) and e.name in ("bits_f32", "from_bits_f32"):
            return all(self._is_uniform_expr(a, uniform_vars) for a in e.args)
        return False

    def _is_uniform_early_return_guard(
        self, s: xlc.If, uniform_vars: set[str], cur_env: dict[str, "xlc.Type"]
    ) -> bool:
        """True for uniform top-level early-return guard `if cond_uniform { [par_for...;] return }`."""
        if s.otherwise is not None:
            return False
        if not self._is_uniform_expr(s.cond, uniform_vars):
            return False
        then_stmts = _stmts(s.then)
        if not then_stmts:
            return False
        last = then_stmts[-1]
        if not (isinstance(last, xlc.Return) and last.expr is None):
            return False
        branch_env = dict(cur_env)
        for ts in then_stmts[:-1]:
            if isinstance(ts, xlc.For):
                info = self.classify_loop(ts, branch_env, private_arrays=set())
                if info is None or info.kind not in ("elementwise", "elementwise_2d"):
                    return False
            elif isinstance(ts, xlc.Let):
                t = self.ck.resolve(ts.type_ref) if ts.type_ref is not None else getattr(ts.expr, "ty", None)
                if t is None or t.is_array or t.ptr:
                    return False
                if ts.expr is not None and not self._is_uniform_expr(ts.expr, uniform_vars):
                    return False
                branch_env[ts.name] = t
            else:
                return False
        return True

    def _kernel_plan(self, body, env: dict[str, "xlc.Type"]) -> tuple[bool, str]:
        """(parallelizable, reason) for a whole @export kernel body."""
        self._kernel_params = set(env.keys())
        self._private_arrays: set[str] = set()
        self._private_array_nodes: list[xlc.Let] = []
        stmts = _stmts(body)
        # Single-loop kernels with top-level uninitialized scratch arrays (e.g. attention_f32)
        loops = [s for s in stmts if isinstance(s, xlc.For)]
        lets = [s for s in stmts if isinstance(s, xlc.Let)]
        if len(loops) == 1 and len(lets) + 1 == len(stmts):
            cand_priv: set[str] = set()
            cand_nodes: list[xlc.Let] = []
            for l in lets:
                t = self.ck.resolve(l.type_ref) if l.type_ref is not None else getattr(l.expr, "ty", None)
                if t is not None and t.is_array and l.expr is None:
                    cand_priv.add(l.name)
                    cand_nodes.append(l)
            if cand_priv:
                # Only hoist if single loop is itself parallelizable with those private scratch arrays
                cur_env = dict(env)
                for l in lets:
                    t = self.ck.resolve(l.type_ref) if l.type_ref is not None else getattr(l.expr, "ty", None)
                    if t is not None:
                        cur_env[l.name] = t
                if self.classify_loop(loops[0], cur_env, private_arrays=cand_priv) is not None:
                    self._private_arrays = cand_priv
                    self._private_array_nodes = cand_nodes
                    return True, ""

        saw_reduction = False
        cur_env = dict(env)
        uniform_vars = {n for n, t in env.items() if not t.is_array and not t.ptr}
        for s in stmts:
            if isinstance(s, xlc.For):
                info = self.classify_loop(s, cur_env, private_arrays=set())
                if info is None:
                    return False, f"loop at line {getattr(s, 'line', '?')} cannot be proven parallel"
                if info.kind == "reduction":
                    saw_reduction = True
            elif isinstance(s, xlc.Let):
                t = self.ck.resolve(s.type_ref) if s.type_ref is not None else getattr(s.expr, "ty", None)
                if t is not None:
                    cur_env[s.name] = t
                    if not t.is_array and not t.ptr and (s.expr is None or self._is_uniform_expr(s.expr, uniform_vars)):
                        uniform_vars.add(s.name)
                continue
            elif isinstance(s, xlc.If) and self._is_uniform_early_return_guard(s, uniform_vars, cur_env):
                continue
            elif isinstance(s, xlc.Assign) and saw_reduction and s.op == "=":
                if (isinstance(s.target, xlc.Index) and isinstance(s.target.base, xlc.Ident)
                        and len(s.target.indices) == 1
                        and isinstance(s.target.indices[0], xlc.Num)
                        and not xlc.num_is_float(s.target.indices[0].raw)):
                    continue
                return False, f"top-level {type(s).__name__} is not parallel-safe"
            elif isinstance(s, xlc.ExprStmt):
                if isinstance(s.expr, xlc.Call) and not self._call_is_pure(s.expr.name):
                    return False, "impure call outside a loop"
            else:
                return False, f"top-level {type(s).__name__} is not parallel-safe"
        return True, ""


# --------------------------------------------------------------------------
# WGSL
# --------------------------------------------------------------------------

def _wgsl_dim_expr(d: Any, ren: dict[str, str]) -> str:
    if isinstance(d, int):
        return f"{d}u"
    return f"u32({ren.get(str(d), str(d))})"


def _wgsl_stride_expr(dims: tuple[Any, ...], ren: dict[str, str]) -> str:
    if not dims:
        return "1u"
    if all(isinstance(d, int) for d in dims):
        p = 1
        for d in dims:
            p *= int(d)
        return f"{p}u"
    return "(" + " * ".join(_wgsl_dim_expr(d, ren) for d in dims) + ")"


class WGSLCodegen(ParMapper, xlc.Codegen):
    """Emit WebGPU Shading Language (WGSL) compute shaders for @export kernels."""

    certs: Optional[list[dict[str, Any]]] = None

    def wtype(self, t: xlc.Type) -> str:
        if t.base in WGSL_TYPE:
            return WGSL_TYPE[t.base]
        if t.base in self.ck.structs:
            return t.base
        raise xlc.XLError(f"wgsl target: unsupported type {t.base!r}")

    def _wgsl_struct_ok(self, sd: xlc.StructDecl) -> bool:
        try:
            for _fn, tr in sd.fields:
                ft = self.ck.resolve(tr)
                if ft.base == "f64" or ft.ptr or ft.base == "str" or ft.base.startswith("view"):
                    return False
                self.wtype(ft)
            return True
        except xlc.XLError:
            return False

    def _gen_wgsl_struct(self, sd: xlc.StructDecl) -> list[str]:
        lines = [f"struct {sd.name} {{"]
        for fname, tr in sd.fields:
            ft = self.ck.resolve(tr)
            if ft.is_array:
                if not ft.is_static_shape:
                    raise xlc.XLError(f"wgsl target: dynamic array field {sd.name}.{fname} not supported")
                lines.append(f"  {fname}: array<{self.wtype(ft)}, {ft.flat}>,")
            else:
                lines.append(f"  {fname}: {self.wtype(ft)},")
        lines.append("};")
        return lines

    def _called_user_fns(self, root_fns: list[tuple[xlc.Fn, list[tuple[str, xlc.Type]], xlc.Type]]) -> list[str]:
        needed: list[str] = []
        seen: set[str] = set()
        queue = [fn.body for fn, _, _ in root_fns]
        while queue:
            node = queue.pop()
            if isinstance(node, xlc.Call):
                callee = self._user_fn(node.name)
                if callee is not None and node.name not in seen and "export" not in callee.attrs and not callee.generics:
                    seen.add(node.name)
                    needed.append(node.name)
                    queue.append(callee.body)
            queue.extend(_children(node))
        return needed

    def _wgsl_helper_is_recursive(self, hname: str) -> bool:
        visited: set[str] = set()
        hfn = self._user_fn(hname)
        if hfn is None:
            return False
        stack = [hfn.body]
        while stack:
            node = stack.pop()
            if isinstance(node, xlc.Call):
                if node.name == hname:
                    return True
                callee = self._user_fn(node.name)
                if callee is not None and node.name not in visited:
                    visited.add(node.name)
                    stack.append(callee.body)
            stack.extend(_children(node))
        return False

    def _wgsl_helper_return_info(self, body: xlc.Block) -> tuple[bool, bool, int]:
        """Return (has_any_return, has_loop_return, stmt_count) for helper body."""
        has_ret = [False]
        loop_ret = [False]
        count = [0]

        def walk(stmts: Any, in_loop: bool) -> None:
            for s in _stmts(stmts):
                count[0] += 1
                if isinstance(s, xlc.Return):
                    has_ret[0] = True
                    if in_loop:
                        loop_ret[0] = True
                elif isinstance(s, (xlc.For, xlc.While)):
                    walk(s.body, True)
                elif isinstance(s, xlc.If):
                    walk(s.then, in_loop)
                    if isinstance(s.otherwise, xlc.If):
                        walk([s.otherwise], in_loop)
                    elif s.otherwise is not None:
                        walk(s.otherwise, in_loop)

        walk(body, False)
        return has_ret[0], loop_ret[0], count[0]

    def _can_inline_wgsl_helper(
        self, hfn: xlc.Fn, params: list[tuple[str, xlc.Type]], ret: xlc.Type
    ) -> bool:
        if ret.base != "void":
            return False
        if any(pt.ptr for _, pt in params):
            return False
        if self._wgsl_helper_is_recursive(hfn.name):
            return False
        _, loop_ret, scnt = self._wgsl_helper_return_info(hfn.body)
        if loop_ret or scnt > 128:
            return False
        return True

    def _classify_wgsl_helpers(
        self,
        roots: list[tuple[str, xlc.Fn, list[tuple[str, xlc.Type]], xlc.Type]],
        helper_names: list[str],
    ) -> dict[str, str]:
        """Classify each called helper as 'scalar' | 'local_ptr' | 'inline' | 'unsupported'."""
        modes: dict[str, str] = {}
        for hname in helper_names:
            hfn = self._user_fn(hname)
            if hfn is None:
                continue
            hp, hr = self.ck.fns[hname]
            if any(pt.ptr for _, pt in hp):
                modes[hname] = "unsupported"
            elif any(pt.is_array for _, pt in hp):
                if all((not pt.is_array) or pt.is_static_shape for _, pt in hp):
                    modes[hname] = "local_ptr"
                elif self._can_inline_wgsl_helper(hfn, hp, hr):
                    modes[hname] = "inline"
                else:
                    modes[hname] = "unsupported"
            else:
                modes[hname] = "scalar"

        # Collect all call sites `(caller_name_or_None, is_expr_stmt, call_node, local_let_arrs)`
        call_sites: list[tuple[Optional[str], bool, xlc.Call, dict[str, int]]] = []

        def collect_from(caller_name: Optional[str], body: xlc.Block) -> None:
            def walk_expr(e: Optional[xlc.Node], local_arrs: dict[str, int], stmt_call: Optional[xlc.Call] = None) -> None:
                if e is None:
                    return
                if isinstance(e, xlc.Call):
                    if e.name in modes:
                        call_sites.append((caller_name, e is stmt_call, e, dict(local_arrs)))
                for ch in _children(e):
                    walk_expr(ch, local_arrs)

            def walk_stmts(stmts: Any, local_arrs: dict[str, int]) -> None:
                cur = dict(local_arrs)
                for s in _stmts(stmts):
                    if isinstance(s, xlc.Let):
                        walk_expr(s.expr, cur)
                        t = self.ck.resolve(s.type_ref) if s.type_ref is not None else getattr(s.expr, "ty", None)
                        if t is not None and t.is_array and t.is_static_shape and not t.ptr:
                            cur[s.name] = t.flat
                    elif isinstance(s, xlc.Assign):
                        walk_expr(s.target, cur)
                        walk_expr(s.expr, cur)
                    elif isinstance(s, xlc.ExprStmt):
                        walk_expr(s.expr, cur, stmt_call=s.expr if isinstance(s.expr, xlc.Call) else None)
                    elif isinstance(s, xlc.Return):
                        walk_expr(s.expr, cur)
                    elif isinstance(s, xlc.For):
                        walk_expr(s.start, cur)
                        walk_expr(s.end, cur)
                        walk_stmts(s.body, cur)
                    elif isinstance(s, xlc.While):
                        walk_expr(s.cond, cur)
                        walk_stmts(s.body, cur)
                    elif isinstance(s, xlc.If):
                        walk_expr(s.cond, cur)
                        walk_stmts(s.then, cur)
                        if isinstance(s.otherwise, xlc.If):
                            walk_stmts([s.otherwise], cur)
                        elif s.otherwise is not None:
                            walk_stmts(s.otherwise, cur)

            walk_stmts(body, {})

        for _, rfn, _, _ in roots:
            collect_from(None, rfn.body)
        for hname in helper_names:
            hfn = self._user_fn(hname)
            if hfn is not None:
                collect_from(hname, hfn.body)

        # Fixed-point demotion: local_ptr -> inline -> unsupported
        changed = True
        while changed:
            changed = False
            for hname in helper_names:
                mode = modes.get(hname)
                if mode not in ("local_ptr", "inline"):
                    continue
                hfn = self._user_fn(hname)
                assert hfn is not None
                hp, hr = self.ck.fns[hname]
                sites = [cs for cs in call_sites if cs[2].name == hname]
                if mode == "local_ptr":
                    ok_local = True
                    for caller_name, _is_es, call_node, local_arrs in sites:
                        caller_ptr_arrs: dict[str, int] = {}
                        if caller_name is not None and modes.get(caller_name) == "local_ptr":
                            chp, _ = self.ck.fns[caller_name]
                            caller_ptr_arrs = {
                                pn: pt.flat for pn, pt in chp
                                if pt.is_array and pt.is_static_shape and not pt.ptr
                            }
                        avail = dict(caller_ptr_arrs)
                        avail.update(local_arrs)
                        for (_, pt), arg in zip(hp, call_node.args):
                            if pt.is_array:
                                if not (isinstance(arg, xlc.Ident) and avail.get(arg.name) == pt.flat):
                                    ok_local = False
                                    break
                        if not ok_local:
                            break
                    if not ok_local:
                        modes[hname] = "inline" if self._can_inline_wgsl_helper(hfn, hp, hr) else "unsupported"
                        changed = True
                        continue
                if modes[hname] == "inline":
                    ok_inline = self._can_inline_wgsl_helper(hfn, hp, hr)
                    if ok_inline:
                        for _caller_name, is_es, call_node, _local_arrs in sites:
                            if not is_es:
                                ok_inline = False
                                break
                            for (_, pt), arg in zip(hp, call_node.args):
                                if pt.is_array and not isinstance(arg, (xlc.Ident, xlc.Index)):
                                    ok_inline = False
                                    break
                            if not ok_inline:
                                break
                    if not ok_inline:
                        modes[hname] = "unsupported"
                        changed = True
        return modes

    def _gen_wgsl_helper(
        self,
        fn: xlc.Fn,
        params: list[tuple[str, xlc.Type]],
        ret: xlc.Type,
        allow_local_ptr: bool = False,
    ) -> list[str]:
        param_parts: list[str] = []
        ptr_params: set[str] = set()
        for pn, pt in params:
            if pt.ptr:
                raise xlc.XLError(
                    f"wgsl target: helper {fn.name!r} parameter {pn}: {pt} uses pointer "
                    "(only scalar/struct-value or local static array helpers are supported in WGSL)"
                )
            if pt.is_array:
                if allow_local_ptr and pt.is_static_shape:
                    param_parts.append(f"{pn}: ptr<function, array<{self.wtype(pt)}, {pt.flat}>>")
                    ptr_params.add(pn)
                else:
                    raise xlc.XLError(
                        f"wgsl target: helper {fn.name!r} parameter {pn}: {pt} uses array/pointer "
                        "(only scalar/struct-value, local static array, or inlined void helpers are supported in WGSL)"
                    )
            else:
                param_parts.append(f"{pn}: {self.wtype(pt)}")
        ps = ", ".join(param_parts)
        r_ann = "" if ret.base == "void" else f" -> {self.wtype(ret)}"
        self.lines = []
        self.ind = 0
        self._base_ren = {}
        self._ren = {}
        self._wgsl_ptr_params = ptr_params
        self._wgsl_array_slices = {}
        self._wgsl_inline_return_is_break = False
        self._parallel = False
        self._kernel_saw_red = False
        self._private_arrays = set()
        self._private_array_nodes = []
        self.emit(f"fn xl_{fn.name}({ps}){r_ann} {{")
        self.ind += 1
        self.gen_block(fn.body, {n: t for n, t in params}, top=False)
        self.ind -= 1
        self.emit("}")
        return list(self.lines)

    def _emit_wgsl_inlined_call(self, call: xlc.Call) -> None:
        hfn = self._user_fn(call.name)
        assert hfn is not None
        hp, _ = self.ck.fns[call.name]
        has_ret, _, _ = self._wgsl_helper_return_info(hfn.body)

        old_ren = dict(getattr(self, "_ren", {}))
        old_slices = dict(getattr(self, "_wgsl_array_slices", {}))
        old_ptrs = set(getattr(self, "_wgsl_ptr_params", set()))
        old_ret_brk = getattr(self, "_wgsl_inline_return_is_break", False)

        self.emit("{")
        self.ind += 1
        new_ren: dict[str, str] = {}
        new_slices: dict[str, tuple[str, Optional[str]]] = {}
        for (pname, pt), arg in zip(hp, call.args):
            if pt.is_array:
                if isinstance(arg, xlc.Index):
                    ptr, off = self._wgsl_index_parts(arg)
                    if off != "0u":
                        off_var = self.fresh("_inl_off")
                        self.emit(f"let {off_var}: u32 = {off};")
                        new_slices[pname] = (ptr, off_var)
                    else:
                        new_slices[pname] = (ptr, None)
                elif isinstance(arg, xlc.Ident):
                    if arg.name in old_slices:
                        new_slices[pname] = old_slices[arg.name]
                    elif arg.name in old_ptrs:
                        new_slices[pname] = (f"(*{old_ren.get(arg.name, arg.name)})", None)
                    else:
                        new_slices[pname] = (old_ren.get(arg.name, arg.name), None)
                else:
                    raise xlc.XLError(f"wgsl target: cannot inline array argument to helper {call.name!r}")
            else:
                pvar = self.fresh(f"_inl_{pname}")
                self.emit(f"var {pvar}: {self.wtype(pt)} = {self.expr(arg)};")
                new_ren[pname] = pvar

        self._ren = new_ren
        self._wgsl_array_slices = new_slices
        self._wgsl_ptr_params = set()
        self._wgsl_inline_return_is_break = has_ret
        try:
            if has_ret:
                self.emit("loop {")
                self.ind += 1
                self.gen_block(hfn.body, {n: t for n, t in hp}, top=False)
                self.emit("break;")
                self.ind -= 1
                self.emit("}")
            else:
                self.gen_block(hfn.body, {n: t for n, t in hp}, top=False)
        finally:
            self._ren = old_ren
            self._wgsl_array_slices = old_slices
            self._wgsl_ptr_params = old_ptrs
            self._wgsl_inline_return_is_break = old_ret_brk
        self.ind -= 1
        self.emit("}")

    def _gen_wgsl_kernel(
        self,
        name: str,
        fn: xlc.Fn,
        params: list[tuple[str, xlc.Type]],
        ret: xlc.Type,
    ) -> list[str]:
        if ret.base != "void":
            raise xlc.XLError(f"wgsl target: @export fn {name} must return void")
        k = getattr(self, "_kernel_no", 0)
        self._kernel_no = k + 1
        self._base_ren = {pname: f"{pname}_{k}" for pname, _ in params}
        self._ren = self._base_ren
        self._wgsl_ptr_params = set()
        self._wgsl_array_slices = {}
        self._wgsl_inline_return_is_break = False
        self._kernel_saw_red = False
        binds = []
        for idx, (pname, pt) in enumerate(params):
            gname = self._base_ren[pname]
            if pt.is_array:
                if pt.is_static_shape:
                    binds.append(
                        f"@group(0) @binding({idx}) var<storage, read_write> {gname}: array<{self.wtype(pt)}, {pt.flat}>;"
                    )
                else:
                    binds.append(
                        f"@group(0) @binding({idx}) var<storage, read_write> {gname}: array<{self.wtype(pt)}>;"
                    )
            else:
                binds.append(f"@group(0) @binding({idx}) var<uniform> {gname}: {self.wtype(pt)};")
        self.lines = binds + [""]
        self.ind = 0
        env = {n: t for n, t in params}
        par, reason = self._kernel_plan(fn.body, env)
        self.emit("@compute @workgroup_size(%d)" % WGSL_WG)
        self.emit(
            "fn xl_%s(@builtin(global_invocation_id) _gid: vec3<u32>, "
            "@builtin(local_invocation_id) _lid: vec3<u32>, "
            "@builtin(num_workgroups) _nwg: vec3<u32>) {" % name
        )
        self.ind += 1
        if not par:
            self.emit(f"// single-thread fallback: {reason}")
            self.emit("if (_gid.x > 0u) { return; }")
        self._parallel = par
        self.gen_block(fn.body, env, top=True)
        self.ind -= 1
        self.emit("}")
        return list(self.lines)

    def generate(self) -> str:
        self._wg_globals: list[str] = []
        self._kernel_no = 0
        self._red = 0
        header = [
            "// generated by xlc_gpu v2.0 --target wgsl - do not edit",
            "fn xl_silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -87.0, 88.0))); }",
            "fn xl_gelu(x: f32) -> f32 { let u = 0.7978845608 * (x + 0.044715 * x * x * x); return 0.5 * x * (1.0 + tanh(clamp(u, -15.0, 15.0))); }",
            "fn xl_softplus(x: f32) -> f32 { if (x != x) { return x; } let ax = abs(x); return max(x, 0.0) + log(1.0 + exp(-clamp(ax, 0.0, 88.0))); }",
            "fn xl_mish(x: f32) -> f32 { return x * tanh(xl_softplus(x)); }",
            "fn xl_log_fast(x: f32) -> f32 { if (x != x) { return x; } return log(max(x, 1e-30)); }",
            "fn xl_erf_fast(x: f32) -> f32 { let ax = abs(x); let t = 1.0 / (1.0 + 0.3275911 * ax); let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-min(ax * ax, 88.0)); return select(y, -y, x < 0.0); }",
            "fn xl_normcdf(x: f32) -> f32 { return 0.5 * (1.0 + xl_erf_fast(x * 0.7071067811865476)); }",
            "fn xl_lcg_next(s: u32) -> u32 { return s * 1664525u + 1013904223u; }",
            "fn xl_ternlog_u32(a: u32, b: u32, c: u32, imm8: u32) -> u32 { let na = ~a; let nb = ~b; let nc = ~c; var r = 0u; r |= (na & nb & nc) & (0u - ((imm8 >> 0u) & 1u)); r |= (na & nb & c) & (0u - ((imm8 >> 1u) & 1u)); r |= (na & b & nc) & (0u - ((imm8 >> 2u) & 1u)); r |= (na & b & c) & (0u - ((imm8 >> 3u) & 1u)); r |= (a & nb & nc) & (0u - ((imm8 >> 4u) & 1u)); r |= (a & nb & c) & (0u - ((imm8 >> 5u) & 1u)); r |= (a & b & nc) & (0u - ((imm8 >> 6u) & 1u)); r |= (a & b & c) & (0u - ((imm8 >> 7u) & 1u)); return r; }",
            "fn xl_spear_fast_silu(x: f32) -> f32 { return 1.016356 * max(0.0, x) - 0.1584898; }",
            "fn xl_spear_fast_gelu(x: f32) -> f32 { return 1.0107188 * max(0.0, x) - 0.0576841; }",
            "fn xl_spear_fast_sigmoid(x: f32) -> f32 { return 0.619014 * x / (1.369594 + abs(x)) + 0.5; }",
            "fn xl_spear_fast_tanh(x: f32) -> f32 { return 1.0070474 * clamp(x, -0.808092, 1.0) - 0.0675871; }",
            "fn xl_spear_fast_softplus(x: f32) -> f32 { return 0.940496 * max(0.0, x) + 0.2599381; }",
            "fn xl_spear_fast_mish(x: f32) -> f32 { return 1.0300377 * max(0.0, x) - 0.1372095; }",
            "fn xl_spear_fast_normcdf(x: f32) -> f32 { return 0.598605 * x / (0.745251 + abs(x)) + 0.5; }",
            "fn xl_b243_pack5(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32) -> u32 { let d0 = clamp(t0 + 1, 0, 2); let d1 = clamp(t1 + 1, 0, 2); let d2 = clamp(t2 + 1, 0, 2); let d3 = clamp(t3 + 1, 0, 2); let d4 = clamp(t4 + 1, 0, 2); return u32(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4)))); }",
            "fn xl_b243_unpack(b: u32, idx: u32) -> i32 { var p = 1u; if (idx == 1u) { p = 3u; } else if (idx == 2u) { p = 9u; } else if (idx == 3u) { p = 27u; } else if (idx == 4u) { p = 81u; } else if (idx >= 5u) { return 0; } return i32((b / p) % 3u) - 1; }",
            "fn xl_int4_pack2(lo: i32, hi: i32) -> u32 { return (u32(lo) & 0xFu) | ((u32(hi) & 0xFu) << 4u); }",
            "fn xl_int4_lo(b: u32) -> i32 { let v = i32(b & 0xFu); return select(v, v - 16, v >= 8); }",
            "fn xl_int4_hi(b: u32) -> i32 { let v = i32((b >> 4u) & 0xFu); return select(v, v - 16, v >= 8); }",
            "fn xl_bf16_to_f32(bits: u32) -> f32 { return bitcast<f32>(bits << 16u); }",
            "fn xl_f32_to_bf16(x: f32) -> u32 { let u = bitcast<u32>(x); if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) { return (u >> 16u) | 0x0040u; } return (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u; }",
            "fn xl_dp4a_s8(a: u32, b: u32, acc: i32) -> i32 { var s = acc; for (var k: u32 = 0u; k < 4u; k = k + 1u) { let sh = k * 8u; let ba = i32((a >> sh) & 0xFFu); let bb = i32((b >> sh) & 0xFFu); let sa = select(ba, ba - 256, ba >= 128); let sb = select(bb, bb - 256, bb >= 128); s = s + sa * sb; } return s; }",
            "fn xl_dp4a_u8s8(a: u32, b: u32, acc: i32) -> i32 { var s = acc; for (var k: u32 = 0u; k < 4u; k = k + 1u) { let sh = k * 8u; let ua = i32((a >> sh) & 0xFFu); let bb = i32((b >> sh) & 0xFFu); let sb = select(bb, bb - 256, bb >= 128); s = s + ua * sb; } return s; }",
            "fn xl_fitq2_hash_u32(st: u32, lane: u32) -> u32 { let ph = lane & 3u; var k = 0xA4B0A0D3u; if ((lane & 4u) == 0u) { if (ph == 1u) { k = 0x56A38BFBu; } else if (ph == 2u) { k = 0x67BC822Du; } else if (ph == 3u) { k = 0xED744423u; } } else { k = 0xCA260199u; if (ph == 1u) { k = 0xE0A3BAE7u; } else if (ph == 2u) { k = 0x30541CA5u; } else if (ph == 3u) { k = 0x6764AA37u; } } return st * k; }",
            "fn xl_valuation_rbf_ucut(tau: f32) -> u32 { if (!(tau > 0.0)) { return 0x7F800000u; } if (tau >= 1.0) { return 0u; } let xt = sqrt(-log(tau)); let u = bitcast<u32>(xt) & 0x7FFFFFFFu; return select(u, u + 2u, u < 0x7F7FFFFEu); }",
            "fn xl_valuation_rbf_keep_f32(x: f32, u_cut: u32) -> i32 { let u = bitcast<u32>(x) & 0x7FFFFFFFu; return select(0, 1, u <= u_cut || u > 0x7F800000u); }",
            "fn xl_up_signsafe(x: f32, eta_rel: f32, delta_abs: f32) -> f32 { return x + abs(x) * eta_rel + delta_abs; }",
            "fn xl_down_signsafe(x: f32, eta_rel: f32, delta_abs: f32) -> f32 { return x - abs(x) * eta_rel - delta_abs; }",
            "",
        ]
        if self.certs:
            header.append(xlc.emit_cert_wgsl(self.certs))

        structs: list[str] = []
        for d in self.prog.decls:
            if isinstance(d, xlc.StructDecl) and self._wgsl_struct_ok(d):
                structs.extend(self._gen_wgsl_struct(d))
                structs.append("")

        skip_nv = getattr(self, "skip_non_void", False)
        skipped_notes: list[str] = []
        specs = self.specializations()
        roots: list[tuple[str, xlc.Fn, list[tuple[str, xlc.Type]], xlc.Type]] = []
        for d in self.prog.decls:
            if isinstance(d, xlc.Fn) and not d.extern and not d.generics and "export" in d.attrs:
                params, ret = self.ck.fns[d.name]
                if skip_nv and ret.base != "void":
                    skipped_notes.append(f"// skipped non-void @export fn {d.name} -> {ret}")
                    continue
                roots.append((d.name, d, params, ret))
        for fn, binds, sname, _p, _r in specs:
            if "export" in fn.attrs:
                params, ret = self.ck.recheck_instance(fn, binds)
                if skip_nv and ret.base != "void":
                    skipped_notes.append(f"// skipped non-void @export fn {sname} -> {ret}")
                    continue
                roots.append((sname, fn, params, ret))
        if not roots:
            raise xlc.XLError("wgsl target: requires at least one @export fn")

        helper_names = self._called_user_fns([(fn, p, r) for _, fn, p, r in roots])
        helper_modes = self._classify_wgsl_helpers(roots, helper_names)
        self._wgsl_helpers = {h for h, m in helper_modes.items() if m in ("scalar", "local_ptr")}
        self._wgsl_local_ptr_helpers = {h for h, m in helper_modes.items() if m == "local_ptr"}
        self._wgsl_inlined_helpers = {h for h, m in helper_modes.items() if m == "inline"}
        helpers: list[str] = []
        for hname in helper_names:
            hfn = self._user_fn(hname)
            if hfn is not None:
                mode = helper_modes.get(hname, "scalar")
                if mode == "inline":
                    continue
                hp, hr = self.ck.fns[hname]
                helpers.extend(self._gen_wgsl_helper(hfn, hp, hr, allow_local_ptr=(mode == "local_ptr")))
                helpers.append("")

        fns: list[str] = []
        for name, fn, params, ret in roots:
            # Handle generic specialization bindings cleanly in gen_block/expr
            binds_for_spec = None
            for sfn, sb, sname, _, _ in specs:
                if sname == name:
                    binds_for_spec = sb
                    break
            old_genv = dict(self.ck.genv)
            if binds_for_spec is not None:
                self.ck.genv = dict(binds_for_spec)
            try:
                fns.extend(self._gen_wgsl_kernel(name, fn, params, ret))
                fns.append("")
            finally:
                self.ck.genv = old_genv
        return "\n".join(header + skipped_notes + structs + self._wg_globals + helpers + fns) + "\n"

    # -- statement emission with parallel mapping --------------------------

    def gen_stmt(self, s: xlc.Node, env: dict[str, xlc.Type]) -> None:
        if isinstance(s, xlc.Let) and getattr(self, "_top_level", False) and s.name in getattr(self, "_private_arrays", set()):
            return
        if isinstance(s, xlc.For) and getattr(self, "_top_level", False) and getattr(self, "_parallel", False):
            info = self.classify_loop(s, env)
            if info is not None:
                self._emit_parallel_for(info, env)
                return
        if isinstance(s, xlc.Let):
            t = self.ck.resolve(s.type_ref) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t
            if t.is_array:
                if isinstance(s.expr, xlc.ArrayLit):
                    vals = ", ".join(self.expr(el) for el in s.expr.elems)
                    self.emit(
                        f"var {s.name}: array<{self.wtype(t)}, {t.flat}> = array<{self.wtype(t)}, {t.flat}>({vals});"
                    )
                else:
                    self.emit(f"var {s.name}: array<{self.wtype(t)}, {t.flat}>;")
                    if s.expr is not None and not self.is_zero(s.expr):
                        k = self.fresh("_i")
                        if getattr(s.expr, "ty", None) is not None and s.expr.ty.is_array:
                            if isinstance(s.expr, xlc.Index):
                                ptr, base_off = self._wgsl_index_parts(s.expr)
                                src_elem = f"{ptr}[{k}]" if base_off == "0u" else f"{ptr}[({base_off}) + {k}]"
                            elif isinstance(s.expr, xlc.Ident) and s.expr.name in getattr(self, "_wgsl_array_slices", {}):
                                ptr, base_off = self._wgsl_array_slices[s.expr.name]
                                src_elem = f"{ptr}[{k}]" if base_off is None else f"{ptr}[({base_off}) + {k}]"
                            elif isinstance(s.expr, xlc.Ident) and s.expr.name in getattr(self, "_wgsl_ptr_params", set()):
                                src_elem = f"(*{self.expr(s.expr)})[{k}]"
                            else:
                                src_elem = f"{self.expr(s.expr)}[{k}]"
                            self.emit(
                                f"for (var {k}: u32 = 0u; {k} < {t.flat}u; {k} = {k} + 1u) {{ {s.name}[{k}] = {src_elem}; }}"
                            )
                        else:
                            val = self.expr(s.expr)
                            self.emit(
                                f"for (var {k}: u32 = 0u; {k} < {t.flat}u; {k} = {k} + 1u) {{ {s.name}[{k}] = {val}; }}"
                            )
            else:
                init = (
                    self.expr(s.expr)
                    if s.expr is not None
                    else ("false" if t.base == "bool" else ("0.0" if xlc.is_float(t) else "0"))
                )
                self.emit(f"var {s.name}: {self.wtype(t)} = {init};")
            return
        if isinstance(s, xlc.Assign):
            if (getattr(self, "_top_level", False) and getattr(self, "_parallel", False)
                    and getattr(self, "_kernel_saw_red", False) and isinstance(s.target, xlc.Index)):
                self.emit(f"if (_gid.x == 0u) {{ {self.expr(s.target)} {s.op} {self.expr(s.expr)}; }}")
                return
            self.emit(f"{self.expr(s.target)} {s.op} {self.expr(s.expr)};")
            return
        if isinstance(s, xlc.For):
            v = s.var
            end = self.fresh("_end")
            self.emit(f"let {end}: u32 = u32({self.expr(s.end)});")
            self.emit(f"for (var {v}: u32 = u32({self.expr(s.start)}); {v} < {end}; {v} = {v} + 1u) {{")
            self.ind += 1
            inner = dict(env)
            inner[v] = xlc.Type("usize")
            self.gen_block(s.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, xlc.While):
            self.emit(f"while ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.body, dict(env))
            self.ind -= 1
            self.emit("}")
            return
        if isinstance(s, xlc.If):
            keep_top = (
                getattr(self, "_top_level", False)
                and getattr(self, "_parallel", False)
                and s.otherwise is None
            )
            self.emit(f"if ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.then, dict(env), top=keep_top)
            self.ind -= 1
            if s.otherwise is not None:
                self.emit("} else {")
                if isinstance(s.otherwise, xlc.If):
                    self.ind += 1
                    self.gen_stmt(s.otherwise, env)
                    self.ind -= 1
                else:
                    self.gen_block(s.otherwise, dict(env))
            self.emit("}")
            return
        if isinstance(s, xlc.Return):
            if getattr(self, "_wgsl_inline_return_is_break", False):
                self.emit("break;")
                return
            self.emit("return" + (f" {self.expr(s.expr)}" if s.expr else "") + ";")
            return
        if isinstance(s, xlc.Break):
            self.emit("break;")
            return
        if isinstance(s, xlc.Continue):
            self.emit("continue;")
            return
        if isinstance(s, xlc.ExprStmt):
            if isinstance(s.expr, xlc.Call) and s.expr.name in getattr(self, "_wgsl_inlined_helpers", set()):
                self._emit_wgsl_inlined_call(s.expr)
                return
            self.emit(f"{self.expr(s.expr)};")
            return
        raise xlc.XLError(f"wgsl target: unhandled {type(s).__name__}")

    def gen_block(self, b, env, top=False):
        prev = getattr(self, "_top_level", False)
        self._top_level = top
        try:
            return super().gen_block(b, env)
        finally:
            self._top_level = prev

    def _emit_hoisted_priv_wgsl(self, env: dict[str, xlc.Type]) -> None:
        for l in getattr(self, "_private_array_nodes", []):
            t = self.ck.resolve(l.type_ref) if l.type_ref is not None else l.expr.ty  # type: ignore[union-attr]
            env[l.name] = t
            self.emit(f"var {l.name}: array<{self.wtype(t)}, {t.flat}>;")

    def _emit_parallel_for(self, info: ParInfo, env: dict[str, xlc.Type]) -> None:
        loop = info.loop
        stride = f"{WGSL_WG}u * _nwg.x"
        if info.kind == "elementwise_2d" and info.inner_loop is not None:
            inner_l = info.inner_loop
            s0 = self.fresh("_s0")
            e0 = self.fresh("_e0")
            s1 = self.fresh("_s1")
            e1 = self.fresh("_e1")
            nr = self.fresh("_nr")
            nc = self.fresh("_nc")
            tot = self.fresh("_tot")
            g = self.fresh("_g2d")
            self.emit(f"let {s0}: u32 = u32({self.expr(loop.start)});")
            self.emit(f"let {e0}: u32 = u32({self.expr(loop.end)});")
            self.emit(f"let {s1}: u32 = u32({self.expr(inner_l.start)});")
            self.emit(f"let {e1}: u32 = u32({self.expr(inner_l.end)});")
            self.emit(f"if ({e0} > {s0} && {e1} > {s1}) {{")
            self.ind += 1
            self.emit(f"let {nr}: u32 = {e0} - {s0};")
            self.emit(f"let {nc}: u32 = {e1} - {s1};")
            self.emit(f"if ({nc} > 0u && {nr} <= 0xFFFFFFFFu / {nc}) {{")
            self.ind += 1
            self.emit(f"let {tot}: u32 = {nr} * {nc};")
            self.emit(f"for (var {g}: u32 = _gid.x; {g} < {tot}; {g} = {g} + {stride}) {{")
            self.ind += 1
            self.emit(f"let {loop.var}: u32 = {s0} + {g} / {nc};")
            self.emit(f"let {inner_l.var}: u32 = {s1} + {g} % {nc};")
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            inner[inner_l.var] = xlc.Type("usize")
            self._emit_hoisted_priv_wgsl(inner)
            self.gen_block(inner_l.body, inner)
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            return
        n = self.fresh("_n")
        self.emit(f"let {n}: u32 = u32({self.expr(loop.end)});")
        start = self.expr(loop.start)
        if info.kind == "elementwise":
            self.emit(
                f"for (var {loop.var}: u32 = u32({start}) + _gid.x; {loop.var} < {n}; "
                f"{loop.var} = {loop.var} + {stride}) {{"
            )
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            self._emit_hoisted_priv_wgsl(inner)
            self.gen_block(loop.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        # reduction: per-thread partial, workgroup tree, broadcast
        k = self._red
        self._red += 1
        self._kernel_saw_red = True
        acc = info.acc
        at = info.acc_type or xlc.Type("f32")
        ct = self.wtype(at)
        self.emit("// reduction spans the workgroup: dispatch exactly one workgroup")
        self._wg_globals.insert(0, f"var<workgroup> _xl_red{k}: array<{ct}, {WGSL_WG}>;")
        ident = _red_ident_for_type(info.op, at, "wgsl")
        if ident is not None:
            self.emit(f"var _acc{k}: {ct} = select({ident}, {acc}, _lid.x == 0u);")
        else:
            self.emit(f"var _acc{k}: {ct} = {acc};")
        self.emit(
            f"for (var {loop.var}: u32 = u32({start}) + _gid.x; {loop.var} < {n}; "
            f"{loop.var} = {loop.var} + {stride}) {{"
        )
        self.ind += 1
        inner = dict(env)
        inner[loop.var] = xlc.Type("usize")
        self._ren = dict(self._base_ren, **{acc: f"_acc{k}"})
        self.gen_block(loop.body, inner)
        self._ren = self._base_ren
        self.ind -= 1
        self.emit("}")
        self.emit(f"_xl_red{k}[_lid.x] = _acc{k};")
        self.emit("workgroupBarrier();")
        self.emit(f"for (var _s: u32 = {WGSL_WG}u >> 1u; _s > 0u; _s = _s >> 1u) {{")
        self.ind += 1
        self.emit("if (_lid.x < _s) {")
        self.ind += 1
        expr = _red_expr(info.op, xlc.is_float(at), "wgsl")
        self.emit(
            f"_xl_red{k}[_lid.x] = {expr};"
            .replace("_a", f"_xl_red{k}[_lid.x]").replace("_b", f"_xl_red{k}[_lid.x + _s]")
        )
        self.ind -= 1
        self.emit("}")
        self.emit("workgroupBarrier();")
        self.ind -= 1
        self.emit("}")
        self.emit(f"{acc} = _xl_red{k}[0];")
        self.emit("workgroupBarrier();")

    # -- expression emission ----------------------------------------------

    def _wgsl_index_parts(self, e: xlc.Index) -> tuple[str, str]:
        base_ty = e.base.ty
        assert base_ty is not None
        ren = getattr(self, "_ren", {})
        base_off: Optional[str] = None
        if isinstance(e.base, xlc.Ident):
            slices = getattr(self, "_wgsl_array_slices", {})
            if e.base.name in slices:
                ptr, base_off = slices[e.base.name]
            else:
                ptr = ren.get(e.base.name, e.base.name)
                if e.base.name in getattr(self, "_wgsl_ptr_params", set()):
                    ptr = f"(*{ptr})"
        elif isinstance(e.base, xlc.Index):
            ptr, base_off = self._wgsl_index_parts(e.base)
        else:
            ptr = self.expr(e.base)
        terms = []
        for k, ix in enumerate(e.indices):
            stride = _wgsl_stride_expr(base_ty.dims[k + 1:], ren)
            idx = self.expr(ix)
            if isinstance(ix, xlc.Num):
                if not (ix.ty and ix.ty.base in ("u8", "u16", "u32", "u64", "usize")):
                    idx = f"{int(ix.raw, 0)}u"
            elif isinstance(ix, xlc.Ident) and ix.name in getattr(self, "_wgsl_u32_vars", set()):
                pass
            elif ix.ty and ix.ty.base == "usize":
                pass
            else:
                idx = f"u32({idx})"
            terms.append(idx if stride == "1u" else f"({idx}) * {stride}")
        off = " + ".join(terms) if terms else "0u"
        if base_off is not None:
            off = base_off if off == "0u" else f"({base_off}) + ({off})"
        return ptr, off

    def expr(self, e: xlc.Node) -> str:
        if isinstance(e, xlc.Num):
            if xlc.num_is_float(e.raw):
                return f"f32({e.raw})"
            return (
                f"{int(e.raw, 0)}u"
                if (e.ty and e.ty.base in ("u8", "u16", "u32", "u64", "usize"))
                else str(int(e.raw, 0))
            )
        if isinstance(e, xlc.BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, xlc.Ident):
            name = getattr(self, "_ren", {}).get(e.name, e.name)
            if name != e.name:
                return name
            if e.name in self.ck.genv:
                return f"{self.ck.genv[e.name]}u"
            if e.name in self.ck.consts:
                v = self.ck.consts[e.name]
                if isinstance(v, bool):
                    return "true" if v else "false"
                if isinstance(v, float):
                    return f"f32({v})"
                ct = self.ck.const_types.get(e.name, xlc.Type("usize"))
                return f"{v}u" if ct.base in ("u8", "u16", "u32", "u64", "usize") else str(v)
            return e.name
        if isinstance(e, xlc.Field):
            return f"{self.expr(e.base)}.{e.name}"
        if isinstance(e, xlc.Cast):
            t = self.ck.resolve(e.type)
            return f"{self.wtype(t)}({self.expr(e.expr)})"
        if isinstance(e, xlc.Un):
            return f"({e.op}{self.expr(e.expr)})"
        if isinstance(e, xlc.Bin):
            return f"({self.expr(e.left)} {e.op} {self.expr(e.right)})"
        if isinstance(e, xlc.Ternary):
            return f"select({self.expr(e.b)}, {self.expr(e.a)}, {self.expr(e.cond)})"
        if isinstance(e, xlc.Index):
            ptr, off = self._wgsl_index_parts(e)
            return f"{ptr}[{off}]"
        if isinstance(e, xlc.Call):
            n = e.name
            if n == "cert_eval":
                if e.args[1].ty is not None and e.args[1].ty.base == "f64":
                    raise xlc.XLError("wgsl target: cert_eval does not support f64")
                sym = xlc.safe_cert_symbol(e.args[0].value)
                return f"xl_cert_eval_{sym}_f32(f32({self.expr(e.args[1])}))"
            if n in (
                "add_m61", "sub_m61", "mul_m61",
                "freivalds_matmul_m61", "freivalds_matvec_m61",
                "freivalds_bf16_matvec_m61", "freivalds_conv1d_m61", "freivalds_dist2_m61",
            ):
                raise xlc.XLError(f"wgsl target: 64-bit Mersenne-61 op {n!r} requires u64 (not supported in WGSL)")
            args = [self.expr(a) for a in e.args]
            if n in ("fabs", "abs"):
                return f"abs({args[0]})"
            if n == "fmax":
                return f"max({args[0]}, {args[1]})"
            if n == "fmin":
                return f"min({args[0]}, {args[1]})"
            if n == "exp_fast":
                return f"exp(clamp({args[0]}, -87.0, 88.0))"
            if n == "tanh_fast":
                return f"tanh(clamp({args[0]}, -15.0, 15.0))"
            if n == "silu_fast":
                return f"xl_silu({args[0]})"
            if n == "gelu_fast":
                return f"xl_gelu({args[0]})"
            if n in ("sigmoid_fast", "sigmoid"):
                return f"(1.0 / (1.0 + exp(-({args[0]}))))"
            if n in ("mish", "mish_fast"):
                return f"xl_mish({args[0]})"
            if n in ("swiglu", "swiglu_fast"):
                return f"(({args[1]}) * xl_silu({args[0]}))"
            if n == "spear_fast_swiglu":
                return f"(({args[1]}) * (1.020356 * max(0.0, {args[0]}) - 0.198136))"
            if n in ("spear_fast_silu", "spear_fast_gelu", "spear_fast_sigmoid", "spear_fast_tanh", "spear_fast_softplus", "spear_fast_mish", "spear_fast_normcdf"):
                return f"xl_{n}({args[0]})"
            if n == "select":
                return f"select({args[2]}, {args[1]}, {args[0]})"
            if n == "ternlog_u32":
                return f"xl_ternlog_u32(u32({args[0]}), u32({args[1]}), u32({args[2]}), u32({args[3]}))"
            if n == "b243_pack5":
                return f"xl_b243_pack5(i32({args[0]}), i32({args[1]}), i32({args[2]}), i32({args[3]}), i32({args[4]}))"
            if n == "b243_unpack":
                return f"xl_b243_unpack(u32({args[0]}), u32({args[1]}))"
            if n == "int4_pack2":
                return f"xl_int4_pack2(i32({args[0]}), i32({args[1]}))"
            if n in ("int4_lo", "int4_hi"):
                return f"xl_{n}(u32({args[0]}))"
            if n == "bf16_to_f32":
                return f"xl_bf16_to_f32(u32({args[0]}))"
            if n == "f32_to_bf16":
                return f"xl_f32_to_bf16(f32({args[0]}))"
            if n in ("dp4a_s8", "dp4a_u8s8"):
                return f"xl_{n}(u32({args[0]}), u32({args[1]}), i32({args[2]}))"
            if n == "fitq2_hash_u32":
                return f"xl_fitq2_hash_u32(u32({args[0]}), u32({args[1]}))"
            if n == "valuation_rbf_ucut":
                return f"xl_valuation_rbf_ucut(f32({args[0]}))"
            if n == "valuation_rbf_keep_f32":
                return f"xl_valuation_rbf_keep_f32(f32({args[0]}), u32({args[1]}))"
            if n in ("up_signsafe", "down_signsafe"):
                return f"xl_{n}(f32({args[0]}), f32({args[1]}), f32({args[2]}))"
            if n == "bits_f32":
                return f"bitcast<u32>(f32({args[0]}))"
            if n == "from_bits_f32":
                return f"bitcast<f32>(u32({args[0]}))"
            if n == "popcount":
                return f"countOneBits(u32({args[0]}))"
            if n == "lcg_next":
                return f"xl_lcg_next(u32({args[0]}))"
            if n in ("softplus", "softplus_fast"):
                return f"xl_softplus(f32({args[0]}))"
            if n == "log_fast":
                return f"xl_log_fast(f32({args[0]}))"
            if n == "erf_fast":
                return f"xl_erf_fast(f32({args[0]}))"
            if n in ("normcdf", "normcdf_fast"):
                return f"xl_normcdf(f32({args[0]}))"
            if n in ("warp_reduce_sum_f32", "warp_reduce_max_f32", "warp_reduce_sum_f64"):
                raise xlc.XLError(f"wgsl target: {n!r} requires subgroup/warp shuffle (not supported in WGSL)")
            if n in _WGSL_MISSING_BUILTINS:
                raise xlc.XLError(f"wgsl target: builtin {n!r} is not implemented for WGSL")
            if n in getattr(self, "_wgsl_helpers", set()):
                if n in getattr(self, "_wgsl_local_ptr_helpers", set()):
                    hp, _ = self.ck.fns[n]
                    ptr_params = getattr(self, "_wgsl_ptr_params", set())
                    call_args: list[str] = []
                    for (_pn, pt), arg_node, arg_str in zip(hp, e.args, args):
                        if pt.is_array:
                            if isinstance(arg_node, xlc.Ident) and arg_node.name in ptr_params:
                                call_args.append(arg_str)
                            else:
                                call_args.append(f"&{arg_str}")
                        else:
                            call_args.append(arg_str)
                    return f"xl_{n}({', '.join(call_args)})"
                return f"xl_{n}({', '.join(args)})"
            if self._user_fn(n) is not None:
                raise xlc.XLError(f"wgsl target: call to non-@export helper {n!r} is not supported (helpers are not emitted)")
            return f"{n}({', '.join(args)})"
        raise xlc.XLError(f"wgsl target: unhandled expr {type(e).__name__}")


# --------------------------------------------------------------------------
# CUDA
# --------------------------------------------------------------------------

class CUDACodegen(ParMapper, xlc.Codegen):
    """Emit CUDA __global__ kernels for @export functions."""

    host = False        # --host: also emit the host launchers (allocate, launch, copy back)
    cuda_graph = False  # --cuda-graph: emit CUDA Graphs capture/replay wrappers

    def param_decl(self, name: str, t: xlc.Type, restrict: bool = True) -> str:
        # nvcc compiles .cu as C++, where `restrict` is not a keyword
        r = "__restrict__ " if restrict else ""
        if t.is_array:
            return f"{self.ctype(t)}{r}{name}" if t.ptr else f"{self.ctype(t)} *{r}{name}"
        return f"{self.ctype(t)} {name}"

    def _gen_cuda_fn(
        self,
        fn: xlc.Fn,
        cname: str,
        params: list[tuple[str, xlc.Type]],
        ret: xlc.Type,
        launchers: list[str],
        graphs: list[str],
    ) -> list[str]:
        skip_nv = getattr(self, "skip_non_void", False)
        if "export" in fn.attrs and ret.base != "void" and not skip_nv:
            raise xlc.XLError(f"cuda target: @export fn {cname} must return void")
        self.lines = []
        self.ind = 0
        self._ren = {}
        self._red = 0
        self._private_arrays = set()
        self._private_array_nodes = []
        self._kulisch_accs = self._find_kulisch_accs(fn)
        self._kulisch_declared = set()
        self._kulisch_raw_depth = 0
        sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
        env = {n: t for n, t in params}
        self._is_export = ("export" in fn.attrs) and (ret.base == "void")
        pfmt = self._packed_fmt(fn)
        if pfmt is not None:
            self.emit(f'#define XL_PACKED_{cname.upper()}_FMT "{pfmt}"')
        wwidth = self._warp_reduce_width(fn)
        if wwidth is not None:
            self.emit(f"#define XL_WARP_REDUCE_{cname.upper()}_WIDTH {wwidth}")
        par, reason = (self._kernel_plan(fn.body, env) if self._is_export else (False, "device helper"))
        if self._is_export:
            self.emit(f'extern "C" __global__ void xl_{cname}({sig}) {{')
            self.ind += 1
            if not par:
                self.emit(f"// single-thread fallback: {reason}")
                self.emit("if (blockIdx.x != 0 || threadIdx.x != 0) return;")
        else:
            self.emit(f"static __device__ {self.ctype(ret)} xl_{cname}({sig}) {{")
            self.ind += 1
        self._parallel = par
        self.fn_attrs = fn.attrs
        self.gen_block(fn.body, env, top=True)
        self._kulisch_accs = {}
        self._kulisch_declared = set()
        self.ind -= 1
        self.emit("}")
        if self._is_export and self.host:
            launchers.extend(self.host_launcher(cname, params, par, self._red > 0, fn=fn))
        if self._is_export and self.cuda_graph:
            graphs.extend(self.cuda_graph_launcher(cname, params, par, self._red > 0))
        return list(self.lines)

    def generate(self) -> str:
        self._red = 0
        fns: list[str] = []
        fwd_decls: list[str] = []
        launchers: list[str] = []
        graphs: list[str] = []
        specs = self.specializations()
        for fn, binds, sname, _p, _r in specs:
            params, ret = self.ck.recheck_instance(fn, binds)
            old = self.ck.genv
            self.ck.genv = dict(binds)
            try:
                if "export" not in fn.attrs:
                    sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                    fwd_decls.append(f"static __device__ {self.ctype(ret)} xl_{sname}({sig});")
                fns.extend(self._gen_cuda_fn(fn, sname, params, ret, launchers, graphs))
                fns.append("")
            finally:
                self.ck.genv = old
        for d in self.prog.decls:
            if isinstance(d, xlc.Fn) and not d.extern and not d.generics:
                params, ret = self.ck.fns[d.name]
                if "export" not in d.attrs:
                    sig = ", ".join(self.param_decl(n, t) for n, t in params) or "void"
                    fwd_decls.append(f"static __device__ {self.ctype(ret)} xl_{d.name}({sig});")
                fns.extend(self._gen_cuda_fn(d, d.name, params, ret, launchers, graphs))
                fns.append("")
        out = [
            "// generated by xlc_gpu v2.0 --target cuda - do not edit",
            "#include <cuda_runtime.h>",
            "#include <stdint.h>",
            "#include <stddef.h>",
            "#include <math.h>",
            "#include <string.h>",
            "",
            "// device-side math the XL runtime provides on the host",
            "#ifndef XL_GPU_FAST_MATH",
            "#define XL_GPU_FAST_MATH",
            "static __device__ __forceinline__ float xl_clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ double xl_clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ int xl_clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ int64_t xl_clamp(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ uint32_t xl_clamp(uint32_t v, uint32_t lo, uint32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "static __device__ __forceinline__ uint64_t xl_clamp(uint64_t v, uint64_t lo, uint64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }",
            "#if defined(__CUDA_ARCH__)",
            "static __device__ __forceinline__ float xl_exp_fast(float x) { return __expf(x); }",
            "static __device__ __forceinline__ float xl_tanh_fast(float x) { return tanhf(x); }",
            "static __device__ __forceinline__ float xl_sigmoid_fast(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }",
            "static __device__ __forceinline__ float xl_silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }",
            "static __device__ __forceinline__ float xl_gelu_fast(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }",
            "static __device__ __forceinline__ float xl_softplus(float x) { float ax = fabsf(x); return fmaxf(x, 0.0f) + log1pf(__expf(-ax)); }",
            "static __device__ __forceinline__ float xl_softplus_fast(float x) { return xl_softplus(x); }",
            "static __device__ __forceinline__ float xl_mish(float x) { return x * tanhf(xl_softplus(x)); }",
            "static __device__ __forceinline__ float xl_mish_fast(float x) { return xl_mish(x); }",
            "static __device__ __forceinline__ float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
            "static __device__ __forceinline__ float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
            "static __device__ __forceinline__ float xl_normcdf(float x) { return 0.5f * (1.0f + erff(x * 0.7071067811865476f)); }",
            "static __device__ __forceinline__ float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
            "static __device__ __forceinline__ float xl_log_fast(float x) { return __logf(fmaxf(x, 1e-30f)); }",
            "static __device__ __forceinline__ float xl_erf_fast(float x) { return erff(x); }",
            "static __device__ __forceinline__ float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }",
            "static __device__ __forceinline__ float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }",
            "static __device__ __forceinline__ float xl_spear_fast_sigmoid(float x) { return __fdividef(0.619014f * x, 1.369594f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp(x, -0.808092f, 1.0f) - 0.0675871f; }",
            "static __device__ __forceinline__ float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }",
            "static __device__ __forceinline__ float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }",
            "static __device__ __forceinline__ float xl_spear_fast_normcdf(float x) { return __fdividef(0.598605f * x, 0.745251f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }",
            "#else",
            "static __device__ __forceinline__ float xl_exp_fast(float x) { return expf(x); }",
            "static __device__ __forceinline__ float xl_tanh_fast(float x) { return tanhf(x); }",
            "static __device__ __forceinline__ float xl_sigmoid_fast(float x) { return 1.0f / (1.0f + expf(-x)); }",
            "static __device__ __forceinline__ float xl_silu_fast(float x) { return x / (1.0f + expf(-x)); }",
            "static __device__ __forceinline__ float xl_gelu_fast(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }",
            "static __device__ __forceinline__ float xl_softplus(float x) { float ax = fabsf(x); return fmaxf(x, 0.0f) + log1pf(expf(-ax)); }",
            "static __device__ __forceinline__ float xl_softplus_fast(float x) { return xl_softplus(x); }",
            "static __device__ __forceinline__ float xl_mish(float x) { return x * tanhf(xl_softplus(x)); }",
            "static __device__ __forceinline__ float xl_mish_fast(float x) { return xl_mish(x); }",
            "static __device__ __forceinline__ float xl_swiglu(float g, float u) { return u * xl_silu_fast(g); }",
            "static __device__ __forceinline__ float xl_swiglu_fast(float g, float u) { return xl_swiglu(g, u); }",
            "static __device__ __forceinline__ float xl_normcdf(float x) { return 0.5f * (1.0f + erff(x * 0.7071067811865476f)); }",
            "static __device__ __forceinline__ float xl_normcdf_fast(float x) { return xl_normcdf(x); }",
            "static __device__ __forceinline__ float xl_log_fast(float x) { return logf(fmaxf(x, 1e-30f)); }",
            "static __device__ __forceinline__ float xl_erf_fast(float x) { return erff(x); }",
            "static __device__ __forceinline__ float xl_spear_fast_silu(float x) { return 1.016356f * fmaxf(0.0f, x) - 0.1584898f; }",
            "static __device__ __forceinline__ float xl_spear_fast_gelu(float x) { return 1.0107188f * fmaxf(0.0f, x) - 0.0576841f; }",
            "static __device__ __forceinline__ float xl_spear_fast_sigmoid(float x) { return 0.619014f * x / (1.369594f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_tanh(float x) { return 1.0070474f * xl_clamp(x, -0.808092f, 1.0f) - 0.0675871f; }",
            "static __device__ __forceinline__ float xl_spear_fast_softplus(float x) { return 0.940496f * fmaxf(0.0f, x) + 0.2599381f; }",
            "static __device__ __forceinline__ float xl_spear_fast_mish(float x) { return 1.0300377f * fmaxf(0.0f, x) - 0.1372095f; }",
            "static __device__ __forceinline__ float xl_spear_fast_normcdf(float x) { return 0.598605f * x / (0.745251f + fabsf(x)) + 0.5f; }",
            "static __device__ __forceinline__ float xl_spear_fast_swiglu(float g, float u) { return u * (1.020356f * fmaxf(0.0f, g) - 0.198136f); }",
            "#endif",
            "static __device__ __forceinline__ uint32_t xl_bits_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }",
            "static __device__ __forceinline__ float xl_from_bits_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }",
            "static __device__ __forceinline__ int xl_popcount(uint64_t x) {",
            "#if defined(__CUDA_ARCH__)",
            "  return __popcll((unsigned long long)x);",
            "#else",
            "  return __builtin_popcountll((unsigned long long)x);",
            "#endif",
            "}",
            "static __device__ __forceinline__ uint8_t xl_b243_pack5(int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4) {",
            "  int32_t d0 = t0 < -1 ? 0 : (t0 > 1 ? 2 : t0 + 1);",
            "  int32_t d1 = t1 < -1 ? 0 : (t1 > 1 ? 2 : t1 + 1);",
            "  int32_t d2 = t2 < -1 ? 0 : (t2 > 1 ? 2 : t2 + 1);",
            "  int32_t d3 = t3 < -1 ? 0 : (t3 > 1 ? 2 : t3 + 1);",
            "  int32_t d4 = t4 < -1 ? 0 : (t4 > 1 ? 2 : t4 + 1);",
            "  return (uint8_t)(d0 + 3 * (d1 + 3 * (d2 + 3 * (d3 + 3 * d4))));",
            "}",
            "static __device__ __forceinline__ int32_t xl_b243_unpack(uint8_t b, uint32_t idx) {",
            "  const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u};",
            "  if (idx >= 5u) return 0;",
            "  return (int32_t)(((uint32_t)b / p3[idx]) % 3u) - 1;",
            "}",
            "static __device__ __forceinline__ uint8_t xl_int4_pack2(int32_t lo, int32_t hi) {",
            "  return (uint8_t)(((uint32_t)lo & 0xFu) | (((uint32_t)hi & 0xFu) << 4));",
            "}",
            "static __device__ __forceinline__ int32_t xl_int4_lo(uint8_t b) {",
            "  int32_t v = (int32_t)((uint32_t)b & 0xFu);",
            "  return (v >= 8) ? (v - 16) : v;",
            "}",
            "static __device__ __forceinline__ int32_t xl_int4_hi(uint8_t b) {",
            "  int32_t v = (int32_t)(((uint32_t)b >> 4) & 0xFu);",
            "  return (v >= 8) ? (v - 16) : v;",
            "}",
            "static __device__ __forceinline__ float xl_bf16_to_f32(uint16_t bits) {",
            "  return xl_from_bits_f32((uint32_t)bits << 16);",
            "}",
            "static __device__ __forceinline__ uint16_t xl_f32_to_bf16(float x) {",
            "  uint32_t u = xl_bits_f32(x);",
            "  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t)((u >> 16) | 0x0040u);",
            "  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);",
            "}",
            "/* @kulisch: IEEE-rounded TwoSum + TwoProd (safe under --use_fast_math) */",
            "static __device__ __forceinline__ void xl_kulisch_add_f64(double *sum, double *comp, double x) {",
            "#if defined(__CUDA_ARCH__)",
            "  double s = __dadd_rn(*sum, x);",
            "  double v = __dadd_rn(s, -(*sum));",
            "  double e = __dadd_rn(__dadd_rn(*sum, -__dadd_rn(s, -v)), __dadd_rn(x, -v));",
            "#else",
            "  double s = *sum + x;",
            "  double v = s - *sum;",
            "  double e = (*sum - (s - v)) + (x - v);",
            "#endif",
            "  *sum = s;",
            "  *comp += e;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_add_f32(float *sum, float *comp, float x) {",
            "#if defined(__CUDA_ARCH__)",
            "  float s = __fadd_rn(*sum, x);",
            "  float v = __fadd_rn(s, -(*sum));",
            "  float e = __fadd_rn(__fadd_rn(*sum, -__fadd_rn(s, -v)), __fadd_rn(x, -v));",
            "#else",
            "  float s = *sum + x;",
            "  float v = s - *sum;",
            "  float e = (*sum - (s - v)) + (x - v);",
            "#endif",
            "  *sum = s;",
            "  *comp += e;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_fma_f64(double *sum, double *comp, double a, double b) {",
            "#if defined(__CUDA_ARCH__)",
            "  double p = __dmul_rn(a, b);",
            "#else",
            "  double p = a * b;",
            "#endif",
            "  double pe = fma(a, b, -p);",
            "  xl_kulisch_add_f64(sum, comp, p);",
            "  *comp += pe;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_fma_f32(float *sum, float *comp, float a, float b) {",
            "#if defined(__CUDA_ARCH__)",
            "  float p = __fmul_rn(a, b);",
            "#else",
            "  float p = a * b;",
            "#endif",
            "  float pe = fmaf(a, b, -p);",
            "  xl_kulisch_add_f32(sum, comp, p);",
            "  *comp += pe;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_combine_f64(double *s1, double *c1, double s2, double c2) {",
            "  xl_kulisch_add_f64(s1, c1, s2);",
            "  *c1 += c2;",
            "}",
            "static __device__ __forceinline__ void xl_kulisch_combine_f32(float *s1, float *c1, float s2, float c2) {",
            "  xl_kulisch_add_f32(s1, c1, s2);",
            "  *c1 += c2;",
            "}",
            "/* @warp_reduce: warp-shuffle helpers */",
            "static __device__ __forceinline__ float xl_warp_reduce_sum_f32(float v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ float xl_warp_reduce_max_f32(float v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ double xl_warp_reduce_sum_f64(double v) {",
            "#if defined(__CUDA_ARCH__)",
            "  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);",
            "  return __shfl_sync(0xffffffffu, v, 0);",
            "#else",
            "  return v;",
            "#endif",
            "}",
            "static __device__ __forceinline__ uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {",
            "  uint32_t na = ~a, nb = ~b, nc = ~c, r = 0u;",
            "  r |= (na & nb & nc) & (0u - ((imm8 >> 0) & 1u));",
            "  r |= (na & nb &  c) & (0u - ((imm8 >> 1) & 1u));",
            "  r |= (na &  b & nc) & (0u - ((imm8 >> 2) & 1u));",
            "  r |= (na &  b &  c) & (0u - ((imm8 >> 3) & 1u));",
            "  r |= ( a & nb & nc) & (0u - ((imm8 >> 4) & 1u));",
            "  r |= ( a & nb &  c) & (0u - ((imm8 >> 5) & 1u));",
            "  r |= ( a &  b & nc) & (0u - ((imm8 >> 6) & 1u));",
            "  r |= ( a &  b &  c) & (0u - ((imm8 >> 7) & 1u));",
            "  return r;",
            "}",
            "template <int IMM>",
            "static __device__ __forceinline__ uint32_t xl_ternlog_u32_imm(uint32_t a, uint32_t b, uint32_t c) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500",
            "  uint32_t r;",
            '  asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));',
            "  return r;",
            "#else",
            "  return xl_ternlog_u32(a, b, c, (uint32_t)IMM);",
            "#endif",
            "}",
            "/* FITQ 2.0 / EXL3 dp4a & frozen hash helpers */",
            "static __device__ __forceinline__ int32_t xl_dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610",
            "  return __dp4a((int)a, (int)b, acc);",
            "#else",
            "  int32_t sum = acc;",
            "  for (int k = 0; k < 4; ++k) {",
            "    uint32_t ba = (a >> (k * 8)) & 0xFFu;",
            "    uint32_t bb = (b >> (k * 8)) & 0xFFu;",
            "    int32_t sa = (ba >= 128u) ? ((int32_t)ba - 256) : (int32_t)ba;",
            "    int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
            "    sum += sa * sb;",
            "  }",
            "  return sum;",
            "#endif",
            "}",
            "static __device__ __forceinline__ int32_t xl_dp4a_u8s8(uint32_t a, uint32_t b, int32_t acc) {",
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610",
            "  int32_t res;",
            '  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(acc));',
            "  return res;",
            "#else",
            "  int32_t sum = acc;",
            "  for (int k = 0; k < 4; ++k) {",
            "    int32_t ua = (int32_t)((a >> (k * 8)) & 0xFFu);",
            "    uint32_t bb = (b >> (k * 8)) & 0xFFu;",
            "    int32_t sb = (bb >= 128u) ? ((int32_t)bb - 256) : (int32_t)bb;",
            "    sum += ua * sb;",
            "  }",
            "  return sum;",
            "#endif",
            "}",
            "static __device__ __forceinline__ uint32_t xl_fitq2_hash_u32(uint32_t st, uint32_t lane) {",
            "  const uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};",
            "  const uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};",
            "  uint32_t ph = lane & 3u;",
            "  return (lane & 4u) ? (st * k1[ph]) : (st * k0[ph]);",
            "}",
            "/* Algebraic Jewels: Mersenne-61 field + 0-mul Valuation RBF prefilter */",
            "#define XL_MERSENNE61 ((1ULL << 61) - 1ULL)",
            "static __device__ __forceinline__ uint64_t xl_add_m61(uint64_t a, uint64_t b) { uint64_t s = a + b; return s >= XL_MERSENNE61 ? s - XL_MERSENNE61 : s; }",
            "static __device__ __forceinline__ uint64_t xl_sub_m61(uint64_t a, uint64_t b) { return a >= b ? a - b : a + XL_MERSENNE61 - b; }",
            "static __device__ __forceinline__ void xl_d_mul64_128(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {",
            "  uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;",
            "  uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;",
            "  uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);",
            "  *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);",
            "  *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);",
            "}",
            "static __device__ __forceinline__ uint64_t xl_mul_m61(uint64_t a, uint64_t b) {",
            "  uint64_t hi = 0ULL, lo = 0ULL;",
            "  xl_d_mul64_128(a, b, &hi, &lo);",
            "  uint64_t s = (lo & XL_MERSENNE61) + ((hi << 3) | (lo >> 61));",
            "  if (s >= XL_MERSENNE61) s -= XL_MERSENNE61;",
            "  if (s >= XL_MERSENNE61) s -= XL_MERSENNE61;",
            "  return s;",
            "}",
            "static __device__ __forceinline__ uint32_t xl_valuation_rbf_ucut(float tau) {",
            "  if (!(tau > 0.0f)) return 0x7F800000u;",
            "  if (tau >= 1.0f) return 0u;",
            "  double xt = sqrt(-log((double)tau));",
            "  float xf = (float)xt;",
            "  uint32_t u = xl_bits_f32(xf) & 0x7FFFFFFFu;",
            "  if ((double)xf < xt && u < 0x7F800000u) u += 1u;",
            "  return u;",
            "}",
            "static __device__ __forceinline__ int32_t xl_valuation_rbf_keep_f32(float x, uint32_t u_cut) {",
            "  uint32_t u = xl_bits_f32(x) & 0x7FFFFFFFu;",
            "  return (u <= u_cut || u > 0x7F800000u) ? 1 : 0;",
            "}",
            "static __device__ __forceinline__ double xl_up_signsafe(double x, double eta_rel, double delta_abs) { return x + fabs(x) * eta_rel + delta_abs; }",
            "static __device__ __forceinline__ double xl_down_signsafe(double x, double eta_rel, double delta_abs) { return x - fabs(x) * eta_rel - delta_abs; }",
            "static __device__ __forceinline__ double xl_box_dot_ub(const float *q, const float *lo_box, const float *hi_box, size_t dim) {",
            "  if (!q || !lo_box || !hi_box || dim == 0) return 0.0;",
            "  double hi = 0.0, abs_sum = 0.0;",
            "  for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double t = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; hi += t; abs_sum += fabs(t); }",
            "  return hi + abs_sum * ((double)(dim + 2) * 4.440892098500626e-16);",
            "}",
            "static __device__ __forceinline__ double xl_box_abs_lb(const float *q, const float *lo_box, const float *hi_box, size_t dim) {",
            "  if (!q || !lo_box || !hi_box || dim == 0) return 0.0;",
            "  double lo = 0.0, hi = 0.0, abs_lo = 0.0, abs_hi = 0.0;",
            "  for (size_t i = 0; i < dim; ++i) { double qi = (double)q[i]; double tl = qi >= 0.0 ? qi * (double)lo_box[i] : qi * (double)hi_box[i]; double th = qi >= 0.0 ? qi * (double)hi_box[i] : qi * (double)lo_box[i]; lo += tl; hi += th; abs_lo += fabs(tl); abs_hi += fabs(th); }",
            "  double eta = (double)(dim + 2) * 4.440892098500626e-16;",
            "  double lb = lo - abs_lo * eta, ub = hi + abs_hi * eta;",
            "  if (lb <= 0.0 && ub >= 0.0) return 0.0;",
            "  return lb > 0.0 ? lb : -ub;",
            "}",
            "#endif",
            "",
        ]
        fns_text = "\n".join(fns)
        if any(sym in fns_text for sym in _CUDA_JEWELS_EXT_SYMS):
            out.extend(_CUDA_JEWELS_EXTENDED)
        if getattr(self, "certs", None):
            out.append(xlc.emit_cert_c(self.certs, cuda=True))
        for d in self.prog.decls:
            if isinstance(d, xlc.StructDecl):
                out.extend(self.gen_struct(d))
                out.append("")
        if fwd_decls:
            out.extend(fwd_decls)
            out.append("")
        out.extend(fns)
        if launchers:
            out.append("// ----------------------------------------------------------------")
            out.append("// host launchers: allocate, transfer, launch, copy back, free")
            out.append("")
            out.extend(launchers)
        if graphs:
            out.append("// ----------------------------------------------------------------")
            out.append("// CUDA Graphs: capture once, replay with minimal launch overhead")
            out.append("")
            out.extend(graphs)
            out.extend(self.cuda_graph_pipeline_helpers())
        return "\n".join(out) + "\n"

    def cuda_graph_pipeline_helpers(self) -> list[str]:
        return [
            "typedef struct xl_graph_pipeline_t {",
            "  cudaGraph_t graph;",
            "  cudaGraphExec_t exec;",
            "  cudaStream_t stream;",
            "  int captured;",
            "} xl_graph_pipeline_t;",
            "static inline int xl_graph_pipeline_begin(xl_graph_pipeline_t *p, cudaStream_t stream) {",
            "  p->graph = nullptr; p->exec = nullptr; p->stream = stream; p->captured = 0;",
            "  return cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess ? 0 : 1;",
            "}",
            "static inline int xl_graph_pipeline_end(xl_graph_pipeline_t *p) {",
            "  if (cudaStreamEndCapture(p->stream, &p->graph) != cudaSuccess) return 1;",
            "#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000",
            "  if (cudaGraphInstantiate(&p->exec, p->graph, 0) != cudaSuccess) { cudaGraphDestroy(p->graph); p->graph = nullptr; return 1; }",
            "#else",
            "  if (cudaGraphInstantiate(&p->exec, p->graph, nullptr, nullptr, 0) != cudaSuccess) { cudaGraphDestroy(p->graph); p->graph = nullptr; return 1; }",
            "#endif",
            "  p->captured = 1;",
            "  return 0;",
            "}",
            "static inline int xl_graph_pipeline_replay(xl_graph_pipeline_t *p) {",
            "  if (!p->captured) return 1;",
            "  return cudaGraphLaunch(p->exec, p->stream) == cudaSuccess ? 0 : 1;",
            "}",
            "static inline void xl_graph_pipeline_destroy(xl_graph_pipeline_t *p) {",
            "  if (p->exec) { cudaGraphExecDestroy(p->exec); p->exec = nullptr; }",
            "  if (p->graph) { cudaGraphDestroy(p->graph); p->graph = nullptr; }",
            "  p->captured = 0;",
            "}",
            "",
        ]

    def _write_only_param_indices(
        self,
        fn: Optional[xlc.Fn],
        params: list[tuple[str, xlc.Type]],
        written_idxs: Optional[set[int]],
    ) -> set[int]:
        """Indices of array params written in `fn` and never read before full initialization."""
        if fn is None or written_idxs is None:
            return set()
        arr_params = {n: (idx, t) for idx, (n, t) in enumerate(params) if t.is_array}
        if not arr_params:
            return set()
        read_before_write: set[str] = set()
        fully_written: set[str] = set()

        def _dim_matches_end(dim: Any, end_e: xlc.Node) -> bool:
            if isinstance(dim, int):
                if isinstance(end_e, xlc.Num) and not xlc.num_is_float(end_e.raw):
                    return int(end_e.raw, 0) == dim
                if isinstance(end_e, xlc.Ident) and end_e.name in getattr(self.ck, "consts", {}):
                    return self.ck.consts[end_e.name] == dim
                return False
            return isinstance(end_e, xlc.Ident) and end_e.name == str(dim)

        def _full_1d_overwrites(st: xlc.Node) -> set[str]:
            out_names: set[str] = set()
            if not isinstance(st, xlc.For):
                return out_names
            if not (isinstance(st.start, xlc.Num) and not xlc.num_is_float(st.start.raw) and int(st.start.raw, 0) == 0):
                return out_names
            for bst in _stmts(st.body):
                if (
                    isinstance(bst, xlc.Assign)
                    and bst.op == "="
                    and isinstance(bst.target, xlc.Index)
                    and isinstance(bst.target.base, xlc.Ident)
                    and len(bst.target.indices) == 1
                    and isinstance(bst.target.indices[0], xlc.Ident)
                    and bst.target.indices[0].name == st.var
                ):
                    pname = bst.target.base.name
                    if pname in arr_params:
                        _, pt = arr_params[pname]
                        if len(pt.dims) == 1 and _dim_matches_end(pt.dims[0], st.end):
                            out_names.add(pname)
            return out_names

        for st in _stmts(fn.body):
            for pname in arr_params:
                if pname in fully_written or pname in read_before_write:
                    continue
                if _reads_of_excluding_write_targets(st, pname):
                    read_before_write.add(pname)
            for pname in _full_1d_overwrites(st):
                if pname not in read_before_write:
                    fully_written.add(pname)

        return {
            idx for pname, (idx, _) in arr_params.items()
            if idx in written_idxs and pname not in read_before_write
        }

    def cuda_graph_launcher(self, name: str, params: list, par: bool, red: bool) -> list[str]:
        """Emit CUDA Graph capture / replay / destroy wrappers for one kernel."""
        if any(t.ptr for _, t in params):
            return [f"// xl_graph_{name}: not emitted (view or pointer parameter)"]
        if any(not t.is_array and t.base not in (
                "f32", "f64", "i32", "u32", "i64", "u64", "usize", "i8", "u8", "i16", "u16", "bool")
               for _, t in params):
            return [f"// xl_graph_{name}: not emitted (struct parameter)"]
        T = 256
        arrays = [(n, t) for n, t in params if t.is_array]
        static_lens = [t.flat for _, t in arrays if t.is_static_shape]
        dynamic = any(not t.is_static_shape for _, t in arrays)
        dyn_blocks = dynamic and par and not red
        if dynamic:
            blocks = 1 if (red or not par) else 256
        else:
            maxn = max(static_lens or [1])
            blocks = 1 if (red or not par) else min(max(1, (maxn + T - 1) // T), 4096)
        threads = 1 if not par else T
        sig_parts = [f"{self.ctype(t)} *d_{n}" if t.is_array else f"{self.ctype(t)} {n}" for n, t in params]
        sig = ", ".join(sig_parts + ["cudaStream_t stream"]) if sig_parts else "cudaStream_t stream"
        kargs = ", ".join(f"d_{n}" if t.is_array else n for n, t in params)
        dyn_lines: list[str] = []
        blocks_expr = str(blocks)
        if dyn_blocks:
            dyn_lines.append("  size_t _max_cnt = 0;")
            for _n, t in arrays:
                if t.is_static_shape:
                    dyn_lines.append(f"  if ((size_t){t.flat} > _max_cnt) _max_cnt = (size_t){t.flat};")
                else:
                    dyn_lines.append("  { size_t _cnt = 1, _d = 0;")
                    for d in t.dims:
                        d_expr = str(d) if isinstance(d, int) else f"(size_t)({d})"
                        dyn_lines.append(f"    _d = {d_expr};")
                        dyn_lines.append("    if (_d > 0 && _cnt > SIZE_MAX / _d) return 1;")
                        dyn_lines.append("    _cnt *= _d;")
                    dyn_lines.append("    if (_cnt > _max_cnt) _max_cnt = _cnt; }")
            dyn_lines.append(
                f"  size_t _blocks = (_max_cnt == 0) ? 1 : ((_max_cnt > SIZE_MAX - {T - 1}) ? 4096 : ((_max_cnt + {T - 1}) / {T}));"
            )
            dyn_lines.append("  if (_blocks > 4096) _blocks = 4096;")
            blocks_expr = "(unsigned)_blocks"
        return [
            f"typedef struct xl_graph_{name}_t {{",
            "  cudaGraph_t graph;",
            "  cudaGraphExec_t exec;",
            "  cudaStream_t stream;",
            "  int captured;",
            f"}} xl_graph_{name}_t;",
            f"static inline int xl_graph_{name}_capture(xl_graph_{name}_t *g, {sig}) {{",
            "  g->graph = nullptr; g->exec = nullptr; g->stream = stream; g->captured = 0;",
            *dyn_lines,
            "  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return 1;",
            f"  xl_{name}<<<dim3({blocks_expr}), dim3({threads}), 0, stream>>>({kargs});",
            "  if (cudaGetLastError() != cudaSuccess) { cudaGraph_t _tmp = nullptr; cudaStreamEndCapture(stream, &_tmp); if (_tmp) cudaGraphDestroy(_tmp); return 1; }",
            "  if (cudaStreamEndCapture(stream, &g->graph) != cudaSuccess) return 1;",
            "#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000",
            "  if (cudaGraphInstantiate(&g->exec, g->graph, 0) != cudaSuccess) { cudaGraphDestroy(g->graph); g->graph = nullptr; return 1; }",
            "#else",
            "  if (cudaGraphInstantiate(&g->exec, g->graph, nullptr, nullptr, 0) != cudaSuccess) { cudaGraphDestroy(g->graph); g->graph = nullptr; return 1; }",
            "#endif",
            "  g->captured = 1;",
            "  return 0;",
            "}",
            f"static inline int xl_graph_{name}_replay(xl_graph_{name}_t *g) {{",
            "  if (!g->captured) return 1;",
            "  return cudaGraphLaunch(g->exec, g->stream) == cudaSuccess ? 0 : 1;",
            "}",
            f"static inline void xl_graph_{name}_destroy(xl_graph_{name}_t *g) {{",
            "  if (g->exec) { cudaGraphExecDestroy(g->exec); g->exec = nullptr; }",
            "  if (g->graph) { cudaGraphDestroy(g->graph); g->graph = nullptr; }",
            "  g->captured = 0;",
            "}",
            "",
        ]

    def host_launcher(self, name: str, params: list, par: bool, red: bool, fn: Optional[xlc.Fn] = None) -> list[str]:
        """The host-side wrapper for one kernel: `int xl_launch_<name>(same args)`."""
        arrays = [(n, t) for n, t in params if t.is_array]
        if any(t.ptr for _, t in params):
            return [f"// xl_launch_{name}: not emitted (view or pointer parameter)"]
        if any(not t.is_array and t.base not in ("f32", "f64", "i32", "u32", "i64", "u64", "usize", "i8", "u8", "i16", "u16", "bool")
               for _, t in params):
            return [f"// xl_launch_{name}: not emitted (struct or pointer parameter)"]
        T = 256
        dynamic = any(not t.is_static_shape for _, t in arrays)
        dyn_blocks = dynamic and par and not red
        if dynamic:
            blocks = 1 if (red or not par) else 256
        else:
            maxn = max([t.flat for _, t in arrays] or [1])
            blocks = 1 if (red or not par) else min(max(1, (maxn + T - 1) // T), 4096)
        threads = 1 if not par else T
        sig = ", ".join(f"{self.ctype(t)} *{n}" if t.is_array else f"{self.ctype(t)} {n}" for n, t in params)
        args = ", ".join(f"({self.ctype(t)} *)d_{n}" if t.is_array else n for n, t in params)
        written_idxs = self._analyzer().fn_written_param_indices(fn) if fn is not None else None
        write_only_idxs = self._write_only_param_indices(fn, params, written_idxs)
        launch_comment = "dynamic" if dyn_blocks else str(blocks)
        code = [
            f"// launch: dim3({launch_comment}), dim3({threads})" + (" - one block: the reduction is block-wide" if red else ""),
            f"static int xl_launch_{name}({sig}) {{",
            "  int _rc = 1;",
        ]
        if dyn_blocks:
            code.append("  size_t _max_cnt = 0;")
            code.append("  size_t _blocks = 1;")
        for n, t in arrays:
            code.append(f"  void *d_{n} = nullptr;")
            code.append(f"  size_t _bytes_{n} = 0;")
        for idx, (n, t) in enumerate(params):
            if not t.is_array:
                continue
            if t.is_static_shape:
                code.append(f"  if ((size_t){t.flat} > SIZE_MAX / sizeof({self.ctype(t)})) goto done;")
                if dyn_blocks:
                    code.append(f"  if ((size_t){t.flat} > _max_cnt) _max_cnt = (size_t){t.flat};")
                code.append(f"  _bytes_{n} = (size_t){t.flat} * sizeof({self.ctype(t)});")
            else:
                code.append("  { size_t _cnt = 1, _d = 0;")
                for d in t.dims:
                    d_expr = str(d) if isinstance(d, int) else f"(size_t)({d})"
                    code.append(f"    _d = {d_expr};")
                    code.append("    if (_d > 0 && _cnt > SIZE_MAX / _d) goto done;")
                    code.append("    _cnt *= _d;")
                if dyn_blocks:
                    code.append("    if (_cnt > _max_cnt) _max_cnt = _cnt;")
                code.append(f"    if (_cnt > SIZE_MAX / sizeof({self.ctype(t)})) goto done;")
                code.append(f"    _bytes_{n} = _cnt * sizeof({self.ctype(t)}); }}")
            code.append(f"  if (cudaMalloc(&d_{n}, _bytes_{n}) != cudaSuccess) goto done;")
            if idx not in write_only_idxs:
                code.append(f"  if (_bytes_{n} > 0 && cudaMemcpy(d_{n}, {n}, _bytes_{n}, cudaMemcpyHostToDevice) != cudaSuccess) goto done;")
        if dyn_blocks:
            code.append(
                f"  _blocks = (_max_cnt == 0) ? 1 : ((_max_cnt > SIZE_MAX - {T - 1}) ? 4096 : ((_max_cnt + {T - 1}) / {T}));"
            )
            code.append("  if (_blocks > 4096) _blocks = 4096;")
            code.append(f"  xl_{name}<<<dim3((unsigned)_blocks), dim3({threads})>>>({args});")
        else:
            code.append(f"  xl_{name}<<<dim3({blocks}), dim3({threads})>>>({args});")
        code.append("  if (cudaGetLastError() != cudaSuccess) goto done;")
        code.append("  if (cudaDeviceSynchronize() != cudaSuccess) goto done;")
        for idx, (n, t) in enumerate(params):
            if not t.is_array:
                continue
            if written_idxs is not None and idx not in written_idxs:
                continue
            code.append(f"  if (_bytes_{n} > 0 && cudaMemcpy({n}, d_{n}, _bytes_{n}, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;")
        code.append("  _rc = 0;")
        code.append("done:")
        for n, t in arrays:
            code.append(f"  cudaFree(d_{n});")
        code.append("  return _rc;")
        code.append("}")
        code.append("")
        return code

    def gen_vec_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    def gen_warp_reduce_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    def gen_guarded_call_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    def gen_ternlog_vec_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    def gen_parallel_det_for(self, s: xlc.For, env: dict[str, xlc.Type]) -> bool:
        return False

    # -- statement emission with parallel mapping --------------------------

    def gen_stmt(self, s: xlc.Node, env: dict[str, xlc.Type]) -> None:
        if isinstance(s, xlc.Let) and getattr(self, "_top_level", False) and s.name in getattr(self, "_private_arrays", set()):
            return
        if isinstance(s, xlc.For) and getattr(self, "_top_level", False) and getattr(self, "_parallel", False):
            info = self.classify_loop(s, env)
            if info is not None:
                self._emit_parallel_for(info, env)
                return
        if (isinstance(s, xlc.If) and getattr(self, "_top_level", False)
                and getattr(self, "_parallel", False) and s.otherwise is None):
            self.emit(f"if ({self.expr(s.cond)}) {{")
            self.ind += 1
            self.gen_block(s.then, dict(env), top=True)
            self.ind -= 1
            self.emit("}")
            return
        if (isinstance(s, xlc.Assign) and getattr(self, "_top_level", False)
                and getattr(self, "_parallel", False) and getattr(self, "_red", 0) > 0
                and isinstance(s.target, xlc.Index)):
            self.emit(f"if (blockIdx.x == 0 && threadIdx.x == 0) {{ {self.expr(s.target)} {s.op} {self.expr(s.expr)}; }}")
            return
        super().gen_stmt(s, env)
        if isinstance(s, xlc.Let):
            t = self.ck.resolve(s.type_ref) if s.type_ref is not None else s.expr.ty  # type: ignore[union-attr]
            env[s.name] = t

    def gen_block(self, b, env, top=False):
        prev = getattr(self, "_top_level", False)
        self._top_level = top
        try:
            return super().gen_block(b, env)
        finally:
            self._top_level = prev

    def _emit_hoisted_priv_cuda(self, env: dict[str, xlc.Type]) -> None:
        for l in getattr(self, "_private_array_nodes", []):
            t = self.ck.resolve(l.type_ref) if l.type_ref is not None else l.expr.ty  # type: ignore[union-attr]
            env[l.name] = t
            self.emit(f"{self.ctype(t)} {l.name}[{t.flat}];")

    def _emit_parallel_for(self, info: ParInfo, env: dict[str, xlc.Type]) -> None:
        loop = info.loop
        stride = "(size_t)(blockDim.x * gridDim.x)"
        tid = "(size_t)(blockIdx.x * blockDim.x + threadIdx.x)"
        if info.kind == "elementwise_2d" and info.inner_loop is not None:
            inner_l = info.inner_loop
            s0 = self.fresh("_s0")
            e0 = self.fresh("_e0")
            s1 = self.fresh("_s1")
            e1 = self.fresh("_e1")
            nr = self.fresh("_nr")
            nc = self.fresh("_nc")
            tot = self.fresh("_tot")
            g = self.fresh("_g2d")
            self.emit(f"const size_t {s0} = (size_t)({self.expr(loop.start)});")
            self.emit(f"const size_t {e0} = (size_t)({self.expr(loop.end)});")
            self.emit(f"const size_t {s1} = (size_t)({self.expr(inner_l.start)});")
            self.emit(f"const size_t {e1} = (size_t)({self.expr(inner_l.end)});")
            self.emit(f"if ({e0} > {s0} && {e1} > {s1}) {{")
            self.ind += 1
            self.emit(f"const size_t {nr} = {e0} - {s0};")
            self.emit(f"const size_t {nc} = {e1} - {s1};")
            self.emit(f"if ({nc} > 0u && {nr} <= SIZE_MAX / {nc}) {{")
            self.ind += 1
            self.emit(f"const size_t {tot} = {nr} * {nc};")
            self.emit(f"for (size_t {g} = {tid}; {g} < {tot}; {g} += {stride}) {{")
            self.ind += 1
            self.emit(f"size_t {loop.var} = {s0} + {g} / {nc};")
            self.emit(f"size_t {inner_l.var} = {s1} + {g} % {nc};")
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            inner[inner_l.var] = xlc.Type("usize")
            self._emit_hoisted_priv_cuda(inner)
            self.gen_block(inner_l.body, inner)
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            return

        n = self.fresh("_n")
        self.emit(f"const size_t {n} = (size_t)({self.expr(loop.end)});")
        start = self.expr(loop.start)
        if info.kind == "elementwise":
            self.emit(
                f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                f"{loop.var} += {stride}) {{"
            )
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            self._emit_hoisted_priv_cuda(inner)
            self.gen_block(loop.body, inner)
            self.ind -= 1
            self.emit("}")
            return
        # reduction across the block: launch with exactly one block
        k = self._red
        self._red += 1
        acc = info.acc
        at = info.acc_type or xlc.Type("f32")
        ct = self.ctype(at)
        ident = _red_ident_for_type(info.op, at, "cuda")
        use_warp = "warp_reduce" in self.fn_attrs
        use_k = acc in self._kulisch_accs and info.op == "+" and at.base in ("f32", "f64")
        if use_warp:
            width = int(self.ck.eval_const(self.fn_attrs["warp_reduce"][0])) if self.fn_attrs.get("warp_reduce") else 32
            half_mask = "(((threadIdx.x & 31u) < 16u) ? 0x0000ffffu : 0xffff0000u)"
            mask_expr = "0xffffffffu" if width == 32 else half_mask
            self.emit(f"// @warp_reduce({width}): __shfl_down_sync + compact cross-warp reduction (gridDim.x == 1)")
            self.emit(f"__shared__ {ct} _wred{k}[64];")
            if use_k:
                self.emit(f"__shared__ {ct} _wred_kc{k}[64];")
                _, orig_kc = self._kulisch_accs[acc]
                self.emit(f"{ct} _acc{k} = (threadIdx.x == 0u) ? {acc} : ({ct})0;")
                self.emit(f"{ct} _acc_kc{k} = (threadIdx.x == 0u) ? {orig_kc} : ({ct})0;")
                saved_accs = dict(self._kulisch_accs)
                self._kulisch_accs[acc] = (at.base, f"_acc_kc{k}")
                self.emit(
                    f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                    f"{loop.var} += {stride}) {{"
                )
                self.ind += 1
                inner = dict(env)
                inner[loop.var] = xlc.Type("usize")
                prev_top = getattr(self, "_top_level", False)
                self._top_level = False
                try:
                    for st in loop.body.stmts:
                        if isinstance(st, xlc.Assign):
                            m = self._match_kulisch_update(st)
                            if m is not None and m[0] == acc:
                                rhs = m[2]
                                if isinstance(rhs, xlc.Bin) and rhs.op == "*":
                                    self.emit(
                                        f"xl_kulisch_fma_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                        f"{self.expr(rhs.left)}, {self.expr(rhs.right)});"
                                    )
                                else:
                                    self.emit(
                                        f"xl_kulisch_add_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                        f"{self.expr(rhs)});"
                                    )
                                continue
                        self.gen_stmt(st, inner)
                finally:
                    self._top_level = prev_top
                self.ind -= 1
                self.emit("}")
                self._kulisch_accs = saved_accs
            else:
                if ident is not None:
                    self.emit(f"{ct} _acc{k} = (threadIdx.x == 0u) ? {acc} : ({ct})({ident});")
                else:
                    self.emit(f"{ct} _acc{k} = {acc};")
                self.emit(
                    f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                    f"{loop.var} += {stride}) {{"
                )
                self.ind += 1
                inner = dict(env)
                inner[loop.var] = xlc.Type("usize")
                self._ren = {acc: f"_acc{k}"}
                self.gen_block(loop.body, inner)
                self._ren = {}
                self.ind -= 1
                self.emit("}")
            self.emit(f"unsigned _wlane{k} = threadIdx.x & {width - 1}u;")
            self.emit(f"unsigned _wid{k} = threadIdx.x / {width}u;")
            self.emit(f"unsigned _nwarps{k} = (blockDim.x + {width - 1}u) / {width}u;")
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit(f"unsigned _wmask{k} = ({mask_expr}) & __activemask();")
            self.emit(f"for (int _off = {width >> 1}; _off > 0; _off >>= 1) {{")
            self.ind += 1
            if use_k:
                self.emit(f"{ct} _os = __shfl_down_sync(_wmask{k}, _acc{k}, _off, {width});")
                self.emit(f"{ct} _oc = __shfl_down_sync(_wmask{k}, _acc_kc{k}, _off, {width});")
                self.emit(f"if (_wlane{k} + (unsigned)_off < {width}u && threadIdx.x + (unsigned)_off < blockDim.x) {{")
                self.ind += 1
                self.emit(f"xl_kulisch_combine_{at.base}(&_acc{k}, &_acc_kc{k}, _os, _oc);")
                self.ind -= 1
                self.emit("}")
            else:
                expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
                shfl = f"__shfl_down_sync(_wmask{k}, _acc{k}, _off, {width})"
                rhs_expr = expr.replace("_a", f"_acc{k}").replace("_b", shfl)
                self.emit(f"{ct} _wv{k} = {shfl};")
                self.emit(f"if (_wlane{k} + (unsigned)_off < {width}u && threadIdx.x + (unsigned)_off < blockDim.x) {{")
                self.ind += 1
                self.emit(f"_acc{k} = {expr.replace('_a', f'_acc{k}').replace('_b', f'_wv{k}')};")
                self.ind -= 1
                self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit("#endif")
            self.emit(f"if (_wlane{k} == 0u) {{")
            self.ind += 1
            self.emit(f"_wred{k}[_wid{k}] = _acc{k};")
            if use_k:
                self.emit(f"_wred_kc{k}[_wid{k}] = _acc_kc{k};")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.emit(f"if (_wid{k} == 0u) {{")
            self.ind += 1
            init_val = "0" if info.op == "+" else ("1" if info.op == "*" else f"_wred{k}[0]")
            if use_k:
                self.emit(f"if (_wlane{k} < _nwarps{k}) {{")
                self.ind += 1
                self.emit(f"_acc{k} = _wred{k}[_wlane{k}]; _acc_kc{k} = _wred_kc{k}[_wlane{k}];")
                self.emit(f"for (unsigned _wi = _wlane{k} + {width}u; _wi < _nwarps{k}; _wi += {width}u) {{")
                self.ind += 1
                self.emit(f"xl_kulisch_combine_{at.base}(&_acc{k}, &_acc_kc{k}, _wred{k}[_wi], _wred_kc{k}[_wi]);")
                self.ind -= 1
                self.emit("}")
                self.ind -= 1
                self.emit(f"}} else {{ _acc{k} = ({ct})0; _acc_kc{k} = ({ct})0; }}")
            else:
                expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
                self.emit(f"if (_wlane{k} < _nwarps{k}) {{")
                self.ind += 1
                self.emit(f"_acc{k} = _wred{k}[_wlane{k}];")
                self.emit(f"for (unsigned _wi = _wlane{k} + {width}u; _wi < _nwarps{k}; _wi += {width}u) {{")
                self.ind += 1
                self.emit(f"_acc{k} = {expr.replace('_a', f'_acc{k}').replace('_b', f'_wred{k}[_wi]')};")
                self.ind -= 1
                self.emit("}")
                self.ind -= 1
                self.emit(f"}} else {{ _acc{k} = ({ct})({init_val}); }}")
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit(f"unsigned _fmask{k} = ({mask_expr}) & __activemask();")
            self.emit(f"for (int _off = {width >> 1}; _off > 0; _off >>= 1) {{")
            self.ind += 1
            if use_k:
                self.emit(f"{ct} _os = __shfl_down_sync(_fmask{k}, _acc{k}, _off, {width});")
                self.emit(f"{ct} _oc = __shfl_down_sync(_fmask{k}, _acc_kc{k}, _off, {width});")
                self.emit(f"if (_wlane{k} + (unsigned)_off < {width}u) {{")
                self.ind += 1
                self.emit(f"xl_kulisch_combine_{at.base}(&_acc{k}, &_acc_kc{k}, _os, _oc);")
                self.ind -= 1
                self.emit("}")
            else:
                expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
                shfl = f"__shfl_down_sync(_fmask{k}, _acc{k}, _off, {width})"
                self.emit(f"{ct} _fv{k} = {shfl};")
                self.emit(f"if (_wlane{k} + (unsigned)_off < {width}u) {{")
                self.ind += 1
                self.emit(f"_acc{k} = {expr.replace('_a', f'_acc{k}').replace('_b', f'_fv{k}')};")
                self.ind -= 1
                self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit("#endif")
            if use_k:
                self.emit(f"if (_wlane{k} == 0u) {{ _wred{k}[0] = _acc{k}; _wred_kc{k}[0] = _acc_kc{k}; }}")
            else:
                self.emit(f"if (_wlane{k} == 0u) _wred{k}[0] = _acc{k};")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            if use_k:
                _, orig_kc = self._kulisch_accs[acc]
                self.emit(f"{acc} = _wred{k}[0]; {orig_kc} = _wred_kc{k}[0];")
            else:
                self.emit(f"{acc} = _wred{k}[0];")
            self.emit("__syncthreads();")
            return

        self.emit("// reduction across the grid: launch with exactly one block (gridDim.x == 1)")
        self.emit(f"__shared__ {ct} _red{k}[1024];")
        if use_k:
            _, orig_kc = self._kulisch_accs[acc]
            self.emit(f"__shared__ {ct} _red_kc{k}[1024];")
            self.emit(f"{ct} _acc{k} = (threadIdx.x == 0u) ? {acc} : ({ct})0;")
            self.emit(f"{ct} _acc_kc{k} = (threadIdx.x == 0u) ? {orig_kc} : ({ct})0;")
            saved_accs = dict(self._kulisch_accs)
            self._kulisch_accs[acc] = (at.base, f"_acc_kc{k}")
            self.emit(
                f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
                f"{loop.var} += {stride}) {{"
            )
            self.ind += 1
            inner = dict(env)
            inner[loop.var] = xlc.Type("usize")
            prev_top = getattr(self, "_top_level", False)
            self._top_level = False
            try:
                for st in loop.body.stmts:
                    if isinstance(st, xlc.Assign):
                        m = self._match_kulisch_update(st)
                        if m is not None and m[0] == acc:
                            rhs = m[2]
                            if isinstance(rhs, xlc.Bin) and rhs.op == "*":
                                self.emit(
                                    f"xl_kulisch_fma_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                    f"{self.expr(rhs.left)}, {self.expr(rhs.right)});"
                                )
                            else:
                                self.emit(
                                    f"xl_kulisch_add_{at.base}(&_acc{k}, &_acc_kc{k}, "
                                    f"{self.expr(rhs)});"
                                )
                            continue
                    self.gen_stmt(st, inner)
            finally:
                self._top_level = prev_top
            self.ind -= 1
            self.emit("}")
            self._kulisch_accs = saved_accs
            self.emit(f"_red{k}[threadIdx.x] = _acc{k};")
            self.emit(f"_red_kc{k}[threadIdx.x] = _acc_kc{k};")
            self.emit("__syncthreads();")
            self.emit(f"if (blockDim.x > 1u) {{")
            self.ind += 1
            self.emit(f"unsigned _p{k} = 1u; while ((_p{k} << 1) < blockDim.x) _p{k} <<= 1;")
            self.emit(f"for (unsigned _s = _p{k}; _s > 0u; _s >>= 1) {{")
            self.ind += 1
            self.emit(f"if (threadIdx.x < _s && threadIdx.x + _s < blockDim.x) {{")
            self.ind += 1
            self.emit(
                f"xl_kulisch_combine_{at.base}(&_red{k}[threadIdx.x], &_red_kc{k}[threadIdx.x], "
                f"_red{k}[threadIdx.x + _s], _red_kc{k}[threadIdx.x + _s]);"
            )
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit(f"{acc} = _red{k}[0]; {orig_kc} = _red_kc{k}[0];")
            self.emit("__syncthreads();")
            return

        if ident is not None:
            self.emit(f"{ct} _acc{k} = (threadIdx.x == 0u) ? {acc} : ({ct})({ident});")
        else:
            self.emit(f"{ct} _acc{k} = {acc};")
        self.emit(
            f"for (size_t {loop.var} = (size_t)({start}) + {tid}; {loop.var} < {n}; "
            f"{loop.var} += {stride}) {{"
        )
        self.ind += 1
        inner = dict(env)
        inner[loop.var] = xlc.Type("usize")
        self._ren = {acc: f"_acc{k}"}
        self.gen_block(loop.body, inner)
        self._ren = {}
        self.ind -= 1
        self.emit("}")
        self.emit(f"_red{k}[threadIdx.x] = _acc{k};")
        self.emit("__syncthreads();")
        expr = _red_expr(info.op, xlc.is_float(at), "cuda", at.base)
        if at.base in ("f32", "f64", "i32", "u32"):
            self.emit("#if defined(__CUDA_ARCH__)")
            self.emit("if (blockDim.x >= 32u && (blockDim.x & (blockDim.x - 1u)) == 0u) {")
            self.ind += 1
            self.emit("for (unsigned _s = blockDim.x >> 1; _s >= 32u; _s >>= 1) {")
            self.ind += 1
            self.emit("if (threadIdx.x < _s) {")
            self.ind += 1
            self.emit(
                f"_red{k}[threadIdx.x] = {expr};"
                .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]")
            )
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.emit("if (threadIdx.x < 32u) {")
            self.ind += 1
            self.emit(f"{ct} _wval = _red{k}[threadIdx.x];")
            self.emit("#pragma unroll")
            self.emit("for (int _off = 16; _off > 0; _off >>= 1) {")
            self.ind += 1
            self.emit(f"{ct} _wother = __shfl_down_sync(0xffffffffu, _wval, _off);")
            self.emit(f"_wval = {expr};".replace("_a", "_wval").replace("_b", "_wother"))
            self.ind -= 1
            self.emit("}")
            self.emit(f"if (threadIdx.x == 0u) _red{k}[0] = _wval;")
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("} else if (blockDim.x > 1u) {")
            self.ind += 1
            self.emit(f"unsigned _p{k} = 1u; while ((_p{k} << 1) < blockDim.x) _p{k} <<= 1;")
            self.emit(f"for (unsigned _s = _p{k}; _s > 0u; _s >>= 1) {{")
            self.ind += 1
            self.emit("if (threadIdx.x < _s && threadIdx.x + _s < blockDim.x) {")
            self.ind += 1
            self.emit(
                f"_red{k}[threadIdx.x] = {expr};"
                .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]")
            )
            self.ind -= 1
            self.emit("}")
            self.emit("__syncthreads();")
            self.ind -= 1
            self.emit("}")
            self.ind -= 1
            self.emit("}")
            self.emit("#else")
        self.emit("if (blockDim.x > 1u) {")
        self.ind += 1
        self.emit(f"unsigned _p{k} = 1u; while ((_p{k} << 1) < blockDim.x) _p{k} <<= 1;")
        self.emit(f"for (unsigned _s = _p{k}; _s > 0u; _s >>= 1) {{")
        self.ind += 1
        self.emit("if (threadIdx.x < _s && threadIdx.x + _s < blockDim.x) {")
        self.ind += 1
        self.emit(
            f"_red{k}[threadIdx.x] = {expr};"
            .replace("_a", f"_red{k}[threadIdx.x]").replace("_b", f"_red{k}[threadIdx.x + _s]")
        )
        self.ind -= 1
        self.emit("}")
        self.emit("__syncthreads();")
        self.ind -= 1
        self.emit("}")
        self.ind -= 1
        self.emit("}")
        if at.base in ("f32", "f64", "i32", "u32"):
            self.emit("#endif")
        self.emit(f"{acc} = _red{k}[0];")
        self.emit("__syncthreads();")

    def expr(self, e: xlc.Node) -> str:
        if isinstance(e, xlc.Ident):
            name = getattr(self, "_ren", {}).get(e.name, e.name)
            if name != e.name:
                return name
        if isinstance(e, xlc.Call) and e.name == "clamp" and len(e.args) == 3:
            _clamp_ct = {
                "f32": "float",
                "f64": "double",
                "i8": "int",
                "i16": "int",
                "i32": "int",
                "u8": "uint32_t",
                "u16": "uint32_t",
                "u32": "uint32_t",
                "i64": "int64_t",
                "u64": "uint64_t",
                "usize": "uint64_t",
            }
            t0 = getattr(e.args[0], "ty", None)
            if t0 is not None and t0.base in _clamp_ct:
                ct = _clamp_ct[t0.base]
                return (
                    f"xl_clamp(({ct})({self.expr(e.args[0])}), "
                    f"({ct})({self.expr(e.args[1])}), ({ct})({self.expr(e.args[2])}))"
                )
        if isinstance(e, xlc.Call) and e.name == "ternlog_u32" and len(e.args) == 4:
            a, b, c, imm = (
                self.expr(e.args[0]), self.expr(e.args[1]),
                self.expr(e.args[2]), e.args[3],
            )
            if isinstance(imm, xlc.Num) and not xlc.num_is_float(imm.raw):
                val = int(imm.raw, 0)
                if 0 <= val <= 255:
                    return (
                        f"xl_ternlog_u32_imm<{val}>((uint32_t)({a}), "
                        f"(uint32_t)({b}), (uint32_t)({c}))"
                    )
            return (
                f"xl_ternlog_u32((uint32_t)({a}), (uint32_t)({b}), "
                f"(uint32_t)({c}), (uint32_t)({self.expr(imm)}))"
            )
        return xlc.Codegen.expr(self, e)


def _norm_red_op(op: str) -> str:
    if op == "sum":
        return "+"
    if op == "prod":
        return "*"
    return op


def _red_identity(op: str, dialect: str) -> str:
    op = _norm_red_op(op)
    if op == "+":
        return "0.0" if dialect == "wgsl" else "0.0f"
    if op == "*":
        return "1.0" if dialect == "wgsl" else "1.0f"
    if op == "max":
        return "-3.4028234e38" if dialect == "wgsl" else "-3.4028234e38f"
    if op == "min":
        return "3.4028234e38" if dialect == "wgsl" else "3.4028234e38f"
    raise xlc.XLError(f"unsupported 2-pass reduction op {op!r} (expected 'sum'/'+', 'prod'/'*', 'max', 'min')")


def _red_combine(op: str, a: str, b: str, dialect: str) -> str:
    op = _norm_red_op(op)
    return _red_expr(op, True, dialect).replace("_a", a).replace("_b", b)


def emit_cuda_reduce2pass(op: str = "sum", kernel_prefix: str = "xl_reduce2pass", block_size: int = 256) -> str:
    """Emit T4-verified 2-pass cross-block CUDA reduction (pass1 partials + pass2 final)."""
    ident = _red_identity(op, "cuda")
    cmb_thread = _red_combine(op, "acc", "x[i]", "cuda")
    cmb_s_thread = _red_combine(op, "acc", "scratch[i]", "cuda")
    cmb_tree = _red_combine(op, "smem[threadIdx.x]", "smem[threadIdx.x + s]", "cuda")
    return "\n".join([
        "// Auto-generated 2-pass cross-workgroup CUDA reduction (xlc_gpu, issue #38)",
        "#include <cuda_runtime.h>",
        "#include <math.h>",
        "",
        f'extern "C" __global__ void {kernel_prefix}_pass1(const float * __restrict__ x, float * __restrict__ scratch, unsigned int n) {{',
        f"  __shared__ float smem[{block_size}];",
        f"  float acc = {ident};",
        "  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;",
        "  unsigned int stride = blockDim.x * gridDim.x;",
        f"  for (unsigned int i = tid; i < n; i += stride) {{ acc = {cmb_thread}; }}",
        "  smem[threadIdx.x] = acc;",
        "  __syncthreads();",
        "  unsigned int _p = 1u; while ((_p << 1) < blockDim.x) _p <<= 1;",
        "  for (unsigned int s = _p; s > 0u; s >>= 1) {",
        f"    if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {{ smem[threadIdx.x] = {cmb_tree}; }}",
        "    __syncthreads();",
        "  }",
        "  if (threadIdx.x == 0u) { scratch[blockIdx.x] = smem[0]; }",
        "}",
        "",
        f'extern "C" __global__ void {kernel_prefix}_pass2(const float * __restrict__ scratch, float * __restrict__ out, unsigned int nblocks) {{',
        f"  __shared__ float smem[{block_size}];",
        f"  float acc = {ident};",
        f"  for (unsigned int i = threadIdx.x; i < nblocks; i += blockDim.x) {{ acc = {cmb_s_thread}; }}",
        "  smem[threadIdx.x] = acc;",
        "  __syncthreads();",
        "  unsigned int _p = 1u; while ((_p << 1) < blockDim.x) _p <<= 1;",
        "  for (unsigned int s = _p; s > 0u; s >>= 1) {",
        f"    if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {{ smem[threadIdx.x] = {cmb_tree}; }}",
        "    __syncthreads();",
        "  }",
        "  if (threadIdx.x == 0u) { out[0] = smem[0]; }",
        "}",
        "",
    ])


def emit_wgsl_reduce2pass(
    op: str = "sum",
    kernel_prefix: str = "xl_reduce2pass",
    wg_size: int = 64,
    binding_base: int = 0,
    namespace: Optional[bool] = None,
) -> str:
    """Emit WebGPU/WGSL 2-pass cross-workgroup reduction using a scratch storage buffer."""
    if wg_size <= 0 or (wg_size & (wg_size - 1)) != 0:
        raise xlc.XLError(f"emit_wgsl_reduce2pass: wg_size must be a positive power of 2, got {wg_size}")
    use_ns = (kernel_prefix != "xl_reduce2pass") if namespace is None else namespace
    if use_ns:
        sx = f"{kernel_prefix}_x"
        sscratch = f"{kernel_prefix}_scratch"
        sout = f"{kernel_prefix}_out"
        sparams = f"{kernel_prefix}_params"
        ssmem = f"{kernel_prefix}_smem"
    else:
        sx, sscratch, sout, sparams, ssmem = "x", "scratch", "out", "params", "smem"
    ident = _red_identity(op, "wgsl")
    cmb_thread = _red_combine(op, "acc", f"{sx}[i]", "wgsl")
    cmb_s_thread = _red_combine(op, "acc", f"{sscratch}[i]", "wgsl")
    cmb_tree = _red_combine(op, f"{ssmem}[lid.x]", f"{ssmem}[lid.x + s]", "wgsl")
    return "\n".join([
        "// Auto-generated 2-pass cross-workgroup WGSL reduction (xlc_gpu, issue #38)",
        f"@group(0) @binding({binding_base}) var<storage, read> {sx}: array<f32>;",
        f"@group(0) @binding({binding_base + 1}) var<storage, read_write> {sscratch}: array<f32>;",
        f"@group(0) @binding({binding_base + 2}) var<storage, read_write> {sout}: array<f32>;",
        f"@group(0) @binding({binding_base + 3}) var<uniform> {sparams}: vec4<u32>; // x=n, y=nwg",
        f"var<workgroup> {ssmem}: array<f32, {wg_size}>;",
        "",
        f"@compute @workgroup_size({wg_size})",
        f"fn {kernel_prefix}_pass1(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{",
        f"  var acc: f32 = {ident};",
        f"  let stride: u32 = {wg_size}u * nwg.x;",
        f"  for (var i: u32 = gid.x; i < {sparams}.x; i = i + stride) {{ acc = {cmb_thread}; }}",
        f"  {ssmem}[lid.x] = acc;",
        "  workgroupBarrier();",
        f"  for (var s: u32 = {wg_size}u >> 1u; s > 0u; s = s >> 1u) {{",
        f"    if (lid.x < s) {{ {ssmem}[lid.x] = {cmb_tree}; }}",
        "    workgroupBarrier();",
        "  }",
        f"  if (lid.x == 0u) {{ {sscratch}[wid.x] = {ssmem}[0]; }}",
        "}",
        "",
        f"@compute @workgroup_size({wg_size})",
        f"fn {kernel_prefix}_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {{",
        f"  var acc: f32 = {ident};",
        f"  for (var i: u32 = lid.x; i < {sparams}.y; i = i + {wg_size}u) {{ acc = {cmb_s_thread}; }}",
        f"  {ssmem}[lid.x] = acc;",
        "  workgroupBarrier();",
        f"  for (var s: u32 = {wg_size}u >> 1u; s > 0u; s = s >> 1u) {{",
        f"    if (lid.x < s) {{ {ssmem}[lid.x] = {cmb_tree}; }}",
        "    workgroupBarrier();",
        "  }",
        f"  if (lid.x == 0u) {{ {sout}[0] = {ssmem}[0]; }}",
        "}",
        "",
    ])


def _is_direct_array_reduction(loop: xlc.For, acc: str, op: str, env: dict[str, xlc.Type]) -> bool:
    """True strictly for `for i in 0..N { acc op= arr[i] }` (or `if arr[i] > acc { acc = arr[i] }`) on a 1D f32 array."""
    if not (isinstance(loop.start, xlc.Num) and not xlc.num_is_float(loop.start.raw) and int(loop.start.raw, 0) == 0):
        return False
    stmts = _stmts(loop.body)
    if len(stmts) != 1:
        return False

    def _direct_f32_elem(node: xlc.Node) -> Optional[str]:
        if not (isinstance(node, xlc.Index) and isinstance(node.base, xlc.Ident) and len(node.indices) == 1):
            return None
        ix = node.indices[0]
        if not (isinstance(ix, xlc.Ident) and ix.name == loop.var):
            return None
        arr_ty = env.get(node.base.name)
        if arr_ty is None or not arr_ty.is_array or len(arr_ty.dims) != 1 or arr_ty.base != "f32":
            return None
        return node.base.name

    st = stmts[0]
    if op in ("+", "*"):
        if not (isinstance(st, xlc.Assign) and isinstance(st.target, xlc.Ident) and st.target.name == acc):
            return False
        if st.op == f"{op}=":
            return _direct_f32_elem(st.expr) is not None
        if st.op == "=" and isinstance(st.expr, xlc.Bin) and st.expr.op == op:
            if isinstance(st.expr.left, xlc.Ident) and st.expr.left.name == acc:
                return _direct_f32_elem(st.expr.right) is not None
            if isinstance(st.expr.right, xlc.Ident) and st.expr.right.name == acc:
                return _direct_f32_elem(st.expr.left) is not None
        return False
    if op in ("max", "min"):
        if isinstance(st, xlc.Assign) and st.op == "=" and isinstance(st.target, xlc.Ident) and st.target.name == acc:
            e = st.expr
            want_fns = ("max", "fmax") if op == "max" else ("min", "fmin")
            if isinstance(e, xlc.Call) and e.name in want_fns and len(e.args) == 2:
                if isinstance(e.args[0], xlc.Ident) and e.args[0].name == acc:
                    return _direct_f32_elem(e.args[1]) is not None
                if isinstance(e.args[1], xlc.Ident) and e.args[1].name == acc:
                    return _direct_f32_elem(e.args[0]) is not None
            return False
        if not (isinstance(st, xlc.If) and st.otherwise is None and len(_stmts(st.then)) == 1):
            return False
        th = _stmts(st.then)[0]
        if not (isinstance(th, xlc.Assign) and th.op == "=" and isinstance(th.target, xlc.Ident) and th.target.name == acc):
            return False
        arr_name = _direct_f32_elem(th.expr)
        if arr_name is None or not isinstance(st.cond, xlc.Bin):
            return False
        c = st.cond
        want_gt = (op == "max")
        if c.op == (">" if want_gt else "<"):
            return isinstance(c.right, xlc.Ident) and c.right.name == acc and _direct_f32_elem(c.left) == arr_name
        if c.op == ("<" if want_gt else ">"):
            return isinstance(c.left, xlc.Ident) and c.left.name == acc and _direct_f32_elem(c.right) == arr_name
        return False
    return False


def _emit_auto_2pass_for_program(
    prog: xlc.Program,
    ck: xlc.Checker,
    target: str,
    wgsl_binding_base: int = 0,
) -> str:
    pm = ParMapper()
    pm.prog = prog
    pm.ck = ck
    chunks: list[str] = []
    cur_bind = wgsl_binding_base
    for d in prog.decls:
        if not (isinstance(d, xlc.Fn) and "export" in d.attrs and not d.generics):
            continue
        params, ret = ck.fns[d.name]
        if ret.base != "void":
            continue
        env = {n: t for n, t in params}
        pm._kernel_params = set(env)
        pm._private_arrays = set()
        eligible: list[ParInfo] = []
        for s in _stmts(d.body):
            if isinstance(s, xlc.Let):
                t = ck.resolve(s.type_ref) if s.type_ref is not None else getattr(s.expr, "ty", None)
                if t is not None:
                    env[s.name] = t
            elif isinstance(s, xlc.For):
                info = pm._classify_1d_strict(s, env)
                if info is not None and info.kind == "reduction" and info.op in ("+", "*", "max", "min"):
                    if (info.acc_type is None or info.acc_type.base == "f32") and info.acc is not None:
                        if _is_direct_array_reduction(s, info.acc, info.op, env):
                            eligible.append(info)
        for r_idx, info in enumerate(eligible):
            prefix = f"xl_{d.name}_2pass" if len(eligible) == 1 else f"xl_{d.name}_2pass_{r_idx}"
            if target == "cuda":
                chunks.append(emit_cuda_reduce2pass(info.op, kernel_prefix=prefix))
            else:
                chunks.append(emit_wgsl_reduce2pass(info.op, kernel_prefix=prefix, binding_base=cur_bind))
                cur_bind += 4
    return "\n".join(chunks)


# --------------------------------------------------------------------------

def _build_gpu_manifest(
    prog: "xlc.Program",
    ck: "xlc.Checker",
    target: str,
    cuda_graph: bool = False,
    certs: Optional[list[dict[str, Any]]] = None,
    specs: Optional[list[Any]] = None,
    skip_non_void: bool = False,
) -> list[dict[str, Any]]:
    cert_map: dict[str, dict[str, Any]] = {}
    if certs:
        for raw in certs:
            vc = xlc.verify_cert_payload(raw, error_cls=xlc.XLError)
            cert_map[xlc.safe_cert_symbol(vc["name"])] = vc
    manifest = []

    def _entry(name: str, params: list[tuple[str, xlc.Type]], ret: xlc.Type, d: xlc.Fn) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": name,
            "target": target,
            "ret": str(ret),
            "args": [
                {
                    "name": n,
                    "type": str(t),
                    "base": t.base,
                    "dims": list(t.dims),
                    "len": t.flat if (t.is_array and t.is_static_shape) else (None if t.is_array else 1),
                    "array": t.is_array,
                    "dynamic": t.is_dynamic,
                }
                for n, t in params
            ],
        }
        if "packed" in d.attrs:
            entry["packed"] = d.attrs["packed"][0].value if d.attrs["packed"] else "raw"
        if "warp_reduce" in d.attrs:
            entry["warp_reduce"] = int(ck.eval_const(d.attrs["warp_reduce"][0])) if d.attrs["warp_reduce"] else 32
        if "kulisch" in d.attrs:
            entry["kulisch"] = True
        if "pure" in d.attrs:
            entry["pure"] = True
        if "no_alloc" in d.attrs:
            entry["no_alloc"] = True
        if "no_io" in d.attrs:
            entry["no_io"] = True
        if "prop" in d.attrs:
            entry["prop"] = True
        if "certified" in d.attrs and cert_map:
            cname = ck.fn_cert_names.get(d.name)
            if cname is not None:
                vc = cert_map[xlc.safe_cert_symbol(cname)]
            elif len(cert_map) == 1:
                vc = next(iter(cert_map.values()))
            else:
                vc = None
            if vc is not None:
                entry["certified"] = {
                    "name": vc["name"],
                    "sha256": vc["sha256"],
                    "sup_bound": vc["sup_bound"],
                    "domain": vc["domain"],
                }
        if cuda_graph and target == "cuda":
            entry["cuda_graph"] = True
        return entry

    for d in prog.decls:
        if isinstance(d, xlc.Fn) and "export" in d.attrs and not d.generics:
            params, ret = ck.fns[d.name]
            if skip_non_void and ret.base != "void":
                continue
            manifest.append(_entry(d.name, params, ret, d))
    for fn, _binds, sname, params, ret in (specs or []):
        if "export" in fn.attrs:
            if skip_non_void and ret.base != "void":
                continue
            manifest.append(_entry(sname, params, ret, fn))
    return manifest


def compile_gpu_source(
    src: str = "",
    target: str = "wgsl",
    host: bool = False,
    cuda_graph: bool = False,
    reduce2pass: Optional[str] = None,
    auto_2pass: bool = False,
    skip_non_void: bool = False,
    path: Optional[str] = None,
    source_dir: Optional[str] = None,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    sources: dict[str, str] = {}
    inc_list = [os.fspath(d) for d in (include_dirs or [])]
    if path is not None:
        prog = xlc.load_modules(path, sources, include_dirs=inc_list or None)
    else:
        parsed = xlc.Parser(xlc.lex(src)).parse()
        imports = [d for d in parsed.decls if isinstance(d, xlc.Import)]
        if imports:
            if source_dir is None and not inc_list:
                imp = imports[0]
                raise xlc.XLError(
                    "import needs a file to resolve against: pass path=..., source_dir=..., or include_dirs=...",
                    imp.line, imp.col,
                )
            search_dirs: list[str] = []
            if source_dir is not None:
                search_dirs.append(os.fspath(source_dir))
            for d in inc_list:
                if d not in search_dirs:
                    search_dirs.append(d)
            lib_dir = str(xlc.find_lib_dir())
            if lib_dir not in search_dirs:
                search_dirs.append(lib_dir)
            decls: list[Any] = []
            seen_files: set[str] = set()
            for imp in imports:
                candidates = [os.path.normpath(os.path.join(sd, imp.name + ".xl")) for sd in search_dirs]
                mod_path = next((c for c in candidates if os.path.isfile(c)), None)
                if mod_path is None:
                    raise xlc.XLError(
                        f"cannot import {imp.name!r}: not found (searched: {', '.join(candidates)})",
                        imp.line, imp.col,
                    )
                mod_sources: dict[str, str] = {}
                mod_prog = xlc.load_modules(mod_path, mod_sources, include_dirs=inc_list or None)
                for md in mod_prog.decls:
                    f_key = os.path.normcase(os.path.abspath(md.file)) if getattr(md, "file", None) else None
                    if f_key is not None and f_key in seen_files:
                        continue
                    decls.append(md)
                for p in mod_sources:
                    seen_files.add(os.path.normcase(os.path.abspath(p)))
            decls.extend(d for d in parsed.decls if not isinstance(d, xlc.Import))
            prog = xlc.Program(decls)
        else:
            prog = parsed
    ck = xlc.Checker(prog)
    ck.check()
    verified_certs = xlc._validate_program_certs(
        ck,
        certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    if target == "wgsl":
        cg: xlc.Codegen = WGSLCodegen(prog, ck)
        cg.certs = verified_certs
        cg.skip_non_void = skip_non_void  # type: ignore[attr-defined]
    elif target == "cuda":
        cg = CUDACodegen(prog, ck)
        cg.host = host
        cg.cuda_graph = cuda_graph
        cg.certs = verified_certs
        cg.skip_non_void = skip_non_void  # type: ignore[attr-defined]
    else:
        raise xlc.XLError(f"unknown GPU target {target!r} (expected 'wgsl' or 'cuda')")
    code = cg.generate()
    if reduce2pass:
        r2p = emit_cuda_reduce2pass(reduce2pass) if target == "cuda" else emit_wgsl_reduce2pass(reduce2pass)
        code = code + "\n" + r2p
    if auto_2pass:
        wgsl_base = 0
        if target == "wgsl":
            max_root_args = max(
                (len(ck.fns[d.name][0]) for d in prog.decls if isinstance(d, xlc.Fn) and "export" in d.attrs and not d.generics),
                default=0,
            )
            spec_args = max((len(p) for fn, _, _, p, _ in cg.specializations() if "export" in fn.attrs), default=0)
            wgsl_base = max(4 if reduce2pass else 0, max_root_args, spec_args)
        extra = _emit_auto_2pass_for_program(prog, ck, target, wgsl_binding_base=wgsl_base)
        if extra:
            code = code + "\n" + extra
    manifest = _build_gpu_manifest(
        prog, ck, target, cuda_graph=cuda_graph, certs=verified_certs, specs=cg.specializations(),
        skip_non_void=skip_non_void,
    )
    return code, manifest


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="XL GPU codegen v2.0 (WGSL / CUDA)")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--target", choices=["wgsl", "cuda"], default="wgsl")
    ap.add_argument("-I", "--include-dir", action="append", default=[],
                    help="additional directory to search for `import` modules (repeatable)")
    ap.add_argument("--host", action="store_true",
                    help="cuda: also emit the host launchers (allocate, launch, copy back)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="cuda: also emit CUDA Graphs capture/replay/destroy wrappers")
    ap.add_argument("--reduce2pass", choices=["sum", "prod", "max", "min"], default=None,
                    help="also emit 2-pass cross-workgroup reduction kernels (issue #38)")
    ap.add_argument("--auto-2pass", action="store_true",
                    help="automatically emit 2-pass cross-workgroup kernels for exported f32 reductions")
    ap.add_argument("--skip-non-void", action="store_true",
                    help="skip non-void @export functions (emit as __device__ helpers in CUDA, omit from WGSL roots)")
    ap.add_argument("--cert-json", action="append", default=[],
                    help="kernel-forge Bernstein cert JSON to verify and embed (repeatable)")
    ap.add_argument("--cert-pubkey", help="expected Ed25519 public key (hex or path)")
    ap.add_argument("--require-cert-sig", action="store_true",
                    help="require valid Ed25519 signature on embedded certs")
    ap.add_argument("--manifest")
    args = ap.parse_args(argv)
    if args.host and args.target != "cuda":
        raise xlc.XLError("--host is implemented for the cuda target only (the WebGPU host side would be JavaScript)")
    if args.cuda_graph and args.target != "cuda":
        raise xlc.XLError("--cuda-graph is implemented for the cuda target only")
    pub = args.cert_pubkey
    if pub and os.path.isfile(pub):
        with open(pub, "r", encoding="utf-8") as pf:
            pub = pf.read().strip()
    certs = [
        xlc.load_and_verify_cert(
            p, error_cls=xlc.XLError,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        for p in args.cert_json
    ]
    code, manifest = compile_gpu_source(
        target=args.target,
        host=args.host,
        cuda_graph=args.cuda_graph,
        reduce2pass=args.reduce2pass,
        auto_2pass=args.auto_2pass,
        skip_non_void=args.skip_non_void,
        path=args.input,
        include_dirs=args.include_dir or None,
        certs=certs or None,
        require_certs=True,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
    )
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(code)
    if args.manifest:
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump({"target": args.target, "output": args.output, "kernels": manifest}, f, indent=2)
    print(f"xlc_gpu: {args.input} -> {args.output} [{args.target}]")
    return 0


def cli() -> int:
    """Console-script entry point installed as xlc-gpu."""
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(cli())
