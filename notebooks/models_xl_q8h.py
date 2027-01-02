#!/usr/bin/env python3
"""Clean-room MIT Q8 + block-FWHT Hadamard backend for notebooks/models_xl.py.

Stores every 2D matmul weight matrix (incl. tied embed/lm_head) as symmetric int8
in the unnormalized Sylvester Walsh-Hadamard basis with per-group float32 scales
folding 1/group so runtime FWHT butterflies require zero multiplications:

  - Qwen2.5-0.5B-Instruct (group=64, incl. tied embed/lm_head):
      471.0 MiB int8 + 29.4 MiB f32 scales + 0.5 MiB f32 norms/biases = 501.0 MiB
      (-46.8% vs XL BF16 942.3 MiB, -73.4% vs FP32 1884.6 MiB).
  - Pure portable XL (no custom C intrinsics, no Apache-2.0 code).
  - Decode uses MR=4 blocked i8->f32 matvec; prefill uses Order-B MR=4xTB=6 with
    per-4-row wtmp unpack (zero per-group horizontal reductions inside k-loops),
    plus silu_tpose_batch and parallel attention_batch.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xlc  # noqa: E402
from models_xl import (  # noqa: E402
    Config,
    _PREFILL_TB,
    _smax_pad,
    layer_types,
    layout,
)

_CACHE_MAGIC = b"XLQ8H001"
_CACHE_HDR_LEN = struct.Struct("<I")
_STRUCTURAL_CFG_SKIP = ("name", "SMAX")

_Q8H_VNNI_H = r"""/* Clean-room MIT AVX-512 VNNI (vpdpbusd) helper for models_xl_q8h.py.
 * Zero extra weight bytes: subtracts dpbusd(v128, w) once per weight group
 * and reuses across all TB tokens. Guarded by __AVX512VNNI__ for portability.
 */
#ifndef XL_Q8H_VNNI_H
#define XL_Q8H_VNNI_H

#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

static inline void xl_q8h_quant_u8_g64(
    uint8_t *restrict xu, float *restrict xs,
    const float *restrict x, size_t N) {
    const size_t ng = N / 64;
    const __m512i vabs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 v127 = _mm512_set1_ps(127.0f);
    const __m512 vm127 = _mm512_set1_ps(-127.0f);
    const __m512i v128i = _mm512_set1_epi32(128);
    const __m512i v128b = _mm512_set1_epi8((char)128);
    for (size_t g = 0; g < ng; ++g) {
        const size_t kb = g * 64;
        const __m512 x0 = _mm512_loadu_ps(x + kb);
        const __m512 x1 = _mm512_loadu_ps(x + kb + 16);
        const __m512 x2 = _mm512_loadu_ps(x + kb + 32);
        const __m512 x3 = _mm512_loadu_ps(x + kb + 48);
        const __m512 mx = _mm512_max_ps(
            _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), vabs_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), vabs_mask))),
            _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x2), vabs_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x3), vabs_mask))));
        const float amax = _mm512_reduce_max_ps(mx);
        if (!(amax > 0.0f)) {
            xs[g] = 0.0f;
            _mm512_storeu_si512(xu + kb, v128b);
            continue;
        }
        xs[g] = amax * (1.0f / 127.0f);
        const __m512 vinv = _mm512_set1_ps(127.0f / amax);
        const __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x0, vinv)))), v128i);
        const __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x1, vinv)))), v128i);
        const __m512i q2 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x2, vinv)))), v128i);
        const __m512i q3 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x3, vinv)))), v128i);
        _mm_storeu_si128((__m128i *)(xu + kb),      _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(xu + kb + 16), _mm512_cvtepi32_epi8(q1));
        _mm_storeu_si128((__m128i *)(xu + kb + 32), _mm512_cvtepi32_epi8(q2));
        _mm_storeu_si128((__m128i *)(xu + kb + 48), _mm512_cvtepi32_epi8(q3));
    }
}

static inline void xl_q8h_vnni_mv_g64(
    float *restrict out, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict x, size_t M, size_t N) {
    const size_t ng = N / 64;
    static _Thread_local uint8_t *tl_xu = NULL;
    static _Thread_local size_t tl_xu_cap = 0;
    static _Thread_local float *tl_xs = NULL;
    static _Thread_local size_t tl_xs_cap = 0;
    if (N > tl_xu_cap) {
        uint8_t *p = (uint8_t *)realloc(tl_xu, N);
        if (!p) abort();
        tl_xu = p; tl_xu_cap = N;
    }
    if (ng > tl_xs_cap) {
        float *p = (float *)realloc(tl_xs, ng * sizeof(float));
        if (!p) abort();
        tl_xs = p; tl_xs_cap = ng;
    }
    uint8_t *const xu = tl_xu;
    float *const xs = tl_xs;
    xl_q8h_quant_u8_g64(xu, xs, x, N);

    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i zero = _mm512_setzero_si512();
    const size_t mg = M / 4;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t ig = 0; ig < mg; ++ig) {
        const size_t i0 = ig * 4;
        const int8_t *w0 = wq + i0 * N;
        const int8_t *w1 = w0 + N;
        const int8_t *w2 = w1 + N;
        const int8_t *w3 = w2 + N;
        const float *s0 = ws + i0 * ng;
        const float *s1 = s0 + ng;
        const float *s2 = s1 + ng;
        const float *s3 = s2 + ng;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; ++g) {
            const size_t kb = g * 64;
            const __m512i xv = _mm512_loadu_si512(xu + kb);
            const float xsv = xs[g];
            const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
            const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
            const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
            const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr0), _mm512_dpbusd_epi32(zero, v128, wr0))), _mm512_set1_ps(s0[g] * xsv), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr1), _mm512_dpbusd_epi32(zero, v128, wr1))), _mm512_set1_ps(s1[g] * xsv), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr2), _mm512_dpbusd_epi32(zero, v128, wr2))), _mm512_set1_ps(s2[g] * xsv), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr3), _mm512_dpbusd_epi32(zero, v128, wr3))), _mm512_set1_ps(s3[g] * xsv), a3);
        }
        out[i0]     = _mm512_reduce_add_ps(a0);
        out[i0 + 1] = _mm512_reduce_add_ps(a1);
        out[i0 + 2] = _mm512_reduce_add_ps(a2);
        out[i0 + 3] = _mm512_reduce_add_ps(a3);
    }
    const size_t rem = mg * 4;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t i = rem; i < M; ++i) {
        const int8_t *wi = wq + i * N;
        const float *si = ws + i * ng;
        __m512 a = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; ++g) {
            const size_t kb = g * 64;
            const __m512i xv = _mm512_loadu_si512(xu + kb);
            const __m512i wr = _mm512_loadu_si512(wi + kb);
            a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr), _mm512_dpbusd_epi32(zero, v128, wr))), _mm512_set1_ps(si[g] * xs[g]), a);
        }
        out[i] = _mm512_reduce_add_ps(a);
    }
}

static inline void xl_q8h_vnni_mm_g64(
    float *restrict out, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    if (ntok_p == 0 || M == 0 || N == 0) return;
    enum { G_TILE = 256, G_TILE_WB = 64, T_TILE = 64, WSUM_EXACT_THRESH = 524288 };
    const size_t ng = N / 64;
    const size_t xu_need = ntok_p * N;
    const size_t xs_need = ntok_p * ng;
    static _Thread_local uint8_t *tl_xub = NULL;
    static _Thread_local size_t tl_xub_cap = 0;
    static _Thread_local float *tl_xsb = NULL;
    static _Thread_local size_t tl_xsb_cap = 0;
    if (xu_need > tl_xub_cap) {
        uint8_t *p = (uint8_t *)realloc(tl_xub, xu_need);
        if (!p) abort();
        tl_xub = p; tl_xub_cap = xu_need;
    }
    if (xs_need > tl_xsb_cap) {
        float *p = (float *)realloc(tl_xsb, xs_need * sizeof(float));
        if (!p) abort();
        tl_xsb = p; tl_xsb_cap = xs_need;
    }
    uint8_t *const xu_b = tl_xub;
    float *const xs_b = tl_xsb;

    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i zero = _mm512_setzero_si512();
    const size_t mg = M / 4;
    const size_t rem = mg * 4;

    #ifdef _OPENMP
    #pragma omp parallel if (M >= 16 || ntok_p >= 8)
    #endif
    {
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t t = 0; t < ntok_p; ++t) {
            xl_q8h_quant_u8_g64(xu_b + t * N, xs_b + t * ng, x + t * N, N);
        }

        __attribute__((aligned(64))) float wbias[4][G_TILE];
        __attribute__((aligned(64))) __m512i wb_exact[4][G_TILE_WB];

        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t ig = 0; ig < mg; ++ig) {
            const size_t i0 = ig * 4;
            const int8_t *w0 = wq + i0 * N;
            const int8_t *w1 = w0 + N;
            const int8_t *w2 = w1 + N;
            const int8_t *w3 = w2 + N;
            const float *s0 = ws + i0 * ng;
            const float *s1 = s0 + ng;
            const float *s2 = s1 + ng;
            const float *s3 = s2 + ng;

            for (size_t g0 = 0; g0 < ng; g0 += G_TILE) {
                const size_t glen = (ng - g0 < G_TILE) ? (ng - g0) : G_TILE;
                int need_exact = 0;
                for (size_t gg = 0; gg < glen; ++gg) {
                    const size_t g = g0 + gg;
                    const size_t kb = g * 64;
                    const int32_t ws_i0 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w0 + kb)));
                    const int32_t ws_i1 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w1 + kb)));
                    const int32_t ws_i2 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w2 + kb)));
                    const int32_t ws_i3 = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w3 + kb)));
                    if (ws_i0 > WSUM_EXACT_THRESH || ws_i0 < -WSUM_EXACT_THRESH ||
                        ws_i1 > WSUM_EXACT_THRESH || ws_i1 < -WSUM_EXACT_THRESH ||
                        ws_i2 > WSUM_EXACT_THRESH || ws_i2 < -WSUM_EXACT_THRESH ||
                        ws_i3 > WSUM_EXACT_THRESH || ws_i3 < -WSUM_EXACT_THRESH) {
                        need_exact = 1;
                    }
                    wbias[0][gg] = s0[g] * (float)ws_i0;
                    wbias[1][gg] = s1[g] * (float)ws_i1;
                    wbias[2][gg] = s2[g] * (float)ws_i2;
                    wbias[3][gg] = s3[g] * (float)ws_i3;
                }

                if (!need_exact) {
                    /* Fast path: Hadamard/zero-mean weights. Factor v128 bias out of the inner
                     * loop (eliminating vpsubd per group: 3 P0/P5 ops/64-MAC instead of 4) and
                     * subtract via 16-wide AVX-512 dot product over wbias[r] * xs[t]. */
                    for (size_t t0 = 0; t0 < ntok_p; t0 += T_TILE) {
                        const size_t t_end = (ntok_p - t0 < T_TILE) ? ntok_p : (t0 + T_TILE);
                        size_t b = t0;
                        for (; b + 4 <= t_end; b += 4) {
                            __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
                            __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
                            __m512 a20=_mm512_setzero_ps(), a21=_mm512_setzero_ps(), a22=_mm512_setzero_ps(), a23=_mm512_setzero_ps();
                            __m512 a30=_mm512_setzero_ps(), a31=_mm512_setzero_ps(), a32=_mm512_setzero_ps(), a33=_mm512_setzero_ps();
                            for (size_t gg = 0; gg < glen; ++gg) {
                                const size_t g = g0 + gg;
                                const size_t kb = g * 64;
                                const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
                                const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
                                const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
                                const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
                                const float ws0 = s0[g], ws1 = s1[g], ws2 = s2[g], ws3 = s3[g];
                                #define XL_VNNI_FSTEP(t) do { \
                                    const __m512i xv = _mm512_loadu_si512(xu_b + (b + (t)) * N + kb); \
                                    const float xsv = xs_b[(b + (t)) * ng + g]; \
                                    a0##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr0)), _mm512_set1_ps(ws0 * xsv), a0##t); \
                                    a1##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr1)), _mm512_set1_ps(ws1 * xsv), a1##t); \
                                    a2##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr2)), _mm512_set1_ps(ws2 * xsv), a2##t); \
                                    a3##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr3)), _mm512_set1_ps(ws3 * xsv), a3##t); \
                                } while (0)
                                XL_VNNI_FSTEP(0); XL_VNNI_FSTEP(1); XL_VNNI_FSTEP(2); XL_VNNI_FSTEP(3);
                                #undef XL_VNNI_FSTEP
                            }
                            __m512 b00=_mm512_setzero_ps(), b01=_mm512_setzero_ps(), b02=_mm512_setzero_ps(), b03=_mm512_setzero_ps();
                            __m512 b10=_mm512_setzero_ps(), b11=_mm512_setzero_ps(), b12=_mm512_setzero_ps(), b13=_mm512_setzero_ps();
                            __m512 b20=_mm512_setzero_ps(), b21=_mm512_setzero_ps(), b22=_mm512_setzero_ps(), b23=_mm512_setzero_ps();
                            __m512 b30=_mm512_setzero_ps(), b31=_mm512_setzero_ps(), b32=_mm512_setzero_ps(), b33=_mm512_setzero_ps();
                            const float *xs0 = xs_b + (b + 0) * ng + g0;
                            const float *xs1 = xs_b + (b + 1) * ng + g0;
                            const float *xs2 = xs_b + (b + 2) * ng + g0;
                            const float *xs3 = xs_b + (b + 3) * ng + g0;
                            size_t gg = 0;
                            for (; gg + 16 <= glen; gg += 16) {
                                const __m512 w0v = _mm512_load_ps(&wbias[0][gg]);
                                const __m512 w1v = _mm512_load_ps(&wbias[1][gg]);
                                const __m512 w2v = _mm512_load_ps(&wbias[2][gg]);
                                const __m512 w3v = _mm512_load_ps(&wbias[3][gg]);
                                const __m512 x0v = _mm512_loadu_ps(xs0 + gg);
                                const __m512 x1v = _mm512_loadu_ps(xs1 + gg);
                                const __m512 x2v = _mm512_loadu_ps(xs2 + gg);
                                const __m512 x3v = _mm512_loadu_ps(xs3 + gg);
                                b00=_mm512_fmadd_ps(w0v,x0v,b00); b01=_mm512_fmadd_ps(w0v,x1v,b01); b02=_mm512_fmadd_ps(w0v,x2v,b02); b03=_mm512_fmadd_ps(w0v,x3v,b03);
                                b10=_mm512_fmadd_ps(w1v,x0v,b10); b11=_mm512_fmadd_ps(w1v,x1v,b11); b12=_mm512_fmadd_ps(w1v,x2v,b12); b13=_mm512_fmadd_ps(w1v,x3v,b13);
                                b20=_mm512_fmadd_ps(w2v,x0v,b20); b21=_mm512_fmadd_ps(w2v,x1v,b21); b22=_mm512_fmadd_ps(w2v,x2v,b22); b23=_mm512_fmadd_ps(w2v,x3v,b23);
                                b30=_mm512_fmadd_ps(w3v,x0v,b30); b31=_mm512_fmadd_ps(w3v,x1v,b31); b32=_mm512_fmadd_ps(w3v,x2v,b32); b33=_mm512_fmadd_ps(w3v,x3v,b33);
                            }
                            if (gg < glen) {
                                const __mmask16 km = (__mmask16)((1u << (glen - gg)) - 1u);
                                const __m512 w0v = _mm512_maskz_load_ps(km, &wbias[0][gg]);
                                const __m512 w1v = _mm512_maskz_load_ps(km, &wbias[1][gg]);
                                const __m512 w2v = _mm512_maskz_load_ps(km, &wbias[2][gg]);
                                const __m512 w3v = _mm512_maskz_load_ps(km, &wbias[3][gg]);
                                const __m512 x0v = _mm512_maskz_loadu_ps(km, xs0 + gg);
                                const __m512 x1v = _mm512_maskz_loadu_ps(km, xs1 + gg);
                                const __m512 x2v = _mm512_maskz_loadu_ps(km, xs2 + gg);
                                const __m512 x3v = _mm512_maskz_loadu_ps(km, xs3 + gg);
                                b00=_mm512_fmadd_ps(w0v,x0v,b00); b01=_mm512_fmadd_ps(w0v,x1v,b01); b02=_mm512_fmadd_ps(w0v,x2v,b02); b03=_mm512_fmadd_ps(w0v,x3v,b03);
                                b10=_mm512_fmadd_ps(w1v,x0v,b10); b11=_mm512_fmadd_ps(w1v,x1v,b11); b12=_mm512_fmadd_ps(w1v,x2v,b12); b13=_mm512_fmadd_ps(w1v,x3v,b13);
                                b20=_mm512_fmadd_ps(w2v,x0v,b20); b21=_mm512_fmadd_ps(w2v,x1v,b21); b22=_mm512_fmadd_ps(w2v,x2v,b22); b23=_mm512_fmadd_ps(w2v,x3v,b23);
                                b30=_mm512_fmadd_ps(w3v,x0v,b30); b31=_mm512_fmadd_ps(w3v,x1v,b31); b32=_mm512_fmadd_ps(w3v,x2v,b32); b33=_mm512_fmadd_ps(w3v,x3v,b33);
                            }
                            #define XL_VNNI_EMIT(r, t) do { \
                                const float v = _mm512_reduce_add_ps(_mm512_sub_ps(a##r##t, b##r##t)); \
                                if (g0 == 0) out[(i0 + (r)) * sp + b + (t)] = v; \
                                else out[(i0 + (r)) * sp + b + (t)] += v; \
                            } while (0)
                            XL_VNNI_EMIT(0,0); XL_VNNI_EMIT(0,1); XL_VNNI_EMIT(0,2); XL_VNNI_EMIT(0,3);
                            XL_VNNI_EMIT(1,0); XL_VNNI_EMIT(1,1); XL_VNNI_EMIT(1,2); XL_VNNI_EMIT(1,3);
                            XL_VNNI_EMIT(2,0); XL_VNNI_EMIT(2,1); XL_VNNI_EMIT(2,2); XL_VNNI_EMIT(2,3);
                            XL_VNNI_EMIT(3,0); XL_VNNI_EMIT(3,1); XL_VNNI_EMIT(3,2); XL_VNNI_EMIT(3,3);
                            #undef XL_VNNI_EMIT
                        }
                        if (b < t_end) {
                            const size_t nt = t_end - b;
                            __m512 at[4][3];
                            for (size_t r = 0; r < 4; ++r)
                                for (size_t lt = 0; lt < nt; ++lt)
                                    at[r][lt] = _mm512_setzero_ps();
                            for (size_t gg = 0; gg < glen; ++gg) {
                                const size_t g = g0 + gg;
                                const size_t kb = g * 64;
                                const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
                                const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
                                const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
                                const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
                                const float ws0 = s0[g], ws1 = s1[g], ws2 = s2[g], ws3 = s3[g];
                                for (size_t lt = 0; lt < nt; ++lt) {
                                    const __m512i xv = _mm512_loadu_si512(xu_b + (b + lt) * N + kb);
                                    const float xsv = xs_b[(b + lt) * ng + g];
                                    at[0][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr0)), _mm512_set1_ps(ws0 * xsv), at[0][lt]);
                                    at[1][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr1)), _mm512_set1_ps(ws1 * xsv), at[1][lt]);
                                    at[2][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr2)), _mm512_set1_ps(ws2 * xsv), at[2][lt]);
                                    at[3][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xv, wr3)), _mm512_set1_ps(ws3 * xsv), at[3][lt]);
                                }
                            }
                            for (size_t lt = 0; lt < nt; ++lt) {
                                const float *xst = xs_b + (b + lt) * ng + g0;
                                __m512 bt0=_mm512_setzero_ps(), bt1=_mm512_setzero_ps(), bt2=_mm512_setzero_ps(), bt3=_mm512_setzero_ps();
                                size_t gg = 0;
                                for (; gg + 16 <= glen; gg += 16) {
                                    const __m512 xv = _mm512_loadu_ps(xst + gg);
                                    bt0 = _mm512_fmadd_ps(_mm512_load_ps(&wbias[0][gg]), xv, bt0);
                                    bt1 = _mm512_fmadd_ps(_mm512_load_ps(&wbias[1][gg]), xv, bt1);
                                    bt2 = _mm512_fmadd_ps(_mm512_load_ps(&wbias[2][gg]), xv, bt2);
                                    bt3 = _mm512_fmadd_ps(_mm512_load_ps(&wbias[3][gg]), xv, bt3);
                                }
                                if (gg < glen) {
                                    const __mmask16 km = (__mmask16)((1u << (glen - gg)) - 1u);
                                    const __m512 xv = _mm512_maskz_loadu_ps(km, xst + gg);
                                    bt0 = _mm512_fmadd_ps(_mm512_maskz_load_ps(km, &wbias[0][gg]), xv, bt0);
                                    bt1 = _mm512_fmadd_ps(_mm512_maskz_load_ps(km, &wbias[1][gg]), xv, bt1);
                                    bt2 = _mm512_fmadd_ps(_mm512_maskz_load_ps(km, &wbias[2][gg]), xv, bt2);
                                    bt3 = _mm512_fmadd_ps(_mm512_maskz_load_ps(km, &wbias[3][gg]), xv, bt3);
                                }
                                const float v0 = _mm512_reduce_add_ps(_mm512_sub_ps(at[0][lt], bt0));
                                const float v1 = _mm512_reduce_add_ps(_mm512_sub_ps(at[1][lt], bt1));
                                const float v2 = _mm512_reduce_add_ps(_mm512_sub_ps(at[2][lt], bt2));
                                const float v3 = _mm512_reduce_add_ps(_mm512_sub_ps(at[3][lt], bt3));
                                if (g0 == 0) {
                                    out[(i0+0)*sp+b+lt]=v0; out[(i0+1)*sp+b+lt]=v1;
                                    out[(i0+2)*sp+b+lt]=v2; out[(i0+3)*sp+b+lt]=v3;
                                } else {
                                    out[(i0+0)*sp+b+lt]+=v0; out[(i0+1)*sp+b+lt]+=v1;
                                    out[(i0+2)*sp+b+lt]+=v2; out[(i0+3)*sp+b+lt]+=v3;
                                }
                            }
                        }
                    }
                } else {
                    /* Exact int32-sub fallback for strongly biased / constant weight rows:
                     * precomputes wb_exact once per G_TILE_WB chunk and reuses across all tokens. */
                    const size_t g_end = g0 + glen;
                    for (size_t gb0 = g0; gb0 < g_end; gb0 += G_TILE_WB) {
                        const size_t gblen = (g_end - gb0 < G_TILE_WB) ? (g_end - gb0) : G_TILE_WB;
                        for (size_t gg = 0; gg < gblen; ++gg) {
                            const size_t kb = (gb0 + gg) * 64;
                            wb_exact[0][gg] = _mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w0 + kb));
                            wb_exact[1][gg] = _mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w1 + kb));
                            wb_exact[2][gg] = _mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w2 + kb));
                            wb_exact[3][gg] = _mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(w3 + kb));
                        }
                        for (size_t t0 = 0; t0 < ntok_p; t0 += T_TILE) {
                            const size_t t_end = (ntok_p - t0 < T_TILE) ? ntok_p : (t0 + T_TILE);
                            size_t b = t0;
                            for (; b + 4 <= t_end; b += 4) {
                                __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
                                __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
                                __m512 a20=_mm512_setzero_ps(), a21=_mm512_setzero_ps(), a22=_mm512_setzero_ps(), a23=_mm512_setzero_ps();
                                __m512 a30=_mm512_setzero_ps(), a31=_mm512_setzero_ps(), a32=_mm512_setzero_ps(), a33=_mm512_setzero_ps();
                                for (size_t gg = 0; gg < gblen; ++gg) {
                                    const size_t g = gb0 + gg;
                                    const size_t kb = g * 64;
                                    const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
                                    const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
                                    const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
                                    const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
                                    const __m512i b0 = wb_exact[0][gg], b1 = wb_exact[1][gg];
                                    const __m512i b2 = wb_exact[2][gg], b3 = wb_exact[3][gg];
                                    const float ws0 = s0[g], ws1 = s1[g], ws2 = s2[g], ws3 = s3[g];
                                    #define XL_VNNI_ESTEP(t) do { \
                                        const __m512i xv = _mm512_loadu_si512(xu_b + (b + (t)) * N + kb); \
                                        const float xsv = xs_b[(b + (t)) * ng + g]; \
                                        a0##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr0), b0)), _mm512_set1_ps(ws0 * xsv), a0##t); \
                                        a1##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr1), b1)), _mm512_set1_ps(ws1 * xsv), a1##t); \
                                        a2##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr2), b2)), _mm512_set1_ps(ws2 * xsv), a2##t); \
                                        a3##t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr3), b3)), _mm512_set1_ps(ws3 * xsv), a3##t); \
                                    } while (0)
                                    XL_VNNI_ESTEP(0); XL_VNNI_ESTEP(1); XL_VNNI_ESTEP(2); XL_VNNI_ESTEP(3);
                                    #undef XL_VNNI_ESTEP
                                }
                                #define XL_VNNI_EEMIT(r, t) do { \
                                    const float v = _mm512_reduce_add_ps(a##r##t); \
                                    if (gb0 == 0) out[(i0 + (r)) * sp + b + (t)] = v; \
                                    else out[(i0 + (r)) * sp + b + (t)] += v; \
                                } while (0)
                                XL_VNNI_EEMIT(0,0); XL_VNNI_EEMIT(0,1); XL_VNNI_EEMIT(0,2); XL_VNNI_EEMIT(0,3);
                                XL_VNNI_EEMIT(1,0); XL_VNNI_EEMIT(1,1); XL_VNNI_EEMIT(1,2); XL_VNNI_EEMIT(1,3);
                                XL_VNNI_EEMIT(2,0); XL_VNNI_EEMIT(2,1); XL_VNNI_EEMIT(2,2); XL_VNNI_EEMIT(2,3);
                                XL_VNNI_EEMIT(3,0); XL_VNNI_EEMIT(3,1); XL_VNNI_EEMIT(3,2); XL_VNNI_EEMIT(3,3);
                                #undef XL_VNNI_EEMIT
                            }
                            if (b < t_end) {
                                const size_t nt = t_end - b;
                                __m512 at[4][3];
                                for (size_t r = 0; r < 4; ++r)
                                    for (size_t lt = 0; lt < nt; ++lt)
                                        at[r][lt] = _mm512_setzero_ps();
                                for (size_t gg = 0; gg < gblen; ++gg) {
                                    const size_t g = gb0 + gg;
                                    const size_t kb = g * 64;
                                    const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
                                    const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
                                    const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
                                    const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
                                    const __m512i b0 = wb_exact[0][gg], b1 = wb_exact[1][gg];
                                    const __m512i b2 = wb_exact[2][gg], b3 = wb_exact[3][gg];
                                    const float ws0 = s0[g], ws1 = s1[g], ws2 = s2[g], ws3 = s3[g];
                                    for (size_t lt = 0; lt < nt; ++lt) {
                                        const __m512i xv = _mm512_loadu_si512(xu_b + (b + lt) * N + kb);
                                        const float xsv = xs_b[(b + lt) * ng + g];
                                        at[0][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr0), b0)), _mm512_set1_ps(ws0 * xsv), at[0][lt]);
                                        at[1][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr1), b1)), _mm512_set1_ps(ws1 * xsv), at[1][lt]);
                                        at[2][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr2), b2)), _mm512_set1_ps(ws2 * xsv), at[2][lt]);
                                        at[3][lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr3), b3)), _mm512_set1_ps(ws3 * xsv), at[3][lt]);
                                    }
                                }
                                for (size_t lt = 0; lt < nt; ++lt) {
                                    const float v0 = _mm512_reduce_add_ps(at[0][lt]);
                                    const float v1 = _mm512_reduce_add_ps(at[1][lt]);
                                    const float v2 = _mm512_reduce_add_ps(at[2][lt]);
                                    const float v3 = _mm512_reduce_add_ps(at[3][lt]);
                                    if (gb0 == 0) {
                                        out[(i0+0)*sp+b+lt]=v0; out[(i0+1)*sp+b+lt]=v1;
                                        out[(i0+2)*sp+b+lt]=v2; out[(i0+3)*sp+b+lt]=v3;
                                    } else {
                                        out[(i0+0)*sp+b+lt]+=v0; out[(i0+1)*sp+b+lt]+=v1;
                                        out[(i0+2)*sp+b+lt]+=v2; out[(i0+3)*sp+b+lt]+=v3;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        /* Tail rows (M % 4 != 0): precompute wb_exact once per G_TILE_WB chunk and reuse across tokens. */
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t i = rem; i < M; ++i) {
            const int8_t *wi = wq + i * N;
            const float *si = ws + i * ng;
            for (size_t g0 = 0; g0 < ng; g0 += G_TILE_WB) {
                const size_t glen = (ng - g0 < G_TILE_WB) ? (ng - g0) : G_TILE_WB;
                for (size_t gg = 0; gg < glen; ++gg) {
                    wb_exact[0][gg] = _mm512_dpbusd_epi32(zero, v128, _mm512_loadu_si512(wi + (g0 + gg) * 64));
                }
                for (size_t t0 = 0; t0 < ntok_p; t0 += T_TILE) {
                    const size_t t_end = (ntok_p - t0 < T_TILE) ? ntok_p : (t0 + T_TILE);
                    size_t b = t0;
                    for (; b + 4 <= t_end; b += 4) {
                        __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(), a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
                        for (size_t gg = 0; gg < glen; ++gg) {
                            const size_t g = g0 + gg;
                            const size_t kb = g * 64;
                            const __m512i wr = _mm512_loadu_si512(wi + kb);
                            const __m512i wb = wb_exact[0][gg];
                            const float wsv = si[g];
                            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(xu_b + (b+0)*N + kb), wr), wb)), _mm512_set1_ps(wsv * xs_b[(b+0)*ng + g]), a0);
                            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(xu_b + (b+1)*N + kb), wr), wb)), _mm512_set1_ps(wsv * xs_b[(b+1)*ng + g]), a1);
                            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(xu_b + (b+2)*N + kb), wr), wb)), _mm512_set1_ps(wsv * xs_b[(b+2)*ng + g]), a2);
                            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(xu_b + (b+3)*N + kb), wr), wb)), _mm512_set1_ps(wsv * xs_b[(b+3)*ng + g]), a3);
                        }
                        if (g0 == 0) {
                            out[i*sp+b+0]=_mm512_reduce_add_ps(a0); out[i*sp+b+1]=_mm512_reduce_add_ps(a1);
                            out[i*sp+b+2]=_mm512_reduce_add_ps(a2); out[i*sp+b+3]=_mm512_reduce_add_ps(a3);
                        } else {
                            out[i*sp+b+0]+=_mm512_reduce_add_ps(a0); out[i*sp+b+1]+=_mm512_reduce_add_ps(a1);
                            out[i*sp+b+2]+=_mm512_reduce_add_ps(a2); out[i*sp+b+3]+=_mm512_reduce_add_ps(a3);
                        }
                    }
                    if (b < t_end) {
                        const size_t nt = t_end - b;
                        __m512 at[3];
                        for (size_t lt = 0; lt < nt; ++lt) at[lt] = _mm512_setzero_ps();
                        for (size_t gg = 0; gg < glen; ++gg) {
                            const size_t g = g0 + gg;
                            const size_t kb = g * 64;
                            const __m512i wr = _mm512_loadu_si512(wi + kb);
                            const __m512i wb = wb_exact[0][gg];
                            const float wsv = si[g];
                            for (size_t lt = 0; lt < nt; ++lt) {
                                at[lt] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, _mm512_loadu_si512(xu_b + (b+lt)*N + kb), wr), wb)), _mm512_set1_ps(wsv * xs_b[(b+lt)*ng + g]), at[lt]);
                            }
                        }
                        for (size_t lt = 0; lt < nt; ++lt) {
                            const float v = _mm512_reduce_add_ps(at[lt]);
                            if (g0 == 0) out[i*sp+b+lt] = v; else out[i*sp+b+lt] += v;
                        }
                    }
                }
            }
        }
    }
}

/* ------------------------------------------------------------------------
 * Split-4bit exact Q8H-VNNI 2-tier Cauchy-Schwarz greedy argmax (group=64).
 * Encodes wu = wq + 128 in [0..255] with top nibble whi = wu >> 4 in [0..15]
 * packed [k in 0..31 | (k+32) << 4] per 32-byte half-group, centered at
 * w_approx = 16 * whi - 120.5 so residual (wq - w_approx) lies in [-7.5, +7.5].
 * Exact tier-2 re-evaluates the surviving rows directly from wq via vpdpbusd
 * (bit-identical to xl_q8h_vnni_mv_g64). Falls back to full mv on NaN/Inf.
 * ------------------------------------------------------------------------ */
static inline uint16_t xl_q8h_f32_to_bf16_up(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    if (u == 0u || (u & 0x80000000u) != 0u) return 0u;
    uint32_t hi = u >> 16;
    if ((u & 0xFFFFu) != 0u && hi < 0x7F80u) hi += 1u;
    return (uint16_t)hi;
}

static inline void xl_q8h_pack_split4_g64(
    uint8_t *restrict whi_out, uint16_t *restrict res_g_bf16_out,
    float *restrict w_q_norm_out, const int8_t *restrict wq,
    const float *restrict ws, size_t M, size_t N) {
    const size_t ng = N / 64;
    const size_t row_hb = N / 2;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t i = 0; i < M; ++i) {
        const int8_t *wr = wq + i * N;
        const float *sr = ws + i * ng;
        uint8_t *wh = whi_out + i * row_hb;
        uint16_t *rg = res_g_bf16_out + i * ng;
        double wn2 = 0.0;
        for (size_t g = 0; g < ng; ++g) {
            const size_t kb = g * 64;
            const size_t gb = g * 32;
            const double sv = fabs((double)sr[g]);
            double e2 = 0.0, q2 = 0.0;
            for (size_t k = 0; k < 32; ++k) {
                const int q0 = (int)wr[kb + k];
                const int q1 = (int)wr[kb + 32 + k];
                const uint8_t h0 = (uint8_t)(((uint32_t)(q0 + 128)) >> 4) & 0x0Fu;
                const uint8_t h1 = (uint8_t)(((uint32_t)(q1 + 128)) >> 4) & 0x0Fu;
                wh[gb + k] = (uint8_t)(h0 | (uint8_t)(h1 << 4));
                const double d0 = (double)q0 - ((double)h0 * 16.0 - 120.5);
                const double d1 = (double)q1 - ((double)h1 * 16.0 - 120.5);
                e2 += d0 * d0 + d1 * d1;
                q2 += (double)q0 * (double)q0 + (double)q1 * (double)q1;
            }
            const double res_d = sqrt(e2) * sv * (1.0 + 1e-6);
            float res_f = (float)res_d;
            if ((double)res_f < res_d && isfinite(res_f)) {
                res_f = nextafterf(res_f, INFINITY);
            }
            rg[g] = xl_q8h_f32_to_bf16_up(res_f);
            wn2 += q2 * sv * sv;
        }
        const double wn_d = sqrt(wn2) * (1.0 + 1e-6);
        float wn_f = (float)wn_d;
        if ((double)wn_f < wn_d && isfinite(wn_f)) {
            wn_f = nextafterf(wn_f, INFINITY);
        }
        w_q_norm_out[i] = wn_f;
    }
}

static inline float xl_q8h_vnni_row_g64(
    const int8_t *restrict wq_row, const float *restrict ws_row,
    const uint8_t *restrict xu, const float *restrict xs, size_t ng) {
    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i zero = _mm512_setzero_si512();
    __m512 a = _mm512_setzero_ps();
    for (size_t g = 0; g < ng; ++g) {
        const size_t kb = g * 64;
        const __m512i xv = _mm512_loadu_si512(xu + kb);
        const __m512i wr = _mm512_loadu_si512(wq_row + kb);
        a = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(
                _mm512_dpbusd_epi32(zero, xv, wr),
                _mm512_dpbusd_epi32(zero, v128, wr))),
            _mm512_set1_ps(ws_row[g] * xs[g]), a);
    }
    return _mm512_reduce_add_ps(a);
}

static inline size_t xl_q8h_vnni_split4_argmax_g64(
    const uint8_t *restrict whi, const int8_t *restrict wq,
    const float *restrict ws, const uint16_t *restrict res_g_bf16,
    const float *restrict w_q_norm, const float *restrict x,
    size_t M, size_t N, float *restrict hi_buf, size_t *restrict out_cands) {
    if (M == 0) {
        if (out_cands) *out_cands = 0;
        return 0;
    }
    const size_t ng = N / 64;
    const size_t row_hb = N / 2;
    int x_ok = 1;
    for (size_t k = 0; k < N; ++k) {
        if (!isfinite(x[k])) { x_ok = 0; break; }
    }
    if (!x_ok) {
        xl_q8h_vnni_mv_g64(hi_buf, wq, ws, x, M, N);
        size_t bi = 0; float bv = hi_buf[0];
        for (size_t i = 1; i < M; ++i) {
            if (hi_buf[i] > bv) { bv = hi_buf[i]; bi = i; }
        }
        if (out_cands) *out_cands = M;
        return bi;
    }

    static _Thread_local uint8_t *tl_xu = NULL;
    static _Thread_local int8_t *tl_xi = NULL;
    static _Thread_local float *tl_xs = NULL;
    static _Thread_local float *tl_xgn = NULL;
    static _Thread_local float *tl_vb = NULL;
    static _Thread_local size_t tl_ncap = 0;
    if (N > tl_ncap) {
        uint8_t *pxu = (uint8_t *)realloc(tl_xu, N);
        if (!pxu) abort();
        tl_xu = pxu;
        int8_t *pxi = (int8_t *)realloc(tl_xi, N);
        if (!pxi) abort();
        tl_xi = pxi;
        float *pxs = (float *)realloc(tl_xs, ng * sizeof(float));
        if (!pxs) abort();
        tl_xs = pxs;
        float *pxgn = (float *)realloc(tl_xgn, ng * sizeof(float));
        if (!pxgn) abort();
        tl_xgn = pxgn;
        float *pvb = (float *)realloc(tl_vb, ng * 16 * sizeof(float));
        if (!pvb) abort();
        tl_vb = pvb;
        tl_ncap = N;
    }
    uint8_t *const xu = tl_xu;
    int8_t *const xi = tl_xi;
    float *const xs = tl_xs;
    float *const xgn = tl_xgn;
    float *const vb_g = tl_vb;

    xl_q8h_quant_u8_g64(xu, xs, x, N);
    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i v1 = _mm512_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    const __m512 v1205 = _mm512_set1_ps(120.5f);
    double rn2 = 0.0;
    int q_ok = 1;
    for (size_t g = 0; g < ng; ++g) {
        if (!isfinite(xs[g])) { q_ok = 0; break; }
        const size_t kb = g * 64;
        const __m512i u = _mm512_loadu_si512(xu + kb);
        const __m512i s = _mm512_sub_epi8(u, v128);
        _mm512_storeu_si512(xi + kb, s);
        _mm512_storeu_ps(vb_g + g * 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, v1, s)), v1205));
        const __m512i sa = _mm512_abs_epi8(s);
        const __m512i sq = _mm512_dpbusd_epi32(zero, sa, sa);
        const double gn2 = (double)_mm512_reduce_add_epi32(sq) * (double)xs[g] * (double)xs[g];
        xgn[g] = (float)(sqrt(gn2) * (1.0 + 1e-6));
        rn2 += gn2;
        if (!isfinite(xgn[g])) { q_ok = 0; break; }
    }
    const double u32 = 5.960464477539063e-8;
    const double rn_d = sqrt(rn2) * (1.0 + 1e-6);
    const float x_rn = (float)rn_d;
    const double nu_n = (double)N * u32;
    const double gamma_n = (nu_n < 0.5) ? (nu_n / (1.0 - nu_n)) : 1.0;
    const double nu_ng = (double)ng * u32;
    const double gamma_ng = (nu_ng < 0.5) ? (nu_ng / (1.0 - nu_ng)) : 1.0;
    const float slack_scale = (float)(4.0 * gamma_n * rn_d);
    const float slack_floor = (float)N * 1e-36f;
    const float ng_mul = (float)(1.0 + 2.0 * gamma_ng + 1e-6);
    if (!q_ok || !isfinite(x_rn) || !isfinite(slack_scale) || !isfinite(ng_mul)) {
        xl_q8h_vnni_mv_g64(hi_buf, wq, ws, x, M, N);
        size_t bi = 0; float bv = hi_buf[0];
        for (size_t i = 1; i < M; ++i) {
            if (hi_buf[i] > bv) { bv = hi_buf[i]; bi = i; }
        }
        if (out_cands) *out_cands = M;
        return bi;
    }

    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m512 v16 = _mm512_set1_ps(16.0f);
    const size_t mg = M / 4;
    const size_t n_main = mg * 4;
    size_t seed_i = 0;
    float seed_ap = -FLT_MAX;
    int has_seed = 0;
    int any_nonfinite = 0;

    #ifdef _OPENMP
    #pragma omp parallel reduction(||:any_nonfinite)
    #endif
    {
        float lbv = -FLT_MAX;
        size_t lbi = 0;
        int lhas = 0;
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t ig = 0; ig < mg; ++ig) {
            const size_t i0 = ig * 4;
            const uint8_t *w0 = whi + i0 * row_hb;
            const uint8_t *w1 = w0 + row_hb;
            const uint8_t *w2 = w1 + row_hb;
            const uint8_t *w3 = w2 + row_hb;
            const float *s0 = ws + i0 * ng;
            const float *s1 = s0 + ng;
            const float *s2 = s1 + ng;
            const float *s3 = s2 + ng;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (size_t g = 0; g < ng; ++g) {
                const size_t gb = g * 32;
                const __m512i xv = _mm512_loadu_si512(xi + g * 64);
                const __m512 vb = _mm512_loadu_ps(vb_g + g * 16);
                const float xsv = xs[g];
                #define XL_S4_STEP(wk, sk, ak) do { \
                    const __m256i p_ = _mm256_loadu_si256((const __m256i *)((wk) + gb)); \
                    const __m512i hv_ = _mm512_inserti64x4( \
                        _mm512_castsi256_si512(_mm256_and_si256(p_, m0f)), \
                        _mm256_and_si256(_mm256_srli_epi16(p_, 4), m0f), 1); \
                    const __m512 df_ = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, hv_, xv)), v16, vb); \
                    (ak) = _mm512_fmadd_ps(df_, _mm512_set1_ps((sk)[g] * xsv), (ak)); \
                } while (0)
                XL_S4_STEP(w0, s0, a0);
                XL_S4_STEP(w1, s1, a1);
                XL_S4_STEP(w2, s2, a2);
                XL_S4_STEP(w3, s3, a3);
                #undef XL_S4_STEP
            }
            const float vals[4] = {
                _mm512_reduce_add_ps(a0),
                _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2),
                _mm512_reduce_add_ps(a3),
            };
            for (int r = 0; r < 4; ++r) {
                const size_t idx = i0 + (size_t)r;
                __m512 ev = _mm512_setzero_ps();
                for (size_t g0 = 0; g0 < ng; g0 += 16) {
                    const size_t rem = ng - g0;
                    const __mmask16 gm = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
                    const __m256i b16 = _mm256_maskz_loadu_epi16(gm, res_g_bf16 + idx * ng + g0);
                    const __m512 vr = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16));
                    const __m512 vx = _mm512_maskz_loadu_ps(gm, xgn + g0);
                    ev = _mm512_fmadd_ps(vr, vx, ev);
                }
                const float er = _mm512_reduce_add_ps(ev) * ng_mul + w_q_norm[idx] * slack_scale + slack_floor;
                float hi = vals[r] + er;
                hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
                hi_buf[idx] = hi;
                if (!isfinite(vals[r]) || !isfinite(er) || !isfinite(hi)) {
                    any_nonfinite = 1;
                } else if (!lhas || vals[r] > lbv || (vals[r] == lbv && idx < lbi)) {
                    lbv = vals[r];
                    lbi = idx;
                    lhas = 1;
                }
            }
        }
        #ifdef _OPENMP
        #pragma omp critical
        #endif
        {
            if (lhas && (!has_seed || lbv > seed_ap || (lbv == seed_ap && lbi < seed_i))) {
                seed_ap = lbv;
                seed_i = lbi;
                has_seed = 1;
            }
        }
    }

    if (any_nonfinite || (n_main > 0 && !has_seed)) {
        xl_q8h_vnni_mv_g64(hi_buf, wq, ws, x, M, N);
        size_t bi = 0; float bv = hi_buf[0];
        for (size_t i = 1; i < M; ++i) {
            if (hi_buf[i] > bv) { bv = hi_buf[i]; bi = i; }
        }
        if (out_cands) *out_cands = M;
        return bi;
    }

    size_t best_i = 0;
    float best_v = 0.0f;
    int have_best = 0;
    size_t total_cands = 0;
    if (n_main > 0) {
        best_v = xl_q8h_vnni_row_g64(wq + seed_i * N, ws + seed_i * ng, xu, xs, ng);
        best_i = seed_i;
        have_best = 1;
        total_cands = 1;
    }
    for (size_t i = n_main; i < M; ++i) {
        const float v = xl_q8h_vnni_row_g64(wq + i * N, ws + i * ng, xu, xs, ng);
        total_cands++;
        if (!have_best || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            have_best = 1;
        }
    }

    if (n_main > 0) {
        #ifdef _OPENMP
        #pragma omp parallel reduction(+:total_cands)
        #endif
        {
            float lbv = best_v;
            size_t lbi = best_i;
            #ifdef _OPENMP
            #pragma omp for schedule(static)
            #endif
            for (size_t i = 0; i < n_main; ++i) {
                if (i != seed_i && hi_buf[i] >= lbv) {
                    const float v = xl_q8h_vnni_row_g64(wq + i * N, ws + i * ng, xu, xs, ng);
                    total_cands++;
                    if (v > lbv || (v == lbv && i < lbi)) {
                        lbv = v;
                        lbi = i;
                    }
                }
            }
            #ifdef _OPENMP
            #pragma omp critical
            #endif
            {
                if (lbv > best_v || (lbv == best_v && lbi < best_i)) {
                    best_v = lbv;
                    best_i = lbi;
                }
            }
        }
    }
    if (out_cands) *out_cands = total_cands;
    return best_i;
}

#define xl_q8h_simd_mv_g64 xl_q8h_vnni_mv_g64
#define xl_q8h_simd_mm_g64 xl_q8h_vnni_mm_g64

#elif defined(__AVX2__)

/* Clean-room MIT portable AVX2 tiled Q8H GEMM (group=64).
 * Quantizes x symmetrically to int8 in [-127, +127] (never -128) so
 * maddubs(|w| in [0,128], sign(x, w) in [-127,127]) has max magnitude
 * 128*127 + 128*127 = 32512 < INT16_MAX (zero saturation, zero v128 bias).
 * Reuses wr and abs(w) across 4-token micro-blocks within T_TILE=64 tiles.
 */
#ifdef __FMA__
#define XL_Q8H_AVX2_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define XL_Q8H_AVX2_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif

static inline float xl_q8h_avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    const __m128 s = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

static inline void xl_q8h_avx2_quant_s8_g64(
    int8_t *restrict xs8, float *restrict xs,
    const float *restrict x, size_t N) {
    const size_t ng = N / 64;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v127 = _mm256_set1_ps(127.0f);
    const __m256 vm127 = _mm256_set1_ps(-127.0f);
    const __m256i vzero = _mm256_setzero_si256();
    for (size_t g = 0; g < ng; ++g) {
        const size_t kb = g * 64;
        const __m256 x0 = _mm256_loadu_ps(x + kb + 0);
        const __m256 x1 = _mm256_loadu_ps(x + kb + 8);
        const __m256 x2 = _mm256_loadu_ps(x + kb + 16);
        const __m256 x3 = _mm256_loadu_ps(x + kb + 24);
        const __m256 x4 = _mm256_loadu_ps(x + kb + 32);
        const __m256 x5 = _mm256_loadu_ps(x + kb + 40);
        const __m256 x6 = _mm256_loadu_ps(x + kb + 48);
        const __m256 x7 = _mm256_loadu_ps(x + kb + 56);
        const __m256 m0 = _mm256_max_ps(_mm256_and_ps(x0, vabs), _mm256_and_ps(x1, vabs));
        const __m256 m1 = _mm256_max_ps(_mm256_and_ps(x2, vabs), _mm256_and_ps(x3, vabs));
        const __m256 m2 = _mm256_max_ps(_mm256_and_ps(x4, vabs), _mm256_and_ps(x5, vabs));
        const __m256 m3 = _mm256_max_ps(_mm256_and_ps(x6, vabs), _mm256_and_ps(x7, vabs));
        const __m256 mx = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 ml = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        ml = _mm_max_ps(ml, _mm_movehl_ps(ml, ml));
        ml = _mm_max_ss(ml, _mm_shuffle_ps(ml, ml, 1));
        const float amax = _mm_cvtss_f32(ml);
        if (!(amax > 0.0f)) {
            xs[g] = 0.0f;
            _mm256_storeu_si256((__m256i *)(xs8 + kb), vzero);
            _mm256_storeu_si256((__m256i *)(xs8 + kb + 32), vzero);
            continue;
        }
        xs[g] = amax * (1.0f / 127.0f);
        const __m256 vi = _mm256_set1_ps(127.0f / amax);
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x0, vi))));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x1, vi))));
        const __m256i q2 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x2, vi))));
        const __m256i q3 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x3, vi))));
        const __m256i q4 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x4, vi))));
        const __m256i q5 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x5, vi))));
        const __m256i q6 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x6, vi))));
        const __m256i q7 = _mm256_cvtps_epi32(_mm256_max_ps(vm127, _mm256_min_ps(v127, _mm256_mul_ps(x7, vi))));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        const __m256i p45 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q4, q5), 0xD8);
        const __m256i p67 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q6, q7), 0xD8);
        const __m256i b0 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        const __m256i b1 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p45, p67), 0xD8);
        _mm256_storeu_si256((__m256i *)(xs8 + kb), b0);
        _mm256_storeu_si256((__m256i *)(xs8 + kb + 32), b1);
    }
}

static inline void xl_q8h_avx2_mm_g64(
    float *restrict out, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict x, size_t M, size_t N, size_t ntok_p, size_t sp) {
    if (ntok_p == 0 || M == 0 || N == 0) return;
    enum { T_TILE = 64 };
    const size_t ng = N / 64;
    const size_t xs8_need = ntok_p * N;
    const size_t xs_need = ntok_p * ng;
    static _Thread_local int8_t *tl_xs8 = NULL;
    static _Thread_local size_t tl_xs8_cap = 0;
    static _Thread_local float *tl_xs_a = NULL;
    static _Thread_local size_t tl_xs_a_cap = 0;
    if (xs8_need > tl_xs8_cap) {
        int8_t *p = (int8_t *)realloc(tl_xs8, xs8_need);
        if (!p) abort();
        tl_xs8 = p; tl_xs8_cap = xs8_need;
    }
    if (xs_need > tl_xs_a_cap) {
        float *p = (float *)realloc(tl_xs_a, xs_need * sizeof(float));
        if (!p) abort();
        tl_xs_a = p; tl_xs_a_cap = xs_need;
    }
    int8_t *const xs8_b = tl_xs8;
    float *const xs_b = tl_xs_a;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t mg = M / 2;
    const size_t rem = mg * 2;

    #ifdef _OPENMP
    #pragma omp parallel if (M >= 16 || ntok_p >= 8)
    #endif
    {
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t t = 0; t < ntok_p; ++t) {
            xl_q8h_avx2_quant_s8_g64(xs8_b + t * N, xs_b + t * ng, x + t * N, N);
        }

        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t ig = 0; ig < mg; ++ig) {
            const size_t i0 = ig * 2;
            const int8_t *w0 = wq + i0 * N;
            const int8_t *w1 = w0 + N;
            const float *s0 = ws + i0 * ng;
            const float *s1 = s0 + ng;
            for (size_t t0 = 0; t0 < ntok_p; t0 += T_TILE) {
                const size_t t_end = (ntok_p - t0 < T_TILE) ? ntok_p : (t0 + T_TILE);
                size_t b = t0;
                for (; b + 4 <= t_end; b += 4) {
                    __m256 a00=_mm256_setzero_ps(), a01=_mm256_setzero_ps(), a02=_mm256_setzero_ps(), a03=_mm256_setzero_ps();
                    __m256 a10=_mm256_setzero_ps(), a11=_mm256_setzero_ps(), a12=_mm256_setzero_ps(), a13=_mm256_setzero_ps();
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t kb = g * 64;
                        const __m256i w0l = _mm256_loadu_si256((const __m256i *)(w0 + kb));
                        const __m256i w0h = _mm256_loadu_si256((const __m256i *)(w0 + kb + 32));
                        const __m256i a0l = _mm256_abs_epi8(w0l);
                        const __m256i a0h = _mm256_abs_epi8(w0h);
                        const __m256i w1l = _mm256_loadu_si256((const __m256i *)(w1 + kb));
                        const __m256i w1h = _mm256_loadu_si256((const __m256i *)(w1 + kb + 32));
                        const __m256i a1l = _mm256_abs_epi8(w1l);
                        const __m256i a1h = _mm256_abs_epi8(w1h);
                        const float ws0 = s0[g], ws1 = s1[g];
                        #define XL_AVX2_TSTEP(t) do { \
                            const int8_t *xt = xs8_b + (b + (t)) * N + kb; \
                            const __m256i xl = _mm256_loadu_si256((const __m256i *)xt); \
                            const __m256i xh = _mm256_loadu_si256((const __m256i *)(xt + 32)); \
                            const float xsv = xs_b[(b + (t)) * ng + g]; \
                            const __m256i d0 = _mm256_add_epi32( \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a0l, _mm256_sign_epi8(xl, w0l)), ones16), \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a0h, _mm256_sign_epi8(xh, w0h)), ones16)); \
                            const __m256i d1 = _mm256_add_epi32( \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a1l, _mm256_sign_epi8(xl, w1l)), ones16), \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a1h, _mm256_sign_epi8(xh, w1h)), ones16)); \
                            a0##t = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xsv), a0##t); \
                            a1##t = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xsv), a1##t); \
                        } while (0)
                        XL_AVX2_TSTEP(0); XL_AVX2_TSTEP(1); XL_AVX2_TSTEP(2); XL_AVX2_TSTEP(3);
                        #undef XL_AVX2_TSTEP
                    }
                    out[(i0+0)*sp+b+0]=xl_q8h_avx2_hsum_ps(a00); out[(i0+0)*sp+b+1]=xl_q8h_avx2_hsum_ps(a01);
                    out[(i0+0)*sp+b+2]=xl_q8h_avx2_hsum_ps(a02); out[(i0+0)*sp+b+3]=xl_q8h_avx2_hsum_ps(a03);
                    out[(i0+1)*sp+b+0]=xl_q8h_avx2_hsum_ps(a10); out[(i0+1)*sp+b+1]=xl_q8h_avx2_hsum_ps(a11);
                    out[(i0+1)*sp+b+2]=xl_q8h_avx2_hsum_ps(a12); out[(i0+1)*sp+b+3]=xl_q8h_avx2_hsum_ps(a13);
                }
                if (b < t_end) {
                    const size_t nt = t_end - b;
                    __m256 at[2][3];
                    for (size_t r = 0; r < 2; ++r)
                        for (size_t lt = 0; lt < nt; ++lt)
                            at[r][lt] = _mm256_setzero_ps();
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t kb = g * 64;
                        const __m256i w0l = _mm256_loadu_si256((const __m256i *)(w0 + kb));
                        const __m256i w0h = _mm256_loadu_si256((const __m256i *)(w0 + kb + 32));
                        const __m256i a0l = _mm256_abs_epi8(w0l);
                        const __m256i a0h = _mm256_abs_epi8(w0h);
                        const __m256i w1l = _mm256_loadu_si256((const __m256i *)(w1 + kb));
                        const __m256i w1h = _mm256_loadu_si256((const __m256i *)(w1 + kb + 32));
                        const __m256i a1l = _mm256_abs_epi8(w1l);
                        const __m256i a1h = _mm256_abs_epi8(w1h);
                        const float ws0 = s0[g], ws1 = s1[g];
                        for (size_t lt = 0; lt < nt; ++lt) {
                            const int8_t *xt = xs8_b + (b + lt) * N + kb;
                            const __m256i xl = _mm256_loadu_si256((const __m256i *)xt);
                            const __m256i xh = _mm256_loadu_si256((const __m256i *)(xt + 32));
                            const float xsv = xs_b[(b + lt) * ng + g];
                            const __m256i d0 = _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a0l, _mm256_sign_epi8(xl, w0l)), ones16),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a0h, _mm256_sign_epi8(xh, w0h)), ones16));
                            const __m256i d1 = _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a1l, _mm256_sign_epi8(xl, w1l)), ones16),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(a1h, _mm256_sign_epi8(xh, w1h)), ones16));
                            at[0][lt] = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xsv), at[0][lt]);
                            at[1][lt] = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xsv), at[1][lt]);
                        }
                    }
                    for (size_t lt = 0; lt < nt; ++lt) {
                        out[(i0+0)*sp+b+lt] = xl_q8h_avx2_hsum_ps(at[0][lt]);
                        out[(i0+1)*sp+b+lt] = xl_q8h_avx2_hsum_ps(at[1][lt]);
                    }
                }
            }
        }

        /* Tail row (M % 2 != 0): reuses wr/abs(w) across 4-token blocks and tail tokens. */
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t i = rem; i < M; ++i) {
            const int8_t *wi = wq + i * N;
            const float *si = ws + i * ng;
            for (size_t t0 = 0; t0 < ntok_p; t0 += T_TILE) {
                const size_t t_end = (ntok_p - t0 < T_TILE) ? ntok_p : (t0 + T_TILE);
                size_t b = t0;
                for (; b + 4 <= t_end; b += 4) {
                    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps(), a2=_mm256_setzero_ps(), a3=_mm256_setzero_ps();
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t kb = g * 64;
                        const __m256i wl = _mm256_loadu_si256((const __m256i *)(wi + kb));
                        const __m256i wh = _mm256_loadu_si256((const __m256i *)(wi + kb + 32));
                        const __m256i al = _mm256_abs_epi8(wl);
                        const __m256i ah = _mm256_abs_epi8(wh);
                        const float wsv = si[g];
                        #define XL_AVX2_RSTEP(t) do { \
                            const int8_t *xt = xs8_b + (b + (t)) * N + kb; \
                            const __m256i xl = _mm256_loadu_si256((const __m256i *)xt); \
                            const __m256i xh = _mm256_loadu_si256((const __m256i *)(xt + 32)); \
                            const __m256i d = _mm256_add_epi32( \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(al, _mm256_sign_epi8(xl, wl)), ones16), \
                                _mm256_madd_epi16(_mm256_maddubs_epi16(ah, _mm256_sign_epi8(xh, wh)), ones16)); \
                            a##t = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d), _mm256_set1_ps(wsv * xs_b[(b + (t)) * ng + g]), a##t); \
                        } while (0)
                        XL_AVX2_RSTEP(0); XL_AVX2_RSTEP(1); XL_AVX2_RSTEP(2); XL_AVX2_RSTEP(3);
                        #undef XL_AVX2_RSTEP
                    }
                    out[i*sp+b+0]=xl_q8h_avx2_hsum_ps(a0); out[i*sp+b+1]=xl_q8h_avx2_hsum_ps(a1);
                    out[i*sp+b+2]=xl_q8h_avx2_hsum_ps(a2); out[i*sp+b+3]=xl_q8h_avx2_hsum_ps(a3);
                }
                if (b < t_end) {
                    const size_t nt = t_end - b;
                    __m256 at[3];
                    for (size_t lt = 0; lt < nt; ++lt) at[lt] = _mm256_setzero_ps();
                    for (size_t g = 0; g < ng; ++g) {
                        const size_t kb = g * 64;
                        const __m256i wl = _mm256_loadu_si256((const __m256i *)(wi + kb));
                        const __m256i wh = _mm256_loadu_si256((const __m256i *)(wi + kb + 32));
                        const __m256i al = _mm256_abs_epi8(wl);
                        const __m256i ah = _mm256_abs_epi8(wh);
                        const float wsv = si[g];
                        for (size_t lt = 0; lt < nt; ++lt) {
                            const int8_t *xt = xs8_b + (b + lt) * N + kb;
                            const __m256i xl = _mm256_loadu_si256((const __m256i *)xt);
                            const __m256i xh = _mm256_loadu_si256((const __m256i *)(xt + 32));
                            const __m256i d = _mm256_add_epi32(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(al, _mm256_sign_epi8(xl, wl)), ones16),
                                _mm256_madd_epi16(_mm256_maddubs_epi16(ah, _mm256_sign_epi8(xh, wh)), ones16));
                            at[lt] = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d), _mm256_set1_ps(wsv * xs_b[(b + lt) * ng + g]), at[lt]);
                        }
                    }
                    for (size_t lt = 0; lt < nt; ++lt) out[i*sp+b+lt] = xl_q8h_avx2_hsum_ps(at[lt]);
                }
            }
        }
    }
}

static inline void xl_q8h_avx2_mv_g64(
    float *restrict out, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict x, size_t M, size_t N) {
    if (M == 0 || N == 0) return;
    const size_t ng = N / 64;
    static _Thread_local int8_t *tl_xs8_mv = NULL;
    static _Thread_local size_t tl_xs8_mv_cap = 0;
    static _Thread_local float *tl_xs_mv = NULL;
    static _Thread_local size_t tl_xs_mv_cap = 0;
    if (N > tl_xs8_mv_cap) {
        int8_t *p = (int8_t *)realloc(tl_xs8_mv, N);
        if (!p) abort();
        tl_xs8_mv = p; tl_xs8_mv_cap = N;
    }
    if (ng > tl_xs_mv_cap) {
        float *p = (float *)realloc(tl_xs_mv, ng * sizeof(float));
        if (!p) abort();
        tl_xs_mv = p; tl_xs_mv_cap = ng;
    }
    int8_t *const xs8 = tl_xs8_mv;
    float *const xs = tl_xs_mv;
    xl_q8h_avx2_quant_s8_g64(xs8, xs, x, N);

    const __m256i ones16 = _mm256_set1_epi16(1);
    const size_t mg = M / 4;
    const size_t rem = mg * 4;
    #ifdef _OPENMP
    #pragma omp parallel if (M >= 16)
    #endif
    {
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (size_t ig = 0; ig < mg; ++ig) {
            const size_t i0 = ig * 4;
            const int8_t *w0 = wq + i0 * N;
            const int8_t *w1 = w0 + N;
            const int8_t *w2 = w1 + N;
            const int8_t *w3 = w2 + N;
            const float *s0 = ws + i0 * ng;
            const float *s1 = s0 + ng;
            const float *s2 = s1 + ng;
            const float *s3 = s2 + ng;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (size_t g = 0; g < ng; ++g) {
                const size_t kb = g * 64;
                const __m256i xl = _mm256_loadu_si256((const __m256i *)(xs8 + kb));
                const __m256i xh = _mm256_loadu_si256((const __m256i *)(xs8 + kb + 32));
                const float xsv = xs[g];
                #define XL_AVX2_MV_ROW(wk, sk, ak) do { \
                    const __m256i wl_ = _mm256_loadu_si256((const __m256i *)((wk) + kb)); \
                    const __m256i wh_ = _mm256_loadu_si256((const __m256i *)((wk) + kb + 32)); \
                    const __m256i d_ = _mm256_add_epi32( \
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wl_), _mm256_sign_epi8(xl, wl_)), ones16), \
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wh_), _mm256_sign_epi8(xh, wh_)), ones16)); \
                    (ak) = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d_), _mm256_set1_ps((sk)[g] * xsv), (ak)); \
                } while (0)
                XL_AVX2_MV_ROW(w0, s0, a0);
                XL_AVX2_MV_ROW(w1, s1, a1);
                XL_AVX2_MV_ROW(w2, s2, a2);
                XL_AVX2_MV_ROW(w3, s3, a3);
                #undef XL_AVX2_MV_ROW
            }
            out[i0 + 0] = xl_q8h_avx2_hsum_ps(a0);
            out[i0 + 1] = xl_q8h_avx2_hsum_ps(a1);
            out[i0 + 2] = xl_q8h_avx2_hsum_ps(a2);
            out[i0 + 3] = xl_q8h_avx2_hsum_ps(a3);
        }
        if (rem < M) {
            #ifdef _OPENMP
            #pragma omp for schedule(static)
            #endif
            for (size_t i = rem; i < M; ++i) {
                const int8_t *wi = wq + i * N;
                const float *si = ws + i * ng;
                __m256 a = _mm256_setzero_ps();
                for (size_t g = 0; g < ng; ++g) {
                    const size_t kb = g * 64;
                    const __m256i xl = _mm256_loadu_si256((const __m256i *)(xs8 + kb));
                    const __m256i xh = _mm256_loadu_si256((const __m256i *)(xs8 + kb + 32));
                    const __m256i wl = _mm256_loadu_si256((const __m256i *)(wi + kb));
                    const __m256i wh = _mm256_loadu_si256((const __m256i *)(wi + kb + 32));
                    const __m256i d = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wl), _mm256_sign_epi8(xl, wl)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wh), _mm256_sign_epi8(xh, wh)), ones16));
                    a = XL_Q8H_AVX2_FMADD_PS(_mm256_cvtepi32_ps(d), _mm256_set1_ps(si[g] * xs[g]), a);
                }
                out[i] = xl_q8h_avx2_hsum_ps(a);
            }
        }
    }
}

#define xl_q8h_simd_mv_g64 xl_q8h_avx2_mv_g64
#define xl_q8h_simd_mm_g64 xl_q8h_avx2_mm_g64

#undef XL_Q8H_AVX2_FMADD_PS
#endif /* __AVX512VNNI__ / __AVX2__ */
#endif /* XL_Q8H_VNNI_H */
"""


@lru_cache(maxsize=1)
def host_has_avx512_vnni() -> bool:
    """Return True iff host CPU flags and gcc both support AVX-512 VNNI (opt-out: XL_VNNI=0)."""
    if os.environ.get("XL_VNNI", "1") == "0":
        return False
    if os.name == "nt" or sys.platform == "darwin":
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    m = re.search(r"^flags\s*:\s*(.*)$", cpuinfo, flags=re.MULTILINE)
    if not m:
        return False
    flags = set(m.group(1).split())
    if not {"avx512f", "avx512bw", "avx512vl", "avx512_vnni"}.issubset(flags):
        return False
    try:
        rc = subprocess.run(
            ["gcc", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni", "-E", "-x", "c", "/dev/null"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return rc.returncode == 0
    except OSError:
        return False


@lru_cache(maxsize=1)
def _probe_host_avx2() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    m = re.search(r"^flags\s*:\s*(.*)$", cpuinfo, flags=re.MULTILINE)
    if not m:
        return False
    flags = set(m.group(1).split())
    if not {"avx2", "fma"}.issubset(flags):
        return False
    try:
        rc = subprocess.run(
            ["gcc", "-mavx2", "-mfma", "-E", "-x", "c", "/dev/null"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return rc.returncode == 0
    except OSError:
        return False


def host_has_avx2() -> bool:
    """Return True iff host CPU flags and gcc both support AVX2+FMA (opt-out: XL_AVX2=0)."""
    if os.environ.get("XL_AVX2", "1") == "0":
        return False
    return _probe_host_avx2()


def _structural_cfg(c: Config) -> dict:
    d = asdict(c)
    for k in _STRUCTURAL_CFG_SKIP:
        d.pop(k, None)
    if d.get("layer_types") is not None:
        d["layer_types"] = list(d["layer_types"])
    return d


def _weights_sha256(qw: "Q8HWeights") -> str:
    h = hashlib.sha256()
    for arr in (qw.wq, qw.ws, qw.wf):
        h.update(memoryview(arr))
    return h.hexdigest()


def save_q8h(path: str | os.PathLike[str], c: Config, qw: "Q8HWeights") -> Path:
    """Atomically write Q8HWeights with JSON header and SHA-256 checksum (zero pickle)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr_obj = {
        "format": "xlq8h-v1",
        "group": int(qw.group),
        "config": _structural_cfg(c),
        "wq_bytes": int(qw.wq.nbytes),
        "ws_bytes": int(qw.ws.nbytes),
        "wf_bytes": int(qw.wf.nbytes),
        "sha256": _weights_sha256(qw),
    }
    hdr = json.dumps(hdr_obj, sort_keys=True).encode("utf-8")
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(_CACHE_MAGIC)
            f.write(_CACHE_HDR_LEN.pack(len(hdr)))
            f.write(hdr)
            f.write(memoryview(np.ascontiguousarray(qw.wq, dtype=np.int8)))
            f.write(memoryview(np.ascontiguousarray(qw.ws, dtype=np.float32)))
            f.write(memoryview(np.ascontiguousarray(qw.wf, dtype=np.float32)))
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def load_q8h(
    path: str | os.PathLike[str],
    c: Config | None = None,
    *,
    verify_sha256: bool = True,
) -> "Q8HWeights":
    """Load and validate a .q8h cache file (magic, format, config, size, SHA-256)."""
    p = Path(path)
    fsize = p.stat().st_size
    if fsize < len(_CACHE_MAGIC) + _CACHE_HDR_LEN.size:
        raise ValueError(f"truncated q8h cache: {p}")
    with open(p, "rb") as f:
        magic = f.read(len(_CACHE_MAGIC))
        if magic != _CACHE_MAGIC:
            raise ValueError(f"invalid q8h magic in {p}: {magic!r}")
        (hdr_len,) = _CACHE_HDR_LEN.unpack(f.read(_CACHE_HDR_LEN.size))
        if hdr_len > 1_048_576 or len(_CACHE_MAGIC) + _CACHE_HDR_LEN.size + hdr_len > fsize:
            raise ValueError(f"corrupt q8h header length in {p}: {hdr_len}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        if hdr.get("format") != "xlq8h-v1":
            raise ValueError(f"unsupported q8h format in {p}: {hdr.get('format')!r}")
        group = int(hdr["group"])
        if c is not None:
            want_cfg = _structural_cfg(c)
            if hdr.get("config") != want_cfg:
                raise ValueError(f"q8h cache config mismatch in {p}")
            off = layout_q8h(c, group=group)
            if (
                int(hdr["wq_bytes"]) != off["WT_Q"]
                or int(hdr["ws_bytes"]) != off["WT_S"] * 4
                or int(hdr["wf_bytes"]) != off["WT_F"] * 4
            ):
                raise ValueError(f"q8h cache layout size mismatch in {p}")
        wq_b, ws_b, wf_b = int(hdr["wq_bytes"]), int(hdr["ws_bytes"]), int(hdr["wf_bytes"])
        expected_total = len(_CACHE_MAGIC) + _CACHE_HDR_LEN.size + hdr_len + wq_b + ws_b + wf_b
        if fsize != expected_total:
            raise ValueError(f"q8h cache size mismatch in {p}: got {fsize}, expected {expected_total}")
        if ws_b % 4 != 0 or wf_b % 4 != 0:
            raise ValueError(f"q8h cache unaligned float arrays in {p}")
        wq = np.empty(wq_b, dtype=np.int8)
        ws = np.empty(ws_b // 4, dtype=np.float32)
        wf = np.empty(wf_b // 4, dtype=np.float32)
        for arr in (wq, ws, wf):
            view = memoryview(arr).cast("B")
            got = f.readinto(view)
            if got != len(view):
                raise ValueError(f"short read in {p}: got {got}, expected {len(view)}")
    qw = Q8HWeights(wq=wq, ws=ws, wf=wf, group=group)
    if verify_sha256:
        digest = _weights_sha256(qw)
        if digest != hdr.get("sha256"):
            raise ValueError(f"q8h cache sha256 mismatch in {p}: got {digest}, expected {hdr.get('sha256')}")
    return qw


def _check_q8_cfg(c: Config, group: int) -> None:
    if group < 2 or (group & (group - 1)) != 0:
        raise ValueError(f"q8_group must be a power of 2 >= 2, got {group}")
    if c.D % group != 0 or c.FF % group != 0:
        raise ValueError(
            f"q8h requires D ({c.D}) and FF ({c.FF}) divisible by q8_group ({group}); "
            "use dtype='bf16' or a smaller q8_group"
        )
    qd = c.NH * c.HD
    if any(t == "attn" for t in layer_types(c)) and qd % group != 0:
        raise ValueError(
            f"q8h requires NH*HD ({qd}) divisible by q8_group ({group}) for attention layers; "
            "use dtype='bf16' or a smaller q8_group"
        )


def _fwht_unnorm_f64(x: np.ndarray, group: int) -> np.ndarray:
    """Unnormalized block-wise Sylvester Walsh-Hadamard transform along last axis."""
    orig = x.shape
    y = np.asarray(x, dtype=np.float64).reshape(-1, orig[-1] // group, group).copy()
    step = 1
    while step < group:
        y = y.reshape(y.shape[0], y.shape[1], group // (2 * step), 2, step)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(y.shape[0], y.shape[1], group)
        step *= 2
    return y.reshape(orig)


@dataclass
class Q8HWeights:
    wq: np.ndarray  # int8[WT_Q]
    ws: np.ndarray  # float32[WT_S]
    wf: np.ndarray  # float32[WT_F]
    group: int

    @property
    def nbytes(self) -> int:
        return int(self.wq.nbytes + self.ws.nbytes + self.wf.nbytes)


def layout_q8h(c: Config, group: int = 64) -> dict:
    """Compute separate flat offsets for wq (i8), ws (f32), and wf (f32)."""
    _check_q8_cfg(c, group)
    QD = c.NH * c.HD
    KV = c.NKV * c.HD
    q_cur = 0
    f_cur = 0

    def take_q(rows: int, cols: int) -> tuple[int, int]:
        nonlocal q_cur
        qoff = q_cur
        soff = q_cur // group
        assert q_cur % group == 0 and cols % group == 0
        q_cur += rows * cols
        return qoff, soff

    def take_f(n: int) -> int:
        nonlocal f_cur
        off = f_cur
        f_cur += n
        return off

    emb_q, emb_s = take_q(c.V, c.D)
    layers = []
    for t in layer_types(c):
        li: dict[str, int] = {"R1": take_f(c.D)}
        if t == "attn":
            li["WQ"], li["WQ_S"] = take_q(QD, c.D)
            li["WK"], li["WK_S"] = take_q(KV, c.D)
            li["WV"], li["WV_S"] = take_q(KV, c.D)
            li["WO"], li["WO_S"] = take_q(c.D, QD)
            if c.bias:
                li["BQ"] = take_f(QD)
                li["BK"] = take_f(KV)
                li["BV"] = take_f(KV)
            if c.qk_norm:
                li["QN"] = take_f(c.HD)
                li["KN"] = take_f(c.HD)
        else:
            li["WIN"], li["WIN_S"] = take_q(3 * c.D, c.D)
            li["WCV"] = take_f(c.D * c.conv_k)
            li["WOUT"], li["WOUT_S"] = take_q(c.D, c.D)
            if c.conv_bias:
                li["BIN"] = take_f(3 * c.D)
                li["BCV"] = take_f(c.D)
                li["BOUT"] = take_f(c.D)
        li["R2"] = take_f(c.D)
        li["GATE"], li["GATE_S"] = take_q(c.FF, c.D)
        li["UP"], li["UP_S"] = take_q(c.FF, c.D)
        li["DOWN"], li["DOWN_S"] = take_q(c.D, c.FF)
        layers.append(li)
    norm_f = take_f(c.D)
    if c.tied:
        lm_q, lm_s = emb_q, emb_s
    else:
        lm_q, lm_s = take_q(c.V, c.D)
    return {
        "G": c.NH // c.NKV,
        "CK": c.conv_k,
        "QD": QD,
        "SCALE": 1.0 / float(np.sqrt(c.HD)),
        "QG": group,
        "EMB": emb_q,
        "EMB_S": emb_s,
        "L": layers,
        "NORM": norm_f,
        "LM": lm_q,
        "LM_S": lm_s,
        "WT_Q": q_cur,
        "WT_S": q_cur // group,
        "WT_F": f_cur,
    }


def _pack_mat_q8h(mat: np.ndarray, group: int, wq: np.ndarray, ws: np.ndarray, qoff: int, soff: int, chunk_rows: int = 2048) -> None:
    """Bounded-RAM row-chunked FWHT-G + symmetric int8 packer (folds 1/G into ws)."""
    M, N = mat.shape
    ng = N // group
    inv_g = 1.0 / float(group)
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        chunk = mat[r0:r1]
        if not np.isfinite(chunk).all():
            cg = chunk.reshape((r1 - r0) * ng, group).copy()
            bad = ~np.isfinite(cg).all(axis=1)
            cg[bad] = 0.0
            chunk = cg.reshape(r1 - r0, N)
        rot = _fwht_unnorm_f64(chunk, group)
        rg = rot.reshape((r1 - r0) * ng, group)
        rg_clean = np.where(np.isfinite(rg), rg, 0.0)
        amax = np.abs(rg_clean).max(axis=1)
        raw_sc = amax / 127.0
        valid = np.isfinite(raw_sc) & (raw_sc > 0.0)
        sc_raw = np.where(valid, raw_sc, 1.0)
        q_f = np.clip(np.rint(rg_clean / sc_raw[:, None]), -127.0, 127.0)
        q_f = np.where(np.isfinite(q_f), q_f, 0.0)
        q = q_f.astype(np.int8)
        sc = np.where(valid, sc_raw * inv_g, 0.0).astype(np.float32)
        wq[qoff + r0 * N:qoff + r1 * N] = q.ravel()
        ws[soff + r0 * ng:soff + r1 * ng] = sc


def f32_to_q8h(c: Config, w_f32: np.ndarray, group: int = 64) -> Q8HWeights:
    """Pack a flat models_xl f32 weight array into Q8HWeights (int8 + FWHT-G + f32 scales)."""
    off_f = layout(c)
    off_q = layout_q8h(c, group=group)
    D, QD, KV, FF, V = c.D, c.NH * c.HD, c.NKV * c.HD, c.FF, c.V
    wq = np.empty(off_q["WT_Q"], dtype=np.int8)
    ws = np.empty(off_q["WT_S"], dtype=np.float32)
    wf = np.empty(off_q["WT_F"], dtype=np.float32)

    def copy_f(dst: int, src: int, n: int) -> None:
        wf[dst:dst + n] = w_f32[src:src + n]

    emb_src = w_f32[off_f["EMB"]:off_f["EMB"] + V * D].reshape(V, D)
    _pack_mat_q8h(emb_src, group, wq, ws, off_q["EMB"], off_q["EMB_S"])
    if not c.tied:
        lm_src = w_f32[off_f["LM"]:off_f["LM"] + V * D].reshape(V, D)
        _pack_mat_q8h(lm_src, group, wq, ws, off_q["LM"], off_q["LM_S"])
    copy_f(off_q["NORM"], off_f["NORM"], D)

    for i, t in enumerate(layer_types(c)):
        lf = off_f["L"][i]
        lq = off_q["L"][i]
        copy_f(lq["R1"], lf["R1"], D)
        if t == "attn":
            for k, M, N in (("WQ", QD, D), ("WK", KV, D), ("WV", KV, D), ("WO", D, QD)):
                _pack_mat_q8h(w_f32[lf[k]:lf[k] + M * N].reshape(M, N), group, wq, ws, lq[k], lq[k + "_S"])
            if c.bias:
                copy_f(lq["BQ"], lf["BQ"], QD)
                copy_f(lq["BK"], lf["BK"], KV)
                copy_f(lq["BV"], lf["BV"], KV)
            if c.qk_norm:
                copy_f(lq["QN"], lf["QN"], c.HD)
                copy_f(lq["KN"], lf["KN"], c.HD)
        else:
            _pack_mat_q8h(w_f32[lf["WIN"]:lf["WIN"] + 3 * D * D].reshape(3 * D, D), group, wq, ws, lq["WIN"], lq["WIN_S"])
            copy_f(lq["WCV"], lf["WCV"], D * c.conv_k)
            _pack_mat_q8h(w_f32[lf["WOUT"]:lf["WOUT"] + D * D].reshape(D, D), group, wq, ws, lq["WOUT"], lq["WOUT_S"])
            if c.conv_bias:
                copy_f(lq["BIN"], lf["BIN"], 3 * D)
                copy_f(lq["BCV"], lf["BCV"], D)
                copy_f(lq["BOUT"], lf["BOUT"], D)
        copy_f(lq["R2"], lf["R2"], D)
        for k, M, N in (("GATE", FF, D), ("UP", FF, D), ("DOWN", D, FF)):
            _pack_mat_q8h(w_f32[lf[k]:lf[k] + M * N].reshape(M, N), group, wq, ws, lq[k], lq[k + "_S"])
    return Q8HWeights(wq=wq, ws=ws, wf=wf, group=group)


def _tensor_to_f32_np(tensor: Any) -> np.ndarray:
    raw = tensor.detach().cpu().float().numpy() if hasattr(tensor, "detach") else tensor
    return np.ascontiguousarray(raw, dtype=np.float32)


def _pack_sd_mat(
    tensor: Any,
    M: int,
    N: int,
    group: int,
    wq: np.ndarray,
    ws: np.ndarray,
    qoff: int,
    soff: int,
    chunk_rows: int = 2048,
) -> None:
    """Stream-pack a 2D state-dict tensor (torch or numpy) into wq/ws row by row."""
    if tuple(tensor.shape) != (M, N):
        raise ValueError(f"unexpected weight shape {tuple(tensor.shape)}, expected {(M, N)}")
    ng = N // group
    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        chunk = _tensor_to_f32_np(tensor[r0:r1])
        _pack_mat_q8h(chunk, group, wq, ws, qoff + r0 * N, soff + r0 * ng, chunk_rows=r1 - r0)


def state_dict_to_q8h(
    c: Config,
    sd: dict,
    group: int = 64,
    *,
    chunk_rows: int = 2048,
) -> Q8HWeights:
    """Stream-pack a HF state_dict directly into Q8HWeights without allocating flat w_f32.

    Produces bit-exact identical ``wq``, ``ws``, ``wf`` arrays to
    ``f32_to_q8h(c, models_xl.hf_weights(c, sd, dtype="f32"), group=group)``.
    """
    from models_xl import _first

    off_q = layout_q8h(c, group=group)
    D, QD, KV, FF, V = c.D, c.NH * c.HD, c.NKV * c.HD, c.FF, c.V
    wq = np.empty(off_q["WT_Q"], dtype=np.int8)
    ws = np.empty(off_q["WT_S"], dtype=np.float32)
    wf = np.empty(off_q["WT_F"], dtype=np.float32)

    def copy_sd(dst: int, key: str, n: int) -> None:
        arr = _tensor_to_f32_np(sd[key]).ravel()
        if arr.size != n:
            raise ValueError(f"unexpected tensor size for {key}: {arr.size}, expected {n}")
        wf[dst:dst + n] = arr

    _pack_sd_mat(sd["model.embed_tokens.weight"], V, D, group, wq, ws, off_q["EMB"], off_q["EMB_S"], chunk_rows)
    if not c.tied:
        lm_key = "lm_head.weight" if "lm_head.weight" in sd else "model.embed_tokens.weight"
        _pack_sd_mat(sd[lm_key], V, D, group, wq, ws, off_q["LM"], off_q["LM_S"], chunk_rows)
    copy_sd(off_q["NORM"], _first(sd, "model.norm.weight", "model.embedding_norm.weight"), D)

    for i, t in enumerate(layer_types(c)):
        lq = off_q["L"][i]
        p = f"model.layers.{i}"
        copy_sd(lq["R1"], _first(sd, f"{p}.input_layernorm.weight", f"{p}.operator_norm.weight"), D)
        if t == "attn":
            for field, pre, M, N in (
                ("WQ", "q_proj", QD, D),
                ("WK", "k_proj", KV, D),
                ("WV", "v_proj", KV, D),
                ("WO", "o_proj", D, QD),
            ):
                wkey = _first(
                    sd,
                    f"{p}.self_attn.{pre}.weight",
                    f"{p}.self_attn.out_proj.weight" if pre == "o_proj" else f"{p}.self_attn.{pre}.weight",
                )
                _pack_sd_mat(sd[wkey], M, N, group, wq, ws, lq[field], lq[field + "_S"], chunk_rows)
                bname = f"{p}.self_attn.{'out_proj' if pre == 'o_proj' else pre}.bias"
                if c.bias and bname in sd and ("B" + field[1]) in lq:
                    copy_sd(lq["B" + field[1]], bname, M)
            if c.qk_norm:
                copy_sd(lq["QN"], _first(sd, f"{p}.self_attn.q_layernorm.weight", f"{p}.self_attn.q_norm.weight"), c.HD)
                copy_sd(lq["KN"], _first(sd, f"{p}.self_attn.k_layernorm.weight", f"{p}.self_attn.k_norm.weight"), c.HD)
        else:
            _pack_sd_mat(sd[f"{p}.conv.in_proj.weight"], 3 * D, D, group, wq, ws, lq["WIN"], lq["WIN_S"], chunk_rows)
            copy_sd(lq["WCV"], f"{p}.conv.conv.weight", D * c.conv_k)
            _pack_sd_mat(sd[f"{p}.conv.out_proj.weight"], D, D, group, wq, ws, lq["WOUT"], lq["WOUT_S"], chunk_rows)
            if c.conv_bias:
                copy_sd(lq["BIN"], f"{p}.conv.in_proj.bias", 3 * D)
                copy_sd(lq["BCV"], f"{p}.conv.conv.bias", D)
                copy_sd(lq["BOUT"], f"{p}.conv.out_proj.bias", D)
        copy_sd(lq["R2"], _first(sd, f"{p}.post_attention_layernorm.weight", f"{p}.ffn_norm.weight"), D)
        _pack_sd_mat(sd[_first(sd, f"{p}.mlp.gate_proj.weight", f"{p}.feed_forward.w1.weight", f"{p}.mlp.w1.weight")], FF, D, group, wq, ws, lq["GATE"], lq["GATE_S"], chunk_rows)
        _pack_sd_mat(sd[_first(sd, f"{p}.mlp.up_proj.weight", f"{p}.feed_forward.w3.weight", f"{p}.mlp.w3.weight")], FF, D, group, wq, ws, lq["UP"], lq["UP_S"], chunk_rows)
        _pack_sd_mat(sd[_first(sd, f"{p}.mlp.down_proj.weight", f"{p}.feed_forward.w2.weight", f"{p}.mlp.w2.weight")], D, FF, group, wq, ws, lq["DOWN"], lq["DOWN_S"], chunk_rows)
    return Q8HWeights(wq=wq, ws=ws, wf=wf, group=group)


def _matvec_q8h_xl(matvec_attr: str, group: int, mr: int = 4) -> str:
    accs = "\n".join(f"    let a{r}: f32 = 0.0" for r in range(mr))
    gaccs = "\n".join(f"      let d{r}: f32 = 0.0" for r in range(mr))
    rows = "\n".join(f"      let qb{r}: usize = qoff + (i * {mr} + {r}) * N + grp * QG" for r in range(mr))
    wvs = "\n".join(f"        let wv{r}: f32 = f32(wq[qb{r} + k])" for r in range(mr))
    fmas = "\n".join(f"        d{r} += wv{r} * xv" for r in range(mr))
    eps = "\n".join(f"      a{r} += d{r} * ws[soff + (i * {mr} + {r}) * ng + grp]" for r in range(mr))
    sts = "\n".join(f"    out[i * {mr} + {r}] = a{r}" for r in range(mr))
    return f"""{matvec_attr}fn mv_q8h<M: usize, N: usize>(out: f32[M], wq: i8[WT_Q], ws: f32[WT_S], qoff: usize, soff: usize, x: f32[N]) -> void {{
  let mg: usize = M / {mr}
  let ng: usize = N / QG
  for i in 0..mg {{
{accs}
    for grp in 0..ng {{
      let kb: usize = grp * QG
{rows}
{gaccs}
      for k in 0..QG {{
        let xv: f32 = x[kb + k]
{wvs}
{fmas}
      }}
{eps}
    }}
{sts}
  }}
  let rem_start: usize = mg * {mr}
  for i in rem_start..M {{
    let acc: f32 = 0.0
    for grp in 0..ng {{
      let kb: usize = grp * QG
      let qb: usize = qoff + i * N + kb
      let d: f32 = 0.0
      for k in 0..QG {{ d += f32(wq[qb + k]) * x[kb + k] }}
      acc += d * ws[soff + i * ng + grp]
    }}
    out[i] = acc
  }}
}}"""


def _mm_batch_q8h_xl(matvec_attr: str, mr: int = 4, tb: int = _PREFILL_TB) -> str:
    accs = "\n".join(f"      let a{r}_{t}: f32 = 0.0" for r in range(mr) for t in range(tb))
    wvs = "\n".join(f"        let wv{r}: f32 = wtmp[{r}, k]" for r in range(mr))
    fmas = "\n".join(f"        a{r}_{t} += wv{r} * x[base + {t}, k]" for r in range(mr) for t in range(tb))
    sts = "\n".join(f"      out[i * {mr} + {r}, base + {t}] = a{r}_{t}" for r in range(mr) for t in range(tb))
    t_accs = "\n".join(f"      let a{t}: f32 = 0.0" for t in range(tb))
    t_fmas = "\n".join(f"        a{t} += wv * x[base + {t}, k]" for t in range(tb))
    t_sts = "\n".join(f"      out[i, base + {t}] = a{t}" for t in range(tb))
    return f"""{matvec_attr}fn mm_q8h<M: usize, N: usize>(out: f32[M][SMAX_P], wq: i8[WT_Q], ws: f32[WT_S], qoff: usize, soff: usize, x: f32[SMAX_P][N], nblk: usize) -> void {{
  let mg: usize = M / {mr}
  let ng: usize = N / QG
  for i in 0..mg {{
    let wtmp: f32[{mr}][N]
    for r in 0..{mr} {{
      let row: usize = qoff + (i * {mr} + r) * N
      let srow: usize = soff + (i * {mr} + r) * ng
      for grp in 0..ng {{
        let sv: f32 = ws[srow + grp]
        let kb: usize = grp * QG
        for k in 0..QG {{ wtmp[r, kb + k] = f32(wq[row + kb + k]) * sv }}
      }}
    }}
    for blk in 0..nblk {{
      let base: usize = blk * {tb}
{accs}
      for k in 0..N {{
{wvs}
{fmas}
      }}
{sts}
    }}
  }}
  let rem_start: usize = mg * {mr}
  for i in rem_start..M {{
    let wtmp1: f32[N]
    let row: usize = qoff + i * N
    let srow: usize = soff + i * ng
    for grp in 0..ng {{
      let sv: f32 = ws[srow + grp]
      let kb: usize = grp * QG
      for k in 0..QG {{ wtmp1[kb + k] = f32(wq[row + kb + k]) * sv }}
    }}
    for blk in 0..nblk {{
      let base: usize = blk * {tb}
{t_accs}
      for k in 0..N {{
        let wv: f32 = wtmp1[k]
{t_fmas}
      }}
{t_sts}
    }}
  }}
}}"""


def xl_source_q8h(c: Config, *, group: int = 64, parallel_shards: int = 0) -> str:
    off = layout_q8h(c, group=group)
    if parallel_shards < 0 or parallel_shards > 64:
        raise ValueError(f"parallel_shards must be in 0..64, got {parallel_shards}")
    ltypes = layer_types(c)
    has_attn = any(t == "attn" for t in ltypes)
    has_conv = any(t == "conv" for t in ltypes)
    tb = _PREFILL_TB
    smax_p = _smax_pad(c.SMAX)
    matvec_attr = f"@parallel_det({parallel_shards})\n" if parallel_shards > 0 else ""

    dec_parts = []
    pre_calls = []
    for i, t in enumerate(ltypes):
        li = {k: f"usize({v})" for k, v in off["L"][i].items()}
        if t == "attn":
            bias = ""
            if c.bias:
                bias = (
                    f"  addb(q_{i}, wf, {li['BQ']})\n"
                    f"  addb(k_{i}, wf, {li['BK']})\n"
                    f"  addb(v_{i}, wf, {li['BV']})"
                )
            qkn = ""
            if c.qk_norm:
                qkn = (
                    f"  for hh in 0..NH {{ rmsnorm_hd(q_{i}, hh * HD, wf, {li['QN']}) }}\n"
                    f"  for hh in 0..NKV {{ rmsnorm_hd(k_{i}, hh * HD, wf, {li['KN']}) }}"
                )
            dec_parts.append(f"""
  let n_{i}: f32[D]
  rmsnorm(n_{i}, h, wf, {li['R1']})
  fwht_vec(n_{i})
  let q_{i}: f32[QD]
  let k_{i}: f32[KV]
  let v_{i}: f32[KV]
  mv_q8h(q_{i}, wq, ws, {li['WQ']}, {li['WQ_S']}, n_{i})
  mv_q8h(k_{i}, wq, ws, {li['WK']}, {li['WK_S']}, n_{i})
  mv_q8h(v_{i}, wq, ws, {li['WV']}, {li['WV_S']}, n_{i})
{bias}
{qkn}
  for hh in 0..NH {{ rope(q_{i}, rcos, rsin, hh * HD) }}
  for hh in 0..NKV {{ rope(k_{i}, rcos, rsin, hh * HD) }}
  for d in 0..KV {{
    kc[{i}][pos[0]][d] = k_{i}[d]
    vc[{i}][pos[0]][d] = v_{i}[d]
  }}
  let att_{i}: f32[QD]
  attention(att_{i}, q_{i}, kc, vc, {i}, pos[0] + 1)
  fwht_vec(att_{i})
  let o_{i}: f32[D]
  mv_q8h(o_{i}, wq, ws, {li['WO']}, {li['WO_S']}, att_{i})
  for d in 0..D {{ h[d] += o_{i}[d] }}
""")
            extra_args = ""
            if c.bias:
                extra_args += f", {li['BQ']}, {li['BK']}, {li['BV']}"
            if c.qk_norm:
                extra_args += f", {li['QN']}, {li['KN']}"
            pre_calls.append(
                f"  prefill_attn_layer(usize({i}), ntok, nblk, npad, start_pos, wq, ws, wf, "
                f"{li['R1']}, {li['WQ']}, {li['WQ_S']}, {li['WK']}, {li['WK_S']}, "
                f"{li['WV']}, {li['WV_S']}, {li['WO']}, {li['WO_S']}{extra_args}, "
                f"kc, vc, h_b, n_b, q_b, k_b, v_b, att_b, o_b)"
            )
        else:
            bin_ = f"  addb(bc_{i}, wf, {li['BIN']})" if c.conv_bias else ""
            bcv = f"    acc += wf[{li['BCV']} + d]" if c.conv_bias else ""
            bout = f"  addb(o_{i}, wf, {li['BOUT']})" if c.conv_bias else ""
            dec_parts.append(f"""
  let n_{i}: f32[D]
  rmsnorm(n_{i}, h, wf, {li['R1']})
  fwht_vec(n_{i})
  let bc_{i}: f32[W3]
  mv_q8h(bc_{i}, wq, ws, {li['WIN']}, {li['WIN_S']}, n_{i})
{bin_}
  let gx_{i}: f32[D]
  for d in 0..D {{ gx_{i}[d] = bc_{i}[d] * bc_{i}[2 * D + d] }}
  for d in 0..D {{
    for j in 0..CK1 {{ cc[{i}][j][d] = cc[{i}][j + 1][d] }}
    cc[{i}][CK1][d] = gx_{i}[d]
  }}
  let cv_{i}: f32[D]
  for d in 0..D {{
    let acc: f32 = 0.0
    for j in 0..CK {{ acc += wf[{li['WCV']} + d * CK + j] * cc[{i}][j][d] }}
{bcv}
    cv_{i}[d] = acc * bc_{i}[D + d]
  }}
  fwht_vec(cv_{i})
  let o_{i}: f32[D]
  mv_q8h(o_{i}, wq, ws, {li['WOUT']}, {li['WOUT_S']}, cv_{i})
{bout}
  for d in 0..D {{ h[d] += o_{i}[d] }}
""")
            extra_cargs = f", {li['BIN']}, {li['BCV']}, {li['BOUT']}" if c.conv_bias else ""
            pre_calls.append(
                f"  prefill_conv_layer(usize({i}), ntok, nblk, npad, wq, ws, wf, "
                f"{li['R1']}, {li['WIN']}, {li['WIN_S']}, {li['WCV']}, {li['WOUT']}, {li['WOUT_S']}{extra_cargs}, "
                f"cc, h_b, n_b, bc_b, cv_b, o_b)"
            )
        dec_parts.append(f"""
  let n2_{i}: f32[D]
  rmsnorm(n2_{i}, h, wf, {li['R2']})
  fwht_vec(n2_{i})
  let g_{i}: f32[FF]
  let u_{i}: f32[FF]
  mv_q8h(g_{i}, wq, ws, {li['GATE']}, {li['GATE_S']}, n2_{i})
  mv_q8h(u_{i}, wq, ws, {li['UP']}, {li['UP_S']}, n2_{i})
  for f in 0..FF {{ g_{i}[f] = swiglu_fast(g_{i}[f], u_{i}[f]) }}
  fwht_vec(g_{i})
  let m_{i}: f32[D]
  mv_q8h(m_{i}, wq, ws, {li['DOWN']}, {li['DOWN_S']}, g_{i})
  for d in 0..D {{ h[d] += m_{i}[d] }}
""")
        pre_calls.append(
            f"  prefill_mlp_layer(ntok, nblk, npad, wq, ws, wf, "
            f"{li['R2']}, {li['GATE']}, {li['GATE_S']}, {li['UP']}, {li['UP_S']}, "
            f"{li['DOWN']}, {li['DOWN_S']}, h_b, n_b, g_b, u_b, act_b, m_b)"
        )

    attn_fn = ""
    if has_attn:
        bias_qkv = ""
        if c.bias:
            bias_qkv = "    addb(qt, wf, bq)\n    addb(kt, wf, bk)\n    addb(vt, wf, bv)\n"
        qkn_blk = ""
        if c.qk_norm:
            qkn_blk = (
                "    for hh in 0..NH { rmsnorm_hd(qt, hh * HD, wf, qn) }\n"
                "    for hh in 0..NKV { rmsnorm_hd(kt, hh * HD, wf, kn) }\n"
            )
        extra_sig = ""
        if c.bias:
            extra_sig += ", bq: usize, bk: usize, bv: usize"
        if c.qk_norm:
            extra_sig += ", qn: usize, kn: usize"
        attn_fn = f"""
{matvec_attr}fn attention_batch(
    out: f32[SMAX_P][QD], q_b: f32[QD][SMAX_P],
    kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
    layer: usize, ntok: usize, start_pos: usize) -> void {{
  for t in 0..ntok {{
    let qt: f32[QD]
    let attt: f32[QD]
    for d in 0..QD {{ qt[d] = q_b[d, t] }}
    attention(attt, qt, kc, vc, layer, start_pos + t + 1)
    for d in 0..QD {{ out[t, d] = attt[d] }}
  }}
}}

fn prefill_attn_layer(
    layer: usize, ntok: usize, nblk: usize, npad: usize, start_pos: usize,
    wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
    r1: usize, wqo: usize, wqs: usize, wko: usize, wks: usize,
    wvo: usize, wvs: usize, woo: usize, wos: usize{extra_sig},
    kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    q_b: f32[QD][SMAX_P], k_b: f32[KV][SMAX_P], v_b: f32[KV][SMAX_P],
    att_b: f32[SMAX_P][QD], o_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, wf, r1, ntok, npad)
  fwht_batch(n_b, ntok)
  mm_q8h(q_b, wq, ws, wqo, wqs, n_b, nblk)
  mm_q8h(k_b, wq, ws, wko, wks, n_b, nblk)
  mm_q8h(v_b, wq, ws, wvo, wvs, n_b, nblk)
  let qt: f32[QD]
  let kt: f32[KV]
  let vt: f32[KV]
  let rcos: f32[HALF]
  let rsin: f32[HALF]
  let inv: f32[HALF]
  for d in 0..HALF {{ inv[d] = 1.0 / pow(THETA, f32(2 * d) / f32(HD)) }}
  for t in 0..ntok {{
    let pos: usize = start_pos + t
    let pf: f32 = f32(pos)
    for d in 0..HALF {{
      let ang: f32 = pf * inv[d]
      rcos[d] = cos(ang)
      rsin[d] = sin(ang)
    }}
    for d in 0..QD {{ qt[d] = q_b[d, t] }}
    for d in 0..KV {{
      kt[d] = k_b[d, t]
      vt[d] = v_b[d, t]
    }}
{bias_qkv}{qkn_blk}    for hh in 0..NH {{ rope(qt, rcos, rsin, hh * HD) }}
    for hh in 0..NKV {{ rope(kt, rcos, rsin, hh * HD) }}
    for d in 0..QD {{ q_b[d, t] = qt[d] }}
    for d in 0..KV {{
      kc[layer][pos][d] = kt[d]
      vc[layer][pos][d] = vt[d]
    }}
  }}
  attention_batch(att_b, q_b, kc, vc, layer, ntok, start_pos)
  fwht_batch(att_b, ntok)
  for t in ntok..npad {{
    for d in 0..QD {{ att_b[t, d] = 0.0 }}
  }}
  mm_q8h(o_b, wq, ws, woo, wos, att_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{ h_b[t, d] += o_b[d, t] }}
  }}
}}
"""

    conv_fn = ""
    if has_conv:
        extra_csig = ", bin: usize, bcv: usize, bout: usize" if c.conv_bias else ""
        c_bin = "    addb(bct, wf, bin)\n" if c.conv_bias else ""
        c_bcv = "      acc += wf[bcv + d]\n" if c.conv_bias else ""
        c_bout = "      h_b[t, d] += o_b[d, t] + wf[bout + d]" if c.conv_bias else "      h_b[t, d] += o_b[d, t]"
        conv_fn = f"""
fn prefill_conv_layer(
    layer: usize, ntok: usize, nblk: usize, npad: usize,
    wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
    r1: usize, win: usize, win_s: usize, wcv: usize, wout: usize, wout_s: usize{extra_csig},
    cc: f32[NL][CK][D],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    bc_b: f32[W3][SMAX_P], cv_b: f32[SMAX_P][D], o_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, wf, r1, ntok, npad)
  fwht_batch(n_b, ntok)
  mm_q8h(bc_b, wq, ws, win, win_s, n_b, nblk)
  let bct: f32[W3]
  for t in 0..ntok {{
    for d in 0..W3 {{ bct[d] = bc_b[d, t] }}
{c_bin}    for d in 0..D {{
      let gx: f32 = bct[d] * bct[2 * D + d]
      for j in 0..CK1 {{ cc[layer][j][d] = cc[layer][j + 1][d] }}
      cc[layer][CK1][d] = gx
      let acc: f32 = 0.0
      for j in 0..CK {{ acc += wf[wcv + d * CK + j] * cc[layer][j][d] }}
{c_bcv}      cv_b[t, d] = acc * bct[D + d]
    }}
  }}
  fwht_batch(cv_b, ntok)
  for t in ntok..npad {{
    for d in 0..D {{ cv_b[t, d] = 0.0 }}
  }}
  mm_q8h(o_b, wq, ws, wout, wout_s, cv_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{
{c_bout}
    }}
  }}
}}
"""

    bc_param = ", bc_b: f32[W3][SMAX_P], cv_b: f32[SMAX_P][D]" if has_conv else ""
    return f"""
// generated by notebooks/models_xl_q8h.py - Q8 + FWHT-{group} for {c.name}
const D: usize = {c.D}
const QD: usize = {c.NH * c.HD}
const NH: usize = {c.NH}
const NKV: usize = {c.NKV}
const HD: usize = {c.HD}
const KV: usize = {c.NKV * c.HD}
const FF: usize = {c.FF}
const V: usize = {c.V}
const NL: usize = {c.NL}
const SMAX: usize = {c.SMAX}
const SMAX_P: usize = {smax_p}
const QG: usize = {group}
const NG_D: usize = {c.D // group}
const THETA: f32 = {repr(float(c.theta))}
const SCALE: f32 = {repr(float(off['SCALE']))}
const G: usize = {off['G']}
const EPS: f32 = {repr(float(c.eps))}
const HALF: usize = HD / 2
const EMB: usize = {off['EMB']}
const EMB_S: usize = {off['EMB_S']}
const NORM: usize = {off['NORM']}
const LM: usize = {off['LM']}
const LM_S: usize = {off['LM_S']}
const WT_Q: usize = {off['WT_Q']}
const WT_S: usize = {off['WT_S']}
const WT_F: usize = {off['WT_F']}
const CK: usize = {off['CK']}
const CK1: usize = CK - 1
const W3: usize = 3 * D

fn fwht_vec<N: usize>(x: f32[N]) -> void {{
  let ng: usize = N / QG
  for g in 0..ng {{
    let goff: usize = g * QG
    let step: usize = 1
    while step < QG {{
      let span: usize = step * 2
      let base: usize = 0
      while base < QG {{
        for j in 0..step {{
          let i0: usize = goff + base + j
          let i1: usize = i0 + step
          let a: f32 = x[i0]
          let b: f32 = x[i1]
          x[i0] = a + b
          x[i1] = a - b
        }}
        base += span
      }}
      step = span
    }}
  }}
}}

{matvec_attr}fn fwht_batch<N: usize>(x: f32[SMAX_P][N], ntok: usize) -> void {{
  let ng: usize = N / QG
  for t in 0..ntok {{
    for g in 0..ng {{
      let goff: usize = g * QG
      let step: usize = 1
      while step < QG {{
        let span: usize = step * 2
        let base: usize = 0
        while base < QG {{
          for j in 0..step {{
            let i0: usize = goff + base + j
            let i1: usize = i0 + step
            let a: f32 = x[t, i0]
            let b: f32 = x[t, i1]
            x[t, i0] = a + b
            x[t, i1] = a - b
          }}
          base += span
        }}
        step = span
      }}
    }}
  }}
}}

fn rmsnorm(out: f32[D], x: f32[D], wf: f32[WT_F], off: usize) -> void {{
  let s: f64 = 0.0
  for d in 0..D {{
    let xd: f64 = f64(x[d])
    s += xd * xd
  }}
  let rs: f32 = f32(sqrt(s / f64(D) + f64(EPS)))
  for d in 0..D {{ out[d] = x[d] / rs * wf[off + d] }}
}}

fn rmsnorm_hd<S: usize>(x: f32[S], xo: usize, wf: f32[WT_F], off: usize) -> void {{
  let s: f64 = 0.0
  for d in 0..HD {{
    let xd: f64 = f64(x[xo + d])
    s += xd * xd
  }}
  let rs: f32 = f32(sqrt(s / f64(HD) + f64(EPS)))
  for d in 0..HD {{ x[xo + d] = x[xo + d] / rs * wf[off + d] }}
}}

fn addb<M: usize>(x: f32[M], wf: f32[WT_F], off: usize) -> void {{
  for i in 0..M {{ x[i] += wf[off + i] }}
}}

fn rope_sincos(rcos: f32[HALF], rsin: f32[HALF], pos: usize) -> void {{
  for d in 0..HALF {{
    let inv: f32 = 1.0 / pow(THETA, f32(2 * d) / f32(HD))
    let ang: f32 = f32(pos) * inv
    rcos[d] = cos(ang)
    rsin[d] = sin(ang)
  }}
}}

fn rope<S: usize>(x: f32[S], rcos: f32[HALF], rsin: f32[HALF], off: usize) -> void {{
  for d in 0..HALF {{
    let c: f32 = rcos[d]
    let s: f32 = rsin[d]
    let a: f32 = x[off + d]
    let b: f32 = x[off + d + HALF]
    x[off + d] = a * c - b * s
    x[off + d + HALF] = b * c + a * s
  }}
}}

fn attention(out: f32[QD], q: f32[QD], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
             layer: usize, npos: usize) -> void {{
  let s: f32[SMAX]
  for hh in 0..NH {{
    let kvh: usize = hh / G
    let ho: usize = hh * HD
    let ko: usize = kvh * HD
    for t in 0..npos {{
      let acc: f32 = 0.0
      for d in 0..HD {{ acc += q[ho + d] * kc[layer][t][ko + d] }}
      s[t] = acc * SCALE
    }}
    let mx: f32 = s[0]
    for t in 1..npos {{ if s[t] > mx {{ mx = s[t] }} }}
    let sum: f32 = 0.0
    for t in 0..npos {{
      s[t] = exp_fast(s[t] - mx)
      sum += s[t]
    }}
    let inv_sum: f32 = 1.0 / sum
    for d in 0..HD {{ out[ho + d] = 0.0 }}
    for t in 0..npos {{
      let st: f32 = s[t] * inv_sum
      for d in 0..HD {{ out[ho + d] += st * vc[layer][t][ko + d] }}
    }}
  }}
}}

{_matvec_q8h_xl(matvec_attr, group, mr=4)}

{_mm_batch_q8h_xl(matvec_attr, mr=4, tb=tb)}

fn rmsnorm_batch(out: f32[SMAX_P][D], x: f32[SMAX_P][D], wf: f32[WT_F], off: usize, ntok: usize, npad: usize) -> void {{
  for t in 0..ntok {{
    let s: f64 = 0.0
    for d in 0..D {{
      let xd: f64 = f64(x[t, d])
      s += xd * xd
    }}
    let rs: f32 = f32(sqrt(s / f64(D) + f64(EPS)))
    for d in 0..D {{ out[t, d] = x[t, d] / rs * wf[off + d] }}
  }}
  for t in ntok..npad {{
    for d in 0..D {{ out[t, d] = 0.0 }}
  }}
}}

{matvec_attr}fn silu_tpose_batch(
    act_b: f32[SMAX_P][FF], g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    tb_blk: usize, fg: usize) -> void {{
  for blk in 0..tb_blk {{
    let t0: usize = blk * 16
    let tmp: f32[16][16]
    for fb in 0..fg {{
      let f0: usize = fb * 16
      for r in 0..16 {{
        let fr: usize = f0 + r
        for c in 0..16 {{
          tmp[r, c] = swiglu_fast(g_b[fr, t0 + c], u_b[fr, t0 + c])
        }}
      }}
      for c in 0..16 {{
        let tc: usize = t0 + c
        for r in 0..16 {{
          act_b[tc, f0 + r] = tmp[r, c]
        }}
      }}
    }}
  }}
}}
{attn_fn}{conv_fn}
fn prefill_mlp_layer(
    ntok: usize, nblk: usize, npad: usize,
    wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
    r2: usize, gate: usize, gate_s: usize, up: usize, up_s: usize, down: usize, down_s: usize,
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    act_b: f32[SMAX_P][FF], m_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, wf, r2, ntok, npad)
  fwht_batch(n_b, ntok)
  mm_q8h(g_b, wq, ws, gate, gate_s, n_b, nblk)
  mm_q8h(u_b, wq, ws, up, up_s, n_b, nblk)
  let tb_blk: usize = ntok / 16
  let t_rem: usize = tb_blk * 16
  let fg: usize = FF / 16
  let f_rem: usize = fg * 16
  if tb_blk > 0 && fg > 0 {{
    silu_tpose_batch(act_b, g_b, u_b, tb_blk, fg)
  }}
  for t in 0..t_rem {{
    for f in f_rem..FF {{
      act_b[t, f] = swiglu_fast(g_b[f, t], u_b[f, t])
    }}
  }}
  for t in t_rem..ntok {{
    for f in 0..FF {{
      act_b[t, f] = swiglu_fast(g_b[f, t], u_b[f, t])
    }}
  }}
  fwht_batch(act_b, ntok)
  for t in ntok..npad {{
    for f in 0..FF {{ act_b[t, f] = 0.0 }}
  }}
  mm_q8h(m_b, wq, ws, down, down_s, act_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{ h_b[t, d] += m_b[d, t] }}
  }}
}}

fn embed_q8h(h: f32[D], wq: i8[WT_Q], ws: f32[WT_S], tk: usize) -> void {{
  for grp in 0..NG_D {{
    let sv: f32 = ws[EMB_S + tk * NG_D + grp]
    let kb: usize = grp * QG
    for k in 0..QG {{ h[kb + k] = f32(wq[EMB + tk * D + kb + k]) * sv }}
  }}
  fwht_vec(h)
}}

@export
fn embed_token(out: f32[D], tok: usize, wq: i8[WT_Q], ws: f32[WT_S]) -> void {{
  embed_q8h(out, wq, ws, tok)
}}

@export
fn forward_hidden_vec(hn_out: f32[D], h_in: f32[D], pos: usize[1],
                      wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                      kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let h: f32[D]
  for d in 0..D {{ h[d] = h_in[d] }}
  let rcos: f32[HALF]
  let rsin: f32[HALF]
  rope_sincos(rcos, rsin, pos[0])
{''.join(dec_parts)}
  let hn: f32[D]
  rmsnorm(hn, h, wf, NORM)
  for d in 0..D {{ hn_out[d] = hn[d] }}
}}

fn forward_hidden(hn_out: f32[D], tok: usize[1], pos: usize[1],
                  wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                  kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let h_in: f32[D]
  embed_token(h_in, tok[0], wq, ws)
  forward_hidden_vec(hn_out, h_in, pos, wq, ws, wf, kc, vc, cc)
}}

@export
fn lm_head_proj(logits: f32[V], hn_in: f32[D], wq: i8[WT_Q], ws: f32[WT_S]) -> void {{
  let hn_rot: f32[D]
  for d in 0..D {{ hn_rot[d] = hn_in[d] }}
  fwht_vec(hn_rot)
  mv_q8h(logits, wq, ws, LM, LM_S, hn_rot)
}}

@export
fn forward(logits: f32[V], hn_out: f32[D], tok: usize[1], pos: usize[1],
           wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
           kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  forward_hidden(hn_out, tok, pos, wq, ws, wf, kc, vc, cc)
  lm_head_proj(logits, hn_out, wq, ws)
}}

@export
fn forward_embed(logits: f32[V], hn_out: f32[D], h_in: f32[D], pos: usize[1],
                 wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                 kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  forward_hidden_vec(hn_out, h_in, pos, wq, ws, wf, kc, vc, cc)
  lm_head_proj(logits, hn_out, wq, ws)
}}

@export
fn think_latent(hn_out: f32[D], h_init: f32[D], start_pos: usize, n_steps: usize,
                wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let cur: f32[D]
  for d in 0..D {{ cur[d] = h_init[d] }}
  if n_steps == 0 {{
    for d in 0..D {{ hn_out[d] = cur[d] }}
    return
  }}
  let pb: usize[1]
  for step in 0..n_steps {{
    pb[0] = start_pos + step
    forward_hidden_vec(hn_out, cur, pb, wq, ws, wf, kc, vc, cc)
    for d in 0..D {{ cur[d] = hn_out[d] }}
  }}
}}

@export
fn prefill_tokens(logits: f32[V], hn_out: f32[D], toks: usize[SMAX], ntok: usize, start_pos: usize,
                  wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                  kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let tb: usize[1]
  let pb: usize[1]
  for i in 0..ntok {{
    tb[0] = toks[i]
    pb[0] = start_pos + i
    forward_hidden(hn_out, tb, pb, wq, ws, wf, kc, vc, cc)
  }}
  if ntok > 0 {{
    let hn_rot: f32[D]
    for d in 0..D {{ hn_rot[d] = hn_out[d] }}
    fwht_vec(hn_rot)
    mv_q8h(logits, wq, ws, LM, LM_S, hn_rot)
  }}
}}

@export
fn prefill_batched(
    logits: f32[V], hn_out: f32[D], toks: usize[SMAX], ntok: usize, start_pos: usize,
    wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
    kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    q_b: f32[QD][SMAX_P], k_b: f32[KV][SMAX_P], v_b: f32[KV][SMAX_P],
    att_b: f32[SMAX_P][QD], o_b: f32[D][SMAX_P],
    g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    act_b: f32[SMAX_P][FF], m_b: f32[D][SMAX_P]{bc_param}) -> void {{
  if ntok == 0 {{ return }}
  let nblk: usize = (ntok + {tb - 1}) / {tb}
  let npad: usize = nblk * {tb}
  let hr: f32[D]
  for t in 0..ntok {{
    embed_q8h(hr, wq, ws, toks[t])
    for d in 0..D {{ h_b[t, d] = hr[d] }}
  }}
  for t in ntok..npad {{
    for d in 0..D {{ h_b[t, d] = 0.0 }}
  }}
{chr(10).join(pre_calls)}
  let h_last: f32[D]
  let last: usize = ntok - 1
  for d in 0..D {{ h_last[d] = h_b[last, d] }}
  rmsnorm(hn_out, h_last, wf, NORM)
  let hn_rot: f32[D]
  for d in 0..D {{ hn_rot[d] = hn_out[d] }}
  fwht_vec(hn_rot)
  mv_q8h(logits, wq, ws, LM, LM_S, hn_rot)
}}

@export
fn generate_greedy(out_toks: usize[SMAX], logits: f32[V], hn_out: f32[D],
                   seed_tok: usize, start_pos: usize, ngen: usize,
                   wq: i8[WT_Q], ws: f32[WT_S], wf: f32[WT_F],
                   kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let tb: usize[1]
  let pb: usize[1]
  let cur: usize = seed_tok
  for step in 0..ngen {{
    if step == 0 {{
      out_toks[0] = cur
    }} else {{
      tb[0] = cur
      pb[0] = start_pos + step - 1
      forward(logits, hn_out, tb, pb, wq, ws, wf, kc, vc, cc)
      let best_i: usize = 0
      let best_v: f32 = logits[0]
      for vi in 1..V {{
        if logits[vi] > best_v {{
          best_v = logits[vi]
          best_i = vi
        }}
      }}
      cur = best_i
      out_toks[step] = cur
    }}
  }}
}}
"""


def dequantize_q8h_to_f32(c: Config, qw: Q8HWeights) -> np.ndarray:
    """Reconstruct flat models_xl f32 weight array from Q8HWeights (for float64 reference tests)."""
    off_f = layout(c)
    off_q = layout_q8h(c, group=qw.group)
    D, QD, KV, FF, V = c.D, c.NH * c.HD, c.NKV * c.HD, c.FF, c.V
    out = np.zeros(off_f["WT"], dtype=np.float32)

    def unq(dst: int, qoff: int, soff: int, M: int, N: int) -> None:
        ng = N // qw.group
        mat = qw.wq[qoff:qoff + M * N].astype(np.float64).reshape(M * ng, qw.group)
        sc = qw.ws[soff:soff + M * ng].astype(np.float64)[:, None]
        rot = (mat * sc).reshape(M, N)
        out[dst:dst + M * N] = _fwht_unnorm_f64(rot, qw.group).astype(np.float32).ravel()

    def copy_f(dst: int, src: int, n: int) -> None:
        out[dst:dst + n] = qw.wf[src:src + n]

    unq(off_f["EMB"], off_q["EMB"], off_q["EMB_S"], V, D)
    if not c.tied:
        unq(off_f["LM"], off_q["LM"], off_q["LM_S"], V, D)
    copy_f(off_f["NORM"], off_q["NORM"], D)
    for i, t in enumerate(layer_types(c)):
        lf = off_f["L"][i]
        lq = off_q["L"][i]
        copy_f(lf["R1"], lq["R1"], D)
        if t == "attn":
            for k, M, N in (("WQ", QD, D), ("WK", KV, D), ("WV", KV, D), ("WO", D, QD)):
                unq(lf[k], lq[k], lq[k + "_S"], M, N)
            if c.bias:
                copy_f(lf["BQ"], lq["BQ"], QD)
                copy_f(lf["BK"], lq["BK"], KV)
                copy_f(lf["BV"], lq["BV"], KV)
            if c.qk_norm:
                copy_f(lf["QN"], lq["QN"], c.HD)
                copy_f(lf["KN"], lq["KN"], c.HD)
        else:
            unq(lf["WIN"], lq["WIN"], lq["WIN_S"], 3 * D, D)
            copy_f(lf["WCV"], lq["WCV"], D * c.conv_k)
            unq(lf["WOUT"], lq["WOUT"], lq["WOUT_S"], D, D)
            if c.conv_bias:
                copy_f(lf["BIN"], lq["BIN"], 3 * D)
                copy_f(lf["BCV"], lq["BCV"], D)
                copy_f(lf["BOUT"], lq["BOUT"], D)
        copy_f(lf["R2"], lq["R2"], D)
        for k, M, N in (("GATE", FF, D), ("UP", FF, D), ("DOWN", D, FF)):
            unq(lf[k], lq[k], lq[k + "_S"], M, N)
    return out


def _higham_gamma(n: int, u: float = 2.0 ** -24) -> float:
    nu = float(n) * u
    return nu / (1.0 - nu) if nu < 0.5 else 1.0


def _f32_round_up(x: np.ndarray) -> np.ndarray:
    """Round non-negative float64 values upward to float32 so out >= x."""
    arr = np.asarray(x, dtype=np.float64)
    out = arr.astype(np.float32)
    mask = np.isfinite(out) & (out.astype(np.float64) < arr)
    if np.any(mask):
        out = out.copy()
        out[mask] = np.nextafter(out[mask], np.float32(np.inf))
    return out


def _f32_to_bf16_round_up(x: np.ndarray) -> np.ndarray:
    """Convert non-negative float32 values to uint16 BF16 rounding upward."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    hi = u >> 16
    neg_or_zero = (u == 0) | ((u & 0x80000000) != 0)
    carry = (~neg_or_zero) & ((u & 0xFFFF) != 0) & (hi < 0x7F80)
    out = np.where(neg_or_zero, np.uint32(0), hi + carry.astype(np.uint32))
    return out.astype(np.uint16)


def _pack_nibbles_g64(arr_u8: np.ndarray) -> np.ndarray:
    """Pack uint8 values [0..15] of shape [M, N] (N%64==0) into [M, N//2] for AVX-512 unpack."""
    M, N = arr_u8.shape
    if N % 64 != 0:
        raise ValueError(f"N must be divisible by 64, got {N}")
    a = np.asarray(arr_u8, dtype=np.uint8).reshape(M, N // 64, 2, 32)
    packed = (a[:, :, 0, :] & np.uint8(0x0F)) | ((a[:, :, 1, :] & np.uint8(0x0F)) << np.uint8(4))
    return np.ascontiguousarray(packed.reshape(M, N // 2), dtype=np.uint8)


_Q8H_OMEGA_C = r"""/* Clean-room MIT C11 kernels for Q8HOmegaHead (exact FP32 top-1/top-k). */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif

static inline double xl_om_gamma(size_t n) {
    const double u = 5.960464477539063e-8;
    const double nu = (double)n * u;
    return (nu < 0.5) ? (nu / (1.0 - nu)) : 1.0;
}

static inline void xl_om_fwht_f64_to_f32(
    float *restrict dst, double *restrict tmp, const float *restrict x,
    size_t N, size_t group) {
    const size_t ng = N / group;
    for (size_t i = 0; i < N; ++i) tmp[i] = (double)x[i];
    for (size_t g = 0; g < ng; ++g) {
        double *yg = tmp + g * group;
        for (size_t step = 1; step < group; step *= 2) {
            for (size_t base = 0; base < group; base += step * 2) {
                for (size_t j = 0; j < step; ++j) {
                    const double a = yg[base + j];
                    const double b = yg[base + j + step];
                    yg[base + j] = a + b;
                    yg[base + j + step] = a - b;
                }
            }
        }
    }
    for (size_t i = 0; i < N; ++i) dst[i] = (float)tmp[i];
}

static inline float xl_om_row_f32(const float *restrict w, const float *restrict x, size_t N) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    size_t k = 0;
    for (; k + 16 <= N; k += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + k), _mm512_loadu_ps(x + k), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; k < N; ++k) s += w[k] * x[k];
    return s;
#else
    float s = 0.0f;
    for (size_t k = 0; k < N; ++k) s += w[k] * x[k];
    return s;
#endif
}

void xl_om_eval_all_f32(float *restrict out, const float *restrict W, const float *restrict x, size_t M, size_t N) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t i = 0; i < M; ++i) {
        out[i] = xl_om_row_f32(W + i * N, x, N);
    }
}

void xl_om_eval_rows_f32(
    float *restrict out, const float *restrict W, const float *restrict x,
    const int64_t *restrict idxs, size_t n_idx, size_t N) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_idx >= 64)
    #endif
    for (size_t j = 0; j < n_idx; ++j) {
        out[j] = xl_om_row_f32(W + (size_t)idxs[j] * N, x, N);
    }
}

static inline int xl_om_all_finite(const float *x, size_t N) {
    for (size_t k = 0; k < N; ++k) {
        if (!isfinite(x[k])) return 0;
    }
    return 1;
}

/* Compute exact Q8H-FWHT-G tier-1 scores & sound Cauchy-Schwarz radii (int8 -> f32). */
int xl_om_bounds_i8f32(
    float *restrict ap_out, float *restrict err_out,
    float *restrict lo_out, float *restrict hi_out,
    const int8_t *restrict wq, const float *restrict ws,
    const float *restrict w_err_g, const float *restrict w_norm,
    const float *restrict w_err_row, const float *restrict x,
    size_t M, size_t N, size_t group) {
    if (!xl_om_all_finite(x, N)) return 0;
    const size_t ng = N / group;
    double *tmp64 = (double *)malloc(N * sizeof(double));
    float *x_rot = (float *)malloc(N * sizeof(float));
    float *x_gn = (float *)malloc(ng * sizeof(float));
    if (!tmp64 || !x_rot || !x_gn) { free(tmp64); free(x_rot); free(x_gn); return 0; }

    xl_om_fwht_f64_to_f32(x_rot, tmp64, x, N, group);
    double xn2 = 0.0;
    int ok = 1;
    for (size_t g = 0; g < ng; ++g) {
        double s = 0.0;
        const size_t kb = g * group;
        for (size_t k = 0; k < group; ++k) {
            const double v = (double)x[kb + k];
            s += v * v;
            if (!isfinite(x_rot[kb + k])) ok = 0;
        }
        const double gn_d = sqrt(s) * (1.0 + 1e-6);
        x_gn[g] = (float)gn_d;
        xn2 += s;
        if (!isfinite(x_gn[g])) ok = 0;
    }
    const double xrn_d = sqrt(xn2) * (1.0 + 1e-6);
    const double slack_mul_d = (2.0 * xl_om_gamma(N) + xl_om_gamma(ng) + 2e-6) * xrn_d;
    const float slack_mul = (float)slack_mul_d;
    const float slack_floor = (float)N * 1e-36f;
    const float ng_mul = (float)(1.0 + 2.0 * xl_om_gamma(ng) + 1e-6);
    if (!ok || !isfinite((float)xrn_d) || !isfinite(slack_mul) || !isfinite(ng_mul)) {
        free(tmp64); free(x_rot); free(x_gn);
        return 0;
    }

    int any_nonfinite = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (group == 64) {
        const size_t mg = M / 4;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(||:any_nonfinite)
        #endif
        for (size_t ig = 0; ig < mg; ++ig) {
            const size_t i0 = ig * 4;
            const int8_t *w0 = wq + i0 * N, *w1 = w0 + N, *w2 = w1 + N, *w3 = w2 + N;
            const float *s0 = ws + i0 * ng, *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (size_t g = 0; g < ng; ++g) {
                const size_t kb = g * 64;
                const __m512 x0 = _mm512_loadu_ps(x_rot + kb);
                const __m512 x1 = _mm512_loadu_ps(x_rot + kb + 16);
                const __m512 x2 = _mm512_loadu_ps(x_rot + kb + 32);
                const __m512 x3 = _mm512_loadu_ps(x_rot + kb + 48);
                #define XL_OM_DG(wi, si, ai) do { \
                    __m512 d_ = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)((wi) + kb)))), x0); \
                    d_ = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)((wi) + kb + 16)))), x1, d_); \
                    d_ = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)((wi) + kb + 32)))), x2, d_); \
                    d_ = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)((wi) + kb + 48)))), x3, d_); \
                    (ai) = _mm512_fmadd_ps(d_, _mm512_set1_ps((si)[g]), (ai)); \
                } while (0)
                XL_OM_DG(w0, s0, a0); XL_OM_DG(w1, s1, a1); XL_OM_DG(w2, s2, a2); XL_OM_DG(w3, s3, a3);
                #undef XL_OM_DG
            }
            const float vals[4] = {
                _mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2), _mm512_reduce_add_ps(a3),
            };
            for (int r = 0; r < 4; ++r) {
                const size_t idx = i0 + (size_t)r;
                __m512 ev = _mm512_setzero_ps();
                for (size_t g0 = 0; g0 < ng; g0 += 16) {
                    const size_t rem = ng - g0;
                    const __mmask16 gm = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
                    ev = _mm512_fmadd_ps(
                        _mm512_maskz_loadu_ps(gm, w_err_g + idx * ng + g0),
                        _mm512_maskz_loadu_ps(gm, x_gn + g0), ev);
                }
                const float ap = vals[r];
                const float er = _mm512_reduce_add_ps(ev) * ng_mul + (w_norm[idx] + w_err_row[idx]) * slack_mul + slack_floor;
                float lo = ap - er;
                float hi = ap + er;
                lo -= (fabsf(lo) + 1e-30f) * 2.4e-7f;
                hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
                ap_out[idx] = ap; err_out[idx] = er; lo_out[idx] = lo; hi_out[idx] = hi;
                if (!isfinite(ap) || !isfinite(er) || !isfinite(lo) || !isfinite(hi)) any_nonfinite = 1;
            }
        }
        for (size_t i = mg * 4; i < M; ++i) {
            const int8_t *wi = wq + i * N;
            const float *si = ws + i * ng;
            float ap = 0.0f, es = 0.0f;
            for (size_t g = 0; g < ng; ++g) {
                float d = 0.0f;
                const size_t kb = g * group;
                for (size_t k = 0; k < group; ++k) d += (float)wi[kb + k] * x_rot[kb + k];
                ap += d * si[g];
                es += w_err_g[i * ng + g] * x_gn[g];
            }
            const float er = es * ng_mul + (w_norm[i] + w_err_row[i]) * slack_mul + slack_floor;
            float lo = ap - er;
            float hi = ap + er;
            lo -= (fabsf(lo) + 1e-30f) * 2.4e-7f;
            hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
            ap_out[i] = ap; err_out[i] = er; lo_out[i] = lo; hi_out[i] = hi;
            if (!isfinite(ap) || !isfinite(er) || !isfinite(lo) || !isfinite(hi)) any_nonfinite = 1;
        }
    } else
#endif
    {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(||:any_nonfinite)
        #endif
        for (size_t i = 0; i < M; ++i) {
            const int8_t *wi = wq + i * N;
            const float *si = ws + i * ng;
            float ap = 0.0f, es = 0.0f;
            for (size_t g = 0; g < ng; ++g) {
                float d = 0.0f;
                const size_t kb = g * group;
                for (size_t k = 0; k < group; ++k) d += (float)wi[kb + k] * x_rot[kb + k];
                ap += d * si[g];
                es += w_err_g[i * ng + g] * x_gn[g];
            }
            const float er = es * ng_mul + (w_norm[i] + w_err_row[i]) * slack_mul + slack_floor;
            float lo = ap - er;
            float hi = ap + er;
            lo -= (fabsf(lo) + 1e-30f) * 2.4e-7f;
            hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
            ap_out[i] = ap; err_out[i] = er; lo_out[i] = lo; hi_out[i] = hi;
            if (!isfinite(ap) || !isfinite(er) || !isfinite(lo) || !isfinite(hi)) any_nonfinite = 1;
        }
    }

    free(tmp64); free(x_rot); free(x_gn);
    return any_nonfinite ? 0 : 1;
}

#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
/* VNNI-accelerated Q8H-FWHT-64 tier-1 bounds including exact activation-quantization radius. */
int xl_om_bounds_vnni_g64(
    float *restrict ap_out, float *restrict err_out,
    float *restrict lo_out, float *restrict hi_out,
    const int8_t *restrict wq, const float *restrict ws,
    const float *restrict w_err_g, const float *restrict w_q_gn,
    const float *restrict w_norm, const float *restrict w_err_row,
    const float *restrict x, size_t M, size_t N) {
    if (!xl_om_all_finite(x, N)) return 0;
    const size_t ng = N / 64;
    double *tmp64 = (double *)malloc(N * sizeof(double));
    float *x_rot = (float *)malloc(N * sizeof(float));
    uint8_t *xu = (uint8_t *)malloc(N);
    float *xs = (float *)malloc(ng * sizeof(float));
    float *x_gn = (float *)malloc(ng * sizeof(float));
    float *x_en = (float *)malloc(ng * sizeof(float));
    if (!tmp64 || !x_rot || !xu || !xs || !x_gn || !x_en) {
        free(tmp64); free(x_rot); free(xu); free(xs); free(x_gn); free(x_en);
        return 0;
    }

    xl_om_fwht_f64_to_f32(x_rot, tmp64, x, N, 64);
    const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f), vm127 = _mm512_set1_ps(-127.0f);
    const __m512i v128i = _mm512_set1_epi32(128), v128b = _mm512_set1_epi8((char)128);
    double xn2 = 0.0;
    int ok = 1;
    for (size_t g = 0; g < ng; ++g) {
        const size_t kb = g * 64;
        const __m512 x0 = _mm512_loadu_ps(x_rot + kb), x1 = _mm512_loadu_ps(x_rot + kb + 16);
        const __m512 x2 = _mm512_loadu_ps(x_rot + kb + 32), x3 = _mm512_loadu_ps(x_rot + kb + 48);
        const __m512 mx = _mm512_max_ps(
            _mm512_max_ps(_mm512_and_ps(x0, vabs_mask), _mm512_and_ps(x1, vabs_mask)),
            _mm512_max_ps(_mm512_and_ps(x2, vabs_mask), _mm512_and_ps(x3, vabs_mask)));
        const float amax = _mm512_reduce_max_ps(mx);
        if (!isfinite(amax)) { ok = 0; break; }
        if (!(amax > 0.0f)) {
            xs[g] = 0.0f;
            _mm512_storeu_si512(xu + kb, v128b);
        } else {
            xs[g] = amax * (1.0f / 127.0f);
            const __m512 vinv = _mm512_set1_ps(127.0f / amax);
            _mm_storeu_si128((__m128i *)(xu + kb),      _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x0, vinv)))), v128i)));
            _mm_storeu_si128((__m128i *)(xu + kb + 16), _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x1, vinv)))), v128i)));
            _mm_storeu_si128((__m128i *)(xu + kb + 32), _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x2, vinv)))), v128i)));
            _mm_storeu_si128((__m128i *)(xu + kb + 48), _mm512_cvtepi32_epi8(_mm512_add_epi32(_mm512_cvtps_epi32(_mm512_max_ps(vm127, _mm512_min_ps(v127, _mm512_mul_ps(x3, vinv)))), v128i)));
        }
        double s = 0.0, e = 0.0;
        const double xsd = (double)xs[g];
        for (size_t k = 0; k < 64; ++k) {
            const double xv = (double)x[kb + k];
            s += xv * xv;
            const double d = tmp64[kb + k] - (double)((int)xu[kb + k] - 128) * xsd;
            e += d * d;
        }
        x_gn[g] = (float)(sqrt(s) * (1.0 + 1e-6));
        x_en[g] = (float)(sqrt(e) * (1.0 + 1e-6));
        xn2 += s;
        if (!isfinite(xs[g]) || !isfinite(x_gn[g]) || !isfinite(x_en[g])) { ok = 0; break; }
    }
    const double xrn_d = sqrt(xn2) * (1.0 + 1e-6);
    const float slack_mul = (float)((2.0 * xl_om_gamma(N) + xl_om_gamma(ng) + 2e-6) * xrn_d);
    const float slack_floor = (float)N * 1e-36f;
    const float ng_mul = (float)(1.0 + 2.0 * xl_om_gamma(ng) + 1e-6);
    if (!ok || !isfinite((float)xrn_d) || !isfinite(slack_mul) || !isfinite(ng_mul)) {
        free(tmp64); free(x_rot); free(xu); free(xs); free(x_gn); free(x_en);
        return 0;
    }

    const __m512i v128 = _mm512_set1_epi8((char)128);
    const __m512i zero = _mm512_setzero_si512();
    const size_t mg = M / 4;
    int any_nonfinite = 0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(||:any_nonfinite)
    #endif
    for (size_t ig = 0; ig < mg; ++ig) {
        const size_t i0 = ig * 4;
        const int8_t *w0 = wq + i0 * N, *w1 = w0 + N, *w2 = w1 + N, *w3 = w2 + N;
        const float *s0 = ws + i0 * ng, *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; ++g) {
            const size_t kb = g * 64;
            const __m512i xv = _mm512_loadu_si512(xu + kb);
            const float xsv = xs[g];
            const __m512i wr0 = _mm512_loadu_si512(w0 + kb);
            const __m512i wr1 = _mm512_loadu_si512(w1 + kb);
            const __m512i wr2 = _mm512_loadu_si512(w2 + kb);
            const __m512i wr3 = _mm512_loadu_si512(w3 + kb);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr0), _mm512_dpbusd_epi32(zero, v128, wr0))), _mm512_set1_ps(s0[g] * xsv), a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr1), _mm512_dpbusd_epi32(zero, v128, wr1))), _mm512_set1_ps(s1[g] * xsv), a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr2), _mm512_dpbusd_epi32(zero, v128, wr2))), _mm512_set1_ps(s2[g] * xsv), a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr3), _mm512_dpbusd_epi32(zero, v128, wr3))), _mm512_set1_ps(s3[g] * xsv), a3);
        }
        const float vals[4] = {
            _mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2), _mm512_reduce_add_ps(a3),
        };
        for (int r = 0; r < 4; ++r) {
            const size_t idx = i0 + (size_t)r;
            __m512 ev = _mm512_setzero_ps();
            for (size_t g0 = 0; g0 < ng; g0 += 16) {
                const size_t rem = ng - g0;
                const __mmask16 gm = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
                ev = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(gm, w_err_g + idx * ng + g0), _mm512_maskz_loadu_ps(gm, x_gn + g0), ev);
                ev = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(gm, w_q_gn + idx * ng + g0), _mm512_maskz_loadu_ps(gm, x_en + g0), ev);
            }
            const float ap = vals[r];
            const float er = _mm512_reduce_add_ps(ev) * ng_mul + (w_norm[idx] + w_err_row[idx]) * slack_mul + slack_floor;
            float lo = ap - er;
            float hi = ap + er;
            lo -= (fabsf(lo) + 1e-30f) * 2.4e-7f;
            hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
            ap_out[idx] = ap; err_out[idx] = er; lo_out[idx] = lo; hi_out[idx] = hi;
            if (!isfinite(ap) || !isfinite(er) || !isfinite(lo) || !isfinite(hi)) any_nonfinite = 1;
        }
    }
    for (size_t i = mg * 4; i < M; ++i) {
        const int8_t *wi = wq + i * N;
        const float *si = ws + i * ng;
        __m512 a = _mm512_setzero_ps();
        float es = 0.0f;
        for (size_t g = 0; g < ng; ++g) {
            const size_t kb = g * 64;
            const __m512i xv = _mm512_loadu_si512(xu + kb);
            const __m512i wr = _mm512_loadu_si512(wi + kb);
            a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_dpbusd_epi32(zero, xv, wr), _mm512_dpbusd_epi32(zero, v128, wr))), _mm512_set1_ps(si[g] * xs[g]), a);
            es += w_err_g[i * ng + g] * x_gn[g] + w_q_gn[i * ng + g] * x_en[g];
        }
        const float ap = _mm512_reduce_add_ps(a);
        const float er = es * ng_mul + (w_norm[i] + w_err_row[i]) * slack_mul + slack_floor;
        float lo = ap - er;
        float hi = ap + er;
        lo -= (fabsf(lo) + 1e-30f) * 2.4e-7f;
        hi += (fabsf(hi) + 1e-30f) * 2.4e-7f;
        ap_out[i] = ap; err_out[i] = er; lo_out[i] = lo; hi_out[i] = hi;
        if (!isfinite(ap) || !isfinite(er) || !isfinite(lo) || !isfinite(hi)) any_nonfinite = 1;
    }
    free(tmp64); free(x_rot); free(xu); free(xs); free(x_gn); free(x_en);
    return any_nonfinite ? 0 : 1;
}
#endif /* __AVX512VNNI__ */

static inline void xl_om_insert_topk(
    int64_t *best_idx, float *best_val, size_t k, size_t *filled, float v, int64_t idx) {
    size_t n = *filled;
    if (n < k) {
        size_t p = n;
        while (p > 0 && (v > best_val[p - 1] || (v == best_val[p - 1] && idx < best_idx[p - 1]))) {
            best_val[p] = best_val[p - 1];
            best_idx[p] = best_idx[p - 1];
            --p;
        }
        best_val[p] = v;
        best_idx[p] = idx;
        *filled = n + 1;
        return;
    }
    const float tv = best_val[k - 1];
    const int64_t ti = best_idx[k - 1];
    if (v < tv || (v == tv && idx > ti)) return;
    size_t p = k - 1;
    while (p > 0 && (v > best_val[p - 1] || (v == best_val[p - 1] && idx < best_idx[p - 1]))) {
        best_val[p] = best_val[p - 1];
        best_idx[p] = best_idx[p - 1];
        --p;
    }
    best_val[p] = v;
    best_idx[p] = idx;
}

int xl_om_argmax_exact(
    int64_t *out_idx, float *out_val, size_t *out_cands,
    const float *restrict W, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict w_err_g, const float *restrict w_q_gn,
    const float *restrict w_norm, const float *restrict w_err_row,
    const float *restrict x, size_t M, size_t N, size_t group,
    int use_vnni, float *restrict ap_buf, float *restrict err_buf,
    float *restrict lo_buf, float *restrict hi_buf) {
    int ok = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (use_vnni && group == 64) {
        ok = xl_om_bounds_vnni_g64(ap_buf, err_buf, lo_buf, hi_buf, wq, ws, w_err_g, w_q_gn, w_norm, w_err_row, x, M, N);
    } else
#endif
    {
        (void)use_vnni; (void)w_q_gn;
        ok = xl_om_bounds_i8f32(ap_buf, err_buf, lo_buf, hi_buf, wq, ws, w_err_g, w_norm, w_err_row, x, M, N, group);
    }
    if (!ok) {
        xl_om_eval_all_f32(hi_buf, W, x, M, N);
        size_t bi = 0; float bv = hi_buf[0];
        for (size_t i = 1; i < M; ++i) {
            if (hi_buf[i] > bv) { bv = hi_buf[i]; bi = i; }
        }
        *out_idx = (int64_t)bi;
        *out_val = bv;
        *out_cands = M;
        return 1; /* fallback_used */
    }
    size_t seed_i = 0; float seed_ap = ap_buf[0];
    for (size_t i = 1; i < M; ++i) {
        if (ap_buf[i] > seed_ap) { seed_ap = ap_buf[i]; seed_i = i; }
    }
    float best_v = xl_om_row_f32(W + seed_i * N, x, N);
    size_t best_i = seed_i;
    size_t cands = 1;
    for (size_t i = 0; i < M; ++i) {
        if (i != seed_i && hi_buf[i] >= best_v) {
            const float v = xl_om_row_f32(W + i * N, x, N);
            cands++;
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    *out_idx = (int64_t)best_i;
    *out_val = best_v;
    *out_cands = cands;
    return 0;
}

int xl_om_topk_seed_small(
    int64_t *out_idx, float *out_val, size_t *out_cands, size_t k,
    const float *restrict W, const int8_t *restrict wq, const float *restrict ws,
    const float *restrict w_err_g, const float *restrict w_q_gn,
    const float *restrict w_norm, const float *restrict w_err_row,
    const float *restrict x, size_t M, size_t N, size_t group,
    int use_vnni, float *restrict ap_buf, float *restrict err_buf,
    float *restrict lo_buf, float *restrict hi_buf) {
    int ok = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (use_vnni && group == 64) {
        ok = xl_om_bounds_vnni_g64(ap_buf, err_buf, lo_buf, hi_buf, wq, ws, w_err_g, w_q_gn, w_norm, w_err_row, x, M, N);
    } else
#endif
    {
        (void)use_vnni; (void)w_q_gn;
        ok = xl_om_bounds_i8f32(ap_buf, err_buf, lo_buf, hi_buf, wq, ws, w_err_g, w_norm, w_err_row, x, M, N, group);
    }
    if (!ok) {
        xl_om_eval_all_f32(hi_buf, W, x, M, N);
        size_t filled = 0;
        for (size_t i = 0; i < M; ++i) {
            xl_om_insert_topk(out_idx, out_val, k, &filled, hi_buf[i], (int64_t)i);
        }
        *out_cands = M;
        return 1;
    }
    int64_t *seed_idx = (int64_t *)malloc(k * sizeof(int64_t));
    float *seed_ap = (float *)malloc(k * sizeof(float));
    if (!seed_idx || !seed_ap) { free(seed_idx); free(seed_ap); return -1; }
    size_t sfilled = 0;
    for (size_t i = 0; i < M; ++i) {
        xl_om_insert_topk(seed_idx, seed_ap, k, &sfilled, ap_buf[i], (int64_t)i);
    }
    size_t bfilled = 0;
    for (size_t s = 0; s < k; ++s) {
        const int64_t idx = seed_idx[s];
        const float v = xl_om_row_f32(W + (size_t)idx * N, x, N);
        xl_om_insert_topk(out_idx, out_val, k, &bfilled, v, idx);
    }
    size_t cands = k;
    for (size_t i = 0; i < M; ++i) {
        const float tau = out_val[k - 1];
        if (hi_buf[i] >= tau) {
            int in_seed = 0;
            for (size_t s = 0; s < k; ++s) {
                if (seed_idx[s] == (int64_t)i) { in_seed = 1; break; }
            }
            if (!in_seed) {
                const float v = xl_om_row_f32(W + i * N, x, N);
                cands++;
                xl_om_insert_topk(out_idx, out_val, k, &bfilled, v, (int64_t)i);
            }
        }
    }
    free(seed_idx); free(seed_ap);
    *out_cands = cands;
    return 0;
}
"""


@dataclass
class OmegaResult:
    indices: np.ndarray
    values: np.ndarray
    candidates_eval: int
    total_rows: int
    pruned_pct: float
    fallback_used: bool = False


class Q8HOmegaHead:
    """Exact FP32 top-1/top-k LM head via Q8H-FWHT-G + block Cauchy-Schwarz bound."""

    def __init__(
        self,
        w_f32: np.ndarray,
        *,
        group: int = 64,
        use_native: bool | None = None,
        use_vnni: bool | None = None,
        openmp: bool = True,
        threads: int | None = None,
        chunk_rows: int = 8192,
    ) -> None:
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"expected 2D weight matrix, got shape {w.shape}")
        M, N = w.shape
        if M <= 0 or N <= 0:
            raise ValueError(f"weight matrix must be non-empty, got shape {w.shape}")
        if group < 2 or (group & (group - 1)) != 0:
            raise ValueError(f"group must be a power of 2 >= 2, got {group}")
        if N % group != 0:
            raise ValueError(f"columns ({N}) must be divisible by group ({group})")

        self.M = int(M)
        self.N = int(N)
        self.group = int(group)
        self.ng = int(N // group)
        self.w_f32 = w
        self.wq = np.empty(M * N, dtype=np.int8)
        self.ws = np.empty(M * self.ng, dtype=np.float32)
        self.w_err_g = np.empty((M, self.ng), dtype=np.float32)
        self.w_q_gn = np.empty((M, self.ng), dtype=np.float32)
        self.w_norm = np.empty(M, dtype=np.float32)
        self.w_err_row = np.empty(M, dtype=np.float32)
        self._tmp = ""
        self.lib = None

        has_gcc = shutil.which("gcc") is not None
        self.use_native = bool(has_gcc if use_native is None else use_native)
        if self.use_native and not has_gcc:
            raise RuntimeError("use_native=True requested, but gcc was not found on PATH")
        if use_vnni is None:
            self.use_vnni = bool(self.use_native and self.group == 64 and host_has_avx512_vnni())
        else:
            if use_vnni and self.group != 64:
                raise ValueError(f"use_vnni=True requires group=64, got {self.group}")
            if use_vnni and not self.use_native:
                raise ValueError("use_vnni=True requires use_native=True")
            if use_vnni and not host_has_avx512_vnni():
                raise RuntimeError("use_vnni=True requested, but host/gcc lacks AVX-512 VNNI (or XL_VNNI=0)")
            self.use_vnni = bool(use_vnni)
        self.openmp = bool(openmp)
        self.threads = int(threads) if threads is not None else max(1, os.cpu_count() or 1)

        _pack_mat_q8h(w, group, self.wq, self.ws, 0, 0, chunk_rows=chunk_rows)
        wq2 = self.wq.reshape(M, N)
        ws2 = self.ws.reshape(M, self.ng)
        inv_g = 1.0 / float(group)
        sqrt_g = float(np.sqrt(float(group)))
        for r0 in range(0, M, chunk_rows):
            r1 = min(M, r0 + chunk_rows)
            wc = w[r0:r1]
            rot = _fwht_unnorm_f64(wc, group).reshape(r1 - r0, self.ng, group) * inv_g
            wq_sc = wq2[r0:r1].reshape(r1 - r0, self.ng, group).astype(np.float64) * ws2[r0:r1].astype(np.float64)[:, :, None]
            eg = sqrt_g * np.linalg.norm(rot - wq_sc, axis=2)
            qg = np.linalg.norm(wq_sc, axis=2)
            self.w_err_g[r0:r1] = _f32_round_up(eg)
            self.w_q_gn[r0:r1] = _f32_round_up(qg)
            self.w_err_row[r0:r1] = _f32_round_up(np.linalg.norm(eg, axis=1))
            self.w_norm[r0:r1] = _f32_round_up(np.linalg.norm(wc.astype(np.float64), axis=1))

        self._all_finite = bool(
            np.isfinite(self.w_f32).all()
            and np.isfinite(self.ws).all()
            and np.isfinite(self.w_err_g).all()
            and np.isfinite(self.w_q_gn).all()
            and np.isfinite(self.w_norm).all()
            and np.isfinite(self.w_err_row).all()
        )
        self._ap_buf = np.empty(M, dtype=np.float32)
        self._err_buf = np.empty(M, dtype=np.float32)
        self._lo_buf = np.empty(M, dtype=np.float32)
        self._hi_buf = np.empty(M, dtype=np.float32)

        if self.use_native:
            self._compile_native()

    def _compile_native(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="models_xl_q8h_omega_")
        c_path = os.path.join(self._tmp, "omega.c")
        Path(c_path).write_text(_Q8H_OMEGA_C, encoding="utf-8")
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = os.path.join(self._tmp, "omega" + ext)
        flags = list(xlc.default_c_flags(fast_math=False, openmp=self.openmp))
        if self.use_vnni:
            for fl in ("-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"):
                if fl not in flags:
                    flags.append(fl)
        cmd = ["gcc", *flags, "-std=c11", "-shared", "-fPIC", c_path, "-lm", "-o", lib_path]
        if os.name == "nt":
            cmd = [x for x in cmd if x != "-fPIC"]
        subprocess.check_call(cmd)
        self.lib = ctypes.CDLL(lib_path)

        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        I64 = ctypes.POINTER(ctypes.c_int64)
        SZ = ctypes.c_size_t
        SZP = ctypes.POINTER(ctypes.c_size_t)

        self.lib.xl_om_eval_all_f32.argtypes = [F, F, F, SZ, SZ]
        self.lib.xl_om_eval_all_f32.restype = None
        self.lib.xl_om_eval_rows_f32.argtypes = [F, F, F, I64, SZ, SZ]
        self.lib.xl_om_eval_rows_f32.restype = None
        self.lib.xl_om_bounds_i8f32.argtypes = [F, F, F, F, I8, F, F, F, F, F, SZ, SZ, SZ]
        self.lib.xl_om_bounds_i8f32.restype = ctypes.c_int
        if self.use_vnni:
            self.lib.xl_om_bounds_vnni_g64.argtypes = [F, F, F, F, I8, F, F, F, F, F, F, SZ, SZ]
            self.lib.xl_om_bounds_vnni_g64.restype = ctypes.c_int
        self.lib.xl_om_argmax_exact.argtypes = [I64, F, SZP, F, I8, F, F, F, F, F, F, SZ, SZ, SZ, ctypes.c_int, F, F, F, F]
        self.lib.xl_om_argmax_exact.restype = ctypes.c_int
        self.lib.xl_om_topk_seed_small.argtypes = [I64, F, SZP, SZ, F, I8, F, F, F, F, F, F, SZ, SZ, SZ, ctypes.c_int, F, F, F, F]
        self.lib.xl_om_topk_seed_small.restype = ctypes.c_int
        if self.openmp:
            try:
                fn = getattr(self.lib, "omp_set_num_threads", None) or ctypes.CDLL("libgomp.so.1").omp_set_num_threads
                fn.argtypes = [ctypes.c_int]
                fn.restype = None
                fn(self.threads)
            except Exception:
                pass

    def close(self) -> None:
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = ""

    def __enter__(self) -> "Q8HOmegaHead":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def index_nbytes(self) -> int:
        extra = int(self.w_q_gn.nbytes) if self.use_vnni else 0
        return int(self.wq.nbytes + self.ws.nbytes + self.w_err_g.nbytes + self.w_norm.nbytes + self.w_err_row.nbytes + extra)

    def _check_x(self, x: np.ndarray) -> np.ndarray:
        xv = np.ascontiguousarray(x, dtype=np.float32)
        if xv.shape != (self.N,):
            raise ValueError(f"expected x shape ({self.N},), got {xv.shape}")
        return xv

    def exact_dots(self, x: np.ndarray) -> np.ndarray:
        xv = self._check_x(x)
        if self.lib is not None:
            out = np.empty(self.M, dtype=np.float32)
            F = ctypes.POINTER(ctypes.c_float)
            self.lib.xl_om_eval_all_f32(
                out.ctypes.data_as(F), self.w_f32.ctypes.data_as(F), xv.ctypes.data_as(F), self.M, self.N
            )
            return out
        return np.ascontiguousarray(self.w_f32 @ xv, dtype=np.float32)

    def _bounds_numpy(self, xv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        if not self._all_finite or not bool(np.isfinite(xv).all()):
            z = np.zeros(self.M, dtype=np.float32)
            return z, z, z, z, False
        x64 = xv.astype(np.float64)
        xr = _fwht_unnorm_f64(x64, self.group).reshape(self.ng, self.group).astype(np.float32).astype(np.float64)
        x_gn = np.linalg.norm(x64.reshape(self.ng, self.group), axis=1) * (1.0 + 1e-6)
        x_rn = float(np.linalg.norm(x64)) * (1.0 + 1e-6)
        slack_mul = (2.0 * _higham_gamma(self.N) + _higham_gamma(self.ng) + 2e-6) * x_rn
        slack_floor = float(self.N) * 1e-36
        ng_mul = 1.0 + 2.0 * _higham_gamma(self.ng) + 1e-6
        wq2 = self.wq.reshape(self.M, self.N)
        ws2 = self.ws.reshape(self.M, self.ng)
        ap = np.empty(self.M, dtype=np.float32)
        er = np.empty(self.M, dtype=np.float32)
        lo = np.empty(self.M, dtype=np.float32)
        hi = np.empty(self.M, dtype=np.float32)
        for r0 in range(0, self.M, 8192):
            r1 = min(self.M, r0 + 8192)
            qg = wq2[r0:r1].reshape(r1 - r0, self.ng, self.group).astype(np.float64)
            d = ((qg * xr[None, :, :]).sum(axis=2) * ws2[r0:r1].astype(np.float64)).sum(axis=1)
            e = (self.w_err_g[r0:r1].astype(np.float64) @ x_gn) * ng_mul + (
                self.w_norm[r0:r1].astype(np.float64) + self.w_err_row[r0:r1].astype(np.float64)
            ) * slack_mul + slack_floor
            ap_c = d.astype(np.float32)
            er_c = _f32_round_up(e)
            lo_c = (ap_c - er_c).astype(np.float32)
            hi_c = (ap_c + er_c).astype(np.float32)
            lo_c = lo_c - (np.abs(lo_c) + np.float32(1e-30)) * np.float32(2.4e-7)
            hi_c = hi_c + (np.abs(hi_c) + np.float32(1e-30)) * np.float32(2.4e-7)
            ap[r0:r1] = ap_c
            er[r0:r1] = er_c
            lo[r0:r1] = lo_c
            hi[r0:r1] = hi_c
        ok = bool(np.isfinite(ap).all() and np.isfinite(er).all() and np.isfinite(lo).all() and np.isfinite(hi).all())
        return ap, er, lo, hi, ok

    def score_bounds(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (dot_q8, err_radius, lo, hi) float32[M] covering exact FP32 W @ x."""
        xv = self._check_x(x)
        if not self._all_finite:
            raise ValueError("weight matrix contains non-finite values; finite bounds unavailable")
        if self.lib is not None:
            F = ctypes.POINTER(ctypes.c_float)
            I8 = ctypes.POINTER(ctypes.c_int8)
            if self.use_vnni:
                ok = self.lib.xl_om_bounds_vnni_g64(
                    self._ap_buf.ctypes.data_as(F), self._err_buf.ctypes.data_as(F),
                    self._lo_buf.ctypes.data_as(F), self._hi_buf.ctypes.data_as(F),
                    self.wq.ctypes.data_as(I8), self.ws.ctypes.data_as(F),
                    self.w_err_g.ctypes.data_as(F), self.w_q_gn.ctypes.data_as(F),
                    self.w_norm.ctypes.data_as(F), self.w_err_row.ctypes.data_as(F),
                    xv.ctypes.data_as(F), self.M, self.N,
                )
            else:
                ok = self.lib.xl_om_bounds_i8f32(
                    self._ap_buf.ctypes.data_as(F), self._err_buf.ctypes.data_as(F),
                    self._lo_buf.ctypes.data_as(F), self._hi_buf.ctypes.data_as(F),
                    self.wq.ctypes.data_as(I8), self.ws.ctypes.data_as(F),
                    self.w_err_g.ctypes.data_as(F), self.w_norm.ctypes.data_as(F),
                    self.w_err_row.ctypes.data_as(F), xv.ctypes.data_as(F),
                    self.M, self.N, self.group,
                )
            if not ok:
                raise ValueError("non-finite input or bound overflow detected")
            return self._ap_buf.copy(), self._err_buf.copy(), self._lo_buf.copy(), self._hi_buf.copy()
        ap, er, lo, hi, ok = self._bounds_numpy(xv)
        if not ok:
            raise ValueError("non-finite input or bound overflow detected")
        return ap, er, lo, hi

    def topk(self, x: np.ndarray, k: int = 5, *, strategy: str = "seed") -> OmegaResult:
        xv = self._check_x(x)
        k = int(k)
        if k < 1 or k > self.M:
            raise ValueError(f"k must be in 1..{self.M}, got {k}")
        if strategy not in ("seed", "max_lo"):
            raise ValueError(f"strategy must be 'seed' or 'max_lo', got {strategy!r}")

        if not self._all_finite:
            dots = self.exact_dots(xv)
            order = np.argsort(-dots, kind="stable")[:k].astype(np.int64)
            return OmegaResult(order, dots[order], self.M, self.M, 0.0, fallback_used=True)

        if self.lib is not None and strategy == "seed" and k <= 64:
            F = ctypes.POINTER(ctypes.c_float)
            I8 = ctypes.POINTER(ctypes.c_int8)
            I64 = ctypes.POINTER(ctypes.c_int64)
            cands = ctypes.c_size_t(0)
            if k == 1:
                idx1 = ctypes.c_int64(0)
                val1 = ctypes.c_float(0.0)
                fb = self.lib.xl_om_argmax_exact(
                    ctypes.byref(idx1), ctypes.byref(val1), ctypes.byref(cands),
                    self.w_f32.ctypes.data_as(F), self.wq.ctypes.data_as(I8), self.ws.ctypes.data_as(F),
                    self.w_err_g.ctypes.data_as(F), self.w_q_gn.ctypes.data_as(F),
                    self.w_norm.ctypes.data_as(F), self.w_err_row.ctypes.data_as(F),
                    xv.ctypes.data_as(F), self.M, self.N, self.group, int(self.use_vnni),
                    self._ap_buf.ctypes.data_as(F), self._err_buf.ctypes.data_as(F),
                    self._lo_buf.ctypes.data_as(F), self._hi_buf.ctypes.data_as(F),
                )
                idx_arr = np.array([idx1.value], dtype=np.int64)
                val_arr = np.array([val1.value], dtype=np.float32)
                ce = int(cands.value)
                return OmegaResult(idx_arr, val_arr, ce, self.M, 100.0 * (1.0 - ce / float(self.M)), bool(fb))
            out_idx = np.empty(k, dtype=np.int64)
            out_val = np.empty(k, dtype=np.float32)
            fb = self.lib.xl_om_topk_seed_small(
                out_idx.ctypes.data_as(I64), out_val.ctypes.data_as(F), ctypes.byref(cands), k,
                self.w_f32.ctypes.data_as(F), self.wq.ctypes.data_as(I8), self.ws.ctypes.data_as(F),
                self.w_err_g.ctypes.data_as(F), self.w_q_gn.ctypes.data_as(F),
                self.w_norm.ctypes.data_as(F), self.w_err_row.ctypes.data_as(F),
                xv.ctypes.data_as(F), self.M, self.N, self.group, int(self.use_vnni),
                self._ap_buf.ctypes.data_as(F), self._err_buf.ctypes.data_as(F),
                self._lo_buf.ctypes.data_as(F), self._hi_buf.ctypes.data_as(F),
            )
            if fb < 0:
                raise MemoryError("failed to allocate top-k seed buffers")
            ce = int(cands.value)
            return OmegaResult(out_idx, out_val, ce, self.M, 100.0 * (1.0 - ce / float(self.M)), bool(fb))

        try:
            ap, _er, lo, hi = self.score_bounds(xv)
        except ValueError:
            dots = self.exact_dots(xv)
            order = np.argsort(-dots, kind="stable")[:k].astype(np.int64)
            return OmegaResult(order, dots[order], self.M, self.M, 0.0, fallback_used=True)

        if strategy == "max_lo":
            thresh = float(np.partition(lo, self.M - k)[self.M - k])
            cand = np.flatnonzero(hi >= thresh).astype(np.int64)
        else:
            if k == self.M:
                cand = np.arange(self.M, dtype=np.int64)
            else:
                seeds = np.argpartition(ap, self.M - k)[self.M - k:].astype(np.int64)
                seeds.sort()
                s_vals = self._eval_rows(xv, seeds)
                tau = float(np.min(s_vals))
                in_seed = np.zeros(self.M, dtype=bool)
                in_seed[seeds] = True
                extra = np.flatnonzero((hi >= tau) & (~in_seed)).astype(np.int64)
                cand = np.concatenate([seeds, extra])
                cand.sort()
        c_vals = self._eval_rows(xv, cand)
        ord_k = np.argsort(-c_vals, kind="stable")[:k]
        idx_arr = cand[ord_k]
        val_arr = c_vals[ord_k]
        ce = int(cand.size)
        return OmegaResult(idx_arr, val_arr, ce, self.M, 100.0 * (1.0 - ce / float(self.M)), False)

    def _eval_rows(self, xv: np.ndarray, idxs: np.ndarray) -> np.ndarray:
        idx64 = np.ascontiguousarray(idxs, dtype=np.int64)
        if self.lib is not None:
            out = np.empty(idx64.size, dtype=np.float32)
            F = ctypes.POINTER(ctypes.c_float)
            I64 = ctypes.POINTER(ctypes.c_int64)
            self.lib.xl_om_eval_rows_f32(
                out.ctypes.data_as(F), self.w_f32.ctypes.data_as(F), xv.ctypes.data_as(F),
                idx64.ctypes.data_as(I64), idx64.size, self.N,
            )
            return out
        return np.ascontiguousarray(self.w_f32[idx64] @ xv, dtype=np.float32)

    def argmax(self, x: np.ndarray, *, strategy: str = "seed") -> OmegaResult:
        return self.topk(x, k=1, strategy=strategy)


class XLQ8HModel:
    def __init__(
        self,
        c: Config,
        weights: Q8HWeights,
        *,
        openmp: bool = False,
        threads: int | None = None,
        fast_math: bool = False,
        use_vnni: bool | None = None,
        use_avx2: bool | None = None,
        omega_lm_head: bool = False,
    ) -> None:
        self.c = c
        self.weights = weights
        self.dtype = "q8h"
        self.group = weights.group
        self.off = layout_q8h(c, group=self.group)
        self.openmp = bool(openmp)
        self.fast_math = bool(fast_math)
        self._has_conv = any(t == "conv" for t in layer_types(c))
        self._smax_p = _smax_pad(c.SMAX)
        self._ws: tuple[np.ndarray, ...] | None = None
        if use_vnni is None:
            self.use_vnni = (self.group == 64) and host_has_avx512_vnni()
        else:
            if use_vnni and self.group != 64:
                raise ValueError(f"use_vnni=True requires q8_group=64, got {self.group}")
            if use_vnni and not host_has_avx512_vnni():
                raise RuntimeError("use_vnni=True requested, but host/gcc lacks AVX-512 VNNI (or XL_VNNI=0)")
            self.use_vnni = bool(use_vnni)
        if use_avx2 is None:
            # Keep pure-XL scalar path when use_vnni=False is passed explicitly with use_avx2 omitted
            # (preserves existing contract checked by test_pure_xl_path_untouched).
            self.use_avx2 = (
                (use_vnni is None)
                and (not self.use_vnni)
                and (self.group == 64)
                and host_has_avx2()
            )
        else:
            if use_avx2 and self.group != 64:
                raise ValueError(f"use_avx2=True requires q8_group=64, got {self.group}")
            if use_avx2 and not self.use_vnni and not host_has_avx2():
                raise RuntimeError("use_avx2=True requested, but host/gcc lacks AVX2+FMA (or XL_AVX2=0)")
            self.use_avx2 = bool(use_avx2) and (not self.use_vnni)
        self.omega_lm_head = bool(omega_lm_head)
        if self.omega_lm_head and not self.use_vnni:
            raise ValueError("omega_lm_head=True requires use_vnni=True (q8_group=64 + AVX-512 VNNI)")
        self.last_omega_cands: int = 0
        self._omega_whi: np.ndarray | None = None
        self._omega_res_bf16: np.ndarray | None = None
        self._omega_wq_norm: np.ndarray | None = None
        self._omega_hi_buf: np.ndarray | None = None
        self.omega_lm_head_nbytes: int = 0

        shards = (max(1, int(threads)) if threads is not None else max(1, os.cpu_count() or 1)) if self.openmp else 0
        src = xl_source_q8h(c, group=self.group, parallel_shards=shards)
        c_src, _ = xlc.compile_source(src)
        self._tmp = tempfile.mkdtemp(prefix="models_xl_q8h_")
        if self.use_vnni or self.use_avx2:
            mv_sym = "xl_q8h_vnni_mv_g64" if self.use_vnni else "xl_q8h_simd_mv_g64"
            mm_sym = "xl_q8h_vnni_mm_g64" if self.use_vnni else "xl_q8h_simd_mm_g64"
            backend_name = "VNNI" if self.use_vnni else "AVX2"
            Path(os.path.join(self._tmp, "q8h_vnni.h")).write_text(_Q8H_VNNI_H, encoding="utf-8")
            c_src = '#include "q8h_vnni.h"\n' + c_src
            c_src, n_mv = re.subn(
                r"static inline void xl_mv_q8h__gen_M(\d+)_N(\d+)\([^;{]*\)\s*\{.*?\n\}",
                lambda m: (
                    f"static inline void xl_mv_q8h__gen_M{m.group(1)}_N{m.group(2)}"
                    "(float *restrict out, int8_t *restrict wq, float *restrict ws, "
                    "size_t qoff, size_t soff, float *restrict x) {\n"
                    f"    {mv_sym}(out, wq + qoff, ws + soff, x, (size_t){m.group(1)}, (size_t){m.group(2)});\n"
                    "}"
                ),
                c_src,
                flags=re.DOTALL,
            )
            c_src, n_mm = re.subn(
                r"static inline void xl_mm_q8h__gen_M(\d+)_N(\d+)\([^;{]*\)\s*\{.*?\n\}",
                lambda m: (
                    f"static inline void xl_mm_q8h__gen_M{m.group(1)}_N{m.group(2)}"
                    "(float *restrict out, int8_t *restrict wq, float *restrict ws, "
                    "size_t qoff, size_t soff, float *restrict x, size_t nblk) {\n"
                    f"    {mm_sym}(out, wq + qoff, ws + soff, x, (size_t){m.group(1)}, "
                    f"(size_t){m.group(2)}, nblk * (size_t){_PREFILL_TB}, (size_t){self._smax_p});\n"
                    "}"
                ),
                c_src,
                flags=re.DOTALL,
            )
            if n_mv == 0 or n_mm == 0:
                shutil.rmtree(self._tmp, ignore_errors=True)
                self._tmp = ""
                raise RuntimeError(f"failed to wire {backend_name} kernels (n_mv={n_mv}, n_mm={n_mm})")
            if self.use_vnni and self.omega_lm_head:
                lm_q = int(self.off["LM"])
                lm_s = int(self.off["LM_S"])
                c_src += f"""
void xl_q8h_pack_lm_split4(
    uint8_t *whi_out, uint16_t *res_g_bf16_out, float *w_q_norm_out,
    const int8_t *wq, const float *ws) {{
    xl_q8h_pack_split4_g64(whi_out, res_g_bf16_out, w_q_norm_out, wq + (size_t){lm_q}, ws + (size_t){lm_s}, (size_t){c.V}, (size_t){c.D});
}}

size_t xl_q8h_lm_split4_argmax(
    const uint8_t *whi, const int8_t *wq, const float *ws,
    const uint16_t *res_g_bf16, const float *w_q_norm,
    const float *hn_rot, float *hi_buf, size_t *out_cands) {{
    return xl_q8h_vnni_split4_argmax_g64(whi, wq + (size_t){lm_q}, ws + (size_t){lm_s}, res_g_bf16, w_q_norm, hn_rot, (size_t){c.V}, (size_t){c.D}, hi_buf, out_cands);
}}

void xl_generate_greedy_omega(
    size_t *out_toks, float *hn_out, size_t seed_tok, size_t start_pos, size_t ngen,
    int8_t *wq, float *ws, float *wf, float *kc, float *vc, float *cc,
    const uint8_t *whi, const uint16_t *res_g_bf16, const float *w_q_norm,
    float *hi_buf, size_t *last_cands) {{
    size_t tb[1], pb[1];
    size_t cur = seed_tok;
    size_t cands = 0;
    for (size_t step = 0; step < ngen; ++step) {{
        if (step == 0) {{
            out_toks[0] = cur;
        }} else {{
            tb[0] = cur;
            pb[0] = start_pos + step - 1;
            xl_forward_hidden(hn_out, tb, pb, wq, ws, wf, kc, vc, cc);
            float hn_rot[{c.D}];
            for (size_t d = 0; d < (size_t){c.D}; ++d) hn_rot[d] = hn_out[d];
            xl_fwht_vec__gen_N{c.D}(hn_rot);
            cur = xl_q8h_vnni_split4_argmax_g64(whi, wq + (size_t){lm_q}, ws + (size_t){lm_s}, res_g_bf16, w_q_norm, hn_rot, (size_t){c.V}, (size_t){c.D}, hi_buf, &cands);
            out_toks[step] = cur;
        }}
    }}
    if (last_cands) *last_cands = cands;
}}
"""

        c_path = os.path.join(self._tmp, "model.c")
        Path(c_path).write_text(c_src, encoding="utf-8")
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = os.path.join(self._tmp, "model" + ext)
        rt = xlc.find_runtime_dir()
        flags = list(xlc.default_c_flags(fast_math=self.fast_math, openmp=self.openmp))
        if self.use_vnni:
            for fl in ("-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"):
                if fl not in flags:
                    flags.append(fl)
        elif self.use_avx2:
            flags = [fl for fl in flags if not fl.startswith("-mavx512")]
            for fl in ("-mavx2", "-mfma"):
                if fl not in flags:
                    flags.append(fl)
        cmd = [
            "gcc", *flags, "-std=c11", "-shared", "-fPIC",
            "-I", str(rt), "-I", self._tmp, c_path, "-lm", "-o", lib_path,
        ]
        if os.name == "nt":
            cmd = [x for x in cmd if x != "-fPIC"]
        subprocess.check_call(cmd)
        self.lib = ctypes.CDLL(lib_path)

        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        U = ctypes.POINTER(ctypes.c_size_t)
        SZ = ctypes.c_size_t

        self.lib.xl_forward.argtypes = [F, F, U, U, I8, F, F, F, F, F]
        self.lib.xl_forward.restype = None
        self.lib.xl_prefill_tokens.argtypes = [F, F, U, SZ, SZ, I8, F, F, F, F, F]
        self.lib.xl_prefill_tokens.restype = None
        ws_n = 13 if self._has_conv else 11
        self.lib.xl_prefill_batched.argtypes = [F, F, U, SZ, SZ, I8, F, F, F, F, F, *([F] * ws_n)]
        self.lib.xl_prefill_batched.restype = None
        self.lib.xl_generate_greedy.argtypes = [U, F, F, SZ, SZ, SZ, I8, F, F, F, F, F]
        self.lib.xl_generate_greedy.restype = None
        self.lib.xl_embed_token.argtypes = [F, SZ, I8, F]
        self.lib.xl_embed_token.restype = None
        self.lib.xl_forward_hidden_vec.argtypes = [F, F, U, I8, F, F, F, F, F]
        self.lib.xl_forward_hidden_vec.restype = None
        self.lib.xl_lm_head_proj.argtypes = [F, F, I8, F]
        self.lib.xl_lm_head_proj.restype = None
        self.lib.xl_forward_embed.argtypes = [F, F, F, U, I8, F, F, F, F, F]
        self.lib.xl_forward_embed.restype = None
        self.lib.xl_think_latent.argtypes = [F, F, SZ, SZ, I8, F, F, F, F, F]
        self.lib.xl_think_latent.restype = None

        kv = c.NKV * c.HD
        self.kc = np.zeros((c.NL, c.SMAX, kv), np.float32)
        self.vc = np.zeros((c.NL, c.SMAX, kv), np.float32)
        self.cc = np.zeros((c.NL, c.conv_k, c.D), np.float32)
        self.logits = np.zeros(c.V, np.float32)
        self.hn = np.zeros(c.D, np.float32)
        self._tok = np.zeros(1, np.uintp)
        self._pos = np.zeros(1, np.uintp)
        self._toks_buf = np.zeros(c.SMAX, np.uintp)
        self._out_toks = np.zeros(c.SMAX, np.uintp)
        if self.openmp and threads is not None:
            self.set_threads(int(threads))

        if self.omega_lm_head:
            U8 = ctypes.POINTER(ctypes.c_uint8)
            U16 = ctypes.POINTER(ctypes.c_uint16)
            SZP = ctypes.POINTER(ctypes.c_size_t)
            self.lib.xl_q8h_pack_lm_split4.argtypes = [U8, U16, F, I8, F]
            self.lib.xl_q8h_pack_lm_split4.restype = None
            self.lib.xl_q8h_lm_split4_argmax.argtypes = [U8, I8, F, U16, F, F, F, SZP]
            self.lib.xl_q8h_lm_split4_argmax.restype = SZ
            self.lib.xl_generate_greedy_omega.argtypes = [U, F, SZ, SZ, SZ, I8, F, F, F, F, F, U8, U16, F, F, SZP]
            self.lib.xl_generate_greedy_omega.restype = None

            ng_d = c.D // self.group
            self._omega_whi = np.empty((c.V, c.D // 2), dtype=np.uint8)
            self._omega_res_bf16 = np.empty((c.V, ng_d), dtype=np.uint16)
            self._omega_wq_norm = np.empty(c.V, dtype=np.float32)
            self._omega_hi_buf = np.empty(c.V, dtype=np.float32)
            self.lib.xl_q8h_pack_lm_split4(
                self._omega_whi.ctypes.data_as(U8),
                self._omega_res_bf16.ctypes.data_as(U16),
                self._omega_wq_norm.ctypes.data_as(F),
                self.weights.wq.ctypes.data_as(I8),
                self.weights.ws.ctypes.data_as(F),
            )
            self.omega_lm_head_nbytes = int(
                self._omega_whi.nbytes + self._omega_res_bf16.nbytes + self._omega_wq_norm.nbytes
            )

    def _ensure_prefill_ws(self) -> tuple[np.ndarray, ...]:
        if self._ws is None:
            c = self.c
            sp = self._smax_p
            qd = c.NH * c.HD
            kv = c.NKV * c.HD
            bufs = [
                np.zeros((sp, c.D), np.float32),
                np.zeros((sp, c.D), np.float32),
                np.zeros((qd, sp), np.float32),
                np.zeros((kv, sp), np.float32),
                np.zeros((kv, sp), np.float32),
                np.zeros((sp, qd), np.float32),
                np.zeros((c.D, sp), np.float32),
                np.zeros((c.FF, sp), np.float32),
                np.zeros((c.FF, sp), np.float32),
                np.zeros((sp, c.FF), np.float32),
                np.zeros((c.D, sp), np.float32),
            ]
            if self._has_conv:
                bufs.append(np.zeros((3 * c.D, sp), np.float32))
                bufs.append(np.zeros((sp, c.D), np.float32))
            self._ws = tuple(bufs)
        return self._ws

    def set_threads(self, n: int) -> None:
        if not self.openmp:
            return
        try:
            fn = getattr(self.lib, "omp_set_num_threads", None)
            if fn is None:
                fn = ctypes.CDLL("libgomp.so.1").omp_set_num_threads
            fn.argtypes = [ctypes.c_int]
            fn.restype = None
            fn(int(n))
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_tmp", None):
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = ""

    def _w_ptrs(self):
        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        return (
            self.weights.wq.ctypes.data_as(I8),
            self.weights.ws.ctypes.data_as(F),
            self.weights.wf.ctypes.data_as(F),
        )

    def step(self, token: int, pos: int) -> np.ndarray:
        self._tok[0] = token
        self._pos[0] = pos
        F = ctypes.POINTER(ctypes.c_float)
        U = ctypes.POINTER(ctypes.c_size_t)
        self.lib.xl_forward(
            self.logits.ctypes.data_as(F),
            self.hn.ctypes.data_as(F),
            self._tok.ctypes.data_as(U),
            self._pos.ctypes.data_as(U),
            *self._w_ptrs(),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        return self.logits.copy()

    def _as_d_vec(self, arr: np.ndarray, *, avoid: tuple[np.ndarray, ...] = ()) -> np.ndarray:
        v = np.ascontiguousarray(arr, dtype=np.float32)
        if v.shape != (self.c.D,):
            raise ValueError(f"expected shape ({self.c.D},), got {v.shape}")
        for buf in avoid:
            if np.shares_memory(v, buf):
                v = v.copy()
                break
        return v

    def embed_row(self, token: int) -> np.ndarray:
        t = int(token)
        if not (0 <= t < self.c.V):
            raise ValueError(f"token {t} out of range [0, {self.c.V})")
        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        out = np.empty(self.c.D, dtype=np.float32)
        self.lib.xl_embed_token(
            out.ctypes.data_as(F),
            t,
            self.weights.wq.ctypes.data_as(I8),
            self.weights.ws.ctypes.data_as(F),
        )
        return out

    def project_logits(self, hn: np.ndarray) -> np.ndarray:
        v = self._as_d_vec(hn, avoid=(self.logits,))
        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        self.lib.xl_lm_head_proj(
            self.logits.ctypes.data_as(F),
            v.ctypes.data_as(F),
            self.weights.wq.ctypes.data_as(I8),
            self.weights.ws.ctypes.data_as(F),
        )
        return self.logits.copy()

    def step_embed(self, h_in: np.ndarray, pos: int, *, compute_logits: bool = False) -> np.ndarray:
        p = int(pos)
        if not (0 <= p < self.c.SMAX):
            raise ValueError(f"pos {p} out of range [0, {self.c.SMAX})")
        v = self._as_d_vec(h_in, avoid=(self.hn, self.logits))
        self._pos[0] = p
        F = ctypes.POINTER(ctypes.c_float)
        U = ctypes.POINTER(ctypes.c_size_t)
        if compute_logits:
            self.lib.xl_forward_embed(
                self.logits.ctypes.data_as(F),
                self.hn.ctypes.data_as(F),
                v.ctypes.data_as(F),
                self._pos.ctypes.data_as(U),
                *self._w_ptrs(),
                self.kc.ctypes.data_as(F),
                self.vc.ctypes.data_as(F),
                self.cc.ctypes.data_as(F),
            )
            return self.logits.copy()
        self.lib.xl_forward_hidden_vec(
            self.hn.ctypes.data_as(F),
            v.ctypes.data_as(F),
            self._pos.ctypes.data_as(U),
            *self._w_ptrs(),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        return self.hn.copy()

    def think_latent(
        self, h_init: np.ndarray, start_pos: int, n_steps: int, *, compute_logits: bool = False
    ) -> np.ndarray:
        sp = int(start_pos)
        ns = int(n_steps)
        if ns < 0:
            raise ValueError(f"n_steps must be >= 0, got {ns}")
        if sp < 0 or sp + ns > self.c.SMAX:
            raise ValueError(f"range [{sp}, {sp + ns}) exceeds SMAX={self.c.SMAX}")
        v = self._as_d_vec(h_init, avoid=(self.hn, self.logits))
        F = ctypes.POINTER(ctypes.c_float)
        self.lib.xl_think_latent(
            self.hn.ctypes.data_as(F),
            v.ctypes.data_as(F),
            sp,
            ns,
            *self._w_ptrs(),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        if compute_logits:
            I8 = ctypes.POINTER(ctypes.c_int8)
            self.lib.xl_lm_head_proj(
                self.logits.ctypes.data_as(F),
                self.hn.ctypes.data_as(F),
                self.weights.wq.ctypes.data_as(I8),
                self.weights.ws.ctypes.data_as(F),
            )
            return self.logits.copy()
        return self.hn.copy()

    def prefill(self, tokens: list[int], start_pos: int = 0, *, batched: bool = True) -> np.ndarray:
        ntok = len(tokens)
        if 0 < ntok <= self.c.SMAX and start_pos + ntok <= self.c.SMAX:
            self._toks_buf[:ntok] = tokens
            F = ctypes.POINTER(ctypes.c_float)
            U = ctypes.POINTER(ctypes.c_size_t)
            if batched and ntok >= 2:
                ws = self._ensure_prefill_ws()
                self.lib.xl_prefill_batched(
                    self.logits.ctypes.data_as(F),
                    self.hn.ctypes.data_as(F),
                    self._toks_buf.ctypes.data_as(U),
                    ntok,
                    start_pos,
                    *self._w_ptrs(),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                    *(b.ctypes.data_as(F) for b in ws),
                )
            else:
                self.lib.xl_prefill_tokens(
                    self.logits.ctypes.data_as(F),
                    self.hn.ctypes.data_as(F),
                    self._toks_buf.ctypes.data_as(U),
                    ntok,
                    start_pos,
                    *self._w_ptrs(),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                )
            return self.logits.copy()
        out = None
        for i, t in enumerate(tokens):
            out = self.step(t, start_pos + i)
        return out

    def lm_head_split4_argmax(self, hn_rot: np.ndarray) -> tuple[int, int]:
        """Return exact (argmax_idx, cands_eval) for Q8H-VNNI LM head using Split-4bit pruning."""
        if not self.omega_lm_head:
            raise RuntimeError("lm_head_split4_argmax requires omega_lm_head=True")
        x = np.ascontiguousarray(hn_rot, dtype=np.float32)
        if x.shape != (self.c.D,):
            raise ValueError(f"expected hn_rot shape ({self.c.D},), got {x.shape}")
        F = ctypes.POINTER(ctypes.c_float)
        I8 = ctypes.POINTER(ctypes.c_int8)
        U8 = ctypes.POINTER(ctypes.c_uint8)
        U16 = ctypes.POINTER(ctypes.c_uint16)
        cands = ctypes.c_size_t(0)
        idx = int(self.lib.xl_q8h_lm_split4_argmax(
            self._omega_whi.ctypes.data_as(U8),
            self.weights.wq.ctypes.data_as(I8),
            self.weights.ws.ctypes.data_as(F),
            self._omega_res_bf16.ctypes.data_as(U16),
            self._omega_wq_norm.ctypes.data_as(F),
            x.ctypes.data_as(F),
            self._omega_hi_buf.ctypes.data_as(F),
            ctypes.byref(cands),
        ))
        self.last_omega_cands = int(cands.value)
        return idx, self.last_omega_cands

    def generate_greedy(self, seed_tok: int, start_pos: int, ngen: int) -> list[int]:
        if ngen <= 0:
            return []
        if ngen <= self.c.SMAX and (ngen == 1 or start_pos + ngen - 1 <= self.c.SMAX):
            F = ctypes.POINTER(ctypes.c_float)
            U = ctypes.POINTER(ctypes.c_size_t)
            if self.omega_lm_head:
                U8 = ctypes.POINTER(ctypes.c_uint8)
                U16 = ctypes.POINTER(ctypes.c_uint16)
                cands = ctypes.c_size_t(0)
                self.lib.xl_generate_greedy_omega(
                    self._out_toks.ctypes.data_as(U),
                    self.hn.ctypes.data_as(F),
                    int(seed_tok),
                    int(start_pos),
                    int(ngen),
                    *self._w_ptrs(),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                    self._omega_whi.ctypes.data_as(U8),
                    self._omega_res_bf16.ctypes.data_as(U16),
                    self._omega_wq_norm.ctypes.data_as(F),
                    self._omega_hi_buf.ctypes.data_as(F),
                    ctypes.byref(cands),
                )
                self.last_omega_cands = int(cands.value)
            else:
                self.lib.xl_generate_greedy(
                    self._out_toks.ctypes.data_as(U),
                    self.logits.ctypes.data_as(F),
                    self.hn.ctypes.data_as(F),
                    int(seed_tok),
                    int(start_pos),
                    int(ngen),
                    *self._w_ptrs(),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                )
            return [int(self._out_toks[i]) for i in range(ngen)]
        out = [int(seed_tok)]
        for step in range(ngen - 1):
            lg = self.step(out[-1], start_pos + step)
            out.append(int(lg.argmax()))
        return out
