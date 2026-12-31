#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build freestanding 0-import WASM32 SIMD128 binary for runtime/xl_se3_planner.h.

Uses only the Python 3.10+ standard library plus `xlc_core.wasm`.
Requires `clang` (wasm32 target) and `wasm-ld` on PATH.

Fixed 88-byte stats struct layout written by `xl_se3_wasm_plan_contacts`
into WASM linear memory at `stats_out`:
  offset  0: uint64  best_mask         (little-endian)
  offset  8: uint64  nodes_visited     (little-endian)
  offset 16: uint64  states_pruned     (little-endian)
  offset 24: float64 best_qubo         (little-endian)
  offset 32: float64 best_obj          (little-endian)
  offset 40: float64 const_offset      (little-endian)
  offset 48: float64 best_ising_energy (little-endian)
  offset 56: float64 max_ortho_err     (little-endian)
  offset 64: float64 latent_norm_drift (little-endian)
  offset 72: float64 goal_geodesic     (little-endian)
  offset 80: int32   certified         (1 = proven optimal, 0 = budget hit)
  offset 84: int32   rc                (0 = XL_SE3_OK, -1 = XL_SE3_EINVAL)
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

MAX_WASM_BYTES = 32 * 1024  # 32 KiB budget
INITIAL_MEMORY_BYTES = 2 * 1024 * 1024  # 2 MiB (32 WASM pages)
REQUIRED_EXPORTS = (
    "memory",
    "xl_se3_wasm_reset",
    "xl_se3_wasm_alloc",
    "xl_se3_wasm_exp",
    "xl_se3_wasm_log",
    "xl_se3_wasm_compose",
    "xl_se3_wasm_ortho_err",
    "xl_se3_wasm_geodesic_dist",
    "xl_se3_wasm_rollout",
    "xl_se3_wasm_plan_contacts",
)

SHIM_STDDEF_H = """\
#ifndef XL_SHIM_STDDEF_H
#define XL_SHIM_STDDEF_H
typedef unsigned long size_t;
typedef long ptrdiff_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
#endif
"""

SHIM_STDINT_H = """\
#ifndef XL_SHIM_STDINT_H
#define XL_SHIM_STDINT_H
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
#endif
"""

SHIM_FLOAT_H = """\
#ifndef XL_SHIM_FLOAT_H
#define XL_SHIM_FLOAT_H
#ifndef DBL_MAX
#define DBL_MAX __DBL_MAX__
#endif
#ifndef DBL_EPSILON
#define DBL_EPSILON __DBL_EPSILON__
#endif
#endif
"""

SHIM_STRING_H = """\
#ifndef XL_SHIM_STRING_H
#define XL_SHIM_STRING_H
#include <stddef.h>
void *memset(void *dst, int val, size_t n);
void *memcpy(void *dst, const void *src, size_t n);
#endif
"""

SHIM_MATH_H = """\
#ifndef XL_SHIM_MATH_H
#define XL_SHIM_MATH_H

#ifndef NAN
#define NAN (__builtin_nan(""))
#endif
#ifndef INFINITY
#define INFINITY (__builtin_inf())
#endif

static inline double xl_shim_fabs(double x) {
    return __builtin_fabs(x);
}
static inline int xl_shim_isfinite(double x) {
    return __builtin_isfinite(x);
}
static inline int xl_shim_isnan(double x) {
    return __builtin_isnan(x);
}
static inline double xl_shim_sqrt(double x) {
    return __builtin_sqrt(x);
}
static inline float xl_shim_sqrtf(float x) {
    return __builtin_sqrtf(x);
}
static double __attribute__((noinline)) xl_shim_hypot(double x, double y) {
    if (!__builtin_isfinite(x) || !__builtin_isfinite(y)) {
        double inf = __builtin_inf();
        if (x == inf || x == -inf || y == inf || y == -inf) {
            return inf;
        }
        return x + y;
    }
    x = __builtin_fabs(x);
    y = __builtin_fabs(y);
    if (x < y) {
        double t = x;
        x = y;
        y = t;
    }
    if (x == 0.0) {
        return 0.0;
    }
    /* Avoid overflow/underflow in y/x and 1 + (y/x)^2 across full FP64 range. */
    if (x > 1e150 || x < 1e-150) {
        double scale = (x > 1e150) ? 1e-154 : 1e154;
        double sx = x * scale;
        double sy = y * scale;
        double z = sy / sx;
        return (sx * __builtin_sqrt(1.0 + z * z)) / scale;
    }
    double z = y / x;
    return x * __builtin_sqrt(1.0 + z * z);
}

static double __attribute__((noinline)) xl_shim_sin_poly(double r) {
    /* |r| <= pi/4 => r^19/19! < 1e-19 (well below FP64 epsilon). */
    double z = r * r;
    double p = -1.66666666666666666667e-01
             + z * ( 8.33333333333333333333e-03
             + z * (-1.98412698412698412698e-04
             + z * ( 2.75573192239858906526e-06
             + z * (-2.50521083854417187751e-08
             + z * ( 1.60590438368216145994e-10
             + z * (-7.64716373181981647590e-13
             + z * ( 2.81145725434552076320e-15
             + z *  -8.22063524662432971696e-18)))))));
    return r + r * z * p;
}

static double __attribute__((noinline)) xl_shim_cos_poly(double r) {
    /* |r| <= pi/4 => r^18/18! < 2e-18 (well below FP64 epsilon). */
    double z = r * r;
    double p =  1.38888888888888888889e-03
             + z * (-2.48015873015873015873e-05
             + z * ( 2.75573192239858906526e-07
             + z * (-2.08767569878680989792e-09
             + z * ( 1.14707455977297247139e-11
             + z * (-4.77947733238738529743e-14
             + z * ( 1.56192069685862264622e-16
             + z *  -4.11031762331216485848e-19))))));
    return 1.0 - 0.5 * z + z * z * (4.16666666666666666667e-02 - z * p);
}

static double __attribute__((noinline)) xl_shim_reduce_pio2(double x, int *quad) {
    /* 3-part Cody-Waite reduction mod pi/2 (IEEE-754 exact splits). */
    static const double INV_PIO2 = 6.36619772367581343076e-01;
    static const double PIO2_1   = 1.57079632673412561417e+00;
    static const double PIO2_2   = 6.07710050630396597660e-11;
    static const double PIO2_2T  = 2.02226624879595063154e-21;

    double fn = __builtin_rint(x * INV_PIO2);
    long long q = (long long)fn;
    double t = x - fn * PIO2_1;
    double w = fn * PIO2_2;
    double r = t - w;
    double y = (t - r) - w;
    r = (r - fn * PIO2_2T) + y;
    *quad = (int)(q & 3LL);
    return r;
}

static double __attribute__((noinline)) xl_shim_sin(double x) {
    if (!__builtin_isfinite(x)) {
        return NAN;
    }
    if (__builtin_fabs(x) < 1e-8) {
        return x - (x * x * x) * (1.0 / 6.0);
    }
    if (__builtin_fabs(x) <= 0.78539816339744830962) {
        return xl_shim_sin_poly(x);
    }
    int q = 0;
    double r = xl_shim_reduce_pio2(x, &q);
    switch (q) {
        case 0:  return  xl_shim_sin_poly(r);
        case 1:  return  xl_shim_cos_poly(r);
        case 2:  return -xl_shim_sin_poly(r);
        default: return -xl_shim_cos_poly(r);
    }
}

static inline double xl_shim_cos(double x) {
    if (!__builtin_isfinite(x)) {
        return NAN;
    }
    if (__builtin_fabs(x) <= 0.78539816339744830962) {
        return xl_shim_cos_poly(x);
    }
    int q = 0;
    double r = xl_shim_reduce_pio2(x, &q);
    switch (q) {
        case 0:  return  xl_shim_cos_poly(r);
        case 1:  return -xl_shim_sin_poly(r);
        case 2:  return -xl_shim_cos_poly(r);
        default: return  xl_shim_sin_poly(r);
    }
}

static inline float xl_shim_sinf(float x) {
    return (float)xl_shim_sin((double)x);
}

static double __attribute__((noinline)) xl_shim_atan_small(double u) {
    /* |u| <= tan(pi/12) ~= 0.26795 => u^27/27 < 1.5e-17 (sub-ULP in FP64). */
    double z = u * u;
    double p =  1.0 / 25.0;
    p = p * z + (-1.0 / 23.0);
    p = p * z + ( 1.0 / 21.0);
    p = p * z + (-1.0 / 19.0);
    p = p * z + ( 1.0 / 17.0);
    p = p * z + (-1.0 / 15.0);
    p = p * z + ( 1.0 / 13.0);
    p = p * z + (-1.0 / 11.0);
    p = p * z + ( 1.0 /  9.0);
    p = p * z + (-1.0 /  7.0);
    p = p * z + ( 1.0 /  5.0);
    p = p * z + (-1.0 /  3.0);
    return u + u * z * p;
}

static inline double xl_shim_atan_pos(double x) {
    static const double HALF_PI = 1.57079632679489661923132169163975144;
    static const double PI_6    = 0.52359877559829887307710723054658381;
    static const double SQRT3   = 1.73205080756887729352744634150587237;
    static const double TAN_P12 = 0.26794919243112270647255365849412763;

    if (x > 1.0) {
        double ix = 1.0 / x;
        if (ix > TAN_P12) {
            return HALF_PI - (PI_6 + xl_shim_atan_small((ix * SQRT3 - 1.0) / (SQRT3 + ix)));
        }
        return HALF_PI - xl_shim_atan_small(ix);
    }
    if (x > TAN_P12) {
        return PI_6 + xl_shim_atan_small((x * SQRT3 - 1.0) / (SQRT3 + x));
    }
    return xl_shim_atan_small(x);
}

static double __attribute__((noinline)) xl_shim_atan2(double y, double x) {
    static const double PI      = 3.14159265358979323846264338327950288;
    static const double HALF_PI = 1.57079632679489661923132169163975144;
    static const double PI_4    = 0.78539816339744830961566084581987572;
    static const double PI_3_4  = 2.35619449019234492884698253745962716;

    if (__builtin_isnan(y) || __builtin_isnan(x)) {
        return NAN;
    }
    double ay = __builtin_fabs(y);
    double ax = __builtin_fabs(x);
    int yneg = __builtin_signbit(y);
    int xneg = __builtin_signbit(x);

    if (!__builtin_isfinite(x)) {
        if (!__builtin_isfinite(y)) {
            double a = xneg ? PI_3_4 : PI_4;
            return yneg ? -a : a;
        }
        double a = xneg ? PI : 0.0;
        return yneg ? -a : a;
    }
    if (!__builtin_isfinite(y)) {
        return yneg ? -HALF_PI : HALF_PI;
    }
    if (ax == 0.0) {
        if (ay == 0.0) {
            double a = xneg ? PI : 0.0;
            return yneg ? -a : a;
        }
        return yneg ? -HALF_PI : HALF_PI;
    }
    if (ay == 0.0) {
        double a = xneg ? PI : 0.0;
        return yneg ? -a : a;
    }
    double base = xl_shim_atan_pos(ay / ax);
    double res = xneg ? (PI - base) : base;
    return yneg ? -res : res;
}

static inline double xl_shim_acos(double x) {
    if (__builtin_isnan(x) || x < -1.0 || x > 1.0) {
        return NAN;
    }
    return xl_shim_atan2(__builtin_sqrt((1.0 - x) * (1.0 + x)), x);
}

static inline double xl_shim_tanh(double x) {
    /* Only declared for xl_lie_so3.h's unused RevNet helper; accurate rational fallback. */
    if (__builtin_isnan(x)) {
        return NAN;
    }
    if (x > 20.0) {
        return 1.0;
    }
    if (x < -20.0) {
        return -1.0;
    }
    /* Halve argument until |t| <= 0.25, apply [5/4] Pade, then double via tanh(2u)=2t/(1+t^2). */
    double t = x;
    int shifts = 0;
    while (__builtin_fabs(t) > 0.25 && shifts < 8) {
        t *= 0.5;
        shifts++;
    }
    double t2 = t * t;
    double r = t * (945.0 + t2 * (105.0 + t2)) / (945.0 + t2 * (420.0 + 15.0 * t2));
    while (shifts > 0) {
        r = (2.0 * r) / (1.0 + r * r);
        shifts--;
    }
    return r;
}

#define fabs(x) xl_shim_fabs(x)
#define isfinite(x) xl_shim_isfinite(x)
#define isnan(x) xl_shim_isnan(x)
#define sqrt(x) xl_shim_sqrt(x)
#define sqrtf(x) xl_shim_sqrtf(x)
#define hypot(x, y) xl_shim_hypot((x), (y))
#define sin(x) xl_shim_sin(x)
#define cos(x) xl_shim_cos(x)
#define sinf(x) xl_shim_sinf(x)
#define atan2(y, x) xl_shim_atan2((y), (x))
#define acos(x) xl_shim_acos(x)
#define tanh(x) xl_shim_tanh(x)
#endif
"""

WRAPPER_C = """\
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>

__attribute__((noinline))
void *memset(void *dst, int val, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    unsigned char b = (unsigned char)val;
    for (size_t i = 0; i < n; i++) {
        p[i] = b;
    }
    return dst;
}

__attribute__((noinline))
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

#include "xl_se3_planner.h"

extern unsigned char __heap_base;
static size_t g_xl_se3_bump = 0;
/* Static scratch keeps large planner structs off the 64 KiB wasm32 stack. */
static xl_se3_plan_cfg_t g_xl_se3_cfg;
static xl_se3_plan_result_t g_xl_se3_res;
static xl_se3_pose_t g_xl_se3_poses[XL_SE3_MAX_HORIZON + 1];
static double g_xl_se3_latent[XL_SE3_MAX_LATENT];

static inline void xl_store_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void xl_store_u64_le(uint8_t *p, uint64_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void xl_store_f64_le(uint8_t *p, double v) {
    memcpy(p, &v, sizeof(v));
}

static void __attribute__((noinline)) xl_pack_se3_stats(uint8_t *stats_out, const xl_se3_plan_result_t *res, int rc) {
    if (!stats_out) {
        return;
    }
    xl_store_u64_le(stats_out + 0, res->best_mask);
    xl_store_u64_le(stats_out + 8, res->nodes_visited);
    xl_store_u64_le(stats_out + 16, res->states_pruned);
    xl_store_f64_le(stats_out + 24, res->best_qubo);
    xl_store_f64_le(stats_out + 32, res->best_obj);
    xl_store_f64_le(stats_out + 40, res->const_offset);
    xl_store_f64_le(stats_out + 48, res->best_ising_energy);
    xl_store_f64_le(stats_out + 56, res->max_ortho_err);
    xl_store_f64_le(stats_out + 64, res->latent_norm_drift);
    xl_store_f64_le(stats_out + 72, res->goal_geodesic);
    xl_store_u32_le(stats_out + 80, (uint32_t)res->certified);
    xl_store_u32_le(stats_out + 84, (uint32_t)rc);
}

static void __attribute__((noinline)) xl_wasm_load_cfg(int horizon,
                                                       int latent_dim,
                                                       const double *start_rot,
                                                       const double *start_trans,
                                                       const double *goal_rot,
                                                       const double *goal_trans,
                                                       const double *latent_init,
                                                       const double *xi_on_flat,
                                                       const double *xi_off_flat,
                                                       const double *step_lin_cost) {
    memset(&g_xl_se3_cfg, 0, sizeof(g_xl_se3_cfg));
    g_xl_se3_cfg.horizon = horizon;
    g_xl_se3_cfg.latent_dim = latent_dim;
    memcpy(g_xl_se3_cfg.start_pose.rot, start_rot, 9u * sizeof(double));
    memcpy(g_xl_se3_cfg.start_pose.trans, start_trans, 3u * sizeof(double));
    memcpy(g_xl_se3_cfg.goal_pose.rot, goal_rot, 9u * sizeof(double));
    memcpy(g_xl_se3_cfg.goal_pose.trans, goal_trans, 3u * sizeof(double));
    if (latent_dim > 0) {
        memcpy(g_xl_se3_cfg.latent_init, latent_init, (size_t)latent_dim * sizeof(double));
    }
    for (int t = 0; t < horizon; ++t) {
        memcpy(g_xl_se3_cfg.xi_on[t].omega, xi_on_flat + (size_t)t * 6u, 6u * sizeof(double));
        memcpy(g_xl_se3_cfg.xi_off[t].omega, xi_off_flat + (size_t)t * 6u, 6u * sizeof(double));
        if (step_lin_cost) {
            g_xl_se3_cfg.step_lin_cost[t] = step_lin_cost[t];
        }
    }
}

static void __attribute__((noinline)) xl_wasm_store_poses(int horizon,
                                                          int latent_dim,
                                                          const xl_se3_pose_t *poses,
                                                          const double *latent_final,
                                                          double *poses_rot_out,
                                                          double *poses_trans_out,
                                                          double *latent_out) {
    for (int t = 0; t <= horizon; ++t) {
        memcpy(poses_rot_out + (size_t)t * 9u, poses[t].rot, 9u * sizeof(double));
        memcpy(poses_trans_out + (size_t)t * 3u, poses[t].trans, 3u * sizeof(double));
    }
    if (latent_dim > 0 && latent_out) {
        memcpy(latent_out, latent_final, (size_t)latent_dim * sizeof(double));
    }
}

__attribute__((export_name("xl_se3_wasm_reset")))
void xl_se3_wasm_reset(void) {
    g_xl_se3_bump = 0;
}

__attribute__((export_name("xl_se3_wasm_alloc")))
void *xl_se3_wasm_alloc(size_t n) {
    size_t base = ((size_t)(uintptr_t)&__heap_base + 15u) & ~(size_t)15u;
    size_t cur = (g_xl_se3_bump + 15u) & ~(size_t)15u;
    size_t aligned = (n + 15u) & ~(size_t)15u;
    if (aligned < n) {
        return NULL;
    }
    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (base > mem_bytes || cur > mem_bytes - base || aligned > mem_bytes - base - cur) {
        return NULL;
    }
    void *ptr = (void *)(uintptr_t)(base + cur);
    g_xl_se3_bump = cur + aligned;
    return ptr;
}

__attribute__((export_name("xl_se3_wasm_exp")))
int xl_se3_wasm_exp(const double *xi, double *rot_out, double *trans_out) {
    if (!xi || !rot_out || !trans_out) {
        return XL_SE3_EINVAL;
    }
    xl_se3_twist_t tw;
    xl_se3_pose_t pose;
    memcpy(tw.omega, xi, 3u * sizeof(double));
    memcpy(tw.vel, xi + 3, 3u * sizeof(double));
    int rc = xl_se3_exp(&tw, &pose);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(rot_out, pose.rot, 9u * sizeof(double));
    memcpy(trans_out, pose.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

__attribute__((export_name("xl_se3_wasm_log")))
int xl_se3_wasm_log(const double *rot_in, const double *trans_in, double *xi_out) {
    if (!rot_in || !trans_in || !xi_out) {
        return XL_SE3_EINVAL;
    }
    xl_se3_pose_t pose;
    xl_se3_twist_t tw;
    memcpy(pose.rot, rot_in, 9u * sizeof(double));
    memcpy(pose.trans, trans_in, 3u * sizeof(double));
    int rc = xl_se3_log(&pose, &tw);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(xi_out, tw.omega, 3u * sizeof(double));
    memcpy(xi_out + 3, tw.vel, 3u * sizeof(double));
    return XL_SE3_OK;
}

__attribute__((export_name("xl_se3_wasm_compose")))
int xl_se3_wasm_compose(const double *r_a,
                        const double *t_a,
                        const double *r_b,
                        const double *t_b,
                        double *r_out,
                        double *t_out) {
    if (!r_a || !t_a || !r_b || !t_b || !r_out || !t_out) {
        return XL_SE3_EINVAL;
    }
    xl_se3_pose_t pa, pb, pc;
    memcpy(pa.rot, r_a, 9u * sizeof(double));
    memcpy(pa.trans, t_a, 3u * sizeof(double));
    memcpy(pb.rot, r_b, 9u * sizeof(double));
    memcpy(pb.trans, t_b, 3u * sizeof(double));
    int rc = xl_se3_compose(&pa, &pb, &pc);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(r_out, pc.rot, 9u * sizeof(double));
    memcpy(t_out, pc.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

__attribute__((export_name("xl_se3_wasm_ortho_err")))
double xl_se3_wasm_ortho_err(const double *rot_in) {
    if (!rot_in) {
        return NAN;
    }
    xl_se3_pose_t pose;
    memcpy(pose.rot, rot_in, 9u * sizeof(double));
    pose.trans[0] = 0.0;
    pose.trans[1] = 0.0;
    pose.trans[2] = 0.0;
    return xl_se3_ortho_err(&pose);
}

__attribute__((export_name("xl_se3_wasm_geodesic_dist")))
double xl_se3_wasm_geodesic_dist(const double *r_a,
                                 const double *t_a,
                                 const double *r_b,
                                 const double *t_b) {
    if (!r_a || !t_a || !r_b || !t_b) {
        return NAN;
    }
    xl_se3_pose_t pa, pb;
    memcpy(pa.rot, r_a, 9u * sizeof(double));
    memcpy(pa.trans, t_a, 3u * sizeof(double));
    memcpy(pb.rot, r_b, 9u * sizeof(double));
    memcpy(pb.trans, t_b, 3u * sizeof(double));
    return xl_se3_geodesic_dist(&pa, &pb);
}

__attribute__((export_name("xl_se3_wasm_rollout")))
int xl_se3_wasm_rollout(int horizon,
                        int latent_dim,
                        uint64_t mask,
                        const double *start_rot,
                        const double *start_trans,
                        const double *goal_rot,
                        const double *goal_trans,
                        const double *latent_init,
                        const double *xi_on_flat,
                        const double *xi_off_flat,
                        double *poses_rot_out,
                        double *poses_trans_out,
                        double *latent_out,
                        double *stats_f64_out) {
    if (horizon < 1 || horizon > XL_SE3_MAX_HORIZON ||
        latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }
    if (!start_rot || !start_trans || !goal_rot || !goal_trans ||
        !xi_on_flat || !xi_off_flat || !poses_rot_out || !poses_trans_out ||
        !stats_f64_out) {
        return XL_SE3_EINVAL;
    }
    if (latent_dim > 0 && !latent_init) {
        return XL_SE3_EINVAL;
    }

    xl_wasm_load_cfg(horizon, latent_dim, start_rot, start_trans, goal_rot, goal_trans,
                     latent_init, xi_on_flat, xi_off_flat, NULL);

    double max_ortho = 0.0;
    double latent_drift = 0.0;
    double goal_geo = 0.0;
    int rc = xl_se3_rollout(&g_xl_se3_cfg, mask, g_xl_se3_poses, g_xl_se3_latent,
                            &max_ortho, &latent_drift, &goal_geo);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    xl_wasm_store_poses(horizon, latent_dim, g_xl_se3_poses, g_xl_se3_latent,
                        poses_rot_out, poses_trans_out, latent_out);
    stats_f64_out[0] = max_ortho;
    stats_f64_out[1] = latent_drift;
    stats_f64_out[2] = goal_geo;
    return XL_SE3_OK;
}

__attribute__((export_name("xl_se3_wasm_plan_contacts")))
int xl_se3_wasm_plan_contacts(int horizon,
                              int latent_dim,
                              const double *start_rot,
                              const double *start_trans,
                              const double *goal_rot,
                              const double *goal_trans,
                              const double *latent_init,
                              const double *xi_on_flat,
                              const double *xi_off_flat,
                              const double *step_lin_cost,
                              const double *j_mode_flat,
                              double switch_penalty,
                              double duty_weight,
                              double m_target,
                              uint64_t max_nodes,
                              double *poses_rot_out,
                              double *poses_trans_out,
                              double *latent_out,
                              double *q_mat_out,
                              uint8_t *stats_out) {
    memset(&g_xl_se3_res, 0, sizeof(g_xl_se3_res));
    if (horizon < 1 || horizon > XL_SE3_MAX_HORIZON ||
        latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT ||
        !start_rot || !start_trans || !goal_rot || !goal_trans ||
        !xi_on_flat || !xi_off_flat || !step_lin_cost ||
        !poses_rot_out || !poses_trans_out || !stats_out ||
        (latent_dim > 0 && !latent_init)) {
        xl_pack_se3_stats(stats_out, &g_xl_se3_res, XL_SE3_EINVAL);
        return XL_SE3_EINVAL;
    }

    xl_wasm_load_cfg(horizon, latent_dim, start_rot, start_trans, goal_rot, goal_trans,
                     latent_init, xi_on_flat, xi_off_flat, step_lin_cost);
    g_xl_se3_cfg.j_mode_flat = j_mode_flat;
    g_xl_se3_cfg.switch_penalty = switch_penalty;
    g_xl_se3_cfg.duty_weight = duty_weight;
    g_xl_se3_cfg.m_target = m_target;
    g_xl_se3_cfg.max_nodes = max_nodes;

    int rc = xl_se3_plan_contacts(&g_xl_se3_cfg, &g_xl_se3_res);
    xl_pack_se3_stats(stats_out, &g_xl_se3_res, rc);
    if (rc != XL_SE3_OK) {
        return rc;
    }

    xl_wasm_store_poses(horizon, latent_dim, g_xl_se3_res.poses, g_xl_se3_res.latent_final,
                        poses_rot_out, poses_trans_out, latent_out);
    if (q_mat_out) {
        memcpy(q_mat_out, g_xl_se3_res.q_mat, (size_t)horizon * (size_t)horizon * sizeof(double));
    }
    return XL_SE3_OK;
}
"""


def _find_tool(candidates: tuple[str, ...], label: str) -> str:
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError(f"{label} not found on PATH (tried: {', '.join(candidates)})")


def build_se3_wasm(out_path: Path, *, max_bytes: int = MAX_WASM_BYTES) -> dict[str, object]:
    clang = _find_tool(("clang", "clang-18", "clang-19", "clang-17", "clang-20"), "clang")
    wasm_ld = _find_tool(("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20"), "wasm-ld")
    runtime_dir = REPO_ROOT / "runtime"
    for req in ("xl_se3_planner.h", "xl_lie_so3.h", "xl_qubo_bnb.h"):
        header = runtime_dir / req
        if not header.is_file():
            raise FileNotFoundError(f"Missing header: {header}")

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xl_se3_wasm_") as tmp:
        tmp_dir = Path(tmp)
        shim_dir = tmp_dir / "include"
        shim_dir.mkdir(parents=True, exist_ok=True)
        (shim_dir / "stddef.h").write_text(SHIM_STDDEF_H, encoding="utf-8")
        (shim_dir / "stdint.h").write_text(SHIM_STDINT_H, encoding="utf-8")
        (shim_dir / "float.h").write_text(SHIM_FLOAT_H, encoding="utf-8")
        (shim_dir / "string.h").write_text(SHIM_STRING_H, encoding="utf-8")
        (shim_dir / "math.h").write_text(SHIM_MATH_H, encoding="utf-8")

        wrapper_c = tmp_dir / "xl_se3_wasm_wrapper.c"
        wrapper_o = tmp_dir / "xl_se3_wasm_wrapper.o"
        tmp_wasm = tmp_dir / "xeno_se3_planner.wasm"
        wrapper_c.write_text(WRAPPER_C, encoding="utf-8")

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
            f"-I{runtime_dir}",
            "-c",
            str(wrapper_c),
            "-o",
            str(wrapper_o),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"clang failed ({res.returncode}):\n"
                f"cmd: {' '.join(compile_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        link_cmd = [
            wasm_ld,
            "--no-entry",
            "--export-dynamic",
            "--strip-all",
            f"--initial-memory={INITIAL_MEMORY_BYTES}",
            str(wrapper_o),
            "-o",
            str(tmp_wasm),
        ]
        res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"wasm-ld failed ({res.returncode}):\n"
                f"cmd: {' '.join(link_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        wasm_bytes = tmp_wasm.read_bytes()
        info = verify_wasm_zero_imports(wasm_bytes)
        if info["imports"] != 0:
            raise RuntimeError(f"Expected 0 WASM imports, got {info['imports']}")
        if info["bytes"] >= max_bytes:
            raise RuntimeError(
                f"WASM binary exceeds size budget: {info['bytes']} B >= {max_bytes} B"
            )
        if not info["has_simd128"]:
            raise RuntimeError("Expected WASM binary to contain SIMD128 (0xFD) opcodes")
        missing = [name for name in REQUIRED_EXPORTS if name not in info["exports"]]
        if missing:
            raise RuntimeError(f"Missing required WASM exports: {missing}")

        shutil.copyfile(tmp_wasm, out_path)

    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build freestanding 0-import xeno_se3_planner.wasm from runtime/xl_se3_planner.h"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "assets" / "xeno_se3_planner.wasm",
        help="Output .wasm file path (default: docs/assets/xeno_se3_planner.wasm)",
    )
    args = parser.parse_args(argv)
    info = build_se3_wasm(args.out)
    print(
        f"built {args.out}: {info['bytes']} bytes, "
        f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
        f"exports={info['exports']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
