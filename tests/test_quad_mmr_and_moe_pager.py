"""Tests and benchmarks for runtime/xl_quad_mmr.h and notebooks/moe_expert_pager.py.

MIT License
Copyright (c) 2026 Romain Abdel-Aal (bahira)
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
HEADER_PATH = RUNTIME_DIR / "xl_quad_mmr.h"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.moe_expert_pager import (  # noqa: E402
    M61,
    CompressedExpertStore,
    MoEExpertPager,
    _sample_m61_probe,
    bf16_dyadic_to_m61,
    bf16_matvec_m61,
    freivalds_bf16_matvec_m61,
)

# ---------------------------------------------------------------------------
# C test/benchmark harness compiled against runtime/xl_quad_mmr.h
# ---------------------------------------------------------------------------

_C_HARNESS = r"""
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xl_quad_mmr.h"

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_state = 0x4D41524B4D4D5231ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rnorm(void) {
    double u1 = ru01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * ru01());
}

static void brute_quad(
    const float *keys, int n_keys, int dim,
    const float *q_num, double c_num,
    int n_terms, const xl_qm_quad_term_t *terms,
    double c_den,
    const unsigned char *excluded,
    int *out_idx, double *out_ratio
) {
    int best_i = -1;
    double best_r = -DBL_MAX;
    for (int key_i = 0; key_i < n_keys; ++key_i) {
        if (excluded && excluded[key_i]) continue;
        const float *krow = keys + (size_t)key_i * (size_t)dim;
        double num = c_num;
        for (int d = 0; d < dim; ++d) num += (double)q_num[d] * (double)krow[d];
        double den = c_den;
        for (int t = 0; t < n_terms; ++t) {
            for (int r = 0; r < terms[t].n_rows; ++r) {
                const float *mrow = terms[t].rows + (size_t)r * (size_t)dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += (double)mrow[d] * (double)krow[d];
                den += dot * dot;
            }
        }
        double ratio = num / den;
        if (best_i < 0 || ratio > best_r) {
            best_r = ratio;
            best_i = key_i;
        }
    }
    *out_idx = best_i;
    *out_ratio = best_r;
}

/* Exported entry points for ctypes oracle verification */
double call_sigma_max(const float *mat, int n_rows, int dim) {
    return xl_qm_matr_sigma_max(mat, n_rows, dim);
}

int call_mmr_select(
    const float *rel, const float *sim, int n_items, int k_select, double lam,
    int *out_idx, double *out_scores, int *out_count
) {
    return xl_qm_mmr_select(rel, sim, n_items, k_select, lam, out_idx, out_scores, out_count);
}

int call_quad_check_bounds(
    const float *keys, int n_keys, int dim, int block_sz,
    const float *mat_rows, int n_rows, int mode, int *out_violations
) {
    xl_qm_quad_index_t idx;
    int rc = xl_qm_quad_index_build(&idx, keys, n_keys, dim, block_sz);
    if (rc != 0) return rc;

    xl_qm_quad_term_t term = { n_rows, mat_rows };
    double *rnorms = n_rows > 0 ? (double *)calloc((size_t)n_rows, sizeof(double)) : NULL;
    for (int r = 0; r < n_rows; ++r) {
        double s = 0.0;
        for (int d = 0; d < dim; ++d) {
            double v = (double)mat_rows[(size_t)r * (size_t)dim + (size_t)d];
            s += v * v;
        }
        rnorms[r] = xl_qm_up_signsafe(sqrt(s), 1e-12, 1e-14);
    }
    double smax = n_rows > 0 ? xl_qm_matr_sigma_max(mat_rows, n_rows, dim) : 0.0;

    int viol = 0;
    for (int b = 0; b < idx.n_blocks; ++b) {
        double lb = xl_qm_quad_block_penalty_lb(
            &idx, b, 1, &term, rnorms, &smax, (xl_qm_lb_mode_t)mode);
        int t0 = b * block_sz;
        int t1 = t0 + block_sz;
        if (t1 > n_keys) t1 = n_keys;
        double true_min = DBL_MAX;
        for (int t = t0; t < t1; ++t) {
            const float *krow = keys + (size_t)t * (size_t)dim;
            double pen = 0.0;
            for (int r = 0; r < n_rows; ++r) {
                const float *mrow = mat_rows + (size_t)r * (size_t)dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += (double)mrow[d] * (double)krow[d];
                pen += dot * dot;
            }
            if (pen < true_min) true_min = pen;
        }
        if (lb > true_min + 1e-12) viol++;
    }
    *out_violations = viol;
    free(rnorms);
    xl_qm_quad_index_free(&idx);
    return 0;
}

int run_self_test_and_bench(void) {
    /* 1. Multi-rank exactness + Markowitz rank-8 benchmark */
    const int n_keys = 16384, dim = 32, block_sz = 64, max_rank = 33;
    float *keys = (float *)malloc((size_t)n_keys * (size_t)dim * sizeof(float));
    float *mat = (float *)malloc((size_t)max_rank * (size_t)dim * sizeof(float));
    float q_num[32];
    if (!keys || !mat) return 10;

    for (int b = 0; b < n_keys / block_sz; ++b) {
        float center[32];
        for (int d = 0; d < dim; ++d) center[d] = (float)(ru01() * 0.15);
        for (int j = 0; j < block_sz; ++j) {
            float *row = keys + (size_t)(b * block_sz + j) * (size_t)dim;
            float sum = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float val = center[d] + 0.01f * (float)fabs(rnorm());
                row[d] = val;
                sum += val;
            }
            for (int d = 0; d < dim; ++d) row[d] /= sum;
        }
    }
    for (int i = 0; i < max_rank * dim; ++i) mat[i] = (float)(rnorm() * 0.25);
    for (int d = 0; d < dim; ++d) q_num[d] = 0.02f + 0.18f * (float)ru01();

    xl_qm_quad_index_t idx;
    if (xl_qm_quad_index_build(&idx, keys, n_keys, dim, block_sz) != 0) return 11;

    int ranks[] = {1, 2, 4, 8, 33};
    for (int ri = 0; ri < 5; ++ri) {
        int r = ranks[ri];
        xl_qm_quad_term_t term = { r, mat };
        int bf_idx = -1;
        double bf_ratio = 0.0;
        double t0 = now_ms();
        brute_quad(keys, n_keys, dim, q_num, -0.02, 1, &term, 1e-4, NULL, &bf_idx, &bf_ratio);
        double bf_ms = now_ms() - t0;

        xl_qm_quad_result_t rsep, rsvd, rcmb;
        t0 = now_ms();
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, -0.02, 1, &term, 1e-4, XL_QM_LB_SEP_BALL, 24, &rsep) != 0) return 12;
        double sep_ms = now_ms() - t0;

        t0 = now_ms();
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, -0.02, 1, &term, 1e-4, XL_QM_LB_DISK_SVD, 24, &rsvd) != 0) return 13;
        double svd_ms = now_ms() - t0;

        t0 = now_ms();
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, -0.02, 1, &term, 1e-4, XL_QM_LB_COMBINED, 24, &rcmb) != 0) return 14;
        double cmb_ms = now_ms() - t0;

        if (rsep.best_idx != bf_idx || fabs(rsep.best_ratio - bf_ratio) > 1e-10) return 20 + ri;
        if (rsvd.best_idx != bf_idx || fabs(rsvd.best_ratio - bf_ratio) > 1e-10) return 30 + ri;
        if (rcmb.best_idx != bf_idx || fabs(rcmb.best_ratio - bf_ratio) > 1e-10) return 40 + ri;

        printf("RANK r=%d bf_idx=%d bf_ratio=%.8f sep_blk=%llu/%llu svd_blk=%llu/%llu cmb_blk=%llu/%llu bf_ms=%.3f sep_ms=%.3f svd_ms=%.3f cmb_ms=%.3f\n",
               r, bf_idx, bf_ratio,
               (unsigned long long)rsep.blocks_opened, (unsigned long long)rsep.blocks_total,
               (unsigned long long)rsvd.blocks_opened, (unsigned long long)rsvd.blocks_total,
               (unsigned long long)rcmb.blocks_opened, (unsigned long long)rcmb.blocks_total,
               bf_ms, sep_ms, svd_ms, cmb_ms);

        if (r == 8 && !(rsvd.blocks_opened < rsep.blocks_opened)) return 50;
    }

    /* 2. Negative optimal ratio, n_terms=0, multi-term (n_terms=2), non-multiple n */
    {
        xl_qm_quad_term_t term8 = { 8, mat };
        xl_qm_quad_result_t res;
        int bf_i = -1;
        double bf_r = 0.0;

        brute_quad(keys, n_keys, dim, q_num, -100.0, 1, &term8, 0.05, NULL, &bf_i, &bf_r);
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, -100.0, 1, &term8, 0.05, XL_QM_LB_DISK_SVD, 24, &res) != 0) return 60;
        if (res.best_idx != bf_i || fabs(res.best_ratio - bf_r) > 1e-10 || res.best_ratio >= 0.0) return 61;

        brute_quad(keys, n_keys, dim, q_num, 0.0, 0, NULL, 0.5, NULL, &bf_i, &bf_r);
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, 0.0, 0, NULL, 0.5, XL_QM_LB_DISK_SVD, 24, &res) != 0) return 62;
        if (res.best_idx != bf_i || fabs(res.best_ratio - bf_r) > 1e-10) return 63;

        xl_qm_quad_term_t two_terms[2] = { {3, mat}, {5, mat + 3 * dim} };
        brute_quad(keys, n_keys, dim, q_num, 0.1, 2, two_terms, 0.01, NULL, &bf_i, &bf_r);
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, 0.1, 2, two_terms, 0.01, XL_QM_LB_COMBINED, 24, &res) != 0) return 64;
        if (res.best_idx != bf_i || fabs(res.best_ratio - bf_r) > 1e-10) return 65;

        /* Non-multiple block size */
        xl_qm_quad_index_t idx_tail;
        if (xl_qm_quad_index_build(&idx_tail, keys, 1000, dim, 64) != 0) return 66;
        brute_quad(keys, 1000, dim, q_num, -0.02, 1, &term8, 1e-4, NULL, &bf_i, &bf_r);
        if (xl_qm_quad_dinkelbach_bb(&idx_tail, q_num, -0.02, 1, &term8, 1e-4, XL_QM_LB_DISK_SVD, 24, &res) != 0) return 67;
        if (res.best_idx != bf_i || fabs(res.best_ratio - bf_r) > 1e-10) return 68;
        xl_qm_quad_index_free(&idx_tail);
    }

    /* 3. Fractional quadratic MMR-4 (0 rebuilds, strictly DISTINCT items) */
    {
        float q_mmr[32];
        for (int d = 0; d < dim; ++d) q_mmr[d] = (float)rnorm();
        int picked[4];
        double ratios[4];
        uint64_t mmr_blks = 0;
        if (xl_qm_quad_mmr_topk(&idx, q_mmr, 4, 0.05, XL_QM_LB_DISK_SVD, picked, ratios, &mmr_blks) != 0) return 70;

        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                if (picked[a] == picked[b]) return 75;
            }
        }

        unsigned char *excl = (unsigned char *)calloc((size_t)n_keys, sizeof(unsigned char));
        if (!excl) return 79;
        float mat_sel[4 * 32];
        double mmr_red = 0.0, rep_red = 0.0;
        for (int step = 0; step < 4; ++step) {
            xl_qm_quad_term_t rterm = { step, mat_sel };
            int bi = -1;
            double br = 0.0;
            brute_quad(keys, n_keys, dim, q_mmr, 0.0, step > 0 ? 1 : 0, step > 0 ? &rterm : NULL, 0.05, excl, &bi, &br);
            if (picked[step] != bi || fabs(ratios[step] - br) > 1e-10) { free(excl); return 71 + step; }
            excl[picked[step]] = 1u;
            if (step > 0) {
                for (int r = 0; r < step; ++r) {
                    double d1 = 0.0, d2 = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        d1 += (double)mat_sel[r * dim + d] * (double)keys[(size_t)picked[step] * (size_t)dim + (size_t)d];
                        d2 += (double)mat_sel[r * dim + d] * (double)keys[(size_t)picked[0] * (size_t)dim + (size_t)d];
                    }
                    mmr_red += d1 * d1;
                    rep_red += d2 * d2;
                }
            }
            double n2 = 0.0;
            for (int d = 0; d < dim; ++d) {
                double v = (double)keys[(size_t)picked[step] * (size_t)dim + (size_t)d];
                n2 += v * v;
            }
            float inv = (float)(1.0 / sqrt(n2 + 1e-12));
            for (int d = 0; d < dim; ++d) mat_sel[step * dim + d] = keys[(size_t)picked[step] * (size_t)dim + (size_t)d] * inv;
        }
        free(excl);
        if (!(mmr_red < rep_red)) return 76;
        printf("QUAD_MMR4 picked=[%d,%d,%d,%d] distinct=4 red=%.6f repeat_red=%.6f blks=%llu\n",
               picked[0], picked[1], picked[2], picked[3], mmr_red, rep_red, (unsigned long long)mmr_blks);
    }

    /* 3b. Exclusion mask edge cases: whole warm block excluded & all keys excluded */
    {
        xl_qm_quad_index_t idx_small;
        if (xl_qm_quad_index_build(&idx_small, keys, 256, dim, 64) != 0) return 90;
        unsigned char excl_blk[256];
        memset(excl_blk, 0, sizeof(excl_blk));
        xl_qm_quad_term_t term8 = { 8, mat };
        xl_qm_quad_result_t r0, r1;
        if (xl_qm_quad_dinkelbach_bb_ex(&idx_small, q_num, -0.02, 1, &term8, 1e-4, XL_QM_LB_DISK_SVD, 24, excl_blk, &r0) != 0) return 91;
        int blk_id = r0.best_idx / 64;
        for (int k_i = blk_id * 64; k_i < (blk_id + 1) * 64; ++k_i) excl_blk[k_i] = 1u;
        int bf_i = -1;
        double bf_r = 0.0;
        brute_quad(keys, 256, dim, q_num, -0.02, 1, &term8, 1e-4, excl_blk, &bf_i, &bf_r);
        if (xl_qm_quad_dinkelbach_bb_ex(&idx_small, q_num, -0.02, 1, &term8, 1e-4, XL_QM_LB_DISK_SVD, 24, excl_blk, &r1) != 0) return 92;
        if (r1.best_idx != bf_i || fabs(r1.best_ratio - bf_r) > 1e-10) return 93;
        memset(excl_blk, 1, sizeof(excl_blk));
        if (xl_qm_quad_dinkelbach_bb_ex(&idx_small, q_num, -0.02, 1, &term8, 1e-4, XL_QM_LB_DISK_SVD, 24, excl_blk, &r1) != -1) return 94;
        xl_qm_quad_index_free(&idx_small);
    }

    /* 4. Error & NaN/Inf guards */
    {
        xl_qm_quad_term_t term8 = { 8, mat };
        xl_qm_quad_result_t res;
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, 0.0, 1, &term8, 0.0, XL_QM_LB_DISK_SVD, 24, &res) != -2) return 80;
        if (xl_qm_quad_dinkelbach_bb(&idx, q_num, 0.0, 1, &term8, -1.0, XL_QM_LB_DISK_SVD, 24, &res) != -2) return 81;
        if (xl_qm_quad_dinkelbach_bb(NULL, q_num, 0.0, 1, &term8, 0.1, XL_QM_LB_DISK_SVD, 24, &res) != -1) return 82;
        float q_nan[32];
        memcpy(q_nan, q_num, sizeof(q_nan));
        q_nan[3] = NAN;
        if (xl_qm_quad_dinkelbach_bb(&idx, q_nan, 0.0, 1, &term8, 0.1, XL_QM_LB_DISK_SVD, 24, &res) != -3) return 83;
        float keys_inf[4] = { 1.0f, INFINITY, 0.0f, 1.0f };
        xl_qm_quad_index_t bad_idx;
        if (xl_qm_quad_index_build(&bad_idx, keys_inf, 2, 2, 2) != -3) return 84;

        /* IM018: subnormal c_den=1e-320 rejected (-2); small valid c_den=1e-6 picks best_idx=1 */
        float keys_im[4] = { 1.0f, 0.0f, 2.0f, 0.0f };
        float q_im[2] = { 1.0f, 0.0f };
        xl_qm_quad_index_t idx_im;
        if (xl_qm_quad_index_build(&idx_im, keys_im, 2, 2, 1) != 0) return 85;
        if (xl_qm_quad_dinkelbach_bb(&idx_im, q_im, 0.0, 0, NULL, 1e-320, XL_QM_LB_DISK_SVD, 24, &res) != -2) return 86;
        if (xl_qm_quad_dinkelbach_bb(&idx_im, q_im, 0.0, 0, NULL, 1e-6, XL_QM_LB_DISK_SVD, 24, &res) != 0) return 87;
        if (res.best_idx != 1 || !isfinite(res.best_ratio) || res.converged != 1) return 88;
        xl_qm_quad_index_free(&idx_im);

        /* IM076: 1e-13 small-scale with quadratic penalty converges to exact brute-force optimum */
        float keys_sm[6] = { 1e-13f, 0.0f, 9e-13f, 0.0f, 4e-13f, 3e-13f };
        float mat_sm[2] = { 1.0f, 0.0f };
        float q_sm[2] = { 1.0f, 0.0f };
        xl_qm_quad_term_t term_sm = { 1, mat_sm };
        xl_qm_quad_index_t idx_sm;
        if (xl_qm_quad_index_build(&idx_sm, keys_sm, 3, 2, 1) != 0) return 89;
        int bf_sm = -1;
        double bf_sm_r = 0.0;
        brute_quad(keys_sm, 3, 2, q_sm, 0.0, 1, &term_sm, 1.0, NULL, &bf_sm, &bf_sm_r);
        if (xl_qm_quad_dinkelbach_bb(&idx_sm, q_sm, 0.0, 1, &term_sm, 1.0, XL_QM_LB_DISK_SVD, 24, &res) != 0) return 95;
        if (res.best_idx != bf_sm || res.converged != 1 || fabs(res.best_ratio - bf_sm_r) > 1e-24) return 96;
        xl_qm_quad_index_free(&idx_sm);

        /* IM076: non-trivial instance with max_iters=1 reports converged == 0 and mmr_topk_ex returns -4 */
        float keys_nc[8] = { 10.0f, 0.0f, 1.0f, 0.0f, 0.05f, 0.0f, 20.0f, 0.0f };
        float mat_nc[2] = { 1.0f, 0.0f };
        float q_nc[2] = { 1.0f, 0.0f };
        xl_qm_quad_term_t term_nc = { 1, mat_nc };
        xl_qm_quad_index_t idx_nc;
        if (xl_qm_quad_index_build(&idx_nc, keys_nc, 4, 2, 1) != 0) return 97;
        /* warm_blk picks key 3 (20,0) with ratio 20/401 ~ 0.0499; true opt is key 1 (1,0) ratio 0.5 -> needs >1 iter */
        if (xl_qm_quad_dinkelbach_bb(&idx_nc, q_nc, 0.0, 1, &term_nc, 1.0, XL_QM_LB_DISK_SVD, 1, &res) != 0) return 98;
        if (res.converged != 0) return 99;
        /* Also test xl_qm_quad_mmr_topk_ex max_iters=1 propagation on multi-step selection */
        int idx_out_nc[2] = { -1, -1 };
        int rc_nc = xl_qm_quad_mmr_topk_ex(&idx_nc, q_nc, 2, 1.0, XL_QM_LB_DISK_SVD, 1, idx_out_nc, NULL, NULL);
        if (rc_nc != -4) return 100;
        xl_qm_quad_index_free(&idx_nc);
    }

    xl_qm_quad_index_free(&idx);
    free(keys);
    free(mat);
    printf("ALL_C_OK\n");
    return 0;
}

#ifdef BUILD_MAIN
int main(void) {
    int rc = run_self_test_and_bench();
    if (rc != 0) fprintf(stderr, "FAIL rc=%d\n", rc);
    return rc;
}
#endif
"""

_XL_RUNTIME_FV_BRIDGE = r"""
#include <stdint.h>
#include "xl_runtime.h"

int bridge_freivalds_bf16_matvec_m61(
    const uint16_t *w_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed
) {
    return xl_freivalds_bf16_matvec_m61(w_bf16, x_bf16, y_m61, rows, cols, seed);
}

uint64_t bridge_bf16_dyadic_to_m61(uint16_t bits) {
    return xl_bf16_dyadic_to_m61(bits);
}
"""


def _mmr_oracle(
    rel: np.ndarray, sim: np.ndarray, k_select: int, mmr_lambda: float
) -> Tuple[List[int], List[float]]:
    n_items = int(rel.shape[0])
    target = min(max(k_select, 0), n_items)
    selected: List[int] = []
    scores: List[float] = []
    for _ in range(target):
        best_idx = -1
        best_sc = float("-inf")
        for cand in range(n_items):
            if cand in selected:
                continue
            r_term = 0.0 if mmr_lambda == 0.0 else mmr_lambda * float(rel[cand])
            if not selected or mmr_lambda == 1.0:
                d_term = 0.0
            else:
                max_s = max(float(sim[cand, s]) for s in selected)
                d_term = (1.0 - mmr_lambda) * max_s
            sc = r_term - d_term
            if best_idx < 0 or sc > best_sc:
                best_idx = cand
                best_sc = sc
        selected.append(best_idx)
        scores.append(best_sc)
    return selected, scores


@pytest.fixture(scope="module")
def quad_lib():
    with tempfile.TemporaryDirectory(prefix="xl_qm_test_") as td:
        c_path = Path(td) / "harness.c"
        so_path = Path(td) / "libxl_qm.so"
        c_path.write_text(_C_HARNESS, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-I",
                str(RUNTIME_DIR),
                str(c_path),
                "-lm",
                "-o",
                str(so_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.call_sigma_max.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int]
        lib.call_sigma_max.restype = ctypes.c_double
        lib.call_mmr_select.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.call_mmr_select.restype = ctypes.c_int
        lib.call_quad_check_bounds.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.call_quad_check_bounds.restype = ctypes.c_int
        yield lib


def test_header_clean_no_avx512_and_macro_hygiene():
    text = HEADER_PATH.read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "mavx512" not in text.lower()
    assert "__AVX512" not in text

    compilers = [c for c in ("gcc", "clang") if shutil.which(c)]
    assert "gcc" in compilers

    with tempfile.TemporaryDirectory(prefix="xl_qm_hyg_") as td:
        c_path = Path(td) / "harness.c"
        c_path.write_text(_C_HARNESS, encoding="utf-8")

        macro_flags = [
            f"-D{name}=1"
            for name in ("A", "B", "C", "D", "K", "L", "M", "N", "Q", "R", "S", "T", "U", "W")
        ]
        for cc in compilers:
            bin_asan = Path(td) / f"test_{cc}_asan"
            san_flags = ["-fsanitize=address,undefined"]
            res = subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *san_flags,
                    "-DBUILD_MAIN",
                    "-I",
                    str(RUNTIME_DIR),
                    str(c_path),
                    "-lm",
                    "-o",
                    str(bin_asan),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0 and cc == "clang" and "libclang_rt.asan" in res.stderr:
                # Host lacks libclang-rt ASan archive; still strictly compile+run under clang -Wall -Wextra -Werror.
                bin_clang = Path(td) / "test_clang_o2"
                subprocess.run(
                    [
                        cc,
                        "-std=c11",
                        "-O2",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-DBUILD_MAIN",
                        "-I",
                        str(RUNTIME_DIR),
                        str(c_path),
                        "-lm",
                        "-o",
                        str(bin_clang),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                run = subprocess.run([str(bin_clang)], check=True, capture_output=True, text=True)
                assert "ALL_C_OK" in run.stdout
                print(f"\n[clang -O2 (libclang_rt.asan absent on host)]\n{run.stdout.strip()}")
            else:
                assert res.returncode == 0, f"{cc} ASan+UBSan failed:\n{res.stderr}"
                run = subprocess.run([str(bin_asan)], check=True, capture_output=True, text=True)
                assert "ALL_C_OK" in run.stdout
                print(f"\n[{cc} ASan+UBSan]\n{run.stdout.strip()}")

            # Pure C99 compile check on standalone header (harness uses C11 timespec_get)
            c99_c = Path(td) / f"c99_{cc}.c"
            c99_c.write_text('#include "xl_quad_mmr.h"\nint main(void){return 0;}\n', encoding="utf-8")
            obj_c99 = Path(td) / f"test_{cc}_c99.o"
            subprocess.run(
                [
                    cc,
                    "-std=c99",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    "-I",
                    str(RUNTIME_DIR),
                    str(c99_c),
                    "-o",
                    str(obj_c99),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            # Macro-hygiene check (header standalone with hostile single-letter macros)
            hyg_c = Path(td) / "hyg.c"
            hyg_c.write_text('#include "xl_quad_mmr.h"\nint main(void){return 0;}\n', encoding="utf-8")
            hyg_bin = Path(td) / f"hyg_{cc}"
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *macro_flags,
                    "-I",
                    str(RUNTIME_DIR),
                    str(hyg_c),
                    "-lm",
                    "-o",
                    str(hyg_bin),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        # Clean -O2 non-ASan wall-clock benchmark under GCC
        bench_bin = Path(td) / "bench_gcc_o2"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DBUILD_MAIN",
                "-I",
                str(RUNTIME_DIR),
                str(c_path),
                "-lm",
                "-o",
                str(bench_bin),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        bench_run = subprocess.run([str(bench_bin)], check=True, capture_output=True, text=True)
        assert "ALL_C_OK" in bench_run.stdout
        print(f"\n[gcc -O2 bench]\n{bench_run.stdout.strip()}")


def test_sigma_max_matches_svd_and_handles_edge_cases(quad_lib):
    rng = np.random.default_rng(42)
    f32_p = ctypes.POINTER(ctypes.c_float)

    # r=0
    empty = np.zeros((1, 4), dtype=np.float32)
    assert quad_lib.call_sigma_max(empty.ctypes.data_as(f32_p), 0, 4) == 0.0

    # Various ranks including stack/heap boundary (32, 33, 40)
    for n_rows in (1, 2, 3, 4, 8, 16, 32, 33, 40):
        dim = 48
        mat = rng.standard_normal((n_rows, dim)).astype(np.float32)
        got = quad_lib.call_sigma_max(mat.ctypes.data_as(f32_p), n_rows, dim)
        ref = float(np.linalg.svd(mat.astype(np.float64), compute_uv=False)[0])
        assert got >= ref - 1e-12
        assert abs(got - ref) <= 1e-6 * max(1.0, ref)

    # Rank-deficient: all-zero, duplicate rows, rank-2 inside r=8
    zeros = np.zeros((8, 16), dtype=np.float32)
    assert quad_lib.call_sigma_max(zeros.ctypes.data_as(f32_p), 8, 16) == 0.0

    base = rng.standard_normal((2, 24)).astype(np.float32)
    coeffs = rng.standard_normal((8, 2)).astype(np.float32)
    rk2 = np.ascontiguousarray(coeffs @ base, dtype=np.float32)
    got_rk2 = quad_lib.call_sigma_max(rk2.ctypes.data_as(f32_p), 8, 24)
    ref_rk2 = float(np.linalg.svd(rk2.astype(np.float64), compute_uv=False)[0])
    assert got_rk2 >= ref_rk2 - 1e-12
    assert abs(got_rk2 - ref_rk2) <= 1e-6 * max(1.0, ref_rk2)

    # Tiny and large scales (verifies scaled Jacobi!)
    for scale in (1e-12, 1e12):
        mat_s = (rng.standard_normal((6, 16)) * scale).astype(np.float32)
        got_s = quad_lib.call_sigma_max(mat_s.ctypes.data_as(f32_p), 6, 16)
        ref_s = float(np.linalg.svd(mat_s.astype(np.float64), compute_uv=False)[0])
        assert got_s >= ref_s * (1.0 - 1e-12)
        assert abs(got_s - ref_s) <= 1e-6 * ref_s

    # NaN / Inf handling
    mat_nan = np.array([[1.0, np.nan], [0.0, 2.0]], dtype=np.float32)
    assert np.isnan(quad_lib.call_sigma_max(mat_nan.ctypes.data_as(f32_p), 2, 2))
    mat_inf = np.array([[1.0, np.inf], [0.0, 2.0]], dtype=np.float32)
    assert np.isinf(quad_lib.call_sigma_max(mat_inf.ctypes.data_as(f32_p), 2, 2))


def test_quad_block_penalty_lb_zero_violations(quad_lib):
    rng = np.random.default_rng(123)
    f32_p = ctypes.POINTER(ctypes.c_float)
    n_keys, dim, block_sz = 517, 24, 32
    keys = np.ascontiguousarray(rng.standard_normal((n_keys, dim)), dtype=np.float32)
    for n_rows in (1, 2, 4, 8, 33):
        mat = np.ascontiguousarray(rng.standard_normal((n_rows, dim)) * 0.4, dtype=np.float32)
        for mode in (0, 1, 2):
            viol = ctypes.c_int(-1)
            rc = quad_lib.call_quad_check_bounds(
                keys.ctypes.data_as(f32_p),
                n_keys,
                dim,
                block_sz,
                mat.ctypes.data_as(f32_p),
                n_rows,
                mode,
                ctypes.byref(viol),
            )
            assert rc == 0
            assert viol.value == 0


def test_mmr_select_matches_oracle_edge_cases(quad_lib):
    rng = np.random.default_rng(7)
    f32_p = ctypes.POINTER(ctypes.c_float)
    i32_p = ctypes.POINTER(ctypes.c_int)
    f64_p = ctypes.POINTER(ctypes.c_double)

    def run_c_mmr(rel, sim, k_sel, lam):
        n = rel.shape[0]
        out_i = np.full(max(1, min(max(k_sel, 0), n)), -1, dtype=np.int32)
        out_s = np.full(max(1, min(max(k_sel, 0), n)), np.nan, dtype=np.float64)
        out_c = ctypes.c_int(-1)
        rel_ptr = rel.ctypes.data_as(f32_p) if n > 0 else f32_p()
        sim_ptr = sim.ctypes.data_as(f32_p) if (sim is not None and sim.size > 0) else f32_p()
        rc = quad_lib.call_mmr_select(
            rel_ptr,
            sim_ptr,
            n,
            k_sel,
            float(lam),
            out_i.ctypes.data_as(i32_p),
            out_s.ctypes.data_as(f64_p),
            ctypes.byref(out_c),
        )
        return rc, out_c.value, out_i[: out_c.value].tolist(), out_s[: out_c.value].tolist()

    # Empty / k=0
    rc, cnt, idxs, _ = run_c_mmr(np.zeros(0, dtype=np.float32), np.zeros((0, 0), dtype=np.float32), 0, 0.5)
    assert rc == 0 and cnt == 0 and idxs == []
    rel5 = np.array([1.0, 2.0, 2.0, 0.5, 1.5], dtype=np.float32)
    sim5 = np.eye(5, dtype=np.float32)
    rc, cnt, idxs, _ = run_c_mmr(rel5, sim5, 0, 0.5)
    assert rc == 0 and cnt == 0 and idxs == []

    # n=1, k=1 and k=3
    rc, cnt, idxs, scs = run_c_mmr(np.array([3.0], dtype=np.float32), None, 3, 0.5)
    assert rc == 0 and cnt == 1 and idxs == [0] and abs(scs[0] - 1.5) < 1e-12

    # Exact ties, k >= n, lambda in {0, 0.3, 0.5, 0.7, 1.0}
    tied_rel = np.array([1.0, 1.0, 1.0, 0.5, 1.0, 0.5], dtype=np.float32)
    tied_sim = np.array(
        [
            [1.0, 0.5, 0.5, 0.1, 0.9, -0.2],
            [0.5, 1.0, 0.5, 0.2, 0.3, 0.1],
            [0.5, 0.5, 1.0, 0.2, 0.3, 0.1],
            [0.1, 0.2, 0.2, 1.0, 0.1, 0.8],
            [0.9, 0.3, 0.3, 0.1, 1.0, 0.0],
            [-0.2, 0.1, 0.1, 0.8, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    for lam in (0.0, 0.3, 0.5, 0.7, 1.0):
        for k_sel in (1, 3, 6, 10):
            rc, cnt, got_i, got_s = run_c_mmr(tied_rel, tied_sim, k_sel, lam)
            ref_i, ref_s = _mmr_oracle(tied_rel, tied_sim, k_sel, lam)
            assert rc == 0 and cnt == len(ref_i)
            assert got_i == ref_i
            assert np.allclose(got_s, ref_s, rtol=0.0, atol=1e-12)

    # Randomized asymmetric + negative similarities
    for _ in range(10):
        n = 25
        rel = rng.standard_normal(n).astype(np.float32)
        sim = rng.uniform(-1.0, 1.0, size=(n, n)).astype(np.float32)
        for lam in (0.0, 0.5, 1.0):
            rc, cnt, got_i, got_s = run_c_mmr(rel, sim, 12, lam)
            ref_i, ref_s = _mmr_oracle(rel, sim, 12, lam)
            assert rc == 0 and cnt == 12 and got_i == ref_i
            assert np.allclose(got_s, ref_s, rtol=0.0, atol=1e-12)

    # Invalid inputs
    assert run_c_mmr(rel5, sim5, 2, -0.1)[0] == -1
    assert run_c_mmr(rel5, sim5, 2, 1.1)[0] == -1
    rel_nan = rel5.copy()
    rel_nan[2] = np.nan
    assert run_c_mmr(rel_nan, sim5, 2, 0.5)[0] == -3


def _load_real_qwen_bf16_experts(n_experts: int = 32, rows: int = 512, cols: int = 896):
    matches = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/model.safetensors"
            )
        )
    )
    if not matches:
        return None
    sf_path = Path(matches[0])
    experts: List[np.ndarray] = []
    with sf_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base_off = 8 + hdr_len
        for layer_idx in range(24):
            key = f"model.layers.{layer_idx}.mlp.gate_proj.weight"
            meta = hdr.get(key)
            if not meta or meta["dtype"] != "BF16":
                continue
            full_rows, full_cols = meta["shape"]
            if full_cols != cols or full_rows < rows:
                continue
            start_off = base_off + meta["data_offsets"][0]
            byte_len = meta["data_offsets"][1] - meta["data_offsets"][0]
            fh.seek(start_off)
            raw = fh.read(byte_len)
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(full_rows, full_cols)
            for sl in range(0, full_rows - rows + 1, rows):
                experts.append(np.ascontiguousarray(arr[sl : sl + rows, :]))
                if len(experts) == n_experts:
                    return experts
    return experts if len(experts) == n_experts else None


def _make_synthetic_bf16_experts(n_experts: int = 32, rows: int = 512, cols: int = 896):
    rng = np.random.default_rng(20261229)
    experts: List[np.ndarray] = []
    for _ in range(n_experts):
        f32 = (rng.standard_normal((rows, cols)) * 0.04).astype(np.float32)
        u32 = f32.view(np.uint32)
        # Round-to-nearest-even FP32 -> BF16 uint16
        lsb = (u32 >> 16) & 1
        bf16 = ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)
        experts.append(np.ascontiguousarray(bf16))
    return experts


def _run_pager_workload(experts: List[np.ndarray], label: str) -> dict:
    rng = np.random.default_rng(20261229)
    store_bp = CompressedExpertStore(codec="zlib_bp", level=6)
    store_raw = CompressedExpertStore(codec="zlib", level=6)
    t0 = time.perf_counter()
    for eid, mat in enumerate(experts):
        store_bp.add(eid, mat)
        store_raw.add(eid, mat)
    pack_s = time.perf_counter() - t0

    budget_experts = 8
    expert_nbytes = experts[0].nbytes
    budget_bytes = budget_experts * expert_nbytes

    hot_pool = list(range(8))
    routes: List[List[int]] = []
    for tok in range(48):
        if tok > 0 and tok % 16 == 0:
            hot_pool = [(e + 4) % len(experts) for e in hot_pool]
        if rng.random() < 0.85:
            picks = rng.choice(hot_pool, size=4, replace=False)
        else:
            picks = rng.choice(len(experts), size=4, replace=False)
        routes.append([int(x) for x in picks])

    bit_exact_ok = 0
    total_fetches = 0
    t_run0 = time.perf_counter()
    with MoEExpertPager(store_bp, budget_bytes=budget_bytes, prefetch_workers=2) as pager:
        for tok, picks in enumerate(routes):
            if tok + 1 < len(routes):
                pager.prefetch(routes[tok + 1])
            for eid in picks:
                arr = pager.get(eid)
                total_fetches += 1
                if arr.tobytes() == experts[eid].tobytes():
                    bit_exact_ok += 1
        pager.wait_prefetch()
        stats = pager.stats()
    run_s = time.perf_counter() - t_run0

    assert bit_exact_ok == total_fetches
    assert stats["peak_resident_bytes"] <= stats["budget_bytes"]
    assert stats["peak_within_budget"] is True
    assert stats["evictions"] > 0
    assert stats["hit_rate"] >= 0.50

    ratio_bp = store_bp.compression_ratio()
    ratio_raw = store_raw.compression_ratio()
    print(
        f"\n[MoEExpertPager:{label}] raw={store_bp.total_raw_bytes()} B "
        f"zlib_bp={store_bp.total_compressed_bytes()} B (ratio={ratio_bp:.4f}) "
        f"zlib_raw={store_raw.total_compressed_bytes()} B (ratio={ratio_raw:.4f}) "
        f"hits={stats['hits']} misses={stats['misses']} waits={stats['prefetch_waits']} "
        f"evict={stats['evictions']} hit_rate={stats['hit_rate']:.4f} "
        f"peak={stats['peak_resident_bytes']}/{stats['budget_bytes']} B "
        f"pack={pack_s:.3f}s run={run_s:.3f}s"
    )
    return stats


def test_moe_expert_pager_roundtrip_budget_and_real_qwen():
    synth = _make_synthetic_bf16_experts()
    _run_pager_workload(synth, "synthetic-bf16")

    real = _load_real_qwen_bf16_experts()
    if real is not None:
        _run_pager_workload(real, "qwen2.5-0.5b-bf16")

    # Guard tests
    store = CompressedExpertStore(codec="zlib_bp", level=1)
    store.add(0, synth[0])
    with pytest.raises(ValueError):
        CompressedExpertStore(codec="lossy_bad")
    with pytest.raises(ValueError):
        MoEExpertPager(store, budget_bytes=0)
    with MoEExpertPager(store, budget_bytes=synth[0].nbytes - 2) as tiny:
        with pytest.raises(MemoryError):
            tiny.get(0)


def test_freivalds_m61_cross_check_csprng_and_tamper():
    # Compile bridge against runtime/xl_runtime.h to verify exact cross-compatibility.
    with tempfile.TemporaryDirectory(prefix="xl_fv_bridge_") as td:
        c_path = Path(td) / "bridge.c"
        so_path = Path(td) / "libbridge.so"
        c_path.write_text(_XL_RUNTIME_FV_BRIDGE, encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-I",
                str(RUNTIME_DIR),
                str(c_path),
                "-lm",
                "-o",
                str(so_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.bridge_bf16_dyadic_to_m61.argtypes = [ctypes.c_uint16]
        lib.bridge_bf16_dyadic_to_m61.restype = ctypes.c_uint64
        lib.bridge_freivalds_bf16_matvec_m61.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
        ]
        lib.bridge_freivalds_bf16_matvec_m61.restype = ctypes.c_int

        # Verify dyadic BF16 embedding matches xl_runtime.h bit-for-bit across special values + sweep
        specials = np.array(
            [
                0x0000,  # +0.0
                0x8000,  # -0.0
                0x0001,  # min subnormal
                0x007F,  # max subnormal
                0x0080,  # min normal
                0x3F80,  # 1.0 -> 1
                0xBF80,  # -1.0 -> M61 - 1
                0x4000,  # 2.0 -> 2
                0x3F00,  # 0.5 -> 2^60
                0x7F7F,  # max finite BF16
                0xFF7F,  # -max finite BF16
                0x7F80,  # +Inf -> 0
                0xFF80,  # -Inf -> 0
                0x7FC0,  # NaN -> 0
            ],
            dtype=np.uint16,
        )
        py_spec = bf16_dyadic_to_m61(specials)
        for bits, py_v in zip(specials, py_spec):
            c_v = lib.bridge_bf16_dyadic_to_m61(int(bits))
            assert int(py_v) == int(c_v), f"mismatch at bits={hex(int(bits))}: {py_v} vs {c_v}"

        assert int(py_spec[5]) == 1
        assert int(py_spec[6]) == M61 - 1
        assert int(py_spec[7]) == 2
        assert int(py_spec[8]) == (1 << 60)

        rng = np.random.default_rng(999)
        rows, cols = 64, 128
        w_bf16 = rng.integers(0, 65536, size=(rows, cols), dtype=np.uint16)
        x_bf16 = rng.integers(0, 65536, size=cols, dtype=np.uint16)
        y_m61 = bf16_matvec_m61(w_bf16, x_bf16)

        # Honest pass (both Python CSPRNG and C runtime bridge)
        assert freivalds_bf16_matvec_m61(w_bf16, x_bf16, y_m61, trials=2, seed=None) is True
        assert freivalds_bf16_matvec_m61(w_bf16, x_bf16, y_m61, trials=2, seed=0) is True
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_ok = lib.bridge_freivalds_bf16_matvec_m61(
            w_bf16.ctypes.data_as(u16_p),
            x_bf16.ctypes.data_as(u16_p),
            y_m61.ctypes.data_as(u64_p),
            rows,
            cols,
            123456789,
        )
        assert c_ok == 1

        # 1-bit tamper in y_m61 MUST be caught
        y_bad = y_m61.copy()
        y_bad[rows // 2] ^= np.uint64(1)
        assert freivalds_bf16_matvec_m61(w_bf16, x_bf16, y_bad, trials=2, seed=None) is False
        assert (
            lib.bridge_freivalds_bf16_matvec_m61(
                w_bf16.ctypes.data_as(u16_p),
                x_bf16.ctypes.data_as(u16_p),
                y_bad.ctypes.data_as(u64_p),
                rows,
                cols,
                123456789,
            )
            == 0
        )

        # 1-bit tamper in finite BF16 expert weight W_bf16 MUST be caught
        w_finite = np.full((rows, cols), 0x3F80, dtype=np.uint16)
        x_finite = np.full(cols, 0x3F80, dtype=np.uint16)
        y_finite = bf16_matvec_m61(w_finite, x_finite)
        w_bad = w_finite.copy()
        w_bad[7, 13] ^= np.uint16(1)
        assert freivalds_bf16_matvec_m61(w_bad, x_finite, y_finite, trials=2, seed=None) is False

        # 1-bit tamper in x_bf16 MUST be caught
        x_bad = x_finite.copy()
        x_bad[19] ^= np.uint16(1)
        assert freivalds_bf16_matvec_m61(w_finite, x_bad, y_finite, trials=2, seed=None) is False

        # CSPRNG probe sanity: distinct across calls and uniform over F_{2^61-1} (not {0,1})
        p1 = _sample_m61_probe(16, None)
        p2 = _sample_m61_probe(16, 0)
        assert not np.array_equal(p1, p2)
        assert int(np.max(p1)) > (1 << 40)
        assert int(np.max(p2)) > (1 << 40)
