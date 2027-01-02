/*
 * runtime/xl_quad_mmr.h — General-Rank Quadratic Dinkelbach (DISK_SVD) & Exact MMR
 *
 * MIT License
 * Copyright (c) 2026 Romain Abdel-Aal (bahira)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * Clean-room pure C99/C11 header-only library (libc + libm only).
 * Zero SIMD/AVX-512 assumptions; macro-hygiene safe (xl_qm_ prefix, no
 * single-letter identifiers).
 *
 * Provides:
 *   1. xl_qm_matr_sigma_max: spectral norm via scaled symmetric Jacobi SVD on
 *      the r x r Gram matrix G = M M^T (exact + Gershgorin upper-bound guard;
 *      stack for r <= 32, heap for r <= 128, Frobenius fallback for r > 128).
 *   2. xl_qm_quad_index (build/free), xl_qm_quad_block_penalty_lb,
 *      xl_qm_quad_dinkelbach_bb: exact branch-and-bound maximizer of
 *        (<q_num, k_idx> + c_num) / (sum_m ||M_m k_idx||_2^2 + c_den)
 *      with c_den > 0 and FP32 rounding slack (1.0f + 1e-5f, 1e-5f).
 *   3. xl_qm_mmr_select: exact Carbonell-Goldstein MMR diversity selector with
 *      parameter lambda in [0, 1] and deterministic lowest-index tie-breaking.
 *   4. xl_qm_quad_mmr_topk: zero-rebuild k-step fractional quadratic MMR over
 *      xl_qm_quad_index_t.
 */
#ifndef XL_QUAD_MMR_H
#define XL_QUAD_MMR_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FP32 rounding slack constants (per xpv4-qubo-verify a56ff8e). */
#define XL_QM_F32_REL_MULT (1.0f + 1e-5f)
#define XL_QM_F32_REL_SLACK (1e-5f)
#define XL_QM_F32_ABS_SLACK (1e-5f)

#define XL_QM_JACOBI_STACK_MAX 32
#define XL_QM_JACOBI_HEAP_MAX 128
#define XL_QM_JACOBI_MAX_SWEEPS 64

typedef enum {
    XL_QM_LB_SEP_BALL = 0, /* sum_j max(0, |<m_j, mu>| - ||m_j||_2 * R)^2 */
    XL_QM_LB_DISK_SVD = 1, /* max(0, ||M mu||_2 - sigma_max(M) * R)^2 */
    XL_QM_LB_COMBINED = 2  /* max(DISK_SVD, sum_j box_abs_lb(m_j)^2) */
} xl_qm_lb_mode_t;

typedef struct {
    int n_rows;
    const float *rows; /* [n_rows * dim], row-major */
} xl_qm_quad_term_t;

typedef struct {
    int n_keys;
    int dim;
    int block_sz;
    int n_blocks;
    float *keys;     /* [n_keys * dim], owned copy */
    float *blk_lo;   /* [n_blocks * dim] */
    float *blk_hi;   /* [n_blocks * dim] */
    float *blk_mu;   /* [n_blocks * dim] */
    double *blk_rad; /* [n_blocks], outward-rounded max ||k - mu||_2 */
} xl_qm_quad_index_t;

typedef struct {
    int best_idx;
    double best_ratio;
    double best_num;
    double best_den;
    int iters;
    uint64_t blocks_opened;
    uint64_t blocks_total;
    int converged;
} xl_qm_quad_result_t;

typedef struct {
    int blk_idx;
    double ub_val;
} xl_qm_block_ord_t;

static inline int xl_qm_mul_overflow_sz(size_t lhs, size_t rhs, size_t *out_prod) {
    if (lhs != 0 && rhs > SIZE_MAX / lhs) {
        return 1;
    }
    *out_prod = lhs * rhs;
    return 0;
}

static inline int xl_qm_cmp_ord_desc(const void *ptr_a, const void *ptr_b) {
    const xl_qm_block_ord_t *ord_a = (const xl_qm_block_ord_t *)ptr_a;
    const xl_qm_block_ord_t *ord_b = (const xl_qm_block_ord_t *)ptr_b;
    int nan_a = isnan(ord_a->ub_val);
    int nan_b = isnan(ord_b->ub_val);
    if (nan_a != nan_b) return nan_a ? 1 : -1;
    if (!nan_a) {
        if (ord_a->ub_val > ord_b->ub_val) return -1;
        if (ord_a->ub_val < ord_b->ub_val) return 1;
    }
    if (ord_a->blk_idx < ord_b->blk_idx) return -1;
    if (ord_a->blk_idx > ord_b->blk_idx) return 1;
    return 0;
}

static inline double xl_qm_up_signsafe(double val, double eta_rel, double delta_abs) {
    return val + eta_rel * fabs(val) + delta_abs;
}

static inline double xl_qm_down_signsafe(double val, double eta_rel, double delta_abs) {
    return val - eta_rel * fabs(val) - delta_abs;
}

static inline double xl_qm_box_dot_ub(
    const float *query,
    const float *blk_lo,
    const float *blk_hi,
    int dim
) {
    double acc = 0.0;
    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
        double prod_lo = (double)query[dim_idx] * (double)blk_lo[dim_idx];
        double prod_hi = (double)query[dim_idx] * (double)blk_hi[dim_idx];
        acc += (prod_lo > prod_hi) ? prod_lo : prod_hi;
    }
    return acc;
}

static inline double xl_qm_box_abs_lb(
    const float *query,
    const float *blk_lo,
    const float *blk_hi,
    int dim
) {
    double sum_lo = 0.0;
    double sum_hi = 0.0;
    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
        double prod_lo = (double)query[dim_idx] * (double)blk_lo[dim_idx];
        double prod_hi = (double)query[dim_idx] * (double)blk_hi[dim_idx];
        sum_lo += (prod_lo < prod_hi) ? prod_lo : prod_hi;
        sum_hi += (prod_lo > prod_hi) ? prod_lo : prod_hi;
    }
    if (sum_lo > 0.0) return sum_lo;
    if (sum_hi < 0.0) return -sum_hi;
    return 0.0;
}

/* Sound upper bound on sigma_max(mat_rows) for an [n_rows x dim] row-major matrix.
 * Uses scaled symmetric Jacobi rotations on the Gram matrix G = M M^T followed by
 * a Gershgorin upper bound so the result remains valid even if sweeps saturate.
 * Handles n_rows == 0, 1, 2, rank-deficient, tiny/large scales, and NaN/Inf.
 * Returns NAN if any entry is NaN, INFINITY if any entry is Inf (and no NaN). */
static inline double xl_qm_matr_sigma_max(const float *mat_rows, int n_rows, int dim) {
    if (!mat_rows || n_rows <= 0 || dim <= 0) {
        return 0.0;
    }
    size_t total_elems = 0;
    if (xl_qm_mul_overflow_sz((size_t)n_rows, (size_t)dim, &total_elems)) {
        return INFINITY;
    }

    int has_nan = 0;
    int has_inf = 0;
    double max_abs = 0.0;
    for (size_t elem_idx = 0; elem_idx < total_elems; ++elem_idx) {
        double val = (double)mat_rows[elem_idx];
        if (isnan(val)) {
            has_nan = 1;
            break;
        }
        if (isinf(val)) {
            has_inf = 1;
        } else {
            double aval = fabs(val);
            if (aval > max_abs) max_abs = aval;
        }
    }
    if (has_nan) return NAN;
    if (has_inf) return INFINITY;
    if (max_abs == 0.0) return 0.0;

    double inv_scale = 1.0 / max_abs;

    if (n_rows == 1) {
        double sum_sq = 0.0;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            double scaled = (double)mat_rows[dim_idx] * inv_scale;
            sum_sq += scaled * scaled;
        }
        double norm_scaled = sqrt(sum_sq);
        return max_abs * xl_qm_up_signsafe(norm_scaled, 1e-12, 1e-14);
    }

    if (n_rows == 2) {
        const float *row0 = mat_rows;
        const float *row1 = mat_rows + (size_t)dim;
        double gram00 = 0.0;
        double gram01 = 0.0;
        double gram11 = 0.0;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            double val0 = (double)row0[dim_idx] * inv_scale;
            double val1 = (double)row1[dim_idx] * inv_scale;
            gram00 += val0 * val0;
            gram01 += val0 * val1;
            gram11 += val1 * val1;
        }
        double lam_max = 0.5 * (gram00 + gram11 + hypot(gram00 - gram11, 2.0 * gram01));
        double norm_scaled = (lam_max > 0.0) ? sqrt(lam_max) : 0.0;
        return max_abs * xl_qm_up_signsafe(norm_scaled, 1e-12, 1e-14);
    }

    double frob_sq = 0.0;
    if (n_rows > XL_QM_JACOBI_HEAP_MAX) {
        for (size_t elem_idx = 0; elem_idx < total_elems; ++elem_idx) {
            double scaled = (double)mat_rows[elem_idx] * inv_scale;
            frob_sq += scaled * scaled;
        }
        return max_abs * xl_qm_up_signsafe(sqrt(frob_sq), 1e-12, 1e-14);
    }

    double gram_stack[XL_QM_JACOBI_STACK_MAX * XL_QM_JACOBI_STACK_MAX];
    double *gram = gram_stack;
    double *gram_heap = NULL;
    if (n_rows > XL_QM_JACOBI_STACK_MAX) {
        size_t gram_elems = 0;
        if (xl_qm_mul_overflow_sz((size_t)n_rows, (size_t)n_rows, &gram_elems)) {
            return INFINITY;
        }
        gram_heap = (double *)malloc(gram_elems * sizeof(double));
        if (!gram_heap) {
            for (size_t elem_idx = 0; elem_idx < total_elems; ++elem_idx) {
                double scaled = (double)mat_rows[elem_idx] * inv_scale;
                frob_sq += scaled * scaled;
            }
            return max_abs * xl_qm_up_signsafe(sqrt(frob_sq), 1e-12, 1e-14);
        }
        gram = gram_heap;
    }

    size_t nr_sz = (size_t)n_rows;
    double trace_sum = 0.0;
    for (int row_i = 0; row_i < n_rows; ++row_i) {
        const float *ptr_i = mat_rows + (size_t)row_i * (size_t)dim;
        for (int row_j = row_i; row_j < n_rows; ++row_j) {
            const float *ptr_j = mat_rows + (size_t)row_j * (size_t)dim;
            double acc = 0.0;
            for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                double vi = (double)ptr_i[dim_idx] * inv_scale;
                double vj = (double)ptr_j[dim_idx] * inv_scale;
                acc += vi * vj;
            }
            gram[(size_t)row_i * nr_sz + (size_t)row_j] = acc;
            gram[(size_t)row_j * nr_sz + (size_t)row_i] = acc;
        }
        trace_sum += gram[(size_t)row_i * nr_sz + (size_t)row_i];
    }

    double off_tol = 1e-14 * ((trace_sum > 1.0) ? trace_sum : 1.0);
    double pair_tol = 1e-16 * ((trace_sum > 1.0) ? trace_sum : 1.0);
    for (int sweep = 0; sweep < XL_QM_JACOBI_MAX_SWEEPS; ++sweep) {
        double max_off = 0.0;
        for (int piv_p = 0; piv_p < n_rows; ++piv_p) {
            for (int piv_q = piv_p + 1; piv_q < n_rows; ++piv_q) {
                double apq = gram[(size_t)piv_p * nr_sz + (size_t)piv_q];
                double aval = fabs(apq);
                if (aval > max_off) max_off = aval;
                if (aval <= pair_tol) continue;

                double app = gram[(size_t)piv_p * nr_sz + (size_t)piv_p];
                double aqq = gram[(size_t)piv_q * nr_sz + (size_t)piv_q];
                double tau = (aqq - app) / (2.0 * apq);
                double hyp = hypot(1.0, tau);
                double tan_val = (tau >= 0.0) ? (1.0 / (tau + hyp)) : (-1.0 / (-tau + hyp));
                double cos_val = 1.0 / hypot(1.0, tan_val);
                double sin_val = tan_val * cos_val;

                for (int row_k = 0; row_k < n_rows; ++row_k) {
                    if (row_k == piv_p || row_k == piv_q) continue;
                    double gkp = gram[(size_t)row_k * nr_sz + (size_t)piv_p];
                    double gkq = gram[(size_t)row_k * nr_sz + (size_t)piv_q];
                    double new_p = cos_val * gkp - sin_val * gkq;
                    double new_q = sin_val * gkp + cos_val * gkq;
                    gram[(size_t)row_k * nr_sz + (size_t)piv_p] = new_p;
                    gram[(size_t)piv_p * nr_sz + (size_t)row_k] = new_p;
                    gram[(size_t)row_k * nr_sz + (size_t)piv_q] = new_q;
                    gram[(size_t)piv_q * nr_sz + (size_t)row_k] = new_q;
                }
                gram[(size_t)piv_p * nr_sz + (size_t)piv_p] =
                    cos_val * cos_val * app - 2.0 * sin_val * cos_val * apq + sin_val * sin_val * aqq;
                gram[(size_t)piv_q * nr_sz + (size_t)piv_q] =
                    sin_val * sin_val * app + 2.0 * sin_val * cos_val * apq + cos_val * cos_val * aqq;
                gram[(size_t)piv_p * nr_sz + (size_t)piv_q] = 0.0;
                gram[(size_t)piv_q * nr_sz + (size_t)piv_p] = 0.0;
            }
        }
        if (max_off <= off_tol) break;
    }

    /* Gershgorin circle upper bound guarantees soundness even if Jacobi hits sweep cap. */
    double max_ev = 0.0;
    for (int row_i = 0; row_i < n_rows; ++row_i) {
        double rad_i = 0.0;
        for (int row_j = 0; row_j < n_rows; ++row_j) {
            if (row_j != row_i) {
                rad_i += fabs(gram[(size_t)row_i * nr_sz + (size_t)row_j]);
            }
        }
        double bound_i = gram[(size_t)row_i * nr_sz + (size_t)row_i] + rad_i;
        if (bound_i > max_ev) max_ev = bound_i;
    }

    free(gram_heap);
    if (max_ev <= 0.0) return 0.0;
    double norm_scaled = sqrt(max_ev);
    /* Allow for FP64 accumulation error across dim and sweeps (~1e-11 relative). */
    double rel_pad = 1e-11 * (double)n_rows;
    if (rel_pad < 1e-11) rel_pad = 1e-11;
    return max_abs * xl_qm_up_signsafe(norm_scaled, rel_pad, 1e-14);
}

static inline void xl_qm_quad_index_free(xl_qm_quad_index_t *idx) {
    if (!idx) return;
    free(idx->keys);
    free(idx->blk_lo);
    free(idx->blk_hi);
    free(idx->blk_mu);
    free(idx->blk_rad);
    memset(idx, 0, sizeof(*idx));
}

/* Returns 0 on success, -1 on invalid args / OOM, -3 on non-finite key input. */
static inline int xl_qm_quad_index_build(
    xl_qm_quad_index_t *idx,
    const float *keys,
    int n_keys,
    int dim,
    int block_sz
) {
    if (!idx || !keys || n_keys <= 0 || dim <= 0 || block_sz <= 0) {
        return -1;
    }
    memset(idx, 0, sizeof(*idx));

    size_t key_elems = 0;
    size_t key_bytes = 0;
    if (xl_qm_mul_overflow_sz((size_t)n_keys, (size_t)dim, &key_elems) ||
        xl_qm_mul_overflow_sz(key_elems, sizeof(float), &key_bytes)) {
        return -1;
    }
    for (size_t elem_idx = 0; elem_idx < key_elems; ++elem_idx) {
        if (!isfinite(keys[elem_idx])) return -3;
    }

    int n_blocks = (n_keys - 1) / block_sz + 1;
    size_t blk_elems = 0;
    size_t blk_bytes = 0;
    size_t rad_bytes = 0;
    if (xl_qm_mul_overflow_sz((size_t)n_blocks, (size_t)dim, &blk_elems) ||
        xl_qm_mul_overflow_sz(blk_elems, sizeof(float), &blk_bytes) ||
        xl_qm_mul_overflow_sz((size_t)n_blocks, sizeof(double), &rad_bytes)) {
        return -1;
    }

    idx->n_keys = n_keys;
    idx->dim = dim;
    idx->block_sz = block_sz;
    idx->n_blocks = n_blocks;
    idx->keys = (float *)malloc(key_bytes);
    idx->blk_lo = (float *)malloc(blk_bytes);
    idx->blk_hi = (float *)malloc(blk_bytes);
    idx->blk_mu = (float *)malloc(blk_bytes);
    idx->blk_rad = (double *)malloc(rad_bytes);
    if (!idx->keys || !idx->blk_lo || !idx->blk_hi || !idx->blk_mu || !idx->blk_rad) {
        xl_qm_quad_index_free(idx);
        return -1;
    }

    memcpy(idx->keys, keys, key_bytes);
    double *mu_acc = (double *)malloc((size_t)dim * sizeof(double));
    if (!mu_acc) {
        xl_qm_quad_index_free(idx);
        return -1;
    }

    for (int blk_idx = 0; blk_idx < n_blocks; ++blk_idx) {
        int start_idx = blk_idx * block_sz;
        int end_idx = start_idx + block_sz;
        if (end_idx > n_keys) end_idx = n_keys;
        int count = end_idx - start_idx;

        float *blk_lo = idx->blk_lo + (size_t)blk_idx * (size_t)dim;
        float *blk_hi = idx->blk_hi + (size_t)blk_idx * (size_t)dim;
        float *blk_mu = idx->blk_mu + (size_t)blk_idx * (size_t)dim;

        const float *first = keys + (size_t)start_idx * (size_t)dim;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            blk_lo[dim_idx] = first[dim_idx];
            blk_hi[dim_idx] = first[dim_idx];
            mu_acc[dim_idx] = 0.0;
        }
        for (int row_idx = start_idx; row_idx < end_idx; ++row_idx) {
            const float *key_row = keys + (size_t)row_idx * (size_t)dim;
            for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                if (key_row[dim_idx] < blk_lo[dim_idx]) blk_lo[dim_idx] = key_row[dim_idx];
                if (key_row[dim_idx] > blk_hi[dim_idx]) blk_hi[dim_idx] = key_row[dim_idx];
                mu_acc[dim_idx] += (double)key_row[dim_idx];
            }
        }
        double inv_count = 1.0 / (double)count;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            blk_mu[dim_idx] = (float)(mu_acc[dim_idx] * inv_count);
        }
        double max_rad_sq = 0.0;
        for (int row_idx = start_idx; row_idx < end_idx; ++row_idx) {
            const float *key_row = keys + (size_t)row_idx * (size_t)dim;
            double rad_sq = 0.0;
            for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                double diff = (double)key_row[dim_idx] - (double)blk_mu[dim_idx];
                rad_sq += diff * diff;
            }
            if (rad_sq > max_rad_sq) max_rad_sq = rad_sq;
        }
        double raw_rad = sqrt(max_rad_sq);
        /* Outward rounding with FP32 relative slack so ball encloses every key safely. */
        idx->blk_rad[blk_idx] = raw_rad * (double)XL_QM_F32_REL_MULT + 1e-12;
    }

    free(mu_acc);
    return 0;
}

/* Sound lower bound on sum_m ||M_m k||_2^2 for every k in block blk_idx.
 * Incorporates FP32 rounding slack (1.0f + 1e-5f, 1e-5f) so bounds cannot fail
 * from rounding even on ill-conditioned terms. */
static inline double xl_qm_quad_block_penalty_lb(
    const xl_qm_quad_index_t *idx,
    int blk_idx,
    int n_terms,
    const xl_qm_quad_term_t *terms,
    const double *row_norms,
    const double *smax,
    xl_qm_lb_mode_t mode
) {
    if (!idx || !idx->blk_lo || !idx->blk_hi || !idx->blk_mu || !idx->blk_rad ||
        blk_idx < 0 || blk_idx >= idx->n_blocks || n_terms < 0 ||
        (n_terms > 0 && (!terms || !row_norms || !smax))) {
        return 0.0;
    }

    const int dim = idx->dim;
    const float *blk_lo = idx->blk_lo + (size_t)blk_idx * (size_t)dim;
    const float *blk_hi = idx->blk_hi + (size_t)blk_idx * (size_t)dim;
    const float *blk_mu = idx->blk_mu + (size_t)blk_idx * (size_t)dim;
    const double rad = idx->blk_rad[blk_idx];
    const double rel_slack = (double)XL_QM_F32_REL_SLACK;
    const double rel_mult = (double)XL_QM_F32_REL_MULT;
    const double abs_slack = (double)XL_QM_F32_ABS_SLACK;

    double pen_lb = 0.0;
    size_t row_off = 0;
    for (int term_idx = 0; term_idx < n_terms; ++term_idx) {
        int n_rows = terms[term_idx].n_rows;
        const float *mat_rows = terms[term_idx].rows;
        double lb_term = 0.0;
        if (n_rows > 0 && mat_rows) {
            if (mode == XL_QM_LB_SEP_BALL) {
                for (int row_j = 0; row_j < n_rows; ++row_j) {
                    const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
                    double dot = 0.0;
                    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                        dot += (double)row_ptr[dim_idx] * (double)blk_mu[dim_idx];
                    }
                    double ad = fabs(dot);
                    double lb_j = ad * (1.0 - rel_slack) - row_norms[row_off + (size_t)row_j] * rad * rel_mult - abs_slack;
                    if (lb_j > 0.0) {
                        lb_term += lb_j * lb_j;
                    }
                }
            } else {
                double norm_mu_sq = 0.0;
                for (int row_j = 0; row_j < n_rows; ++row_j) {
                    const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
                    double dot = 0.0;
                    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                        dot += (double)row_ptr[dim_idx] * (double)blk_mu[dim_idx];
                    }
                    norm_mu_sq += dot * dot;
                }
                double ld = sqrt(norm_mu_sq) * (1.0 - rel_slack) - smax[term_idx] * rad * rel_mult - abs_slack;
                if (ld > 0.0) {
                    lb_term = ld * ld;
                }
                if (mode == XL_QM_LB_COMBINED) {
                    double box_sq = 0.0;
                    for (int row_j = 0; row_j < n_rows; ++row_j) {
                        const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
                        double box_lb = xl_qm_box_abs_lb(row_ptr, blk_lo, blk_hi, dim);
                        double box_safe = box_lb * (1.0 - rel_slack) - abs_slack;
                        if (box_safe > 0.0) {
                            box_sq += box_safe * box_safe;
                        }
                    }
                    if (box_sq > lb_term) {
                        lb_term = box_sq;
                    }
                }
            }
            row_off += (size_t)n_rows;
        }
        if (lb_term > 0.0) {
            double safe_term = xl_qm_down_signsafe(lb_term, 1e-11, 0.0);
            if (safe_term > 0.0) {
                pen_lb += safe_term;
            }
        }
    }
    return pen_lb;
}

/* Exact branch-and-bound quadratic Dinkelbach solver with optional exclusion mask:
 *   argmax_{t in [0, n_keys), !excluded[t]}
 *     (<q_num, k_t> + c_num) / (sum_m ||M_m k_t||_2^2 + c_den)
 *
 * Returns:
 *    0 on success
 *   -1 on invalid arguments, allocation failure, or all keys excluded
 *   -2 if c_den <= 0.0
 *   -3 if any input value is NaN/Inf
 */
static inline int xl_qm_quad_dinkelbach_bb_ex(
    const xl_qm_quad_index_t *idx,
    const float *q_num,
    double c_num,
    int n_terms,
    const xl_qm_quad_term_t *terms,
    double c_den,
    xl_qm_lb_mode_t mode,
    int max_iters,
    const unsigned char *excluded,
    xl_qm_quad_result_t *out_res
) {
    if (!idx || !idx->keys || !idx->blk_lo || !idx->blk_hi || !idx->blk_mu || !idx->blk_rad ||
        !q_num || !out_res || idx->n_keys <= 0 || idx->dim <= 0 || idx->n_blocks <= 0 ||
        idx->block_sz <= 0 || n_terms < 0 || max_iters <= 0) {
        return -1;
    }
    if (mode != XL_QM_LB_SEP_BALL && mode != XL_QM_LB_DISK_SVD && mode != XL_QM_LB_COMBINED) {
        return -1;
    }
    if (n_terms > 0 && !terms) return -1;
    if (!isfinite(c_num) || !isfinite(c_den)) return -3;
    if (!(c_den >= DBL_MIN)) return -2;

    const int n_keys = idx->n_keys;
    const int dim = idx->dim;
    const int n_blocks = idx->n_blocks;
    const int block_sz = idx->block_sz;

    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
        if (!isfinite(q_num[dim_idx])) return -3;
    }

    size_t total_rows = 0;
    for (int term_idx = 0; term_idx < n_terms; ++term_idx) {
        int nr = terms[term_idx].n_rows;
        if (nr < 0 || (nr > 0 && !terms[term_idx].rows)) return -1;
        size_t nr_elems = 0;
        if (xl_qm_mul_overflow_sz((size_t)nr, (size_t)dim, &nr_elems)) return -1;
        for (size_t elem_idx = 0; elem_idx < nr_elems; ++elem_idx) {
            if (!isfinite(terms[term_idx].rows[elem_idx])) return -3;
        }
        if ((size_t)nr > SIZE_MAX - total_rows) return -1;
        total_rows += (size_t)nr;
    }

    memset(out_res, 0, sizeof(*out_res));

    double *row_norms = total_rows ? (double *)calloc(total_rows, sizeof(double)) : NULL;
    double *smax = n_terms ? (double *)calloc((size_t)n_terms, sizeof(double)) : NULL;
    double *ub_num = (double *)malloc((size_t)n_blocks * sizeof(double));
    double *pen_lb = (double *)malloc((size_t)n_blocks * sizeof(double));
    xl_qm_block_ord_t *ord = (xl_qm_block_ord_t *)malloc((size_t)n_blocks * sizeof(xl_qm_block_ord_t));
    if ((total_rows && !row_norms) || (n_terms && !smax) || !ub_num || !pen_lb || !ord) {
        free(row_norms);
        free(smax);
        free(ub_num);
        free(pen_lb);
        free(ord);
        return -1;
    }

    size_t row_off = 0;
    for (int term_idx = 0; term_idx < n_terms; ++term_idx) {
        int nr = terms[term_idx].n_rows;
        const float *mat_rows = terms[term_idx].rows;
        for (int row_j = 0; row_j < nr; ++row_j) {
            const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
            double sum_sq = 0.0;
            for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                double val = (double)row_ptr[dim_idx];
                sum_sq += val * val;
            }
            row_norms[row_off++] = xl_qm_up_signsafe(sqrt(sum_sq), 1e-12, 1e-14);
        }
        if (nr > 0) {
            smax[term_idx] = xl_qm_matr_sigma_max(mat_rows, nr, dim);
            if (!isfinite(smax[term_idx])) {
                free(row_norms);
                free(smax);
                free(ub_num);
                free(pen_lb);
                free(ord);
                return -3;
            }
        } else {
            smax[term_idx] = 0.0;
        }
    }

    double norm_q_sq = 0.0;
    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
        double val = (double)q_num[dim_idx];
        norm_q_sq += val * val;
    }
    double norm_q = sqrt(norm_q_sq);

    int warm_blk = -1;
    double best_dot_mu = -DBL_MAX;
    const double rel_slack = (double)XL_QM_F32_REL_SLACK;
    const double abs_slack = (double)XL_QM_F32_ABS_SLACK;

    for (int blk_idx = 0; blk_idx < n_blocks; ++blk_idx) {
        const float *blk_lo = idx->blk_lo + (size_t)blk_idx * (size_t)dim;
        const float *blk_hi = idx->blk_hi + (size_t)blk_idx * (size_t)dim;
        const float *blk_mu = idx->blk_mu + (size_t)blk_idx * (size_t)dim;
        double rad = idx->blk_rad[blk_idx];

        double dot_mu = 0.0;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            dot_mu += (double)q_num[dim_idx] * (double)blk_mu[dim_idx];
        }
        int blk_has_valid = 1;
        if (excluded) {
            int s0 = blk_idx * block_sz;
            int e0 = s0 + block_sz;
            if (e0 > n_keys) e0 = n_keys;
            blk_has_valid = 0;
            for (int k_i = s0; k_i < e0; ++k_i) {
                if (!excluded[k_i]) {
                    blk_has_valid = 1;
                    break;
                }
            }
        }
        if (blk_has_valid && dot_mu > best_dot_mu) {
            best_dot_mu = dot_mu;
            warm_blk = blk_idx;
        }
        double ub_ball = dot_mu + norm_q * rad;
        double ub_box = xl_qm_box_dot_ub(q_num, blk_lo, blk_hi, dim);
        double ub_tight = (ub_box < ub_ball) ? ub_box : ub_ball;
        ub_num[blk_idx] = xl_qm_up_signsafe(ub_tight, rel_slack, abs_slack) + c_num;
        pen_lb[blk_idx] = xl_qm_quad_block_penalty_lb(
            idx, blk_idx, n_terms, terms, row_norms, smax, mode) + c_den;
        if (!isfinite(ub_num[blk_idx]) || !isfinite(pen_lb[blk_idx])) {
            free(row_norms);
            free(smax);
            free(ub_num);
            free(pen_lb);
            free(ord);
            return -3;
        }
    }

    if (warm_blk < 0) {
        free(row_norms);
        free(smax);
        free(ub_num);
        free(pen_lb);
        free(ord);
        return -1;
    }

    int init_idx = -1;
    {
        int s0 = warm_blk * block_sz;
        int e0 = s0 + block_sz;
        if (e0 > n_keys) e0 = n_keys;
        for (int k_i = s0; k_i < e0; ++k_i) {
            if (!excluded || !excluded[k_i]) {
                init_idx = k_i;
                break;
            }
        }
    }
    if (init_idx < 0) {
        free(row_norms);
        free(smax);
        free(ub_num);
        free(pen_lb);
        free(ord);
        return -1;
    }

    const float *init_key = idx->keys + (size_t)init_idx * (size_t)dim;
    double init_num = c_num;
    double init_den = c_den;
    for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
        init_num += (double)q_num[dim_idx] * (double)init_key[dim_idx];
    }
    for (int term_idx = 0; term_idx < n_terms; ++term_idx) {
        int nr = terms[term_idx].n_rows;
        const float *mat_rows = terms[term_idx].rows;
        for (int row_j = 0; row_j < nr; ++row_j) {
            const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
            double dot = 0.0;
            for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                dot += (double)row_ptr[dim_idx] * (double)init_key[dim_idx];
            }
            init_den += dot * dot;
        }
    }
    if (!isfinite(init_num) || !isfinite(init_den) || !(init_den >= DBL_MIN)) {
        free(row_norms);
        free(smax);
        free(ub_num);
        free(pen_lb);
        free(ord);
        return -3;
    }

    double lam = init_num / init_den;
    if (!isfinite(lam)) {
        free(row_norms);
        free(smax);
        free(ub_num);
        free(pen_lb);
        free(ord);
        return -3;
    }
    double max_abs_num = fabs(c_num);
    if (fabs(init_num) > max_abs_num) max_abs_num = fabs(init_num);
    int best_idx = init_idx;
    double best_num = init_num;
    double best_den = init_den;
    double best_ratio = lam;
    uint64_t opened = 0;
    int iter = 0;
    int converged = 0;

    for (iter = 0; iter < max_iters; ++iter) {
        for (int blk_idx = 0; blk_idx < n_blocks; ++blk_idx) {
            ord[blk_idx].blk_idx = blk_idx;
            /* Disable pruning safely when lam < 0 because -lam * pen_lb becomes positive. */
            if (lam >= 0.0) {
                double raw_ub = ub_num[blk_idx] - lam * pen_lb[blk_idx];
                double safe_ub = xl_qm_up_signsafe(raw_ub, rel_slack, abs_slack);
                if (!isfinite(raw_ub) || !isfinite(safe_ub)) {
                    free(row_norms);
                    free(smax);
                    free(ub_num);
                    free(pen_lb);
                    free(ord);
                    return -3;
                }
                ord[blk_idx].ub_val = safe_ub;
            } else {
                ord[blk_idx].ub_val = DBL_MAX;
            }
        }
        qsort(ord, (size_t)n_blocks, sizeof(xl_qm_block_ord_t), xl_qm_cmp_ord_desc);

        int found_valid = 0;
        double best_sc = -DBL_MAX;
        int iter_idx = best_idx;
        double iter_num = best_num;
        double iter_den = best_den;

        for (int ord_i = 0; ord_i < n_blocks; ++ord_i) {
            if (found_valid && lam >= 0.0 && ord[ord_i].ub_val < best_sc) {
                break;
            }
            int blk_idx = ord[ord_i].blk_idx;
            opened++;
            int start_idx = blk_idx * block_sz;
            int end_idx = start_idx + block_sz;
            if (end_idx > n_keys) end_idx = n_keys;

            for (int key_idx = start_idx; key_idx < end_idx; ++key_idx) {
                if (excluded && excluded[key_idx]) continue;
                const float *key_row = idx->keys + (size_t)key_idx * (size_t)dim;
                double num = c_num;
                for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                    num += (double)q_num[dim_idx] * (double)key_row[dim_idx];
                }
                double den = c_den;
                for (int term_idx = 0; term_idx < n_terms; ++term_idx) {
                    int nr = terms[term_idx].n_rows;
                    const float *mat_rows = terms[term_idx].rows;
                    for (int row_j = 0; row_j < nr; ++row_j) {
                        const float *row_ptr = mat_rows + (size_t)row_j * (size_t)dim;
                        double dot = 0.0;
                        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
                            dot += (double)row_ptr[dim_idx] * (double)key_row[dim_idx];
                        }
                        den += dot * dot;
                    }
                }
                double score = num - lam * den;
                if (!isfinite(num) || !isfinite(den) || !(den >= DBL_MIN) || !isfinite(score)) {
                    free(row_norms);
                    free(smax);
                    free(ub_num);
                    free(pen_lb);
                    free(ord);
                    return -3;
                }
                if (fabs(num) > max_abs_num) max_abs_num = fabs(num);
                if (!found_valid || score > best_sc || (score == best_sc && key_idx < iter_idx)) {
                    found_valid = 1;
                    best_sc = score;
                    iter_idx = key_idx;
                    iter_num = num;
                    iter_den = den;
                }
            }
        }

        double next_lam = iter_num / iter_den;
        if (!isfinite(next_lam)) {
            free(row_norms);
            free(smax);
            free(ub_num);
            free(pen_lb);
            free(ord);
            return -3;
        }
        if (next_lam > best_ratio || (next_lam == best_ratio && iter_idx < best_idx)) {
            best_ratio = next_lam;
            best_idx = iter_idx;
            best_num = iter_num;
            best_den = iter_den;
        }
        double num_scale = DBL_MIN;
        if (c_den >= 1.0) {
            num_scale = max_abs_num / c_den;
        } else if (max_abs_num <= DBL_MAX * c_den) {
            num_scale = max_abs_num / c_den;
        } else {
            num_scale = DBL_MAX;
        }
        double tol_scale = fabs(lam);
        if (num_scale > tol_scale) tol_scale = num_scale;
        if (DBL_MIN > tol_scale) tol_scale = DBL_MIN;
        double tol = 1e-12 * tol_scale;
        if (!isfinite(tol)) tol = 0.0;
        if (next_lam <= lam + tol) {
            converged = 1;
            iter++;
            break;
        }
        lam = next_lam;
    }

    out_res->best_idx = best_idx;
    out_res->best_ratio = best_ratio;
    out_res->best_num = best_num;
    out_res->best_den = best_den;
    out_res->iters = iter;
    out_res->blocks_opened = opened;
    out_res->blocks_total = (uint64_t)n_blocks * (uint64_t)iter;
    out_res->converged = converged;

    free(row_norms);
    free(smax);
    free(ub_num);
    free(pen_lb);
    free(ord);
    return 0;
}

/* API-compatible wrapper without exclusion mask. */
static inline int xl_qm_quad_dinkelbach_bb(
    const xl_qm_quad_index_t *idx,
    const float *q_num,
    double c_num,
    int n_terms,
    const xl_qm_quad_term_t *terms,
    double c_den,
    xl_qm_lb_mode_t mode,
    int max_iters,
    xl_qm_quad_result_t *out_res
) {
    return xl_qm_quad_dinkelbach_bb_ex(
        idx, q_num, c_num, n_terms, terms, c_den, mode, max_iters, NULL, out_res);
}

/* Exact Carbonell-Goldstein MMR diversity selector:
 *   step 0:       argmax_{i in [0, n)} mmr_lambda * rel_scores[i]
 *   step >= 1:    argmax_{i not in S}  mmr_lambda * rel_scores[i]
 *                                      - (1 - mmr_lambda) * max_{j in S} sim(i, j)
 *
 * Tie-breaking: exact equality prefers the smallest item index.
 * Edge cases:
 *   - k <= 0 or n_items <= 0: selects 0 items (*out_count = 0), returns 0.
 *   - k >= n_items: selects all n_items items in exact MMR order.
 *   - mmr_lambda in [0.0, 1.0].
 *
 * sim_matrix is row-major [n_items * n_items] where sim_matrix[cand * n_items + sel]
 * is the similarity of candidate `cand` to already-selected item `sel`.
 *
 * Returns 0 on success, -1 on invalid args / OOM, -3 on non-finite input. */
static inline int xl_qm_mmr_select(
    const float *rel_scores,
    const float *sim_matrix,
    int n_items,
    int k_select,
    double mmr_lambda,
    int *out_indices,
    double *out_scores,
    int *out_count
) {
    if (out_count) *out_count = 0;
    if (!isfinite(mmr_lambda) || mmr_lambda < 0.0 || mmr_lambda > 1.0) {
        return -1;
    }
    if (n_items < 0 || k_select < 0) {
        return -1;
    }
    if (n_items == 0 || k_select == 0) {
        return 0;
    }
    if (!rel_scores || !out_indices) {
        return -1;
    }
    if (n_items > 1 && k_select > 1 && !sim_matrix) {
        return -1;
    }

    for (int idx = 0; idx < n_items; ++idx) {
        if (!isfinite(rel_scores[idx])) return -3;
    }
    if (sim_matrix && n_items > 1 && k_select > 1) {
        size_t sim_elems = 0;
        if (xl_qm_mul_overflow_sz((size_t)n_items, (size_t)n_items, &sim_elems)) return -1;
        for (size_t elem_idx = 0; elem_idx < sim_elems; ++elem_idx) {
            if (!isfinite(sim_matrix[elem_idx])) return -3;
        }
    }

    int target = (k_select < n_items) ? k_select : n_items;
    unsigned char *used = (unsigned char *)calloc((size_t)n_items, sizeof(unsigned char));
    double *max_sim = (double *)malloc((size_t)n_items * sizeof(double));
    if (!used || !max_sim) {
        free(used);
        free(max_sim);
        return -1;
    }
    for (int idx = 0; idx < n_items; ++idx) {
        max_sim[idx] = -DBL_MAX;
    }

    const double div_weight = 1.0 - mmr_lambda;
    for (int step = 0; step < target; ++step) {
        int best_idx = -1;
        double best_score = -DBL_MAX;
        for (int cand = 0; cand < n_items; ++cand) {
            if (used[cand]) continue;
            double rel_term = (mmr_lambda == 0.0) ? 0.0 : (mmr_lambda * (double)rel_scores[cand]);
            double div_term = (step == 0 || div_weight == 0.0) ? 0.0 : (div_weight * max_sim[cand]);
            double score = rel_term - div_term;
            if (best_idx < 0 || score > best_score) {
                best_idx = cand;
                best_score = score;
            }
        }
        used[best_idx] = 1u;
        out_indices[step] = best_idx;
        if (out_scores) out_scores[step] = best_score;

        if (step + 1 < target && sim_matrix) {
            for (int cand = 0; cand < n_items; ++cand) {
                if (used[cand]) continue;
                double sim_val = (double)sim_matrix[(size_t)cand * (size_t)n_items + (size_t)best_idx];
                if (sim_val > max_sim[cand]) {
                    max_sim[cand] = sim_val;
                }
            }
        }
    }

    if (out_count) *out_count = target;
    free(used);
    free(max_sim);
    return 0;
}

/* Zero-rebuild k-step fractional quadratic MMR with explicit max_iters:
 *   step s picks argmax_t <q_num, k_t> / (sum_{r<s} <hat(k_r), k_t>^2 + c_den)
 * Returns:
 *    0 on success (all steps converged)
 *   -1 invalid args / OOM
 *   -2 c_den < DBL_MIN
 *   -3 non-finite input or intermediate
 *   -4 Dinkelbach failed to converge within max_iters */
static inline int xl_qm_quad_mmr_topk_ex(
    const xl_qm_quad_index_t *idx,
    const float *q_num,
    int k_select,
    double c_den,
    xl_qm_lb_mode_t mode,
    int max_iters,
    int *out_indices,
    double *out_ratios,
    uint64_t *out_blocks_opened
) {
    if (!idx || !idx->keys || !q_num || !out_indices ||
        k_select < 1 || k_select > idx->n_keys || max_iters <= 0) {
        return -1;
    }
    if (!isfinite(c_den)) return -3;
    if (!(c_den >= DBL_MIN)) return -2;

    const int dim = idx->dim;
    size_t sel_elems = 0;
    size_t sel_bytes = 0;
    if (xl_qm_mul_overflow_sz((size_t)k_select, (size_t)dim, &sel_elems) ||
        xl_qm_mul_overflow_sz(sel_elems, sizeof(float), &sel_bytes)) {
        return -1;
    }
    float *mat_sel = (float *)malloc(sel_bytes);
    unsigned char *excluded = (unsigned char *)calloc((size_t)idx->n_keys, sizeof(unsigned char));
    if (!mat_sel || !excluded) {
        free(mat_sel);
        free(excluded);
        return -1;
    }

    uint64_t total_opened = 0;
    for (int step = 0; step < k_select; ++step) {
        xl_qm_quad_term_t term = { step, mat_sel };
        xl_qm_quad_result_t res;
        int rc = xl_qm_quad_dinkelbach_bb_ex(
            idx, q_num, 0.0,
            step > 0 ? 1 : 0, step > 0 ? &term : NULL,
            c_den, mode, max_iters, excluded, &res);
        if (rc != 0) {
            free(mat_sel);
            free(excluded);
            return rc;
        }
        if (!res.converged) {
            free(mat_sel);
            free(excluded);
            return -4;
        }
        excluded[res.best_idx] = 1u;
        out_indices[step] = res.best_idx;
        if (out_ratios) out_ratios[step] = res.best_ratio;
        total_opened += res.blocks_opened;

        const float *picked = idx->keys + (size_t)res.best_idx * (size_t)dim;
        double norm_sq = 0.0;
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            double val = (double)picked[dim_idx];
            norm_sq += val * val;
        }
        if (!isfinite(norm_sq)) {
            free(mat_sel);
            free(excluded);
            return -3;
        }
        float inv_norm = (float)(1.0 / sqrt(norm_sq + 1e-12));
        for (int dim_idx = 0; dim_idx < dim; ++dim_idx) {
            mat_sel[(size_t)step * (size_t)dim + (size_t)dim_idx] = picked[dim_idx] * inv_norm;
        }
    }

    if (out_blocks_opened) *out_blocks_opened = total_opened;
    free(mat_sel);
    free(excluded);
    return 0;
}

/* Zero-rebuild k-step fractional quadratic MMR (default max_iters = 24). */
static inline int xl_qm_quad_mmr_topk(
    const xl_qm_quad_index_t *idx,
    const float *q_num,
    int k_select,
    double c_den,
    xl_qm_lb_mode_t mode,
    int *out_indices,
    double *out_ratios,
    uint64_t *out_blocks_opened
) {
    return xl_qm_quad_mmr_topk_ex(
        idx, q_num, k_select, c_den, mode, 24, out_indices, out_ratios, out_blocks_opened);
}

#ifdef __cplusplus
}
#endif

#endif /* XL_QUAD_MMR_H */
