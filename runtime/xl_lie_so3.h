/*
 * runtime/xl_lie_so3.h — Block-SO(3) Rodrigues Rotation & Exact Invertible
 *                        RevNet Coupling Header (ISO C99, Zero Dependencies)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room standalone header adapted from Lie algebra SO(3) math in
 * bahira/xeno-jepa & bahira/Vaektor (both MIT). Zero external dependencies
 * beyond <math.h>, <stddef.h>, and <stdint.h>. No globals, no heap, no VLAs.
 *
 * Macro-hygiene safe (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1) and
 * strict ISO C99 (-std=c99 -Wall -Wextra -Wpedantic -Werror).
 */

#ifndef XL_LIE_SO3_H
#define XL_LIE_SO3_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_SO3_MAX_DIM 256u

/*
 * Apply block-diagonal SO(3) Rodrigues rotation exp(sgn * [omega]_x) v on
 * dim / 3 consecutive 3D blocks. Trailing (dim % 3) scalars are copied
 * verbatim. Safe for both distinct and aliased (h_in == h_out) buffers.
 *
 * dir >= 0 applies forward rotation (+omega); dir < 0 applies exact
 * inverse rotation (-omega = R^T).
 */
static inline void xl_block_so3_step_f64(
    const double *h_in,
    const double *omegas,
    double *h_out,
    size_t dim,
    int dir) {
    size_t n_blk;
    size_t blk;
    size_t idx;
    double sgn;

    if (!h_in || !omegas || !h_out || dim == 0u) {
        return;
    }

    n_blk = dim / 3u;
    sgn = (dir >= 0) ? 1.0 : -1.0;

    for (blk = 0u; blk < n_blk; ++blk) {
        size_t off = blk * 3u;
        double v0 = h_in[off];
        double v1 = h_in[off + 1u];
        double v2 = h_in[off + 2u];
        double w0 = omegas[off];
        double w1 = omegas[off + 1u];
        double w2 = omegas[off + 2u];
        double th2 = w0 * w0 + w1 * w1 + w2 * w2;
        double coef_a;
        double coef_b;
        double c1x, c1y, c1z;
        double c2x, c2y, c2z;

        if (th2 < 1e-8) {
            double t4 = th2 * th2;
            coef_a = 1.0 - th2 / 6.0 + t4 / 120.0;
            coef_b = 0.5 - th2 / 24.0 + t4 / 720.0;
        } else {
            double th = sqrt(th2);
            double sh = sin(0.5 * th);
            coef_a = sin(th) / th;
            coef_b = (2.0 * sh * sh) / th2;
        }
        coef_a *= sgn;

        c1x = w1 * v2 - w2 * v1;
        c1y = w2 * v0 - w0 * v2;
        c1z = w0 * v1 - w1 * v0;

        c2x = w1 * c1z - w2 * c1y;
        c2y = w2 * c1x - w0 * c1z;
        c2z = w0 * c1y - w1 * c1x;

        h_out[off]      = v0 + coef_a * c1x + coef_b * c2x;
        h_out[off + 1u] = v1 + coef_a * c1y + coef_b * c2y;
        h_out[off + 2u] = v2 + coef_a * c1z + coef_b * c2z;
    }

    for (idx = n_blk * 3u; idx < dim; ++idx) {
        h_out[idx] = h_in[idx];
    }
}

/*
 * FP32 counterpart of xl_block_so3_step_f64. Uses degree-4 even Taylor branch
 * for th2 < 1e-2f (remainder < 3e-10, below IEEE-754 float32 precision).
 * Safe for both distinct and aliased (h_in == h_out) buffers.
 */
static inline void xl_block_so3_step_f32(
    const float *h_in,
    const float *omegas,
    float *h_out,
    size_t dim,
    int dir) {
    size_t n_blk;
    size_t blk;
    size_t idx;
    float sgn;

    if (!h_in || !omegas || !h_out || dim == 0u) {
        return;
    }

    n_blk = dim / 3u;
    sgn = (dir >= 0) ? 1.0f : -1.0f;

    for (blk = 0u; blk < n_blk; ++blk) {
        size_t off = blk * 3u;
        float v0 = h_in[off];
        float v1 = h_in[off + 1u];
        float v2 = h_in[off + 2u];
        float w0 = omegas[off];
        float w1 = omegas[off + 1u];
        float w2 = omegas[off + 2u];
        float th2 = w0 * w0 + w1 * w1 + w2 * w2;
        float coef_a;
        float coef_b;
        float c1x, c1y, c1z;
        float c2x, c2y, c2z;

        if (th2 < 1e-2f) {
            float t4 = th2 * th2;
            coef_a = 1.0f - th2 / 6.0f + t4 / 120.0f;
            coef_b = 0.5f - th2 / 24.0f + t4 / 720.0f;
        } else {
            float th = sqrtf(th2);
            float sh = sinf(0.5f * th);
            coef_a = sinf(th) / th;
            coef_b = (2.0f * sh * sh) / th2;
        }
        coef_a *= sgn;

        c1x = w1 * v2 - w2 * v1;
        c1y = w2 * v0 - w0 * v2;
        c1z = w0 * v1 - w1 * v0;

        c2x = w1 * c1z - w2 * c1y;
        c2y = w2 * c1x - w0 * c1z;
        c2z = w0 * c1y - w1 * c1x;

        h_out[off]      = v0 + coef_a * c1x + coef_b * c2x;
        h_out[off + 1u] = v1 + coef_a * c1y + coef_b * c2y;
        h_out[off + 2u] = v2 + coef_a * c1z + coef_b * c2z;
    }

    for (idx = n_blk * 3u; idx < dim; ++idx) {
        h_out[idx] = h_in[idx];
    }
}

/*
 * Exact cyclic coordinate permutation.
 *   dir >= 0: out_vec[(i + shift) % dim] = in_vec[i]
 *   dir <  0: out_vec[i] = in_vec[(i + shift) % dim]
 * Caller should pass distinct buffers (in_vec != out_vec). If in_vec == out_vec
 * and dim <= XL_SO3_MAX_DIM, a stack copy prevents aliasing corruption; larger
 * aliased calls are ignored.
 */
static inline void xl_block_so3_perm_f64(
    const double *in_vec,
    double *out_vec,
    size_t dim,
    size_t shift,
    int dir) {
    size_t eff_shift;
    size_t idx;
    const double *src = in_vec;
    double tmp[XL_SO3_MAX_DIM];

    if (!in_vec || !out_vec || dim == 0u) {
        return;
    }

    if (in_vec == out_vec) {
        if (dim > XL_SO3_MAX_DIM) {
            return;
        }
        for (idx = 0u; idx < dim; ++idx) {
            tmp[idx] = in_vec[idx];
        }
        src = tmp;
    }

    eff_shift = shift % dim;
    if (eff_shift == 0u) {
        for (idx = 0u; idx < dim; ++idx) {
            out_vec[idx] = src[idx];
        }
        return;
    }

    if (dir >= 0) {
        for (idx = 0u; idx < dim; ++idx) {
            size_t dst = (idx < dim - eff_shift)
                             ? (idx + eff_shift)
                             : (idx - (dim - eff_shift));
            out_vec[dst] = src[idx];
        }
    } else {
        for (idx = 0u; idx < dim; ++idx) {
            size_t src_idx = (idx < dim - eff_shift)
                                 ? (idx + eff_shift)
                                 : (idx - (dim - eff_shift));
            out_vec[idx] = src[src_idx];
        }
    }
}

/*
 * Helper: omega[row] = scale * tanh(dot(weight[row, :], x) + bias[row]).
 * weight is row-major (out_dim x in_dim).
 */
static inline void xl_so3_twist_linear_tanh_f64(
    const double *vec_in,
    size_t in_dim,
    const double *weight,
    const double *bias,
    double scale,
    double *omega_out,
    size_t out_dim) {
    size_t row;
    size_t col;

    for (row = 0u; row < out_dim; ++row) {
        const double *w_row = weight + row * in_dim;
        double acc = bias[row];
        for (col = 0u; col < in_dim; ++col) {
            acc += w_row[col] * vec_in[col];
        }
        omega_out[row] = scale * tanh(acc);
    }
}

/*
 * Exact 2-half invertible Block-SO(3) RevNet forward step (zero heap, no VLAs).
 *
 * Partition: n_blk = dim / 3, n_left = n_blk / 2, n_right = n_blk - n_left.
 *   dim_left  = 3 * n_left   (for dim=64: 30)
 *   dim_right = 3 * n_right  (for dim=64: 33)
 *   trailing  = dim % 3      (for dim=64:  1, copied invariant)
 *
 * Weight shapes (row-major):
 *   w_g: (dim_left,  dim_right), b_g: (dim_left,)
 *   w_f: (dim_right, dim_left),  b_f: (dim_right,)
 *
 * Forward:
 *   1. omega_left  = scale * tanh(w_g @ h_right + b_g); h_left'  = exp(+omega_left)  h_left
 *   2. omega_right = scale * tanh(w_f @ h_left' + b_f); h_right' = exp(+omega_right) h_right
 *
 * Safe for h_in == h_out. Returns 0 on success, -1 on NULL or dim == 0 / > XL_SO3_MAX_DIM.
 */
static inline int xl_block_so3_revnet_step_f64(
    const double *h_in,
    double *h_out,
    size_t dim,
    const double *w_g,
    const double *b_g,
    const double *w_f,
    const double *b_f,
    double scale) {
    size_t n_blk;
    size_t n_left;
    size_t n_right;
    size_t dim_left;
    size_t dim_right;
    size_t dim_act;
    size_t idx;
    double buf_left[XL_SO3_MAX_DIM];
    double buf_right[XL_SO3_MAX_DIM];
    double omega[XL_SO3_MAX_DIM];

    if (!h_in || !h_out || !w_g || !b_g || !w_f || !b_f ||
        dim == 0u || dim > XL_SO3_MAX_DIM) {
        return -1;
    }

    n_blk = dim / 3u;
    n_left = n_blk / 2u;
    n_right = n_blk - n_left;
    dim_left = n_left * 3u;
    dim_right = n_right * 3u;
    dim_act = dim_left + dim_right;

    for (idx = 0u; idx < dim_left; ++idx) {
        buf_left[idx] = h_in[idx];
    }
    for (idx = 0u; idx < dim_right; ++idx) {
        buf_right[idx] = h_in[dim_left + idx];
    }
    for (idx = dim_act; idx < dim; ++idx) {
        h_out[idx] = h_in[idx];
    }

    if (n_left > 0u) {
        xl_so3_twist_linear_tanh_f64(buf_right, dim_right, w_g, b_g, scale, omega, dim_left);
        xl_block_so3_step_f64(buf_left, omega, buf_left, dim_left, 1);
    }
    if (n_right > 0u) {
        xl_so3_twist_linear_tanh_f64(buf_left, dim_left, w_f, b_f, scale, omega, dim_right);
        xl_block_so3_step_f64(buf_right, omega, buf_right, dim_right, 1);
    }

    for (idx = 0u; idx < dim_left; ++idx) {
        h_out[idx] = buf_left[idx];
    }
    for (idx = 0u; idx < dim_right; ++idx) {
        h_out[dim_left + idx] = buf_right[idx];
    }

    return 0;
}

/*
 * Exact inverse of xl_block_so3_revnet_step_f64 (zero heap, no VLAs).
 *
 * Inverse:
 *   1. omega_right = scale * tanh(w_f @ h_left' + b_f); h_right = exp(-omega_right) h_right'
 *   2. omega_left  = scale * tanh(w_g @ h_right + b_g); h_left  = exp(-omega_left)  h_left'
 *
 * Safe for h_in == h_out. Returns 0 on success, -1 on NULL or dim == 0 / > XL_SO3_MAX_DIM.
 */
static inline int xl_block_so3_revnet_inv_f64(
    const double *h_in,
    double *h_out,
    size_t dim,
    const double *w_g,
    const double *b_g,
    const double *w_f,
    const double *b_f,
    double scale) {
    size_t n_blk;
    size_t n_left;
    size_t n_right;
    size_t dim_left;
    size_t dim_right;
    size_t dim_act;
    size_t idx;
    double buf_left[XL_SO3_MAX_DIM];
    double buf_right[XL_SO3_MAX_DIM];
    double omega[XL_SO3_MAX_DIM];

    if (!h_in || !h_out || !w_g || !b_g || !w_f || !b_f ||
        dim == 0u || dim > XL_SO3_MAX_DIM) {
        return -1;
    }

    n_blk = dim / 3u;
    n_left = n_blk / 2u;
    n_right = n_blk - n_left;
    dim_left = n_left * 3u;
    dim_right = n_right * 3u;
    dim_act = dim_left + dim_right;

    for (idx = 0u; idx < dim_left; ++idx) {
        buf_left[idx] = h_in[idx];
    }
    for (idx = 0u; idx < dim_right; ++idx) {
        buf_right[idx] = h_in[dim_left + idx];
    }
    for (idx = dim_act; idx < dim; ++idx) {
        h_out[idx] = h_in[idx];
    }

    if (n_right > 0u) {
        xl_so3_twist_linear_tanh_f64(buf_left, dim_left, w_f, b_f, scale, omega, dim_right);
        xl_block_so3_step_f64(buf_right, omega, buf_right, dim_right, -1);
    }
    if (n_left > 0u) {
        xl_so3_twist_linear_tanh_f64(buf_right, dim_right, w_g, b_g, scale, omega, dim_left);
        xl_block_so3_step_f64(buf_left, omega, buf_left, dim_left, -1);
    }

    for (idx = 0u; idx < dim_left; ++idx) {
        h_out[idx] = buf_left[idx];
    }
    for (idx = 0u; idx < dim_right; ++idx) {
        h_out[dim_left + idx] = buf_right[idx];
    }

    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_LIE_SO3_H */
