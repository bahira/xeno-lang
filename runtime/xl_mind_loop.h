// SPDX-License-Identifier: MIT
// xl_mind_loop.h - Unified latent halting controller (CertStop-K + tANS-11 lag-XOR).
//
// Strict ISO C99, header-only:
//   - Zero heap allocations, zero globals, zero VLAs in this header.
//     (Note: xl_tans11_compress() in xl_tans11.h manages its own scratch buffers.)
//   - Zero single-letter uppercase identifiers for macro hygiene.
//   - Static compile-time check ensures comp_buf fits xl_tans11_bound(XL_MIND_MAX_DIM).

#ifndef XL_MIND_LOOP_H
#define XL_MIND_LOOP_H

#include "xl_tans11.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_MIND_MAX_DIM         256u
#define XL_MIND_LAG_HIST        4u
#define XL_MIND_RUNNING         0
#define XL_MIND_HALT_CERTSTOP   1
#define XL_MIND_HALT_CYCLE_TANS 2
#define XL_MIND_HALT_MAX_STEPS  3

#define XL_MIND_COMP_BUF_SIZE   (XL_MIND_MAX_DIM + 1024u)
/* Upper bound for xl_tans11_bound(XL_MIND_MAX_DIM): 8 + 864 + ceil(pad8(256)*11/8) + 32 = 1256. */
#define XL_MIND_TANS11_REQ_MAX  \
    (XL_TANS11_HDR_BYTES + 864u + ((((XL_MIND_MAX_DIM + 7u) & ~(size_t)7u) * 11u + 7u) / 8u) + 32u)

typedef char xl_mind_comp_buf_check_t[
    (XL_MIND_COMP_BUF_SIZE >= XL_MIND_TANS11_REQ_MAX) ? 1 : -1
];

typedef struct {
    size_t dim;
    int k_max;
    int step;
    float alpha;
    float cycle_ratio_thresh;
    uint8_t q_hist[XL_MIND_LAG_HIST][XL_MIND_MAX_DIM];
    uint8_t xor_buf[XL_MIND_MAX_DIM];
    uint8_t comp_buf[XL_MIND_COMP_BUF_SIZE];
    float last_delta;
    float last_r_cert;
    size_t last_lag_bytes;
    float last_lag_ratio;
    int halt_reason;
} xl_mind_halt_state_t;

static inline void xl_mind_quantize_latent_u8(
    const float *h_vec,
    size_t dim,
    uint8_t *q_out)
{
    size_t idx;
    float vmin;
    float vmax;
    float span;
    float inv_span;

    if (h_vec == NULL || q_out == NULL || dim == 0u) {
        return;
    }

    vmin = h_vec[0];
    vmax = h_vec[0];
    for (idx = 1u; idx < dim; idx++) {
        float val = h_vec[idx];
        if (val < vmin) {
            vmin = val;
        }
        if (val > vmax) {
            vmax = val;
        }
    }

    span = vmax - vmin;
    if (!isfinite(vmin) || !isfinite(vmax) || !isfinite(span) || span < 1e-12f) {
        memset(q_out, 128, dim);
        return;
    }

    inv_span = 255.0f / span;
    for (idx = 0u; idx < dim; idx++) {
        float val = h_vec[idx];
        float scaled;
        if (!isfinite(val)) {
            q_out[idx] = 128u;
            continue;
        }
        scaled = (val - vmin) * inv_span + 0.5f;
        if (scaled <= 0.0f) {
            q_out[idx] = 0u;
        } else if (scaled >= 255.0f) {
            q_out[idx] = 255u;
        } else {
            q_out[idx] = (uint8_t)scaled;
        }
    }
}

static inline int xl_mind_halt_init(
    xl_mind_halt_state_t *st,
    size_t dim,
    int k_max,
    float alpha,
    float cycle_ratio_thresh)
{
    (void)(&xl_tans11_decompress);
    if (st == NULL || dim == 0u || dim > XL_MIND_MAX_DIM || k_max <= 0 ||
        !isfinite(alpha) || alpha < 0.0f ||
        !isfinite(cycle_ratio_thresh) || cycle_ratio_thresh <= 0.0f) {
        return -1;
    }
    if (xl_tans11_bound(dim) == 0u || xl_tans11_bound(dim) > sizeof(st->comp_buf)) {
        return -1;
    }

    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->k_max = k_max;
    st->step = 0;
    st->alpha = alpha;
    st->cycle_ratio_thresh = cycle_ratio_thresh;
    st->halt_reason = XL_MIND_RUNNING;
    return 0;
}

static inline int xl_mind_halt_step(
    xl_mind_halt_state_t *st,
    const float *h_curr,
    float delta_l2,
    float r_cert_global)
{
    size_t slot;
    size_t dim;

    if (st == NULL || h_curr == NULL ||
        st->dim == 0u || st->dim > XL_MIND_MAX_DIM ||
        st->k_max <= 0 || st->step < 0) {
        return -1;
    }

    dim = st->dim;
    slot = (size_t)st->step % XL_MIND_LAG_HIST;
    xl_mind_quantize_latent_u8(h_curr, dim, st->q_hist[slot]);

    st->last_delta = delta_l2;
    st->last_r_cert = r_cert_global;

    /* (a) CertStop-K: halt when global certificate radius exceeds alpha * delta_l2.
     * Note: alpha here is a safety margin factor (reciprocal of models_xl.py's delta < a_cert * r_cert). */
    if (st->step >= 1 && isfinite(delta_l2) && isfinite(r_cert_global) &&
        delta_l2 >= 0.0f && r_cert_global > st->alpha * delta_l2) {
        st->halt_reason = XL_MIND_HALT_CERTSTOP;
        st->step += 1;
        return XL_MIND_HALT_CERTSTOP;
    }

    /* (b) tANS-11 lag-XOR cycle detection over lag p in [1, min(3, step)]. */
    if (st->step >= 2) {
        int max_lag = (st->step < 3) ? st->step : 3;
        int lag;
        size_t min_len = 0u;
        int has_min = 0;

        for (lag = 1; lag <= max_lag; lag++) {
            size_t prev_slot = (size_t)(st->step - lag) % XL_MIND_LAG_HIST;
            size_t idx;
            size_t comp_len = 0u;
            int rc;

            for (idx = 0u; idx < dim; idx++) {
                st->xor_buf[idx] = (uint8_t)(st->q_hist[slot][idx] ^ st->q_hist[prev_slot][idx]);
            }
            rc = xl_tans11_compress(
                st->xor_buf,
                dim,
                st->comp_buf,
                sizeof(st->comp_buf),
                &comp_len);
            if (rc == XL_TANS11_OK) {
                if (!has_min || comp_len < min_len) {
                    min_len = comp_len;
                    has_min = 1;
                }
            }
        }

        if (has_min) {
            float min_ratio = (float)min_len / (float)dim;
            st->last_lag_bytes = min_len;
            st->last_lag_ratio = min_ratio;
            if (min_ratio <= st->cycle_ratio_thresh) {
                st->halt_reason = XL_MIND_HALT_CYCLE_TANS;
                st->step += 1;
                return XL_MIND_HALT_CYCLE_TANS;
            }
        }
    }

    /* (c) Maximum latent step budget. */
    if (st->step + 1 >= st->k_max) {
        st->halt_reason = XL_MIND_HALT_MAX_STEPS;
        st->step += 1;
        return XL_MIND_HALT_MAX_STEPS;
    }

    st->step += 1;
    return XL_MIND_RUNNING;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_MIND_LOOP_H */
