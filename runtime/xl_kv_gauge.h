/*
 * runtime/xl_kv_gauge.h — Pre-RoPE Gauge Unwind, Identity-A Value Centering,
 *                         Block-FWHT Rotation, Q4-SPEAR (4.25 bpe), Q3-GAUSS
 *                         (3.25 bpe), and CRC32C-Verified XGV1 Calibration Blob
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room standalone header adapted from bahira/xeno PR #120
 * (core/xeno_kv_gauge.h + core/xeno_spear_policy.h, MIT). Zero external deps.
 *
 * Explicit Negative Controls (from bahira/xeno PR #120, DO NOT violate):
 *   1. DO NOT center K before BITBUCKET sign clustering: removing the static
 *      carrier raises free bits from 46.28 -> 57.21 (Qwen2.5) / 53.43 -> 60.21 (LFM2).
 *   2. DO NOT use 1.125 bpe E8-240 as a default KV tier without fine-tuning:
 *      degrades Qwen2.5 Q2-H8/E8 PPL 69.28 -> 255.09 and is 2.86x slower on CPU.
 *      (E8-240 is intentionally omitted from this header.)
 *   3. DO NOT drop the 1D RoPE carrier sinusoid inside exact XPv4 /
 *      THERMO-ATTN-CERT bounds: only NoPE dims cancel in softmax.
 *      Identity-A on Values IS exact: sum_j a_j (v_j - mu_V) + mu_V == sum_j a_j v_j.
 *
 * Portable C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off),
 * macro-hygiene safe (-DA=1..-DW=1), AVX2 + scalar fallback (-DXL_KVG_FORCE_SCALAR).
 */

#ifndef XL_KV_GAUGE_H
#define XL_KV_GAUGE_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XL_KVG_FORCE_SCALAR)
#include <immintrin.h>
#define XL_KVG_USE_AVX2 1
#else
#define XL_KVG_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define XL_KVG_GROUP        64u
#define XL_KVG_Q4_BLK_BYTES 34u /* 2B f16 scale + 32B packed 4-bit nibbles (4.25 bpe) */
#define XL_KVG_Q3_BLK_BYTES 26u /* 2B f16 scale + 16B low 2-bit + 8B high 1-bit (3.25 bpe) */

#define XL_KVG_XGV1_MAGIC   0x31564758u /* "XGV1" little-endian */
#define XL_KVG_XGV1_VERSION 1u
#define XL_KVG_XGV1_FLAG_K  1u
#define XL_KVG_XGV1_FLAG_V  2u
#define XL_KVG_XGV1_HDR_SZ  24u
#define XL_KVG_XGV1_REC_HDR 12u
#define XL_KVG_XGV1_MAX_REC 4096u
#define XL_KVG_XGV1_MAX_DIM 16384u

/* ============================================================================
 * 1. Little-Endian Helpers & Self-Contained IEEE 754 f32 <-> f16 (RNE)
 * ========================================================================== */

static inline void xl_kvg_wr_u16_le(uint8_t *dst, uint16_t val) {
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
}

static inline uint16_t xl_kvg_rd_u16_le(const uint8_t *src) {
    return (uint16_t)((uint32_t)src[0] | ((uint32_t)src[1] << 8));
}

static inline void xl_kvg_wr_u32_le(uint8_t *dst, uint32_t val) {
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
}

static inline uint32_t xl_kvg_rd_u32_le(const uint8_t *src) {
    return (uint32_t)src[0]
         | ((uint32_t)src[1] << 8)
         | ((uint32_t)src[2] << 16)
         | ((uint32_t)src[3] << 24);
}

static inline uint16_t xl_kvg_f32_to_f16(float val) {
    uint32_t bits = 0u;
    memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp_bits = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp_bits == 0xFFu) {
        if (mant != 0u) {
            uint16_t nan_payload = (uint16_t)(mant >> 13);
            if (nan_payload == 0u) nan_payload = 1u;
            return (uint16_t)(sign | 0x7C00u | 0x0200u | nan_payload);
        }
        return (uint16_t)(sign | 0x7C00u);
    }

    int32_t exp_unb = (int32_t)exp_bits - 127 + 15;
    if (exp_unb >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp_unb <= 0) {
        if (exp_unb < -10) {
            return (uint16_t)sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp_unb);
        const uint32_t half_round = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t sub = mant >> shift;
        if (rem > half_round || (rem == half_round && (sub & 1u) != 0u)) {
            sub += 1u;
        }
        return (uint16_t)(sign | sub);
    }

    const uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0u)) {
        rounded += 1u;
        if (rounded == 0x0400u) {
            rounded = 0u;
            exp_unb += 1;
            if (exp_unb >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp_unb << 10) | rounded);
}

static inline float xl_kvg_f16_to_f32(uint16_t half_bits) {
    const uint32_t sign = ((uint32_t)half_bits & 0x8000u) << 16;
    uint32_t exp_bits = ((uint32_t)half_bits >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)half_bits & 0x03FFu;
    uint32_t out_bits = 0u;

    if (exp_bits == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            exp_bits = 113u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp_bits -= 1u;
            }
            mant &= 0x03FFu;
            out_bits = sign | (exp_bits << 23) | (mant << 13);
        }
    } else if (exp_bits == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp_bits + 112u) << 23) | (mant << 13);
    }

    float res = 0.0f;
    memcpy(&res, &out_bits, sizeof(res));
    return res;
}

/* ============================================================================
 * 2. Split-Half RoPE Sin/Cos, Apply, & Pre-RoPE Gauge Unwind (Partial-RoPE)
 *    On dims [0, rot_dim): paired (idx, idx + rot_dim/2).
 *    On dims [rot_dim, head_dim) (NoPE): identity.
 *    In-place safe (dst == src allowed).
 * ========================================================================== */

static inline int xl_kvg_rope_sincos_f32(
    uint32_t pos,
    uint32_t head_dim,
    uint32_t rot_dim,
    float    theta,
    float   *cos_out,
    float   *sin_out
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!cos_out || !sin_out || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    if (!(theta > 0.0f) || !isfinite(theta)) return -1;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t idx = 0u; idx < half; ++idx) {
        const double inv = 1.0 / pow((double)theta, (double)(2u * idx) / (double)rot_dim);
        const double ang = (double)pos * inv;
        const float cv = (float)cos(ang);
        const float sv = (float)sin(ang);
        cos_out[idx] = cv;
        cos_out[idx + half] = cv;
        sin_out[idx] = sv;
        sin_out[idx + half] = sv;
    }
    return 0;
}

static inline int xl_kvg_rope_apply_f32(
    const float *src,
    const float *cos_tab,
    const float *sin_tab,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    float       *dst
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!src || !cos_tab || !sin_tab || !dst || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t idx = 0u; idx < half; ++idx) {
        const float x_lo = src[idx];
        const float x_hi = src[idx + half];
        const float c_lo = cos_tab[idx];
        const float s_lo = sin_tab[idx];
        const float c_hi = cos_tab[idx + half];
        const float s_hi = sin_tab[idx + half];
        dst[idx]        = x_lo * c_lo - x_hi * s_lo;
        dst[idx + half] = x_hi * c_hi + x_lo * s_hi;
    }
    if (dst != src && rot_dim < head_dim) {
        memcpy(dst + rot_dim, src + rot_dim, (size_t)(head_dim - rot_dim) * sizeof(float));
    }
    return 0;
}

static inline int xl_kvg_rope_unwind_f32(
    const float *src,
    const float *cos_tab,
    const float *sin_tab,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    float       *dst
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!src || !cos_tab || !sin_tab || !dst || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t idx = 0u; idx < half; ++idx) {
        const float x_lo = src[idx];
        const float x_hi = src[idx + half];
        const float c_lo = cos_tab[idx];
        const float s_lo = sin_tab[idx];
        const float c_hi = cos_tab[idx + half];
        const float s_hi = sin_tab[idx + half];
        dst[idx]        = x_lo * c_lo + x_hi * s_lo;
        dst[idx + half] = x_hi * c_hi - x_lo * s_hi;
    }
    if (dst != src && rot_dim < head_dim) {
        memcpy(dst + rot_dim, src + rot_dim, (size_t)(head_dim - rot_dim) * sizeof(float));
    }
    return 0;
}

/* ============================================================================
 * 3. Streaming FP64 Mean Accumulator & Identity-A Value Carrier Restore
 * ========================================================================== */

typedef struct {
    double   *sum;
    uint64_t  count;
    uint32_t  dim;
} XlKvgMeanAccum;

static inline int xl_kvg_mean_init(XlKvgMeanAccum *acc, uint32_t dim) {
    if (!acc || dim == 0u) return -1;
    memset(acc, 0, sizeof(*acc));
    acc->sum = (double *)calloc((size_t)dim, sizeof(double));
    if (!acc->sum) return -2;
    acc->dim = dim;
    return 0;
}

static inline void xl_kvg_mean_free(XlKvgMeanAccum *acc) {
    if (!acc) return;
    free(acc->sum);
    memset(acc, 0, sizeof(*acc));
}

static inline int xl_kvg_mean_add(XlKvgMeanAccum *acc, const float *row) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!acc || !acc->sum || !row) return -1;
    for (uint32_t col = 0u; col < acc->dim; ++col) {
        acc->sum[col] += (double)row[col];
    }
    acc->count += 1u;
    return 0;
}

static inline int xl_kvg_mean_finalize(const XlKvgMeanAccum *acc, float *mu_out) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!acc || !acc->sum || !mu_out || acc->count == 0u) return -1;
    const double inv_cnt = 1.0 / (double)acc->count;
    for (uint32_t col = 0u; col < acc->dim; ++col) {
        mu_out[col] = (float)(acc->sum[col] * inv_cnt);
    }
    return 0;
}

static inline void xl_kvg_sub_mean_f32(
    const float *src,
    const float *mu,
    uint32_t     dim,
    float       *dst
) {
    uint32_t col = 0u;
#if XL_KVG_USE_AVX2
    for (; col + 8u <= dim; col += 8u) {
        _mm256_storeu_ps(dst + col, _mm256_sub_ps(_mm256_loadu_ps(src + col), _mm256_loadu_ps(mu + col)));
    }
#endif
    for (; col < dim; ++col) dst[col] = src[col] - mu[col];
}

static inline void xl_kvg_add_mean_f32(
    const float *src,
    const float *mu,
    uint32_t     dim,
    float       *dst
) {
    uint32_t col = 0u;
#if XL_KVG_USE_AVX2
    for (; col + 8u <= dim; col += 8u) {
        _mm256_storeu_ps(dst + col, _mm256_add_ps(_mm256_loadu_ps(src + col), _mm256_loadu_ps(mu + col)));
    }
#endif
    for (; col < dim; ++col) dst[col] = src[col] + mu[col];
}

static inline int xl_kvg_identity_a_restore_f32(
    float       *attn_out,
    const float *mu_v_kv,
    uint32_t     n_q,
    uint32_t     n_kv,
    uint32_t     head_dim
) {
    if (!attn_out || !mu_v_kv || n_q == 0u || n_kv == 0u || head_dim == 0u) return -1;
    if ((n_q % n_kv) != 0u) return -1;
    const uint32_t gqa = n_q / n_kv;
    for (uint32_t qh = 0u; qh < n_q; ++qh) {
        const uint32_t kvh = qh / gqa;
        float *dst_head = attn_out + (size_t)qh * (size_t)head_dim;
        xl_kvg_add_mean_f32(dst_head, mu_v_kv + (size_t)kvh * (size_t)head_dim, head_dim, dst_head);
    }
    return 0;
}

/* ============================================================================
 * 4. SplitMix64 Rademacher Flip & Orthonormal Block-FWHT Rotation
 * ========================================================================== */

static inline uint64_t xl_kvg_splitmix64(uint64_t *state) {
    uint64_t mix = (*state += 0x9E3779B97F4A7C15ULL);
    mix = (mix ^ (mix >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mix = (mix ^ (mix >> 27)) * 0x94D049BB133111EBULL;
    return mix ^ (mix >> 31);
}

static inline void xl_kvg_rademacher_flip_f32(float *buf, uint32_t len, uint64_t seed) {
    uint64_t state = seed;
    uint32_t idx = 0u;
    while (idx < len) {
        uint64_t rnd = xl_kvg_splitmix64(&state);
        for (uint32_t bit = 0u; bit < 64u && idx < len; ++bit, ++idx) {
            if (((rnd >> bit) & 1ULL) != 0ULL) {
                buf[idx] = -buf[idx];
            }
        }
    }
}

static inline int xl_kvg_fwht_orthonorm_f32(float *buf, uint32_t len) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!buf || len == 0u || (len & (len - 1u)) != 0u) return -1;
    for (uint32_t step = 1u; step < len; step <<= 1) {
        const uint32_t span = step << 1;
        for (uint32_t base = 0u; base < len; base += span) {
            for (uint32_t off = 0u; off < step; ++off) {
                const float lo = buf[base + off];
                const float hi = buf[base + off + step];
                buf[base + off]        = lo + hi;
                buf[base + off + step] = lo - hi;
            }
        }
    }
    const float norm_scale = 1.0f / sqrtf((float)len);
    uint32_t idx = 0u;
#if XL_KVG_USE_AVX2
    const __m256 v_scale = _mm256_set1_ps(norm_scale);
    for (; idx + 8u <= len; idx += 8u) {
        _mm256_storeu_ps(buf + idx, _mm256_mul_ps(_mm256_loadu_ps(buf + idx), v_scale));
    }
#endif
    for (; idx < len; ++idx) {
        buf[idx] *= norm_scale;
    }
    return 0;
}

static inline int xl_kvg_block_rot_fwd_f32(
    float    *buf,
    uint32_t  n_rows,
    uint32_t  head_dim,
    uint32_t  block_size,
    uint64_t  seed
) {
    if (!buf || n_rows == 0u || head_dim == 0u || block_size == 0u) return -1;
    if ((block_size & (block_size - 1u)) != 0u || (head_dim % block_size) != 0u) return -1;
    for (uint32_t row = 0u; row < n_rows; ++row) {
        float *row_ptr = buf + (size_t)row * (size_t)head_dim;
        for (uint32_t off = 0u; off < head_dim; off += block_size) {
            if (seed != 0u) {
                xl_kvg_rademacher_flip_f32(row_ptr + off, block_size, seed ^ (uint64_t)off);
            }
            if (xl_kvg_fwht_orthonorm_f32(row_ptr + off, block_size) != 0) return -2;
        }
    }
    return 0;
}

static inline int xl_kvg_block_rot_inv_f32(
    float    *buf,
    uint32_t  n_rows,
    uint32_t  head_dim,
    uint32_t  block_size,
    uint64_t  seed
) {
    if (!buf || n_rows == 0u || head_dim == 0u || block_size == 0u) return -1;
    if ((block_size & (block_size - 1u)) != 0u || (head_dim % block_size) != 0u) return -1;
    for (uint32_t row = 0u; row < n_rows; ++row) {
        float *row_ptr = buf + (size_t)row * (size_t)head_dim;
        for (uint32_t off = 0u; off < head_dim; off += block_size) {
            if (xl_kvg_fwht_orthonorm_f32(row_ptr + off, block_size) != 0) return -2;
            if (seed != 0u) {
                xl_kvg_rademacher_flip_f32(row_ptr + off, block_size, seed ^ (uint64_t)off);
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 5. Packed Binary Codecs: Q4-SPEAR (34 B / 64 = 4.25 bpe)
 *                          Q3-GAUSS (26 B / 64 = 3.25 bpe)
 * ========================================================================== */

static inline uint8_t xl_kvg_q4_quant_nib(float val, float inv_scale) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    if (!isfinite(val) || !isfinite(inv_scale) || inv_scale <= 0.0f) return 7u;
    const float scaled = val * inv_scale;
    if (scaled <= -1.0f) return 0u;
    if (scaled >= 1.0f) return 15u;

    uint8_t best_nib = 0u;
    float best_dist = 1.0e30f;
    for (uint32_t idx = 0u; idx < 16u; ++idx) {
        const float uu = (float)idx * (2.0f / 15.0f) - 1.0f;
        const float cand = uu * (0.5f + 0.5f * (uu * uu));
        const float dist = fabsf(scaled - cand);
        if (dist < best_dist) {
            best_dist = dist;
            best_nib = (uint8_t)idx;
        }
    }
    return best_nib;
}

static inline float xl_kvg_q4_dequant_nib(uint32_t nib, float scale) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    const float uu = (float)(nib & 0x0Fu) * (2.0f / 15.0f) - 1.0f;
    return scale * (uu * (0.5f + 0.5f * (uu * uu)));
}

static inline void xl_kvg_q4_pack_block_f32(
    const float in_blk[XL_KVG_GROUP],
    uint8_t     out_blk[XL_KVG_Q4_BLK_BYTES]
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    float amax = 0.0f;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const float av = isfinite(in_blk[idx]) ? fabsf(in_blk[idx]) : 0.0f;
        if (av > amax) amax = av;
    }
    if (amax > 65504.0f) amax = 65504.0f;
    const uint16_t sc_f16 = xl_kvg_f32_to_f16(amax);
    const float sc = xl_kvg_f16_to_f32(sc_f16);
    const float inv_sc = (isfinite(sc) && sc > 0.0f) ? (1.0f / sc) : 0.0f;

    xl_kvg_wr_u16_le(out_blk, sc_f16);
    memset(out_blk + 2u, 0, XL_KVG_GROUP / 2u);
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const uint8_t nib = xl_kvg_q4_quant_nib(in_blk[idx], inv_sc);
        const uint32_t byte_idx = 2u + (idx >> 1);
        if ((idx & 1u) == 0u) {
            out_blk[byte_idx] |= (uint8_t)(nib & 0x0Fu);
        } else {
            out_blk[byte_idx] |= (uint8_t)((nib & 0x0Fu) << 4);
        }
    }
}

static inline void xl_kvg_q4_unpack_block_f32(
    const uint8_t in_blk[XL_KVG_Q4_BLK_BYTES],
    float         out_blk[XL_KVG_GROUP]
) {
    float sc = xl_kvg_f16_to_f32(xl_kvg_rd_u16_le(in_blk));
    if (!isfinite(sc)) sc = 0.0f;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const uint8_t packed = in_blk[2u + (idx >> 1)];
        const uint32_t nib = ((idx & 1u) == 0u) ? (uint32_t)(packed & 0x0Fu) : (uint32_t)(packed >> 4);
        out_blk[idx] = xl_kvg_q4_dequant_nib(nib, sc);
    }
}

static inline void xl_kvg_q3_pack_block_f32(
    const float in_blk[XL_KVG_GROUP],
    uint8_t     out_blk[XL_KVG_Q3_BLK_BYTES]
) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    static const float LEVELS[8] = {
        -2.1519457f, -1.3439092f, -0.7560052f, -0.2450942f,
         0.2450942f,  0.7560052f,  1.3439092f,  2.1519457f
    };
    static const float BOUNDS[7] = {
        -1.7479274f, -1.0499572f, -0.5005497f, 0.0f,
         0.5005497f,  1.0499572f,  1.7479274f
    };

    double amax = 0.0;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const double av = isfinite(in_blk[idx]) ? fabs((double)in_blk[idx]) : 0.0;
        if (av > amax) amax = av;
    }
    const double inv_amax = (amax > 0.0) ? (1.0 / amax) : 0.0;

    double sum_sq = 0.0;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const double val_norm = isfinite(in_blk[idx]) ? ((double)in_blk[idx] * inv_amax) : 0.0;
        sum_sq += val_norm * val_norm;
    }
    const double sigma_norm = sqrt(sum_sq * (1.0 / 64.0));
    const double inv_sigma_norm = (isfinite(sigma_norm) && sigma_norm > 1.0e-300) ? (1.0 / sigma_norm) : 0.0;

    uint8_t *ql_ptr = out_blk + 2u;
    uint8_t *qh_ptr = out_blk + 18u;
    memset(ql_ptr, 0, XL_KVG_GROUP / 4u);
    memset(qh_ptr, 0, XL_KVG_GROUP / 8u);

    double sum_xq_norm = 0.0;
    double sum_q2 = 0.0;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const double val_norm = isfinite(in_blk[idx]) ? ((double)in_blk[idx] * inv_amax) : 0.0;
        const double zval = val_norm * inv_sigma_norm;
        uint32_t code = 0u;
        if (zval >= (double)BOUNDS[3]) {
            code = 4u;
            if (zval >= (double)BOUNDS[5]) code = (zval >= (double)BOUNDS[6]) ? 7u : 6u;
            else if (zval >= (double)BOUNDS[4]) code = 5u;
        } else {
            if (zval >= (double)BOUNDS[1]) code = (zval >= (double)BOUNDS[2]) ? 3u : 2u;
            else if (zval >= (double)BOUNDS[0]) code = 1u;
        }
        const double lvl = (double)LEVELS[code];
        sum_xq_norm += val_norm * lvl;
        sum_q2 += lvl * lvl;
        ql_ptr[idx >> 2] |= (uint8_t)((code & 3u) << ((idx & 3u) << 1));
        if ((code & 4u) != 0u) {
            qh_ptr[idx >> 3] |= (uint8_t)(1u << (idx & 7u));
        }
    }
    double step_d = (amax > 0.0 && sum_q2 > 1.0e-12 && isfinite(sum_xq_norm))
                        ? (amax * (sum_xq_norm / sum_q2))
                        : 0.0;
    if (!isfinite(step_d)) step_d = 0.0;
    if (step_d > 65504.0) step_d = 65504.0;
    else if (step_d < -65504.0) step_d = -65504.0;
    xl_kvg_wr_u16_le(out_blk, xl_kvg_f32_to_f16((float)step_d));
}

static inline void xl_kvg_q3_unpack_block_f32(
    const uint8_t in_blk[XL_KVG_Q3_BLK_BYTES],
    float         out_blk[XL_KVG_GROUP]
) {
    static const float LEVELS[8] = {
        -2.1519457f, -1.3439092f, -0.7560052f, -0.2450942f,
         0.2450942f,  0.7560052f,  1.3439092f,  2.1519457f
    };
    float step_d = xl_kvg_f16_to_f32(xl_kvg_rd_u16_le(in_blk));
    if (!isfinite(step_d)) step_d = 0.0f;
    const uint8_t *ql_ptr = in_blk + 2u;
    const uint8_t *qh_ptr = in_blk + 18u;
    for (uint32_t idx = 0u; idx < XL_KVG_GROUP; ++idx) {
        const uint32_t lo2 = (uint32_t)((ql_ptr[idx >> 2] >> ((idx & 3u) << 1)) & 3u);
        const uint32_t hi1 = (uint32_t)((qh_ptr[idx >> 3] >> (idx & 7u)) & 1u);
        out_blk[idx] = step_d * LEVELS[lo2 | (hi1 << 2)];
    }
}

static inline int xl_kvg_check_row_dims(
    uint32_t n_rows,
    uint32_t head_dim,
    uint32_t rot_block,
    size_t  *out_total_elems
) {
    if (n_rows == 0u || head_dim == 0u) return -1;
    if ((head_dim % XL_KVG_GROUP) != 0u) return -1;
    if (rot_block != 0u && ((rot_block & (rot_block - 1u)) != 0u || (head_dim % rot_block) != 0u)) {
        return -1;
    }
    if ((size_t)n_rows > (SIZE_MAX / (size_t)head_dim)) return -2;
    const size_t total = (size_t)n_rows * (size_t)head_dim;
    if (total > (SIZE_MAX / sizeof(float))) return -2;
    *out_total_elems = total;
    return 0;
}

static inline int xl_kvg_q4_pack_rows_f32(
    const float *src,
    const float *mu,
    uint32_t     n_rows,
    uint32_t     head_dim,
    uint32_t     rot_block,
    uint64_t     rot_seed,
    uint8_t     *dst_packed
) {
    size_t total = 0u;
    if (!src || !dst_packed) return -1;
    if (xl_kvg_check_row_dims(n_rows, head_dim, rot_block, &total) != 0) return -1;
    float *work = (float *)malloc(total * sizeof(float));
    if (!work) return -2;

    if (mu) {
        for (uint32_t row = 0u; row < n_rows; ++row) {
            const size_t roff = (size_t)row * (size_t)head_dim;
            xl_kvg_sub_mean_f32(src + roff, mu, head_dim, work + roff);
        }
    } else {
        memcpy(work, src, total * sizeof(float));
    }
    if (rot_block != 0u) {
        if (xl_kvg_block_rot_fwd_f32(work, n_rows, head_dim, rot_block, rot_seed) != 0) {
            free(work);
            return -3;
        }
    }
    const size_t n_blk = total / XL_KVG_GROUP;
    for (size_t blk = 0u; blk < n_blk; ++blk) {
        xl_kvg_q4_pack_block_f32(work + blk * XL_KVG_GROUP, dst_packed + blk * XL_KVG_Q4_BLK_BYTES);
    }
    free(work);
    return 0;
}

static inline int xl_kvg_q4_unpack_rows_f32(
    const uint8_t *src_packed,
    const float   *mu,
    uint32_t       n_rows,
    uint32_t       head_dim,
    uint32_t       rot_block,
    uint64_t       rot_seed,
    int            restore_mu,
    float         *dst_f32
) {
    size_t total = 0u;
    if (!src_packed || !dst_f32) return -1;
    if (xl_kvg_check_row_dims(n_rows, head_dim, rot_block, &total) != 0) return -1;
    const size_t n_blk = total / XL_KVG_GROUP;
    for (size_t blk = 0u; blk < n_blk; ++blk) {
        xl_kvg_q4_unpack_block_f32(src_packed + blk * XL_KVG_Q4_BLK_BYTES, dst_f32 + blk * XL_KVG_GROUP);
    }
    if (rot_block != 0u) {
        if (xl_kvg_block_rot_inv_f32(dst_f32, n_rows, head_dim, rot_block, rot_seed) != 0) {
            return -3;
        }
    }
    if (mu && restore_mu) {
        for (uint32_t row = 0u; row < n_rows; ++row) {
            const size_t roff = (size_t)row * (size_t)head_dim;
            xl_kvg_add_mean_f32(dst_f32 + roff, mu, head_dim, dst_f32 + roff);
        }
    }
    return 0;
}

static inline int xl_kvg_q3_pack_rows_f32(
    const float *src,
    const float *mu,
    uint32_t     n_rows,
    uint32_t     head_dim,
    uint32_t     rot_block,
    uint64_t     rot_seed,
    uint8_t     *dst_packed
) {
    size_t total = 0u;
    if (!src || !dst_packed) return -1;
    if (xl_kvg_check_row_dims(n_rows, head_dim, rot_block, &total) != 0) return -1;
    float *work = (float *)malloc(total * sizeof(float));
    if (!work) return -2;

    if (mu) {
        for (uint32_t row = 0u; row < n_rows; ++row) {
            const size_t roff = (size_t)row * (size_t)head_dim;
            xl_kvg_sub_mean_f32(src + roff, mu, head_dim, work + roff);
        }
    } else {
        memcpy(work, src, total * sizeof(float));
    }
    if (rot_block != 0u) {
        if (xl_kvg_block_rot_fwd_f32(work, n_rows, head_dim, rot_block, rot_seed) != 0) {
            free(work);
            return -3;
        }
    }
    const size_t n_blk = total / XL_KVG_GROUP;
    for (size_t blk = 0u; blk < n_blk; ++blk) {
        xl_kvg_q3_pack_block_f32(work + blk * XL_KVG_GROUP, dst_packed + blk * XL_KVG_Q3_BLK_BYTES);
    }
    free(work);
    return 0;
}

static inline int xl_kvg_q3_unpack_rows_f32(
    const uint8_t *src_packed,
    const float   *mu,
    uint32_t       n_rows,
    uint32_t       head_dim,
    uint32_t       rot_block,
    uint64_t       rot_seed,
    int            restore_mu,
    float         *dst_f32
) {
    size_t total = 0u;
    if (!src_packed || !dst_f32) return -1;
    if (xl_kvg_check_row_dims(n_rows, head_dim, rot_block, &total) != 0) return -1;
    const size_t n_blk = total / XL_KVG_GROUP;
    for (size_t blk = 0u; blk < n_blk; ++blk) {
        xl_kvg_q3_unpack_block_f32(src_packed + blk * XL_KVG_Q3_BLK_BYTES, dst_f32 + blk * XL_KVG_GROUP);
    }
    if (rot_block != 0u) {
        if (xl_kvg_block_rot_inv_f32(dst_f32, n_rows, head_dim, rot_block, rot_seed) != 0) {
            return -3;
        }
    }
    if (mu && restore_mu) {
        for (uint32_t row = 0u; row < n_rows; ++row) {
            const size_t roff = (size_t)row * (size_t)head_dim;
            xl_kvg_add_mean_f32(dst_f32 + roff, mu, head_dim, dst_f32 + roff);
        }
    }
    return 0;
}

/* ============================================================================
 * 6. Castagnoli CRC32C & Hostile-Input-Safe XGV1 Calibration Table Format
 *    Wire-compatible with bahira/xeno core/xeno_kv_gauge.h XGV1.
 *    Header (24 B, little-endian):
 *      [0..3]   magic   = "XGV1" (0x31564758)
 *      [4..7]   version = 1
 *      [8..11]  n_rec   = number of layer records
 *      [12..15] flags   = bit0: has_mu_k, bit1: has_mu_v
 *      [16..19] pay_len = payload byte length following header
 *      [20..23] pay_crc = CRC32C(payload[0..pay_len])
 * ========================================================================== */

static inline uint32_t xl_kvg_crc32c(uint32_t init_crc, const uint8_t *buf, size_t len) {
    uint32_t crc = ~init_crc;
    for (size_t idx = 0u; idx < len; ++idx) {
        crc ^= (uint32_t)buf[idx];
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            const uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

typedef struct {
    int32_t   layer_id;
    uint32_t  n_kv;
    uint32_t  head_dim;
    float    *mu_k;
    float    *mu_v;
} XlKvgXgv1Record;

typedef struct {
    uint32_t         n_records;
    uint32_t         flags;
    XlKvgXgv1Record *records;
} XlKvgXgv1Table;

static inline void xl_kvg_xgv1_free(XlKvgXgv1Table *tbl) {
    if (!tbl) return;
    if (tbl->records) {
        for (uint32_t idx = 0u; idx < tbl->n_records; ++idx) {
            free(tbl->records[idx].mu_k);
            free(tbl->records[idx].mu_v);
        }
        free(tbl->records);
    }
    memset(tbl, 0, sizeof(*tbl));
}

static inline int xl_kvg_cmp_i32(const void *lhs, const void *rhs) {
    const int32_t va = *(const int32_t *)lhs;
    const int32_t vb = *(const int32_t *)rhs;
    return (va > vb) - (va < vb);
}

static inline int xl_kvg_has_dup_layer_ids(const int32_t *layer_ids, uint32_t n_rec) {
    if (n_rec <= 1u) return 0;
    int32_t *sorted = (int32_t *)malloc((size_t)n_rec * sizeof(int32_t));
    if (!sorted) return -1;
    memcpy(sorted, layer_ids, (size_t)n_rec * sizeof(int32_t));
    qsort(sorted, (size_t)n_rec, sizeof(int32_t), xl_kvg_cmp_i32);
    int dup = 0;
    for (uint32_t idx = 1u; idx < n_rec; ++idx) {
        if (sorted[idx] == sorted[idx - 1u]) {
            dup = 1;
            break;
        }
    }
    free(sorted);
    return dup;
}

static inline int xl_kvg_xgv1_serialize(
    const XlKvgXgv1Table *tbl,
    uint8_t             **out_buf,
    size_t               *out_len
) {
    if (!tbl || !out_buf || !out_len) return -1;
    if (tbl->n_records > XL_KVG_XGV1_MAX_REC) return -1;
    if (tbl->n_records > 0u && !tbl->records) return -1;
    const uint32_t flags = tbl->flags & (XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V);
    if (tbl->flags != flags) return -1;
    if (tbl->n_records > 0u && flags == 0u) return -1;

    if (tbl->n_records > 1u) {
        int32_t *lids = (int32_t *)malloc((size_t)tbl->n_records * sizeof(int32_t));
        if (!lids) return -3;
        for (uint32_t idx = 0u; idx < tbl->n_records; ++idx) {
            lids[idx] = tbl->records[idx].layer_id;
        }
        const int dup = xl_kvg_has_dup_layer_ids(lids, tbl->n_records);
        free(lids);
        if (dup < 0) return -3;
        if (dup > 0) return -2;
    }

    size_t pay_len = 0u;
    for (uint32_t idx = 0u; idx < tbl->n_records; ++idx) {
        const XlKvgXgv1Record *rec = &tbl->records[idx];
        if (rec->n_kv == 0u || rec->head_dim == 0u ||
            rec->n_kv > XL_KVG_XGV1_MAX_DIM || rec->head_dim > XL_KVG_XGV1_MAX_DIM) {
            return -2;
        }
        const size_t nelem = (size_t)rec->n_kv * (size_t)rec->head_dim;
        if (nelem > (SIZE_MAX / (2u * sizeof(float)))) return -2;
        const size_t fbytes = nelem * sizeof(float);
        size_t rbytes = XL_KVG_XGV1_REC_HDR;
        if ((flags & XL_KVG_XGV1_FLAG_K) != 0u) {
            if (!rec->mu_k) return -2;
            rbytes += fbytes;
        }
        if ((flags & XL_KVG_XGV1_FLAG_V) != 0u) {
            if (!rec->mu_v) return -2;
            rbytes += fbytes;
        }
        if (pay_len > (size_t)UINT32_MAX - rbytes) return -2;
        pay_len += rbytes;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)XL_KVG_XGV1_HDR_SZ + pay_len);
    if (!buf) return -3;

    size_t off = XL_KVG_XGV1_HDR_SZ;
    for (uint32_t idx = 0u; idx < tbl->n_records; ++idx) {
        const XlKvgXgv1Record *rec = &tbl->records[idx];
        const size_t fbytes = (size_t)rec->n_kv * (size_t)rec->head_dim * sizeof(float);
        xl_kvg_wr_u32_le(buf + off + 0u, (uint32_t)rec->layer_id);
        xl_kvg_wr_u32_le(buf + off + 4u, rec->n_kv);
        xl_kvg_wr_u32_le(buf + off + 8u, rec->head_dim);
        off += XL_KVG_XGV1_REC_HDR;
        if ((flags & XL_KVG_XGV1_FLAG_K) != 0u) {
            memcpy(buf + off, rec->mu_k, fbytes);
            off += fbytes;
        }
        if ((flags & XL_KVG_XGV1_FLAG_V) != 0u) {
            memcpy(buf + off, rec->mu_v, fbytes);
            off += fbytes;
        }
    }

    const uint32_t crc = (pay_len > 0u) ? xl_kvg_crc32c(0u, buf + XL_KVG_XGV1_HDR_SZ, pay_len) : 0u;
    xl_kvg_wr_u32_le(buf + 0u,  XL_KVG_XGV1_MAGIC);
    xl_kvg_wr_u32_le(buf + 4u,  XL_KVG_XGV1_VERSION);
    xl_kvg_wr_u32_le(buf + 8u,  tbl->n_records);
    xl_kvg_wr_u32_le(buf + 12u, flags);
    xl_kvg_wr_u32_le(buf + 16u, (uint32_t)pay_len);
    xl_kvg_wr_u32_le(buf + 20u, crc);

    *out_buf = buf;
    *out_len = (size_t)XL_KVG_XGV1_HDR_SZ + pay_len;
    return 0;
}

static inline int xl_kvg_xgv1_deserialize(
    const uint8_t  *buf,
    size_t          len,
    XlKvgXgv1Table *out_tbl
) {
    if (!buf || !out_tbl || len < XL_KVG_XGV1_HDR_SZ) return -1;
    memset(out_tbl, 0, sizeof(*out_tbl));

    const uint32_t magic   = xl_kvg_rd_u32_le(buf + 0u);
    const uint32_t version = xl_kvg_rd_u32_le(buf + 4u);
    const uint32_t n_rec   = xl_kvg_rd_u32_le(buf + 8u);
    const uint32_t flags   = xl_kvg_rd_u32_le(buf + 12u);
    const uint32_t pay_len = xl_kvg_rd_u32_le(buf + 16u);
    const uint32_t pay_crc = xl_kvg_rd_u32_le(buf + 20u);

    if (magic != XL_KVG_XGV1_MAGIC || version != XL_KVG_XGV1_VERSION) return -2;
    if (n_rec > XL_KVG_XGV1_MAX_REC) return -2;
    if ((flags & ~(XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V)) != 0u) return -2;
    if (n_rec > 0u && flags == 0u) return -2;
    if ((size_t)pay_len != len - XL_KVG_XGV1_HDR_SZ) return -3;

    const uint32_t got_crc = (pay_len > 0u) ? xl_kvg_crc32c(0u, buf + XL_KVG_XGV1_HDR_SZ, pay_len) : 0u;
    if (got_crc != pay_crc) return -4;

    if (n_rec == 0u) {
        if (pay_len != 0u) return -5;
        out_tbl->flags = flags;
        return 0;
    }

    XlKvgXgv1Record *recs = (XlKvgXgv1Record *)calloc((size_t)n_rec, sizeof(XlKvgXgv1Record));
    if (!recs) return -6;
    out_tbl->records = recs;
    out_tbl->n_records = n_rec;
    out_tbl->flags = flags;

    size_t off = XL_KVG_XGV1_HDR_SZ;
    for (uint32_t idx = 0u; idx < n_rec; ++idx) {
        if (len - off < XL_KVG_XGV1_REC_HDR) {
            xl_kvg_xgv1_free(out_tbl);
            return -5;
        }
        const int32_t  lid = (int32_t)xl_kvg_rd_u32_le(buf + off + 0u);
        const uint32_t nkv = xl_kvg_rd_u32_le(buf + off + 4u);
        const uint32_t hdim = xl_kvg_rd_u32_le(buf + off + 8u);
        off += XL_KVG_XGV1_REC_HDR;

        if (nkv == 0u || hdim == 0u || nkv > XL_KVG_XGV1_MAX_DIM || hdim > XL_KVG_XGV1_MAX_DIM) {
            xl_kvg_xgv1_free(out_tbl);
            return -5;
        }
        const size_t nelem = (size_t)nkv * (size_t)hdim;
        if (nelem > (SIZE_MAX / sizeof(float))) {
            xl_kvg_xgv1_free(out_tbl);
            return -5;
        }
        const size_t fbytes = nelem * sizeof(float);
        recs[idx].layer_id = lid;
        recs[idx].n_kv = nkv;
        recs[idx].head_dim = hdim;

        if ((flags & XL_KVG_XGV1_FLAG_K) != 0u) {
            if (len - off < fbytes) {
                xl_kvg_xgv1_free(out_tbl);
                return -5;
            }
            recs[idx].mu_k = (float *)malloc(fbytes);
            if (!recs[idx].mu_k) {
                xl_kvg_xgv1_free(out_tbl);
                return -6;
            }
            memcpy(recs[idx].mu_k, buf + off, fbytes);
            for (size_t pos = 0u; pos < nelem; ++pos) {
                if (!isfinite(recs[idx].mu_k[pos])) {
                    xl_kvg_xgv1_free(out_tbl);
                    return -7;
                }
            }
            off += fbytes;
        }
        if ((flags & XL_KVG_XGV1_FLAG_V) != 0u) {
            if (len - off < fbytes) {
                xl_kvg_xgv1_free(out_tbl);
                return -5;
            }
            recs[idx].mu_v = (float *)malloc(fbytes);
            if (!recs[idx].mu_v) {
                xl_kvg_xgv1_free(out_tbl);
                return -6;
            }
            memcpy(recs[idx].mu_v, buf + off, fbytes);
            for (size_t pos = 0u; pos < nelem; ++pos) {
                if (!isfinite(recs[idx].mu_v[pos])) {
                    xl_kvg_xgv1_free(out_tbl);
                    return -7;
                }
            }
            off += fbytes;
        }
    }
    if (off != len) {
        xl_kvg_xgv1_free(out_tbl);
        return -5;
    }
    if (n_rec > 1u) {
        int32_t *lids = (int32_t *)malloc((size_t)n_rec * sizeof(int32_t));
        if (!lids) {
            xl_kvg_xgv1_free(out_tbl);
            return -6;
        }
        for (uint32_t idx = 0u; idx < n_rec; ++idx) {
            lids[idx] = recs[idx].layer_id;
        }
        const int dup = xl_kvg_has_dup_layer_ids(lids, n_rec);
        free(lids);
        if (dup != 0) {
            xl_kvg_xgv1_free(out_tbl);
            return (dup < 0) ? -6 : -5;
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_KV_GAUGE_H */
