/* XL v0.4 - Zero-Materialization xeno_v7<M, N> & XPv4 Dual-Bound Pruning.
 *
 * Distilled from bahira/xeno-2765 (XENO-SIMD v7) & HYPERION-X (XPv4).
 * Dependency-free C99 with guarded AVX2 / ARM NEON / scalar paths.
 */
#ifndef XL_V04_H
#define XL_V04_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "xl_runtime.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(_MSC_VER)
#define XL_ALIGN64 __declspec(align(64))
#else
#define XL_ALIGN64 __attribute__((aligned(64)))
#endif

typedef struct XL_ALIGN64 xl_xeno_v7_row {
  uint8_t exp_lut[16];
  uint8_t *packed_nibbles;
  uint8_t *sign_mant;
  uint8_t *escape_exps;
  size_t n;
} xl_xeno_v7_row;

static inline uint16_t xl_f32_to_bf16_bits(float x) {
  uint32_t u = xl_bits_f32(x);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return (uint16_t)(u >> 16);
}

static inline float xl_bf16_bits_to_f32(uint16_t h) {
  return xl_from_bits_f32((uint32_t)h << 16);
}

static inline void xl_xeno_v7_encode_row(xl_xeno_v7_row *row, const float *weights, size_t n) {
  if (!row || !row->packed_nibbles || !row->sign_mant || !row->escape_exps || (n > 0 && !weights)) {
    return;
  }
  if (n == 0) {
    row->n = 0;
    memset(row->exp_lut, 0, sizeof(row->exp_lut));
    return;
  }
  uint32_t hist[256];
  memset(hist, 0, sizeof(hist));
  for (size_t j = 0; j < n; ++j) {
    uint16_t h = xl_f32_to_bf16_bits(weights[j]);
    uint8_t e = (uint8_t)((h >> 7) & 0xFFu);
    hist[e]++;
  }
  uint8_t top_exp[15];
  bool used[256];
  memset(used, 0, sizeof(used));
  for (int k = 0; k < 15; ++k) {
    uint32_t best_c = 0;
    int best_e = 0;
    for (int e = 0; e < 256; ++e) {
      if (!used[e] && hist[e] > best_c) {
        best_c = hist[e];
        best_e = e;
      }
    }
    used[best_e] = true;
    top_exp[k] = (uint8_t)best_e;
    row->exp_lut[k] = (uint8_t)best_e;
  }
  row->exp_lut[15] = 0;
  row->n = n;
  memset(row->packed_nibbles, 0, (n + 1) / 2);
  memset(row->escape_exps, 0, n);

  for (size_t j = 0; j < n; ++j) {
    uint16_t h = xl_f32_to_bf16_bits(weights[j]);
    uint8_t e = (uint8_t)((h >> 7) & 0xFFu);
    uint8_t sm = (uint8_t)(((h >> 8) & 0x80u) | (h & 0x7Fu));
    row->sign_mant[j] = sm;
    uint8_t idx = 15u;
    for (uint8_t k = 0; k < 15u; ++k) {
      if (top_exp[k] == e) {
        idx = k;
        break;
      }
    }
    if (idx == 15u) {
      row->escape_exps[j] = e;
    }
    if ((j & 1u) == 0u) {
      row->packed_nibbles[j >> 1] = idx;
    } else {
      row->packed_nibbles[j >> 1] |= (uint8_t)(idx << 4);
    }
  }
}

static inline float xl_xeno_v7_dot_row(const xl_xeno_v7_row *row, const float *x) {
  if (!row || !x || row->n == 0 || !row->packed_nibbles || !row->sign_mant || !row->escape_exps) {
    return 0.0f;
  }
  const size_t n = row->n;
  float acc = 0.0f;
  size_t j = 0;

#if defined(__AVX2__)
  __m256 vsum = _mm256_setzero_ps();
  __m128i lut128 = _mm_loadu_si128((const __m128i *)row->exp_lut);
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m256i mask_esc = _mm256_set1_epi32(0x0F);
  const __m256i mask_sign = _mm256_set1_epi32(0x80);
  const __m256i mask_mant = _mm256_set1_epi32(0x7F);

  for (; j + 16 <= n; j += 16) {
    uint64_t nib8;
    memcpy(&nib8, row->packed_nibbles + (j >> 1), sizeof(nib8));
    __m128i packed = _mm_cvtsi64_si128((long long)nib8);
    __m128i lo = _mm_and_si128(packed, mask_lo);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
    __m128i idx16 = _mm_unpacklo_epi8(lo, hi);
    __m128i exp16 = _mm_shuffle_epi8(lut128, idx16);

    __m256i vidx0 = _mm256_cvtepu8_epi32(idx16);
    __m256i vexp0 = _mm256_cvtepu8_epi32(exp16);
    __m256i vesc0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(row->escape_exps + j)));
    __m256i is_esc0 = _mm256_cmpeq_epi32(vidx0, mask_esc);
    vexp0 = _mm256_blendv_epi8(vexp0, vesc0, is_esc0);

    __m256i vsm0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(row->sign_mant + j)));
    __m256i s0 = _mm256_slli_epi32(_mm256_and_si256(vsm0, mask_sign), 24);
    __m256i m0 = _mm256_slli_epi32(_mm256_and_si256(vsm0, mask_mant), 16);
    __m256i e0 = _mm256_slli_epi32(vexp0, 23);
    __m256 w0 = _mm256_castsi256_ps(_mm256_or_si256(s0, _mm256_or_si256(e0, m0)));
    vsum = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j), vsum);

    __m128i idx_hi8 = _mm_srli_si128(idx16, 8);
    __m128i exp_hi8 = _mm_srli_si128(exp16, 8);
    __m256i vidx1 = _mm256_cvtepu8_epi32(idx_hi8);
    __m256i vexp1 = _mm256_cvtepu8_epi32(exp_hi8);
    __m256i vesc1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(row->escape_exps + j + 8)));
    __m256i is_esc1 = _mm256_cmpeq_epi32(vidx1, mask_esc);
    vexp1 = _mm256_blendv_epi8(vexp1, vesc1, is_esc1);

    __m256i vsm1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(row->sign_mant + j + 8)));
    __m256i s1 = _mm256_slli_epi32(_mm256_and_si256(vsm1, mask_sign), 24);
    __m256i m1 = _mm256_slli_epi32(_mm256_and_si256(vsm1, mask_mant), 16);
    __m256i e1 = _mm256_slli_epi32(vexp1, 23);
    __m256 w1 = _mm256_castsi256_ps(_mm256_or_si256(s1, _mm256_or_si256(e1, m1)));
    vsum = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + j + 8), vsum);
  }
  float lanes[8];
  _mm256_storeu_ps(lanes, vsum);
  for (int k = 0; k < 8; ++k) acc += lanes[k];
#endif

  for (; j < n; ++j) {
    uint8_t byte = row->packed_nibbles[j >> 1];
    uint8_t idx = (j & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    uint8_t e = (idx == 15u) ? row->escape_exps[j] : row->exp_lut[idx];
    uint8_t sm = row->sign_mant[j];
    uint16_t h = (uint16_t)((((uint16_t)(sm & 0x80u)) << 8) | ((uint16_t)e << 7) | (sm & 0x7Fu));
    acc += xl_bf16_bits_to_f32(h) * x[j];
  }
  return acc;
}

static inline void xl_xeno_v7_gemv(float *y, const xl_xeno_v7_row *rows, size_t m, const float *x) {
  if (!y || !rows || !x) return;
  for (size_t i = 0; i < m; ++i) {
    y[i] = xl_xeno_v7_dot_row(&rows[i], x);
  }
}

#define XL_XPV4_CHUNK_SIZE 16
#define XL_XPV4_CHUNKS_PER_PAGE 16
#define XL_XPV4_PAGE_SIZE 256

typedef struct XL_ALIGN64 xl_xpv4_chunk {
  float *b_min;
  float *b_max;
  float *centroid;
  float radius;
  size_t count;
} xl_xpv4_chunk;

typedef struct XL_ALIGN64 xl_xpv4_superpage {
  float *p_min;
  float *p_max;
  float *centroid;
  float radius;
  xl_xpv4_chunk chunks[XL_XPV4_CHUNKS_PER_PAGE];
  size_t num_chunks;
  size_t vec_offset;
  size_t vec_count;
} xl_xpv4_superpage;

static inline float xl_xpv4_dual_ub(
    const float *b_min, const float *b_max, const float *centroid,
    float radius, const float *q, float q_norm, size_t d) {
  float ub_box = 0.0f;
  float dot_c = 0.0f;
  for (size_t k = 0; k < d; ++k) {
    float qk = q[k];
    float prod = (qk >= 0.0f) ? (qk * b_max[k]) : (qk * b_min[k]);
    ub_box += prod;
    dot_c += qk * centroid[k];
  }
  float ub_ball = dot_c + q_norm * radius;
  float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
  return (ub >= 0.0f) ? (ub * (1.0f + 1e-6f)) : (ub * (1.0f - 1e-6f));
}

static inline size_t xl_xpv4_topk_pruned(
    int32_t *out_idx, float *out_val, size_t k,
    const float *db, const xl_xpv4_superpage *pages, size_t num_pages,
    const float *q, size_t d, size_t *out_eval_count) {
  if (out_eval_count) *out_eval_count = 0;
  if (k == 0 || !out_idx || !out_val || !q || (num_pages > 0 && (!db || !pages))) {
    return 0;
  }
  for (size_t i = 0; i < k; ++i) {
    out_idx[i] = -1;
    out_val[i] = -INFINITY;
  }
  float q_sq = 0.0f;
  for (size_t j = 0; j < d; ++j) q_sq += q[j] * q[j];
  float q_norm = sqrtf(q_sq);

  size_t evals = 0;
  for (size_t p = 0; p < num_pages; ++p) {
    const xl_xpv4_superpage *sp = &pages[p];
    if (!sp->p_min || !sp->p_max || !sp->centroid) continue;
    float tau = out_val[k - 1];
    float ub_page = xl_xpv4_dual_ub(sp->p_min, sp->p_max, sp->centroid, sp->radius, q, q_norm, d);
    if (ub_page < tau) continue;

    size_t n_chunks = sp->num_chunks <= XL_XPV4_CHUNKS_PER_PAGE ? sp->num_chunks : XL_XPV4_CHUNKS_PER_PAGE;
    for (size_t c = 0; c < n_chunks; ++c) {
      const xl_xpv4_chunk *ch = &sp->chunks[c];
      if (!ch->b_min || !ch->b_max || !ch->centroid) continue;
      tau = out_val[k - 1];
      float ub_chunk = xl_xpv4_dual_ub(ch->b_min, ch->b_max, ch->centroid, ch->radius, q, q_norm, d);
      if (ub_chunk < tau) continue;

      size_t ch_count = ch->count <= XL_XPV4_CHUNK_SIZE ? ch->count : XL_XPV4_CHUNK_SIZE;
      size_t base_vec = sp->vec_offset + c * XL_XPV4_CHUNK_SIZE;
      for (size_t v = 0; v < ch_count; ++v) {
        size_t vec_id = base_vec + v;
        const float *row = db + vec_id * d;
        float score = 0.0f;
        for (size_t j = 0; j < d; ++j) score += row[j] * q[j];
        evals++;
        if (score > out_val[k - 1]) {
          size_t pos = k - 1;
          while (pos > 0 && score > out_val[pos - 1]) {
            out_val[pos] = out_val[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            --pos;
          }
          out_val[pos] = score;
          out_idx[pos] = (int32_t)vec_id;
        }
      }
    }
  }
  if (out_eval_count) *out_eval_count = evals;
  return evals;
}

#endif /* XL_V04_H */
