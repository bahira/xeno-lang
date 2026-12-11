#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../runtime/xl_v04.h"

static float rng_f32(uint32_t *s) {
  *s = xl_lcg_next(*s);
  return ((float)(int32_t)(*s) / 2147483648.0f);
}

int main(void) {
  uint32_t s = 20261211u;
  enum { M = 16, N = 64 };
  float W[M * N], refW[M * N], x[N], y[M];
  uint8_t nib[M * (N / 2)], sm[M * N], esc[M * N];
  xl_xeno_v7_row rows[M];
  for (size_t j = 0; j < N; ++j) x[j] = rng_f32(&s);
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      float w = rng_f32(&s) * 0.25f * ((j % 29) == 0 ? 32.0f : 1.0f);
      W[i * N + j] = w;
      refW[i * N + j] = xl_bf16_bits_to_f32(xl_f32_to_bf16_bits(w));
    }
    rows[i].packed_nibbles = nib + i * (N / 2);
    rows[i].sign_mant = sm + i * N;
    rows[i].escape_exps = esc + i * N;
    xl_xeno_v7_encode_row(&rows[i], W + i * N, N);
  }
  xl_xeno_v7_gemv(y, rows, M, x);
  float max_err = 0.0f;
  for (size_t i = 0; i < M; ++i) {
    float r = 0.0f;
    for (size_t j = 0; j < N; ++j) r += refW[i * N + j] * x[j];
    float e = fabsf(y[i] - r);
    if (e > max_err) max_err = e;
  }
  if (max_err > 1e-4f) return 1;

  enum { P = 2, D = 16, K = 2, TOT = P * XL_XPV4_PAGE_SIZE };
  float *db = (float *)calloc(TOT * D, sizeof(float));
  xl_xpv4_superpage pages[P];
  for (size_t p = 0; p < P; ++p) {
    xl_xpv4_superpage *sp = &pages[p];
    sp->p_min = (float *)malloc(D * 4); sp->p_max = (float *)malloc(D * 4); sp->centroid = (float *)calloc(D, 4);
    for (size_t d = 0; d < D; ++d) { sp->p_min[d] = INFINITY; sp->p_max[d] = -INFINITY; }
    sp->num_chunks = XL_XPV4_CHUNKS_PER_PAGE; sp->vec_offset = p * XL_XPV4_PAGE_SIZE; sp->vec_count = XL_XPV4_PAGE_SIZE;
    for (size_t c = 0; c < XL_XPV4_CHUNKS_PER_PAGE; ++c) {
      xl_xpv4_chunk *ch = &sp->chunks[c];
      ch->b_min = (float *)malloc(D * 4); ch->b_max = (float *)malloc(D * 4); ch->centroid = (float *)calloc(D, 4);
      ch->count = XL_XPV4_CHUNK_SIZE;
      for (size_t d = 0; d < D; ++d) { ch->b_min[d] = INFINITY; ch->b_max[d] = -INFINITY; }
      for (size_t v = 0; v < XL_XPV4_CHUNK_SIZE; ++v) {
        size_t vid = sp->vec_offset + c * XL_XPV4_CHUNK_SIZE + v;
        for (size_t d = 0; d < D; ++d) {
          float val = (p == 1 && c == 3 && d == 0) ? 8.0f : (rng_f32(&s) * 0.1f - (float)p);
          db[vid * D + d] = val;
          if (val < ch->b_min[d]) ch->b_min[d] = val;
          if (val > ch->b_max[d]) ch->b_max[d] = val;
          if (val < sp->p_min[d]) sp->p_min[d] = val;
          if (val > sp->p_max[d]) sp->p_max[d] = val;
          ch->centroid[d] += val; sp->centroid[d] += val;
        }
      }
      for (size_t d = 0; d < D; ++d) ch->centroid[d] /= 16.0f;
      float r2 = 0.0f;
      for (size_t v = 0; v < XL_XPV4_CHUNK_SIZE; ++v) {
        float d2 = 0.0f;
        for (size_t d = 0; d < D; ++d) { float df = db[(sp->vec_offset + c * 16 + v) * D + d] - ch->centroid[d]; d2 += df * df; }
        if (d2 > r2) r2 = d2;
      }
      ch->radius = sqrtf(r2);
    }
    for (size_t d = 0; d < D; ++d) sp->centroid[d] /= 256.0f;
    float pr2 = 0.0f;
    for (size_t v = 0; v < 256; ++v) {
      float d2 = 0.0f;
      for (size_t d = 0; d < D; ++d) { float df = db[(sp->vec_offset + v) * D + d] - sp->centroid[d]; d2 += df * df; }
      if (d2 > pr2) pr2 = d2;
    }
    sp->radius = sqrtf(pr2);
  }
  float q[D]; for (size_t d = 0; d < D; ++d) q[d] = 0.0f; q[0] = 1.0f;
  int32_t ti[K], bi[K] = {-1, -1}; float tv[K], bv[K] = {-INFINITY, -INFINITY}; size_t evals = 0;
  xl_xpv4_topk_pruned(ti, tv, K, db, pages, P, q, D, &evals);
  for (size_t vid = 0; vid < TOT; ++vid) {
    float sc = 0.0f; for (size_t d = 0; d < D; ++d) sc += db[vid * D + d] * q[d];
    if (sc > bv[0]) { bv[1] = bv[0]; bi[1] = bi[0]; bv[0] = sc; bi[0] = (int32_t)vid; }
    else if (sc > bv[1]) { bv[1] = sc; bi[1] = (int32_t)vid; }
  }
  free(db);
  if (ti[0] != bi[0] || evals >= TOT / 2) return 1;
  printf("PASS v0.4 err=%g evals=%zu/%d\n", max_err, evals, TOT);
  return 0;
}
