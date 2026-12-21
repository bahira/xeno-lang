/* xpv4_unified_simd_kv_rag.c - Scalar single-threaded C99 Dual-Bound Pruning reference (no SIMD/OpenMP kernels) */
#define _POSIX_C_SOURCE 200809L /* clock_gettime / CLOCK_MONOTONIC under -std=c99 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define D 128
#define N (1U << 16)
#define CHUNK_SIZE 16
#define PAGE_SIZE 256
#define CHUNKS_PER_PAGE (PAGE_SIZE / CHUNK_SIZE)
#define NUM_CHUNKS (N / CHUNK_SIZE)
#define NUM_PAGES (N / PAGE_SIZE)

typedef struct {
    float l[D];
    float u[D];
    float center[D];
    float radius;
    float pad[3];
} DualBound;

static uint64_t rng_state = 0x2765128ULL;
static inline uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_uniform(void) { return (float)((splitmix64() >> 11) * (1.0 / 9007199254740992.0)); }
static double now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec; }

static inline float dot_c99(const float * restrict a, const float * restrict b) {
    float s = 0.0f; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s;
}
static inline float dual_ub_c99(const float * restrict q, float qn, const DualBound * restrict db) {
    float aabb = 0.0f, bdot = 0.0f;
    for (int d = 0; d < D; d++) {
        float qd = q[d], p1 = qd * db->l[d], p2 = qd * db->u[d];
        aabb += (p1 > p2) ? p1 : p2; bdot += qd * db->center[d];
    }
    float bub = bdot + qn * db->radius;
    return (aabb < bub) ? aabb : bub;
}

int main(void) {
    float *vecs = (float *)malloc((size_t)N * D * sizeof(float));
    DualBound *chunks = (DualBound *)calloc(NUM_CHUNKS, sizeof(DualBound));
    DualBound *pages = (DualBound *)calloc(NUM_PAGES, sizeof(DualBound));
    if (!vecs || !chunks || !pages) return 1;
    for (size_t i = 0; i < (size_t)N * D; i++) vecs[i] = rand_uniform() * 2.0f - 1.0f;
    for (uint32_t c = 0; c < NUM_CHUNKS; c++) {
        for (int d = 0; d < D; d++) { chunks[c].l[d] = 1e30f; chunks[c].u[d] = -1e30f; chunks[c].center[d] = 0.0f; }
        for (uint32_t k = 0; k < CHUNK_SIZE; k++) {
            const float *v = &vecs[((size_t)c * CHUNK_SIZE + k) * D];
            for (int d = 0; d < D; d++) {
                if (v[d] < chunks[c].l[d]) chunks[c].l[d] = v[d];
                if (v[d] > chunks[c].u[d]) chunks[c].u[d] = v[d];
                chunks[c].center[d] += v[d];
            }
        }
        for (int d = 0; d < D; d++) chunks[c].center[d] /= (float)CHUNK_SIZE;
        float r2 = 0.0f;
        for (uint32_t k = 0; k < CHUNK_SIZE; k++) {
            const float *v = &vecs[((size_t)c * CHUNK_SIZE + k) * D];
            float dist2 = 0.0f;
            for (int d = 0; d < D; d++) { float diff = v[d] - chunks[c].center[d]; dist2 += diff * diff; }
            if (dist2 > r2) r2 = dist2;
        }
        chunks[c].radius = sqrtf(r2) * (1.0f + 1e-5f);
    }
    for (uint32_t p = 0; p < NUM_PAGES; p++) {
        for (int d = 0; d < D; d++) { pages[p].l[d] = 1e30f; pages[p].u[d] = -1e30f; pages[p].center[d] = 0.0f; }
        for (uint32_t k = 0; k < PAGE_SIZE; k++) {
            const float *v = &vecs[((size_t)p * PAGE_SIZE + k) * D];
            for (int d = 0; d < D; d++) {
                if (v[d] < pages[p].l[d]) pages[p].l[d] = v[d];
                if (v[d] > pages[p].u[d]) pages[p].u[d] = v[d];
                pages[p].center[d] += v[d];
            }
        }
        for (int d = 0; d < D; d++) pages[p].center[d] /= (float)PAGE_SIZE;
        float r2 = 0.0f;
        for (uint32_t k = 0; k < PAGE_SIZE; k++) {
            const float *v = &vecs[((size_t)p * PAGE_SIZE + k) * D];
            float dist2 = 0.0f;
            for (int d = 0; d < D; d++) { float diff = v[d] - pages[p].center[d]; dist2 += diff * diff; }
            if (dist2 > r2) r2 = dist2;
        }
        pages[p].radius = sqrtf(r2) * (1.0f + 1e-5f);
    }
    float q[D]; float qn2 = 0.0f;
    for (int d = 0; d < D; d++) { q[d] = rand_uniform() * 2.0f - 1.0f; qn2 += q[d] * q[d]; }
    float qn = sqrtf(qn2);
    float exact_max = -1e30f; uint32_t exact_id = 0;
    for (uint32_t i = 0; i < N; i++) {
        float s = dot_c99(q, &vecs[(size_t)i * D]);
        if (s > exact_max) { exact_max = s; exact_id = i; }
    }
    double t0 = now_ns();
    float best = -1e30f; uint32_t best_id = 0, pruned_pages = 0, pruned_chunks = 0;
    for (uint32_t p = 0; p < NUM_PAGES; p++) {
        if (dual_ub_c99(q, qn, &pages[p]) < best) { pruned_pages++; continue; }
        for (uint32_t cp = 0; cp < CHUNKS_PER_PAGE; cp++) {
            uint32_t c = p * CHUNKS_PER_PAGE + cp;
            if (dual_ub_c99(q, qn, &chunks[c]) < best) { pruned_chunks++; continue; }
            for (uint32_t k = 0; k < CHUNK_SIZE; k++) {
                uint32_t id = c * CHUNK_SIZE + k;
                float s = dot_c99(q, &vecs[(size_t)id * D]);
                if (s > best) { best = s; best_id = id; }
            }
        }
    }
    double dt_us = (now_ns() - t0) / 1000.0;
    printf("XPv4 D=128 N=%u | exact_id=%u best_id=%u | recall=%s | latency=%.2f us | pruned_pages=%u/%u pruned_chunks=%u\n",
           N, exact_id, best_id, (exact_id == best_id) ? "100.0%" : "MISMATCH", dt_us, pruned_pages, NUM_PAGES, pruned_chunks);
    free(vecs); free(chunks); free(pages);
    return (exact_id == best_id) ? 0 : 1;
}
