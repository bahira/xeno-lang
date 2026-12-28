#!/usr/bin/env python3
"""XPv4 retrieval library tests: lib/xpv4.xl against bench/cref.c.

Run: python tests/test_xpv4.py
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

DRIVER = r"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

void cref_xpv4_topk_f32(int *idx, float *score, float *db, float *query);
uint32_t cref_hamming64_sketch_f32(uint64_t *out, float *in);

void xl_xpv4_topk_bb(int32_t *idx, float *score, int32_t *visited, float *db, float *query);
void xl_xpv4_reorder(float *db_out, int32_t *order, float *db_in);
void xl_xpv4_topk_bb_mapped(int32_t *idx, float *score, int32_t *visited, float *db, float *query, int32_t *order);
void xl_xpv4_page_bounds(float *lo, float *hi, float *db);
void xl_xpv4_topk_prepared(int32_t *idx, float *score, int32_t *visited, float *db, float *query, float *lo, float *hi);
uint32_t xl_hamming64_sketch(uint64_t *out, float *in);
uint32_t xl_hamming_dist64(uint64_t *a, uint64_t *b);
uint64_t xl_m61_reduce(uint64_t x);
uint64_t xl_m61_mul(uint64_t a, uint64_t b);
uint64_t xl_m61_hash(uint64_t x);

#define D 64
#define ROWS 1024
#define PAGES 16
#define HN 32768
#define HW (HN / 64)
#define M61P 2305843009213693951ULL
#define M61C 2177342782468422681ULL

static uint32_t rng = 12345u;
static uint32_t next_u32(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static float next_f32(void) { return (float)((int)(next_u32() >> 8) % 2001 - 1000) / 1000.0f; }

/* independent reference: 128-bit product, exact modulo */
static uint64_t m61_ref(uint64_t a, uint64_t b) {
    return (uint64_t)(((unsigned __int128)(a % M61P) * (b % M61P)) % M61P);
}

int main(void) {
    static float db[ROWS * D], q[D];
    static int cidx[8], xidx[8];
    static float cscore[8], xscore[8];
    int visited[1];
    int total_visited = 0, pruned_queries = 0;

    /* clustered database: rows of a page sit near the page centre, so the
       per-page AABB is tight and branch-and-bound can actually prune. */
    for (int p = 0; p < PAGES; p++) {
        float c[D];
        for (int d = 0; d < D; d++) c[d] = next_f32();
        for (int r = 0; r < ROWS / PAGES; r++)
            for (int d = 0; d < D; d++)
                db[(p * (ROWS / PAGES) + r) * D + d] = c[d] + 0.05f * next_f32();
    }

    for (int t = 0; t < 50; t++) {
        for (int d = 0; d < D; d++) q[d] = next_f32();
        cref_xpv4_topk_f32(cidx, cscore, db, q);
        xl_xpv4_topk_bb(xidx, xscore, visited, db, q);
        total_visited += visited[0];
        if (visited[0] < PAGES) pruned_queries++;
        for (int j = 0; j < 8; j++) {
            if (cidx[j] != xidx[j]) {
                printf("topk idx mismatch q=%d j=%d cref=%d xl=%d\n", t, j, cidx[j], xidx[j]);
                return 1;
            }
            /* the indices are the contract; the score may differ in the last
               bit because the two dot loops round differently depending on the
               machine's ISA and gcc's contraction choices */
            if (fabsf(cscore[j] - xscore[j]) > 1e-4f * (1.0f + fabsf(cscore[j]))) {
                printf("topk score mismatch q=%d j=%d cref=%a xl=%a\n",
                       t, j, (double)cscore[j], (double)xscore[j]);
                return 2;
            }
        }
    }
    printf("topk: 50 queries parity, pages visited %d/%d, pruned queries %d\n",
           total_visited, 50 * PAGES, pruned_queries);
    if (pruned_queries == 0) { printf("branch-and-bound never pruned\n"); return 3; }

    /* IVF: reorder rows by a bijection, run the mapped top-k, and require the
       returned indices to be the ORIGINAL-space top-k exactly (the engine works
       in reordered space, the mapping must undo it). */
    static float db2[ROWS * D];
    static int32_t order[ROWS];
    for (int i = 0; i < ROWS; i++) order[i] = (i * 37 + 11) % ROWS; /* gcd(37,1024)=1 */
    xl_xpv4_reorder(db2, order, db);
    int mapped_ok = 0;
    for (int t = 0; t < 20; t++) {
        for (int d = 0; d < D; d++) q[d] = next_f32();
        cref_xpv4_topk_f32(cidx, cscore, db, q);
        xl_xpv4_topk_bb_mapped(xidx, xscore, visited, db2, q, order);
        int ok = 1;
        for (int j = 0; j < 8; j++) if (cidx[j] != xidx[j]) ok = 0;
        mapped_ok += ok;
    }
    printf("ivf: mapped top-k %d/20 exact vs original space\n", mapped_ok);
    if (mapped_ok != 20) return 12;

    /* prepared bounds computed once: same answer as the wrapper */
    static float plo[PAGES * D], phi[PAGES * D];
    xl_xpv4_page_bounds(plo, phi, db);
    int prep_ok = 0;
    for (int t = 0; t < 10; t++) {
        for (int d = 0; d < D; d++) q[d] = next_f32();
        cref_xpv4_topk_f32(cidx, cscore, db, q);
        xl_xpv4_topk_prepared(xidx, xscore, visited, db, q, plo, phi);
        int ok = 1;
        for (int j = 0; j < 8; j++) if (cidx[j] != xidx[j]) ok = 0;
        prep_ok += ok;
    }
    printf("prepared: top-k %d/10 exact\n", prep_ok);
    if (prep_ok != 10) return 13;

    static float in[HN];
    static uint64_t csk[HW], xsk[HW];
    for (int i = 0; i < HN; i++) in[i] = next_f32();
    uint32_t ct = cref_hamming64_sketch_f32(csk, in);
    uint32_t xt = xl_hamming64_sketch(xsk, in);
    if (ct != xt) { printf("hamming total %u != %u\n", ct, xt); return 4; }
    if (memcmp(csk, xsk, sizeof(csk)) != 0) { printf("hamming words differ\n"); return 5; }
    static uint64_t inv[HW];
    uint32_t hd_ref = 0;
    for (int w = 0; w < HW; w++) {
        inv[w] = ~csk[w];
        hd_ref += (uint32_t)__builtin_popcountll(csk[w] ^ inv[w]);
    }
    if (xl_hamming_dist64(csk, inv) != hd_ref) { printf("hamming distance differs\n"); return 6; }
    printf("hamming: total %u parity, distance %u\n", xt, hd_ref);

    static const uint64_t edges[] = {0, 1, 2, M61P - 1, M61P, M61P + 1, ~0ULL,
                                     (1ULL << 61), (1ULL << 62) + 7};
    int ne = (int)(sizeof(edges) / sizeof(edges[0]));
    int checks = 0;
    for (int i = 0; i < ne; i++) {
        if (xl_m61_reduce(edges[i]) != edges[i] % M61P) {
            printf("m61_reduce(%llu) differs\n", (unsigned long long)edges[i]);
            return 7;
        }
        for (int j = 0; j < ne; j++) {
            if (xl_m61_mul(edges[i], edges[j]) != m61_ref(edges[i], edges[j])) {
                printf("m61_mul edge %d,%d differs\n", i, j);
                return 8;
            }
            checks++;
        }
        if (xl_m61_hash(edges[i]) != m61_ref(edges[i], M61C)) {
            printf("m61_hash edge %d differs\n", i);
            return 9;
        }
        checks++;
    }
    for (int t = 0; t < 20000; t++) {
        uint64_t a = ((uint64_t)next_u32() << 32) | next_u32();
        uint64_t b = ((uint64_t)next_u32() << 32) | next_u32();
        if (xl_m61_mul(a, b) != m61_ref(a, b)) { printf("m61_mul random %d differs\n", t); return 10; }
        if (xl_m61_hash(a) != m61_ref(a, M61C)) { printf("m61_hash random %d differs\n", t); return 11; }
        checks += 2;
    }
    printf("m61: %d products parity (edges + 20000 random pairs)\n", checks);
    return 0;
}
"""

EXPORTS = {
    "xpv4_topk_bb", "xpv4_reorder", "xpv4_topk_bb_mapped",
    "xpv4_page_bounds", "xpv4_topk_prepared",
    "hamming64_sketch", "hamming_dist64", "m61_reduce", "m61_mul", "m61_hash",
    "hamming64_sketch_dyn", "hamming_dist64_dyn",
    "xpv4_page_bounds_dyn", "xpv4_reorder_dyn", "xpv4_topk_prepared_dyn",
}


class TestXpv4(unittest.TestCase):
    def test_parity_against_cref(self):
        with tempfile.TemporaryDirectory() as d:
            c = os.path.join(d, "xpv4.c")
            drv = os.path.join(d, "main.c")
            exe = os.path.join(d, "xpv4.exe" if os.name == "nt" else "xpv4")
            code, manifest, _ = xlc.compile_path(os.path.join(ROOT, "lib", "xpv4.xl"))
            self.assertEqual(EXPORTS, {m["name"] for m in manifest})
            with open(c, "w", encoding="utf-8") as f:
                f.write(code)
            with open(drv, "w", encoding="utf-8") as f:
                f.write(DRIVER)
            r = subprocess.run(
                # no FMA contraction and no auto-vectorization: both dots then
                # sum in the same order, so the bitwise score parity is a fair
                # contract (gcc 12+ vectorizes at -O2 and contracts by default,
                # and the vector width depends on the machine's ISA)
                ["gcc", "-std=c11", "-O2", "-ffp-contract=off",
                 "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
                 "-Wall", "-Wextra", "-Werror",
                 "-I", os.path.join(ROOT, "runtime"), c, drv,
                 os.path.join(ROOT, "bench", "cref.c"), "-lm", "-o", exe],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            run = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            print(run.stdout.strip())


if __name__ == "__main__":
    unittest.main()
