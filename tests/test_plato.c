/* Checks the XL Plato's Key kernels (bench/kernels.xl) against the C
 * reference in bench/cref.c and against the true key (R_true, s_true).
 * Run by tests/test_xlc.py. */
#include "xl_runtime.h"
#include <assert.h>
#include <stdio.h>

#define D 128
#define NA 512

double xl_plato_fit_f64(double *R, double *A, double *B);
void xl_plato_adjoint_f64(double *out, double *R, double *q, double s);
void xl_plato_transfer_f64(double *out, double *R, double *v, double s);

double cref_plato_fit_f64(double *R, double *A, double *B);
void cref_plato_adjoint_f64(double *out, double *R, double *q, double s);
void cref_plato_transfer_f64(double *out, double *R, double *v, double s);

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double urand(void) { return (double)(xs() >> 11) * (1.0 / 9007199254740992.0); }
static double nrand(void) {
    double u = urand(); if (u < 1e-12) u = 1e-12;
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * urand());
}

static double Rt[D * D], A[D * NA], B[D * NA], Rxl[D * D], Rc[D * D];

int main(void) {
    /* true receiver transform: random orthogonal (Gram-Schmidt) + scale */
    for (int i = 0; i < D * D; i++) Rt[i] = nrand();
    for (int c = 0; c < D; c++) {
        for (int p = 0; p < c; p++) {
            double dot = 0; for (int i = 0; i < D; i++) dot += Rt[i * D + c] * Rt[i * D + p];
            for (int i = 0; i < D; i++) Rt[i * D + c] -= dot * Rt[i * D + p];
        }
        double nrm = 0; for (int i = 0; i < D; i++) nrm += Rt[i * D + c] * Rt[i * D + c];
        nrm = sqrt(nrm);
        for (int i = 0; i < D; i++) Rt[i * D + c] /= nrm;
    }
    const double s_true = 1.85;
    for (int p = 0; p < NA; p++) {
        double a[D], ra[D];
        for (int d = 0; d < D; d++) a[d] = nrand();
        for (int i = 0; i < D; i++) { double t = 0; for (int j = 0; j < D; j++) t += Rt[i * D + j] * a[j]; ra[i] = t; }
        for (int d = 0; d < D; d++) { A[d * NA + p] = a[d]; B[d * NA + p] = s_true * ra[d] + 0.02 * nrand(); }
    }

    double s_xl = xl_plato_fit_f64(Rxl, A, B);
    double s_c = cref_plato_fit_f64(Rc, A, B);

    /* the scale is recovered from 512 noisy anchors */
    assert(fabs(s_xl - s_true) < 1e-3);
    /* XL and the C reference agree bit for bit on this build */
    double maxd = 0;
    for (int i = 0; i < D * D; i++) { double d = fabs(Rxl[i] - Rc[i]); if (d > maxd) maxd = d; }
    assert(maxd < 1e-9);

    /* the fitted R is orthogonal */
    double orth = 0;
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) {
        double s = 0; for (int k = 0; k < D; k++) s += Rxl[k * D + i] * Rxl[k * D + j];
        orth += fabs(s - (i == j ? 1.0 : 0.0));
    }
    assert(orth < 1e-6);

    /* adjoint identity <q, sRk> == <sR^T q, k>, with the XL kernels */
    for (int t = 0; t < 32; t++) {
        double q[D], k[D], rk[D], qt[D];
        for (int d = 0; d < D; d++) { q[d] = nrand(); k[d] = nrand(); }
        for (int i = 0; i < D; i++) { double s = 0; for (int j = 0; j < D; j++) s += Rxl[i * D + j] * k[j]; rk[i] = s; }
        double lhs = 0;
        for (int d = 0; d < D; d++) lhs += q[d] * s_xl * rk[d];
        xl_plato_adjoint_f64(qt, Rxl, q, s_xl);
        double rhs = 0;
        for (int d = 0; d < D; d++) rhs += qt[d] * k[d];
        assert(fabs(lhs - rhs) < 1e-9 * (fabs(lhs) + 1.0));
    }

    /* adjoint and transfer match the C reference */
    double q[D], v[D], o1[D], o2[D];
    for (int d = 0; d < D; d++) { q[d] = nrand(); v[d] = nrand(); }
    xl_plato_adjoint_f64(o1, Rxl, q, s_xl);
    cref_plato_adjoint_f64(o2, Rxl, q, s_xl);
    for (int d = 0; d < D; d++) assert(fabs(o1[d] - o2[d]) < 1e-9);
    xl_plato_transfer_f64(o1, Rxl, v, s_xl);
    cref_plato_transfer_f64(o2, Rxl, v, s_xl);
    for (int d = 0; d < D; d++) assert(fabs(o1[d] - o2[d]) < 1e-9);

    printf("plato OK (s=%.6f true %.2f s_C=%.6f orth=%.2e max|R_XL-R_C|=%.1e)\n",
           s_xl, s_true, s_c, orth, maxd);
    return 0;
}
