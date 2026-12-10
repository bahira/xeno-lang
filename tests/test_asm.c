/* Checks the hand-written AVX2 assembly subset (bench/asm_kernels.c) against
 * the C reference (bench/cref.c). Run by tests/test_xlc.py. */
#include "xl_runtime.h"
#include <assert.h>
#include <stdio.h>

#define N 32768

void cref_relu_f32(float *out, float *in);
void cref_axpy_f32(float *y, float *x, float a);
float cref_dot_f32(float *a, float *b);

void asm_relu_f32(float *out, const float *in, size_t n);
void asm_axpy_f32(float *y, const float *x, float a, size_t n);
float asm_dot_f32(const float *a, const float *b, size_t n);

static int close_enough(float a, float b, float tol) {
    return fabsf(a - b) <= tol * (fabsf(b) + 1e-6f);
}

int main(void) {
    static float x[N], y1[N], y2[N], o1[N], o2[N];
    for (size_t i = 0; i < N; ++i) {
        x[i] = (float)((int)(i * 2654435761u % 2001) - 1000) / 997.0f;
        y1[i] = y2[i] = x[i] * 0.5f;
    }

    /* relu is exact on both sides: bitwise equality */
    asm_relu_f32(o1, x, N);
    cref_relu_f32(o2, x);
    assert(memcmp(o1, o2, sizeof o1) == 0);

    /* axpy and dot may differ in the last bits (FMA, accumulation order) */
    asm_axpy_f32(y1, x, 1.25f, N);
    cref_axpy_f32(y2, x, 1.25f);
    long bad = 0;
    for (size_t i = 0; i < N; ++i)
        if (!close_enough(y1[i], y2[i], 1e-5f)) bad++;
    assert(bad == 0);

    float d1 = asm_dot_f32(x, x, N), d2 = cref_dot_f32(x, x);
    assert(close_enough(d1, d2, 1e-4f));

    printf("asm OK (dot %.6f vs %.6f)\n", (double)d1, (double)d2);
    return 0;
}
