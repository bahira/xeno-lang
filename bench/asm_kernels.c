/* Hand-written AVX2 assembly for a subset of the benchmark kernels.
 *
 * Inline asm (with operands) instead of a .S file so the same code works with
 * the Windows and System V calling conventions. Each function mirrors the XL
 * kernel signature plus an explicit length, so the length always comes from
 * the manifest and never from a duplicated constant.
 *
 * Every kernel here is checked against the C reference in tests/test_asm.c.
 */
#include <immintrin.h>
#include <stddef.h>

/* acc += a[i] * b[i], 8 lanes at a time */
float asm_dot_f32(const float *a, const float *b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __asm__ volatile(
            "vmovups (%[a]), %%ymm0\n\t"
            "vmulps  (%[b]), %%ymm0, %%ymm0\n\t"
            "vaddps  %%ymm0, %[acc], %[acc]\n\t"
            : [acc] "+x"(acc)
            : [a] "r"(a + i), [b] "r"(b + i)
            : "ymm0", "memory");
    }
    float s[8];
    _mm256_storeu_ps(s, acc);
    float r = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

/* out[i] = max(in[i], 0) */
void asm_relu_f32(float *out, const float *in, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __asm__ volatile(
            "vmovups (%[in]), %%ymm0\n\t"
            "vxorps  %%ymm1, %%ymm1, %%ymm1\n\t"
            "vmaxps  %%ymm1, %%ymm0, %%ymm0\n\t"
            "vmovups %%ymm0, (%[out])\n\t"
            :
            : [in] "r"(in + i), [out] "r"(out + i)
            : "ymm0", "ymm1", "memory");
    }
    for (; i < n; ++i) out[i] = in[i] > 0.0f ? in[i] : 0.0f;
}

/* y[i] += a * x[i] */
void asm_axpy_f32(float *y, const float *x, float a, size_t n) {
    __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __asm__ volatile(
            "vmovups     (%[x]), %%ymm0\n\t"
            "vfmadd213ps (%[y]), %[va], %%ymm0\n\t"
            "vmovups     %%ymm0, (%[y])\n\t"
            :
            : [x] "r"(x + i), [y] "r"(y + i), [va] "x"(va)
            : "ymm0", "memory");
    }
    for (; i < n; ++i) y[i] += a * x[i];
}
