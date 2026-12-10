#include "xl_runtime.h"
#include <assert.h>
#include <stdio.h>

static int probe_calls = 0;
static int probe(void) { ++probe_calls; return 5; }

int main(void) {
    /* bit reinterpretation round-trips */
    assert(xl_from_bits_f32(xl_bits_f32(1.5f)) == 1.5f);
    assert(xl_bits_f32(-0.0f) == 0x80000000u);

    /* PRNG differs per seed and is deterministic */
    assert(xl_lcg_next(0u) == 1013904223u);
    assert(xl_lcg_next(0u) != xl_lcg_next(1u));

    /* clamp */
    assert(xl_clamp(5.0f, 0.0f, 1.0f) == 1.0f);
    assert(xl_clamp(-5, 0, 1) == 0);
    assert(xl_clamp(0.5f, 0.0f, 1.0f) == 0.5f);
    assert(xl_clamp(2.5, 0.0, 1.0) == 1.0);

    /* clamp evaluates each argument exactly once */
    probe_calls = 0;
    assert(xl_clamp(probe(), 0, 10) == 5);
    assert(probe_calls == 1);

    /* popcount counts all 64 bits, not just the low 32 */
    assert(xl_popcount(0u) == 0);
    assert(xl_popcount(0xffffffffull) == 32);
    assert(xl_popcount((1ull << 40) | 3ull) == 3);

    /* activations are finite and match known values */
    assert(fabsf(xl_sigmoid_f(0.0f) - 0.5f) < 1e-6f);
    assert(fabs(xl_sigmoid_d(0.0) - 0.5) < 1e-12);
    assert(isfinite(xl_mish(1.0f)));
    assert(isfinite(xl_mish(-30.0f)));
    assert(isfinite(xl_swiglu(1.0f, 2.0f)));
    assert(fabsf(xl_normcdf(0.0f) - 0.5f) < 1e-6f);
    assert(xl_huber(0.0f) == 0.0f);
    assert(xl_huber(2.0f) == 1.5f);
    assert(fabsf(xl_smoothstep(0.5f) - 0.5f) < 1e-6f);
    assert(fabsf(xl_smootherstep(0.5f) - 0.5f) < 1e-6f);
    assert(xl_lorentz(0.0f) == 1.0f);

    /* fast exp stays close to libm on the documented range */
    for (float x = -8.0f; x <= 8.0f; x += 0.25f) {
        float a = xl_exp_fast(x), b = expf(x);
        assert(fabsf(a - b) <= 1e-6f * fabsf(b) + 1e-8f);
    }
    for (float x = -6.0f; x <= 6.0f; x += 0.25f) {
        assert(fabsf(xl_tanh_fast(x) - tanhf(x)) <= 1e-6f);
        assert(fabsf(xl_sigmoid_fast(x) - xl_sigmoid_f(x)) <= 1e-6f);
        assert(fabsf(xl_silu_fast(x) - x / (1.0f + expf(-x))) <= 1e-6f);
    }

    printf("runtime OK\n");
    return 0;
}
