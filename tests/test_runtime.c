#include "xl_runtime.h"
#include <assert.h>
#include <stdio.h>

static int probe_calls = 0;
static int probe(void) { ++probe_calls; return 5; }

/* IEEE total order on raw 16-bit float patterns, written independently from
 * the phi16 key: -NaN < -inf < finite < -0 < +0 < finite < +inf < +NaN. */
static int half_total_less(uint16_t a, uint16_t b) {
    int sa = (int)(a >> 15), sb = (int)(b >> 15);
    if (sa != sb) return sa > sb;                  /* negative before positive */
    if (sa) return (a & 0x7FFFu) > (b & 0x7FFFu);  /* both negative: bigger magnitude is smaller */
    return (a & 0x7FFFu) < (b & 0x7FFFu);
}

/* f32 -> bf16, round to nearest even (test-local; the runtime has no bf16 type) */
static uint16_t to_bf16(float x) {
    uint32_t u = xl_bits_f32(x);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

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

    /* fast exp/log/erf and vectorized SPEAR primitives stay close to libm */
    for (float x = -8.0f; x <= 8.0f; x += 0.25f) {
        float a = xl_exp_fast(x), b = expf(x);
        assert(fabsf(a - b) <= 1e-6f * fabsf(b) + 1e-8f);
        float ea = xl_erf_fast(x), eb = erff(x);
        assert(fabsf(ea - eb) <= 2e-6f);
        assert(fabsf(xl_normcdf(x) - 0.5f * (1.0f + erff(x * 0.7071067811865476f))) <= 2e-6f);
    }
    for (float x = 1e-4f; x <= 1024.0f; x *= 1.37f) {
        float a = xl_log_fast(x), b = logf(x);
        assert(fabsf(a - b) <= 2e-6f * fabsf(b) + 2e-6f);
    }
    for (float x = -6.0f; x <= 6.0f; x += 0.25f) {
        float sp_ref = logf(1.0f + expf(x));
        float mish_ref = x * tanhf(sp_ref);
        assert(fabsf(xl_tanh_fast(x) - tanhf(x)) <= 1e-6f);
        assert(fabsf(xl_sigmoid_fast(x) - xl_sigmoid_f(x)) <= 1e-6f);
        assert(fabsf(xl_silu_fast(x) - x / (1.0f + expf(-x))) <= 1e-6f);
        assert(fabsf(xl_softplus(x) - sp_ref) <= 2e-6f);
        assert(fabsf(xl_mish(x) - mish_ref) <= 3e-6f);
        assert(fabsf(xl_swiglu(x, 1.5f) - 1.5f * (x / (1.0f + expf(-x)))) <= 2e-6f);
        assert(isfinite(xl_spear_fast_silu(x)));
        assert(isfinite(xl_spear_fast_gelu(x)));
        assert(isfinite(xl_spear_fast_sigmoid(x)));
        assert(isfinite(xl_spear_fast_tanh(x)));
        assert(isfinite(xl_spear_fast_softplus(x)));
        assert(isfinite(xl_spear_fast_mish(x)));
        assert(isfinite(xl_spear_fast_normcdf(x)));
        assert(isfinite(xl_spear_fast_swiglu(x, 1.5f)));
    }

    /* ---- tensor data movement ---- */
    {
        float a[15], b[15], t[15], ref[12];
        for (int i = 0; i < 12; ++i) { a[i] = (float)i - 5.0f; b[i] = -1.0f; }

        xl_rt_fill_f32(b, 12, 2.5f);
        for (int i = 0; i < 12; ++i) assert(b[i] == 2.5f);
        xl_rt_fill_f32(b, 0, 9.0f);  /* n == 0 is a no-op */

        xl_rt_copy_f32(b, a, 12);
        for (int i = 0; i < 12; ++i) assert(b[i] == a[i]);

        /* overlapping move, both directions, against a reference copy */
        for (int i = 0; i < 12; ++i) b[i] = a[i] = (float)i;
        memcpy(ref, a, sizeof ref);
        xl_rt_move_f32(a + 1, a, 11);          /* shift right */
        for (int i = 1; i < 12; ++i) assert(a[i] == ref[i - 1]);
        memcpy(a, ref, sizeof ref);
        xl_rt_move_f32(a, a + 1, 11);          /* shift left */
        for (int i = 0; i < 11; ++i) assert(a[i] == ref[i + 1]);

        /* transpose 3x5 against the naive reference, and twice is identity */
        for (int i = 0; i < 15; ++i) a[i] = (float)(i * 7 - 3);
        xl_rt_transpose_f32(t, a, 3, 5);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 5; ++c) assert(t[c * 3 + r] == a[r * 5 + c]);
        xl_rt_transpose_f32(b, t, 5, 3);
        for (int i = 0; i < 15; ++i) assert(b[i] == a[i]);

        /* gather / scatter round trip; scatter with duplicates: last wins */
        {
            size_t idx[5] = {4, 0, 3, 1, 2};
            float g[5], s[5] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
            xl_rt_gather_f32(g, a, idx, 5);
            for (int i = 0; i < 5; ++i) assert(g[i] == a[idx[i]]);
            xl_rt_fill_f32(b, 5, -9.0f);
            xl_rt_scatter_f32(b, idx, s, 5);
            for (int i = 0; i < 5; ++i) assert(b[idx[i]] == s[i]);
            size_t dup[3] = {1, 1, 1};
            float d[3] = {1.0f, 2.0f, 3.0f};
            xl_rt_fill_f32(b, 5, 0.0f);
            xl_rt_scatter_f32(b, dup, d, 3);
            assert(b[1] == 3.0f);
        }

        /* strided copy: every other source element, into every third dst slot */
        {
            float src[6] = {0, 1, 2, 3, 4, 5}, dst[9], chk[9];
            xl_rt_fill_f32(dst, 9, -7.0f);
            xl_rt_strided_copy_f32(dst, src, 3, 3, 2);
            assert(dst[0] == 0.0f && dst[3] == 2.0f && dst[6] == 4.0f);
            for (int i = 1; i < 9; ++i) if (i % 3) assert(dst[i] == -7.0f);
            /* stride 0 broadcasts one element */
            xl_rt_strided_copy_f32(chk, src + 2, 5, 1, 0);
            for (int i = 0; i < 5; ++i) assert(chk[i] == 2.0f);
        }

        /* strided dot (f64 compensated) against the naive f32 reference */
        {
            float x[6] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
            float y[6] = {0.5f, 1.5f, -2.5f, 3.5f, -4.5f, 5.5f};
            float want = 0.0f;
            for (int i = 0; i < 3; ++i) want += x[2 * i] * y[2 * i];
            float got = xl_rt_strided_dot_f32(x, y, 3, 2, 2);
            assert(fabsf(got - want) <= 1e-6f * fabsf(want));
        }
    }

    /* ---- pad / concat / ND gather-scatter ---- */
    {
        float src[12];
        for (int i = 0; i < 12; ++i) src[i] = (float)(i + 1);

        /* constant pad 3x4 -> 5x6, one row/column of -1 on each side */
        {
            float p[30];
            xl_rt_pad_const_f32(p, src, 3, 4, 1, 1, -1.0f);
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 6; ++c) {
                    int inside = r >= 1 && r <= 3 && c >= 1 && c <= 4;
                    float want = inside ? src[(r - 1) * 4 + (c - 1)] : -1.0f;
                    assert(p[r * 6 + c] == want);
                }
        }

        /* edge pad 3x4 -> 5x8 (1 row, 2 columns), against clamped indices */
        {
            float p[40];
            xl_rt_pad_edge_f32(p, src, 3, 4, 1, 2);
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 8; ++c) {
                    int sr = r - 1 < 0 ? 0 : (r - 1 > 2 ? 2 : r - 1);
                    int sc = c - 2 < 0 ? 0 : (c - 2 > 3 ? 3 : c - 2);
                    assert(p[r * 8 + c] == src[sr * 4 + sc]);
                }
        }

        /* concat along the last axis: 2x3 ++ 2x2 -> 2x5 */
        {
            float a[6] = {1, 2, 3, 4, 5, 6}, b[4] = {7, 8, 9, 10}, cat[10];
            xl_rt_concat_last_f32(cat, a, b, 2, 3, 2);
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 5; ++c)
                    assert(cat[r * 5 + c] == (c < 3 ? a[r * 3 + c] : b[r * 2 + c - 3]));
        }

        /* ND (3-D) gather/scatter over a flat 2x3x4 array */
        {
            float cube[24];
            size_t shape[3] = {2, 3, 4};
            for (int i = 0; i < 24; ++i) cube[i] = (float)i * 0.5f;
            size_t coords[15] = {0, 0, 0, 1, 2, 3, 1, 0, 2, 0, 2, 1, 1, 1, 1};
            float g[5];
            xl_rt_gather_nd_f32(g, cube, coords, shape, 3, 5);
            for (int i = 0; i < 5; ++i) {
                size_t want = coords[i * 3] * 12 + coords[i * 3 + 1] * 4 + coords[i * 3 + 2];
                assert(xl_rt_flat_index(coords + i * 3, shape, 3) == want);
                assert(g[i] == cube[want]);
            }
            /* scatter, with a coordinate written three times: last write wins */
            float sc[24], vals[6] = {10, 20, 30, 40, 50, 60};
            size_t sc_idx[18] = {0, 0, 0, 1, 2, 3, 1, 2, 3, 0, 2, 1, 1, 0, 0, 1, 2, 3};
            xl_rt_fill_f32(sc, 24, 0.0f);
            xl_rt_scatter_nd_f32(sc, sc_idx, vals, shape, 3, 6);
            assert(sc[0] == 10.0f);            /* (0,0,0) */
            assert(sc[23] == 60.0f);           /* (1,2,3): 20, 30, then 60 */
            assert(sc[9] == 40.0f);            /* (0,2,1) */
            assert(sc[12] == 50.0f);           /* (1,0,0) */
            assert(sc[1] == 0.0f && sc[22] == 0.0f);
            /* n == 0 writes nothing */
            xl_rt_scatter_nd_f32(sc, sc_idx, vals, shape, 3, 0);
            assert(sc[23] == 60.0f);
        }
    }

    /* ---- compensated summation ---- */
    {
        /* cancellation: 1e8 eats the four 1.0s in f32, so the naive sum is 0.
         * The double accumulator recovers them and is fast-math safe. */
        float v[8] = {1e8f, 1.0f, 1.0f, 1.0f, 1.0f, -1e8f, 0.0f, 0.0f};
        volatile float naive = 0.0f;  /* volatile: keeps the sequential sum */
        for (int i = 0; i < 8; ++i) naive += v[i];
        assert(naive == 0.0f);
        assert(xl_rt_acc_sum_f32(v, 8) == 4.0f);
        assert(fabsf(xl_rt_acc_sum_f32(v, 8) - 4.0f) < fabsf(naive - 4.0f));

        /* the same case in f64 */
        double w[8] = {1e16, 1.0, 1.0, 1.0, 1.0, -1e16, 0.0, 0.0};
        volatile double dnaive = 0.0;
        for (int i = 0; i < 8; ++i) dnaive += w[i];
        assert(dnaive == 0.0);

        /* the double accumulator is the correctly rounded f32 sum of
         * pseudo-random data (f32 sums of f32 inputs are exact in double) */
        {
            float xs[257];
            uint32_t seed = 12345u;
            for (int i = 0; i < 257; ++i) {
                seed = xl_lcg_next(seed);
                xs[i] = (float)((int)(seed % 2001) - 1000) * 1e3f;
            }
            volatile float fnaive = 0.0f;
            for (int i = 0; i < 257; ++i) fnaive += xs[i];
            double exact = 0.0;
            for (int i = 0; i < 257; ++i) exact += (double)xs[i];
            long double en = fabsl((long double)fnaive - (long double)exact);
            long double ea = fabsl((long double)xl_rt_acc_sum_f32(xs, 257) - (long double)exact);
            assert(ea <= en);
            assert((float)exact == xl_rt_acc_sum_f32(xs, 257));
        }

#ifndef __FAST_MATH__
        /* the Neumaier/Kahan forms are IEEE-exact only without -ffast-math
         * (see the header comment); the suite compiles this file both ways */
        assert(xl_rt_neumaier_sum_f32(v, 8) == 4.0f);
        assert(xl_rt_neumaier_sum_f64(w, 8) == 4.0);
        assert(xl_rt_kahan_sum_f64(w, 8) == 4.0);
        {
            /* ten 0.1f: the naive sum drifts, both compensated forms give 1 */
            float tenths[10];
            volatile float tn = 0.0f;
            for (int i = 0; i < 10; ++i) { tenths[i] = 0.1f; tn += tenths[i]; }
            assert(tn != 1.0f);
            assert(xl_rt_kahan_sum_f32(tenths, 10) == 1.0f);
            assert(xl_rt_neumaier_sum_f32(tenths, 10) == 1.0f);
            /* and plain Kahan does not fix the magnitude-jump case */
            assert(xl_rt_kahan_sum_f32(v, 8) != 4.0f);
        }
        {
            xl_rt_fsum_f32 acc = {0.0f, 0.0f};
            xl_rt_fsum_add_f32(&acc, 1e8f);
            xl_rt_fsum_add_f32(&acc, 1.0f);
            xl_rt_fsum_add_f32(&acc, -1e8f);
            assert(xl_rt_fsum_value_f32(&acc) == 1.0f);
            xl_rt_fsum_f64 dacc = {0.0, 0.0};
            xl_rt_fsum_add_f64(&dacc, 1e16);
            xl_rt_fsum_add_f64(&dacc, 1.0);
            xl_rt_fsum_add_f64(&dacc, -1e16);
            assert(xl_rt_fsum_value_f64(&dacc) == 1.0);
        }
#endif
    }
    /* ---- phi32/phi16 total-order bijections ---- */
    {
        static const uint32_t edge32[] = {
            0x00000000u, 0x80000000u,  /* +0, -0 */
            0x7F800000u, 0xFF800000u,  /* +inf, -inf */
            0x7FC00000u, 0xFFC00000u,  /* quiet NaN, + / - */
            0x7F800001u, 0xFF800001u,  /* signaling NaN payload 1 */
            0x7FFFFFFFu, 0xFFFFFFFFu,  /* max NaN payloads */
            0x00000001u, 0x80000001u,  /* min subnormals */
            0x00800000u, 0x80800000u,  /* min normals */
            0x7F7FFFFFu, 0xFF7FFFFFu   /* max finite */
        };
        for (size_t i = 0; i < sizeof edge32 / sizeof edge32[0]; ++i)
            assert(xl_phi32_dec(xl_phi32_enc(edge32[i])) == edge32[i]);
        /* total order: -NaN < -inf < -0 < +0 < +inf < +NaN */
        assert(xl_phi32_enc(0xFFC00000u) < xl_phi32_enc(0xFF800000u));
        assert(xl_phi32_enc(0xFF800000u) < xl_phi32_enc(0x80000000u));
        assert(xl_phi32_enc(0x80000000u) < xl_phi32_enc(0x00000000u));
        assert(xl_phi32_enc(0x00000000u) < xl_phi32_enc(0x7F800000u));
        assert(xl_phi32_enc(0x7F800000u) < xl_phi32_enc(0x7FC00000u));
        /* the key space is the pattern space: enc(dec(k)) == k */
        uint32_t seed = 1u;
        for (int i = 0; i < 1024; ++i) {
            seed = xl_lcg_next(seed);
            assert(xl_phi32_enc(xl_phi32_dec(seed)) == seed);
        }
        /* exhaustive 16-bit: enc/dec are inverses and the key preserves order */
        for (uint32_t u = 0; u <= 0xFFFFu; ++u) {
            assert(xl_phi16_dec(xl_phi16_enc((uint16_t)u)) == (uint16_t)u);
            assert(xl_phi16_enc(xl_phi16_dec((uint16_t)u)) == (uint16_t)u);
        }
        for (uint32_t k = 0; k < 0xFFFFu; ++k) {
            uint16_t a = xl_phi16_dec((uint16_t)k);
            uint16_t b = xl_phi16_dec((uint16_t)(k + 1));
            assert(half_total_less(a, b));
        }
    }

    /* ---- bucket-factored bf16 dot: order independence ---- */
    {
        uint16_t ba[64], bb[64];
        float prod[64];
        for (int i = 0; i < 64; ++i) { ba[i] = to_bf16(1.0f); bb[i] = to_bf16(0.0f); prod[i] = 0.0f; }
        /* products 2^60, 1, 1, 1, 1, -2^60: the exact sum is 4, but a
         * sequential f32 sum never sees the ones (2^60 absorbs them). */
        ba[0] = to_bf16(1152921504606846976.0f); bb[0] = to_bf16(1.0f);
        prod[0] = 1152921504606846976.0f;
        for (int i = 1; i <= 4; ++i) { ba[i] = to_bf16(1.0f); bb[i] = to_bf16(1.0f); prod[i] = 1.0f; }
        ba[5] = to_bf16(-1152921504606846976.0f); bb[5] = to_bf16(1.0f);
        prod[5] = -1152921504606846976.0f;

        float seq = xl_bucket_dot_bf16(ba, bb, 64);
        assert(seq == 4.0f);
        volatile float naive = 0.0f;
        for (int i = 0; i < 64; ++i) naive += prod[i];
        assert(naive == 0.0f);

        /* 8-way split, merged out of order: bit-identical to the sequential run */
        xl_bucket_acc chunk[8], total;
        for (int c = 0; c < 8; ++c) xl_bucket_acc_init(&chunk[c]);
        for (int i = 0; i < 64; ++i) xl_bucket_acc_add_bf16(&chunk[i & 7], ba[i], bb[i]);
        static const int order[8] = {5, 2, 7, 0, 3, 6, 1, 4};
        xl_bucket_acc_init(&total);
        for (int c = 0; c < 8; ++c) xl_bucket_acc_merge(&total, &chunk[order[c]]);
        assert(xl_bits_f32(xl_bucket_acc_value(&total)) == xl_bits_f32(seq));

        /* cancellation-heavy: every product has an exact opposite partner */
        uint32_t seed = 7u;
        for (int i = 0; i < 64; i += 2) {
            seed = xl_lcg_next(seed);
            uint16_t x = (uint16_t)seed, y = (uint16_t)(seed >> 16);
            if (((x >> 7) & 0xFF) == 0xFF) x &= 0x807Fu;
            if (((y >> 7) & 0xFF) == 0xFF) y &= 0x807Fu;
            ba[i] = x; bb[i] = y;
            ba[i + 1] = x; bb[i + 1] = (uint16_t)(y ^ 0x8000u);
        }
        float s2 = xl_bucket_dot_bf16(ba, bb, 64);
        assert(s2 == 0.0f);
        for (int c = 0; c < 8; ++c) xl_bucket_acc_init(&chunk[c]);
        for (int i = 0; i < 64; ++i) xl_bucket_acc_add_bf16(&chunk[i & 7], ba[i], bb[i]);
        xl_bucket_acc_init(&total);
        for (int c = 0; c < 8; ++c) xl_bucket_acc_merge(&total, &chunk[order[c]]);
        assert(xl_bits_f32(xl_bucket_acc_value(&total)) == xl_bits_f32(s2));
    }

    /* ---- bucket-factored bf16 dot: edges ---- */
    {
        /* 70000 products of (255/128 * 2^-73)^2: m = 65025 at bit 128, so
         * the 32-bit word holding it overflows (70000 * 65025 > 2^32) and
         * every overflow must carry into the next word. Reference:
         * 70000 * 65025 as a u64, shifted by 128. */
        xl_bucket_acc acc;
        xl_bucket_acc_init(&acc);
        for (int i = 0; i < 70000; ++i) xl_bucket_acc_add_bf16(&acc, 0x1B7Fu, 0x1B7Fu);
        uint64_t ref = 70000ull * 65025ull;
        assert(acc.pos[4] == (uint32_t)ref);
        assert(acc.pos[5] == (uint32_t)(ref >> 32));
        for (int j = 0; j < XL_BUCKET_WORDS; ++j) if (j != 4 && j != 5) assert(acc.pos[j] == 0);
        /* the same terms with the opposite sign cancel exactly */
        for (int i = 0; i < 70000; ++i) xl_bucket_acc_add_bf16(&acc, 0x9B7Fu, 0x1B7Fu);
        assert(xl_bucket_acc_value(&acc) == 0.0f);

        /* special patterns are ignored; +-0 contributes nothing */
        xl_bucket_acc_init(&acc);
        xl_bucket_acc_add_bf16(&acc, 0x7F80u, 0x3F80u);  /* +inf */
        xl_bucket_acc_add_bf16(&acc, 0x7FC0u, 0x3F80u);  /* NaN */
        xl_bucket_acc_add_bf16(&acc, 0x8000u, 0x3F80u);  /* -0 */
        assert(xl_bucket_acc_value(&acc) == 0.0f);

        /* subnormal product 2^-140 is an exact f32 subnormal (2^9 * 2^-149) */
        xl_bucket_acc_init(&acc);
        xl_bucket_acc_add_bf16(&acc, 0x0080u, 0x3880u);  /* 2^-126 * 2^-14 */
        assert(xl_bits_f32(xl_bucket_acc_value(&acc)) == 0x00000200u);

        /* round to nearest even: 1.0 + 2^-24 is a tie -> 1.0; adding 2^-30
         * makes it sticky -> 1 + 2^-23 */
        uint16_t a3[3] = {0x3F80u, 0x3380u, 0};  /* 1.0, 2^-24 */
        uint16_t b3[3] = {0x3F80u, 0x3F80u, 0};
        assert(xl_bucket_dot_bf16(a3, b3, 2) == 1.0f);
        a3[2] = 0x3080u; b3[2] = 0x3F80u;         /* 2^-30 */
        assert(xl_bucket_dot_bf16(a3, b3, 3) == 1.00000011920928955078125f);
    }

    /* ---- Algebraic Jewels Parts 1 & 2 (Freivalds bf16/conv1d/dist2 + sign-safe box bounds) ---- */
    {
        /* BF16 dyadic M61: 1.0 -> 1, 2.0 -> 2, -1.5 -> M61 - (3 * 2^60 mod M61) */
        assert(xl_bf16_dyadic_to_m61(0x3F80u) == 1ULL);
        assert(xl_bf16_dyadic_to_m61(0x4000u) == 2ULL);
        assert(xl_bf16_dyadic_to_m61(0x0000u) == 0ULL);
        uint16_t Wb[4] = {0x3F80u, 0x4000u, 0x4040u, 0xBF80u}; /* [[1, 2], [3, -1]] */
        uint16_t xb[2] = {0x4000u, 0x3F00u};                  /* [2, 0.5] */
        uint64_t yb[2] = {0ULL, 0ULL};
        for (size_t i = 0; i < 2; ++i) {
            uint64_t s = 0ULL;
            for (size_t j = 0; j < 2; ++j)
                s = xl_add_m61(s, xl_mul_m61(xl_bf16_dyadic_to_m61(Wb[i * 2 + j]), xl_bf16_dyadic_to_m61(xb[j])));
            yb[i] = s;
        }
        assert(xl_freivalds_bf16_matvec_m61(Wb, xb, yb, 2, 2, 0ULL) == 1);
        yb[1] ^= 1ULL;
        assert(xl_freivalds_bf16_matvec_m61(Wb, xb, yb, 2, 2, 0ULL) == 0);

        /* conv1d valid: x=[1,-2,3,4,-5], w=[2,-1,3] -> ny=3 */
        int64_t cx[5] = {1, -2, 3, 4, -5};
        int64_t cw[3] = {2, -1, 3};
        int64_t cy[3];
        for (size_t t = 0; t < 3; ++t)
            cy[t] = cx[t] * cw[0] + cx[t + 1] * cw[1] + cx[t + 2] * cw[2];
        assert(xl_freivalds_conv1d_m61(cx, 5, cw, 3, cy, 0ULL) == 1);
        cy[1] += 1;
        assert(xl_freivalds_conv1d_m61(cx, 5, cw, 3, cy, 0ULL) == 0);

        /* squared L2 distance matrix D[i,j] = ||Q[i] - K[j]||^2 */
        int64_t Q[4] = {1, -3, 4, 2};     /* 2x2 */
        int64_t K[6] = {-1, 2, 0, 5, 3, -2}; /* 3x2 */
        int64_t D[6];
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j) {
                int64_t d0 = Q[i * 2] - K[j * 2];
                int64_t d1 = Q[i * 2 + 1] - K[j * 2 + 1];
                D[i * 3 + j] = d0 * d0 + d1 * d1;
            }
        assert(xl_freivalds_dist2_m61(Q, K, D, 2, 3, 2, 0ULL) == 1);
        D[4] -= 1;
        assert(xl_freivalds_dist2_m61(Q, K, D, 2, 3, 2, 0ULL) == 0);

        /* Sign-safe & box bounds */
        assert(xl_up_signsafe(-10.0, 1e-6, 1e-9) > -10.0);
        assert(xl_down_signsafe(-10.0, 1e-6, 1e-9) < -10.0);
        float q[3] = {2.0f, -3.0f, 1.5f};
        float L[3] = {-1.0f, 2.0f, -4.0f};
        float U[3] = {3.0f, 5.0f, 1.0f};
        double ub = xl_box_dot_ub(q, L, U, 3);
        double alb = xl_box_abs_lb(q, L, U, 3);
        assert(ub >= (2.0 * 3.0 + (-3.0) * 2.0 + 1.5 * 1.0));
        assert(alb == 0.0); /* [-14, +1.5] straddles 0 */
        float q2[2] = {1.0f, 2.0f}, L2[2] = {2.0f, 3.0f}, U2[2] = {4.0f, 5.0f};
        assert(xl_box_abs_lb(q2, L2, U2, 2) <= 8.0 && xl_box_abs_lb(q2, L2, U2, 2) > 7.999);
    }

    printf("runtime OK\n");
    return 0;
}
