/* cref.c -- plain scalar C11 reference implementations of the 50 XL benchmark
 * kernels. Each function keeps the argument order, argument names and return
 * type of the FUNCTIONS_50 table. Pointer arguments are non-const because the
 * generated driver declares them that way; input arrays are treated as
 * read-only inside.
 *
 * No SIMD, asm, threads, BLAS or fast-math. libm calls named by the algorithm
 * (expf, logf, tanhf, sqrtf, powf, roundf, cosf, sinf) are used directly.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static uint32_t f32_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float bits_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* round-to-nearest-even float -> bf16, NaN preserved as a quiet NaN */
static uint16_t f32_to_bf16(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0)
        return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* keep the 8 largest (value,index) pairs sorted descending; ties keep the
 * lower index because a later equal value never displaces an earlier one. */
static void top8_insert(int *idx, float *val, float v, int i) {
    if (!(v > val[7])) return;
    int j = 7;
    while (j > 0 && val[j - 1] < v) {
        val[j] = val[j - 1];
        idx[j] = idx[j - 1];
        j--;
    }
    val[j] = v;
    idx[j] = i;
}

/* ------------------------------------------------------------------ */
/* 1-8  elementwise                                                    */
/* ------------------------------------------------------------------ */

void cref_relu_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) out[i] = in[i] > 0.0f ? in[i] : 0.0f;
}

void cref_gelu_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) {
        float x = in[i];
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        out[i] = 0.5f * x * (1.0f + tanhf(u));
    }
}

void cref_sigmoid_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) out[i] = 1.0f / (1.0f + expf(-in[i]));
}

void cref_tanh_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) out[i] = tanhf(in[i]);
}

void cref_silu_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) out[i] = in[i] / (1.0f + expf(-in[i]));
}

void cref_axpy_f32(float *y, float *x, float a) {
    for (int i = 0; i < 32768; i++) y[i] = a * x[i] + y[i];
}

void cref_residual_add_f32(float *out, float *a, float *b) {
    for (int i = 0; i < 32768; i++) out[i] = a[i] + b[i];
}

void cref_gelu_backward_f32(float *dx, float *dy, float *x) {
    for (int i = 0; i < 32768; i++) {
        float xi = x[i];
        float u = 0.7978845608f * (xi + 0.044715f * xi * xi * xi);
        float t = tanhf(u);
        dx[i] = dy[i] * (0.5f * (1.0f + t) +
                         0.5f * xi * (1.0f - t * t) * 0.7978845608f *
                             (1.0f + 3.0f * 0.044715f * xi * xi));
    }
}

/* ------------------------------------------------------------------ */
/* 9-11  normalization                                                 */
/* ------------------------------------------------------------------ */

void cref_layernorm_f32(float *out, float *in, float *gamma, float *beta) {
    for (int r = 0; r < 256; r++) {
        float *x = in + r * 128;
        float *o = out + r * 128;
        float sum = 0.0f;
        for (int c = 0; c < 128; c++) sum += x[c];
        float mu = sum / 128.0f;
        float vs = 0.0f;
        for (int c = 0; c < 128; c++) {
            float d = x[c] - mu;
            vs += d * d;
        }
        float inv = 1.0f / sqrtf(vs / 128.0f + 1e-5f);
        for (int c = 0; c < 128; c++) o[c] = (x[c] - mu) * inv * gamma[c] + beta[c];
    }
}

void cref_rmsnorm_f32(float *out, float *in, float *gamma) {
    for (int r = 0; r < 256; r++) {
        float *x = in + r * 128;
        float *o = out + r * 128;
        float ss = 0.0f;
        for (int c = 0; c < 128; c++) ss += x[c] * x[c];
        float inv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
        for (int c = 0; c < 128; c++) o[c] = x[c] * inv * gamma[c];
    }
}

void cref_groupnorm_f32(float *out, float *in, float *gamma, float *beta) {
    for (int s = 0; s < 8; s++) {
        for (int g = 0; g < 4; g++) {
            int c0 = g * 4;
            float sum = 0.0f;
            for (int c = c0; c < c0 + 4; c++)
                for (int h = 0; h < 16; h++)
                    for (int w = 0; w < 16; w++)
                        sum += in[((s * 16 + c) * 16 + h) * 16 + w];
            float mu = sum / 1024.0f;
            float vs = 0.0f;
            for (int c = c0; c < c0 + 4; c++)
                for (int h = 0; h < 16; h++)
                    for (int w = 0; w < 16; w++) {
                        float d = in[((s * 16 + c) * 16 + h) * 16 + w] - mu;
                        vs += d * d;
                    }
            float inv = 1.0f / sqrtf(vs / 1024.0f + 1e-5f);
            for (int c = c0; c < c0 + 4; c++)
                for (int h = 0; h < 16; h++)
                    for (int w = 0; w < 16; w++) {
                        int p = ((s * 16 + c) * 16 + h) * 16 + w;
                        out[p] = (in[p] - mu) * inv * gamma[c] + beta[c];
                    }
        }
    }
}

/* ------------------------------------------------------------------ */
/* 12-15  softmax                                                      */
/* ------------------------------------------------------------------ */

void cref_softmax_f32(float *out, float *in) {
    for (int r = 0; r < 256; r++) {
        float *x = in + r * 128;
        float *o = out + r * 128;
        float m = -INFINITY;
        for (int c = 0; c < 128; c++) if (x[c] > m) m = x[c];
        float s = 0.0f;
        for (int c = 0; c < 128; c++) {
            float e = expf(x[c] - m);
            o[c] = e;
            s += e;
        }
        for (int c = 0; c < 128; c++) o[c] /= s;
    }
}

void cref_logsumexp_f32(float *out, float *in) {
    for (int r = 0; r < 256; r++) {
        float *x = in + r * 128;
        float m = -INFINITY;
        for (int c = 0; c < 128; c++) if (x[c] > m) m = x[c];
        float s = 0.0f;
        for (int c = 0; c < 128; c++) s += expf(x[c] - m);
        out[r] = m + logf(s);
    }
}

void cref_online_softmax_f32(float *out, float *in) {
    for (int r = 0; r < 64; r++) {
        float *x = in + r * 512;
        float *o = out + r * 512;
        float m = -INFINITY;
        float s = 0.0f;
        for (int c = 0; c < 512; c++) {
            float mn = m > x[c] ? m : x[c];
            s = s * expf(m - mn) + expf(x[c] - mn);
            m = mn;
        }
        for (int c = 0; c < 512; c++) o[c] = expf(x[c] - m) / s;
    }
}

void cref_softmax_backward_f32(float *dx, float *y, float *dy) {
    for (int r = 0; r < 256; r++) {
        float *yr = y + r * 128;
        float *dyr = dy + r * 128;
        float *dxr = dx + r * 128;
        float d = 0.0f;
        for (int c = 0; c < 128; c++) d += yr[c] * dyr[c];
        for (int c = 0; c < 128; c++) dxr[c] = yr[c] * (dyr[c] - d);
    }
}

/* ------------------------------------------------------------------ */
/* 16-20  reductions                                                   */
/* ------------------------------------------------------------------ */

float cref_reduce_sum_f32(float *in) {
    float s = 0.0f;
    for (int i = 0; i < 32768; i++) s += in[i];
    return s;
}

float cref_reduce_max_f32(float *in) {
    float m = -INFINITY;
    for (int i = 0; i < 32768; i++) if (in[i] > m) m = in[i];
    return m;
}

float cref_reduce_mean_f32(float *in) {
    float s = 0.0f;
    for (int i = 0; i < 32768; i++) s += in[i];
    return s / 32768.0f;
}

float cref_reduce_var_f32(float *in) {
    float s = 0.0f;
    for (int i = 0; i < 32768; i++) s += in[i];
    float mu = s / 32768.0f;
    float v = 0.0f;
    for (int i = 0; i < 32768; i++) {
        float d = in[i] - mu;
        v += d * d;
    }
    return v / 32768.0f;
}

float cref_dot_f32(float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < 32768; i++) s += a[i] * b[i];
    return s;
}

/* ------------------------------------------------------------------ */
/* 21-23  GEMV / GEMM                                                  */
/* ------------------------------------------------------------------ */

void cref_gemv_f32(float *y, float *A, float *x) {
    for (int i = 0; i < 256; i++) {
        float acc = 0.0f;
        for (int k = 0; k < 256; k++) acc += A[i * 256 + k] * x[k];
        y[i] = acc;
    }
}

void cref_gemm_f32(float *C, float *A, float *B) {
    for (int i = 0; i < 128; i++)
        for (int j = 0; j < 128; j++) {
            float acc = 0.0f;
            for (int k = 0; k < 128; k++) acc += A[i * 128 + k] * B[k * 128 + j];
            C[i * 128 + j] = acc;
        }
}

void cref_gemm_bias_relu_f32(float *C, float *A, float *B, float *bias) {
    for (int i = 0; i < 128; i++)
        for (int j = 0; j < 128; j++) {
            float acc = 0.0f;
            for (int k = 0; k < 128; k++) acc += A[i * 128 + k] * B[k * 128 + j];
            acc += bias[j];
            C[i * 128 + j] = acc > 0.0f ? acc : 0.0f;
        }
}

/* ------------------------------------------------------------------ */
/* 24-29  attention                                                    */
/* ------------------------------------------------------------------ */

void cref_rope_f32(float *q, float *k) {
    for (int h = 0; h < 4; h++)
        for (int pos = 0; pos < 128; pos++)
            for (int d = 0; d < 32; d++) {
                float ang = (float)pos * powf(10000.0f, -2.0f * (float)d / 64.0f);
                float cs = cosf(ang);
                float sn = sinf(ang);
                int base = (h * 128 + pos) * 64;
                float x = q[base + d];
                float y = q[base + d + 32];
                q[base + d] = x * cs - y * sn;
                q[base + d + 32] = x * sn + y * cs;
                x = k[base + d];
                y = k[base + d + 32];
                k[base + d] = x * cs - y * sn;
                k[base + d + 32] = x * sn + y * cs;
            }
}

void cref_qk_dot_f32(float *S, float *Q, float *K) {
    for (int h = 0; h < 4; h++)
        for (int i = 0; i < 128; i++)
            for (int j = 0; j < 128; j++) {
                float acc = 0.0f;
                for (int d = 0; d < 64; d++)
                    acc += Q[(h * 128 + i) * 64 + d] * K[(h * 128 + j) * 64 + d];
                S[(h * 128 + i) * 128 + j] = acc * 0.125f;
            }
}

void cref_attention_f32(float *O, float *Q, float *K, float *V) {
    float row[128];
    for (int h = 0; h < 4; h++)
        for (int i = 0; i < 128; i++) {
            for (int j = 0; j < 128; j++) {
                float s;
                if (j <= i) {
                    float acc = 0.0f;
                    for (int d = 0; d < 64; d++)
                        acc += Q[(h * 128 + i) * 64 + d] * K[(h * 128 + j) * 64 + d];
                    s = acc * 0.125f;
                } else {
                    s = -1e30f;
                }
                row[j] = s;
            }
            float m = -1e30f;
            for (int j = 0; j < 128; j++) if (row[j] > m) m = row[j];
            float sum = 0.0f;
            for (int j = 0; j < 128; j++) {
                float e = expf(row[j] - m);
                row[j] = e;
                sum += e;
            }
            for (int d = 0; d < 64; d++) {
                float acc = 0.0f;
                for (int j = 0; j < 128; j++) acc += row[j] * V[(h * 128 + j) * 64 + d];
                O[(h * 128 + i) * 64 + d] = acc / sum;
            }
        }
}

void cref_flash_attention_f32(float *O, float *Q, float *K, float *V) {
    for (int h = 0; h < 4; h++)
        for (int qt = 0; qt < 128; qt += 32)
            for (int i = qt; i < qt + 32; i++) {
                float m = -INFINITY;
                float l = 0.0f;
                float acc[64];
                for (int d = 0; d < 64; d++) acc[d] = 0.0f;
                for (int kb = 0; kb < 128; kb += 32) {
                    int jend = kb + 32;
                    if (jend > i + 1) jend = i + 1;
                    if (jend <= kb) continue;
                    float bs[32];
                    float bm = -INFINITY;
                    for (int j = kb; j < jend; j++) {
                        float s = 0.0f;
                        for (int d = 0; d < 64; d++)
                            s += Q[(h * 128 + i) * 64 + d] * K[(h * 128 + j) * 64 + d];
                        s *= 0.125f;
                        bs[j - kb] = s;
                        if (s > bm) bm = s;
                    }
                    float mnew = m > bm ? m : bm;
                    float corr = expf(m - mnew);
                    l *= corr;
                    for (int d = 0; d < 64; d++) acc[d] *= corr;
                    for (int j = kb; j < jend; j++) {
                        float e = expf(bs[j - kb] - mnew);
                        l += e;
                        for (int d = 0; d < 64; d++) acc[d] += e * V[(h * 128 + j) * 64 + d];
                    }
                    m = mnew;
                }
                float inv = 1.0f / l;
                for (int d = 0; d < 64; d++) O[(h * 128 + i) * 64 + d] = acc[d] * inv;
            }
}

void cref_kv_gather_f32(float *ok, float *ov, float *kc, float *vc, int *idx) {
    for (int t = 0; t < 128; t++)
        for (int h = 0; h < 2; h++)
            for (int d = 0; d < 64; d++) {
                ok[(h * 128 + t) * 64 + d] = kc[(h * 256 + idx[t]) * 64 + d];
                ov[(h * 128 + t) * 64 + d] = vc[(h * 256 + idx[t]) * 64 + d];
            }
}

int cref_kv_evict_f32(float *kc, float *vc, int *keep) {
    int w = 0;
    for (int t = 0; t < 256; t++) {
        if (keep[t]) {
            for (int h = 0; h < 2; h++)
                for (int d = 0; d < 64; d++) {
                    kc[(h * 256 + w) * 64 + d] = kc[(h * 256 + t) * 64 + d];
                    vc[(h * 256 + w) * 64 + d] = vc[(h * 256 + t) * 64 + d];
                }
            w++;
        }
    }
    return w;
}

/* ------------------------------------------------------------------ */
/* 30-34  quantization                                                 */
/* ------------------------------------------------------------------ */

void cref_int8_pack_f32(int8_t *q, float *scale, float *x) {
    for (int b = 0; b < 256; b++) {
        float mx = 0.0f;
        for (int i = 0; i < 128; i++) {
            float v = x[b * 128 + i];
            float a = v < 0.0f ? -v : v;
            if (a > mx) mx = a;
        }
        float s = mx / 127.0f;
        scale[b] = s;
        if (s == 0.0f) {
            for (int i = 0; i < 128; i++) q[b * 128 + i] = 0;
        } else {
            for (int i = 0; i < 128; i++) {
                float v = roundf(x[b * 128 + i] / s);
                if (v < -127.0f) v = -127.0f;
                if (v > 127.0f) v = 127.0f;
                q[b * 128 + i] = (int8_t)v;
            }
        }
    }
}

void cref_int8_dequant_f32(float *x, int8_t *q, float *scale) {
    for (int i = 0; i < 32768; i++) x[i] = (float)q[i] * scale[i >> 7];
}

void cref_bf16_pack_f32(uint16_t *out, float *in) {
    for (int i = 0; i < 32768; i++) out[i] = f32_to_bf16(in[i]);
}

void cref_bf16_unpack_f32(float *out, uint16_t *in) {
    for (int i = 0; i < 32768; i++) out[i] = bits_f32((uint32_t)in[i] << 16);
}

void cref_int8_dot_i32(int32_t *out, int8_t *a, int8_t *b) {
    for (int i = 0; i < 1024; i++) {
        int32_t acc = 0;
        for (int k = 0; k < 128; k++) acc += (int32_t)a[i * 128 + k] * (int32_t)b[k];
        out[i] = acc;
    }
}

/* ------------------------------------------------------------------ */
/* 35-38  sampling                                                     */
/* ------------------------------------------------------------------ */

int cref_argmax_f32(float *in) {
    int best = 0;
    for (int i = 1; i < 32768; i++) if (in[i] > in[best]) best = i;
    return best;
}

void cref_top_k_f32(int *idx, float *val, float *in) {
    for (int t = 0; t < 8; t++) {
        val[t] = -INFINITY;
        idx[t] = -1;
    }
    for (int i = 0; i < 32768; i++) top8_insert(idx, val, in[i], i);
}

int cref_top_p_f32(int *idx, float *prob, float *p, float mass) {
    uint32_t key[32768];
    int order[32768];
    int tmp[32768];

    for (int i = 0; i < 32768; i++) {
        uint32_t b = f32_bits(p[i]);
        key[i] = b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
        order[i] = i;
    }
    /* stable LSD radix sort, 4 passes of 8 bits, ascending key */
    for (int pass = 0; pass < 4; pass++) {
        int count[256] = {0};
        int shift = 8 * pass;
        for (int i = 0; i < 32768; i++) count[(key[order[i]] >> shift) & 0xFFu]++;
        int pos[256];
        int sum = 0;
        for (int d = 0; d < 256; d++) {
            pos[d] = sum;
            sum += count[d];
        }
        for (int i = 0; i < 32768; i++) {
            int o = order[i];
            int d = (int)((key[o] >> shift) & 0xFFu);
            tmp[pos[d]++] = o;
        }
        for (int i = 0; i < 32768; i++) order[i] = tmp[i];
    }
    /* descending output, equal keys emitted in their stable (index ascending)
     * order by walking the ascending runs from the end */
    int w = 0;
    int end = 32768;
    while (end > 0) {
        int start = end - 1;
        uint32_t k = key[order[start]];
        while (start > 0 && key[order[start - 1]] == k) start--;
        for (int t = start; t < end; t++) {
            int o = order[t];
            idx[w] = o;
            prob[w] = p[o];
            w++;
        }
        end = start;
    }
    float cum = 0.0f;
    int count = 0;
    for (int t = 0; t < 32768; t++) {
        cum += prob[t];
        count++;
        if (cum >= mass) break;
    }
    for (int t = 0; t < count; t++) prob[t] /= cum;
    for (int t = count; t < 32768; t++) { prob[t] = 0.0f; idx[t] = 0; }
    return count;
}

int cref_multinomial_f32(float *p, uint64_t *state) {
    uint64_t z = (state[0] += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    float u = (float)(z >> 40) * (1.0f / 16777216.0f);
    float c = 0.0f;
    for (int i = 0; i < 32768; i++) {
        c += p[i];
        if (u < c) return i;
    }
    return 32767;
}

/* ------------------------------------------------------------------ */
/* 39-42  loss / optimizer                                             */
/* ------------------------------------------------------------------ */

float cref_cross_entropy_f32(float *logits, int *target) {
    float loss = 0.0f;
    for (int r = 0; r < 256; r++) {
        float *x = logits + r * 128;
        float m = -INFINITY;
        for (int c = 0; c < 128; c++) if (x[c] > m) m = x[c];
        float s = 0.0f;
        for (int c = 0; c < 128; c++) s += expf(x[c] - m);
        float lse = m + logf(s);
        loss += lse - x[target[r]];
    }
    return loss / 256.0f;
}

float cref_mse_f32(float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < 32768; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s / 32768.0f;
}

void cref_sgd_step_f32(float *param, float *grad, float lr) {
    for (int i = 0; i < 32768; i++) param[i] -= lr * grad[i];
}

void cref_adamw_step_f32(float *param, float *grad, float *m, float *v, float lr,
                        float beta1, float beta2, float eps, float wd, int t) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    for (int i = 0; i < 32768; i++) {
        float g = grad[i];
        m[i] = beta1 * m[i] + (1.0f - beta1) * g;
        v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        param[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * param[i]);
    }
}

/* ------------------------------------------------------------------ */
/* 43-45  tensor utilities                                             */
/* ------------------------------------------------------------------ */

void cref_transpose_f32(float *out, float *in) {
    for (int r = 0; r < 256; r++)
        for (int c = 0; c < 128; c++) out[c * 256 + r] = in[r * 128 + c];
}

void cref_layernorm_backward_f32(float *dx, float *dgamma, float *dbeta,
                                 float *x, float *dy, float *gamma) {
    for (int c = 0; c < 128; c++) { dgamma[c] = 0.0f; dbeta[c] = 0.0f; }
    for (int r = 0; r < 256; r++) {
        float *xr = x + r * 128;
        float *dyr = dy + r * 128;
        float *dxr = dx + r * 128;
        float sum = 0.0f;
        for (int c = 0; c < 128; c++) sum += xr[c];
        float mu = sum / 128.0f;
        float vs = 0.0f;
        for (int c = 0; c < 128; c++) {
            float d = xr[c] - mu;
            vs += d * d;
        }
        float var = vs / 128.0f;
        float inv = 1.0f / sqrtf(var + 1e-5f);
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int c = 0; c < 128; c++) {
            float xh = (xr[c] - mu) * inv;
            s1 += dyr[c] * gamma[c];
            s2 += dyr[c] * gamma[c] * xh;
        }
        for (int c = 0; c < 128; c++) {
            float xh = (xr[c] - mu) * inv;
            dxr[c] = gamma[c] * (dyr[c] - (s1 + xh * s2) / 128.0f) * inv;
            dgamma[c] += dyr[c] * xh;
            dbeta[c] += dyr[c];
        }
    }
}

void cref_embedding_gather_f32(float *out, float *table, int *tokens) {
    for (int t = 0; t < 128; t++)
        for (int d = 0; d < 64; d++) out[t * 64 + d] = table[tokens[t] * 64 + d];
}

/* ------------------------------------------------------------------ */
/* 46-50  XENO-specific                                               */
/* ------------------------------------------------------------------ */

void cref_pareto_exp_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i++) {
        float x = in[i];
        if (x < 0.0f) {
            out[i] = expf(x);
        } else {
            float t = 1.0f + 0.5f * x;
            out[i] = 1.0f / (t * t);
        }
    }
}

void cref_sinkhorn_4x4_f32(float *out, float *in) {
    for (int t = 0; t < 1024; t++) {
        float m[4][4];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) m[r][c] = in[t * 16 + r * 4 + c];
        for (int it = 0; it < 8; it++) {
            for (int r = 0; r < 4; r++) {
                float s = m[r][0] + m[r][1] + m[r][2] + m[r][3];
                for (int c = 0; c < 4; c++) m[r][c] /= s;
            }
            for (int c = 0; c < 4; c++) {
                float s = m[0][c] + m[1][c] + m[2][c] + m[3][c];
                for (int r = 0; r < 4; r++) m[r][c] /= s;
            }
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) out[t * 16 + r * 4 + c] = m[r][c];
    }
}

void cref_xeno_bf16_pack_unpack_f32(float *out, float *in) {
    for (int i = 0; i < 32768; i += 2) {
        uint16_t lo = f32_to_bf16(in[i]);
        uint16_t hi = f32_to_bf16(in[i + 1]);
        out[i] = bits_f32((uint32_t)lo << 16);
        out[i + 1] = bits_f32((uint32_t)hi << 16);
    }
}

void cref_xpv4_topk_f32(int *idx, float *score, float *db, float *query) {
    for (int t = 0; t < 8; t++) {
        score[t] = -INFINITY;
        idx[t] = -1;
    }
    for (int r = 0; r < 1024; r++) {
        float s = 0.0f;
        for (int d = 0; d < 64; d++) s += db[r * 64 + d] * query[d];
        top8_insert(idx, score, s, r);
    }
}

/* ------------------------------------------------------------------ */
/* 51+  transformer families (issue #18)                              */
/* ------------------------------------------------------------------ */

void cref_conv2d_f32(float *out, float *in, float *wgt, float *bias) {
    for (int n = 0; n < 8; n++)
        for (int o = 0; o < 8; o++)
            for (int h = 0; h < 14; h++)
                for (int w = 0; w < 14; w++) {
                    float acc = bias[o];
                    for (int c = 0; c < 16; c++)
                        for (int kh = 0; kh < 3; kh++)
                            for (int kw = 0; kw < 3; kw++)
                                acc += in[((n * 16 + c) * 16 + h + kh) * 16 + w + kw] *
                                       wgt[((o * 16 + c) * 3 + kh) * 3 + kw];
                    out[((n * 8 + o) * 14 + h) * 14 + w] = acc;
                }
}

/* unrolled window: gcc 15.2 miscompiles the loop form at -O3 -mavx2 */
void cref_maxpool2d_f32(float *out, float *in) {
    for (int n = 0; n < 8; n++)
        for (int c = 0; c < 16; c++)
            for (int h = 0; h < 8; h++)
                for (int w = 0; w < 8; w++) {
                    int b = ((n * 16 + c) * 16 + h * 2) * 16 + w * 2;
                    float m0 = in[b] > in[b + 1] ? in[b] : in[b + 1];
                    float m1 = in[b + 16] > in[b + 17] ? in[b + 16] : in[b + 17];
                    out[((n * 16 + c) * 8 + h) * 8 + w] = m0 > m1 ? m0 : m1;
                }
}

void cref_batched_gemm_f32(float *C, float *A, float *B) {
    for (int b = 0; b < 4; b++)
        for (int i = 0; i < 64; i++) {
            float acc[64] = {0};
            for (int k = 0; k < 64; k++) {
                float aik = A[(b * 64 + i) * 64 + k];
                for (int j = 0; j < 64; j++) acc[j] += aik * B[(b * 64 + k) * 64 + j];
            }
            for (int j = 0; j < 64; j++) C[(b * 64 + i) * 64 + j] = acc[j];
        }
}

void cref_gqa_attention_f32(float *O, float *Q, float *K, float *V) {
    float row[64];
    for (int h = 0; h < 8; h++) {
        int kvh = h / 4;
        for (int i = 0; i < 64; i++) {
            for (int j = 0; j < 64; j++) {
                if (j <= i) {
                    float acc = 0.0f;
                    for (int d = 0; d < 64; d++)
                        acc += Q[(h * 64 + i) * 64 + d] * K[(kvh * 64 + j) * 64 + d];
                    row[j] = acc * 0.125f;
                } else {
                    row[j] = -1e30f;
                }
            }
            float m = row[0];
            for (int j = 1; j < 64; j++) if (row[j] > m) m = row[j];
            float sum = 0.0f;
            for (int j = 0; j < 64; j++) {
                row[j] = expf(row[j] - m);
                sum += row[j];
            }
            for (int d = 0; d < 64; d++) {
                float acc = 0.0f;
                for (int j = 0; j < 64; j++) acc += row[j] * V[(kvh * 64 + j) * 64 + d];
                O[(h * 64 + i) * 64 + d] = acc / sum;
            }
        }
    }
}

void cref_fused_attn_kv_cache_f32(float *O, float *Q, float *K, float *V,
                                 float *Kc, float *Vc, int *slot) {
    float row[128];
    for (int h = 0; h < 4; h++)
        for (int t = 0; t < 128; t++) {
            int p = slot[t];
            for (int d = 0; d < 64; d++) {
                Kc[(h * 256 + p) * 64 + d] = K[(h * 128 + t) * 64 + d];
                Vc[(h * 256 + p) * 64 + d] = V[(h * 128 + t) * 64 + d];
            }
            for (int j = 0; j < 128; j++) {
                if (j <= t) {
                    int pos = slot[j];
                    float acc = 0.0f;
                    for (int d = 0; d < 64; d++)
                        acc += Q[(h * 128 + t) * 64 + d] * Kc[(h * 256 + pos) * 64 + d];
                    row[j] = acc * 0.125f;
                } else {
                    row[j] = -1e30f;
                }
            }
            float m = row[0];
            for (int j = 1; j < 128; j++) if (row[j] > m) m = row[j];
            float sum = 0.0f;
            for (int j = 0; j < 128; j++) {
                row[j] = expf(row[j] - m);
                sum += row[j];
            }
            for (int d = 0; d < 64; d++) {
                float acc = 0.0f;
                for (int j = 0; j < 128; j++) acc += row[j] * Vc[(h * 256 + slot[j]) * 64 + d];
                O[(h * 128 + t) * 64 + d] = acc / sum;
            }
        }
}

void cref_int4_dequant_gemm_f32(float *C, float *A, int8_t *Wq, float *scale) {
    for (int i = 0; i < 64; i++) {
        float acc[64] = {0};
        for (int k = 0; k < 128; k++) {
            float aik = A[i * 128 + k];
            float sk = scale[k];
            for (int j = 0; j < 64; j++) {
                int b = Wq[k * 32 + j / 2];
                int nib = (j % 2 == 0) ? (b & 15) : ((b >> 4) & 15);
                acc[j] += aik * ((float)(nib - 8) * sk);
            }
        }
        for (int j = 0; j < 64; j++) C[i * 64 + j] = acc[j];
    }
}

void cref_dropout_f32(float *out, float *in, uint32_t *rnd, float p) {
    float keep = 1.0f - p;
    for (int i = 0; i < 32768; i++) {
        float u = (float)(rnd[i] >> 8) * (1.0f / 16777216.0f);
        out[i] = u >= p ? in[i] / keep : 0.0f;
    }
}

void cref_embedding_backward_f32(float *dtable, float *dy, int *tokens) {
    for (int r = 0; r < 1024; r++)
        for (int d = 0; d < 64; d++) dtable[r * 64 + d] = 0.0f;
    for (int t = 0; t < 128; t++) {
        int tok = tokens[t];
        for (int d = 0; d < 64; d++) dtable[tok * 64 + d] += dy[t * 64 + d];
    }
}

void cref_rope_backward_f32(float *dq, float *dk) {
    for (int h = 0; h < 4; h++)
        for (int pos = 0; pos < 128; pos++)
            for (int d = 0; d < 32; d++) {
                float ang = (float)pos * powf(10000.0f, -2.0f * (float)d / 64.0f);
                float c = cosf(ang);
                float s = sinf(ang);
                int base = (h * 128 + pos) * 64;
                float ax = dq[base + d];
                float ay = dq[base + d + 32];
                dq[base + d] = ax * c + ay * s;
                dq[base + d + 32] = -ax * s + ay * c;
                float kx = dk[base + d];
                float ky = dk[base + d + 32];
                dk[base + d] = kx * c + ky * s;
                dk[base + d + 32] = -kx * s + ky * c;
            }
}

void cref_fused_residual_rmsnorm_f32(float *out, float *res, float *x, float *gamma) {
    for (int r = 0; r < 256; r++) {
        float *rr = res + r * 128;
        float *xr = x + r * 128;
        float *o = out + r * 128;
        for (int c = 0; c < 128; c++) rr[c] += xr[c];
        float s = 0.0f;
        for (int c = 0; c < 128; c++) s += rr[c] * rr[c];
        float inv = 1.0f / sqrtf(s / 128.0f + 1e-6f);
        for (int c = 0; c < 128; c++) o[c] = rr[c] * inv * gamma[c];
    }
}

static void top16_insert(int *idx, float *val, float v, int i) {
    if (!(v > val[15])) return;
    int j = 15;
    while (j > 0 && val[j - 1] < v) {
        val[j] = val[j - 1];
        idx[j] = idx[j - 1];
        j--;
    }
    val[j] = v;
    idx[j] = i;
}

void cref_top_k16_f32(int *idx, float *val, float *in) {
    for (int t = 0; t < 16; t++) {
        val[t] = -INFINITY;
        idx[t] = -1;
    }
    for (int i = 0; i < 32768; i++) top16_insert(idx, val, in[i], i);
}

void cref_histogram_softmax_f32(float *out, float *in) {
    float lo = in[0];
    float hi = in[0];
    for (int i = 1; i < 32768; i++) {
        if (in[i] < lo) lo = in[i];
        if (in[i] > hi) hi = in[i];
    }
    int hist[256] = {0};
    float range = hi - lo + 1e-12f;
    for (int i = 0; i < 32768; i++) {
        int bin = (int)((in[i] - lo) * 256.0f / range);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        hist[bin]++;
    }
    float m = -INFINITY;
    for (int j = 0; j < 256; j++) {
        float hv = (float)hist[j];
        if (hv > m) m = hv;
    }
    float sum = 0.0f;
    for (int j = 0; j < 256; j++) {
        float e = expf((float)hist[j] - m);
        out[j] = e;
        sum += e;
    }
    for (int j = 0; j < 256; j++) out[j] /= sum;
}

/* ------------------------------------------------------- Plato's Key */
/* Orthogonal Procrustes fit (Higham polar iteration) and the adjoint
 * transfer, from xpv4-plato-d128/xp_plato_d128.c at D=128, 512 anchors. */

#define PLATO_D 128
#define PLATO_NA 512

static void plato_mv(const double *R, const double *x, double *y) {
    for (int i = 0; i < PLATO_D; i++) { double s = 0; for (int j = 0; j < PLATO_D; j++) s += R[i * PLATO_D + j] * x[j]; y[i] = s; }
}

static void plato_mvt(const double *R, const double *x, double *y) {
    for (int j = 0; j < PLATO_D; j++) { double s = 0; for (int i = 0; i < PLATO_D; i++) s += R[i * PLATO_D + j] * x[i]; y[j] = s; }
}

static double plato_frob(const double *A) {
    double s = 0; for (int i = 0; i < PLATO_D * PLATO_D; i++) s += A[i] * A[i]; return sqrt(s);
}

static int plato_inv(const double *A, double *out) {
    static double M[PLATO_D][2 * PLATO_D];
    for (int i = 0; i < PLATO_D; i++) { for (int j = 0; j < PLATO_D; j++) M[i][j] = A[i * PLATO_D + j]; for (int j = 0; j < PLATO_D; j++) M[i][PLATO_D + j] = (i == j) ? 1.0 : 0.0; }
    for (int c = 0; c < PLATO_D; c++) {
        int piv = c; double best = fabs(M[c][c]);
        for (int r = c + 1; r < PLATO_D; r++) if (fabs(M[r][c]) > best) { best = fabs(M[r][c]); piv = r; }
        if (best < 1e-300) return 0;
        if (piv != c) for (int j = 0; j < 2 * PLATO_D; j++) { double t = M[c][j]; M[c][j] = M[piv][j]; M[piv][j] = t; }
        double inv = 1.0 / M[c][c];
        for (int j = 0; j < 2 * PLATO_D; j++) M[c][j] *= inv;
        for (int r = 0; r < PLATO_D; r++) if (r != c) { double f = M[r][c]; if (f != 0) for (int j = 0; j < 2 * PLATO_D; j++) M[r][j] -= f * M[c][j]; }
    }
    for (int i = 0; i < PLATO_D; i++) for (int j = 0; j < PLATO_D; j++) out[i * PLATO_D + j] = M[i][PLATO_D + j];
    return 1;
}

double cref_plato_fit_f64(double *R, double *A, double *B) {
    static double M[PLATO_D * PLATO_D], inv[PLATO_D * PLATO_D], invT[PLATO_D * PLATO_D];
    for (int i = 0; i < PLATO_D; i++) for (int j = 0; j < PLATO_D; j++) {
        double s = 0;
        for (int p = 0; p < PLATO_NA; p++) s += B[i * PLATO_NA + p] * A[j * PLATO_NA + p];
        M[i * PLATO_D + j] = s;
    }
    double mn = plato_frob(M);
    for (int i = 0; i < PLATO_D * PLATO_D; i++) R[i] = M[i] / mn;
    for (int it = 0; it < 40; it++) {
        if (!plato_inv(R, inv)) return 0.0;
        for (int i = 0; i < PLATO_D; i++) for (int j = 0; j < PLATO_D; j++) invT[i * PLATO_D + j] = inv[j * PLATO_D + i];
        for (int i = 0; i < PLATO_D * PLATO_D; i++) R[i] = 0.5 * (R[i] + invT[i]);
    }
    double tr = 0;
    for (int i = 0; i < PLATO_D; i++) for (int j = 0; j < PLATO_D; j++) tr += R[i * PLATO_D + j] * M[i * PLATO_D + j];
    double Af2 = 0;
    for (int p = 0; p < PLATO_NA; p++) for (int d = 0; d < PLATO_D; d++) Af2 += A[d * PLATO_NA + p] * A[d * PLATO_NA + p];
    return tr / Af2;
}

void cref_plato_adjoint_f64(double *out, double *R, double *q, double s) {
    double t[PLATO_D];
    plato_mvt(R, q, t);
    for (int j = 0; j < PLATO_D; j++) out[j] = s * t[j];
}

void cref_plato_transfer_f64(double *out, double *R, double *v, double s) {
    double t[PLATO_D];
    plato_mv(R, v, t);
    for (int i = 0; i < PLATO_D; i++) out[i] = s * t[i];
}

/* --------------------------------------- shape scaling (issue #16) */
/* The same softmax row kernel at three shapes. The shape table lives here once
 * and mirrors the consts at the end of kernels.xl. */

#define SC_COLS 128
#define SC_ROWS_S 128
#define SC_ROWS_M 512
#define SC_ROWS_L 2048

static void softmax_row_f32(float *out, float *in) {
    float m = in[0];
    for (int c = 1; c < SC_COLS; c++) if (in[c] > m) m = in[c];
    float s = 0.0f;
    for (int c = 0; c < SC_COLS; c++) {
        float e = expf(in[c] - m);
        out[c] = e;
        s += e;
    }
    for (int c = 0; c < SC_COLS; c++) out[c] /= s;
}

void cref_softmax_scaling_small_f32(float *out, float *in) {
    for (int r = 0; r < SC_ROWS_S; r++)
        softmax_row_f32(out + r * SC_COLS, in + r * SC_COLS);
}

void cref_softmax_scaling_mid_f32(float *out, float *in) {
    for (int r = 0; r < SC_ROWS_M; r++)
        softmax_row_f32(out + r * SC_COLS, in + r * SC_COLS);
}

void cref_softmax_scaling_large_f32(float *out, float *in) {
    for (int r = 0; r < SC_ROWS_L; r++)
        softmax_row_f32(out + r * SC_COLS, in + r * SC_COLS);
}

/* ----------------------------------------------- streaming (issue #16) */
/* 4M f32 = 16 MB per buffer: the working set is far beyond the 4 MB L3. */

#define STREAM_N (4 * 1024 * 1024)

void cref_stream_add_f32(float *out, float *a, float *b) {
    for (int i = 0; i < STREAM_N; i++) out[i] = a[i] + b[i];
}

void cref_stream_relu_f32(float *out, float *in) {
    for (int i = 0; i < STREAM_N; i++) out[i] = in[i] > 0.0f ? in[i] : 0.0f;
}

/* --------------------------------------- numeric kernels (codex ports) */

/* Kulisch exact accumulator, signed: positive and negative magnitudes as
 * 352-bit integers in units of 2^-149 (11 x u32), subtract the smaller from
 * the larger at the end. Every finite f32 contributes exactly; the result is
 * rounded once to f32 (nearest even). +-inf/NaN are outside the contract. */
static uint32_t acc_bit(const uint32_t *a, int i) {
    if (i < 0) return 0;
    return (a[i >> 5] >> (i & 31)) & 1u;
}

static void acc_add(uint32_t *a, uint32_t u) {
    uint32_t ef = u >> 23, fr = u & 0x007FFFFFu;
    uint32_t m = fr;
    int p = 0;
    if (ef) { m = fr | 0x00800000u; p = (int)ef - 1; } /* value = m * 2^(p-149) */
    int wi = p >> 5, bi = p & 31;
    uint64_t lo = (uint64_t)m << bi;
    uint64_t carry = ((uint64_t)a[wi] + (lo & 0xFFFFFFFFu)) >> 32;
    a[wi] = (uint32_t)((uint64_t)a[wi] + (lo & 0xFFFFFFFFu));
    uint32_t hi = (uint32_t)(lo >> 32) + (uint32_t)carry;
    int q = wi + 1;
    while (hi) {
        uint32_t c = a[q] + hi;
        hi = c < hi ? 1u : 0u;
        a[q] = c;
        q++;
    }
}

static int acc_cmp(const uint32_t *a, const uint32_t *b) {
    for (int j = 10; j >= 0; j--)
        if (a[j] != b[j]) return a[j] > b[j] ? 1 : -1;
    return 0;
}

static void acc_sub(uint32_t *a, const uint32_t *b) {
    uint32_t borrow = 0;
    for (int w = 0; w < 11; w++) {
        uint64_t t = (uint64_t)a[w] - (uint64_t)b[w] - (uint64_t)borrow;
        a[w] = (uint32_t)(t & 0xFFFFFFFFu);
        borrow = (uint32_t)((t >> 32) & 1u);
    }
}

static float acc_round(const uint32_t *a, int up) {
    int L = -1;
    for (int j = 10; j >= 0 && L < 0; j--)
        if (a[j]) {
            int b = 31;
            while (!((a[j] >> b) & 1u)) b--;
            L = 32 * j + b;
        }
    if (L < 0) return 0.0f;
    uint32_t sb = up ? 0x80000000u : 0u;
    if (L < 23) return bits_f32(a[0] | sb); /* exact subnormal */
    uint32_t mant = 0;
    for (int k = 0; k < 24; k++) mant = (mant << 1) | acc_bit(a, L - k);
    uint32_t guard = acc_bit(a, L - 24);
    uint32_t sticky = 0;
    for (int i = 0; i < L - 24; i++) sticky |= acc_bit(a, i);
    if (guard && (sticky || (mant & 1u))) mant++;
    int n = L - 149;
    if (mant == 0x01000000u) { mant = 0x00800000u; n++; }
    if (n > 127) return bits_f32(0x7F800000u | sb); /* overflow to +-inf */
    return bits_f32(((uint32_t)(n + 127) << 23) | (mant & 0x007FFFFFu) | sb);
}

float cref_kulisch_sum_f32(float *in) {
    uint32_t pos[11] = {0}, neg[11] = {0};
    for (int i = 0; i < 32768; i++) {
        uint32_t u = f32_bits(in[i]);
        if ((u & 0x7FFFFFFFu) == 0) continue;
        if ((u & 0x7F800000u) == 0x7F800000u) continue;
        if (u >> 31) acc_add(neg, u & 0x7FFFFFFFu); else acc_add(pos, u);
    }
    int c = acc_cmp(pos, neg);
    if (c > 0) { acc_sub(pos, neg); return acc_round(pos, 0); }
    if (c < 0) { acc_sub(neg, pos); return acc_round(neg, 1); }
    return 0.0f;
}

/* Float radix sort: LSD radix over the order-preserving phi32 key,
 * 11 + 11 + 10 bits, three stable passes of a 2048-entry histogram. */
static uint32_t phi32(float x) {
    uint32_t u = f32_bits(x);
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

void cref_radix_sort_f32(float *out, float *in) {
    static uint32_t key[32768];
    static uint32_t tmp[32768];
    static uint32_t cnt[2048];
    for (int i = 0; i < 32768; i++) key[i] = phi32(in[i]);
    for (int pass = 0; pass < 3; pass++) {
        int shift = pass * 11;
        int nb = pass == 2 ? 1024 : 2048;
        uint32_t msk = (uint32_t)(nb - 1);
        for (int b = 0; b < nb; b++) cnt[b] = 0;
        for (int i = 0; i < 32768; i++) cnt[(key[i] >> shift) & msk]++;
        uint32_t sum = 0;
        for (int b = 0; b < nb; b++) { uint32_t c0 = cnt[b]; cnt[b] = sum; sum += c0; }
        for (int i = 0; i < 32768; i++) tmp[cnt[(key[i] >> shift) & msk]++] = key[i];
        for (int i = 0; i < 32768; i++) key[i] = tmp[i];
    }
    for (int i = 0; i < 32768; i++) out[i] = bits_f32(key[i]);
}

/* Hamming sketch: sign bits of 64 inputs per u64 word, total popcount. */
uint32_t cref_hamming64_sketch_f32(uint64_t *out, float *in) {
    uint32_t total = 0;
    for (int w = 0; w < 512; w++) {
        uint64_t word = 0;
        for (int b = 0; b < 64; b++) word |= (uint64_t)(f32_bits(in[w * 64 + b]) >> 31) << b;
        out[w] = word;
        total += (uint32_t)__builtin_popcountll(word);
    }
    return total;
}

/* E8 quantizer: E8 = D8 (even-sum integers) union (D8 + 1/2). */
static void d8_round(const float *x, int *u) {
    int s = 0;
    for (int d = 0; d < 8; d++) { u[d] = (int)roundf(x[d]); s += u[d]; }
    if (s & 1) {
        int best = 0;
        float berr = -1.0f;
        for (int d = 0; d < 8; d++) {
            float e = fabsf(x[d] - (float)u[d]);
            if (e > berr) { berr = e; best = d; }
        }
        float down = fabsf(x[best] - (float)(u[best] - 1));
        float up = fabsf(x[best] - (float)(u[best] + 1));
        u[best] = down < up ? u[best] - 1 : u[best] + 1;
    }
}

float cref_e8_quantize_f32(float *out, float *in) {
    int u[8];
    d8_round(in, u);
    float dd = 0.0f;
    for (int d = 0; d < 8; d++) { float t = in[d] - (float)u[d]; dd += t * t; }
    float y[8];
    for (int d = 0; d < 8; d++) y[d] = in[d] - 0.5f;
    d8_round(y, u);
    float dh = 0.0f;
    for (int d = 0; d < 8; d++) { float t = in[d] - ((float)u[d] + 0.5f); dh += t * t; }
    if (dh < dd) {
        for (int d = 0; d < 8; d++) out[d] = (float)u[d] + 0.5f;
        return dh;
    }
    d8_round(in, u);
    for (int d = 0; d < 8; d++) out[d] = (float)u[d];
    return dd;
}
