"""Tests for runtime/xl_kv_gauge.h (C99/AVX2/scalar/ASan/macro-hygiene/Clang) and Python parity."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "runtime"
HEADER_PATH = RUNTIME_DIR / "xl_kv_gauge.h"
sys.path.insert(0, str(REPO_ROOT / "notebooks"))
sys.path.insert(0, str(REPO_ROOT))

import xl_kv_snap  # noqa: E402


_C_TEST_HARNESS = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xl_kv_gauge.h"

static uint32_t rng_state = 0x12345678u;
static float rand_gauss(void) {
    float acc = 0.0f;
    for (int iter = 0; iter < 12; ++iter) {
        rng_state = rng_state * 1664525u + 1013904223u;
        acc += (float)(rng_state >> 8) * (1.0f / 16777216.0f);
    }
    return acc - 6.0f;
}

static double sqnr_db(const float *ref, const float *got, size_t count) {
    double sig = 0.0;
    double err = 0.0;
    for (size_t idx = 0; idx < count; ++idx) {
        const double rv = (double)ref[idx];
        const double df = (double)got[idx] - rv;
        sig += rv * rv;
        err += df * df;
    }
    if (err <= 1e-30) return 999.0;
    return 10.0 * log10(sig / err);
}

static int test_f16_rne(void) {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.14159265f, 65504.0f, 1e-5f, 1e-7f, 1e10f};
    for (size_t idx = 0; idx < sizeof(vals) / sizeof(vals[0]); ++idx) {
        const uint16_t hb = xl_kvg_f32_to_f16(vals[idx]);
        const float rt = xl_kvg_f16_to_f32(hb);
        if (idx == 9) {
            if (!isinf(rt)) { fprintf(stderr, "f16 overflow failed\n"); return 1; }
        } else if (fabsf(vals[idx]) > 1e-4f && fabsf(rt - vals[idx]) > 0.002f * fabsf(vals[idx])) {
            fprintf(stderr, "f16 roundtrip failed for %g -> %g\n", vals[idx], rt);
            return 1;
        }
    }
    const float nan_v = strtof("NAN", NULL);
    if (!isnan(xl_kvg_f16_to_f32(xl_kvg_f32_to_f16(nan_v)))) {
        fprintf(stderr, "f16 NaN failed\n");
        return 1;
    }
    if (!isinf(xl_kvg_f16_to_f32(xl_kvg_f32_to_f16(-INFINITY)))) {
        fprintf(stderr, "f16 -inf failed\n");
        return 1;
    }
    return 0;
}

static int test_rope_partial_and_full(void) {
    const uint32_t dims[2][2] = {{64u, 64u}, {128u, 64u}};
    for (int tc = 0; tc < 2; ++tc) {
        const uint32_t hdim = dims[tc][0];
        const uint32_t rdim = dims[tc][1];
        float src[128], tmp[128], rec[128], cos_t[128], sin_t[128];
        for (uint32_t idx = 0; idx < hdim; ++idx) src[idx] = rand_gauss();
        if (xl_kvg_rope_sincos_f32(137u, hdim, rdim, 1000000.0f, cos_t, sin_t) != 0) return 1;
        if (xl_kvg_rope_apply_f32(src, cos_t, sin_t, hdim, rdim, tmp) != 0) return 1;
        /* In-place unwind */
        memcpy(rec, tmp, hdim * sizeof(float));
        if (xl_kvg_rope_unwind_f32(rec, cos_t, sin_t, hdim, rdim, rec) != 0) return 1;
        float worst = 0.0f;
        for (uint32_t idx = 0; idx < hdim; ++idx) {
            const float diff = fabsf(rec[idx] - src[idx]);
            if (diff > worst) worst = diff;
        }
        if (worst > 1e-5f) {
            fprintf(stderr, "rope unwind err=%g (hdim=%u rdim=%u)\n", worst, hdim, rdim);
            return 1;
        }
        /* NoPE tail must be exact identity */
        for (uint32_t idx = rdim; idx < hdim; ++idx) {
            if (tmp[idx] != src[idx]) {
                fprintf(stderr, "NoPE tail modified at %u\n", idx);
                return 1;
            }
        }
    }
    return 0;
}

static int test_identity_a(void) {
    const uint32_t n_q = 16u, n_kv = 8u, hdim = 128u, n_tok = 32u;
    float *vals = (float *)malloc((size_t)n_tok * n_kv * hdim * sizeof(float));
    float *mu_v = (float *)malloc((size_t)n_kv * hdim * sizeof(float));
    float *out_dir = (float *)calloc((size_t)n_q * hdim, sizeof(float));
    float *out_ida = (float *)calloc((size_t)n_q * hdim, sizeof(float));
    float *attn_w = (float *)malloc((size_t)n_tok * sizeof(float));
    if (!vals || !mu_v || !out_dir || !out_ida || !attn_w) return 1;

    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
            for (uint32_t dim = 0; dim < hdim; ++dim) {
                vals[((size_t)tok * n_kv + kvh) * hdim + dim] = rand_gauss() + 3.5f;
            }
        }
    }
    for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
        XlKvgMeanAccum acc;
        if (xl_kvg_mean_init(&acc, hdim) != 0) return 1;
        for (uint32_t tok = 0; tok < n_tok; ++tok) {
            if (xl_kvg_mean_add(&acc, &vals[((size_t)tok * n_kv + kvh) * hdim]) != 0) return 1;
        }
        if (xl_kvg_mean_finalize(&acc, &mu_v[(size_t)kvh * hdim]) != 0) return 1;
        xl_kvg_mean_free(&acc);
    }
    double wsum = 0.0;
    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        attn_w[tok] = expf(rand_gauss());
        wsum += (double)attn_w[tok];
    }
    for (uint32_t tok = 0; tok < n_tok; ++tok) attn_w[tok] = (float)((double)attn_w[tok] / wsum);

    const uint32_t gqa = n_q / n_kv;
    for (uint32_t qh = 0; qh < n_q; ++qh) {
        const uint32_t kvh = qh / gqa;
        for (uint32_t tok = 0; tok < n_tok; ++tok) {
            const float *vr = &vals[((size_t)tok * n_kv + kvh) * hdim];
            const float *mr = &mu_v[(size_t)kvh * hdim];
            for (uint32_t dim = 0; dim < hdim; ++dim) {
                out_dir[(size_t)qh * hdim + dim] += attn_w[tok] * vr[dim];
                out_ida[(size_t)qh * hdim + dim] += attn_w[tok] * (vr[dim] - mr[dim]);
            }
        }
    }
    if (xl_kvg_identity_a_restore_f32(out_ida, mu_v, n_q, n_kv, hdim) != 0) return 1;
    float worst = 0.0f;
    for (size_t idx = 0; idx < (size_t)n_q * hdim; ++idx) {
        const float diff = fabsf(out_ida[idx] - out_dir[idx]);
        if (diff > worst) worst = diff;
    }
    free(vals); free(mu_v); free(out_dir); free(out_ida); free(attn_w);
    if (worst > 2e-6f) {
        fprintf(stderr, "Identity-A worst=%g\n", worst);
        return 1;
    }
    return 0;
}

static int test_fwht_and_codecs(void) {
    const uint32_t n_rows = 64u, hdim = 128u;
    const size_t total = (size_t)n_rows * hdim;
    float *src = (float *)malloc(total * sizeof(float));
    float *rot = (float *)malloc(total * sizeof(float));
    float *rec = (float *)malloc(total * sizeof(float));
    uint8_t *q4 = (uint8_t *)malloc((total / 64u) * XL_KVG_Q4_BLK_BYTES);
    uint8_t *q3 = (uint8_t *)malloc((total / 64u) * XL_KVG_Q3_BLK_BYTES);
    if (!src || !rot || !rec || !q4 || !q3) return 1;

    for (size_t idx = 0; idx < total; ++idx) src[idx] = rand_gauss();
    memcpy(rot, src, total * sizeof(float));
    if (xl_kvg_block_rot_fwd_f32(rot, n_rows, hdim, 64u, 0xCAFEBABE12345678ULL) != 0) return 1;
    if (xl_kvg_block_rot_inv_f32(rot, n_rows, hdim, 64u, 0xCAFEBABE12345678ULL) != 0) return 1;
    float worst = 0.0f;
    for (size_t idx = 0; idx < total; ++idx) {
        const float diff = fabsf(rot[idx] - src[idx]);
        if (diff > worst) worst = diff;
    }
    if (worst > 1e-5f) { fprintf(stderr, "FWHT+Rad err=%g\n", worst); return 1; }

    if (xl_kvg_q4_pack_rows_f32(src, NULL, n_rows, hdim, 64u, 0ULL, q4) != 0) return 1;
    if (xl_kvg_q4_unpack_rows_f32(q4, NULL, n_rows, hdim, 64u, 0ULL, 0, rec) != 0) return 1;
    const double sq4 = sqnr_db(src, rec, total);
    if (sq4 < 20.0) { fprintf(stderr, "Q4 SQNR too low: %.2f dB\n", sq4); return 1; }

    if (xl_kvg_q3_pack_rows_f32(src, NULL, n_rows, hdim, 64u, 0ULL, q3) != 0) return 1;
    if (xl_kvg_q3_unpack_rows_f32(q3, NULL, n_rows, hdim, 64u, 0ULL, 0, rec) != 0) return 1;
    const double sq3 = sqnr_db(src, rec, total);
    if (sq3 < 14.5) { fprintf(stderr, "Q3 SQNR too low: %.2f dB\n", sq3); return 1; }

    /* Zero, NaN, and extreme outlier blocks must stay finite and safe */
    float edge[64];
    uint8_t eb4[XL_KVG_Q4_BLK_BYTES], eb3[XL_KVG_Q3_BLK_BYTES];
    float out_e[64];
    memset(edge, 0, sizeof(edge));
    xl_kvg_q4_pack_block_f32(edge, eb4);
    xl_kvg_q4_unpack_block_f32(eb4, out_e);
    xl_kvg_q3_pack_block_f32(edge, eb3);
    xl_kvg_q3_unpack_block_f32(eb3, out_e);
    edge[0] = strtof("NAN", NULL);
    edge[1] = INFINITY;
    edge[2] = -1e20f;
    edge[3] = 42.0f;
    xl_kvg_q4_pack_block_f32(edge, eb4);
    xl_kvg_q4_unpack_block_f32(eb4, out_e);
    for (int idx = 0; idx < 64; ++idx) if (!isfinite(out_e[idx])) return 1;
    xl_kvg_q3_pack_block_f32(edge, eb3);
    xl_kvg_q3_unpack_block_f32(eb3, out_e);
    for (int idx = 0; idx < 64; ++idx) if (!isfinite(out_e[idx])) return 1;

    free(src); free(rot); free(rec); free(q4); free(q3);
    return 0;
}

static int test_xgv1_hostile(void) {
    float mk[128], mv[128];
    for (int idx = 0; idx < 128; ++idx) { mk[idx] = (float)idx * 0.25f; mv[idx] = -(float)idx * 0.5f; }
    XlKvgXgv1Record rec = {0, 2u, 64u, mk, mv};
    XlKvgXgv1Table tbl = {1u, XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V, &rec};
    uint8_t *buf = NULL;
    size_t blen = 0u;
    if (xl_kvg_xgv1_serialize(&tbl, &buf, &blen) != 0) return 1;

    XlKvgXgv1Table parsed;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) != 0) return 1;
    if (parsed.n_records != 1u || parsed.records[0].n_kv != 2u || parsed.records[0].head_dim != 64u) return 1;
    if (memcmp(parsed.records[0].mu_k, mk, sizeof(mk)) != 0) return 1;
    if (memcmp(parsed.records[0].mu_v, mv, sizeof(mv)) != 0) return 1;
    xl_kvg_xgv1_free(&parsed);

    /* Truncated */
    if (xl_kvg_xgv1_deserialize(buf, blen - 1u, &parsed) == 0) return 1;
    /* 1-bit flip */
    buf[blen - 1u] ^= 0x01u;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) == 0) return 1;
    buf[blen - 1u] ^= 0x01u;
    /* Bad magic / version / flags */
    buf[0] ^= 0xFFu;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) == 0) return 1;
    buf[0] ^= 0xFFu;
    buf[4] = 9u;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) == 0) return 1;
    buf[4] = 1u;
    buf[12] = 7u;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) == 0) return 1;
    free(buf);

    /* Empty table */
    XlKvgXgv1Table empty_t = {0u, 0u, NULL};
    if (xl_kvg_xgv1_serialize(&empty_t, &buf, &blen) != 0) return 1;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) != 0) return 1;
    xl_kvg_xgv1_free(&parsed);
    free(buf);

    /* NaN inside payload (with recomputed valid CRC32C) must be rejected */
    float bad_k[128];
    memcpy(bad_k, mk, sizeof(mk));
    bad_k[5] = strtof("NAN", NULL);
    XlKvgXgv1Record bad_rec = {0, 2u, 64u, bad_k, mv};
    XlKvgXgv1Table bad_tbl = {1u, XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V, &bad_rec};
    if (xl_kvg_xgv1_serialize(&bad_tbl, &buf, &blen) != 0) return 1;
    if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) == 0) return 1;
    free(buf);

    /* Zero / oversized dims */
    XlKvgXgv1Record ov_rec = {0, 0u, 64u, mk, mv};
    XlKvgXgv1Table ov_tbl = {1u, XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V, &ov_rec};
    if (xl_kvg_xgv1_serialize(&ov_tbl, &buf, &blen) == 0) return 1;
    ov_rec.n_kv = XL_KVG_XGV1_MAX_DIM + 1u;
    if (xl_kvg_xgv1_serialize(&ov_tbl, &buf, &blen) == 0) return 1;

    /* IM079: flags == 0 with n_records > 0 must be rejected in serialize & deserialize */
    XlKvgXgv1Record empty_f_rec = {0, 2u, 64u, NULL, NULL};
    XlKvgXgv1Table empty_f_tbl = {1u, 0u, &empty_f_rec};
    if (xl_kvg_xgv1_serialize(&empty_f_tbl, &buf, &blen) >= 0) return 1;
    {
        uint8_t raw[XL_KVG_XGV1_HDR_SZ + XL_KVG_XGV1_REC_HDR];
        memset(raw, 0, sizeof(raw));
        xl_kvg_wr_u32_le(raw + 0u, XL_KVG_XGV1_MAGIC);
        xl_kvg_wr_u32_le(raw + 4u, XL_KVG_XGV1_VERSION);
        xl_kvg_wr_u32_le(raw + 8u, 1u);
        xl_kvg_wr_u32_le(raw + 12u, 0u);
        xl_kvg_wr_u32_le(raw + 16u, XL_KVG_XGV1_REC_HDR);
        xl_kvg_wr_u32_le(raw + XL_KVG_XGV1_HDR_SZ + 0u, 0u);
        xl_kvg_wr_u32_le(raw + XL_KVG_XGV1_HDR_SZ + 4u, 2u);
        xl_kvg_wr_u32_le(raw + XL_KVG_XGV1_HDR_SZ + 8u, 64u);
        xl_kvg_wr_u32_le(raw + 20u, xl_kvg_crc32c(0u, raw + XL_KVG_XGV1_HDR_SZ, XL_KVG_XGV1_REC_HDR));
        if (xl_kvg_xgv1_deserialize(raw, sizeof(raw), &parsed) >= 0) return 1;
    }

    /* IM079: duplicate layer_id must be rejected in serialize & deserialize */
    XlKvgXgv1Record dup_recs[2] = {
        {7, 2u, 64u, mk, mv},
        {7, 2u, 64u, mk, mv}
    };
    XlKvgXgv1Table dup_tbl = {2u, XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V, dup_recs};
    if (xl_kvg_xgv1_serialize(&dup_tbl, &buf, &blen) >= 0) return 1;
    {
        XlKvgXgv1Record ok_recs[2] = {
            {7, 2u, 64u, mk, mv},
            {8, 2u, 64u, mk, mv}
        };
        XlKvgXgv1Table ok_tbl = {2u, XL_KVG_XGV1_FLAG_K | XL_KVG_XGV1_FLAG_V, ok_recs};
        if (xl_kvg_xgv1_serialize(&ok_tbl, &buf, &blen) != 0) return 1;
        /* Patch second record layer_id to 7 and recompute payload CRC32C */
        const size_t rec1_off = XL_KVG_XGV1_HDR_SZ + XL_KVG_XGV1_REC_HDR + 2u * sizeof(mk);
        xl_kvg_wr_u32_le(buf + rec1_off, 7u);
        xl_kvg_wr_u32_le(buf + 20u, xl_kvg_crc32c(0u, buf + XL_KVG_XGV1_HDR_SZ, blen - XL_KVG_XGV1_HDR_SZ));
        if (xl_kvg_xgv1_deserialize(buf, blen, &parsed) >= 0) return 1;
        free(buf);
    }

    /* IM079: Q3 large-scale (> 65504) preserves relative ratios instead of flattening */
    {
        float hi[64], hi_out[64];
        uint8_t hi_q3[XL_KVG_Q3_BLK_BYTES];
        for (int idx = 0; idx < 64; ++idx) {
            hi[idx] = (idx < 32) ? 1e5f : 2e5f;
        }
        xl_kvg_q3_pack_block_f32(hi, hi_q3);
        xl_kvg_q3_unpack_block_f32(hi_q3, hi_out);
        if (!(hi_out[32] > hi_out[0] * 1.1f)) return 1;
        for (int idx = 0; idx < 64; ++idx) {
            if (!isfinite(hi_out[idx])) return 1;
        }
        /* Tiny 1e-23f block produces distinct 3-bit codes (no sum_sq underflow) */
        float tiny[64];
        uint8_t tiny_q3[XL_KVG_Q3_BLK_BYTES];
        for (int idx = 0; idx < 64; ++idx) {
            tiny[idx] = (idx < 32) ? -1e-23f : 2e-23f;
        }
        xl_kvg_q3_pack_block_f32(tiny, tiny_q3);
        const uint32_t c0 = (uint32_t)(tiny_q3[2] & 3u) | (((uint32_t)(tiny_q3[18] & 1u)) << 2);
        const uint32_t c32 = (uint32_t)(tiny_q3[10] & 3u) | (((uint32_t)(tiny_q3[22] & 1u)) << 2);
        if (!(c32 > c0)) return 1;
    }
    return 0;
}

int main(void) {
    if (test_f16_rne() != 0) return 1;
    if (test_rope_partial_and_full() != 0) return 2;
    if (test_identity_a() != 0) return 3;
    if (test_fwht_and_codecs() != 0) return 4;
    if (test_xgv1_hostile() != 0) return 5;
    printf("XL_KV_GAUGE_C_ALL_PASS\n");
    return 0;
}
"""


def _compile_and_run(cc: str, flags: list[str], tmp_path: Path, tag: str) -> None:
    src = tmp_path / f"kvg_{tag}.c"
    exe = tmp_path / f"kvg_{tag}"
    src.write_text(_C_TEST_HARNESS, encoding="utf-8")
    cmd = [cc, *flags, "-I", str(RUNTIME_DIR), str(src), "-lm", "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"compile failed ({tag}):\n{r.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"run failed ({tag}): rc={run.returncode}\n{run.stderr}"
    assert "XL_KV_GAUGE_C_ALL_PASS" in run.stdout


def test_xl_kv_gauge_c_matrix(tmp_path: Path):
    gcc = shutil.which("gcc")
    assert gcc, "gcc required"
    base = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-DNDEBUG", "-ffp-contract=off"]
    _compile_and_run(gcc, ["-O3", *base], tmp_path, "gcc_opt")
    _compile_and_run(gcc, ["-O2", "-DXL_KVG_FORCE_SCALAR", *base], tmp_path, "gcc_scalar")
    _compile_and_run(gcc, ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-std=c99", "-Wall", "-Wextra", "-Werror"], tmp_path, "gcc_asan")
    # Macro hygiene -DA=1..-DW=1
    macro_flags = [f"-D{chr(c)}=1" for c in range(ord("A"), ord("W") + 1)]
    hyg_c = tmp_path / "hyg.c"
    hyg_o = tmp_path / "hyg.o"
    hyg_c.write_text('#include "xl_kv_gauge.h"\nint main(void){return 0;}\n', encoding="utf-8")
    r = subprocess.run([gcc, *base, *macro_flags, "-c", "-I", str(RUNTIME_DIR), str(hyg_c), "-o", str(hyg_o)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"macro hygiene failed:\n{r.stderr}"

    clang = shutil.which("clang")
    if clang:
        _compile_and_run(clang, ["-O3", *base], tmp_path, "clang_opt")


def test_kv_gauge_c_and_numpy_byte_exact_and_xgv1_interop(tmp_path: Path):
    lib = xl_kv_snap._get_kvg_c_lib()
    assert lib is not None, "expected compiled xl_kv_gauge.h wrapper"

    rng = np.random.default_rng(123)
    src = rng.standard_normal((19, 128)).astype(np.float32) * 1.7 + 0.5
    mu = src.mean(axis=0).astype(np.float32)

    for codec in ("q4_spear", "q3_gauss"):
        for rot_block in (0, 64):
            packed_c = xl_kv_snap._pack_rows(src, mu, codec, rot_block, use_c=True)
            packed_np = xl_kv_snap._pack_rows(src, mu, codec, rot_block, use_c=False)
            assert packed_c == packed_np, f"byte mismatch for {codec} rot={rot_block}"
            dec_c = xl_kv_snap._unpack_rows(packed_c, mu, 19, 128, codec, rot_block, restore_mu=True, use_c=True)
            dec_np = xl_kv_snap._unpack_rows(packed_np, mu, 19, 128, codec, rot_block, restore_mu=True, use_c=False)
            np.testing.assert_allclose(dec_c, dec_np, rtol=1e-6, atol=1e-6)

    # Cross-verify Python save_xgv1 -> C xl_kvg_xgv1_deserialize
    mu_k = rng.standard_normal((3, 2 * 64)).astype(np.float32)
    mu_v = rng.standard_normal((3, 2 * 64)).astype(np.float32)
    xgv_p = tmp_path / "calib.xgv1"
    xl_kv_snap.save_xgv1(xgv_p, mu_k, mu_v, n_kv=2, head_dim=64)
    lk, lv, meta = xl_kv_snap.load_xgv1(xgv_p)
    assert np.array_equal(lk, mu_k)
    assert np.array_equal(lv, mu_v)
    assert len(meta) == 3

    gcc = shutil.which("gcc")
    if gcc:
        c_src = tmp_path / "read_xgv1.c"
        exe = tmp_path / "read_xgv1"
        c_src.write_text(
            r"""
#include <stdio.h>
#include <stdlib.h>
#include "xl_kv_gauge.h"
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 2;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) return 3;
    fclose(fp);
    XlKvgXgv1Table tbl;
    int rc = xl_kvg_xgv1_deserialize(buf, (size_t)sz, &tbl);
    free(buf);
    if (rc != 0 || tbl.n_records != 3u) return 4;
    if (tbl.records[2].layer_id != 2 || tbl.records[2].n_kv != 2u || tbl.records[2].head_dim != 64u) return 5;
    xl_kvg_xgv1_free(&tbl);
    return 0;
}
""",
            encoding="utf-8",
        )
        r = subprocess.run([gcc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(RUNTIME_DIR), str(c_src), "-lm", "-o", str(exe)], capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr
        run = subprocess.run([str(exe), str(xgv_p)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C XGV1 interop failed rc={run.returncode}"

    # Python tamper check
    raw = bytearray(xgv_p.read_bytes())
    raw[-1] ^= 0x01
    bad_p = tmp_path / "bad.xgv1"
    bad_p.write_bytes(raw)
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        xl_kv_snap.load_xgv1(bad_p)
