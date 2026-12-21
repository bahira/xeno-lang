#!/usr/bin/env python3
"""Tests for M3 (XL-TERNLOG), lib/kan.xl, PDF Type 4 compiler, and OpenType GSUB compiler."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc
from tools import xl_gsub_compiler, xl_to_pdf_type4


class TestTernlogAndCompanions(unittest.TestCase):
    def test_runtime_ternlog_all_256_imm8(self) -> None:
        c_src = r"""
#define _POSIX_C_SOURCE 199309L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "xl_runtime.h"

static uint32_t oracle_ternlog(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {
    uint32_t out = 0u;
    for (int bit = 0; bit < 32; ++bit) {
        uint32_t m = (((a >> bit) & 1u) << 2) | (((b >> bit) & 1u) << 1) | ((c >> bit) & 1u);
        out |= ((imm8 >> m) & 1u) << bit;
    }
    return out;
}

int main(void) {
    enum { N = 37 }; /* non-multiple of 16 to test scalar tail */
    uint32_t a[N], b[N], c[N], out[N];
    uint32_t s = 0x12345678u;
    for (int i = 0; i < N; ++i) {
        s = xl_lcg_next(s); a[i] = s;
        s = xl_lcg_next(s); b[i] = s;
        s = xl_lcg_next(s); c[i] = s;
    }
    for (uint32_t imm = 0; imm < 256; ++imm) {
        xl_ternlog_batch_u32(out, a, b, c, N, (uint8_t)imm);
        for (int i = 0; i < N; ++i) {
            uint32_t want = oracle_ternlog(a[i], b[i], c[i], imm);
            assert(xl_ternlog_u32(a[i], b[i], c[i], imm) == want);
            assert(out[i] == want);
        }
    }
    assert(xl_ternlog_u32(a[0], b[0], c[0], 0x96u) == xl_csa_sum_u32(a[0], b[0], c[0]));
    assert(xl_ternlog_u32(a[0], b[0], c[0], 0xE8u) == xl_csa_carry_u32(a[0], b[0], c[0]));
    assert(xl_ternlog_u32(a[0], b[0], c[0], 0xCAu) == xl_mux_u32(a[0], b[0], c[0]));
    xl_ternlog_batch_u32(NULL, NULL, NULL, NULL, 0, 0x96u);
    printf("has_avx512=%d ALL_256_PASS\n", xl_ternlog_has_avx512());
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "t.c")
            exe = os.path.join(tmp, "t")
            with open(sp, "w", encoding="utf-8") as fh:
                fh.write(c_src)
            # Compiled WITHOUT global -mavx512f (runtime dispatch only) in strict C99 -Werror
            subprocess.run(
                ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{os.path.join(ROOT, 'runtime')}", sp, "-lm", "-o", exe],
                check=True,
            )
            r = subprocess.run([exe], capture_output=True, text=True, check=True)
            self.assertIn("ALL_256_PASS", r.stdout)

    def test_lib_ternlog_xl_compiles_and_runs(self) -> None:
        code, _manifest, _sources = xlc.compile_path(os.path.join(ROOT, "lib", "ternlog.xl"))
        self.assertIn("xl_ternlog_u32", code)
        drv = r"""
#include <assert.h>
#include <stdint.h>
#include "ternlog.c"
int main(void) {
    uint32_t a[64], b[64], c[64], so[64], co[64], no[64];
    for (int i = 0; i < 64; ++i) {
        a[i] = 0xAAAAAAAAu ^ (uint32_t)(i * 17);
        b[i] = 0xCCCCCCCCu ^ (uint32_t)(i * 31);
        c[i] = 0xF0F0F0F0u ^ (uint32_t)(i * 47);
    }
    xl_csa_stage_words(so, co, a, b, c);
    xl_ternlog_net_step(no, a, b, c);
    for (int i = 0; i < 64; ++i) {
        assert(so[i] == (a[i] ^ b[i] ^ c[i]));
        assert(co[i] == ((a[i] & b[i]) | (a[i] & c[i]) | (b[i] & c[i])));
        uint32_t h0 = so[i], h1 = co[i], h2 = (a[i] & b[i]) | (~a[i] & c[i]);
        assert(no[i] == ((h1 & h0) | (~h1 & h2)));
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "ternlog.c"), "w", encoding="utf-8") as fh:
                fh.write(code)
            with open(os.path.join(tmp, "drv.c"), "w", encoding="utf-8") as fh:
                fh.write(drv)
            exe = os.path.join(tmp, "drv")
            subprocess.run(
                ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{os.path.join(ROOT, 'runtime')}", f"-I{tmp}",
                 os.path.join(tmp, "drv.c"), "-lm", "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)

    def test_lib_kan_xl_compiles_and_runs(self) -> None:
        code, manifest, _sources = xlc.compile_path(os.path.join(ROOT, "lib", "kan.xl"))
        self.assertEqual([m["name"] for m in manifest], ["kan_lut256_f32", "kan_cubic_horner_f32"])
        drv = r"""
#include <assert.h>
#include <math.h>
#include "kan.c"
int main(void) {
    float lut[256], x[256], out[256];
    for (int i = 0; i < 256; ++i) { lut[i] = (float)i * 0.5f; x[i] = (float)i * 0.01f; }
    xl_kan_lut256_f32(out, x, lut, 0.0f, 100.0f);
    assert(fabsf(out[0] - 0.0f) < 1e-5f);
    assert(fabsf(out[100] - 50.0f) < 1e-4f);
    float c0[64] = {0}, c1[64] = {0}, c2[64] = {0}, c3[64] = {0};
    for (int s = 0; s < 64; ++s) { c0[s] = 1.0f; c1[s] = 2.0f; c2[s] = 3.0f; c3[s] = 4.0f; }
    x[0] = 0.5f;
    xl_kan_cubic_horner_f32(out, x, c0, c1, c2, c3, 0.0f, 1.0f);
    /* t = 0.5 -> 1 + 2*(0.5) + 3*(0.25) + 4*(0.125) = 3.25 */
    assert(fabsf(out[0] - 3.25f) < 1e-5f);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "kan.c"), "w", encoding="utf-8") as fh:
                fh.write(code)
            with open(os.path.join(tmp, "drv.c"), "w", encoding="utf-8") as fh:
                fh.write(drv)
            exe = os.path.join(tmp, "drv")
            subprocess.run(
                ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                 f"-I{os.path.join(ROOT, 'runtime')}", f"-I{tmp}",
                 os.path.join(tmp, "drv.c"), "-lm", "-o", exe],
                check=True,
            )
            subprocess.run([exe], check=True)

    def test_xl_to_pdf_type4_parity_and_zero_js(self) -> None:
        ps, max_depth = xl_to_pdf_type4.compile_rgb_to_type4(
            "clamp(x, 0, 1)",
            "clamp(y, 0, 1)",
            "clamp(0.5 + 0.5 * sin(x * 3.14159265), 0, 1)",
        )
        self.assertLessEqual(max_depth, 100)
        max_err = 0.0
        for iy in range(16):
            for ix in range(16):
                x = ix / 15.0
                y = iy / 15.0
                got = xl_to_pdf_type4.eval_type4(ps, x, y)
                want = (
                    max(0.0, min(1.0, x)),
                    max(0.0, min(1.0, y)),
                    max(0.0, min(1.0, 0.5 + 0.5 * math.sin(x * 3.14159265))),
                )
                for g, w in zip(got, want):
                    max_err = max(max_err, abs(g - w))
        self.assertLess(max_err, 1e-6)
        pdf = xl_to_pdf_type4.build_pdf_shading(ps)
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"/ShadingType 1", pdf)
        self.assertIn(b"/FunctionType 4", pdf)
        self.assertNotIn(b"/JavaScript", pdf)
        self.assertNotIn(b"/JS", pdf)
        self.assertNotIn(b"/Subtype /Image", pdf)

    def test_xl_gsub_compiler_roundtrip(self) -> None:
        otf, gid_map = xl_gsub_compiler.compile_rules_to_otf(xl_gsub_compiler.DEFAULT_RULES)
        self.assertTrue(otf.startswith(b"OTTO"))
        shaper = xl_gsub_compiler.OtfGsubShaper(otf, gid_map)
        self.assertEqual(shaper.classify("https://doubleclick.net/ad"), "badge.TRACKER")
        self.assertEqual(shaper.classify("https://login-verify.example/"), "badge.PHISH")
        self.assertEqual(shaper.classify("https://github.com/bahira/xeno-lang"), "badge.SAFE")
        self.assertIsNone(shaper.classify("https://example.org/"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
