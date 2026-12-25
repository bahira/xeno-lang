"""Tests for dynamic & strided 1D/2D tensor views in runtime/xl_runtime.h (issue #43)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEST_C = r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "xl_runtime.h"

int main(void) {
    float buf[24];
    for (int i = 0; i < 24; i++) buf[i] = (float)i;

    /* Bounds validation */
    assert(xl_view_bounds_ok(0, 24, 1, 24) == 1);
    assert(xl_view_bounds_ok(1, 12, 2, 24) == 1);
    assert(xl_view_bounds_ok(2, 12, 2, 24) == 0);
    assert(xl_view_bounds_ok(23, 24, -1, 24) == 1);
    assert(xl_view_bounds_ok(22, 24, -1, 24) == 0);

    /* Strided 1D view + reverse/subslice */
    xl_view1d_f32 v1 = xl_view1d_f32_make(buf, 24, 1);
    xl_view1d_f32 sub;
    assert(xl_view1d_f32_slice(v1, 2, 6, 3, &sub) == 0);
    assert(xl_view1d_f32_get(sub, 0) == 2.0f);
    assert(xl_view1d_f32_get(sub, 5) == 17.0f);
    xl_view1d_f32_set(sub, 2, 99.0f);
    assert(buf[8] == 99.0f);
    assert(xl_view1d_f32_slice(v1, 20, 5, 2, &sub) == -1);
    assert(xl_view1d_f32_slice(v1, 0, 4, 0, &sub) == -1);

    /* 2D view + zero-copy transpose + subview */
    buf[8] = 8.0f;
    xl_view2d_f32 m = xl_view2d_f32_make(buf, 4, 6, 6, 1);
    xl_view2d_f32 mt = xl_view2d_f32_transpose(m);
    assert(mt.rows == 6 && mt.cols == 4);
    assert(xl_view2d_f32_get(mt, 5, 3) == xl_view2d_f32_get(m, 3, 5));
    xl_view2d_f32 sv;
    assert(xl_view2d_f32_subview(mt, 2, 1, 3, 2, &sv) == 0);
    assert(xl_view2d_f32_get(sv, 0, 0) == xl_view2d_f32_get(m, 1, 2));
    assert(xl_view2d_f32_subview(mt, 5, 0, 2, 2, &sv) == -1);

    printf("PASS dynamic strided 1D/2D views + zero-copy transpose\n");
    return 0;
}
"""


def test_strided_views_runtime_c99_and_asan():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "test_views.c"
        exe = Path(td) / "test_views"
        exe_san = Path(td) / "test_views_san"
        src.write_text(TEST_C, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "runtime"), str(src), "-lm", "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        assert "PASS" in out
        subprocess.run(
            [cc, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-I", str(ROOT / "runtime"), str(src), "-lm", "-o", str(exe_san)],
            check=True,
        )
        subprocess.run([str(exe_san)], check=True)
