"""Tests for dynamic & strided 1D/2D tensor views in runtime/xl_runtime.h and XL frontend (issue #43 / v1.7.0)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402

TEST_C = r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "xl_runtime.h"

int main(void) {
    float buf[24];
    for (int i = 0; i < 24; i++) buf[i] = (float)i;

    assert(xl_view_bounds_ok(0, 24, 1, 24) == 1);
    assert(xl_view_bounds_ok(1, 12, 2, 24) == 1);
    assert(xl_view_bounds_ok(2, 12, 2, 24) == 0);
    assert(xl_view_bounds_ok(23, 24, -1, 24) == 1);
    assert(xl_view_bounds_ok(22, 24, -1, 24) == 0);

    xl_view1d_f32 v1 = xl_view1d_f32_make(buf, 24, 1);
    xl_view1d_f32 sub;
    assert(xl_view1d_f32_slice(v1, 2, 6, 3, &sub) == 0);
    assert(xl_view1d_f32_get(sub, 0) == 2.0f);
    assert(xl_view1d_f32_get(sub, 5) == 17.0f);
    xl_view1d_f32_set(sub, 2, 99.0f);
    assert(buf[8] == 99.0f);
    assert(xl_view1d_f32_slice(v1, 20, 5, 2, &sub) == -1);
    assert(xl_view1d_f32_slice(v1, 0, 4, 0, &sub) == -1);

    buf[8] = 8.0f;
    xl_view2d_f32 m = xl_view2d_f32_make(buf, 4, 6, 6, 1);
    xl_view2d_f32 mt = xl_view2d_f32_transpose(m);
    assert(mt.rows == 6 && mt.cols == 4);
    assert(xl_view2d_f32_get(mt, 5, 3) == xl_view2d_f32_get(m, 3, 5));
    xl_view2d_f32 sv;
    assert(xl_view2d_f32_subview(mt, 2, 1, 3, 2, &sv) == 0);
    assert(xl_view2d_f32_get(sv, 0, 0) == xl_view2d_f32_get(m, 1, 2));
    assert(xl_view2d_f32_subview(mt, 5, 0, 2, 2, &sv) == -1);

    double dbuf[12];
    for (int i = 0; i < 12; i++) dbuf[i] = (double)i * 1.5;
    xl_view2d_f64 dm = xl_view2d_f64_make(dbuf, 3, 4, 4, 1);
    xl_view2d_f64 dmt = xl_view2d_f64_transpose(dm);
    assert(dmt.rows == 4 && dmt.cols == 3);
    assert(xl_view2d_f64_get(dmt, 3, 2) == xl_view2d_f64_get(dm, 2, 3));

    printf("PASS dynamic strided 1D/2D views + zero-copy transpose (f32+f64)\n");
    return 0;
}
"""


VIEW_XL = """
@export
fn strided_transpose_sum(buf: f32[24], out: f32[4]) -> void {
  let m: view2d<f32> = view2d_make(buf, 4, 6, 6, 1)
  let mt: view2d<f32> = view2d_transpose(m)
  let sv: view2d<f32> = mt
  let rc: i32 = view2d_subview(mt, 2, 1, 3, 2, &sv)
  out[0] = rc == 0 ? view2d_get(sv, 0, 0) : -1.0
  out[1] = f32(sv.rows)
  out[2] = f32(sv.cols)
  let v1: view1d<f32> = view1d_make(buf, 24, 1)
  let s1: view1d<f32> = v1
  let rc1: i32 = view1d_slice(v1, 2, 6, 3, &s1)
  out[3] = rc1 == 0 ? view1d_get(s1, 5) : -1.0
}

@export
fn strided_f64_check(buf: f64[12], out: f64[2]) -> void {
  let dm: view2d<f64> = view2d_make(buf, 3, 4, 4, 1)
  let dmt: view2d<f64> = view2d_transpose(dm)
  out[0] = view2d_get(dmt, 3, 2)
  out[1] = f64(dmt.rows * 10 + dmt.cols)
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


def test_strided_views_first_class_xl_c99_asan_and_wasm():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    c_code, _ = xlc.compile_source(VIEW_XL)
    assert "xl_view2d_f32_transpose" in c_code
    assert "xl_view2d_f64_transpose" in c_code

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl_c = tdir / "views_xl.c"
        drv = tdir / "drv.c"
        exe = tdir / "drv"
        xl_c.write_text(c_code, encoding="utf-8")
        drv.write_text(
            '#include <assert.h>\n#include <stdio.h>\n#include "views_xl.c"\n'
            'int main(void) {\n'
            '  float b[24], out[4]; double db[12], dout[2];\n'
            '  for (int i = 0; i < 24; i++) b[i] = (float)i;\n'
            '  for (int i = 0; i < 12; i++) db[i] = (double)i * 2.0;\n'
            '  xl_strided_transpose_sum(b, out);\n'
            '  assert(out[0] == 8.0f && out[1] == 3.0f && out[2] == 2.0f && out[3] == 17.0f);\n'
            '  xl_strided_f64_check(db, dout);\n'
            '  assert(dout[0] == 22.0 && dout[1] == 43.0);\n'
            '  printf("PASS XL view1d/view2d C99+ASan\\n"); return 0;\n}\n',
            encoding="utf-8",
        )
        subprocess.run(
            [cc, "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
             "-I", str(ROOT / "runtime"), "-I", str(tdir), str(drv), "-lm", "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "PASS XL view1d/view2d" in res.stdout

        ok_wasm, why = xlc.has_wasm_toolchain()
        node = shutil.which("node")
        if not ok_wasm or not node:
            if os.environ.get("XL_REQUIRE_WASM") == "1":
                pytest.fail(f"WASM toolchain unavailable: {why}")
            pytest.skip(f"WASM toolchain unavailable: {why}")
        wasm_path = tdir / "views.wasm"
        winfo = xlc.compile_wasm_binary(VIEW_XL, str(wasm_path))
        assert winfo["imports"] == 0
        js = f"""
const fs = require("fs");
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(wasm_path))}), {{}});
  const ex = instance.exports;
  const pB = ex.xl_wasm_alloc(24 * 4);
  const pO = ex.xl_wasm_alloc(4 * 4);
  const pDB = ex.xl_wasm_alloc(12 * 8);
  const pDO = ex.xl_wasm_alloc(2 * 8);
  new Float32Array(ex.memory.buffer, pB, 24).set(Array.from({{length:24}}, (_, i) => i));
  new Float64Array(ex.memory.buffer, pDB, 12).set(Array.from({{length:12}}, (_, i) => i * 2));
  ex.xl_strided_transpose_sum(pB, pO);
  ex.xl_strided_f64_check(pDB, pDO);
  console.log(JSON.stringify({{
    f32: Array.from(new Float32Array(ex.memory.buffer, pO, 4)),
    f64: Array.from(new Float64Array(ex.memory.buffer, pDO, 2)),
  }}));
}})();
"""
        wout = json.loads(subprocess.run([node, "-e", js], check=True, capture_output=True, text=True).stdout)
        assert wout["f32"] == [8.0, 3.0, 2.0, 17.0]
        assert wout["f64"] == [22.0, 43.0]
