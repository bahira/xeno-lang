"""XL v2.0 dynamic shapes, --bounds-check, xlc build (python/js/c), run, check, cert, info, and stdlib imports."""
from __future__ import annotations

import array
import ctypes
import importlib.util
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
import xlc_gpu  # noqa: E402


def _has_node() -> bool:
    return shutil.which("node") is not None


def test_dynamic_shapes_all_targets_and_rejections():
    src = """
    @export
    fn axpy_dyn(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }
    @export
    fn mat_scale_dyn(out: f32[m][n], inp: f32[m][n], s: f32, m: usize, n: usize) -> void {
        for r in 0..m {
            for c in 0..n {
                out[r, c] = inp[r, c] * s
            }
        }
    }
    """
    c_code, man = xlc.compile_source(src)
    assert "size_t n" in c_code and "size_t m" in c_code
    assert len(man) == 2

    cu_code, _ = xlc_gpu.compile_gpu_source(src=src, target="cuda", host=True)
    assert "float *__restrict__ out" in cu_code and "size_t n" in cu_code

    wgsl_code, _ = xlc_gpu.compile_gpu_source(src=src, target="wgsl")
    assert "array<f32>;" in wgsl_code
    assert "var<uniform> n_0: u32;" in wgsl_code

    # Rejected inside struct, local let array, and read-only dim mutation
    for bad in [
        "struct Bad { a: f32[n] }",
        "@export fn bad_loc(n: usize) -> void { let a: f32[n] }",
        "@export fn bad_mut(a: f32[n], n: usize) -> void { n = 4 }",
    ]:
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)


def test_bounds_check_traps_oob_and_passes_inbounds():
    src = """
    @export
    fn read_at(a: f32[n], idx: usize, n: usize) -> f32 {
        return a[idx]
    }
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bc.xl"
        p.write_text(src, encoding="utf-8")
        out_c = Path(td) / "bc.c"
        r = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(p), "--bounds-check", "-o", str(out_c)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        assert "xl_bounds_check(" in out_c.read_text(encoding="utf-8")
        cc = shutil.which("gcc") or shutil.which("clang")
        drv = Path(td) / "drv.c"
        drv.write_text(
            '#include <stdio.h>\n#include <stdlib.h>\n#include "bc.c"\n'
            'int main(int argc, char **argv) {\n'
            '  float a[4] = {10, 20, 30, 40};\n'
            '  size_t idx = (size_t)atoi(argv[1]);\n'
            '  printf("%.1f\\n", xl_read_at(a, idx, 4));\n'
            '  return 0;\n}\n',
            encoding="utf-8",
        )
        exe = Path(td) / "bc_exe"
        subprocess.run([cc, "-std=c11", "-O2", f"-I{ROOT / 'runtime'}", f"-I{td}", str(drv), "-lm", "-o", str(exe)], check=True)
        ok = subprocess.run([str(exe), "2"], capture_output=True, text=True)
        assert ok.returncode == 0 and ok.stdout.strip() == "30.0"
        oob = subprocess.run([str(exe), "4"], capture_output=True, text=True)
        assert oob.returncode != 0 and "bounds check failed" in oob.stderr


def test_xlc_build_python_and_js_targets():
    src = """
    @export
    fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }
    """
    with tempfile.TemporaryDirectory() as td:
        xl_file = Path(td) / "myops.xl"
        xl_file.write_text(src, encoding="utf-8")
        py_dir = Path(td) / "py_out"
        r = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "build", str(xl_file), "--target", "python", "-o", str(py_dir)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        spec = importlib.util.spec_from_file_location("myops", py_dir / "myops.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # list input with auto-inferred n and None allocated output
        got_list = mod.saxpy(None, [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0], 2.0)
        assert got_list == [12.0, 24.0, 36.0, 48.0]
        # array.array zero-copy
        ao = array.array("f", [0.0] * 4)
        ax = array.array("f", [1.0, 2.0, 3.0, 4.0])
        ay = array.array("f", [5.0, 5.0, 5.0, 5.0])
        mod.saxpy(ao, ax, ay, 3.0)
        assert list(ao) == [8.0, 11.0, 14.0, 17.0]
        # memoryview
        mo = bytearray(16)
        mv = memoryview(mo)
        mod.saxpy(mv, ax, ay, 1.0)
        assert list(array.array("f", mo)) == [6.0, 7.0, 8.0, 9.0]
        # numpy if available
        try:
            import numpy as np
            no = np.zeros(4, dtype=np.float32)
            nx = np.array([1, 2, 3, 4], dtype=np.float32)
            ny = np.array([0, 1, 2, 3], dtype=np.float32)
            mod.saxpy(no, nx, ny, 2.0)
            assert no.tolist() == [2.0, 5.0, 8.0, 11.0]
        except ImportError:
            pass

        # C target
        c_dir = Path(td) / "c_out"
        rc = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "build", str(xl_file), "--target", "c", "-o", str(c_dir)],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, rc.stderr
        assert (c_dir / "myops.h").is_file() and (c_dir / "myops.c").is_file()

        # JS / WASM target
        ok_w, _ = xlc.has_wasm_toolchain()
        if ok_w and _has_node():
            js_dir = Path(td) / "js_out"
            rj = subprocess.run(
                [sys.executable, str(ROOT / "xlc.py"), "build", str(xl_file), "--target", "js", "-o", str(js_dir)],
                capture_output=True, text=True,
            )
            assert rj.returncode == 0, rj.stderr
            assert (js_dir / "myops.d.ts").is_file()
            script = (
                f"import {{ loadModule }} from '{(js_dir / 'myops.mjs').as_uri()}';\n"
                "const m = await loadModule();\n"
                "const res = m.saxpy(null, new Float32Array([1,2,3,4]), new Float32Array([10,20,30,40]), 2);\n"
                "console.log(Array.from(res).join(','));\n"
            )
            nr = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
            assert nr.returncode == 0, nr.stderr
            assert nr.stdout.strip() == "12,24,36,48"


def test_xlc_cli_run_check_info_cert_and_imports():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # xlc info
        ri = subprocess.run([sys.executable, str(ROOT / "xlc.py"), "info"], capture_output=True, text=True)
        assert ri.returncode == 0
        info = json.loads(ri.stdout)
        assert info["version"] == xlc.__version__

        # xlc run
        prog = tdir / "hello.xl"
        prog.write_text("@export fn add2(a: i32, b: i32) -> i32 { return a + b }\n", encoding="utf-8")
        rr = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "run", str(prog), "--fn", "add2", "--", "19", "23"],
            capture_output=True, text=True,
        )
        assert rr.returncode == 0, rr.stderr
        assert rr.stdout.strip() == "42"

        # xlc check multi-error
        bad = tdir / "bad.xl"
        bad.write_text(
            "fn f() -> i32 { return undef_a }\n"
            "fn g() -> i32 { return undef_b }\n",
            encoding="utf-8",
        )
        rc = subprocess.run([sys.executable, str(ROOT / "xlc.py"), "check", str(bad)], capture_output=True, text=True)
        assert rc.returncode == 1
        assert "undef_a" in rc.stderr and "undef_b" in rc.stderr

        # xlc cert keygen / sign / verify
        priv = tdir / "k.priv"
        pub = tdir / "k.pub"
        rk = subprocess.run([sys.executable, str(ROOT / "xlc.py"), "cert", "keygen", "--out-priv", str(priv), "--out-pub", str(pub)], capture_output=True, text=True)
        assert rk.returncode == 0, rk.stderr
        signed_cert = tdir / "signed.json"
        rs = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "cert", "sign", str(ROOT / "examples" / "certified_risk_cert.json"), "--key", str(priv), "-o", str(signed_cert)],
            capture_output=True, text=True,
        )
        assert rs.returncode == 0, rs.stderr
        rv = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "cert", "verify", str(signed_cert), "--pubkey", str(pub), "--require-signature"],
            capture_output=True, text=True,
        )
        assert rv.returncode == 0, rv.stderr
        assert json.loads(rv.stdout)["verification"] == "ed25519+sha256"

        # -I include dir and automatic stdlib lib/ import from /tmp
        inc = tdir / "inc"
        inc.mkdir()
        (inc / "myhelper.xl").write_text("fn triple(x: i32) -> i32 { return x * 3 }\n", encoding="utf-8")
        user = tdir / "user.xl"
        user.write_text(
            "import myhelper\n"
            "import tensor\n"
            "@export fn main_fn(t: &Tensor, x: i32) -> i32 { let ok: bool = tensor_init(t, 2, 2); return ok ? triple(x) : -1 }\n",
            encoding="utf-8",
        )
        ru = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "check", str(user), "-I", str(inc)],
            cwd=str(tdir), capture_output=True, text=True,
        )
        assert ru.returncode == 0, ru.stderr
