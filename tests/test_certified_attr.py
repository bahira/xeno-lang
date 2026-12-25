"""Tests for cryptographic @certified + cert_eval + multi-target Horner emission (NS-05b / #55 / v1.7.0)."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
import xlc_gpu  # noqa: E402


def _make_cert(name: str, fn, lo: float, hi: float, degree: int = 8) -> dict:
    # Build simple Chebyshev-like polynomial via least-squares Vandermonde in pure Python/numpy
    xs = [lo + (hi - lo) * i / 40.0 for i in range(41)]
    ys = [fn(x) for x in xs]
    # Fit polynomial via normal equations (small degree)
    import numpy as np
    coeffs = np.polyfit(xs, ys, degree)[::-1]  # ascending power order c0..cd
    poly_f64 = [float(c) for c in coeffs]
    # Conservative sup error bound over dense grid
    worst = 0.0
    for i in range(401):
        x = lo + (hi - lo) * i / 400.0
        val = 0.0
        for c in reversed(poly_f64):
            val = val * x + c
        worst = max(worst, abs(fn(x) - val))
    sup_bound = worst * 1.25 + 1e-12
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": name,
        "domain": [float(lo), float(hi)],
        "degree": degree,
        "poly_f64": poly_f64,
        "sup_bound": float(sup_bound),
        "exact_bound": str(sup_bound),
    }
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = sha
    return payload


def _make_simple_cert(name: str = "tanh", sup_bound: float = 1.234e-7) -> dict:
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": name,
        "domain": [-0.5, 0.5],
        "degree": 1,
        "poly_f64": [0.0, 1.0],
        "sup_bound": sup_bound,
        "exact_bound": "1234/10000000000",
    }
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = sha
    return payload


def test_certified_attr_embeds_sha256_and_bound_and_scopes_manifest():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    payload = _make_simple_cert("tanh")
    sha = payload["sha256"]

    xl_src = (
        "const N: usize = 8\n"
        '@certified("tanh")\n'
        "@export\n"
        "fn tanh_cert(x: f32[N], out: f32[N]) -> void {\n"
        '  for i in 0..N { out[i] = cert_eval("tanh", x[i]) }\n'
        "}\n"
        "@export\n"
        "fn uncertified_copy(x: f32[N], out: f32[N]) -> void {\n"
        "  for i in 0..N { out[i] = x[i] }\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl = tdir / "cert_k.xl"
        cj = tdir / "tanh_cert.json"
        c_out = tdir / "cert_k.c"
        man = tdir / "cert_k.json"
        xl.write_text(xl_src, encoding="utf-8")
        cj.write_text(json.dumps(payload), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(xl),
             "--cert-json", str(cj), "--manifest", str(man), "-o", str(c_out)],
            check=True,
        )
        c_txt = c_out.read_text(encoding="utf-8")
        assert f'#define XL_CERT_TANH_SHA256 "{sha}"' in c_txt
        assert "#define XL_CERT_TANH_SUP_BOUND 1.234e-07" in c_txt
        assert "xl_cert_eval_tanh_f64" in c_txt
        assert "xl_cert_eval_tanh_f32" in c_txt

        mdata = {m["name"]: m for m in json.loads(man.read_text(encoding="utf-8"))}
        assert mdata["tanh_cert"]["certified"]["sha256"] == sha
        assert "certified" not in mdata["uncertified_copy"]

        drv = tdir / "drv.c"
        exe = tdir / "drv"
        drv.write_text(
            '#include <string.h>\n#include <math.h>\n#include <stdio.h>\n'
            f'#include "{c_out.name}"\n'
            'int main(void) {\n'
            '  float x[8] = {-0.5f, -0.25f, 0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f};\n'
            '  float out[8];\n'
            '  xl_tanh_cert(x, out);\n'
            f'  if (strcmp(XL_CERT_TANH_SHA256, "{sha}") != 0) return 1;\n'
            '  if (fabsf(out[4] - 0.2f) > 1e-6f) return 2;\n'
            '  return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run([cc, "-std=c11", "-O2", "-I", str(ROOT / "runtime"), "-I", str(tdir), str(drv), "-lm", "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def test_certified_rejects_tampered_and_missing_cert():
    xl_src = (
        '@certified("tanh")\n'
        "@export\n"
        "fn tanh_cert(x: f32[4], out: f32[4]) -> void {\n"
        '  for i in 0..4 { out[i] = cert_eval("tanh", x[i]) }\n'
        "}\n"
    )
    tampered = _make_simple_cert("tanh")
    tampered["sup_bound"] = 1.235e-7  # 1-digit tamper, sha256 NOT updated

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl = tdir / "t.xl"
        cj = tdir / "bad.json"
        c_out = tdir / "out.c"
        xl.write_text(xl_src, encoding="utf-8")
        cj.write_text(json.dumps(tampered), encoding="utf-8")

        # Tampered cert MUST be rejected
        r_bad = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(xl), "--cert-json", str(cj), "-o", str(c_out)],
            capture_output=True, text=True,
        )
        assert r_bad.returncode != 0
        assert "SHA-256 mismatch" in r_bad.stderr

        # Missing --cert-json MUST be rejected by CLI
        r_miss = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(xl), "-o", str(c_out)],
            capture_output=True, text=True,
        )
        assert r_miss.returncode != 0
        assert "--cert-json" in r_miss.stderr


def test_all_six_kernelforge_hulls_multitarget_and_wasm():
    import pytest
    np = pytest.importorskip("numpy")
    hulls = [
        ("exp", math.exp, -0.5, 0.5),
        ("erf", math.erf, -0.5, 0.5),
        ("log1p", math.log1p, -0.5, 0.5),
        ("sqrt1p", lambda x: math.sqrt(1.0 + x), -0.5, 0.5),
        ("tanh", math.tanh, -0.5, 0.5),
        ("gelu", lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))), -0.5, 0.5),
    ]
    certs = [_make_cert(nm, fn, lo, hi, degree=8) for nm, fn, lo, hi in hulls]
    body_lines = []
    for i, (nm, _, _, _) in enumerate(hulls):
        body_lines.append(
            f'@certified("{nm}")\n@export\n'
            f'fn eval_{nm}(x: f32[8], out: f32[8]) -> void {{\n'
            f'  for i in 0..8 {{ out[i] = cert_eval("{nm}", x[i]) }}\n'
            f'}}\n'
        )
    xl_src = "\n".join(body_lines)

    # C99, CUDA, WGSL codegen checks
    c_code, c_man = xlc.compile_source(xl_src, certs=certs, require_certs=True)
    cu_code, cu_man = xlc_gpu.compile_gpu_source(xl_src, target="cuda", certs=certs)
    wgsl_code, wgsl_man = xlc_gpu.compile_gpu_source(xl_src, target="wgsl", certs=certs)
    for nm, _, _, _ in hulls:
        assert f"xl_cert_eval_{nm}_f32" in c_code
        assert f"xl_cert_eval_{nm}_f32" in cu_code
        assert f"xl_cert_eval_{nm}_f32" in wgsl_code
        assert f"XL_CERT_{nm.upper()}_SHA256" in c_code
        assert f"XL_CERT_{nm.upper()}_SHA256" in wgsl_code
    assert all("certified" in e for e in c_man)
    assert all("certified" in e for e in cu_man)
    assert all("certified" in e for e in wgsl_man)

    # WASM32 binary execution parity via Node 22
    ok_wasm, why = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_wasm or not node:
        pytest.skip(f"wasm32/node unavailable: {why}")
    with tempfile.TemporaryDirectory() as td:
        wasm_path = Path(td) / "certs.wasm"
        winfo = xlc.compile_wasm_binary(xl_src, str(wasm_path), certs=certs, require_certs=True)
        assert winfo["imports"] == 0
        js = f"""
const fs = require("fs");
(async () => {{
  const buf = fs.readFileSync({json.dumps(str(wasm_path))});
  const {{ instance }} = await WebAssembly.instantiate(buf, {{}});
  const ex = instance.exports;
  const mem = ex.memory;
  const xs = new Float32Array([-0.4, -0.2, -0.05, 0.0, 0.05, 0.2, 0.35, 0.45]);
  const pX = ex.xl_wasm_alloc(32);
  const pO = ex.xl_wasm_alloc(32);
  new Float32Array(mem.buffer, pX, 8).set(xs);
  const out = {{}};
  for (const nm of {json.dumps([h[0] for h in hulls])}) {{
    ex["xl_eval_" + nm](pX, pO);
    out[nm] = Array.from(new Float32Array(mem.buffer, pO, 8));
  }}
  console.log(JSON.stringify(out));
}})();
"""
        res = subprocess.run([node, "-e", js], check=True, capture_output=True, text=True)
        got = json.loads(res.stdout)
        xs = [-0.4, -0.2, -0.05, 0.0, 0.05, 0.2, 0.35, 0.45]
        for (nm, fn, _, _), cert in zip(hulls, certs):
            tol = cert["sup_bound"] + 2e-6
            for x, y in zip(xs, got[nm]):
                assert abs(y - fn(x)) <= tol, f"{nm}({x}): got={y} ref={fn(x)} tol={tol}"
