"""v2.1 tests for bindings, JIT caching, CLI ergonomics, facts/propcheck, certs, receipts, and packaging."""
from __future__ import annotations

import array
import ast
import ctypes
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import importlib

import xlc  # noqa: E402
import xlc_core  # noqa: E402
from xlc_core import (  # noqa: E402
    bindings,
    certs,
    ed25519,
    facts,
    propcheck,
)

jit_mod = importlib.import_module("xlc_core.jit")


def _load_py_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeNumpyArray:
    """Minimal duck-typed NumPy array implementing __array_interface__, ctypes, flags, size."""

    def __init__(self, data, typestr: str = "<f4", *, writeable: bool = True, c_contig: bool = True):
        self._buf = (ctypes.c_uint8 * (len(data) * 4))()
        self._floats = (ctypes.c_float * len(data)).from_buffer(self._buf)
        for i, v in enumerate(data):
            self._floats[i] = float(v)
        self.size = len(data)
        self.__array_interface__ = {"shape": (len(data),), "typestr": typestr}
        self.flags = {"C_CONTIGUOUS": c_contig, "WRITEABLE": writeable}

        class _CT:
            def __init__(self, buf):
                self._buf = buf

            def data_as(self, tp):
                return ctypes.cast(self._buf, tp)

        self.ctypes = _CT(self._buf)


def test_bindings_array_bounds_dtype_and_readonly():
    src = """
    @export
    fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }
    """
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl_f = tdir / "btest.xl"
        xl_f.write_text(src, encoding="utf-8")
        out_dir = tdir / "py"
        prog = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()
        bindings.build_artifacts(prog, str(xl_f), "python", str(out_dir))
        mod = _load_py_module(out_dir / "btest.py", "_v21_btest")

        ok_x = array.array("f", [1.0, 2.0, 3.0, 4.0])
        ok_y = array.array("f", [10.0, 20.0, 30.0, 40.0])
        ok_out = array.array("f", [0.0] * 4)

        # Short array.array
        with pytest.raises(ValueError, match="array.array too small"):
            mod.saxpy(ok_out, array.array("f", [1.0]), ok_y, 2.0, 4)

        # Short ctypes.Array and wrong element type
        with pytest.raises(ValueError, match="ctypes array too small"):
            mod.saxpy((ctypes.c_float * 2)(), ok_x, ok_y, 2.0, 4)
        with pytest.raises(TypeError, match="expected ctypes element"):
            mod.saxpy((ctypes.c_double * 4)(), ok_x, ok_y, 2.0, 4)

        # Short memoryview and wrong format
        with pytest.raises(ValueError, match="memoryview too small"):
            mod.saxpy(memoryview(bytearray(8)), ok_x, ok_y, 2.0, 4)
        with pytest.raises(TypeError, match="memoryview format"):
            mod.saxpy(memoryview(array.array("d", [0.0] * 4)), ok_x, ok_y, 2.0, 4)

        # Read-only memoryview rejected for mutable out, allowed for read-only x
        ro_bytes = memoryview(array.array("f", [1.0, 2.0, 3.0, 4.0]).tobytes())
        with pytest.raises(TypeError, match="writable"):
            mod.saxpy(ro_bytes, ok_x, ok_y, 2.0, 4)
        mod.saxpy(ok_out, ro_bytes, ok_y, 2.0, 4)
        assert list(ok_out) == [12.0, 24.0, 36.0, 48.0]

        # Duck-typed NumPy dtype / WRITEABLE / size checks
        with pytest.raises(TypeError, match="numpy dtype"):
            mod.saxpy(_FakeNumpyArray([0.0] * 4, typestr="<f8"), ok_x, ok_y, 2.0, 4)
        with pytest.raises(TypeError, match="writable"):
            mod.saxpy(_FakeNumpyArray([0.0] * 4, writeable=False), ok_x, ok_y, 2.0, 4)
        with pytest.raises(ValueError, match="numpy array too small"):
            mod.saxpy(_FakeNumpyArray([0.0] * 2), ok_x, ok_y, 2.0, 4)
        mod.saxpy(ok_out, _FakeNumpyArray([2.0] * 4, writeable=False), ok_y, 3.0, 4)
        assert list(ok_out) == [16.0, 26.0, 36.0, 46.0]


def test_bindings_infer_shape_2d_and_ctypes_2d():
    src = """
    @export
    fn scale2d(out: f32[m][n], inp: f32[m][n], s: f32, m: usize, n: usize) -> void {
        for r in 0..m {
            for c in 0..n {
                out[r, c] = inp[r, c] * s
            }
        }
    }
    """
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl_f = tdir / "mat2d.xl"
        xl_f.write_text(src, encoding="utf-8")
        out_dir = tdir / "py"
        prog = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()
        bindings.build_artifacts(prog, str(xl_f), "python", str(out_dir))
        mod = _load_py_module(out_dir / "mat2d.py", "_v21_mat2d")

        assert mod._infer_shape([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) == (2, 3)
        with pytest.raises(ValueError, match="ragged"):
            mod._infer_shape([[1.0, 2.0], [3.0]])
        arr2d = ((ctypes.c_float * 3) * 2)()
        assert mod._infer_shape(arr2d) == (2, 3)

        dst = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        mod.scale2d(dst, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 2.0)
        assert dst == [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]


def test_bindings_js_file_url_dts_single_pass_and_cflags():
    src = """
    @export
    fn add_one(out: f32[n], inp: f32[n], n: usize) -> void {
        for i in 0..n { out[i] = inp[i] + 1.0 }
    }
    @export
    fn copy_pair(a: f32[n], b: f32[n], n: usize) -> void {
        for i in 0..n { a[i] = b[i] }
    }
    @export
    fn sum_and_copy(out: f32[n], inp: f32[n], n: usize) -> f32 {
        let s: f32 = 0.0
        for i in 0..n {
            out[i] = inp[i]
            s += inp[i]
        }
        return s
    }
    """
    ok_w, why = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_w or not node:
        pytest.skip(f"wasm32/node unavailable: {why}")

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl_f = tdir / "jsops.xl"
        xl_f.write_text(src, encoding="utf-8")
        out_dir = tdir / "js"
        prog = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()

        orig_wasm_cg = bindings.WasmCodegen
        orig_run = subprocess.run
        init_count = 0
        captured_cmds: list[list[str]] = []

        def _counting_cg(*args, **kwargs):
            nonlocal init_count
            init_count += 1
            return orig_wasm_cg(*args, **kwargs)

        def _recording_run(cmd, *args, **kwargs):
            captured_cmds.append(list(cmd))
            return orig_run(cmd, *args, **kwargs)

        with mock.patch.object(bindings, "WasmCodegen", side_effect=_counting_cg), mock.patch.object(
            bindings.subprocess, "run", side_effect=_recording_run
        ):
            res = bindings.build_artifacts(
                prog, str(xl_f), "js", str(out_dir), cflags=["-O2"]
            )
        assert init_count == 1
        assert any("-O2" in cmd for cmd in captured_cmds)
        assert res["imports"] == 0

        dts_txt = Path(res["dts"]).read_text(encoding="utf-8")
        assert ": any;" not in dts_txt
        assert "add_one(out?: Float32Array | number[] | null, inp?: Float32Array | number[] | null, n?: number): Float32Array | (Float32Array)[] | undefined;" in dts_txt
        assert "copy_pair(a?: Float32Array | number[] | null, b?: Float32Array | number[] | null, n?: number): Float32Array | (Float32Array)[] | undefined;" in dts_txt
        assert "sum_and_copy(out?: Float32Array | number[] | null, inp?: Float32Array | number[] | null, n?: number): number | [number, ...(Float32Array)[]];" in dts_txt

        mjs_uri = (out_dir / "jsops.mjs").as_uri()
        wasm_uri = (out_dir / "jsops.wasm").as_uri()
        script = (
            f"import {{ loadModule }} from {json.dumps(mjs_uri)};\n"
            f"const m = await loadModule({json.dumps(wasm_uri)});\n"
            "const out = m.add_one(null, new Float32Array([1, 2, 3]));\n"
            "const sc = m.sum_and_copy(null, new Float32Array([1, 2, 3]));\n"
            "console.log(JSON.stringify({ out: Array.from(out), sc: [sc[0], Array.from(sc[1])] }));\n"
        )
        nr = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
        assert nr.returncode == 0, nr.stderr
        got = json.loads(nr.stdout)
        assert got["out"] == [2, 3, 4]
        assert got["sc"] == [6, [1, 2, 3]]


def test_xlc_run_f64_precision_and_u64_unsigned():
    src = """
    @export fn get_pi() -> f64 { return 3.141592653589793 }
    @export fn get_u64() -> u64 { return 9223372036854775808 }
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fmt.xl"
        p.write_text(src, encoding="utf-8")
        r_pi = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "run", str(p), "--fn", "get_pi"],
            capture_output=True, text=True,
        )
        assert r_pi.returncode == 0, r_pi.stderr
        assert r_pi.stdout.strip() == f"{math.pi:.17g}"

        r_u64 = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "run", str(p), "--fn", "get_u64"],
            capture_output=True, text=True,
        )
        assert r_u64.returncode == 0, r_u64.stderr
        assert r_u64.stdout.strip() == str(2**63)


def test_jit_import_invalidation_cert_pinning_and_atomic_cache():
    assert not hasattr(jit_mod, "_FN_CACHE")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        inc = tdir / "inc"
        inc.mkdir()
        cache = tdir / "cache"
        helper = inc / "helper_v21.xl"
        helper.write_text("fn magic() -> i32 { return 11 }\n", encoding="utf-8")
        src = "import helper_v21\n@export fn get_magic() -> i32 { return magic() }\n"

        fn1 = xlc.jit(src, fn="get_magic", include_dirs=[str(inc)], cache_dir=cache)
        assert fn1() == 11

        helper.write_text("fn magic() -> i32 { return 99 }\n", encoding="utf-8")
        fn2 = xlc.jit(src, fn="get_magic", include_dirs=[str(inc)], cache_dir=cache)
        assert fn2() == 99

        # Ensure no leftover temp sibling dirs
        assert not [p for p in cache.iterdir() if p.name.startswith(".")]

        # Cert pinning / require_signature in xlc.jit
        base_cert = json.loads((ROOT / "examples" / "certified_risk_cert.json").read_text(encoding="utf-8"))
        seed, pub = ed25519.keygen()
        _, wrong_pub = ed25519.keygen()
        signed = certs.sign_cert_payload(base_cert, seed.hex(), error_cls=xlc.XLError)
        csrc = (
            '@certified("tanh")\n@export\n'
            'fn eval_t(x: f64) -> f64 { return cert_eval("tanh", x) }\n'
        )
        with pytest.raises(xlc.XLError):
            xlc.jit(csrc, fn="eval_t", certs=[base_cert], require_signature=True, cache_dir=cache)
        with pytest.raises(xlc.XLError):
            xlc.jit(
                csrc, fn="eval_t", certs=[signed],
                expected_pubkey=wrong_pub.hex(), require_signature=True, cache_dir=cache,
            )
        fn_ok = xlc.jit(
            csrc, fn="eval_t", certs=[signed],
            expected_pubkey=pub.hex(), require_signature=True, cache_dir=cache,
        )
        assert abs(fn_ok(0.5) - math.tanh(0.5)) < 1e-4

        # Cache key changes on signature/pinning options
        k1 = jit_mod._cache_key(
            csrc, dep_hashes=[], certs=[base_cert], expected_pubkey=None,
            require_signature=False, bounds_check=False, line_directives=False,
            cc=None, cflags=None, include_dirs=None,
        )
        k2 = jit_mod._cache_key(
            csrc, dep_hashes=[], certs=[signed], expected_pubkey=pub.hex(),
            require_signature=True, bounds_check=False, line_directives=False,
            cc=None, cflags=None, include_dirs=None,
        )
        assert k1 != k2


def test_cli_subcommand_diagnostics_xlc_test_and_facts():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        bad_syn = tdir / "syn.xl"
        bad_syn.write_text("fn f( -> i32 { return 1 }\n", encoding="utf-8")
        for cmd in (
            [sys.executable, str(ROOT / "xlc.py"), "check", str(bad_syn)],
            [sys.executable, str(ROOT / "xlc.py"), "build", str(bad_syn), "--target", "c", "-o", str(tdir / "o")],
            [sys.executable, str(ROOT / "xlc.py"), "run", str(bad_syn)],
        ):
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 1
            assert re.search(r"error: (?:[^:\s]+:)?\d+:\d+:", r.stderr), r.stderr
            assert "^" in r.stderr, r.stderr

        # xlc -I --check-props and xlc test subcommand with import, cert, and bounds-check
        inc = tdir / "inc"
        inc.mkdir()
        (inc / "phelp.xl").write_text("fn dbl(x: i32) -> i32 { return x + x }\n", encoding="utf-8")
        cert_path = ROOT / "examples" / "certified_risk_cert.json"
        prop_xl = tdir / "ptest.xl"
        prop_xl.write_text(
            "import phelp\n"
            "@prop\n"
            "fn prop_dbl(x: i32) -> bool { return dbl(x) == x * 2 }\n"
            "@prop\n"
            "fn prop_other(x: i8) -> bool { return i32(x) >= -128 && i32(x) <= 127 }\n"
            '@certified("tanh")\n@prop\n'
            'fn prop_cert(x: f64) -> bool { let y: f64 = cert_eval("tanh", x); return y >= -1.5 && y <= 1.5 }\n',
            encoding="utf-8",
        )
        prop_json = tdir / "prop.json"
        r_legacy = subprocess.run(
            [
                sys.executable, str(ROOT / "xlc.py"), str(prop_xl),
                "-I", str(inc), "--cert-json", str(cert_path), "--bounds-check",
                "--check-props", "--prop-runs", "50", "--prop-json", str(prop_json),
            ],
            capture_output=True, text=True,
        )
        assert r_legacy.returncode == 0, r_legacy.stderr + r_legacy.stdout
        pj = json.loads(prop_json.read_text(encoding="utf-8"))
        assert pj["status"] == "PASS" and pj["passed_props"] == 3
        assert facts.verify_facts_receipt(pj)["valid"]
        seeds = {item["name"]: item["seed"] for item in pj["results"]}
        assert len(set(seeds.values())) == 3

        prop_json2 = tdir / "prop2.json"
        r_test = subprocess.run(
            [
                sys.executable, str(ROOT / "xlc.py"), "test", str(prop_xl),
                "-I", str(inc), "--cert-json", str(cert_path), "--bounds-check",
                "--prop-runs", "40", "--prop-seed", "99", "--prop-json", str(prop_json2),
            ],
            capture_output=True, text=True,
        )
        assert r_test.returncode == 0, r_test.stderr + r_test.stdout
        assert facts.verify_facts_receipt(json.loads(prop_json2.read_text(encoding="utf-8")))["valid"]

        # --target cuda|wgsl --facts without -o must preserve target (not coerce to "c")
        gpu_xl = tdir / "g.xl"
        gpu_xl.write_text("@export fn k(a: f32[8], b: f32[8]) -> void { for i in 0..8 { b[i] = a[i] } }\n", encoding="utf-8")
        for tgt in ("cuda", "wgsl"):
            ff = tdir / f"{tgt}.facts.json"
            rg = subprocess.run(
                [sys.executable, str(ROOT / "xlc.py"), str(gpu_xl), "--target", tgt, "--facts", str(ff)],
                capture_output=True, text=True,
            )
            assert rg.returncode == 0, rg.stderr
            fdata = json.loads(ff.read_text(encoding="utf-8"))
            assert fdata["target"] == tgt
            assert facts.verify_facts_receipt(fdata)["valid"]
            assert "source_sha256" in fdata and "module_sha256s" in fdata

        # xlc check --facts and xlc build --facts
        chk_f = tdir / "chk.facts.json"
        bld_f = tdir / "bld.facts.json"
        rc = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "check", str(prop_xl), "-I", str(inc), "--cert-json", str(cert_path), "--bounds-check", "--facts", str(chk_f)],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, rc.stderr
        cf = json.loads(chk_f.read_text(encoding="utf-8"))
        assert facts.verify_facts_receipt(cf)["valid"]
        assert cf["bounds_check"] is True and cf["certs"][0]["name"] == "tanh"

        rb = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "build", str(gpu_xl), "--target", "c", "-o", str(tdir / "bout"), "--facts", str(bld_f)],
            capture_output=True, text=True,
        )
        assert rb.returncode == 0, rb.stderr
        bf = json.loads(bld_f.read_text(encoding="utf-8"))
        assert facts.verify_facts_receipt(bf)["valid"]

        # Mutating source byte changes source_sha256 and receipt_sha256
        gpu_xl.write_text("@export fn k(a: f32[8], b: f32[8]) -> void { for i in 0..8 { b[i] = a[i] + 0.0 } }\n", encoding="utf-8")
        bld_f2 = tdir / "bld2.facts.json"
        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "build", str(gpu_xl), "--target", "c", "-o", str(tdir / "bout2"), "--facts", str(bld_f2)],
            check=True, capture_output=True, text=True,
        )
        bf2 = json.loads(bld_f2.read_text(encoding="utf-8"))
        assert bf2["source_sha256"] != bf["source_sha256"]
        assert bf2["receipt_sha256"] != bf["receipt_sha256"]


def test_propcheck_narrow_ints_limits_and_special_floats():
    for t in ("i8", "i16", "u8", "u16"):
        assert t in propcheck.PROP_SCALAR_CTYPES
    assert -(2**31) in propcheck._signed_boundaries("i32")
    assert (2**31 - 1) in propcheck._signed_boundaries("i32")
    assert -(2**63) in propcheck._signed_boundaries("i64")
    assert (2**63 - 1) in propcheck._signed_boundaries("i64")
    assert -128 in propcheck._signed_boundaries("i8")
    assert 255 in propcheck._unsigned_boundaries("u8")

    safe_f = propcheck._float_boundaries("f64", include_special_floats=False)
    assert any(x == 0.0 and math.copysign(1.0, x) < 0 for x in safe_f)
    assert any(0.0 < x < 1e-300 for x in safe_f)
    assert all(math.isfinite(x) for x in safe_f)

    spec_f = propcheck._float_boundaries("f64", include_special_floats=True)
    assert any(math.isinf(x) and x > 0 for x in spec_f)
    assert any(math.isinf(x) and x < 0 for x in spec_f)
    assert any(math.isnan(x) for x in spec_f)

    src = """
    @export
    fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }
    @prop fn p_i8(x: i8) -> bool { return x >= -128 && x <= 127 }
    @prop fn p_i16(x: i16) -> bool { return x >= -32768 && x <= 32767 }
    @prop fn p_u8(x: u8) -> bool { return x <= 255 }
    @prop fn p_u16(x: u16) -> bool { return x <= 65535 }
    """
    rep = propcheck.check_xl_properties(xlc, src, runs=40, seed=7)
    assert rep["status"] == "PASS" and rep["passed_props"] == 4
    assert len({r["seed"] for r in rep["results"]}) == 4


def test_certs_hash_parity_schema_allowlist_and_wgsl_bound():
    raw = json.loads((ROOT / "examples" / "certified_risk_cert.json").read_text(encoding="utf-8"))
    seed, pub = ed25519.keygen()
    _, other_pub = ed25519.keygen()
    signed = certs.sign_cert_payload(raw, seed.hex(), error_cls=xlc.XLError)
    assert signed["sha256"] == raw["sha256"]
    assert signed["sha256"].startswith("0934835e7ac4")

    # Substituting pubkey fails Ed25519 check even though pubkey is outside canonical sha256
    spoof = dict(signed)
    spoof["ed25519_pubkey"] = other_pub.hex()
    with pytest.raises(xlc.XLError):
        certs.verify_cert_payload(spoof, error_cls=xlc.XLError, require_signature=True)

    # Arbitrary schema rejected
    evil = dict(raw)
    evil["schema"] = "evil.arbitrary/9.9"
    evil.pop("sha256", None)
    import hashlib
    evil["sha256"] = hashlib.sha256(
        json.dumps(evil, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    with pytest.raises(xlc.XLError, match="unsupported schema"):
        certs.verify_cert_payload(evil, error_cls=xlc.XLError)

    # WGSL widened f32 sup_bound covers dense f32 Horner evaluation vs math.tanh
    wgsl = certs.emit_cert_wgsl([raw])
    m = re.search(r"const XL_CERT_TANH_SUP_BOUND: f32 = ([^;]+);", wgsl)
    assert m
    wgsl_bound = float(m.group(1))
    assert wgsl_bound >= raw["sup_bound"]
    lo, hi = raw["domain"]
    poly_f32 = [ctypes.c_float(c).value for c in raw["poly_f64"]]
    worst = 0.0
    for i in range(2001):
        xf = ctypes.c_float(lo + (hi - lo) * i / 2000.0).value
        acc = ctypes.c_float(poly_f32[-1]).value
        for c in reversed(poly_f32[:-1]):
            acc = ctypes.c_float(ctypes.c_float(acc * xf).value + c).value
        worst = max(worst, abs(acc - math.tanh(xf)))
    assert worst <= wgsl_bound, f"f32 Horner error {worst} exceeded WGSL bound {wgsl_bound}"

    # Cross-repo kernel-forge hash parity when sibling repo is present
    kf_dir = ROOT.parent / "kernel-forge"
    if kf_dir.is_dir():
        sys.path.insert(0, str(kf_dir))
        try:
            from fractions import Fraction
            from kernelforge.bernstein import export_cert_json

            kf_cert = export_cert_json("exp", [Fraction(1), Fraction(1), Fraction(1, 2)], Fraction(-1, 2), Fraction(1, 2))
            kf_signed = certs.sign_cert_payload(kf_cert, seed.hex(), error_cls=xlc.XLError)
            assert kf_signed["sha256"] == kf_cert["sha256"]
        finally:
            if str(kf_dir) in sys.path:
                sys.path.remove(str(kf_dir))


def test_signed_receipts_branch_fix_and_packaging():
    audit_cli = ROOT.parent / "xeno-audit-cli" / "xeno_audit.py"
    for rel in ("docs/receipts/blood_synergies_proof.json", "docs/receipts/certified_risk_bench.json"):
        p = ROOT / rel
        data = json.loads(p.read_text(encoding="utf-8"))
        assert facts.verify_facts_receipt(data)["valid"], rel
        if audit_cli.is_file():
            r = subprocess.run(
                [sys.executable, str(audit_cli), "--verify-receipt", str(p)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stdout + r.stderr
            assert json.loads(r.stdout)["valid"] is True

    # strata_synergy_gate emits both sha256 and valid receipt_sha256
    sr = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "strata_synergy_gate.py"), "--self-test"],
        capture_output=True, text=True, check=True,
    )
    sdata = json.loads(sr.stdout)
    assert "sha256" in sdata and facts.verify_facts_receipt(sdata)["valid"]

    # run_spark_and_t4_suite.sh defaults to main and passes bash -n
    sh_path = ROOT / "tools" / "run_spark_and_t4_suite.sh"
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert 'TF_BRANCH="main"' in sh_txt and "--tf-branch)" in sh_txt
    assert "sync/upstream-blood-hardening" not in sh_txt
    subprocess.run(["bash", "-n", str(sh_path)], check=True)

    # PEP 561 py.typed + xlc_core.__all__ completeness
    assert (ROOT / "xlc_core" / "py.typed").is_file()
    init_tree = ast.parse((ROOT / "xlc_core" / "__init__.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    all_items: set[str] = set()
    for node in init_tree.body:
        if isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for alias in node.names:
                imported.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    all_items = {e.value for e in node.value.elts}
    assert imported <= all_items, sorted(imported - all_items)
