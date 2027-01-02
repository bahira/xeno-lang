"""XL v2.0 soundness, security, Ed25519, WASM opcode, numeric promotion, and UAF tests."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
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
from xlc_core import certs, ed25519, superspear, wasm  # noqa: E402


def _make_cert(name: str = "tanh", schema: str = "kernelforge.bernstein_cert/1.0") -> dict:
    payload = {
        "schema": schema,
        "name": name,
        "domain": [-1.0, 1.0],
        "degree": 1,
        "poly_f64": [0.0, 1.0],
        "sup_bound": 0.25,
        "exact_bound": "1/4",
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = digest
    return payload


def _compile_so(c_code: str, tmp: Path, name: str = "m", extra: list[str] | None = None) -> ctypes.CDLL:
    cc = shutil.which("gcc") or shutil.which("clang")
    assert cc is not None
    cp = tmp / f"{name}.c"
    sp = tmp / f"{name}.so"
    cp.write_text(c_code, encoding="utf-8")
    cmd = [cc, "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", *(extra or []), f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return ctypes.CDLL(str(sp))


def test_cert_schema_injection_rejected_and_double_verify_idempotent():
    evil = _make_cert(schema="x */ int INJECTED(void) { return 42; } /*")
    with pytest.raises(xlc.XLError):
        certs.verify_cert_payload(evil, error_cls=xlc.XLError)
    with pytest.raises((xlc.XLError, ValueError)):
        certs.emit_cert_c([evil])

    # Double-verify without "degree" key must remain idempotent
    raw = _make_cert()
    del raw["degree"]
    raw["sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in raw.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    v1 = certs.verify_cert_payload(raw, error_cls=xlc.XLError)
    v2 = certs.verify_cert_payload(v1, error_cls=xlc.XLError)
    assert v1["sha256"] == v2["sha256"]
    assert "degree" not in v1 and v1 == v2


def test_rfc8032_ed25519_vectors_and_cert_signing():
    # RFC 8032 Section 7.1 TEST 1 (empty message)
    seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert ed25519.public_key_from_seed(seed1) == pub1
    assert ed25519.sign(seed1, b"") == sig1
    assert ed25519.verify(pub1, b"", sig1) is True
    assert ed25519.verify(pub1, b"x", sig1) is False

    # RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
    seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
    sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    assert ed25519.public_key_from_seed(seed2) == pub2
    assert ed25519.sign(seed2, b"\x72") == sig2
    assert ed25519.verify(pub2, b"\x72", sig2) is True

    # Cert sign / verify / tamper / wrong key
    seed, pub = ed25519.keygen()
    _, wrong_pub = ed25519.keygen()
    c = _make_cert()
    signed = certs.sign_cert_payload(c, seed.hex(), error_cls=xlc.XLError)
    v = certs.verify_cert_payload(signed, error_cls=xlc.XLError, expected_pubkey=pub.hex(), require_signature=True)
    assert certs.cert_verification_mode(v) == "ed25519+sha256"
    with pytest.raises(xlc.XLError):
        certs.verify_cert_payload(c, error_cls=xlc.XLError, require_signature=True)
    with pytest.raises(xlc.XLError):
        certs.verify_cert_payload(signed, error_cls=xlc.XLError, expected_pubkey=wrong_pub.hex(), require_signature=True)
    tampered = dict(signed)
    tampered["ed25519_sig"] = ("00" if signed["ed25519_sig"][:2] != "00" else "ff") + signed["ed25519_sig"][2:]
    with pytest.raises(xlc.XLError):
        certs.verify_cert_payload(tampered, error_cls=xlc.XLError, expected_pubkey=pub.hex(), require_signature=True)


def test_cert_domain_clamp_and_nan_propagation():
    c = _make_cert()
    c_txt = certs.emit_cert_c([c], cuda=False)
    wgsl_txt = certs.emit_cert_wgsl([c])
    assert "if (x != x) return x;" in c_txt
    assert "x < XL_CERT_TANH_DOMAIN_LO" in c_txt and "x > XL_CERT_TANH_DOMAIN_HI" in c_txt
    assert "clamp(x," in wgsl_txt and "x != x" in wgsl_txt

    src = """
    @certified("tanh")
    @export
    fn eval_c(x: f64) -> f64 { return cert_eval("tanh", x) }
    """
    code, _ = xlc.compile_source(src, certs=[c], require_certs=True)
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(code, Path(td), "certclamp")
        lib.xl_eval_c.argtypes = [ctypes.c_double]
        lib.xl_eval_c.restype = ctypes.c_double
        assert lib.xl_eval_c(100.0) == 1.0
        assert lib.xl_eval_c(-100.0) == -1.0
        assert math.isnan(lib.xl_eval_c(float("nan")))


def test_wasm_simd128_scanner_no_false_positive_or_crash():
    def uleb(v: int) -> bytes:
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    # Function body: 0 locals, i32.const 253 (0x41 0xFD 0x01), end (0x0B)
    body = bytes([0x00, 0x41, 0xFD, 0x01, 0x0B])
    code_sec = uleb(1) + uleb(len(body)) + body
    mod = b"\x00asm\x01\x00\x00\x00" + bytes([10]) + uleb(len(code_sec)) + code_sec
    info = wasm.verify_wasm_zero_imports(mod, error_cls=xlc.XLError)
    assert info["imports"] == 0
    assert info["has_simd128"] is False

    # Truncated section must raise XLError, never IndexError
    trunc = b"\x00asm\x01\x00\x00\x00\x0a\x07\x01\x02"
    with pytest.raises(xlc.XLError):
        wasm.verify_wasm_zero_imports(trunc, error_cls=xlc.XLError)


def test_f64_wide_int_promotion_and_negative_for_bounds():
    src = """
    @export fn exact_f64_lit() -> f64 { return 1.0000000000000002 }
    @export fn wide_int() -> u64 { return 0x100000000 }
    @export fn promo_i32_u64(a: i32, b: u64) -> u64 { return a + b }
    @export fn neg_end_for() -> i32 {
        let s: i32 = 0
        for i in 0..-3 { s += 1 }
        return s
    }
    @export fn neg_start_for() -> i32 {
        let s: i32 = 0
        for i in -3..2 { s += i }
        return s
    }
    """
    code, _ = xlc.compile_source(src)
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(code, Path(td), "num")
        lib.xl_exact_f64_lit.restype = ctypes.c_double
        lib.xl_wide_int.restype = ctypes.c_uint64
        lib.xl_promo_i32_u64.argtypes = [ctypes.c_int32, ctypes.c_uint64]
        lib.xl_promo_i32_u64.restype = ctypes.c_uint64
        lib.xl_neg_end_for.restype = ctypes.c_int32
        lib.xl_neg_start_for.restype = ctypes.c_int32
        assert lib.xl_exact_f64_lit() == 1.0000000000000002
        assert lib.xl_wide_int() == 0x100000000
        assert lib.xl_promo_i32_u64(5, 0x100000000) == 0x100000005
        assert lib.xl_neg_end_for() == 0  # clamped to 0, no SIZE_MAX wrap
        assert lib.xl_neg_start_for() == 1  # usize loop var clamped at 0 -> 0 + 1


def test_sound_uaf_double_free_alias_and_branch():
    cases = [
        """
        @export fn df_str() -> void {
            let s: str = str_concat("a", "b")
            str_free(s)
            str_free(s)
        }
        """,
        """
        @export fn alias_uaf() -> u8 {
            let p: &u8 = alloc(8)
            let q: &u8 = p
            free(p)
            return q[0]
        }
        """,
        """
        @export fn branch_uaf(flag: bool) -> u8 {
            let p: &u8 = alloc(8)
            if flag { free(p) }
            return p[0]
        }
        """,
    ]
    for bad in cases:
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)


def test_parallel_det_raw_dep_and_stream_unaligned_and_kulisch_ops():
    raw_src = """
    @parallel_det(4)
    @export
    fn prefix_sum(a: f32[64]) -> void {
        for i in 1..64 {
            a[i] = a[i - 1] + 1.0
        }
    }
    @stream
    @export
    fn stream_copy(out: f32[64], inp: f32[64]) -> void {
        for i in 0..64 { out[i] = inp[i] }
    }
    @kulisch
    @export
    fn k_ops(a: f64[4], out: f64[1]) -> void {
        let acc: f64 = 1.0
        for i in 0..4 {
            acc *= a[i]
            acc /= 2.0
        }
        out[0] = acc
    }
    @kulisch("exact")
    @export
    fn k_exact_pi(a: f64[3], b: f64[3], out: f64[1]) -> void {
        let acc: f64 = 0.0
        for i in 0..3 { acc += a[i] * b[i] }
        out[0] = acc
    }
    """
    code, _ = xlc.compile_source(raw_src)
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(code, Path(td), "safety")
        # 1. prefix_sum with RAW dependency must be exact
        arr = (ctypes.c_float * 64)(*([0.0] * 64))
        lib.xl_prefix_sum(arr)
        assert arr[63] == 63.0
        # 2. @stream on intentionally unaligned pointer (offset by 4 bytes) must not SIGSEGV
        raw_out = (ctypes.c_uint8 * (64 * 4 + 16))()
        raw_in = (ctypes.c_uint8 * (64 * 4 + 16))()
        un_out = ctypes.c_void_p(ctypes.addressof(raw_out) + 4)
        un_in = ctypes.c_void_p(ctypes.addressof(raw_in) + 4)
        in_view = (ctypes.c_float * 64).from_address(ctypes.addressof(raw_in) + 4)
        for i in range(64):
            in_view[i] = float(i + 1)
        lib.xl_stream_copy(un_out, un_in)
        out_view = (ctypes.c_float * 64).from_address(ctypes.addressof(raw_out) + 4)
        assert out_view[63] == 64.0
        # 3. @kulisch *= and /=
        ka = (ctypes.c_double * 4)(4.0, 4.0, 4.0, 4.0)
        ko = (ctypes.c_double * 1)(0.0)
        lib.xl_k_ops(ka, ko)
        assert ko[0] == 16.0
        # 4. @kulisch("exact") on [1e308, pi, -1e308]
        ea = (ctypes.c_double * 3)(1e308, math.pi, -1e308)
        eb = (ctypes.c_double * 3)(1.0, 1.0, 1.0)
        eo = (ctypes.c_double * 1)(0.0)
        lib.xl_k_exact_pi(ea, eb, eo)
        assert eo[0] == math.pi


def test_view2d_subview_and_tensor_init_overflow():
    c_src = """
    #include <stdint.h>
    #include "xl_runtime.h"
    int test_ovf(void) {
        float buf[4] = {0};
        xl_view2d_f32 v = xl_view2d_f32_make(buf, 2, 2, 2, 1);
        xl_view2d_f32 out;
        if (xl_view2d_f32_subview(v, SIZE_MAX, 1, 1, 1, &out) == 0) return 1;
        if (xl_view2d_f32_subview(v, 1, SIZE_MAX, 1, 1, &out) == 0) return 2;
        double dbuf[4] = {0};
        xl_view2d_f64 vd = xl_view2d_f64_make(dbuf, 2, 2, 2, 1);
        xl_view2d_f64 dout;
        if (xl_view2d_f64_subview(vd, SIZE_MAX, 1, 1, 1, &dout) == 0) return 3;
        return 0;
    }
    """
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(c_src, Path(td), "ovf")
        assert lib.test_ovf() == 0

    t_src = 'import "tensor"\n'
    # Test lib/tensor.xl overflow via compile_path
    with tempfile.TemporaryDirectory() as td:
        main_xl = Path(td) / "t.xl"
        main_xl.write_text('import tensor\n@export fn check_ovf(t: &Tensor) -> bool { return tensor_init(t, 0x80000000, 0x200000000) }\n', encoding="utf-8")
        c_code, _, _ = xlc.compile_path(str(main_xl))
        lib = _compile_so(c_code, Path(td), "tovf")
        lib.xl_check_ovf.argtypes = [ctypes.c_void_p]
        lib.xl_check_ovf.restype = ctypes.c_bool
        buf = (ctypes.c_uint8 * 4096)()
        assert lib.xl_check_ovf(buf) is False


def test_superspear_collision_avoidance():
    payload = {
        "name": "coltest",
        "tree": {"o": "add", "c": [{"o": "var", "n": "i"}, {"o": "var", "n": "N"}]},
    }
    xl_src, meta = superspear.lower_superspear_to_xl(payload, n=None)
    assert meta["fn_name"]
    code, _ = xlc.compile_source(xl_src)
    assert "XL_EXPORT" in code


def test_m002_i64_u64_int64_min_and_shifts():
    src = """
    const U64_MAX: u64 = 0xFFFFFFFFFFFFFFFF
    const I64_MIN_C: i64 = -9223372036854775808
    @export fn get_u64_max() -> u64 { return U64_MAX }
    @export fn get_i64_min() -> i64 { return I64_MIN_C }
    @export fn lit_i64_min_lt_zero() -> bool { return -9223372036854775808 < 0 }
    @export fn lit_i64_min_var() -> i64 { let x: i64 = -9223372036854775808 return x }
    @export fn shift_1_40() -> u64 { let s: u64 = 1 << 40 return s }
    @export fn add_u64_wide(x: u64) -> u64 { let a: u64 = x + 0x100000000 return a }
    @export fn add_u64_msb32(x: u64) -> u64 { let a: u64 = x + 0x80000000 return a }
    """
    code, _ = xlc.compile_source(src)
    assert "18446744073709551615ULL" in code
    assert "(-9223372036854775807LL - 1LL)" in code
    assert "1ULL" in code
    assert "0x80000000ULL" in code

    with tempfile.TemporaryDirectory() as td:
        cc = shutil.which("gcc") or shutil.which("clang")
        assert cc is not None
        cp = Path(td) / "m002.c"
        sp = Path(td) / "m002.so"
        cp.write_text(code, encoding="utf-8")
        r = subprocess.run(
            [cc, "-std=c99", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
             f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        lib = ctypes.CDLL(str(sp))
        lib.xl_get_u64_max.restype = ctypes.c_uint64
        lib.xl_get_i64_min.restype = ctypes.c_int64
        lib.xl_lit_i64_min_lt_zero.restype = ctypes.c_bool
        lib.xl_lit_i64_min_var.restype = ctypes.c_int64
        lib.xl_shift_1_40.restype = ctypes.c_uint64
        lib.xl_add_u64_wide.argtypes = [ctypes.c_uint64]
        lib.xl_add_u64_wide.restype = ctypes.c_uint64
        lib.xl_add_u64_msb32.argtypes = [ctypes.c_uint64]
        lib.xl_add_u64_msb32.restype = ctypes.c_uint64
        assert lib.xl_get_u64_max() == 0xFFFFFFFFFFFFFFFF
        assert lib.xl_get_i64_min() == -(1 << 63)
        assert lib.xl_lit_i64_min_lt_zero() is True
        assert lib.xl_lit_i64_min_var() == -(1 << 63)
        assert lib.xl_shift_1_40() == (1 << 40)
        assert lib.xl_add_u64_wide(5) == 0x100000005
        assert lib.xl_add_u64_msb32(5) == 0x80000005

    # Invalid shifts rejected
    bad_shifts = [
        "@export fn f(x: u32) -> u32 { return x << 32 }",
        "@export fn f() -> u64 { return 1 << 64 }",
        "@export fn f(x: u64) -> u64 { return x >> -1 }",
    ]
    for bad in bad_shifts:
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)


def test_m010_bounds_bool_narrowing_and_interproc_uaf():
    probes = [
        # 1. Static loop OOB
        "@export fn f(a: f32[4]) -> f32 {\n  let s: f32 = 0.0\n  for i in 0..8 { s += a[i] }\n  return s\n}\n",
        # 2. Negative pointer index and dynamic array negative index
        "@export fn f(p: &u8) -> u8 { return p[-1] }\n",
        "@export fn f(a: f32[n], n: usize) -> f32 { return a[-1] }\n",
        # 3. Constant OOB on alloc(4)
        "@export fn f() -> u8 {\n  let p: &u8 = alloc(4)\n  return p[100]\n}\n",
        # 4. Unary arithmetic/bitwise on bool
        "@export fn f() -> bool { return -true }\n",
        "@export fn f() -> bool { return +false }\n",
        "@export fn f() -> bool { return ~true }\n",
        # 5. Interprocedural UAF
        "fn drop(p: &u8) -> void { free(p) }\n@export fn f() -> u8 {\n  let p: &u8 = alloc(8)\n  drop(p)\n  return p[0]\n}\n",
        # 6. Interprocedural 2-level double-free
        "fn drop(p: &u8) -> void { free(p) }\nfn drop2(p: &u8) -> void { drop(p) }\n@export fn f() -> void {\n  let p: &u8 = alloc(8)\n  drop2(p)\n  drop2(p)\n}\n",
    ]
    for bad in probes:
        with pytest.raises(xlc.XLError) as ei:
            xlc.compile_source(bad)
        assert ei.value.line is not None and ei.value.line > 0, (bad, ei.value)

    # 7. Narrowing rejected under --strict-types (passes with explicit cast)
    for narrow in (
        "@export fn f(x: u64) -> i8 { return x }\n",
        "@export fn f(x: f64) -> f32 { return x }\n",
    ):
        with pytest.raises(xlc.XLError) as ei:
            xlc.compile_source(narrow, strict_types=True)
        assert ei.value.line is not None and ei.value.line > 0

    xlc.compile_source("@export fn f(x: u64) -> i8 { return i8(x) }\n", strict_types=True)
    xlc.compile_source("@export fn f(x: f64) -> f32 { return f32(x) }\n", strict_types=True)

    # Borrowing &u8 helper must NOT produce a false positive
    ok_borrow = """
    fn peek(p: &u8) -> u8 { return p[0] }
    fn drop(p: &u8) -> void { free(p) }
    @export fn f() -> u8 {
      let p: &u8 = alloc(8)
      let v: u8 = peek(p)
      drop(p)
      return v
    }
    @export fn neg_ok() -> bool { return !true }
    """
    xlc.compile_source(ok_borrow)

