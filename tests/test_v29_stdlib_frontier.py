# SPDX-License-Identifier: MIT
"""Tests for v2.9 frontier stdlib XL modules: lib/ntt.xl, lib/ot_sinkhorn.xl, lib/gorilla.xl."""
from __future__ import annotations

import ctypes
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import xlc  # noqa: E402
from xlc_core import verify_facts_receipt  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain, verify_wasm_zero_imports  # noqa: E402

XLC_PATH = REPO_ROOT / "xlc.py"
RUNTIME_DIR = REPO_ROOT / "runtime"
LIB_DIR = xlc.find_lib_dir()

MAX_WASM_BYTES = 32 * 1024
NTT_PRIME = 998244353
NTT_ROOT = 3
NTT_ROOT_INV = 332748118


def _require_node() -> str:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("XL_REQUIRE_WASM", "") == "1":
            pytest.fail("node not found on PATH with XL_REQUIRE_WASM=1")
        pytest.skip("node not found on PATH")
    return node


def _require_wasm_toolchain() -> None:
    ok, detail = has_wasm_toolchain()
    if not ok:
        if os.environ.get("XL_REQUIRE_WASM", "") == "1":
            pytest.fail(f"WASM toolchain unavailable with XL_REQUIRE_WASM=1: {detail}")
        pytest.skip(f"WASM toolchain unavailable: {detail}")


def _run_node_wasm(wasm_path: Path, payload: dict[str, object], script_body: str) -> dict[str, object]:
    node = _require_node()
    mjs_src = (
        'import fs from "node:fs";\n'
        f"const wasmBytes = fs.readFileSync({json.dumps(str(wasm_path))});\n"
        "const { instance } = await WebAssembly.instantiate(wasmBytes, {});\n"
        "const ex = instance.exports;\n"
        'const input = JSON.parse(fs.readFileSync(0, "utf8"));\n'
        "function writeU8(ptr, arr) {\n"
        "  new Uint8Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function writeU32(ptr, arr) {\n"
        "  new Uint32Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function readU32(ptr, n) {\n"
        "  return Array.from(new Uint32Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        "function writeU64(ptr, arr) {\n"
        "  new BigUint64Array(ex.memory.buffer, ptr, arr.length).set(arr.map((x) => BigInt(x)));\n"
        "}\n"
        "function readU64(ptr, n) {\n"
        "  return Array.from(new BigUint64Array(ex.memory.buffer, ptr, n), (x) => x.toString());\n"
        "}\n"
        "function writeF32(ptr, arr) {\n"
        "  new Float32Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function writeF64(ptr, arr) {\n"
        "  new Float64Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function readF64(ptr, n) {\n"
        "  return Array.from(new Float64Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        f"{script_body}\n"
    )
    with tempfile.TemporaryDirectory(prefix="xl_v29_node_") as tmp:
        mjs_path = Path(tmp) / "run.mjs"
        mjs_path.write_text(mjs_src, encoding="utf-8")
        proc = subprocess.run(
            [node, str(mjs_path)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        return json.loads(proc.stdout)


def _compile_xl_module(
    stem: str,
    build_dir: Path,
    expected_exports: tuple[str, ...],
    expected_pure_names: set[str],
) -> tuple[ctypes.CDLL, Path, dict[str, object], dict[str, object]]:
    xl_src = LIB_DIR / f"{stem}.xl"
    c_path = build_dir / f"{stem}.c"
    facts_path = build_dir / f"{stem}.facts.json"
    so_path = build_dir / f"lib{stem}.so"
    wasm_path = build_dir / f"{stem}.wasm"

    r_c = subprocess.run(
        [sys.executable, str(XLC_PATH), str(xl_src), "-o", str(c_path), "--facts", str(facts_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_c.returncode == 0, f"xlc C failed:\n{r_c.stderr}\n{r_c.stdout}"

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    assert verify_facts_receipt(facts)["valid"]
    assert facts["summary"]["exported_functions"] == len(expected_exports)
    assert facts["summary"]["zero_alloc_exports"] == len(expected_exports)
    assert facts["summary"]["zero_io_exports"] == len(expected_exports)
    assert facts["summary"]["pure_exports"] == len(expected_pure_names)

    # Verify M009: @pure is declared iff function is inferred pure.
    seen_pure: set[str] = set()
    for fn in facts["functions"]:
        if not fn.get("exported"):
            continue
        caps = fn["capabilities"]
        assert caps["inferred_zero_alloc"] is True
        assert caps["inferred_zero_io"] is True
        is_pure = "pure" in caps["declared"]
        assert caps["inferred_pure"] is is_pure, f"M009 mismatch on {fn['name']}: {caps}"
        if is_pure:
            seen_pure.add(fn["name"])
    assert seen_pure == expected_pure_names

    r_gcc = subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{RUNTIME_DIR}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_gcc.returncode == 0, f"gcc failed for {stem}:\n{r_gcc.stderr}"

    _require_wasm_toolchain()
    r_w = subprocess.run(
        [sys.executable, str(XLC_PATH), str(xl_src), "--target", "wasm", "-o", str(wasm_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_w.returncode == 0, f"xlc wasm failed for {stem}:\n{r_w.stderr}\n{r_w.stdout}"

    w_info = verify_wasm_zero_imports(wasm_path.read_bytes())
    assert w_info["imports"] == 0
    assert w_info["has_simd128"] is True
    assert w_info["bytes"] <= MAX_WASM_BYTES
    assert not w_info.get("has_start_section", False)
    assert not w_info.get("duplicate_exports", [])
    for exp in expected_exports:
        assert f"xl_{exp}" in w_info["exports"], f"Missing export xl_{exp} in {stem}.wasm"

    return ctypes.CDLL(str(so_path)), wasm_path, w_info, facts


@pytest.fixture(scope="module")
def built_modules(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[ctypes.CDLL, Path, dict[str, object], dict[str, object]]]:
    base = tmp_path_factory.mktemp("xl_v29_stdlib")
    return {
        "ntt": _compile_xl_module(
            "ntt",
            base,
            ("ntt_mod_pow_u64", "ntt_fwd_u64", "ntt_inv_u64", "ntt_poly_mul_u64"),
            {"ntt_mod_pow_u64"},
        ),
        "ot_sinkhorn": _compile_xl_module(
            "ot_sinkhorn",
            base,
            ("sinkhorn_ot_f64", "soft_viterbi_fwd_f64", "soft_viterbi_bwd_f64"),
            set(),
        ),
        "gorilla": _compile_xl_module(
            "gorilla",
            base,
            ("b243_ternary_dot_f32", "gorilla_xor_encode_u32", "gorilla_xor_decode_u32"),
            {"b243_ternary_dot_f32"},
        ),
    }


def _schoolbook_cyclic_mul(a: list[int], b: list[int], n: int, mod_p: int = NTT_PRIME) -> list[int]:
    out = [0] * n
    for i in range(n):
        ai = a[i] % mod_p
        if ai == 0:
            continue
        for j in range(n):
            k = (i + j) % n
            out[k] = (out[k] + ai * (b[j] % mod_p)) % mod_p
    return out


def _logsumexp(xs: list[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _soft_viterbi_ref(
    init: list[float],
    trans: list[list[float]],
    emit: list[list[float]],
    gamma: float,
) -> float:
    t_len = len(emit)
    s_len = len(init)
    prev = [init[j] + emit[0][j] for j in range(s_len)]
    for t in range(1, t_len):
        cur = [0.0] * s_len
        for j in range(s_len):
            cur[j] = emit[t][j] + gamma * _logsumexp([(prev[i] + trans[i][j]) / gamma for i in range(s_len)])
        prev = cur
    return gamma * _logsumexp([x / gamma for x in prev])


def _b243_pack5(t0: int, t1: int, t2: int, t3: int, t4: int) -> int:
    ds = [t + 1 for t in (t0, t1, t2, t3, t4)]
    return ds[0] + 3 * (ds[1] + 3 * (ds[2] + 3 * (ds[3] + 3 * ds[4])))


def _b243_unpack(byte_val: int, idx: int) -> int:
    p3 = (1, 3, 9, 27, 81)
    return ((byte_val // p3[idx]) % 3) - 1


def test_ntt_c99_mod_pow_roundtrip_and_schoolbook(built_modules: dict) -> None:
    lib, _, _, _ = built_modules["ntt"]
    lib.xl_ntt_mod_pow_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.xl_ntt_mod_pow_u64.restype = ctypes.c_uint64
    lib.xl_ntt_fwd_u64.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.xl_ntt_fwd_u64.restype = None
    lib.xl_ntt_inv_u64.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.xl_ntt_inv_u64.restype = None
    lib.xl_ntt_poly_mul_u64.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    lib.xl_ntt_poly_mul_u64.restype = None

    assert lib.xl_ntt_mod_pow_u64(0, 0, NTT_PRIME) == 1
    assert lib.xl_ntt_mod_pow_u64(5, 10, 0) == 0
    assert lib.xl_ntt_mod_pow_u64(5, 10, 1) == 0
    assert lib.xl_ntt_mod_pow_u64(NTT_ROOT, NTT_PRIME - 1, NTT_PRIME) == 1
    assert lib.xl_ntt_mod_pow_u64(NTT_ROOT, (NTT_PRIME - 1) // 2, NTT_PRIME) == NTT_PRIME - 1
    assert (NTT_ROOT * NTT_ROOT_INV) % NTT_PRIME == 1
    assert lib.xl_ntt_mod_pow_u64(NTT_ROOT, NTT_PRIME - 2, NTT_PRIME) == NTT_ROOT_INV

    # Overflow-free fallback path for mod_p > 2^32.
    m61 = (1 << 61) - 1
    p64 = (1 << 64) - 59
    for base, exp, mod_p in [(1234567890123, 987654321, m61), (p64 - 7, 1234567, p64)]:
        assert lib.xl_ntt_mod_pow_u64(base, exp, mod_p) == pow(base, exp, mod_p)

    rng = random.Random(2901)
    # Roundtrip INTT(NTT(a)) == a mod P for 1..1024 including unreduced inputs >= P.
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        src = [rng.randrange(0, NTT_PRIME * 3) for _ in range(n)]
        buf = (ctypes.c_uint64 * n)(*src)
        lib.xl_ntt_fwd_u64(buf, n)
        lib.xl_ntt_inv_u64(buf, n)
        assert list(buf) == [x % NTT_PRIME for x in src], f"roundtrip failed at n={n}"

    # Non-power-of-2 and zero guards must be no-ops.
    guard = (ctypes.c_uint64 * 5)(1, 2, 3, 4, 5)
    lib.xl_ntt_fwd_u64(guard, 5)
    assert list(guard) == [1, 2, 3, 4, 5]
    lib.xl_ntt_inv_u64(guard, 5)
    assert list(guard) == [1, 2, 3, 4, 5]
    lib.xl_ntt_fwd_u64(guard, 0)
    assert list(guard) == [1, 2, 3, 4, 5]

    # Exact schoolbook parity for power-of-2 sizes 8..1024.
    for n in (8, 16, 32, 64, 128, 256, 512, 1024):
        half = n // 2
        a = [rng.randrange(0, NTT_PRIME) for _ in range(half)] + [0] * (n - half)
        b = [rng.randrange(0, NTT_PRIME) for _ in range(half)] + [0] * (n - half)
        out = (ctypes.c_uint64 * n)()
        scratch = (ctypes.c_uint64 * n)()
        lib.xl_ntt_poly_mul_u64(
            (ctypes.c_uint64 * n)(*a),
            (ctypes.c_uint64 * n)(*b),
            out,
            scratch,
            n,
        )
        expected = _schoolbook_cyclic_mul(a, b, n)
        assert list(out) == expected, f"schoolbook mismatch at n={n}"

    # Full cyclic convolution (unpadded) parity.
    for n in (8, 32, 128):
        a = [rng.randrange(0, NTT_PRIME) for _ in range(n)]
        b = [rng.randrange(0, NTT_PRIME) for _ in range(n)]
        out = (ctypes.c_uint64 * n)()
        scratch = (ctypes.c_uint64 * n)()
        lib.xl_ntt_poly_mul_u64(
            (ctypes.c_uint64 * n)(*a),
            (ctypes.c_uint64 * n)(*b),
            out,
            scratch,
            n,
        )
        assert list(out) == _schoolbook_cyclic_mul(a, b, n)


def test_ntt_wasm32_parity(built_modules: dict) -> None:
    _, wasm_path, _, _ = built_modules["ntt"]
    rng = random.Random(2902)
    n = 64
    a = [rng.randrange(0, NTT_PRIME) for _ in range(n)]
    b = [rng.randrange(0, NTT_PRIME) for _ in range(n)]
    expected = _schoolbook_cyclic_mul(a, b, n)

    res = _run_node_wasm(
        wasm_path,
        {"a": [str(x) for x in a], "b": [str(x) for x in b], "n": n},
        """
        const n = input.n;
        ex.xl_wasm_reset();
        const pa = ex.xl_wasm_alloc(n * 8);
        const pb = ex.xl_wasm_alloc(n * 8);
        const pout = ex.xl_wasm_alloc(n * 8);
        const pscr = ex.xl_wasm_alloc(n * 8);
        writeU64(pa, input.a);
        writeU64(pb, input.b);
        ex.xl_ntt_poly_mul_u64(pa, pb, pout, pscr, n);
        const mul = readU64(pout, n);
        const powVal = ex.xl_ntt_mod_pow_u64(3n, 998244351n, 998244353n).toString();
        ex.xl_ntt_fwd_u64(pa, n);
        ex.xl_ntt_inv_u64(pa, n);
        const rt = readU64(pa, n);
        console.log(JSON.stringify({ mul, rt, powVal }));
        """,
    )
    assert res["powVal"] == str(NTT_ROOT_INV)
    assert [int(x) for x in res["rt"]] == a
    assert [int(x) for x in res["mul"]] == expected


def test_sinkhorn_ot_c99_and_shift_invariance(built_modules: dict) -> None:
    lib, _, _, _ = built_modules["ot_sinkhorn"]
    lib.xl_sinkhorn_ot_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.xl_sinkhorn_ot_f64.restype = ctypes.c_double

    rng = random.Random(2903)
    for m, n in ((8, 8), (5, 9)):
        raw_a = [rng.uniform(0.2, 2.0) for _ in range(m)]
        raw_b = [rng.uniform(0.2, 2.0) for _ in range(n)]
        sa, sb = sum(raw_a), sum(raw_b)
        a = [x / sa for x in raw_a]
        b = [x / sb for x in raw_b]
        cost = [rng.uniform(0.0, 4.0) for _ in range(m * n)]

        u = (ctypes.c_double * m)()
        v = (ctypes.c_double * n)()
        plan = (ctypes.c_double * (m * n))()
        ot_cost = lib.xl_sinkhorn_ot_f64(
            (ctypes.c_double * (m * n))(*cost),
            (ctypes.c_double * m)(*a),
            (ctypes.c_double * n)(*b),
            u,
            v,
            plan,
            0.1,
            300,
            m,
            n,
        )
        p_vals = list(plan)
        assert all(p >= 0.0 and math.isfinite(p) for p in p_vals)
        row_l1 = sum(abs(sum(p_vals[i * n + j] for j in range(n)) - a[i]) for i in range(m))
        col_l1 = sum(abs(sum(p_vals[i * n + j] for i in range(m)) - b[j]) for j in range(n))
        assert row_l1 < 1e-6, f"row L1 residual {row_l1}"
        assert col_l1 < 1e-6, f"col L1 residual {col_l1}"

        # Cost-shift invariance under C' = C + c for huge positive and negative shifts.
        for shift in (1e6, -5e4):
            cost_s = [c + shift for c in cost]
            plan_s = (ctypes.c_double * (m * n))()
            ot_cost_s = lib.xl_sinkhorn_ot_f64(
                (ctypes.c_double * (m * n))(*cost_s),
                (ctypes.c_double * m)(*a),
                (ctypes.c_double * n)(*b),
                (ctypes.c_double * m)(),
                (ctypes.c_double * n)(),
                plan_s,
                0.1,
                300,
                m,
                n,
            )
            max_diff = max(abs(x - y) for x, y in zip(p_vals, plan_s))
            assert max_diff < 1e-10, f"cost-shift {shift} plan drift {max_diff}"
            assert abs((ot_cost_s - ot_cost) - shift) < 1e-6

    # Zero marginal entries and invalid parameter guards.
    a0 = [0.4, 0.0, 0.6]
    b0 = [0.25, 0.0, 0.75]
    c0 = [rng.uniform(0.1, 2.0) for _ in range(9)]
    p0 = (ctypes.c_double * 9)()
    lib.xl_sinkhorn_ot_f64(
        (ctypes.c_double * 9)(*c0),
        (ctypes.c_double * 3)(*a0),
        (ctypes.c_double * 3)(*b0),
        (ctypes.c_double * 3)(),
        (ctypes.c_double * 3)(),
        p0,
        0.1,
        200,
        3,
        3,
    )
    assert all(p0[1 * 3 + j] == 0.0 for j in range(3))
    assert all(p0[i * 3 + 1] == 0.0 for i in range(3))
    row_l1 = sum(abs(sum(p0[i * 3 + j] for j in range(3)) - a0[i]) for i in range(3))
    col_l1 = sum(abs(sum(p0[i * 3 + j] for i in range(3)) - b0[j]) for j in range(3))
    assert row_l1 < 1e-6 and col_l1 < 1e-6
    assert lib.xl_sinkhorn_ot_f64(
        (ctypes.c_double * 9)(*c0),
        (ctypes.c_double * 3)(*a0),
        (ctypes.c_double * 3)(*b0),
        (ctypes.c_double * 3)(),
        (ctypes.c_double * 3)(),
        p0,
        0.0,
        200,
        3,
        3,
    ) == 0.0


def test_soft_viterbi_c99_finite_difference_gradient(built_modules: dict) -> None:
    lib, _, _, _ = built_modules["ot_sinkhorn"]
    lib.xl_soft_viterbi_fwd_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.xl_soft_viterbi_fwd_f64.restype = ctypes.c_double
    lib.xl_soft_viterbi_bwd_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.xl_soft_viterbi_bwd_f64.restype = ctypes.c_double

    rng = random.Random(2904)
    t_len, s_len, gamma = 7, 5, 0.75
    init = [rng.uniform(-1.5, 1.5) for _ in range(s_len)]
    trans = [[rng.uniform(-1.5, 1.5) for _ in range(s_len)] for _ in range(s_len)]
    emit = [[rng.uniform(-1.5, 1.5) for _ in range(s_len)] for _ in range(t_len)]

    flat_trans = [x for row in trans for x in row]
    flat_emit = [x for row in emit for x in row]
    alpha = (ctypes.c_double * (t_len * s_len))()
    beta = (ctypes.c_double * (t_len * s_len))()
    d_emit = (ctypes.c_double * (t_len * s_len))()
    d_trans = (ctypes.c_double * (s_len * s_len))()

    v_fwd = lib.xl_soft_viterbi_fwd_f64(
        (ctypes.c_double * s_len)(*init),
        (ctypes.c_double * (s_len * s_len))(*flat_trans),
        (ctypes.c_double * (t_len * s_len))(*flat_emit),
        alpha,
        gamma,
        t_len,
        s_len,
    )
    v_ref = _soft_viterbi_ref(init, trans, emit, gamma)
    assert abs(v_fwd - v_ref) < 1e-12

    v_bwd = lib.xl_soft_viterbi_bwd_f64(
        (ctypes.c_double * (s_len * s_len))(*flat_trans),
        (ctypes.c_double * (t_len * s_len))(*flat_emit),
        alpha,
        beta,
        d_emit,
        d_trans,
        gamma,
        t_len,
        s_len,
    )
    assert abs(v_bwd - v_fwd) < 1e-12

    # Marginal conservation invariants.
    for t in range(t_len):
        assert abs(sum(d_emit[t * s_len + j] for j in range(s_len)) - 1.0) < 1e-12
    assert abs(sum(d_trans) - (t_len - 1)) < 1e-12

    # Central finite-difference gradient check (< 1e-5 required).
    h = 1e-6
    for t in range(t_len):
        for j in range(s_len):
            emit_p = [row[:] for row in emit]
            emit_m = [row[:] for row in emit]
            emit_p[t][j] += h
            emit_m[t][j] -= h
            fd = (_soft_viterbi_ref(init, trans, emit_p, gamma) - _soft_viterbi_ref(init, trans, emit_m, gamma)) / (2.0 * h)
            assert abs(d_emit[t * s_len + j] - fd) < 1e-5

    for i in range(s_len):
        for j in range(s_len):
            tr_p = [row[:] for row in trans]
            tr_m = [row[:] for row in trans]
            tr_p[i][j] += h
            tr_m[i][j] -= h
            fd = (_soft_viterbi_ref(init, tr_p, emit, gamma) - _soft_viterbi_ref(init, tr_m, emit, gamma)) / (2.0 * h)
            assert abs(d_trans[i * s_len + j] - fd) < 1e-5

    # Small-gamma limit approaches exact hard max-plus Viterbi score.
    dp = [init[j] + emit[0][j] for j in range(s_len)]
    for t in range(1, t_len):
        dp = [emit[t][j] + max(dp[i] + trans[i][j] for i in range(s_len)) for j in range(s_len)]
    hard_v = max(dp)
    small_gamma = 1e-2
    v_low = lib.xl_soft_viterbi_fwd_f64(
        (ctypes.c_double * s_len)(*init),
        (ctypes.c_double * (s_len * s_len))(*flat_trans),
        (ctypes.c_double * (t_len * s_len))(*flat_emit),
        alpha,
        small_gamma,
        t_len,
        s_len,
    )
    assert 0.0 <= v_low - hard_v <= small_gamma * t_len * math.log(s_len) + 1e-9


def test_ot_sinkhorn_wasm32_parity(built_modules: dict) -> None:
    _, wasm_path, _, _ = built_modules["ot_sinkhorn"]
    rng = random.Random(2905)
    m, n = 4, 5
    raw_a = [rng.uniform(0.3, 1.5) for _ in range(m)]
    raw_b = [rng.uniform(0.3, 1.5) for _ in range(n)]
    a = [x / sum(raw_a) for x in raw_a]
    b = [x / sum(raw_b) for x in raw_b]
    cost = [rng.uniform(0.0, 3.0) for _ in range(m * n)]

    t_len, s_len, gamma = 5, 4, 0.5
    init = [rng.uniform(-1.0, 1.0) for _ in range(s_len)]
    trans = [[rng.uniform(-1.0, 1.0) for _ in range(s_len)] for _ in range(s_len)]
    emit = [[rng.uniform(-1.0, 1.0) for _ in range(s_len)] for _ in range(t_len)]
    v_ref = _soft_viterbi_ref(init, trans, emit, gamma)

    res = _run_node_wasm(
        wasm_path,
        {
            "m": m,
            "n": n,
            "a": a,
            "b": b,
            "cost": cost,
            "costShifted": [c + 1e5 for c in cost],
            "t": t_len,
            "s": s_len,
            "gamma": gamma,
            "init": init,
            "trans": [x for row in trans for x in row],
            "emit": [x for row in emit for x in row],
        },
        """
        const { m, n, t, s, gamma } = input;
        ex.xl_wasm_reset();
        const pc = ex.xl_wasm_alloc(m * n * 8);
        const pcs = ex.xl_wasm_alloc(m * n * 8);
        const pa = ex.xl_wasm_alloc(m * 8);
        const pb = ex.xl_wasm_alloc(n * 8);
        const pu = ex.xl_wasm_alloc(m * 8);
        const pv = ex.xl_wasm_alloc(n * 8);
        const pp = ex.xl_wasm_alloc(m * n * 8);
        const pps = ex.xl_wasm_alloc(m * n * 8);
        writeF64(pc, input.cost);
        writeF64(pcs, input.costShifted);
        writeF64(pa, input.a);
        writeF64(pb, input.b);
        const otCost = ex.xl_sinkhorn_ot_f64(pc, pa, pb, pu, pv, pp, 0.1, 250n, m, n);
        const otCostS = ex.xl_sinkhorn_ot_f64(pcs, pa, pb, pu, pv, pps, 0.1, 250n, m, n);
        const plan = readF64(pp, m * n);
        const planS = readF64(pps, m * n);

        const pi = ex.xl_wasm_alloc(s * 8);
        const ptr = ex.xl_wasm_alloc(s * s * 8);
        const pem = ex.xl_wasm_alloc(t * s * 8);
        const pal = ex.xl_wasm_alloc(t * s * 8);
        const pbe = ex.xl_wasm_alloc(t * s * 8);
        const pde = ex.xl_wasm_alloc(t * s * 8);
        const pdt = ex.xl_wasm_alloc(s * s * 8);
        writeF64(pi, input.init);
        writeF64(ptr, input.trans);
        writeF64(pem, input.emit);
        const vFwd = ex.xl_soft_viterbi_fwd_f64(pi, ptr, pem, pal, gamma, t, s);
        const vBwd = ex.xl_soft_viterbi_bwd_f64(ptr, pem, pal, pbe, pde, pdt, gamma, t, s);
        const dEmit = readF64(pde, t * s);
        const dTrans = readF64(pdt, s * s);
        console.log(JSON.stringify({ otCost, otCostS, plan, planS, vFwd, vBwd, dEmit, dTrans }));
        """,
    )
    row_l1 = sum(abs(sum(res["plan"][i * n + j] for j in range(n)) - a[i]) for i in range(m))
    col_l1 = sum(abs(sum(res["plan"][i * n + j] for i in range(m)) - b[j]) for j in range(n))
    assert row_l1 < 1e-6 and col_l1 < 1e-6
    assert max(abs(x - y) for x, y in zip(res["plan"], res["planS"])) < 1e-10
    assert abs((res["otCostS"] - res["otCost"]) - 1e5) < 1e-6
    assert abs(res["vFwd"] - v_ref) < 1e-12
    assert abs(res["vBwd"] - v_ref) < 1e-12
    for step in range(t_len):
        assert abs(sum(res["dEmit"][step * s_len + j] for j in range(s_len)) - 1.0) < 1e-12
    assert abs(sum(res["dTrans"]) - (t_len - 1)) < 1e-12


def test_b243_ternary_dot_and_gorilla_codec_c99(built_modules: dict) -> None:
    lib, _, _, _ = built_modules["gorilla"]
    lib.xl_b243_ternary_dot_f32.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.xl_b243_ternary_dot_f32.restype = ctypes.c_float
    lib.xl_gorilla_xor_encode_u32.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.xl_gorilla_xor_encode_u32.restype = ctypes.c_int64
    lib.xl_gorilla_xor_decode_u32.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.xl_gorilla_xor_decode_u32.restype = ctypes.c_int64

    # Test every single base-243 byte value 0..242 plus non-multiple-of-5 lengths.
    rng = random.Random(2906)
    all_bytes = list(range(243))
    x_all = [rng.uniform(-3.0, 3.0) for _ in range(len(all_bytes) * 5)]
    got_all = lib.xl_b243_ternary_dot_f32(
        (ctypes.c_uint8 * len(all_bytes))(*all_bytes),
        (ctypes.c_float * len(x_all))(*x_all),
        len(all_bytes),
        len(x_all),
    )
    ref_all = 0.0
    for bi, bv in enumerate(all_bytes):
        for k in range(5):
            ref_all += float(_b243_unpack(bv, k)) * float(ctypes.c_float(x_all[bi * 5 + k]).value)
    assert math.isclose(got_all, ref_all, rel_tol=1e-5, abs_tol=1e-4)

    for n in (0, 1, 2, 3, 4, 7, 13, 251, 1003):
        n_bytes = (n + 4) // 5
        packed = [rng.randrange(0, 243) for _ in range(n_bytes)]
        xs = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        got = lib.xl_b243_ternary_dot_f32(
            (ctypes.c_uint8 * max(1, n_bytes))(*packed) if n_bytes else (ctypes.c_uint8 * 1)(0),
            (ctypes.c_float * max(1, n))(*xs) if n else (ctypes.c_float * 1)(0.0),
            n_bytes,
            n,
        )
        ref = 0.0
        for i in range(n):
            ref += float(_b243_unpack(packed[i // 5], i % 5)) * float(ctypes.c_float(xs[i]).value)
        assert math.isclose(got, ref, rel_tol=1e-5, abs_tol=1e-4), f"b243 mismatch n={n}"

    # Gorilla XOR codec bit-exact roundtrip including -0.0, subnormals, inf, NaN payloads.
    def f32_bits(v: float) -> int:
        return struct.unpack("<I", struct.pack("<f", v))[0]

    special_words = [
        f32_bits(0.0),          # +0.0
        f32_bits(-0.0),         # -0.0 (0x80000000)
        0x00000001,             # smallest positive subnormal
        0x007FFFFF,             # largest positive subnormal
        0x80000001,             # negative subnormal
        0x7F800000,             # +inf
        0xFF800000,             # -inf
        0x7FC01234,             # quiet NaN payload A
        0xFFC0DEAD,             # negative quiet NaN payload B
        0x7F800001,             # signaling NaN payload C
        0xFF80ABCD,             # negative signaling NaN payload D
        0x7FFFFFFF,
        0xFFFFFFFF,
        0x00000000,
        0xFFFFFFFF,             # full 32-bit xor (lead=0, trail=0, sig=32)
        f32_bits(1.5),
        f32_bits(1.5),          # zero xor tag `0`
        f32_bits(-0.0),         # repeated -0.0
        0x7FC01234,             # repeated NaN payload
    ]

    def roundtrip(words: list[int]) -> tuple[int, list[int], list[int]]:
        n = len(words)
        cap = max(4, (32 + 48 * n + 31) // 32)
        enc = (ctypes.c_uint32 * cap)()
        in_arr = (ctypes.c_uint32 * max(1, n))(*words) if n else (ctypes.c_uint32 * 1)(0)
        bits = lib.xl_gorilla_xor_encode_u32(in_arr, n, enc, cap)
        assert bits >= 0
        dec = (ctypes.c_uint32 * max(1, n))()
        dec_n = lib.xl_gorilla_xor_decode_u32(enc, cap, bits, dec, n)
        assert dec_n == n
        return bits, list(enc), list(dec)[:n]

    _, _, dec_special = roundtrip(special_words)
    assert dec_special == special_words

    # Constant stream achieves massive compression: exactly 32 + (n - 1) bits.
    const_stream = [f32_bits(3.1415926)] * 1024
    bits_const, _, dec_const = roundtrip(const_stream)
    assert dec_const == const_stream
    assert bits_const == 32 + 1023

    # Smooth float stream compresses strictly below raw 32 * n bits.
    smooth_stream = [f32_bits(100.0 + 0.001 * i) for i in range(256)]
    bits_smooth, _, dec_smooth = roundtrip(smooth_stream)
    assert dec_smooth == smooth_stream
    assert bits_smooth < 32 * len(smooth_stream)

    # Random stream exercising window reuse and reset paths + edge lengths.
    rand_stream = [rng.getrandbits(32) for _ in range(513)]
    _, _, dec_rand = roundtrip(rand_stream)
    assert dec_rand == rand_stream

    assert roundtrip([])[0] == 0
    assert roundtrip([0xDEADBEEF])[2] == [0xDEADBEEF]

    # Truncation / insufficient capacity guards must return -1.
    tiny = (ctypes.c_uint32 * 1)()
    assert lib.xl_gorilla_xor_encode_u32(
        (ctypes.c_uint32 * 2)(0, 0xFFFFFFFF), 2, tiny, 1
    ) == -1
    assert lib.xl_gorilla_xor_decode_u32(
        (ctypes.c_uint32 * 1)(0), 1, 31, (ctypes.c_uint32 * 1)(), 1
    ) == -1
    enc_ok = (ctypes.c_uint32 * 4)()
    bits_ok = lib.xl_gorilla_xor_encode_u32((ctypes.c_uint32 * 2)(0x12345678, 0x9ABCDEF0), 2, enc_ok, 4)
    assert lib.xl_gorilla_xor_decode_u32(enc_ok, 4, bits_ok - 1, (ctypes.c_uint32 * 2)(), 2) == -1


def test_gorilla_wasm32_parity(built_modules: dict) -> None:
    _, wasm_path, _, _ = built_modules["gorilla"]
    packed = [0, 121, 242, 40, 200]
    xs = [float(i + 1) * 0.25 for i in range(23)]
    ref_dot = sum(float(_b243_unpack(packed[i // 5], i % 5)) * xs[i] for i in range(23))

    words = [
        0x00000000,
        0x80000000,  # -0.0
        0x00000001,  # subnormal
        0x7FC01234,  # qNaN payload
        0x7F800001,  # sNaN payload
        0xFFC0DEAD,  # neg qNaN payload
        0xFFC0DEAD,
        0x3F800000,
        0x3F800001,
        0x3F800003,
        0xFFFFFFFF,
    ]
    cap = 16
    res = _run_node_wasm(
        wasm_path,
        {"packed": packed, "xs": xs, "words": words, "cap": cap},
        """
        const { packed, xs, words, cap } = input;
        ex.xl_wasm_reset();
        const pp = ex.xl_wasm_alloc(packed.length);
        const px = ex.xl_wasm_alloc(xs.length * 4);
        writeU8(pp, packed);
        writeF32(px, xs);
        const dot = ex.xl_b243_ternary_dot_f32(pp, px, packed.length, xs.length);

        const pw = ex.xl_wasm_alloc(words.length * 4);
        const pe = ex.xl_wasm_alloc(cap * 4);
        const pd = ex.xl_wasm_alloc(words.length * 4);
        writeU32(pw, words);
        const bits = ex.xl_gorilla_xor_encode_u32(pw, words.length, pe, cap);
        const decN = ex.xl_gorilla_xor_decode_u32(pe, cap, bits, pd, words.length);
        const decoded = readU32(pd, words.length);
        console.log(JSON.stringify({ dot, bits: bits.toString(), decN: decN.toString(), decoded }));
        """,
    )
    assert math.isclose(res["dot"], ref_dot, rel_tol=1e-5, abs_tol=1e-4)
    assert int(res["decN"]) == len(words)
    assert int(res["bits"]) > 0
    assert res["decoded"] == words
