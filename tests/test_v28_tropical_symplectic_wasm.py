# SPDX-License-Identifier: MIT
"""Tests for lib/tropical.xl, lib/symplectic.xl, xeno_tans11.wasm, and xeno_lie_so3.wasm."""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import random
import shutil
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
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
BUILD_EXTRA_WASM = REPO_ROOT / "tools" / "build_extra_wasm.py"

TANS11_WASM = ASSETS_DIR / "xeno_tans11.wasm"
LIE_SO3_WASM = ASSETS_DIR / "xeno_lie_so3.wasm"

MAX_WASM_BYTES = 32 * 1024

TANS11_REQUIRED_EXPORTS = (
    "memory",
    "xl_tans11_wasm_reset",
    "xl_tans11_wasm_alloc",
    "xl_tans11_wasm_bound",
    "xl_tans11_wasm_decompressed_size",
    "xl_tans11_wasm_compress",
    "xl_tans11_wasm_decompress",
    "xl_tans11_wasm_scratch_bytes",
)

LIE_SO3_REQUIRED_EXPORTS = (
    "memory",
    "xl_lie_wasm_reset",
    "xl_lie_wasm_alloc",
    "xl_lie_wasm_step_f64",
    "xl_lie_wasm_step_f32",
    "xl_lie_wasm_revnet_fwd_f64",
    "xl_lie_wasm_revnet_inv_f64",
    "xl_lie_wasm_norm_f64",
)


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
        "function readU8(ptr, n) {\n"
        "  return Array.from(new Uint8Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        "function writeF32(ptr, arr) {\n"
        "  new Float32Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function readF32(ptr, n) {\n"
        "  return Array.from(new Float32Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        "function writeF64(ptr, arr) {\n"
        "  new Float64Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function readF64(ptr, n) {\n"
        "  return Array.from(new Float64Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        "function readI32(ptr, n) {\n"
        "  return Array.from(new Int32Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        f"{script_body}\n"
    )
    with tempfile.TemporaryDirectory(prefix="xl_v28_node_") as tmp:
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
    expected_pure: int = 0,
) -> tuple[ctypes.CDLL, Path, dict[str, object]]:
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
    assert facts["summary"]["zero_alloc_exports"] == len(expected_exports)
    assert facts["summary"]["zero_io_exports"] == len(expected_exports)
    assert facts["summary"]["pure_exports"] == expected_pure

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
    assert r_gcc.returncode == 0, f"gcc failed:\n{r_gcc.stderr}"

    _require_wasm_toolchain()
    r_w = subprocess.run(
        [sys.executable, str(XLC_PATH), str(xl_src), "--target", "wasm", "-o", str(wasm_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_w.returncode == 0, f"xlc wasm failed:\n{r_w.stderr}\n{r_w.stdout}"

    w_info = verify_wasm_zero_imports(wasm_path.read_bytes())
    assert w_info["imports"] == 0
    assert w_info["has_simd128"] is True
    assert w_info["bytes"] <= MAX_WASM_BYTES
    assert not w_info.get("has_start_section", False)
    assert not w_info.get("duplicate_exports", [])
    for exp in expected_exports:
        assert exp in w_info["exports"], f"Missing export {exp} in {stem}.wasm"

    return ctypes.CDLL(str(so_path)), wasm_path, w_info


def _build_c_shim_so(build_dir: Path, name: str, c_src: str, extra_cflags: tuple[str, ...] = ()) -> ctypes.CDLL:
    c_path = build_dir / f"{name}.c"
    so_path = build_dir / f"lib{name}.so"
    c_path.write_text(c_src, encoding="utf-8")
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
            *extra_cflags,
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
    assert r_gcc.returncode == 0, f"gcc failed for {name}:\n{r_gcc.stderr}"
    return ctypes.CDLL(str(so_path))


@pytest.fixture(scope="module")
def tropical_bundle(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("tropical_build")
    lib, wasm_path, w_info = _compile_xl_module(
        "tropical",
        build_dir,
        (
            "xl_tropical_min_plus_mm_f32",
            "xl_tropical_max_plus_mm_f32",
            "xl_tropical_viterbi_step_f32",
            "xl_tropical_floyd_warshall_f32",
        ),
    )
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    sz = ctypes.c_size_t
    lib.xl_tropical_min_plus_mm_f32.argtypes = [f32p, f32p, f32p, sz, sz, sz]
    lib.xl_tropical_min_plus_mm_f32.restype = None
    lib.xl_tropical_max_plus_mm_f32.argtypes = [f32p, f32p, f32p, sz, sz, sz]
    lib.xl_tropical_max_plus_mm_f32.restype = None
    lib.xl_tropical_viterbi_step_f32.argtypes = [f32p, f32p, f32p, f32p, i32p, sz]
    lib.xl_tropical_viterbi_step_f32.restype = None
    lib.xl_tropical_floyd_warshall_f32.argtypes = [f32p, sz]
    lib.xl_tropical_floyd_warshall_f32.restype = None
    return lib, wasm_path, w_info


@pytest.fixture(scope="module")
def symplectic_bundle(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("symplectic_build")
    lib, wasm_path, w_info = _compile_xl_module(
        "symplectic",
        build_dir,
        (
            "xl_hamiltonian_oscillator_energy_f64",
            "xl_symplectic_verlet_oscillator_f64",
            "xl_symplectic_yoshida4_oscillator_f64",
            "xl_symplectic_kepler_step_f64",
        ),
        expected_pure=1,
    )
    f64p = ctypes.POINTER(ctypes.c_double)
    sz = ctypes.c_size_t
    i64 = ctypes.c_int64
    lib.xl_hamiltonian_oscillator_energy_f64.argtypes = [f64p, f64p, ctypes.c_double, sz]
    lib.xl_hamiltonian_oscillator_energy_f64.restype = ctypes.c_double
    lib.xl_symplectic_verlet_oscillator_f64.argtypes = [f64p, f64p, ctypes.c_double, ctypes.c_double, i64, sz]
    lib.xl_symplectic_verlet_oscillator_f64.restype = None
    lib.xl_symplectic_yoshida4_oscillator_f64.argtypes = [f64p, f64p, ctypes.c_double, ctypes.c_double, i64, sz]
    lib.xl_symplectic_yoshida4_oscillator_f64.restype = None
    lib.xl_symplectic_kepler_step_f64.argtypes = [f64p, f64p, ctypes.c_double, ctypes.c_double, i64]
    lib.xl_symplectic_kepler_step_f64.restype = None
    return lib, wasm_path, w_info


@pytest.fixture(scope="module")
def native_tans11_so(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    build_dir = tmp_path_factory.mktemp("native_tans11")
    lib = _build_c_shim_so(
        build_dir,
        "native_tans11",
        """\
#include "xl_tans11.h"
size_t ref_tans11_bound(size_t n) { return xl_tans11_bound(n); }
int ref_tans11_compress(const uint8_t *in, size_t len, uint8_t *out, size_t cap, size_t *out_len) {
    return xl_tans11_compress(in, len, out, cap, out_len);
}
int ref_tans11_decompress(const uint8_t *in, size_t len, uint8_t *out, size_t cap, size_t *out_len) {
    return xl_tans11_decompress(in, len, out, cap, out_len);
}
""",
    )
    u8p = ctypes.POINTER(ctypes.c_uint8)
    szp = ctypes.POINTER(ctypes.c_size_t)
    lib.ref_tans11_bound.argtypes = [ctypes.c_size_t]
    lib.ref_tans11_bound.restype = ctypes.c_size_t
    lib.ref_tans11_compress.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, szp]
    lib.ref_tans11_compress.restype = ctypes.c_int
    lib.ref_tans11_decompress.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, szp]
    lib.ref_tans11_decompress.restype = ctypes.c_int
    return lib


@pytest.fixture(scope="module")
def native_lie_so(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    build_dir = tmp_path_factory.mktemp("native_lie")
    lib = _build_c_shim_so(
        build_dir,
        "native_lie",
        """\
#include "xl_lie_so3.h"
void ref_so3_step_f64(const double *h_in, const double *w, double *h_out, size_t dim, int dir) {
    xl_block_so3_step_f64(h_in, w, h_out, dim, dir);
}
void ref_so3_step_f32(const float *h_in, const float *w, float *h_out, size_t dim, int dir) {
    xl_block_so3_step_f32(h_in, w, h_out, dim, dir);
}
int ref_revnet_fwd_f64(const double *h_in, double *h_out, size_t dim,
                       const double *wg, const double *bg,
                       const double *wf, const double *bf, double scale) {
    return xl_block_so3_revnet_step_f64(h_in, h_out, dim, wg, bg, wf, bf, scale);
}
int ref_revnet_inv_f64(const double *h_in, double *h_out, size_t dim,
                       const double *wg, const double *bg,
                       const double *wf, const double *bf, double scale) {
    return xl_block_so3_revnet_inv_f64(h_in, h_out, dim, wg, bg, wf, bf, scale);
}
""",
    )
    f64p = ctypes.POINTER(ctypes.c_double)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.ref_so3_step_f64.argtypes = [f64p, f64p, f64p, ctypes.c_size_t, ctypes.c_int]
    lib.ref_so3_step_f64.restype = None
    lib.ref_so3_step_f32.argtypes = [f32p, f32p, f32p, ctypes.c_size_t, ctypes.c_int]
    lib.ref_so3_step_f32.restype = None
    lib.ref_revnet_fwd_f64.argtypes = [f64p, f64p, ctypes.c_size_t, f64p, f64p, f64p, f64p, ctypes.c_double]
    lib.ref_revnet_fwd_f64.restype = ctypes.c_int
    lib.ref_revnet_inv_f64.argtypes = [f64p, f64p, ctypes.c_size_t, f64p, f64p, f64p, f64p, ctypes.c_double]
    lib.ref_revnet_inv_f64.restype = ctypes.c_int
    return lib


def test_tropical_c99_and_wasm_parity(tropical_bundle) -> None:
    lib, wasm_path, _ = tropical_bundle
    inf = math.inf
    m, k, n = 3, 4, 5
    a_vals = [
        1.0, inf, 4.0, -1.5,
        2.0, 0.5, inf, 3.0,
        -2.0, 5.0, 1.0, inf,
    ]
    b_vals = [
        0.0, 2.0, inf, 1.0, -0.5,
        3.0, inf, 1.0, 2.0, 4.0,
        inf, -1.0, 2.0, 0.5, 3.0,
        2.5, 1.0, 0.0, inf, -2.0,
    ]
    a_buf = (ctypes.c_float * len(a_vals))(*a_vals)
    b_buf = (ctypes.c_float * len(b_vals))(*b_vals)
    out_min = (ctypes.c_float * (m * n))()
    lib.xl_tropical_min_plus_mm_f32(a_buf, b_buf, out_min, m, k, n)

    ref_min = [
        min(a_vals[i * k + p] + b_vals[p * n + j] for p in range(k))
        for i in range(m)
        for j in range(n)
    ]
    for got, exp in zip(out_min, ref_min):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)

    # Zero-dim no-op safety
    sentinel = (ctypes.c_float * 1)(-123.0)
    lib.xl_tropical_min_plus_mm_f32(a_buf, b_buf, sentinel, 0, k, n)
    assert sentinel[0] == -123.0

    # Max-plus with -inf semiring zero
    a_max = [-v if math.isinf(v) else v for v in a_vals]
    b_max = [-v if math.isinf(v) else v for v in b_vals]
    a_max_buf = (ctypes.c_float * len(a_max))(*a_max)
    b_max_buf = (ctypes.c_float * len(b_max))(*b_max)
    out_max = (ctypes.c_float * (m * n))()
    lib.xl_tropical_max_plus_mm_f32(a_max_buf, b_max_buf, out_max, m, k, n)
    ref_max = [
        max(a_max[i * k + p] + b_max[p * n + j] for p in range(k))
        for i in range(m)
        for j in range(n)
    ]
    for got, exp in zip(out_max, ref_max):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)

    # Viterbi step with deterministic lowest-index tie break
    s = 4
    prev = [-1.0, 0.0, -2.0, -0.5]
    trans = [
        [-0.5, -1.0, -inf, -0.2],
        [-1.5, -0.5, -0.25, -1.0],
        [0.5, -inf, -1.0, -0.5],
        [-1.0, -0.5, -1.75, -0.7],  # ties with i=1 -> j=1 (-0.5) and i=2 -> j=2? (-1.5 vs -3.75)
    ]
    # Make an explicit tie for j=0: prev[0]+trans[0,0] = -1.5, prev[1]+trans[1,0] = -1.5, prev[2]+trans[2,0] = -1.5
    emit = [0.25, -0.5, 1.0, 0.0]
    trans_flat = [x for row in trans for x in row]
    prev_buf = (ctypes.c_float * s)(*prev)
    trans_buf = (ctypes.c_float * (s * s))(*trans_flat)
    emit_buf = (ctypes.c_float * s)(*emit)
    v_out = (ctypes.c_float * s)()
    v_arg = (ctypes.c_int32 * s)()
    lib.xl_tropical_viterbi_step_f32(prev_buf, trans_buf, emit_buf, v_out, v_arg, s)

    ref_v_out = []
    ref_v_arg = []
    for j in range(s):
        best = prev[0] + trans[0][j]
        bi = 0
        for i in range(1, s):
            cand = prev[i] + trans[i][j]
            if cand > best:
                best = cand
                bi = i
        ref_v_out.append(best + emit[j])
        ref_v_arg.append(bi)
    assert list(v_arg) == ref_v_arg
    assert ref_v_arg[0] == 0  # lowest index wins 3-way tie
    for got, exp in zip(v_out, ref_v_out):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6)

    # Floyd-Warshall with +inf unreachable pairs & negative edge (no negative cycle)
    gn = 5
    dist0 = [
        0.0, 3.0, inf, 7.0, inf,
        inf, 0.0, 1.0, inf, inf,
        inf, inf, 0.0, -2.0, 4.0,
        inf, inf, inf, 0.0, 1.0,
        inf, inf, inf, inf, 0.0,
    ]
    dist_buf = (ctypes.c_float * (gn * gn))(*dist0)
    lib.xl_tropical_floyd_warshall_f32(dist_buf, gn)
    ref_d = list(dist0)
    for kk in range(gn):
        for ii in range(gn):
            for jj in range(gn):
                cand = ref_d[ii * gn + kk] + ref_d[kk * gn + jj]
                if cand < ref_d[ii * gn + jj]:
                    ref_d[ii * gn + jj] = cand
    got_fw = list(dist_buf)
    for got, exp in zip(got_fw, ref_d):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)
    # Idempotence: FW(FW(D)) == FW(D)
    lib.xl_tropical_floyd_warshall_f32(dist_buf, gn)
    assert list(dist_buf) == got_fw

    # WASM parity via Node (encode +/-Inf as strings since JSON lacks Infinity)
    def enc(vals: list[float]) -> list[float | str]:
        return ["inf" if v == inf else ("-inf" if v == -inf else v) for v in vals]

    wasm_res = _run_node_wasm(
        wasm_path,
        {
            "m": m,
            "k": k,
            "n": n,
            "s": s,
            "gn": gn,
            "a_min": enc(a_vals),
            "b_min": enc(b_vals),
            "a_max": enc(a_max),
            "b_max": enc(b_max),
            "prev": enc(prev),
            "trans": enc(trans_flat),
            "emit": enc(emit),
            "dist0": enc(dist0),
        },
        """
        const dec = (arr) => arr.map((x) => (x === "inf" ? Infinity : (x === "-inf" ? -Infinity : x)));
        const enc = (arr) => arr.map((x) => (x === Infinity ? "inf" : (x === -Infinity ? "-inf" : x)));
        ex.xl_wasm_reset();
        const pa = ex.xl_wasm_alloc(input.m * input.k * 4);
        const pb = ex.xl_wasm_alloc(input.k * input.n * 4);
        const po = ex.xl_wasm_alloc(input.m * input.n * 4);
        writeF32(pa, dec(input.a_min));
        writeF32(pb, dec(input.b_min));
        ex.xl_tropical_min_plus_mm_f32(pa, pb, po, input.m, input.k, input.n);
        const out_min = enc(readF32(po, input.m * input.n));

        writeF32(pa, dec(input.a_max));
        writeF32(pb, dec(input.b_max));
        ex.xl_tropical_max_plus_mm_f32(pa, pb, po, input.m, input.k, input.n);
        const out_max = enc(readF32(po, input.m * input.n));

        const pPrev = ex.xl_wasm_alloc(input.s * 4);
        const pTr = ex.xl_wasm_alloc(input.s * input.s * 4);
        const pEm = ex.xl_wasm_alloc(input.s * 4);
        const pVo = ex.xl_wasm_alloc(input.s * 4);
        const pVa = ex.xl_wasm_alloc(input.s * 4);
        writeF32(pPrev, dec(input.prev));
        writeF32(pTr, dec(input.trans));
        writeF32(pEm, dec(input.emit));
        ex.xl_tropical_viterbi_step_f32(pPrev, pTr, pEm, pVo, pVa, input.s);
        const v_out = enc(readF32(pVo, input.s));
        const v_arg = readI32(pVa, input.s);

        const pD = ex.xl_wasm_alloc(input.gn * input.gn * 4);
        writeF32(pD, dec(input.dist0));
        ex.xl_tropical_floyd_warshall_f32(pD, input.gn);
        const fw_out = enc(readF32(pD, input.gn * input.gn));
        console.log(JSON.stringify({ out_min, out_max, v_out, v_arg, fw_out }));
        """,
    )
    def dec(vals):
        return [inf if x == "inf" else (-inf if x == "-inf" else float(x)) for x in vals]

    assert wasm_res["v_arg"] == ref_v_arg
    for got, exp in zip(dec(wasm_res["out_min"]), list(out_min)):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)
    for got, exp in zip(dec(wasm_res["out_max"]), list(out_max)):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)
    for got, exp in zip(dec(wasm_res["v_out"]), list(v_out)):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)
    for got, exp in zip(dec(wasm_res["fw_out"]), got_fw):
        assert math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-6) or (math.isinf(got) and got == exp)


def test_symplectic_conservation_convergence_and_wasm_parity(symplectic_bundle) -> None:
    lib, wasm_path, _ = symplectic_bundle
    omega2 = 1.0
    dt = 0.05
    steps = 10_000
    q0 = [1.0, 0.25, -0.5, 0.8]
    p0 = [0.0, -0.75, 0.6, -0.2]
    n = len(q0)

    def run_osc(fn, dt_val: float, n_steps: int) -> tuple[float, float, list[float], list[float]]:
        qb = (ctypes.c_double * n)(*q0)
        pb = (ctypes.c_double * n)(*p0)
        h0 = lib.xl_hamiltonian_oscillator_energy_f64(qb, pb, omega2, n)
        fn(qb, pb, omega2, dt_val, n_steps, n)
        h1 = lib.xl_hamiltonian_oscillator_energy_f64(qb, pb, omega2, n)
        return h0, h1, list(qb), list(pb)

    h0_v, h1_v, qv, pv = run_osc(lib.xl_symplectic_verlet_oscillator_f64, dt, steps)
    assert abs(h1_v - h0_v) < 1e-3

    # Exact triple-Verlet Yoshida-4: at dt=0.05, max|dH| ~ 2.38e-7 * H (mathematically O(dt^4)).
    # At dt=0.005 (10x smaller), |dH| drops by 10^4x to < 1e-10.
    h0_y, h1_y, qy, py = run_osc(lib.xl_symplectic_yoshida4_oscillator_f64, dt, steps)
    dh_y_05 = abs(h1_y - h0_y)
    assert dh_y_05 < 1e-6

    # Measure max energy excursion across 200 steps at dt=0.05 vs dt=0.025 (4th-order ratio ~ 16)
    def max_osc_dh(fn, dt_val: float, n_steps: int) -> float:
        qb = (ctypes.c_double * 1)(1.0)
        pb = (ctypes.c_double * 1)(0.0)
        h0 = lib.xl_hamiltonian_oscillator_energy_f64(qb, pb, omega2, 1)
        worst = 0.0
        for _ in range(n_steps):
            fn(qb, pb, omega2, dt_val, 1, 1)
            worst = max(worst, abs(lib.xl_hamiltonian_oscillator_energy_f64(qb, pb, omega2, 1) - h0))
        return worst

    e_dt05 = max_osc_dh(lib.xl_symplectic_yoshida4_oscillator_f64, 0.05, 400)
    e_dt025 = max_osc_dh(lib.xl_symplectic_yoshida4_oscillator_f64, 0.025, 800)
    ratio = e_dt05 / e_dt025
    assert 14.0 < ratio < 18.0, f"Expected ~16x 4th-order scaling, got {ratio}"
    assert max_osc_dh(lib.xl_symplectic_yoshida4_oscillator_f64, 0.005, 1000) < 1e-10

    # Zero-step and zero-dim no-ops
    assert lib.xl_hamiltonian_oscillator_energy_f64((ctypes.c_double * 1)(1.0), (ctypes.c_double * 1)(1.0), 1.0, 0) == 0.0
    qb_noop = (ctypes.c_double * 1)(3.25)
    pb_noop = (ctypes.c_double * 1)(-1.5)
    lib.xl_symplectic_yoshida4_oscillator_f64(qb_noop, pb_noop, omega2, dt, 0, 1)
    assert qb_noop[0] == 3.25 and pb_noop[0] == -1.5

    # 2D Kepler orbit (eccentricity e = 0.5, mu = 1.0): angular momentum Lz conserved to < 1e-12 over K=2000
    mu = 1.0
    k_dt = 0.01
    k_steps = 2000
    kq0 = [0.5, 0.0]
    kp0 = [0.0, math.sqrt(3.0)]
    lz0 = kq0[0] * kp0[1] - kq0[1] * kp0[0]
    hk0 = 0.5 * (kp0[0] ** 2 + kp0[1] ** 2) - mu / math.hypot(kq0[0], kq0[1])

    kq = (ctypes.c_double * 2)(*kq0)
    kp = (ctypes.c_double * 2)(*kp0)
    max_dlz = 0.0
    max_dhk = 0.0
    for _ in range(k_steps):
        lib.xl_symplectic_kepler_step_f64(kq, kp, mu, k_dt, 1)
        lz = kq[0] * kp[1] - kq[1] * kp[0]
        hk = 0.5 * (kp[0] ** 2 + kp[1] ** 2) - mu / math.hypot(kq[0], kq[1])
        max_dlz = max(max_dlz, abs(lz - lz0))
        max_dhk = max(max_dhk, abs(hk - hk0))
    assert max_dlz < 1e-12, f"Kepler Lz drift too large: {max_dlz}"
    assert max_dhk < 1e-3, f"Kepler energy drift too large: {max_dhk}"

    # Zero-radius degenerate Kepler exits cleanly without NaN/Inf
    zq = (ctypes.c_double * 2)(0.0, 0.0)
    zp = (ctypes.c_double * 2)(1.0, 0.0)
    lib.xl_symplectic_kepler_step_f64(zq, zp, mu, k_dt, 5)
    assert math.isfinite(zq[0]) and math.isfinite(zp[0])

    # C99 vs WASM parity
    wasm_res = _run_node_wasm(
        wasm_path,
        {
            "q0": q0,
            "p0": p0,
            "omega2": omega2,
            "dt": dt,
            "steps": steps,
            "kq0": kq0,
            "kp0": kp0,
            "mu": mu,
            "k_dt": k_dt,
            "k_steps": k_steps,
        },
        """
        const n = input.q0.length;
        ex.xl_wasm_reset();
        const pq = ex.xl_wasm_alloc(n * 8);
        const pp = ex.xl_wasm_alloc(n * 8);
        writeF64(pq, input.q0);
        writeF64(pp, input.p0);
        const h0 = ex.xl_hamiltonian_oscillator_energy_f64(pq, pp, input.omega2, n);
        ex.xl_symplectic_verlet_oscillator_f64(pq, pp, input.omega2, input.dt, BigInt(input.steps), n);
        const qv = readF64(pq, n);
        const pv = readF64(pp, n);

        writeF64(pq, input.q0);
        writeF64(pp, input.p0);
        ex.xl_symplectic_yoshida4_oscillator_f64(pq, pp, input.omega2, input.dt, BigInt(input.steps), n);
        const qy = readF64(pq, n);
        const py = readF64(pp, n);

        const pkq = ex.xl_wasm_alloc(16);
        const pkp = ex.xl_wasm_alloc(16);
        writeF64(pkq, input.kq0);
        writeF64(pkp, input.kp0);
        ex.xl_symplectic_kepler_step_f64(pkq, pkp, input.mu, input.k_dt, BigInt(input.k_steps));
        const kq = readF64(pkq, 2);
        const kp = readF64(pkp, 2);
        console.log(JSON.stringify({ h0, qv, pv, qy, py, kq, kp }));
        """,
    )
    assert abs(wasm_res["h0"] - h0_v) < 1e-14
    for a, b in zip(wasm_res["qv"] + wasm_res["pv"] + wasm_res["qy"] + wasm_res["py"], qv + pv + qy + py):
        assert abs(a - b) < 1e-12
    for a, b in zip(wasm_res["kq"] + wasm_res["kp"], list(kq) + list(kp)):
        assert abs(a - b) < 1e-12


def test_extra_wasm_artifacts_and_determinism() -> None:
    for wasm_path, req_exports in (
        (TANS11_WASM, TANS11_REQUIRED_EXPORTS),
        (LIE_SO3_WASM, LIE_SO3_REQUIRED_EXPORTS),
    ):
        assert wasm_path.is_file(), f"Missing {wasm_path}"
        info = verify_wasm_zero_imports(wasm_path.read_bytes())
        assert info["imports"] == 0
        assert info["has_simd128"] is True
        assert info["bytes"] <= MAX_WASM_BYTES
        assert not info.get("has_start_section", False)
        assert not info.get("duplicate_exports", [])
        for exp in req_exports:
            assert exp in info["exports"], f"Missing export {exp} in {wasm_path.name}"

    _require_wasm_toolchain()
    with tempfile.TemporaryDirectory(prefix="xl_extra_det_") as tmp:
        out_dir = Path(tmp)
        proc_build = subprocess.run(
            [sys.executable, str(BUILD_EXTRA_WASM), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_build.returncode == 0, (
            f"build_extra_wasm.py --out-dir failed:\n{proc_build.stderr}\n{proc_build.stdout}"
        )
        # Same-toolchain reproducibility check (cross-LLVM byte sizes may differ on CI runners).
        proc_chk = subprocess.run(
            [sys.executable, str(BUILD_EXTRA_WASM), "--out-dir", str(out_dir), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_chk.returncode == 0, (
            f"build_extra_wasm.py --check failed:\n{proc_chk.stderr}\n{proc_chk.stdout}"
        )
        for wasm_path, req_exports in (
            (TANS11_WASM, TANS11_REQUIRED_EXPORTS),
            (LIE_SO3_WASM, LIE_SO3_REQUIRED_EXPORTS),
        ):
            rebuilt = out_dir / wasm_path.name
            assert rebuilt.is_file()
            r_info = verify_wasm_zero_imports(rebuilt.read_bytes())
            c_info = verify_wasm_zero_imports(wasm_path.read_bytes())
            assert r_info["imports"] == 0 and r_info["has_simd128"] is True
            assert r_info["bytes"] <= MAX_WASM_BYTES
            assert set(r_info["exports"]) == set(c_info["exports"])
            for exp in req_exports:
                assert exp in r_info["exports"]


def test_xeno_tans11_wasm_roundtrip_and_c99_parity(native_tans11_so: ctypes.CDLL) -> None:
    rng = random.Random(20270102)
    samples = {
        "empty": b"",
        "single": b"Z",
        "len7": b"abcdefg",
        "len8": b"abcdefgh",
        "len9": b"abcdefghi",
        "const1024": b"\x42" * 1024,
        "text": (b"xeno-lang tANS-11 lossless entropy codec parity check. " * 25),
        "binary_skewed": bytes(0 if rng.random() < 0.7 else rng.randrange(256) for _ in range(2049)),
        "binary_uniform": bytes(rng.randrange(256) for _ in range(1500)),
    }

    native_frames: dict[str, bytes] = {}
    for name, raw in samples.items():
        bound = native_tans11_so.ref_tans11_bound(len(raw))
        in_buf = (ctypes.c_uint8 * max(1, len(raw))).from_buffer_copy(raw if raw else b"\x00")
        out_buf = (ctypes.c_uint8 * bound)()
        out_len = ctypes.c_size_t(0)
        rc = native_tans11_so.ref_tans11_compress(
            in_buf if raw else None, len(raw), out_buf, bound, ctypes.byref(out_len)
        )
        assert rc == 0, f"native compress failed for {name}: rc={rc}"
        native_frames[name] = bytes(out_buf[: out_len.value])

    wasm_res = _run_node_wasm(
        TANS11_WASM,
        {
            "samples": [
                {"name": name, "b64": base64.b64encode(raw).decode("ascii")}
                for name, raw in samples.items()
            ]
        },
        """
        const results = [];
        for (const s of input.samples) {
          const raw = Buffer.from(s.b64, "base64");
          ex.xl_tans11_wasm_reset();
          const bound = ex.xl_tans11_wasm_bound(raw.length);
          const scCompBytes = ex.xl_tans11_wasm_scratch_bytes(0, raw.length, 0);
          const pIn = raw.length > 0 ? ex.xl_tans11_wasm_alloc(raw.length) : 0;
          const pOut = ex.xl_tans11_wasm_alloc(bound);
          const pOutLen = ex.xl_tans11_wasm_alloc(4);
          const pScComp = ex.xl_tans11_wasm_alloc(scCompBytes);
          if (raw.length > 0) writeU8(pIn, raw);
          const rcComp = ex.xl_tans11_wasm_compress(pIn, raw.length, pOut, bound, pOutLen, pScComp, scCompBytes);
          const compLen = new DataView(ex.memory.buffer).getUint32(pOutLen, true);
          const compBytes = Buffer.from(readU8(pOut, compLen));
          const decSize = ex.xl_tans11_wasm_decompressed_size(pOut, compLen);

          const scDecBytes = ex.xl_tans11_wasm_scratch_bytes(1, compLen, raw.length);
          const pDec = raw.length > 0 ? ex.xl_tans11_wasm_alloc(raw.length) : 0;
          const pDecLen = ex.xl_tans11_wasm_alloc(4);
          const pScDec = ex.xl_tans11_wasm_alloc(scDecBytes);
          const rcDec = ex.xl_tans11_wasm_decompress(pOut, compLen, pDec, raw.length, pDecLen, pScDec, scDecBytes);
          const decLen = new DataView(ex.memory.buffer).getUint32(pDecLen, true);
          const decBytes = Buffer.from(readU8(pDec, decLen));
          results.push({
            name: s.name,
            bound,
            rcComp,
            compB64: compBytes.toString("base64"),
            decSize,
            rcDec,
            decB64: decBytes.toString("base64"),
          });
        }
        // Negative checks: invalid magic, truncated header, null scratch
        ex.xl_tans11_wasm_reset();
        const pBad = ex.xl_tans11_wasm_alloc(8);
        writeU8(pBad, [0x41, 0x42, 0x43, 0x44, 0, 0, 0, 0]);
        const badMagicSize = ex.xl_tans11_wasm_decompressed_size(pBad, 8);
        const truncSize = ex.xl_tans11_wasm_decompressed_size(pBad, 4);
        const pLen = ex.xl_tans11_wasm_alloc(4);
        const pOut0 = ex.xl_tans11_wasm_alloc(ex.xl_tans11_wasm_bound(0));
        const noScratchRc = ex.xl_tans11_wasm_compress(0, 0, pOut0, ex.xl_tans11_wasm_bound(0), pLen, 0, 0);
        const badModeSc = ex.xl_tans11_wasm_scratch_bytes(9, 16, 16);
        console.log(JSON.stringify({ results, badMagicSize, truncSize, noScratchRc, badModeSc }));
        """,
    )

    assert wasm_res["badMagicSize"] == -1
    assert wasm_res["truncSize"] == -1
    assert wasm_res["noScratchRc"] == -28
    assert wasm_res["badModeSc"] == 0

    for item in wasm_res["results"]:
        name = item["name"]
        raw = samples[name]
        assert item["bound"] == native_tans11_so.ref_tans11_bound(len(raw))
        assert item["rcComp"] == 0
        assert item["decSize"] == len(raw)
        assert item["rcDec"] == 0
        assert base64.b64decode(item["compB64"]) == native_frames[name], f"frame mismatch for {name}"
        assert base64.b64decode(item["decB64"]) == raw, f"roundtrip mismatch for {name}"


def test_xeno_lie_so3_wasm_rollout_revnet_and_c99_parity(native_lie_so: ctypes.CDLL) -> None:
    rng = random.Random(20270103)
    dim = 64  # 21 SO(3) blocks + 1 invariant trailing scalar
    steps = 500
    h0 = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    omegas = [rng.uniform(-0.8, 0.8) for _ in range(dim)]
    # Ensure one block hits the small-angle Taylor branch (th2 < 1e-8)
    omegas[0], omegas[1], omegas[2] = 1e-5, -2e-5, 1.5e-5

    # Native C99 reference for K=500 rollout
    c_h = (ctypes.c_double * dim)(*h0)
    c_w = (ctypes.c_double * dim)(*omegas)
    for _ in range(steps):
        native_lie_so.ref_so3_step_f64(c_h, c_w, c_h, dim, 1)
    c_h_after = list(c_h)

    # RevNet parameters for dim=64 (n_blk=21, n_left=10 -> 30, n_right=11 -> 33)
    n_blk = dim // 3
    dim_left = (n_blk // 2) * 3
    dim_right = (n_blk - n_blk // 2) * 3
    w_g = [rng.uniform(-0.3, 0.3) for _ in range(dim_left * dim_right)]
    b_g = [rng.uniform(-0.2, 0.2) for _ in range(dim_left)]
    w_f = [rng.uniform(-0.3, 0.3) for _ in range(dim_right * dim_left)]
    b_f = [rng.uniform(-0.2, 0.2) for _ in range(dim_right)]
    scale = 0.7

    c_rev_in = (ctypes.c_double * dim)(*h0)
    c_rev_fwd = (ctypes.c_double * dim)()
    c_wg = (ctypes.c_double * len(w_g))(*w_g)
    c_bg = (ctypes.c_double * len(b_g))(*b_g)
    c_wf = (ctypes.c_double * len(w_f))(*w_f)
    c_bf = (ctypes.c_double * len(b_f))(*b_f)
    assert native_lie_so.ref_revnet_fwd_f64(c_rev_in, c_rev_fwd, dim, c_wg, c_bg, c_wf, c_bf, scale) == 0
    c_rev_fwd_list = list(c_rev_fwd)

    # FP32 step on dim=19 (6 blocks + 1 trailing)
    dim32 = 19
    h32 = [rng.uniform(-1.0, 1.0) for _ in range(dim32)]
    w32 = [rng.uniform(-0.6, 0.6) for _ in range(dim32)]
    c_h32 = (ctypes.c_float * dim32)(*h32)
    c_w32 = (ctypes.c_float * dim32)(*w32)
    c_h32_out = (ctypes.c_float * dim32)()
    native_lie_so.ref_so3_step_f32(c_h32, c_w32, c_h32_out, dim32, 1)
    c_h32_fwd = list(c_h32_out)

    wasm_res = _run_node_wasm(
        LIE_SO3_WASM,
        {
            "dim": dim,
            "steps": steps,
            "h0": h0,
            "omegas": omegas,
            "w_g": w_g,
            "b_g": b_g,
            "w_f": w_f,
            "b_f": b_f,
            "scale": scale,
            "dim32": dim32,
            "h32": h32,
            "w32": w32,
        },
        """
        const d = input.dim;
        ex.xl_lie_wasm_reset();
        const ph = ex.xl_lie_wasm_alloc(d * 8);
        const pw = ex.xl_lie_wasm_alloc(d * 8);
        const phOut = ex.xl_lie_wasm_alloc(d * 8);
        writeF64(ph, input.h0);
        writeF64(pw, input.omegas);
        const norm0 = ex.xl_lie_wasm_norm_f64(ph, d);
        for (let k = 0; k < input.steps; k++) {
          const rc = ex.xl_lie_wasm_step_f64(ph, pw, ph, d, 1);
          if (rc !== 0) throw new Error("step_f64 failed");
        }
        const normAfter = ex.xl_lie_wasm_norm_f64(ph, d);
        const hAfter = readF64(ph, d);
        for (let k = 0; k < input.steps; k++) {
          const rc = ex.xl_lie_wasm_step_f64(ph, pw, ph, d, -1);
          if (rc !== 0) throw new Error("step_f64 inv failed");
        }
        const hBack = readF64(ph, d);

        const pwg = ex.xl_lie_wasm_alloc(input.w_g.length * 8);
        const pbg = ex.xl_lie_wasm_alloc(input.b_g.length * 8);
        const pwf = ex.xl_lie_wasm_alloc(input.w_f.length * 8);
        const pbf = ex.xl_lie_wasm_alloc(input.b_f.length * 8);
        writeF64(ph, input.h0);
        writeF64(pwg, input.w_g);
        writeF64(pbg, input.b_g);
        writeF64(pwf, input.w_f);
        writeF64(pbf, input.b_f);
        const rcFwd = ex.xl_lie_wasm_revnet_fwd_f64(ph, phOut, d, pwg, pbg, pwf, pbf, input.scale);
        const revNormFwd = ex.xl_lie_wasm_norm_f64(phOut, d);
        const revFwd = readF64(phOut, d);
        // Test in-place inverse (phOut == phOut)
        const rcInv = ex.xl_lie_wasm_revnet_inv_f64(phOut, phOut, d, pwg, pbg, pwf, pbf, input.scale);
        const revBack = readF64(phOut, d);

        const d32 = input.dim32;
        const ph32 = ex.xl_lie_wasm_alloc(d32 * 4);
        const pw32 = ex.xl_lie_wasm_alloc(d32 * 4);
        writeF32(ph32, input.h32);
        writeF32(pw32, input.w32);
        const rc32f = ex.xl_lie_wasm_step_f32(ph32, pw32, ph32, d32, 1);
        const h32Fwd = readF32(ph32, d32);
        const rc32b = ex.xl_lie_wasm_step_f32(ph32, pw32, ph32, d32, -1);
        const h32Back = readF32(ph32, d32);

        const nullRc = ex.xl_lie_wasm_step_f64(0, 0, 0, 0, 1);
        const revBadRc = ex.xl_lie_wasm_revnet_fwd_f64(ph, phOut, 0, pwg, pbg, pwf, pbf, 1.0);
        console.log(JSON.stringify({
          norm0, normAfter, hAfter, hBack,
          rcFwd, rcInv, revNormFwd, revFwd, revBack,
          rc32f, rc32b, h32Fwd, h32Back, nullRc, revBadRc
        }));
        """,
    )

    assert wasm_res["nullRc"] == -1
    assert wasm_res["revBadRc"] == -1
    assert wasm_res["rcFwd"] == 0 and wasm_res["rcInv"] == 0
    assert wasm_res["rc32f"] == 0 and wasm_res["rc32b"] == 0

    ref_norm0 = math.sqrt(sum(x * x for x in h0))
    assert abs(wasm_res["norm0"] - ref_norm0) < 1e-14
    assert abs(wasm_res["normAfter"] - wasm_res["norm0"]) < 1e-13
    assert max(abs(a - b) for a, b in zip(wasm_res["hBack"], h0)) < 1e-12
    assert max(abs(a - b) for a, b in zip(wasm_res["hAfter"], c_h_after)) < 1e-12

    assert abs(wasm_res["revNormFwd"] - wasm_res["norm0"]) < 1e-13
    assert max(abs(a - b) for a, b in zip(wasm_res["revFwd"], c_rev_fwd_list)) < 1e-12
    assert max(abs(a - b) for a, b in zip(wasm_res["revBack"], h0)) < 1e-12

    assert max(abs(a - b) for a, b in zip(wasm_res["h32Fwd"], c_h32_fwd)) < 1e-5
    assert max(abs(a - b) for a, b in zip(wasm_res["h32Back"], h32)) < 1e-5
