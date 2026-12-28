"""Tests for XL v1.6: vectorized f32 Ternary select and multi-sum reductions."""
from __future__ import annotations

import ctypes
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402

RUNTIME_DIR = ROOT / "runtime"


def _has_cpu_flag(flag: str) -> bool:
    try:
        flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return re.search(rf"\b{re.escape(flag)}\b", flags) is not None


def _compile_so(
    xl_src: str,
    tmpdir: Path,
    name: str,
    opt_flags: list[str],
    cc: str = "gcc",
) -> tuple[Path, str]:
    c_code, _ = xlc.compile_source(xl_src)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"lib{name}.so"
    c_path.write_text(c_code, encoding="utf-8")
    cmd = [cc, "-shared", "-fPIC", f"-I{RUNTIME_DIR}", *opt_flags, str(c_path), "-o", str(so_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"compile failed ({' '.join(cmd)}):\n{res.stderr}\n--- C ---\n{c_code[:3000]}"
    return so_path, c_code


def _extract_isa_block(c_code: str, macro: str, fn_name: str = "xl_") -> str:
    start = c_code.find(f"void {fn_name}")
    assert start != -1, f"missing function {fn_name} in:\n{c_code[:500]}"
    m = re.search(rf"#(?:if|elif) defined\({re.escape(macro)}\)\n(.*?)(?=#(?:elif|else|endif))", c_code[start:], re.S)
    assert m is not None, f"missing {macro} block in:\n{c_code[start:]}"
    return m.group(1)


def _available_backends() -> list[tuple[str, list[str]]]:
    backends: list[tuple[str, list[str]]] = [
        ("scalar", ["-O2", "-mno-avx2", "-mno-avx512f", "-fno-fast-math"]),
    ]
    if _has_cpu_flag("avx2"):
        backends.append(("avx2", ["-O3", "-mno-avx512f", "-mavx2", "-mfma", "-fno-fast-math"]))
    if _has_cpu_flag("avx512f"):
        backends.append(("avx512", ["-O3", "-mavx512f", "-mfma", "-fno-fast-math"]))
    return backends


def test_v16_version():
    assert tuple(int(p) for p in xlc.__version__.split(".")[:2]) >= (1, 6)


@pytest.mark.parametrize(
    "op,avx_pred,neon_pat",
    [
        ("<", "_CMP_LT_OQ", "vcltq_f32("),
        ("<=", "_CMP_LE_OQ", "vcleq_f32("),
        (">", "_CMP_GT_OQ", "vcgtq_f32("),
        (">=", "_CMP_GE_OQ", "vcgeq_f32("),
        ("==", "_CMP_EQ_OQ", "vceqq_f32("),
        ("!=", "_CMP_NEQ_UQ", "vmvnq_u32(vceqq_f32("),
    ],
)
def test_v16_ternary_f32_codegen_and_parity(op: str, avx_pred: str, neon_pat: str):
    n = 67  # covers AVX-512 (16), AVX2 (8), NEON (4), and scalar tail
    src = f"""
    @export
    fn sel(x: f32[{n}], y: f32[{n}], a: f32[{n}], b: f32[{n}], out: f32[{n}]) {{
        for i in 0..{n} {{
            out[i] = x[i] {op} y[i] ? a[i] : b[i];
        }}
    }}
    """
    c_code, _ = xlc.compile_source(src)

    b512 = _extract_isa_block(c_code, "__AVX512F__")
    assert "_mm512_mask_mov_ps(" in b512
    assert "_mm512_cmp_ps_mask(" in b512
    assert avx_pred in b512

    b256 = _extract_isa_block(c_code, "__AVX2__")
    assert "_mm256_blendv_ps(" in b256
    assert "_mm256_cmp_ps(" in b256
    assert avx_pred in b256

    bneon = _extract_isa_block(c_code, "__ARM_NEON")
    assert "vbslq_f32(" in bneon
    assert neon_pat in bneon

    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")

    xs = [float((i % 7) - 3) for i in range(n)]
    ys = [float((i % 5) - 2) for i in range(n)]
    # Include NaN, -0.0, +0.0, and ties to validate ordered/unordered semantics.
    xs[0], ys[0] = float("nan"), 0.0
    xs[1], ys[1] = 0.0, float("nan")
    xs[2], ys[2] = float("nan"), float("nan")
    xs[3], ys[3] = -0.0, 0.0
    xs[4], ys[4] = 2.5, 2.5
    xs[17], ys[17] = float("nan"), -1.0
    xs[65], ys[65] = -0.0, 0.0
    a_vals = [100.0 + float(i) for i in range(n)]
    b_vals = [-200.0 - float(i) for i in range(n)]

    c_x = (ctypes.c_float * n)(*xs)
    c_y = (ctypes.c_float * n)(*ys)
    c_a = (ctypes.c_float * n)(*a_vals)
    c_b = (ctypes.c_float * n)(*b_vals)

    results: dict[str, list[float]] = {}
    with tempfile.TemporaryDirectory() as td:
        for bname, flags in _available_backends():
            so, _ = _compile_so(src, Path(td), f"sel_{bname}", flags)
            lib = ctypes.CDLL(str(so))
            lib.xl_sel.argtypes = [ctypes.c_void_p] * 5
            out = (ctypes.c_float * n)()
            lib.xl_sel(c_x, c_y, c_a, c_b, out)
            results[bname] = list(out)

    ref = results["scalar"]
    for bname, got in results.items():
        assert got == ref, f"{bname} mismatch for op {op!r}: {got[:8]} vs {ref[:8]}"


def _photon_dual_bounds_src(n: int) -> str:
    return f"""
    @export
    fn photon_dual_bounds(q: f32[{n}], lo: f32[{n}], hi: f32[{n}], mu: f32[{n}], out: f32[3]) {{
        let lb_box: f32 = 0.0;
        let ub_box: f32 = 0.0;
        let c_dot: f32 = 0.0;
        for d in 0..{n} {{
            let qv = q[d];
            let qlo = qv * lo[d];
            let qhi = qv * hi[d];
            lb_box += qv >= 0.0 ? qlo : qhi;
            ub_box += qv >= 0.0 ? qhi : qlo;
            c_dot += qv * mu[d];
        }}
        out[0] = lb_box;
        out[1] = ub_box;
        out[2] = c_dot;
    }}
    """


@pytest.mark.parametrize("n", [64, 67])
def test_v16_multisum_photon_dual_bounds_codegen_and_parity(n: int):
    src = _photon_dual_bounds_src(n)
    c_code, _ = xlc.compile_source(src)

    # AVX-512 block: ternary select + 3 independent _vacc accumulators + deterministic lane reduction
    b512 = _extract_isa_block(c_code, "__AVX512F__")
    assert "_mm512_mask_mov_ps(" in b512
    assert "_mm512_cmp_ps_mask(" in b512
    assert "_CMP_GE_OQ" in b512
    assert len(re.findall(r"__m512 _vacc(?:_\d+)? = _mm512_set1_ps\(0\);", b512)) == 3
    assert b512.count("_mm512_reduce_add_ps(") == 3
    assert "lb_box +=" in b512
    assert "ub_box +=" in b512
    assert "c_dot +=" in b512

    # AVX2 block: blendv + 3 independent _vacc accumulators + in-register lane reduction
    b256 = _extract_isa_block(c_code, "__AVX2__")
    assert "_mm256_blendv_ps(" in b256
    assert "_mm256_cmp_ps(" in b256
    assert len(re.findall(r"__m256 _vacc(?:_\d+)? = _mm256_set1_ps\(0\);", b256)) == 3
    assert b256.count("xl_vhadd_ps_256(") == 3

    # NEON block: vbslq + 3 independent _vacc accumulators + in-register lane reduction
    bneon = _extract_isa_block(c_code, "__ARM_NEON")
    assert "vbslq_f32(" in bneon
    assert "vcgeq_f32(" in bneon
    assert len(re.findall(r"float32x4_t _vacc(?:_\d+)? = vdupq_n_f32\(0\);", bneon)) == 3
    assert bneon.count("xl_vhadd_f32(") == 3

    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")

    # Exact dyadic floats so lane-wise and serial summation are bit-exact identical.
    q_exact = [float(((d * 5 + 3) % 13) - 6) * 0.25 for d in range(n)]
    lo_exact = [float(((d * 3) % 9) - 4) * 0.5 for d in range(n)]
    hi_exact = [lo_exact[d] + float((d % 5) + 1) * 0.5 for d in range(n)]
    mu_exact = [0.5 * (lo_exact[d] + hi_exact[d]) for d in range(n)]

    # Non-dyadic floats to also verify tight numerical parity and determinism.
    q_rand = [math.sin(d * 0.7 + 0.1) for d in range(n)]
    lo_rand = [-1.0 - 0.13 * (d % 7) for d in range(n)]
    hi_rand = [0.5 + 0.17 * (d % 11) for d in range(n)]
    mu_rand = [0.3 * lo_rand[d] + 0.7 * hi_rand[d] for d in range(n)]

    def run_case(lib, q, lo, hi, mu) -> list[float]:
        cq = (ctypes.c_float * n)(*q)
        clo = (ctypes.c_float * n)(*lo)
        chi = (ctypes.c_float * n)(*hi)
        cmu = (ctypes.c_float * n)(*mu)
        out = (ctypes.c_float * 3)()
        lib.xl_photon_dual_bounds(cq, clo, chi, cmu, out)
        return list(out)

    exact_res: dict[str, list[float]] = {}
    rand_res: dict[str, list[float]] = {}
    with tempfile.TemporaryDirectory() as td:
        for bname, flags in _available_backends():
            so, _ = _compile_so(src, Path(td), f"pdb_{n}_{bname}", flags)
            lib = ctypes.CDLL(str(so))
            lib.xl_photon_dual_bounds.argtypes = [ctypes.c_void_p] * 5
            exact_res[bname] = run_case(lib, q_exact, lo_exact, hi_exact, mu_exact)
            rand_res[bname] = run_case(lib, q_rand, lo_rand, hi_rand, mu_rand)
            # Repeat call to confirm determinism.
            assert rand_res[bname] == run_case(lib, q_rand, lo_rand, hi_rand, mu_rand)

    ref_exact = exact_res["scalar"]
    ref_rand = rand_res["scalar"]
    for bname in exact_res:
        assert exact_res[bname] == ref_exact, f"{bname} exact mismatch for n={n}: {exact_res[bname]} vs {ref_exact}"
        for got, exp in zip(rand_res[bname], ref_rand):
            assert math.isclose(got, exp, rel_tol=1e-5, abs_tol=1e-5), (
                f"{bname} rand mismatch for n={n}: {rand_res[bname]} vs {ref_rand}"
            )


@pytest.mark.parametrize(
    "body_stmts",
    [
        # Read-before-write: b reads a before a is updated
        "b += a * x[i];\na += y[i];",
        # Read-after-write: b reads a after a is updated
        "a += x[i];\nb += a * y[i];",
        # let after a reads a
        "a += x[i];\nlet t = a * 2.0;\nb += t;",
        # let before a reads a
        "let t = a + x[i];\nb += t;\na += y[i];",
        # Duplicate accumulator target
        "a += x[i];\na += y[i];",
        # Self-referencing accumulator
        "a += a + x[i];",
    ],
)
def test_v16_multisum_hazards_fall_back_to_scalar(body_stmts: str):
    src = f"""
    @export
    fn haz(x: f32[64], y: f32[64], out: f32[2]) {{
        let a: f32 = 1.0;
        let b: f32 = 2.0;
        for i in 0..64 {{
            {body_stmts}
        }}
        out[0] = a;
        out[1] = b;
    }}
    """
    c_code, _ = xlc.compile_source(src)
    assert "_vacc" not in c_code, f"hazard loop must not vectorize:\n{c_code}"


def test_v16_single_sum_parallel_det_still_vectorizes():
    src = """
    @parallel_det(4)
    @export
    fn dot_det(a: f32[64], b: f32[64]) -> f32 {
        let s: f32 = 0.0;
        for i in 0..64 {
            s += a[i] * b[i];
        }
        return s;
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "_sh_acc" in c_code
    assert "_mm512_set1_ps(0)" in c_code or "_mm256_set1_ps(0)" in c_code


def test_v16_multisum_rejects_mixed_sum_and_max():
    src = """
    @export
    fn mixed(x: f32[64], out: f32[2]) {
        let s: f32 = 0.0;
        let m: f32 = -1000.0;
        for i in 0..64 {
            s += x[i];
            if (x[i] > m) {
                m = x[i];
            }
        }
        out[0] = s;
        out[1] = m;
    }
    """
    c_code, _ = xlc.compile_source(src)
    b512 = _extract_isa_block(c_code, "__AVX512F__")
    assert "_mm512_reduce_add_ps(" in b512
    assert "_mm512_reduce_max_ps(" in b512
    assert "if (_hv > m) m = _hv;" in b512

    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")

    def run_mixed(lib, vals: list[float]) -> list[float]:
        arr = (ctypes.c_float * 64)(*vals)
        out = (ctypes.c_float * 2)()
        lib.xl_mixed(arr, out)
        return list(out)

    cases = [
        ("normal", [float((i * 7) % 19) - 9.0 for i in range(64)]),
        ("below_init", [-2000.0 - float(i) for i in range(64)]),
        ("with_nan", [float("nan") if i == 17 else float(i) * 0.5 for i in range(64)]),
    ]
    results: dict[str, dict[str, list[float]]] = {}
    with tempfile.TemporaryDirectory() as td:
        for bname, flags in _available_backends():
            so, _ = _compile_so(src, Path(td), f"mixed_{bname}", flags)
            lib = ctypes.CDLL(str(so))
            lib.xl_mixed.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            results[bname] = {cname: run_mixed(lib, vals) for cname, vals in cases}

    ref = results["scalar"]
    for bname, bres in results.items():
        for cname, _ in cases:
            got_s, got_m = bres[cname]
            exp_s, exp_m = ref[cname]
            if math.isnan(exp_s):
                assert math.isnan(got_s), f"{bname}/{cname} sum: {got_s} vs nan"
            else:
                assert math.isclose(got_s, exp_s, rel_tol=1e-5, abs_tol=1e-5), (
                    f"{bname}/{cname} sum mismatch: {got_s} vs {exp_s}"
                )
            assert got_m == exp_m, f"{bname}/{cname} max mismatch: {got_m} vs {exp_m}"
