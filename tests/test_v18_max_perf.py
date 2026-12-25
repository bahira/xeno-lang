"""Tests for XL v1.8.0 max-perf activation, FMA fusion, 4-way reductions, and pure-XL batch loops."""
from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import xlc  # noqa: E402
import xlc_gpu  # noqa: E402
import models_xl  # noqa: E402
from tools.loop_autotuner import LoopRuntimeKernels  # noqa: E402
from tools.persistent_runner import N_STRAT, Strategy, XenoPersistentEngine, compile_persistent_engine  # noqa: E402


def _has_avx512f() -> bool:
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def test_v18_version_and_default_c_flags():
    assert tuple(int(p) for p in xlc.__version__.split(".")[:2]) >= (1, 8)
    old2 = os.environ.get("XL_AVX2")
    old512 = os.environ.get("XL_AVX512")
    try:
        os.environ.pop("XL_AVX2", None)
        os.environ.pop("XL_AVX512", None)
        if _has_avx512f():
            assert "-mavx512f" in xlc.default_simd_flags()
        os.environ["XL_AVX512"] = "0"
        assert "-mavx512f" not in xlc.default_simd_flags()
        os.environ["XL_AVX2"] = "0"
        assert xlc.default_simd_flags() == []
        base = xlc.default_c_flags(fast_math=False)
        assert "-O3" in base and "-fno-math-errno" in base and "-fopenmp-simd" in base
        assert "-ffast-math" not in base
        fast = xlc.default_c_flags(fast_math=True, openmp=True)
        assert "-ffast-math" in fast and "-fopenmp" in fast
    finally:
        if old2 is None:
            os.environ.pop("XL_AVX2", None)
        else:
            os.environ["XL_AVX2"] = old2
        if old512 is None:
            os.environ.pop("XL_AVX512", None)
        else:
            os.environ["XL_AVX512"] = old512


@pytest.mark.parametrize("n", [0, 1, 7, 15, 16, 31, 63, 64, 65, 4099])
def test_v18_4way_fma_sum_and_max_edge_sizes(n: int):
    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")
    src = f"""
    @export
    fn dot_n(a: f32[{max(1, n)}], b: f32[{max(1, n)}], len: usize) -> f32 {{
        let acc: f32 = 0.0
        for i in 0..len {{
            acc += a[i] * b[i]
        }}
        return acc
    }}

    @export
    fn max_n(x: f32[{max(1, n)}], len: usize) -> f32 {{
        let m: f32 = -1.0e38
        for i in 0..len {{
            if x[i] > m {{ m = x[i] }}
        }}
        return m
    }}
    """
    c_code, _ = xlc.compile_source(src)
    assert "_mm512_fmadd_ps(" in c_code
    assert "xl_vfmadd_ps_256(" in c_code
    assert "xl_vfmadd_f32(" in c_code
    assert "_vu" in c_code

    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "k.c"
        sp = Path(td) / "libk.so"
        cp.write_text(c_code, encoding="utf-8")
        subprocess.check_call([
            "gcc", *xlc.default_c_flags(fast_math=False), "-shared", "-fPIC",
            f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp),
        ])
        if _has_avx512f() and n == 4099:
            dis = subprocess.run(["objdump", "-d", str(sp)], capture_output=True, text=True).stdout
            assert "zmm" in dis
            assert "vfmadd" in dis

        lib = ctypes.CDLL(str(sp))
        lib.xl_dot_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_dot_n.restype = ctypes.c_float
        lib.xl_max_n.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.xl_max_n.restype = ctypes.c_float

        rng = np.random.default_rng(42 + n)
        a = rng.standard_normal(max(1, n)).astype(np.float32)
        b = rng.standard_normal(max(1, n)).astype(np.float32)
        got_d = float(lib.xl_dot_n(a.ctypes.data, b.ctypes.data, n))
        ref_d = float(np.dot(a[:n].astype(np.float64), b[:n].astype(np.float64))) if n > 0 else 0.0
        assert math.isclose(got_d, ref_d, rel_tol=1e-4, abs_tol=1e-4), (n, got_d, ref_d)

        got_m = float(lib.xl_max_n(a.ctypes.data, n))
        ref_m = float(a[:n].max()) if n > 0 else -1.0e38
        assert got_m == pytest.approx(ref_m, rel=1e-6, abs=1e-6), (n, got_m, ref_m)


def test_v18_vacc_fma_and_call_intrinsics_codegen_and_parity():
    src = """
    @export
    fn gemm_step(C: f32[64][64], A: f32[64][64], B: f32[64][64]) -> void {
        for i in 0..64 {
            for j in 0..64 { C[i][j] = 0.0 }
            for k in 0..64 {
                let aik: f32 = A[i][k]
                for j in 0..64 {
                    C[i][j] += aik * B[k][j]
                }
            }
        }
    }

    @export
    fn elem_math(out: f32[128], a: f32[128], b: f32[128], c: f32[128]) -> void {
        for i in 0..128 {
            let s: f32 = sqrt(fabs(a[i]) + 1.0)
            let p: f32 = fma(b[i], c[i], s)
            out[i] = fmin(fmax(p, -2.0), 3.0)
        }
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "_mm512_fmadd_ps(" in c_code
    assert "_mm512_sqrt_ps(" in c_code
    assert "_mm512_min_ps(" in c_code and "_mm512_max_ps(" in c_code
    assert "_mm256_sqrt_ps(" in c_code
    assert "xl_vsqrt_f32(" in c_code
    assert "wasm_f32x4_sqrt(" in c_code
    assert "wasm_f32x4_pmin(" in c_code and "wasm_f32x4_pmax(" in c_code

    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "em.c"
        sp = Path(td) / "libem.so"
        cp.write_text(c_code, encoding="utf-8")
        subprocess.check_call([
            "gcc", *xlc.default_c_flags(fast_math=False), "-shared", "-fPIC",
            f"-I{ROOT / 'runtime'}", str(cp), "-lm", "-o", str(sp),
        ])
        lib = ctypes.CDLL(str(sp))
        lib.xl_gemm_step.argtypes = [ctypes.c_void_p] * 3
        lib.xl_elem_math.argtypes = [ctypes.c_void_p] * 4
        rng = np.random.default_rng(7)
        A = rng.standard_normal((64, 64)).astype(np.float32)
        B = rng.standard_normal((64, 64)).astype(np.float32)
        C = np.zeros((64, 64), dtype=np.float32)
        lib.xl_gemm_step(C.ctypes.data, A.ctypes.data, B.ctypes.data)
        assert np.allclose(C, A @ B, rtol=1e-4, atol=1e-4)

        a = rng.standard_normal(128).astype(np.float32)
        b = rng.standard_normal(128).astype(np.float32)
        c = rng.standard_normal(128).astype(np.float32)
        out = np.zeros(128, dtype=np.float32)
        lib.xl_elem_math(out.ctypes.data, a.ctypes.data, b.ctypes.data, c.ctypes.data)
        ref = np.clip(b * c + np.sqrt(np.abs(a) + 1.0), -2.0, 3.0)
        assert np.allclose(out, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "cfg",
    [
        models_xl.Config(),
        models_xl.Config(name="smollm2-30", NL=30, D=32, NH=4, NKV=2, HD=8, FF=64, V=16, SMAX=16, theta=100000.0),
    ],
)
def test_v18_models_xl_prefill_and_generate_greedy_parity(cfg: models_xl.Config):
    w = models_xl.random_weights(cfg, seed=0)
    xm_batch = models_xl.XLModel(cfg, w)
    xm_step = models_xl.XLModel(cfg, w)
    toks = [3, 1, 4, 2][: min(4, cfg.SMAX // 2)]
    ngen = min(4, cfg.SMAX - len(toks) + 1)

    lg_b = xm_batch.prefill(toks)
    lg_s = None
    for pos, t in enumerate(toks):
        lg_s = xm_step.step(t, pos)
    assert np.allclose(lg_b, lg_s, rtol=1e-6, atol=1e-6)

    seed_tok = int(lg_b.argmax())
    seq_b = xm_batch.generate_greedy(seed_tok, len(toks), ngen)
    seq_s = [seed_tok]
    for pos in range(len(toks), len(toks) + ngen - 1):
        lg_s = xm_step.step(seq_s[-1], pos)
        seq_s.append(int(lg_s.argmax()))
    assert seq_b == seq_s

    # Verify against float64 numpy reference on the same token sequence
    kc = np.zeros_like(xm_step.kc, dtype=np.float64)
    vc = np.zeros_like(xm_step.vc, dtype=np.float64)
    cc = np.zeros_like(xm_step.cc, dtype=np.float64)
    ref_lg = None
    for pos, t in enumerate(toks):
        ref_lg = models_xl.reference_step(cfg, w, kc, vc, cc, t, pos)
    assert float(np.abs(lg_b - ref_lg).max()) < 1e-4


def test_v18_persistent_tournament_and_loop_batch_parity(tmp_path: Path):
    plib, _ = compile_persistent_engine(out_dir=tmp_path / "pers")
    scores = [0.2, 1.5, 9.0, 1.4, 0.0, 0.0, 0.0, 0.0]
    costs = [1.0, 2.0, 0.1, 0.5, 0.0, 0.0, 0.0, 0.0]
    oks = [1, 1, 0, 1, 0, 0, 0, 0]
    strats = [Strategy(n, lambda *_: (0.0, 0.0, None, True)) for n in ("a", "b", "c", "d")]
    runner = XenoPersistentEngine(deadline="10s", strategies=strats, risk_penalty=0.2, build_dir=tmp_path / "pers")
    assert runner.tournament_best(scores[:4], costs[:4], oks[:4]) == 3  # 1.4 - 0.1 > 1.5 - 0.4
    assert runner.tournament_best(scores[:4], costs[:4], [0, 0, 0, 0]) == -1
    # Direct ctypes call
    got = plib.xl_persistent_tournament_best_i32(
        (ctypes.c_double * N_STRAT)(*scores),
        (ctypes.c_double * N_STRAT)(*costs),
        (ctypes.c_int32 * N_STRAT)(*oks),
        4,
        0.01,
    )
    assert got == 1  # 1.5 - 0.02 > 1.4 - 0.005

    lk = LoopRuntimeKernels(out_dir=tmp_path / "loop")
    depths = [6, 6, 4, 4, 3, 2, 1, 1, 0, 7]
    assert lk.depth_prefix_all(depths, 8) == [lk.depth_prefix_active(depths, li) for li in range(8)]
    assert lk.depth_prefix_all(depths, 0) == []

    starts = [0.0, 1.0, 2.5, 5.0, 10.0, 12.0]
    ends = [3.0, 2.0, 6.0, 7.0, 11.0, 15.0]
    got_excl = lk.pdl_exclusive_all(starts, ends)
    ref_excl = [lk.pdl_exclusive_us(starts, ends, i) for i in range(len(starts))]
    assert got_excl == pytest.approx(ref_excl, abs=1e-12)

    # Leading NaN end timestamp must not poison subsequent events
    starts_nan = [0.0, 5.0, 6.0]
    ends_nan = [float("nan"), 8.0, 10.0]
    assert lk.pdl_exclusive_all(starts_nan, ends_nan) == pytest.approx(
        [lk.pdl_exclusive_us(starts_nan, ends_nan, i) for i in range(3)], abs=1e-12
    )


def test_v18_gpu_sfu_warp_tail_and_reduce2pass_cli(tmp_path: Path):
    xl_src = """
    @export
    fn act_and_sum(x: f32[256], out: f32[1]) -> void {
        let s: f32 = 0.0
        for i in 0..256 {
            s += silu_fast(x[i])
        }
        out[0] = s
    }
    """
    xl_p = tmp_path / "act.xl"
    cu_p = tmp_path / "act.cu"
    wg_p = tmp_path / "act.wgsl"
    xl_p.write_text(xl_src, encoding="utf-8")

    rc_cu = xlc_gpu.main([str(xl_p), "--target", "cuda", "--reduce2pass", "sum", "-o", str(cu_p)])
    rc_wg = xlc_gpu.main([str(xl_p), "--target", "wgsl", "--reduce2pass", "max", "-o", str(wg_p)])
    assert rc_cu == 0 and rc_wg == 0
    cu = cu_p.read_text(encoding="utf-8")
    wg = wg_p.read_text(encoding="utf-8")
    assert "__expf(" in cu and "__fdividef(" in cu
    assert "__shfl_down_sync(0xffffffffu, _wval, _off)" in cu
    assert "xl_reduce2pass_pass1" in cu and "xl_reduce2pass_pass2" in cu
    assert "xl_reduce2pass_pass1" in wg and "xl_reduce2pass_pass2" in wg


def test_v18_wasm32_bulk_memory_and_4way_node22(tmp_path: Path):
    ok, detail = xlc.has_wasm_toolchain()
    if not ok:
        if os.environ.get("XL_REQUIRE_WASM") == "1":
            pytest.fail(detail)
        pytest.skip(detail)
    if not shutil.which("node"):
        pytest.skip("node unavailable")
    src = """
    @export
    fn wdot(a: f32[1024], b: f32[1024]) -> f32 {
        let s: f32 = 0.0
        for i in 0..1024 { s += a[i] * b[i] }
        return s
    }
    @export
    fn wmax(x: f32[1024]) -> f32 {
        let m: f32 = -1.0e38
        for i in 0..1024 { if x[i] > m { m = x[i] } }
        return m
    }
    """
    wasm_p = tmp_path / "v18.wasm"
    info = xlc.compile_wasm_binary(src, str(wasm_p))
    assert info["imports"] == 0
    assert info["has_simd128"] is True
    js = f"""
    const fs = require("fs");
    (async () => {{
      const bytes = fs.readFileSync({str(wasm_p)!r});
      const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
      const ex = instance.exports;
      const f = new Float32Array(ex.memory.buffer);
      let refD = 0, refM = -1e38;
      for (let i = 0; i < 1024; i++) {{
        const a = (i % 17) * 0.25 - 2.0;
        const b = (i % 13) * 0.5 - 3.0;
        f[i] = a;
        f[1024 + i] = b;
        refD += a * b;
        if (a > refM) refM = a;
      }}
      const d = ex.xl_wdot(0, 1024 * 4);
      const m = ex.xl_wmax(0);
      if (Math.abs(d - refD) > 1e-3) throw new Error(`wdot ${{d}} != ${{refD}}`);
      if (Math.abs(m - refM) > 1e-6) throw new Error(`wmax ${{m}} != ${{refM}}`);
      console.log("WASM32_V18_PASS", d, m);
    }})();
    """
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    assert "WASM32_V18_PASS" in r.stdout
