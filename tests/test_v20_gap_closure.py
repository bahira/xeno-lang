"""Tests closing v2.0.0 audit gaps across JS, WASM32, C99, GPU, JIT, and VS Code scaffold."""
from __future__ import annotations

import ctypes
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
import xlc_gpu  # noqa: E402


def _has_node() -> bool:
    return shutil.which("node") is not None


def _has_wasm() -> bool:
    ok, _ = xlc.has_wasm_toolchain()
    return ok


def _compile_so(c_code: str, td: Path, name: str) -> ctypes.CDLL:
    cc = shutil.which("gcc") or shutil.which("clang")
    assert cc is not None
    c_path = td / f"{name}.c"
    so_path = td / f"lib{name}.so"
    c_path.write_text(c_code, encoding="utf-8")
    r = subprocess.run(
        [cc, "-O2", "-std=c11", "-fPIC", "-shared", f"-I{ROOT / 'runtime'}", str(c_path), "-lm", "-o", str(so_path)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    return ctypes.CDLL(str(so_path))


def test_js_wrapper_browser_safe_and_skipped_exports_warning():
    src = """
    struct Pair {
      a: f32
      b: f32
    }
    @export
    fn add2(a: f32, b: f32) -> f32 { return a + b }
    @export
    fn touch_pair(p: Pair) -> f32 { return p.a + p.b }
    """
    with tempfile.TemporaryDirectory() as td:
        xl_file = Path(td) / "mixed.xl"
        xl_file.write_text(src, encoding="utf-8")
        out_py = Path(td) / "py"
        rp = subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), "build", str(xl_file), "--target", "python", "-o", str(out_py)],
            capture_output=True, text=True,
        )
        assert rp.returncode == 0, rp.stderr
        assert "skipped 1 unwrapped @export" in rp.stderr
        assert "touch_pair" in rp.stderr
        jp = json.loads(rp.stdout)
        assert [s["name"] for s in jp["skipped_exports"]] == ["touch_pair"]

        if _has_wasm():
            out_js = Path(td) / "js"
            rj = subprocess.run(
                [sys.executable, str(ROOT / "xlc.py"), "build", str(xl_file), "--target", "js", "-o", str(out_js)],
                capture_output=True, text=True,
            )
            assert rj.returncode == 0, rj.stderr
            assert "touch_pair" in rj.stderr
            jj = json.loads(rj.stdout)
            assert jj["imports"] == 0
            assert [s["name"] for s in jj["skipped_exports"]] == ["touch_pair"]
            mjs = (out_js / "mixed.mjs").read_text(encoding="utf-8")
            assert not any(
                ln.strip().startswith("import ") and "node:fs/promises" in ln
                for ln in mjs.splitlines()
            ), mjs
            assert "await import('node:fs/promises')" in mjs
            if _has_node():
                wasm_bytes = (out_js / "mixed.wasm").read_bytes()
                node_script = (
                    f"import {{ loadModule }} from '{(out_js / 'mixed.mjs').as_uri()}';\n"
                    f"const bytes = new Uint8Array({list(wasm_bytes)});\n"
                    "const origFetch = globalThis.fetch;\n"
                    "const origProc = globalThis.process;\n"
                    "globalThis.fetch = async () => ({ ok: true, arrayBuffer: async () => bytes.buffer });\n"
                    "delete globalThis.process;\n"
                    "const m = await loadModule('https://example.invalid/mixed.wasm');\n"
                    "const v = m.add2(1.5, 2.25);\n"
                    "globalThis.process = origProc;\n"
                    "globalThis.fetch = origFetch;\n"
                    "if (Math.abs(v - 3.75) > 1e-6) { console.error('bad', v); process.exit(1); }\n"
                    "console.log('BROWSER_FETCH_OK', v);\n"
                )
                rn = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
                assert rn.returncode == 0, rn.stderr
                assert "BROWSER_FETCH_OK 3.75" in rn.stdout


def test_part1_and_part2_jewels_c99():
    src = """
    @export
    fn fv_bf16(W: u16[4], x: u16[2], y: u64[2]) -> i32 {
        return freivalds_bf16_matvec_m61(W, x, y, 2, 2, 0)
    }
    @export
    fn fv_conv(x: i64[5], w: i64[3], y: i64[3]) -> i32 {
        return freivalds_conv1d_m61(x, 5, w, 3, y, 0)
    }
    @export
    fn fv_dist(Q: i64[4], K: i64[6], D: i64[6]) -> i32 {
        return freivalds_dist2_m61(Q, K, D, 2, 3, 2, 0)
    }
    @export
    fn up_s(x: f64, e: f64, d: f64) -> f64 { return up_signsafe(x, e, d) }
    @export
    fn dn_s(x: f64, e: f64, d: f64) -> f64 { return down_signsafe(x, e, d) }
    @export
    fn b_ub(q: f32[4], L: f32[4], U: f32[4]) -> f64 { return box_dot_ub(q, L, U, 4) }
    @export
    fn b_alb(q: f32[4], L: f32[4], U: f32[4]) -> f64 { return box_abs_lb(q, L, U, 4) }
    """
    code, _ = xlc.compile_source(src)
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_so(code, Path(td), "j12")
        # BF16 dyadic: [[1, 2], [3, -1]] * [2, 0.5] = [3, 5.5]
        M61 = (1 << 61) - 1
        Wb = (ctypes.c_uint16 * 4)(0x3F80, 0x4000, 0x4040, 0xBF80)
        xb = (ctypes.c_uint16 * 2)(0x4000, 0x3F00)
        # 5.5 = 11 * 2^-1 mod M61
        inv2 = (M61 + 1) // 2
        yb = (ctypes.c_uint64 * 2)(3, (11 * inv2) % M61)
        assert lib.xl_fv_bf16(Wb, xb, yb) == 1
        yb[0] ^= 1
        assert lib.xl_fv_bf16(Wb, xb, yb) == 0

        cx = (ctypes.c_int64 * 5)(1, -2, 3, 4, -5)
        cw = (ctypes.c_int64 * 3)(2, -1, 3)
        cy = (ctypes.c_int64 * 3)(13, -1, 2 + 12 - 15)  # [1*2+(-2)*(-1)+3*3=13, -2*2+3*(-1)+4*3=5, 3*2+4*(-1)+(-5)*3=-13]
        cy[1] = 5
        cy[2] = -13
        assert lib.xl_fv_conv(cx, cw, cy) == 1
        cy[2] += 1
        assert lib.xl_fv_conv(cx, cw, cy) == 0

        Q = (ctypes.c_int64 * 4)(1, -3, 4, 2)
        K = (ctypes.c_int64 * 6)(-1, 2, 0, 5, 3, -2)
        D = (ctypes.c_int64 * 6)()
        for i in range(2):
            for j in range(3):
                d0 = Q[i * 2] - K[j * 2]
                d1 = Q[i * 2 + 1] - K[j * 2 + 1]
                D[i * 3 + j] = d0 * d0 + d1 * d1
        assert lib.xl_fv_dist(Q, K, D) == 1
        D[3] -= 1
        assert lib.xl_fv_dist(Q, K, D) == 0

        lib.xl_up_s.argtypes = [ctypes.c_double] * 3
        lib.xl_up_s.restype = ctypes.c_double
        lib.xl_dn_s.argtypes = [ctypes.c_double] * 3
        lib.xl_dn_s.restype = ctypes.c_double
        assert lib.xl_up_s(-5.0, 1e-6, 1e-9) > -5.0
        assert lib.xl_dn_s(-5.0, 1e-6, 1e-9) < -5.0

        lib.xl_b_ub.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.xl_b_ub.restype = ctypes.c_double
        lib.xl_b_alb.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.xl_b_alb.restype = ctypes.c_double
        import random
        rng = random.Random(42)
        for _ in range(200):
            qv = [rng.uniform(-10.0, 10.0) for _ in range(4)]
            lv = [rng.uniform(-5.0, 5.0) for _ in range(4)]
            uv = [l + rng.uniform(0.0, 4.0) for l in lv]
            q_c = (ctypes.c_float * 4)(*qv)
            l_c = (ctypes.c_float * 4)(*lv)
            u_c = (ctypes.c_float * 4)(*uv)
            ub = lib.xl_b_ub(q_c, l_c, u_c)
            alb = lib.xl_b_alb(q_c, l_c, u_c)
            for _s in range(10):
                xv = [rng.uniform(l, u) for l, u in zip(lv, uv)]
                dot = sum(float(ctypes.c_float(a).value) * float(ctypes.c_float(b).value) for a, b in zip(qv, xv))
                assert dot <= ub + 1e-12
                assert abs(dot) >= alb - 1e-12


@pytest.mark.skipif(not (_has_wasm() and _has_node()), reason="requires clang+wasm-ld and node")
def test_wasm32_full_jewels_and_rbf_zero_false_negatives():
    src = """
    @export fn rbf_ucut(tau: f32) -> u32 { return valuation_rbf_ucut(tau) }
    @export fn rbf_keep(x: f32, u: u32) -> i32 { return valuation_rbf_keep_f32(x, u) }
    @export fn k92(a: f64[3], b: f64[3]) -> f64 { return kulisch92_dot_f64(a, b, 3) }
    @export fn k32(a: f32[3], b: f32[3]) -> f32 { return kulisch32_dot_f32(a, b, 3) }
    @export fn wmean(x: f32[4]) -> f64 { return welford_mean_f32(x, 4) }
    @export fn wvar(x: f32[4]) -> f64 { return welford_var_f32(x, 4) }
    @export fn fv_mm(C: i64[4], A: i64[4], B: i64[4]) -> i32 { return freivalds_matmul_m61(C, A, B, 2, 2, 2, 0) }
    @export fn fv_mv(y: i64[2], A: i64[4], x: i64[2]) -> i32 { return freivalds_matvec_m61(y, A, x, 2, 2, 0) }
    @export fn fv_conv(x: i64[5], w: i64[3], y: i64[3]) -> i32 { return freivalds_conv1d_m61(x, 5, w, 3, y, 0) }
    @export fn b_ub(q: f32[2], L: f32[2], U: f32[2]) -> f64 { return box_dot_ub(q, L, U, 2) }
    """
    with tempfile.TemporaryDirectory() as td:
        wasm_path = Path(td) / "jewels.wasm"
        info = xlc.compile_wasm_binary(src, str(wasm_path))
        assert info["imports"] == 0
        js = f"""
import {{ readFileSync }} from 'node:fs';
const bytes = readFileSync({str(wasm_path)!r});
const {{ instance }} = await WebAssembly.instantiate(bytes, {{}});
const e = instance.exports;
const mem = e.memory.buffer;
// RBF 0 false negatives across tau & x grid
let fn_count = 0;
for (let ti = 1; ti <= 100; ti++) {{
  const tau = Math.pow(10, -8 + 7.9 * ti / 100);
  const uc = e.xl_rbf_ucut(Math.fround(tau)) >>> 0;
  const xt = Math.sqrt(-Math.log(tau));
  for (let xi = 0; xi < 100; xi++) {{
    const x = Math.fround(xt * (xi / 100.0) * 0.999999);
    if (Math.exp(-x * x) >= tau && e.xl_rbf_keep(x, uc) === 0) fn_count++;
  }}
}}
if (fn_count !== 0) throw new Error('RBF false negatives: ' + fn_count);
// Kulisch92 exact cancellation [1e308, pi, -1e308] . [1, 1, 1] == pi
e.xl_wasm_reset();
const pa = e.xl_wasm_alloc(24), pb = e.xl_wasm_alloc(24);
new Float64Array(mem, pa, 3).set([1e308, Math.PI, -1e308]);
new Float64Array(mem, pb, 3).set([1, 1, 1]);
const k92 = e.xl_k92(pa, pb);
if (k92 !== Math.PI) throw new Error('k92=' + k92);
// Kulisch32 exact cancellation [1e30, 1.5, -1e30]
const fa = e.xl_wasm_alloc(12), fb = e.xl_wasm_alloc(12);
new Float32Array(mem, fa, 3).set([1e30, 1.5, -1e30]);
new Float32Array(mem, fb, 3).set([1, 1, 1]);
const k32 = e.xl_k32(fa, fb);
if (k32 !== 1.5) throw new Error('k32=' + k32);
// Welford-Bucket 1e7 +- 1
const wx = e.xl_wasm_alloc(16);
new Float32Array(mem, wx, 4).set([1e7 - 1, 1e7 - 1, 1e7 + 1, 1e7 + 1]);
if (e.xl_wmean(wx) !== 1e7 || Math.abs(e.xl_wvar(wx) - 1.0) > 1e-12) throw new Error('welford fail');
// Freivalds matmul/matvec/conv1d
const pA = e.xl_wasm_alloc(32), pB = e.xl_wasm_alloc(32), pC = e.xl_wasm_alloc(32);
new BigInt64Array(mem, pA, 4).set([1n, 2n, 3n, 4n]);
new BigInt64Array(mem, pB, 4).set([5n, 6n, 7n, 8n]);
new BigInt64Array(mem, pC, 4).set([19n, 22n, 43n, 50n]);
if (e.xl_fv_mm(pC, pA, pB) !== 1) throw new Error('mm good fail');
new BigInt64Array(mem, pC, 4)[2] = 44n;
if (e.xl_fv_mm(pC, pA, pB) !== 0) throw new Error('mm tamper fail');
const px = e.xl_wasm_alloc(16), py = e.xl_wasm_alloc(16);
new BigInt64Array(mem, px, 2).set([3n, -2n]);
new BigInt64Array(mem, py, 2).set([-1n, 1n]);
if (e.xl_fv_mv(py, pA, px) !== 1) throw new Error('mv good fail');
new BigInt64Array(mem, py, 2)[0] = 0n;
if (e.xl_fv_mv(py, pA, px) !== 0) throw new Error('mv tamper fail');
const pcx = e.xl_wasm_alloc(40), pcw = e.xl_wasm_alloc(24), pcy = e.xl_wasm_alloc(24);
new BigInt64Array(mem, pcx, 5).set([1n, -2n, 3n, 4n, -5n]);
new BigInt64Array(mem, pcw, 3).set([2n, -1n, 3n]);
new BigInt64Array(mem, pcy, 3).set([13n, 5n, -13n]);
if (e.xl_fv_conv(pcx, pcw, pcy) !== 1) throw new Error('conv good fail');
new BigInt64Array(mem, pcy, 3)[1] = 6n;
if (e.xl_fv_conv(pcx, pcw, pcy) !== 0) throw new Error('conv tamper fail');
console.log('WASM_JEWELS_ALL_OK');
"""
        r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "WASM_JEWELS_ALL_OK" in r.stdout


def test_clean_c99_conditions_and_line_directives():
    with tempfile.TemporaryDirectory() as td:
        xl_path = Path(td) / "dbg.xl"
        xl_path.write_text(
            "@export\n"
            "fn cmp(x: i32) -> i32 {\n"
            "    if x == 3 {\n"
            "        return 1\n"
            "    }\n"
            "    return 0\n"
            "}\n",
            encoding="utf-8",
        )
        c_code, _, _ = xlc.compile_path(str(xl_path), line_directives=True)
        assert "if (x == 3)" in c_code
        assert "if ((x == 3))" not in c_code
        assert '#line 3 "' in c_code and "dbg.xl" in c_code
        if shutil.which("clang"):
            c_path = Path(td) / "dbg.c"
            o_path = Path(td) / "dbg.o"
            c_path.write_text(c_code, encoding="utf-8")
            r = subprocess.run(
                ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'runtime'}", "-c", str(c_path), "-o", str(o_path)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stderr


def test_gpu_skip_non_void_and_wgsl_rbf_guard():
    cu_code, man = xlc_gpu.compile_gpu_source(path=str(ROOT / "bench/kernels.xl"), target="cuda", skip_non_void=True)
    assert len(man) == 63
    assert all(k["ret"] == "void" for k in man)
    assert 'extern "C" __global__ void xl_' in cu_code
    assert "static __device__ __forceinline__ int xl_popcount(" in cu_code
    fwd_pos = cu_code.find("static __device__ void xl_ev_sel(")
    caller_def = cu_code.rfind("static __device__ size_t xl_ev_med5blocks(")
    assert fwd_pos != -1 and caller_def != -1 and fwd_pos < caller_def
    wg_code, wman = xlc_gpu.compile_gpu_source(
        """
        @export fn non_void_helper(x: f32) -> f32 { return x * 2.0 }
        @export fn k_rbf(out: i32[n], x: f32[n], tau: f32, n: usize) -> void {
            let u: u32 = valuation_rbf_ucut(tau)
            for i in 0..n { out[i] = valuation_rbf_keep_f32(x[i], u) }
        }
        @export fn k_chained(out: f32[m][n], x: f32[m][n], m: usize, n: usize) -> void {
            for i in 0..m {
                for j in 0..n {
                    out[i][j] = x[i][j] + 1.0
                }
            }
        }
        """,
        target="wgsl",
        skip_non_void=True,
    )
    assert [m["name"] for m in wman] == ["k_rbf", "k_chained"]
    assert "u + 2u" in wg_code
    assert "][" not in wg_code
    assert "skipped non-void @export fn non_void_helper" in wg_code


def test_xlc_jit_string_decorator_and_cache():
    with tempfile.TemporaryDirectory() as td:
        src = """
        @export
        fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
            for i in 0..n { out[i] = a * x[i] + y[i] }
        }
        """
        m1 = xlc.jit(src, cache_dir=td)
        m2 = xlc.jit(src, cache_dir=td)
        assert m1 is m2
        out = [0.0, 0.0, 0.0, 0.0]
        m1.saxpy(out, [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0], 2.0)
        assert out == [12.0, 24.0, 36.0, 48.0]

        @xlc.jit(cache_dir=td)
        def sq(x):
            """
            @export
            fn sq(x: f32) -> f32 { return x * x }
            """
        assert math.isclose(sq(3.5), 12.25)


def test_vscode_extension_scaffold_valid():
    ext = ROOT / "editors/vscode"
    for jf in ("package.json", "language-configuration.json", "syntaxes/xl.tmLanguage.json"):
        data = json.loads((ext / jf).read_text(encoding="utf-8"))
        assert data
    if _has_node():
        r = subprocess.run(["node", "--check", str(ext / "extension.js")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
