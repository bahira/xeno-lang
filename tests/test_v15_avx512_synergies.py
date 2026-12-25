"""Tests for XL v1.5: AVX-512F, direct vpternlogd, @spear_fast, @parallel_det, @verify_freivalds."""
from __future__ import annotations

import ctypes
import hashlib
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

RUNTIME_DIR = ROOT / "runtime"


def _has_avx512f() -> bool:
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def _compile_so(xl_src: str, tmpdir: Path, name: str = "mod", extra_flags: list[str] | None = None,
                cc: str = "gcc") -> tuple[Path, str]:
    c_code, _ = xlc.compile_source(xl_src)
    c_path = tmpdir / f"{name}.c"
    so_path = tmpdir / f"lib{name}.so"
    c_path.write_text(c_code, encoding="utf-8")
    flags = [cc, "-shared", "-fPIC", "-O3", f"-I{RUNTIME_DIR}", str(c_path), "-o", str(so_path), "-lm"]
    if extra_flags:
        flags.extend(extra_flags)
    res = subprocess.run(flags, capture_output=True, text=True)
    assert res.returncode == 0, f"compile failed:\n{res.stderr}\n--- C ---\n{c_code[:2000]}"
    return so_path, c_code


def test_v15_version_and_attrs():
    assert tuple(int(p) for p in xlc.__version__.split(".")[:2]) >= (1, 5)
    for bad in (
        "@spear_fast(1)\n@export\nfn f(x: f32) -> f32 { return x; }",
        "@parallel_det(1, 2)\n@export\nfn f(x: f32) -> f32 { return x; }",
        "@verify_freivalds(8, 8)\n@export\nfn f(c: f32[8,8], a: f32[8,8], b: f32[8,8]) {}",
    ):
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)


def test_v15_avx512_ternlog_parity_and_isa():
    src = """
    @export
    fn logic_circuit(a: u32[1027], b: u32[1027], c: u32[1027], out: u32[1027]) {
        for i in 0..1027 {
            let maj = ternlog_u32(a[i], b[i], c[i], 0xE8);
            let par = ternlog_u32(a[i], b[i], c[i], 0x96);
            out[i] = ternlog_u32(maj, par, ~a[i], 0x6E);
        }
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "_mm512_ternarylogic_epi32" in c_code
    assert "__AVX512F__" in c_code

    if not (_has_avx512f() and shutil.which("gcc")):
        pytest.skip("AVX-512F or gcc unavailable")

    with tempfile.TemporaryDirectory() as td:
        so, _ = _compile_so(src, Path(td), "tl", ["-mavx512f"])
        dis = subprocess.run(["objdump", "-d", str(so)], capture_output=True, text=True).stdout
        assert "vpternlogd" in dis
        assert "zmm" in dis

        lib = ctypes.CDLL(str(so))
        lib.xl_logic_circuit.argtypes = [ctypes.c_void_p] * 4
        n = 1027
        a = (ctypes.c_uint32 * n)(*[(i * 2654435761) & 0xFFFFFFFF for i in range(n)])
        b = (ctypes.c_uint32 * n)(*[((i + 7) * 2246822519) & 0xFFFFFFFF for i in range(n)])
        c = (ctypes.c_uint32 * n)(*[((i * 3 + 13) * 3266489917) & 0xFFFFFFFF for i in range(n)])
        out = (ctypes.c_uint32 * n)()
        lib.xl_logic_circuit(a, b, c, out)

        def ref(x, y, z, imm8):
            r = 0
            for bit in range(32):
                ai = (x >> bit) & 1
                bi = (y >> bit) & 1
                ci = (z >> bit) & 1
                idx = (ai << 2) | (bi << 1) | ci
                if (imm8 >> idx) & 1:
                    r |= 1 << bit
            return r

        for i in range(n):
            maj = ref(a[i], b[i], c[i], 0xE8)
            par = ref(a[i], b[i], c[i], 0x96)
            exp = ref(maj, par, (~a[i]) & 0xFFFFFFFF, 0x6E)
            assert out[i] == exp, f"mismatch at {i}: got {out[i]:#x}, want {exp:#x}"


def test_v15_spear_fast_zero_transcendentals_and_zmm():
    src = """
    @spear_fast
    @export
    fn gelu_vec(x: f32[1024], y: f32[1024]) {
        for i in 0..1024 {
            y[i] = gelu_fast(x[i]);
        }
    }

    @spear_fast
    @export
    fn act_scalar(x: f32) -> f32 {
        return tanh(x) + erf(x);
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "xl_vspear_gelu_quintic_512" in c_code
    assert "xl_spear_tanh_v2_f32" in c_code
    assert "xl_spear_erf_v2_f32" in c_code

    if not (_has_avx512f() and shutil.which("gcc")):
        pytest.skip("AVX-512F or gcc unavailable")

    with tempfile.TemporaryDirectory() as td:
        so, _ = _compile_so(src, Path(td), "sf", ["-mavx512f", "-mfma"])
        nm_out = subprocess.run(["nm", "-u", str(so)], capture_output=True, text=True).stdout
        for forbidden in ("tanhf", "erff", "expf"):
            assert forbidden not in nm_out, f"unexpected libm call {forbidden} in {nm_out}"
        dis = subprocess.run(["objdump", "-d", str(so)], capture_output=True, text=True).stdout
        assert "zmm" in dis

        lib = ctypes.CDLL(str(so))
        lib.xl_gelu_vec.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.xl_act_scalar.argtypes = [ctypes.c_float]
        lib.xl_act_scalar.restype = ctypes.c_float

        n = 1024
        xs = (ctypes.c_float * n)(*[-4.0 + 8.0 * i / (n - 1) for i in range(n)])
        ys = (ctypes.c_float * n)()
        lib.xl_gelu_vec(xs, ys)
        max_err = 0.0
        for i in range(n):
            x = xs[i]
            exact = 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
            max_err = max(max_err, abs(ys[i] - exact))
        assert max_err <= 0.018, f"gelu_quintic L_inf too high: {max_err}"

        for x in (-2.5, -1.0, 0.0, 0.7, 2.2):
            got = lib.xl_act_scalar(x)
            ref = math.tanh(x) + math.erf(x)
            assert abs(got - ref) < 1e-3, f"act_scalar({x}): got {got}, ref {ref}"


def test_v15_parallel_det_bit_exact_1t_vs_4t():
    src = """
    @parallel_det(4)
    @export
    fn dot_det(a: f32[4099], b: f32[4099]) -> f32 {
        let s: f32 = 0.0;
        for i in 0..4099 {
            s += a[i] * b[i];
        }
        return s;
    }

    @parallel_det(4)
    @export
    fn matmul_det(c: f32[64][64], a: f32[64][64], b: f32[64][64]) {
        for i in 0..64 {
            for j in 0..64 {
                let s: f32 = 0.0;
                for k in 0..64 {
                    s += a[i, k] * b[k, j];
                }
                c[i, j] = s;
            }
        }
    }
    """
    c_code, _ = xlc.compile_source(src)
    assert "#pragma omp parallel for schedule(static)" in c_code
    assert "_sh_acc" in c_code

    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")

    with tempfile.TemporaryDirectory() as td:
        flags = ["-fno-fast-math", "-fopenmp"]
        if _has_avx512f():
            flags.append("-mavx512f")
        so, _ = _compile_so(src, Path(td), "pd", flags)

        runner = f"""
import ctypes, hashlib, json
lib = ctypes.CDLL({str(so)!r})
lib.xl_dot_det.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.xl_dot_det.restype = ctypes.c_float
lib.xl_matmul_det.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
n = 4099
a = (ctypes.c_float * n)(*[((i * 17 % 101) - 50) * 0.03125 for i in range(n)])
b = (ctypes.c_float * n)(*[((i * 31 % 97) - 48) * 0.015625 for i in range(n)])
d = ctypes.c_float(lib.xl_dot_det(a, b))
ma = (ctypes.c_float * (64*64))(*[((i * 7 % 43) - 21) * 0.05 for i in range(64*64)])
mb = (ctypes.c_float * (64*64))(*[((i * 13 % 41) - 20) * 0.05 for i in range(64*64)])
mc = (ctypes.c_float * (64*64))()
lib.xl_matmul_det(mc, ma, mb)
print(json.dumps({{
    "dot_hex": bytes(d).hex(),
    "mm_sha": hashlib.sha256(bytes(mc)).hexdigest(),
}}))
"""
        env1 = dict(os.environ, OMP_NUM_THREADS="1")
        env4 = dict(os.environ, OMP_NUM_THREADS="4")
        r1 = subprocess.run([sys.executable, "-c", runner], env=env1, capture_output=True, text=True, check=True)
        r4 = subprocess.run([sys.executable, "-c", runner], env=env4, capture_output=True, text=True, check=True)
        assert r1.stdout.strip() == r4.stdout.strip(), f"1T != 4T: {r1.stdout} vs {r4.stdout}"


def test_v15_verify_freivalds_pass_and_tamper():
    src = """
    @verify_freivalds
    @export
    fn gemm_ok(c: f32[32][32], a: f32[32][32], b: f32[32][32]) {
        for i in 0..32 {
            for j in 0..32 {
                let s: f32 = 0.0;
                for k in 0..32 {
                    s += a[i, k] * b[k, j];
                }
                c[i, j] = s;
            }
        }
    }

    @verify_freivalds(32, 32, 32)
    @export
    fn gemm_tamper(c: f32[32][32], a: f32[32][32], b: f32[32][32]) {
        for i in 0..32 {
            for j in 0..32 {
                let s: f32 = 0.0;
                for k in 0..32 {
                    s += a[i, k] * b[k, j];
                }
                c[i, j] = s;
            }
        }
        c[5, 7] = c[5, 7] + 1.0;
    }

    @export
    fn fv_reset() {
        fv_reset_noop();
    }
    """
    # Wrap stats accessors via a tiny C shim in the same TU
    core = src.split("@export\n    fn fv_reset")[0]
    if not shutil.which("gcc"):
        pytest.skip("gcc unavailable")
    with tempfile.TemporaryDirectory() as td:
        c_code, _ = xlc.compile_source(core)
        assert "xl_freivalds_verify_f32(c, a, b, 32, 32, 32, 2, 2e-6f);" in c_code
        shim = c_code + """
XL_EXPORT void test_fv_reset(void) { xl_reset_freivalds_stats(); }
XL_EXPORT int64_t test_fv_passed(void) { return xl_get_freivalds_passed(); }
XL_EXPORT int64_t test_fv_failed(void) { return xl_get_freivalds_failed(); }
"""
        c_path = Path(td) / "fv.c"
        so_path = Path(td) / "libfv.so"
        c_path.write_text(shim, encoding="utf-8")
        flags = ["gcc", "-shared", "-fPIC", "-O3", f"-I{RUNTIME_DIR}", str(c_path), "-o", str(so_path), "-lm"]
        if _has_avx512f():
            flags.append("-mavx512f")
        res = subprocess.run(flags, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

        lib = ctypes.CDLL(str(so_path))
        lib.xl_gemm_ok.argtypes = [ctypes.c_void_p] * 3
        lib.xl_gemm_tamper.argtypes = [ctypes.c_void_p] * 3
        lib.test_fv_passed.restype = ctypes.c_int64
        lib.test_fv_failed.restype = ctypes.c_int64

        n = 32 * 32
        a = (ctypes.c_float * n)(*[((i * 5 % 19) - 9) * 0.1 for i in range(n)])
        b = (ctypes.c_float * n)(*[((i * 11 % 23) - 11) * 0.1 for i in range(n)])
        c = (ctypes.c_float * n)()
        lib.test_fv_reset()
        lib.xl_gemm_ok(c, a, b)
        assert lib.test_fv_passed() == 1
        assert lib.test_fv_failed() == 0

        lib.xl_gemm_tamper(c, a, b)
        assert lib.test_fv_passed() == 1
        assert lib.test_fv_failed() == 1


def test_v15_wasm32_zero_imports():
    if not (shutil.which("clang") and shutil.which("wasm-ld") and shutil.which("node")):
        pytest.skip("clang/wasm-ld/node unavailable")
    rt_dir = Path("/home/antigravity/repos/xeno-arch/native")
    if not (rt_dir / "xl_runtime.h").exists():
        pytest.skip("dual-mode xl_runtime.h not found")
    src = """
    @spear_fast
    @export
    fn gelu64(x: f32[64], y: f32[64]) {
        for i in 0..64 {
            y[i] = gelu_fast(x[i]);
        }
    }
    """
    c_code, _ = xlc.compile_source(src)
    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "w.c"
        o_path = Path(td) / "w.o"
        w_path = Path(td) / "w.wasm"
        c_path.write_text(c_code, encoding="utf-8")
        r1 = subprocess.run([
            "clang", "--target=wasm32-unknown-unknown", "-O3", "-ffreestanding", "-nostdlib",
            f"-I{rt_dir}", "-c", str(c_path), "-o", str(o_path),
        ], capture_output=True, text=True)
        assert r1.returncode == 0, r1.stderr
        r2 = subprocess.run([
            "wasm-ld", "--no-entry", "--export-dynamic", "--allow-undefined",
            str(o_path), "-o", str(w_path),
        ], capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr
        js = f"""
const fs = require('fs');
const mod = new WebAssembly.Module(fs.readFileSync({str(w_path)!r}));
const imps = WebAssembly.Module.imports(mod);
if (imps.length !== 0) {{ console.error('IMPORTS:', imps); process.exit(1); }}
console.log('OK_ZERO_IMPORTS');
"""
        r3 = subprocess.run(["node", "-e", js], capture_output=True, text=True)
        assert r3.returncode == 0 and "OK_ZERO_IMPORTS" in r3.stdout, r3.stderr + r3.stdout
