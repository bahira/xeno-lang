"""v2.1 stdlib hardening, lib/nn.xl, lib/quant.xl, version parity, and script hygiene tests."""
from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
from lib import xenopy, xpv4py  # noqa: E402


def _compile_cdll(xl_path: Path, td: Path, extra_cflags: tuple[str, ...] = ()) -> ctypes.CDLL:
    code, _manifest, _sources = xlc.compile_path(str(xl_path))
    c_path = td / f"{xl_path.stem}.c"
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    so_path = td / f"{xl_path.stem}{ext}"
    c_path.write_text(code, encoding="utf-8")
    cmd = ["gcc", "-std=c11", "-O2", *extra_cflags, "-Wall", "-Wextra", "-Werror"]
    if sys.platform == "win32":
        cmd += ["-shared", "-static", "-Wl,--export-all-symbols"]
    else:
        cmd += ["-shared", "-fPIC"]
    cmd += ["-I", str(ROOT / "runtime"), str(c_path), "-lm", "-o", str(so_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"gcc failed for {xl_path.name}:\n{r.stderr}"
    return ctypes.CDLL(str(so_path))


def _fp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u16p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _u8p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _i8p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _i32p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def test_xl_h_version_2_0_0_and_libxl():
    hdr = (ROOT / "lib" / "xl.h").read_text(encoding="utf-8")
    maj = int(re.search(r"#define\s+XL_VERSION_MAJOR\s+(\d+)", hdr).group(1))
    min_ = int(re.search(r"#define\s+XL_VERSION_MINOR\s+(\d+)", hdr).group(1))
    pat = int(re.search(r"#define\s+XL_VERSION_PATCH\s+(\d+)", hdr).group(1))
    ver_str = re.search(r'#define\s+XL_VERSION_STRING\s+"([^"]+)"', hdr).group(1)
    assert (maj, min_, pat) == (2, 6, 1)
    assert ver_str == "2.6.1" == xlc.__version__

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        r = subprocess.run(
            [sys.executable, str(ROOT / "lib" / "build_libxl.py"), "--out", str(tdir)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        drv = tdir / "ver.c"
        exe = tdir / ("ver.exe" if os.name == "nt" else "ver")
        drv.write_text(
            '#include "xl.h"\n#include <stdio.h>\n'
            'int main(void){ printf("%s %u\\n", xl_version_string(), xl_version()); '
            'return (xl_version() == ((2u<<16)|(6u<<8)|1u)) ? 0 : 1; }\n',
            encoding="utf-8",
        )
        rc = subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "lib"), str(drv), str(tdir / "libxl.a"), "-lm", "-o", str(exe)],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, rc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        assert run.stdout.strip() == f"2.6.1 {(2 << 16) | (6 << 8) | 1}"


def test_tensor_empty_and_capacity_guards():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        code, _m, _s = xlc.compile_path(str(ROOT / "lib" / "tensor.xl"))
        (tdir / "tensor.c").write_text(code, encoding="utf-8")
        drv = tdir / "drv.c"
        drv.write_text(r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#define TCAP 256
typedef struct Tensor { size_t rows; size_t cols; float data[TCAP]; } Tensor;
bool xl_tensor_init(Tensor *t, size_t rows, size_t cols);
bool xl_tensor_add(Tensor *out, Tensor *a, Tensor *b);
bool xl_tensor_mul(Tensor *out, Tensor *a, Tensor *b);
bool xl_tensor_scale(Tensor *out, Tensor *a, float s);
bool xl_tensor_relu(Tensor *out, Tensor *a);
bool xl_tensor_softmax(Tensor *out, Tensor *a);
int main(void) {
    Tensor a, b, out;
    xl_tensor_init(&out, 1, 1);
    out.data[0] = 42.0f;

    /* (0, 0) and (1, 0) softmax must return false and leave out untouched */
    a.rows = 0; a.cols = 0;
    if (xl_tensor_softmax(&out, &a)) return 1;
    a.rows = 1; a.cols = 0;
    if (xl_tensor_softmax(&out, &a)) return 2;
    if (out.rows != 1 || out.cols != 1 || out.data[0] != 42.0f) return 3;

    /* (17, 16) > TCAP and overflowing shape must be rejected by all guarded ops */
    a.rows = 17; a.cols = 16; b.rows = 17; b.cols = 16;
    if (xl_tensor_softmax(&out, &a)) return 4;
    if (xl_tensor_add(&out, &a, &b)) return 5;
    if (xl_tensor_mul(&out, &a, &b)) return 6;
    if (xl_tensor_scale(&out, &a, 2.0f)) return 7;
    if (xl_tensor_relu(&out, &a)) return 8;

    a.rows = SIZE_MAX / 2 + 2; a.cols = 2; b.rows = a.rows; b.cols = 2;
    if (xl_tensor_softmax(&out, &a)) return 9;
    if (xl_tensor_add(&out, &a, &b)) return 10;
    if (xl_tensor_mul(&out, &a, &b)) return 11;
    if (xl_tensor_scale(&out, &a, 2.0f)) return 12;
    if (xl_tensor_relu(&out, &a)) return 13;

    /* valid (1, 3) still succeeds */
    xl_tensor_init(&a, 1, 3);
    a.data[0] = 0.0f; a.data[1] = 0.0f; a.data[2] = 0.0f;
    if (!xl_tensor_softmax(&out, &a)) return 14;
    return 0;
}
""", encoding="utf-8")
        exe = tdir / ("t_guard.exe" if os.name == "nt" else "t_guard")
        rc = subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "runtime"), str(tdir / "tensor.c"), str(drv), "-lm", "-o", str(exe)],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, rc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"guard check failed rc={run.returncode} {run.stdout} {run.stderr}"


def test_xpv4_and_xpv4py_order_validation():
    rng = np.random.default_rng(1)
    keys = rng.standard_normal((64, 8)).astype(np.float32)

    with pytest.raises(ValueError):
        xpv4py.Index(keys.ravel(), k=4, pages=1)
    with pytest.raises(ValueError):
        xpv4py.Index(np.zeros((0, 8), dtype=np.float32), k=4, pages=1)
    for bad_k in (0, -3, True, 1.5):
        with pytest.raises(ValueError):
            xpv4py.Index(keys, k=bad_k, pages=1)
    with pytest.raises(ValueError):
        xpv4py.Index(keys, k=4, pages=0)
    with pytest.raises(ValueError):
        xpv4py.Index(keys, k=4, pages=1, order=np.arange(63, dtype=np.int32))
    with pytest.raises(ValueError):
        xpv4py.Index(keys, k=4, pages=1, order=np.arange(64, dtype=np.float32))
    with pytest.raises(ValueError):
        xpv4py.Index(keys, k=4, pages=1, order=np.zeros(64, dtype=np.bool_))
    for bad_val in (-1, 64, 2**40):
        bad_order = np.arange(64, dtype=np.int64)
        bad_order[5] = bad_val
        with pytest.raises(ValueError):
            xpv4py.Index(keys, k=4, pages=1, order=bad_order)

    # C-level xpv4_reorder bounds check: negative and >= ROWS entries emit 0.0 safely
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_cdll(ROOT / "lib" / "xpv4.xl", Path(td))
        rows, dim = 1024, 64
        db_in = np.full((rows, dim), 3.5, dtype=np.float32)
        db_out = np.full((rows, dim), -99.0, dtype=np.float32)
        order = np.arange(rows, dtype=np.int32)
        order[0] = -1
        order[1] = rows
        order[2] = np.int32(-2147483648)
        order[3] = np.int32(2147483647)
        lib.xl_xpv4_reorder(_fp(db_out), _i32p(order), _fp(db_in))
        assert np.all(db_out[0:4] == 0.0)
        assert np.all(db_out[4:] == 3.5)


def test_kan_nan_guard_under_fast_math():
    with tempfile.TemporaryDirectory() as td:
        lib = _compile_cdll(
            ROOT / "lib" / "kan.xl",
            Path(td),
            extra_cflags=tuple(xlc.default_c_flags(fast_math=True)),
        )
        lut = np.linspace(-1.0, 2.0, 256, dtype=np.float32)
        x = np.zeros(256, dtype=np.float32)
        x[0] = np.nan
        x[1] = -np.nan
        x[2] = np.inf
        x[3] = -np.inf
        x[4] = 0.0
        x[5] = 255.0
        out = np.empty(256, dtype=np.float32)
        lib.xl_kan_lut256_f32(_fp(out), _fp(x), _fp(lut), ctypes.c_float(0.0), ctypes.c_float(1.0))
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert out[2] == lut[255]
        assert out[3] == lut[0]
        assert out[4] == lut[0]
        assert out[5] == lut[255]

        c0 = np.arange(64, dtype=np.float32)
        z = np.zeros(64, dtype=np.float32)
        out_c = np.empty(256, dtype=np.float32)
        lib.xl_kan_cubic_horner_f32(
            _fp(out_c), _fp(x), _fp(c0), _fp(z), _fp(z), _fp(z),
            ctypes.c_float(0.0), ctypes.c_float(1.0),
        )
        assert np.isnan(out_c[0])
        assert np.isnan(out_c[1])
        assert out_c[2] == c0[63]
        assert out_c[3] == c0[0]


def test_autodiff_non_scalar_backward_guard():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        code, _m, _s = xlc.compile_path(str(ROOT / "lib" / "autodiff.xl"))
        (tdir / "autodiff.c").write_text(code, encoding="utf-8")
        drv = tdir / "drv.c"
        drv.write_text(r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define TCAP 256
#define ADCAP 64
typedef struct Tensor { size_t rows; size_t cols; float data[TCAP]; } Tensor;
typedef struct ADNode { uint32_t op; size_t a; size_t b; Tensor val; Tensor adj; Tensor saved; } ADNode;
typedef struct Tape { size_t n; ADNode nodes[ADCAP]; } Tape;
void xl_tape_init(Tape *t);
size_t xl_ad_leaf(Tape *t, Tensor *x);
size_t xl_ad_add(Tape *t, size_t a, size_t b);
size_t xl_ad_sum(Tape *t, size_t a);
void xl_ad_backward(Tape *t);
bool xl_ad_grad(Tape *t, size_t i, Tensor *out);
int main(void) {
    static Tape t;
    Tensor x, g;
    x.rows = 2; x.cols = 2;
    for (int i = 0; i < 4; i++) x.data[i] = (float)(i + 1);

    /* First run valid scalar backward so adjoints are non-zero */
    xl_tape_init(&t);
    size_t a = xl_ad_leaf(&t, &x);
    size_t s = xl_ad_sum(&t, a);
    xl_ad_backward(&t);
    if (!xl_ad_grad(&t, s, &g) || g.data[0] != 1.0f) return 1;

    /* Append a non-scalar 2x2 op: ad_backward must zero stale grads and refuse to seed */
    size_t ns = xl_ad_add(&t, a, a);
    xl_ad_backward(&t);
    if (!xl_ad_grad(&t, ns, &g)) return 2;
    for (int i = 0; i < 4; i++) if (g.data[i] != 0.0f) return 3;
    if (!xl_ad_grad(&t, s, &g) || g.data[0] != 0.0f) return 4;
    if (!xl_ad_grad(&t, a, &g)) return 5;
    for (int i = 0; i < 4; i++) if (g.data[i] != 0.0f) return 6;

    /* Also test 0x0 tensor */
    Tensor empty; empty.rows = 0; empty.cols = 0;
    xl_tape_init(&t);
    size_t e = xl_ad_leaf(&t, &empty);
    xl_ad_backward(&t);
    if (!xl_ad_grad(&t, e, &g)) return 7;
    return 0;
}
""", encoding="utf-8")
        exe = tdir / ("ad_guard.exe" if os.name == "nt" else "ad_guard")
        rc = subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(ROOT / "runtime"), str(tdir / "autodiff.c"), str(drv), "-lm", "-o", str(exe)],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0, rc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"autodiff guard check failed rc={run.returncode}"


@pytest.mark.parametrize("mod,xl_name", [(xenopy, "xeno.xl"), (xpv4py, "xpv4.xl")])
def test_binding_cache_digest_tracks_version_and_runtime(mod, xl_name):
    with tempfile.TemporaryDirectory() as td:
        fake_root = Path(td)
        rt_dir = fake_root / "runtime"
        rt_dir.mkdir()
        rt_file = rt_dir / "xl_runtime.h"
        rt_file.write_text("/* v1 */\n", encoding="utf-8")
        xl_path = str(ROOT / "lib" / xl_name)
        flags = xlc.default_c_flags(fast_math=False)

        with mock.patch.object(mod, "ROOT", str(fake_root)):
            with mock.patch.object(xlc, "__version__", "2.0.0"):
                d_base = mod._cache_digest(xl_path, flags)
            with mock.patch.object(xlc, "__version__", "2.0.1"):
                d_ver = mod._cache_digest(xl_path, flags)
            rt_file.write_text("/* v2 */\n", encoding="utf-8")
            with mock.patch.object(xlc, "__version__", "2.0.0"):
                d_rt = mod._cache_digest(xl_path, flags)

        assert d_base != d_ver, f"{mod.__name__} cache digest ignored xlc.__version__"
        assert d_base != d_rt, f"{mod.__name__} cache digest ignored runtime/xl_runtime.h"
        assert d_ver != d_rt


def test_nn_stdlib_numpy_fp64_parity_and_wasm():
    nn_path = ROOT / "lib" / "nn.xl"
    ok_w, _ = xlc.has_wasm_toolchain()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        if ok_w:
            wres = xlc.compile_wasm_binary(nn_path.read_text(encoding="utf-8"), str(tdir / "nn.wasm"))
            assert wres["imports"] == 0

        lib = _compile_cdll(nn_path, tdir)
        rng = np.random.default_rng(42)

        for n in (1, 7, 32, 65):
            x = rng.standard_normal(n).astype(np.float32) * 2.5
            w = rng.standard_normal(n).astype(np.float32)
            b = rng.standard_normal(n).astype(np.float32)
            out = np.empty(n, dtype=np.float32)
            eps = np.float32(1e-5)

            # rmsnorm_f32
            lib.xl_rmsnorm_f32(_fp(out), _fp(x), _fp(w), ctypes.c_size_t(n), ctypes.c_float(float(eps)))
            xd = x.astype(np.float64)
            ref_rms = (xd / np.sqrt(np.mean(xd * xd) + float(eps)) * w.astype(np.float64)).astype(np.float32)
            np.testing.assert_allclose(out, ref_rms, rtol=1e-5, atol=1e-5)

            # layernorm_f32
            lib.xl_layernorm_f32(_fp(out), _fp(x), _fp(w), _fp(b), ctypes.c_size_t(n), ctypes.c_float(float(eps)))
            mu = np.mean(xd)
            var = np.mean((xd - mu) ** 2)
            ref_ln = ((xd - mu) / np.sqrt(var + float(eps)) * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)
            np.testing.assert_allclose(out, ref_ln, rtol=1e-5, atol=1e-5)

            # softmax_stable_f32 (with large shift to verify stability)
            xs = (x + np.float32(500.0)).astype(np.float32)
            lib.xl_softmax_stable_f32(_fp(out), _fp(xs), ctypes.c_size_t(n))
            xsd = xs.astype(np.float64)
            ex = np.exp(xsd - np.max(xsd))
            ref_sm = (ex / np.sum(ex)).astype(np.float32)
            np.testing.assert_allclose(out, ref_sm, rtol=1e-5, atol=1e-5)

            # gelu_f32
            lib.xl_gelu_f32(_fp(out), _fp(x), ctypes.c_size_t(n))
            ref_gelu = np.array(
                [0.5 * float(v) * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in xd],
                dtype=np.float32,
            )
            np.testing.assert_allclose(out, ref_gelu, rtol=1e-5, atol=1e-5)

            # swiglu_f32 (include extreme gate values)
            gate = x.copy()
            if n >= 2:
                gate[0] = -100.0
                gate[1] = 100.0
            up = rng.standard_normal(n).astype(np.float32)
            lib.xl_swiglu_f32(_fp(out), _fp(gate), _fp(up), ctypes.c_size_t(n))
            gd = gate.astype(np.float64)
            sig = np.where(gd >= 0.0, 1.0 / (1.0 + np.exp(-gd)), np.exp(np.minimum(gd, 0.0)) / (1.0 + np.exp(np.minimum(gd, 0.0))))
            ref_sw = (gd * sig * up.astype(np.float64)).astype(np.float32)
            np.testing.assert_allclose(out, ref_sw, rtol=1e-5, atol=1e-5)

        # n == 0 guards do not touch memory
        empty = np.zeros(0, dtype=np.float32)
        lib.xl_rmsnorm_f32(_fp(empty), _fp(empty), _fp(empty), ctypes.c_size_t(0), ctypes.c_float(1e-5))
        lib.xl_layernorm_f32(_fp(empty), _fp(empty), _fp(empty), _fp(empty), ctypes.c_size_t(0), ctypes.c_float(1e-5))
        lib.xl_softmax_stable_f32(_fp(empty), _fp(empty), ctypes.c_size_t(0))

        # rope_half_f32 (even head_dim, odd head_dim, invalid guard)
        for d, n_heads, pos, base in ((64, 2, 7, 10000.0), (14, 2, 3, 500000.0)):
            x = rng.standard_normal(d).astype(np.float32)
            out = np.full(d, -123.0, dtype=np.float32)
            lib.xl_rope_half_f32(
                _fp(out), _fp(x), ctypes.c_size_t(d), ctypes.c_size_t(n_heads),
                ctypes.c_size_t(pos), ctypes.c_float(base),
            )
            hd = d // n_heads
            half = hd // 2
            ref = x.astype(np.float64).copy()
            for hh in range(n_heads):
                off = hh * hd
                for i in range(half):
                    theta = pos * math.exp(-2.0 * i * math.log(base) / hd)
                    c, s = math.cos(theta), math.sin(theta)
                    a, b = ref[off + i], ref[off + i + half]
                    ref[off + i] = a * c - b * s
                    ref[off + i + half] = b * c + a * s
            np.testing.assert_allclose(out, ref.astype(np.float32), rtol=1e-5, atol=1e-5)

        sentinel = np.full(10, -7.0, dtype=np.float32)
        lib.xl_rope_half_f32(_fp(sentinel), _fp(sentinel), ctypes.c_size_t(10), ctypes.c_size_t(3), ctypes.c_size_t(1), ctypes.c_float(10000.0))
        assert np.all(sentinel == -7.0)
        lib.xl_rope_half_f32(_fp(sentinel), _fp(sentinel), ctypes.c_size_t(10), ctypes.c_size_t(2), ctypes.c_size_t(1), ctypes.c_float(0.0))
        assert np.all(sentinel == -7.0)

        # matvec_f32
        for m, n in ((1, 1), (5, 13), (17, 9)):
            w = rng.standard_normal((m, n)).astype(np.float32)
            x = rng.standard_normal(n).astype(np.float32)
            out = np.empty(m, dtype=np.float32)
            lib.xl_matvec_f32(_fp(out), _fp(w), _fp(x), ctypes.c_size_t(m), ctypes.c_size_t(n))
            ref = (w.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def _ref_bf16_pack(x: np.ndarray) -> np.ndarray:
    u = x.view(np.uint32)
    out = np.empty_like(u, dtype=np.uint16)
    for i, val in enumerate(u):
        vi = int(val)
        if (vi & 0x7F800000) == 0x7F800000 and (vi & 0x007FFFFF) != 0:
            out[i] = np.uint16((vi >> 16) | 0x0040)
        else:
            out[i] = np.uint16((vi + 0x7FFF + ((vi >> 16) & 1)) >> 16)
    return out


def test_quant_stdlib_bit_exact_and_wasm():
    q_path = ROOT / "lib" / "quant.xl"
    ok_w, _ = xlc.has_wasm_toolchain()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        if ok_w:
            wres = xlc.compile_wasm_binary(q_path.read_text(encoding="utf-8"), str(tdir / "quant.wasm"))
            assert wres["imports"] == 0

        lib = _compile_cdll(q_path, tdir)
        rng = np.random.default_rng(123)

        # f16 unpack: bit-exact across ALL 65,536 binary16 encodings
        all_h = np.arange(65536, dtype=np.uint16)
        got_f32 = np.empty(65536, dtype=np.float32)
        lib.xl_f16_unpack_f32(_fp(got_f32), _u16p(all_h), ctypes.c_size_t(65536))
        ref_f32 = all_h.view(np.float16).astype(np.float32)
        finite_or_inf = ~np.isnan(ref_f32)
        np.testing.assert_array_equal(got_f32[finite_or_inf].view(np.uint32), ref_f32[finite_or_inf].view(np.uint32))
        assert np.all(np.isnan(got_f32[~finite_or_inf]))
        assert np.array_equal(got_f32[~finite_or_inf].view(np.uint32) >> 31, all_h[~finite_or_inf] >> 15)

        # f16 pack: edge cases (subnormals, ties, overflow, +-0, +-inf, NaN) + random
        edges_u32 = np.array([
            0x00000000, 0x80000000,  # +0, -0
            0x7F800000, 0xFF800000,  # +inf, -inf
            0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001,  # quiet & signaling NaN
            0x33000000, 0x33000001, 0x33800000,  # 2^-25 (tie->0), 2^-25+eps (->subnorm 1), 2^-24
            0xB3000000, 0xB3800000,
            0x387FE000, 0x387FF000, 0x38800000,  # subnorm->normal RNE boundary
            0x477FE000, 0x477FEFFF, 0x477FF000, 0xC77FF000,  # 65504, <65520, tie->inf, -tie->-inf
            0x7F7FFFFF, 0xFF7FFFFF, 0x00000001,  # f32 max/min
        ], dtype=np.uint32)
        rand_f = (rng.standard_normal(4096) * (10.0 ** rng.uniform(-9, 6, 4096))).astype(np.float32)
        xs = np.concatenate([edges_u32.view(np.float32), rand_f])
        n = xs.size
        got_h = np.empty(n, dtype=np.uint16)
        lib.xl_f16_pack_f32(_u16p(got_h), _fp(xs), ctypes.c_size_t(n))
        ref_h = xs.astype(np.float16).view(np.uint16)
        is_nan = np.isnan(xs)
        np.testing.assert_array_equal(got_h[~is_nan], ref_h[~is_nan])
        assert np.all((got_h[is_nan] & 0x7E00) == 0x7E00)
        assert np.array_equal(got_h[is_nan] >> 15, xs[is_nan].view(np.uint32) >> 31)

        # bf16 pack & unpack: bit-exact incl. +-0, +-inf, NaN, ties, overflow
        got_bf = np.empty(n, dtype=np.uint16)
        lib.xl_bf16_pack_f32(_u16p(got_bf), _fp(xs), ctypes.c_size_t(n))
        np.testing.assert_array_equal(got_bf, _ref_bf16_pack(xs))
        got_bf_u = np.empty(n, dtype=np.float32)
        lib.xl_bf16_unpack_f32(_fp(got_bf_u), _u16p(got_bf), ctypes.c_size_t(n))
        np.testing.assert_array_equal(got_bf_u.view(np.uint32), got_bf.astype(np.uint32) << 16)

        # int8_sym_quant_f32 & dequant (half-away-from-zero, NaN->0, +-inf clamp, bad scale->0)
        qx = np.array([0.0, -0.0, 0.5, 1.5, -0.5, -1.5, 126.5, 200.0, -200.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        qi = np.empty(qx.size, dtype=np.int8)
        lib.xl_int8_sym_quant_f32(_i8p(qi), _fp(qx), ctypes.c_size_t(qx.size), ctypes.c_float(1.0))
        expected_qi = np.array([0, 0, 1, 2, -1, -2, 127, 127, -127, 0, 127, -127], dtype=np.int8)
        np.testing.assert_array_equal(qi, expected_qi)

        qf = np.empty(qx.size, dtype=np.float32)
        lib.xl_int8_sym_dequant_f32(_fp(qf), _i8p(qi), ctypes.c_size_t(qx.size), ctypes.c_float(0.25))
        np.testing.assert_array_equal(qf, qi.astype(np.float32) * np.float32(0.25))

        for bad_scale in (0.0, float("nan"), float("inf"), float("-inf")):
            qi_bad = np.full(qx.size, 7, dtype=np.int8)
            lib.xl_int8_sym_quant_f32(_i8p(qi_bad), _fp(qx), ctypes.c_size_t(qx.size), ctypes.c_float(bad_scale))
            assert np.all(qi_bad == 0)

        # q4_pack_u8 & q4_unpack_u8 (even, odd, clamping)
        for q_vals in (
            np.arange(-8, 8, dtype=np.int8),
            np.array([-12, -8, -1, 0, 1, 7, 15], dtype=np.int8),
        ):
            qn = q_vals.size
            qm = (qn + 1) // 2
            packed = np.empty(qm, dtype=np.uint8)
            unpacked = np.empty(qn, dtype=np.int8)
            lib.xl_q4_pack_u8(_u8p(packed), _i8p(q_vals), ctypes.c_size_t(qm), ctypes.c_size_t(qn))
            lib.xl_q4_unpack_u8(_i8p(unpacked), _u8p(packed), ctypes.c_size_t(qm), ctypes.c_size_t(qn))
            np.testing.assert_array_equal(unpacked, np.clip(q_vals, -8, 7))


def test_script_hygiene():
    build_examples_dir = ROOT / "build" / "examples"
    bench_build_dir = ROOT / "bench" / "build"
    had_ex = build_examples_dir.exists()
    had_bb = bench_build_dir.exists()

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        ex_out = tdir / "ex"
        r1 = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "build.py"), "hello", "--out", str(ex_out)],
            capture_output=True, text=True,
        )
        assert r1.returncode == 0, r1.stdout + r1.stderr
        assert (ex_out / ("hello.exe" if os.name == "nt" else "hello")).is_file()

        wg_out = tdir / "wg"
        r2 = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "webgpu_sweep.py"), "--out", str(wg_out)],
            capture_output=True, text=True,
        )
        assert r2.returncode == 0, r2.stdout + r2.stderr
        suffix = ".exe" if os.name == "nt" else ""
        assert (wg_out / f"webgpu_bench_cpu_65536{suffix}").is_file()
        if os.name != "nt":
            assert not (wg_out / "webgpu_bench_cpu_65536.exe").exists()

    if not had_ex:
        assert not build_examples_dir.exists()
    if not had_bb:
        assert not bench_build_dir.exists()

    dgx = (ROOT / "tools" / "dgx_spark_bench.sh").read_text(encoding="utf-8")
    assert "XL v2.6.1" in dgx and "XL v1.6.0" not in dgx
