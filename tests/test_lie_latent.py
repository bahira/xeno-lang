"""Unit tests for runtime/xl_lie_so3.h and notebooks/xeno_lie_latent.py (MIT)."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import xeno_lie_latent as xll  # noqa: E402

HEADER = ROOT / "runtime" / "xl_lie_so3.h"


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for C99 header checks")
def test_c99_strict_and_macro_hygiene():
    tmpdir = Path(tempfile.mkdtemp(prefix="xl_lie_hygiene_"))
    try:
        src = tmpdir / "check.c"
        obj = tmpdir / "check.o"
        src.write_text('#include "xl_lie_so3.h"\nint main(void) { return 0; }\n', encoding="utf-8")
        cmd = [
            "gcc",
            "-c",
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DD=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
            f"-I{HEADER.parent}",
            str(src),
            "-o",
            str(obj),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"macro hygiene compile failed:\n{proc.stdout}\n{proc.stderr}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for C99 runtime tests")
def test_so3_step_special_angles_vs_numpy():
    rng = np.random.default_rng(101)
    dim = 64  # 21 blocks + 1 trailing scalar
    h = rng.standard_normal(dim).astype(np.float64)

    # theta = 0, theta = 1e-6, theta = pi, and random
    w_zero = np.zeros(dim, dtype=np.float64)
    w_tiny = np.full(dim, 1e-6 / math.sqrt(3.0), dtype=np.float64)
    w_pi = np.zeros(dim, dtype=np.float64)
    for b in range(dim // 3):
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis)
        w_pi[3 * b : 3 * b + 3] = math.pi * axis
    w_rand = rng.standard_normal(dim).astype(np.float64) * 2.0

    with xll.LieSO3CLib() as clib:
        for name, w in (("zero", w_zero), ("tiny_1e-6", w_tiny), ("pi", w_pi), ("random", w_rand)):
            for direction in (1, -1):
                c_out = clib.step_f64(h, w, direction=direction)
                ref = xll.numpy_block_so3_step_f64(h, w, direction=direction)
                np.testing.assert_allclose(c_out, ref, rtol=1e-13, atol=1e-13, err_msg=f"{name} dir={direction}")
                # Trailing scalar invariant
                assert c_out[-1] == h[-1]

                # FP32 parity against FP64 reference
                c32 = clib.step_f32(h.astype(np.float32), w.astype(np.float32), direction=direction)
                np.testing.assert_allclose(c32, ref.astype(np.float32), rtol=1e-5, atol=1e-5)

        # Zero angle is exact identity
        np.testing.assert_array_equal(clib.step_f64(h, w_zero, direction=1), h)

        # pi rotation around x-axis maps (0, 1, 2) -> (0, -1, -2)
        v_pi = np.array([0.0, 1.0, 2.0, 7.5], dtype=np.float64)
        wx_pi = np.array([math.pi, 0.0, 0.0, 99.0], dtype=np.float64)
        out_pi = clib.step_f64(v_pi, wx_pi, direction=1)
        np.testing.assert_allclose(out_pi, [0.0, -1.0, -2.0, 7.5], rtol=1e-14, atol=1e-14)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for C99 runtime tests")
def test_so3_norm_drift_k500_and_revnet_backtrack_k100():
    rng = np.random.default_rng(202)
    dim = 64
    h0 = rng.standard_normal(dim).astype(np.float64)
    w = rng.standard_normal(dim).astype(np.float64) * 0.9

    n_blk = dim // 3
    n_left = n_blk // 2
    n_right = n_blk - n_left
    dl, dr = n_left * 3, n_right * 3
    w_g = rng.standard_normal((dl, dr)) / math.sqrt(dr)
    b_g = rng.standard_normal(dl) * 0.3
    w_f = rng.standard_normal((dr, dl)) / math.sqrt(dl)
    b_f = rng.standard_normal(dr) * 0.3
    scale = 0.08

    with xll.LieSO3CLib() as clib:
        # K = 500 norm conservation for block SO(3) step
        h_cur = h0.copy()
        norm0 = float(np.linalg.norm(h0))
        for _ in range(500):
            h_cur = clib.step_f64(h_cur, w, direction=1)
        drift_k500 = abs(float(np.linalg.norm(h_cur)) - norm0)
        assert drift_k500 < 1e-12, f"K=500 norm drift too large: {drift_k500}"

        # Strong-coupling single-step exact invertibility (scale = 0.8)
        h_s1 = clib.revnet_step_f64(h0, w_g, b_g, w_f, b_f, 0.8)
        h_s1_inv = clib.revnet_inv_f64(h_s1, w_g, b_g, w_f, b_f, 0.8)
        assert float(np.linalg.norm(h_s1_inv - h0)) < 1e-14

        # K = 100 exact RevNet forward + inverse backtracking (non-chaotic scale=0.08)
        hr = h0.copy()
        for _ in range(100):
            hr = clib.revnet_step_f64(hr, w_g, b_g, w_f, b_f, scale)
        rev_drift = abs(float(np.linalg.norm(hr)) - norm0)
        assert rev_drift < 1e-12, f"K=100 RevNet norm drift too large: {rev_drift}"
        assert hr[-1] == h0[-1]
        for _ in range(100):
            hr = clib.revnet_inv_f64(hr, w_g, b_g, w_f, b_f, scale)
        bt_err = float(np.linalg.norm(hr - h0))
        assert bt_err < 1e-12, f"K=100 RevNet backtrack error too large: {bt_err}"

        # Error-code checks for invalid dim
        with pytest.raises(ValueError):
            clib.revnet_step_f64(np.zeros(300), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1), 0.5)
        with pytest.raises(ValueError):
            clib.revnet_inv_f64(np.zeros(0), np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1), 0.5)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for C99 runtime tests")
def test_so3_perm_f64_exact_identity():
    rng = np.random.default_rng(303)
    with xll.LieSO3CLib() as clib:
        for dim in (1, 3, 17, 64, 128):
            x = rng.standard_normal(dim).astype(np.float64)
            for shift in (0, 1, 7, dim, dim + 13):
                y = clib.perm_f64(x, shift, direction=1)
                z = clib.perm_f64(y, shift, direction=-1)
                np.testing.assert_array_equal(z, x)
                # Explicit spot check against numpy roll
                np.testing.assert_array_equal(y, np.roll(x, shift % dim))


def test_torch_rodrigues_zero_nan_and_finitediff():
    torch = pytest.importorskip("torch")
    block_so3_step_torch, _, _, _ = xll._build_torch_modules()

    torch.manual_seed(404)
    # 1. FP32 zero-NaN gradient at omega == 0
    v32 = torch.randn(4, 21, 3, dtype=torch.float32, requires_grad=True)
    w32 = torch.zeros(4, 21, 3, dtype=torch.float32, requires_grad=True)
    out32 = block_so3_step_torch(v32.reshape(4, 63), w32.reshape(4, 63), direction=1)
    loss32 = (out32 * torch.randn_like(out32)).sum()
    loss32.backward()
    assert torch.isfinite(w32.grad).all(), "NaN/Inf gradient at omega == 0 (FP32)"
    assert torch.isfinite(v32.grad).all(), "NaN/Inf v gradient at omega == 0 (FP32)"

    # 2. Finite-difference gradient check (FP64) at omega == 0 and random omega
    eps = 1e-6
    for label, w_init in (
        ("zero", torch.zeros(2, 12, dtype=torch.float64)),
        ("small", torch.full((2, 12), 1e-3, dtype=torch.float64)),
        ("random", torch.randn(2, 12, dtype=torch.float64) * 1.3),
    ):
        v = torch.randn(2, 12, dtype=torch.float64, requires_grad=True)
        w = w_init.clone().detach().requires_grad_(True)
        proj = torch.randn(2, 12, dtype=torch.float64)
        y = block_so3_step_torch(v, w, direction=1)
        loss = (y * proj).sum()
        loss.backward()
        assert torch.isfinite(w.grad).all(), f"non-finite grad for {label}"
        assert torch.isfinite(v.grad).all(), f"non-finite v grad for {label}"

        fd_w = torch.zeros_like(w)
        with torch.no_grad():
            for i in range(w.shape[0]):
                for j in range(w.shape[1]):
                    wp = w.clone()
                    wm = w.clone()
                    wp[i, j] += eps
                    wm[i, j] -= eps
                    lp = (block_so3_step_torch(v, wp, direction=1) * proj).sum()
                    lm = (block_so3_step_torch(v, wm, direction=1) * proj).sum()
                    fd_w[i, j] = (lp - lm) / (2.0 * eps)
        torch.testing.assert_close(w.grad, fd_w, rtol=1e-5, atol=1e-6)


def test_torch_revnet_roundtrip_k20():
    torch = pytest.importorskip("torch")
    _, BlockSO3RevNetStep, _, _ = xll._build_torch_modules()

    torch.manual_seed(505)
    for ctx_dim, hidden_dim in ((0, 0), (64, 128)):
        # Strong-coupling single-step exactness at scale=0.9
        step_hi = BlockSO3RevNetStep(dim=64, ctx_dim=ctx_dim, hidden_dim=hidden_dim, scale=0.9)
        h0 = torch.randn(8, 64, dtype=torch.float32)
        ctx = torch.randn(8, ctx_dim, dtype=torch.float32) if ctx_dim > 0 else None
        with torch.no_grad():
            h1 = step_hi(h0, ctx)
            e1 = float(torch.linalg.norm(step_hi.inverse(h1, ctx) - h0, dim=-1).max().item())
            assert e1 < 1e-5, f"ctx_dim={ctx_dim} 1-step error {e1} >= 1e-5"

        # K=20 exact backtracking in non-chaotic coupling regime (scale=0.1)
        step = BlockSO3RevNetStep(dim=64, ctx_dim=ctx_dim, hidden_dim=hidden_dim, scale=0.1)
        h = h0.clone()
        with torch.no_grad():
            for _ in range(20):
                h = step(h, ctx)
            # Exact norm conservation in FP32
            n0 = torch.linalg.norm(h0, dim=-1)
            n20 = torch.linalg.norm(h, dim=-1)
            assert float((n20 - n0).abs().max().item()) < 1e-5
            # Trailing scalar untouched
            torch.testing.assert_close(h[:, -1], h0[:, -1], rtol=0.0, atol=0.0)
            # Exact inverse backtracking over K=20
            for _ in range(20):
                h = step.inverse(h, ctx)
            err = float(torch.linalg.norm(h - h0, dim=-1).max().item())
            assert err < 1e-5, f"ctx_dim={ctx_dim} K=20 roundtrip error {err} >= 1e-5"
