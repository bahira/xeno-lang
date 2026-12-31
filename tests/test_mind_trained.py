"""CI-safe tests for runtime/xl_mind_loop.h and notebooks/xeno_mind_trained.py.

Pure NumPy + gcc (no torch required for core tests). Covers:
  - Strict ISO C99 (-std=c99 -Wall -Wextra -Wpedantic -Werror) & macro hygiene.
  - GPR-only compile check for xl_tans11.h (-mno-sse -mno-mmx on x86_64).
  - Invalid-argument & null guards on xl_mind_halt_init / step / quantize.
  - CertStop-K trigger (XL_MIND_HALT_CERTSTOP).
  - Sterile 2-cycle & 3-cycle tANS-11 lag-XOR interception (XL_MIND_HALT_CYCLE_TANS).
  - Active non-repeating pseudo-random trajectory runs to XL_MIND_HALT_MAX_STEPS.
  - Integration test with XLModel.think_latent_cert and xl_mind_loop.h parity.
  - Optional torch smoke test (skipped when torch is not installed).
"""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "notebooks"))

import models_xl  # noqa: E402
import xeno_mind_lab as xmlab  # noqa: E402
import xeno_mind_trained as xmt  # noqa: E402

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@pytest.fixture(scope="module")
def ctrl():
    with xmt.MindLoopController() as c:
        yield c


def test_strict_c99_and_macro_hygiene() -> None:
    tmpdir = tempfile.mkdtemp(prefix="xl_mind_loop_hygiene_")
    try:
        src = Path(tmpdir) / "hygiene.c"
        so_default = Path(tmpdir) / "default.so"
        so_hygiene = Path(tmpdir) / "hygiene.so"
        src.write_text(xmt.MIND_LOOP_WRAPPER_C, encoding="utf-8")

        base_cmd = [
            "gcc",
            "-O3",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-shared",
            "-fPIC",
            "-I",
            str(REPO_ROOT / "runtime"),
            str(src),
        ]
        p1 = subprocess.run(
            base_cmd + ["-lm", "-o", str(so_default)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, f"strict C99 compile failed: {p1.stderr}"

        hygiene_flags = [
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DD=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
        ]
        p2 = subprocess.run(
            base_cmd + hygiene_flags + ["-lm", "-o", str(so_hygiene)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, f"macro-hygiene compile failed: {p2.stderr}"

        if platform.machine().lower() in ("x86_64", "amd64"):
            tans_src = Path(tmpdir) / "tans_only.c"
            tans_obj = Path(tmpdir) / "tans_only.o"
            tans_src.write_text(
                '#include "xl_tans11.h"\n'
                "int xl_tans_smoke(const uint8_t *s, size_t n, uint8_t *o, size_t c, size_t *ol) {\n"
                "    (void)(&xl_tans11_decompress);\n"
                "    return xl_tans11_compress(s, n, o, c, ol);\n"
                "}\n",
                encoding="utf-8",
            )
            p3 = subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-Werror",
                    "-mno-sse",
                    "-mno-mmx",
                    "-I",
                    str(REPO_ROOT / "runtime"),
                    "-c",
                    str(tans_src),
                    "-o",
                    str(tans_obj),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            assert p3.returncode == 0, f"xl_tans11 -mno-sse -mno-mmx failed: {p3.stderr}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_init_invalid_args_and_null_guards(ctrl: xmt.MindLoopController) -> None:
    st = ctrl.new_state()
    assert ctrl.init(None, 64, 6, 1.0, 0.5) == -1
    assert ctrl.init(st, 0, 6, 1.0, 0.5) == -1
    assert ctrl.init(st, 257, 6, 1.0, 0.5) == -1
    assert ctrl.init(st, 64, 0, 1.0, 0.5) == -1
    assert ctrl.init(st, 64, -3, 1.0, 0.5) == -1
    assert ctrl.init(st, 64, 6, -0.01, 0.5) == -1
    assert ctrl.init(st, 64, 6, math.nan, 0.5) == -1
    assert ctrl.init(st, 64, 6, 1.0, 0.0) == -1
    assert ctrl.init(st, 64, 6, 1.0, -0.5) == -1
    assert ctrl.init(st, 64, 6, 1.0, math.inf) == -1

    # Valid init then null guards on step
    assert ctrl.init(st, 64, 6, 1.0, 0.5) == 0
    vec = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    assert ctrl.step(None, vec, 0.0, 1.0) == -1
    assert ctrl.step(st, None, 0.0, 1.0) == -1

    # Constant vector quantization maps cleanly to 128
    const_vec = np.full(64, 3.14, dtype=np.float32)
    q_const = ctrl.quantize(const_vec)
    assert q_const.shape == (64,)
    assert np.all(q_const == 128)


def test_certstop_trigger(ctrl: xmt.MindLoopController) -> None:
    st = ctrl.new_state()
    rng = np.random.default_rng(11)
    assert ctrl.init(st, 64, 6, 2.0, 0.5) == 0

    h0 = rng.standard_normal(64).astype(np.float32)
    h1 = rng.standard_normal(64).astype(np.float32)

    # step=0 must NOT trigger CertStop even when r_cert >> alpha * delta
    r0 = ctrl.step(st, h0, 0.0, 100.0)
    assert r0 == xmt.XL_MIND_RUNNING

    # step=1 with r_cert (5.0) > alpha (2.0) * delta (1.0) triggers CertStop-K
    r1 = ctrl.step(st, h1, 1.0, 5.0)
    assert r1 == xmt.XL_MIND_HALT_CERTSTOP
    info = ctrl.stats(st)
    assert info["halt_reason"] == xmt.XL_MIND_HALT_CERTSTOP
    assert info["step"] == 2
    assert math.isclose(info["last_delta"], 1.0, rel_tol=1e-5)
    assert math.isclose(info["last_r_cert"], 5.0, rel_tol=1e-5)


@pytest.mark.parametrize("period,expected_halt_idx", [(2, 2), (3, 3)])
def test_tans11_sterile_cycle_halt(
    ctrl: xmt.MindLoopController, period: int, expected_halt_idx: int
) -> None:
    st = ctrl.new_state()
    rng = np.random.default_rng(100 + period)
    basis = [rng.standard_normal(64).astype(np.float32) * 3.0 for _ in range(period)]
    assert ctrl.init(st, 64, 12, 1.0, 0.65) == 0

    halted_idx = -1
    reason = xmt.XL_MIND_RUNNING
    for idx in range(12):
        h_curr = basis[idx % period]
        # Large L2 delta and zero r_cert so CertStop-K cannot trigger.
        reason = ctrl.step(st, h_curr, 10.0, 0.0)
        if reason != xmt.XL_MIND_RUNNING:
            halted_idx = idx
            break

    assert reason == xmt.XL_MIND_HALT_CYCLE_TANS
    assert halted_idx == expected_halt_idx
    info = ctrl.stats(st)
    assert info["step"] == expected_halt_idx + 1
    assert info["last_lag_bytes"] == 10  # XT11 constant-zero frame (8 + 2)
    assert info["last_lag_ratio"] <= 0.65


def test_active_nonrepeating_trajectory_no_false_halt(ctrl: xmt.MindLoopController) -> None:
    st = ctrl.new_state()
    rng = np.random.default_rng(2026)
    k_max = 10
    assert ctrl.init(st, 64, k_max, 1.0, 0.65) == 0

    reasons = []
    for idx in range(k_max):
        h_curr = rng.standard_normal(64).astype(np.float32) * 2.0
        reasons.append(ctrl.step(st, h_curr, 5.0, 0.0))

    assert reasons[:-1] == [xmt.XL_MIND_RUNNING] * (k_max - 1)
    assert reasons[-1] == xmt.XL_MIND_HALT_MAX_STEPS
    info = ctrl.stats(st)
    assert info["halt_reason"] == xmt.XL_MIND_HALT_MAX_STEPS
    assert info["step"] == k_max


def test_integration_with_xlmodel_think_latent_cert(ctrl: xmt.MindLoopController) -> None:
    cfg = xmt.xeno_mind_config()
    weights = models_xl.random_weights(cfg, seed=7)
    emb = weights[: cfg.V * cfg.D].reshape(cfg.V, cfg.D).copy()
    xm = models_xl.XLModel(cfg, weights, dtype="f32", openmp=False)
    st = ctrl.new_state()
    try:
        rng = np.random.default_rng(77)
        alpha_cert = 0.5
        alpha_loop = 1.0 / alpha_cert
        k_max = 6

        for _ in range(8):
            plen = int(rng.integers(3, 10))
            prompt = rng.integers(0, cfg.V, size=plen).tolist()

            # Fused C99 CertStop-K
            xm.kc.fill(0.0)
            xm.vc.fill(0.0)
            xm.cc.fill(0.0)
            xm.prefill(prompt)
            fused_lg, fused_k = xm.think_latent_cert(
                xm.hn, plen, k_max, alpha=alpha_cert
            )

            # Step-by-step unified xl_mind_loop.h controller
            assert ctrl.init(st, cfg.D, k_max + 1, alpha_loop, 0.65) == 0
            xm.kc.fill(0.0)
            xm.vc.fill(0.0)
            xm.cc.fill(0.0)
            lg0 = xm.prefill(prompt)
            h_prev = xm.hn.copy()
            y1_prev, _, _, r0 = xmlab.cauchy_schwarz_cert_radius(lg0, emb)
            assert ctrl.step(st, h_prev, 0.0, r0) == xmt.XL_MIND_RUNNING

            loop_k = 0
            loop_lg = lg0
            last_reason = xmt.XL_MIND_RUNNING
            for k in range(1, k_max + 1):
                h_k = xm.step_embed(h_prev, plen + k - 1, compute_logits=False)
                lg_k = xm.project_logits(h_k)
                delta_k = float(np.linalg.norm(h_k - h_prev))
                y1_k, _, _, r_k = xmlab.cauchy_schwarz_cert_radius(lg_k, emb)
                eff_r = r_k if y1_k == y1_prev else 0.0
                last_reason = ctrl.step(st, h_k, delta_k, eff_r)
                loop_k = k
                loop_lg = lg_k
                if last_reason != xmt.XL_MIND_RUNNING:
                    break
                h_prev = h_k
                y1_prev = y1_k

            assert last_reason != xmt.XL_MIND_HALT_CYCLE_TANS
            assert loop_k == fused_k
            assert float(np.abs(loop_lg - fused_lg).max()) < 1e-5
    finally:
        xm.close()


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_export_smoke() -> None:
    import latent_thought_lab as ltl
    import torch

    torch.set_num_threads(1)
    cfg = xmt.xeno_mind_config()
    model, info = xmt._train_model(
        cfg, cot_steps=2, cot_bs=8, lat_steps=2, lat_bs=8, seed=1
    )
    assert info["n_params"] == 149824
    weights = ltl.export_to_models_xl_weights(model, cfg)
    xm = models_xl.XLModel(cfg, weights, dtype="f32", openmp=False)
    try:
        ev = ltl.gen_chains_batch(2, np.random.default_rng(9), hops_choices=(1,), n_edges=6)
        p_list = ev[0][0].tolist()
        xm.prefill(p_list)
        xl_lg = xm.think_latent(xm.hn, len(p_list), 2, compute_logits=True)
        model.eval()
        with torch.no_grad():
            pt_lg, _, _ = model.forward_latent(ev[0][:1], 2)
        assert float(np.abs(xl_lg - pt_lg[0].numpy()).max()) < 1e-4
    finally:
        xm.close()
