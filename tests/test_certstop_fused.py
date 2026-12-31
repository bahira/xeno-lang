"""Unit tests for fused XL CertStop-K (XLModel.think_latent_cert).

Pure NumPy + gcc (no torch required). Verifies exact k_stop and <1e-5 logit
parity against xeno_mind_lab.adaptive_think_cert across f32/bf16 and tied/untied
configs (including QD != D), k_max=0 identity, restrict-alias safety, duplicate
LM-head row tie handling, and bounds/alpha validation.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import models_xl  # noqa: E402
import xeno_mind_lab as xmlab  # noqa: E402


def _lm_matrix_f32(xm: models_xl.XLModel) -> np.ndarray:
    lm = xm.off["LM"]
    n = xm.c.V * xm.c.D
    sl = xm.weights[lm : lm + n]
    if xm.dtype == "bf16":
        return models_xl.bf16_u16_to_f32(sl).reshape(xm.c.V, xm.c.D)
    return np.array(sl, dtype=np.float32, copy=True).reshape(xm.c.V, xm.c.D)


def _reset_cache(xm: models_xl.XLModel) -> None:
    xm.kc.fill(0.0)
    xm.vc.fill(0.0)
    xm.cc.fill(0.0)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@pytest.mark.parametrize(
    "cfg",
    [
        models_xl.Config(
            name="cert-g64",
            D=64,
            NH=4,
            NKV=2,
            HD=64,  # QD=256 != D=64
            FF=128,
            V=32,
            NL=2,
            SMAX=64,
            bias=False,
            tied=True,
            eps=1e-5,
            theta=10000.0,
        ),
        models_xl.Config(
            name="cert-d32-untied",
            D=32,
            NH=2,
            NKV=1,
            HD=16,
            FF=64,
            V=32,
            NL=2,
            SMAX=32,
            bias=True,
            tied=False,
            eps=1e-6,
            theta=10000.0,
        ),
    ],
)
def test_think_latent_cert_parity_vs_python(cfg: models_xl.Config, dtype: str):
    w_f32 = models_xl.random_weights(cfg, seed=42 if cfg.D == 64 else 17)
    w = models_xl.f32_to_bf16_u16(w_f32) if dtype == "bf16" else w_f32

    xm_ref = models_xl.XLModel(cfg, w, dtype=dtype, openmp=False)
    xm_fused = models_xl.XLModel(cfg, w, dtype=dtype, openmp=False)
    try:
        lm_mat = _lm_matrix_f32(xm_ref)
        rng = np.random.default_rng(123)
        saw_early_stop = False
        saw_full_run = False
        max_abs = 0.0

        for alpha in (0.0, 0.5, 50.0):
            for _ in range(8):
                plen = int(rng.integers(2, 8))
                prompt = rng.integers(0, cfg.V, size=plen).tolist()
                k_max = 7

                res = xmlab.adaptive_think_cert(
                    xm_ref, prompt, lm_mat, k_max=k_max, alpha=alpha
                )
                ref_k = int(res["k_stop"])
                ref_lg = xm_ref.logits.copy()
                ref_hn = xm_ref.hn.copy()

                _reset_cache(xm_fused)
                xm_fused.prefill(prompt)
                fused_lg, fused_k = xm_fused.think_latent_cert(
                    xm_fused.hn, len(prompt), k_max, alpha=alpha
                )

                assert fused_k == ref_k, (
                    f"cfg={cfg.name} dtype={dtype} alpha={alpha}: "
                    f"k_stop mismatch fused={fused_k} vs ref={ref_k}"
                )
                diff = float(np.abs(fused_lg - ref_lg).max())
                max_abs = max(max_abs, diff)
                assert diff < 1e-5, f"logit max_abs={diff} >= 1e-5"
                assert float(np.abs(xm_fused.hn - ref_hn).max()) < 1e-5
                assert np.allclose(xm_fused.kc, xm_ref.kc, atol=1e-6, rtol=1e-6)
                assert np.allclose(xm_fused.vc, xm_ref.vc, atol=1e-6, rtol=1e-6)
                assert np.array_equal(xm_fused.cc, xm_ref.cc)

                if fused_k < k_max:
                    saw_early_stop = True
                else:
                    saw_full_run = True

        assert saw_early_stop, "expected at least one early halt across alpha sweep"
        assert saw_full_run, "expected at least one full k_max run (alpha=0.0)"
        assert max_abs < 1e-5
    finally:
        xm_ref.close()
        xm_fused.close()


def test_think_latent_cert_k0_alias_and_bounds():
    cfg = models_xl.Config(
        name="cert-edge",
        D=64,
        NH=4,
        NKV=2,
        HD=64,
        FF=128,
        V=32,
        NL=2,
        SMAX=64,
        bias=False,
        tied=True,
        eps=1e-5,
    )
    w = models_xl.random_weights(cfg, seed=7)
    xm = models_xl.XLModel(cfg, w, dtype="f32", openmp=False)
    try:
        prompt = [1, 4, 2, 7, 3]
        _reset_cache(xm)
        lg_pre = xm.prefill(prompt)
        hn_pre = xm.hn.copy()
        kc_pre = xm.kc.copy()
        vc_pre = xm.vc.copy()
        cc_pre = xm.cc.copy()

        # k_max=0 identity: hn unchanged, k_stop==0, KV cache untouched, logits match lm_head_proj(h_init)
        lg0, k0 = xm.think_latent_cert(xm.hn, len(prompt), 0, alpha=0.5)
        assert k0 == 0
        assert np.array_equal(xm.hn, hn_pre)
        assert np.array_equal(xm.kc, kc_pre)
        assert np.array_equal(xm.vc, vc_pre)
        assert np.array_equal(xm.cc, cc_pre)
        np.testing.assert_allclose(lg0, lg_pre, rtol=1e-6, atol=1e-6)

        # restrict-alias safety: passing xm.hn directly matches passing a separate copy
        _reset_cache(xm)
        xm.prefill(prompt)
        h_copy = xm.hn.copy()
        lg_alias, k_alias = xm.think_latent_cert(xm.hn, len(prompt), 5, alpha=10.0)
        hn_alias = xm.hn.copy()
        kc_alias = xm.kc.copy()
        vc_alias = xm.vc.copy()

        _reset_cache(xm)
        xm.prefill(prompt)
        lg_copy, k_copy = xm.think_latent_cert(h_copy, len(prompt), 5, alpha=10.0)
        assert k_alias == k_copy
        assert np.array_equal(lg_alias, lg_copy)
        assert np.array_equal(hn_alias, xm.hn)
        assert np.array_equal(kc_alias, xm.kc)
        assert np.array_equal(vc_alias, xm.vc)

        # Bounds & validation errors
        h_ok = np.zeros(cfg.D, dtype=np.float32)
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, 0, -1)
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, -1, 1)
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, cfg.SMAX - 1, 2)
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, 0, 1, alpha=-0.1)
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, 0, 1, alpha=float("nan"))
        with pytest.raises(ValueError):
            xm.think_latent_cert(h_ok, 0, 1, alpha=math.inf)
        with pytest.raises(ValueError):
            xm.think_latent_cert(np.zeros(cfg.D + 1, dtype=np.float32), 0, 1)
        with pytest.raises(ValueError):
            xm.think_latent_cert(np.zeros((2, cfg.D), dtype=np.float32), 0, 1)
    finally:
        xm.close()


def test_think_latent_cert_duplicate_lm_rows_no_false_halt():
    """When two LM-head rows are identical (dist2 == 0) and tied for max, r_cert=0 so no early halt."""
    cfg = models_xl.Config(
        name="cert-dup",
        D=32,
        NH=2,
        NKV=1,
        HD=16,
        FF=64,
        V=16,
        NL=1,
        SMAX=16,
        bias=False,
        tied=False,
        eps=1e-5,
    )
    w = models_xl.random_weights(cfg, seed=99)
    lm = models_xl.layout(cfg)["LM"]
    # Copy every row to match row 0 so all dist2 == 0 and all logits tie at max (mj == 0)
    row0 = w[lm : lm + cfg.D].copy()
    for j in range(1, cfg.V):
        w[lm + j * cfg.D : lm + (j + 1) * cfg.D] = row0

    xm_ref = models_xl.XLModel(cfg, w, dtype="f32", openmp=False)
    xm_fused = models_xl.XLModel(cfg, w, dtype="f32", openmp=False)
    try:
        lm_mat = _lm_matrix_f32(xm_ref)
        prompt = [0, 1, 2]
        res = xmlab.adaptive_think_cert(xm_ref, prompt, lm_mat, k_max=5, alpha=1e6)
        _reset_cache(xm_fused)
        xm_fused.prefill(prompt)
        lg_fused, k_fused = xm_fused.think_latent_cert(
            xm_fused.hn, len(prompt), 5, alpha=1e6
        )
        assert res["k_stop"] == 5
        assert k_fused == 5
        assert float(np.abs(lg_fused - xm_ref.logits).max()) < 1e-5
    finally:
        xm_ref.close()
        xm_fused.close()
