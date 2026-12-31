"""Unit tests for notebooks/xeno_mind_lab.py (MIT, clean-room)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import latent_thought_lab as ltl  # noqa: E402
import models_xl  # noqa: E402
import xeno_mind_lab as xm_lab  # noqa: E402
import xl_kv_snap  # noqa: E402


def test_cauchy_schwarz_cert_radius_exact_soundness():
    rng = np.random.default_rng(123)
    E = rng.standard_normal((32, 64)).astype(np.float64)
    h = rng.standard_normal(64).astype(np.float64)
    logits = E @ h
    y1, _y2, margin_y2, r_cert = xm_lab.cauchy_schwarz_cert_radius(logits, E)
    assert r_cert > 0.0
    assert margin_y2 > 0.0

    # 500 random perturbations strictly inside certified ball must never flip argmax
    for _ in range(500):
        dh = rng.standard_normal(64)
        dh = dh / np.linalg.norm(dh) * (0.999 * r_cert)
        assert int(np.argmax(E @ (h + dh))) == y1

    # Adversarial perturbation just outside r_cert along the binding constraint must flip
    best_j = -1
    best_rj = float("inf")
    for j in range(32):
        if j == y1:
            continue
        rj = (logits[y1] - logits[j]) / np.linalg.norm(E[j] - E[y1])
        if rj < best_rj:
            best_rj = rj
            best_j = j
    assert np.isclose(r_cert, best_rj, rtol=1e-12, atol=1e-12)
    direction = E[best_j] - E[y1]
    dh_adv = direction / np.linalg.norm(direction) * (1.001 * r_cert)
    assert int(np.argmax(E @ (h + dh_adv))) == best_j


def test_erase_subspace_orthogonality():
    rng = np.random.default_rng(456)
    v = rng.standard_normal(64).astype(np.float64)
    b1 = rng.standard_normal(64)
    b2 = rng.standard_normal(64)

    v1 = xm_lab.erase_subspace(v, [b1]).astype(np.float64)
    assert abs(float(np.dot(v1, b1))) < 1e-5
    assert float(np.linalg.norm(v1)) <= float(np.linalg.norm(v)) + 1e-6

    v2 = xm_lab.erase_subspace(v, [b1, b2]).astype(np.float64)
    assert abs(float(np.dot(v2, b1))) < 1e-5
    assert abs(float(np.dot(v2, b2))) < 1e-5
    assert float(np.linalg.norm(v2)) <= float(np.linalg.norm(v1)) + 1e-6

    # Component strictly orthogonal to span(b1, b2) stays unchanged
    u_orth = xm_lab.erase_subspace(rng.standard_normal(64), [b1, b2]).astype(np.float64)
    u_orth /= np.linalg.norm(u_orth)
    np.testing.assert_allclose(np.dot(v2, u_orth), np.dot(v, u_orth), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for XPv4 C99 wrapper")
def test_xpv4_c99_wrapper_abi_recall_and_freivalds():
    rng = np.random.default_rng(789)
    # Build 8 tight clusters (16 chunks = 256 rows each => 2,048 rows, 128 chunks, 8 Super-Pages)
    centers = rng.standard_normal((8, 64)).astype(np.float32) * 3.0
    rows_list = []
    for k in range(8):
        rows_list.append(centers[k : k + 1] + rng.standard_normal((256, 64)).astype(np.float32) * 0.25)
    X_cl = np.vstack(rows_list)
    perm_uns = rng.permutation(2048)
    X_un = X_cl[perm_uns]

    key_scale = float(np.max(np.abs(X_cl))) / 127.0
    X_cl_i8 = np.clip(np.rint(X_cl / key_scale), -128.0, 127.0).astype(np.int8)
    X_un_i8 = np.clip(np.rint(X_un / key_scale), -128.0, 127.0).astype(np.int8)

    queries = np.vstack([centers[k % 8 : (k % 8) + 1] + rng.standard_normal((1, 64)).astype(np.float32) * 0.1 for k in range(32)])

    mem_cl = xm_lab.XPv4ThoughtMemory(X_cl_i8, key_scale)
    mem_un = xm_lab.XPv4ThoughtMemory(X_un_i8, key_scale)
    try:
        assert mem_cl.abi == 0x00040101
        assert mem_un.abi == 0x00040101
        pruned_cl = []
        for mem, is_cl in ((mem_cl, True), (mem_un, False)):
            for qi in range(32):
                qf = queries[qi]
                qsc = float(np.max(np.abs(qf))) / 32767.0
                q_i16 = np.clip(np.rint(qf / qsc), -32767.0, 32767.0).astype(np.int16)
                q_l2 = float(np.linalg.norm(q_i16.astype(np.float64) * qsc))
                r_flat = mem.query("flat", q_i16, qsc, q_l2, iters=1)
                r_soa = mem.query("soa", q_i16, qsc, q_l2, iters=1)
                r_ad = mem.query("adaptive", q_i16, qsc, q_l2, iters=1)
                assert r_flat["freivalds_ok"] == 1
                assert r_soa["freivalds_ok"] == 1
                assert r_ad["freivalds_ok"] == 1
                assert r_soa["best_acc"] == r_flat["best_acc"]
                assert r_ad["best_acc"] == r_flat["best_acc"]
                if is_cl:
                    pruned_cl.append(100.0 * (1.0 - r_soa["chunks_opened"] / mem.num_chunks))
        assert float(np.mean(pruned_cl)) > 50.0, f"expected >50% pruning on clustered bank, got {np.mean(pruned_cl):.1f}%"
    finally:
        mem_cl.close()
        mem_un.close()


def test_xeno_mind_config_xl_and_gauge_roundtrip():
    torch = pytest.importorskip("torch")
    cfg = xm_lab.xeno_mind_config()
    torch.manual_seed(42)
    pt = ltl.MicroXLTransformer(cfg)
    pt.eval()
    w = ltl.export_to_models_xl_weights(pt, cfg)
    assert sum(p.numel() for p in pt.parameters()) == 149824

    p_batch = ltl.gen_branch_dag_batch(4, np.random.default_rng(11), hops_choices=(3,))[0]
    xm = models_xl.XLModel(cfg, w, dtype="f32", openmp=False)
    try:
        for i in range(4):
            xm.kc.fill(0.0)
            xm.vc.fill(0.0)
            xm.cc.fill(0.0)
            p_list = p_batch[i].tolist()
            P = len(p_list)
            xl_pf = xm.prefill(p_list)
            with torch.no_grad():
                pt_pf, pt_hn = pt.forward_tokens(p_batch[i : i + 1])
                np.testing.assert_allclose(xl_pf, pt_pf[0, -1].numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(xm.hn, pt_hn[0, -1].numpy(), atol=1e-4, rtol=1e-4)
                xl_lat = xm.think_latent(xm.hn, P, 3, compute_logits=True)
                pt_lat, pt_lhn, _ = pt.forward_latent(p_batch[i : i + 1], 3)
                np.testing.assert_allclose(xm.hn, pt_lhn[0].numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(xl_lat, pt_lat[0].numpy(), atol=1e-4, rtol=1e-4)

        # Verify xlvks-v2 Q4-SPEAR & Q3-GAUSS use_c=True round-trip on HD=64, NKV=2
        p_one = p_batch[0].tolist()
        xm.kc.fill(0.0); xm.vc.fill(0.0); xm.cc.fill(0.0)
        xm.prefill(p_one)
        h0 = xm.hn.copy()
        P = len(p_one)
        with tempfile.TemporaryDirectory() as td:
            for codec in ("q4_spear", "q3_gauss"):
                sp = Path(td) / f"{codec}.xlvks"
                xl_kv_snap.save_kv_snap(sp, xm, P, codec=codec, gauge_unwind=True, rot_block=64, use_c=True)
                xl_kv_snap.load_kv_snap(sp, model=xm, use_c=True)
                lg = xm.think_latent(h0, P, 3, compute_logits=True)
                assert np.isfinite(lg).all()
    finally:
        xm.close()
