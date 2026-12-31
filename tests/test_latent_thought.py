"""Tests for continuous latent-thought C99/XL primitives and latent_thought_lab."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import latent_thought_lab as lab  # noqa: E402
import models_xl  # noqa: E402
import models_xl_q8h  # noqa: E402


@pytest.mark.parametrize(
    "cfg,dtype",
    [
        (models_xl.Config(name="lat-f32", D=32, NH=4, NKV=2, HD=8, FF=64, V=24, NL=2, SMAX=16), "f32"),
        (models_xl.Config(name="lat-bf16", D=32, NH=4, NKV=2, HD=8, FF=64, V=24, NL=2, SMAX=16), "bf16"),
        (models_xl.Config(name="lat-qd", D=32, NH=4, NKV=2, HD=12, FF=64, V=24, NL=2, SMAX=16, qk_norm=True), "f32"),
        (
            models_xl.Config(
                name="lat-hyb",
                D=32,
                NH=4,
                NKV=2,
                HD=8,
                FF=64,
                V=24,
                NL=2,
                SMAX=16,
                layer_types=("conv", "attn"),
                conv_k=3,
                conv_bias=True,
            ),
            "f32",
        ),
    ],
)
def test_xl_model_latent_primitives_parity(cfg, dtype):
    w_f32 = models_xl.random_weights(cfg, seed=17)
    w = models_xl.f32_to_bf16_u16(w_f32) if dtype == "bf16" else w_f32
    m_ref = models_xl.XLModel(cfg, w, dtype=dtype)
    m_lat = models_xl.XLModel(cfg, w, dtype=dtype)
    try:
        toks = [3, 1, 7, 2]
        for pos, t in enumerate(toks):
            lg_ref = m_ref.step(t, pos)
            hn_ref = m_ref.hn.copy()
            e = m_lat.embed_row(t)
            lg_emb = m_lat.step_embed(e, pos, compute_logits=True)
            np.testing.assert_allclose(lg_emb, lg_ref, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(m_lat.hn, hn_ref, rtol=1e-6, atol=1e-6)
            lg_proj = m_lat.project_logits(m_lat.hn)
            np.testing.assert_allclose(lg_proj, lg_ref, rtol=1e-6, atol=1e-6)

        # Restrict-alias safety: passing m_lat.hn directly into step_embed & think_latent
        h_start = m_lat.hn.copy()
        kc_snap = m_lat.kc.copy()
        vc_snap = m_lat.vc.copy()
        cc_snap = m_lat.cc.copy()

        # n_steps == 0 is exact identity (no cache mutation)
        h0 = m_lat.think_latent(m_lat.hn, len(toks), 0, compute_logits=False)
        np.testing.assert_allclose(h0, h_start, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(m_lat.kc, kc_snap)
        np.testing.assert_array_equal(m_lat.vc, vc_snap)
        np.testing.assert_array_equal(m_lat.cc, cc_snap)

        # Manual step_embed loop vs think_latent
        h_manual = h_start.copy()
        for k in range(3):
            h_manual = m_ref.step_embed(m_ref.hn if k > 0 else h_manual, len(toks) + k, compute_logits=False)
        lg_manual = m_ref.project_logits(h_manual)

        lg_think = m_lat.think_latent(m_lat.hn, len(toks), 3, compute_logits=True)
        np.testing.assert_allclose(m_lat.hn, h_manual, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(lg_think, lg_manual, rtol=1e-6, atol=1e-6)

        # Bounds checks
        with pytest.raises(ValueError):
            m_lat.embed_row(cfg.V)
        with pytest.raises(ValueError):
            m_lat.step_embed(np.zeros(cfg.D + 1, np.float32), 0)
        with pytest.raises(ValueError):
            m_lat.step_embed(h_start, cfg.SMAX)
        with pytest.raises(ValueError):
            m_lat.think_latent(h_start, cfg.SMAX - 1, 2)
        with pytest.raises(ValueError):
            m_lat.think_latent(h_start, 0, -1)
    finally:
        m_ref.close()
        m_lat.close()


def _q8h_cases():
    cases = [(False, False)]
    if models_xl_q8h.host_has_avx512_vnni():
        cases.append((True, False))
        cases.append((True, True))
    return cases


@pytest.mark.parametrize("use_vnni,omega_lm_head", _q8h_cases())
def test_q8h_model_latent_primitives_parity(use_vnni, omega_lm_head):
    cfg = models_xl.Config(name="lat-q8h", D=64, NH=4, NKV=2, HD=16, FF=128, V=32, NL=2, SMAX=16)
    w_f32 = models_xl.random_weights(cfg, seed=23)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=64)
    m_ref = models_xl_q8h.XLQ8HModel(cfg, qw, use_vnni=use_vnni, omega_lm_head=omega_lm_head)
    m_lat = models_xl_q8h.XLQ8HModel(cfg, qw, use_vnni=use_vnni, omega_lm_head=omega_lm_head)
    try:
        toks = [5, 2, 9, 1]
        for pos, t in enumerate(toks):
            lg_ref = m_ref.step(t, pos)
            hn_ref = m_ref.hn.copy()
            e = m_lat.embed_row(t)
            lg_emb = m_lat.step_embed(e, pos, compute_logits=True)
            np.testing.assert_allclose(lg_emb, lg_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(m_lat.hn, hn_ref, rtol=1e-5, atol=1e-5)
            lg_proj = m_lat.project_logits(m_lat.hn)
            np.testing.assert_allclose(lg_proj, lg_ref, rtol=1e-5, atol=1e-5)

        h_start = m_lat.hn.copy()
        h0 = m_lat.think_latent(m_lat.hn, len(toks), 0, compute_logits=False)
        np.testing.assert_allclose(h0, h_start, rtol=0.0, atol=0.0)

        h_manual = h_start.copy()
        for k in range(3):
            h_manual = m_ref.step_embed(m_ref.hn if k > 0 else h_manual, len(toks) + k, compute_logits=False)
        lg_manual = m_ref.project_logits(h_manual)

        lg_think = m_lat.think_latent(m_lat.hn, len(toks), 3, compute_logits=True)
        np.testing.assert_allclose(m_lat.hn, h_manual, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lg_think, lg_manual, rtol=1e-5, atol=1e-5)

        # Ensure standard unrotated domain: embed_row matches dequantized f32 embedding row closely
        emb_ref = w_f32[: cfg.D]
        emb_q = m_lat.embed_row(0)
        cos = float(np.dot(emb_ref, emb_q) / (np.linalg.norm(emb_ref) * np.linalg.norm(emb_q) + 1e-12))
        assert cos > 0.999, f"embed_row appears rotated or corrupted: cos={cos}"
    finally:
        m_ref.close()
        m_lat.close()


def test_graph_generator_and_micro_xl_export():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    for hops in ((1,), (2,), (3,), (4,)):
        pc, tc, paths_c, _ = lab.gen_chains_batch(16, rng, hops_choices=hops)
        lab.verify_graph_batch(pc, tc, is_branch=False)
        assert all(p[-1] == lab.TOK_EOS and len(p) == hops[0] + 1 for p in paths_c)

    for hops, ne in (((1,), 8), ((2,), 8), ((3,), 8), ((4,), 9)):
        pb, tb, paths_b, fr, tm, rm = lab.gen_branch_dag_batch(16, rng, hops_choices=hops, n_edges=ne)
        lab.verify_graph_batch(pb, tb, is_branch=True)
        assert all(p[-1] == lab.TOK_EOS and len(p) == hops[0] + 1 for p in paths_b)
        assert len(fr) == 16 and len(tm) == 16 and len(rm) == 16
        assert all(len(fr[i][1]) == 2 for i in range(16))

    cfg = lab.micro_xl_config()
    torch.manual_seed(42)
    pt = lab.MicroXLTransformer(cfg)
    pt.eval()
    p_sample, _, _, _, _, _ = lab.gen_branch_dag_batch(6, np.random.default_rng(9), hops_choices=(3,))

    # KV-cached forward_latent vs full-sequence recompute (< 1e-5)
    with torch.no_grad():
        lg_kv, hn_kv, tr_kv = pt.forward_latent(p_sample, 4, return_trace=True)
        assert len(tr_kv) == 5
        emb_seq = pt.emb(p_sample)
        hn_full = pt.forward_embeds(emb_seq)[:, -1, :]
        for _ in range(4):
            emb_seq = torch.cat((emb_seq, hn_full.unsqueeze(1)), dim=1)
            hn_full = pt.forward_embeds(emb_seq)[:, -1, :]
        lg_full = pt.project_logits(hn_full)
        np.testing.assert_allclose(hn_kv.numpy(), hn_full.numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(lg_kv.numpy(), lg_full.numpy(), atol=1e-5, rtol=1e-5)

        # COCONUT stage output shape & finiteness
        tail = torch.tensor([[1, 2, lab.TOK_EOS]] * 6, dtype=torch.long)
        lg_stage = pt.forward_coconut_stage(p_sample, 2, tail)
        assert lg_stage.shape == (6, 3, cfg.V)
        assert bool(torch.isfinite(lg_stage).all().item())

    # Export parity to compiled XLModel (f32)
    w = lab.export_to_models_xl_weights(pt, cfg)
    xm = models_xl.XLModel(cfg, w, dtype="f32", openmp=False)
    try:
        for i in range(6):
            xm.kc.fill(0.0)
            xm.vc.fill(0.0)
            xm.cc.fill(0.0)
            p_list = p_sample[i].tolist()
            P = len(p_list)
            xl_pf = xm.prefill(p_list)
            with torch.no_grad():
                pt_pf, pt_hn = pt.forward_tokens(p_sample[i : i + 1])
                np.testing.assert_allclose(xl_pf, pt_pf[0, -1].numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(xm.hn, pt_hn[0, -1].numpy(), atol=1e-4, rtol=1e-4)

                xl_lat = xm.think_latent(xm.hn, P, 4, compute_logits=True)
                pt_lat, pt_lhn, _ = pt.forward_latent(p_sample[i : i + 1], 4)
                np.testing.assert_allclose(xm.hn, pt_lhn[0].numpy(), atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(xl_lat, pt_lat[0].numpy(), atol=1e-4, rtol=1e-4)
    finally:
        xm.close()
