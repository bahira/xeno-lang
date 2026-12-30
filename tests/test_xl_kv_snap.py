"""Tests for clean-room KV snapshot (XLVKS001 + Ed25519), O(1) COW fork, and Qwen3 mapping."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "notebooks"))
sys.path.insert(0, str(REPO_ROOT))

import models_xl  # noqa: E402
import models_xl_q8h  # noqa: E402
import xl_kv_snap  # noqa: E402
from xlc_core import ed25519  # noqa: E402


def test_kv_snap_roundtrip_zlib_ed25519_and_tamper(tmp_path: Path):
    c = models_xl.Config(name="snap-a", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=2, SMAX=32)
    w = models_xl.random_weights(c, seed=5)
    prompt = [3, 7, 11, 2, 19, 4]
    cont = [8, 12, 1]

    m1 = models_xl.XLModel(c, w, dtype="f32")
    try:
        m1.prefill(prompt)
        seed, pub = ed25519.keygen()
        snap_raw = tmp_path / "kv.xlvks"
        snap_z = tmp_path / "kv_z.xlvks"
        xl_kv_snap.save_kv_snap(snap_raw, m1, len(prompt), compress="none", ed25519_seed=seed)
        xl_kv_snap.save_kv_snap(snap_z, m1, len(prompt), compress="zlib", ed25519_seed=seed)

        ref_logits = []
        pos = len(prompt)
        for tok in cont:
            ref_logits.append(m1.step(tok, pos).copy())
            pos += 1
    finally:
        m1.close()

    # Restore into a config with larger SMAX and different name.
    c_big = models_xl.Config(name="snap-b", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=2, SMAX=64)
    for snap_path in (snap_raw, snap_z):
        m2 = models_xl.XLModel(c_big, w, dtype="f32")
        try:
            # Pollute cache tail first to verify tail zeroing.
            m2.kc.fill(99.0)
            m2.vc.fill(-77.0)
            snap = xl_kv_snap.load_kv_snap(snap_path, m2, ed25519_pubkey=pub, require_ed25519=True)
            assert snap.pos == len(prompt)
            assert float(np.max(np.abs(m2.kc[:, snap.pos:, :]))) == 0.0
            assert float(np.max(np.abs(m2.vc[:, snap.pos:, :]))) == 0.0
            pos = snap.pos
            for tok, want in zip(cont, ref_logits):
                got = m2.step(tok, pos)
                assert np.array_equal(got, want)
                pos += 1
        finally:
            m2.close()

    # Tamper checks: wrong pubkey, 1-bit payload flip, config mismatch, small SMAX.
    _, wrong_pub = ed25519.keygen()
    with pytest.raises(ValueError, match="public key mismatch"):
        xl_kv_snap.load_kv_snap(snap_raw, ed25519_pubkey=wrong_pub)

    raw = bytearray(snap_raw.read_bytes())
    raw[-1] ^= 0x01
    bad_p = tmp_path / "bad.xlvks"
    bad_p.write_bytes(raw)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        xl_kv_snap.load_kv_snap(bad_p, ed25519_pubkey=pub)

    c_small = models_xl.Config(name="small", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=2, SMAX=4)
    m_s = models_xl.XLModel(c_small, w, dtype="f32")
    try:
        with pytest.raises(ValueError, match="exceeds model SMAX"):
            xl_kv_snap.load_kv_snap(snap_raw, m_s)
    finally:
        m_s.close()

    c_diff = models_xl.Config(name="diff", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=3, SMAX=32)
    m_d = models_xl.XLModel(c_diff, models_xl.random_weights(c_diff, seed=6), dtype="f32")
    try:
        with pytest.raises(ValueError, match="config mismatch"):
            xl_kv_snap.load_kv_snap(snap_raw, m_d)
    finally:
        m_d.close()

    # Hybrid Q8H model round-trip (includes conv cache cc).
    c_lfm = models_xl.Config(
        name="lfm-snap", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=2,
        SMAX=32, layer_types=("conv", "attn"), conv_k=3, qk_norm=True,
    )
    qw = models_xl_q8h.f32_to_q8h(c_lfm, models_xl.random_weights(c_lfm, seed=9), group=64)
    q1 = models_xl_q8h.XLQ8HModel(c_lfm, qw, use_vnni=False)
    q2 = models_xl_q8h.XLQ8HModel(c_lfm, qw, use_vnni=False)
    try:
        q1.prefill([1, 4, 9, 2])
        p_lfm = tmp_path / "lfm.xlvks"
        xl_kv_snap.save_kv_snap(p_lfm, q1, 4, compress="zlib")
        want_next = q1.step(7, 4).copy()
        xl_kv_snap.load_kv_snap(p_lfm, q2)
        got_next = q2.step(7, 4)
        assert np.array_equal(got_next, want_next)
    finally:
        q1.close()
        q2.close()


def test_kv_cow_fork_zero_copy_and_branch_isolation():
    c = models_xl.Config(name="cow", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=2, SMAX=48)
    w = models_xl.random_weights(c, seed=13)
    prefix = [2, 5, 9, 14, 1, 20, 3, 8, 12, 17, 4, 6, 15, 10, 11]  # 15 tokens (partial page_size=8)
    b1_toks = [21, 22, 23]
    b2_toks = [31, 32, 33]

    m = models_xl.XLModel(c, w, dtype="f32")
    try:
        m.prefill(prefix)
        parent = xl_kv_snap.KVCowFork.from_model(m, len(prefix), page_size=8)
        n_init_pages = parent.pool_page_count
        assert n_init_pages == 2 * 2  # 2 layers * ceil(15/8)

        child1 = parent.fork()
        child2 = parent.fork()
        # O(1) fork allocates ZERO new KV pages.
        assert parent.pool_page_count == n_init_pages
        assert parent.cow_page_copies == 0

        # Diverge branch 1 (writes slot 15 on shared page 1 -> triggers 1 COW copy per layer).
        pos1 = child1.materialize(m)
        for tok in b1_toks:
            lg1 = m.step(tok, pos1).copy()
            child1.capture_from_model(m, pos1 + 1, start_pos=pos1)
            pos1 += 1
        assert child1.cow_page_copies == 2  # 2 layers copied shared page 1 once each

        # Diverge branch 2 independently.
        pos2 = child2.materialize(m)
        for tok in b2_toks:
            lg2 = m.step(tok, pos2).copy()
            child2.capture_from_model(m, pos2 + 1, start_pos=pos2)
            pos2 += 1

        # Ground-truth uninterrupted runs from the same prefix KV state.
        m.prefill(prefix)
        for tok in b1_toks:
            ref1 = m.step(tok, len(prefix) + b1_toks.index(tok)).copy()
        m.prefill(prefix)
        for tok in b2_toks:
            ref2 = m.step(tok, len(prefix) + b2_toks.index(tok)).copy()
        m.prefill(prefix)
        ref_p = m.step(40, len(prefix)).copy()

        assert np.array_equal(lg1, ref1)
        assert np.array_equal(lg2, ref2)

        # Parent remained completely untouched at len(prefix).
        pos_p = parent.materialize(m)
        assert pos_p == len(prefix)
        got_p = m.step(40, pos_p)
        assert np.array_equal(got_p, ref_p)

        child1.release()
        child2.release()
        parent.release()
        assert parent.pool_page_count == 0
    finally:
        m.close()


def test_qwen3_config_and_parity_if_transformers(tmp_path: Path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3Config"):
        pytest.skip("transformers lacks Qwen3Config")

    torch.manual_seed(0)
    hc = transformers.Qwen3Config(
        vocab_size=48, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=64, tie_word_embeddings=True,
    )
    hf = transformers.Qwen3ForCausalLM(hc).eval()
    c = models_xl.config_from_hf(hf)
    c.SMAX = 16
    sd = hf.state_dict()
    c = models_xl.config_from_state_dict(c, sd)
    assert c.qk_norm is True
    assert c.bias is False
    w = models_xl.hf_weights(c, sd)
    xl = models_xl.XLModel(c, w)
    try:
        ids = [5, 11, 0, 7, 2]
        got = xl.prefill(ids)
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0, -1].numpy()
        d = float(np.abs(got - ref).max())
        scale = float(np.abs(ref).max())
        assert d < 2e-3 * max(scale, 1.0), (d, scale)
        assert int(got.argmax()) == int(ref.argmax())
    finally:
        xl.close()

    # Non-D == NH*HD Qwen3 configs (e.g. Qwen3-0.6B D=1024, NH=16, HD=128) now run end-to-end.
    hc_wide = transformers.Qwen3Config(
        vocab_size=48, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        max_position_embeddings=64, tie_word_embeddings=True,
    )
    hf_wide = transformers.Qwen3ForCausalLM(hc_wide).eval()
    cw = models_xl.config_from_hf(hf_wide)
    cw.SMAX = 16
    sdw = hf_wide.state_dict()
    cw = models_xl.config_from_state_dict(cw, sdw)
    assert cw.NH * cw.HD == 128 and cw.D == 64
    ww = models_xl.hf_weights(cw, sdw)
    ids_w = [3, 9, 1, 14, 6, 2, 8]
    with torch.no_grad():
        ref_w = hf_wide(torch.tensor([ids_w])).logits[0, -1].numpy()
    scale_w = float(np.abs(ref_w).max())

    xl_w = models_xl.XLModel(cw, ww, dtype="f32")
    xl_w2 = models_xl.XLModel(cw, ww, dtype="f32")
    try:
        got_w = xl_w.prefill(ids_w, batched=True)
        d_w = float(np.abs(got_w - ref_w).max())
        assert d_w < 2e-3 * max(scale_w, 1.0), (d_w, scale_w)
        assert int(got_w.argmax()) == int(ref_w.argmax())

        snap_p = tmp_path / "qwen3_wide.xlvks"
        xl_kv_snap.save_kv_snap(snap_p, xl_w, len(ids_w), compress="zlib")
        want_next = xl_w.step(12, len(ids_w)).copy()
        xl_kv_snap.load_kv_snap(snap_p, xl_w2)
        got_next = xl_w2.step(12, len(ids_w))
        assert np.array_equal(got_next, want_next)
    finally:
        xl_w.close()
        xl_w2.close()

    qww = models_xl_q8h.f32_to_q8h(cw, ww, group=64)
    vnni_modes = [False, True] if models_xl_q8h.host_has_avx512_vnni() else [False]
    for use_vnni in vnni_modes:
        qw_m = models_xl_q8h.XLQ8HModel(cw, qww, use_vnni=use_vnni)
        try:
            got_q = qw_m.prefill(ids_w, batched=True)
            cos_q = float(np.dot(got_q, ref_w) / (np.linalg.norm(got_q) * np.linalg.norm(ref_w)))
            assert cos_q > 0.998, (use_vnni, cos_q)
            assert int(got_q.argmax()) == int(ref_w.argmax())
        finally:
            qw_m.close()


def test_kv_snap_v2_gauge_codecs_and_xgv1(tmp_path: Path):
    # Test both HD=64 and QD!=D HD=128
    for name, d, nh, nkv, hd in (
        ("v2-hd64", 64, 4, 2, 64),
        ("v2-hd128-wide", 64, 4, 2, 128),
    ):
        c = models_xl.Config(name=name, D=d, NH=nh, NKV=nkv, HD=hd, FF=128, V=48, NL=2, SMAX=24)
        w = models_xl.random_weights(c, seed=17)
        prompt = [2, 8, 13, 1, 19, 5, 11, 7]
        m1 = models_xl.XLModel(c, w, dtype="f32")
        m2 = models_xl.XLModel(c, w, dtype="f32")
        try:
            lg_ref = m1.prefill(prompt, batched=True)
            k_ref = m1.kc[:, :len(prompt), :].copy()
            v_ref = m1.vc[:, :len(prompt), :].copy()
            mu_k, mu_v = xl_kv_snap.calibrate_kv_gauge(m1, len(prompt), gauge_unwind=True)
            xgv_p = tmp_path / f"{name}.xgv1"
            xl_kv_snap.save_xgv1(xgv_p, mu_k, mu_v, n_kv=nkv, head_dim=hd)
            mk_ld, mv_ld, _ = xl_kv_snap.load_xgv1(xgv_p)
            assert np.array_equal(mk_ld, mu_k)
            assert np.array_equal(mv_ld, mu_v)

            seed, pub = ed25519.keygen()
            for codec in ("q4_spear", "q3_gauss"):
                p_c = tmp_path / f"{name}_{codec}_c.xlvks"
                p_np = tmp_path / f"{name}_{codec}_np.xlvks"
                xl_kv_snap.save_kv_snap(
                    p_c, m1, len(prompt), codec=codec, compress="zlib",
                    gauge_unwind=True, rot_block=64, mu_k=mk_ld, mu_v=mv_ld,
                    ed25519_seed=seed, use_c=True,
                )
                xl_kv_snap.save_kv_snap(
                    p_np, m1, len(prompt), codec=codec, compress="zlib",
                    gauge_unwind=True, rot_block=64, mu_k=mk_ld, mu_v=mv_ld,
                    ed25519_seed=seed, use_c=False,
                )
                # Identical wire bytes (Ed25519 is deterministic RFC 8032)
                assert p_c.read_bytes() == p_np.read_bytes()

                m2.kc.fill(123.0)
                m2.vc.fill(-45.0)
                snap = xl_kv_snap.load_kv_snap(p_c, m2, ed25519_pubkey=pub, require_ed25519=True, use_c=True)
                assert snap.header["format"] == "xlvks-v2"
                assert snap.header["codec"] == codec
                assert float(np.max(np.abs(m2.kc[:, snap.pos:, :]))) == 0.0
                assert float(np.max(np.abs(m2.vc[:, snap.pos:, :]))) == 0.0

                def _sqnr(a, b):
                    err = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
                    return 10.0 * np.log10(np.sum(a.astype(np.float64) ** 2) / max(err, 1e-30))

                min_sqnr = 18.0 if codec == "q4_spear" else 13.0
                assert _sqnr(k_ref, m2.kc[:, :len(prompt), :]) > min_sqnr
                assert _sqnr(v_ref, m2.vc[:, :len(prompt), :]) > min_sqnr
                lg_got = m2.step(3, len(prompt))
                assert np.all(np.isfinite(lg_got)) and np.all(np.isfinite(lg_ref))

            # Tamper checks on v2 (zlib corrupt payload + uncompressed SHA-256 mismatch)
            raw_z = bytearray(p_c.read_bytes())
            raw_z[-1] ^= 0x01
            bad_z = tmp_path / f"{name}_badz.xlvks"
            bad_z.write_bytes(raw_z)
            with pytest.raises(ValueError, match="corrupt zlib|sha256 mismatch"):
                xl_kv_snap.load_kv_snap(bad_z, ed25519_pubkey=pub)

            p_raw = tmp_path / f"{name}_raw.xlvks"
            xl_kv_snap.save_kv_snap(p_raw, m1, len(prompt), codec="q4_spear", compress="none", ed25519_seed=seed)
            raw_u = bytearray(p_raw.read_bytes())
            raw_u[-1] ^= 0x01
            bad_u = tmp_path / f"{name}_badu.xlvks"
            bad_u.write_bytes(raw_u)
            with pytest.raises(ValueError, match="sha256 mismatch"):
                xl_kv_snap.load_kv_snap(bad_u, ed25519_pubkey=pub)

            # pos=0 roundtrip
            p0 = tmp_path / f"{name}_pos0.xlvks"
            xl_kv_snap.save_kv_snap(p0, m1, 0, codec="q4_spear")
            s0 = xl_kv_snap.load_kv_snap(p0, m2)
            assert s0.pos == 0 and s0.kc.shape[1] == 0
        finally:
            m1.close()
            m2.close()

    # Reject head_dim not divisible by 64 for v2 codecs
    c_hd16 = models_xl.Config(name="hd16", D=64, NH=4, NKV=2, HD=16, FF=128, V=48, NL=1, SMAX=16)
    m_small = models_xl.XLModel(c_hd16, models_xl.random_weights(c_hd16, seed=3), dtype="f32")
    try:
        with pytest.raises(ValueError, match="multiple of 64"):
            xl_kv_snap.save_kv_snap(tmp_path / "bad_hd.xlvks", m_small, 0, codec="q4_spear")
    finally:
        m_small.close()

