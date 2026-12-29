"""Unit tests for Q8HOmegaHead and 2-tier Split-4bit Q8H-VNNI LM-head pruning."""
from __future__ import annotations

import glob
import json
import os
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import models_xl  # noqa: E402
import models_xl_q8h  # noqa: E402


def _assert_exact_topk(
    head: models_xl_q8h.Q8HOmegaHead,
    x: np.ndarray,
    k: int,
    *,
    strategy: str = "seed",
    check_f64: bool = True,
) -> models_xl_q8h.OmegaResult:
    ref = head.exact_dots(x)
    ref_top = np.argsort(-ref, kind="stable")[:k].astype(np.int64)
    ap, er, lo, hi = head.score_bounds(x)
    assert np.all(er >= 0.0)
    assert np.all(lo <= ap) and np.all(ap <= hi)
    assert int(np.sum((ref < lo) | (ref > hi))) == 0, "FP32 bound violation"
    if check_f64:
        ref64 = head.w_f32.astype(np.float64) @ x.astype(np.float64)
        assert int(np.sum((ref64 < lo) | (ref64 > hi))) == 0, "FP64 bound violation"
    res = head.topk(x, k=k, strategy=strategy)
    assert not res.fallback_used
    assert np.array_equal(res.indices, ref_top), f"mismatch: {res.indices} vs {ref_top}"
    if head.use_native:
        np.testing.assert_array_equal(res.values, ref[ref_top])
    else:
        np.testing.assert_allclose(res.values, ref[ref_top], rtol=1e-6, atol=1e-6)
    assert k <= res.candidates_eval <= head.M
    return res


def test_split4_math_helpers():
    x64 = np.array([0.0, 1e-30, 1.0, 1.0 + 1e-9, 1e20], dtype=np.float64)
    up = models_xl_q8h._f32_round_up(x64)
    assert up.dtype == np.float32
    assert np.all(up.astype(np.float64) >= x64)
    assert up[0] == 0.0

    f32 = np.array([0.0, -0.0, 1.0, np.float32(1.0000001), np.float32(3.4028235e38), np.float32(np.inf)], dtype=np.float32)
    b16 = models_xl_q8h._f32_to_bf16_round_up(f32)
    rec = (b16.astype(np.uint32) << 16).view(np.float32)
    assert np.all(rec >= np.maximum(f32, 0.0))
    assert b16[0] == 0 and b16[1] == 0
    assert rec[2] == 1.0
    assert rec[3] > 1.0
    assert np.isposinf(rec[4]) and np.isposinf(rec[5])

    rng = np.random.default_rng(3)
    raw = rng.integers(0, 16, size=(5, 128), dtype=np.uint8)
    packed = models_xl_q8h._pack_nibbles_g64(raw)
    assert packed.shape == (5, 64)
    p = packed.reshape(5, 2, 32)
    unp = np.concatenate([p & 0x0F, (p >> 4) & 0x0F], axis=2).reshape(5, 128)
    np.testing.assert_array_equal(unp, raw)


@pytest.mark.parametrize("shape,group", [((1, 64), 64), ((3, 64), 64), ((67, 128), 32), ((257, 1024), 64), ((131, 1280), 64)])
def test_q8h_omega_head_shapes_and_modes(shape: tuple[int, int], group: int):
    rng = np.random.default_rng(17 + shape[0] + group)
    M, N = shape
    W = rng.standard_normal((M, N)).astype(np.float32) * 0.25
    x_rand = rng.standard_normal(N).astype(np.float32)
    x_peak = W[M // 2] + 0.002 * rng.standard_normal(N).astype(np.float32)

    modes: list[tuple[bool, bool]] = [(False, False), (True, False)]
    if group == 64 and models_xl_q8h.host_has_avx512_vnni():
        modes.append((True, True))

    for use_native, use_vnni in modes:
        with models_xl_q8h.Q8HOmegaHead(
            W, group=group, use_native=use_native, use_vnni=use_vnni, openmp=True, threads=4
        ) as head:
            k = min(5, M)
            for x in (x_rand, x_peak):
                for strat in ("seed", "max_lo"):
                    _assert_exact_topk(head, x, 1, strategy=strat)
                    _assert_exact_topk(head, x, k, strategy=strat)
            if M >= 200:
                res_peak = head.argmax(x_peak, strategy="seed")
                assert res_peak.pruned_pct > 95.0


def test_q8h_omega_head_outliers_ties_zeros_and_fallbacks():
    rng = np.random.default_rng(99)
    M, N = 128, 128
    W = rng.standard_normal((M, N)).astype(np.float32) * 0.05
    # Extreme mixed-scale block outliers
    W[10, 0] = 1e5
    W[10, 64] = -1e-4
    W[20, :64] = 1e4
    W[20, 64:] = 1e-5
    # All-zero row
    W[30, :] = 0.0
    # Exact tied top-3 rows (lowest indices 7, 42, 95 must win in order)
    W_tie = rng.standard_normal((M, N)).astype(np.float32) * 0.05
    W_tie[7, :] = 1.0
    W_tie[42, :] = W_tie[7, :]
    W_tie[95, :] = W_tie[7, :]
    # Extreme negative scale row
    W[55, :] = -1e3 * rng.standard_normal(N).astype(np.float32)

    x_spike = np.zeros(N, dtype=np.float32)
    x_spike[0] = 1e3
    x_zero = np.zeros(N, dtype=np.float32)
    x_tie = np.ones(N, dtype=np.float32)
    x_mixed = rng.standard_normal(N).astype(np.float32)
    x_mixed[64] = 1e2

    modes = [(True, False)]
    if models_xl_q8h.host_has_avx512_vnni():
        modes.append((True, True))

    for use_native, use_vnni in modes:
        with models_xl_q8h.Q8HOmegaHead(W_tie, group=64, use_native=use_native, use_vnni=use_vnni) as head_tie:
            for strat in ("seed", "max_lo"):
                r_tie = _assert_exact_topk(head_tie, x_tie, 3, strategy=strat)
                assert list(r_tie.indices) == [7, 42, 95]

        with models_xl_q8h.Q8HOmegaHead(W, group=64, use_native=use_native, use_vnni=use_vnni) as head:
            for x in (x_spike, x_zero, x_tie, x_mixed):
                _assert_exact_topk(head, x, 1, strategy="seed")
                _assert_exact_topk(head, x, 5, strategy="seed")
                _assert_exact_topk(head, x, 5, strategy="max_lo")

            # k > 64 exercises non-small-k path
            _assert_exact_topk(head, x_mixed, 70, strategy="seed")
            _assert_exact_topk(head, x_mixed, 70, strategy="max_lo")

            # NaN / Inf in x trigger clean brute-force fallback
            x_nan = x_mixed.copy()
            x_nan[3] = np.nan
            with pytest.raises(ValueError):
                head.score_bounds(x_nan)
            r_nan = head.argmax(x_nan)
            assert r_nan.fallback_used and r_nan.candidates_eval == M

            # Overflow in dot/bounds triggers clean brute-force fallback
            x_huge = np.full(N, 1e36, dtype=np.float32)
            r_huge = head.argmax(x_huge)
            assert r_huge.fallback_used and r_huge.candidates_eval == M

            # Input validation
            with pytest.raises(ValueError):
                head.topk(x_mixed, k=0)
            with pytest.raises(ValueError):
                head.topk(x_mixed, k=M + 1)
            with pytest.raises(ValueError):
                head.topk(x_mixed, k=1, strategy="invalid")
            with pytest.raises(ValueError):
                head.argmax(np.zeros(N + 1, dtype=np.float32))

    # Non-finite weight matrix falls back cleanly
    W_nan = W.copy()
    W_nan[5, 5] = np.nan
    with models_xl_q8h.Q8HOmegaHead(W_nan, group=64, use_native=True, use_vnni=False) as head_nan:
        with pytest.raises(ValueError):
            head_nan.score_bounds(x_mixed)
        r = head_nan.argmax(x_mixed)
        assert r.fallback_used and r.candidates_eval == M


def test_q8h_omega_head_cached_qwen_slice():
    snaps = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/model.safetensors"
    )))
    if not snaps:
        pytest.skip("Qwen2.5-0.5B-Instruct safetensors not cached")
    sf = Path(snaps[0])
    with open(sf, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr["model.embed_tokens.weight"]
        V, D = meta["shape"]
        a, b = meta["data_offsets"]
        mm = np.memmap(sf, dtype=np.uint8, mode="r", offset=8 + hdr_len)
        n_rows = min(8192, V)
        raw = mm[a:a + n_rows * D * 2]
        emb = np.ascontiguousarray((raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n_rows, D))

    rng = np.random.default_rng(2026)
    q_peak = emb[1234] + 0.002 * rng.standard_normal(D).astype(np.float32)
    q_rand = rng.standard_normal(D).astype(np.float32) * 5.0
    use_vnni = models_xl_q8h.host_has_avx512_vnni()
    with models_xl_q8h.Q8HOmegaHead(emb, group=64, use_native=True, use_vnni=use_vnni, openmp=True, threads=4) as head:
        r1 = _assert_exact_topk(head, q_peak, 1)
        assert int(r1.indices[0]) == 1234
        assert r1.pruned_pct > 99.0
        _assert_exact_topk(head, q_peak, 5)
        _assert_exact_topk(head, q_rand, 1)
        _assert_exact_topk(head, q_rand, 5)


@pytest.mark.parametrize(
    "cfg,toks",
    [
        (models_xl.Config(name="om-v1", D=64, NH=4, NKV=2, HD=16, FF=128, V=1, NL=1, SMAX=10), [0, 0, 0]),
        (models_xl.Config(name="om-v3", D=64, NH=4, NKV=2, HD=16, FF=128, V=3, NL=1, SMAX=10), [1, 2, 0]),
        (models_xl.Config(name="om-odd", D=64, NH=4, NKV=2, HD=16, FF=128, V=67, NL=2, SMAX=18, bias=True, tied=True), [1, 5, 9, 2, 7, 13]),
        # D=1088 -> ng=17 (> 16 SIMD width) exercises dynamic g0 += 16 mask loop!
        (models_xl.Config(name="om-ng17", D=1088, NH=17, NKV=1, HD=64, FF=1088, V=19, NL=1, SMAX=10, bias=False, tied=True), [3, 7, 1, 11]),
        (
            models_xl.Config(
                name="om-lfm2", D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=4,
                layer_types=("conv", "attn", "conv", "attn"),
                conv_k=3, conv_bias=True, qk_norm=True, SMAX=18,
            ),
            [3, 0, 6, 2, 4, 1],
        ),
    ],
)
def test_xlq8h_split4_omega_lm_head_parity(cfg: models_xl.Config, toks: list[int]):
    if not models_xl_q8h.host_has_avx512_vnni():
        pytest.skip("host/gcc lacks AVX-512 VNNI")
    w_f32 = models_xl.random_weights(cfg, seed=71)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=64)

    # Pure-XL rejects omega_lm_head=True
    with pytest.raises(ValueError, match="use_vnni=True"):
        models_xl_q8h.XLQ8HModel(cfg, qw, use_vnni=False, omega_lm_head=True)

    m_base = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=True, omega_lm_head=False)
    m_om = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=True, omega_lm_head=True)
    m_1t = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=True, omega_lm_head=True)
    try:
        lg_b = m_base.prefill(toks, batched=True)
        lg_o = m_om.prefill(toks, batched=True)
        m_1t.prefill(toks, batched=True)
        assert np.array_equal(lg_b, lg_o)

        ngen = min(6, cfg.SMAX - len(toks) + 1)
        g_b = m_base.generate_greedy(int(lg_b.argmax()), len(toks), ngen)
        g_o = m_om.generate_greedy(int(lg_o.argmax()), len(toks), ngen)
        g_1 = m_1t.generate_greedy(int(lg_o.argmax()), len(toks), ngen)
        assert g_o == g_b
        assert g_1 == g_b
        assert 0 < m_om.last_omega_cands <= cfg.V

        # Verify direct lm_head_split4_argmax fallback on NaN
        x_nan = np.zeros(cfg.D, dtype=np.float32)
        x_nan[0] = np.nan
        _idx, cands = m_om.lm_head_split4_argmax(x_nan)
        assert cands == cfg.V
    finally:
        m_base.close()
        m_om.close()
        m_1t.close()


def test_pure_xl_path_untouched():
    cfg = models_xl.Config(name="pure-xl", D=64, NH=4, NKV=2, HD=16, FF=128, V=19, NL=1, SMAX=12)
    w_f32 = models_xl.random_weights(cfg, seed=13)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=64)
    m = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False)
    try:
        c_src = Path(os.path.join(m._tmp, "model.c")).read_text(encoding="utf-8")
        assert "q8h_vnni.h" not in c_src
        assert "xl_q8h_vnni_split4_argmax_g64" not in c_src
        assert "xl_generate_greedy_omega" not in c_src
        lg = m.prefill([1, 2, 3], batched=True)
        assert lg.shape == (cfg.V,) and np.isfinite(lg).all()
    finally:
        m.close()
