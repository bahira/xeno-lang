"""Unit tests for notebooks/models_xl.py bug fixes, prefill LM-head skip, OpenMP, and BF16 weights."""

from __future__ import annotations

import inspect
import os
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import models_xl  # noqa: E402
import xlc  # noqa: E402


def test_config_from_state_dict_tied_detection():
    emb = np.arange(24, dtype=np.float32).reshape(6, 4)

    # Absent lm_head -> tied
    c_absent = models_xl.config_from_state_dict(
        models_xl.Config(tied=False),
        {"model.embed_tokens.weight": emb},
    )
    assert c_absent.tied is True

    # Shared view (same storage) -> tied
    c_shared = models_xl.config_from_state_dict(
        models_xl.Config(tied=False),
        {"model.embed_tokens.weight": emb, "lm_head.weight": emb},
    )
    assert c_shared.tied is True

    # Separate copy with identical values -> tied
    c_copy = models_xl.config_from_state_dict(
        models_xl.Config(tied=False),
        {"model.embed_tokens.weight": emb, "lm_head.weight": emb.copy()},
    )
    assert c_copy.tied is True

    # Distinct values -> untied
    other = emb.copy()
    other[0, 0] += 1.0
    c_untied = models_xl.config_from_state_dict(
        models_xl.Config(tied=True),
        {"model.embed_tokens.weight": emb, "lm_head.weight": other},
    )
    assert c_untied.tied is False


def test_prefill_skip_lm_head_exact_parity():
    cfg = models_xl.Config(name="prefill-skip", D=32, NH=4, NKV=2, HD=8, FF=64, V=24, NL=2, SMAX=16)
    w = models_xl.random_weights(cfg, seed=7)
    code, _ = xlc.compile_source(models_xl.xl_source(cfg))
    assert "xl_forward_hidden" in code
    m = re.search(r"void\s+xl_prefill_tokens\([^)]*\)\s*\{(.*?)\n\}", code, flags=re.DOTALL)
    assert m is not None, "xl_prefill_tokens definition not found"
    body = m.group(1)
    assert "xl_forward_hidden(" in body
    assert "xl_forward(" not in body
    # LM head matvec appears strictly after the token loop (inside `if (ntok > 0)`)
    assert len(re.findall(r"xl_matvec__", body)) == 1
    assert body.find("for (") < body.find("xl_matvec__")

    xm_batch = models_xl.XLModel(cfg, w)
    xm_step = models_xl.XLModel(cfg, w)
    try:
        toks = [3, 1, 4, 2, 5]
        lg_b = xm_batch.prefill(toks)
        lg_s = None
        for pos, t in enumerate(toks):
            lg_s = xm_step.step(t, pos)
        np.testing.assert_allclose(lg_b, lg_s, rtol=1e-6, atol=1e-6)

        kc = np.zeros_like(xm_batch.kc, dtype=np.float64)
        vc = np.zeros_like(xm_batch.vc, dtype=np.float64)
        cc = np.zeros_like(xm_batch.cc, dtype=np.float64)
        ref = None
        for pos, t in enumerate(toks):
            ref = models_xl.reference_step(cfg, w, kc, vc, cc, t, pos)
        assert float(np.abs(lg_b - ref).max()) < 1e-4
    finally:
        xm_batch.close()
        xm_step.close()


@pytest.mark.parametrize(
    "cfg",
    [
        models_xl.Config(name="omp-attn"),
        models_xl.Config(
            name="omp-lfm2",
            NL=4,
            layer_types=("conv", "attn", "conv", "attn"),
            conv_k=3,
            conv_bias=True,
            qk_norm=True,
            SMAX=16,
        ),
    ],
)
def test_openmp_parallel_det_bit_exact_parity(cfg: models_xl.Config):
    w = models_xl.random_weights(cfg, seed=11)
    xl_1t = models_xl.XLModel(cfg, w, openmp=False)
    xl_4t = models_xl.XLModel(cfg, w, openmp=True, threads=4)
    try:
        c_path = os.path.join(xl_4t._tmp, "model.c")
        c_src = Path(c_path).read_text(encoding="utf-8")
        assert "#pragma omp parallel for" in c_src

        toks = [2, 5, 1, 7][: cfg.SMAX // 2]
        lg_1 = xl_1t.prefill(toks)
        lg_4 = xl_4t.prefill(toks)
        assert np.array_equal(lg_1, lg_4)

        ngen = min(4, cfg.SMAX - len(toks) + 1)
        g_1 = xl_1t.generate_greedy(int(lg_1.argmax()), len(toks), ngen)
        g_4 = xl_4t.generate_greedy(int(lg_4.argmax()), len(toks), ngen)
        assert g_1 == g_4
    finally:
        xl_1t.close()
        xl_4t.close()


@pytest.mark.parametrize(
    "cfg",
    [
        models_xl.Config(name="bf16-attn"),
        models_xl.Config(name="bf16-tied-no-bias", NH=4, NKV=4, HD=8, bias=False, tied=True, SMAX=16, theta=500000.0),
        models_xl.Config(
            name="bf16-lfm2",
            NL=4,
            layer_types=("conv", "attn", "conv", "attn"),
            conv_k=3,
            conv_bias=True,
            qk_norm=True,
            SMAX=16,
        ),
    ],
)
def test_bf16_weights_parity_attn_and_conv(cfg: models_xl.Config):
    w_f32 = models_xl.random_weights(cfg, seed=19)
    w_u16 = models_xl.f32_to_bf16_u16(w_f32)
    w_ref = models_xl.bf16_u16_to_f32(w_u16)

    xl_b = models_xl.XLModel(cfg, w_u16, dtype="bf16", openmp=True, threads=4)
    xl_s = models_xl.XLModel(cfg, w_u16, dtype="bf16", openmp=True, threads=4)
    try:
        c_src = Path(os.path.join(xl_b._tmp, "model.c")).read_text(encoding="utf-8")
        assert "#pragma omp parallel for" in c_src
        cflags = xlc.default_c_flags(fast_math=False, openmp=True)
        if any(f in cflags for f in ("-mavx512f", "-mavx2")):
            assert ("_mm512_cvtepu16_epi32" in c_src) or ("_mm256_cvtepu16_epi32" in c_src)

        toks = [3, 0, 6, 2]
        lg_b = xl_b.prefill(toks)
        lg_s = None
        for pos, t in enumerate(toks):
            lg_s = xl_s.step(t, pos)
        assert np.array_equal(lg_b, lg_s)

        kc = np.zeros_like(xl_b.kc, dtype=np.float64)
        vc = np.zeros_like(xl_b.vc, dtype=np.float64)
        cc = np.zeros_like(xl_b.cc, dtype=np.float64)
        ref = None
        for pos, t in enumerate(toks):
            ref = models_xl.reference_step(cfg, w_ref, kc, vc, cc, t, pos)
        assert float(np.abs(lg_b - ref).max()) < 1e-4

        ngen = min(4, cfg.SMAX - len(toks) + 1)
        seq_b = xl_b.generate_greedy(int(lg_b.argmax()), len(toks), ngen)
        seq_s = [int(lg_s.argmax())]
        for pos in range(len(toks), len(toks) + ngen - 1):
            seq_s.append(int(xl_s.step(seq_s[-1], pos).argmax()))
        assert seq_b == seq_s
    finally:
        xl_b.close()
        xl_s.close()


def test_hf_run_passes_repetition_penalty_one():
    src = inspect.getsource(models_xl.hf_run)
    assert "repetition_penalty=1.0" in src


def test_f32_to_bf16_u16_chunked_and_edge_cases():
    cases = [
        (0x00000000, 0x0000),  # +0.0
        (0x80000000, 0x8000),  # -0.0
        (0x7F800000, 0x7F80),  # +inf
        (0xFF800000, 0xFF80),  # -inf
        (0x7F800001, 0x7FC0),  # sNaN -> qNaN
        (0x7FC00000, 0x7FC0),  # qNaN
        (0xFFFFFFFF, 0xFFFF),  # -qNaN
        (0x3F808000, 0x3F80),  # tie-to-even down
        (0x3F818000, 0x3F82),  # tie-to-even up
        (0x7F7FFFFF, 0x7F80),  # max finite overflow -> +inf
    ]
    u_in = np.array([c[0] for c in cases], dtype=np.uint32)
    expected = np.array([c[1] for c in cases], dtype=np.uint16)
    got = models_xl.f32_to_bf16_u16(u_in.view(np.float32), chunk=3)
    np.testing.assert_array_equal(got, expected)

    rng = np.random.default_rng(42)
    mat = rng.standard_normal((5, 5)).astype(np.float32)
    got_small = models_xl.f32_to_bf16_u16(mat, chunk=7)
    got_large = models_xl.f32_to_bf16_u16(mat, chunk=100)
    assert got_small.shape == (5, 5)
    assert got_small.dtype == np.uint16
    np.testing.assert_array_equal(got_small, got_large)

    empty = np.empty((0, 4), dtype=np.float32)
    got_empty = models_xl.f32_to_bf16_u16(empty, chunk=7)
    assert got_empty.shape == (0, 4)
    assert got_empty.dtype == np.uint16
