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


@pytest.mark.parametrize(
    "cfg,toks,dtype",
    [
        (models_xl.Config(name="bat-attn", SMAX=16), [3, 1, 4, 2, 5], "f32"),
        (models_xl.Config(name="bat-attn-bf16", SMAX=16), [3, 1, 4, 2, 5, 7, 0, 6, 2], "bf16"),
        (
            models_xl.Config(
                name="bat-odd-m-smax",
                D=12, NH=2, NKV=1, HD=6, FF=19, V=11, NL=2, SMAX=10, bias=True,
            ),
            [1, 3, 5, 7, 2, 4, 6, 8, 9],
            "f32",
        ),
        (
            models_xl.Config(
                name="bat-odd-bf16",
                D=12, NH=2, NKV=1, HD=6, FF=19, V=11, NL=2, SMAX=10, bias=False, tied=True,
            ),
            [1, 3, 5, 7, 2, 4, 6, 8, 9],
            "bf16",
        ),
        (
            models_xl.Config(
                name="bat-lfm2",
                NL=4,
                layer_types=("conv", "attn", "conv", "attn"),
                conv_k=3,
                conv_bias=True,
                qk_norm=True,
                SMAX=16,
            ),
            [3, 0, 6, 2, 4, 1, 7],
            "bf16",
        ),
    ],
)
def test_prefill_batched_parity_and_odd_shapes(cfg: models_xl.Config, toks: list[int], dtype: str):
    w_f32 = models_xl.random_weights(cfg, seed=29)
    w_xl = models_xl.f32_to_bf16_u16(w_f32) if dtype == "bf16" else w_f32
    w_ref = models_xl.bf16_u16_to_f32(w_xl) if dtype == "bf16" else w_f32

    xl_1t = models_xl.XLModel(cfg, w_xl, dtype=dtype, openmp=False)
    xl_4t = models_xl.XLModel(cfg, w_xl, dtype=dtype, openmp=True, threads=4)
    xl_seq = models_xl.XLModel(cfg, w_xl, dtype=dtype, openmp=False)
    try:
        c_src = Path(os.path.join(xl_4t._tmp, "model.c")).read_text(encoding="utf-8")
        assert "void xl_prefill_batched(" in c_src
        mm_bodies = list(
            re.finditer(
                r"static inline void xl_mm_batch__\w+\([^)]*\)\s*\{(.*?)\n\}",
                c_src,
                flags=re.DOTALL,
            )
        )
        assert mm_bodies
        assert all("#pragma omp parallel for" in mm.group(1) for mm in mm_bodies)

        lg_b1 = xl_1t.prefill(toks, batched=True)
        lg_b4 = xl_4t.prefill(toks, batched=True)
        lg_nb = xl_seq.prefill(toks, batched=False)

        assert np.array_equal(lg_b1, lg_b4)
        np.testing.assert_allclose(lg_b1, lg_nb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xl_1t.kc, xl_seq.kc, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xl_1t.vc, xl_seq.vc, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xl_1t.cc, xl_seq.cc, rtol=1e-6, atol=1e-6)

        # Incremental chunked prefill (start_pos > 0) matches single-shot prefill.
        split = max(2, len(toks) // 2)
        xl_b4_inc_kc = xl_4t.kc.copy()
        xl_4t.kc.fill(0.0)
        xl_4t.vc.fill(0.0)
        xl_4t.cc.fill(0.0)
        _ = xl_4t.prefill(toks[:split], start_pos=0, batched=True)
        lg_inc = xl_4t.prefill(toks[split:], start_pos=split, batched=True)
        np.testing.assert_allclose(lg_inc, lg_b1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xl_4t.kc, xl_b4_inc_kc, rtol=1e-6, atol=1e-6)

        # Compare against float64 reference.
        kc = np.zeros_like(xl_1t.kc, dtype=np.float64)
        vc = np.zeros_like(xl_1t.vc, dtype=np.float64)
        cc = np.zeros_like(xl_1t.cc, dtype=np.float64)
        ref = None
        for pos, tk in enumerate(toks):
            ref = models_xl.reference_step(cfg, w_ref, kc, vc, cc, tk, pos)
        assert float(np.abs(lg_b1 - ref).max()) < 1e-4

        # Follow-up greedy decode after batched prefill matches sequential prefill.
        if len(toks) < cfg.SMAX:
            g_b = xl_1t.generate_greedy(int(lg_b1.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            g_s = xl_seq.generate_greedy(int(lg_nb.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            assert g_b == g_s
    finally:
        xl_1t.close()
        xl_4t.close()
        xl_seq.close()


@pytest.mark.parametrize(
    "cfg,toks,group",
    [
        (
            models_xl.Config(
                name="q8h-tied-odd-v",
                D=64, NH=4, NKV=2, HD=16, FF=128, V=67, NL=2, SMAX=18, bias=True, tied=True,
            ),
            [1, 5, 9, 2, 7, 13, 0, 11, 4, 15, 3, 8, 6, 12, 10, 14, 16],
            64,
        ),
        (
            models_xl.Config(
                name="q8h-untied-g32",
                D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=2, SMAX=12, bias=False, tied=False,
            ),
            [2, 4, 6, 8, 1, 3, 5, 7, 9],
            32,
        ),
        (
            models_xl.Config(
                name="q8h-lfm2-hybrid",
                D=64, NH=4, NKV=2, HD=16, FF=128, V=32, NL=4,
                layer_types=("conv", "attn", "conv", "attn"),
                conv_k=3, conv_bias=True, qk_norm=True, SMAX=18,
            ),
            [3, 0, 6, 2, 4, 1, 7, 5, 9],
            64,
        ),
    ],
)
def test_q8h_parity_omp_batched_and_hybrid(cfg: models_xl.Config, toks: list[int], group: int):
    import models_xl_q8h

    w_f32 = models_xl.random_weights(cfg, seed=41)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=group)
    w_ref = models_xl_q8h.dequantize_q8h_to_f32(cfg, qw)

    xl_1t = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False)
    xl_4t = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=False)
    xl_seq = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False)
    try:
        c_src = Path(os.path.join(xl_4t._tmp, "model.c")).read_text(encoding="utf-8")
        for pat in (
            r"static inline void xl_mv_q8h__\w+\([^)]*\)\s*\{(.*?)\n\}",
            r"static inline void xl_mm_q8h__\w+\([^)]*\)\s*\{(.*?)\n\}",
        ):
            bodies = list(re.finditer(pat, c_src, flags=re.DOTALL))
            assert bodies
            assert all("#pragma omp parallel for" in m.group(1) for m in bodies)

        lg_b1 = xl_1t.prefill(toks, batched=True)
        lg_b4 = xl_4t.prefill(toks, batched=True)
        lg_nb = xl_seq.prefill(toks, batched=False)

        assert np.array_equal(lg_b1, lg_b4)
        np.testing.assert_allclose(lg_b1, lg_nb, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.kc, xl_seq.kc, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.vc, xl_seq.vc, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.cc, xl_seq.cc, rtol=1e-5, atol=1e-5)

        split = max(2, len(toks) // 2)
        kc_ref = xl_4t.kc.copy()
        xl_4t.kc.fill(0.0)
        xl_4t.vc.fill(0.0)
        xl_4t.cc.fill(0.0)
        _ = xl_4t.prefill(toks[:split], start_pos=0, batched=True)
        lg_inc = xl_4t.prefill(toks[split:], start_pos=split, batched=True)
        np.testing.assert_allclose(lg_inc, lg_b1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_4t.kc, kc_ref, rtol=1e-5, atol=1e-5)

        kc = np.zeros_like(xl_1t.kc, dtype=np.float64)
        vc = np.zeros_like(xl_1t.vc, dtype=np.float64)
        cc = np.zeros_like(xl_1t.cc, dtype=np.float64)
        ref = None
        for pos, tk in enumerate(toks):
            ref = models_xl.reference_step(cfg, w_ref, kc, vc, cc, tk, pos)
        assert float(np.abs(lg_b1 - ref).max()) < 2e-4

        if len(toks) < cfg.SMAX:
            g_b = xl_1t.generate_greedy(int(lg_b1.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            g_s = xl_seq.generate_greedy(int(lg_nb.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            assert g_b == g_s
    finally:
        xl_1t.close()
        xl_4t.close()
        xl_seq.close()


def test_q8h_rejects_bad_group():
    import models_xl_q8h

    c_small = models_xl.Config(name="bad", D=16, NH=2, NKV=1, HD=8, FF=32, V=8, NL=1, SMAX=8)
    with pytest.raises(ValueError):
        models_xl_q8h.layout_q8h(c_small, group=64)
    c_ok = models_xl.Config(name="bad-g", D=64, NH=4, NKV=2, HD=16, FF=128, V=16, NL=1, SMAX=8)
    with pytest.raises(ValueError):
        models_xl_q8h.layout_q8h(c_ok, group=48)


@pytest.mark.parametrize(
    "cfg,toks",
    [
        (
            models_xl.Config(
                name="q8h-vnni-odd-v",
                D=64, NH=4, NKV=2, HD=16, FF=128, V=67, NL=2, SMAX=18, bias=True, tied=True,
            ),
            [1, 5, 9, 2, 7, 13, 0, 11, 4, 15, 3, 8, 6, 12, 10, 14, 16],
        ),
        (
            models_xl.Config(
                name="q8h-vnni-lfm2",
                D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=4,
                layer_types=("conv", "attn", "conv", "attn"),
                conv_k=3, conv_bias=True, qk_norm=True, SMAX=18,
            ),
            [3, 0, 6, 2, 4, 1],
        ),
    ],
)
def test_q8h_vnni_parity(cfg: models_xl.Config, toks: list[int]):
    import models_xl_q8h

    if not models_xl_q8h.host_has_avx512_vnni():
        pytest.skip("host/gcc lacks AVX-512 VNNI")

    w_f32 = models_xl.random_weights(cfg, seed=53)
    qw = models_xl_q8h.f32_to_q8h(cfg, w_f32, group=64)
    xl_1t = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=True)
    xl_4t = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=4, use_vnni=True)
    xl_seq = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=True)
    xl_ref = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=False, use_vnni=False)
    try:
        c_src = Path(os.path.join(xl_4t._tmp, "model.c")).read_text(encoding="utf-8")
        assert '#include "q8h_vnni.h"' in c_src
        assert "xl_q8h_vnni_mv_g64(" in c_src
        assert "xl_q8h_vnni_mm_g64(" in c_src

        lg_b1 = xl_1t.prefill(toks, batched=True)
        lg_b4 = xl_4t.prefill(toks, batched=True)
        lg_nb = xl_seq.prefill(toks, batched=False)
        lg_xl = xl_ref.prefill(toks, batched=True)

        assert np.array_equal(lg_b1, lg_b4)
        np.testing.assert_allclose(lg_b1, lg_nb, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.kc, xl_seq.kc, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.vc, xl_seq.vc, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_1t.cc, xl_seq.cc, rtol=1e-5, atol=1e-5)

        split = max(2, len(toks) // 2)
        kc_ref = xl_4t.kc.copy()
        xl_4t.kc.fill(0.0)
        xl_4t.vc.fill(0.0)
        xl_4t.cc.fill(0.0)
        _ = xl_4t.prefill(toks[:split], start_pos=0, batched=True)
        lg_inc = xl_4t.prefill(toks[split:], start_pos=split, batched=True)
        np.testing.assert_allclose(lg_inc, lg_b1, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xl_4t.kc, kc_ref, rtol=1e-5, atol=1e-5)

        a64, b64 = lg_b1.astype(np.float64), lg_xl.astype(np.float64)
        cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))
        assert cos > 0.9995, f"VNNI vs pure-XL cos too low: {cos}"
        assert int(lg_b1.argmax()) == int(lg_xl.argmax())

        if len(toks) < cfg.SMAX:
            g_v = xl_1t.generate_greedy(int(lg_b1.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            g_s = xl_seq.generate_greedy(int(lg_nb.argmax()), len(toks), min(3, cfg.SMAX - len(toks) + 1))
            assert g_v == g_s
    finally:
        xl_1t.close()
        xl_4t.close()
        xl_seq.close()
        xl_ref.close()


def test_q8h_cache_roundtrip_and_tamper(tmp_path: Path):
    import models_xl_q8h

    c = models_xl.Config(name="cache-a", D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=2, SMAX=16)
    w_f32 = models_xl.random_weights(c, seed=7)
    qw = models_xl_q8h.f32_to_q8h(c, w_f32, group=64)
    p = tmp_path / "model.q8h"
    models_xl_q8h.save_q8h(p, c, qw)

    # Reusable across different name and SMAX.
    c_other_smax = models_xl.Config(name="cache-b", D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=2, SMAX=64)
    loaded = models_xl_q8h.load_q8h(p, c_other_smax)
    assert loaded.group == qw.group
    assert np.array_equal(loaded.wq, qw.wq)
    assert np.array_equal(loaded.ws, qw.ws)
    assert np.array_equal(loaded.wf, qw.wf)

    # Reject structural config mismatch.
    c_bad = models_xl.Config(name="cache-c", D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=3, SMAX=16)
    with pytest.raises(ValueError, match="config mismatch"):
        models_xl_q8h.load_q8h(p, c_bad)

    # Reject 1-bit payload tamper via SHA-256.
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 0x01
    p_bad = tmp_path / "tampered.q8h"
    p_bad.write_bytes(raw)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        models_xl_q8h.load_q8h(p_bad, c)

    # Reject bad magic / truncation.
    p_short = tmp_path / "short.q8h"
    p_short.write_bytes(b"NOPE")
    with pytest.raises(ValueError):
        models_xl_q8h.load_q8h(p_short, c)


def test_models_xl_cli_omega_and_group_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import types
    import models_xl_q8h

    # --omega-lm-head without --dtype q8h fails fast via argparse.
    r = subprocess.run(
        [sys.executable, str(Path(models_xl.__file__)), "--omega-lm-head"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 2
    assert "--omega-lm-head requires --dtype q8h" in r.stderr

    # hf_run rejects omega_lm_head=True when dtype != "q8h" before touching HF.
    fake_torch = types.SimpleNamespace(float32="f32")
    fake_tf = types.SimpleNamespace(AutoModelForCausalLM=None, AutoTokenizer=None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    with pytest.raises(ValueError, match="requires dtype='q8h'"):
        models_xl.hf_run("unused", dtype="f32", omega_lm_head=True)

    # hf_run rejects explicit q8_group differing from .q8h cache group.
    c = models_xl.Config(name="grp-check", D=64, NH=4, NKV=2, HD=16, FF=128, V=35, NL=2, SMAX=16)
    qw = models_xl_q8h.f32_to_q8h(c, models_xl.random_weights(c, seed=11), group=64)
    cache_path = tmp_path / "g64.q8h"
    models_xl_q8h.save_q8h(cache_path, c, qw)

    class _FakeHF:
        def eval(self): return self
        def state_dict(self): return {}

    monkeypatch.setattr(models_xl, "config_from_hf", lambda _hf: models_xl.Config(**vars(c)))
    monkeypatch.setattr(models_xl, "config_from_state_dict", lambda cfg, _sd: cfg)
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda _id: object())
    fake_tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda _id, **_kw: _FakeHF())
    with pytest.raises(ValueError, match="cache group mismatch"):
        models_xl.hf_run("fake", dtype="q8h", q8_group=128, q8_cache=str(cache_path))


def test_qd_ne_d_parity_f32_bf16_q8h_and_hybrid(tmp_path: Path):
    import models_xl_q8h

    # Pure attention QD = 4 * 32 = 128 != D = 64 (Qwen3-style with qk_norm + bias).
    c_attn = models_xl.Config(
        name="qd-wide-attn",
        D=64, NH=4, NKV=2, HD=32, FF=128, V=48, NL=2, SMAX=20,
        bias=True, tied=True, qk_norm=True,
    )
    toks = [1, 7, 3, 12, 5, 9, 2, 11, 4]
    w_f32 = models_xl.random_weights(c_attn, seed=71)
    w_bf16 = models_xl.f32_to_bf16_u16(w_f32)
    w_bf16_ref = models_xl.bf16_u16_to_f32(w_bf16)

    for dtype, w_xl, w_ref, tol in (
        ("f32", w_f32, w_f32, 1e-4),
        ("bf16", w_bf16, w_bf16_ref, 1e-4),
    ):
        m_b = models_xl.XLModel(c_attn, w_xl, dtype=dtype, openmp=False)
        m_s = models_xl.XLModel(c_attn, w_xl, dtype=dtype, openmp=False)
        try:
            lg_b = m_b.prefill(toks, batched=True)
            lg_s = m_s.prefill(toks, batched=False)
            np.testing.assert_allclose(lg_b, lg_s, rtol=1e-5, atol=1e-5)
            kc = np.zeros_like(m_b.kc, dtype=np.float64)
            vc = np.zeros_like(m_b.vc, dtype=np.float64)
            cc = np.zeros_like(m_b.cc, dtype=np.float64)
            ref = None
            for pos, tk in enumerate(toks):
                ref = models_xl.reference_step(c_attn, w_ref, kc, vc, cc, tk, pos)
            assert float(np.abs(lg_b - ref).max()) < tol
        finally:
            m_b.close()
            m_s.close()

    # Q8H pack/cache roundtrip + pure XL + VNNI + omega_lm_head.
    qw = models_xl_q8h.f32_to_q8h(c_attn, w_f32, group=64)
    w_qref = models_xl_q8h.dequantize_q8h_to_f32(c_attn, qw)
    cache_p = tmp_path / "qd_wide.q8h"
    models_xl_q8h.save_q8h(cache_p, c_attn, qw)
    qw2 = models_xl_q8h.load_q8h(cache_p, c_attn)
    assert np.array_equal(qw2.wq, qw.wq)
    assert np.array_equal(qw2.ws, qw.ws)
    assert np.array_equal(qw2.wf, qw.wf)

    kc = np.zeros((c_attn.NL, c_attn.SMAX, c_attn.NKV * c_attn.HD), dtype=np.float64)
    vc = np.zeros_like(kc)
    cc = np.zeros((c_attn.NL, c_attn.conv_k, c_attn.D), dtype=np.float64)
    ref_q = None
    for pos, tk in enumerate(toks):
        ref_q = models_xl.reference_step(c_attn, w_qref, kc, vc, cc, tk, pos)

    modes = [(False, False)]
    if models_xl_q8h.host_has_avx512_vnni():
        modes.extend([(True, False), (True, True)])
    for use_vnni, omega in modes:
        qm_b = models_xl_q8h.XLQ8HModel(c_attn, qw2, use_vnni=use_vnni, omega_lm_head=omega)
        qm_s = models_xl_q8h.XLQ8HModel(c_attn, qw2, use_vnni=use_vnni, omega_lm_head=False)
        try:
            lg_qb = qm_b.prefill(toks, batched=True)
            lg_qs = qm_s.prefill(toks, batched=False)
            np.testing.assert_allclose(lg_qb, lg_qs, rtol=1e-4, atol=1e-4)
            if not use_vnni:
                assert float(np.abs(lg_qb - ref_q).max()) < 5e-4
            else:
                a64, b64 = lg_qb.astype(np.float64), ref_q.astype(np.float64)
                cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))
                assert cos > 0.9995, f"VNNI vs f64 ref cos too low: {cos}"
                assert int(lg_qb.argmax()) == int(ref_q.argmax())
            if omega:
                g_om = qm_b.generate_greedy(int(lg_qb.argmax()), len(toks), 4)
                g_std = qm_s.generate_greedy(int(lg_qs.argmax()), len(toks), 4)
                assert g_om == g_std
        finally:
            qm_b.close()
            qm_s.close()

    # Hybrid conv+attn with QD = 128 != D = 64 exercises the dedicated cv_b workspace buffer.
    c_hyb = models_xl.Config(
        name="qd-wide-hybrid",
        D=64, NH=4, NKV=2, HD=32, FF=128, V=36, NL=2,
        layer_types=("conv", "attn"), conv_k=3, conv_bias=True, qk_norm=True, SMAX=18,
    )
    wh = models_xl.random_weights(c_hyb, seed=83)
    hm_b = models_xl.XLModel(c_hyb, wh, dtype="f32")
    hm_s = models_xl.XLModel(c_hyb, wh, dtype="f32")
    try:
        lg_hb = hm_b.prefill(toks, batched=True)
        lg_hs = hm_s.prefill(toks, batched=False)
        np.testing.assert_allclose(lg_hb, lg_hs, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(hm_b.cc, hm_s.cc, rtol=1e-5, atol=1e-5)
    finally:
        hm_b.close()
        hm_s.close()

    qwh = models_xl_q8h.f32_to_q8h(c_hyb, wh, group=64)
    hq_b = models_xl_q8h.XLQ8HModel(c_hyb, qwh, use_vnni=False)
    hq_s = models_xl_q8h.XLQ8HModel(c_hyb, qwh, use_vnni=False)
    try:
        lg_hqb = hq_b.prefill(toks, batched=True)
        lg_hqs = hq_s.prefill(toks, batched=False)
        np.testing.assert_allclose(lg_hqb, lg_hqs, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(hq_b.cc, hq_s.cc, rtol=1e-4, atol=1e-4)
    finally:
        hq_b.close()
        hq_s.close()

    # _check_q8_cfg rejects attn QD not divisible by q8_group (D=64, FF=128 divisible, QD=4*24=96 % 64 != 0).
    c_bad_qd = models_xl.Config(
        name="bad-qd-g64", D=64, NH=4, NKV=2, HD=24, FF=128, V=32, NL=1, SMAX=8,
    )
    with pytest.raises(ValueError, match="NH\\*HD"):
        models_xl_q8h.layout_q8h(c_bad_qd, group=64)


def test_state_dict_to_q8h_bit_exact():
    import models_xl_q8h

    rng = np.random.default_rng(101)

    def _sd_from_flat(c: models_xl.Config, w: np.ndarray) -> dict[str, np.ndarray]:
        off = models_xl.layout(c)
        D, QD, KV, FF, V = c.D, c.NH * c.HD, c.NKV * c.HD, c.FF, c.V
        sd: dict[str, np.ndarray] = {
            "model.embed_tokens.weight": w[off["EMB"]:off["EMB"] + V * D].reshape(V, D).copy(),
            "model.norm.weight": w[off["NORM"]:off["NORM"] + D].copy(),
        }
        if not c.tied:
            sd["lm_head.weight"] = w[off["LM"]:off["LM"] + V * D].reshape(V, D).copy()
        for i, t in enumerate(models_xl.layer_types(c)):
            li = off["L"][i]
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = w[li["R1"]:li["R1"] + D].copy()
            if t == "attn":
                for field, pre, M, N in (
                    ("WQ", "q_proj", QD, D), ("WK", "k_proj", KV, D),
                    ("WV", "v_proj", KV, D), ("WO", "o_proj", D, QD),
                ):
                    sd[f"{p}.self_attn.{pre}.weight"] = w[li[field]:li[field] + M * N].reshape(M, N).copy()
                    if c.bias and ("B" + field[1]) in li:
                        bkey = "out_proj" if pre == "o_proj" else pre
                        sd[f"{p}.self_attn.{bkey}.bias"] = w[li["B" + field[1]]:li["B" + field[1]] + M].copy()
                if c.qk_norm:
                    sd[f"{p}.self_attn.q_norm.weight"] = w[li["QN"]:li["QN"] + c.HD].copy()
                    sd[f"{p}.self_attn.k_norm.weight"] = w[li["KN"]:li["KN"] + c.HD].copy()
            else:
                sd[f"{p}.conv.in_proj.weight"] = w[li["WIN"]:li["WIN"] + 3 * D * D].reshape(3 * D, D).copy()
                sd[f"{p}.conv.conv.weight"] = w[li["WCV"]:li["WCV"] + D * c.conv_k].reshape(D, c.conv_k).copy()
                sd[f"{p}.conv.out_proj.weight"] = w[li["WOUT"]:li["WOUT"] + D * D].reshape(D, D).copy()
                if c.conv_bias:
                    sd[f"{p}.conv.in_proj.bias"] = w[li["BIN"]:li["BIN"] + 3 * D].copy()
                    sd[f"{p}.conv.conv.bias"] = w[li["BCV"]:li["BCV"] + D].copy()
                    sd[f"{p}.conv.out_proj.bias"] = w[li["BOUT"]:li["BOUT"] + D].copy()
            sd[f"{p}.post_attention_layernorm.weight"] = w[li["R2"]:li["R2"] + D].copy()
            sd[f"{p}.mlp.gate_proj.weight"] = w[li["GATE"]:li["GATE"] + FF * D].reshape(FF, D).copy()
            sd[f"{p}.mlp.up_proj.weight"] = w[li["UP"]:li["UP"] + FF * D].reshape(FF, D).copy()
            sd[f"{p}.mlp.down_proj.weight"] = w[li["DOWN"]:li["DOWN"] + D * FF].reshape(D, FF).copy()
        return sd

    configs = [
        models_xl.Config(name="sd-tied-qd", D=64, NH=4, NKV=2, HD=32, FF=128, V=48, NL=2, SMAX=16, bias=True, tied=True, qk_norm=True),
        models_xl.Config(name="sd-untied-qd", D=64, NH=4, NKV=2, HD=32, FF=128, V=48, NL=2, SMAX=16, bias=False, tied=False, qk_norm=True),
        models_xl.Config(name="sd-lfm2", D=64, NH=4, NKV=2, HD=16, FF=128, V=36, NL=2, layer_types=("conv", "attn"), conv_k=3, conv_bias=True, qk_norm=True, SMAX=16),
    ]
    for cfg in configs:
        w = (rng.standard_normal(models_xl.layout(cfg)["WT"]) * 0.1).astype(np.float32)
        sd = _sd_from_flat(cfg, w)
        qw_ref = models_xl_q8h.f32_to_q8h(cfg, models_xl.hf_weights(cfg, sd, dtype="f32"), group=64)
        qw_stream = models_xl_q8h.state_dict_to_q8h(cfg, sd, group=64, chunk_rows=17)
        assert np.array_equal(qw_stream.wq, qw_ref.wq)
        assert np.array_equal(qw_stream.ws, qw_ref.ws)
        assert np.array_equal(qw_stream.wf, qw_ref.wf)


