#!/usr/bin/env python3
"""Parity, sibling-isolation, --facts, and @prop tests for lib/dice_bole.xl."""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402
from xlc_core import check_xl_properties, verify_facts_receipt  # noqa: E402

RUNTIME_DIR = ROOT / "runtime"
XL_SRC = xlc.find_lib_dir() / "dice_bole.xl"
XLC_PATH = ROOT / "xlc.py"

DICE_MAX_V = 64
BOLE_MAX_T = 16
BOLE_D = 16


def _py_dice_mix64(x: int) -> int:
    mask = (1 << 64) - 1
    z = (((x ^ (x >> 30)) & mask) * 0xBF58476D1CE4E5B9) & mask
    z = (((z ^ (z >> 27)) & mask) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def _py_dice_hash64(seed: int, stream_id: int, abs_pos: int, token_id: int) -> int:
    mask = (1 << 64) - 1
    h = _py_dice_mix64((seed ^ 0x9E3779B97F4A7C15) & mask)
    h = _py_dice_mix64((h ^ ((stream_id * 0x517CC1B727220A95 + 0x9E3779B97F4A7C15) & mask)) & mask)
    h = _py_dice_mix64((h ^ ((abs_pos * 0xD6E8FEB86659FD93 + 0xBF58476D1CE4E5B9) & mask)) & mask)
    h = _py_dice_mix64((h ^ ((token_id * 0x94D049BB133111EB + 0x517CC1B727220A95) & mask)) & mask)
    return h


def _branching_parent() -> np.ndarray:
    return np.array(
        [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 8, 9, 9, 13],
        dtype=np.int32,
    )


def _build_anc_mask(parent: np.ndarray) -> np.ndarray:
    n = int(parent.shape[0])
    mask = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        cur = int(i)
        while cur >= 0:
            mask[i, cur] = 1
            cur = int(parent[cur])
    return mask


def _ref_sequential_deltanet_tree(
    s_pre: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    log_decay: np.ndarray,
    beta: np.ndarray,
    parent: np.ndarray,
):
    n = int(parent.shape[0])
    states = {}
    outs = np.zeros((n, BOLE_D), dtype=np.float64)
    for i in range(n):
        p = int(parent[i])
        s_in = s_pre.astype(np.float64).copy() if p < 0 else states[p].copy()
        alpha = math.exp(float(log_decay[i]))
        b = float(beta[i])
        ki = k[i].astype(np.float64)
        vi = v[i].astype(np.float64)
        qi = q[i].astype(np.float64)
        kv_mem = s_in.T @ ki
        delta = b * (vi - alpha * kv_mem)
        s_out = alpha * s_in + np.outer(ki, delta)
        outs[i] = s_out.T @ qi
        states[i] = s_out
    return outs, states


@pytest.fixture(scope="module")
def dice_bole_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("dice_bole_build")
    c_path = build_dir / "dice_bole.c"
    man_path = build_dir / "dice_bole.json"
    facts_path = build_dir / "dice_bole.facts.json"
    so_path = build_dir / "libdice_bole.so"

    res = subprocess.run(
        [
            sys.executable,
            str(XLC_PATH),
            str(XL_SRC),
            "-o",
            str(c_path),
            "--manifest",
            str(man_path),
            "--facts",
            str(facts_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    assert verify_facts_receipt(facts)["valid"]
    assert facts["summary"]["zero_alloc_exports"] == 6
    assert facts["summary"]["zero_io_exports"] == 6
    # M009: 3 array-output kernels write params, so 3/6 scalar exports are inferred @pure.
    assert facts["summary"]["pure_exports"] == 3

    cc_res = subprocess.run(
        [
            "gcc",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{RUNTIME_DIR}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert cc_res.returncode == 0, cc_res.stderr

    lib = ctypes.CDLL(str(so_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.xl_dice_hash64.argtypes = [ctypes.c_uint64] * 4
    lib.xl_dice_hash64.restype = ctypes.c_uint64

    lib.xl_dice_u01_f64.argtypes = [ctypes.c_uint64] * 4
    lib.xl_dice_u01_f64.restype = ctypes.c_double

    lib.xl_dice_gumbel_f64.argtypes = [ctypes.c_uint64] * 3
    lib.xl_dice_gumbel_f64.restype = ctypes.c_double

    lib.xl_dice_score_tokens_f32.argtypes = [
        f32p, f32p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float, f32p
    ]
    lib.xl_dice_score_tokens_f32.restype = ctypes.c_int32

    lib.xl_bole_deltanet_tree_verify_f32.argtypes = [
        f32p, f32p, f32p, f32p, f32p, f32p, i32p, i32p, ctypes.c_int32, f32p, f32p
    ]
    lib.xl_bole_deltanet_tree_verify_f32.restype = None

    lib.xl_bole_deltanet_tree_commit_f32.argtypes = [
        f32p, f32p, f32p, f32p, i32p, i32p, ctypes.c_int32
    ]
    lib.xl_bole_deltanet_tree_commit_f32.restype = None

    return lib


def test_dice_prng_parity_and_scoring(dice_bole_lib) -> None:
    lib = dice_bole_lib
    for seed in (0, 42, 0xDEADBEEF12345678):
        for pos in (0, 7, 1024):
            for tok in (0, 1, 151935):
                got_h = int(lib.xl_dice_hash64(seed, 1, pos, tok))
                exp_h = _py_dice_hash64(seed, 1, pos, tok)
                assert got_h == exp_h
                u = float(lib.xl_dice_u01_f64(seed, 1, pos, tok))
                assert 0.0 < u < 1.0
                g = float(lib.xl_dice_gumbel_f64(seed, pos, tok))
                assert math.isfinite(g)
                assert abs(g - (-math.log(-math.log(u)))) < 1e-12

    rng = np.random.default_rng(7)
    logits = np.zeros(DICE_MAX_V, dtype=np.float32)
    gumbel = np.zeros(DICE_MAX_V, dtype=np.float32)
    n_vocab = 29
    logits[:n_vocab] = rng.standard_normal(n_vocab).astype(np.float32)
    gumbel[:n_vocab] = np.array(
        [lib.xl_dice_gumbel_f64(99, 3, v) for v in range(n_vocab)], dtype=np.float32
    )
    probs = np.empty(DICE_MAX_V, dtype=np.float32)
    best = int(
        lib.xl_dice_score_tokens_f32(
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gumbel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_vocab,
            ctypes.c_float(1.0),
            ctypes.c_float(0.7),
            ctypes.c_float(0.8),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    scaled = (1.0 * logits[:n_vocab].astype(np.float64) + 0.7 * gumbel[:n_vocab].astype(np.float64)) / 0.8
    exp_p = np.exp(scaled - scaled.max())
    exp_p /= exp_p.sum()
    assert best == int(np.argmax(scaled))
    assert np.all(probs[n_vocab:] == 0.0)
    assert abs(float(probs[:n_vocab].sum()) - 1.0) < 1e-5
    assert float(np.max(np.abs(probs[:n_vocab].astype(np.float64) - exp_p))) < 1e-5


def test_bole_tree_verify_commit_and_sibling_isolation(dice_bole_lib) -> None:
    lib = dice_bole_lib
    rng = np.random.default_rng(2027)
    for parent in (_branching_parent(), np.arange(-1, BOLE_MAX_T - 1, dtype=np.int32)):
        anc = _build_anc_mask(parent)
        s_pre = (rng.standard_normal((BOLE_D, BOLE_D)) * 0.25).astype(np.float32)
        q = rng.standard_normal((BOLE_MAX_T, BOLE_D)).astype(np.float32)
        k = rng.standard_normal((BOLE_MAX_T, BOLE_D)).astype(np.float32)
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        v = rng.standard_normal((BOLE_MAX_T, BOLE_D)).astype(np.float32)
        log_decay = (-np.abs(rng.standard_normal(BOLE_MAX_T)) * 0.35 - 0.02).astype(np.float32)
        beta = (0.15 + 0.75 * rng.random(BOLE_MAX_T)).astype(np.float32)

        out_o = np.empty((BOLE_MAX_T, BOLE_D), dtype=np.float32)
        out_u = np.empty((BOLE_MAX_T, BOLE_D), dtype=np.float32)
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        lib.xl_bole_deltanet_tree_verify_f32(
            s_pre.ctypes.data_as(f32p),
            q.ctypes.data_as(f32p),
            k.ctypes.data_as(f32p),
            v.ctypes.data_as(f32p),
            log_decay.ctypes.data_as(f32p),
            beta.ctypes.data_as(f32p),
            parent.ctypes.data_as(i32p),
            anc.ctypes.data_as(i32p),
            BOLE_MAX_T,
            out_o.ctypes.data_as(f32p),
            out_u.ctypes.data_as(f32p),
        )

        ref_o, ref_states = _ref_sequential_deltanet_tree(s_pre, q, k, v, log_decay, beta, parent)
        max_err = float(np.max(np.abs(out_o.astype(np.float64) - ref_o)))
        assert max_err < 1e-5, f"Bole tree verify max_err={max_err:.3e}"

        # Commit leaf path [0, 1, 4, 9, 13, 15] (or chain prefix [0..5]).
        path_nodes = [0, 1, 4, 9, 13, 15] if int(parent[2]) == 0 else [0, 1, 2, 3, 4, 5]
        path = np.zeros(BOLE_MAX_T, dtype=np.int32)
        path[: len(path_nodes)] = path_nodes
        s_commit = s_pre.copy()
        lib.xl_bole_deltanet_tree_commit_f32(
            s_commit.ctypes.data_as(f32p),
            k.ctypes.data_as(f32p),
            out_u.ctypes.data_as(f32p),
            log_decay.ctypes.data_as(f32p),
            parent.ctypes.data_as(i32p),
            path.ctypes.data_as(i32p),
            len(path_nodes),
        )
        state_err = float(np.max(np.abs(s_commit.astype(np.float64) - ref_states[path_nodes[-1]])))
        assert state_err < 1e-5, f"Bole commit state_err={state_err:.3e}"

        # Sibling isolation on branching tree: mutate node 4 -> non-descendants must have 0.0 leak.
        if int(parent[2]) == 0:
            v_mut = v.copy()
            v_mut[4] += np.float32(1000.0)
            out_o2 = np.empty_like(out_o)
            out_u2 = np.empty_like(out_u)
            lib.xl_bole_deltanet_tree_verify_f32(
                s_pre.ctypes.data_as(f32p),
                q.ctypes.data_as(f32p),
                k.ctypes.data_as(f32p),
                v_mut.ctypes.data_as(f32p),
                log_decay.ctypes.data_as(f32p),
                beta.ctypes.data_as(f32p),
                parent.ctypes.data_as(i32p),
                anc.ctypes.data_as(i32p),
                BOLE_MAX_T,
                out_o2.ctypes.data_as(f32p),
                out_u2.ctypes.data_as(f32p),
            )
            non_desc = [i for i in range(BOLE_MAX_T) if anc[i, 4] == 0]
            assert float(np.max(np.abs(out_o2[non_desc] - out_o[non_desc]))) == 0.0
            assert float(np.max(np.abs(out_o2[4] - out_o[4]))) > 0.0


def test_dice_bole_wasm_emit_and_propcheck(tmp_path: Path) -> None:
    wcode, _wman, wfacts = xlc.compile_source_with_facts(
        XL_SRC.read_text(encoding="utf-8"), target="wasm"
    )
    assert wfacts["target"] == "wasm"
    assert verify_facts_receipt(wfacts)["valid"]
    assert "xl_dice_gumbel_f64" in wcode
    assert "xl_bole_deltanet_tree_verify_f32" in wcode

    prop_xl = tmp_path / "dice_props.xl"
    prop_xl.write_text(
        """
import dice_bole

@prop
fn prop_dice_u01_open(seed: u64, pos: u64, tok: u64) -> bool {
  let u: f64 = dice_u01_f64(seed, 1, pos, tok)
  return u > f64(0) && u < f64(1)
}

@prop
fn prop_dice_gumbel_det(seed: u64, pos: u64, tok: u64) -> bool {
  let g1: f64 = dice_gumbel_f64(seed, pos, tok)
  let g2: f64 = dice_gumbel_f64(seed, pos, tok)
  return g1 == g2 && g1 > f64(-10) && g1 < f64(100)
}
""",
        encoding="utf-8",
    )
    rep = check_xl_properties(xlc, str(prop_xl), is_path=True, runs=200, seed=20270102)
    assert rep["status"] == "PASS", rep
    assert rep["passed_props"] == 2
    assert verify_facts_receipt(rep)["valid"]
