#!/usr/bin/env python3
"""Parity and sibling-isolation tests for DFlash tree attention and conv kernels."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402

RUNTIME_DIR = ROOT / "runtime"
XL_SRC = xlc.find_lib_dir() / "dflash_tree.xl"
XLC_PATH = ROOT / "xlc.py"

CTX = 16
TREE = 16
D = 16
L_CONV = 4
RING = L_CONV - 1


def _build_ancestor_mask(parent: np.ndarray) -> np.ndarray:
    """Return int32 [TREE, TREE] mask where entry [i, j] = 1 iff j is i or an ancestor of i."""
    mask = np.zeros((TREE, TREE), dtype=np.int32)
    for i in range(TREE):
        cur = int(i)
        while cur >= 0:
            mask[i, cur] = 1
            cur = int(parent[cur])
    return mask


def _tree_depths(parent: np.ndarray) -> np.ndarray:
    depths = np.zeros(TREE, dtype=np.int32)
    for i in range(TREE):
        depth = 0
        cur = int(parent[i])
        while cur >= 0:
            depth += 1
            cur = int(parent[cur])
        depths[i] = depth
    return depths


def _branching_tree_parents() -> np.ndarray:
    """16-node branching tree with multiple sibling forks and depth up to 5.

    Topology (node -> depth):
      0 (d=0)
      ├── 1 (d=1)
      │   ├── 4 (d=2)
      │   │   ├── 9 (d=3)
      │   │   │   ├── 13 (d=4)
      │   │   │   │   └── 15 (d=5)
      │   │   │   └── 14 (d=4)
      │   │   └── 10 (d=3)
      │   └── 5 (d=2)
      ├── 2 (d=1)
      │   ├── 6 (d=2)
      │   │   └── 11 (d=3)
      │   └── 7 (d=2)
      └── 3 (d=1)
          └── 8 (d=2)
              └── 12 (d=3)
    """
    parent = np.array(
        [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 8, 9, 9, 13],
        dtype=np.int32,
    )
    assert parent.shape == (TREE,)
    assert parent[0] == -1
    depths = _tree_depths(parent)
    assert int(depths.max()) == 5
    return parent


def _linear_chain_parents() -> np.ndarray:
    return np.arange(-1, TREE - 1, dtype=np.int32)


def _ref_tree_attn_f64(
    q: np.ndarray,
    k_ctx: np.ndarray,
    v_ctx: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    anc_mask: np.ndarray,
    inv_sqrt_d: float,
) -> np.ndarray:
    q64 = q.astype(np.float64)
    kc64 = k_ctx.astype(np.float64)
    vc64 = v_ctx.astype(np.float64)
    kt64 = k_tree.astype(np.float64)
    vt64 = v_tree.astype(np.float64)
    out = np.zeros((TREE, D), dtype=np.float64)
    for i in range(TREE):
        ctx_scores = (kc64 @ q64[i]) * float(inv_sqrt_d)
        anc_idx = np.nonzero(anc_mask[i] != 0)[0]
        tree_scores = (kt64[anc_idx] @ q64[i]) * float(inv_sqrt_d)
        scores = np.concatenate([ctx_scores, tree_scores], axis=0)
        vals = np.concatenate([vc64, vt64[anc_idx]], axis=0)
        scores = scores - scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
        out[i] = weights @ vals
    return out


def _ref_tree_conv_f64(
    comm_ring: np.ndarray,
    tree_x: np.ndarray,
    parent: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    ring64 = comm_ring.astype(np.float64)
    x64 = tree_x.astype(np.float64)
    w64 = w.astype(np.float64)
    out = np.zeros((TREE, D), dtype=np.float64)
    for i in range(TREE):
        cur = int(i)
        ring_idx = RING - 1
        acc = np.zeros(D, dtype=np.float64)
        for t in range(L_CONV):
            if cur >= 0:
                acc += w64[t] * x64[cur]
                cur = int(parent[cur])
            else:
                acc += w64[t] * ring64[ring_idx]
                ring_idx -= 1
        out[i] = acc
    return out


def _ref_causal_attn_f64(
    q: np.ndarray,
    k_ctx: np.ndarray,
    v_ctx: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    inv_sqrt_d: float,
) -> np.ndarray:
    q64 = q.astype(np.float64)
    k_all = np.concatenate([k_ctx, k_tree], axis=0).astype(np.float64)
    v_all = np.concatenate([v_ctx, v_tree], axis=0).astype(np.float64)
    out = np.zeros((TREE, D), dtype=np.float64)
    for i in range(TREE):
        n_valid = CTX + i + 1
        scores = (k_all[:n_valid] @ q64[i]) * float(inv_sqrt_d)
        scores = scores - scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
        out[i] = weights @ v_all[:n_valid]
    return out


def _ref_causal_conv1d_f64(
    comm_ring: np.ndarray,
    tree_x: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    seq = np.concatenate([comm_ring, tree_x], axis=0).astype(np.float64)
    w64 = w.astype(np.float64)
    out = np.zeros((TREE, D), dtype=np.float64)
    for i in range(TREE):
        pos = RING + i
        acc = np.zeros(D, dtype=np.float64)
        for t in range(L_CONV):
            acc += w64[t] * seq[pos - t]
        out[i] = acc
    return out


@pytest.fixture(scope="module")
def dflash_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("dflash_tree_build")
    c_path = build_dir / "dflash_tree.c"
    manifest_path = build_dir / "dflash_tree.json"
    so_path = build_dir / "libdflash_tree.so"

    xlc_cmd = [
        sys.executable,
        str(XLC_PATH),
        str(XL_SRC),
        "-o",
        str(c_path),
        "--manifest",
        str(manifest_path),
    ]
    xlc_res = subprocess.run(xlc_cmd, capture_output=True, text=True)
    assert xlc_res.returncode == 0, f"xlc failed:\n{xlc_res.stderr}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exports = [entry["name"] for entry in manifest]
    assert "dflash_tree_attn_f32" in exports
    assert "dflash_tree_conv_step_f32" in exports

    cc_cmd = [
        "gcc",
        "-O2",
        "-shared",
        "-fPIC",
        f"-I{RUNTIME_DIR}",
        str(c_path),
        "-o",
        str(so_path),
        "-lm",
    ]
    cc_res = subprocess.run(cc_cmd, capture_output=True, text=True)
    assert cc_res.returncode == 0, f"gcc failed:\n{cc_res.stderr}"

    lib = ctypes.CDLL(str(so_path))
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)

    attn_fn = lib.xl_dflash_tree_attn_f32
    attn_fn.argtypes = [f32p, f32p, f32p, f32p, f32p, i32p, ctypes.c_float, f32p]
    attn_fn.restype = None

    conv_fn = lib.xl_dflash_tree_conv_step_f32
    conv_fn.argtypes = [f32p, f32p, i32p, f32p, f32p]
    conv_fn.restype = None

    return attn_fn, conv_fn


def _make_inputs(seed: int = 42):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((TREE, D)).astype(np.float32)
    k_ctx = rng.standard_normal((CTX, D)).astype(np.float32)
    v_ctx = rng.standard_normal((CTX, D)).astype(np.float32)
    k_tree = rng.standard_normal((TREE, D)).astype(np.float32)
    v_tree = rng.standard_normal((TREE, D)).astype(np.float32)
    comm_ring = rng.standard_normal((RING, D)).astype(np.float32)
    tree_x = rng.standard_normal((TREE, D)).astype(np.float32)
    w = rng.standard_normal((L_CONV, D)).astype(np.float32)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(D)))
    return q, k_ctx, v_ctx, k_tree, v_tree, comm_ring, tree_x, w, inv_sqrt_d


def _as_f32p(arr: np.ndarray):
    assert arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _as_i32p(arr: np.ndarray):
    assert arr.dtype == np.int32 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree, v_tree, anc_mask, inv_sqrt_d):
    out = np.empty((TREE, D), dtype=np.float32)
    attn_fn(
        _as_f32p(q),
        _as_f32p(k_ctx),
        _as_f32p(v_ctx),
        _as_f32p(k_tree),
        _as_f32p(v_tree),
        _as_i32p(anc_mask),
        ctypes.c_float(float(inv_sqrt_d)),
        _as_f32p(out),
    )
    return out


def _run_conv(conv_fn, comm_ring, tree_x, parent, w):
    out = np.empty((TREE, D), dtype=np.float32)
    conv_fn(
        _as_f32p(comm_ring),
        _as_f32p(tree_x),
        _as_i32p(parent),
        _as_f32p(w),
        _as_f32p(out),
    )
    return out


def test_branching_tree_parity_vs_numpy_fp64(dflash_lib):
    attn_fn, conv_fn = dflash_lib
    parent = _branching_tree_parents()
    anc_mask = _build_ancestor_mask(parent)
    q, k_ctx, v_ctx, k_tree, v_tree, comm_ring, tree_x, w, inv_sqrt_d = _make_inputs(42)

    attn_xl = _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree, v_tree, anc_mask, inv_sqrt_d)
    attn_ref = _ref_tree_attn_f64(q, k_ctx, v_ctx, k_tree, v_tree, anc_mask, float(inv_sqrt_d))
    attn_diff = float(np.max(np.abs(attn_xl.astype(np.float64) - attn_ref)))
    assert np.all(np.isfinite(attn_xl))
    assert attn_diff <= 1e-5, f"tree attn max|diff|={attn_diff:.3e}"

    conv_xl = _run_conv(conv_fn, comm_ring, tree_x, parent, w)
    conv_ref = _ref_tree_conv_f64(comm_ring, tree_x, parent, w)
    conv_diff = float(np.max(np.abs(conv_xl.astype(np.float64) - conv_ref)))
    assert np.all(np.isfinite(conv_xl))
    assert conv_diff <= 1e-5, f"tree conv max|diff|={conv_diff:.3e}"

    print(f"branching_parity: attn_max_diff={attn_diff:.3e} conv_max_diff={conv_diff:.3e}")


def test_sibling_isolation_falsification(dflash_lib):
    attn_fn, conv_fn = dflash_lib
    parent = _branching_tree_parents()
    anc_mask = _build_ancestor_mask(parent)
    q, k_ctx, v_ctx, k_tree, v_tree, comm_ring, tree_x, w, inv_sqrt_d = _make_inputs(1337)

    attn_base = _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree, v_tree, anc_mask, inv_sqrt_d)
    conv_base = _run_conv(conv_fn, comm_ring, tree_x, parent, w)

    # Node 4 has sibling 5, parent 1, root 0, and subtree {4, 9, 10, 13, 14, 15}.
    mut_node = 4
    descendants = [i for i in range(TREE) if anc_mask[i, mut_node] != 0]
    non_descendants = [i for i in range(TREE) if anc_mask[i, mut_node] == 0]
    assert descendants == [4, 9, 10, 13, 14, 15]
    assert 5 in non_descendants and 0 in non_descendants and 1 in non_descendants

    k_tree_mut = k_tree.copy()
    v_tree_mut = v_tree.copy()
    tree_x_mut = tree_x.copy()
    k_tree_mut[mut_node] += np.float32(1000.0)
    v_tree_mut[mut_node] += np.float32(1000.0)
    tree_x_mut[mut_node] += np.float32(1000.0)

    attn_mut = _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree_mut, v_tree_mut, anc_mask, inv_sqrt_d)
    conv_mut = _run_conv(conv_fn, comm_ring, tree_x_mut, parent, w)

    attn_leak = float(np.max(np.abs(attn_mut[non_descendants] - attn_base[non_descendants])))
    conv_leak = float(np.max(np.abs(conv_mut[non_descendants] - conv_base[non_descendants])))
    assert attn_leak == 0.0, f"attention leaked to non-descendant nodes: max|delta|={attn_leak}"
    assert conv_leak == 0.0, f"conv leaked to non-descendant nodes: max|delta|={conv_leak}"

    # Non-vacuousness: descendants (all within depth distance <= L_CONV-1=3 of node 4) must change.
    for d_node in descendants:
        assert float(np.max(np.abs(attn_mut[d_node] - attn_base[d_node]))) > 0.0
        assert float(np.max(np.abs(conv_mut[d_node] - conv_base[d_node]))) > 0.0

    # Also verify sibling leaf node 5 mutation leaves every other node identically unchanged.
    sib_node = 5
    other_nodes = [i for i in range(TREE) if i != sib_node]
    k_tree_sib = k_tree.copy()
    v_tree_sib = v_tree.copy()
    tree_x_sib = tree_x.copy()
    k_tree_sib[sib_node] += np.float32(1000.0)
    v_tree_sib[sib_node] += np.float32(1000.0)
    tree_x_sib[sib_node] += np.float32(1000.0)

    attn_sib = _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree_sib, v_tree_sib, anc_mask, inv_sqrt_d)
    conv_sib = _run_conv(conv_fn, comm_ring, tree_x_sib, parent, w)
    assert float(np.max(np.abs(attn_sib[other_nodes] - attn_base[other_nodes]))) == 0.0
    assert float(np.max(np.abs(conv_sib[other_nodes] - conv_base[other_nodes]))) == 0.0

    print(f"sibling_isolation: attn_leak={attn_leak} conv_leak={conv_leak}")


def test_linear_chain_matches_standard_causal(dflash_lib):
    attn_fn, conv_fn = dflash_lib
    parent = _linear_chain_parents()
    anc_mask = _build_ancestor_mask(parent)
    assert np.array_equal(anc_mask, np.tril(np.ones((TREE, TREE), dtype=np.int32)))

    q, k_ctx, v_ctx, k_tree, v_tree, comm_ring, tree_x, w, inv_sqrt_d = _make_inputs(2026)

    attn_xl = _run_attn(attn_fn, q, k_ctx, v_ctx, k_tree, v_tree, anc_mask, inv_sqrt_d)
    attn_ref = _ref_causal_attn_f64(q, k_ctx, v_ctx, k_tree, v_tree, float(inv_sqrt_d))
    attn_diff = float(np.max(np.abs(attn_xl.astype(np.float64) - attn_ref)))
    assert attn_diff <= 1e-5, f"chain causal attn max|diff|={attn_diff:.3e}"

    conv_xl = _run_conv(conv_fn, comm_ring, tree_x, parent, w)
    conv_ref = _ref_causal_conv1d_f64(comm_ring, tree_x, w)
    conv_diff = float(np.max(np.abs(conv_xl.astype(np.float64) - conv_ref)))
    assert conv_diff <= 1e-5, f"chain causal conv max|diff|={conv_diff:.3e}"

    print(f"linear_chain: attn_max_diff={attn_diff:.3e} conv_max_diff={conv_diff:.3e}")
