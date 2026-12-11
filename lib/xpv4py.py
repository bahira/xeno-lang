"""Python binding for the XPv4 retrieval engine (lib/xpv4.xl).

One call does the whole IVF pipeline: k-means the keys, reorder rows
cluster-first, prepare the page bounds once, run the exact top-k with
branch-and-bound pruning, and map the indices back to the original space.

    from lib import xpv4py
    idx, score = xpv4py.search(keys, queries, k=8)   # keys (N, D), queries (M, D)

The XL source is compiled once per (rows, pages, dim, k) into a cached shared
library, so repeated calls are cheap. Requires gcc on PATH and numpy.
"""
import ctypes
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

_CACHE = os.path.join(tempfile.gettempdir(), "xpv4py")
_LIBS = {}
_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int32)


def _build(rows, pages, dim, k):
    """Compile lib/xpv4.xl for this shape and return the loaded CDLL."""
    key = f"{rows}_{pages}_{dim}_{k}"
    if key in _LIBS:
        return _LIBS[key]

    with open(os.path.join(HERE, "xpv4.xl"), encoding="utf-8") as fh:
        src = fh.read()
    for name, val in (("D", dim), ("ROWS", rows), ("PAGES", pages), ("K", k)):
        src, n = re.subn(rf"const {name}: usize = \d+", f"const {name}: usize = {val}", src)
        if n != 1:
            raise ValueError(f"expected exactly one 'const {name}', found {n}")

    d = os.path.join(_CACHE, key)
    os.makedirs(d, exist_ok=True)
    xl_path = os.path.join(d, "xpv4.xl")
    with open(xl_path, "w", encoding="utf-8") as fh:
        fh.write(src)
    code, _manifest, _sources = xlc.compile_path(xl_path)
    c_path = os.path.join(d, "xpv4.c")
    with open(c_path, "w", encoding="utf-8") as fh:
        fh.write(code)

    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = os.path.join(d, "xpv4" + ext)
    cmd = ["gcc", "-O2", "-std=c11", "-I", os.path.join(ROOT, "runtime"), c_path, "-lm", "-o", lib_path]
    # Windows: export every symbol and link the runtime statically so the DLL
    # has no MinGW dependencies to find on PATH. POSIX: -shared -fPIC.
    if sys.platform == "win32":
        cmd[1:1] = ["-shared", "-static", "-Wl,--export-all-symbols"]
    else:
        cmd[1:1] = ["-shared", "-fPIC"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"gcc failed for {key}:\n{r.stderr[-2000:]}")

    lib = ctypes.CDLL(lib_path)
    lib.xl_xpv4_page_bounds.argtypes = [_F, _F, _F]
    lib.xl_xpv4_topk_prepared.argtypes = [_I, _F, _I, _F, _F, _F, _F]
    lib.xl_xpv4_page_bounds.restype = None
    lib.xl_xpv4_topk_prepared.restype = None
    _LIBS[key] = lib
    return lib


def _fp(a):
    return a.ctypes.data_as(_F)


def _ip(a):
    return a.ctypes.data_as(_I)


def _kmeans(X, clusters, iters=15, seed=0):
    """Plain k-means, enough to make each page one cluster."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), clusters, replace=False)].copy()
    x2 = (X * X).sum(1)[:, None]
    for _ in range(iters):
        d2 = x2 - 2.0 * X @ C.T + (C * C).sum(1)[None, :]
        labels = d2.argmin(1)
        for j in range(clusters):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(0)
    return labels


def _pages_for(rows):
    """Largest page count near rows/64 that divides rows (PPR must be integral)."""
    pages = min(rows, max(1, rows // 64))
    while pages > 1 and rows % pages:
        pages -= 1
    return pages


def search(keys, queries, k=8, pages=None, seed=0):
    """Exact top-k over `keys` for each query, IVF-pruned, indices in input space.

    keys: (N, D) float32-like. queries: (M, D). Returns (idx, score), both (M, k).
    """
    keys = np.ascontiguousarray(keys, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    rows, dim = keys.shape
    if queries.ndim != 2 or queries.shape[1] != dim:
        raise ValueError(f"queries must be (M, {dim}), got {queries.shape}")
    k = min(k, rows)
    pages = pages or _pages_for(rows)
    if rows % pages:
        raise ValueError(f"pages={pages} must divide rows={rows}")

    lib = _build(rows, pages, dim, k)

    order = np.argsort(_kmeans(keys, pages, seed=seed), kind="stable").astype(np.int32)
    db = np.ascontiguousarray(keys[order])
    lo = np.empty((pages, dim), np.float32)
    hi = np.empty((pages, dim), np.float32)
    lib.xl_xpv4_page_bounds(_fp(lo), _fp(hi), _fp(db))

    nq = queries.shape[0]
    idx = np.empty((nq, k), np.int32)
    score = np.empty((nq, k), np.float32)
    visited = np.zeros(1, np.int32)
    for t in range(nq):
        lib.xl_xpv4_topk_prepared(_ip(idx[t]), _fp(score[t]), _ip(visited),
                                  _fp(db), _fp(queries[t]), _fp(lo), _fp(hi))
    return order[idx], score  # map back to the original row space
