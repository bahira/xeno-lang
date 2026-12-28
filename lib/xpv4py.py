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
import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

_LIBS = {}
_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int32)


def _uid():
    return os.getuid() if hasattr(os, "getuid") else None


def _ensure_private_dir(path, uid):
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"refusing symlink cache path: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"cache path is not a directory: {path}")
    if uid is not None and st.st_uid != uid:
        raise RuntimeError(f"cache directory owned by uid {st.st_uid}, expected {uid}: {path}")
    if uid is not None and (st.st_mode & 0o777) != 0o700:
        os.chmod(path, 0o700)


def _private_cache_dir(name):
    uid = _uid()
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    tag = "xl-lang" if uid is None else f"xl-lang-{uid}"
    if xdg and os.path.isabs(xdg):
        if not os.path.exists(xdg):
            os.makedirs(xdg, mode=0o700, exist_ok=True)
        root = os.path.join(xdg, tag)
    else:
        root = os.path.join(tempfile.gettempdir(), tag)
    sub = os.path.join(root, name)
    _ensure_private_dir(root, uid)
    _ensure_private_dir(sub, uid)
    return sub


def _check_safe_lib(path, uid):
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"refusing unsafe shared library path: {path}")
    if uid is not None and st.st_uid != uid:
        raise RuntimeError(f"shared library owned by uid {st.st_uid}, expected {uid}: {path}")


def _cache_digest(xl_path, c_flags):
    h = hashlib.sha256()
    with open(xl_path, "rb") as fh:
        h.update(fh.read())
    h.update(b"\0xl_version\0" + xlc.__version__.encode("utf-8"))
    rt_path = os.path.join(ROOT, "runtime", "xl_runtime.h")
    with open(rt_path, "rb") as fh:
        h.update(b"\0xl_runtime\0" + hashlib.sha256(fh.read()).digest())
    h.update(b"\0cflags\0" + " ".join(c_flags).encode("utf-8"))
    return h.hexdigest()[:12]


def _build(rows, pages, dim, k):
    """Compile lib/xpv4.xl for this shape and return the loaded CDLL."""
    for label, v in (("rows", rows), ("pages", pages), ("dim", dim), ("k", k)):
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(f"{label} must be a positive int, got {v!r}")
    c_flags = xlc.default_c_flags(fast_math=False)
    key = f"{rows}_{pages}_{dim}_{k}_{_cache_digest(os.path.join(HERE, 'xpv4.xl'), c_flags)}"
    if key in _LIBS:
        return _LIBS[key]

    uid = _uid()
    cache = _private_cache_dir("xpv4py")
    d = os.path.join(cache, key)
    _ensure_private_dir(d, uid)
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = os.path.join(d, "xpv4" + ext)
    if not os.path.exists(lib_path) and not os.path.islink(lib_path):  # disk cache: compile once across processes
        _compile(rows, pages, dim, k, d, lib_path, ext, c_flags)

    _check_safe_lib(lib_path, uid)
    lib = ctypes.CDLL(lib_path)
    lib.xl_xpv4_page_bounds.argtypes = [_F, _F, _F]
    lib.xl_xpv4_topk_prepared.argtypes = [_I, _F, _I, _F, _F, _F, _F]
    lib.xl_xpv4_page_bounds.restype = None
    lib.xl_xpv4_topk_prepared.restype = None
    _LIBS[key] = lib
    return lib


def _compile(rows, pages, dim, k, d, lib_path, ext, c_flags):
    with open(os.path.join(HERE, "xpv4.xl"), encoding="utf-8") as fh:
        src = fh.read()
    for name, val in (("D", dim), ("ROWS", rows), ("PAGES", pages), ("K", k)):
        src, n = re.subn(rf"const {name}: usize = \d+", f"const {name}: usize = {val}", src)
        if n != 1:
            raise ValueError(f"expected exactly one 'const {name}', found {n}")

    fd_xl, xl_path = tempfile.mkstemp(prefix="xpv4-", suffix=".xl", dir=d)
    fd_c, c_path = tempfile.mkstemp(prefix="xpv4-", suffix=".c", dir=d)
    fd_l, tmp_lib = tempfile.mkstemp(prefix="xpv4-", suffix=ext, dir=d)
    os.close(fd_l)
    try:
        with os.fdopen(fd_xl, "w", encoding="utf-8") as fh:
            fh.write(src)
        code, _manifest, _sources = xlc.compile_path(xl_path)
        with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
            fh.write(code)

        cmd = ["gcc", *c_flags, "-std=c11", "-I", os.path.join(ROOT, "runtime"), c_path, "-lm", "-o", tmp_lib]
        # Windows: export every symbol and link the runtime statically so the DLL
        # has no MinGW dependencies to find on PATH. POSIX: -shared -fPIC.
        if sys.platform == "win32":
            cmd[1:1] = ["-shared", "-static", "-Wl,--export-all-symbols"]
        else:
            cmd[1:1] = ["-shared", "-fPIC"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"gcc failed for {rows}_{pages}_{dim}_{k}:\n{r.stderr[-2000:]}")
        os.replace(tmp_lib, lib_path)
    finally:
        for p in (xl_path, c_path, tmp_lib):
            try:
                os.unlink(p)
            except OSError:
                pass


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
    Builds a fresh index each call; use Index once and query it many times.
    """
    return Index(keys, k=k, pages=pages, seed=seed).search(queries)


class Index:
    """An IVF index over `keys`: build once (k-means, reorder, page bounds),
    then answer exact top-k queries. Indices are in the original row space."""

    def __init__(self, keys, k=8, pages=None, seed=0, order=None):
        self.keys = np.ascontiguousarray(keys, dtype=np.float32)
        if self.keys.ndim != 2:
            raise ValueError(f"keys must be 2D (N, D), got shape {self.keys.shape}")
        rows, dim = self.keys.shape
        if rows <= 0 or dim <= 0:
            raise ValueError(f"keys dimensions must be positive, got {self.keys.shape}")
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive int, got {k!r}")
        if pages is not None and (isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0):
            raise ValueError(f"pages must be a positive int, got {pages!r}")
        self.k = min(k, rows)
        self.pages = pages if pages is not None else _pages_for(rows)
        if rows % self.pages:
            raise ValueError(f"pages={self.pages} must divide rows={rows}")
        if order is not None:
            order_arr = np.asarray(order)
            if order_arr.ndim != 1 or order_arr.shape[0] != rows:
                raise ValueError(f"order must be 1D of length {rows}, got shape {order_arr.shape}")
            if not np.issubdtype(order_arr.dtype, np.integer) or order_arr.dtype == np.bool_:
                raise ValueError(f"order must have integer dtype, got {order_arr.dtype}")
            if int(order_arr.min()) < 0 or int(order_arr.max()) >= rows:
                raise ValueError(f"order entries must lie in [0, {rows})")
            self.order = np.asarray(order_arr, dtype=np.int32)
        else:
            self.order = np.asarray(
                np.argsort(_kmeans(self.keys, self.pages, seed=seed), kind="stable"),
                dtype=np.int32,
            )
        self.lib = _build(rows, self.pages, dim, self.k)
        self.dim = dim
        self.db = np.ascontiguousarray(self.keys[self.order])
        self.lo = np.empty((self.pages, dim), np.float32)
        self.hi = np.empty((self.pages, dim), np.float32)
        self.lib.xl_xpv4_page_bounds(_fp(self.lo), _fp(self.hi), _fp(self.db))

    def search(self, queries):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"queries must be (M, {self.dim}), got {queries.shape}")
        nq = queries.shape[0]
        idx = np.empty((nq, self.k), np.int32)
        score = np.empty((nq, self.k), np.float32)
        visited = np.zeros(1, np.int32)
        for t in range(nq):
            self.lib.xl_xpv4_topk_prepared(_ip(idx[t]), _fp(score[t]), _ip(visited),
                                           _fp(self.db), _fp(queries[t]), _fp(self.lo), _fp(self.hi))
        return self.order[idx], score  # map back to the original row space
