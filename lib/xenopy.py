"""Python binding for the XENO codec (lib/xeno.xl).

xeno_pack keeps, per block of 8 weights, the largest bf16 exponent and each
weight as sign | 3-bit exponent delta | 4-bit mantissa: 9 bits per weight.
It is a *lossy* codec: the error is at most 2^(e-4) where e is the frexp
exponent of the block's largest weight (about 1/8 of the block max), and it is
exact for zeros. inf/nan are rejected by encode().

    from lib import xenopy
    enc = xenopy.encode(weights)          # 9 bits/weight, any length
    back = xenopy.decode(enc, weights.size)
"""
import ctypes
import hashlib
import os
import stat
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

N = 32768                 # floats per block (lib/xeno.xl)
ENC_N = (N // 8) * 9      # encoded bytes per block
BITS_PER_WEIGHT = 9

_LIB = None
_F = ctypes.POINTER(ctypes.c_float)
_U8 = ctypes.POINTER(ctypes.c_uint8)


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


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    uid = _uid()
    cache = _private_cache_dir("xenopy")
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    xl_path = os.path.join(HERE, "xeno.xl")
    c_flags = xlc.default_c_flags(fast_math=False)
    lib_path = os.path.join(cache, f"xeno_{_cache_digest(xl_path, c_flags)}{ext}")
    if not os.path.exists(lib_path) and not os.path.islink(lib_path):
        code, _manifest, _sources = xlc.compile_path(xl_path)
        fd_c, c_path = tempfile.mkstemp(prefix="xeno-", suffix=".c", dir=cache)
        fd_l, tmp_lib = tempfile.mkstemp(prefix="xeno-", suffix=ext, dir=cache)
        os.close(fd_l)
        try:
            with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                fh.write(code)
            cmd = ["gcc", *c_flags, "-std=c11", "-I", os.path.join(ROOT, "runtime"),
                   c_path, "-lm", "-o", tmp_lib]
            # Windows: export every symbol, static runtime (no MinGW deps on PATH).
            cmd[1:1] = ["-shared", "-static", "-Wl,--export-all-symbols"] if sys.platform == "win32" else ["-shared", "-fPIC"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"gcc failed:\n{r.stderr[-2000:]}")
            os.replace(tmp_lib, lib_path)
        finally:
            for p in (c_path, tmp_lib):
                try:
                    os.unlink(p)
                except OSError:
                    pass
    _check_safe_lib(lib_path, uid)
    lib = ctypes.CDLL(lib_path)
    lib.xl_xeno_pack.argtypes = [_U8, _F]
    lib.xl_xeno_unpack.argtypes = [_F, _U8]
    lib.xl_xeno_pack.restype = None
    lib.xl_xeno_unpack.restype = None
    _LIB = lib
    return lib


def encode(x):
    """Encode a float32 array to bytes (9 bits/weight, padded with zeros)."""
    x = np.asarray(x, dtype=np.float32).ravel()
    if not np.isfinite(x).all():
        raise ValueError("xeno_pack does not support inf/nan weights")
    n = x.size
    chunks = max(1, -(-n // N))
    buf = np.zeros(chunks * N, np.float32)
    buf[:n] = x
    out = np.empty(chunks * ENC_N, np.uint8)
    lib = _lib()
    for c in range(chunks):
        lib.xl_xeno_pack(out[c * ENC_N:].ctypes.data_as(_U8),
                         buf[c * N:].ctypes.data_as(_F))
    return out.tobytes()


def decode(enc, n):
    """Decode `enc` (from encode) back to n float32 values."""
    data = np.frombuffer(enc, np.uint8)
    chunks = data.size // ENC_N
    if chunks * ENC_N != data.size:
        raise ValueError(f"encoded length {data.size} is not a multiple of {ENC_N}")
    if n > chunks * N:
        raise ValueError(f"{n} values do not fit in {chunks} blocks")
    out = np.empty(chunks * N, np.float32)
    lib = _lib()
    for c in range(chunks):
        lib.xl_xeno_unpack(out[c * N:].ctypes.data_as(_F),
                           data[c * ENC_N:].ctypes.data_as(_U8))
    return out[:n].copy()
