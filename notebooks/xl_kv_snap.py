#!/usr/bin/env python3
"""Clean-room MIT KV/conv cache snapshot (lossless v1 + Q4-SPEAR/Q3-GAUSS Pre-RoPE Gauge v2),
CRC32C XGV1 calibration table, Ed25519 receipt, and O(1) COW fork.

Works with both ``models_xl.XLModel`` (f32/bf16) and ``models_xl_q8h.XLQ8HModel`` (q8h).
Zero ``pickle``: atomic ``XLVKS001`` binary format with JSON header, SHA-256 checksum,
optional lossless ``zlib`` payload compression, and optional RFC 8032 Ed25519 signature
reusing ``xlc_core.ed25519``.
"""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from xlc_core import ed25519  # noqa: E402

_SNAP_MAGIC = b"XLVKS001"
_HDR_LEN = struct.Struct("<I")
_STRUCTURAL_SKIP = ("name", "SMAX")
_MAX_HDR_BYTES = 1_048_576

_KVG_GROUP = 64
_Q4_BLK_BYTES = 34
_Q3_BLK_BYTES = 26

_XGV1_MAGIC = b"XGV1"
_XGV1_VERSION = 1
_XGV1_FLAG_K = 1
_XGV1_FLAG_V = 2
_XGV1_HDR_STRUCT = struct.Struct("<4sIIIII")
_XGV1_REC_STRUCT = struct.Struct("<iII")
_XGV1_MAX_REC = 4096
_XGV1_MAX_DIM = 16384

_Q4_NIBS = np.arange(16, dtype=np.float32) * np.float32(2.0 / 15.0) - np.float32(1.0)
_Q4_LUT = (_Q4_NIBS * (np.float32(0.5) + np.float32(0.5) * (_Q4_NIBS * _Q4_NIBS))).astype(np.float32)

_Q3_LEVELS = np.array(
    [
        -2.1519457, -1.3439092, -0.7560052, -0.2450942,
        0.2450942, 0.7560052, 1.3439092, 2.1519457,
    ],
    dtype=np.float32,
)
_Q3_BOUNDS = np.array(
    [
        -1.7479274, -1.0499572, -0.5005497, 0.0,
        0.5005497, 1.0499572, 1.7479274,
    ],
    dtype=np.float32,
)

# Castagnoli CRC32C table (poly 0x82F63B78 reflected), matches runtime/xl_kv_gauge.h
_CRC32C_TABLE: list[int] = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = ((_c >> 1) ^ 0x82F63B78) if (_c & 1) else (_c >> 1)
    _CRC32C_TABLE.append(_c)


def _crc32c(data: bytes, init: int = 0) -> int:
    crc = (~init) & 0xFFFFFFFF
    tab = _CRC32C_TABLE
    for b in data:
        crc = tab[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


# --------------------------------------------------------------------------
# Lazy compiled C99 runtime/xl_kv_gauge.h wrapper (with pure-NumPy fallback)
# --------------------------------------------------------------------------

_C_LIB_STATE: dict[str, Any] = {"tried": False, "lib": None, "tmpdir": None}

_C_WRAPPER_SRC = r"""
#include "xl_kv_gauge.h"

int xl_kvg_wrap_q4_pack(
    const float *src, const float *mu, uint32_t n_rows, uint32_t head_dim,
    uint32_t rot_block, uint64_t rot_seed, uint8_t *dst_packed) {
    return xl_kvg_q4_pack_rows_f32(src, mu, n_rows, head_dim, rot_block, rot_seed, dst_packed);
}
int xl_kvg_wrap_q4_unpack(
    const uint8_t *src_packed, const float *mu, uint32_t n_rows, uint32_t head_dim,
    uint32_t rot_block, uint64_t rot_seed, int restore_mu, float *dst_f32) {
    return xl_kvg_q4_unpack_rows_f32(src_packed, mu, n_rows, head_dim, rot_block, rot_seed, restore_mu, dst_f32);
}
int xl_kvg_wrap_q3_pack(
    const float *src, const float *mu, uint32_t n_rows, uint32_t head_dim,
    uint32_t rot_block, uint64_t rot_seed, uint8_t *dst_packed) {
    return xl_kvg_q3_pack_rows_f32(src, mu, n_rows, head_dim, rot_block, rot_seed, dst_packed);
}
int xl_kvg_wrap_q3_unpack(
    const uint8_t *src_packed, const float *mu, uint32_t n_rows, uint32_t head_dim,
    uint32_t rot_block, uint64_t rot_seed, int restore_mu, float *dst_f32) {
    return xl_kvg_q3_unpack_rows_f32(src_packed, mu, n_rows, head_dim, rot_block, rot_seed, restore_mu, dst_f32);
}
"""


def _cleanup_c_lib() -> None:
    td = _C_LIB_STATE.get("tmpdir")
    if td:
        shutil.rmtree(td, ignore_errors=True)
        _C_LIB_STATE["tmpdir"] = None


atexit.register(_cleanup_c_lib)


def _get_kvg_c_lib() -> ctypes.CDLL | None:
    if _C_LIB_STATE["tried"]:
        return _C_LIB_STATE["lib"]
    _C_LIB_STATE["tried"] = True
    header = Path(ROOT) / "runtime" / "xl_kv_gauge.h"
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not header.is_file() or not cc:
        return None
    td = tempfile.mkdtemp(prefix="xl_kvg_py_")
    src = Path(td) / "wrap.c"
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    out = Path(td) / f"libxl_kvg{ext}"
    src.write_text(_C_WRAPPER_SRC, encoding="utf-8")
    cmd = [cc, "-O3", "-std=c99", "-ffp-contract=off", "-DNDEBUG", "-I", str(header.parent)]
    if sys.platform == "win32":
        cmd.extend(["-shared", "-Wl,--export-all-symbols"])
    else:
        cmd.extend(["-shared", "-fPIC"])
    cmd.extend([str(src), "-lm", "-o", str(out)])
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        shutil.rmtree(td, ignore_errors=True)
        return None
    lib = ctypes.CDLL(str(out))
    F = ctypes.POINTER(ctypes.c_float)
    U8 = ctypes.POINTER(ctypes.c_uint8)
    U32 = ctypes.c_uint32
    U64 = ctypes.c_uint64
    for fn_name in ("xl_kvg_wrap_q4_pack", "xl_kvg_wrap_q3_pack"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [F, F, U32, U32, U32, U64, U8]
        fn.restype = ctypes.c_int
    for fn_name in ("xl_kvg_wrap_q4_unpack", "xl_kvg_wrap_q3_unpack"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [U8, F, U32, U32, U32, U64, ctypes.c_int, F]
        fn.restype = ctypes.c_int
    _C_LIB_STATE["tmpdir"] = td
    _C_LIB_STATE["lib"] = lib
    return lib


# --------------------------------------------------------------------------
# Split-half RoPE & pure-NumPy Q4-SPEAR / Q3-GAUSS (matches xl_kv_gauge.h)
# --------------------------------------------------------------------------

def _rope_sincos_table(pos: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    inv = 1.0 / (float(theta) ** (2.0 * idx / float(head_dim)))
    ang = np.arange(pos, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def _rope_apply_or_unwind(x_k: np.ndarray, head_dim: int, theta: float, *, unwind: bool) -> np.ndarray:
    """Apply or unwind split-half RoPE on ``x_k`` of shape ``(n_layers, pos, kv_dim)``."""
    n_layers, pos, kv_dim = x_k.shape
    if pos == 0:
        return np.ascontiguousarray(x_k, dtype=np.float32).copy()
    n_kv = kv_dim // head_dim
    half = head_dim // 2
    c, s = _rope_sincos_table(pos, head_dim, theta)
    c = c[None, :, None, :]
    s = s[None, :, None, :]
    arr = np.ascontiguousarray(x_k, dtype=np.float32).reshape(n_layers, pos, n_kv, head_dim)
    x0 = arr[..., :half]
    x1 = arr[..., half:]
    out = np.empty_like(arr)
    if unwind:
        out[..., :half] = x0 * c + x1 * s
        out[..., half:] = x1 * c - x0 * s
    else:
        out[..., :half] = x0 * c - x1 * s
        out[..., half:] = x1 * c + x0 * s
    return out.reshape(n_layers, pos, kv_dim)


def _fwht_orthonorm_np(buf: np.ndarray, block_size: int) -> np.ndarray:
    if block_size == 0:
        return buf
    shape = buf.shape
    y = np.ascontiguousarray(buf, dtype=np.float32).reshape(-1, block_size).copy()
    step = 1
    while step < block_size:
        y = y.reshape(y.shape[0], block_size // (2 * step), 2, step)
        lo = y[..., 0, :].copy()
        hi = y[..., 1, :].copy()
        y[..., 0, :] = lo + hi
        y[..., 1, :] = lo - hi
        y = y.reshape(y.shape[0], block_size)
        step *= 2
    y *= np.float32(1.0 / np.sqrt(np.float32(block_size)))
    return y.reshape(shape)


def _q4_pack_rows_np(src: np.ndarray, mu: np.ndarray | None, rot_block: int) -> bytes:
    work = np.ascontiguousarray(src, dtype=np.float32)
    if mu is not None:
        work = work - np.asarray(mu, dtype=np.float32)[None, :]
    else:
        work = work.copy()
    if rot_block:
        work = _fwht_orthonorm_np(work, rot_block)
    blks = work.reshape(-1, _KVG_GROUP)
    n_blk = blks.shape[0]
    safe = np.where(np.isfinite(blks), blks, np.float32(0.0))
    amax = np.minimum(np.abs(safe).max(axis=1), np.float32(65504.0))
    sc_f16 = amax.astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    inv = np.where(np.isfinite(sc_f32) & (sc_f32 > np.float32(0.0)), np.float32(1.0) / sc_f32, np.float32(0.0))

    nibs = np.empty_like(blks, dtype=np.uint8)
    for b_i in range(n_blk):
        iv = inv[b_i]
        row = blks[b_i]
        if not np.isfinite(iv) or iv <= np.float32(0.0):
            nibs[b_i] = 7
            continue
        scaled = row * iv
        dist = np.abs(scaled[:, None] - _Q4_LUT[None, :])
        q = np.argmin(dist, axis=1).astype(np.uint8)
        q = np.where(scaled <= np.float32(-1.0), np.uint8(0), q)
        q = np.where(scaled >= np.float32(1.0), np.uint8(15), q)
        q = np.where(np.isfinite(row), q, np.uint8(7))
        nibs[b_i] = q

    out = np.empty((n_blk, _Q4_BLK_BYTES), dtype=np.uint8)
    out[:, :2] = sc_f16.view(np.uint16).astype("<u2").view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = (nibs[:, 0::2] & 0x0F) | ((nibs[:, 1::2] & 0x0F) << 4)
    return out.tobytes()


def _q4_unpack_rows_np(packed: bytes, mu: np.ndarray | None, n_rows: int, head_dim: int, rot_block: int, restore_mu: bool) -> np.ndarray:
    n_blk = (n_rows * head_dim) // _KVG_GROUP
    raw = np.frombuffer(packed, dtype=np.uint8, count=n_blk * _Q4_BLK_BYTES).reshape(n_blk, _Q4_BLK_BYTES)
    sc = raw[:, :2].copy().view("<u2").view(np.float16).astype(np.float32).reshape(n_blk, 1)
    sc = np.where(np.isfinite(sc), sc, np.float32(0.0))
    pbytes = raw[:, 2:]
    nibs = np.empty((n_blk, _KVG_GROUP), dtype=np.uint8)
    nibs[:, 0::2] = pbytes & 0x0F
    nibs[:, 1::2] = pbytes >> 4
    out = (_Q4_LUT[nibs] * sc).reshape(n_rows, head_dim)
    if rot_block:
        out = _fwht_orthonorm_np(out, rot_block)
    if mu is not None and restore_mu:
        out = out + np.asarray(mu, dtype=np.float32)[None, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def _q3_pack_rows_np(src: np.ndarray, mu: np.ndarray | None, rot_block: int) -> bytes:
    work = np.ascontiguousarray(src, dtype=np.float32)
    if mu is not None:
        work = work - np.asarray(mu, dtype=np.float32)[None, :]
    else:
        work = work.copy()
    if rot_block:
        work = _fwht_orthonorm_np(work, rot_block)
    blks = work.reshape(-1, _KVG_GROUP)
    n_blk = blks.shape[0]
    safe = np.where(np.isfinite(blks), blks.astype(np.float64), 0.0)

    # Sequential float64 amax-normalized accumulation matches xl_kvg_q3_pack_block_f32 exactly.
    out = np.zeros((n_blk, _Q3_BLK_BYTES), dtype=np.uint8)
    inv64 = 1.0 / 64.0
    bounds_d = _Q3_BOUNDS.astype(np.float64)
    levels_d = _Q3_LEVELS.astype(np.float64)
    for b_i in range(n_blk):
        row = safe[b_i]
        amax = float(np.max(np.abs(row)))
        inv_amax = (1.0 / amax) if amax > 0.0 else 0.0
        sum_sq = 0.0
        for j in range(_KVG_GROUP):
            vn = row[j] * inv_amax
            sum_sq += vn * vn
        sigma_n = float(np.sqrt(sum_sq * inv64))
        inv_sn = (1.0 / sigma_n) if (np.isfinite(sigma_n) and sigma_n > 1.0e-300) else 0.0
        sum_xq = 0.0
        sum_q2 = 0.0
        ql = out[b_i, 2:18]
        qh = out[b_i, 18:26]
        for j in range(_KVG_GROUP):
            vn = row[j] * inv_amax
            zv = vn * inv_sn
            if zv >= bounds_d[3]:
                if zv >= bounds_d[5]:
                    code = 7 if zv >= bounds_d[6] else 6
                else:
                    code = 5 if zv >= bounds_d[4] else 4
            else:
                if zv >= bounds_d[1]:
                    code = 3 if zv >= bounds_d[2] else 2
                else:
                    code = 1 if zv >= bounds_d[0] else 0
            lvl = float(levels_d[code])
            sum_xq += vn * lvl
            sum_q2 += lvl * lvl
            ql[j >> 2] |= (code & 3) << ((j & 3) << 1)
            if code & 4:
                qh[j >> 3] |= 1 << (j & 7)
        step_d = (amax * (sum_xq / sum_q2)) if (amax > 0.0 and sum_q2 > 1.0e-12 and np.isfinite(sum_xq)) else 0.0
        if not np.isfinite(step_d):
            step_d = 0.0
        if step_d > 65504.0:
            step_d = 65504.0
        elif step_d < -65504.0:
            step_d = -65504.0
        d_f16 = np.float16(np.float32(step_d))
        out[b_i, :2] = np.array([d_f16], dtype="<f2").view(np.uint8)
    return out.tobytes()


def _q3_unpack_rows_np(packed: bytes, mu: np.ndarray | None, n_rows: int, head_dim: int, rot_block: int, restore_mu: bool) -> np.ndarray:
    n_blk = (n_rows * head_dim) // _KVG_GROUP
    raw = np.frombuffer(packed, dtype=np.uint8, count=n_blk * _Q3_BLK_BYTES).reshape(n_blk, _Q3_BLK_BYTES)
    step_d = raw[:, :2].copy().view("<u2").view(np.float16).astype(np.float32).reshape(n_blk, 1)
    step_d = np.where(np.isfinite(step_d), step_d, np.float32(0.0))
    ql = raw[:, 2:18]
    qh = raw[:, 18:26]
    codes = np.empty((n_blk, _KVG_GROUP), dtype=np.uint8)
    for j in range(_KVG_GROUP):
        lo = (ql[:, j >> 2] >> ((j & 3) << 1)) & 3
        hi = (qh[:, j >> 3] >> (j & 7)) & 1
        codes[:, j] = lo | (hi << 2)
    out = (_Q3_LEVELS[codes] * step_d).reshape(n_rows, head_dim)
    if rot_block:
        out = _fwht_orthonorm_np(out, rot_block)
    if mu is not None and restore_mu:
        out = out + np.asarray(mu, dtype=np.float32)[None, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def _pack_rows(src: np.ndarray, mu: np.ndarray | None, codec: str, rot_block: int, use_c: bool | None) -> bytes:
    n_rows, head_dim = src.shape
    blk_bytes = _Q4_BLK_BYTES if codec == "q4_spear" else _Q3_BLK_BYTES
    if n_rows == 0:
        return b""
    lib = _get_kvg_c_lib() if (use_c is not False) else None
    if lib is not None:
        src_c = np.ascontiguousarray(src, dtype=np.float32)
        mu_c = np.ascontiguousarray(mu, dtype=np.float32) if mu is not None else None
        out = np.empty(((n_rows * head_dim) // _KVG_GROUP) * blk_bytes, dtype=np.uint8)
        fn = lib.xl_kvg_wrap_q4_pack if codec == "q4_spear" else lib.xl_kvg_wrap_q3_pack
        F = ctypes.POINTER(ctypes.c_float)
        U8 = ctypes.POINTER(ctypes.c_uint8)
        rc = fn(
            src_c.ctypes.data_as(F),
            mu_c.ctypes.data_as(F) if mu_c is not None else F(),
            n_rows,
            head_dim,
            rot_block,
            0,
            out.ctypes.data_as(U8),
        )
        if rc != 0:
            raise RuntimeError(f"xl_kv_gauge {codec} pack failed with rc={rc}")
        return out.tobytes()
    if codec == "q4_spear":
        return _q4_pack_rows_np(src, mu, rot_block)
    return _q3_pack_rows_np(src, mu, rot_block)


def _unpack_rows(
    packed: bytes,
    mu: np.ndarray | None,
    n_rows: int,
    head_dim: int,
    codec: str,
    rot_block: int,
    *,
    restore_mu: bool = True,
    use_c: bool | None = None,
) -> np.ndarray:
    if n_rows == 0:
        return np.zeros((0, head_dim), dtype=np.float32)
    lib = _get_kvg_c_lib() if (use_c is not False) else None
    if lib is not None:
        in_c = np.frombuffer(packed, dtype=np.uint8)
        mu_c = np.ascontiguousarray(mu, dtype=np.float32) if mu is not None else None
        out = np.empty((n_rows, head_dim), dtype=np.float32)
        fn = lib.xl_kvg_wrap_q4_unpack if codec == "q4_spear" else lib.xl_kvg_wrap_q3_unpack
        F = ctypes.POINTER(ctypes.c_float)
        U8 = ctypes.POINTER(ctypes.c_uint8)
        rc = fn(
            in_c.ctypes.data_as(U8),
            mu_c.ctypes.data_as(F) if mu_c is not None else F(),
            n_rows,
            head_dim,
            rot_block,
            0,
            1 if restore_mu else 0,
            out.ctypes.data_as(F),
        )
        if rc != 0:
            raise RuntimeError(f"xl_kv_gauge {codec} unpack failed with rc={rc}")
        return out
    if codec == "q4_spear":
        return _q4_unpack_rows_np(packed, mu, n_rows, head_dim, rot_block, restore_mu)
    return _q3_unpack_rows_np(packed, mu, n_rows, head_dim, rot_block, restore_mu)


# --------------------------------------------------------------------------
# Gauge Calibration & CRC32C XGV1 Table (wire-compatible with xl_kv_gauge.h)
# --------------------------------------------------------------------------

def calibrate_kv_gauge(
    model: Any,
    pos: int,
    *,
    gauge_unwind: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer per-KV-head FP64 means ``(mu_k, mu_v)`` of shape ``(NL, kv_dim)``."""
    pos_i = int(pos)
    if pos_i < 0 or pos_i > int(model.c.SMAX):
        raise ValueError(f"pos out of bounds: {pos_i} not in [0, {model.c.SMAX}]")
    n_layers, _, kv_dim = model.kc.shape
    if pos_i == 0:
        return (
            np.zeros((n_layers, kv_dim), dtype=np.float32),
            np.zeros((n_layers, kv_dim), dtype=np.float32),
        )
    k_src = np.ascontiguousarray(model.kc[:, :pos_i, :], dtype=np.float32)
    if gauge_unwind:
        k_src = _rope_apply_or_unwind(k_src, int(model.c.HD), float(model.c.theta), unwind=True)
    v_src = np.ascontiguousarray(model.vc[:, :pos_i, :], dtype=np.float32)
    mu_k = k_src.astype(np.float64).mean(axis=1).astype(np.float32)
    mu_v = v_src.astype(np.float64).mean(axis=1).astype(np.float32)
    return np.ascontiguousarray(mu_k), np.ascontiguousarray(mu_v)


def save_xgv1(
    path: str | os.PathLike[str],
    mu_k: np.ndarray | None,
    mu_v: np.ndarray | None,
    *,
    n_kv: int,
    head_dim: int,
) -> Path:
    """Atomically write CRC32C-verified ``XGV1`` calibration blob (matches ``xl_kv_gauge.h``)."""
    if n_kv <= 0 or head_dim <= 0 or n_kv > _XGV1_MAX_DIM or head_dim > _XGV1_MAX_DIM:
        raise ValueError(f"invalid XGV1 dims: n_kv={n_kv}, head_dim={head_dim}")
    flags = (_XGV1_FLAG_K if mu_k is not None else 0) | (_XGV1_FLAG_V if mu_v is not None else 0)
    kv_dim = n_kv * head_dim
    n_rec = 0
    if mu_k is not None:
        mk = np.ascontiguousarray(mu_k, dtype=np.float32)
        if mk.ndim != 2 or mk.shape[1] != kv_dim or not np.all(np.isfinite(mk)):
            raise ValueError(f"invalid mu_k shape/values: {mk.shape}, expected (*, {kv_dim}) finite")
        n_rec = mk.shape[0]
    else:
        mk = None
    if mu_v is not None:
        mv = np.ascontiguousarray(mu_v, dtype=np.float32)
        if mv.ndim != 2 or mv.shape[1] != kv_dim or not np.all(np.isfinite(mv)):
            raise ValueError(f"invalid mu_v shape/values: {mv.shape}, expected (*, {kv_dim}) finite")
        if mk is not None and mv.shape[0] != n_rec:
            raise ValueError(f"mu_k/mu_v layer count mismatch: {n_rec} vs {mv.shape[0]}")
        n_rec = mv.shape[0]
    else:
        mv = None
    if n_rec > _XGV1_MAX_REC:
        raise ValueError(f"XGV1 n_rec={n_rec} exceeds max {_XGV1_MAX_REC}")

    chunks: list[bytes] = []
    for layer_id in range(n_rec):
        chunks.append(_XGV1_REC_STRUCT.pack(layer_id, n_kv, head_dim))
        if mk is not None:
            chunks.append(mk[layer_id].astype("<f4", copy=False).tobytes())
        if mv is not None:
            chunks.append(mv[layer_id].astype("<f4", copy=False).tobytes())
    payload = b"".join(chunks)
    pay_crc = _crc32c(payload, 0) if payload else 0
    header = _XGV1_HDR_STRUCT.pack(_XGV1_MAGIC, _XGV1_VERSION, n_rec, flags, len(payload), pay_crc)

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(payload)
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def load_xgv1(path: str | os.PathLike[str]) -> tuple[np.ndarray | None, np.ndarray | None, list[dict[str, int]]]:
    """Load and verify a CRC32C ``XGV1`` calibration blob."""
    raw = Path(path).read_bytes()
    if len(raw) < _XGV1_HDR_STRUCT.size:
        raise ValueError(f"truncated XGV1 file: {path}")
    magic, version, n_rec, flags, pay_len, pay_crc = _XGV1_HDR_STRUCT.unpack_from(raw, 0)
    if magic != _XGV1_MAGIC or version != _XGV1_VERSION:
        raise ValueError(f"invalid XGV1 magic/version in {path}: {magic!r} v{version}")
    if n_rec > _XGV1_MAX_REC:
        raise ValueError(f"XGV1 record count exceeds limit in {path}: {n_rec}")
    if (flags & ~(_XGV1_FLAG_K | _XGV1_FLAG_V)) != 0:
        raise ValueError(f"invalid XGV1 flags in {path}: {flags:#x}")
    if pay_len != len(raw) - _XGV1_HDR_STRUCT.size:
        raise ValueError(f"XGV1 payload length mismatch in {path}")
    payload = raw[_XGV1_HDR_STRUCT.size:]
    got_crc = _crc32c(payload, 0) if pay_len > 0 else 0
    if got_crc != pay_crc:
        raise ValueError(f"XGV1 CRC32C mismatch in {path}: got {got_crc:#010x}, expected {pay_crc:#010x}")
    if n_rec == 0:
        if pay_len != 0:
            raise ValueError(f"XGV1 trailing bytes with n_rec=0 in {path}")
        return None, None, []

    off = 0
    meta: list[dict[str, int]] = []
    mk_rows: list[np.ndarray] = []
    mv_rows: list[np.ndarray] = []
    for _ in range(n_rec):
        if len(payload) - off < _XGV1_REC_STRUCT.size:
            raise ValueError(f"truncated XGV1 record header in {path}")
        lid, n_kv, head_dim = _XGV1_REC_STRUCT.unpack_from(payload, off)
        off += _XGV1_REC_STRUCT.size
        if n_kv == 0 or head_dim == 0 or n_kv > _XGV1_MAX_DIM or head_dim > _XGV1_MAX_DIM:
            raise ValueError(f"invalid XGV1 record dims in {path}: n_kv={n_kv}, head_dim={head_dim}")
        nelem = n_kv * head_dim
        fbytes = nelem * 4
        meta.append({"layer_id": int(lid), "n_kv": int(n_kv), "head_dim": int(head_dim)})
        if flags & _XGV1_FLAG_K:
            if len(payload) - off < fbytes:
                raise ValueError(f"truncated XGV1 mu_k in {path}")
            arr = np.frombuffer(payload, dtype="<f4", count=nelem, offset=off).astype(np.float32, copy=True)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite XGV1 mu_k in {path}")
            mk_rows.append(arr)
            off += fbytes
        if flags & _XGV1_FLAG_V:
            if len(payload) - off < fbytes:
                raise ValueError(f"truncated XGV1 mu_v in {path}")
            arr = np.frombuffer(payload, dtype="<f4", count=nelem, offset=off).astype(np.float32, copy=True)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite XGV1 mu_v in {path}")
            mv_rows.append(arr)
            off += fbytes
    if off != len(payload):
        raise ValueError(f"trailing XGV1 payload bytes in {path}")
    mu_k = np.stack(mk_rows, axis=0) if mk_rows else None
    mu_v = np.stack(mv_rows, axis=0) if mv_rows else None
    return mu_k, mu_v, meta


# --------------------------------------------------------------------------
# KV/Conv Snapshots: xlvks-v1 (lossless f32) and xlvks-v2 (Q4-SPEAR/Q3-GAUSS)
# --------------------------------------------------------------------------

def _structural_cfg(c: Any) -> dict[str, Any]:
    d = asdict(c)
    for k in _STRUCTURAL_SKIP:
        d.pop(k, None)
    if d.get("layer_types") is not None:
        d["layer_types"] = list(d["layer_types"])
    return d


def _raw_sha256(kc: np.ndarray, vc: np.ndarray, cc: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in (kc, vc, cc):
        h.update(memoryview(np.ascontiguousarray(arr, dtype=np.float32)))
    return h.hexdigest()


def _ed25519_sign_message(hdr_unsigned: dict[str, Any]) -> bytes:
    return json.dumps(hdr_unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class KVSnap:
    """Loaded lossless or Q4-SPEAR/Q3-GAUSS KV/conv cache snapshot."""

    kc: np.ndarray
    vc: np.ndarray
    cc: np.ndarray
    pos: int
    header: dict[str, Any]

    @property
    def raw_nbytes(self) -> int:
        return int(self.kc.nbytes + self.vc.nbytes + self.cc.nbytes)


def _validate_rot_block(head_dim: int, rot_block: int) -> None:
    if head_dim <= 0 or (head_dim % _KVG_GROUP) != 0:
        raise ValueError(f"head_dim={head_dim} must be a positive multiple of {_KVG_GROUP} for gauge KV codecs")
    if rot_block < 0 or (rot_block != 0 and ((rot_block & (rot_block - 1)) != 0 or (head_dim % rot_block) != 0)):
        raise ValueError(f"invalid rot_block={rot_block} for head_dim={head_dim}")


def save_kv_snap(
    path: str | os.PathLike[str],
    model: Any,
    pos: int,
    *,
    compress: str = "none",
    ed25519_seed: bytes | None = None,
    codec: str = "f32",
    gauge_unwind: bool = True,
    rot_block: int = 64,
    mu_k: np.ndarray | None = None,
    mu_v: np.ndarray | None = None,
    use_c: bool | None = None,
) -> Path:
    """Atomically save active KV/conv cache ``[0..pos)`` with SHA-256 and optional Ed25519 receipt.

    ``codec='f32'`` (default) writes lossless ``xlvks-v1``.
    ``codec='q4_spear'`` (4.25 bpe) and ``codec='q3_gauss'`` (3.25 bpe) write ``xlvks-v2``
    with Pre-RoPE Gauge Unwind, per-KV-head centering, and block-FWHT rotation.
    """
    if compress not in ("none", "zlib"):
        raise ValueError(f"unsupported compress mode: {compress!r} (expected 'none' or 'zlib')")
    if codec not in ("f32", "q4_spear", "q3_gauss"):
        raise ValueError(f"unsupported codec: {codec!r} (expected 'f32', 'q4_spear', or 'q3_gauss')")
    pos_i = int(pos)
    if pos_i < 0 or pos_i > int(model.c.SMAX):
        raise ValueError(f"pos out of bounds: {pos_i} not in [0, {model.c.SMAX}]")

    kc = np.ascontiguousarray(model.kc[:, :pos_i, :], dtype=np.float32)
    vc = np.ascontiguousarray(model.vc[:, :pos_i, :], dtype=np.float32)
    cc = np.ascontiguousarray(model.cc, dtype=np.float32)

    if codec == "f32":
        raw_bytes = kc.tobytes() + vc.tobytes() + cc.tobytes()
        payload = zlib.compress(raw_bytes, level=1) if compress == "zlib" else raw_bytes
        hdr_obj: dict[str, Any] = {
            "format": "xlvks-v1",
            "compress": compress,
            "pos": pos_i,
            "n_layers": int(kc.shape[0]),
            "kv_dim": int(kc.shape[2]),
            "conv_k": int(cc.shape[1]),
            "conv_dim": int(cc.shape[2]),
            "config": _structural_cfg(model.c),
            "kc_bytes": int(kc.nbytes),
            "vc_bytes": int(vc.nbytes),
            "cc_bytes": int(cc.nbytes),
            "payload_bytes": len(payload),
            "sha256": _raw_sha256(kc, vc, cc),
        }
    else:
        n_layers, _, kv_dim = kc.shape
        head_dim = int(model.c.HD)
        n_kv = int(model.c.NKV)
        if n_kv * head_dim != kv_dim:
            raise ValueError(f"kv_dim={kv_dim} != NKV*HD={n_kv}*{head_dim}")
        _validate_rot_block(head_dim, int(rot_block))
        theta = float(model.c.theta)

        k_work = _rope_apply_or_unwind(kc, head_dim, theta, unwind=True) if (gauge_unwind and pos_i > 0) else kc
        if mu_k is None:
            mk = (
                k_work.astype(np.float64).mean(axis=1).astype(np.float32)
                if pos_i > 0
                else np.zeros((n_layers, kv_dim), dtype=np.float32)
            )
        else:
            mk = np.ascontiguousarray(mu_k, dtype=np.float32)
            if mk.shape != (n_layers, kv_dim) or not np.all(np.isfinite(mk)):
                raise ValueError(f"invalid mu_k shape/values: {mk.shape}, expected {(n_layers, kv_dim)} finite")
        if mu_v is None:
            mv = (
                vc.astype(np.float64).mean(axis=1).astype(np.float32)
                if pos_i > 0
                else np.zeros((n_layers, kv_dim), dtype=np.float32)
            )
        else:
            mv = np.ascontiguousarray(mu_v, dtype=np.float32)
            if mv.shape != (n_layers, kv_dim) or not np.all(np.isfinite(mv)):
                raise ValueError(f"invalid mu_v shape/values: {mv.shape}, expected {(n_layers, kv_dim)} finite")

        k_parts: list[bytes] = []
        v_parts: list[bytes] = []
        if pos_i > 0:
            k_heads = k_work.reshape(n_layers, pos_i, n_kv, head_dim)
            v_heads = vc.reshape(n_layers, pos_i, n_kv, head_dim)
            mk_heads = mk.reshape(n_layers, n_kv, head_dim)
            mv_heads = mv.reshape(n_layers, n_kv, head_dim)
            for layer in range(n_layers):
                for h_idx in range(n_kv):
                    k_parts.append(_pack_rows(k_heads[layer, :, h_idx, :], mk_heads[layer, h_idx], codec, int(rot_block), use_c))
                    v_parts.append(_pack_rows(v_heads[layer, :, h_idx, :], mv_heads[layer, h_idx], codec, int(rot_block), use_c))
        k_packed = b"".join(k_parts)
        v_packed = b"".join(v_parts)
        mk_bytes = mk.astype("<f4", copy=False).tobytes()
        mv_bytes = mv.astype("<f4", copy=False).tobytes()
        cc_bytes_raw = cc.astype("<f4", copy=False).tobytes()
        raw_bytes = mk_bytes + mv_bytes + k_packed + v_packed + cc_bytes_raw
        payload = zlib.compress(raw_bytes, level=1) if compress == "zlib" else raw_bytes
        hdr_obj = {
            "format": "xlvks-v2",
            "codec": codec,
            "compress": compress,
            "gauge_unwind": bool(gauge_unwind),
            "rot_block": int(rot_block),
            "pos": pos_i,
            "n_layers": int(n_layers),
            "n_kv": int(n_kv),
            "head_dim": int(head_dim),
            "kv_dim": int(kv_dim),
            "theta": theta,
            "conv_k": int(cc.shape[1]),
            "conv_dim": int(cc.shape[2]),
            "config": _structural_cfg(model.c),
            "mu_k_bytes": len(mk_bytes),
            "mu_v_bytes": len(mv_bytes),
            "k_pack_bytes": len(k_packed),
            "v_pack_bytes": len(v_packed),
            "cc_bytes": len(cc_bytes_raw),
            "payload_bytes": len(payload),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    if ed25519_seed is not None:
        if len(ed25519_seed) != 32:
            raise ValueError("ed25519_seed must be exactly 32 bytes")
        pub = ed25519.public_key_from_seed(ed25519_seed)
        msg = _ed25519_sign_message(hdr_obj)
        sig = ed25519.sign(ed25519_seed, msg)
        hdr_obj["ed25519"] = {
            "public_key_hex": pub.hex(),
            "signature_hex": sig.hex(),
            "message_sha256": hashlib.sha256(msg).hexdigest(),
        }

    hdr = json.dumps(hdr_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(_SNAP_MAGIC)
            f.write(_HDR_LEN.pack(len(hdr)))
            f.write(hdr)
            f.write(payload)
        os.replace(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def load_kv_snap(
    path: str | os.PathLike[str],
    model: Any | None = None,
    *,
    verify_sha256: bool = True,
    ed25519_pubkey: bytes | None = None,
    require_ed25519: bool = False,
    use_c: bool | None = None,
) -> KVSnap:
    """Load, verify, and optionally restore an ``xlvks-v1`` or ``xlvks-v2`` KV/conv snapshot."""
    p = Path(path)
    fsize = p.stat().st_size
    if fsize < len(_SNAP_MAGIC) + _HDR_LEN.size:
        raise ValueError(f"truncated kv snap: {p}")
    with open(p, "rb") as f:
        magic = f.read(len(_SNAP_MAGIC))
        if magic != _SNAP_MAGIC:
            raise ValueError(f"invalid kv snap magic in {p}: {magic!r}")
        (hdr_len,) = _HDR_LEN.unpack(f.read(_HDR_LEN.size))
        if hdr_len > _MAX_HDR_BYTES or len(_SNAP_MAGIC) + _HDR_LEN.size + hdr_len > fsize:
            raise ValueError(f"corrupt kv snap header length in {p}: {hdr_len}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        fmt = hdr.get("format")
        if fmt not in ("xlvks-v1", "xlvks-v2"):
            raise ValueError(f"unsupported kv snap format in {p}: {fmt!r}")
        compress = hdr.get("compress")
        if compress not in ("none", "zlib"):
            raise ValueError(f"unsupported kv snap compress mode in {p}: {compress!r}")
        payload_b = int(hdr["payload_bytes"])
        expected_total = len(_SNAP_MAGIC) + _HDR_LEN.size + hdr_len + payload_b
        if payload_b < 0 or fsize != expected_total:
            raise ValueError(f"kv snap size mismatch in {p}: got {fsize}, expected {expected_total}")
        payload = f.read(payload_b)
        if len(payload) != payload_b:
            raise ValueError(f"short read in {p}: got {len(payload)}, expected {payload_b}")

    pos = int(hdr["pos"])
    n_layers = int(hdr["n_layers"])
    kv_dim = int(hdr["kv_dim"])
    conv_k = int(hdr["conv_k"])
    conv_dim = int(hdr["conv_dim"])
    if pos < 0 or n_layers < 0 or kv_dim < 0 or conv_k < 0 or conv_dim < 0:
        raise ValueError(f"negative dimension in kv snap header: {p}")

    # Verify optional/required Ed25519 receipt over header metadata + SHA-256.
    ed_block = hdr.get("ed25519")
    if require_ed25519 or ed25519_pubkey is not None:
        if not isinstance(ed_block, dict):
            raise ValueError(f"kv snap missing ed25519 receipt: {p}")
    if isinstance(ed_block, dict):
        try:
            pub = bytes.fromhex(ed_block["public_key_hex"])
            sig = bytes.fromhex(ed_block["signature_hex"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"corrupt ed25519 block in {p}") from exc
        if ed25519_pubkey is not None and pub != ed25519_pubkey:
            raise ValueError(f"ed25519 public key mismatch in {p}")
        unsigned = {k: v for k, v in hdr.items() if k != "ed25519"}
        msg = _ed25519_sign_message(unsigned)
        if ed_block.get("message_sha256") != hashlib.sha256(msg).hexdigest():
            raise ValueError(f"ed25519 message_sha256 mismatch in {p}")
        if not ed25519.verify(pub, msg, sig):
            raise ValueError(f"invalid ed25519 signature in {p}")

    try:
        raw_bytes = zlib.decompress(payload) if compress == "zlib" else payload
    except zlib.error as exc:
        raise ValueError(f"corrupt zlib payload in {p}: {exc}") from exc

    if fmt == "xlvks-v1":
        kc_b = int(hdr["kc_bytes"])
        vc_b = int(hdr["vc_bytes"])
        cc_b = int(hdr["cc_bytes"])
        want_kc = n_layers * pos * kv_dim * 4
        want_vc = n_layers * pos * kv_dim * 4
        want_cc = n_layers * conv_k * conv_dim * 4
        if kc_b != want_kc or vc_b != want_vc or cc_b != want_cc:
            raise ValueError(f"kv snap byte count mismatch in {p}")
        raw_total = kc_b + vc_b + cc_b
        if len(raw_bytes) != raw_total:
            raise ValueError(f"kv snap decompressed size mismatch in {p}: got {len(raw_bytes)}, expected {raw_total}")
        kc = np.frombuffer(raw_bytes, dtype=np.float32, count=kc_b // 4, offset=0).copy().reshape(n_layers, pos, kv_dim)
        vc = np.frombuffer(raw_bytes, dtype=np.float32, count=vc_b // 4, offset=kc_b).copy().reshape(n_layers, pos, kv_dim)
        cc = np.frombuffer(raw_bytes, dtype=np.float32, count=cc_b // 4, offset=kc_b + vc_b).copy().reshape(n_layers, conv_k, conv_dim)
        if verify_sha256:
            digest = _raw_sha256(kc, vc, cc)
            if digest != hdr.get("sha256"):
                raise ValueError(f"kv snap sha256 mismatch in {p}: got {digest}, expected {hdr.get('sha256')}")
    else:
        codec = hdr.get("codec")
        if codec not in ("q4_spear", "q3_gauss"):
            raise ValueError(f"unsupported kv snap v2 codec in {p}: {codec!r}")
        gauge_unwind = bool(hdr["gauge_unwind"])
        rot_block = int(hdr["rot_block"])
        n_kv = int(hdr["n_kv"])
        head_dim = int(hdr["head_dim"])
        theta = float(hdr["theta"])
        if n_kv <= 0 or n_kv * head_dim != kv_dim:
            raise ValueError(f"invalid kv snap v2 head dims in {p}: n_kv={n_kv}, head_dim={head_dim}, kv_dim={kv_dim}")
        _validate_rot_block(head_dim, rot_block)
        blk_bytes = _Q4_BLK_BYTES if codec == "q4_spear" else _Q3_BLK_BYTES
        per_head_pack = ((pos * head_dim) // _KVG_GROUP) * blk_bytes
        want_mu = n_layers * kv_dim * 4
        want_pack = n_layers * n_kv * per_head_pack
        want_cc = n_layers * conv_k * conv_dim * 4
        mk_b = int(hdr["mu_k_bytes"])
        mv_b = int(hdr["mu_v_bytes"])
        kp_b = int(hdr["k_pack_bytes"])
        vp_b = int(hdr["v_pack_bytes"])
        cc_b = int(hdr["cc_bytes"])
        if mk_b != want_mu or mv_b != want_mu or kp_b != want_pack or vp_b != want_pack or cc_b != want_cc:
            raise ValueError(f"kv snap v2 byte count mismatch in {p}")
        raw_total = mk_b + mv_b + kp_b + vp_b + cc_b
        if len(raw_bytes) != raw_total:
            raise ValueError(f"kv snap v2 decompressed size mismatch in {p}: got {len(raw_bytes)}, expected {raw_total}")
        if verify_sha256:
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest != hdr.get("sha256"):
                raise ValueError(f"kv snap sha256 mismatch in {p}: got {digest}, expected {hdr.get('sha256')}")
        off = 0
        mk = np.frombuffer(raw_bytes, dtype="<f4", count=n_layers * kv_dim, offset=off).astype(np.float32, copy=True).reshape(n_layers, n_kv, head_dim)
        off += mk_b
        mv = np.frombuffer(raw_bytes, dtype="<f4", count=n_layers * kv_dim, offset=off).astype(np.float32, copy=True).reshape(n_layers, n_kv, head_dim)
        off += mv_b
        if not np.all(np.isfinite(mk)) or not np.all(np.isfinite(mv)):
            raise ValueError(f"non-finite gauge mean in kv snap v2: {p}")
        k_packed = raw_bytes[off:off + kp_b]
        off += kp_b
        v_packed = raw_bytes[off:off + vp_b]
        off += vp_b
        cc = np.frombuffer(raw_bytes, dtype="<f4", count=cc_b // 4, offset=off).astype(np.float32, copy=True).reshape(n_layers, conv_k, conv_dim)

        kc = np.zeros((n_layers, pos, kv_dim), dtype=np.float32)
        vc = np.zeros((n_layers, pos, kv_dim), dtype=np.float32)
        if pos > 0:
            k_heads = kc.reshape(n_layers, pos, n_kv, head_dim)
            v_heads = vc.reshape(n_layers, pos, n_kv, head_dim)
            cur = 0
            for layer in range(n_layers):
                for h_idx in range(n_kv):
                    k_heads[layer, :, h_idx, :] = _unpack_rows(
                        k_packed[cur:cur + per_head_pack], mk[layer, h_idx], pos, head_dim, codec, rot_block, restore_mu=True, use_c=use_c,
                    )
                    v_heads[layer, :, h_idx, :] = _unpack_rows(
                        v_packed[cur:cur + per_head_pack], mv[layer, h_idx], pos, head_dim, codec, rot_block, restore_mu=True, use_c=use_c,
                    )
                    cur += per_head_pack
            if gauge_unwind:
                kc = _rope_apply_or_unwind(kc, head_dim, theta, unwind=False)

    if model is not None:
        if hdr.get("config") != _structural_cfg(model.c):
            raise ValueError(f"kv snap config mismatch in {p}")
        if pos > int(model.c.SMAX):
            raise ValueError(f"kv snap pos={pos} exceeds model SMAX={model.c.SMAX}")
        if tuple(model.cc.shape) != tuple(cc.shape):
            raise ValueError(f"kv snap conv shape mismatch: {cc.shape} vs {model.cc.shape}")
        if model.kc.shape[0] != n_layers or model.kc.shape[2] != kv_dim:
            raise ValueError(f"kv snap KV shape mismatch: {(n_layers, kv_dim)} vs {(model.kc.shape[0], model.kc.shape[2])}")
        model.kc[:, :pos, :] = kc
        model.kc[:, pos:, :] = 0.0
        model.vc[:, :pos, :] = vc
        model.vc[:, pos:, :] = 0.0
        model.cc[:] = cc

    return KVSnap(kc=kc, vc=vc, cc=cc, pos=pos, header=hdr)


class KVCowFork:
    """O(1) logical copy-on-write KV page table with lazy conv-state sharing.

    Each page holds ``page_size`` contiguous token rows ``(page_size, kv_dim)`` for
    one layer. ``fork()`` copies only the page-table dictionary and increments
    reference counts — zero KV array copies until a branch writes to a shared page.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        kv_dim: int,
        page_size: int,
        pos: int,
        pool: dict[int, list[Any]],
        next_pid: list[int],
        page_map: dict[tuple[int, int], int],
        cc: np.ndarray,
        cc_shared: bool = False,
        copies_counter: list[int] | None = None,
    ) -> None:
        self.n_layers = n_layers
        self.kv_dim = kv_dim
        self.page_size = page_size
        self.pos = pos
        self._pool = pool
        self._next_pid = next_pid
        self._page_map = page_map
        self._cc = cc
        self._cc_shared = cc_shared
        self._copies = copies_counter if copies_counter is not None else [0]

    @classmethod
    def from_model(cls, model: Any, pos: int, *, page_size: int = 16) -> "KVCowFork":
        if page_size < 1:
            raise ValueError("page_size must be >= 1")
        pos_i = int(pos)
        if pos_i < 0 or pos_i > int(model.c.SMAX):
            raise ValueError(f"pos out of bounds: {pos_i} not in [0, {model.c.SMAX}]")
        n_layers = int(model.kc.shape[0])
        kv_dim = int(model.kc.shape[2])
        pool: dict[int, list[Any]] = {}
        page_map: dict[tuple[int, int], int] = {}
        pid = 0
        n_pages = (pos_i + page_size - 1) // page_size
        for layer in range(n_layers):
            for p_idx in range(n_pages):
                t0 = p_idx * page_size
                t1 = min(t0 + page_size, pos_i)
                pk = np.zeros((page_size, kv_dim), dtype=np.float32)
                pv = np.zeros((page_size, kv_dim), dtype=np.float32)
                pk[:t1 - t0] = model.kc[layer, t0:t1, :]
                pv[:t1 - t0] = model.vc[layer, t0:t1, :]
                pool[pid] = [pk, pv, 1]
                page_map[(layer, p_idx)] = pid
                pid += 1
        return cls(
            n_layers=n_layers,
            kv_dim=kv_dim,
            page_size=page_size,
            pos=pos_i,
            pool=pool,
            next_pid=[pid],
            page_map=page_map,
            cc=np.ascontiguousarray(model.cc, dtype=np.float32).copy(),
            cc_shared=False,
        )

    @property
    def cow_page_copies(self) -> int:
        return int(self._copies[0])

    @property
    def pool_page_count(self) -> int:
        return len(self._pool)

    def fork(self) -> "KVCowFork":
        """Create an isolated child branch in O(num_pages) with zero KV buffer copies."""
        for pid in self._page_map.values():
            self._pool[pid][2] += 1
        self._cc_shared = True
        return KVCowFork(
            n_layers=self.n_layers,
            kv_dim=self.kv_dim,
            page_size=self.page_size,
            pos=self.pos,
            pool=self._pool,
            next_pid=self._next_pid,
            page_map=dict(self._page_map),
            cc=self._cc,
            cc_shared=True,
            copies_counter=self._copies,
        )

    def write_kv(self, layer: int, pos: int, k_row: np.ndarray, v_row: np.ndarray) -> None:
        p_idx, off = divmod(int(pos), self.page_size)
        key = (int(layer), p_idx)
        pid = self._page_map.get(key)
        if pid is None:
            new_pid = self._next_pid[0]
            self._next_pid[0] += 1
            pk = np.zeros((self.page_size, self.kv_dim), dtype=np.float32)
            pv = np.zeros((self.page_size, self.kv_dim), dtype=np.float32)
            self._pool[new_pid] = [pk, pv, 1]
            self._page_map[key] = new_pid
            pid = new_pid
        elif self._pool[pid][2] > 1:
            old_pk, old_pv, old_rc = self._pool[pid]
            self._pool[pid][2] = old_rc - 1
            new_pid = self._next_pid[0]
            self._next_pid[0] += 1
            self._pool[new_pid] = [old_pk.copy(), old_pv.copy(), 1]
            self._page_map[key] = new_pid
            pid = new_pid
            self._copies[0] += 1
        entry = self._pool[pid]
        entry[0][off] = np.asarray(k_row, dtype=np.float32)
        entry[1][off] = np.asarray(v_row, dtype=np.float32)
        if int(pos) + 1 > self.pos:
            self.pos = int(pos) + 1

    def read_kv(self, layer: int, pos: int) -> tuple[np.ndarray, np.ndarray]:
        p_idx, off = divmod(int(pos), self.page_size)
        pid = self._page_map[(int(layer), p_idx)]
        entry = self._pool[pid]
        return entry[0][off].copy(), entry[1][off].copy()

    def write_conv(self, layer: int, conv_state: np.ndarray) -> None:
        if self._cc_shared:
            self._cc = self._cc.copy()
            self._cc_shared = False
        self._cc[int(layer)] = np.asarray(conv_state, dtype=np.float32)

    def capture_from_model(self, model: Any, new_pos: int, *, start_pos: int | None = None) -> None:
        """Record newly computed token rows ``[start_pos..new_pos)`` via COW pages."""
        s0 = self.pos if start_pos is None else int(start_pos)
        s1 = int(new_pos)
        for t in range(s0, s1):
            for layer in range(self.n_layers):
                self.write_kv(layer, t, model.kc[layer, t, :], model.vc[layer, t, :])
        if not np.array_equal(self._cc, model.cc):
            self._cc = np.ascontiguousarray(model.cc, dtype=np.float32).copy()
            self._cc_shared = False
        self.pos = max(self.pos, s1)

    def materialize(self, model: Any) -> int:
        """Restore this branch's KV/conv pages into ``model`` and zero stale tail rows."""
        if self.pos > int(model.c.SMAX):
            raise ValueError(f"branch pos={self.pos} exceeds model SMAX={model.c.SMAX}")
        model.kc.fill(0.0)
        model.vc.fill(0.0)
        for (layer, p_idx), pid in self._page_map.items():
            t0 = p_idx * self.page_size
            t1 = min(t0 + self.page_size, self.pos)
            if t1 <= t0:
                continue
            entry = self._pool[pid]
            model.kc[layer, t0:t1, :] = entry[0][:t1 - t0]
            model.vc[layer, t0:t1, :] = entry[1][:t1 - t0]
        model.cc[:] = self._cc
        return self.pos

    def release(self) -> None:
        """Release page references held by this branch."""
        for pid in list(self._page_map.values()):
            entry = self._pool.get(pid)
            if entry is not None:
                entry[2] -= 1
                if entry[2] <= 0:
                    del self._pool[pid]
        self._page_map.clear()
