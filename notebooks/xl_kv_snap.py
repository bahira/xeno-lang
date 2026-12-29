#!/usr/bin/env python3
"""Clean-room MIT lossless KV/conv cache snapshot, Ed25519 receipt, and O(1) COW fork.

Works with both ``models_xl.XLModel`` (f32/bf16) and ``models_xl_q8h.XLQ8HModel`` (q8h).
Zero ``pickle``: atomic ``XLVKS001`` binary format with JSON header, SHA-256 checksum,
optional lossless ``zlib`` payload compression, and optional RFC 8032 Ed25519 signature
reusing ``xlc_core.ed25519``.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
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
    """Loaded lossless KV/conv cache snapshot."""

    kc: np.ndarray
    vc: np.ndarray
    cc: np.ndarray
    pos: int
    header: dict[str, Any]

    @property
    def raw_nbytes(self) -> int:
        return int(self.kc.nbytes + self.vc.nbytes + self.cc.nbytes)


def save_kv_snap(
    path: str | os.PathLike[str],
    model: Any,
    pos: int,
    *,
    compress: str = "none",
    ed25519_seed: bytes | None = None,
) -> Path:
    """Atomically save active KV/conv cache ``[0..pos)`` with SHA-256 and optional Ed25519 receipt."""
    if compress not in ("none", "zlib"):
        raise ValueError(f"unsupported compress mode: {compress!r} (expected 'none' or 'zlib')")
    pos_i = int(pos)
    if pos_i < 0 or pos_i > int(model.c.SMAX):
        raise ValueError(f"pos out of bounds: {pos_i} not in [0, {model.c.SMAX}]")

    kc = np.ascontiguousarray(model.kc[:, :pos_i, :], dtype=np.float32)
    vc = np.ascontiguousarray(model.vc[:, :pos_i, :], dtype=np.float32)
    cc = np.ascontiguousarray(model.cc, dtype=np.float32)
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
) -> KVSnap:
    """Load, verify, and optionally restore a lossless ``XLVKS001`` KV/conv snapshot."""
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
        if hdr.get("format") != "xlvks-v1":
            raise ValueError(f"unsupported kv snap format in {p}: {hdr.get('format')!r}")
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
    kc_b = int(hdr["kc_bytes"])
    vc_b = int(hdr["vc_bytes"])
    cc_b = int(hdr["cc_bytes"])
    if pos < 0 or n_layers < 0 or kv_dim < 0 or conv_k < 0 or conv_dim < 0:
        raise ValueError(f"negative dimension in kv snap header: {p}")
    want_kc = n_layers * pos * kv_dim * 4
    want_vc = n_layers * pos * kv_dim * 4
    want_cc = n_layers * conv_k * conv_dim * 4
    if kc_b != want_kc or vc_b != want_vc or cc_b != want_cc:
        raise ValueError(f"kv snap byte count mismatch in {p}")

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

    raw_bytes = zlib.decompress(payload) if compress == "zlib" else payload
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
