"""Clean-room MIT MoE ExpertPager with lossless cold store and Freivalds M61 check.

MIT License
Copyright (c) 2026 Romain Abdel-Aal (bahira)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note on lib/xenopy.py:
  ``lib/xenopy.py`` exposes ``xeno_pack``, which is a *lossy* 9-bit/weight codec.
  Cold expert storage here must be 100% lossless (bit-exact uint16 roundtrip), so
  this module supports:
    - ``"zlib_bp"`` (default): byte-plane shuffled BF16 (high exponent+sign byte
      plane followed by low mantissa byte plane) compressed with stdlib ``zlib``.
    - ``"zlib"``: raw interleaved bytes compressed with stdlib ``zlib``.
    - ``"v7"``: optional lossless ``xeno_py.v7`` codec if already importable.

Freivalds M61 verification:
  Uses the exact dyadic BF16 -> F_{2^61-1} homomorphism matching
  ``runtime/xl_runtime.h`` (``xl_bf16_dyadic_to_m61`` /
  ``xl_freivalds_bf16_matvec_m61``), drawing uniform field probe vectors via
  OS CSPRNG ``secrets.randbelow(M61)`` when ``seed`` is ``None`` or ``0``.
"""
from __future__ import annotations

import importlib
import secrets
import threading
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

M61 = (1 << 61) - 1
_U64_MASK = (1 << 64) - 1
_M61_U64 = np.uint64(M61)
_LOW32_U64 = np.uint64(0xFFFFFFFF)
_LOW29_U64 = np.uint64((1 << 29) - 1)


def _load_optional_v7():
    try:
        return importlib.import_module("xeno_py.v7")
    except Exception:
        return None


def _pack_bf16_planes(arr_u16: np.ndarray) -> bytes:
    """Split contiguous uint16 array into [high_bytes | low_bytes] for compression."""
    flat = np.ascontiguousarray(arr_u16, dtype=np.uint16).ravel()
    raw_bytes = flat.view(np.uint8).reshape(-1, 2)
    # Little-endian BF16: col 1 = sign+7 exponent bits, col 0 = lsb exp+7 mantissa bits.
    hi = np.ascontiguousarray(raw_bytes[:, 1]).tobytes()
    lo = np.ascontiguousarray(raw_bytes[:, 0]).tobytes()
    return hi + lo


def _unpack_bf16_planes(data: bytes, n_elems: int) -> np.ndarray:
    """Inverse of _pack_bf16_planes."""
    if len(data) != n_elems * 2:
        raise ValueError(f"byte-plane payload length {len(data)} != expected {n_elems * 2}")
    hi = np.frombuffer(data, dtype=np.uint8, count=n_elems, offset=0)
    lo = np.frombuffer(data, dtype=np.uint8, count=n_elems, offset=n_elems)
    out = np.empty((n_elems, 2), dtype=np.uint8)
    out[:, 0] = lo
    out[:, 1] = hi
    return out.ravel().view(np.uint16)


class CompressedExpertStore:
    """Lossless cold store for BF16 expert matrices (uint16 raw bit patterns)."""

    SUPPORTED_CODECS = ("auto", "zlib_bp", "zlib", "v7")

    def __init__(self, codec: str = "zlib_bp", level: int = 6) -> None:
        if codec not in self.SUPPORTED_CODECS:
            raise ValueError(f"unsupported codec {codec!r}, expected one of {self.SUPPORTED_CODECS}")
        if not (0 <= int(level) <= 9):
            raise ValueError(f"zlib level must be in [0, 9], got {level}")
        self._v7 = _load_optional_v7() if codec in ("auto", "v7") else None
        if codec == "v7" and self._v7 is None:
            raise RuntimeError("codec='v7' requested but xeno_py.v7 is not importable")
        if codec == "auto":
            self.codec = "v7" if self._v7 is not None else "zlib_bp"
        else:
            self.codec = codec
        self.level = int(level)
        self._items: Dict[int, Tuple[object, int, Tuple[int, ...], str]] = {}

    def add(self, expert_id: int, w_bf16_u16: np.ndarray) -> None:
        w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        n_elems = int(w.size)
        shape = tuple(int(s) for s in w.shape)
        if self.codec == "v7":
            payload, offsets = self._v7.compress_bf16(w.ravel())
            blob: object = (bytes(payload), bytes(offsets))
        elif self.codec == "zlib_bp":
            blob = zlib.compress(_pack_bf16_planes(w), level=self.level)
        else:
            blob = zlib.compress(w.tobytes(), level=self.level)
        self._items[int(expert_id)] = (blob, n_elems, shape, self.codec)

    def ids(self) -> List[int]:
        return sorted(self._items)

    def raw_bytes(self, expert_id: int) -> int:
        return self._items[int(expert_id)][1] * 2

    def compressed_bytes(self, expert_id: int) -> int:
        blob = self._items[int(expert_id)][0]
        if isinstance(blob, tuple):
            return len(blob[0]) + len(blob[1])
        return len(blob)  # type: ignore[arg-type]

    def total_raw_bytes(self) -> int:
        return sum(self.raw_bytes(eid) for eid in self._items)

    def total_compressed_bytes(self) -> int:
        return sum(self.compressed_bytes(eid) for eid in self._items)

    def compression_ratio(self) -> float:
        raw = self.total_raw_bytes()
        if raw == 0:
            return 0.0
        return self.total_compressed_bytes() / float(raw)

    def decode(self, expert_id: int) -> np.ndarray:
        blob, n_elems, shape, item_codec = self._items[int(expert_id)]
        if item_codec == "v7":
            payload, offsets = blob  # type: ignore[misc]
            arr = self._v7.decompress_bf16(payload, offsets, n_elems)
            return np.ascontiguousarray(arr, dtype=np.uint16).reshape(shape).copy()
        raw = zlib.decompress(blob)  # type: ignore[arg-type]
        if item_codec == "zlib_bp":
            arr = _unpack_bf16_planes(raw, n_elems)
        else:
            arr = np.frombuffer(raw, dtype=np.uint16, count=n_elems)
        return arr.reshape(shape).copy()


class MoEExpertPager:
    """Bounded-RAM LRU decoded-expert cache with optional async prefetch."""

    def __init__(
        self,
        store: CompressedExpertStore,
        budget_bytes: int,
        prefetch_workers: int = 1,
    ) -> None:
        if budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}")
        self.store = store
        self.budget_bytes = int(budget_bytes)
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._inflight: Dict[int, object] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers)))
        self.resident_bytes = 0
        self.peak_resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.prefetch_waits = 0
        self.evictions = 0

    def _insert_locked(self, eid: int, arr: np.ndarray) -> np.ndarray:
        existing = self._cache.get(eid)
        if existing is not None:
            self._cache.move_to_end(eid)
            return existing
        need = int(arr.nbytes)
        if need > self.budget_bytes:
            raise MemoryError(
                f"expert {eid} requires {need} B > budget {self.budget_bytes} B"
            )
        while self.resident_bytes + need > self.budget_bytes:
            _, evicted = self._cache.popitem(last=False)
            self.resident_bytes -= int(evicted.nbytes)
            self.evictions += 1
        arr_ro = arr.view()
        arr_ro.setflags(write=False)
        self._cache[eid] = arr_ro
        self.resident_bytes += need
        if self.resident_bytes > self.peak_resident_bytes:
            self.peak_resident_bytes = self.resident_bytes
        return arr_ro

    def _load(self, eid: int) -> np.ndarray:
        try:
            arr = self.store.decode(eid)
            with self._lock:
                return self._insert_locked(eid, arr)
        finally:
            with self._lock:
                self._inflight.pop(eid, None)

    def get(self, expert_id: int) -> np.ndarray:
        """Return a read-only decoded uint16 BF16 array (waits on in-flight prefetch)."""
        eid = int(expert_id)
        with self._lock:
            arr = self._cache.get(eid)
            if arr is not None:
                self._cache.move_to_end(eid)
                self.hits += 1
                return arr
            fut = self._inflight.get(eid)
            if fut is None:
                self.misses += 1
                fut = self._pool.submit(self._load, eid)
                self._inflight[eid] = fut
            else:
                self.prefetch_waits += 1
        return fut.result()  # type: ignore[union-attr]

    def prefetch(self, expert_ids: Iterable[int]) -> int:
        started = 0
        for raw_id in expert_ids:
            eid = int(raw_id)
            with self._lock:
                if eid in self._cache or eid in self._inflight:
                    continue
                self._inflight[eid] = self._pool.submit(self._load, eid)
                started += 1
        return started

    def wait_prefetch(self) -> None:
        with self._lock:
            futs = list(self._inflight.values())
        for fut in futs:
            fut.result()  # type: ignore[union-attr]

    def seed_from_prefill(self, routing_counts: Dict[int, int]) -> List[int]:
        ranked = sorted(
            ((int(cnt), int(eid)) for eid, cnt in routing_counts.items() if cnt > 0),
            key=lambda item: (-item[0], item[1]),
        )
        seeded: List[int] = []
        used = 0
        for _, eid in ranked:
            need = self.store.raw_bytes(eid)
            if used + need > self.budget_bytes:
                continue
            self.get(eid)
            used += need
            seeded.append(eid)
            if used >= self.budget_bytes:
                break
        return seeded

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / float(total)) if total > 0 else 0.0

    def stats(self) -> Dict[str, object]:
        return {
            "codec": self.store.codec,
            "budget_bytes": self.budget_bytes,
            "resident_bytes": self.resident_bytes,
            "peak_resident_bytes": self.peak_resident_bytes,
            "peak_within_budget": bool(self.peak_resident_bytes <= self.budget_bytes),
            "hits": self.hits,
            "misses": self.misses,
            "prefetch_waits": self.prefetch_waits,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
            "raw_total_bytes": self.store.total_raw_bytes(),
            "compressed_total_bytes": self.store.total_compressed_bytes(),
            "compression_ratio": self.store.compression_ratio(),
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "MoEExpertPager":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# Exact dyadic BF16 -> F_{2^61-1} & OS-CSPRNG Freivalds M61 verification
# ---------------------------------------------------------------------------

def _splitmix64_step(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    z = z ^ (z >> 31)
    return state, z


def _sample_m61_probe(length: int, seed: Optional[int]) -> np.ndarray:
    """Sample a uniform probe vector in F_{2^61-1}^length.

    Uses OS CSPRNG ``secrets.randbelow(M61)`` whenever ``seed`` is None or 0.
    Explicit nonzero ``seed`` is deterministic (splitmix64) for test replay only.
    """
    if seed is None or int(seed) == 0:
        return np.array([secrets.randbelow(M61) for _ in range(length)], dtype=np.uint64)
    state = int(seed) & _U64_MASK
    out = np.empty(length, dtype=np.uint64)
    for idx in range(length):
        state, val = _splitmix64_step(state)
        r = val & M61
        out[idx] = 0 if r == M61 else r
    return out


def _add_m61_u64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    return np.where(s >= _M61_U64, s - _M61_U64, s)


def _mul_m61_u64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact vectorized (a * b) mod (2^61 - 1) for a, b in [0, 2^61 - 1), no overflow."""
    a0 = a & _LOW32_U64
    a1 = a >> np.uint64(32)
    b0 = b & _LOW32_U64
    b1 = b >> np.uint64(32)

    p00 = a0 * b0
    t0 = (p00 & _M61_U64) + (p00 >> np.uint64(61))
    t0 = np.where(t0 >= _M61_U64, t0 - _M61_U64, t0)

    mid = a0 * b1 + a1 * b0
    xm = (mid & _M61_U64) + (mid >> np.uint64(61))
    xm = np.where(xm >= _M61_U64, xm - _M61_U64, xm)
    t1 = ((xm & _LOW29_U64) << np.uint64(32)) | (xm >> np.uint64(29))

    p11 = a1 * b1
    t2 = p11 << np.uint64(3)

    s = t0 + t1 + t2
    s = np.where(s >= _M61_U64, s - _M61_U64, s)
    s = np.where(s >= _M61_U64, s - _M61_U64, s)
    return s


def bf16_dyadic_to_m61(bits_u16: np.ndarray) -> np.ndarray:
    """Exact dyadic BF16 -> F_{2^61-1} embedding matching runtime/xl_runtime.h.

    Since 2^61 == 1 mod M61: 1.0 -> 1, 2.0 -> 2, 0.5 -> 2^60.
    Inf/NaN and +/-0.0 map to 0; subnormals and normals are exact.
    """
    b = np.ascontiguousarray(bits_u16, dtype=np.uint16).astype(np.uint64)
    sign = (b >> np.uint64(15)) & np.uint64(1)
    exp = ((b >> np.uint64(7)) & np.uint64(0xFF)).astype(np.int64)
    frac = b & np.uint64(0x7F)

    is_special = exp == 0xFF
    is_zero = (exp == 0) & (frac == 0)
    is_sub = (exp == 0) & (frac != 0)

    mant = np.where(is_sub, frac, np.uint64(128) + frac)
    e = np.where(is_sub, -133, exp - 134)
    emod = ((e % 61) + 61) % 61
    emod_u = emod.astype(np.uint64)

    lo = (mant << emod_u) & _M61_U64
    shift_r = np.where(emod_u == np.uint64(0), np.uint64(1), np.uint64(61) - emod_u)
    hi = np.where(emod_u == np.uint64(0), np.uint64(0), mant >> shift_r)
    val = lo + hi
    val = np.where(val >= _M61_U64, val - _M61_U64, val)

    neg_mask = (sign != np.uint64(0)) & (val != np.uint64(0))
    val = np.where(neg_mask, _M61_U64 - val, val)
    val = np.where(is_special | is_zero, np.uint64(0), val)
    return val


def bf16_matvec_m61(w_bf16_u16: np.ndarray, x_bf16_u16: np.ndarray) -> np.ndarray:
    """Compute exact y_m61[rows] = W_bf16[rows, cols] * x_bf16[cols] mod M61."""
    w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    x = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16).ravel()
    if w.ndim != 2 or w.shape[1] != x.shape[0]:
        raise ValueError(f"shape mismatch: W={w.shape}, x={x.shape}")
    w_m61 = bf16_dyadic_to_m61(w)
    x_m61 = bf16_dyadic_to_m61(x)
    rows = w.shape[0]
    y_m61 = np.empty(rows, dtype=np.uint64)
    for r in range(rows):
        prods = _mul_m61_u64(w_m61[r], x_m61)
        y_m61[r] = sum(int(v) for v in prods) % M61
    return y_m61


def freivalds_bf16_matvec_m61(
    w_bf16_u16: np.ndarray,
    x_bf16_u16: np.ndarray,
    y_m61: Sequence[int] | np.ndarray,
    *,
    trials: int = 2,
    seed: Optional[int] = None,
) -> bool:
    """Verify y_m61 == W_bf16 @ x_bf16 (mod 2^61-1) in O(rows * cols) field ops.

    When ``seed`` is None or 0, draws uniform field probes from OS CSPRNG
    (``secrets.randbelow(M61)``), giving false-accept probability <= 2^(-61*trials).
    """
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    x = np.ascontiguousarray(x_bf16_u16, dtype=np.uint16).ravel()
    y = np.ascontiguousarray(y_m61, dtype=np.uint64).ravel()
    if w.ndim != 2:
        raise ValueError(f"W must be 2D, got shape {w.shape}")
    rows, cols = w.shape
    if x.shape[0] != cols or y.shape[0] != rows:
        raise ValueError(f"shape mismatch: W={w.shape}, x={x.shape}, y={y.shape}")
    if rows == 0 or cols == 0:
        return True

    w_m61 = bf16_dyadic_to_m61(w)
    x_m61 = bf16_dyadic_to_m61(x)
    y_mod = y % _M61_U64

    use_csprng = seed is None or int(seed) == 0
    # Derive distinct deterministic trial seeds only when caller passes explicit nonzero seed.
    base_state = 0 if use_csprng else (int(seed) & _U64_MASK)
    for _ in range(int(trials)):
        if use_csprng:
            r = _sample_m61_probe(rows, None)
        else:
            base_state, trial_seed = _splitmix64_step(base_state)
            r = _sample_m61_probe(rows, trial_seed if trial_seed != 0 else 1)

        ry = sum(int(v) for v in _mul_m61_u64(r, y_mod)) % M61
        col = np.zeros(cols, dtype=np.uint64)
        for i in range(rows):
            ri = r[i]
            if ri != np.uint64(0):
                col = _add_m61_u64(col, _mul_m61_u64(np.full(cols, ri, dtype=np.uint64), w_m61[i]))
        rwx = sum(int(v) for v in _mul_m61_u64(col, x_m61)) % M61
        if ry != rwx:
            return False
    return True
