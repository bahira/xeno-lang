# SPDX-License-Identifier: MIT
"""Extended pure-stdlib cryptographic primitives (zero external dependencies).

Provides:
- IM018 ``FiatShamirTranscript``: domain-separated, length-prefixed SHA-256 transcript.
- IM016 ``MerkleMountainRange``: append-only MMR accumulator with O(log N) proofs.
- IN014 X25519 (RFC 7748): constant-time branchless Montgomery ladder key agreement.
- IM015 ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381 §5.4.1.1): 80-byte proofs, 64-byte hash.
- IN020 Shamir (t, n) threshold secret sharing over GF(2^8) (irreducible 0x11B).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import struct
from typing import Any, Sequence

from . import ed25519

__all__ = [
    "MERSENNE61_PRIME",
    "FiatShamirTranscript",
    "MerkleMountainRange",
    "x25519_scalarmult",
    "x25519_public_key",
    "x25519_keygen",
    "ecvrf_prove",
    "ecvrf_verify",
    "ecvrf_proof_to_hash",
    "shamir_split",
    "shamir_combine",
]

MERSENNE61_PRIME = (1 << 61) - 1

_P = ed25519._Q
_L = ed25519._L
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_MMR_LEAF_PREFIX = b"\x00"
_MMR_NODE_PREFIX = b"\x01"
_MMR_BAG_PREFIX = b"\x02"
_MMR_ROOT_PREFIX = b"\x04"
_MMR_EMPTY_ROOT = hashlib.sha256(b"\x03xl-mmr-empty-v1").digest()

_X25519_A24 = 121665  # (486662 - 2) // 4
_X25519_BASEPOINT = (9).to_bytes(32, "little")

_ECVRF_SUITE = b"\x03"  # ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381 §5.5)
_ECVRF_DOM_E2C = b"\x01"
_ECVRF_DOM_CHALLENGE = b"\x02"
_ECVRF_DOM_P2H = b"\x03"
_ECVRF_DOM_BACK = b"\x00"
_ECVRF_CLEN = 16
_ECVRF_PROOF_LEN = 80
_NEUTRAL_BYTES = ed25519._encode_point(ed25519._NEUTRAL_EXT)


def _to_bytes(value: str | bytes | bytearray | memoryview, name: str = "value") -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"{name} must be str or bytes-like, got {type(value).__name__}")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


# ---------------------------------------------------------------------------
# IM018: Fiat-Shamir Transcript (domain-separated length-prefixed SHA-256)
# ---------------------------------------------------------------------------


class FiatShamirTranscript:
    """Domain-separated, length-prefixed SHA-256 Fiat-Shamir transcript."""

    def __init__(self, domain: bytes | str = b"xl-fiat-shamir-v1") -> None:
        dom = _to_bytes(domain, "domain")
        self._h = hashlib.sha256()
        self._h.update(b"D" + struct.pack("<Q", len(dom)) + dom)
        self._ctr = 0

    def append(self, label: str | bytes, data: bytes | bytearray | memoryview) -> None:
        """Absorb a labeled, length-prefixed message into the transcript."""
        label_b = _to_bytes(label, "label")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
        data_b = bytes(data)
        self._h.update(
            b"A"
            + struct.pack("<Q", len(label_b))
            + label_b
            + struct.pack("<Q", len(data_b))
            + data_b
        )

    def challenge_bytes(self, label: str | bytes, n: int) -> bytes:
        """Derive ``n`` deterministic pseudorandom bytes and ratchet transcript state."""
        if not _is_strict_int(n) or n < 0:
            raise ValueError(f"challenge length n must be a non-negative int, got {n!r}")
        label_b = _to_bytes(label, "label")
        self._h.update(
            b"C"
            + struct.pack("<Q", len(label_b))
            + label_b
            + struct.pack("<QQ", n, self._ctr)
        )
        self._ctr += 1
        if n == 0:
            return b""
        base = self._h.digest()
        out = bytearray()
        block_idx = 0
        while len(out) < n:
            out.extend(hashlib.sha256(base + struct.pack("<Q", block_idx)).digest())
            block_idx += 1
        return bytes(out[:n])

    def challenge_m61(self, label: str | bytes) -> int:
        """Derive a uniform non-zero challenge in ``[1, 2^61 - 2]`` via rejection sampling."""
        label_b = _to_bytes(label, "label")
        self._h.update(
            b"M"
            + struct.pack("<Q", len(label_b))
            + label_b
            + struct.pack("<Q", self._ctr)
        )
        self._ctr += 1
        base = self._h.digest()
        attempt = 0
        while True:
            digest = hashlib.sha256(base + struct.pack("<Q", attempt)).digest()
            cand = int.from_bytes(digest[:8], "little") & MERSENNE61_PRIME
            if 1 <= cand <= MERSENNE61_PRIME - 1:
                return cand
            attempt += 1


# ---------------------------------------------------------------------------
# IM016: Merkle Mountain Range (append-only accumulator with O(log N) proofs)
# ---------------------------------------------------------------------------


def _mmr_hash_leaf(leaf_bytes: bytes) -> bytes:
    return hashlib.sha256(_MMR_LEAF_PREFIX + leaf_bytes).digest()


def _mmr_hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_MMR_NODE_PREFIX + left + right).digest()


def _mmr_hash_bag(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_MMR_BAG_PREFIX + left + right).digest()


def _mmr_bag_peaks(peaks: Sequence[bytes]) -> bytes | None:
    if not peaks:
        return None
    acc = peaks[-1]
    for p in reversed(peaks[:-1]):
        acc = _mmr_hash_bag(p, acc)
    return acc


def _mmr_finalize_root(num_leaves: int, bagged: bytes) -> bytes:
    return hashlib.sha256(_MMR_ROOT_PREFIX + struct.pack("<Q", num_leaves) + bagged).digest()


class MerkleMountainRange:
    """Append-only SHA-256 Merkle Mountain Range accumulator.

    Produces O(log N) inclusion proofs: for ``N = 1024`` (single mountain of
    height 10), ``proof["siblings"]`` has exactly 10 hashes, ``left_peaks`` is
    empty, and ``right_bag`` is ``None``.
    """

    def __init__(self) -> None:
        self._layers: list[list[bytes]] = [[]]

    def __len__(self) -> int:
        return len(self._layers[0])

    @property
    def size(self) -> int:
        """Number of leaves appended so far."""
        return len(self._layers[0])

    def append(self, leaf_bytes: bytes | bytearray | memoryview) -> int:
        """Append a leaf and return its 0-based leaf index."""
        if not isinstance(leaf_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(f"leaf_bytes must be bytes-like, got {type(leaf_bytes).__name__}")
        idx = len(self._layers[0])
        self._layers[0].append(_mmr_hash_leaf(bytes(leaf_bytes)))
        level = 0
        while len(self._layers[level]) % 2 == 0:
            right = self._layers[level][-1]
            left = self._layers[level][-2]
            parent = _mmr_hash_node(left, right)
            if level + 1 == len(self._layers):
                self._layers.append([])
            self._layers[level + 1].append(parent)
            level += 1
        return idx

    def _peaks(self) -> list[tuple[int, bytes]]:
        n = len(self._layers[0])
        peaks: list[tuple[int, bytes]] = []
        for h in range(len(self._layers) - 1, -1, -1):
            if (n >> h) & 1:
                peaks.append((h, self._layers[h][-1]))
        return peaks

    def root(self) -> str:
        """Return the 64-hex MMR root digest."""
        n = len(self._layers[0])
        if n == 0:
            return _MMR_EMPTY_ROOT.hex()
        bagged = _mmr_bag_peaks([d for _, d in self._peaks()])
        assert bagged is not None
        return _mmr_finalize_root(n, bagged).hex()

    def prove(self, leaf_index: int) -> dict[str, Any]:
        """Return an O(log N) inclusion proof for ``leaf_index``."""
        n = len(self._layers[0])
        if not _is_strict_int(leaf_index) or leaf_index < 0 or leaf_index >= n:
            raise IndexError(f"leaf_index {leaf_index!r} out of range for MMR of size {n}")

        siblings: list[dict[str, str]] = []
        pos = leaf_index
        level = 0
        while True:
            sib = pos ^ 1
            if sib < len(self._layers[level]):
                side = "right" if (pos & 1) == 0 else "left"
                siblings.append({"hash": self._layers[level][sib].hex(), "position": side})
                pos >>= 1
                level += 1
            else:
                break

        peak_h = level
        peaks = self._peaks()
        peak_pos = next(i for i, (h, _) in enumerate(peaks) if h == peak_h)
        left_peaks = [d.hex() for _, d in peaks[:peak_pos]]
        right_bag = _mmr_bag_peaks([d for _, d in peaks[peak_pos + 1 :]])
        return {
            "leaf_index": leaf_index,
            "num_leaves": n,
            "siblings": siblings,
            "left_peaks": left_peaks,
            "right_bag": right_bag.hex() if right_bag is not None else None,
        }

    @staticmethod
    def verify_proof(
        leaf_bytes: bytes | bytearray | memoryview,
        proof: dict[str, Any],
        root: str,
    ) -> bool:
        """Verify an MMR inclusion proof against ``root``. Returns False on any invalid input."""
        if not isinstance(leaf_bytes, (bytes, bytearray, memoryview)):
            return False
        if not isinstance(proof, dict) or not isinstance(root, str) or not _HEX64_RE.match(root):
            return False
        leaf_index = proof.get("leaf_index")
        num_leaves = proof.get("num_leaves")
        siblings = proof.get("siblings")
        left_peaks = proof.get("left_peaks")
        right_bag = proof.get("right_bag")
        if (
            not _is_strict_int(leaf_index)
            or not _is_strict_int(num_leaves)
            or num_leaves <= 0
            or leaf_index < 0
            or leaf_index >= num_leaves
            or not isinstance(siblings, list)
            or not isinstance(left_peaks, list)
        ):
            return False
        if right_bag is not None and (not isinstance(right_bag, str) or not _HEX64_RE.match(right_bag)):
            return False

        cur = _mmr_hash_leaf(bytes(leaf_bytes))
        pos = leaf_index
        for entry in siblings:
            if not isinstance(entry, dict):
                return False
            sib_hex = entry.get("hash")
            side = entry.get("position")
            if not isinstance(sib_hex, str) or not _HEX64_RE.match(sib_hex):
                return False
            expected_side = "right" if (pos & 1) == 0 else "left"
            if side != expected_side:
                return False
            sib_bytes = bytes.fromhex(sib_hex)
            if side == "left":
                cur = _mmr_hash_node(sib_bytes, cur)
            else:
                cur = _mmr_hash_node(cur, sib_bytes)
            pos >>= 1

        peak_h = len(siblings)
        if peak_h >= 64 or ((num_leaves >> peak_h) & 1) != 1:
            return False
        if pos != (num_leaves >> peak_h) - 1:
            return False

        expected_left = (num_leaves >> (peak_h + 1)).bit_count()
        expected_has_right = (num_leaves & ((1 << peak_h) - 1)) != 0
        if len(left_peaks) != expected_left:
            return False
        if (right_bag is not None) != expected_has_right:
            return False

        acc = cur
        if right_bag is not None:
            acc = _mmr_hash_bag(acc, bytes.fromhex(right_bag))
        for lp_hex in reversed(left_peaks):
            if not isinstance(lp_hex, str) or not _HEX64_RE.match(lp_hex):
                return False
            acc = _mmr_hash_bag(bytes.fromhex(lp_hex), acc)

        computed = _mmr_finalize_root(num_leaves, acc).hex()
        return hmac.compare_digest(computed, root.lower())


# ---------------------------------------------------------------------------
# IN014: X25519 (RFC 7748) constant-time branchless Montgomery ladder
# ---------------------------------------------------------------------------


def _cswap(swap: int, x_2: int, x_3: int) -> tuple[int, int]:
    """Branchless conditional swap (RFC 7748 §5)."""
    mask = -swap
    dummy = mask & (x_2 ^ x_3)
    return x_2 ^ dummy, x_3 ^ dummy


def _decode_x25519_scalar(k: bytes) -> int:
    buf = bytearray(k)
    buf[0] &= 248
    buf[31] &= 127
    buf[31] |= 64
    return int.from_bytes(buf, "little")


def _decode_u_coordinate(u: bytes) -> int:
    buf = bytearray(u)
    buf[31] &= 127
    return int.from_bytes(buf, "little")


def _montgomery_ladder(k: int, x_1: int) -> int:
    """Constant-time branchless RFC 7748 §5 Montgomery ladder over GF(2^255 - 19)."""
    p = _P
    a24 = _X25519_A24
    x_2 = 1
    z_2 = 0
    x_3 = x_1
    z_3 = 1
    swap = 0
    for t in range(254, -1, -1):
        k_t = (k >> t) & 1
        swap ^= k_t
        x_2, x_3 = _cswap(swap, x_2, x_3)
        z_2, z_3 = _cswap(swap, z_2, z_3)
        swap = k_t

        a = (x_2 + z_2) % p
        aa = (a * a) % p
        b = (x_2 - z_2) % p
        bb = (b * b) % p
        e = (aa - bb) % p
        c = (x_3 + z_3) % p
        d = (x_3 - z_3) % p
        da = (d * a) % p
        cb = (c * b) % p
        x_3 = ((da + cb) * (da + cb)) % p
        z_3 = (x_1 * (((da - cb) * (da - cb)) % p)) % p
        x_2 = (aa * bb) % p
        z_2 = (e * (aa + a24 * e)) % p

    x_2, x_3 = _cswap(swap, x_2, x_3)
    z_2, z_3 = _cswap(swap, z_2, z_3)
    return (x_2 * pow(z_2, p - 2, p)) % p


def x25519_scalarmult(scalar: bytes, u_coordinate: bytes) -> bytes:
    """Compute RFC 7748 X25519(scalar, u_coordinate) returning 32 little-endian bytes."""
    if not isinstance(scalar, (bytes, bytearray, memoryview)) or len(scalar) != 32:
        raise ValueError("X25519 scalar must be 32 bytes")
    if not isinstance(u_coordinate, (bytes, bytearray, memoryview)) or len(u_coordinate) != 32:
        raise ValueError("X25519 u_coordinate must be 32 bytes")
    k = _decode_x25519_scalar(bytes(scalar))
    u = _decode_u_coordinate(bytes(u_coordinate))
    return _montgomery_ladder(k, u).to_bytes(32, "little")


def x25519_public_key(private_key: bytes) -> bytes:
    """Derive the 32-byte X25519 public key from a 32-byte private key."""
    return x25519_scalarmult(private_key, _X25519_BASEPOINT)


def x25519_keygen() -> tuple[bytes, bytes]:
    """Generate a fresh random ``(private_key_32b, public_key_32b)`` X25519 keypair."""
    sk = os.urandom(32)
    return sk, x25519_public_key(sk)


# ---------------------------------------------------------------------------
# IM015: ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381 §5.4.1.1)
# ---------------------------------------------------------------------------


def _edwards_neg(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, z, t = p
    return ((-x) % _P, y, z, (-t) % _P)


def _cofactor_mul8(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    p = ed25519._edwards_add(p, p)
    p = ed25519._edwards_add(p, p)
    return ed25519._edwards_add(p, p)


def _ecvrf_encode_to_curve_tai(pk_bytes: bytes, alpha: bytes) -> tuple[int, int, int, int]:
    """RFC 9381 §5.4.1.1 try-and-increment hash-to-curve for ECVRF-EDWARDS25519-SHA512-TAI."""
    for ctr in range(256):
        digest = hashlib.sha512(
            _ECVRF_SUITE + _ECVRF_DOM_E2C + pk_bytes + alpha + bytes([ctr]) + _ECVRF_DOM_BACK
        ).digest()
        pt = ed25519._decode_point(digest[:32])
        if pt is not None:
            h_pt = _cofactor_mul8(pt)
            if ed25519._encode_point(h_pt) != _NEUTRAL_BYTES:
                return h_pt
    raise RuntimeError("ECVRF TAI encode-to-curve failed after 256 attempts")


def _ecvrf_nonce_generation(sk_prefix: bytes, h_bytes: bytes) -> int:
    """RFC 9381 §5.4.2.2 deterministic nonce generation (from RFC 8032)."""
    k_str = hashlib.sha512(sk_prefix + h_bytes).digest()
    return int.from_bytes(k_str, "little") % _L


def _ecvrf_challenge_generation(
    y_bytes: bytes,
    h_bytes: bytes,
    gamma_bytes: bytes,
    u_bytes: bytes,
    v_bytes: bytes,
) -> int:
    """RFC 9381 §5.4.3 challenge generation returning 16-byte little-endian integer."""
    digest = hashlib.sha512(
        _ECVRF_SUITE
        + _ECVRF_DOM_CHALLENGE
        + y_bytes
        + h_bytes
        + gamma_bytes
        + u_bytes
        + v_bytes
        + _ECVRF_DOM_BACK
    ).digest()
    return int.from_bytes(digest[:_ECVRF_CLEN], "little")


def _ecvrf_decode_proof(proof: bytes) -> tuple[tuple[int, int, int, int], int, int] | None:
    if not isinstance(proof, (bytes, bytearray, memoryview)) or len(proof) != _ECVRF_PROOF_LEN:
        return None
    raw = bytes(proof)
    gamma_pt = ed25519._decode_point(raw[:32])
    if gamma_pt is None:
        return None
    c = int.from_bytes(raw[32:48], "little")
    s = int.from_bytes(raw[48:80], "little")
    if s >= _L:
        return None
    return gamma_pt, c, s


def ecvrf_prove(secret_key: bytes, alpha: bytes) -> bytes:
    """Produce an 80-byte RFC 9381 ``ECVRF-EDWARDS25519-SHA512-TAI`` proof ``pi``."""
    if not isinstance(secret_key, (bytes, bytearray, memoryview)) or len(secret_key) != 32:
        raise ValueError("ECVRF secret_key must be 32 bytes")
    if not isinstance(alpha, (bytes, bytearray, memoryview)):
        raise TypeError(f"alpha must be bytes-like, got {type(alpha).__name__}")
    sk_h = hashlib.sha512(bytes(secret_key)).digest()
    x = ed25519._clamp_scalar(sk_h[:32])
    sk_prefix = sk_h[32:]
    y_bytes = ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, x))
    h_pt = _ecvrf_encode_to_curve_tai(y_bytes, bytes(alpha))
    h_bytes = ed25519._encode_point(h_pt)
    gamma_bytes = ed25519._encode_point(ed25519._scalarmult(h_pt, x))
    k = _ecvrf_nonce_generation(sk_prefix, h_bytes)
    u_bytes = ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, k))
    v_bytes = ed25519._encode_point(ed25519._scalarmult(h_pt, k))
    c = _ecvrf_challenge_generation(y_bytes, h_bytes, gamma_bytes, u_bytes, v_bytes)
    s = (k + c * x) % _L
    return gamma_bytes + c.to_bytes(_ECVRF_CLEN, "little") + s.to_bytes(32, "little")


def ecvrf_proof_to_hash(proof: bytes) -> bytes:
    """Extract the 64-byte verifiable VRF output hash ``beta`` from an 80-byte proof."""
    decoded = _ecvrf_decode_proof(proof)
    if decoded is None:
        raise ValueError("invalid ECVRF proof (expected valid 80-byte proof)")
    gamma_pt, _c, _s = decoded
    c_gamma_bytes = ed25519._encode_point(_cofactor_mul8(gamma_pt))
    return hashlib.sha512(_ECVRF_SUITE + _ECVRF_DOM_P2H + c_gamma_bytes + _ECVRF_DOM_BACK).digest()


def ecvrf_verify(public_key: bytes, alpha: bytes, proof: bytes) -> bool:
    """Verify an 80-byte RFC 9381 ``ECVRF-EDWARDS25519-SHA512-TAI`` proof."""
    if not isinstance(public_key, (bytes, bytearray, memoryview)) or len(public_key) != 32:
        return False
    if not isinstance(alpha, (bytes, bytearray, memoryview)):
        return False
    pk_bytes = bytes(public_key)
    y_pt = ed25519._decode_point(pk_bytes)
    if y_pt is None:
        return False
    # Reject low-order public keys (RFC 9381 ECVRF_validate_key).
    if ed25519._encode_point(_cofactor_mul8(y_pt)) == _NEUTRAL_BYTES:
        return False
    decoded = _ecvrf_decode_proof(proof)
    if decoded is None:
        return False
    gamma_pt, c, s = decoded
    raw_proof = bytes(proof)
    h_pt = _ecvrf_encode_to_curve_tai(pk_bytes, bytes(alpha))
    h_bytes = ed25519._encode_point(h_pt)
    u_pt = ed25519._edwards_add(
        ed25519._scalarmult(ed25519._BASE_EXT, s),
        _edwards_neg(ed25519._scalarmult(y_pt, c)),
    )
    v_pt = ed25519._edwards_add(
        ed25519._scalarmult(h_pt, s),
        _edwards_neg(ed25519._scalarmult(gamma_pt, c)),
    )
    c_prime = _ecvrf_challenge_generation(
        pk_bytes,
        h_bytes,
        raw_proof[:32],
        ed25519._encode_point(u_pt),
        ed25519._encode_point(v_pt),
    )
    return hmac.compare_digest(c_prime.to_bytes(_ECVRF_CLEN, "little"), raw_proof[32:48])


# ---------------------------------------------------------------------------
# IN020: Shamir (t, n) threshold secret sharing over GF(2^8) (0x11B)
# ---------------------------------------------------------------------------


def _gf256_mul(a: int, b: int) -> int:
    """Branchless multiplication in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1 (0x11B)."""
    res = 0
    for _ in range(8):
        res ^= a & -(b & 1)
        hi = (a >> 7) & 1
        a = ((a << 1) ^ (0x1B & -hi)) & 0xFF
        b >>= 1
    return res


def _gf256_inv(a: int) -> int:
    """Multiplicative inverse in GF(2^8) via Fermat's little theorem (a^254)."""
    if a == 0:
        raise ZeroDivisionError("inverse of zero in GF(2^8)")
    res = 1
    base = a
    exp = 254
    for _ in range(8):
        res = _gf256_mul(res, base) if (exp & 1) else res
        base = _gf256_mul(base, base)
        exp >>= 1
    return res


def shamir_split(secret: bytes, threshold: int, num_shares: int) -> list[tuple[int, bytes]]:
    """Split ``secret`` into ``num_shares`` shares requiring ``threshold`` to reconstruct."""
    if not isinstance(secret, (bytes, bytearray, memoryview)):
        raise TypeError(f"secret must be bytes-like, got {type(secret).__name__}")
    if not _is_strict_int(threshold) or not _is_strict_int(num_shares):
        raise ValueError("threshold and num_shares must be integers")
    if threshold < 1 or threshold > num_shares or num_shares > 255:
        raise ValueError(
            f"invalid Shamir parameters: require 1 <= threshold <= num_shares <= 255, "
            f"got threshold={threshold}, num_shares={num_shares}"
        )
    sec = bytes(secret)
    out_bufs = [bytearray(len(sec)) for _ in range(num_shares)]
    for idx, byte in enumerate(sec):
        coeffs = [byte] + list(os.urandom(threshold - 1))
        for s_i in range(num_shares):
            x = s_i + 1
            acc = 0
            for c in reversed(coeffs):
                acc = _gf256_mul(acc, x) ^ c
            out_bufs[s_i][idx] = acc
    return [(s_i + 1, bytes(buf)) for s_i, buf in enumerate(out_bufs)]


def shamir_combine(shares: Sequence[tuple[int, bytes]]) -> bytes:
    """Reconstruct a secret from ``>= threshold`` ``(x, share_bytes)`` pairs over GF(2^8)."""
    if not shares:
        raise ValueError("shares must be non-empty")
    xs: list[int] = []
    ys: list[bytes] = []
    seen_x: set[int] = set()
    secret_len: int | None = None
    for item in shares:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"each share must be a (x, bytes) pair, got {item!r}")
        x, y = item
        if not _is_strict_int(x) or not (1 <= x <= 255):
            raise ValueError(f"share x-coordinate must be an int in [1, 255], got {x!r}")
        if x in seen_x:
            raise ValueError(f"duplicate share x-coordinate: {x}")
        if not isinstance(y, (bytes, bytearray, memoryview)):
            raise TypeError(f"share payload must be bytes-like, got {type(y).__name__}")
        yb = bytes(y)
        if secret_len is None:
            secret_len = len(yb)
        elif len(yb) != secret_len:
            raise ValueError(f"mismatched share lengths: expected {secret_len}, got {len(yb)}")
        seen_x.add(x)
        xs.append(x)
        ys.append(yb)

    assert secret_len is not None
    # Precompute Lagrange basis coefficients L_i(0) in GF(2^8).
    weights: list[int] = []
    for i, x_i in enumerate(xs):
        num = 1
        den = 1
        for j, x_j in enumerate(xs):
            if i == j:
                continue
            num = _gf256_mul(num, x_j)
            den = _gf256_mul(den, x_j ^ x_i)
        weights.append(_gf256_mul(num, _gf256_inv(den)))

    out = bytearray(secret_len)
    for k in range(secret_len):
        val = 0
        for y_i, w_i in zip(ys, weights):
            val ^= _gf256_mul(y_i[k], w_i)
        out[k] = val
    return bytes(out)
