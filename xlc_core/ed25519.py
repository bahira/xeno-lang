"""Pure-stdlib RFC 8032 Ed25519 signature implementation (zero dependencies)."""
from __future__ import annotations

import hashlib
import hmac
import os

_B = 256
_Q = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493


def _inv(x: int) -> int:
    return pow(x, _Q - 2, _Q)


_D = (-121665 * _inv(121666)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * _inv(_D * y * y + 1) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = (x * _I) % _Q
    if x % 2 != 0:
        x = _Q - x
    return x


_BY = (4 * _inv(5)) % _Q
_BX = _xrecover(_BY)
_BASE_EXT = (_BX, _BY, 1, (_BX * _BY) % _Q)
_NEUTRAL_EXT = (0, 1, 1, 0)


def _edwards_add(
    p: tuple[int, int, int, int],
    q: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Extended twisted Edwards point addition (RFC 8032 §5.1.4)."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _Q
    b = ((y1 + x1) * (y2 + x2)) % _Q
    c = (t1 * 2 * _D * t2) % _Q
    d = (z1 * 2 * z2) % _Q
    e = (b - a) % _Q
    f = (d - c) % _Q
    g = (d + c) % _Q
    h = (b + a) % _Q
    return ((e * f) % _Q, (g * h) % _Q, (f * g) % _Q, (e * h) % _Q)


def _cselect_point(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    bit: int,
) -> tuple[int, int, int, int]:
    """Branchless point select: returns `a` when bit == 0, `b` when bit == 1."""
    mask = -bit
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    return (
        ((x1 ^ x2) & mask) ^ x1,
        ((y1 ^ y2) & mask) ^ y1,
        ((z1 ^ z2) & mask) ^ z1,
        ((t1 ^ t2) & mask) ^ t1,
    )


def _scalarmult(
    p: tuple[int, int, int, int], e: int
) -> tuple[int, int, int, int]:
    res = _NEUTRAL_EXT
    cur = p
    k = e
    rounds = max(256, k.bit_length())
    for i in range(rounds):
        added = _edwards_add(res, cur)
        res = _cselect_point(res, added, (k >> i) & 1)
        cur = _edwards_add(cur, cur)
    return res


def _encode_point(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = _inv(z)
    xp = (x * zi) % _Q
    yp = (y * zi) % _Q
    val = yp | ((xp & 1) << 255)
    return val.to_bytes(32, "little")


def _decode_point(s: bytes) -> tuple[int, int, int, int] | None:
    if len(s) != 32:
        return None
    val = int.from_bytes(s, "little")
    y = val & ((1 << 255) - 1)
    if y >= _Q:
        return None
    x_sign = (val >> 255) & 1
    x2 = ((y * y - 1) * _inv(_D * y * y + 1)) % _Q
    if x2 == 0:
        if x_sign:
            return None
        return (0, y, 1, 0)
    x = pow(x2, (_Q + 3) // 8, _Q)
    if (x * x - x2) % _Q != 0:
        x = (x * _I) % _Q
    if (x * x - x2) % _Q != 0:
        return None
    if (x & 1) != x_sign:
        x = _Q - x
    return (x, y, 1, (x * y) % _Q)


def _clamp_scalar(digest_low32: bytes) -> int:
    a = bytearray(digest_low32)
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return int.from_bytes(a, "little")


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def keygen() -> tuple[bytes, bytes]:
    """Generate a fresh random (private_seed_32b, public_key_32b) Ed25519 keypair."""
    seed = os.urandom(32)
    return seed, public_key_from_seed(seed)


def public_key_from_seed(seed: bytes) -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte private seed."""
    if len(seed) != 32:
        raise ValueError(f"Ed25519 seed must be 32 bytes, got {len(seed)}")
    h = _sha512(seed)
    a = _clamp_scalar(h[:32])
    return _encode_point(_scalarmult(_BASE_EXT, a))


def sign(seed: bytes, message: bytes) -> bytes:
    """Sign `message` with a 32-byte Ed25519 private seed, returning 64-byte signature."""
    if len(seed) != 32:
        raise ValueError(f"Ed25519 seed must be 32 bytes, got {len(seed)}")
    h = _sha512(seed)
    a = _clamp_scalar(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalarmult(_BASE_EXT, a))
    r = int.from_bytes(_sha512(prefix + message), "little") % _L
    r_bytes = _encode_point(_scalarmult(_BASE_EXT, r))
    k = int.from_bytes(_sha512(r_bytes + pub + message), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature. Returns False on any malformed or invalid input."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _decode_point(public_key)
    r_bytes = signature[:32]
    r_pt = _decode_point(r_bytes)
    if a_pt is None or r_pt is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(_sha512(r_bytes + public_key + message), "little") % _L
    lhs = _scalarmult(_BASE_EXT, s)
    rhs = _edwards_add(r_pt, _scalarmult(a_pt, k))
    return hmac.compare_digest(_encode_point(lhs), _encode_point(rhs))
