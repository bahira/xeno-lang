# SPDX-License-Identifier: MIT
"""Tests for xlc_core.crypto_ext (IM018/IM016/IN014/IM015/IN020) and certs N073/M077."""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core import certs, crypto_ext, ed25519

_RFC7748_ALICE_PRIV = bytes.fromhex(
    "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
)
_RFC7748_ALICE_PUB = bytes.fromhex(
    "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
)
_RFC7748_BOB_PRIV = bytes.fromhex(
    "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb"
)
_RFC7748_BOB_PUB = bytes.fromhex(
    "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
)
_RFC7748_SHARED = bytes.fromhex(
    "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
)

_SEED_1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
_SEED_2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
_ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")


def _base_cert(name: str = "relu_approx") -> dict:
    raw = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": name,
        "domain": [-1.0, 1.0],
        "degree": 2,
        "poly_f64": [0.1, 0.5, 0.4],
        "sup_bound": 0.05,
    }
    raw["sha256"] = certs._canonical_sha256(raw)
    return raw


# ---------------------------------------------------------------------------
# IM018: FiatShamirTranscript
# ---------------------------------------------------------------------------


def test_fiat_shamir_determinism_domain_and_framing() -> None:
    t1 = crypto_ext.FiatShamirTranscript(b"domain-A")
    t2 = crypto_ext.FiatShamirTranscript(b"domain-A")
    t3 = crypto_ext.FiatShamirTranscript(b"domain-B")

    t1.append("msg", b"hello")
    t2.append("msg", b"hello")
    t3.append("msg", b"hello")

    assert t1.challenge_bytes("c", 48) == t2.challenge_bytes("c", 48)
    assert t1.challenge_bytes("c", 48) != t3.challenge_bytes("c", 48)

    # Ratcheting: sequential identical challenge labels yield distinct outputs.
    c_a = t1.challenge_bytes("r", 32)
    c_b = t1.challenge_bytes("r", 32)
    assert c_a != c_b
    assert len(c_a) == 32
    assert t1.challenge_bytes("zero", 0) == b""

    # Length-prefixed framing prevents boundary collision ("a"+"bc" vs "ab"+"c").
    f1 = crypto_ext.FiatShamirTranscript(b"frame")
    f2 = crypto_ext.FiatShamirTranscript(b"frame")
    f1.append("a", b"bc")
    f2.append("ab", b"c")
    assert f1.challenge_bytes("x", 32) != f2.challenge_bytes("x", 32)

    # Length binding: requesting 16 bytes is not a prefix of requesting 32 bytes.
    l1 = crypto_ext.FiatShamirTranscript(b"len")
    l2 = crypto_ext.FiatShamirTranscript(b"len")
    assert l1.challenge_bytes("k", 16) != l2.challenge_bytes("k", 32)[:16]


def test_fiat_shamir_challenge_m61_range_and_validation() -> None:
    t = crypto_ext.FiatShamirTranscript("xl-m61-test")
    t.append("root", b"\x01\x02\x03")
    seen: set[int] = set()
    for i in range(64):
        val = t.challenge_m61(f"trial-{i}")
        assert 1 <= val <= crypto_ext.MERSENNE61_PRIME - 1
        seen.add(val)
    assert len(seen) == 64

    with pytest.raises(ValueError):
        t.challenge_bytes("bad", -1)
    with pytest.raises(ValueError):
        t.challenge_bytes("bad", True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        t.append("bad", "not-bytes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# IM016: MerkleMountainRange
# ---------------------------------------------------------------------------


def test_mmr_basic_and_non_power_of_two() -> None:
    mmr = crypto_ext.MerkleMountainRange()
    empty_root = mmr.root()
    assert len(empty_root) == 64

    with pytest.raises(IndexError):
        mmr.prove(0)

    for size in (1, 2, 3, 5, 7, 8, 13, 31, 32, 33):
        m = crypto_ext.MerkleMountainRange()
        leaves = [f"leaf-{size}-{i}".encode("utf-8") for i in range(size)]
        for i, leaf in enumerate(leaves):
            assert m.append(leaf) == i
        assert len(m) == size
        assert m.size == size
        r = m.root()
        assert r != empty_root
        for i in (0, size // 2, size - 1):
            proof = m.prove(i)
            assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i], proof, r) is True
            assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i] + b"x", proof, r) is False
            bad_root = r[:-1] + ("0" if r[-1] != "0" else "1")
            assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i], proof, bad_root) is False

            # Tamper sibling hash
            if proof["siblings"]:
                bad_p = copy.deepcopy(proof)
                h = bad_p["siblings"][0]["hash"]
                bad_p["siblings"][0]["hash"] = h[:-1] + ("0" if h[-1] != "0" else "1")
                assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i], bad_p, r) is False

                # Tamper sibling side
                bad_side = copy.deepcopy(proof)
                bad_side["siblings"][0]["position"] = (
                    "left" if bad_side["siblings"][0]["position"] == "right" else "right"
                )
                assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i], bad_side, r) is False

            # Tamper leaf_index (when more than 1 leaf)
            if size > 1:
                bad_idx = copy.deepcopy(proof)
                bad_idx["leaf_index"] = (i + 1) % size
                assert crypto_ext.MerkleMountainRange.verify_proof(leaves[i], bad_idx, r) is False


def test_mmr_n1024_proof_size_at_most_11() -> None:
    n = 1024
    mmr = crypto_ext.MerkleMountainRange()
    leaves = [f"rec-{i:04d}".encode("ascii") for i in range(n)]
    for i, leaf in enumerate(leaves):
        assert mmr.append(leaf) == i
    r = mmr.root()

    for idx in (0, 1, 255, 512, 777, 1023):
        proof = mmr.prove(idx)
        total_hashes = (
            len(proof["siblings"])
            + len(proof["left_peaks"])
            + (1 if proof["right_bag"] is not None else 0)
        )
        assert total_hashes == 10
        assert total_hashes <= 11
        assert crypto_ext.MerkleMountainRange.verify_proof(leaves[idx], proof, r) is True

    # Malformed inputs return False instead of crashing
    assert crypto_ext.MerkleMountainRange.verify_proof(b"x", {}, r) is False
    assert crypto_ext.MerkleMountainRange.verify_proof(b"x", proof, "not-hex") is False
    assert crypto_ext.MerkleMountainRange.verify_proof("not-bytes", proof, r) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# IN014: X25519 (RFC 7748) & AST constant-time check
# ---------------------------------------------------------------------------


def test_x25519_rfc7748_sec61_kats_and_keygen() -> None:
    assert crypto_ext.x25519_public_key(_RFC7748_ALICE_PRIV) == _RFC7748_ALICE_PUB
    assert crypto_ext.x25519_public_key(_RFC7748_BOB_PRIV) == _RFC7748_BOB_PUB
    shared_ab = crypto_ext.x25519_scalarmult(_RFC7748_ALICE_PRIV, _RFC7748_BOB_PUB)
    shared_ba = crypto_ext.x25519_scalarmult(_RFC7748_BOB_PRIV, _RFC7748_ALICE_PUB)
    assert shared_ab == _RFC7748_SHARED
    assert shared_ba == _RFC7748_SHARED

    # RFC 7748 §5.2 scalar multiplication test vectors (incl. non-canonical high bit)
    assert crypto_ext.x25519_scalarmult(
        bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
        bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"),
    ) == bytes.fromhex("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552")
    assert crypto_ext.x25519_scalarmult(
        bytes.fromhex("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d"),
        bytes.fromhex("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493"),
    ) == bytes.fromhex("95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957")

    # Fresh keygen roundtrip
    sk1, pk1 = crypto_ext.x25519_keygen()
    sk2, pk2 = crypto_ext.x25519_keygen()
    assert len(sk1) == 32 and len(pk1) == 32
    assert crypto_ext.x25519_scalarmult(sk1, pk2) == crypto_ext.x25519_scalarmult(sk2, pk1)

    # Low-order point u=0 yields all-zero 32 bytes
    assert crypto_ext.x25519_scalarmult(_RFC7748_ALICE_PRIV, bytes(32)) == bytes(32)

    with pytest.raises(ValueError):
        crypto_ext.x25519_scalarmult(b"short", _RFC7748_ALICE_PUB)
    with pytest.raises(ValueError):
        crypto_ext.x25519_scalarmult(_RFC7748_ALICE_PRIV, b"short")


def test_x25519_branchless_ast() -> None:
    for fn in (crypto_ext._cswap, crypto_ext._montgomery_ladder):
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        if_nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp))]
        assert if_nodes == [], f"{fn.__name__} must have zero ast.If/IfExp nodes, found {len(if_nodes)}"


# ---------------------------------------------------------------------------
# IM015: ECVRF-EDWARDS25519-SHA512-TAI (RFC 9381 §5.4.1.1)
# ---------------------------------------------------------------------------


def test_ecvrf_prove_verify_hash_and_tamper() -> None:
    pk1 = ed25519.public_key_from_seed(_SEED_1)
    pk2 = ed25519.public_key_from_seed(_SEED_2)
    alpha = b"xl-vrf-beacon-epoch-42"

    proof = crypto_ext.ecvrf_prove(_SEED_1, alpha)
    assert len(proof) == 80
    # Deterministic proof generation (RFC 9381 §5.4.2.2)
    assert crypto_ext.ecvrf_prove(_SEED_1, alpha) == proof

    assert crypto_ext.ecvrf_verify(pk1, alpha, proof) is True
    assert crypto_ext.ecvrf_verify(pk1, alpha + b"\x00", proof) is False
    assert crypto_ext.ecvrf_verify(pk2, alpha, proof) is False

    beta = crypto_ext.ecvrf_proof_to_hash(proof)
    assert len(beta) == 64
    assert beta == hashlib.sha512(
        b"\x03\x03"
        + ed25519._encode_point(crypto_ext._cofactor_mul8(ed25519._decode_point(proof[:32])))
        + b"\x00"
    ).digest()

    # Different input produces distinct proof and output hash
    proof_other = crypto_ext.ecvrf_prove(_SEED_1, b"xl-vrf-beacon-epoch-43")
    assert crypto_ext.ecvrf_proof_to_hash(proof_other) != beta

    # Every single bit flip across all 80 proof bytes MUST fail verification.
    for byte_idx in range(len(proof)):
        for bit_mask in (0x01, 0x80):
            tampered = bytearray(proof)
            tampered[byte_idx] ^= bit_mask
            assert crypto_ext.ecvrf_verify(pk1, alpha, bytes(tampered)) is False

    # Reject low-order public key (neutral point) and wrong lengths
    assert crypto_ext.ecvrf_verify(ed25519._encode_point(ed25519._NEUTRAL_EXT), alpha, proof) is False
    assert crypto_ext.ecvrf_verify(b"\x00" * 31, alpha, proof) is False
    assert crypto_ext.ecvrf_verify(pk1, alpha, proof[:-1]) is False
    with pytest.raises(ValueError):
        crypto_ext.ecvrf_proof_to_hash(b"\x00" * 10)
    with pytest.raises(ValueError):
        crypto_ext.ecvrf_prove(b"\x00" * 16, alpha)


# ---------------------------------------------------------------------------
# IN020: Shamir (t, n) threshold secret sharing over GF(2^8) (0x11B)
# ---------------------------------------------------------------------------


def test_gf256_field_axioms() -> None:
    # Irreducible polynomial x^8 + x^4 + x^3 + x + 1 (0x11B) => 0x02^8 == 0x1B
    x = 1
    for _ in range(8):
        x = crypto_ext._gf256_mul(x, 0x02)
    assert x == 0x1B

    for a in range(1, 256):
        inv = crypto_ext._gf256_inv(a)
        assert crypto_ext._gf256_mul(a, inv) == 1


def test_shamir_split_combine_roundtrip_and_threshold() -> None:
    # 32-byte Ed25519 seed with (3, 5)
    shares = crypto_ext.shamir_split(_SEED_1, 3, 5)
    assert len(shares) == 5
    assert crypto_ext.shamir_combine(shares[:3]) == _SEED_1
    assert crypto_ext.shamir_combine([shares[0], shares[2], shares[4]]) == _SEED_1
    assert crypto_ext.shamir_combine(shares[1:]) == _SEED_1  # > threshold also works
    assert crypto_ext.shamir_combine(shares[:2]) != _SEED_1  # < threshold fails to recover

    # Edge cases: empty secret, single-byte secret, (1, 3), (5, 5)
    assert crypto_ext.shamir_combine(crypto_ext.shamir_split(b"", 2, 4)[:2]) == b""
    assert crypto_ext.shamir_combine(crypto_ext.shamir_split(b"\xa5", 1, 3)[:1]) == b"\xa5"
    full = crypto_ext.shamir_split(b"secret-payload-xyz", 5, 5)
    assert crypto_ext.shamir_combine(full) == b"secret-payload-xyz"

    # Validation errors
    with pytest.raises(ValueError):
        crypto_ext.shamir_split(_SEED_1, 0, 3)
    with pytest.raises(ValueError):
        crypto_ext.shamir_split(_SEED_1, 4, 3)
    with pytest.raises(ValueError):
        crypto_ext.shamir_split(_SEED_1, 2, 256)
    with pytest.raises(ValueError):
        crypto_ext.shamir_combine([])
    with pytest.raises(ValueError):
        crypto_ext.shamir_combine([shares[0], shares[0]])
    with pytest.raises(ValueError):
        crypto_ext.shamir_combine([(0, shares[0][1]), shares[1]])
    with pytest.raises(ValueError):
        crypto_ext.shamir_combine([(1, b"ab"), (2, b"abc")])


# ---------------------------------------------------------------------------
# N073: PEM (RFC 8410) & OpenSSH Ed25519 pubkey import/export
# ---------------------------------------------------------------------------


def test_certs_pem_and_openssh_roundtrip(tmp_path: Path) -> None:
    pub_hex = ed25519.public_key_from_seed(_SEED_1).hex()

    pem = certs.export_pubkey_pem(pub_hex)
    assert pem.startswith("-----BEGIN PUBLIC KEY-----\n")
    assert pem.strip().endswith("-----END PUBLIC KEY-----")
    b64_line = pem.splitlines()[1]
    assert base64.b64decode(b64_line) == _ED25519_SPKI_PREFIX + bytes.fromhex(pub_hex)
    assert certs.parse_pubkey_any(pem) == pub_hex
    assert certs._parse_pubkey_hex(pem, ValueError) == pub_hex

    openssh = certs.export_pubkey_openssh(pub_hex, comment="ci-signer@xeno")
    assert openssh.startswith("ssh-ed25519 ")
    assert openssh.endswith(" ci-signer@xeno")
    assert certs.parse_pubkey_any(openssh) == pub_hex
    assert certs._parse_pubkey_hex(openssh, ValueError) == pub_hex

    # File-based loading (PEM, OpenSSH, JSON wrapping PEM)
    pem_file = tmp_path / "key.pem"
    pem_file.write_text(pem, encoding="utf-8")
    ssh_file = tmp_path / "key.pub"
    ssh_file.write_text(openssh, encoding="utf-8")
    json_file = tmp_path / "key.json"
    json_file.write_text(json.dumps({"public_key": pem}), encoding="utf-8")
    assert certs.parse_pubkey_any(str(pem_file)) == pub_hex
    assert certs.parse_pubkey_any(str(ssh_file)) == pub_hex
    assert certs.parse_pubkey_any(str(json_file)) == pub_hex

    # Pinning verify_cert_payload with PEM and OpenSSH expected_pubkey
    signed = certs.sign_cert_payload(_base_cert(), _SEED_1.hex())
    assert certs.verify_cert_payload(signed, expected_pubkey=pem, require_signature=True)["sha256"] == signed["sha256"]
    assert certs.verify_cert_payload(signed, expected_pubkey=openssh, require_signature=True)["sha256"] == signed["sha256"]

    # Reject corrupted SPKI prefix / wrong OpenSSH algorithm / newline comment
    bad_der = bytes.fromhex("302a300506032b6571032100") + bytes.fromhex(pub_hex)
    bad_pem = f"-----BEGIN PUBLIC KEY-----\n{base64.b64encode(bad_der).decode()}\n-----END PUBLIC KEY-----\n"
    with pytest.raises(ValueError):
        certs.parse_pubkey_any(bad_pem)
    with pytest.raises(ValueError):
        certs.export_pubkey_openssh(pub_hex, comment="bad\ncomment")
    with pytest.raises(ValueError):
        certs.parse_pubkey_any("ssh-ed25519 not!valid!b64")


# ---------------------------------------------------------------------------
# M077: Key-rotation metadata validation (backwards-compatible)
# ---------------------------------------------------------------------------


def test_certs_key_rotation_expiry_and_revocation() -> None:
    seed_hex = _SEED_1.hex()
    # Backwards-compatible: omitted rotation fields produce identical schema keys.
    legacy = certs.sign_cert_payload(_base_cert(), seed_hex)
    assert "key_id" not in legacy
    assert "issued_at" not in legacy
    assert "expires_at" not in legacy
    assert certs.verify_cert_payload(legacy, revoked_key_ids={"k-old"})["sha256"] == legacy["sha256"]

    # Signed cert with key_id + ISO-8601 window
    rotated = certs.sign_cert_payload(
        _base_cert(),
        seed_hex,
        key_id="xl-rot-2027-01",
        issued_at="2027-01-01T00:00:00Z",
        expires_at="2028-01-01T00:00:00Z",
        now="2027-06-01T00:00:00Z",
    )
    assert rotated["key_id"] == "xl-rot-2027-01"
    v = certs.verify_cert_payload(
        rotated,
        require_signature=True,
        revoked_key_ids={"xl-rot-2026-01"},
        now="2027-06-01T00:00:00Z",
    )
    assert v["key_id"] == "xl-rot-2027-01"

    # Expired cert rejected
    with pytest.raises(ValueError, match="expired"):
        certs.verify_cert_payload(rotated, now="2028-01-01T00:00:00Z")

    # Not-yet-valid cert rejected
    with pytest.raises(ValueError, match="not yet valid"):
        certs.verify_cert_payload(rotated, now="2026-12-31T23:59:59Z")

    # Revoked key_id rejected
    with pytest.raises(ValueError, match="revoked"):
        certs.verify_cert_payload(
            rotated,
            revoked_key_ids={"xl-rot-2027-01"},
            now="2027-06-01T00:00:00Z",
        )

    # Tampering key_id breaks canonical SHA-256 / signature
    tampered = dict(rotated)
    tampered["key_id"] = "xl-rot-2099-99"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        certs.verify_cert_payload(tampered, now="2027-06-01T00:00:00Z")

    # Inverted issued_at / expires_at window rejected
    with pytest.raises(ValueError, match="must be after"):
        certs.sign_cert_payload(
            _base_cert(),
            seed_hex,
            key_id="bad-win",
            issued_at=2000,
            expires_at=1000,
            now=1500,
        )

    # Invalid key_id rejected
    with pytest.raises(ValueError, match="key_id"):
        certs.sign_cert_payload(_base_cert(), seed_hex, key_id="bad key\nid")

    # Unix numeric timestamps work too
    num_cert = certs.sign_cert_payload(
        _base_cert(),
        seed_hex,
        key_id="k-num-1",
        issued_at=1700000000,
        expires_at=1800000000,
        now=1750000000,
    )
    assert certs.verify_cert_payload(num_cert, now=1750000000)["key_id"] == "k-num-1"
    with pytest.raises(ValueError, match="expired"):
        certs.verify_cert_payload(num_cert, now=1800000001)


# ---------------------------------------------------------------------------
# Zero-NumPy guard
# ---------------------------------------------------------------------------


def test_no_numpy_import() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['numpy'] = None; "
            "import xlc_core.crypto_ext, xlc_core.certs; "
            "print('NO_NUMPY_OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "NO_NUMPY_OK"
