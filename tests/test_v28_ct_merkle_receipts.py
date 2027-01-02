# SPDX-License-Identifier: MIT
"""Tests for constant-time Ed25519, Merkle receipt chains, and linear-inequality QUBO."""
from __future__ import annotations

import ast
import copy
import inspect
import itertools
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core import ed25519
from xlc_core.verticals import (
    compile_linear_inequality_qubo,
    optimize_placement,
    optimize_portfolio,
    optimize_scheduling,
    plan_se3_receipt,
    receipt_sha256,
    score_verifiable_edge,
    verify_receipt,
    verify_receipt_chain,
)

_SEED_1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
_SEED_2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
_SEED_3 = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
_SEED_1_HEX = _SEED_1.hex()
_SEED_2_HEX = _SEED_2.hex()
_ZERO_HEX = "0" * 64


def _flip_last_hex(s: str) -> str:
    return s[:-1] + ("0" if s[-1].lower() != "0" else "1")


def _sample_assets() -> list[dict[str, Any]]:
    return [
        {"id": "A0", "expected_return": 10.0, "sector": "tech"},
        {"id": "A1", "expected_return": 8.0, "sector": "tech"},
        {"id": "A2", "expected_return": 7.0, "sector": "fin"},
        {"id": "A3", "expected_return": 6.0, "sector": "health"},
    ]


def _sample_jobs() -> list[dict[str, Any]]:
    return [
        {"id": "J0", "priority": 12.0},
        {"id": "J1", "priority": 9.0},
        {"id": "J2", "priority": 7.0},
    ]


def _sample_shifts() -> list[dict[str, Any]]:
    return [
        {"id": "S0", "coverage_score": 15.0},
        {"id": "S1", "coverage_score": 11.0},
        {"id": "S2", "coverage_score": 9.0},
        {"id": "S3", "coverage_score": 6.0},
    ]


# ---------------------------------------------------------------------------
# 1. Constant-time Ed25519
# ---------------------------------------------------------------------------


def test_ed25519_rfc8032_kats_and_edge_cases() -> None:
    vectors = [
        (
            _SEED_1,
            b"",
            bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
            bytes.fromhex(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
            ),
        ),
        (
            _SEED_2,
            b"\x72",
            bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
            bytes.fromhex(
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
            ),
        ),
        (
            _SEED_3,
            b"\xaf\x82",
            bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
            bytes.fromhex(
                "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
            ),
        ),
    ]
    for seed, msg, expected_pub, expected_sig in vectors:
        assert ed25519.public_key_from_seed(seed) == expected_pub
        sig = ed25519.sign(seed, msg)
        assert sig == expected_sig
        assert ed25519.verify(expected_pub, msg, sig) is True
        assert ed25519.verify(expected_pub, msg + b"\x00", sig) is False
        bad_sig = sig[:-1] + bytes([sig[-1] ^ 0x01])
        assert ed25519.verify(expected_pub, msg, bad_sig) is False
        assert ed25519.verify(bytes(32), msg, sig) is False

    # Reject non-canonical s >= _L
    pub1 = ed25519.public_key_from_seed(_SEED_1)
    sig1 = ed25519.sign(_SEED_1, b"")
    s_plus_l = int.from_bytes(sig1[32:], "little") + ed25519._L
    if s_plus_l < (1 << 256):
        non_canon = sig1[:32] + s_plus_l.to_bytes(32, "little")
        assert ed25519.verify(pub1, b"", non_canon) is False


def test_ed25519_cselect_scalarmult_no_branch_and_no_mod_l() -> None:
    a = (123, 456, 789, 101112)
    b = (ed25519._Q - 1, 2, 3, ed25519._Q - 42)
    assert ed25519._cselect_point(a, b, 0) == a
    assert ed25519._cselect_point(a, b, 1) == b

    # Base point edge scalars
    enc_n = ed25519._encode_point(ed25519._NEUTRAL_EXT)
    enc_b = ed25519._encode_point(ed25519._BASE_EXT)
    assert ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, 0)) == enc_n
    assert ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, 1)) == enc_b
    assert ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, ed25519._L)) == enc_n
    assert ed25519._encode_point(ed25519._scalarmult(ed25519._BASE_EXT, ed25519._L + 1)) == enc_b

    # Order-2 point (0, -1, 1, 0): _L is odd so _L * P == P.
    # If _scalarmult erroneously reduced e mod _L, _L * P would be neutral instead.
    p2 = (0, ed25519._Q - 1, 1, 0)
    assert ed25519._encode_point(ed25519._scalarmult(p2, ed25519._L)) == ed25519._encode_point(p2)
    assert ed25519._encode_point(ed25519._scalarmult(p2, 2)) == enc_n

    # AST audit: zero ast.If / ast.IfExp in _scalarmult and _cselect_point
    for fn in (ed25519._scalarmult, ed25519._cselect_point):
        tree = ast.parse(inspect.getsource(fn))
        ifs = [node for node in ast.walk(tree) if isinstance(node, (ast.If, ast.IfExp))]
        assert ifs == [], f"Unexpected conditional branch in {fn.__name__}: {ifs}"

    # AST audit: verify() calls hmac.compare_digest
    verify_tree = ast.parse(inspect.getsource(ed25519.verify))
    calls = [
        node
        for node in ast.walk(verify_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "compare_digest"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "hmac"
    ]
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 2. Merkle receipt chains & backwards compatibility
# ---------------------------------------------------------------------------


def test_backwards_compat_omits_chain_key_for_all_emitters() -> None:
    emitters = [
        optimize_portfolio(_sample_assets(), target_k=2, sign_seed_hex=_SEED_1_HEX),
        optimize_placement(_sample_jobs(), target_k=2, sign_seed_hex=_SEED_1_HEX),
        optimize_scheduling(_sample_shifts(), target_k=2, sign_seed_hex=_SEED_1_HEX),
        score_verifiable_edge(sign_seed_hex=_SEED_1_HEX),
        plan_se3_receipt(scenario="quadruped_gait", horizon=8, sign_seed_hex=_SEED_1_HEX),
    ]
    for rec in emitters:
        assert "chain" not in rec
        ver = verify_receipt(rec)
        assert ver["ok"] is True
        assert ver["signature_ok"] is True


def test_three_step_cross_vertical_merkle_chain_and_all_tamper_modes() -> None:
    assets = _sample_assets()
    shifts = _sample_shifts()

    # Genesis with prev_receipt_sha256=None, chain_index=0
    r0 = optimize_portfolio(
        assets,
        target_k=2,
        max_per_sector=1,
        sign_seed_hex=_SEED_1_HEX,
        chain_index=0,
    )
    assert r0["chain"] == {"index": 0, "prev_receipt_sha256": None}
    h0 = receipt_sha256(r0)
    assert len(h0) == 64

    r1 = optimize_scheduling(
        shifts,
        target_k=2,
        conflict_pairs=[(0, 1)],
        sign_seed_hex=_SEED_1_HEX,
        prev_receipt_sha256=h0,
        chain_index=1,
    )
    assert r1["chain"] == {"index": 1, "prev_receipt_sha256": h0}
    h1 = receipt_sha256(r1)

    r2 = plan_se3_receipt(
        scenario="quadruped_gait",
        horizon=8,
        sign_seed_hex=_SEED_1_HEX,
        prev_receipt_sha256=h1,
        chain_index=2,
    )
    assert r2["chain"] == {"index": 2, "prev_receipt_sha256": h1}
    h2 = receipt_sha256(r2)

    res = verify_receipt_chain([r0, r1, r2])
    assert res["ok"] is True
    assert res["length"] == 3
    assert res["chain_head_sha256"] == h2
    assert res["errors"] == []
    assert all(item["ok"] is True for item in res["results"])

    # Genesis with prev_receipt_sha256="0"*64 and omitted chain_index (defaults to 0)
    r0_zero = optimize_portfolio(
        assets,
        target_k=2,
        sign_seed_hex=_SEED_1_HEX,
        prev_receipt_sha256=_ZERO_HEX,
    )
    assert r0_zero["chain"] == {"index": 0, "prev_receipt_sha256": _ZERO_HEX}
    r1_place = optimize_placement(
        _sample_jobs(),
        target_k=2,
        sign_seed_hex=_SEED_1_HEX,
        prev_receipt_sha256=receipt_sha256(r0_zero),
        chain_index=1,
    )
    r2_edge = score_verifiable_edge(
        sign_seed_hex=_SEED_1_HEX,
        prev_receipt_sha256=receipt_sha256(r1_place),
        chain_index=2,
    )
    res_alt = verify_receipt_chain([r0_zero, r1_place, r2_edge])
    assert res_alt["ok"] is True
    assert res_alt["length"] == 3
    assert res_alt["chain_head_sha256"] == receipt_sha256(r2_edge)

    # Tamper payload in r0
    r0_tamper = copy.deepcopy(r0)
    r0_tamper["audit"]["gross_return"] += 1.0
    ver_t = verify_receipt_chain([r0_tamper, r1, r2])
    assert ver_t["ok"] is False
    assert ver_t["chain_head_sha256"] is None
    assert any("receipt[0] failed verification" in e for e in ver_t["errors"])
    assert any("prev_receipt_sha256 mismatch" in e for e in ver_t["errors"])

    # Tamper r0 signature only (payload digest still matches, full receipt hash changes)
    r0_badsig = copy.deepcopy(r0)
    r0_badsig["signature"]["signature_hex"] = _flip_last_hex(r0_badsig["signature"]["signature_hex"])
    ver_bs = verify_receipt_chain([r0_badsig, r1, r2])
    assert ver_bs["ok"] is False
    assert any("receipt[0] failed verification" in e for e in ver_bs["errors"])
    assert any("prev_receipt_sha256 mismatch" in e for e in ver_bs["errors"])

    # Tamper r1 chain link directly
    r1_badlink = copy.deepcopy(r1)
    r1_badlink["chain"]["prev_receipt_sha256"] = _flip_last_hex(h0)
    ver_bl = verify_receipt_chain([r0, r1_badlink, r2])
    assert ver_bl["ok"] is False
    assert any("receipt[1] failed verification" in e for e in ver_bl["errors"])

    # Swap order
    assert verify_receipt_chain([r0, r2, r1])["ok"] is False
    assert verify_receipt_chain([r1, r0])["ok"] is False

    # Delete middle link
    ver_del = verify_receipt_chain([r0, r2])
    assert ver_del["ok"] is False
    assert any("chain.index=2 != expected 1" in e for e in ver_del["errors"])
    assert any("prev_receipt_sha256 mismatch" in e for e in ver_del["errors"])

    # Forge valid re-signed r0 with a different key/input -> breaks r1 link
    r0_forged = optimize_portfolio(
        assets,
        target_k=2,
        max_per_sector=1,
        sign_seed_hex=_SEED_2_HEX,
        chain_index=0,
    )
    assert verify_receipt(r0_forged)["ok"] is True
    ver_f0 = verify_receipt_chain([r0_forged, r1, r2])
    assert ver_f0["ok"] is False
    assert any("receipt[1].chain.prev_receipt_sha256 mismatch" in e for e in ver_f0["errors"])

    # Forge valid re-signed r1 with wrong prev hash
    r1_forged = optimize_scheduling(
        shifts,
        target_k=2,
        conflict_pairs=[(0, 1)],
        sign_seed_hex=_SEED_2_HEX,
        prev_receipt_sha256=_flip_last_hex(h0),
        chain_index=1,
    )
    assert verify_receipt(r1_forged)["ok"] is True
    assert verify_receipt_chain([r0, r1_forged, r2])["ok"] is False

    # Empty sequence & invalid inputs
    ver_empty = verify_receipt_chain([])
    assert ver_empty["ok"] is False
    assert ver_empty["length"] == 0
    assert ver_empty["chain_head_sha256"] is None
    assert len(ver_empty["errors"]) >= 1
    assert verify_receipt_chain("not-a-chain")["ok"] is False  # type: ignore[arg-type]

    # Unchained receipt at genesis and bad genesis prev hash
    r0_unchained = optimize_portfolio(assets, target_k=2)
    assert verify_receipt_chain([r0_unchained])["ok"] is False
    r0_bad_gen = optimize_portfolio(
        assets, target_k=2, prev_receipt_sha256="a" * 64, chain_index=0
    )
    assert verify_receipt_chain([r0_bad_gen])["ok"] is False
    r0_bad_idx = optimize_portfolio(assets, target_k=2, chain_index=1)
    assert verify_receipt_chain([r0_bad_idx])["ok"] is False

    # Emitter chain input validation
    with pytest.raises(ValueError):
        optimize_portfolio(assets, chain_index=-1)
    with pytest.raises(ValueError):
        optimize_portfolio(assets, chain_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        plan_se3_receipt(horizon=8, prev_receipt_sha256="deadbeef")


# ---------------------------------------------------------------------------
# 3. Generalized linear inequality QUBO compiler
# ---------------------------------------------------------------------------


def _eval_qubo(q: list[list[float]], offset: float, z: tuple[int, ...]) -> float:
    total = offset
    n = len(z)
    for i in range(n):
        if z[i]:
            row = q[i]
            for j in range(n):
                if z[j]:
                    total += row[j]
    return total


@pytest.mark.parametrize(
    "coeffs,rhs,penalty",
    [
        ([3, -2, 1, 0], 2, 10.0),
        ([-3, -1, 2, 4], 0, 7.5),
        ([-4, -2, 3], -1, 5.0),
        ([3, -2, 0], -2, 12.0),  # tight slack_max == 0
        ([1, 2, 3], 3, 4.0),
        ([-2, -1], -1, 3.0),
    ],
)
def test_compile_linear_inequality_qubo_exhaustive_brute_force(
    coeffs: list[int], rhs: int, penalty: float
) -> None:
    compiled = compile_linear_inequality_qubo(coeffs, rhs, penalty=penalty)
    q = compiled["Q"]
    offset = compiled["const_offset"]
    n_dec = compiled["n_decision"]
    n_slk = compiled["n_slack"]
    sw = compiled["slack_weights"]
    smax = compiled["slack_max"]

    expected_smax = rhs - sum(c for c in coeffs if c < 0)
    assert n_dec == len(coeffs)
    assert n_slk == len(sw)
    assert smax == expected_smax
    assert sum(sw) == smax
    assert len(q) == n_dec + n_slk
    assert all(len(row) == n_dec + n_slk for row in q)
    # Symmetry check
    for i in range(len(q)):
        for j in range(len(q)):
            assert q[i][j] == q[j][i]

    all_c = coeffs + sw
    for x in itertools.product((0, 1), repeat=n_dec):
        lhs = sum(c * xi for c, xi in zip(coeffs, x))
        best_e = math.inf
        for s in itertools.product((0, 1), repeat=n_slk):
            z = x + s
            energy = _eval_qubo(q, offset, z)
            residual = sum(c * zi for c, zi in zip(all_c, z)) - rhs
            expected_e = penalty * float(residual * residual)
            assert math.isclose(energy, expected_e, rel_tol=1e-12, abs_tol=1e-12)
            if energy < best_e:
                best_e = energy
        if lhs <= rhs:
            assert math.isclose(best_e, 0.0, abs_tol=1e-12)
        else:
            assert best_e >= penalty - 1e-12


def test_compile_linear_inequality_qubo_trivial_infeasible_and_validation() -> None:
    # Trivially satisfied cases
    triv1 = compile_linear_inequality_qubo([2, 3, -1], 5)
    assert triv1["n_decision"] == 3
    assert triv1["n_slack"] == 0
    assert triv1["slack_weights"] == []
    assert triv1["slack_max"] == 6
    assert triv1["const_offset"] == 0.0
    assert triv1["Q"] == [[0.0] * 3 for _ in range(3)]

    triv2 = compile_linear_inequality_qubo([-5, -2], 0)
    assert triv2["n_slack"] == 0
    assert triv2["const_offset"] == 0.0
    assert triv2["Q"] == [[0.0, 0.0], [0.0, 0.0]]

    triv_empty = compile_linear_inequality_qubo([], 0)
    assert triv_empty["Q"] == []
    assert triv_empty["n_decision"] == 0
    assert triv_empty["n_slack"] == 0
    assert triv_empty["const_offset"] == 0.0

    # Infeasible cases
    with pytest.raises(ValueError, match="infeasible"):
        compile_linear_inequality_qubo([1, 2], -1)
    with pytest.raises(ValueError, match="infeasible"):
        compile_linear_inequality_qubo([-2, 3], -3)
    with pytest.raises(ValueError, match="infeasible"):
        compile_linear_inequality_qubo([], -1)

    # Validation errors
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo([1.5], 2)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo([True], 2)
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo([1], False)
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo([1], 1, penalty=0.0)
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo([1], 1, penalty=float("nan"))
    with pytest.raises(ValueError):
        compile_linear_inequality_qubo("12", 1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Zero-NumPy guarantee
# ---------------------------------------------------------------------------


def test_no_numpy_import() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "sys.modules['numpy'] = None; "
        "import xlc_core.ed25519, xlc_core.verticals; "
        "print('NO_NUMPY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() == "NO_NUMPY_OK"
