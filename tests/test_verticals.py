# SPDX-License-Identifier: MIT
"""Tests for xlc_core.verticals (bare Python stdlib, zero NumPy)."""
from __future__ import annotations

import copy
import itertools
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from xlc_core.verticals import (
    optimize_placement,
    optimize_portfolio,
    optimize_scheduling,
    optimize_vertical,
    score_verifiable_edge,
    verify_receipt,
)

_SEED_HEX = "0123456789abcdef" * 4


def _flip_last_hex(s: str) -> str:
    last = "0" if s[-1].lower() != "0" else "1"
    return s[:-1] + last


def _brute_portfolio(
    assets: list[dict],
    target_k: int,
    risk_matrix: list[list[float]],
    conflict_pairs: list[tuple[int, int]],
    risk_weight: float = 1.0,
) -> tuple[float, list[int]]:
    n = len(assets)
    conflict_set = {(min(u, v), max(u, v)) for u, v in conflict_pairs}
    for i, a in enumerate(assets):
        for j in range(i + 1, n):
            if a.get("sector") and a.get("sector") == assets[j].get("sector"):
                conflict_set.add((i, j))

    best_obj = -math.inf
    best_sel: list[int] = []
    for combo in itertools.combinations(range(n), target_k):
        sel_set = set(combo)
        if any(u in sel_set and v in sel_set for u, v in conflict_set):
            continue
        gross = sum(assets[i]["expected_return"] for i in combo)
        risk = risk_weight * sum(risk_matrix[i][j] for i in combo for j in combo)
        net = gross - risk
        if net > best_obj:
            best_obj = net
            best_sel = list(combo)
    return best_obj, best_sel


def test_zero_third_party_imports() -> None:
    repo_root = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {repo_root!r}); "
        "import xlc_core.verticals; "
        "assert 'numpy' not in sys.modules, 'numpy imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "print('CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() == "CLEAN"


def test_portfolio_matches_brute_force_with_sector_conflicts() -> None:
    n = 8
    assets = [
        {"id": f"A{i}", "expected_return": float(r), "sector": sec}
        for i, (r, sec) in enumerate(
            [
                (10.0, "tech"),
                (9.2, "tech"),
                (8.5, "fin"),
                (7.8, "health"),
                (6.5, "fin"),
                (5.9, "energy"),
                (5.2, "util"),
                (4.7, "health"),
            ]
        )
    ]
    risk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        risk[i][i] = 0.2 * (i + 1)
        for j in range(i + 1, n):
            risk[i][j] = risk[j][i] = 0.15 if (i + j) % 2 == 0 else 0.05
    conflicts = [(0, 3), (2, 5)]

    receipt = optimize_portfolio(
        assets,
        target_k=4,
        risk_matrix=risk,
        conflict_pairs=conflicts,
        max_per_sector=1,
        risk_weight=1.0,
    )
    bf_obj, _ = _brute_portfolio(assets, 4, risk, conflicts, risk_weight=1.0)

    assert receipt["schema"] == "xl.mind.vertical.receipt.v1"
    assert receipt["domain"] == "portfolio"
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["selected_count"] == 4
    assert receipt["audit"]["conflicts_violated"] == 0
    assert receipt["audit"]["sector_conflicts_added"] == 3  # (0,1), (2,4), (3,7)
    assert math.isclose(receipt["audit"]["net_objective"], bf_obj, rel_tol=1e-9, abs_tol=1e-9)

    ver = verify_receipt(receipt)
    assert ver["ok"] is True
    assert ver["digest_ok"] is True
    assert ver["signature_ok"] is None


def test_portfolio_n14_beats_greedy_and_verifies() -> None:
    # A0 has the highest return (13.0) and conflicts with A1..A4, trapping naive greedy.
    assets = [{"id": f"A{i}", "expected_return": 13.0 if i == 0 else (12.0 - 0.4 * i)} for i in range(14)]
    conflicts = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 6), (3, 7)]
    risk = [[0.0] * 14 for _ in range(14)]
    for i in range(14):
        risk[i][i] = 0.1
        for j in range(i + 1, 14):
            risk[i][j] = risk[j][i] = 0.05 if abs(i - j) == 2 else 0.0

    receipt = optimize_portfolio(
        assets,
        target_k=5,
        risk_matrix=risk,
        conflict_pairs=conflicts,
        risk_weight=1.0,
    )
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["selected_count"] == 5
    assert receipt["audit"]["conflicts_violated"] == 0
    assert "A0" not in receipt["decision"]["selected_ids"]
    # Greedy picks A0 first, then is forced into lower-return tail items.
    assert "A0" in receipt["baseline_greedy"]["greedy_selected_ids"]
    assert receipt["audit"]["net_objective"] > receipt["baseline_greedy"]["greedy_net_objective"]
    assert verify_receipt(receipt)["ok"] is True


def test_placement_n12_beats_greedy_conflict_trap() -> None:
    # J0 traps greedy into infeasibility for target_k=4 via anti-affinity star!
    jobs = [{"id": f"J{i}", "priority": 100.0 if i == 0 else (15.0 - 0.5 * i)} for i in range(12)]
    anti_affinity = [(0, i) for i in range(1, 10)]  # picking J0 leaves only 3 jobs total (J0, J10, J11)
    cost = [[0.0] * 12 for _ in range(12)]
    for i in range(12):
        for j in range(i + 1, 12):
            cost[i][j] = cost[j][i] = 0.2 if (i % 3 == j % 3) else 0.0

    receipt = optimize_vertical(
        "placement",
        {
            "jobs": jobs,
            "target_k": 4,
            "anti_affinity_pairs": anti_affinity,
            "cost_matrix": cost,
        },
    )
    assert receipt["domain"] == "placement"
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["selected_count"] == 4
    assert receipt["baseline_greedy"]["greedy_feasible"] is False
    assert verify_receipt(receipt)["ok"] is True


def test_scheduling_n12_beats_greedy_and_verifies() -> None:
    # S0 has highest coverage (50) but conflicts with S1..S4 which each score 18.
    shifts = [{"id": f"S{i}", "coverage_score": 50.0 if i == 0 else (18.0 if i <= 4 else 5.0 - 0.2 * i)} for i in range(12)]
    conflicts = [(0, 1), (0, 2), (0, 3), (0, 4)]
    fatigue = [(1, 2, 1.0), (2, 3, 1.0), (5, 6, 2.0)]

    receipt = optimize_vertical(
        "scheduling",
        {
            "shifts": shifts,
            "target_k": 4,
            "conflict_pairs": conflicts,
            "fatigue_pairs": fatigue,
            "fatigue_weight": 1.0,
        },
    )
    assert receipt["domain"] == "scheduling"
    assert receipt["certified"] is True
    assert receipt["audit"]["feasible"] is True
    assert receipt["audit"]["selected_count"] == 4
    assert receipt["audit"]["conflicts_violated"] == 0
    assert set(receipt["decision"]["selected_ids"]) == {"S1", "S2", "S3", "S4"}
    assert receipt["audit"]["net_objective"] > receipt["baseline_greedy"]["greedy_net_objective"]
    assert verify_receipt(receipt)["ok"] is True


def test_n40_multicomponent_certified_and_dense_honestly_uncertified() -> None:
    # 4 independent blocks of 10 assets -> exact decomposition certified=True.
    n = 40
    assets = [{"id": f"B{i // 10}_{i % 10}", "expected_return": 1.0 + 0.1 * (i % 10)} for i in range(n)]
    block_conflicts: list[tuple[int, int]] = []
    block_risk = [[0.0] * n for _ in range(n)]
    for b in range(4):
        base = b * 10
        for k in range(9):
            block_conflicts.append((base + k, base + k + 1))
        for a in range(10):
            for c in range(a + 1, 10):
                if (a + c) % 3 == 0:
                    block_risk[base + a][base + c] = 0.2
                    block_risk[base + c][base + a] = 0.2

    decomp_receipt = optimize_portfolio(
        assets,
        target_k=None,
        risk_matrix=block_risk,
        conflict_pairs=block_conflicts,
        decomp=True,
        block_size=12,
        max_sweeps=4,
    )
    assert decomp_receipt["certified"] is True
    assert decomp_receipt["solver"]["certified"] is True
    assert decomp_receipt["solver"]["decomp"] is True
    assert decomp_receipt["solver"]["num_components"] == 4
    assert decomp_receipt["solver"]["max_component_size"] == 10
    assert decomp_receipt["audit"]["feasible"] is True
    assert decomp_receipt["audit"]["conflicts_violated"] == 0
    assert verify_receipt(decomp_receipt)["ok"] is True

    # Coupled dense N=40 -> single 40-node component -> honestly certified=False.
    dense_risk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dense_risk[i][j] = dense_risk[j][i] = 0.05 + 0.001 * ((i * 7 + j * 13) % 11)

    dense_receipt = optimize_portfolio(
        assets,
        target_k=12,
        risk_matrix=dense_risk,
        decomp=True,
        block_size=12,
        max_sweeps=2,
        max_nodes=5_000,
    )
    assert dense_receipt["certified"] is False
    assert dense_receipt["solver"]["certified"] is False
    assert dense_receipt["solver"]["num_components"] == 1
    assert dense_receipt["solver"]["max_component_size"] == 40
    assert verify_receipt(dense_receipt)["ok"] is True


def test_ed25519_signed_receipt_and_tamper_detection() -> None:
    assets = [{"id": f"A{i}", "expected_return": float(i + 1)} for i in range(6)]
    receipt = optimize_portfolio(
        assets,
        target_k=3,
        conflict_pairs=[(4, 5)],
        sign_seed_hex=_SEED_HEX,
    )
    assert "signature" in receipt
    assert receipt["signature"]["alg"] == "ed25519"
    ver = verify_receipt(receipt)
    assert ver["ok"] is True
    assert ver["digest_ok"] is True
    assert ver["signature_ok"] is True
    assert ver["errors"] == []

    # Tamper selected_ids
    t_ids = copy.deepcopy(receipt)
    t_ids["decision"]["selected_ids"][0] = "A0"
    v_ids = verify_receipt(t_ids)
    assert v_ids["ok"] is False
    assert v_ids["digest_ok"] is False

    # Tamper certified
    t_cert = copy.deepcopy(receipt)
    t_cert["certified"] = not t_cert["certified"]
    v_cert = verify_receipt(t_cert)
    assert v_cert["ok"] is False
    assert v_cert["digest_ok"] is False

    # Tamper net_objective
    t_obj = copy.deepcopy(receipt)
    t_obj["audit"]["net_objective"] += 123.45
    v_obj = verify_receipt(t_obj)
    assert v_obj["ok"] is False
    assert v_obj["digest_ok"] is False

    # Tamper signature_hex
    t_sig = copy.deepcopy(receipt)
    t_sig["signature"]["signature_hex"] = _flip_last_hex(t_sig["signature"]["signature_hex"])
    v_sig = verify_receipt(t_sig)
    assert v_sig["ok"] is False
    assert v_sig["digest_ok"] is True
    assert v_sig["signature_ok"] is False

    # Recompute digest after tampering without private key -> signature still fails!
    import hashlib

    t_forged = copy.deepcopy(receipt)
    t_forged["audit"]["net_objective"] += 1.0
    unsigned = {k: v for k, v in t_forged.items() if k not in ("decision_sha256", "signature")}
    t_forged["decision_sha256"] = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    v_forged = verify_receipt(t_forged)
    assert v_forged["ok"] is False
    assert v_forged["digest_ok"] is True
    assert v_forged["signature_ok"] is False


def test_score_verifiable_edge_receipts() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    r_ok = score_verifiable_edge(tamper="none", sign_seed_hex=_SEED_HEX)
    assert r_ok["schema"] == "xl.mind.score.receipt.v1"
    assert r_ok["mode"] == "live_node"
    assert r_ok["wasm"]["zero_imports"] is True
    assert r_ok["wasm"]["has_simd128"] is True
    assert r_ok["result"]["verified"] is True
    assert r_ok["result"]["ok"] is True
    v_ok = verify_receipt(r_ok)
    assert v_ok["ok"] is True
    assert v_ok["digest_ok"] is True
    assert v_ok["signature_ok"] is True

    r_tamper = score_verifiable_edge(tamper="logit", sign_seed_hex=_SEED_HEX)
    assert r_tamper["schema"] == "xl.mind.score.receipt.v1"
    assert r_tamper["mode"] == "live_node"
    assert r_tamper["result"]["verified"] is False
    assert r_tamper["result"]["tamper_detected"] is True
    assert r_tamper["result"]["ok"] is True
    assert verify_receipt(r_tamper)["ok"] is True

    bad = copy.deepcopy(r_ok)
    bad["result"]["verified"] = False
    assert verify_receipt(bad)["ok"] is False


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        optimize_portfolio([])
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": f"A{i}", "expected_return": 1.0} for i in range(257)])
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "dup", "expected_return": 1.0}, {"id": "dup", "expected_return": 2.0}])
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": float("nan")}])
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": True}])  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": 1.0}], target_k=2)
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": 1.0}], target_k=-1)
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": 1.0}], risk_weight=-0.5)
    with pytest.raises(ValueError):
        optimize_portfolio([{"id": "A0", "expected_return": 1.0}], penalty=0.0)
    # max_per_sector > 1 is now supported via exact binary slack-bit encoding
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0, "sector": "s"}, {"id": "A1", "expected_return": 2.0, "sector": "s"}],
            max_per_sector=0,
        )
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0, "sector": "s"}, {"id": "A1", "expected_return": 2.0, "sector": "s"}],
            max_per_sector=-1,
        )
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0}, {"id": "A1", "expected_return": 2.0}],
            conflict_pairs=[(0, 0)],
        )
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0}, {"id": "A1", "expected_return": 2.0}],
            conflict_pairs=[("A0", "MISSING")],
        )
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0}, {"id": "A1", "expected_return": 2.0}],
            risk_matrix=[[1.0]],
        )
    with pytest.raises(ValueError):
        optimize_portfolio(
            [{"id": "A0", "expected_return": 1.0}],
            sign_seed_hex="deadbeef",
        )
    with pytest.raises(ValueError):
        optimize_vertical("unknown", {})
    with pytest.raises(ValueError):
        optimize_scheduling([{"id": "S0", "coverage_score": 1.0}], fatigue_weight=-1.0)
    with pytest.raises(ValueError):
        score_verifiable_edge(sign_seed_hex="zz" * 32)
