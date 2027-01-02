# SPDX-License-Identifier: MIT
"""Auditable combinatorial optimization verticals and verifiable-edge receipts.

Uses only the Python 3.10+ standard library plus sibling `xlc_core` modules
(`ed25519`, `mind`). Zero third-party dependencies.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from pathlib import Path
from typing import Any, Sequence

from xlc_core import ed25519
from xlc_core.mind import (
    _compute_se3_switch_and_greedy,
    plan_se3_contacts,
    pot_verify_wasm,
    solve_qubo,
)

__all__ = [
    "optimize_portfolio",
    "optimize_placement",
    "optimize_scheduling",
    "optimize_vertical",
    "score_verifiable_edge",
    "plan_se3_receipt",
    "receipt_sha256",
    "verify_receipt",
    "verify_receipt_chain",
    "compile_linear_inequality_qubo",
]

_VERTICAL_SCHEMA = "xl.mind.vertical.receipt.v1"
_SCORE_SCHEMA = "xl.mind.score.receipt.v1"
_SE3_SCHEMA = "xl.mind.se3.receipt.v1"
_VALID_DOMAINS = frozenset({"portfolio", "placement", "scheduling"})
_VALID_SE3_SCENARIOS = frozenset({"quadruped_gait", "drone_6dof_dock", "arm_grasp"})
_MAX_N = 256
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


# ---------------------------------------------------------------------------
# Canonical JSON digest & RFC 8032 Ed25519 helpers
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_hex(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def receipt_sha256(receipt: dict[str, Any]) -> str:
    """Return lowercase SHA-256 hex digest of the canonical JSON of a full receipt dict."""
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a dict")
    return _sha256_hex(receipt)


def _is_hex_string(val: Any, expected_len: int) -> bool:
    return (
        isinstance(val, str)
        and len(val) == expected_len
        and all(ch in _HEX_CHARS for ch in val)
    )


def _validate_seed_hex(sign_seed_hex: str) -> bytes:
    if not _is_hex_string(sign_seed_hex, 64):
        raise ValueError(
            "sign_seed_hex must be exactly 64 hexadecimal characters (32 bytes)"
        )
    return bytes.fromhex(sign_seed_hex)


def _sign_digest_hex(digest_hex: str, sign_seed_hex: str) -> dict[str, str]:
    seed = _validate_seed_hex(sign_seed_hex)
    msg = bytes.fromhex(digest_hex)
    pub = ed25519.public_key_from_seed(seed)
    sig = ed25519.sign(seed, msg)
    return {
        "alg": "ed25519",
        "public_key_hex": pub.hex(),
        "signature_hex": sig.hex(),
    }


def _build_chain_field(
    prev_receipt_sha256: str | None,
    chain_index: int | None,
) -> dict[str, Any] | None:
    if prev_receipt_sha256 is None and chain_index is None:
        return None
    idx = 0 if chain_index is None else _require_int(chain_index, "chain_index")
    if idx < 0:
        raise ValueError(f"chain_index must be >= 0, got {idx}")
    prev_hex: str | None = None
    if prev_receipt_sha256 is not None:
        if not _is_hex_string(prev_receipt_sha256, 64):
            raise ValueError(
                "prev_receipt_sha256 must be 64 hexadecimal characters or None"
            )
        prev_hex = prev_receipt_sha256.lower()
    return {
        "index": idx,
        "prev_receipt_sha256": prev_hex,
    }


# ---------------------------------------------------------------------------
# Strict input validation helpers
# ---------------------------------------------------------------------------


def _require_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite")
    return fv


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val


def _validate_items(
    items: Any,
    *,
    value_field: str,
    item_label: str,
    allow_sector: bool = False,
) -> tuple[list[str], list[float], list[str | None], dict[str, int], list[dict[str, Any]]]:
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{item_label} must be a list of dicts")
    n = len(items)
    if n < 1 or n > _MAX_N:
        raise ValueError(f"Number of {item_label} must be in [1, {_MAX_N}], got {n}")

    ids: list[str] = []
    values: list[float] = []
    sectors: list[str | None] = []
    id_to_idx: dict[str, int] = {}
    canonical_items: list[dict[str, Any]] = []

    for i, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"{item_label}[{i}] must be a dict")
        raw_id = entry.get("id")
        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError(f"{item_label}[{i}]['id'] must be a non-empty string")
        if raw_id in id_to_idx:
            raise ValueError(f"Duplicate id {raw_id!r} in {item_label}")
        if value_field not in entry:
            raise ValueError(f"{item_label}[{i}] missing required key {value_field!r}")
        val = _require_real(entry[value_field], f"{item_label}[{i}][{value_field!r}]")

        sector: str | None = None
        canon: dict[str, Any] = {"id": raw_id, value_field: val}
        if allow_sector and "sector" in entry and entry["sector"] is not None:
            raw_sec = entry["sector"]
            if not isinstance(raw_sec, str) or not raw_sec:
                raise ValueError(f"{item_label}[{i}]['sector'] must be a non-empty string")
            sector = raw_sec
            canon["sector"] = sector

        id_to_idx[raw_id] = i
        ids.append(raw_id)
        values.append(val)
        sectors.append(sector)
        canonical_items.append(canon)

    return ids, values, sectors, id_to_idx, canonical_items


def _resolve_endpoint(ep: Any, n: int, id_to_idx: dict[str, int], name: str) -> int:
    if isinstance(ep, bool):
        raise ValueError(f"{name} must be an integer index or item id string")
    if isinstance(ep, int):
        if ep < 0 or ep >= n:
            raise ValueError(f"{name} index {ep} out of range [0, {n})")
        return ep
    if isinstance(ep, str):
        if ep not in id_to_idx:
            raise ValueError(f"{name} id {ep!r} not found")
        return id_to_idx[ep]
    raise ValueError(f"{name} must be an integer index or item id string")


def _validate_pairs(
    pairs: Any,
    n: int,
    id_to_idx: dict[str, int],
    name: str,
) -> set[tuple[int, int]]:
    if pairs is None:
        return set()
    if not isinstance(pairs, (list, tuple, set, frozenset)):
        raise ValueError(f"{name} must be a sequence of pairs")
    edges: set[tuple[int, int]] = set()
    for k, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name}[{k}] must be a 2-tuple/list")
        u = _resolve_endpoint(pair[0], n, id_to_idx, f"{name}[{k}][0]")
        v = _resolve_endpoint(pair[1], n, id_to_idx, f"{name}[{k}][1]")
        if u == v:
            raise ValueError(f"{name}[{k}] cannot be a self-loop ({u}, {v})")
        edges.add((u, v) if u < v else (v, u))
    return edges


def _validate_matrix(mat: Any, n: int, name: str) -> list[list[float]]:
    if mat is None:
        return [[0.0] * n for _ in range(n)]
    if not isinstance(mat, (list, tuple)) or len(mat) != n:
        raise ValueError(f"{name} must be an {n}x{n} matrix")
    rows: list[list[float]] = []
    for i, row in enumerate(mat):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"{name}[{i}] must have length {n}")
        rows.append([_require_real(v, f"{name}[{i}][{j}]") for j, v in enumerate(row)])
    return rows


def _validate_fatigue_pairs(
    fatigue_pairs: Any,
    n: int,
    id_to_idx: dict[str, int],
) -> list[list[float]]:
    mat = [[0.0] * n for _ in range(n)]
    if fatigue_pairs is None:
        return mat
    if not isinstance(fatigue_pairs, (list, tuple)):
        raise ValueError("fatigue_pairs must be a sequence of (i, j) or (i, j, weight)")
    for k, item in enumerate(fatigue_pairs):
        if not isinstance(item, (list, tuple)) or len(item) not in (2, 3):
            raise ValueError(
                f"fatigue_pairs[{k}] must be (i, j) or (i, j, weight)"
            )
        u = _resolve_endpoint(item[0], n, id_to_idx, f"fatigue_pairs[{k}][0]")
        v = _resolve_endpoint(item[1], n, id_to_idx, f"fatigue_pairs[{k}][1]")
        if u == v:
            raise ValueError(f"fatigue_pairs[{k}] cannot be a self-loop ({u}, {v})")
        w = 1.0 if len(item) == 2 else _require_real(item[2], f"fatigue_pairs[{k}][2]")
        half_w = 0.5 * w
        mat[u][v] += half_w
        mat[v][u] += half_w
    return mat


def _validate_solver_opts(
    *,
    target_k: int | None,
    n: int,
    weight: float,
    weight_name: str,
    penalty: float | None,
    max_nodes: int,
    block_size: int,
    max_sweeps: int,
    sign_seed_hex: str | None,
) -> tuple[int | None, float, float | None, int, int, int]:
    if target_k is not None:
        target_k = _require_int(target_k, "target_k")
        if target_k < 0 or target_k > n:
            raise ValueError(f"target_k must be in [0, {n}], got {target_k}")
    w = _require_real(weight, weight_name)
    if w < 0.0:
        raise ValueError(f"{weight_name} must be >= 0, got {w}")
    pen: float | None = None
    if penalty is not None:
        pen = _require_real(penalty, "penalty")
        if pen <= 0.0:
            raise ValueError(f"penalty must be > 0, got {pen}")
    mn = _require_int(max_nodes, "max_nodes")
    if mn < 0:
        raise ValueError(f"max_nodes must be >= 0, got {mn}")
    bs = _require_int(block_size, "block_size")
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {bs}")
    ms = _require_int(max_sweeps, "max_sweeps")
    if ms < 0:
        raise ValueError(f"max_sweeps must be >= 0, got {ms}")
    if sign_seed_hex is not None:
        _validate_seed_hex(sign_seed_hex)
    return target_k, w, pen, mn, bs, ms


# ---------------------------------------------------------------------------
# Core QUBO builder, Ising conversion, independent audit & greedy baseline
# ---------------------------------------------------------------------------


def _bounded_slack_weights(cap: int) -> list[int]:
    """Exact binary decomposition covering every integer in [0, cap] with sum == cap."""
    weights: list[int] = []
    rem = cap
    p = 1
    while p <= rem:
        weights.append(p)
        rem -= p
        p *= 2
    if rem > 0:
        weights.append(rem)
    return weights


def compile_linear_inequality_qubo(
    coeffs: Sequence[int],
    rhs: int,
    penalty: float = 10.0,
) -> dict[str, Any]:
    """Compile `sum_i coeffs[i] * x_i <= rhs` (`x_i in {0, 1}`) into a symmetric QUBO penalty.

    Returns `Q` and `const_offset` satisfying, for `z = [x..., s...]`:
      `z^T Q z + const_offset == penalty * (sum_i coeffs[i] * x_i + sum_j w_j * s_j - rhs)^2`
    with minimal binary slack weights over `[0, rhs - sum(a_i for a_i < 0)]`, or a zero
    matrix with `n_slack = 0` when trivially satisfied. Raises `ValueError` if infeasible.
    """
    if isinstance(coeffs, (str, bytes, bytearray)) or not isinstance(coeffs, Sequence):
        raise ValueError("coeffs must be a sequence of integers")
    a = [_require_int(c, f"coeffs[{i}]") for i, c in enumerate(coeffs)]
    b = _require_int(rhs, "rhs")
    pen = _require_real(penalty, "penalty")
    if pen <= 0.0:
        raise ValueError(f"penalty must be > 0, got {pen}")

    n_decision = len(a)
    sum_neg = sum(c for c in a if c < 0)
    sum_pos = sum(c for c in a if c > 0)
    slack_max = b - sum_neg
    if slack_max < 0:
        raise ValueError(
            f"Linear inequality is infeasible: min possible LHS ({sum_neg}) > rhs ({b})"
        )

    if sum_pos <= b:
        return {
            "Q": [[0.0] * n_decision for _ in range(n_decision)],
            "const_offset": 0.0,
            "n_decision": n_decision,
            "n_slack": 0,
            "slack_weights": [],
            "slack_max": slack_max,
        }

    slack_weights = _bounded_slack_weights(slack_max)
    n_slack = len(slack_weights)
    all_coeffs = a + slack_weights
    n_total = n_decision + n_slack
    q_mat = [[0.0] * n_total for _ in range(n_total)]

    for u, cu in enumerate(all_coeffs):
        diag = pen * float(cu * cu - 2 * b * cu)
        if not math.isfinite(diag):
            raise ValueError("Non-finite QUBO diagonal entry produced")
        q_mat[u][u] = 0.0 if diag == 0.0 else diag
        for v in range(u + 1, n_total):
            off = pen * float(cu * all_coeffs[v])
            if not math.isfinite(off):
                raise ValueError("Non-finite QUBO off-diagonal entry produced")
            val = 0.0 if off == 0.0 else off
            q_mat[u][v] = val
            q_mat[v][u] = val

    const_offset = pen * float(b * b)
    if not math.isfinite(const_offset):
        raise ValueError("Non-finite QUBO const_offset produced")
    if const_offset == 0.0:
        const_offset = 0.0

    return {
        "Q": q_mat,
        "const_offset": const_offset,
        "n_decision": n_decision,
        "n_slack": n_slack,
        "slack_weights": slack_weights,
        "slack_max": slack_max,
    }


def _eval_objective_and_audit(
    bits: Sequence[int],
    ids: Sequence[str],
    values: Sequence[float],
    mat: Sequence[Sequence[float]],
    weight: float,
    conflicts: set[tuple[int, int]],
    target_k: int | None,
    *,
    sectors: Sequence[str | None] | None = None,
    max_per_sector: int | None = None,
) -> dict[str, Any]:
    n = len(ids)
    selected_idx = [i for i in range(n) if bits[i]]
    selected_ids = [ids[i] for i in selected_idx]
    selected_count = len(selected_idx)

    gross_return = sum(values[i] for i in selected_idx)
    quad = 0.0
    for i in selected_idx:
        row = mat[i]
        for j in selected_idx:
            quad += row[j]
    risk_cost = weight * quad
    net_objective = gross_return - risk_cost

    selected_set = set(selected_idx)
    violated_pairs = [
        [ids[u], ids[v]]
        for u, v in sorted(conflicts)
        if u in selected_set and v in selected_set
    ]
    conflicts_violated = len(violated_pairs)
    sector_cap_violated = 0
    if max_per_sector is not None and sectors is not None:
        sec_counts: dict[str, int] = {}
        for i in selected_idx:
            sec = sectors[i]
            if sec is not None:
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
        sector_cap_violated = sum(
            max(0, cnt - max_per_sector) for cnt in sec_counts.values()
        )
    cardinality_ok = True if target_k is None else (selected_count == target_k)
    feasible = cardinality_ok and (conflicts_violated == 0) and (sector_cap_violated == 0)

    return {
        "selected_indices": selected_idx,
        "selected_ids": selected_ids,
        "selected_count": selected_count,
        "cardinality_ok": cardinality_ok,
        "conflicts_violated": conflicts_violated,
        "violated_pairs": violated_pairs,
        "sector_cap_violated": sector_cap_violated,
        "feasible": feasible,
        "gross_return": gross_return,
        "risk_cost": risk_cost,
        "net_objective": net_objective,
    }


def _run_greedy_baseline(
    ids: Sequence[str],
    values: Sequence[float],
    mat: Sequence[Sequence[float]],
    weight: float,
    conflicts: set[tuple[int, int]],
    target_k: int | None,
    *,
    sectors: Sequence[str | None] | None = None,
    max_per_sector: int | None = None,
) -> dict[str, Any]:
    n = len(ids)
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in conflicts:
        adj[u].add(v)
        adj[v].add(u)

    order = sorted(range(n), key=lambda i: (-values[i], ids[i]))
    bits = [0] * n
    selected: list[int] = []
    sec_counts: dict[str, int] = {}

    for i in order:
        if target_k is not None and len(selected) >= target_k:
            break
        if any(j in adj[i] for j in selected):
            continue
        sec = sectors[i] if (sectors is not None) else None
        if max_per_sector is not None and sec is not None and sec_counts.get(sec, 0) >= max_per_sector:
            continue
        if target_k is None:
            marginal = values[i] - weight * (
                mat[i][i] + sum(mat[i][j] + mat[j][i] for j in selected)
            )
            if marginal <= 0.0:
                continue
        bits[i] = 1
        selected.append(i)
        if sec is not None:
            sec_counts[sec] = sec_counts.get(sec, 0) + 1

    audit = _eval_objective_and_audit(
        bits,
        ids,
        values,
        mat,
        weight,
        conflicts,
        target_k,
        sectors=sectors,
        max_per_sector=max_per_sector,
    )
    return {
        "greedy_selected_ids": audit["selected_ids"],
        "greedy_selected_count": audit["selected_count"],
        "greedy_conflicts_violated": audit["conflicts_violated"],
        "greedy_cardinality_ok": audit["cardinality_ok"],
        "greedy_feasible": audit["feasible"],
        "greedy_net_objective": audit["net_objective"],
    }


def _compute_auto_penalty(
    values: Sequence[float],
    mat: Sequence[Sequence[float]],
    weight: float,
) -> float:
    n = len(values)
    lin_span = sum(abs(-values[i] + weight * mat[i][i]) for i in range(n))
    pair_span = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            pair_span += abs(weight * (mat[i][j] + mat[j][i]))
    penalty = (lin_span + pair_span) * 1.25 + 1.0
    if not math.isfinite(penalty) or penalty <= 0.0:
        raise ValueError("Failed to compute a finite positive auto penalty")
    return penalty


def _solve_vertical(
    *,
    domain: str,
    ids: list[str],
    values: list[float],
    mat: list[list[float]],
    weight: float,
    conflicts: set[tuple[int, int]],
    sector_conflicts_added: int,
    target_k: int | None,
    penalty: float | None,
    max_nodes: int,
    decomp: bool | None,
    block_size: int,
    max_sweeps: int,
    sign_seed_hex: str | None,
    input_payload: dict[str, Any],
    sectors: list[str | None] | None = None,
    max_per_sector: int | None = None,
    sector_slack_groups: list[tuple[list[int], int, list[int]]] | None = None,
    chain: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(ids)
    groups = sector_slack_groups or []
    total_slack = sum(len(ws) for _, _, ws in groups)
    n_total = n + total_slack
    if n_total > _MAX_N:
        raise ValueError(
            f"Total QUBO variables including sector slack bits ({n} + {total_slack} = {n_total}) "
            f"exceeds max {_MAX_N}"
        )

    penalty_used = (
        _compute_auto_penalty(values, mat, weight) if penalty is None else penalty
    )

    # Exact QUBO matrix Q minimizing:
    #   -sum_i v_i x_i + weight * x^T mat x
    #   + penalty * (sum_i x_i - target_k)^2   [when target_k is not None]
    #   + penalty * sum_{(u,v) in conflicts} x_u x_v
    #   + penalty * sum_S (sum_{i in S} x_i + sum_j w_j s_j - mps)^2  [when mps >= 2]
    q_mat = [[0.0] * n_total for _ in range(n_total)]
    for i in range(n):
        q_mat[i][i] = -values[i] + weight * mat[i][i]
        for j in range(n):
            if i != j:
                q_mat[i][j] = weight * mat[i][j]

    half_pen = 0.5 * penalty_used
    for u, v in conflicts:
        q_mat[u][v] += half_pen
        q_mat[v][u] += half_pen

    if target_k is not None:
        diag_pen = penalty_used * (1.0 - 2.0 * target_k)
        for i in range(n):
            q_mat[i][i] += diag_pen
            for j in range(n):
                if i != j:
                    q_mat[i][j] += penalty_used

    slack_off = n
    for members, mps, weights in groups:
        terms: list[tuple[int, float]] = [(i, 1.0) for i in members]
        for j, wj in enumerate(weights):
            terms.append((slack_off + j, float(wj)))
        slack_off += len(weights)
        for u, cu in terms:
            q_mat[u][u] += penalty_used * (cu * cu - 2.0 * float(mps) * cu)
            for v, cv in terms:
                if u != v:
                    q_mat[u][v] += penalty_used * cu * cv

    # Exact QUBO -> Ising conversion matching xl_qubo_bnb.h:
    #   z_i = 1 - 2 * x_i  (bit=0 => x=0, z=+1; bit=1 => x=1, z=-1)
    #   J_ij = 0.25 * (Q_ij + Q_ji)
    #   h_i  = -0.5 * Q_ii - sum_{j != i} J_ij
    h_vec = [0.0] * n_total
    j_mat = [[0.0] * n_total for _ in range(n_total)]
    for i in range(n_total):
        row_sum = 0.0
        for j in range(n_total):
            if i == j:
                continue
            jv = 0.25 * (q_mat[i][j] + q_mat[j][i])
            if not math.isfinite(jv):
                raise ValueError("Non-finite Ising coupling J_ij produced")
            j_mat[i][j] = jv
            row_sum += jv
        hi = -0.5 * q_mat[i][i] - row_sum
        if not math.isfinite(hi):
            raise ValueError("Non-finite Ising field h_i produced")
        h_vec[i] = hi

    use_decomp = (n_total > 32) if decomp is None else bool(decomp)
    solver_raw = solve_qubo(
        h_vec,
        j_mat,
        max_nodes=max_nodes,
        decomp=use_decomp,
        block_size=block_size,
        max_sweeps=max_sweeps,
    )

    bits = [1 if b else 0 for b in solver_raw["best_bits"][:n]]
    audit_raw = _eval_objective_and_audit(
        bits,
        ids,
        values,
        mat,
        weight,
        conflicts,
        target_k,
        sectors=sectors,
        max_per_sector=max_per_sector,
    )
    greedy = _run_greedy_baseline(
        ids,
        values,
        mat,
        weight,
        conflicts,
        target_k,
        sectors=sectors,
        max_per_sector=max_per_sector,
    )
    certified = bool(solver_raw["certified"])

    audit_dict: dict[str, Any] = {
        "cardinality_ok": audit_raw["cardinality_ok"],
        "selected_count": audit_raw["selected_count"],
        "target_k": target_k,
        "conflicts_violated": audit_raw["conflicts_violated"],
        "violated_pairs": audit_raw["violated_pairs"],
        "feasible": audit_raw["feasible"],
        "gross_return": audit_raw["gross_return"],
        "risk_cost": audit_raw["risk_cost"],
        "net_objective": audit_raw["net_objective"],
        "penalty_used": penalty_used,
        "weight_used": weight,
        "sector_conflicts_added": sector_conflicts_added,
        "num_items": n,
        "num_conflicts": len(conflicts),
    }
    if max_per_sector is not None:
        audit_dict["max_per_sector"] = max_per_sector
        audit_dict["sector_cap_violated"] = audit_raw["sector_cap_violated"]
    if total_slack > 0:
        audit_dict["slack_vars_added"] = total_slack

    input_sha256 = _sha256_hex(input_payload)
    payload: dict[str, Any] = {
        "schema": _VERTICAL_SCHEMA,
        "domain": domain,
        "input_sha256": input_sha256,
        "decision": {
            "selected_ids": audit_raw["selected_ids"],
            "selected_indices": audit_raw["selected_indices"],
            "selected_bits": bits,
        },
        "audit": audit_dict,
        "baseline_greedy": greedy,
        "solver": {
            "name": str(solver_raw["solver"]),
            "n": int(solver_raw["n"]),
            "certified": certified,
            "decomp": use_decomp,
            "num_components": int(solver_raw.get("num_components", 1)),
            "max_component_size": int(solver_raw.get("max_component_size", int(solver_raw["n"]))),
            "nodes_visited": int(solver_raw["nodes_visited"]),
            "states_pruned": int(solver_raw["states_pruned"]),
            "lns_sweeps_done": int(solver_raw.get("lns_sweeps_done", 0)),
            "best_energy": float(solver_raw["best_energy"]),
            "elapsed_ms": float(solver_raw["elapsed_ms"]),
        },
        "certified": certified,
    }
    if chain is not None:
        payload["chain"] = chain

    decision_sha256 = _sha256_hex(payload)
    receipt = dict(payload)
    receipt["decision_sha256"] = decision_sha256
    if sign_seed_hex is not None:
        receipt["signature"] = _sign_digest_hex(decision_sha256, sign_seed_hex)
    return receipt


# ---------------------------------------------------------------------------
# Public vertical APIs
# ---------------------------------------------------------------------------


def optimize_portfolio(
    assets: Sequence[dict[str, Any]],
    *,
    target_k: int | None = None,
    risk_matrix: Sequence[Sequence[float]] | None = None,
    conflict_pairs: Sequence[tuple[int | str, int | str]] | None = None,
    max_per_sector: int | None = None,
    risk_weight: float = 1.0,
    penalty: float | None = None,
    max_nodes: int = 50_000_000,
    decomp: bool | None = None,
    block_size: int = 20,
    max_sweeps: int = 6,
    sign_seed_hex: str | None = None,
    prev_receipt_sha256: str | None = None,
    chain_index: int | None = None,
) -> dict[str, Any]:
    """Optimize discrete asset selection via exact/decomposed QUBO with audit receipt."""
    chain = _build_chain_field(prev_receipt_sha256, chain_index)
    ids, values, sectors, id_to_idx, canon_items = _validate_items(
        assets, value_field="expected_return", item_label="assets", allow_sector=True
    )
    n = len(ids)
    target_k, w, pen, mn, bs, ms = _validate_solver_opts(
        target_k=target_k,
        n=n,
        weight=risk_weight,
        weight_name="risk_weight",
        penalty=penalty,
        max_nodes=max_nodes,
        block_size=block_size,
        max_sweeps=max_sweeps,
        sign_seed_hex=sign_seed_hex,
    )
    mat = _validate_matrix(risk_matrix, n, "risk_matrix")
    conflicts = _validate_pairs(conflict_pairs, n, id_to_idx, "conflict_pairs")

    sector_conflicts_added = 0
    sector_slack_groups: list[tuple[list[int], int, list[int]]] = []
    eff_mps: int | None = None
    if max_per_sector is not None:
        mps = _require_int(max_per_sector, "max_per_sector")
        if mps < 1:
            raise ValueError(f"max_per_sector must be >= 1, got {mps}")
        eff_mps = mps
        buckets: dict[str, list[int]] = {}
        for i, sec in enumerate(sectors):
            if sec is not None:
                buckets.setdefault(sec, []).append(i)
        if mps == 1:
            for members in buckets.values():
                for a in range(len(members)):
                    for b in range(a + 1, len(members)):
                        edge = (members[a], members[b]) if members[a] < members[b] else (members[b], members[a])
                        if edge not in conflicts:
                            conflicts.add(edge)
                            sector_conflicts_added += 1
        else:
            for members in buckets.values():
                if len(members) > mps:
                    sector_slack_groups.append((members, mps, _bounded_slack_weights(mps)))

    input_payload = {
        "domain": "portfolio",
        "assets": canon_items,
        "target_k": target_k,
        "risk_matrix": mat,
        "conflict_pairs": [list(e) for e in sorted(conflicts)],
        "max_per_sector": eff_mps,
        "risk_weight": w,
        "penalty": pen,
    }
    return _solve_vertical(
        domain="portfolio",
        ids=ids,
        values=values,
        mat=mat,
        weight=w,
        conflicts=conflicts,
        sector_conflicts_added=sector_conflicts_added,
        target_k=target_k,
        penalty=pen,
        max_nodes=mn,
        decomp=decomp,
        block_size=bs,
        max_sweeps=ms,
        sign_seed_hex=sign_seed_hex,
        input_payload=input_payload,
        sectors=sectors,
        max_per_sector=eff_mps,
        sector_slack_groups=sector_slack_groups,
        chain=chain,
    )


def optimize_placement(
    jobs: Sequence[dict[str, Any]],
    *,
    target_k: int | None = None,
    anti_affinity_pairs: Sequence[tuple[int | str, int | str]] | None = None,
    cost_matrix: Sequence[Sequence[float]] | None = None,
    penalty: float | None = None,
    max_nodes: int = 50_000_000,
    decomp: bool | None = None,
    block_size: int = 20,
    max_sweeps: int = 6,
    sign_seed_hex: str | None = None,
    prev_receipt_sha256: str | None = None,
    chain_index: int | None = None,
) -> dict[str, Any]:
    """Optimize discrete job placement under anti-affinity and pairwise cost."""
    chain = _build_chain_field(prev_receipt_sha256, chain_index)
    ids, values, _, id_to_idx, canon_items = _validate_items(
        jobs, value_field="priority", item_label="jobs", allow_sector=False
    )
    n = len(ids)
    target_k, w, pen, mn, bs, ms = _validate_solver_opts(
        target_k=target_k,
        n=n,
        weight=1.0,
        weight_name="cost_weight",
        penalty=penalty,
        max_nodes=max_nodes,
        block_size=block_size,
        max_sweeps=max_sweeps,
        sign_seed_hex=sign_seed_hex,
    )
    mat = _validate_matrix(cost_matrix, n, "cost_matrix")
    conflicts = _validate_pairs(anti_affinity_pairs, n, id_to_idx, "anti_affinity_pairs")

    input_payload = {
        "domain": "placement",
        "jobs": canon_items,
        "target_k": target_k,
        "anti_affinity_pairs": [list(e) for e in sorted(conflicts)],
        "cost_matrix": mat,
        "penalty": pen,
    }
    return _solve_vertical(
        domain="placement",
        ids=ids,
        values=values,
        mat=mat,
        weight=w,
        conflicts=conflicts,
        sector_conflicts_added=0,
        target_k=target_k,
        penalty=pen,
        max_nodes=mn,
        decomp=decomp,
        block_size=bs,
        max_sweeps=ms,
        sign_seed_hex=sign_seed_hex,
        input_payload=input_payload,
        chain=chain,
    )


def optimize_scheduling(
    shifts: Sequence[dict[str, Any]],
    *,
    target_k: int | None = None,
    conflict_pairs: Sequence[tuple[int | str, int | str]] | None = None,
    fatigue_pairs: Sequence[tuple[Any, ...]] | None = None,
    fatigue_weight: float = 1.0,
    penalty: float | None = None,
    max_nodes: int = 50_000_000,
    decomp: bool | None = None,
    block_size: int = 20,
    max_sweeps: int = 6,
    sign_seed_hex: str | None = None,
    prev_receipt_sha256: str | None = None,
    chain_index: int | None = None,
) -> dict[str, Any]:
    """Optimize discrete shift scheduling under conflicts and pairwise fatigue."""
    chain = _build_chain_field(prev_receipt_sha256, chain_index)
    ids, values, _, id_to_idx, canon_items = _validate_items(
        shifts, value_field="coverage_score", item_label="shifts", allow_sector=False
    )
    n = len(ids)
    target_k, w, pen, mn, bs, ms = _validate_solver_opts(
        target_k=target_k,
        n=n,
        weight=fatigue_weight,
        weight_name="fatigue_weight",
        penalty=penalty,
        max_nodes=max_nodes,
        block_size=block_size,
        max_sweeps=max_sweeps,
        sign_seed_hex=sign_seed_hex,
    )
    conflicts = _validate_pairs(conflict_pairs, n, id_to_idx, "conflict_pairs")
    mat = _validate_fatigue_pairs(fatigue_pairs, n, id_to_idx)

    input_payload = {
        "domain": "scheduling",
        "shifts": canon_items,
        "target_k": target_k,
        "conflict_pairs": [list(e) for e in sorted(conflicts)],
        "fatigue_matrix": mat,
        "fatigue_weight": w,
        "penalty": pen,
    }
    return _solve_vertical(
        domain="scheduling",
        ids=ids,
        values=values,
        mat=mat,
        weight=w,
        conflicts=conflicts,
        sector_conflicts_added=0,
        target_k=target_k,
        penalty=pen,
        max_nodes=mn,
        decomp=decomp,
        block_size=bs,
        max_sweeps=ms,
        sign_seed_hex=sign_seed_hex,
        input_payload=input_payload,
        chain=chain,
    )


def optimize_vertical(domain: str, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Dispatch vertical optimization for 'portfolio', 'placement', or 'scheduling'."""
    if not isinstance(domain, str) or domain not in _VALID_DOMAINS:
        raise ValueError(
            f"Unsupported vertical domain {domain!r}; expected one of {sorted(_VALID_DOMAINS)}"
        )
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")

    merged = dict(payload)
    merged.update(kwargs)

    if domain == "portfolio":
        if "assets" not in merged:
            raise ValueError("portfolio payload requires 'assets'")
        assets = merged.pop("assets")
        return optimize_portfolio(assets, **merged)
    if domain == "placement":
        if "jobs" not in merged:
            raise ValueError("placement payload requires 'jobs'")
        jobs = merged.pop("jobs")
        return optimize_placement(jobs, **merged)
    if "shifts" not in merged:
        raise ValueError("scheduling payload requires 'shifts'")
    shifts = merged.pop("shifts")
    return optimize_scheduling(shifts, **merged)


def score_verifiable_edge(
    *,
    wasm_path: str | Path | None = None,
    tamper: str = "none",
    sign_seed_hex: str | None = None,
    prev_receipt_sha256: str | None = None,
    chain_index: int | None = None,
) -> dict[str, Any]:
    """Wrap `pot_verify_wasm` into a canonical digest-anchored score receipt."""
    if sign_seed_hex is not None:
        _validate_seed_hex(sign_seed_hex)
    chain = _build_chain_field(prev_receipt_sha256, chain_index)

    pot_res = pot_verify_wasm(wasm_path=wasm_path, tamper=tamper)
    payload: dict[str, Any] = {
        "schema": _SCORE_SCHEMA,
        "domain": "verifiable_edge",
        "tamper": str(pot_res["tamper"]),
        "mode": str(pot_res["mode"]),
        "wasm": {
            "wasm_path": str(pot_res["wasm_path"]),
            "bytes": int(pot_res["bytes"]),
            "version": int(pot_res["version"]),
            "imports": int(pot_res["imports"]),
            "exports": list(pot_res["exports"]),
            "zero_imports": bool(pot_res["zero_imports"]),
            "has_simd128": bool(pot_res["has_simd128"]),
        },
        "result": {
            "verified": pot_res["verified"],
            "tamper_detected": pot_res["tamper_detected"],
            "ok": bool(pot_res["ok"]),
        },
    }
    if "live" in pot_res:
        payload["live"] = pot_res["live"]
    if chain is not None:
        payload["chain"] = chain

    receipt_sha256 = _sha256_hex(payload)
    receipt = dict(payload)
    receipt["receipt_sha256"] = receipt_sha256
    if sign_seed_hex is not None:
        receipt["signature"] = _sign_digest_hex(receipt_sha256, sign_seed_hex)
    return receipt


def plan_se3_receipt(
    scenario: str = "quadruped_gait",
    horizon: int = 12,
    switch_penalty: float | None = None,
    max_nodes: int = 0,
    latent_dim: int = 24,
    sign_seed_hex: str | None = None,
    prev_receipt_sha256: str | None = None,
    chain_index: int | None = None,
) -> dict[str, Any]:
    """Wrap `plan_se3_contacts` into a canonical digest-anchored SE(3) receipt."""
    if sign_seed_hex is not None:
        _validate_seed_hex(sign_seed_hex)
    chain = _build_chain_field(prev_receipt_sha256, chain_index)

    se3_res = plan_se3_contacts(
        scenario=scenario,
        horizon=horizon,
        switch_penalty=switch_penalty,
        max_nodes=max_nodes,
        latent_dim=latent_dim,
    )
    eff_switch_penalty, greedy_obj = _compute_se3_switch_and_greedy(
        scenario=scenario,
        horizon=horizon,
        switch_penalty=switch_penalty,
    )
    best_mask = int(se3_res["best_mask"])
    h = int(se3_res["horizon"])
    best_bits = [(best_mask >> i) & 1 for i in range(h)]
    certified = bool(se3_res["certified"])

    payload: dict[str, Any] = {
        "schema": _SE3_SCHEMA,
        "domain": "se3_contact_plan",
        "scenario": str(se3_res["scenario"]),
        "horizon": h,
        "switch_penalty": float(eff_switch_penalty),
        "latent_dim": int(se3_res["latent_dim"]),
        "certified": certified,
        "plan": {
            "solver": str(se3_res["solver"]),
            "best_mask": best_mask,
            "best_bits": best_bits,
            "best_qubo": float(se3_res["best_qubo"]),
            "const_offset": float(se3_res["const_offset"]),
            "elapsed_ms": float(se3_res["elapsed_ms"]),
        },
        "audit": {
            "certified": certified,
            "best_mask": best_mask,
            "best_bits": best_bits,
            "best_obj": float(se3_res["best_obj"]),
            "greedy_obj": float(greedy_obj),
            "max_ortho_err": float(se3_res["max_ortho_err"]),
            "latent_norm_drift": float(se3_res["latent_norm_drift"]),
            "goal_geodesic_dist": float(se3_res["goal_geodesic"]),
            "nodes_visited": int(se3_res["nodes_visited"]),
            "pruned_subtrees": int(se3_res["states_pruned"]),
            "wasm_parity_ready": True,
        },
    }
    if chain is not None:
        payload["chain"] = chain

    receipt_sha256 = _sha256_hex(payload)
    receipt = dict(payload)
    receipt["receipt_sha256"] = receipt_sha256
    if sign_seed_hex is not None:
        receipt["signature"] = _sign_digest_hex(receipt_sha256, sign_seed_hex)
    return receipt


# ---------------------------------------------------------------------------
# Receipt verification
# ---------------------------------------------------------------------------


def _verify_signature(
    receipt: dict[str, Any],
    digest_hex: str,
    errors: list[str],
) -> bool | None:
    if "signature" not in receipt:
        return None
    sig_obj = receipt["signature"]
    if not isinstance(sig_obj, dict):
        errors.append("signature must be a dict")
        return False
    if sig_obj.get("alg") != "ed25519":
        errors.append(f"unsupported signature alg: {sig_obj.get('alg')!r}")
        return False
    pub_hex = sig_obj.get("public_key_hex")
    sig_hex = sig_obj.get("signature_hex")
    if not _is_hex_string(pub_hex, 64):
        errors.append("signature.public_key_hex must be 64 hex chars")
        return False
    if not _is_hex_string(sig_hex, 128):
        errors.append("signature.signature_hex must be 128 hex chars")
        return False
    if not _is_hex_string(digest_hex, 64):
        errors.append("cannot verify signature without valid 64-hex digest")
        return False
    try:
        ok = ed25519.verify(
            bytes.fromhex(pub_hex),
            bytes.fromhex(digest_hex),
            bytes.fromhex(sig_hex),
        )
    except ValueError as exc:
        errors.append(f"signature verification error: {exc}")
        return False
    if not ok:
        errors.append("ed25519 signature verification failed")
    return ok


def _check_vertical_consistency(receipt: dict[str, Any], errors: list[str]) -> None:
    domain = receipt.get("domain")
    if domain not in _VALID_DOMAINS:
        errors.append(f"invalid domain: {domain!r}")
    if not _is_hex_string(receipt.get("input_sha256"), 64):
        errors.append("input_sha256 must be 64 hex chars")

    decision = receipt.get("decision")
    audit = receipt.get("audit")
    greedy = receipt.get("baseline_greedy")
    solver = receipt.get("solver")
    for key, obj in (
        ("decision", decision),
        ("audit", audit),
        ("baseline_greedy", greedy),
        ("solver", solver),
    ):
        if not isinstance(obj, dict):
            errors.append(f"{key} must be a dict")
    if not (
        isinstance(decision, dict)
        and isinstance(audit, dict)
        and isinstance(greedy, dict)
        and isinstance(solver, dict)
    ):
        return

    selected_ids = decision.get("selected_ids")
    selected_indices = decision.get("selected_indices")
    selected_bits = decision.get("selected_bits")
    if not isinstance(selected_ids, list) or not all(
        isinstance(s, str) and len(s) > 0 for s in selected_ids
    ):
        errors.append("decision.selected_ids must be a list of non-empty strings")
        return
    if len(set(selected_ids)) != len(selected_ids):
        errors.append("decision.selected_ids contains duplicate ids")

    if not isinstance(selected_indices, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) and i >= 0
        for i in selected_indices
    ):
        errors.append("decision.selected_indices must be a list of non-negative ints")
        return
    if len(selected_indices) != len(selected_ids):
        errors.append("decision.selected_indices length != decision.selected_ids length")
    if len(set(selected_indices)) != len(selected_indices):
        errors.append("decision.selected_indices contains duplicates")

    if not isinstance(selected_bits, list) or not all(
        isinstance(b, int) and not isinstance(b, bool) and b in (0, 1)
        for b in selected_bits
    ):
        errors.append("decision.selected_bits must be a list of 0/1 ints")
        return
    expected_indices = [i for i, b in enumerate(selected_bits) if b == 1]
    if expected_indices != selected_indices:
        errors.append("decision.selected_indices does not match decision.selected_bits")

    selected_count = audit.get("selected_count")
    if isinstance(selected_count, bool) or not isinstance(selected_count, int):
        errors.append("audit.selected_count must be an int")
    elif len(selected_ids) != selected_count:
        errors.append(
            f"len(decision.selected_ids)={len(selected_ids)} != audit.selected_count={selected_count}"
        )

    target_k = audit.get("target_k")
    if target_k is None:
        expected_card_ok = True
    elif isinstance(target_k, bool) or not isinstance(target_k, int):
        errors.append("audit.target_k must be an int or None")
        expected_card_ok = False
    else:
        expected_card_ok = (selected_count == target_k) if isinstance(selected_count, int) and not isinstance(selected_count, bool) else False

    card_ok = audit.get("cardinality_ok")
    if not isinstance(card_ok, bool):
        errors.append("audit.cardinality_ok must be a bool")
    elif card_ok is not expected_card_ok:
        errors.append(
            f"audit.cardinality_ok={card_ok} inconsistent with selected_count={selected_count}, target_k={target_k}"
        )

    conflicts_violated = audit.get("conflicts_violated")
    if (
        isinstance(conflicts_violated, bool)
        or not isinstance(conflicts_violated, int)
        or conflicts_violated < 0
    ):
        errors.append("audit.conflicts_violated must be a non-negative int")
        conflicts_valid = False
    else:
        conflicts_valid = True
        if "violated_pairs" in audit:
            vp = audit["violated_pairs"]
            if not isinstance(vp, list) or len(vp) != conflicts_violated:
                errors.append("audit.violated_pairs length != audit.conflicts_violated")

    has_sector_cap_violated = "sector_cap_violated" in audit
    sector_cap_violated = 0
    sector_cap_valid = True
    if "max_per_sector" in audit and audit["max_per_sector"] is not None:
        mps_val = audit["max_per_sector"]
        if isinstance(mps_val, bool) or not isinstance(mps_val, int) or mps_val < 1:
            errors.append("audit.max_per_sector must be an int >= 1 or None")
    if has_sector_cap_violated:
        scv = audit["sector_cap_violated"]
        if isinstance(scv, bool) or not isinstance(scv, int) or scv < 0:
            errors.append("audit.sector_cap_violated must be a non-negative int")
            sector_cap_valid = False
        else:
            sector_cap_violated = scv

    feasible = audit.get("feasible")
    if not isinstance(feasible, bool):
        errors.append("audit.feasible must be a bool")
    elif conflicts_valid and sector_cap_valid and isinstance(card_ok, bool):
        expected_feasible = expected_card_ok and (conflicts_violated == 0) and (sector_cap_violated == 0)
        if feasible is not expected_feasible:
            errors.append(
                f"audit.feasible={feasible} inconsistent with cardinality_ok={expected_card_ok}, "
                f"conflicts_violated={conflicts_violated}, and sector_cap_violated={sector_cap_violated}"
            )

    gross = audit.get("gross_return")
    risk = audit.get("risk_cost")
    net = audit.get("net_objective")
    nums_ok = True
    for name, val in (("gross_return", gross), ("risk_cost", risk), ("net_objective", net)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            errors.append(f"audit.{name} must be a finite real number")
            nums_ok = False
    if nums_ok and not math.isclose(float(gross) - float(risk), float(net), rel_tol=1e-9, abs_tol=1e-9):
        errors.append(
            f"audit.net_objective={net} != gross_return({gross}) - risk_cost({risk})"
        )

    if "num_items" in audit and audit["num_items"] != len(selected_bits):
        errors.append("audit.num_items != len(decision.selected_bits)")

    slack_vars = audit.get("slack_vars_added", 0)
    if isinstance(slack_vars, bool) or not isinstance(slack_vars, int) or slack_vars < 0:
        errors.append("audit.slack_vars_added must be a non-negative int")
        slack_valid = False
    else:
        slack_valid = True

    solver_cert = solver.get("certified")
    top_cert = receipt.get("certified")
    if not isinstance(solver_cert, bool):
        errors.append("solver.certified must be a bool")
    if not isinstance(top_cert, bool):
        errors.append("certified must be a bool")
    if isinstance(solver_cert, bool) and isinstance(top_cert, bool) and top_cert is not solver_cert:
        errors.append(f"certified={top_cert} != solver.certified={solver_cert}")

    if "n" in solver and slack_valid and solver["n"] != len(selected_bits) + slack_vars:
        errors.append("solver.n != len(decision.selected_bits) + audit.slack_vars_added")

    if not isinstance(greedy.get("greedy_selected_ids"), list):
        errors.append("baseline_greedy.greedy_selected_ids must be a list")
    if not isinstance(greedy.get("greedy_feasible"), bool):
        errors.append("baseline_greedy.greedy_feasible must be a bool")
    gnet = greedy.get("greedy_net_objective")
    if isinstance(gnet, bool) or not isinstance(gnet, (int, float)) or not math.isfinite(gnet):
        errors.append("baseline_greedy.greedy_net_objective must be a finite real number")


def _check_score_consistency(receipt: dict[str, Any], errors: list[str]) -> None:
    wasm = receipt.get("wasm")
    result = receipt.get("result")
    mode = receipt.get("mode")
    tamper = receipt.get("tamper")
    if not isinstance(wasm, dict) or not isinstance(result, dict):
        errors.append("wasm and result must be dicts")
        return

    imports = wasm.get("imports")
    zero_imports = wasm.get("zero_imports")
    has_simd128 = wasm.get("has_simd128")
    if isinstance(imports, bool) or not isinstance(imports, int) or imports < 0:
        errors.append("wasm.imports must be a non-negative int")
    elif not isinstance(zero_imports, bool) or zero_imports is not (imports == 0):
        errors.append("wasm.zero_imports inconsistent with wasm.imports")

    if not isinstance(has_simd128, bool):
        errors.append("wasm.has_simd128 must be a bool")

    ok_val = result.get("ok")
    verified = result.get("verified")
    td = result.get("tamper_detected")
    if not isinstance(ok_val, bool):
        errors.append("result.ok must be a bool")
        return
    if not isinstance(zero_imports, bool) or not isinstance(has_simd128, bool):
        return

    if mode == "live_node":
        if not isinstance(verified, bool):
            errors.append("result.verified must be a bool in live_node mode")
            return
        if tamper == "none":
            expected_ok = zero_imports and has_simd128 and (verified is True)
            expected_td = False
        else:
            expected_ok = zero_imports and has_simd128 and (verified is False)
            expected_td = verified is False
        if ok_val is not expected_ok:
            errors.append(f"result.ok={ok_val} inconsistent with live_node verification state")
        if td is not expected_td:
            errors.append(f"result.tamper_detected={td} inconsistent with expected {expected_td}")
    elif mode == "static_only":
        expected_ok = zero_imports and has_simd128
        if ok_val is not expected_ok:
            errors.append(f"result.ok={ok_val} inconsistent with static_only checks")
        if td is not None:
            errors.append("result.tamper_detected must be None in static_only mode")
    else:
        errors.append(f"invalid mode: {mode!r}")


def _check_se3_consistency(receipt: dict[str, Any], errors: list[str]) -> None:
    scenario = receipt.get("scenario")
    if scenario not in _VALID_SE3_SCENARIOS:
        errors.append(f"invalid scenario: {scenario!r}")

    horizon = receipt.get("horizon")
    horizon_valid = (
        isinstance(horizon, int)
        and not isinstance(horizon, bool)
        and 1 <= horizon <= 24
    )
    if not horizon_valid:
        errors.append("horizon must be an int in [1, 24]")

    latent_dim = receipt.get("latent_dim")
    if (
        isinstance(latent_dim, bool)
        or not isinstance(latent_dim, int)
        or latent_dim < 0
        or latent_dim > 64
    ):
        errors.append("latent_dim must be an int in [0, 64]")

    sw = receipt.get("switch_penalty")
    if isinstance(sw, bool) or not isinstance(sw, (int, float)) or not math.isfinite(float(sw)):
        errors.append("switch_penalty must be a finite real number")

    plan = receipt.get("plan")
    audit = receipt.get("audit")
    if not isinstance(plan, dict) or not isinstance(audit, dict):
        errors.append("plan and audit must be dicts")
        return

    best_bits = audit.get("best_bits")
    bits_valid = isinstance(best_bits, list) and all(
        isinstance(b, int) and not isinstance(b, bool) and b in (0, 1)
        for b in best_bits
    )
    if not bits_valid:
        errors.append("audit.best_bits must be a list of 0/1 ints")
    elif horizon_valid and len(best_bits) != horizon:
        errors.append(f"len(audit.best_bits)={len(best_bits)} != horizon={horizon}")

    best_mask = audit.get("best_mask")
    mask_valid = (
        isinstance(best_mask, int) and not isinstance(best_mask, bool) and best_mask >= 0
    )
    if not mask_valid:
        errors.append("audit.best_mask must be a non-negative int")
    elif bits_valid:
        expected_mask = 0
        for i, b in enumerate(best_bits):
            if b:
                expected_mask |= 1 << i
        if best_mask != expected_mask:
            errors.append(
                f"audit.best_mask={best_mask} inconsistent with audit.best_bits (expected {expected_mask})"
            )

    if "best_mask" in plan:
        pm = plan["best_mask"]
        if isinstance(pm, bool) or not isinstance(pm, int) or pm < 0:
            errors.append("plan.best_mask must be a non-negative int")
        elif mask_valid and pm != best_mask:
            errors.append(f"plan.best_mask={pm} != audit.best_mask={best_mask}")

    if "best_bits" in plan:
        pb = plan["best_bits"]
        if not isinstance(pb, list) or not all(
            isinstance(b, int) and not isinstance(b, bool) and b in (0, 1) for b in pb
        ):
            errors.append("plan.best_bits must be a list of 0/1 ints")
        elif bits_valid and pb != best_bits:
            errors.append("plan.best_bits != audit.best_bits")

    for name in ("best_obj", "greedy_obj", "max_ortho_err", "latent_norm_drift", "goal_geodesic_dist"):
        val = audit.get(name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            errors.append(f"audit.{name} must be a finite real number")

    max_ortho = audit.get("max_ortho_err")
    if (
        not isinstance(max_ortho, bool)
        and isinstance(max_ortho, (int, float))
        and math.isfinite(float(max_ortho))
        and float(max_ortho) < 0.0
    ):
        errors.append("audit.max_ortho_err must be >= 0")

    latent_drift = audit.get("latent_norm_drift")
    if (
        not isinstance(latent_drift, bool)
        and isinstance(latent_drift, (int, float))
        and math.isfinite(float(latent_drift))
        and float(latent_drift) < 0.0
    ):
        errors.append("audit.latent_norm_drift must be >= 0")

    goal_geo = audit.get("goal_geodesic_dist")
    if (
        not isinstance(goal_geo, bool)
        and isinstance(goal_geo, (int, float))
        and math.isfinite(float(goal_geo))
        and float(goal_geo) < 0.0
    ):
        errors.append("audit.goal_geodesic_dist must be >= 0")

    for name in ("nodes_visited", "pruned_subtrees"):
        val = audit.get(name)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            errors.append(f"audit.{name} must be a non-negative int")

    if not isinstance(audit.get("wasm_parity_ready"), bool):
        errors.append("audit.wasm_parity_ready must be a bool")

    audit_cert = audit.get("certified")
    if not isinstance(audit_cert, bool):
        errors.append("audit.certified must be a bool")
    if "certified" in receipt:
        top_cert = receipt["certified"]
        if not isinstance(top_cert, bool):
            errors.append("certified must be a bool")
        elif isinstance(audit_cert, bool) and top_cert is not audit_cert:
            errors.append(f"certified={top_cert} != audit.certified={audit_cert}")
    if "certified" in plan:
        plan_cert = plan["certified"]
        if not isinstance(plan_cert, bool):
            errors.append("plan.certified must be a bool")
        elif isinstance(audit_cert, bool) and plan_cert is not audit_cert:
            errors.append(f"plan.certified={plan_cert} != audit.certified={audit_cert}")

    for name in ("best_qubo", "const_offset", "elapsed_ms"):
        if name in plan:
            val = plan[name]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                errors.append(f"plan.{name} must be a finite real number")

    if (
        "best_qubo" in plan
        and "const_offset" in plan
        and not isinstance(plan["best_qubo"], bool)
        and isinstance(plan["best_qubo"], (int, float))
        and math.isfinite(float(plan["best_qubo"]))
        and not isinstance(plan["const_offset"], bool)
        and isinstance(plan["const_offset"], (int, float))
        and math.isfinite(float(plan["const_offset"]))
        and not isinstance(audit.get("best_obj"), bool)
        and isinstance(audit.get("best_obj"), (int, float))
        and math.isfinite(float(audit["best_obj"]))
    ):
        expected_obj = float(plan["best_qubo"]) + float(plan["const_offset"])
        if not math.isclose(expected_obj, float(audit["best_obj"]), rel_tol=1e-9, abs_tol=1e-9):
            errors.append(
                f"audit.best_obj={audit['best_obj']} != plan.best_qubo({plan['best_qubo']}) + plan.const_offset({plan['const_offset']})"
            )


def verify_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Verify canonical SHA-256 digest, optional Ed25519 signature, and invariants."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return {
            "ok": False,
            "schema": None,
            "digest_ok": False,
            "signature_ok": None,
            "errors": ["receipt must be a dict"],
        }

    schema = receipt.get("schema")
    if schema == _VERTICAL_SCHEMA:
        digest_key = "decision_sha256"
    elif schema in (_SCORE_SCHEMA, _SE3_SCHEMA):
        digest_key = "receipt_sha256"
    else:
        return {
            "ok": False,
            "schema": schema,
            "digest_ok": False,
            "signature_ok": None,
            "errors": [f"unsupported schema: {schema!r}"],
        }

    unsigned = {k: v for k, v in receipt.items() if k not in (digest_key, "signature")}
    expected_digest = ""
    try:
        expected_digest = _sha256_hex(unsigned)
    except (TypeError, ValueError) as exc:
        errors.append(f"canonical JSON digest failed: {exc}")

    recorded_digest = receipt.get(digest_key)
    if not _is_hex_string(recorded_digest, 64):
        errors.append(f"{digest_key} must be 64 hex chars")
        digest_ok = False
    elif not expected_digest:
        digest_ok = False
    else:
        digest_ok = hmac.compare_digest(recorded_digest.lower(), expected_digest)
        if not digest_ok:
            errors.append(f"{digest_key} mismatch")

    sig_ok = _verify_signature(receipt, expected_digest, errors)

    if schema == _VERTICAL_SCHEMA:
        _check_vertical_consistency(receipt, errors)
    elif schema == _SCORE_SCHEMA:
        _check_score_consistency(receipt, errors)
    else:
        _check_se3_consistency(receipt, errors)

    overall_ok = digest_ok and (sig_ok is not False) and (len(errors) == 0)
    return {
        "ok": overall_ok,
        "schema": schema,
        "digest_ok": digest_ok,
        "signature_ok": sig_ok,
        "errors": errors,
    }


def verify_receipt_chain(receipts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify a tamper-evident Merkle chain of receipts across any supported schemas."""
    if isinstance(receipts, (str, bytes, bytearray)) or not isinstance(receipts, Sequence):
        return {
            "ok": False,
            "length": 0,
            "chain_head_sha256": None,
            "results": [],
            "errors": ["receipts must be a sequence of receipt dicts"],
        }
    n = len(receipts)
    if n == 0:
        return {
            "ok": False,
            "length": 0,
            "chain_head_sha256": None,
            "results": [],
            "errors": ["receipt chain must be non-empty"],
        }

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    zero_hash = "0" * 64

    for i, receipt in enumerate(receipts):
        vr = verify_receipt(receipt)
        results.append(vr)
        if not vr["ok"]:
            detail = "; ".join(vr["errors"]) if vr["errors"] else "verification failed"
            errors.append(f"receipt[{i}] failed verification: {detail}")
        if not isinstance(receipt, dict):
            continue

        chain = receipt.get("chain")
        if not isinstance(chain, dict):
            errors.append(f"receipt[{i}] missing valid 'chain' dict")
            continue

        idx = chain.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx != i:
            errors.append(f"receipt[{i}].chain.index={idx!r} != expected {i}")

        if "prev_receipt_sha256" not in chain:
            errors.append(f"receipt[{i}].chain missing 'prev_receipt_sha256'")
            continue
        prev = chain.get("prev_receipt_sha256")

        if i == 0:
            if prev is not None and not (isinstance(prev, str) and hmac.compare_digest(prev, zero_hash)):
                errors.append(
                    "receipt[0].chain.prev_receipt_sha256 must be None or 64 zero hex chars"
                )
        else:
            if not isinstance(prev, str) or not _is_hex_string(prev, 64):
                errors.append(
                    f"receipt[{i}].chain.prev_receipt_sha256 must be 64 hex chars"
                )
                continue
            prev_receipt = receipts[i - 1]
            if not isinstance(prev_receipt, dict):
                errors.append(f"receipt[{i - 1}] must be a dict to compute chain link")
                continue
            try:
                expected_prev = receipt_sha256(prev_receipt)
            except (TypeError, ValueError) as exc:
                errors.append(f"receipt[{i - 1}] canonical hash failed: {exc}")
                continue
            if not hmac.compare_digest(prev, expected_prev):
                errors.append(
                    f"receipt[{i}].chain.prev_receipt_sha256 mismatch "
                    f"(expected {expected_prev}, got {prev})"
                )

    ok = len(errors) == 0
    head_sha256: str | None = None
    if ok and isinstance(receipts[-1], dict):
        try:
            head_sha256 = receipt_sha256(receipts[-1])
        except (TypeError, ValueError) as exc:
            errors.append(f"receipt[{n - 1}] canonical hash failed: {exc}")
            ok = False

    return {
        "ok": ok,
        "length": n,
        "chain_head_sha256": head_sha256,
        "results": results,
        "errors": errors,
    }
