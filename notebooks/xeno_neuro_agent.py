#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""XENO-MIND v3: Local CPU Neuro-Symbolic Decision Agent (Q8H + KV-Fork + QUBO B&B).

Combines:
  - System-1: ``XLQ8HModel`` (Q8H-VNNI) + ``xlvks-v2`` ``Q4-SPEAR`` Pre-RoPE Gauge
    compressed KV snapshot + O(1) ``KVCowFork`` copy-on-write branching.
  - System-2: ``runtime/xl_qubo_bnb.h`` exact C99 Branch-and-Bound combinatorial
    solver tool-call (``certified=1``, sub-6 ms for ``NQ=24``).

Two CLI modes:
  1. ``--offline``: Fast (< 8 s), pure NumPy + gcc (zero torch/network).
     Uses compact compiled ``XLQ8HModel`` (D=128, NH=2, NKV=2, HD=64, FF=256, V=64, NL=2)
     + ``xlvks-v2`` ``Q4-SPEAR`` snapshot + COW KV-fork + 90-instance domain benchmark.
  2. ``--hf-model Qwen/Qwen3-0.6B``: Loads strictly from local HF cache
     (``local_files_only=True``, zero network downloads), streams into ``XLQ8HModel``
     via ``state_dict_to_q8h``, prefills the shared system prompt ONCE, saves/loads
     ``Q4-SPEAR`` snapshot, forks O(1) COW branches for ``portfolio``, ``placement``,
     and ``scheduling``, decodes real responses with honest JSON-parse vs fallback
     reporting, invokes ``xl_qubo_bnb.h``, and runs the 90-instance benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
for _p in (str(REPO_ROOT), str(NOTEBOOKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import models_xl  # noqa: E402
import models_xl_q8h  # noqa: E402
import xl_kv_snap  # noqa: E402
from xeno_qubo_sys2 import (  # noqa: E402
    QuboSolver,
    eval_qubo_mask,
    mask_to_bits,
    open_qubo_solver,
)

DOMAINS = ("portfolio", "placement", "scheduling")
NQ_LEVELS = (16, 20, 24)
INSTANCES_PER_NQ = 10
Q8_GROUP = 64
KVG_ROT_BLOCK = 64
KV_PAGE_SIZE = 16


# --------------------------------------------------------------------------
# Real Combinatorial Decision Domains (NQ in {16, 20, 24})
# --------------------------------------------------------------------------


@dataclass
class DomainInstance:
    domain: str
    nq: int
    instance_id: int
    seed: int
    target_total: int
    block_size: int
    block_target: int
    scores: np.ndarray          # linear reward / utility / preference (maximize)
    risk_or_comm: np.ndarray    # pairwise quadratic cost matrix (symmetric, 0 diag)
    conflicts: list[tuple[int, int]]
    conflict_mode: str          # "nand" (x_i + x_j <= 1) or "neq" (x_i != x_j)
    Q: np.ndarray               # symmetric QUBO matrix to MINIMIZE x^T Q x
    planted_feasible: np.ndarray
    penalty_card: float
    penalty_conflict: float


def _add_block_cardinality_penalty(
    Q: np.ndarray, indices: list[int], target: int, penalty: float
) -> None:
    """Add penalty * (sum_{i in indices} x_i - target)^2 (up to constant)."""
    for a in indices:
        Q[a, a] += penalty * float(1 - 2 * target)
    for idx_a, a in enumerate(indices):
        for b in indices[idx_a + 1 :]:
            Q[a, b] += penalty
            Q[b, a] += penalty


def generate_domain_instance(domain: str, nq: int, instance_id: int) -> DomainInstance:
    """Generate a guaranteed-feasible, quadratically coupled domain instance."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain: {domain!r}")
    if nq % 4 != 0 or nq < 8 or nq > 32:
        raise ValueError(f"nq must be a multiple of 4 in [8, 32], got {nq}")

    dom_idx = DOMAINS.index(domain) + 1
    seed = 202600 + dom_idx * 10000 + nq * 100 + instance_id
    rng = np.random.default_rng(seed)

    block_size = 4
    block_target = 2
    n_blk = nq // block_size
    target_total = n_blk * block_target

    Q = np.zeros((nq, nq), dtype=np.float64)
    risk_or_comm = np.zeros((nq, nq), dtype=np.float64)
    conflicts: list[tuple[int, int]] = []
    planted = np.zeros(nq, dtype=np.float64)

    if domain == "portfolio":
        # Select exactly 2 assets per 4-asset sector (total M = NQ // 2).
        # Maximize return - pairwise covariance risk subject to sector-conflict exclusions.
        conflict_mode = "nand"
        penalty_card = 6.0
        penalty_conflict = 5.0
        scores = rng.uniform(0.6, 2.6, size=nq)

        # Plant a guaranteed feasible portfolio of size 2 per sector.
        for g in range(n_blk):
            b = g * block_size
            chosen = rng.choice(block_size, size=block_target, replace=False)
            for k in chosen:
                planted[b + int(k)] = 1.0

        # Intra-sector covariance risk (symmetric, positive off-diagonal).
        for g in range(n_blk):
            b = g * block_size
            for a in range(block_size):
                for c in range(a + 1, block_size):
                    cov = float(rng.uniform(0.15, 0.85))
                    risk_or_comm[b + a, b + c] = cov
                    risk_or_comm[b + c, b + a] = cov
                    Q[b + a, b + c] += 0.5 * cov
                    Q[b + c, b + a] += 0.5 * cov

        # Intra-sector and cross-sector conflict pairs compatible with planted solution.
        conflict_set: set[tuple[int, int]] = set()
        for g in range(n_blk):
            b = g * block_size
            zeros = [b + k for k in range(block_size) if planted[b + k] < 0.5]
            ones = [b + k for k in range(block_size) if planted[b + k] > 0.5]
            # Exclude (zero, zero) or (zero, one) so greedy picking high returns hits traps.
            u, v = sorted((zeros[0], zeros[1]))
            conflict_set.add((u, v))
            if g + 1 < n_blk:
                nb = (g + 1) * block_size
                n_zeros = [nb + k for k in range(block_size) if planted[nb + k] < 0.5]
                ca, cb = sorted((ones[0], n_zeros[0]))
                conflict_set.add((ca, cb))
        conflicts = sorted(conflict_set)

        # Bias returns upward on a few conflicting assets so naive greedy breaks constraints.
        for u, v in conflicts[: min(3, len(conflicts))]:
            scores[u] = max(scores[u], float(rng.uniform(2.3, 2.7)))
            scores[v] = max(scores[v], float(rng.uniform(2.2, 2.6)))

        for i in range(nq):
            Q[i, i] -= scores[i]
        for u, v in conflicts:
            Q[u, v] += 0.5 * penalty_conflict
            Q[v, u] += 0.5 * penalty_conflict
        for g in range(n_blk):
            _add_block_cardinality_penalty(
                Q, [g * block_size + k for k in range(block_size)], block_target, penalty_card
            )

    elif domain == "placement":
        # Assign NQ microservices across primary Server A (x=1) and backup Server B (x=0).
        # Each 4-service rack/zone balances 2 on A and 2 on B (global capacity M = NQ // 2).
        # Anti-affinity pairs MUST reside on different servers (x_u != x_v).
        conflict_mode = "neq"
        penalty_card = 6.0
        penalty_conflict = 5.0
        scores = rng.uniform(0.5, 2.4, size=nq)

        for g in range(n_blk):
            b = g * block_size
            chosen = rng.choice(block_size, size=block_target, replace=False)
            for k in chosen:
                planted[b + int(k)] = 1.0

        conflict_set = set()
        for g in range(n_blk):
            b = g * block_size
            ones = [b + k for k in range(block_size) if planted[b + k] > 0.5]
            zeros = [b + k for k in range(block_size) if planted[b + k] < 0.5]
            # Intra-zone anti-affinity (guaranteed opposite in planted).
            conflict_set.add(tuple(sorted((ones[0], zeros[0]))))
            # Cross-zone anti-affinity (guaranteed opposite in planted).
            if g + 1 < n_blk:
                nb = (g + 1) * block_size
                n_zeros = [nb + k for k in range(block_size) if planted[nb + k] < 0.5]
                conflict_set.add(tuple(sorted((ones[1], n_zeros[1]))))
        conflicts = sorted(conflict_set)

        # Bias a few anti-affine pairs high so linear-score greedy places both on Server A.
        for u, v in conflicts[: min(3, len(conflicts))]:
            scores[u] = max(scores[u], float(rng.uniform(2.2, 2.5)))
            scores[v] = max(scores[v], float(rng.uniform(2.1, 2.4)))

        for i in range(nq):
            Q[i, i] -= scores[i]

        # Co-location communication cost penalty for splitting coupled service pairs:
        # comm * (x_u - x_v)^2 = comm * (x_u + x_v - 2 x_u x_v)
        for g in range(n_blk):
            b = g * block_size
            u, v = b + 0, b + 2
            comm = float(rng.uniform(0.2, 0.7))
            risk_or_comm[u, v] = comm
            risk_or_comm[v, u] = comm
            Q[u, u] += comm
            Q[v, v] += comm
            Q[u, v] -= comm
            Q[v, u] -= comm

        # Anti-affinity x_u != x_v penalty:
        # P * (x_u x_v + (1 - x_u)(1 - x_v)) = P * (1 - x_u - x_v + 2 x_u x_v)
        for u, v in conflicts:
            Q[u, u] -= penalty_conflict
            Q[v, v] -= penalty_conflict
            Q[u, v] += penalty_conflict
            Q[v, u] += penalty_conflict

        for g in range(n_blk):
            _add_block_cardinality_penalty(
                Q, [g * block_size + k for k in range(block_size)], block_target, penalty_card
            )

    else:
        # Scheduling: assign NQ on-call shifts in 4-shift day windows.
        # Each window requires exact coverage sum == 2, with zero consecutive-shift fatigue.
        conflict_mode = "nand"
        penalty_card = 6.0
        penalty_conflict = 5.0
        scores = rng.uniform(0.5, 2.2, size=nq)

        parity = int(instance_id % 2)
        for i in range(nq):
            if (i % 2) == parity:
                planted[i] = 1.0

        conflicts = [(i, i + 1) for i in range(nq - 1)]
        # Bias adjacent shifts high to expose greedy fatigue violations.
        for i in range(0, min(6, nq - 1), 2):
            scores[i] = max(scores[i], float(rng.uniform(2.0, 2.3)))
            scores[i + 1] = max(scores[i + 1], float(rng.uniform(2.0, 2.3)))

        for i in range(nq):
            Q[i, i] -= scores[i]
        for u, v in conflicts:
            Q[u, v] += 0.5 * penalty_conflict
            Q[v, u] += 0.5 * penalty_conflict
        for g in range(n_blk):
            _add_block_cardinality_penalty(
                Q, [g * block_size + k for k in range(block_size)], block_target, penalty_card
            )

    return DomainInstance(
        domain=domain,
        nq=nq,
        instance_id=instance_id,
        seed=seed,
        target_total=target_total,
        block_size=block_size,
        block_target=block_target,
        scores=scores,
        risk_or_comm=risk_or_comm,
        conflicts=conflicts,
        conflict_mode=conflict_mode,
        Q=Q,
        planted_feasible=planted,
        penalty_card=penalty_card,
        penalty_conflict=penalty_conflict,
    )


def check_feasibility(inst: DomainInstance, x: np.ndarray) -> tuple[bool, int, int]:
    """Return (is_feasible, cardinality_violations, conflict_violations)."""
    bits = (np.asarray(x) > 0.5).astype(np.int64)
    n_blk = inst.nq // inst.block_size
    card_viol = 0
    for g in range(n_blk):
        b = g * inst.block_size
        if int(bits[b : b + inst.block_size].sum()) != inst.block_target:
            card_viol += 1

    conf_viol = 0
    if inst.conflict_mode == "nand":
        for u, v in inst.conflicts:
            if bits[u] == 1 and bits[v] == 1:
                conf_viol += 1
    else:
        for u, v in inst.conflicts:
            if bits[u] == bits[v]:
                conf_viol += 1
    return (card_viol == 0 and conf_viol == 0), card_viol, conf_viol


def eval_qubo_x(Q: np.ndarray, x: np.ndarray) -> float:
    xv = np.asarray(x, dtype=np.float64)
    return float(xv @ Q @ xv)


def eval_net_utility(inst: DomainInstance, x: np.ndarray) -> float:
    """Domain-native objective (higher is better), ignoring hard constraint penalties."""
    xv = np.asarray(x, dtype=np.float64)
    lin = float(inst.scores @ xv)
    if inst.domain == "portfolio":
        quad = 0.5 * float(xv @ inst.risk_or_comm @ xv)
        return lin - quad
    if inst.domain == "placement":
        comm = 0.0
        for u in range(inst.nq):
            for v in range(u + 1, inst.nq):
                c = float(inst.risk_or_comm[u, v])
                if c != 0.0 and abs(xv[u] - xv[v]) > 0.5:
                    comm += c
        return lin - comm
    return lin


# --------------------------------------------------------------------------
# Agents: system1_greedy, local_search_16, neuro_symbolic_bnb
# --------------------------------------------------------------------------


def solve_system1_greedy(inst: DomainInstance) -> tuple[np.ndarray, float, float]:
    """Rank-score greedy picking top target_total items ignoring quadratic terms."""
    t0 = time.perf_counter()
    x = np.zeros(inst.nq, dtype=np.float64)
    top_idx = np.argsort(-inst.scores, kind="mergesort")[: inst.target_total]
    x[top_idx] = 1.0
    val = eval_qubo_x(inst.Q, x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return x, val, elapsed_ms


def solve_local_search_16(inst: DomainInstance) -> tuple[np.ndarray, float, float]:
    """16-restart steepest-descent 1-flip local search on x^T Q x."""
    t0 = time.perf_counter()
    Q = inst.Q
    nq = inst.nq
    diag = np.diag(Q)
    rng = np.random.default_rng(inst.seed + 7919)

    best_x = np.zeros(nq, dtype=np.float64)
    best_v = eval_qubo_x(Q, best_x)

    for r in range(16):
        if r == 0:
            x = np.zeros(nq, dtype=np.float64)
        elif r == 1:
            x = np.ones(nq, dtype=np.float64)
        else:
            x = rng.integers(0, 2, size=nq).astype(np.float64)

        cur_v = eval_qubo_x(Q, x)
        for _ in range(8 * nq):
            Qx = Q @ x
            field = diag + 2.0 * (Qx - diag * x)
            deltas = (1.0 - 2.0 * x) * field
            idx = int(np.argmin(deltas))
            if deltas[idx] < -1e-12 * (1.0 + abs(cur_v)):
                x[idx] = 1.0 - x[idx]
                cur_v += float(deltas[idx])
            else:
                break

        exact_v = eval_qubo_x(Q, x)
        if exact_v < best_v:
            best_v = exact_v
            best_x = x.copy()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_x, best_v, elapsed_ms


def solve_neuro_symbolic_bnb(
    solver: QuboSolver, inst: DomainInstance
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact System-2 tool call via runtime/xl_qubo_bnb.h."""
    res = solver.solve_qubo(inst.Q, nq=inst.nq, max_nodes=0)
    if res["rc"] != 0:
        raise RuntimeError(f"xl_qubo_solve_qubo failed rc={res['rc']} on {inst.domain} nq={inst.nq}")
    x = mask_to_bits(res["best_mask"], inst.nq)
    exact_q = eval_qubo_mask(inst.Q, res["best_mask"])
    if not math.isclose(exact_q, res["best_qubo"], rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(f"QUBO objective mismatch: c={res['best_qubo']} py={exact_q}")
    return x, res


# --------------------------------------------------------------------------
# 90-Instance Benchmark
# --------------------------------------------------------------------------


def run_domain_benchmark(solver: QuboSolver) -> dict[str, Any]:
    """Run all 90 instances (3 domains x NQ in {16,20,24} x 10 instances)."""
    per_domain: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    total = 0
    bnb_cert_ok = 0
    bnb_feas_ok = 0
    greedy_feas_ok = 0
    ls16_feas_ok = 0
    ls16_opt_match = 0
    greedy_opt_match = 0
    greedy_beats_bnb = 0
    ls16_beats_bnb = 0
    bnb_ms_all: list[float] = []
    bnb_ms_nq24: list[float] = []

    for domain in DOMAINS:
        by_nq: dict[str, Any] = {}
        d_records: list[dict[str, Any]] = []
        for nq in NQ_LEVELS:
            nq_records: list[dict[str, Any]] = []
            for inst_id in range(INSTANCES_PER_NQ):
                inst = generate_domain_instance(domain, nq, inst_id)
                # Sanity check planted feasible reference exists.
                pf_ok, pf_cv, pf_cf = check_feasibility(inst, inst.planted_feasible)
                if not pf_ok:
                    raise RuntimeError(
                        f"bug: planted vector infeasible for {domain} nq={nq} id={inst_id}: "
                        f"card={pf_cv} conf={pf_cf}"
                    )

                xg, vg, g_ms = solve_system1_greedy(inst)
                xls, vls, ls_ms = solve_local_search_16(inst)
                xb, bnb_res = solve_neuro_symbolic_bnb(solver, inst)
                vb = float(bnb_res["best_qubo"])

                g_feas, g_cv, g_cf = check_feasibility(inst, xg)
                ls_feas, ls_cv, ls_cf = check_feasibility(inst, xls)
                b_feas, b_cv, b_cf = check_feasibility(inst, xb)

                tol = 1e-9 * (1.0 + abs(vb))
                g_beat = vg < vb - tol
                ls_beat = vls < vb - tol
                g_opt = abs(vg - vb) <= tol
                ls_opt = abs(vls - vb) <= tol

                total += 1
                bnb_cert_ok += int(bnb_res["certified"] == 1)
                bnb_feas_ok += int(b_feas)
                greedy_feas_ok += int(g_feas)
                ls16_feas_ok += int(ls_feas)
                greedy_opt_match += int(g_opt)
                ls16_opt_match += int(ls_opt)
                greedy_beats_bnb += int(g_beat)
                ls16_beats_bnb += int(ls_beat)
                bnb_ms_all.append(float(bnb_res["elapsed_ms"]))
                if nq == 24:
                    bnb_ms_nq24.append(float(bnb_res["elapsed_ms"]))

                rec = {
                    "domain": domain,
                    "nq": nq,
                    "instance_id": inst_id,
                    "seed": inst.seed,
                    "greedy": {
                        "qubo": vg,
                        "net_utility": eval_net_utility(inst, xg),
                        "feasible": g_feas,
                        "card_viol": g_cv,
                        "conf_viol": g_cf,
                        "elapsed_ms": g_ms,
                    },
                    "local_search_16": {
                        "qubo": vls,
                        "net_utility": eval_net_utility(inst, xls),
                        "feasible": ls_feas,
                        "card_viol": ls_cv,
                        "conf_viol": ls_cf,
                        "elapsed_ms": ls_ms,
                        "matches_bnb_opt": ls_opt,
                    },
                    "neuro_symbolic_bnb": {
                        "qubo": vb,
                        "net_utility": eval_net_utility(inst, xb),
                        "best_mask": int(bnb_res["best_mask"]),
                        "certified": int(bnb_res["certified"]),
                        "feasible": b_feas,
                        "card_viol": b_cv,
                        "conf_viol": b_cf,
                        "elapsed_ms": float(bnb_res["elapsed_ms"]),
                        "nodes_visited": int(bnb_res["nodes_visited"]),
                        "states_pruned": int(bnb_res["states_pruned"]),
                    },
                }
                nq_records.append(rec)
                d_records.append(rec)
                records.append(rec)

            bnb_times = [r["neuro_symbolic_bnb"]["elapsed_ms"] for r in nq_records]
            by_nq[str(nq)] = {
                "count": len(nq_records),
                "bnb_certified": sum(r["neuro_symbolic_bnb"]["certified"] for r in nq_records),
                "bnb_feasible": sum(int(r["neuro_symbolic_bnb"]["feasible"]) for r in nq_records),
                "greedy_feasible": sum(int(r["greedy"]["feasible"]) for r in nq_records),
                "ls16_feasible": sum(int(r["local_search_16"]["feasible"]) for r in nq_records),
                "ls16_opt_match": sum(int(r["local_search_16"]["matches_bnb_opt"]) for r in nq_records),
                "bnb_mean_ms": float(np.mean(bnb_times)),
                "bnb_max_ms": float(np.max(bnb_times)),
                "bnb_mean_nodes": float(np.mean([r["neuro_symbolic_bnb"]["nodes_visited"] for r in nq_records])),
                "bnb_mean_pruned": float(np.mean([r["neuro_symbolic_bnb"]["states_pruned"] for r in nq_records])),
            }

        per_domain[domain] = {
            "count": len(d_records),
            "bnb_certified": sum(r["neuro_symbolic_bnb"]["certified"] for r in d_records),
            "bnb_feasible": sum(int(r["neuro_symbolic_bnb"]["feasible"]) for r in d_records),
            "greedy_feasible": sum(int(r["greedy"]["feasible"]) for r in d_records),
            "ls16_feasible": sum(int(r["local_search_16"]["feasible"]) for r in d_records),
            "ls16_opt_match": sum(int(r["local_search_16"]["matches_bnb_opt"]) for r in d_records),
            "bnb_mean_ms": float(np.mean([r["neuro_symbolic_bnb"]["elapsed_ms"] for r in d_records])),
            "bnb_max_ms": float(np.max([r["neuro_symbolic_bnb"]["elapsed_ms"] for r in d_records])),
            "by_nq": by_nq,
        }

    return {
        "total_instances": total,
        "domains": list(DOMAINS),
        "nq_levels": list(NQ_LEVELS),
        "instances_per_nq": INSTANCES_PER_NQ,
        "summary": {
            "bnb_certified": bnb_cert_ok,
            "bnb_certified_rate": bnb_cert_ok / total,
            "bnb_feasible": bnb_feas_ok,
            "bnb_feasible_rate": bnb_feas_ok / total,
            "greedy_feasible": greedy_feas_ok,
            "greedy_feasible_rate": greedy_feas_ok / total,
            "greedy_opt_match": greedy_opt_match,
            "ls16_feasible": ls16_feas_ok,
            "ls16_feasible_rate": ls16_feas_ok / total,
            "ls16_opt_match": ls16_opt_match,
            "ls16_opt_match_rate": ls16_opt_match / total,
            "greedy_beats_bnb": greedy_beats_bnb,
            "ls16_beats_bnb": ls16_beats_bnb,
            "bnb_mean_ms": float(np.mean(bnb_ms_all)),
            "bnb_max_ms": float(np.max(bnb_ms_all)),
            "bnb_nq24_mean_ms": float(np.mean(bnb_ms_nq24)),
            "bnb_nq24_max_ms": float(np.max(bnb_ms_nq24)),
        },
        "per_domain": per_domain,
    }


# --------------------------------------------------------------------------
# Tool-call Parsing (Honest Direct JSON vs Deterministic Schema Fallback)
# --------------------------------------------------------------------------


def parse_tool_call_honest(
    raw_text: str, default_domain: str, default_nq: int, default_target: int
) -> dict[str, Any]:
    """Attempt direct JSON tool-call extraction; fall back honestly if invalid."""
    candidates = re.findall(r"\{[^{}]*\}", raw_text, flags=re.DOTALL)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            tool = obj.get("tool")
            dom = obj.get("domain")
            nq = obj.get("nq")
            tgt = obj.get("target")
            if (
                isinstance(tool, str)
                and "qubo" in tool.lower()
                and isinstance(dom, str)
                and dom in DOMAINS
                and isinstance(nq, int)
                and nq == default_nq
                and isinstance(tgt, int)
                and tgt == default_target
            ):
                return {
                    "json_parse_ok": True,
                    "parser_used": "direct_json",
                    "raw_json_candidate": cand,
                    "parsed_call": {
                        "tool": tool,
                        "domain": dom,
                        "nq": nq,
                        "target": tgt,
                    },
                }

    return {
        "json_parse_ok": False,
        "parser_used": "deterministic_schema_fallback",
        "raw_json_candidate": candidates[0] if candidates else None,
        "parsed_call": {
            "tool": "qubo_bnb",
            "domain": default_domain,
            "nq": default_nq,
            "target": default_target,
        },
    }


# --------------------------------------------------------------------------
# KV Snapshot Metrics Helper
# --------------------------------------------------------------------------


def _kv_metrics(k_ref: np.ndarray, v_ref: np.ndarray, k_got: np.ndarray, v_got: np.ndarray) -> dict[str, float]:
    def _pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        rmse = float(np.sqrt(np.mean((af - bf) ** 2)))
        na = float(np.linalg.norm(af))
        nb = float(np.linalg.norm(bf))
        cos = float(np.dot(af, bf) / (na * nb)) if (na > 0.0 and nb > 0.0) else 1.0
        return rmse, cos

    k_rmse, k_cos = _pair(k_ref, k_got)
    v_rmse, v_cos = _pair(v_ref, v_got)
    return {
        "k_rmse": k_rmse,
        "k_cosine": k_cos,
        "v_rmse": v_rmse,
        "v_cosine": v_cos,
    }


def _save_load_q4_spear(
    model: Any, pos: int, snap_path: Path
) -> dict[str, Any]:
    k_ref = model.kc[:, :pos, :].copy()
    v_ref = model.vc[:, :pos, :].copy()
    raw_kv_bytes = int(k_ref.nbytes + v_ref.nbytes)
    raw_all_bytes = int(k_ref.nbytes + v_ref.nbytes + model.cc.nbytes)

    t0 = time.perf_counter()
    xl_kv_snap.save_kv_snap(
        snap_path,
        model,
        pos,
        codec="q4_spear",
        gauge_unwind=True,
        rot_block=KVG_ROT_BLOCK,
    )
    save_ms = (time.perf_counter() - t0) * 1000.0
    file_bytes = int(snap_path.stat().st_size)

    model.kc.fill(0.0)
    model.vc.fill(0.0)
    model.cc.fill(0.0)

    t1 = time.perf_counter()
    snap = xl_kv_snap.load_kv_snap(snap_path, model, verify_sha256=True)
    load_ms = (time.perf_counter() - t1) * 1000.0

    metrics = _kv_metrics(k_ref, v_ref, model.kc[:, :pos, :], model.vc[:, :pos, :])
    k_pack_b = int(snap.header.get("k_pack_bytes", 0))
    v_pack_b = int(snap.header.get("v_pack_bytes", 0))
    packed_kv_b = k_pack_b + v_pack_b
    return {
        "format": str(snap.header.get("format")),
        "codec": str(snap.header.get("codec")),
        "pos": int(snap.pos),
        "raw_kv_bytes": raw_kv_bytes,
        "raw_all_bytes": raw_all_bytes,
        "packed_kv_bytes": packed_kv_b,
        "file_bytes": file_bytes,
        "kv_pack_ratio": float(raw_kv_bytes / packed_kv_b) if packed_kv_b > 0 else 0.0,
        "file_compression_ratio": float(raw_all_bytes / file_bytes) if file_bytes > 0 else 0.0,
        "save_ms": save_ms,
        "load_ms": load_ms,
        **metrics,
    }


# --------------------------------------------------------------------------
# Offline Mode (compact XLQ8HModel + Q4-SPEAR + COW KV-fork + 90-instance bench)
# --------------------------------------------------------------------------


def run_offline_system1_trace(tmpdir: Path, solver: QuboSolver) -> dict[str, Any]:
    c = models_xl.Config(
        name="xeno-neuro-agent-offline",
        D=128,
        NH=2,
        NKV=2,
        HD=64,
        FF=256,
        V=64,
        NL=2,
        SMAX=128,
        bias=False,
        tied=True,
        eps=1e-5,
        theta=10000.0,
    )
    w_f32 = models_xl.random_weights(c, seed=42)
    qw = models_xl_q8h.f32_to_q8h(c, w_f32, group=Q8_GROUP)
    t_build0 = time.perf_counter()
    model = models_xl_q8h.XLQ8HModel(c, qw)
    build_ms = (time.perf_counter() - t_build0) * 1000.0
    try:
        sys_tokens = [((i * 7 + 3) % c.V) for i in range(40)]
        t0 = time.perf_counter()
        logits_sys = model.prefill(sys_tokens, start_pos=0, batched=True)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        top_sys_f32_ref_k = model.kc[:, : len(sys_tokens), :].copy()
        top_sys_f32_ref_v = model.vc[:, : len(sys_tokens), :].copy()

        snap_path = tmpdir / "offline_sys.xlvks"
        snap_info = _save_load_q4_spear(model, len(sys_tokens), snap_path)

        # Verify restored Q4-SPEAR cache produces finite logits and close continuation.
        root_cow = xl_kv_snap.KVCowFork.from_model(model, len(sys_tokens), page_size=KV_PAGE_SIZE)
        root_k_snap = model.kc[:, : len(sys_tokens), :].copy()
        root_v_snap = model.vc[:, : len(sys_tokens), :].copy()

        branches: list[dict[str, Any]] = []
        fork_times_us: list[float] = []
        decode_tok_s: list[float] = []
        for d_idx, domain in enumerate(DOMAINS):
            inst = generate_domain_instance(domain, 24, 0)
            tf0 = time.perf_counter_ns()
            branch = root_cow.fork()
            fork_us = (time.perf_counter_ns() - tf0) / 1000.0
            fork_times_us.append(fork_us)

            pos0 = branch.materialize(model)
            dom_tokens = [((d_idx * 13 + i * 5 + 1) % c.V) for i in range(12)]
            lg = model.prefill(dom_tokens, start_pos=pos0, batched=True)
            pos1 = pos0 + len(dom_tokens)
            branch.capture_from_model(model, pos1, start_pos=pos0)

            n_gen = 8
            td0 = time.perf_counter()
            gen_ids = model.generate_greedy(int(lg.argmax()), pos1, n_gen)
            gen_s = max(time.perf_counter() - td0, 1e-9)
            tps = float(len(gen_ids) / gen_s)
            decode_tok_s.append(tps)

            # Verify root COW pages were never mutated by branch writes.
            root_cow.materialize(model)
            root_intact = bool(
                np.array_equal(model.kc[:, : len(sys_tokens), :], root_k_snap)
                and np.array_equal(model.vc[:, : len(sys_tokens), :], root_v_snap)
            )
            branch.release()

            xb, bnb_res = solve_neuro_symbolic_bnb(solver, inst)
            feasible, cv, cf = check_feasibility(inst, xb)
            branches.append(
                {
                    "domain": domain,
                    "nq": 24,
                    "fork_us": fork_us,
                    "decode_tokens": len(gen_ids),
                    "decode_tok_s": tps,
                    "root_kv_intact": root_intact,
                    "bnb_certified": int(bnb_res["certified"]),
                    "bnb_feasible": feasible,
                    "bnb_card_viol": cv,
                    "bnb_conf_viol": cf,
                    "bnb_elapsed_ms": float(bnb_res["elapsed_ms"]),
                    "bnb_qubo": float(bnb_res["best_qubo"]),
                }
            )

        # Verify restored Q4-SPEAR matches reference KV before snapshot with high cosine.
        k_cos_ref = float(
            np.dot(top_sys_f32_ref_k.ravel(), root_k_snap.ravel())
            / (np.linalg.norm(top_sys_f32_ref_k) * np.linalg.norm(root_k_snap) + 1e-12)
        )
        v_cos_ref = float(
            np.dot(top_sys_f32_ref_v.ravel(), root_v_snap.ravel())
            / (np.linalg.norm(top_sys_f32_ref_v) * np.linalg.norm(root_v_snap) + 1e-12)
        )
        cow_page_copies = root_cow.cow_page_copies
        pool_pages = root_cow.pool_page_count
        root_cow.release()

        return {
            "config": {
                "name": c.name,
                "D": c.D,
                "NH": c.NH,
                "NKV": c.NKV,
                "HD": c.HD,
                "FF": c.FF,
                "V": c.V,
                "NL": c.NL,
                "SMAX": c.SMAX,
                "q8_group": Q8_GROUP,
                "use_vnni": bool(model.use_vnni),
            },
            "build_ms": build_ms,
            "sys_prompt_tokens": len(sys_tokens),
            "prefill_ms": prefill_ms,
            "sys_logits_finite": bool(np.all(np.isfinite(logits_sys))),
            "kv_snap_q4_spear": snap_info,
            "kv_restore_ref_k_cos": k_cos_ref,
            "kv_restore_ref_v_cos": v_cos_ref,
            "cow_fork_mean_us": float(np.mean(fork_times_us)),
            "cow_fork_max_us": float(np.max(fork_times_us)),
            "cow_page_copies": int(cow_page_copies),
            "cow_pool_pages": int(pool_pages),
            "decode_mean_tok_s": float(np.mean(decode_tok_s)),
            "branches": branches,
        }
    finally:
        model.close()


# --------------------------------------------------------------------------
# Real Local HF Qwen3-0.6B Mode (Strictly local_files_only=True)
# --------------------------------------------------------------------------


def _resolve_local_hf_snapshot(model_id: str) -> Path:
    cache_name = "models--" + model_id.replace("/", "--")
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_name
    snaps_dir = hub_root / "snapshots"
    if not snaps_dir.is_dir():
        raise FileNotFoundError(
            f"Local HuggingFace cache missing for {model_id!r}: {snaps_dir} does not exist. "
            "Refusing network download (local_files_only=True)."
        )
    candidates = sorted(p for p in snaps_dir.iterdir() if p.is_dir() and (p / "config.json").is_file())
    if not candidates:
        raise FileNotFoundError(
            f"No valid snapshot directory found under {snaps_dir} for {model_id!r}."
        )
    snap = candidates[-1]
    for req in ("config.json", "model.safetensors", "tokenizer.json"):
        p = snap / req
        if not p.is_file() or not p.exists():
            raise FileNotFoundError(f"Missing or broken cache file for {model_id!r}: {p}")
    return snap


def _build_domain_prompt(inst: DomainInstance) -> str:
    top_k = np.argsort(-inst.scores)[:4].tolist()
    top_scores = [round(float(inst.scores[i]), 2) for i in top_k]
    sample_conf = inst.conflicts[:4]
    if inst.domain == "portfolio":
        desc = (
            f"Select exactly {inst.target_total} assets out of {inst.nq} "
            f"({inst.block_target} per {inst.block_size}-asset sector). "
            f"Top return indices={top_k} returns={top_scores}; "
            f"sector conflicts={sample_conf} ({len(inst.conflicts)} total)."
        )
    elif inst.domain == "placement":
        desc = (
            f"Assign {inst.nq} microservices across servers A/B "
            f"({inst.block_target} on A per {inst.block_size}-service zone, total {inst.target_total}). "
            f"Top utility indices={top_k} utilities={top_scores}; "
            f"anti-affinity pairs={sample_conf} ({len(inst.conflicts)} total)."
        )
    else:
        desc = (
            f"Schedule {inst.nq} on-call shifts "
            f"({inst.block_target} per {inst.block_size}-shift window, total {inst.target_total}). "
            f"Top preference indices={top_k} prefs={top_scores}; "
            f"consecutive-shift fatigue pairs={len(inst.conflicts)}."
        )
    return (
        f"Domain: {inst.domain}\n"
        f"{desc}\n"
        f'Emit ONLY: {{"tool":"qubo_bnb","domain":"{inst.domain}","nq":{inst.nq},"target":{inst.target_total}}}'
    )


def run_hf_qwen3_trace(
    model_id: str, tmpdir: Path, solver: QuboSolver, *, max_new_tokens: int = 40
) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    snap_dir = _resolve_local_hf_snapshot(model_id)

    try:
        import torch  # noqa: F401
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(f"Missing required packages for --hf-model: {exc}") from exc

    t_load0 = time.perf_counter()
    hf_cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    sd = load_file(str(snap_dir / "model.safetensors"), device="cpu")
    sd_load_ms = (time.perf_counter() - t_load0) * 1000.0

    class _CfgWrap:
        config = hf_cfg

    c = models_xl.config_from_hf(_CfgWrap())
    c = models_xl.config_from_state_dict(c, sd)
    c.SMAX = 256
    c.name = model_id

    t_q8h0 = time.perf_counter()
    qw = models_xl_q8h.state_dict_to_q8h(c, sd, group=Q8_GROUP)
    q8h_pack_ms = (time.perf_counter() - t_q8h0) * 1000.0
    del sd
    gc.collect()

    n_threads = max(1, os.cpu_count() or 1)
    t_comp0 = time.perf_counter()
    model = models_xl_q8h.XLQ8HModel(c, qw, openmp=True, threads=n_threads)
    compile_ms = (time.perf_counter() - t_comp0) * 1000.0

    q8h_bytes = int(qw.wq.nbytes + qw.ws.nbytes + qw.wf.nbytes)
    safetensors_bytes = int((snap_dir / "model.safetensors").stat().st_size)

    try:
        sys_prompt = (
            "<|im_start|>system\n"
            "You are a neuro-symbolic decision agent. For combinatorial optimization queries, "
            "respond ONLY with a single valid JSON tool call object of the form "
            '{"tool":"qubo_bnb","domain":"<portfolio|placement|scheduling>","nq":<int>,"target":<int>} '
            "with no markdown or explanation.<|im_end|>\n"
        )
        sys_ids: list[int] = tokenizer.encode(sys_prompt, add_special_tokens=False)
        if len(sys_ids) >= c.SMAX - 64:
            raise RuntimeError(f"system prompt too long ({len(sys_ids)} toks) for SMAX={c.SMAX}")

        t_pf0 = time.perf_counter()
        model.prefill(sys_ids, start_pos=0, batched=True)
        sys_prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        snap_path = tmpdir / "qwen3_sys.xlvks"
        snap_info = _save_load_q4_spear(model, len(sys_ids), snap_path)

        root_cow = xl_kv_snap.KVCowFork.from_model(model, len(sys_ids), page_size=KV_PAGE_SIZE)
        root_k_snap = model.kc[:, : len(sys_ids), :].copy()
        root_v_snap = model.vc[:, : len(sys_ids), :].copy()

        eos_ids = {151645, 151643}
        if tokenizer.eos_token_id is not None:
            eos_ids.add(int(tokenizer.eos_token_id))

        branches: list[dict[str, Any]] = []
        fork_times_us: list[float] = []
        decode_tps_list: list[float] = []
        direct_json_ok = 0

        for domain in DOMAINS:
            inst = generate_domain_instance(domain, 24, 0)
            user_text = (
                "<|im_start|>user\n"
                + _build_domain_prompt(inst)
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            dom_ids: list[int] = tokenizer.encode(user_text, add_special_tokens=False)
            if len(sys_ids) + len(dom_ids) + max_new_tokens > c.SMAX:
                raise RuntimeError(
                    f"prompt+decode ({len(sys_ids)}+{len(dom_ids)}+{max_new_tokens}) exceeds SMAX={c.SMAX}"
                )

            tf0 = time.perf_counter_ns()
            branch = root_cow.fork()
            fork_us = (time.perf_counter_ns() - tf0) / 1000.0
            fork_times_us.append(fork_us)

            pos0 = branch.materialize(model)
            tp0 = time.perf_counter()
            lg = model.prefill(dom_ids, start_pos=pos0, batched=True)
            dom_prefill_ms = (time.perf_counter() - tp0) * 1000.0
            pos = pos0 + len(dom_ids)
            branch.capture_from_model(model, pos, start_pos=pos0)

            gen_ids: list[int] = []
            cur_tok = int(lg.argmax())
            td0 = time.perf_counter()
            for step_i in range(max_new_tokens):
                if cur_tok in eos_ids:
                    break
                gen_ids.append(cur_tok)
                if step_i + 1 >= max_new_tokens:
                    break
                lg_next = model.step(cur_tok, pos)
                pos += 1
                cur_tok = int(lg_next.argmax())
            decode_s = max(time.perf_counter() - td0, 1e-9)
            tps = float(len(gen_ids) / decode_s) if gen_ids else 0.0
            decode_tps_list.append(tps)

            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            parse_info = parse_tool_call_honest(
                raw_text,
                default_domain=domain,
                default_nq=inst.nq,
                default_target=inst.target_total,
            )
            direct_json_ok += int(parse_info["json_parse_ok"])

            # Verify root COW KV pages remain untouched.
            root_cow.materialize(model)
            root_intact = bool(
                np.array_equal(model.kc[:, : len(sys_ids), :], root_k_snap)
                and np.array_equal(model.vc[:, : len(sys_ids), :], root_v_snap)
            )
            branch.release()

            # Execute exact System-2 B&B tool call.
            xb, bnb_res = solve_neuro_symbolic_bnb(solver, inst)
            feasible, cv, cf = check_feasibility(inst, xb)
            xg, vg, _ = solve_system1_greedy(inst)
            g_feas, g_cv, g_cf = check_feasibility(inst, xg)

            branches.append(
                {
                    "domain": domain,
                    "nq": inst.nq,
                    "target": inst.target_total,
                    "dom_prompt_tokens": len(dom_ids),
                    "dom_prefill_ms": dom_prefill_ms,
                    "fork_us": fork_us,
                    "generated_tokens": len(gen_ids),
                    "decode_elapsed_ms": decode_s * 1000.0,
                    "decode_tok_s": tps,
                    "raw_decoded_text": raw_text,
                    "tool_call_parse": parse_info,
                    "root_kv_intact": root_intact,
                    "system2_bnb": {
                        "qubo": float(bnb_res["best_qubo"]),
                        "net_utility": eval_net_utility(inst, xb),
                        "best_mask": int(bnb_res["best_mask"]),
                        "certified": int(bnb_res["certified"]),
                        "feasible": feasible,
                        "card_viol": cv,
                        "conf_viol": cf,
                        "elapsed_ms": float(bnb_res["elapsed_ms"]),
                        "nodes_visited": int(bnb_res["nodes_visited"]),
                        "states_pruned": int(bnb_res["states_pruned"]),
                    },
                    "greedy_baseline": {
                        "qubo": vg,
                        "net_utility": eval_net_utility(inst, xg),
                        "feasible": g_feas,
                        "card_viol": g_cv,
                        "conf_viol": g_cf,
                    },
                }
            )

        cow_page_copies = root_cow.cow_page_copies
        cow_pool_pages = root_cow.pool_page_count
        root_cow.release()

        return {
            "model_id": model_id,
            "local_snapshot_dir": str(snap_dir),
            "local_files_only": True,
            "config": {
                "D": c.D,
                "NH": c.NH,
                "NKV": c.NKV,
                "HD": c.HD,
                "FF": c.FF,
                "V": c.V,
                "NL": c.NL,
                "SMAX": c.SMAX,
                "qk_norm": bool(c.qk_norm),
                "tied": bool(c.tied),
                "q8_group": Q8_GROUP,
                "use_vnni": bool(model.use_vnni),
                "openmp": bool(model.openmp),
                "threads": n_threads,
            },
            "weights": {
                "safetensors_bytes": safetensors_bytes,
                "q8h_bytes": q8h_bytes,
                "sd_load_ms": sd_load_ms,
                "q8h_pack_ms": q8h_pack_ms,
                "compile_ms": compile_ms,
            },
            "sys_prompt_tokens": len(sys_ids),
            "sys_prefill_ms": sys_prefill_ms,
            "kv_snap_q4_spear": snap_info,
            "cow_fork_mean_us": float(np.mean(fork_times_us)),
            "cow_fork_max_us": float(np.max(fork_times_us)),
            "cow_page_copies": int(cow_page_copies),
            "cow_pool_pages": int(cow_pool_pages),
            "decode_mean_tok_s": float(np.mean(decode_tps_list)),
            "direct_json_parse_count": direct_json_ok,
            "direct_json_parse_total": len(branches),
            "branches": branches,
        }
    finally:
        model.close()


# --------------------------------------------------------------------------
# CLI Entrypoint
# --------------------------------------------------------------------------


def run_agent(
    *,
    offline: bool = True,
    hf_model: str | None = None,
    json_out: str | Path | None = None,
    max_new_tokens: int = 40,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    td = tempfile.mkdtemp(prefix="xeno_neuro_agent_")
    tmpdir = Path(td)
    try:
        with open_qubo_solver() as solver:
            offline_bench = run_domain_benchmark(solver)
            payload: dict[str, Any] = {
                "mode": "hf_qwen3" if hf_model else "offline",
                "offline_benchmark": offline_bench,
            }
            if hf_model:
                payload["hf_qwen3_trace"] = run_hf_qwen3_trace(
                    hf_model, tmpdir, solver, max_new_tokens=max_new_tokens
                )
            elif offline:
                payload["offline_system1_trace"] = run_offline_system1_trace(tmpdir, solver)
            payload["total_elapsed_s"] = float(time.perf_counter() - t_total0)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if json_out is not None:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="XENO-MIND v3 Neuro-Symbolic Agent (Q8H + Q4-SPEAR KV-Fork + QUBO B&B)"
    )
    parser.add_argument("--offline", action="store_true", help="Run pure numpy+gcc offline mode")
    parser.add_argument(
        "--hf-model",
        type=str,
        default=None,
        help="Run with local cached HF model (e.g. Qwen/Qwen3-0.6B); zero network downloads",
    )
    parser.add_argument("--json", type=str, default=None, help="Output JSON report path")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="Max decoded tokens per branch")
    args = parser.parse_args(argv)

    if not args.offline and not args.hf_model:
        args.offline = True

    res = run_agent(
        offline=bool(args.offline),
        hf_model=args.hf_model,
        json_out=args.json,
        max_new_tokens=args.max_new_tokens,
    )

    sm = res["offline_benchmark"]["summary"]
    print(
        f"[bench] n={res['offline_benchmark']['total_instances']} "
        f"bnb_cert={sm['bnb_certified']}/{res['offline_benchmark']['total_instances']} "
        f"bnb_feas={sm['bnb_feasible']}/{res['offline_benchmark']['total_instances']} "
        f"greedy_feas={sm['greedy_feasible']}/{res['offline_benchmark']['total_instances']} "
        f"ls16_opt={sm['ls16_opt_match']}/{res['offline_benchmark']['total_instances']} "
        f"greedy_beats={sm['greedy_beats_bnb']} ls16_beats={sm['ls16_beats_bnb']} "
        f"nq24_mean={sm['bnb_nq24_mean_ms']:.3f}ms nq24_max={sm['bnb_nq24_max_ms']:.3f}ms"
    )
    if "offline_system1_trace" in res:
        tr = res["offline_system1_trace"]
        kv = tr["kv_snap_q4_spear"]
        print(
            f"[offline-s1] vnni={tr['config']['use_vnni']} "
            f"kv_pack_ratio={kv['kv_pack_ratio']:.2f}x file_ratio={kv['file_compression_ratio']:.2f}x "
            f"save={kv['save_ms']:.2f}ms load={kv['load_ms']:.2f}ms "
            f"fork_mean={tr['cow_fork_mean_us']:.1f}us decode_mean={tr['decode_mean_tok_s']:.1f}tok/s"
        )
    if "hf_qwen3_trace" in res:
        tr = res["hf_qwen3_trace"]
        kv = tr["kv_snap_q4_spear"]
        print(
            f"[hf-qwen3] vnni={tr['config']['use_vnni']} threads={tr['config']['threads']} "
            f"kv_pack_ratio={kv['kv_pack_ratio']:.2f}x file_ratio={kv['file_compression_ratio']:.2f}x "
            f"save={kv['save_ms']:.2f}ms load={kv['load_ms']:.2f}ms "
            f"fork_mean={tr['cow_fork_mean_us']:.1f}us decode_mean={tr['decode_mean_tok_s']:.2f}tok/s "
            f"direct_json={tr['direct_json_parse_count']}/{tr['direct_json_parse_total']}"
        )
        for b in tr["branches"]:
            print(
                f"  - {b['domain']:10s}: tok/s={b['decode_tok_s']:.2f} "
                f"parse={b['tool_call_parse']['parser_used']} "
                f"bnb_cert={b['system2_bnb']['certified']} feas={b['system2_bnb']['feasible']} "
                f"ms={b['system2_bnb']['elapsed_ms']:.3f} "
                f"raw={b['raw_decoded_text']!r}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
