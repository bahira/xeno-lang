#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""System-2 Multi-Constraint Reasoning Branch Selection via exact C99 QUBO/Ising B&B."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "runtime"
HEADER_PATH = RUNTIME_DIR / "xl_qubo_bnb.h"

WRAPPER_SRC = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <time.h>
#include "xl_qubo_bnb.h"

static double xl_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int xl_wrap_solve_ising(const double *h, const double *J_flat, int nq,
                        uint64_t max_nodes, xl_qubo_result_t *out,
                        double *elapsed_ms) {
    double t0 = xl_now_ms();
    int rc = xl_qubo_solve_ising(h, J_flat, nq, max_nodes, out);
    if (elapsed_ms) {
        *elapsed_ms = xl_now_ms() - t0;
    }
    return rc;
}

int xl_wrap_solve_qubo(const double *q_flat, int nq,
                       uint64_t max_nodes, xl_qubo_result_t *out,
                       double *elapsed_ms) {
    double t0 = xl_now_ms();
    int rc = xl_qubo_solve_qubo(q_flat, nq, max_nodes, out);
    if (elapsed_ms) {
        *elapsed_ms = xl_now_ms() - t0;
    }
    return rc;
}
"""


class XLQuboResult(ctypes.Structure):
    _fields_ = [
        ("best_mask", ctypes.c_uint64),
        ("best_energy", ctypes.c_double),
        ("best_qubo", ctypes.c_double),
        ("nodes_visited", ctypes.c_uint64),
        ("states_pruned", ctypes.c_uint64),
        ("certified", ctypes.c_int),
    ]


class QuboSolver:
    """Thin ctypes handle around a compiled temporary libxl_qubo_bnb.so."""

    def __init__(self, so_path: Path) -> None:
        self._lib = ctypes.CDLL(str(so_path))
        dbl_ptr = ctypes.POINTER(ctypes.c_double)
        res_ptr = ctypes.POINTER(XLQuboResult)

        self._lib.xl_wrap_solve_ising.argtypes = [
            dbl_ptr,
            dbl_ptr,
            ctypes.c_int,
            ctypes.c_uint64,
            res_ptr,
            dbl_ptr,
        ]
        self._lib.xl_wrap_solve_ising.restype = ctypes.c_int

        self._lib.xl_wrap_solve_qubo.argtypes = [
            dbl_ptr,
            ctypes.c_int,
            ctypes.c_uint64,
            res_ptr,
            dbl_ptr,
        ]
        self._lib.xl_wrap_solve_qubo.restype = ctypes.c_int

    def solve_ising(
        self,
        h: np.ndarray | None,
        J: np.ndarray | None,
        nq: int | None = None,
        max_nodes: int = 0,
    ) -> dict[str, Any]:
        if h is not None:
            h_arr = np.ascontiguousarray(h, dtype=np.float64)
            if nq is None:
                nq = int(h_arr.shape[0])
            h_ptr = h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            h_arr = None
            h_ptr = ctypes.POINTER(ctypes.c_double)()

        if J is not None:
            j_arr = np.ascontiguousarray(J, dtype=np.float64)
            if nq is None:
                nq = int(j_arr.shape[0])
            j_ptr = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            j_arr = None
            j_ptr = ctypes.POINTER(ctypes.c_double)()

        if nq is None:
            raise ValueError("nq must be provided when h and J are None")

        res = XLQuboResult()
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.xl_wrap_solve_ising(
            h_ptr,
            j_ptr,
            int(nq),
            ctypes.c_uint64(max_nodes),
            ctypes.byref(res),
            ctypes.byref(elapsed),
        )
        return {
            "rc": int(rc),
            "best_mask": int(res.best_mask),
            "best_energy": float(res.best_energy),
            "best_qubo": float(res.best_qubo),
            "nodes_visited": int(res.nodes_visited),
            "states_pruned": int(res.states_pruned),
            "certified": int(res.certified),
            "elapsed_ms": float(elapsed.value),
        }

    def solve_qubo(
        self,
        Q: np.ndarray | None,
        nq: int | None = None,
        max_nodes: int = 0,
    ) -> dict[str, Any]:
        if Q is not None:
            q_arr = np.ascontiguousarray(Q, dtype=np.float64)
            if nq is None:
                nq = int(q_arr.shape[0])
            q_ptr = q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            q_arr = None
            q_ptr = ctypes.POINTER(ctypes.c_double)()

        if nq is None:
            raise ValueError("nq must be provided when Q is None")

        res = XLQuboResult()
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.xl_wrap_solve_qubo(
            q_ptr,
            int(nq),
            ctypes.c_uint64(max_nodes),
            ctypes.byref(res),
            ctypes.byref(elapsed),
        )
        return {
            "rc": int(rc),
            "best_mask": int(res.best_mask),
            "best_energy": float(res.best_energy),
            "best_qubo": float(res.best_qubo),
            "nodes_visited": int(res.nodes_visited),
            "states_pruned": int(res.states_pruned),
            "certified": int(res.certified),
            "elapsed_ms": float(elapsed.value),
        }


@contextlib.contextmanager
def open_qubo_solver(extra_cflags: list[str] | None = None) -> Iterator[QuboSolver]:
    """Compile wrapper around runtime/xl_qubo_bnb.h into a temp dir and clean up."""
    with tempfile.TemporaryDirectory(prefix="xl_qubo_bnb_") as tmp:
        tmp_path = Path(tmp)
        c_path = tmp_path / "xl_qubo_wrap.c"
        so_path = tmp_path / "libxl_qubo_wrap.so"
        c_path.write_text(WRAPPER_SRC, encoding="utf-8")

        cmd = [
            "gcc",
            "-O3",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{RUNTIME_DIR}",
            *(extra_cflags or []),
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile xl_qubo_bnb wrapper:\nCMD: {' '.join(cmd)}\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        yield QuboSolver(so_path)


def mask_to_bits(mask: int, nq: int) -> np.ndarray:
    return np.array([(mask >> i) & 1 for i in range(nq)], dtype=np.float64)


def eval_qubo_mask(Q: np.ndarray, mask: int) -> float:
    nq = Q.shape[0]
    x = mask_to_bits(mask, nq)
    return float(x @ Q @ x)


def eval_ising_mask(h: np.ndarray, J: np.ndarray, mask: int) -> float:
    nq = h.shape[0]
    J_sym = 0.5 * (J + J.T)
    np.fill_diagonal(J_sym, 0.0)
    z = np.array([-1.0 if ((mask >> i) & 1) else 1.0 for i in range(nq)], dtype=np.float64)
    return float(h @ z + 0.5 * (z @ J_sym @ z))


def brute_force_ising(h: np.ndarray, J: np.ndarray, chunk_size: int = 65536) -> tuple[int, float]:
    """Vectorized NumPy brute-force Ising ground state oracle."""
    nq = int(h.shape[0])
    total = 1 << nq
    J_sym = 0.5 * (J + J.T)
    np.fill_diagonal(J_sym, 0.0)
    shifts = np.arange(nq, dtype=np.uint32)

    best_e = math.inf
    best_m = 0
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        masks = np.arange(start, end, dtype=np.uint32)
        bits = ((masks[:, None] >> shifts[None, :]) & 1).astype(np.float64)
        z = 1.0 - 2.0 * bits
        lin = z @ h
        quad = 0.5 * np.einsum("bi,ij,bj->b", z, J_sym, z, optimize=True)
        e = lin + quad
        idx = int(np.argmin(e))
        val = float(e[idx])
        if val < best_e:
            best_e = val
            best_m = int(masks[idx])
    return best_m, best_e


def brute_force_qubo(Q: np.ndarray, chunk_size: int = 65536) -> tuple[int, float]:
    """Vectorized NumPy brute-force QUBO minimum oracle."""
    nq = int(Q.shape[0])
    total = 1 << nq
    Q_sym = 0.5 * (Q + Q.T)
    shifts = np.arange(nq, dtype=np.uint32)

    best_v = math.inf
    best_m = 0
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        masks = np.arange(start, end, dtype=np.uint32)
        x = ((masks[:, None] >> shifts[None, :]) & 1).astype(np.float64)
        vals = np.einsum("bi,ij,bj->b", x, Q_sym, x, optimize=True)
        idx = int(np.argmin(vals))
        val = float(vals[idx])
        if val < best_v:
            best_v = val
            best_m = int(masks[idx])
    return best_m, best_v


def build_sys2_qubo(
    nq: int,
    target_m: int,
    rng: np.random.Generator,
    conflict_prob: float = 0.30,
    conflict_penalty: float = 10.0,
    lambda_card: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build a System-2 multi-constraint branch selection QUBO instance.

    Objective minimized:
      E(x) = -sum_i r_i x_i + sum_{i<j} pen_ij x_i x_j + lambda_card * (sum_i x_i - M)^2
    Q stores the quadratic form without the constant lambda_card * M^2, so:
      true_obj(x) = x^T Q x + lambda_card * M^2.
    """
    rewards = rng.uniform(1.0, 5.0, size=nq)
    pen = np.zeros((nq, nq), dtype=np.float64)

    for i in range(nq):
        for j in range(i + 1, nq):
            if rng.random() < conflict_prob:
                p = conflict_penalty * rng.uniform(0.8, 1.4)
                pen[i, j] = p
                pen[j, i] = p

    # Ensure at least one conflict among the top-M unary reward branches so
    # naive greedy top-M genuinely faces multi-constraint contention.
    top_m = np.argsort(-rewards)[:target_m]
    has_top_conflict = False
    for a in range(len(top_m)):
        for b in range(a + 1, len(top_m)):
            if pen[top_m[a], top_m[b]] > 0.0:
                has_top_conflict = True
                break
        if has_top_conflict:
            break
    if not has_top_conflict and len(top_m) >= 2:
        i0, i1 = int(top_m[0]), int(top_m[1])
        p = conflict_penalty * 1.2
        pen[i0, i1] = p
        pen[i1, i0] = p

    # Ensure at least one guaranteed feasible subset of size target_m with zero
    # mutual conflicts by clearing conflicts inside a planted witness set.
    witness = rng.choice(nq, size=target_m, replace=False)
    for a in range(len(witness)):
        for b in range(a + 1, len(witness)):
            pen[witness[a], witness[b]] = 0.0
            pen[witness[b], witness[a]] = 0.0

    Q = np.zeros((nq, nq), dtype=np.float64)
    for i in range(nq):
        Q[i, i] = -rewards[i] + lambda_card * (1.0 - 2.0 * float(target_m))
        for j in range(i + 1, nq):
            Q[i, j] = pen[i, j] + 2.0 * lambda_card

    return Q, rewards, pen, float(lambda_card)


def check_constraints(mask: int, pen: np.ndarray, target_m: int) -> tuple[int, int, bool]:
    nq = pen.shape[0]
    chosen = [i for i in range(nq) if (mask >> i) & 1]
    n_conflicts = 0
    for a in range(len(chosen)):
        for b in range(a + 1, len(chosen)):
            if pen[chosen[a], chosen[b]] > 0.0:
                n_conflicts += 1
    feasible = (len(chosen) == target_m) and (n_conflicts == 0)
    return len(chosen), n_conflicts, feasible


def greedy_top_m(Q: np.ndarray, rewards: np.ndarray, target_m: int) -> tuple[int, float]:
    top_idx = np.argsort(-rewards)[:target_m]
    mask = 0
    for i in top_idx:
        mask |= 1 << int(i)
    return mask, eval_qubo_mask(Q, mask)


def local_search_16(Q: np.ndarray, seed: int = 12345) -> tuple[int, float]:
    """16-restart deterministic greedy 1-flip local search directly on exact QUBO."""
    nq = int(Q.shape[0])
    Q_sym_off = Q + Q.T
    np.fill_diagonal(Q_sym_off, 0.0)
    diag = np.diag(Q).copy()

    rng = np.random.default_rng(seed)
    best_mask = 0
    best_val = math.inf

    for r in range(16):
        if r == 0:
            x = np.zeros(nq, dtype=np.float64)
        elif r == 1:
            x = np.ones(nq, dtype=np.float64)
        else:
            x = rng.integers(0, 2, size=nq).astype(np.float64)

        cur_val = float(x @ Q @ x)
        for _ in range(64 * nq):
            # Flipping x_i: delta_x_i = (1 - 2 * x_i)
            # delta_E_i = delta_x_i * (Q_ii + sum_{j!=i} (Q_ij + Q_ji) * x_j)
            dx = 1.0 - 2.0 * x
            grad = diag + Q_sym_off @ x
            deltas = dx * grad
            best_i = int(np.argmin(deltas))
            best_delta = float(deltas[best_i])
            if best_delta >= -1e-12 * (1.0 + abs(cur_val)):
                break
            x[best_i] = 1.0 - x[best_i]
            cur_val += best_delta

        mask = 0
        for i in range(nq):
            if x[i] > 0.5:
                mask |= 1 << i
        exact_val = eval_qubo_mask(Q, mask)
        if exact_val < best_val:
            best_val = exact_val
            best_mask = mask

    return best_mask, best_val


def run_benchmark_suite(
    solver: QuboSolver,
    seed: int = 20261231,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    configs = [
        {"nq": 16, "target_m": 4, "n_instances": 20, "verify_bf": True, "max_nodes": 50_000_000},
        {"nq": 20, "target_m": 5, "n_instances": 10, "verify_bf": True, "max_nodes": 50_000_000},
        {"nq": 24, "target_m": 6, "n_instances": 10, "verify_bf": False, "max_nodes": 50_000_000},
    ]

    results_by_nq: dict[str, Any] = {}
    for cfg in configs:
        nq = cfg["nq"]
        target_m = cfg["target_m"]
        n_inst = cfg["n_instances"]
        verify_bf = cfg["verify_bf"]
        max_nodes = cfg["max_nodes"]
        total_states = 1 << nq

        times_ms: list[float] = []
        nodes_list: list[int] = []
        prune_pcts: list[float] = []
        certified_count = 0
        bf_matches = 0
        bf_times_ms: list[float] = []
        bnb_feasible = 0
        greedy_feasible = 0
        ls_feasible = 0
        greedy_gaps: list[float] = []
        ls_gaps: list[float] = []
        greedy_beats_bnb = 0
        ls_beats_bnb = 0

        for idx in range(n_inst):
            Q, rewards, pen, lam = build_sys2_qubo(
                nq=nq,
                target_m=target_m,
                rng=rng,
                conflict_prob=0.35,
                conflict_penalty=10.0,
                lambda_card=4.0,
            )

            bnb = solver.solve_qubo(Q, max_nodes=max_nodes)
            if bnb["rc"] != 0:
                raise RuntimeError(f"solve_qubo failed rc={bnb['rc']} at nq={nq} idx={idx}")
            times_ms.append(bnb["elapsed_ms"])
            nodes_list.append(bnb["nodes_visited"])
            prune_pcts.append(100.0 * bnb["states_pruned"] / float(total_states))
            certified_count += bnb["certified"]

            _, _, ok_bnb = check_constraints(bnb["best_mask"], pen, target_m)
            bnb_feasible += int(ok_bnb)

            g_mask, g_val = greedy_top_m(Q, rewards, target_m)
            _, _, ok_g = check_constraints(g_mask, pen, target_m)
            greedy_feasible += int(ok_g)
            g_gap = g_val - bnb["best_qubo"]
            greedy_gaps.append(g_gap)
            if g_gap < -1e-9:
                greedy_beats_bnb += 1

            ls_mask, ls_val = local_search_16(Q, seed=seed + nq * 1000 + idx)
            _, _, ok_ls = check_constraints(ls_mask, pen, target_m)
            ls_feasible += int(ok_ls)
            ls_gap = ls_val - bnb["best_qubo"]
            ls_gaps.append(ls_gap)
            if ls_gap < -1e-9:
                ls_beats_bnb += 1

            if verify_bf:
                t0 = time.perf_counter()
                _, bf_val = brute_force_qubo(Q)
                bf_times_ms.append((time.perf_counter() - t0) * 1000.0)
                if abs(bnb["best_qubo"] - bf_val) <= 1e-9 * (1.0 + abs(bf_val)):
                    bf_matches += 1

        entry: dict[str, Any] = {
            "nq": nq,
            "target_m": target_m,
            "n_instances": n_inst,
            "state_space": total_states,
            "max_nodes": max_nodes,
            "certified_count": certified_count,
            "certified_pct": 100.0 * certified_count / n_inst,
            "median_ms": float(np.median(times_ms)),
            "mean_ms": float(np.mean(times_ms)),
            "max_ms": float(np.max(times_ms)),
            "median_nodes": float(np.median(nodes_list)),
            "mean_nodes": float(np.mean(nodes_list)),
            "median_pruned_pct": float(np.median(prune_pcts)),
            "mean_pruned_pct": float(np.mean(prune_pcts)),
            "bnb_feasible_count": bnb_feasible,
            "greedy_feasible_count": greedy_feasible,
            "local_search_16_feasible_count": ls_feasible,
            "mean_gap_greedy_minus_bnb": float(np.mean(greedy_gaps)),
            "median_gap_greedy_minus_bnb": float(np.median(greedy_gaps)),
            "mean_gap_ls16_minus_bnb": float(np.mean(ls_gaps)),
            "ls16_suboptimal_count": int(sum(1 for g in ls_gaps if g > 1e-9)),
            "greedy_suboptimal_count": int(sum(1 for g in greedy_gaps if g > 1e-9)),
            "greedy_beats_bnb": greedy_beats_bnb,
            "ls16_beats_bnb": ls_beats_bnb,
        }
        if verify_bf:
            entry["bf_exact_matches"] = bf_matches
            entry["bf_median_ms"] = float(np.median(bf_times_ms))
            entry["median_speedup_vs_numpy_bf"] = (
                float(np.median(bf_times_ms)) / float(np.median(times_ms))
                if float(np.median(times_ms)) > 0.0
                else 0.0
            )
        results_by_nq[str(nq)] = entry

    # Adversarial negative control: maximally frustrated zero-field spin glass
    # (NQ=20, J_ij = +1 in {-1, +1}, h=0) where C(20, 10) = 184,756 ground states
    # tie at E = -10.0, cleanly triggering certified=0 at max_nodes=50,000.
    nq_adv = 20
    h_adv = np.zeros(nq_adv, dtype=np.float64)
    J_afm = np.ones((nq_adv, nq_adv), dtype=np.float64) - np.eye(nq_adv, dtype=np.float64)
    adv_res = solver.solve_ising(h_adv, J_afm, max_nodes=50_000)
    adv_valid_e = eval_ising_mask(h_adv, J_afm, adv_res["best_mask"])
    if adv_res["rc"] != 0 or not math.isfinite(adv_res["best_energy"]):
        raise RuntimeError("Adversarial AFM spin glass returned invalid result")

    # Secondary check: random zero-field {-1, +1} spin glass (NQ=20)
    rng_adv = np.random.default_rng(seed + 99991)
    J_rand = np.zeros((nq_adv, nq_adv), dtype=np.float64)
    for i in range(nq_adv):
        for j in range(i + 1, nq_adv):
            s = -1.0 if rng_adv.random() < 0.5 else 1.0
            J_rand[i, j] = s
            J_rand[j, i] = s
    adv_rand = solver.solve_ising(h_adv, J_rand, max_nodes=50_000)
    adv_rand_e = eval_ising_mask(h_adv, J_rand, adv_rand["best_mask"])
    if adv_rand["rc"] != 0 or not math.isfinite(adv_rand["best_energy"]):
        raise RuntimeError("Random spin glass returned invalid result")

    return {
        "schema": "xeno_qubo_sys2.v1",
        "seed": seed,
        "compiler": "gcc -O3 -std=c99 -Wall -Wextra -Wpedantic -Werror",
        "header": "runtime/xl_qubo_bnb.h",
        "system2_benchmarks": results_by_nq,
        "adversarial_spin_glass": {
            "nq": nq_adv,
            "h_mode": "zero",
            "J_dist": "all +1 in {-1, +1} (maximally frustrated AFM clique)",
            "max_nodes": 50_000,
            "rc": adv_res["rc"],
            "certified": adv_res["certified"],
            "nodes_visited": adv_res["nodes_visited"],
            "states_pruned": adv_res["states_pruned"],
            "elapsed_ms": adv_res["elapsed_ms"],
            "best_energy": adv_res["best_energy"],
            "energy_matches_recomputed": bool(abs(adv_res["best_energy"] - adv_valid_e) <= 1e-12),
            "best_mask": adv_res["best_mask"],
        },
        "adversarial_spin_glass_random_nq20": {
            "nq": nq_adv,
            "h_mode": "zero",
            "J_dist": "{-1, +1} dense random",
            "max_nodes": 50_000,
            "rc": adv_rand["rc"],
            "certified": adv_rand["certified"],
            "nodes_visited": adv_rand["nodes_visited"],
            "states_pruned": adv_rand["states_pruned"],
            "elapsed_ms": adv_rand["elapsed_ms"],
            "best_energy": adv_rand["best_energy"],
            "energy_matches_recomputed": bool(abs(adv_rand["best_energy"] - adv_rand_e) <= 1e-12),
            "best_mask": adv_rand["best_mask"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="XENO-MIND v2 QUBO/Ising System-2 Benchmark")
    parser.add_argument("--json", type=str, default="", help="Output JSON path")
    parser.add_argument("--seed", type=int, default=20261231, help="RNG seed")
    args = parser.parse_args()

    with open_qubo_solver() as solver:
        payload = run_benchmark_suite(solver, seed=args.seed)

    rendered = json.dumps(payload, indent=2)
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
