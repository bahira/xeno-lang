# SPDX-License-Identifier: MIT
"""Tests for runtime/xl_qubo_bnb.h and notebooks/xeno_qubo_sys2.py."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
RUNTIME_DIR = REPO_ROOT / "runtime"

if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

import xeno_qubo_sys2 as qsys  # noqa: E402


@pytest.fixture(scope="module")
def solver():
    with qsys.open_qubo_solver() as s:
        yield s


def test_c99_strict_and_macro_hygiene() -> None:
    stub = r"""
#include "xl_qubo_bnb.h"

int stub_call(void) {
    double h[2] = {1.0, -1.0};
    double j[4] = {0.0, 0.5, 0.5, 0.0};
    double q[4] = {-1.0, 2.0, 0.0, -0.5};
    xl_qubo_result_t r1;
    xl_qubo_result_t r2;
    int rc1 = xl_qubo_solve_ising(h, j, 2, 0, &r1);
    int rc2 = xl_qubo_solve_qubo(q, 2, 0, &r2);
    return (rc1 == XL_QUBO_OK && rc2 == XL_QUBO_OK) ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory(prefix="xl_qubo_hygiene_") as tmp:
        c_path = Path(tmp) / "stub.c"
        o_path = Path(tmp) / "stub.o"
        c_path.write_text(stub, encoding="utf-8")

        cmd = [
            "gcc",
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DD=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
            f"-I{RUNTIME_DIR}",
            "-c",
            str(c_path),
            "-o",
            str(o_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"


@pytest.mark.parametrize("nq", [1, 2, 3, 4, 5, 8, 12])
def test_ising_exact_vs_brute_force(solver: qsys.QuboSolver, nq: int) -> None:
    rng = np.random.default_rng(1000 + nq)
    for trial in range(5):
        h = rng.normal(0.0, 1.5, size=nq)
        raw_j = rng.normal(0.0, 1.0, size=(nq, nq))
        if trial % 2 == 0:
            J = 0.5 * (raw_j + raw_j.T)
            np.fill_diagonal(J, 0.0)
        else:
            # Asymmetric J with non-zero diagonal to verify symmetrization + diag zeroing.
            J = raw_j

        res = solver.solve_ising(h, J, max_nodes=0)
        assert res["rc"] == 0
        assert res["certified"] == 1
        assert math.isfinite(res["best_energy"])

        _, bf_e = qsys.brute_force_ising(h, J)
        recomp_e = qsys.eval_ising_mask(h, J, res["best_mask"])
        assert abs(res["best_energy"] - recomp_e) <= 1e-12 * (1.0 + abs(bf_e))
        assert abs(res["best_energy"] - bf_e) <= 1e-10 * (1.0 + abs(bf_e))
        assert res["best_mask"] < (1 << nq)


@pytest.mark.parametrize("nq", [1, 2, 3, 4, 5, 8, 12])
def test_qubo_exact_vs_brute_force(solver: qsys.QuboSolver, nq: int) -> None:
    rng = np.random.default_rng(2000 + nq)
    for trial in range(5):
        raw_q = rng.normal(0.0, 2.0, size=(nq, nq))
        if trial % 2 == 0:
            Q = 0.5 * (raw_q + raw_q.T)
        else:
            # Asymmetric Q matrix.
            Q = raw_q

        res = solver.solve_qubo(Q, max_nodes=0)
        assert res["rc"] == 0
        assert res["certified"] == 1
        assert math.isfinite(res["best_qubo"])

        _, bf_v = qsys.brute_force_qubo(Q)
        recomp_v = qsys.eval_qubo_mask(Q, res["best_mask"])
        assert abs(res["best_qubo"] - recomp_v) <= 1e-12 * (1.0 + abs(bf_v))
        assert abs(res["best_qubo"] - bf_v) <= 1e-10 * (1.0 + abs(bf_v))
        assert res["best_mask"] < (1 << nq)


def test_validation_and_error_handling(solver: qsys.QuboSolver) -> None:
    h_ok = np.array([1.0, -1.0], dtype=np.float64)
    J_ok = np.zeros((2, 2), dtype=np.float64)
    Q_ok = np.eye(2, dtype=np.float64)

    # NULL pointers
    assert solver.solve_ising(None, J_ok, nq=2)["rc"] == -1
    assert solver.solve_ising(h_ok, None, nq=2)["rc"] == -1
    assert solver.solve_qubo(None, nq=2)["rc"] == -1

    # Invalid nq
    for bad_nq in (-1, 0, 33):
        assert solver.solve_ising(h_ok, J_ok, nq=bad_nq)["rc"] == -1
        assert solver.solve_qubo(Q_ok, nq=bad_nq)["rc"] == -1

    # NaN / Inf / -Inf rejection
    for bad_val in (math.nan, math.inf, -math.inf):
        h_bad = h_ok.copy()
        h_bad[1] = bad_val
        assert solver.solve_ising(h_bad, J_ok)["rc"] == -1

        J_bad = J_ok.copy()
        J_bad[0, 1] = bad_val
        assert solver.solve_ising(h_ok, J_bad)["rc"] == -1

        Q_bad = Q_ok.copy()
        Q_bad[1, 0] = bad_val
        assert solver.solve_qubo(Q_bad)["rc"] == -1

    # Near-overflow rejection (abs_sum * 8.0 overflows)
    h_huge = np.array([1e308, -1e308], dtype=np.float64)
    assert solver.solve_ising(h_huge, J_ok)["rc"] == -1

    Q_huge = np.array([[1e308, 1e308], [1e308, 1e308]], dtype=np.float64)
    assert solver.solve_qubo(Q_huge)["rc"] == -1


def test_zero_model_and_nq32_no_ub(solver: qsys.QuboSolver) -> None:
    # Zero Ising model at small NQ
    h0 = np.zeros(4, dtype=np.float64)
    J0 = np.zeros((4, 4), dtype=np.float64)
    res0 = solver.solve_ising(h0, J0, max_nodes=0)
    assert res0["rc"] == 0
    assert res0["certified"] == 1
    assert res0["best_energy"] == 0.0

    # NQ = 32 runs cleanly with zero shift UB under bounded node budget
    rng = np.random.default_rng(3200)
    h32 = rng.normal(0.0, 1.0, size=32)
    J32 = rng.normal(0.0, 0.2, size=(32, 32))
    J32 = 0.5 * (J32 + J32.T)
    np.fill_diagonal(J32, 0.0)
    res32 = solver.solve_ising(h32, J32, max_nodes=5000)
    assert res32["rc"] == 0
    assert res32["certified"] == 0
    assert math.isfinite(res32["best_energy"])
    assert res32["best_mask"] < (1 << 32)
    recomp32 = qsys.eval_ising_mask(h32, J32, res32["best_mask"])
    assert abs(res32["best_energy"] - recomp32) <= 1e-11 * (1.0 + abs(recomp32))


def test_max_nodes_cap_uncertified_fallback(solver: qsys.QuboSolver) -> None:
    rng = np.random.default_rng(424242)
    nq = 20
    h = np.zeros(nq, dtype=np.float64)
    J = np.zeros((nq, nq), dtype=np.float64)
    for i in range(nq):
        for j in range(i + 1, nq):
            s = -1.0 if rng.random() < 0.5 else 1.0
            J[i, j] = s
            J[j, i] = s

    res = solver.solve_ising(h, J, max_nodes=5000)
    assert res["rc"] == 0
    assert res["certified"] == 0
    assert res["nodes_visited"] == 5000
    assert math.isfinite(res["best_energy"])
    recomp = qsys.eval_ising_mask(h, J, res["best_mask"])
    assert abs(res["best_energy"] - recomp) <= 1e-12


def test_sys2_branch_selection_constraints_and_bf(solver: qsys.QuboSolver) -> None:
    rng = np.random.default_rng(7777)
    for _ in range(5):
        Q, rewards, pen, _ = qsys.build_sys2_qubo(
            nq=14,
            target_m=4,
            rng=rng,
            conflict_prob=0.35,
            conflict_penalty=10.0,
            lambda_card=4.0,
        )
        res = solver.solve_qubo(Q, max_nodes=0)
        assert res["rc"] == 0
        assert res["certified"] == 1

        _, bf_val = qsys.brute_force_qubo(Q)
        assert abs(res["best_qubo"] - bf_val) <= 1e-9 * (1.0 + abs(bf_val))

        count_m, n_conflicts, feasible = qsys.check_constraints(res["best_mask"], pen, 4)
        assert count_m == 4
        assert n_conflicts == 0
        assert feasible

        g_mask, g_val = qsys.greedy_top_m(Q, rewards, 4)
        assert g_val >= res["best_qubo"] - 1e-12
        _, _, _ = qsys.check_constraints(g_mask, pen, 4)
