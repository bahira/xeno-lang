# SPDX-License-Identifier: MIT
"""Tests for runtime/xl_qubo_decomp.h exact decomposition and Exact-Block LNS."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

import xeno_qubo_scale as qs  # noqa: E402


@pytest.fixture(scope="module")
def solver():
    with qs.build_decomp_solver(strict=True) as handle:
        yield handle


def test_strict_c99_macro_hygiene_compile():
    """Verify xl_qubo_decomp.h compiles cleanly under strict C99 and hostile macros."""
    with tempfile.TemporaryDirectory(prefix="xl_qubo_decomp_chk_") as tmp_dir:
        src = Path(tmp_dir) / "chk.c"
        src.write_text(
            '#include "xl_qubo_decomp.h"\n'
            "int xl_chk(const double *h, const double *j, int n,\n"
            "           xl_qubo_decomp_result_t *out) {\n"
            "    uint64_t mask[XL_QUBO_DECOMP_WORDS] = {0, 0, 0, 0};\n"
            "    double e0 = xl_qubo_decomp_eval_energy(h, j, n, mask);\n"
            "    (void)e0;\n"
            "    (void)xl_qubo_decomp_solve_qubo(j, n, 16, 2, 1024, out);\n"
            "    return xl_qubo_decomp_solve_ising(h, j, n, 16, 2, 1024, out);\n"
            "}\n",
            encoding="utf-8",
        )
        cmd = [
            "gcc",
            *qs.STRICT_CFLAGS,
            f"-I{qs.RUNTIME_DIR}",
            "-c",
            str(src),
            "-o",
            str(Path(tmp_dir) / "chk.o"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}"


@pytest.mark.parametrize(
    "label,comp_sizes,seed",
    [
        ("nq48_3x16", [16, 16, 16], 41),
        ("nq64_4x16", [16, 16, 16, 16], 52),
        ("nq128_8x16", [16] * 8, 63),
    ],
)
def test_exact_certified_multicomponent(solver, label, comp_sizes, seed):
    h, j_mat, comps = qs.make_block_diag_ising(comp_sizes, seed=seed, density=0.45)
    n = sum(comp_sizes)

    res = solver.solve_ising(
        h, j_mat, block_size=16, max_sweeps=4, max_nodes_per_block=0
    )
    assert res["rc"] == 0, label
    assert res["num_components"] == len(comp_sizes), label
    assert res["max_component_size"] == 16, label
    assert res["lns_sweeps_done"] == 0, label
    assert res["certified"] == 1, label

    ref_energy = 0.0
    for grp in comps:
        sub = solver.solve_bnb_ising(h[grp], j_mat[np.ix_(grp, grp)], max_nodes=0)
        assert sub["rc"] == 0
        assert sub["certified"] == 1
        ref_energy += sub["best_energy"]

    bits = qs.unpack_mask_bits(res["best_mask"], n)
    recomp = qs.eval_ising_energy(h, j_mat, bits)
    c_eval = solver.eval_energy(h, j_mat, res["best_mask"])

    assert math.isfinite(res["best_energy"])
    assert abs(res["best_energy"] - ref_energy) < 1e-11
    assert abs(res["best_energy"] - recomp) < 1e-11
    assert abs(res["best_energy"] - c_eval) < 1e-12


def test_small_component_budget_hit_is_uncertified(solver):
    h, j_mat, _ = qs.make_block_diag_ising([16], seed=77, density=0.6)
    res = solver.solve_ising(
        h, j_mat, block_size=16, max_sweeps=2, max_nodes_per_block=1
    )
    assert res["rc"] == 0
    assert res["certified"] == 0


def test_qubo_to_ising_bruteforce_asymmetric(solver):
    rng = np.random.default_rng(123)
    n = 12
    q_mat = rng.normal(0.0, 1.0, size=(n, n))  # Deliberately asymmetric Q.

    # Exact brute force over all 2^12 states.
    best_bf = math.inf
    for m in range(1 << n):
        bits = np.array([(m >> i) & 1 for i in range(n)], dtype=np.int8)
        val = qs.eval_qubo_energy(q_mat, bits)
        if val < best_bf:
            best_bf = val

    res = solver.solve_qubo(q_mat, block_size=12, max_sweeps=2, max_nodes_per_block=0)
    assert res["rc"] == 0
    assert res["certified"] == 1
    assert abs(res["best_qubo"] - best_bf) < 1e-11

    bits = qs.unpack_mask_bits(res["best_mask"], n)
    assert abs(qs.eval_qubo_energy(q_mat, bits) - res["best_qubo"]) < 1e-11

    # Check exact constant offset identity between QUBO and Ising energies.
    j_ising = 0.25 * (q_mat + q_mat.T)
    np.fill_diagonal(j_ising, 0.0)
    const_offset = 0.5 * float(np.trace(q_mat)) + float(np.sum(np.triu(j_ising, 1)))
    assert abs(res["best_qubo"] - (res["best_energy"] + const_offset)) < 1e-11


def test_qubo_multicomponent_exact_nq48(solver):
    rng = np.random.default_rng(321)
    n = 48
    q_mat = np.zeros((n, n), dtype=np.float64)
    for b in range(3):
        lo, hi = b * 16, (b + 1) * 16
        blk = rng.normal(0.0, 1.0, size=(16, 16))
        q_mat[lo:hi, lo:hi] = blk

    # Permute variables so components are interleaved.
    perm = rng.permutation(n)
    q_perm = q_mat[np.ix_(perm, perm)]
    res = solver.solve_qubo(q_perm, block_size=16, max_sweeps=4, max_nodes_per_block=0)
    assert res["rc"] == 0
    assert res["num_components"] == 3
    assert res["max_component_size"] == 16
    assert res["certified"] == 1

    bits = qs.unpack_mask_bits(res["best_mask"], n)
    direct_q = qs.eval_qubo_energy(q_perm, bits)
    assert abs(res["best_qubo"] - direct_q) < 1e-11

    # Compare against independent per-block solve_qubo.
    ref_q = 0.0
    for b in range(3):
        lo, hi = b * 16, (b + 1) * 16
        sub = solver.solve_qubo(q_mat[lo:hi, lo:hi], block_size=16, max_nodes_per_block=0)
        assert sub["certified"] == 1
        ref_q += sub["best_qubo"]
    assert abs(res["best_qubo"] - ref_q) < 1e-11


@pytest.mark.parametrize("n", [64, 128])
def test_conditional_field_delta_invariance(n):
    h, j_mat = qs.make_dense_spin_glass(n, seed=500 + n)
    rng = np.random.default_rng(700 + n)
    for _ in range(10):
        blk = sorted(int(x) for x in rng.choice(n, size=16, replace=False))
        err = qs.check_conditional_field_identity(h, j_mat, blk, rng)
        assert err < 1e-11


@pytest.mark.parametrize(
    "n,kind,seed",
    [
        (64, "spinglass", 2001),
        (64, "portfolio", 2101),
        (128, "spinglass", 3001),
        (128, "portfolio", 3101),
    ],
)
def test_dense_lns_honest_monotone(solver, n, kind, seed):
    if kind == "spinglass":
        h, j_mat = qs.make_dense_spin_glass(n, seed=seed)
    else:
        h, j_mat = qs.make_portfolio_ising(n, seed=seed)

    _, greedy_e = qs.greedy_ising(h, j_mat)
    energies = []
    last_res = None
    for sw in (0, 1, 2, 4, 6):
        res = solver.solve_ising(
            h, j_mat, block_size=16, max_sweeps=sw, max_nodes_per_block=8192
        )
        assert res["rc"] == 0
        assert res["certified"] == 0
        assert res["num_components"] == 1
        assert res["max_component_size"] == n
        assert math.isfinite(res["best_energy"])
        bits = qs.unpack_mask_bits(res["best_mask"], n)
        recomp = qs.eval_ising_energy(h, j_mat, bits)
        assert abs(res["best_energy"] - recomp) < 1e-10
        energies.append(res["best_energy"])
        last_res = res

    assert last_res is not None
    # Strictly monotone non-increasing across sweeps (energies[0] is C99 ls16 warm start).
    for prev_e, next_e in zip(energies, energies[1:]):
        assert next_e <= prev_e + 1e-12
    assert energies[-1] <= energies[0] + 1e-12
    assert energies[-1] <= greedy_e + 1e-12


def test_dense_lns_beats_py_ls16_on_mean(solver):
    configs = [
        (64, "spinglass", 2001),
        (64, "spinglass", 2002),
        (64, "portfolio", 2101),
        (128, "spinglass", 3001),
        (128, "spinglass", 3002),
        (128, "portfolio", 3101),
    ]
    lns_vals = []
    py_ls16_vals = []
    for n, kind, seed in configs:
        if kind == "spinglass":
            h, j_mat = qs.make_dense_spin_glass(n, seed=seed)
        else:
            h, j_mat = qs.make_portfolio_ising(n, seed=seed)
        _, py_ls16_e = qs.ls16_ising(h, j_mat, seed=seed)
        res = solver.solve_ising(
            h, j_mat, block_size=16, max_sweeps=6, max_nodes_per_block=8192
        )
        assert res["rc"] == 0
        assert res["certified"] == 0
        lns_vals.append(res["best_energy"])
        py_ls16_vals.append(py_ls16_e)

    assert float(np.mean(lns_vals)) <= float(np.mean(py_ls16_vals)) + 1e-12


def test_exact_nq256_all_four_mask_words(solver):
    """Exercise XL_QUBO_DECOMP_MAX_N=256 and all 4 uint64_t mask words."""
    comp_sizes = [16] * 16
    h, j_mat, comps = qs.make_block_diag_ising(comp_sizes, seed=256, density=0.45)
    res = solver.solve_ising(
        h, j_mat, block_size=16, max_sweeps=4, max_nodes_per_block=0
    )
    assert res["rc"] == 0
    assert res["num_components"] == 16
    assert res["max_component_size"] == 16
    assert res["certified"] == 1
    assert all(w != 0 for w in res["best_mask"])

    ref_e = 0.0
    for grp in comps:
        sub = solver.solve_bnb_ising(h[grp], j_mat[np.ix_(grp, grp)], max_nodes=0)
        assert sub["certified"] == 1
        ref_e += sub["best_energy"]

    bits = qs.unpack_mask_bits(res["best_mask"], 256)
    recomp = qs.eval_ising_energy(h, j_mat, bits)
    assert abs(res["best_energy"] - ref_e) < 1e-11
    assert abs(res["best_energy"] - recomp) < 1e-11


def test_invalid_arg_guards(solver):
    h1 = np.zeros(1, dtype=np.float64)
    j1 = np.zeros((1, 1), dtype=np.float64)

    # n out of bounds
    assert solver.solve_ising(h1, j1, n=0)["rc"] == -1
    assert solver.solve_ising(h1, j1, n=-1)["rc"] == -1
    assert solver.solve_ising(h1, j1, n=257)["rc"] == -1
    assert solver.solve_qubo(j1, n=0)["rc"] == -1
    assert solver.solve_qubo(j1, n=-1)["rc"] == -1
    assert solver.solve_qubo(j1, n=257)["rc"] == -1

    # null pointers
    assert solver.solve_ising(None, j1, n=1)["rc"] == -1
    assert solver.solve_ising(h1, None, n=1)["rc"] == -1
    assert solver.solve_qubo(None, n=1)["rc"] == -1

    # non-finite values
    h_nan = np.array([float("nan")], dtype=np.float64)
    j_inf = np.array([[0.0, float("inf")], [0.0, 0.0]], dtype=np.float64)
    h2 = np.zeros(2, dtype=np.float64)
    assert solver.solve_ising(h_nan, j1, n=1)["rc"] == -1
    assert solver.solve_ising(h2, j_inf, n=2)["rc"] == -1
    assert solver.solve_qubo(j_inf, n=2)["rc"] == -1


def test_im017_tiny_coupling_exact_and_edge_tol_uncertified():
    """Verify tiny edges stay coupled (num_comp=1) and cut edges force certified=0."""
    c_src = r"""
#include <math.h>
#include <stdio.h>
#include "xl_qubo_decomp.h"

int main(void) {
    xl_qubo_decomp_result_t res;
    /* Scale 1e-16: J_01 = 5e-16, true optimum z=(+1,-1) or (-1,+1) => E = -5e-16 */
    double h16[2] = {1e-16, 1e-16};
    double j16[4] = {0.0, 5e-16, 5e-16, 0.0};
    if (xl_qubo_decomp_solve_ising(h16, j16, 2, 16, 2, 0, &res) != XL_QUBO_DECOMP_OK) return 1;
    if (res.num_components != 1 || res.certified != 1) return 2;
    if (res.best_mask[0] != 1ULL && res.best_mask[0] != 2ULL) return 3;
    if (fabs(res.best_energy - (-5e-16)) > 1e-28) return 4;

    /* Scale 1e-18: still exact single component */
    double h18[2] = {1e-18, 1e-18};
    double j18[4] = {0.0, 5e-18, 5e-18, 0.0};
    if (xl_qubo_decomp_solve_ising(h18, j18, 2, 16, 2, 0, &res) != XL_QUBO_DECOMP_OK) return 5;
    if (res.num_components != 1 || res.certified != 1) return 6;
    if (fabs(res.best_energy - (-5e-18)) > 1e-30) return 7;

    /* Explicit edge_tol cutting non-zero edge must set certified=0 */
    if (xl_qubo_decomp_solve_ising_tol(h16, j16, 2, 16, 2, 0, 1e-15, &res) != XL_QUBO_DECOMP_OK) return 8;
    if (res.num_components != 2 || res.certified != 0) return 9;

    /* Negative or NaN edge_tol rejected */
    if (xl_qubo_decomp_solve_ising_tol(h16, j16, 2, 16, 2, 0, -1.0, &res) != XL_QUBO_DECOMP_EINVAL) return 10;
    if (xl_qubo_decomp_solve_ising_tol(h16, j16, 2, 16, 2, 0, NAN, &res) != XL_QUBO_DECOMP_EINVAL) return 11;
    if (xl_qubo_decomp_solve_qubo_tol(j16, 2, 16, 2, 0, 1e-15, &res) != XL_QUBO_DECOMP_OK) return 12;
    if (res.num_components != 2 || res.certified != 0) return 13;

    puts("IM017_OK");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="xl_qubo_im017_") as tmp_dir:
        src = Path(tmp_dir) / "im017.c"
        exe = Path(tmp_dir) / "im017"
        src.write_text(c_src, encoding="utf-8")
        cc = subprocess.run(
            [
                "gcc", "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{qs.RUNTIME_DIR}", str(src), "-lm", "-o", str(exe),
            ],
            capture_output=True, text=True, check=False,
        )
        assert cc.returncode == 0, cc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "IM017_OK" in run.stdout
