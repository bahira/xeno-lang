#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Scaling and exact-block LNS benchmarks for runtime/xl_qubo_decomp.h."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "runtime"
DECOMP_HEADER = RUNTIME_DIR / "xl_qubo_decomp.h"
BNB_HEADER = RUNTIME_DIR / "xl_qubo_bnb.h"

STRICT_CFLAGS = [
    "-O3",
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
]

WRAPPER_SRC = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <time.h>
#include "xl_qubo_decomp.h"

static double xl_decomp_now_ms(void) {
    struct timespec ts_val;
    clock_gettime(CLOCK_MONOTONIC, &ts_val);
    return (double)ts_val.tv_sec * 1000.0 + (double)ts_val.tv_nsec * 1e-6;
}

double xl_wrap_decomp_eval_energy(const double *h_vec, const double *j_mat,
                                  int n_vars, const uint64_t *mask_words) {
    return xl_qubo_decomp_eval_energy(h_vec, j_mat, n_vars, mask_words);
}

int xl_wrap_decomp_solve_ising(const double *h_vec, const double *j_mat,
                               int n_vars, int block_size, int max_sweeps,
                               uint64_t max_nodes_per_block,
                               xl_qubo_decomp_result_t *out_res,
                               double *elapsed_ms) {
    double t_start = xl_decomp_now_ms();
    int rc = xl_qubo_decomp_solve_ising(
        h_vec, j_mat, n_vars, block_size, max_sweeps,
        max_nodes_per_block, out_res);
    if (elapsed_ms) {
        *elapsed_ms = xl_decomp_now_ms() - t_start;
    }
    return rc;
}

int xl_wrap_decomp_solve_qubo(const double *q_mat, int n_vars,
                              int block_size, int max_sweeps,
                              uint64_t max_nodes_per_block,
                              xl_qubo_decomp_result_t *out_res,
                              double *elapsed_ms) {
    double t_start = xl_decomp_now_ms();
    int rc = xl_qubo_decomp_solve_qubo(
        q_mat, n_vars, block_size, max_sweeps,
        max_nodes_per_block, out_res);
    if (elapsed_ms) {
        *elapsed_ms = xl_decomp_now_ms() - t_start;
    }
    return rc;
}

int xl_wrap_bnb_solve_ising(const double *h_vec, const double *j_flat,
                            int n_vars, uint64_t max_nodes,
                            xl_qubo_result_t *out_res,
                            double *elapsed_ms) {
    double t_start = xl_decomp_now_ms();
    int rc = xl_qubo_solve_ising(h_vec, j_flat, n_vars, max_nodes, out_res);
    if (elapsed_ms) {
        *elapsed_ms = xl_decomp_now_ms() - t_start;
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


class XLQuboDecompResult(ctypes.Structure):
    _fields_ = [
        ("best_mask", ctypes.c_uint64 * 4),
        ("best_energy", ctypes.c_double),
        ("best_qubo", ctypes.c_double),
        ("total_nodes_visited", ctypes.c_uint64),
        ("total_states_pruned", ctypes.c_uint64),
        ("num_components", ctypes.c_int),
        ("max_component_size", ctypes.c_int),
        ("lns_sweeps_done", ctypes.c_int),
        ("certified", ctypes.c_int),
    ]


def unpack_mask_bits(mask_words: list[int] | tuple[int, ...], n: int) -> np.ndarray:
    bits = np.zeros(n, dtype=np.int8)
    for i in range(n):
        bits[i] = (int(mask_words[i >> 6]) >> (i & 63)) & 1
    return bits


def pack_bits_mask(bits: np.ndarray) -> list[int]:
    words = [0, 0, 0, 0]
    for i, b in enumerate(bits):
        if int(b) & 1:
            words[i >> 6] |= 1 << (i & 63)
    return words


def eval_ising_energy(h: np.ndarray, j_mat: np.ndarray, bits: np.ndarray) -> float:
    z = 1.0 - 2.0 * bits.astype(np.float64)
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    lin = float(np.dot(h, z))
    quad = 0.5 * float(z @ j_sym @ z)
    return lin + quad


def eval_qubo_energy(q_mat: np.ndarray, bits: np.ndarray) -> float:
    x = bits.astype(np.float64)
    return float(x @ q_mat @ x)


def greedy_ising(h: np.ndarray, j_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Single-pass greedy spin assignment ordered by |h_i| + sum_{j!=i} |J_ij|."""
    n = int(h.shape[0])
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    strength = np.abs(h) + np.sum(np.abs(j_sym), axis=1)
    order = np.argsort(-strength)
    z = np.zeros(n, dtype=np.float64)
    for idx in order:
        field = float(h[idx]) + float(np.dot(j_sym[idx], z))
        z[idx] = -1.0 if field >= 0.0 else 1.0
    bits = (z < 0.0).astype(np.int8)
    return bits, eval_ising_energy(h, j_sym, bits)


def ls16_ising(
    h: np.ndarray,
    j_mat: np.ndarray,
    seed: int = 0,
    restarts: int = 16,
) -> tuple[np.ndarray, float]:
    """Independent 16-restart steepest 1-flip local search baseline."""
    n = int(h.shape[0])
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    rng = np.random.default_rng(seed)

    best_bits = np.zeros(n, dtype=np.int8)
    best_e = eval_ising_energy(h, j_sym, best_bits)

    for r in range(restarts):
        if r == 0:
            z = np.ones(n, dtype=np.float64)
        elif r == 1:
            z = -np.ones(n, dtype=np.float64)
        elif r == 2:
            z = np.where(h >= 0.0, -1.0, 1.0)
        else:
            z = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=n)

        field = h + j_sym @ z
        e = float(np.dot(h, z)) + 0.5 * float(z @ j_sym @ z)
        for _ in range(32 * n):
            deltas = -2.0 * z * field
            idx = int(np.argmin(deltas))
            if deltas[idx] >= -1e-12 * (1.0 + abs(e)):
                break
            z[idx] = -z[idx]
            e += float(deltas[idx])
            field = field + (2.0 * z[idx]) * j_sym[:, idx]

        bits = (z < 0.0).astype(np.int8)
        exact_e = eval_ising_energy(h, j_sym, bits)
        if exact_e < best_e:
            best_e = exact_e
            best_bits = bits

    return best_bits, best_e


class DecompSolver:
    """Thin ctypes handle around temporary libxl_qubo_decomp.so."""

    def __init__(self, so_path: Path) -> None:
        self._lib = ctypes.CDLL(str(so_path))
        dbl_ptr = ctypes.POINTER(ctypes.c_double)
        u64_ptr = ctypes.POINTER(ctypes.c_uint64)
        res_ptr = ctypes.POINTER(XLQuboDecompResult)
        bnb_ptr = ctypes.POINTER(XLQuboResult)

        self._lib.xl_wrap_decomp_eval_energy.argtypes = [
            dbl_ptr,
            dbl_ptr,
            ctypes.c_int,
            u64_ptr,
        ]
        self._lib.xl_wrap_decomp_eval_energy.restype = ctypes.c_double

        self._lib.xl_wrap_decomp_solve_ising.argtypes = [
            dbl_ptr,
            dbl_ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            res_ptr,
            dbl_ptr,
        ]
        self._lib.xl_wrap_decomp_solve_ising.restype = ctypes.c_int

        self._lib.xl_wrap_decomp_solve_qubo.argtypes = [
            dbl_ptr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            res_ptr,
            dbl_ptr,
        ]
        self._lib.xl_wrap_decomp_solve_qubo.restype = ctypes.c_int

        self._lib.xl_wrap_bnb_solve_ising.argtypes = [
            dbl_ptr,
            dbl_ptr,
            ctypes.c_int,
            ctypes.c_uint64,
            bnb_ptr,
            dbl_ptr,
        ]
        self._lib.xl_wrap_bnb_solve_ising.restype = ctypes.c_int

    def eval_energy(
        self, h: np.ndarray, j_mat: np.ndarray, mask_words: list[int]
    ) -> float:
        h_arr = np.ascontiguousarray(h, dtype=np.float64)
        j_arr = np.ascontiguousarray(j_mat, dtype=np.float64)
        m_arr = (ctypes.c_uint64 * 4)(*[int(w) & ((1 << 64) - 1) for w in mask_words])
        return float(
            self._lib.xl_wrap_decomp_eval_energy(
                h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(h_arr.shape[0]),
                m_arr,
            )
        )

    def solve_ising(
        self,
        h: np.ndarray | None,
        j_mat: np.ndarray | None,
        n: int | None = None,
        block_size: int = 16,
        max_sweeps: int = 6,
        max_nodes_per_block: int = 16384,
    ) -> dict[str, Any]:
        if h is not None:
            h_arr = np.ascontiguousarray(h, dtype=np.float64)
            if n is None:
                n = int(h_arr.shape[0])
            h_ptr = h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            h_arr = None
            h_ptr = ctypes.POINTER(ctypes.c_double)()

        if j_mat is not None:
            j_arr = np.ascontiguousarray(j_mat, dtype=np.float64)
            if n is None:
                n = int(j_arr.shape[0])
            j_ptr = j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            j_arr = None
            j_ptr = ctypes.POINTER(ctypes.c_double)()

        if n is None:
            n = 0
        out = XLQuboDecompResult()
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.xl_wrap_decomp_solve_ising(
            h_ptr,
            j_ptr,
            int(n),
            int(block_size),
            int(max_sweeps),
            int(max_nodes_per_block),
            ctypes.byref(out),
            ctypes.byref(elapsed),
        )
        words = [int(out.best_mask[k]) for k in range(4)]
        return {
            "rc": int(rc),
            "best_mask": words,
            "best_energy": float(out.best_energy),
            "best_qubo": float(out.best_qubo),
            "total_nodes_visited": int(out.total_nodes_visited),
            "total_states_pruned": int(out.total_states_pruned),
            "num_components": int(out.num_components),
            "max_component_size": int(out.max_component_size),
            "lns_sweeps_done": int(out.lns_sweeps_done),
            "certified": int(out.certified),
            "elapsed_ms": float(elapsed.value),
        }

    def solve_qubo(
        self,
        q_mat: np.ndarray | None,
        n: int | None = None,
        block_size: int = 16,
        max_sweeps: int = 6,
        max_nodes_per_block: int = 16384,
    ) -> dict[str, Any]:
        if q_mat is not None:
            q_arr = np.ascontiguousarray(q_mat, dtype=np.float64)
            if n is None:
                n = int(q_arr.shape[0])
            q_ptr = q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            q_arr = None
            q_ptr = ctypes.POINTER(ctypes.c_double)()

        if n is None:
            n = 0
        out = XLQuboDecompResult()
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.xl_wrap_decomp_solve_qubo(
            q_ptr,
            int(n),
            int(block_size),
            int(max_sweeps),
            int(max_nodes_per_block),
            ctypes.byref(out),
            ctypes.byref(elapsed),
        )
        words = [int(out.best_mask[k]) for k in range(4)]
        return {
            "rc": int(rc),
            "best_mask": words,
            "best_energy": float(out.best_energy),
            "best_qubo": float(out.best_qubo),
            "total_nodes_visited": int(out.total_nodes_visited),
            "total_states_pruned": int(out.total_states_pruned),
            "num_components": int(out.num_components),
            "max_component_size": int(out.max_component_size),
            "lns_sweeps_done": int(out.lns_sweeps_done),
            "certified": int(out.certified),
            "elapsed_ms": float(elapsed.value),
        }

    def solve_bnb_ising(
        self, h: np.ndarray, j_flat: np.ndarray, max_nodes: int = 0
    ) -> dict[str, Any]:
        h_arr = np.ascontiguousarray(h, dtype=np.float64)
        j_arr = np.ascontiguousarray(j_flat, dtype=np.float64)
        out = XLQuboResult()
        elapsed = ctypes.c_double(0.0)
        rc = self._lib.xl_wrap_bnb_solve_ising(
            h_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            j_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(h_arr.shape[0]),
            int(max_nodes),
            ctypes.byref(out),
            ctypes.byref(elapsed),
        )
        return {
            "rc": int(rc),
            "best_mask": int(out.best_mask),
            "best_energy": float(out.best_energy),
            "nodes_visited": int(out.nodes_visited),
            "states_pruned": int(out.states_pruned),
            "certified": int(out.certified),
            "elapsed_ms": float(elapsed.value),
        }


@contextlib.contextmanager
def build_decomp_solver(strict: bool = True) -> Iterator[DecompSolver]:
    """Compile xl_qubo_decomp.h into a temporary directory cleaned up on exit."""
    with tempfile.TemporaryDirectory(prefix="xl_qubo_decomp_") as tmp_dir:
        tmp = Path(tmp_dir)
        src_path = tmp / "decomp_wrap.c"
        so_path = tmp / "libxl_qubo_decomp.so"
        src_path.write_text(WRAPPER_SRC, encoding="utf-8")

        flags = ["-shared", "-fPIC"]
        if strict:
            flags.extend(STRICT_CFLAGS)
        else:
            flags.extend(["-O3", "-std=c99"])
        cmd = [
            "gcc",
            *flags,
            f"-I{RUNTIME_DIR}",
            str(src_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"gcc failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        yield DecompSolver(so_path)


def make_block_diag_ising(
    comp_sizes: list[int], seed: int, density: float = 0.45
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Generate a randomly permuted block-diagonal Ising instance."""
    rng = np.random.default_rng(seed)
    n = sum(comp_sizes)
    h_raw = rng.normal(0.0, 1.0, size=n)
    j_raw = np.zeros((n, n), dtype=np.float64)
    raw_comps: list[list[int]] = []
    start = 0
    for c_sz in comp_sizes:
        nodes = list(range(start, start + c_sz))
        raw_comps.append(nodes)
        if c_sz > 1:
            cyc = rng.permutation(c_sz)
            for k in range(c_sz):
                u = start + int(cyc[k])
                v = start + int(cyc[(k + 1) % c_sz])
                val = float(rng.normal(0.0, 1.0))
                if abs(val) < 0.05:
                    val = 0.25 if val >= 0.0 else -0.25
                j_raw[u, v] = val
                j_raw[v, u] = val
        for i in range(start, start + c_sz):
            for j in range(i + 1, start + c_sz):
                if j_raw[i, j] == 0.0 and rng.random() < density:
                    val = float(rng.normal(0.0, 1.0))
                    j_raw[i, j] = val
                    j_raw[j, i] = val
        start += c_sz

    perm = rng.permutation(n)
    inv = np.argsort(perm)
    h = h_raw[perm]
    j_mat = j_raw[np.ix_(perm, perm)]
    comps = [sorted(int(inv[u]) for u in grp) for grp in raw_comps]
    return h, j_mat, comps


def make_dense_spin_glass(
    n: int, seed: int, density: float = 0.35, cross_scale: float = 0.65
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a single-component coupled spin-glass instance with cross-block edges."""
    rng = np.random.default_rng(seed)
    h = rng.normal(0.0, 0.5, size=n)
    j_mat = np.zeros((n, n), dtype=np.float64)
    # Guarantee connectivity via a random spanning cycle.
    perm = rng.permutation(n)
    for k in range(n):
        u = int(perm[k])
        v = int(perm[(k + 1) % n])
        val = float(rng.normal(0.0, cross_scale))
        if abs(val) < 0.05:
            val = 0.25 if val >= 0 else -0.25
        j_mat[u, v] = val
        j_mat[v, u] = val

    # Add intra-block and cross-block couplings.
    for i in range(n):
        for j in range(i + 1, n):
            if j_mat[i, j] != 0.0:
                continue
            same_blk = (i // 16) == (j // 16)
            p = density * (1.2 if same_blk else 0.75)
            if rng.random() < p:
                scale = 1.0 if same_blk else cross_scale
                val = float(rng.normal(0.0, scale))
                j_mat[i, j] = val
                j_mat[j, i] = val
    return h, j_mat


def make_portfolio_ising(
    n: int, seed: int, target_k: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Portfolio-style dense QUBO converted to Ising: min -mu^T x + risk x^T Sigma x + lam*(sum x - K)^2."""
    rng = np.random.default_rng(seed)
    if target_k is None:
        target_k = n // 3
    mu = rng.uniform(0.1, 1.0, size=n)
    # Low-rank factor covariance (dense cross-block couplings).
    factors = rng.normal(0.0, 0.35, size=(n, 6))
    sigma = factors @ factors.T + np.diag(rng.uniform(0.05, 0.25, size=n))
    risk = 0.5
    lam = 0.25
    q_mat = risk * sigma + lam * np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(q_mat, np.diag(q_mat) - mu - 2.0 * lam * float(target_k))

    # Convert QUBO -> Ising matching xl_qubo_bnb.h verbatim.
    j_mat = 0.25 * (q_mat + q_mat.T)
    np.fill_diagonal(j_mat, 0.0)
    h = -0.5 * np.diag(q_mat) - np.sum(j_mat, axis=1)
    return h, j_mat


def check_conditional_field_identity(
    h: np.ndarray, j_mat: np.ndarray, block: list[int], rng: np.random.Generator
) -> float:
    """Verify exact conditional field delta invariance on a block subset."""
    n = int(h.shape[0])
    j_sym = 0.5 * (j_mat + j_mat.T)
    np.fill_diagonal(j_sym, 0.0)
    bits_base = rng.integers(0, 2, size=n, dtype=np.int8)
    bits_cand = bits_base.copy()
    bits_cand[block] = rng.integers(0, 2, size=len(block), dtype=np.int8)

    blk_set = set(block)
    comp = [v for v in range(n) if v not in blk_set]
    z_base = 1.0 - 2.0 * bits_base.astype(np.float64)
    h_sub = h[block] + j_sym[np.ix_(block, comp)] @ z_base[comp]
    j_sub = j_sym[np.ix_(block, block)]

    global_delta = eval_ising_energy(h, j_sym, bits_cand) - eval_ising_energy(
        h, j_sym, bits_base
    )
    sub_delta = eval_ising_energy(h_sub, j_sub, bits_cand[block]) - eval_ising_energy(
        h_sub, j_sub, bits_base[block]
    )
    return abs(global_delta - sub_delta)


def run_benchmarks(output_json: Path | None = None) -> dict[str, Any]:
    with build_decomp_solver(strict=True) as solver:
        regime_a_configs = [
            ("nq64_4x16", [16, 16, 16, 16], 0.45, 0),
            ("nq128_8x16", [16] * 8, 0.45, 0),
            ("nq128_6x20_8", [20, 20, 20, 20, 20, 20, 8], 0.40, 2_000_000),
        ]
        regime_a_results: list[dict[str, Any]] = []
        for label, sizes, density, node_budget in regime_a_configs:
            for seed_idx in range(3):
                seed = 1000 + 100 * len(sizes) + seed_idx
                h, j_mat, comps = make_block_diag_ising(sizes, seed, density=density)
                res = solver.solve_ising(
                    h,
                    j_mat,
                    block_size=16,
                    max_sweeps=6,
                    max_nodes_per_block=node_budget,
                )
                assert res["rc"] == 0, f"solve_ising failed: {res}"

                # Independent per-component exact B&B ground truth.
                ref_energy = 0.0
                ref_certified = 1
                ref_nodes = 0
                for grp in comps:
                    h_g = h[grp]
                    j_g = j_mat[np.ix_(grp, grp)]
                    r_g = solver.solve_bnb_ising(h_g, j_g, max_nodes=node_budget)
                    assert r_g["rc"] == 0
                    ref_energy += r_g["best_energy"]
                    ref_certified &= r_g["certified"]
                    ref_nodes += r_g["nodes_visited"]

                bits = unpack_mask_bits(res["best_mask"], int(h.shape[0]))
                recomp_e = eval_ising_energy(h, j_mat, bits)
                _, greedy_e = greedy_ising(h, j_mat)
                energy_err = abs(res["best_energy"] - ref_energy)
                recomp_err = abs(res["best_energy"] - recomp_e)
                regime_a_results.append(
                    {
                        "config": label,
                        "n": int(h.shape[0]),
                        "seed": seed,
                        "num_components": res["num_components"],
                        "expected_components": len(sizes),
                        "max_component_size": res["max_component_size"],
                        "certified": res["certified"],
                        "ref_certified": ref_certified,
                        "best_energy": res["best_energy"],
                        "ref_energy": ref_energy,
                        "energy_err_vs_ref": energy_err,
                        "recomp_err": recomp_err,
                        "greedy_energy": greedy_e,
                        "margin_vs_greedy": greedy_e - res["best_energy"],
                        "total_nodes_visited": res["total_nodes_visited"],
                        "total_states_pruned": res["total_states_pruned"],
                        "ref_nodes": ref_nodes,
                        "elapsed_ms": res["elapsed_ms"],
                    }
                )

        regime_b_configs = [
            ("nq64_spinglass", 64, "spinglass", 2001),
            ("nq64_spinglass", 64, "spinglass", 2002),
            ("nq64_portfolio", 64, "portfolio", 2101),
            ("nq128_spinglass", 128, "spinglass", 3001),
            ("nq128_spinglass", 128, "spinglass", 3002),
            ("nq128_portfolio", 128, "portfolio", 3101),
        ]
        sweep_schedule = [0, 1, 2, 3, 4, 6]
        regime_b_results: list[dict[str, Any]] = []
        max_cond_field_err = 0.0

        for label, n, kind, seed in regime_b_configs:
            if kind == "spinglass":
                h, j_mat = make_dense_spin_glass(n, seed)
            else:
                h, j_mat = make_portfolio_ising(n, seed)

            rng_check = np.random.default_rng(seed + 9999)
            for _ in range(4):
                blk = sorted(
                    int(x) for x in rng_check.choice(n, size=16, replace=False)
                )
                err = check_conditional_field_identity(h, j_mat, blk, rng_check)
                if err > max_cond_field_err:
                    max_cond_field_err = err

            _, greedy_e = greedy_ising(h, j_mat)
            _, py_ls16_e = ls16_ising(h, j_mat, seed=seed)

            energy_by_sweep: list[dict[str, Any]] = []
            prev_e = math.inf
            strictly_monotone = True
            last_res: dict[str, Any] = {}
            for sw in sweep_schedule:
                res = solver.solve_ising(
                    h,
                    j_mat,
                    block_size=16,
                    max_sweeps=sw,
                    max_nodes_per_block=8192,
                )
                assert res["rc"] == 0, f"dense solve_ising failed: {res}"
                if res["best_energy"] > prev_e + 1e-12:
                    strictly_monotone = False
                prev_e = res["best_energy"]
                energy_by_sweep.append(
                    {
                        "max_sweeps": sw,
                        "lns_sweeps_done": res["lns_sweeps_done"],
                        "best_energy": res["best_energy"],
                        "elapsed_ms": res["elapsed_ms"],
                        "total_nodes_visited": res["total_nodes_visited"],
                        "certified": res["certified"],
                    }
                )
                last_res = res

            bits = unpack_mask_bits(last_res["best_mask"], n)
            recomp_e = eval_ising_energy(h, j_mat, bits)
            warm_e = energy_by_sweep[0]["best_energy"]
            final_e = energy_by_sweep[-1]["best_energy"]
            regime_b_results.append(
                {
                    "config": label,
                    "n": n,
                    "kind": kind,
                    "seed": seed,
                    "num_components": last_res["num_components"],
                    "max_component_size": last_res["max_component_size"],
                    "certified": last_res["certified"],
                    "lns_sweeps_done": last_res["lns_sweeps_done"],
                    "greedy_energy": greedy_e,
                    "py_ls16_energy": py_ls16_e,
                    "warm_start_energy": warm_e,
                    "final_lns_energy": final_e,
                    "lns_gain_vs_warm": warm_e - final_e,
                    "lns_gain_vs_py_ls16": py_ls16_e - final_e,
                    "lns_gain_vs_greedy": greedy_e - final_e,
                    "recomp_err": abs(final_e - recomp_e),
                    "monotone_nonincreasing": strictly_monotone,
                    "total_nodes_visited": last_res["total_nodes_visited"],
                    "total_states_pruned": last_res["total_states_pruned"],
                    "elapsed_ms": last_res["elapsed_ms"],
                    "energy_by_sweep": energy_by_sweep,
                }
            )

    summary = {
        "regime_a_count": len(regime_a_results),
        "regime_a_exact_components": all(
            r["num_components"] == r["expected_components"] for r in regime_a_results
        ),
        "regime_a_all_certified": all(r["certified"] == 1 for r in regime_a_results),
        "regime_a_exact_match": all(
            r["energy_err_vs_ref"] < 1e-10 and r["recomp_err"] < 1e-10
            for r in regime_a_results
        ),
        "regime_a_max_energy_err_vs_ref": max(
            r["energy_err_vs_ref"] for r in regime_a_results
        ),
        "regime_a_mean_ms": float(
            np.mean([r["elapsed_ms"] for r in regime_a_results])
        ),
        "regime_a_mean_margin_vs_greedy": float(
            np.mean([r["margin_vs_greedy"] for r in regime_a_results])
        ),
        "regime_b_count": len(regime_b_results),
        "regime_b_all_honest_uncertified": all(
            r["certified"] == 0 for r in regime_b_results
        ),
        "regime_b_all_monotone": all(
            r["monotone_nonincreasing"] for r in regime_b_results
        ),
        "regime_b_max_recomp_err": max(r["recomp_err"] for r in regime_b_results),
        "regime_b_mean_gain_vs_warm": float(
            np.mean([r["lns_gain_vs_warm"] for r in regime_b_results])
        ),
        "regime_b_mean_gain_vs_py_ls16": float(
            np.mean([r["lns_gain_vs_py_ls16"] for r in regime_b_results])
        ),
        "regime_b_mean_gain_vs_greedy": float(
            np.mean([r["lns_gain_vs_greedy"] for r in regime_b_results])
        ),
        "regime_b_mean_ms": float(
            np.mean([r["elapsed_ms"] for r in regime_b_results])
        ),
        "max_conditional_field_err": float(max_cond_field_err),
    }

    payload = {
        "schema": "xeno_qubo_scale_v1",
        "header": str(DECOMP_HEADER.relative_to(REPO_ROOT)),
        "strict_cflags": STRICT_CFLAGS,
        "summary": summary,
        "regime_a_exact": regime_a_results,
        "regime_b_dense_lns": regime_b_results,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark xl_qubo_decomp.h exact decomposition and LNS scaling."
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    args = parser.parse_args()
    payload = run_benchmarks(output_json=args.json)
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
