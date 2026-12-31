#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Hybrid Discrete-Continuous SE(3) Lie Transport & QUBO Contact Planner Benchmark.

Benchmarks runtime/xl_se3_planner.h (combining runtime/xl_lie_so3.h and
runtime/xl_qubo_bnb.h) across three robotic scenarios:
  - quadruped_gait
  - drone_6dof_dock
  - arm_grasp

Parts:
  1. Long-horizon Lie transport stability (K = 100, 500): naive Euclidean
     Euler integration (R <- R + [w]_x R, h <- h + [w]_x h) vs exact C99 FP64
     SE(3) Lie transport + Block-SO(3) latent transport.
  2. Certified global optimality vs myopic greedy contact scheduler across
     horizons H in {8, 12, 16, 20} for all 3 scenarios (reporting certification
     rate, greedy gap, brute-force parity for H <= 12, pruned states, and ms).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "runtime"
HEADER_PATH = RUNTIME_DIR / "xl_se3_planner.h"

_C_WRAPPER_SRC = r"""
/* SPDX-License-Identifier: MIT */
#include "xl_se3_planner.h"

int py_se3_exp(const double xi[6], double rot_out[9], double trans_out[3]) {
    xl_se3_twist_t tw;
    xl_se3_pose_t pose;
    int rc;
    memcpy(tw.omega, xi, 3u * sizeof(double));
    memcpy(tw.vel, xi + 3, 3u * sizeof(double));
    rc = xl_se3_exp(&tw, &pose);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(rot_out, pose.rot, 9u * sizeof(double));
    memcpy(trans_out, pose.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

int py_se3_log(const double rot_in[9], const double trans_in[3], double xi_out[6]) {
    xl_se3_pose_t pose;
    xl_se3_twist_t tw;
    int rc;
    memcpy(pose.rot, rot_in, 9u * sizeof(double));
    memcpy(pose.trans, trans_in, 3u * sizeof(double));
    rc = xl_se3_log(&pose, &tw);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(xi_out, tw.omega, 3u * sizeof(double));
    memcpy(xi_out + 3, tw.vel, 3u * sizeof(double));
    return XL_SE3_OK;
}

int py_se3_compose(const double r_a[9], const double t_a[3],
                   const double r_b[9], const double t_b[3],
                   double r_out[9], double t_out[3]) {
    xl_se3_pose_t pa, pb, pc;
    int rc;
    memcpy(pa.rot, r_a, 9u * sizeof(double));
    memcpy(pa.trans, t_a, 3u * sizeof(double));
    memcpy(pb.rot, r_b, 9u * sizeof(double));
    memcpy(pb.trans, t_b, 3u * sizeof(double));
    rc = xl_se3_compose(&pa, &pb, &pc);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(r_out, pc.rot, 9u * sizeof(double));
    memcpy(t_out, pc.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

int py_se3_inverse(const double r_in[9], const double t_in[3],
                   double r_out[9], double t_out[3]) {
    xl_se3_pose_t pa, pinv;
    int rc;
    memcpy(pa.rot, r_in, 9u * sizeof(double));
    memcpy(pa.trans, t_in, 3u * sizeof(double));
    rc = xl_se3_inverse(&pa, &pinv);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(r_out, pinv.rot, 9u * sizeof(double));
    memcpy(t_out, pinv.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

double py_se3_ortho_err(const double r_in[9]) {
    xl_se3_pose_t pose;
    memcpy(pose.rot, r_in, 9u * sizeof(double));
    pose.trans[0] = 0.0;
    pose.trans[1] = 0.0;
    pose.trans[2] = 0.0;
    return xl_se3_ortho_err(&pose);
}

double py_se3_geodesic_dist(const double r_a[9], const double t_a[3],
                            const double r_b[9], const double t_b[3]) {
    xl_se3_pose_t pa, pb;
    memcpy(pa.rot, r_a, 9u * sizeof(double));
    memcpy(pa.trans, t_a, 3u * sizeof(double));
    memcpy(pb.rot, r_b, 9u * sizeof(double));
    memcpy(pb.trans, t_b, 3u * sizeof(double));
    return xl_se3_geodesic_dist(&pa, &pb);
}

int py_se3_plan_contacts(
    int horizon,
    int latent_dim,
    const double start_rot[9],
    const double start_trans[3],
    const double goal_rot[9],
    const double goal_trans[3],
    const double *latent_init,
    const double *xi_on_flat,
    const double *xi_off_flat,
    const double *step_lin_cost,
    const double *j_mode_flat,
    double switch_penalty,
    double duty_weight,
    double m_target,
    uint64_t max_nodes,
    double *poses_rot_out,
    double *poses_trans_out,
    double *latent_out,
    double *q_mat_out,
    uint64_t stats_u64[3],
    double stats_f64[7],
    int certified_out[1]) {
    xl_se3_plan_cfg_t cfg;
    xl_se3_plan_result_t res;
    int t, rc;

    if (horizon < 1 || horizon > XL_SE3_MAX_HORIZON ||
        latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.horizon = horizon;
    cfg.latent_dim = latent_dim;
    memcpy(cfg.start_pose.rot, start_rot, 9u * sizeof(double));
    memcpy(cfg.start_pose.trans, start_trans, 3u * sizeof(double));
    memcpy(cfg.goal_pose.rot, goal_rot, 9u * sizeof(double));
    memcpy(cfg.goal_pose.trans, goal_trans, 3u * sizeof(double));
    if (latent_dim > 0 && latent_init) {
        memcpy(cfg.latent_init, latent_init, (size_t)latent_dim * sizeof(double));
    }
    for (t = 0; t < horizon; ++t) {
        memcpy(cfg.xi_on[t].omega, xi_on_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_on[t].vel, xi_on_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].omega, xi_off_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].vel, xi_off_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        cfg.step_lin_cost[t] = step_lin_cost[t];
    }
    cfg.j_mode_flat = j_mode_flat;
    cfg.switch_penalty = switch_penalty;
    cfg.duty_weight = duty_weight;
    cfg.m_target = m_target;
    cfg.max_nodes = max_nodes;

    rc = xl_se3_plan_contacts(&cfg, &res);
    if (rc != XL_SE3_OK) {
        return rc;
    }

    for (t = 0; t <= horizon; ++t) {
        memcpy(poses_rot_out + (size_t)t * 9u, res.poses[t].rot, 9u * sizeof(double));
        memcpy(poses_trans_out + (size_t)t * 3u, res.poses[t].trans, 3u * sizeof(double));
    }
    if (latent_dim > 0 && latent_out) {
        memcpy(latent_out, res.latent_final, (size_t)latent_dim * sizeof(double));
    }
    if (q_mat_out) {
        memcpy(q_mat_out, res.q_mat, (size_t)horizon * (size_t)horizon * sizeof(double));
    }
    stats_u64[0] = res.best_mask;
    stats_u64[1] = res.nodes_visited;
    stats_u64[2] = res.states_pruned;
    stats_f64[0] = res.best_qubo;
    stats_f64[1] = res.best_obj;
    stats_f64[2] = res.const_offset;
    stats_f64[3] = res.best_ising_energy;
    stats_f64[4] = res.max_ortho_err;
    stats_f64[5] = res.latent_norm_drift;
    stats_f64[6] = res.goal_geodesic;
    certified_out[0] = res.certified;
    return XL_SE3_OK;
}

int py_se3_rollout(
    int horizon,
    int latent_dim,
    uint64_t mask,
    const double start_rot[9],
    const double start_trans[3],
    const double goal_rot[9],
    const double goal_trans[3],
    const double *latent_init,
    const double *xi_on_flat,
    const double *xi_off_flat,
    double *poses_rot_out,
    double *poses_trans_out,
    double *latent_out,
    double stats_f64[3]) {
    xl_se3_plan_cfg_t cfg;
    xl_se3_pose_t poses[XL_SE3_MAX_HORIZON + 1];
    double latent_final[XL_SE3_MAX_LATENT];
    int t, rc;

    if (horizon < 1 || horizon > XL_SE3_MAX_HORIZON ||
        latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.horizon = horizon;
    cfg.latent_dim = latent_dim;
    memcpy(cfg.start_pose.rot, start_rot, 9u * sizeof(double));
    memcpy(cfg.start_pose.trans, start_trans, 3u * sizeof(double));
    memcpy(cfg.goal_pose.rot, goal_rot, 9u * sizeof(double));
    memcpy(cfg.goal_pose.trans, goal_trans, 3u * sizeof(double));
    if (latent_dim > 0 && latent_init) {
        memcpy(cfg.latent_init, latent_init, (size_t)latent_dim * sizeof(double));
    }
    for (t = 0; t < horizon; ++t) {
        memcpy(cfg.xi_on[t].omega, xi_on_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_on[t].vel, xi_on_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].omega, xi_off_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].vel, xi_off_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
    }

    rc = xl_se3_rollout(&cfg, mask, poses, latent_final,
                        &stats_f64[0], &stats_f64[1], &stats_f64[2]);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    for (t = 0; t <= horizon; ++t) {
        memcpy(poses_rot_out + (size_t)t * 9u, poses[t].rot, 9u * sizeof(double));
        memcpy(poses_trans_out + (size_t)t * 3u, poses[t].trans, 3u * sizeof(double));
    }
    if (latent_dim > 0 && latent_out) {
        memcpy(latent_out, latent_final, (size_t)latent_dim * sizeof(double));
    }
    return XL_SE3_OK;
}

int py_se3_lie_stability_run(
    int n_steps,
    int latent_dim,
    const double *twists_flat,
    const double *latent_init,
    double out_metrics[4]) {
    xl_se3_pose_t cur, step_pose;
    double latent_buf[XL_SE3_MAX_LATENT];
    double omegas[XL_SE3_MAX_LATENT];
    double norm0 = 0.0;
    double max_ortho = 0.0;
    int t, blk;

    if (n_steps < 1 || latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }
    xl_se3_identity(&cur);
    if (latent_dim > 0) {
        memcpy(latent_buf, latent_init, (size_t)latent_dim * sizeof(double));
        norm0 = xl_se3_vec_norm(latent_buf, (size_t)latent_dim);
    }

    for (t = 0; t < n_steps; ++t) {
        xl_se3_twist_t tw;
        double err;
        memcpy(tw.omega, twists_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(tw.vel, twists_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        if (xl_se3_exp(&tw, &step_pose) != XL_SE3_OK ||
            xl_se3_compose(&cur, &step_pose, &cur) != XL_SE3_OK) {
            return XL_SE3_EINVAL;
        }
        err = xl_se3_ortho_err(&cur);
        if (err > max_ortho) {
            max_ortho = err;
        }
        if (latent_dim > 0) {
            int n_blk = latent_dim / 3;
            memset(omegas, 0, (size_t)latent_dim * sizeof(double));
            for (blk = 0; blk < n_blk; ++blk) {
                size_t off = (size_t)blk * 3u;
                omegas[off] = tw.omega[0];
                omegas[off + 1u] = tw.omega[1];
                omegas[off + 2u] = tw.omega[2];
            }
            xl_block_so3_step_f64(latent_buf, omegas, latent_buf, (size_t)latent_dim, 1);
        }
    }

    out_metrics[0] = max_ortho;
    out_metrics[1] = xl_se3_ortho_err(&cur);
    out_metrics[2] = (latent_dim > 0)
        ? fabs(xl_se3_vec_norm(latent_buf, (size_t)latent_dim) - norm0)
        : 0.0;
    {
        const double *r = cur.rot;
        double det = r[0] * (r[4] * r[8] - r[5] * r[7])
                   - r[1] * (r[3] * r[8] - r[5] * r[6])
                   + r[2] * (r[3] * r[7] - r[4] * r[6]);
        out_metrics[3] = fabs(det - 1.0);
    }
    return XL_SE3_OK;
}
"""


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class Se3PlannerLib:
    """Thin ctypes wrapper around compiled runtime/xl_se3_planner.h."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        dp = ctypes.POINTER(ctypes.c_double)
        up = ctypes.POINTER(ctypes.c_uint64)
        ip = ctypes.POINTER(ctypes.c_int)

        lib.py_se3_exp.argtypes = [dp, dp, dp]
        lib.py_se3_exp.restype = ctypes.c_int

        lib.py_se3_log.argtypes = [dp, dp, dp]
        lib.py_se3_log.restype = ctypes.c_int

        lib.py_se3_compose.argtypes = [dp, dp, dp, dp, dp, dp]
        lib.py_se3_compose.restype = ctypes.c_int

        lib.py_se3_inverse.argtypes = [dp, dp, dp, dp]
        lib.py_se3_inverse.restype = ctypes.c_int

        lib.py_se3_ortho_err.argtypes = [dp]
        lib.py_se3_ortho_err.restype = ctypes.c_double

        lib.py_se3_geodesic_dist.argtypes = [dp, dp, dp, dp]
        lib.py_se3_geodesic_dist.restype = ctypes.c_double

        lib.py_se3_plan_contacts.argtypes = [
            ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp, dp, dp, dp, dp,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_uint64,
            dp, dp, dp, dp, up, dp, ip,
        ]
        lib.py_se3_plan_contacts.restype = ctypes.c_int

        lib.py_se3_rollout.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            dp, dp, dp, dp, dp, dp, dp,
            dp, dp, dp, dp,
        ]
        lib.py_se3_rollout.restype = ctypes.c_int

        lib.py_se3_lie_stability_run.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp, dp,
        ]
        lib.py_se3_lie_stability_run.restype = ctypes.c_int

    def exp(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi_arr = np.ascontiguousarray(xi, dtype=np.float64).reshape(6)
        rot = np.zeros((3, 3), dtype=np.float64)
        trans = np.zeros(3, dtype=np.float64)
        rc = self._lib.py_se3_exp(_dptr(xi_arr), _dptr(rot), _dptr(trans))
        if rc != 0:
            raise ValueError(f"xl_se3_exp failed with rc={rc}")
        return rot, trans

    def log(self, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
        r_arr = np.ascontiguousarray(rot, dtype=np.float64).reshape(9)
        t_arr = np.ascontiguousarray(trans, dtype=np.float64).reshape(3)
        xi = np.zeros(6, dtype=np.float64)
        rc = self._lib.py_se3_log(_dptr(r_arr), _dptr(t_arr), _dptr(xi))
        if rc != 0:
            raise ValueError(f"xl_se3_log failed with rc={rc}")
        return xi

    def compose(
        self,
        r_a: np.ndarray,
        t_a: np.ndarray,
        r_b: np.ndarray,
        t_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        ra = np.ascontiguousarray(r_a, dtype=np.float64).reshape(9)
        ta = np.ascontiguousarray(t_a, dtype=np.float64).reshape(3)
        rb = np.ascontiguousarray(r_b, dtype=np.float64).reshape(9)
        tb = np.ascontiguousarray(t_b, dtype=np.float64).reshape(3)
        ro = np.zeros((3, 3), dtype=np.float64)
        to = np.zeros(3, dtype=np.float64)
        rc = self._lib.py_se3_compose(_dptr(ra), _dptr(ta), _dptr(rb), _dptr(tb), _dptr(ro), _dptr(to))
        if rc != 0:
            raise ValueError(f"xl_se3_compose failed with rc={rc}")
        return ro, to

    def inverse(self, rot: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra = np.ascontiguousarray(rot, dtype=np.float64).reshape(9)
        ta = np.ascontiguousarray(trans, dtype=np.float64).reshape(3)
        ro = np.zeros((3, 3), dtype=np.float64)
        to = np.zeros(3, dtype=np.float64)
        rc = self._lib.py_se3_inverse(_dptr(ra), _dptr(ta), _dptr(ro), _dptr(to))
        if rc != 0:
            raise ValueError(f"xl_se3_inverse failed with rc={rc}")
        return ro, to

    def ortho_err(self, rot: np.ndarray) -> float:
        ra = np.ascontiguousarray(rot, dtype=np.float64).reshape(9)
        return float(self._lib.py_se3_ortho_err(_dptr(ra)))

    def geodesic_dist(
        self,
        r_a: np.ndarray,
        t_a: np.ndarray,
        r_b: np.ndarray,
        t_b: np.ndarray,
    ) -> float:
        ra = np.ascontiguousarray(r_a, dtype=np.float64).reshape(9)
        ta = np.ascontiguousarray(t_a, dtype=np.float64).reshape(3)
        rb = np.ascontiguousarray(r_b, dtype=np.float64).reshape(9)
        tb = np.ascontiguousarray(t_b, dtype=np.float64).reshape(3)
        return float(self._lib.py_se3_geodesic_dist(_dptr(ra), _dptr(ta), _dptr(rb), _dptr(tb)))

    def plan_contacts(
        self,
        scenario: dict[str, Any],
        max_nodes: int = 0,
    ) -> dict[str, Any]:
        h = int(scenario["horizon"])
        latent_init = np.ascontiguousarray(scenario["latent_init"], dtype=np.float64)
        dim = int(latent_init.size)
        s_rot = np.ascontiguousarray(scenario["start_rot"], dtype=np.float64).reshape(9)
        s_trans = np.ascontiguousarray(scenario["start_trans"], dtype=np.float64).reshape(3)
        g_rot = np.ascontiguousarray(scenario["goal_rot"], dtype=np.float64).reshape(9)
        g_trans = np.ascontiguousarray(scenario["goal_trans"], dtype=np.float64).reshape(3)
        xi_on = np.ascontiguousarray(scenario["xi_on"], dtype=np.float64).reshape(h, 6)
        xi_off = np.ascontiguousarray(scenario["xi_off"], dtype=np.float64).reshape(h, 6)
        lin_cost = np.ascontiguousarray(scenario["step_lin_cost"], dtype=np.float64).reshape(h)
        j_mode_raw = scenario.get("j_mode")
        if j_mode_raw is not None:
            j_mode = np.ascontiguousarray(j_mode_raw, dtype=np.float64).reshape(h, h)
            j_ptr = _dptr(j_mode)
        else:
            j_ptr = ctypes.POINTER(ctypes.c_double)()

        poses_rot = np.zeros((h + 1, 3, 3), dtype=np.float64)
        poses_trans = np.zeros((h + 1, 3), dtype=np.float64)
        latent_out = np.zeros(max(dim, 1), dtype=np.float64)
        q_mat = np.zeros((h, h), dtype=np.float64)
        stats_u64 = np.zeros(3, dtype=np.uint64)
        stats_f64 = np.zeros(7, dtype=np.float64)
        cert_out = (ctypes.c_int * 1)(0)

        t0 = time.perf_counter()
        rc = self._lib.py_se3_plan_contacts(
            h, dim,
            _dptr(s_rot), _dptr(s_trans),
            _dptr(g_rot), _dptr(g_trans),
            _dptr(latent_init) if dim > 0 else ctypes.POINTER(ctypes.c_double)(),
            _dptr(xi_on), _dptr(xi_off), _dptr(lin_cost), j_ptr,
            float(scenario["switch_penalty"]),
            float(scenario["duty_weight"]),
            float(scenario["m_target"]),
            ctypes.c_uint64(max_nodes),
            _dptr(poses_rot), _dptr(poses_trans),
            _dptr(latent_out) if dim > 0 else ctypes.POINTER(ctypes.c_double)(),
            _dptr(q_mat),
            stats_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            _dptr(stats_f64),
            cert_out,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise ValueError(f"xl_se3_plan_contacts failed with rc={rc}")

        return {
            "rc": int(rc),
            "best_mask": int(stats_u64[0]),
            "nodes_visited": int(stats_u64[1]),
            "states_pruned": int(stats_u64[2]),
            "best_qubo": float(stats_f64[0]),
            "best_obj": float(stats_f64[1]),
            "const_offset": float(stats_f64[2]),
            "best_ising_energy": float(stats_f64[3]),
            "max_ortho_err": float(stats_f64[4]),
            "latent_norm_drift": float(stats_f64[5]),
            "goal_geodesic": float(stats_f64[6]),
            "certified": int(cert_out[0]),
            "latency_ms": float(elapsed_ms),
            "poses_rot": poses_rot,
            "poses_trans": poses_trans,
            "latent_final": latent_out[:dim].copy(),
            "q_mat": q_mat,
        }

    def rollout(self, scenario: dict[str, Any], mask: int) -> dict[str, Any]:
        h = int(scenario["horizon"])
        latent_init = np.ascontiguousarray(scenario["latent_init"], dtype=np.float64)
        dim = int(latent_init.size)
        s_rot = np.ascontiguousarray(scenario["start_rot"], dtype=np.float64).reshape(9)
        s_trans = np.ascontiguousarray(scenario["start_trans"], dtype=np.float64).reshape(3)
        g_rot = np.ascontiguousarray(scenario["goal_rot"], dtype=np.float64).reshape(9)
        g_trans = np.ascontiguousarray(scenario["goal_trans"], dtype=np.float64).reshape(3)
        xi_on = np.ascontiguousarray(scenario["xi_on"], dtype=np.float64).reshape(h, 6)
        xi_off = np.ascontiguousarray(scenario["xi_off"], dtype=np.float64).reshape(h, 6)

        poses_rot = np.zeros((h + 1, 3, 3), dtype=np.float64)
        poses_trans = np.zeros((h + 1, 3), dtype=np.float64)
        latent_out = np.zeros(max(dim, 1), dtype=np.float64)
        stats_f64 = np.zeros(3, dtype=np.float64)

        rc = self._lib.py_se3_rollout(
            h, dim, ctypes.c_uint64(mask),
            _dptr(s_rot), _dptr(s_trans),
            _dptr(g_rot), _dptr(g_trans),
            _dptr(latent_init) if dim > 0 else ctypes.POINTER(ctypes.c_double)(),
            _dptr(xi_on), _dptr(xi_off),
            _dptr(poses_rot), _dptr(poses_trans),
            _dptr(latent_out) if dim > 0 else ctypes.POINTER(ctypes.c_double)(),
            _dptr(stats_f64),
        )
        if rc != 0:
            raise ValueError(f"xl_se3_rollout failed with rc={rc}")
        return {
            "poses_rot": poses_rot,
            "poses_trans": poses_trans,
            "latent_final": latent_out[:dim].copy(),
            "max_ortho_err": float(stats_f64[0]),
            "latent_norm_drift": float(stats_f64[1]),
            "goal_geodesic": float(stats_f64[2]),
        }

    def lie_stability_run(self, twists: np.ndarray, latent_init: np.ndarray) -> dict[str, float]:
        tw = np.ascontiguousarray(twists, dtype=np.float64)
        h0 = np.ascontiguousarray(latent_init, dtype=np.float64)
        out = np.zeros(4, dtype=np.float64)
        rc = self._lib.py_se3_lie_stability_run(
            int(tw.shape[0]), int(h0.size), _dptr(tw), _dptr(h0), _dptr(out),
        )
        if rc != 0:
            raise ValueError(f"py_se3_lie_stability_run failed with rc={rc}")
        return {
            "max_ortho_err": float(out[0]),
            "final_ortho_err": float(out[1]),
            "latent_norm_drift": float(out[2]),
            "final_det_err": float(out[3]),
        }


@contextmanager
def open_se3_planner() -> Iterator[Se3PlannerLib]:
    gcc = shutil.which("gcc")
    if gcc is None:
        raise RuntimeError("gcc not found on PATH")
    with tempfile.TemporaryDirectory(prefix="xl_se3_planner_") as tmp:
        c_path = Path(tmp) / "wrap.c"
        so_path = Path(tmp) / "libxl_se3_planner.so"
        c_path.write_text(_C_WRAPPER_SRC, encoding="utf-8")
        cmd = [
            gcc, "-O3", "-std=c99", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            f"-I{RUNTIME_DIR}",
            str(c_path), "-o", str(so_path), "-lm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile wrapper:\n{proc.stderr}")
        lib = ctypes.CDLL(str(so_path))
        yield Se3PlannerLib(lib)


def eval_qubo(q_mat: np.ndarray, mask: int) -> float:
    h = q_mat.shape[0]
    x = np.array([(mask >> i) & 1 for i in range(h)], dtype=np.float64)
    return float(x @ q_mat @ x)


def brute_force_qubo(q_mat: np.ndarray) -> tuple[int, float]:
    h = q_mat.shape[0]
    if h > 16:
        raise ValueError(f"brute_force_qubo capped at H<=16, got {h}")
    q_sym = 0.5 * (q_mat + q_mat.T)
    diag = np.diag(q_sym)
    upper = np.triu(q_sym, 1) * 2.0
    best_mask = 0
    best_val = 0.0
    masks = np.arange(1 << h, dtype=np.uint64)
    # Chunk to stay low RAM for H=16.
    chunk = 4096
    first = True
    for start in range(0, 1 << h, chunk):
        sub = masks[start:start + chunk]
        bits = ((sub[:, None] >> np.arange(h, dtype=np.uint64)) & 1).astype(np.float64)
        vals = bits @ diag + np.sum((bits @ upper) * bits, axis=1)
        idx = int(np.argmin(vals))
        cand = float(vals[idx])
        if first or cand < best_val:
            first = False
            best_val = cand
            best_mask = int(sub[idx])
    return best_mask, best_val


def greedy_sequential_qubo(q_mat: np.ndarray) -> tuple[int, float]:
    """Myopic left-to-right greedy baseline choosing x_t in {0, 1} once per step."""
    h = q_mat.shape[0]
    q_sym = 0.5 * (q_mat + q_mat.T)
    mask = 0
    for t in range(h):
        delta = float(q_sym[t, t])
        for s in range(t):
            if (mask >> s) & 1:
                delta += 2.0 * float(q_sym[s, t])
        if delta < 0.0:
            mask |= (1 << t)
    return mask, eval_qubo(q_sym, mask)


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ], dtype=np.float64)


def euler_stability_run(twists: np.ndarray, latent_init: np.ndarray) -> dict[str, float]:
    """Naive Euclidean Euler integration: R <- R + [w]_x R, h <- h + [w]_x h."""
    rot = np.eye(3, dtype=np.float64)
    h_vec = latent_init.astype(np.float64).copy()
    norm0 = float(np.linalg.norm(h_vec))
    max_ortho = 0.0
    n_blk = h_vec.size // 3
    for t in range(twists.shape[0]):
        w = twists[t, :3]
        sk = _skew(w)
        rot = rot + rot @ sk
        err = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro"))
        if math.isfinite(err) and err > max_ortho:
            max_ortho = err
        for blk in range(n_blk):
            off = blk * 3
            h_vec[off:off + 3] = h_vec[off:off + 3] + np.cross(w, h_vec[off:off + 3])
    final_ortho = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro"))
    det_err = float(abs(np.linalg.det(rot) - 1.0))
    norm_drift = float(abs(np.linalg.norm(h_vec) - norm0))
    return {
        "max_ortho_err": max_ortho,
        "final_ortho_err": final_ortho,
        "latent_norm_drift": norm_drift,
        "final_det_err": det_err,
    }


def make_scenario(
    name: str,
    horizon: int,
    latent_dim: int = 24,
    lib: Se3PlannerLib | None = None,
) -> dict[str, Any]:
    """Build deterministic robotic hybrid contact-scheduling scenarios."""
    if name == "quadruped_gait":
        idx = np.arange(horizon, dtype=np.float64)
        phase = 2.0 * math.pi * idx / max(horizon / 2.0, 1.0)
        xi_on = np.zeros((horizon, 6), dtype=np.float64)
        xi_off = np.zeros((horizon, 6), dtype=np.float64)
        xi_on[:, 0] = 0.04 * np.sin(phase)
        xi_on[:, 1] = 0.06 * np.cos(phase)
        xi_on[:, 2] = 0.08
        xi_on[:, 3] = 0.22
        xi_on[:, 4] = 0.04 * np.sin(phase)
        xi_on[:, 5] = 0.03 * np.abs(np.cos(phase))

        xi_off[:, 0] = -0.02 * np.sin(phase)
        xi_off[:, 1] = 0.03 * np.sin(0.5 * phase)
        xi_off[:, 2] = 0.01
        xi_off[:, 3] = 0.06
        xi_off[:, 4] = -0.01 * np.cos(phase)
        xi_off[:, 5] = -0.015

        lin_cost = -1.6 + 0.55 * np.sin(phase + 0.4) - 0.35 * np.cos(2.0 * phase)
        j_mode = np.zeros((horizon, horizon), dtype=np.float64)
        for i in range(horizon):
            for j in range(i + 1, horizon):
                # Alternating gait anti-correlation + mid-horizon footfall conflict.
                dist = j - i
                if dist == 2:
                    val = -0.42
                elif dist == 3:
                    val = 0.58
                elif dist == 4:
                    val = -0.25
                else:
                    val = 0.14 * math.cos(0.9 * (i - j)) * math.exp(-0.12 * dist)
                j_mode[i, j] = val
                j_mode[j, i] = val
        switch_penalty = 0.65
        duty_weight = 0.45
        m_target = 0.5 * horizon
        seed = 101 + horizon

    elif name == "drone_6dof_dock":
        idx = np.arange(horizon, dtype=np.float64)
        frac = idx / max(horizon - 1, 1)
        xi_on = np.zeros((horizon, 6), dtype=np.float64)
        xi_off = np.zeros((horizon, 6), dtype=np.float64)
        xi_on[:, 0] = 0.09 * np.cos(math.pi * frac)
        xi_on[:, 1] = 0.07 * np.sin(1.5 * math.pi * frac)
        xi_on[:, 2] = 0.14 * (1.0 - 0.5 * frac)
        xi_on[:, 3] = 0.18 + 0.08 * np.sin(math.pi * frac)
        xi_on[:, 4] = 0.11 * np.cos(math.pi * frac)
        xi_on[:, 5] = 0.09 * (1.0 - frac)

        xi_off[:, 0] = 0.02 * np.sin(2.0 * math.pi * frac)
        xi_off[:, 1] = -0.02 * np.cos(math.pi * frac)
        xi_off[:, 2] = 0.03
        xi_off[:, 3] = 0.08
        xi_off[:, 4] = 0.02
        xi_off[:, 5] = -0.01

        lin_cost = -1.4 + 0.8 * (frac - 0.55) ** 2 + 0.4 * np.cos(2.4 * math.pi * frac)
        j_mode = np.zeros((horizon, horizon), dtype=np.float64)
        for i in range(horizon):
            for j in range(i + 1, horizon):
                dist = j - i
                # Thermal/battery burst penalty for long-range coupled firings.
                val = 0.36 if dist in (2, 5) else (-0.28 if dist == 3 else 0.18 * math.sin(0.7 * (i + j)))
                j_mode[i, j] = val
                j_mode[j, i] = val
        switch_penalty = 0.78
        duty_weight = 0.52
        m_target = round(0.55 * horizon)
        seed = 202 + horizon

    elif name == "arm_grasp":
        idx = np.arange(horizon, dtype=np.float64)
        frac = idx / max(horizon - 1, 1)
        xi_on = np.zeros((horizon, 6), dtype=np.float64)
        xi_off = np.zeros((horizon, 6), dtype=np.float64)
        xi_on[:, 0] = 0.11 * np.sin(math.pi * frac)
        xi_on[:, 1] = -0.09 * np.cos(1.2 * math.pi * frac)
        xi_on[:, 2] = 0.12
        xi_on[:, 3] = 0.10 + 0.05 * np.cos(math.pi * frac)
        xi_on[:, 4] = 0.13 * np.sin(math.pi * frac)
        xi_on[:, 5] = -0.06 * np.sin(2.0 * math.pi * frac)

        xi_off[:, 0] = 0.015
        xi_off[:, 1] = -0.015
        xi_off[:, 2] = 0.025
        xi_off[:, 3] = 0.04
        xi_off[:, 4] = 0.015
        xi_off[:, 5] = -0.01

        lin_cost = -1.25 - 0.9 * np.exp(-8.0 * (frac - 0.72) ** 2) + 0.65 * np.sin(3.0 * math.pi * frac)
        j_mode = np.zeros((horizon, horizon), dtype=np.float64)
        for i in range(horizon):
            for j in range(i + 1, horizon):
                dist = j - i
                # Gripper resonance coupling: avoid simultaneous early+late lock spikes.
                val = 0.55 * math.cos(0.65 * dist) * (1.0 if (i + j) % 2 == 0 else -0.65)
                if dist == 1:
                    val -= 0.12
                j_mode[i, j] = val
                j_mode[j, i] = val
        switch_penalty = 0.85
        duty_weight = 0.60
        m_target = round(0.45 * horizon)
        seed = 303 + horizon

    else:
        raise ValueError(f"Unknown scenario: {name}")

    rng = np.random.default_rng(seed)
    latent_init = rng.normal(0.0, 1.0, size=latent_dim)
    latent_init /= np.linalg.norm(latent_init)
    latent_init *= 2.0

    start_rot = np.eye(3, dtype=np.float64)
    start_trans = np.zeros(3, dtype=np.float64)

    # Construct a reachable target goal pose corresponding to a nominal contact mask.
    nom_mask = 0
    for t in range(horizon):
        if (t % 2 == 0) or (t >= horizon - max(2, horizon // 4)):
            nom_mask |= (1 << t)

    goal_rot = np.eye(3, dtype=np.float64)
    goal_trans = np.array([horizon * 0.14, 0.25, 0.12], dtype=np.float64)
    if lib is not None:
        cur_r, cur_t = start_rot.copy(), start_trans.copy()
        for t in range(horizon):
            tw = xi_on[t] if ((nom_mask >> t) & 1) else xi_off[t]
            dr, dt = lib.exp(tw)
            cur_r, cur_t = lib.compose(cur_r, cur_t, dr, dt)
        goal_rot, goal_trans = cur_r, cur_t

    return {
        "name": name,
        "horizon": horizon,
        "latent_dim": latent_dim,
        "start_rot": start_rot,
        "start_trans": start_trans,
        "goal_rot": goal_rot,
        "goal_trans": goal_trans,
        "latent_init": latent_init,
        "xi_on": xi_on,
        "xi_off": xi_off,
        "step_lin_cost": lin_cost,
        "j_mode": j_mode,
        "switch_penalty": switch_penalty,
        "duty_weight": duty_weight,
        "m_target": m_target,
    }


def run_benchmarks(horizons: tuple[int, ...] = (8, 12, 16, 20)) -> dict[str, Any]:
    scenario_names = ("quadruped_gait", "drone_6dof_dock", "arm_grasp")
    with open_se3_planner() as lib:
        # Part 1: Stability comparison (K = 100, 500)
        stability: list[dict[str, Any]] = []
        rng = np.random.default_rng(2026)
        latent0 = rng.normal(0.0, 1.0, size=24)
        latent0 = latent0 / np.linalg.norm(latent0) * 2.0
        for steps in (100, 500):
            twists = np.zeros((steps, 6), dtype=np.float64)
            twists[:, :3] = rng.normal(0.0, 0.14, size=(steps, 3))
            twists[:, 3:] = rng.normal(0.0, 0.08, size=(steps, 3))
            lie_res = lib.lie_stability_run(twists, latent0)
            euler_res = euler_stability_run(twists, latent0)
            stability.append({
                "steps": steps,
                "latent_dim": 24,
                "lie_se3": lie_res,
                "euclidean_euler": euler_res,
            })

        # Part 2: Certified QUBO B&B vs Greedy across 3 scenarios x H in {8, 12, 16, 20}
        planner_rows: list[dict[str, Any]] = []
        certified_count = 0
        greedy_beat_count = 0
        greedy_subopt_count = 0
        bf_checked = 0
        bf_exact = 0

        for name in scenario_names:
            for h in horizons:
                sc = make_scenario(name, h, latent_dim=24, lib=lib)
                res = lib.plan_contacts(sc, max_nodes=0)
                g_mask, g_qubo = greedy_sequential_qubo(res["q_mat"])
                g_obj = g_qubo + res["const_offset"]
                g_roll = lib.rollout(sc, g_mask)

                gap = g_obj - res["best_obj"]
                if res["certified"] == 1:
                    certified_count += 1
                if gap < -1e-10:
                    greedy_beat_count += 1
                if gap > 1e-9:
                    greedy_subopt_count += 1

                bf_gap = None
                if h <= 12:
                    bf_checked += 1
                    _, bf_qubo = brute_force_qubo(res["q_mat"])
                    bf_gap = abs(res["best_qubo"] - bf_qubo)
                    if bf_gap <= 1e-10 * (1.0 + abs(bf_qubo)):
                        bf_exact += 1

                # Median latency over 5 runs for cleaner timing on fast H.
                times_ms = [res["latency_ms"]]
                for _ in range(4):
                    r_rep = lib.plan_contacts(sc, max_nodes=0)
                    times_ms.append(r_rep["latency_ms"])
                med_ms = float(np.median(times_ms))

                planner_rows.append({
                    "scenario": name,
                    "horizon": h,
                    "search_space": 1 << h,
                    "certified": bool(res["certified"] == 1),
                    "best_mask": res["best_mask"],
                    "best_obj": res["best_obj"],
                    "best_qubo": res["best_qubo"],
                    "greedy_mask": g_mask,
                    "greedy_obj": g_obj,
                    "greedy_gap": gap,
                    "greedy_goal_geodesic": g_roll["goal_geodesic"],
                    "bnb_goal_geodesic": res["goal_geodesic"],
                    "max_ortho_err": res["max_ortho_err"],
                    "latent_norm_drift": res["latent_norm_drift"],
                    "nodes_visited": res["nodes_visited"],
                    "states_pruned": res["states_pruned"],
                    "prune_ratio": float(res["states_pruned"]) / float(1 << h),
                    "median_latency_ms": med_ms,
                    "bf_qubo_abs_diff": bf_gap,
                })

    total = len(planner_rows)
    return {
        "schema": "xeno-se3-planner/1.0",
        "header": "runtime/xl_se3_planner.h",
        "summary": {
            "total_instances": total,
            "certified_count": certified_count,
            "certified_pct": 100.0 * certified_count / max(total, 1),
            "greedy_beats_bnb": greedy_beat_count,
            "bnb_strictly_beats_greedy": greedy_subopt_count,
            "brute_force_checked": bf_checked,
            "brute_force_exact": bf_exact,
            "max_lie_ortho_err_500": max(s["lie_se3"]["max_ortho_err"] for s in stability),
            "max_lie_latent_drift_500": max(s["lie_se3"]["latent_norm_drift"] for s in stability),
            "max_euler_ortho_err_500": max(s["euclidean_euler"]["max_ortho_err"] for s in stability),
            "max_euler_latent_drift_500": max(s["euclidean_euler"]["latent_norm_drift"] for s in stability),
        },
        "stability": stability,
        "planner": planner_rows,
    }


def _print_summary(report: dict[str, Any]) -> None:
    s = report["summary"]
    print("=== XL-SE(3) Lie Transport Stability ===")
    for row in report["stability"]:
        lie = row["lie_se3"]
        eul = row["euclidean_euler"]
        print(
            f"K={row['steps']:>3d} | Lie ortho={lie['max_ortho_err']:.2e} "
            f"drift={lie['latent_norm_drift']:.2e} det={lie['final_det_err']:.2e} | "
            f"Euler ortho={eul['max_ortho_err']:.2e} drift={eul['latent_norm_drift']:.2e}"
        )
    print("\n=== Certified XL-SE(3) + QUBO B&B vs Greedy ===")
    for r in report["planner"]:
        bf_s = f"{r['bf_qubo_abs_diff']:.1e}" if r["bf_qubo_abs_diff"] is not None else "n/a"
        print(
            f"{r['scenario']:<16s} H={r['horizon']:>2d} | cert={int(r['certified'])} "
            f"bnb={r['best_obj']:>7.3f} grd={r['greedy_obj']:>7.3f} gap={r['greedy_gap']:>+6.3f} | "
            f"nodes={r['nodes_visited']:>6d} pruned={r['prune_ratio']*100:5.1f}% "
            f"ms={r['median_latency_ms']:6.3f} bf={bf_s} ortho={r['max_ortho_err']:.1e} "
            f"ldrift={r['latent_norm_drift']:.1e}"
        )
    print(
        f"\nSUMMARY: {s['certified_count']}/{s['total_instances']} certified "
        f"({s['certified_pct']:.1f}%), greedy_beats_bnb={s['greedy_beats_bnb']}, "
        f"bnb_strictly_beats_greedy={s['bnb_strictly_beats_greedy']}, "
        f"bf_exact={s['brute_force_exact']}/{s['brute_force_checked']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark runtime/xl_se3_planner.h")
    parser.add_argument("--json", type=str, default="", help="Write JSON results to path")
    args = parser.parse_args()

    report = run_benchmarks()
    _print_summary(report)
    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
