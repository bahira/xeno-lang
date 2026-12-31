#!/usr/bin/env python3
"""Block-SO(3) Invertible RevNet Latent Dynamics Benchmark (MIT, clean-room).

Demonstrates exact norm-preserving, O(1)-memory invertible Lie algebra SO(3)
latent thought transitions across three parts:

- Part 1: Extreme horizon stability & exact backtracking (K in {1, 10, 50, 100, 500})
          comparing Unconstrained Residual MLP (FP32) vs Block-SO(3) RevNet (PyTorch
          FP32) vs Block-SO(3) RevNet (C99 FP64 via runtime/xl_lie_so3.h).
- Part 2: Trained multi-hop chains (H1..H3 train, OOD4 test, torch.set_num_threads(1))
          reusing gen_chains_batch from notebooks/latent_thought_lab.py. Compares
          an unconstrained residual latent step against an invertible ctx-conditioned
          Block-SO(3) RevNet step on accuracy, long-horizon norm drift, and K=100
          exact backtracking error.
- Part 3: C99 runtime/xl_lie_so3.h parity vs NumPy FP64 reference, K=500 norm drift,
          K=100 RevNet backtracking error, and median ns/step throughput (ROUNDS=5,
          10000 steps).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

HEADER_PATH = ROOT / "runtime" / "xl_lie_so3.h"

# --------------------------------------------------------------------------
# C99 wrapper compilation & ctypes bindings (temp dir cleaned up on close)
# --------------------------------------------------------------------------

_C_WRAPPER_SRC = r"""
/* SPDX-License-Identifier: MIT */
#include "xl_lie_so3.h"

void py_xl_block_so3_step_f64(
    const double *h_in, const double *omegas, double *h_out,
    size_t dim, int dir) {
    xl_block_so3_step_f64(h_in, omegas, h_out, dim, dir);
}

void py_xl_block_so3_step_f32(
    const float *h_in, const float *omegas, float *h_out,
    size_t dim, int dir) {
    xl_block_so3_step_f32(h_in, omegas, h_out, dim, dir);
}

void py_xl_block_so3_perm_f64(
    const double *in_vec, double *out_vec, size_t dim, size_t shift, int dir) {
    xl_block_so3_perm_f64(in_vec, out_vec, dim, shift, dir);
}

int py_xl_block_so3_revnet_step_f64(
    const double *h_in, double *h_out, size_t dim,
    const double *w_g, const double *b_g,
    const double *w_f, const double *b_f,
    double scale) {
    return xl_block_so3_revnet_step_f64(h_in, h_out, dim, w_g, b_g, w_f, b_f, scale);
}

int py_xl_block_so3_revnet_inv_f64(
    const double *h_in, double *h_out, size_t dim,
    const double *w_g, const double *b_g,
    const double *w_f, const double *b_f,
    double scale) {
    return xl_block_so3_revnet_inv_f64(h_in, h_out, dim, w_g, b_g, w_f, b_f, scale);
}

double py_bench_so3_step_f64(
    double *h_buf, const double *omegas, size_t dim, size_t steps) {
    size_t i;
    for (i = 0u; i < steps; ++i) {
        xl_block_so3_step_f64(h_buf, omegas, h_buf, dim, 1);
    }
    return h_buf[0];
}

double py_bench_so3_revnet_f64(
    double *h_buf, size_t dim,
    const double *w_g, const double *b_g,
    const double *w_f, const double *b_f,
    double scale, size_t steps) {
    size_t i;
    for (i = 0u; i < steps; ++i) {
        (void)xl_block_so3_revnet_step_f64(h_buf, h_buf, dim, w_g, b_g, w_f, b_f, scale);
    }
    return h_buf[0];
}
"""


class LieSO3CLib:
    """Thin ctypes handle around runtime/xl_lie_so3.h compiled into a temp dir."""

    def __init__(self, header_path: Path = HEADER_PATH) -> None:
        if shutil.which("gcc") is None:
            raise RuntimeError("gcc is required to compile runtime/xl_lie_so3.h")
        self._tmpdir = Path(tempfile.mkdtemp(prefix="xl_lie_so3_"))
        try:
            c_path = self._tmpdir / "wrapper.c"
            so_path = self._tmpdir / "libxl_lie_so3.so"
            c_path.write_text(_C_WRAPPER_SRC, encoding="utf-8")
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
                f"-I{header_path.parent}",
                str(c_path),
                "-o",
                str(so_path),
                "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"gcc failed:\n{proc.stdout}\n{proc.stderr}")
            self._lib = ctypes.CDLL(str(so_path))
            self._bind()
        except Exception:
            self.close()
            raise

    def _bind(self) -> None:
        dp = ctypes.POINTER(ctypes.c_double)
        fp = ctypes.POINTER(ctypes.c_float)

        self._lib.py_xl_block_so3_step_f64.argtypes = [dp, dp, dp, ctypes.c_size_t, ctypes.c_int]
        self._lib.py_xl_block_so3_step_f64.restype = None

        self._lib.py_xl_block_so3_step_f32.argtypes = [fp, fp, fp, ctypes.c_size_t, ctypes.c_int]
        self._lib.py_xl_block_so3_step_f32.restype = None

        self._lib.py_xl_block_so3_perm_f64.argtypes = [
            dp,
            dp,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self._lib.py_xl_block_so3_perm_f64.restype = None

        self._lib.py_xl_block_so3_revnet_step_f64.argtypes = [
            dp,
            dp,
            ctypes.c_size_t,
            dp,
            dp,
            dp,
            dp,
            ctypes.c_double,
        ]
        self._lib.py_xl_block_so3_revnet_step_f64.restype = ctypes.c_int

        self._lib.py_xl_block_so3_revnet_inv_f64.argtypes = [
            dp,
            dp,
            ctypes.c_size_t,
            dp,
            dp,
            dp,
            dp,
            ctypes.c_double,
        ]
        self._lib.py_xl_block_so3_revnet_inv_f64.restype = ctypes.c_int

        self._lib.py_bench_so3_step_f64.argtypes = [dp, dp, ctypes.c_size_t, ctypes.c_size_t]
        self._lib.py_bench_so3_step_f64.restype = ctypes.c_double

        self._lib.py_bench_so3_revnet_f64.argtypes = [
            dp,
            ctypes.c_size_t,
            dp,
            dp,
            dp,
            dp,
            ctypes.c_double,
            ctypes.c_size_t,
        ]
        self._lib.py_bench_so3_revnet_f64.restype = ctypes.c_double

    @staticmethod
    def _dp(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    @staticmethod
    def _fp(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def step_f64(self, h_in: np.ndarray, omegas: np.ndarray, direction: int = 1) -> np.ndarray:
        h = np.ascontiguousarray(h_in, dtype=np.float64)
        w = np.ascontiguousarray(omegas, dtype=np.float64)
        out = np.empty_like(h)
        self._lib.py_xl_block_so3_step_f64(self._dp(h), self._dp(w), self._dp(out), h.size, int(direction))
        return out

    def step_f32(self, h_in: np.ndarray, omegas: np.ndarray, direction: int = 1) -> np.ndarray:
        h = np.ascontiguousarray(h_in, dtype=np.float32)
        w = np.ascontiguousarray(omegas, dtype=np.float32)
        out = np.empty_like(h)
        self._lib.py_xl_block_so3_step_f32(self._fp(h), self._fp(w), self._fp(out), h.size, int(direction))
        return out

    def perm_f64(self, in_vec: np.ndarray, shift: int, direction: int = 1) -> np.ndarray:
        x = np.ascontiguousarray(in_vec, dtype=np.float64)
        out = np.empty_like(x)
        self._lib.py_xl_block_so3_perm_f64(self._dp(x), self._dp(out), x.size, int(shift), int(direction))
        return out

    def revnet_step_f64(
        self,
        h_in: np.ndarray,
        w_g: np.ndarray,
        b_g: np.ndarray,
        w_f: np.ndarray,
        b_f: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        h = np.ascontiguousarray(h_in, dtype=np.float64)
        wg = np.ascontiguousarray(w_g, dtype=np.float64)
        bg = np.ascontiguousarray(b_g, dtype=np.float64)
        wf = np.ascontiguousarray(w_f, dtype=np.float64)
        bf = np.ascontiguousarray(b_f, dtype=np.float64)
        out = np.empty_like(h)
        rc = self._lib.py_xl_block_so3_revnet_step_f64(
            self._dp(h),
            self._dp(out),
            h.size,
            self._dp(wg),
            self._dp(bg),
            self._dp(wf),
            self._dp(bf),
            float(scale),
        )
        if rc != 0:
            raise ValueError(f"xl_block_so3_revnet_step_f64 returned {rc}")
        return out

    def revnet_inv_f64(
        self,
        h_in: np.ndarray,
        w_g: np.ndarray,
        b_g: np.ndarray,
        w_f: np.ndarray,
        b_f: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        h = np.ascontiguousarray(h_in, dtype=np.float64)
        wg = np.ascontiguousarray(w_g, dtype=np.float64)
        bg = np.ascontiguousarray(b_g, dtype=np.float64)
        wf = np.ascontiguousarray(w_f, dtype=np.float64)
        bf = np.ascontiguousarray(b_f, dtype=np.float64)
        out = np.empty_like(h)
        rc = self._lib.py_xl_block_so3_revnet_inv_f64(
            self._dp(h),
            self._dp(out),
            h.size,
            self._dp(wg),
            self._dp(bg),
            self._dp(wf),
            self._dp(bf),
            float(scale),
        )
        if rc != 0:
            raise ValueError(f"xl_block_so3_revnet_inv_f64 returned {rc}")
        return out

    def bench_step_f64(self, h_init: np.ndarray, omegas: np.ndarray, steps: int) -> tuple[float, float]:
        h_buf = np.ascontiguousarray(h_init, dtype=np.float64).copy()
        w = np.ascontiguousarray(omegas, dtype=np.float64)
        t0 = time.perf_counter_ns()
        sink = float(self._lib.py_bench_so3_step_f64(self._dp(h_buf), self._dp(w), h_buf.size, int(steps)))
        elapsed_ns = float(time.perf_counter_ns() - t0)
        return elapsed_ns / float(steps), sink

    def bench_revnet_f64(
        self,
        h_init: np.ndarray,
        w_g: np.ndarray,
        b_g: np.ndarray,
        w_f: np.ndarray,
        b_f: np.ndarray,
        scale: float,
        steps: int,
    ) -> tuple[float, float]:
        h_buf = np.ascontiguousarray(h_init, dtype=np.float64).copy()
        wg = np.ascontiguousarray(w_g, dtype=np.float64)
        bg = np.ascontiguousarray(b_g, dtype=np.float64)
        wf = np.ascontiguousarray(w_f, dtype=np.float64)
        bf = np.ascontiguousarray(b_f, dtype=np.float64)
        t0 = time.perf_counter_ns()
        sink = float(
            self._lib.py_bench_so3_revnet_f64(
                self._dp(h_buf),
                h_buf.size,
                self._dp(wg),
                self._dp(bg),
                self._dp(wf),
                self._dp(bf),
                float(scale),
                int(steps),
            )
        )
        elapsed_ns = float(time.perf_counter_ns() - t0)
        return elapsed_ns / float(steps), sink

    def close(self) -> None:
        if getattr(self, "_tmpdir", None) is not None and self._tmpdir.exists():
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def __enter__(self) -> "LieSO3CLib":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Pure NumPy FP64 reference implementation
# --------------------------------------------------------------------------


def numpy_block_so3_step_f64(h: np.ndarray, omegas: np.ndarray, direction: int = 1) -> np.ndarray:
    """Exact NumPy FP64 reference matching xl_block_so3_step_f64."""
    h64 = np.asarray(h, dtype=np.float64)
    w64 = np.asarray(omegas, dtype=np.float64)
    dim = h64.shape[-1]
    n_blk = dim // 3
    out = h64.copy()
    if n_blk == 0:
        return out
    v = h64[..., : n_blk * 3].reshape(*h64.shape[:-1], n_blk, 3)
    w = w64[..., : n_blk * 3].reshape(*w64.shape[:-1], n_blk, 3)
    th2 = np.sum(w * w, axis=-1, keepdims=True)
    small = th2 < 1e-8
    safe_th2 = np.where(small, 1.0, th2)
    safe_th = np.sqrt(safe_th2)
    safe_sh = np.sin(0.5 * safe_th)
    a_taylor = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0
    b_taylor = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
    a_exact = np.sin(safe_th) / safe_th
    b_exact = (2.0 * safe_sh * safe_sh) / safe_th2
    coef_a = np.where(small, a_taylor, a_exact) * (1.0 if direction >= 0 else -1.0)
    coef_b = np.where(small, b_taylor, b_exact)
    c1 = np.cross(w, v)
    c2 = np.cross(w, c1)
    out[..., : n_blk * 3] = (v + coef_a * c1 + coef_b * c2).reshape(*h64.shape[:-1], n_blk * 3)
    return out


# --------------------------------------------------------------------------
# Differentiable PyTorch Block-SO(3) RevNet (double-where autograd-safe)
# --------------------------------------------------------------------------


def _build_torch_modules():
    import torch
    import torch.nn as nn

    def block_so3_step_torch(h: torch.Tensor, omegas: torch.Tensor, direction: int = 1) -> torch.Tensor:
        """Autograd-safe block-diagonal SO(3) Rodrigues rotation.

        Uses the double-where pattern around th2 == 0 so gradients at omega == 0
        are finite and exact (zero NaN from 0 * inf in masked sqrt/div branches).
        """
        dim = h.shape[-1]
        n_blk = dim // 3
        if n_blk == 0:
            return h
        v = h[..., : n_blk * 3].reshape(*h.shape[:-1], n_blk, 3)
        w = omegas[..., : n_blk * 3].reshape(*omegas.shape[:-1], n_blk, 3)
        th2 = (w * w).sum(dim=-1, keepdim=True)
        small = th2 < 1e-4
        ones = torch.ones_like(th2)
        safe_th2 = torch.where(small, ones, th2)
        safe_th = torch.sqrt(safe_th2)
        safe_sh = torch.sin(0.5 * safe_th)

        a_taylor = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0
        b_taylor = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
        a_exact = torch.sin(safe_th) / safe_th
        b_exact = (2.0 * safe_sh * safe_sh) / safe_th2

        sgn = 1.0 if direction >= 0 else -1.0
        coef_a = torch.where(small, a_taylor, a_exact) * sgn
        coef_b = torch.where(small, b_taylor, b_exact)

        c1 = torch.linalg.cross(w, v, dim=-1)
        c2 = torch.linalg.cross(w, c1, dim=-1)
        v_rot = (v + coef_a * c1 + coef_b * c2).reshape(*h.shape[:-1], n_blk * 3)
        if n_blk * 3 == dim:
            return v_rot
        return torch.cat([v_rot, h[..., n_blk * 3 :]], dim=-1)

    class BlockSO3RevNetStep(nn.Module):
        """Exact 2-half invertible Block-SO(3) RevNet step.

        For D=64: n_blk=21, A=10 left blocks (30 dims), C=11 right blocks (33 dims),
        plus 1 invariant trailing scalar. When ctx_dim > 0, twist networks condition
        on [h_half, ctx]; because ctx is fixed across a trajectory, inverse() remains
        100% exact with O(1) stored history.
        """

        def __init__(
            self,
            dim: int = 64,
            ctx_dim: int = 0,
            hidden_dim: int = 0,
            scale: float = 0.8,
        ) -> None:
            super().__init__()
            self.dim = dim
            self.ctx_dim = ctx_dim
            self.n_blk = dim // 3
            self.n_left = self.n_blk // 2
            self.n_right = self.n_blk - self.n_left
            self.dim_left = self.n_left * 3
            self.dim_right = self.n_right * 3
            self.dim_act = self.dim_left + self.dim_right
            self.scale = float(scale)

            in_g = self.dim_right + ctx_dim
            in_f = self.dim_left + ctx_dim
            if hidden_dim > 0:
                self.net_g = nn.Sequential(
                    nn.Linear(in_g, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, self.dim_left),
                )
                self.net_f = nn.Sequential(
                    nn.Linear(in_f, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, self.dim_right),
                )
            else:
                self.net_g = nn.Linear(in_g, self.dim_left)
                self.net_f = nn.Linear(in_f, self.dim_right)

        def _omega_g(self, h_r: torch.Tensor, ctx: torch.Tensor | None) -> torch.Tensor:
            inp = h_r if ctx is None or self.ctx_dim == 0 else torch.cat([h_r, ctx], dim=-1)
            return self.scale * torch.tanh(self.net_g(inp))

        def _omega_f(self, h_l: torch.Tensor, ctx: torch.Tensor | None) -> torch.Tensor:
            inp = h_l if ctx is None or self.ctx_dim == 0 else torch.cat([h_l, ctx], dim=-1)
            return self.scale * torch.tanh(self.net_f(inp))

        def forward(self, h: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
            h_l = h[..., : self.dim_left]
            h_r = h[..., self.dim_left : self.dim_act]
            h_t = h[..., self.dim_act :]

            w_l = self._omega_g(h_r, ctx)
            h_l_new = block_so3_step_torch(h_l, w_l, direction=1)
            w_r = self._omega_f(h_l_new, ctx)
            h_r_new = block_so3_step_torch(h_r, w_r, direction=1)

            if h_t.shape[-1] > 0:
                return torch.cat([h_l_new, h_r_new, h_t], dim=-1)
            return torch.cat([h_l_new, h_r_new], dim=-1)

        def inverse(self, h_next: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
            h_l_new = h_next[..., : self.dim_left]
            h_r_new = h_next[..., self.dim_left : self.dim_act]
            h_t = h_next[..., self.dim_act :]

            w_r = self._omega_f(h_l_new, ctx)
            h_r = block_so3_step_torch(h_r_new, w_r, direction=-1)
            w_l = self._omega_g(h_r, ctx)
            h_l = block_so3_step_torch(h_l_new, w_l, direction=-1)

            if h_t.shape[-1] > 0:
                return torch.cat([h_l, h_r, h_t], dim=-1)
            return torch.cat([h_l, h_r], dim=-1)

    class ResidualLatentStep(nn.Module):
        """Unconstrained residual MLP step: h <- h + mlp([h, ctx])."""

        def __init__(self, dim: int = 64, ctx_dim: int = 64, hidden_dim: int = 128) -> None:
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(dim + ctx_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
            )

        def forward(self, h: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
            inp = h if ctx is None else torch.cat([h, ctx], dim=-1)
            return h + self.mlp(inp)

    class MultiHopLatentModel(nn.Module):
        """Shared compact prompt encoder + K-step recurrent latent loop."""

        def __init__(
            self,
            vocab_size: int = 32,
            n_nodes: int = 12,
            max_len: int = 32,
            dim: int = 64,
            n_heads: int = 4,
            mode: str = "revnet",
            k_steps: int = 3,
        ) -> None:
            super().__init__()
            del max_len
            self.dim = dim
            self.k_steps = k_steps
            self.mode = mode
            self.tok_emb = nn.Embedding(vocab_size, dim)
            self.edge_proj = nn.Linear(dim * 2, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
            self.ln2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            self.ctx_proj = nn.Linear(dim, dim)
            self.h0_proj = nn.Linear(dim, dim)
            if mode == "revnet":
                self.step = BlockSO3RevNetStep(dim=dim, ctx_dim=dim, hidden_dim=160, scale=1.0)
            elif mode == "residual":
                self.step = ResidualLatentStep(dim=dim, ctx_dim=dim, hidden_dim=160)
            else:
                raise ValueError(f"unknown mode: {mode}")
            self.ln_out = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, n_nodes)

        def encode(self, prompts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Prompt layout from gen_chains_batch: [BOS, (u, v, SEP) * n_edges, Q, src]
            u = self.tok_emb(prompts[:, 1:-2:3])
            v = self.tok_emb(prompts[:, 2:-2:3])
            edges = self.edge_proj(torch.cat([u, v], dim=-1))
            src = self.tok_emb(prompts[:, -1:])
            x = torch.cat([edges, src], dim=1)
            xn = self.ln1(x)
            ao, _ = self.attn(xn, xn, xn, need_weights=False)
            x = x + ao
            x = x + self.ffn(self.ln2(x))
            ctx = self.ctx_proj(x[:, :-1, :].mean(dim=1))
            h0 = self.h0_proj(x[:, -1, :])
            return h0, ctx

        def forward(self, prompts: torch.Tensor, k_steps: int | None = None) -> torch.Tensor:
            steps = self.k_steps if k_steps is None else k_steps
            h, ctx = self.encode(prompts)
            for _ in range(steps):
                h = self.step(h, ctx)
            return self.head(self.ln_out(h))

    return block_so3_step_torch, BlockSO3RevNetStep, ResidualLatentStep, MultiHopLatentModel


# --------------------------------------------------------------------------
# Part 1 — Extreme Horizon Stability & Exact Backtracking
# --------------------------------------------------------------------------


def run_part1(clib: LieSO3CLib, horizons: tuple[int, ...] = (1, 10, 50, 100, 500)) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    dim = 64
    batch = 16
    scale = 0.08

    # Orthogonal-ish random matrix for residual control
    w_res_np, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    w_res_np = (w_res_np * 1.05).astype(np.float32)  # slightly non-contractive
    w_res = torch.from_numpy(w_res_np)

    # Single-layer linear-tanh BlockSO3RevNetStep shared across PyTorch FP32 & C99 FP64
    _, BlockSO3RevNetStep, _, _ = _build_torch_modules()
    rev_pt = BlockSO3RevNetStep(dim=dim, ctx_dim=0, hidden_dim=0, scale=scale)
    with torch.no_grad():
        w_g_np = (rng.standard_normal((rev_pt.dim_left, rev_pt.dim_right)) / math.sqrt(rev_pt.dim_right)).astype(
            np.float64
        )
        b_g_np = (rng.standard_normal(rev_pt.dim_left) * 0.25).astype(np.float64)
        w_f_np = (rng.standard_normal((rev_pt.dim_right, rev_pt.dim_left)) / math.sqrt(rev_pt.dim_left)).astype(
            np.float64
        )
        b_f_np = (rng.standard_normal(rev_pt.dim_right) * 0.25).astype(np.float64)
        rev_pt.net_g.weight.copy_(torch.from_numpy(w_g_np.astype(np.float32)))
        rev_pt.net_g.bias.copy_(torch.from_numpy(b_g_np.astype(np.float32)))
        rev_pt.net_f.weight.copy_(torch.from_numpy(w_f_np.astype(np.float32)))
        rev_pt.net_f.bias.copy_(torch.from_numpy(b_f_np.astype(np.float32)))

    h0_np = rng.standard_normal((batch, dim)).astype(np.float64)
    h0_t = torch.from_numpy(h0_np.astype(np.float32))
    h0_norms_t = torch.linalg.norm(h0_t, dim=-1)
    h0_norms_np = np.linalg.norm(h0_np, axis=-1)

    max_k = max(horizons)
    res_stats: dict[str, dict[str, Any]] = {}
    rev_fp32_stats: dict[str, dict[str, Any]] = {}
    rev_c99_stats: dict[str, dict[str, Any]] = {}

    h_res = h0_t.clone()
    h_rev = h0_t.clone()
    h_c99 = h0_np.copy()

    # Checkpoints for backtracking
    rev_fp32_states: dict[int, torch.Tensor] = {}
    rev_c99_states: dict[int, np.ndarray] = {}

    with torch.no_grad():
        for k in range(1, max_k + 1):
            h_res = h_res + 0.1 * torch.tanh(h_res @ w_res.T)
            h_rev = rev_pt(h_rev)
            for bi in range(batch):
                h_c99[bi] = clib.revnet_step_f64(h_c99[bi], w_g_np, b_g_np, w_f_np, b_f_np, scale)

            if k in horizons:
                rn = torch.linalg.norm(h_res, dim=-1)
                res_stats[str(k)] = {
                    "norm_ratio_mean": float((rn / h0_norms_t).mean().item()),
                    "norm_drift_max": float((rn - h0_norms_t).abs().max().item()),
                }

                pn = torch.linalg.norm(h_rev, dim=-1)
                rev_fp32_stats[str(k)] = {
                    "norm_ratio_mean": float((pn / h0_norms_t).mean().item()),
                    "norm_drift_max": float((pn - h0_norms_t).abs().max().item()),
                    "pt_vs_c99_max_abs": float(np.max(np.abs(h_rev.numpy().astype(np.float64) - h_c99))),
                }

                cn = np.linalg.norm(h_c99, axis=-1)
                rev_c99_stats[str(k)] = {
                    "norm_ratio_mean": float(np.mean(cn / h0_norms_np)),
                    "norm_drift_max": float(np.max(np.abs(cn - h0_norms_np))),
                }

                if k in (100, 500):
                    rev_fp32_states[k] = h_rev.clone()
                    rev_c99_states[k] = h_c99.copy()

        for k in (100, 500):
            if k in rev_fp32_states:
                hb = rev_fp32_states[k].clone()
                for _ in range(k):
                    hb = rev_pt.inverse(hb)
                bt_err_pt = float(torch.linalg.norm(hb - h0_t, dim=-1).max().item())
                rev_fp32_stats[str(k)]["backtrack_l2_max"] = bt_err_pt

                hcb = rev_c99_states[k].copy()
                for _ in range(k):
                    for bi in range(batch):
                        hcb[bi] = clib.revnet_inv_f64(hcb[bi], w_g_np, b_g_np, w_f_np, b_f_np, scale)
                bt_err_c99 = float(np.max(np.linalg.norm(hcb - h0_np, axis=-1)))
                rev_c99_stats[str(k)]["backtrack_l2_max"] = bt_err_c99

    # Explicit Lyapunov sensitivity probe on C99 FP64 (single-step exact vs K=100 chaos)
    lyapunov_probe: dict[str, dict[str, float]] = {}
    probe_h = h0_np[0]
    probe_norm0 = float(np.linalg.norm(probe_h))
    for sc in (0.05, 0.08, 0.1, 0.2, 0.3, 0.5, 0.8):
        row: dict[str, float] = {}
        for kk in (1, 10, 100):
            hp = probe_h.copy()
            for _ in range(kk):
                hp = clib.revnet_step_f64(hp, w_g_np, b_g_np, w_f_np, b_f_np, sc)
            if kk == 100:
                row["norm_drift_k100"] = float(abs(float(np.linalg.norm(hp)) - probe_norm0))
            for _ in range(kk):
                hp = clib.revnet_inv_f64(hp, w_g_np, b_g_np, w_f_np, b_f_np, sc)
            row[f"backtrack_k{kk}"] = float(np.linalg.norm(hp - probe_h))
        lyapunov_probe[f"{sc:.2f}"] = row

    return {
        "dim": dim,
        "blocks_left": rev_pt.n_left,
        "blocks_right": rev_pt.n_right,
        "trailing_scalars": dim - rev_pt.dim_act,
        "batch": batch,
        "scale": scale,
        "horizons": list(horizons),
        "unconstrained_residual_fp32": res_stats,
        "block_so3_revnet_fp32": rev_fp32_stats,
        "block_so3_revnet_c99_fp64": rev_c99_stats,
        "lyapunov_chaos_probe_c99_fp64": lyapunov_probe,
    }


# --------------------------------------------------------------------------
# Part 2 — Trained Multi-Hop Chains (H1..H3 train, OOD4 test)
# --------------------------------------------------------------------------


def run_part2() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    import latent_thought_lab as ltl

    torch.set_num_threads(1)
    _, _, _, MultiHopLatentModel = _build_torch_modules()

    steps = 400
    batch_size = 128
    lr_peak = 3e-3
    warmup = 40
    eval_n = 512

    # Deterministic eval sets shared between both models
    eval_sets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for label, hops in (("H1", (1,)), ("H2", (2,)), ("H3", (3,)), ("OOD4", (4,))):
        erng = np.random.default_rng(1000 + hops[0])
        pr, tg, _, _ = ltl.gen_chains_batch(eval_n, erng, hops_choices=hops)
        eval_sets[label] = (pr, tg)

    results: dict[str, Any] = {
        "train_steps": steps,
        "batch_size": batch_size,
        "k_train": 3,
        "eval_n_per_hop": eval_n,
        "models": {},
    }

    for mode in ("residual", "revnet"):
        torch.manual_seed(2026)
        train_rng = np.random.default_rng(2026)
        model = MultiHopLatentModel(
            vocab_size=ltl.VOCAB_SIZE,
            n_nodes=ltl.N_NODES,
            max_len=32,
            dim=64,
            n_heads=4,
            mode=mode,
            k_steps=3,
        )
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr_peak, weight_decay=1e-2)

        t0 = time.perf_counter()
        final_losses: list[float] = []
        model.train()
        for step in range(steps):
            if step < warmup:
                lr = lr_peak * float(step + 1) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, steps - warmup))
                lr = lr_peak * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            prompts, tgts, _, _ = ltl.gen_chains_batch(batch_size, train_rng, hops_choices=(1, 2, 3))
            logits = model(prompts)
            loss = F.cross_entropy(logits, tgts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step >= steps - 20:
                final_losses.append(float(loss.item()))
        train_sec = float(time.perf_counter() - t0)

        model.eval()
        acc: dict[str, float] = {}
        with torch.no_grad():
            for label, (pr, tg) in eval_sets.items():
                preds = model(pr).argmax(dim=-1)
                acc[label] = float((preds == tg).float().mean().item())

            # Iterate the learned latent operator to K = 3, 20, 100 on H3 prompts
            pr_h3, _ = eval_sets["H3"]
            pr_probe = pr_h3[:64]
            h0, ctx = model.encode(pr_probe)
            h0_norm = torch.linalg.norm(h0, dim=-1)
            norm_stats: dict[str, dict[str, float]] = {}
            h_cur = h0.clone()
            h_k100 = None
            for k in range(1, 101):
                h_cur = model.step(h_cur, ctx)
                if k in (3, 20, 100):
                    hn = torch.linalg.norm(h_cur, dim=-1)
                    norm_stats[str(k)] = {
                        "norm_ratio_mean": float((hn / h0_norm).mean().item()),
                        "norm_drift_max": float((hn - h0_norm).abs().max().item()),
                        "norm_mean": float(hn.mean().item()),
                    }
                    if k == 100:
                        h_k100 = h_cur.clone()

            backtrack_k100: float | None = None
            if mode == "revnet" and h_k100 is not None:
                hb = h_k100.clone()
                for _ in range(100):
                    hb = model.step.inverse(hb, ctx)
                backtrack_k100 = float(torch.linalg.norm(hb - h0, dim=-1).max().item())

        results["models"][mode] = {
            "params": int(n_params),
            "train_sec": round(train_sec, 3),
            "final_loss_mean": float(np.mean(final_losses)),
            "accuracy": acc,
            "accuracy_id_mean": float(np.mean([acc["H1"], acc["H2"], acc["H3"]])),
            "norm_drift": norm_stats,
            "backtrack_k100_l2_max": backtrack_k100,
        }

    return results


# --------------------------------------------------------------------------
# Part 3 — C99 xl_lie_so3.h Parity & Throughput
# --------------------------------------------------------------------------


def run_part3(clib: LieSO3CLib) -> dict[str, Any]:
    rng = np.random.default_rng(777)
    dim = 64

    # Parity across random, zero, tiny, and pi-angle blocks
    h_test = rng.standard_normal(dim).astype(np.float64)
    cases = {
        "zero": np.zeros(dim, dtype=np.float64),
        "tiny_1e-6": np.full(dim, 1e-6 / math.sqrt(3.0), dtype=np.float64),
        "pi_axis": np.tile(np.array([math.pi, 0.0, 0.0]), dim // 3 + 1)[:dim].astype(np.float64),
        "random": rng.standard_normal(dim).astype(np.float64) * 1.5,
    }
    parity_max_err = 0.0
    parity_by_case: dict[str, float] = {}
    for name, w in cases.items():
        c_out = clib.step_f64(h_test, w, direction=1)
        np_out = numpy_block_so3_step_f64(h_test, w, direction=1)
        err = float(np.max(np.abs(c_out - np_out)))
        parity_by_case[name] = err
        parity_max_err = max(parity_max_err, err)

    # K=500 norm drift on C99 FP64 step
    w_rand = rng.standard_normal(dim).astype(np.float64) * 0.7
    h_cur = h_test.copy()
    norm0 = float(np.linalg.norm(h_test))
    for _ in range(500):
        h_cur = clib.step_f64(h_cur, w_rand, direction=1)
    norm_drift_k500 = float(abs(float(np.linalg.norm(h_cur)) - norm0))

    # K=100 RevNet exact backtracking on C99 FP64
    n_blk = dim // 3
    n_left = n_blk // 2
    n_right = n_blk - n_left
    dl, dr = n_left * 3, n_right * 3
    w_g = rng.standard_normal((dl, dr)) / math.sqrt(dr)
    b_g = rng.standard_normal(dl) * 0.2
    w_f = rng.standard_normal((dr, dl)) / math.sqrt(dl)
    b_f = rng.standard_normal(dr) * 0.2
    scale = 0.08

    hr = h_test.copy()
    for _ in range(100):
        hr = clib.revnet_step_f64(hr, w_g, b_g, w_f, b_f, scale)
    for _ in range(100):
        hr = clib.revnet_inv_f64(hr, w_g, b_g, w_f, b_f, scale)
    revnet_backtrack_k100 = float(np.linalg.norm(hr - h_test))

    # Throughput: ROUNDS=5, 10000 steps per round
    rounds = 5
    steps = 10000
    step_ns_samples: list[float] = []
    rev_ns_samples: list[float] = []
    sinks: list[float] = []
    # Warmup
    _, s0 = clib.bench_step_f64(h_test, w_rand, 1000)
    _, s1 = clib.bench_revnet_f64(h_test, w_g, b_g, w_f, b_f, scale, 1000)
    sinks.extend([s0, s1])
    for _ in range(rounds):
        ns_step, s_a = clib.bench_step_f64(h_test, w_rand, steps)
        ns_rev, s_b = clib.bench_revnet_f64(h_test, w_g, b_g, w_f, b_f, scale, steps)
        step_ns_samples.append(ns_step)
        rev_ns_samples.append(ns_rev)
        sinks.extend([s_a, s_b])

    return {
        "dim": dim,
        "parity_by_case": parity_by_case,
        "parity_max_abs": parity_max_err,
        "norm_drift_k500": norm_drift_k500,
        "revnet_backtrack_k100": revnet_backtrack_k100,
        "rounds": rounds,
        "steps_per_round": steps,
        "step_f64_ns_per_step_median": float(np.median(step_ns_samples)),
        "step_f64_ns_per_step_samples": step_ns_samples,
        "revnet_f64_ns_per_step_median": float(np.median(rev_ns_samples)),
        "revnet_f64_ns_per_step_samples": rev_ns_samples,
        "checksum_sink": float(sinks[-1]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Block-SO(3) RevNet Latent Dynamics Lab")
    parser.add_argument("--json", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args(argv)

    with LieSO3CLib() as clib:
        part1 = run_part1(clib)
        part2 = run_part2()
        part3 = run_part3(clib)

    report = {
        "header": str(HEADER_PATH.relative_to(ROOT)),
        "part1_horizon_stability": part1,
        "part2_multihop_chains": part2,
        "part3_c99_parity_throughput": part3,
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
