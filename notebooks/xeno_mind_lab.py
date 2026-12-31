#!/usr/bin/env python3
"""XENO-MIND wild experiment suite (MIT, clean-room).

Combines continuous latent-thought reasoning (COCONUT-style MicroXLTransformer)
with native XENO primitives inside compiled C99 / XL runtimes:

1. Exp 1 — CertStop-K (Cauchy-Schwarz certified adaptive-K halting) & OOD H=1..6
   depth generalization + entropy collapse curves in compiled XLModel.
2. Exp 2 — Causal latent thought surgery (QR orthogonal rank-1/rank-2 erasure of
   true vs trap branches + counterfactual decoy branch hijack) inside XLModel.
3. Exp 3 — Pre-RoPE Gauge KV compression (runtime/xl_kv_gauge.h via xl_kv_snap.py:
   Q4-SPEAR 4.25 bpe & Q3-GAUSS 3.25 bpe, pre-RoPE vs post-RoPE negative control)
   under continuous latent superposition (HD=64, NKV=2, QD=256).
4. Exp 4 — Real C99 XPv4 AABB∩Ball episodic latent-thought memory
   (runtime/xl_v04_bucket_xpv4.h, ABI 0x00040101u, F_{2^61-1} Freivalds certificate)
   over N=16,384 real neural latent vectors (D=64), unsorted vs clustered 64 SPs.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import shutil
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

import latent_thought_lab as ltl  # noqa: E402
import models_xl  # noqa: E402
import xlc  # noqa: E402
from models_xl import Config, XLModel  # noqa: E402
from xl_kv_snap import calibrate_kv_gauge, load_kv_snap, save_kv_snap  # noqa: E402

XPV4_ABI_EXPECTED = 0x00040101


def xeno_mind_config() -> Config:
    """D=64 matches XL_XPV4_D=64; HD=64 matches xl_kv_gauge.h; QD=256 != D tests wide GQA."""
    return Config(
        name="xeno-mind-g64",
        D=64,
        NH=4,
        NKV=2,
        HD=64,
        FF=128,
        V=ltl.VOCAB_SIZE,
        NL=2,
        SMAX=64,
        bias=False,
        tied=True,
        eps=1e-5,
        theta=10000.0,
    )


# --------------------------------------------------------------------------
# Pure-NumPy math helpers (shared by Exp 1, Exp 2, and unit tests)
# --------------------------------------------------------------------------


def softmax_entropy(logits: np.ndarray) -> float:
    x = np.asarray(logits, dtype=np.float64)
    x = x - float(x.max())
    p = np.exp(x)
    p /= float(p.sum())
    return float(-(p * np.log(p + 1e-15)).sum())


def cauchy_schwarz_cert_radius(
    logits: np.ndarray, emb_matrix: np.ndarray
) -> tuple[int, int, float, float]:
    """Return (y1, y2, margin_y2, r_cert_global).

    For any hidden-state perturbation dh with ||dh||_2 < r_cert_global,
    argmax_j (E[j] . (h + dh)) is provably locked to y1 across all j in V.
    """
    lg = np.asarray(logits, dtype=np.float64)
    E = np.asarray(emb_matrix, dtype=np.float64)
    y1 = int(np.argmax(lg))
    order = np.argsort(lg)[::-1]
    y2 = int(order[1]) if int(order[0]) == y1 else int(order[0])
    margin_y2 = float(lg[y1] - lg[y2])

    diffs = E - E[y1 : y1 + 1]
    dists = np.linalg.norm(diffs, axis=1)
    margins = lg[y1] - lg
    r_cert_global = float("inf")
    for j in range(lg.shape[0]):
        if j == y1:
            continue
        dj = float(dists[j])
        mj = float(margins[j])
        if dj <= 1e-15:
            if mj <= 0.0:
                r_cert_global = 0.0
                break
            continue
        rj = max(0.0, mj / dj)
        if rj < r_cert_global:
            r_cert_global = rj
    if not math.isfinite(r_cert_global):
        r_cert_global = 0.0
    return y1, y2, margin_y2, float(r_cert_global)


def erase_subspace(v: np.ndarray, basis_cols: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Orthogonally project v onto the complement of span(basis_cols) via QR."""
    vec = np.asarray(v, dtype=np.float64).copy()
    if isinstance(basis_cols, np.ndarray):
        M = np.asarray(basis_cols, dtype=np.float64)
        if M.ndim == 1:
            M = M[:, None]
        cols = [M[:, j] for j in range(M.shape[1])]
    else:
        cols = [np.asarray(c, dtype=np.float64).ravel() for c in basis_cols]
    good_cols = [c for c in cols if float(np.linalg.norm(c)) > 1e-12]
    if not good_cols:
        return vec.astype(np.float32)
    M = np.column_stack(good_cols)
    Q, R = np.linalg.qr(M, mode="reduced")
    # Drop numerically linearly dependent columns
    keep = np.abs(np.diag(R)) > 1e-10
    if not np.any(keep):
        return vec.astype(np.float32)
    Q = Q[:, keep]
    out = vec - Q @ (Q.T @ vec)
    return out.astype(np.float32)


def _fit_ridge_weights_nobias(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Fit ridge linear map (D, C) with unpenalized intercept discarded for steering directions."""
    ones = np.ones((X_tr.shape[0], 1), dtype=np.float64)
    Xb = np.hstack((X_tr.astype(np.float64), ones))
    reg = lam * np.eye(Xb.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    Wb = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y_tr.astype(np.float64))
    return Wb[:-1, :]


def _unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.zeros_like(v)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def parse_br3_prompt(prompt_row: list[int]) -> dict[str, Any]:
    """Extract (src, p1, p2, tg, t1, t2, d0, tb, non_goal_nodes) from a BR3 DAG prompt."""
    assert prompt_row[0] == ltl.TOK_BOS and prompt_row[-2] == ltl.TOK_Q
    src = int(prompt_row[-1])
    edges_raw = prompt_row[1:-2]
    adj: dict[int, list[int]] = {}
    goal_holders: list[int] = []
    used: set[int] = {src}
    for j in range(0, len(edges_raw), 3):
        u, v = int(edges_raw[j]), int(edges_raw[j + 1])
        adj.setdefault(u, []).append(v)
        used.add(u)
        if v == ltl.TOK_GOAL:
            goal_holders.append(u)
        else:
            used.add(v)
    dist = ltl._bfs_dist(adj, src)
    tg_list = [u for u in goal_holders if u in dist]
    tb_list = [u for u in goal_holders if u not in dist]
    assert len(tg_list) == 1 and len(tb_list) == 1
    tg, tb = tg_list[0], tb_list[0]

    # True path src -> p1 -> p2 -> tg
    parent: dict[int, int] = {}
    q = [src]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        for v in adj.get(u, ()):
            if v != ltl.TOK_GOAL and v not in parent and v != src:
                parent[v] = u
                q.append(v)
    path = [tg]
    while path[-1] != src:
        path.append(parent[path[-1]])
    path.reverse()
    assert len(path) == 4
    p1, p2 = path[1], path[2]

    # Dead-end trap off src
    t_children = [v for v in adj.get(src, ()) if v != p1 and v != ltl.TOK_GOAL]
    assert len(t_children) == 1
    t1 = t_children[0]
    t2_children = [v for v in adj.get(t1, ()) if v != ltl.TOK_GOAL]
    assert len(t2_children) == 1
    t2 = t2_children[0]

    # Unreachable decoy root d0 -> tb -> TOK_GOAL
    d0_list = [u for u, vs in adj.items() if tb in vs and u not in dist]
    assert len(d0_list) == 1
    d0 = d0_list[0]
    non_goal = [n for n in range(ltl.N_NODES) if n not in used]
    return {
        "src": src,
        "p1": p1,
        "p2": p2,
        "tg": tg,
        "t1": t1,
        "t2": t2,
        "d0": d0,
        "tb": tb,
        "non_goal": non_goal,
    }


# --------------------------------------------------------------------------
# Experiment 4: C99 XPv4 AABB∩Ball wrapper (runtime/xl_v04_bucket_xpv4.h)
# --------------------------------------------------------------------------

_XPV4_WRAPPER_C = r"""
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 199309L
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define XL_XPV4_D 64
#define XL_XPV4_CHUNK_SZ 16
#define XL_XPV4_SP_CHUNKS 16

#include "xl_v04_bucket_xpv4.h"

static double xm_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void xm_build_meta(
    xl_xpv4_meta_t *m,
    const int8_t *rows,
    size_t n_rows,
    float scale
) {
    float eff_scale = (scale > 0.0f && isfinite(scale)) ? scale : 1.0f;
    m->scale = eff_scale;
    m->mu_scale = eff_scale;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        m->L_q[d] = 127;
        m->U_q[d] = -128;
    }
    double mean[XL_XPV4_D];
    for (int d = 0; d < XL_XPV4_D; ++d) mean[d] = 0.0;
    for (size_t r = 0; r < n_rows; ++r) {
        const int8_t *v = rows + r * (size_t)XL_XPV4_D;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            if (v[d] < m->L_q[d]) m->L_q[d] = v[d];
            if (v[d] > m->U_q[d]) m->U_q[d] = v[d];
            mean[d] += (double)v[d] * (double)eff_scale;
        }
    }
    for (int d = 0; d < XL_XPV4_D; ++d) {
        double avg = mean[d] / (double)n_rows;
        long qm = lrint(avg / (double)eff_scale);
        if (qm < -128L) qm = -128L;
        if (qm > 127L) qm = 127L;
        m->mu_q[d] = (int8_t)qm;
    }
    double max_r = 0.0;
    for (size_t r = 0; r < n_rows; ++r) {
        const int8_t *v = rows + r * (size_t)XL_XPV4_D;
        double r2 = 0.0;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            double diff = (double)v[d] * (double)eff_scale - (double)m->mu_q[d] * (double)eff_scale;
            r2 += diff * diff;
        }
        double rad = sqrt(r2);
        if (rad > max_r) max_r = rad;
    }
    m->radius = (float)max_r;
}

uint32_t xm_xpv4_abi(void) {
    return (uint32_t)XL_V04_BUCKET_XPV4_ABI_VERSION;
}

typedef struct {
    xl_xpv4_meta_t *sp_meta;
    xl_xpv4_meta_t *chunk_meta;
    int8_t         *payload;
    size_t          num_chunks;
    size_t          num_sp;
    float           key_scale;
} xm_xpv4_handle_t;

void *xm_xpv4_build_soa(const int8_t *rows, size_t num_tokens, float key_scale) {
    if (!rows || num_tokens == 0 || (num_tokens % (size_t)XL_XPV4_CHUNK_SZ) != 0) {
        return NULL;
    }
    xm_xpv4_handle_t *h = (xm_xpv4_handle_t *)calloc(1, sizeof(xm_xpv4_handle_t));
    if (!h) return NULL;
    h->num_chunks = num_tokens / (size_t)XL_XPV4_CHUNK_SZ;
    h->num_sp = (h->num_chunks + (size_t)XL_XPV4_SP_CHUNKS - 1u) / (size_t)XL_XPV4_SP_CHUNKS;
    h->key_scale = (key_scale > 0.0f && isfinite(key_scale)) ? key_scale : 1.0f;
    size_t pbytes = num_tokens * (size_t)XL_XPV4_D;
    h->sp_meta = (xl_xpv4_meta_t *)calloc(h->num_sp, sizeof(xl_xpv4_meta_t));
    h->chunk_meta = (xl_xpv4_meta_t *)calloc(h->num_chunks, sizeof(xl_xpv4_meta_t));
    h->payload = (int8_t *)malloc(pbytes);
    if (!h->sp_meta || !h->chunk_meta || !h->payload) {
        free(h->sp_meta); free(h->chunk_meta); free(h->payload); free(h);
        return NULL;
    }
    memcpy(h->payload, rows, pbytes);
    for (size_t c = 0; c < h->num_chunks; ++c) {
        xm_build_meta(
            &h->chunk_meta[c],
            h->payload + c * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D,
            (size_t)XL_XPV4_CHUNK_SZ,
            h->key_scale
        );
    }
    for (size_t sp = 0; sp < h->num_sp; ++sp) {
        size_t t0 = sp * (size_t)XL_XPV4_SP_SZ;
        size_t n_rows = (t0 + (size_t)XL_XPV4_SP_SZ <= num_tokens)
            ? (size_t)XL_XPV4_SP_SZ
            : (num_tokens - t0);
        xm_build_meta(&h->sp_meta[sp], h->payload + t0 * (size_t)XL_XPV4_D, n_rows, h->key_scale);
    }
    return h;
}

void xm_xpv4_free(void *ptr) {
    xm_xpv4_handle_t *h = (xm_xpv4_handle_t *)ptr;
    if (!h) return;
    free(h->sp_meta);
    free(h->chunk_meta);
    free(h->payload);
    free(h);
}

typedef struct {
    int64_t best_acc;
    float   best_score;
    size_t  best_idx;
    size_t  sp_opened;
    size_t  chunks_opened;
    int     freivalds_ok;
    int     used_flat;
    double  elapsed_us;
} xm_xpv4_out_t;

static void xm_fill_out(xm_xpv4_out_t *o, const xl_xpv4_bucket_result_t *r, int used_flat, double dt_us) {
    o->best_acc = r->best_acc;
    o->best_score = r->best_score;
    o->best_idx = r->best_idx;
    o->sp_opened = r->sp_opened;
    o->chunks_opened = r->chunks_opened;
    o->freivalds_ok = r->freivalds_ok;
    o->used_flat = used_flat;
    o->elapsed_us = dt_us;
}

void xm_xpv4_query_soa(
    const void *ptr,
    const int16_t *q_i16,
    float q_scale,
    float q_l2_norm,
    int iters,
    xm_xpv4_out_t *out
) {
    const xm_xpv4_handle_t *h = (const xm_xpv4_handle_t *)ptr;
    xl_xpv4_soa_index_t idx = { h->sp_meta, h->chunk_meta, h->payload, h->num_chunks, h->num_sp };
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, 0.0f, q_l2_norm);
    int n_it = (iters > 0) ? iters : 1;
    xl_xpv4_bucket_result_t r;
    double t0 = xm_now_us();
    for (int i = 0; i < n_it; ++i) {
        r = xl_xpv4_soa_argmax(&idx, &qp);
    }
    double dt = (xm_now_us() - t0) / (double)n_it;
    xm_fill_out(out, &r, 0, dt);
}

void xm_xpv4_query_adaptive(
    const void *ptr,
    const int16_t *q_i16,
    float q_scale,
    float q_l2_norm,
    int iters,
    xm_xpv4_out_t *out
) {
    const xm_xpv4_handle_t *h = (const xm_xpv4_handle_t *)ptr;
    xl_xpv4_soa_index_t idx = { h->sp_meta, h->chunk_meta, h->payload, h->num_chunks, h->num_sp };
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, 0.0f, q_l2_norm);
    int n_it = (iters > 0) ? iters : 1;
    int used_flat = 0;
    xl_xpv4_bucket_result_t r;
    double t0 = xm_now_us();
    for (int i = 0; i < n_it; ++i) {
        r = xl_xpv4_soa_argmax_adaptive(&idx, &qp, &used_flat);
    }
    double dt = (xm_now_us() - t0) / (double)n_it;
    xm_fill_out(out, &r, used_flat, dt);
}

void xm_xpv4_query_flat(
    const void *ptr,
    const int16_t *q_i16,
    float q_scale,
    float q_l2_norm,
    int iters,
    xm_xpv4_out_t *out
) {
    const xm_xpv4_handle_t *h = (const xm_xpv4_handle_t *)ptr;
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, 0.0f, q_l2_norm);
    int n_it = (iters > 0) ? iters : 1;
    size_t n_tok = h->num_chunks * (size_t)XL_XPV4_CHUNK_SZ;
    xl_xpv4_bucket_result_t r;
    double t0 = xm_now_us();
    for (int i = 0; i < n_it; ++i) {
        r = xl_xpv4_flat_argmax_i8_i16(h->payload, n_tok, &qp, h->key_scale);
    }
    double dt = (xm_now_us() - t0) / (double)n_it;
    xm_fill_out(out, &r, 1, dt);
}
"""


class _COut(ctypes.Structure):
    _fields_ = [
        ("best_acc", ctypes.c_int64),
        ("best_score", ctypes.c_float),
        ("best_idx", ctypes.c_size_t),
        ("sp_opened", ctypes.c_size_t),
        ("chunks_opened", ctypes.c_size_t),
        ("freivalds_ok", ctypes.c_int),
        ("used_flat", ctypes.c_int),
        ("elapsed_us", ctypes.c_double),
    ]


class XPv4ThoughtMemory:
    """Thin ctypes wrapper around runtime/xl_v04_bucket_xpv4.h (ABI 0x00040101u)."""

    def __init__(self, rows_i8: np.ndarray, key_scale: float) -> None:
        arr = np.ascontiguousarray(rows_i8, dtype=np.int8)
        if arr.ndim != 2 or arr.shape[1] != 64:
            raise ValueError(f"expected shape (N, 64), got {arr.shape}")
        if arr.shape[0] == 0 or arr.shape[0] % 16 != 0:
            raise ValueError(f"num_tokens must be positive multiple of 16, got {arr.shape[0]}")
        self.num_tokens = int(arr.shape[0])
        self.num_chunks = self.num_tokens // 16
        self.num_sp = (self.num_chunks + 15) // 16
        self.key_scale = float(key_scale)
        self._tmp = tempfile.mkdtemp(prefix="xpv4_mind_")
        c_path = os.path.join(self._tmp, "xpv4_wrap.c")
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = os.path.join(self._tmp, "xpv4_wrap" + ext)
        Path(c_path).write_text(_XPV4_WRAPPER_C, encoding="utf-8")

        base_flags = [f for f in xlc.default_c_flags(fast_math=False, openmp=False) if not f.startswith("-std=")]
        rt_dir = str(xlc.find_runtime_dir())
        cmd = ["gcc", *base_flags, "-std=c99", "-Wall", "-Wextra", "-Werror", "-shared"]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd += ["-I", rt_dir, c_path, "-lm", "-o", lib_path]
        import subprocess

        subprocess.check_call(cmd)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.xm_xpv4_abi.restype = ctypes.c_uint32
        self.lib.xm_xpv4_build_soa.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t, ctypes.c_float]
        self.lib.xm_xpv4_build_soa.restype = ctypes.c_void_p
        self.lib.xm_xpv4_free.argtypes = [ctypes.c_void_p]
        self.lib.xm_xpv4_free.restype = None
        for fn_name in ("xm_xpv4_query_soa", "xm_xpv4_query_adaptive", "xm_xpv4_query_flat"):
            fn = getattr(self.lib, fn_name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.POINTER(_COut),
            ]
            fn.restype = None

        self.abi = int(self.lib.xm_xpv4_abi())
        if self.abi != XPV4_ABI_EXPECTED:
            raise RuntimeError(f"XPv4 ABI mismatch: got {hex(self.abi)}, expected {hex(XPV4_ABI_EXPECTED)}")
        self._arr = arr
        self._handle = self.lib.xm_xpv4_build_soa(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self.num_tokens,
            self.key_scale,
        )
        if not self._handle:
            raise RuntimeError("xm_xpv4_build_soa failed")

    def query(self, mode: str, q_i16: np.ndarray, q_scale: float, q_l2_norm: float, *, iters: int = 3) -> dict[str, Any]:
        q = np.ascontiguousarray(q_i16, dtype=np.int16)
        if q.shape != (64,):
            raise ValueError(f"expected q shape (64,), got {q.shape}")
        fn_map = {
            "soa": self.lib.xm_xpv4_query_soa,
            "adaptive": self.lib.xm_xpv4_query_adaptive,
            "flat": self.lib.xm_xpv4_query_flat,
        }
        out = _COut()
        fn_map[mode](
            self._handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            float(q_scale),
            float(q_l2_norm),
            int(iters),
            ctypes.byref(out),
        )
        return {
            "best_acc": int(out.best_acc),
            "best_score": float(out.best_score),
            "best_idx": int(out.best_idx),
            "sp_opened": int(out.sp_opened),
            "chunks_opened": int(out.chunks_opened),
            "freivalds_ok": int(out.freivalds_ok),
            "used_flat": int(out.used_flat),
            "elapsed_us": float(out.elapsed_us),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.xm_xpv4_free(self._handle)
            self._handle = None
        if getattr(self, "_tmp", None):
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = ""


def _spherical_kmeans_sort(vectors_f32: np.ndarray, n_clusters: int = 64, *, seed: int = 7) -> np.ndarray:
    """Return row permutation sorting vectors into n_clusters tight Super-Pages + PC1 order."""
    rng = np.random.default_rng(seed)
    X = np.asarray(vectors_f32, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = X / np.maximum(norms, 1e-12)
    N, D = U.shape
    nc = min(n_clusters, N)
    # Deterministic seeded init
    init_idx = rng.choice(N, size=nc, replace=False)
    C = U[init_idx].copy()
    labels = np.zeros(N, dtype=np.int32)
    for _ in range(10):
        sims = U @ C.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        for k in range(nc):
            mask = labels == k
            if np.any(mask):
                ck = U[mask].mean(axis=0)
                n_ck = float(np.linalg.norm(ck))
                if n_ck > 1e-12:
                    C[k] = ck / n_ck

    # Sort inside each cluster by projection along local PC1 (6-step power iteration)
    order_parts: list[np.ndarray] = []
    for k in range(nc):
        idxs = np.nonzero(labels == k)[0]
        if idxs.size == 0:
            continue
        if idxs.size <= 2:
            order_parts.append(idxs)
            continue
        sub = X[idxs].astype(np.float64)
        sub = sub - sub.mean(axis=0, keepdims=True)
        v = sub[0].copy()
        nv = float(np.linalg.norm(v))
        if nv <= 1e-12:
            v = rng.standard_normal(D)
            v /= float(np.linalg.norm(v))
        else:
            v /= nv
        for _ in range(6):
            v = sub.T @ (sub @ v)
            nv = float(np.linalg.norm(v))
            if nv <= 1e-12:
                break
            v /= nv
        proj = sub @ v
        order_parts.append(idxs[np.argsort(proj)])
    return np.concatenate(order_parts)


# --------------------------------------------------------------------------
# Shared training & XL export parity check
# --------------------------------------------------------------------------


def _reset_cache(xm: XLModel) -> None:
    xm.kc.fill(0.0)
    xm.vc.fill(0.0)
    xm.cc.fill(0.0)


def _train_shared_models(cfg: Config) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    bs = 128
    torch.manual_seed(0)
    m_tmp = ltl.MicroXLTransformer(cfg)
    n_params = sum(p.numel() for p in m_tmp.parameters())
    print(f"[XENO-MIND] cfg={cfg.name} D={cfg.D} NH={cfg.NH} NKV={cfg.NKV} HD={cfg.HD} QD={cfg.NH * cfg.HD} params={n_params:,}")

    rng1 = np.random.default_rng(101)
    torch.manual_seed(12)
    m1_ch = ltl.MicroXLTransformer(cfg)
    t0 = time.perf_counter()
    ltl._train_cot_steps(
        m1_ch, lambda: (lambda x: (x[0], x[2]))(ltl.gen_chains_batch(bs, rng1)), steps=500, lr=3.5e-3, warmup=50, cfg=cfg
    )
    t_m1 = time.perf_counter() - t0

    m2_ch = copy.deepcopy(m1_ch)
    rng2 = np.random.default_rng(102)
    t0 = time.perf_counter()
    ltl._train_coconut_curriculum(
        m2_ch,
        lambda: ltl.gen_chains_batch(bs, rng2)[:3],
        [(1, 1, 200, 2e-3), (2, 2, 200, 2e-3), (3, 3, 300, 2e-3)],
        cfg,
    )
    t_m2_ch = time.perf_counter() - t0

    m1_s0b = copy.deepcopy(m1_ch)
    rng3 = np.random.default_rng(103)
    t0 = time.perf_counter()
    ltl._train_cot_steps(
        m1_s0b, lambda: (lambda x: (x[0], x[2]))(ltl.gen_branch_dag_batch(bs, rng3)), steps=500, lr=2.5e-3, warmup=40, cfg=cfg
    )
    t_s0b = time.perf_counter() - t0

    m2_br = copy.deepcopy(m1_s0b)
    rng4 = np.random.default_rng(104)
    t0 = time.perf_counter()
    ltl._train_coconut_curriculum(
        m2_br,
        lambda: ltl.gen_branch_dag_batch(bs, rng4)[:3],
        [(1, 1, 250, 2e-3), (2, 2, 250, 2e-3), (3, 3, 400, 2e-3)],
        cfg,
    )
    t_m2_br = t_s0b + (time.perf_counter() - t0)

    ev_c3 = ltl.gen_chains_batch(128, np.random.default_rng(203), hops_choices=(3,))
    ev_br3 = ltl.gen_branch_dag_batch(128, np.random.default_rng(303), hops_choices=(3,))
    h3_acc = ltl._eval_latent(m2_ch, ev_c3[0], ev_c3[1], 3)
    br3_acc = ltl._eval_latent(m2_br, ev_br3[0], ev_br3[1], 3)
    print(f"[Train] M1_ch={t_m1:.1f}s | M2_ch={t_m2_ch:.1f}s (H3={h3_acc:.3f}) | M2_br={t_m2_br:.1f}s (BR3={br3_acc:.3f})")

    w_ch = ltl.export_to_models_xl_weights(m2_ch, cfg)
    w_br = ltl.export_to_models_xl_weights(m2_br, cfg)
    xm_ch = XLModel(cfg, w_ch, dtype="f32", openmp=False)
    xm_br = XLModel(cfg, w_br, dtype="f32", openmp=False)

    # Assert < 1e-4 parity on 16 check queries each
    parity = {}
    for label, pt_m, xm, prompts in (
        ("M2_chains", m2_ch, xm_ch, ev_c3[0][:16]),
        ("M2_br", m2_br, xm_br, ev_br3[0][:16]),
    ):
        pt_m.eval()
        max_abs = 0.0
        matches = 0
        with torch.no_grad():
            for i in range(16):
                _reset_cache(xm)
                p_list = prompts[i].tolist()
                xm.prefill(p_list)
                xl_lg = xm.think_latent(xm.hn, len(p_list), 3, compute_logits=True)
                pt_lg, _, _ = pt_m.forward_latent(prompts[i : i + 1], 3)
                pt_vec = pt_lg[0].numpy()
                max_abs = max(max_abs, float(np.abs(xl_lg - pt_vec).max()))
                matches += int(int(xl_lg.argmax()) == int(pt_vec.argmax()))
        parity[label] = {"max_abs_diff": max_abs, "match": matches, "total": 16}
        print(f"[Parity] {label:10s}: max_abs={max_abs:.2e} match={matches}/16")
        if max_abs >= 1e-4 or matches != 16:
            raise RuntimeError(f"XL parity check failed for {label}: max_abs={max_abs}, match={matches}/16")

    return {
        "n_params": n_params,
        "train_seconds": {"M1_chains": t_m1, "M2_chains": t_m2_ch, "M2_br": t_m2_br},
        "sanity_acc": {"M2_chains_H3": h3_acc, "M2_br_BR3": br3_acc},
        "parity": parity,
        "m2_ch": m2_ch,
        "m2_br": m2_br,
        "xm_ch": xm_ch,
        "xm_br": xm_br,
        "emb_ch": w_ch[: cfg.V * cfg.D].reshape(cfg.V, cfg.D).copy(),
        "emb_br": w_br[: cfg.V * cfg.D].reshape(cfg.V, cfg.D).copy(),
    }


# --------------------------------------------------------------------------
# Wild Experiment 1: CertStop-K adaptive halting + OOD H=1..6
# --------------------------------------------------------------------------


def adaptive_think_cert(
    xm: XLModel, prompt: list[int], emb: np.ndarray, *, k_max: int = 7, alpha: float = 0.5
) -> dict[str, Any]:
    """Run compiled XLModel latent rollout with Cauchy-Schwarz certified early halting."""
    _reset_cache(xm)
    P = len(prompt)
    t0 = time.perf_counter_ns()
    lg0 = xm.prefill(prompt)
    h_prev = xm.hn.copy()
    y1_prev, _, _, r0 = cauchy_schwarz_cert_radius(lg0, emb)
    trace_ent = [softmax_entropy(lg0)]
    trace_delta: list[float] = []
    trace_rcert = [r0]
    k_stop = 0
    pred = y1_prev

    eff_kmax = min(k_max, xm.c.SMAX - P)
    for k in range(1, eff_kmax + 1):
        h_k = xm.step_embed(h_prev, P + k - 1, compute_logits=False)
        lg_k = xm.project_logits(h_k)
        delta_k = float(np.linalg.norm(h_k - h_prev))
        y1_k, _, _, r_k = cauchy_schwarz_cert_radius(lg_k, emb)
        trace_ent.append(softmax_entropy(lg_k))
        trace_delta.append(delta_k)
        trace_rcert.append(r_k)
        k_stop = k
        pred = y1_k
        if y1_k == y1_prev and delta_k < alpha * r_k:
            break
        h_prev = h_k
        y1_prev = y1_k
    elapsed_us = (time.perf_counter_ns() - t0) / 1e3
    return {
        "k_stop": k_stop,
        "pred": pred,
        "elapsed_us": elapsed_us,
        "trace_entropy": trace_ent,
        "trace_delta": trace_delta,
        "trace_rcert": trace_rcert,
    }


def _eval_fixed_xl(xm: XLModel, prompts: Any, tgts: Any, k: int) -> dict[str, Any]:
    n = prompts.shape[0]
    ok = 0
    times_us = []
    for i in range(n):
        p_list = prompts[i].tolist()
        _reset_cache(xm)
        t0 = time.perf_counter_ns()
        xm.prefill(p_list)
        lg = xm.think_latent(xm.hn, len(p_list), k, compute_logits=True)
        times_us.append((time.perf_counter_ns() - t0) / 1e3)
        ok += int(int(lg.argmax()) == int(tgts[i].item()))
    return {"acc": ok / n, "median_us": float(np.median(times_us))}


def run_exp1(shared: dict[str, Any]) -> dict[str, Any]:
    xm_ch, emb_ch = shared["xm_ch"], shared["emb_ch"]
    xm_br, emb_br = shared["xm_br"], shared["emb_br"]

    n_ev = 128
    chain_splits = [
        ("H1", ltl.gen_chains_batch(n_ev, np.random.default_rng(501), hops_choices=(1,), n_edges=6)),
        ("H2", ltl.gen_chains_batch(n_ev, np.random.default_rng(502), hops_choices=(2,), n_edges=6)),
        ("H3", ltl.gen_chains_batch(n_ev, np.random.default_rng(503), hops_choices=(3,), n_edges=6)),
        ("OOD4", ltl.gen_chains_batch(n_ev, np.random.default_rng(504), hops_choices=(4,), n_edges=6)),
        ("OOD5", ltl.gen_chains_batch(n_ev, np.random.default_rng(505), hops_choices=(5,), n_edges=7)),
        ("OOD6", ltl.gen_chains_batch(n_ev, np.random.default_rng(506), hops_choices=(6,), n_edges=8)),
    ]
    br_splits = [
        ("BR1", ltl.gen_branch_dag_batch(n_ev, np.random.default_rng(601), hops_choices=(1,), n_edges=8)),
        ("BR2", ltl.gen_branch_dag_batch(n_ev, np.random.default_rng(602), hops_choices=(2,), n_edges=8)),
        ("BR3", ltl.gen_branch_dag_batch(n_ev, np.random.default_rng(603), hops_choices=(3,), n_edges=8)),
        ("OOD_BR4", ltl.gen_branch_dag_batch(n_ev, np.random.default_rng(604), hops_choices=(4,), n_edges=9)),
    ]

    chains_out: dict[str, Any] = {}
    for name, ds in chain_splits:
        prompts, tgts = ds[0], ds[1]
        f3 = _eval_fixed_xl(xm_ch, prompts, tgts, 3)
        f6 = _eval_fixed_xl(xm_ch, prompts, tgts, 6)
        ok_cert = 0
        k_stops = []
        us_cert = []
        ent_by_step: list[list[float]] = [[] for _ in range(8)]
        for i in range(n_ev):
            res = adaptive_think_cert(xm_ch, prompts[i].tolist(), emb_ch, k_max=7, alpha=0.5)
            ok_cert += int(res["pred"] == int(tgts[i].item()))
            k_stops.append(res["k_stop"])
            us_cert.append(res["elapsed_us"])
            for s_i, e_val in enumerate(res["trace_entropy"]):
                ent_by_step[s_i].append(e_val)
        chains_out[name] = {
            "fixed_k3": f3,
            "fixed_k6": f6,
            "certstop": {
                "acc": ok_cert / n_ev,
                "mean_k_stop": float(np.mean(k_stops)),
                "median_k_stop": float(np.median(k_stops)),
                "median_us": float(np.median(us_cert)),
                "mean_entropy_by_step": [float(np.mean(xs)) for xs in ent_by_step if xs],
            },
        }
        print(
            f"[Exp1 Chains {name:4s}] K3={f3['acc']:.3f} ({f3['median_us']:.0f}us) | "
            f"K6={f6['acc']:.3f} ({f6['median_us']:.0f}us) | "
            f"Cert={ok_cert/n_ev:.3f} mean_k={np.mean(k_stops):.2f} ({np.median(us_cert):.0f}us)"
        )

    br_out: dict[str, Any] = {}
    for name, ds in br_splits:
        prompts, tgts = ds[0], ds[1]
        f3 = _eval_fixed_xl(xm_br, prompts, tgts, 3)
        f4 = _eval_fixed_xl(xm_br, prompts, tgts, 4)
        ok_cert = 0
        k_stops = []
        us_cert = []
        ent_by_step = [[] for _ in range(6)]
        for i in range(n_ev):
            res = adaptive_think_cert(xm_br, prompts[i].tolist(), emb_br, k_max=5, alpha=0.5)
            ok_cert += int(res["pred"] == int(tgts[i].item()))
            k_stops.append(res["k_stop"])
            us_cert.append(res["elapsed_us"])
            for s_i, e_val in enumerate(res["trace_entropy"]):
                ent_by_step[s_i].append(e_val)
        br_out[name] = {
            "fixed_k3": f3,
            "fixed_k4": f4,
            "certstop": {
                "acc": ok_cert / n_ev,
                "mean_k_stop": float(np.mean(k_stops)),
                "median_k_stop": float(np.median(k_stops)),
                "median_us": float(np.median(us_cert)),
                "mean_entropy_by_step": [float(np.mean(xs)) for xs in ent_by_step if xs],
            },
        }
        print(
            f"[Exp1 Branch {name:7s}] K3={f3['acc']:.3f} ({f3['median_us']:.0f}us) | "
            f"K4={f4['acc']:.3f} ({f4['median_us']:.0f}us) | "
            f"Cert={ok_cert/n_ev:.3f} mean_k={np.mean(k_stops):.2f} ({np.median(us_cert):.0f}us)"
        )

    return {"alpha": 0.5, "n_eval_per_split": n_ev, "chains": chains_out, "branching": br_out}


# --------------------------------------------------------------------------
# Wild Experiment 2: Causal Latent Thought Surgery & Counterfactual Hijack
# --------------------------------------------------------------------------


def run_exp2(shared: dict[str, Any]) -> dict[str, Any]:
    xm_br = shared["xm_br"]
    rng = np.random.default_rng(777)

    ds = ltl.gen_branch_dag_batch(256, np.random.default_rng(303), hops_choices=(3,), n_edges=8)
    prompts, _tgts, _paths, _fr, true_maps, trap_maps = ds
    n_tr = 180
    n_te = 256 - n_tr

    # Collect h1 on all 256 BR3 prompts inside compiled XLModel
    h1_all = np.zeros((256, xm_br.c.D), dtype=np.float32)
    kv_snaps_te: list[tuple[np.ndarray, np.ndarray]] = []
    parsed_te: list[dict[str, Any]] = []
    for i in range(256):
        p_list = prompts[i].tolist()
        _reset_cache(xm_br)
        xm_br.prefill(p_list)
        h1_all[i] = xm_br.step_embed(xm_br.hn, len(p_list), compute_logits=False)
        if i >= n_tr:
            kv_snaps_te.append((xm_br.kc.copy(), xm_br.vc.copy()))
            parsed_te.append(parse_br3_prompt(p_list))

    # Fit ridge directions strictly on [:180] (zero leakage)
    def _build_y(maps: list[dict[int, list[int]]], hop: int) -> np.ndarray:
        return ltl._node_targets(maps[:n_tr], hop)

    W_true1 = _fit_ridge_weights_nobias(h1_all[:n_tr], _build_y(true_maps, 1), lam=1.0)
    W_true2 = _fit_ridge_weights_nobias(h1_all[:n_tr], _build_y(true_maps, 2), lam=1.0)
    W_trap1 = _fit_ridge_weights_nobias(h1_all[:n_tr], _build_y(trap_maps, 1), lam=1.0)
    W_trap2 = _fit_ridge_weights_nobias(h1_all[:n_tr], _build_y(trap_maps, 2), lam=1.0)

    # Also fit a readout on h1 predicting the unreachable decoy root d0 (for steering)
    Y_d0 = np.zeros((n_tr, ltl.N_NODES), dtype=np.float32)
    for i in range(n_tr):
        pi = parse_br3_prompt(prompts[i].tolist())
        Y_d0[i, pi["d0"]] = 1.0
    W_decoy = _fit_ridge_weights_nobias(h1_all[:n_tr], Y_d0, lam=1.0)

    def _run_cond(h1_mod: np.ndarray, P: int, kc_s: np.ndarray, vc_s: np.ndarray) -> int:
        xm_br.kc[:] = kc_s
        xm_br.vc[:] = vc_s
        xm_br.cc.fill(0.0)
        lg = xm_br.think_latent(h1_mod, P + 1, 2, compute_logits=True)
        return int(lg.argmax())

    cond_names = [
        "baseline",
        "erase_true_r1",
        "erase_trap_r1",
        "erase_rand_r1",
        "erase_true_r2",
        "erase_trap_r2",
        "erase_rand_r2",
        "hijack_decoy_b0.6",
        "hijack_decoy_b1.0",
        "hijack_decoy_b1.4",
        "hijack_decoy_wtrue_b1.0",
        "hijack_non_goal_b1.0",
    ]
    stats = {k: {"true": 0, "bad": 0, "other": 0, "cos": []} for k in cond_names}

    for j in range(n_te):
        idx = n_tr + j
        h1 = h1_all[idx]
        n_h1 = float(np.linalg.norm(h1))
        P = int(prompts[idx].shape[0])
        kc_s, vc_s = kv_snaps_te[j]
        info = parsed_te[j]
        p1, p2, tg = info["p1"], info["p2"], info["tg"]
        t1, t2, d0, tb = info["t1"], info["t2"], info["d0"], info["tb"]
        r_ng = int(info["non_goal"][j % len(info["non_goal"])])

        rand1 = _unit(rng.standard_normal(xm_br.c.D))
        rand2 = _unit(rng.standard_normal(xm_br.c.D))
        h1_er_true_r2 = erase_subspace(h1, [_unit(W_true1[:, p1]), _unit(W_true2[:, p2])])
        u_d0_true = _unit(W_true2[:, d0])
        u_d0_dec = _unit(W_decoy[:, d0])
        u_ng = _unit(W_true2[:, r_ng])

        # Build interventions
        mods: dict[str, np.ndarray] = {
            "baseline": h1.copy(),
            "erase_true_r1": erase_subspace(h1, [_unit(W_true2[:, p2])]),
            "erase_trap_r1": erase_subspace(h1, [_unit(W_trap2[:, t2])]),
            "erase_rand_r1": erase_subspace(h1, [rand1]),
            "erase_true_r2": h1_er_true_r2,
            "erase_trap_r2": erase_subspace(h1, [_unit(W_trap1[:, t1]), _unit(W_trap2[:, t2])]),
            "erase_rand_r2": erase_subspace(h1, [rand1, rand2]),
            "hijack_decoy_b0.6": (h1_er_true_r2 + 0.6 * n_h1 * u_d0_dec).astype(np.float32),
            "hijack_decoy_b1.0": (h1_er_true_r2 + 1.0 * n_h1 * u_d0_dec).astype(np.float32),
            "hijack_decoy_b1.4": (h1_er_true_r2 + 1.4 * n_h1 * u_d0_dec).astype(np.float32),
            "hijack_decoy_wtrue_b1.0": (h1_er_true_r2 + 1.0 * n_h1 * u_d0_true).astype(np.float32),
            "hijack_non_goal_b1.0": (h1_er_true_r2 + 1.0 * n_h1 * u_ng).astype(np.float32),
        }
        for name in cond_names:
            hm = mods[name]
            pred = _run_cond(hm, P, kc_s, vc_s)
            if pred == tg:
                stats[name]["true"] += 1
            elif pred == tb:
                stats[name]["bad"] += 1
            else:
                stats[name]["other"] += 1
            stats[name]["cos"].append(_cos_sim(h1, hm))

    out: dict[str, Any] = {"n_train_probe": n_tr, "n_test": n_te, "interventions": {}}
    for name in cond_names:
        s = stats[name]
        rec = {
            "acc_true": s["true"] / n_te,
            "hijack_bad": s["bad"] / n_te,
            "other_rate": s["other"] / n_te,
            "mean_cos": float(np.mean(s["cos"])),
        }
        out["interventions"][name] = rec
        print(
            f"[Exp2] {name:24s}: true={rec['acc_true']:.3f} bad={rec['hijack_bad']:.3f} "
            f"other={rec['other_rate']:.3f} cos={rec['mean_cos']:.3f}"
        )
    return out


# --------------------------------------------------------------------------
# Wild Experiment 3: Pre-RoPE Gauge KV Compression under Latent Superposition
# --------------------------------------------------------------------------


def run_exp3(shared: dict[str, Any]) -> dict[str, Any]:
    xm_br = shared["xm_br"]
    # Calibrate mean K/V over 32 BR3 calibration prompts (disjoint from eval seeds)
    cal_ds = ltl.gen_branch_dag_batch(32, np.random.default_rng(808), hops_choices=(3,), n_edges=8)
    mu_k_pre_list, mu_v_pre_list = [], []
    mu_k_post_list, mu_v_post_list = [], []
    for i in range(32):
        p_list = cal_ds[0][i].tolist()
        _reset_cache(xm_br)
        xm_br.prefill(p_list)
        mkp, mvp = calibrate_kv_gauge(xm_br, len(p_list), gauge_unwind=True)
        mkq, mvq = calibrate_kv_gauge(xm_br, len(p_list), gauge_unwind=False)
        mu_k_pre_list.append(mkp)
        mu_v_pre_list.append(mvp)
        mu_k_post_list.append(mkq)
        mu_v_post_list.append(mvq)
    mu_k_pre = np.mean(mu_k_pre_list, axis=0).astype(np.float32)
    mu_v_pre = np.mean(mu_v_pre_list, axis=0).astype(np.float32)
    mu_k_post = np.mean(mu_k_post_list, axis=0).astype(np.float32)
    mu_v_post = np.mean(mu_v_post_list, axis=0).astype(np.float32)

    modes = [
        ("f32_lossless", "f32", False, None, None),
        ("q4_spear_pre_rope", "q4_spear", True, mu_k_pre, mu_v_pre),
        ("q4_spear_post_rope", "q4_spear", False, mu_k_post, mu_v_post),
        ("q3_gauss_pre_rope", "q3_gauss", True, mu_k_pre, mu_v_pre),
        ("q3_gauss_post_rope", "q3_gauss", False, mu_k_post, mu_v_post),
    ]
    eval_splits = [
        ("BR2", 3, ltl.gen_branch_dag_batch(64, np.random.default_rng(811), hops_choices=(2,), n_edges=8)),
        ("BR3", 3, ltl.gen_branch_dag_batch(64, np.random.default_rng(812), hops_choices=(3,), n_edges=8)),
        ("OOD_BR4", 4, ltl.gen_branch_dag_batch(64, np.random.default_rng(813), hops_choices=(4,), n_edges=9)),
    ]

    out: dict[str, Any] = {"rot_block": 64, "calib_n": 32, "eval_n_per_split": 64, "modes": {}}
    with tempfile.TemporaryDirectory(prefix="xm_kv_gauge_") as td:
        snap_path = Path(td) / "kv.xlvks"
        for m_name, codec, unwind, mk, mv in modes:
            mode_res: dict[str, Any] = {"codec": codec, "gauge_unwind": unwind, "splits": {}}
            for s_name, k_lat, ds in eval_splits:
                prompts, tgts = ds[0], ds[1]
                ok = 0
                k_sqnrs, v_sqnrs = [], []
                raw_bytes = 0
                comp_bytes = 0
                for i in range(64):
                    p_list = prompts[i].tolist()
                    P = len(p_list)
                    _reset_cache(xm_br)
                    xm_br.prefill(p_list)
                    h0 = xm_br.hn.copy()
                    k_orig = xm_br.kc[:, :P, :].copy()
                    v_orig = xm_br.vc[:, :P, :].copy()
                    raw_bytes += int(k_orig.nbytes + v_orig.nbytes)

                    if codec == "f32":
                        comp_bytes += int(k_orig.nbytes + v_orig.nbytes)
                    else:
                        save_kv_snap(
                            snap_path,
                            xm_br,
                            P,
                            codec=codec,
                            gauge_unwind=unwind,
                            rot_block=64,
                            mu_k=mk,
                            mu_v=mv,
                            use_c=True,
                        )
                        comp_bytes += int(snap_path.stat().st_size)
                        load_kv_snap(snap_path, model=xm_br, use_c=True)
                        k_rec = xm_br.kc[:, :P, :]
                        v_rec = xm_br.vc[:, :P, :]
                        ks = 10.0 * math.log10((float(np.sum(k_orig**2)) + 1e-12) / (float(np.sum((k_orig - k_rec)**2)) + 1e-12))
                        vs = 10.0 * math.log10((float(np.sum(v_orig**2)) + 1e-12) / (float(np.sum((v_orig - v_rec)**2)) + 1e-12))
                        k_sqnrs.append(ks)
                        v_sqnrs.append(vs)

                    lg = xm_br.think_latent(h0, P, k_lat, compute_logits=True)
                    ok += int(int(lg.argmax()) == int(tgts[i].item()))
                mode_res["splits"][s_name] = {
                    "acc": ok / 64.0,
                    "k_sqnr_db": float(np.mean(k_sqnrs)) if k_sqnrs else None,
                    "v_sqnr_db": float(np.mean(v_sqnrs)) if v_sqnrs else None,
                    "raw_kv_bytes_total": raw_bytes,
                    "snap_bytes_total": comp_bytes,
                    "theoretical_bpe": 32.0 if codec == "f32" else (4.25 if codec == "q4_spear" else 3.25),
                    "file_ratio": float(raw_bytes / max(1, comp_bytes)),
                }
            sp = mode_res["splits"]
            ks_str = f"{sp['BR3']['k_sqnr_db']:.2f}dB" if sp["BR3"]["k_sqnr_db"] is not None else "lossless"
            vs_str = f"{sp['BR3']['v_sqnr_db']:.2f}dB" if sp["BR3"]["v_sqnr_db"] is not None else "lossless"
            print(
                f"[Exp3] {m_name:19s}: BR2={sp['BR2']['acc']:.3f} BR3={sp['BR3']['acc']:.3f} "
                f"OOD4={sp['OOD_BR4']['acc']:.3f} | K={ks_str} V={vs_str} file_ratio={sp['BR3']['file_ratio']:.2f}x"
            )
            out["modes"][m_name] = mode_res
    return out


# --------------------------------------------------------------------------
# Wild Experiment 4: Real C99 XPv4 AABB∩Ball Episodic Latent Memory (N=16,384)
# --------------------------------------------------------------------------


def run_exp4(shared: dict[str, Any]) -> dict[str, Any]:
    import torch

    m2_br = shared["m2_br"]
    m2_br.eval()
    rng_b = np.random.default_rng(909)

    # Extract N = 16,384 real neural latent thoughts (32 batches * 128 graphs * 4 steps)
    chunks_vec = []
    with torch.no_grad():
        for _ in range(32):
            p_b = ltl.gen_branch_dag_batch(128, rng_b, hops_choices=(3,), n_edges=8)[0]
            _, _, tr = m2_br.forward_latent(p_b, 3, return_trace=True)
            for tv in tr:
                chunks_vec.append(tv.numpy())
    X_bank = np.vstack(chunks_vec).astype(np.float32)
    assert X_bank.shape == (16384, 64)

    # Extract 64 held-out real latent queries
    q_ds = ltl.gen_branch_dag_batch(64, np.random.default_rng(950), hops_choices=(3,), n_edges=8)[0]
    with torch.no_grad():
        _, _, tr_q = m2_br.forward_latent(q_ds, 3, return_trace=True)
    Q_real = tr_q[2].numpy().astype(np.float32)

    amax = float(np.max(np.abs(X_bank)))
    key_scale = amax / 127.0 if amax > 0 else 1.0
    X_i8_unsorted = np.clip(np.rint(X_bank / key_scale), -128.0, 127.0).astype(np.int8)

    t0 = time.perf_counter()
    perm_cl = _spherical_kmeans_sort(X_bank, n_clusters=64, seed=7)
    t_cluster_s = time.perf_counter() - t0
    X_i8_clustered = X_i8_unsorted[perm_cl]

    out: dict[str, Any] = {
        "N": 16384,
        "D": 64,
        "num_chunks": 1024,
        "num_superpages": 64,
        "n_queries": 64,
        "key_scale": key_scale,
        "cluster_sort_seconds": t_cluster_s,
        "banks": {},
    }

    for bank_name, bank_rows in (
        ("unsorted_chronological", X_i8_unsorted),
        ("clustered_64_superpages", X_i8_clustered),
    ):
        mem = XPv4ThoughtMemory(bank_rows, key_scale)
        try:
            out["abi"] = hex(mem.abi)
            mode_stats: dict[str, Any] = {}
            ref_res = []
            for mode in ("flat", "soa", "adaptive"):
                us_list = []
                ch_pruned = []
                sp_pruned = []
                exact_ok = 0
                freiv_ok = 0
                flat_fb = 0
                for qi in range(64):
                    qf = Q_real[qi]
                    qam = float(np.max(np.abs(qf)))
                    qsc = qam / 32767.0 if qam > 0 else 1.0
                    q_i16 = np.clip(np.rint(qf / qsc), -32767.0, 32767.0).astype(np.int16)
                    q_l2 = float(np.linalg.norm(q_i16.astype(np.float64) * qsc))
                    r = mem.query(mode, q_i16, qsc, q_l2, iters=3)
                    us_list.append(r["elapsed_us"])
                    ch_pruned.append(100.0 * (1.0 - r["chunks_opened"] / mem.num_chunks))
                    sp_pruned.append(100.0 * (1.0 - r["sp_opened"] / mem.num_sp))
                    freiv_ok += int(r["freivalds_ok"] == 1)
                    flat_fb += int(r["used_flat"] == 1)
                    if mode == "flat":
                        ref_res.append(r)
                        exact_ok += 1
                    else:
                        exact_ok += int(r["best_acc"] == ref_res[qi]["best_acc"])
                mode_stats[mode] = {
                    "exact_match": exact_ok,
                    "total_queries": 64,
                    "freivalds_ok": freiv_ok,
                    "mean_chunks_pruned_pct": float(np.mean(ch_pruned)),
                    "mean_sp_pruned_pct": float(np.mean(sp_pruned)),
                    "adaptive_flat_fallback_count": flat_fb,
                    "median_us": float(np.median(us_list)),
                }
            flat_us = mode_stats["flat"]["median_us"]
            for m_k in ("soa", "adaptive"):
                mode_stats[m_k]["speedup_vs_flat"] = flat_us / max(1e-9, mode_stats[m_k]["median_us"])
            out["banks"][bank_name] = mode_stats
            print(
                f"[Exp4 {bank_name:23s}] flat={flat_us:.1f}us | "
                f"soa={mode_stats['soa']['median_us']:.1f}us ({mode_stats['soa']['speedup_vs_flat']:.2f}x, "
                f"ch_prune={mode_stats['soa']['mean_chunks_pruned_pct']:.1f}%, match={mode_stats['soa']['exact_match']}/64, "
                f"freiv={mode_stats['soa']['freivalds_ok']}/64) | "
                f"adapt={mode_stats['adaptive']['median_us']:.1f}us (fb={mode_stats['adaptive']['adaptive_flat_fallback_count']}/64)"
            )
        finally:
            mem.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="XENO-MIND wild experiment suite")
    ap.add_argument("--exp", choices=("1", "2", "3", "4", "all"), default="all")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    cfg = xeno_mind_config()
    shared = _train_shared_models(cfg)
    payload: dict[str, Any] = {
        "config": {
            "name": cfg.name,
            "D": cfg.D,
            "NH": cfg.NH,
            "NKV": cfg.NKV,
            "HD": cfg.HD,
            "QD": cfg.NH * cfg.HD,
            "FF": cfg.FF,
            "V": cfg.V,
            "NL": cfg.NL,
            "SMAX": cfg.SMAX,
            "n_params": shared["n_params"],
        },
        "train_seconds": shared["train_seconds"],
        "sanity_acc": shared["sanity_acc"],
        "xl_parity": shared["parity"],
    }
    try:
        if args.exp in ("1", "all"):
            payload["exp1_certstop_ood"] = run_exp1(shared)
        if args.exp in ("2", "all"):
            payload["exp2_causal_surgery"] = run_exp2(shared)
        if args.exp in ("3", "all"):
            payload["exp3_gauge_kv"] = run_exp3(shared)
        if args.exp in ("4", "all"):
            payload["exp4_xpv4_memory"] = run_exp4(shared)
    finally:
        shared["xm_ch"].close()
        shared["xm_br"].close()

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
