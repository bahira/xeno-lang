#!/usr/bin/env python3
"""End-to-End Trained XENO-MIND v3 Loop (MIT, clean-room).

Trains a MicroXLTransformer (D=64, NH=4, NKV=2, HD=64, FF=128, V=32, NL=2,
tied=True, bias=False, eps=1e-5; 149,824 params) on online zero-memorization
multi-hop pointer-chasing chains (H1..H3 train, disjoint val calibration split
for CertStop-K alpha, held-out H1..H6 test split with H4..H6 OOD).

Training uses a fast two-stage COCONUT-style latent recurrence curriculum on
1 CPU thread (torch.set_num_threads(1), target wall-clock < 30s):
  Stage 0: CoT induction-head warmup (H1..H3, BS=64, 300 steps, lr=3.5e-3)
  Stage 1: Per-step latent hop recurrence (H1..H3, BS=32, 280 steps, lr=1.5e-3,
           3 latent steps)

Exports trained weights bit-for-bit into compiled C99 XLModel and evaluates:
  (a) Max abs logit diff C99 XLModel vs PyTorch.
  (b) Per-hop accuracy (H1..H6) for fixed K=6 vs CertStop-K (val-calibrated alpha).
  (c) mean_k_stop per hop (H1..H6).
  (d) Fused C99 think_latent_cert wall-clock speedup vs Python loop.
  (e) Unified runtime/xl_mind_loop.h (CertStop-K + tANS-11 lag-XOR) on normal
      trained trajectories and injected sterile 2-cycle & 3-cycle oscillations.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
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

import latent_thought_lab as ltl  # noqa: E402
import models_xl  # noqa: E402
import xlc  # noqa: E402
from models_xl import Config, XLModel  # noqa: E402
from xeno_mind_lab import cauchy_schwarz_cert_radius  # noqa: E402

MIND_LOOP_WRAPPER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include "xl_mind_loop.h"

size_t xl_mind_abi_state_size(void) {
    return sizeof(xl_mind_halt_state_t);
}

int xl_mind_abi_init(
    xl_mind_halt_state_t *st,
    size_t dim,
    int k_max,
    float alpha,
    float cycle_ratio_thresh) {
    return xl_mind_halt_init(st, dim, k_max, alpha, cycle_ratio_thresh);
}

int xl_mind_abi_step(
    xl_mind_halt_state_t *st,
    const float *h_curr,
    float delta_l2,
    float r_cert_global) {
    return xl_mind_halt_step(st, h_curr, delta_l2, r_cert_global);
}

void xl_mind_abi_quantize(
    const float *h_vec,
    size_t dim,
    uint8_t *q_out) {
    xl_mind_quantize_latent_u8(h_vec, dim, q_out);
}

int xl_mind_abi_get_step(const xl_mind_halt_state_t *st) {
    return st ? st->step : -1;
}

int xl_mind_abi_get_halt_reason(const xl_mind_halt_state_t *st) {
    return st ? st->halt_reason : -1;
}

float xl_mind_abi_get_last_delta(const xl_mind_halt_state_t *st) {
    return st ? st->last_delta : 0.0f;
}

float xl_mind_abi_get_last_r_cert(const xl_mind_halt_state_t *st) {
    return st ? st->last_r_cert : 0.0f;
}

size_t xl_mind_abi_get_last_lag_bytes(const xl_mind_halt_state_t *st) {
    return st ? st->last_lag_bytes : 0u;
}

float xl_mind_abi_get_last_lag_ratio(const xl_mind_halt_state_t *st) {
    return st ? st->last_lag_ratio : 0.0f;
}
"""

XL_MIND_RUNNING = 0
XL_MIND_HALT_CERTSTOP = 1
XL_MIND_HALT_CYCLE_TANS = 2
XL_MIND_HALT_MAX_STEPS = 3


class MindLoopController:
    """Thin ctypes wrapper around runtime/xl_mind_loop.h compiled strictly as ISO C99."""

    def __init__(self, extra_cflags: list[str] | None = None) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="xl_mind_loop_")
        self._closed = False
        try:
            src_path = Path(self._tmpdir) / "xl_mind_loop_wrap.c"
            ext = ".dll" if os.name == "nt" else ".so"
            self.lib_path = Path(self._tmpdir) / f"libxl_mind_loop{ext}"
            src_path.write_text(MIND_LOOP_WRAPPER_C, encoding="utf-8")

            rt_dir = str(xlc.find_runtime_dir())
            cflags = [
                "gcc",
                "-O3",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-shared",
            ]
            if os.name != "nt":
                cflags.append("-fPIC")
            if extra_cflags:
                cflags.extend(extra_cflags)
            cflags.extend(["-I", rt_dir, str(src_path), "-lm", "-o", str(self.lib_path)])

            proc = subprocess.run(
                cflags,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"gcc failed ({proc.returncode}):\n{proc.stderr}"
                )

            self.lib = ctypes.CDLL(str(self.lib_path))
            self.lib.xl_mind_abi_state_size.restype = ctypes.c_size_t
            self.lib.xl_mind_abi_init.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
            ]
            self.lib.xl_mind_abi_init.restype = ctypes.c_int
            self.lib.xl_mind_abi_step.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_float,
                ctypes.c_float,
            ]
            self.lib.xl_mind_abi_step.restype = ctypes.c_int
            self.lib.xl_mind_abi_quantize.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8),
            ]
            self.lib.xl_mind_abi_quantize.restype = None
            self.lib.xl_mind_abi_get_step.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_step.restype = ctypes.c_int
            self.lib.xl_mind_abi_get_halt_reason.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_halt_reason.restype = ctypes.c_int
            self.lib.xl_mind_abi_get_last_delta.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_last_delta.restype = ctypes.c_float
            self.lib.xl_mind_abi_get_last_r_cert.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_last_r_cert.restype = ctypes.c_float
            self.lib.xl_mind_abi_get_last_lag_bytes.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_last_lag_bytes.restype = ctypes.c_size_t
            self.lib.xl_mind_abi_get_last_lag_ratio.argtypes = [ctypes.c_void_p]
            self.lib.xl_mind_abi_get_last_lag_ratio.restype = ctypes.c_float

            self.state_size = int(self.lib.xl_mind_abi_state_size())
        except Exception:
            self.close()
            raise

    def new_state(self) -> ctypes.Array[ctypes.c_char]:
        return ctypes.create_string_buffer(self.state_size)

    def init(
        self,
        state: ctypes.Array[ctypes.c_char] | None,
        dim: int,
        k_max: int,
        alpha: float,
        cycle_ratio_thresh: float,
    ) -> int:
        return int(
            self.lib.xl_mind_abi_init(
                state, int(dim), int(k_max), float(alpha), float(cycle_ratio_thresh)
            )
        )

    def step(
        self,
        state: ctypes.Array[ctypes.c_char] | None,
        h_curr: np.ndarray | None,
        delta_l2: float,
        r_cert_global: float,
    ) -> int:
        if h_curr is None:
            ptr = ctypes.POINTER(ctypes.c_float)()
        else:
            arr = np.ascontiguousarray(h_curr, dtype=np.float32)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        return int(
            self.lib.xl_mind_abi_step(
                state, ptr, float(delta_l2), float(r_cert_global)
            )
        )

    def quantize(self, h_vec: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(h_vec, dtype=np.float32)
        out = np.empty(arr.size, dtype=np.uint8)
        self.lib.xl_mind_abi_quantize(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            arr.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out

    def stats(self, state: ctypes.Array[ctypes.c_char]) -> dict[str, Any]:
        return {
            "step": int(self.lib.xl_mind_abi_get_step(state)),
            "halt_reason": int(self.lib.xl_mind_abi_get_halt_reason(state)),
            "last_delta": float(self.lib.xl_mind_abi_get_last_delta(state)),
            "last_r_cert": float(self.lib.xl_mind_abi_get_last_r_cert(state)),
            "last_lag_bytes": int(self.lib.xl_mind_abi_get_last_lag_bytes(state)),
            "last_lag_ratio": float(self.lib.xl_mind_abi_get_last_lag_ratio(state)),
        }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self) -> MindLoopController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def xeno_mind_config() -> Config:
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


def _reset_cache(xm: XLModel) -> None:
    xm.kc.fill(0.0)
    xm.vc.fill(0.0)
    xm.cc.fill(0.0)


def _train_model(
    cfg: Config,
    *,
    cot_steps: int = 300,
    cot_bs: int = 64,
    cot_lr: float = 3.5e-3,
    lat_steps: int = 280,
    lat_bs: int = 32,
    lat_lr: float = 1.5e-3,
    drift_w: float = 0.0,
    seed: int = 12,
) -> tuple[Any, dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = ltl.MicroXLTransformer(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))

    rng_cot = np.random.default_rng(101)
    t0 = time.perf_counter()
    cot_loss = ltl._train_cot_steps(
        model,
        lambda: (lambda x: (x[0], x[2]))(ltl.gen_chains_batch(cot_bs, rng_cot)),
        steps=cot_steps,
        lr=cot_lr,
        warmup=30,
        cfg=cfg,
    )
    t1 = time.perf_counter()

    # Stage 1: COCONUT-style multi-step latent recurrence with per-step hop supervision
    # and sink drift stabilization aligning hidden fixed points with CertStop-K.
    rng_lat = np.random.default_rng(102)
    opt = torch.optim.AdamW(model.parameters(), lr=lat_lr, weight_decay=0.01)
    last_lat_loss = 0.0
    for st in range(1, lat_steps + 1):
        model.train()
        toks, tgts, _, hmap = ltl.gen_chains_batch(
            lat_bs, rng_lat, hops_choices=(1, 2, 3), n_edges=6
        )
        bsz = toks.shape[0]
        ltl._set_lr(opt, lat_lr, st, lat_steps, 15)
        _, _, trace = model.forward_latent(toks, 3, return_trace=True)
        ce_sum = 0.0
        drift_sum = 0.0
        n_drift = 0
        for k in range(4):
            yk = torch.tensor(
                [hmap[j].get(k + 1, int(tgts[j].item())) for j in range(bsz)],
                dtype=torch.long,
            )
            ce_sum = ce_sum + F.cross_entropy(model.project_logits(trace[k]), yk)
            if k >= 1 and drift_w > 0.0:
                is_sink = torch.tensor(
                    [1.0 if ((k + 1) not in hmap[j] and k not in hmap[j]) else 0.0 for j in range(bsz)]
                )
                cnt = float(is_sink.sum().item())
                if cnt > 0.0:
                    dh = (trace[k] - trace[k - 1]).pow(2).sum(dim=-1)
                    drift_sum = drift_sum + (dh * is_sink).sum() / cnt
                    n_drift += 1
        loss = ce_sum / 4.0 + (drift_w * drift_sum / n_drift if n_drift > 0 else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_lat_loss = float(loss.item())
    t2 = time.perf_counter()

    info = {
        "n_params": n_params,
        "cot_steps": cot_steps,
        "cot_bs": cot_bs,
        "cot_final_loss": float(cot_loss),
        "cot_train_s": float(t1 - t0),
        "lat_steps": lat_steps,
        "lat_bs": lat_bs,
        "lat_drift_w": float(drift_w),
        "lat_final_loss": last_lat_loss,
        "lat_train_s": float(t2 - t1),
        "total_train_s": float(t2 - t0),
    }
    return model, info


def _python_cert_rollout(
    xm: XLModel, prompt: list[int], emb: np.ndarray, *, k_max: int, alpha_cert: float
) -> tuple[np.ndarray, int, float, list[np.ndarray], list[float], list[float], list[int]]:
    """Python reference CertStop-K rollout returning hidden trace, deltas, r_certs, preds."""
    _reset_cache(xm)
    plen = len(prompt)
    t0 = time.perf_counter_ns()
    lg0 = xm.prefill(prompt)
    h_prev = xm.hn.copy()
    y1_prev, _, _, r0 = cauchy_schwarz_cert_radius(lg0, emb)

    h_trace: list[np.ndarray] = [h_prev]
    deltas: list[float] = [0.0]
    r_certs: list[float] = [r0]
    preds: list[int] = [y1_prev]

    lg_cur = lg0
    k_stop = 0
    for k in range(1, k_max + 1):
        h_k = xm.step_embed(h_prev, plen + k - 1, compute_logits=False)
        lg_k = xm.project_logits(h_k)
        delta_k = float(np.linalg.norm(h_k - h_prev))
        y1_k, _, _, r_k = cauchy_schwarz_cert_radius(lg_k, emb)
        h_trace.append(h_k)
        deltas.append(delta_k)
        r_certs.append(r_k)
        preds.append(y1_k)
        k_stop = k
        lg_cur = lg_k
        if y1_k == y1_prev and delta_k < alpha_cert * r_k:
            break
        h_prev = h_k
        y1_prev = y1_k
    elapsed_us = (time.perf_counter_ns() - t0) / 1e3
    return lg_cur, k_stop, elapsed_us, h_trace, deltas, r_certs, preds


def _eval_val_alpha(
    xm: XLModel,
    emb: np.ndarray,
    val_splits: list[tuple[str, Any, Any]],
    alpha_grid: list[float],
    *,
    k_max: int = 6,
) -> tuple[float, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        ok = 0
        tot = 0
        ks: list[int] = []
        for _, prompts, tgts in val_splits:
            n = prompts.shape[0]
            for i in range(n):
                p_list = prompts[i].tolist()
                _reset_cache(xm)
                xm.prefill(p_list)
                lg, k_stop = xm.think_latent_cert(xm.hn, len(p_list), k_max, alpha=alpha)
                ok += int(int(lg.argmax()) == int(tgts[i].item()))
                tot += 1
                ks.append(k_stop)
        records.append(
            {
                "alpha_cert": float(alpha),
                "val_acc": float(ok / tot),
                "val_mean_k": float(np.mean(ks)),
            }
        )
    # Pick highest val accuracy; break ties toward lower mean_k (faster halting).
    best = max(records, key=lambda r: (r["val_acc"], -r["val_mean_k"]))
    return float(best["alpha_cert"]), records


def _run_unified_loop_on_splits(
    ctrl: MindLoopController,
    xm: XLModel,
    emb: np.ndarray,
    test_splits: list[tuple[str, int, Any, Any]],
    *,
    k_max: int = 6,
    alpha_cert: float,
    cycle_ratio_thresh: float = 0.65,
) -> dict[str, Any]:
    # In xl_mind_loop.h: halt if r_cert_global > alpha_loop * delta_l2.
    # For mathematical equivalence with models_xl.py (delta < alpha_cert * r_cert):
    alpha_loop = (1.0 / alpha_cert) if alpha_cert > 0.0 else 1e30
    state = ctrl.new_state()

    per_hop: dict[str, Any] = {}
    total_counts = {
        "certstop": 0,
        "cycle_tans": 0,
        "max_steps": 0,
        "total": 0,
    }
    min_lag_ratio_seen = float("inf")
    sample_h_states: list[np.ndarray] = []

    for label, _, prompts, tgts in test_splits:
        n = prompts.shape[0]
        ok = 0
        ks: list[int] = []
        counts = {"certstop": 0, "cycle_tans": 0, "max_steps": 0}
        for i in range(n):
            p_list = prompts[i].tolist()
            tgt = int(tgts[i].item())
            rc = ctrl.init(state, xm.c.D, k_max + 1, alpha_loop, cycle_ratio_thresh)
            if rc != 0:
                raise RuntimeError(f"xl_mind_halt_init failed: {rc}")

            _reset_cache(xm)
            lg0 = xm.prefill(p_list)
            h_prev = xm.hn.copy()
            y1_prev, _, _, r0 = cauchy_schwarz_cert_radius(lg0, emb)
            if len(sample_h_states) < 3:
                sample_h_states.append(h_prev.copy())

            status = ctrl.step(state, h_prev, 0.0, r0)
            pred = y1_prev
            k_used = 0
            for k in range(1, k_max + 1):
                h_k = xm.step_embed(h_prev, len(p_list) + k - 1, compute_logits=False)
                lg_k = xm.project_logits(h_k)
                delta_k = float(np.linalg.norm(h_k - h_prev))
                y1_k, _, _, r_k = cauchy_schwarz_cert_radius(lg_k, emb)
                if len(sample_h_states) < 3 and i == 0:
                    sample_h_states.append(h_k.copy())

                # Require top-1 stability before passing r_cert to CertStop check
                eff_r = r_k if y1_k == y1_prev else 0.0
                status = ctrl.step(state, h_k, delta_k, eff_r)
                st_info = ctrl.stats(state)
                if st_info["last_lag_bytes"] > 0:
                    min_lag_ratio_seen = min(min_lag_ratio_seen, st_info["last_lag_ratio"])
                pred = y1_k
                k_used = k
                if status != XL_MIND_RUNNING:
                    break
                h_prev = h_k
                y1_prev = y1_k

            if status == XL_MIND_HALT_CERTSTOP:
                counts["certstop"] += 1
            elif status == XL_MIND_HALT_CYCLE_TANS:
                counts["cycle_tans"] += 1
            else:
                counts["max_steps"] += 1
            ok += int(pred == tgt)
            ks.append(k_used)

        for key in counts:
            total_counts[key] += counts[key]
        total_counts["total"] += n
        per_hop[label] = {
            "acc": float(ok / n),
            "mean_k_stop": float(np.mean(ks)),
            "counts": counts,
        }

    # Test injected sterile 2-cycle & 3-cycle oscillations with large L2 delta
    # (r_cert_global = 0.0 so CertStop-K cannot halt).
    if len(sample_h_states) < 3:
        rng = np.random.default_rng(7)
        sample_h_states = [rng.standard_normal(xm.c.D).astype(np.float32) for _ in range(3)]
    h0, h1, h2 = sample_h_states[0], sample_h_states[1], sample_h_states[2]
    # Guarantee distinct quantized signatures with large L2 delta
    h1_osc = (h0 + np.linspace(-2.0, 2.0, xm.c.D, dtype=np.float32)).astype(np.float32)
    h2_osc = (h0 + np.cos(np.linspace(0.0, 6.0 * np.pi, xm.c.D)).astype(np.float32) * 2.0).astype(
        np.float32
    )
    osc_results: dict[str, Any] = {}
    for name, seq in (
        ("sterile_2cycle", [h0, h1_osc]),
        ("sterile_3cycle", [h0, h1_osc, h2_osc]),
    ):
        rc = ctrl.init(state, xm.c.D, 12, alpha_loop, cycle_ratio_thresh)
        assert rc == 0
        halted_at = -1
        reason = XL_MIND_RUNNING
        last_bytes = 0
        last_ratio = 0.0
        for idx in range(12):
            curr = seq[idx % len(seq)]
            prev = seq[(idx - 1) % len(seq)] if idx > 0 else curr
            delta = float(np.linalg.norm(curr - prev)) if idx > 0 else 0.0
            status = ctrl.step(state, curr, max(delta, 5.0), 0.0)
            info = ctrl.stats(state)
            last_bytes = info["last_lag_bytes"]
            last_ratio = info["last_lag_ratio"]
            if status != XL_MIND_RUNNING:
                halted_at = idx
                reason = status
                break
        osc_results[name] = {
            "halted_at_step_idx": halted_at,
            "halt_reason": reason,
            "intercepted_by_tans": bool(reason == XL_MIND_HALT_CYCLE_TANS),
            "last_lag_bytes": last_bytes,
            "last_lag_ratio": last_ratio,
        }

    return {
        "alpha_cert": float(alpha_cert),
        "alpha_loop": float(alpha_loop),
        "cycle_ratio_thresh": float(cycle_ratio_thresh),
        "per_hop": per_hop,
        "total_counts": total_counts,
        "false_cycle_halts": int(total_counts["cycle_tans"]),
        "min_lag_ratio_observed": (
            float(min_lag_ratio_seen) if np.isfinite(min_lag_ratio_seen) else None
        ),
        "oscillation_tests": osc_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-End Trained XENO-MIND v3 Loop")
    parser.add_argument("--json", type=str, default="", help="Output JSON path")
    parser.add_argument("--n-val", type=int, default=64, help="Val queries per hop (H1..H3)")
    parser.add_argument("--n-test", type=int, default=128, help="Test queries per hop (H1..H6)")
    parser.add_argument("--cot-steps", type=int, default=300)
    parser.add_argument("--lat-steps", type=int, default=280)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--cycle-ratio-thresh", type=float, default=0.65)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    cfg = xeno_mind_config()
    model, train_info = _train_model(
        cfg,
        cot_steps=args.cot_steps,
        lat_steps=args.lat_steps,
    )
    print(
        f"[Train] params={train_info['n_params']:,} "
        f"CoT={train_info['cot_train_s']:.2f}s (loss={train_info['cot_final_loss']:.4f}) "
        f"Lat={train_info['lat_train_s']:.2f}s (loss={train_info['lat_final_loss']:.4f}) "
        f"total={train_info['total_train_s']:.2f}s"
    )

    weights = ltl.export_to_models_xl_weights(model, cfg)
    emb = weights[: cfg.V * cfg.D].reshape(cfg.V, cfg.D).copy()
    xm = XLModel(cfg, weights, dtype="f32", openmp=False)
    ctrl = MindLoopController()
    try:
        # Disjoint validation split (H1..H3) for alpha calibration
        val_splits = [
            (
                f"H{h}",
                *ltl.gen_chains_batch(
                    args.n_val, np.random.default_rng(9000 + h), hops_choices=(h,), n_edges=6
                )[:2],
            )
            for h in (1, 2, 3)
        ]
        # Disjoint held-out test split (H1..H6, H4..H6 OOD)
        test_specs = [(1, 6), (2, 6), (3, 6), (4, 6), (5, 7), (6, 8)]
        test_splits = [
            (
                f"H{h}",
                h,
                *ltl.gen_chains_batch(
                    args.n_test, np.random.default_rng(500 + h), hops_choices=(h,), n_edges=ne
                )[:2],
            )
            for h, ne in test_specs
        ]

        # (a) Exact PyTorch vs C99 XLModel logit parity on 32 held-out queries
        import torch

        model.eval()
        max_abs_parity = 0.0
        argmax_matches = 0
        parity_total = 0
        with torch.no_grad():
            for _, _, prompts, _ in test_splits[:4]:
                for i in range(8):
                    p_t = prompts[i : i + 1]
                    p_list = prompts[i].tolist()
                    _reset_cache(xm)
                    xm.prefill(p_list)
                    xl_lg = xm.think_latent(xm.hn, len(p_list), 3, compute_logits=True)
                    pt_lg, _, _ = model.forward_latent(p_t, 3)
                    pt_vec = pt_lg[0].numpy()
                    max_abs_parity = max(max_abs_parity, float(np.abs(xl_lg - pt_vec).max()))
                    argmax_matches += int(int(xl_lg.argmax()) == int(pt_vec.argmax()))
                    parity_total += 1
        print(
            f"[Parity] C99 vs PyTorch: max_abs={max_abs_parity:.2e} "
            f"match={argmax_matches}/{parity_total}"
        )

        # Calibrate CertStop-K alpha on disjoint validation split (zero test leakage)
        alpha_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
        alpha_val, val_curve = _eval_val_alpha(
            xm, emb, val_splits, alpha_grid, k_max=args.k_max
        )
        print(f"[Val] selected alpha_cert={alpha_val} from {val_curve}")

        # (b), (c), (d): Fixed K=6 vs fused C99 CertStop-K vs Python CertStop-K loop
        per_hop: dict[str, Any] = {}
        all_fused_us: list[float] = []
        all_py_us: list[float] = []
        cert_k_mismatch = 0
        cert_max_logit_diff = 0.0

        for label, h, prompts, tgts in test_splits:
            n = prompts.shape[0]
            # Exact-hop diagonal accuracy (measures multi-hop circuit learning at K=h-1)
            diag_k = min(h - 1, args.k_max)
            diag_acc = ltl._eval_latent(model, prompts, tgts, diag_k)

            k6_ok = 0
            k6_us: list[float] = []
            fc_ok = 0
            fc_ks: list[int] = []
            fc_us: list[float] = []
            pc_ok = 0
            pc_ks: list[int] = []
            pc_us: list[float] = []

            for i in range(n):
                p_list = prompts[i].tolist()
                tgt = int(tgts[i].item())

                # Fixed K=6 C99
                _reset_cache(xm)
                t0 = time.perf_counter_ns()
                xm.prefill(p_list)
                lg6 = xm.think_latent(xm.hn, len(p_list), args.k_max, compute_logits=True)
                k6_us.append((time.perf_counter_ns() - t0) / 1e3)
                k6_ok += int(int(lg6.argmax()) == tgt)

                # Fused C99 CertStop-K
                _reset_cache(xm)
                t0 = time.perf_counter_ns()
                xm.prefill(p_list)
                lg_fc, k_fc = xm.think_latent_cert(
                    xm.hn, len(p_list), args.k_max, alpha=alpha_val
                )
                dt_fc = (time.perf_counter_ns() - t0) / 1e3
                fc_us.append(dt_fc)
                all_fused_us.append(dt_fc)
                fc_ok += int(int(lg_fc.argmax()) == tgt)
                fc_ks.append(k_fc)

                # Python CertStop-K loop
                lg_pc, k_pc, dt_pc, _, _, _, _ = _python_cert_rollout(
                    xm, p_list, emb, k_max=args.k_max, alpha_cert=alpha_val
                )
                pc_us.append(dt_pc)
                all_py_us.append(dt_pc)
                pc_ok += int(int(lg_pc.argmax()) == tgt)
                pc_ks.append(k_pc)

                if k_fc != k_pc:
                    cert_k_mismatch += 1
                cert_max_logit_diff = max(
                    cert_max_logit_diff, float(np.abs(lg_fc - lg_pc).max())
                )

            per_hop[label] = {
                "hop": h,
                "ood": bool(h > 3),
                "n": n,
                "diagonal_k": diag_k,
                "diagonal_acc": float(diag_acc),
                "fixed_k6_acc": float(k6_ok / n),
                "fixed_k6_median_us": float(np.median(k6_us)),
                "certstop_fused_acc": float(fc_ok / n),
                "certstop_fused_mean_k": float(np.mean(fc_ks)),
                "certstop_fused_median_us": float(np.median(fc_us)),
                "certstop_python_acc": float(pc_ok / n),
                "certstop_python_mean_k": float(np.mean(pc_ks)),
                "certstop_python_median_us": float(np.median(pc_us)),
            }
            print(
                f"[Eval] {label} (ood={h>3}): diag@K{diag_k}={diag_acc:.3f} | "
                f"K6={k6_ok/n:.3f} ({np.median(k6_us):.1f}us) | "
                f"CertStop={fc_ok/n:.3f} mean_k={np.mean(fc_ks):.2f} "
                f"({np.median(fc_us):.1f}us vs py {np.median(pc_us):.1f}us)"
            )

        med_fused_us = float(np.median(all_fused_us))
        med_py_us = float(np.median(all_py_us))
        speedup_fused_vs_py = float(med_py_us / max(med_fused_us, 1e-9))
        print(
            f"[Speed] fused C99 CertStop median={med_fused_us:.1f}us vs "
            f"Python loop={med_py_us:.1f}us -> {speedup_fused_vs_py:.2f}x speedup"
        )

        # (e) Unified runtime/xl_mind_loop.h evaluation
        unified = _run_unified_loop_on_splits(
            ctrl,
            xm,
            emb,
            test_splits,
            k_max=args.k_max,
            alpha_cert=alpha_val,
            cycle_ratio_thresh=args.cycle_ratio_thresh,
        )
        print(
            f"[UnifiedLoop] false_cycle_halts={unified['false_cycle_halts']}/"
            f"{unified['total_counts']['total']} "
            f"min_lag_ratio={unified['min_lag_ratio_observed']} "
            f"counts={unified['total_counts']}"
        )
        for oname, ores in unified["oscillation_tests"].items():
            print(f"[UnifiedLoop] {oname}: {ores}")

        h1_k = per_hop["H1"]["certstop_fused_mean_k"]
        ood_mean_k = float(
            np.mean([per_hop[f"H{h}"]["certstop_fused_mean_k"] for h in (4, 5, 6)])
        )
        h1_h3_diag_mean = float(
            np.mean([per_hop[f"H{h}"]["diagonal_acc"] for h in (1, 2, 3)])
        )
        h1_h3_cert_mean = float(
            np.mean([per_hop[f"H{h}"]["certstop_fused_acc"] for h in (1, 2, 3)])
        )
        # Also record strict Cauchy-Schwarz certificate (alpha_cert=1.0) separately.
        strict_per_hop: dict[str, Any] = {}
        for label, h, prompts, tgts in test_splits:
            n = prompts.shape[0]
            s_ok = 0
            s_ks: list[int] = []
            for i in range(n):
                p_list = prompts[i].tolist()
                _reset_cache(xm)
                xm.prefill(p_list)
                lg_s, k_s = xm.think_latent_cert(xm.hn, len(p_list), args.k_max, alpha=1.0)
                s_ok += int(int(lg_s.argmax()) == int(tgts[i].item()))
                s_ks.append(k_s)
            strict_per_hop[label] = {
                "acc": float(s_ok / n),
                "mean_k_stop": float(np.mean(s_ks)),
            }

        strict_h1_h3_mean = float(np.mean([strict_per_hop[f"H{h}"]["acc"] for h in (1, 2, 3)]))
        print(
            f"[Strict alpha=1.0] H1..H3 mean={strict_h1_h3_mean:.3f} "
            + " ".join(
                f"{lbl}:{v['acc']:.3f}({v['mean_k_stop']:.2f})"
                for lbl, v in strict_per_hop.items()
            )
        )

        checks = {
            "h1_h3_diag_gt_85": bool(h1_h3_diag_mean > 0.85),
            "h1_h3_cert_gt_85": bool(h1_h3_cert_mean > 0.85),
            "h1_h3_strict_alpha1_gt_85": bool(strict_h1_h3_mean > 0.85),
            "h1_k_lt_ood_k": bool(h1_k < ood_mean_k),
            "parity_ok": bool(max_abs_parity < 1e-4 and argmax_matches == parity_total),
            "certstop_fused_eq_py": bool(cert_k_mismatch == 0 and cert_max_logit_diff < 1e-5),
            "zero_false_cycle_halts": bool(unified["false_cycle_halts"] == 0),
            "cycles_intercepted": bool(
                unified["oscillation_tests"]["sterile_2cycle"]["intercepted_by_tans"]
                and unified["oscillation_tests"]["sterile_3cycle"]["intercepted_by_tans"]
            ),
        }

        result = {
            "config": {
                "name": cfg.name,
                "D": cfg.D,
                "NH": cfg.NH,
                "NKV": cfg.NKV,
                "HD": cfg.HD,
                "FF": cfg.FF,
                "V": cfg.V,
                "NL": cfg.NL,
                "SMAX": cfg.SMAX,
                "tied": cfg.tied,
                "bias": cfg.bias,
                "eps": cfg.eps,
            },
            "training": train_info,
            "parity_c99_vs_pytorch": {
                "max_abs_diff": float(max_abs_parity),
                "argmax_matches": int(argmax_matches),
                "total": int(parity_total),
            },
            "val_calibration": {
                "n_val_per_hop": int(args.n_val),
                "selected_alpha_cert": float(alpha_val),
                "is_strict_cs_bound": bool(alpha_val <= 1.0),
                "curve": val_curve,
            },
            "test_per_hop": per_hop,
            "strict_certstop_alpha_1_0": {
                "h1_h3_mean_acc": strict_h1_h3_mean,
                "per_hop": strict_per_hop,
            },
            "certstop_parity": {
                "k_mismatch": int(cert_k_mismatch),
                "max_logit_diff": float(cert_max_logit_diff),
            },
            "speedup": {
                "fused_c99_median_us": med_fused_us,
                "python_loop_median_us": med_py_us,
                "fused_vs_python_speedup": speedup_fused_vs_py,
            },
            "unified_mind_loop": unified,
            "summary": {
                "h1_h3_diag_mean_acc": h1_h3_diag_mean,
                "h1_h3_cert_mean_acc": h1_h3_cert_mean,
                "h1_h3_strict_alpha1_mean_acc": strict_h1_h3_mean,
                "h1_mean_k_stop": float(h1_k),
                "ood_h4_h6_mean_k_stop": ood_mean_k,
                "total_wall_s": float(time.perf_counter() - t_wall0),
            },
            "checks": checks,
        }

        if args.json:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"[Saved] {out_path}")

        print(f"[Checks] {checks}")
        return 0
    finally:
        ctrl.close()
        xm.close()


if __name__ == "__main__":
    raise SystemExit(main())
