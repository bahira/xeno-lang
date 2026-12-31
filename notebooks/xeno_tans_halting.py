#!/usr/bin/env python3
"""tANS-11 Kolmogorov halting benchmark for XENO-MIND v2.

Compiles a thin ISO C99 ctypes wrapper around runtime/xl_tans11.h (GPR-only,
zero FPU/SIMD, no -mavx512*) into a temporary directory, verifies the emitted
machine code with objdump when available, and evaluates 5 trajectory classes
(64 trajectories each, K=16 steps, D=64 dims -> 64 uint8 bytes/step):

  1. active_multihop
  2. converged_fixedpoint
  3. sterile_2cycle
  4. sterile_3cycle
  5. divergent_noise

Compares L2-delta halting against tANS-11 order-0 raw prefix ratio, tANS-11
marginal byte gain (Delta_C), and tANS-11 lag-XOR residual (min p in {1,2,3}).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "runtime" / "xl_tans11.h"

WRAPPER_C = r"""
#include <stddef.h>
#include <stdint.h>
#include "runtime/xl_tans11.h"

size_t xl_tans11_abi_bound(size_t n) {
    return xl_tans11_bound(n);
}

int xl_tans11_abi_compress(
    const uint8_t *src,
    size_t len,
    uint8_t *out,
    size_t cap,
    size_t *out_len) {
    return xl_tans11_compress(src, len, out, cap, out_len);
}

int xl_tans11_abi_decompress(
    const uint8_t *in_data,
    size_t in_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len) {
    return xl_tans11_decompress(in_data, in_len, out, out_cap, out_len);
}

uint32_t xl_tans11_abi_bitlen32(uint32_t val) {
    return xl_tans11_bitlen32(val);
}
"""

FP_SIMD_RE = re.compile(
    r"\b(?:xmm|ymm|zmm|mm[0-7]|st\([0-7]\)|fld|fst|fadd|fsub|fmul|fdiv|"
    r"movss|movsd|movaps|movups|movdqu|movdqa|pxor|xorps|xorpd|vmov|vpxor|vxor)\b",
    re.IGNORECASE,
)


class Tans11Codec:
    """Thin ctypes handle around a freshly compiled GPR-only xl_tans11.h."""

    def __init__(self, extra_cflags: list[str] | None = None) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="xl_tans11_")
        self._closed = False
        try:
            src_path = Path(self._tmpdir) / "xl_tans11_wrap.c"
            self.lib_path = Path(self._tmpdir) / "libxl_tans11.so"
            src_path.write_text(WRAPPER_C, encoding="utf-8")

            cflags = [
                "gcc",
                "-O3",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-shared",
                "-fPIC",
            ]
            arch = platform.machine().lower()
            if arch in ("x86_64", "amd64"):
                cflags.extend(["-mno-sse", "-mno-mmx"])
            if extra_cflags:
                cflags.extend(extra_cflags)
            cflags.extend(["-I", str(REPO_ROOT), str(src_path), "-o", str(self.lib_path)])

            self.compile_cmd = " ".join(cflags)
            proc = subprocess.run(
                cflags,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"gcc failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            self.objdump_report = self._check_objdump()
            self._lib = ctypes.CDLL(str(self.lib_path))

            self._lib.xl_tans11_abi_bound.argtypes = [ctypes.c_size_t]
            self._lib.xl_tans11_abi_bound.restype = ctypes.c_size_t

            self._lib.xl_tans11_abi_bitlen32.argtypes = [ctypes.c_uint32]
            self._lib.xl_tans11_abi_bitlen32.restype = ctypes.c_uint32

            self._lib.xl_tans11_abi_compress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.xl_tans11_abi_compress.restype = ctypes.c_int

            self._lib.xl_tans11_abi_decompress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.xl_tans11_abi_decompress.restype = ctypes.c_int
        except Exception:
            self.close()
            raise

    def _check_objdump(self) -> dict[str, Any]:
        objdump = shutil.which("objdump")
        if objdump is None:
            return {"available": False, "gpr_only_verified": None, "hits": []}
        proc = subprocess.run(
            [objdump, "-d", str(self.lib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return {"available": False, "gpr_only_verified": None, "hits": []}
        hits: list[str] = []
        current_fn = ""
        for line in proc.stdout.splitlines():
            if line.endswith(">:"):
                current_fn = line
                continue
            if "xl_tans11_" in current_fn and FP_SIMD_RE.search(line):
                hits.append(f"{current_fn.strip()} :: {line.strip()}")
        return {
            "available": True,
            "gpr_only_verified": len(hits) == 0,
            "fp_or_simd_insn_count": len(hits),
            "sample_hits": hits[:10],
        }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self) -> "Tans11Codec":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def bound(self, n: int) -> int:
        return int(self._lib.xl_tans11_abi_bound(n))

    def bitlen32(self, v: int) -> int:
        return int(self._lib.xl_tans11_abi_bitlen32(v))

    def compress_raw(
        self,
        data: bytes,
        cap: int | None = None,
    ) -> tuple[int, bytes]:
        n = len(data)
        buf_cap = self.bound(n) if cap is None else cap
        out_buf = ctypes.create_string_buffer(max(buf_cap, 1))
        out_len = ctypes.c_size_t(0)
        src_ptr = ctypes.c_char_p(data) if n > 0 else None
        out_ptr = out_buf if buf_cap > 0 else ctypes.c_void_p(None)
        rc = int(
            self._lib.xl_tans11_abi_compress(
                src_ptr, n, out_ptr, buf_cap, ctypes.byref(out_len)
            )
        )
        return rc, out_buf.raw[: out_len.value] if rc == 0 else b""

    def compress(self, data: bytes) -> bytes:
        rc, out = self.compress_raw(data)
        if rc != 0:
            raise RuntimeError(f"xl_tans11_compress failed with rc={rc}")
        return out

    def decompress_raw(
        self,
        blob: bytes,
        out_cap: int,
    ) -> tuple[int, bytes]:
        out_buf = ctypes.create_string_buffer(max(out_cap, 1))
        out_len = ctypes.c_size_t(0)
        in_ptr = ctypes.c_char_p(blob) if len(blob) > 0 else None
        out_ptr = out_buf if out_cap > 0 else ctypes.c_void_p(None)
        rc = int(
            self._lib.xl_tans11_abi_decompress(
                in_ptr, len(blob), out_ptr, out_cap, ctypes.byref(out_len)
            )
        )
        return rc, out_buf.raw[: out_len.value] if rc == 0 else b""

    def decompress(self, blob: bytes, out_cap: int) -> bytes:
        rc, out = self.decompress_raw(blob, out_cap)
        if rc != 0:
            raise RuntimeError(f"xl_tans11_decompress failed with rc={rc}")
        return out


def generate_trajectories(
    n_per_class: int = 64,
    steps: int = 16,
    dim: int = 64,
    seed: int = 20261231,
) -> dict[str, np.ndarray]:
    """Generate 5 synthetic latent-thought trajectory classes of shape (N, K, D)."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}

    # 1. active_multihop: smooth evolving superposition with fresh orthogonal hops
    active = np.empty((n_per_class, steps, dim), dtype=np.float32)
    for i in range(n_per_class):
        h = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        active[i, 0] = h
        for k in range(1, steps):
            hop = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
            # Mix fresh hop so each step adds new irreducible entropy
            h = (0.55 * h + 0.85 * hop + 0.08 * np.sin(0.37 * k * np.arange(dim))).astype(
                np.float32
            )
            active[i, k] = h
    out["active_multihop"] = active

    # 2. converged_fixedpoint: evolves for k* in [3, 6], then repeats with |eps| <= 1e-3
    fixed = np.empty((n_per_class, steps, dim), dtype=np.float32)
    for i in range(n_per_class):
        k_star = int(rng.integers(3, 7))
        h = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        fixed[i, 0] = h
        for k in range(1, k_star + 1):
            hop = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
            h = (0.65 * h + 0.75 * hop).astype(np.float32)
            fixed[i, k] = h
        anchor = fixed[i, k_star].copy()
        for k in range(k_star + 1, steps):
            eps = rng.uniform(-1e-3, 1e-3, size=dim).astype(np.float32)
            fixed[i, k] = anchor + eps
    out["converged_fixedpoint"] = fixed

    # 3. sterile_2cycle: oscillates h_a <-> h_b after k* in [2, 5] with large L2 jump
    cyc2 = np.empty((n_per_class, steps, dim), dtype=np.float32)
    for i in range(n_per_class):
        k_star = int(rng.integers(2, 6))
        h = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        cyc2[i, 0] = h
        for k in range(1, k_star):
            h = (0.6 * h + 0.8 * rng.normal(0.0, 1.0, size=dim)).astype(np.float32)
            cyc2[i, k] = h
        h_a = rng.normal(0.0, 1.2, size=dim).astype(np.float32)
        delta_big = rng.normal(0.0, 1.8, size=dim).astype(np.float32)
        if float(np.linalg.norm(delta_big)) < 8.0:
            delta_big *= 8.0 / float(np.linalg.norm(delta_big))
        h_b = h_a + delta_big
        cyc2[i, k_star] = h_a
        for k in range(k_star + 1, steps):
            cyc2[i, k] = h_a if ((k - k_star) % 2 == 0) else h_b
    out["sterile_2cycle"] = cyc2

    # 4. sterile_3cycle: oscillates h_a -> h_b -> h_c -> h_a after k* in [2, 5]
    cyc3 = np.empty((n_per_class, steps, dim), dtype=np.float32)
    for i in range(n_per_class):
        k_star = int(rng.integers(2, 6))
        h = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
        cyc3[i, 0] = h
        for k in range(1, k_star):
            h = (0.6 * h + 0.8 * rng.normal(0.0, 1.0, size=dim)).astype(np.float32)
            cyc3[i, k] = h
        h_a = rng.normal(0.0, 1.2, size=dim).astype(np.float32)
        h_b = h_a + rng.normal(0.0, 1.8, size=dim).astype(np.float32)
        h_c = h_a + rng.normal(0.0, 1.8, size=dim).astype(np.float32)
        ring = (h_a, h_b, h_c)
        for k in range(k_star, steps):
            cyc3[i, k] = ring[(k - k_star) % 3]
    out["sterile_3cycle"] = cyc3

    # 5. divergent_noise: uncorrelated high-entropy Gaussian states
    out["divergent_noise"] = rng.normal(0.0, 1.5, size=(n_per_class, steps, dim)).astype(
        np.float32
    )
    return out


def quantize_trajectory_u8(traj: np.ndarray) -> np.ndarray:
    """Quantize a (K, D) float trajectory to uint8 using a single global scale."""
    max_abs = float(np.max(np.abs(traj)))
    if max_abs == 0.0:
        return np.full(traj.shape, 128, dtype=np.uint8)
    q = np.clip(np.round((traj / max_abs) * 127.0), -127.0, 127.0).astype(np.int16)
    return (q + 128).astype(np.uint8)


def auroc_lower_is_positive(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC where LOWER score predicts the positive class."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Empty class in AUROC computation")
    # Broadcast pairwise comparison: pos < neg scores 1.0, pos == neg scores 0.5
    diff = neg[None, :] - pos[:, None]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def run_benchmark(
    n_per_class: int = 64,
    steps: int = 16,
    dim: int = 64,
    seed: int = 20261231,
) -> dict[str, Any]:
    trajs = generate_trajectories(
        n_per_class=n_per_class,
        steps=steps,
        dim=dim,
        seed=seed,
    )
    class_order = [
        "active_multihop",
        "converged_fixedpoint",
        "sterile_2cycle",
        "sterile_3cycle",
        "divergent_noise",
    ]

    with Tans11Codec() as codec:
        metrics: dict[str, dict[str, list[float]]] = {
            name: {
                "l2_delta": [],
                "tans_raw_ratio": [],
                "tans_marginal_gain": [],
                "tans_lag_residual_bytes": [],
                "tans_lag_residual_ratio": [],
                "tans_unique_symbols": [],
            }
            for name in class_order
        }

        roundtrip_pass = 0
        roundtrip_total = 0
        compress_times_us: list[float] = []
        residual_times_us: list[float] = []
        sample_1k_bufs: list[bytes] = []

        for name in class_order:
            batch = trajs[name]
            for i in range(n_per_class):
                traj = batch[i]
                q = quantize_trajectory_u8(traj)
                full_bytes = q.tobytes()
                prev_bytes = q[: steps - 1].tobytes()

                l2_d = float(np.linalg.norm(traj[steps - 1] - traj[steps - 2]))

                t0 = time.perf_counter_ns()
                comp_full = codec.compress(full_bytes)
                t1 = time.perf_counter_ns()
                compress_times_us.append((t1 - t0) / 1000.0)
                if len(sample_1k_bufs) < 64:
                    sample_1k_bufs.append(full_bytes)

                comp_prev = codec.compress(prev_bytes)
                decomp_full = codec.decompress(comp_full, len(full_bytes))
                roundtrip_total += 1
                if decomp_full == full_bytes:
                    roundtrip_pass += 1

                raw_ratio = float(len(comp_full)) / float(len(full_bytes))
                delta_c = float(len(comp_full) - len(comp_prev))

                # Period-aware lag-XOR residual across p in {1, 2, 3}
                best_res_len = 1 << 30
                last_q = q[steps - 1]
                for p in (1, 2, 3):
                    res = np.bitwise_xor(last_q, q[steps - 1 - p]).tobytes()
                    rt0 = time.perf_counter_ns()
                    comp_res = codec.compress(res)
                    rt1 = time.perf_counter_ns()
                    residual_times_us.append((rt1 - rt0) / 1000.0)
                    if len(comp_res) < best_res_len:
                        best_res_len = len(comp_res)
                res_ratio = float(best_res_len) / float(dim)

                metrics[name]["l2_delta"].append(l2_d)
                metrics[name]["tans_raw_ratio"].append(raw_ratio)
                metrics[name]["tans_marginal_gain"].append(delta_c)
                metrics[name]["tans_lag_residual_bytes"].append(float(best_res_len))
                metrics[name]["tans_lag_residual_ratio"].append(res_ratio)
                metrics[name]["tans_unique_symbols"].append(float(len(np.unique(q))))

        # Dedicated microbenchmark on 1 KiB trajectories & 64 KiB random buffer
        rng_bench = np.random.default_rng(seed + 1)
        buf_64k = rng_bench.integers(0, 256, size=65536, dtype=np.uint8).tobytes()
        out_cap_1k = codec.bound(steps * dim)
        out_buf_1k = ctypes.create_string_buffer(out_cap_1k)
        out_len = ctypes.c_size_t(0)
        # Pre-warm
        for b in sample_1k_bufs[:16]:
            codec._lib.xl_tans11_abi_compress(
                ctypes.c_char_p(b), len(b), out_buf_1k, out_cap_1k, ctypes.byref(out_len)
            )
        timed_1k_us: list[float] = []
        for _ in range(5):
            for b in sample_1k_bufs:
                t0 = time.perf_counter_ns()
                rc = codec._lib.xl_tans11_abi_compress(
                    ctypes.c_char_p(b),
                    len(b),
                    out_buf_1k,
                    out_cap_1k,
                    ctypes.byref(out_len),
                )
                t1 = time.perf_counter_ns()
                if rc != 0:
                    raise RuntimeError(f"bench compress failed rc={rc}")
                timed_1k_us.append((t1 - t0) / 1000.0)

        out_cap_64k = codec.bound(len(buf_64k))
        out_buf_64k = ctypes.create_string_buffer(out_cap_64k)
        timed_64k_us: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter_ns()
            rc = codec._lib.xl_tans11_abi_compress(
                ctypes.c_char_p(buf_64k),
                len(buf_64k),
                out_buf_64k,
                out_cap_64k,
                ctypes.byref(out_len),
            )
            t1 = time.perf_counter_ns()
            if rc != 0:
                raise RuntimeError(f"bench 64k compress failed rc={rc}")
            timed_64k_us.append((t1 - t0) / 1000.0)

        # Verify 64 KiB round-trip too
        blob_64k = out_buf_64k.raw[: out_len.value]
        rc_64k, dec_64k = codec.decompress_raw(blob_64k, len(buf_64k))
        rt_64k_ok = rc_64k == 0 and dec_64k == buf_64k

        med_1k_us = float(np.median(timed_1k_us))
        med_64k_us = float(np.median(timed_64k_us))
        tput_64k_mbs = (len(buf_64k) / (1024.0 * 1024.0)) / (med_64k_us * 1e-6)

        metric_names = [
            "l2_delta",
            "tans_raw_ratio",
            "tans_marginal_gain",
            "tans_lag_residual_ratio",
        ]
        auroc_summary: dict[str, dict[str, float]] = {}
        for m in metric_names:
            cycles = metrics["sterile_2cycle"][m] + metrics["sterile_3cycle"][m]
            halted = (
                metrics["converged_fixedpoint"][m]
                + metrics["sterile_2cycle"][m]
                + metrics["sterile_3cycle"][m]
            )
            active_noise = metrics["active_multihop"][m] + metrics["divergent_noise"][m]
            auroc_summary[m] = {
                "cycles_vs_active_noise": round(
                    auroc_lower_is_positive(cycles, active_noise), 6
                ),
                "all_halted_vs_active_noise": round(
                    auroc_lower_is_positive(halted, active_noise), 6
                ),
                "cycles_vs_active": round(
                    auroc_lower_is_positive(cycles, metrics["active_multihop"][m]), 6
                ),
                "cycles_vs_noise": round(
                    auroc_lower_is_positive(cycles, metrics["divergent_noise"][m]), 6
                ),
                "fixedpoint_vs_active_noise": round(
                    auroc_lower_is_positive(
                        metrics["converged_fixedpoint"][m], active_noise
                    ),
                    6,
                ),
            }

        per_class = {
            name: {k: summarize(v) for k, v in metrics[name].items()}
            for name in class_order
        }

        return {
            "header": str(HEADER_PATH),
            "compile_cmd": codec.compile_cmd,
            "platform": {
                "machine": platform.machine(),
                "system": platform.system(),
            },
            "objdump_gpr_check": codec.objdump_report,
            "config": {
                "n_per_class": n_per_class,
                "total_trajectories": n_per_class * len(class_order),
                "steps": steps,
                "dim": dim,
                "bytes_per_step": dim,
                "bytes_per_trajectory": steps * dim,
                "seed": seed,
            },
            "roundtrip": {
                "passed": roundtrip_pass,
                "total": roundtrip_total,
                "lossless_100pct": roundtrip_pass == roundtrip_total,
                "random_64k_ok": rt_64k_ok,
            },
            "performance": {
                "compress_1k_median_us": round(med_1k_us, 3),
                "compress_1k_p90_us": round(float(np.percentile(timed_1k_us, 90)), 3),
                "compress_1k_inline_median_us": round(
                    float(np.median(compress_times_us)), 3
                ),
                "compress_64b_residual_median_us": round(
                    float(np.median(residual_times_us)), 3
                ),
                "compress_64k_median_us": round(med_64k_us, 3),
                "compress_64k_mbs": round(tput_64k_mbs, 2),
            },
            "per_class": per_class,
            "auroc_lower_is_positive": auroc_summary,
            "notes": [
                "tans_raw_ratio uses order-0 byte frequencies plus XT11 header (8 + 2 + 3*ns + 48 bytes).",
                "tans_lag_residual_ratio takes min_{p=1..3} len(tans11(q_{K-1} ^ q_{K-1-p})) / D.",
                "AUROC treats lower score as positive (halted / sterile cycle).",
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="tANS-11 Kolmogorov halting benchmark")
    parser.add_argument("--json", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--n-per-class", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    result = run_benchmark(
        n_per_class=args.n_per_class,
        steps=args.steps,
        dim=args.dim,
        seed=args.seed,
    )
    payload = json.dumps(result, indent=2)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
