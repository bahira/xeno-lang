#!/usr/bin/env python3
"""Benchmark & audit receipt generator for examples/certified_risk_scorer.xl.

Zero external dependencies (pure Python stdlib + xlc + xlc_gpu + gcc).
Demonstrates:
  1. Cryptographic @certified("tanh") polynomial verification (1-bit tamper rejected)
  2. Deterministic 1,024-row x 16-feature risk scoring parity vs Python/libm tanh
  3. Exact @kulisch compensated portfolio PnL recovery on catastrophic cancellation
  4. Multi-target emission (C99, CUDA, WGSL, and freestanding WASM32 source/binary)
  5. Reproducible Pure Python vs XL C99 latency & throughput benchmark
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
from xlc_core.certs import load_and_verify_cert  # noqa: E402

N_APPS = 1024
N_FEATS = 16
N_LEGS = 128

XL_SRC = ROOT / "examples" / "certified_risk_scorer.xl"
CERT_PATH = ROOT / "examples" / "certified_risk_cert.json"
RECEIPT_PATH = ROOT / "docs" / "receipts" / "certified_risk_bench.json"


from fractions import Fraction

_PI_LO = Fraction(31415926535897932384626433832795, 10**31)


def _bernoulli_even(max_k: int) -> list[Fraction]:
    """Exact Bernoulli numbers B_0, B_2, ..., B_{2*max_k} via Akiyama-Tanigawa."""
    m = 2 * max_k
    a = [Fraction(0)] * (m + 1)
    b = [Fraction(0)] * (m + 1)
    for i in range(m + 1):
        a[i] = Fraction(1, i + 1)
        for j in range(i, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        b[i] = a[0]
    return [b[2 * k] for k in range(max_k + 1)]


def _tanh_series(rmax: Fraction, n: int = 32) -> tuple[list[Fraction], Fraction]:
    """Exact power series coefficients and tail bound |R(x)| <= tail for |x| <= rmax < pi/2."""
    if rmax < 0 or 2 * rmax >= _PI_LO:
        raise ValueError(f"_tanh_series requires 0 <= rmax < pi/2, got {float(rmax):.4g}")
    m = max(1, (n + 1) // 2)
    b_even = _bernoulli_even(m)
    coeffs = [Fraction(0)] * (2 * m)
    for k in range(1, m + 1):
        p2 = 4**k
        coeffs[2 * k - 1] = Fraction(p2 * (p2 - 1), math.factorial(2 * k)) * b_even[k]
    rho = (Fraction(2) * rmax) / _PI_LO
    rho2 = rho * rho
    tail = (
        Fraction(4, 3)
        * (rmax ** (2 * m + 1))
        * ((Fraction(2) / _PI_LO) ** (2 * m))
        / (Fraction(1) - rho2)
    )
    return coeffs, tail


def _shifted_power_coeffs(coeffs: list[Fraction], u: Fraction, h: Fraction) -> list[Fraction]:
    """Exact coefficients r_k of t -> q(u + h * t) on t in [0, 1]."""
    d = len(coeffs) - 1
    r = [Fraction(0)] * (d + 1)
    for j, cj in enumerate(coeffs):
        if cj == 0:
            continue
        for k in range(j + 1):
            r[k] += cj * math.comb(j, k) * (u ** (j - k)) * (h**k)
    return r


def _bernstein_coeffs(coeffs: list[Fraction], degree_n: int) -> list[Fraction]:
    """Exact Bernstein control points of degree N >= deg(coeffs)."""
    d = len(coeffs) - 1
    assert degree_n >= d
    out: list[Fraction] = []
    for i in range(degree_n + 1):
        s = Fraction(0)
        for k in range(min(i, d) + 1):
            if coeffs[k]:
                s += coeffs[k] * Fraction(math.comb(i, k), math.comb(degree_n, k))
        out.append(s)
    return out


def _bernstein_hull(
    coeffs: list[Fraction], rem_lo: Fraction, rem_hi: Fraction, u: Fraction, v: Fraction, nextra: int = 12
) -> tuple[Fraction, Fraction]:
    trimmed = [Fraction(c) for c in coeffs]
    while trimmed and trimmed[-1] == 0:
        trimmed.pop()
    if not trimmed:
        return rem_lo, rem_hi
    r = _shifted_power_coeffs(trimmed, u, v - u)
    b = _bernstein_coeffs(r, len(r) - 1 + nextra)
    return min(b) + rem_lo, max(b) + rem_hi


def _tanh_terms_for(rmax: Fraction, target: Fraction = Fraction(1, 10**6)) -> int:
    rho = (Fraction(2) * rmax) / _PI_LO
    if rho == 0:
        return 8
    rho2 = rho * rho
    m = 8
    # (4/3) * rmax^(2m+1) * (2/pi)^(2m) / (1 - rho^2) <= target
    cur = Fraction(4, 3) * rmax * (rho2**m) / (Fraction(1) - rho2)
    while cur > target and m < 220:
        m += 8
        cur = Fraction(4, 3) * rmax * (rho2**m) / (Fraction(1) - rho2)
    return 2 * m


def certify_tanh_bernstein(
    poly: list[float], a: float, b: float, nsub: int = 32, nextra: int = 12
) -> Fraction:
    """Rigorous exact-rational upper bound on max_{x in [a, b]} |tanh(x) - poly(x)|."""
    poly_f = [Fraction(c) for c in poly]
    a_f, b_f = Fraction(a), Fraction(b)
    step = (b_f - a_f) / nsub
    worst = Fraction(0)
    series_cache: dict[tuple[Fraction, int], tuple[list[Fraction], Fraction]] = {}
    for i in range(nsub):
        u, v = a_f + i * step, a_f + (i + 1) * step
        rmax = max(abs(u), abs(v))
        n = _tanh_terms_for(rmax)
        key = (rmax, n)
        if key not in series_cache:
            series_cache[key] = _tanh_series(rmax, n=n)
        scoeffs, tail = series_cache[key]
        d = max(len(scoeffs), len(poly_f))
        diff = [
            (scoeffs[k] if k < len(scoeffs) else Fraction(0))
            - (poly_f[k] if k < len(poly_f) else Fraction(0))
            for k in range(d)
        ]
        lo, hi = _bernstein_hull(diff, -tail, tail, u, v, nextra=nextra)
        worst = max(worst, abs(lo), abs(hi))
    return worst


def _chebyshev_poly_tanh(lo: float = -1.5, hi: float = 1.5, degree: int = 15) -> list[float]:
    """Build ascending monomial coefficients c0..c_deg via Chebyshev interpolation on [lo, hi]."""
    n_nodes = degree + 1
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    xs_u = [math.cos(math.pi * (2 * k + 1) / (2 * n_nodes)) for k in range(n_nodes)]
    ys = [math.tanh(mid + half * u) for u in xs_u]

    a = []
    for j in range(n_nodes):
        s = 0.0
        for k in range(n_nodes):
            s += ys[k] * math.cos(math.pi * j * (2 * k + 1) / (2 * n_nodes))
        coeff = (2.0 / n_nodes) * s
        if j == 0:
            coeff *= 0.5
        a.append(coeff)

    if mid != 0.0:
        raise ValueError("symmetric domain centered at 0 expected")
    t_prev = [1.0]
    t_curr = [0.0, 1.0]
    poly_u = [0.0] * n_nodes
    for j in range(n_nodes):
        if j == 0:
            basis = t_prev
        elif j == 1:
            basis = t_curr
        else:
            basis = [0.0] * (j + 1)
            for p, c in enumerate(t_curr):
                basis[p + 1] += 2.0 * c
            for p, c in enumerate(t_prev):
                basis[p] -= c
            t_prev, t_curr = t_curr, basis
        for p, c in enumerate(basis):
            poly_u[p] += a[j] * c

    poly_x = [poly_u[p] / (half ** p) for p in range(n_nodes)]
    for p in range(0, n_nodes, 2):
        poly_x[p] = 0.0
    return poly_x


def _horner_eval(poly: list[float], x: float) -> float:
    acc = 0.0
    for c in reversed(poly):
        acc = acc * x + c
    return acc


def _ceil_fraction(f: Fraction, denom: int = 10**12) -> Fraction:
    if f <= 0:
        return Fraction(0)
    num = (f.numerator * denom + f.denominator - 1) // f.denominator
    return Fraction(num, denom)


def build_cert_payload(lo: float = -1.5, hi: float = 1.5, degree: int = 15) -> dict:
    """Create canonical kernelforge.bernstein_cert/1.0 payload certified via exact Fraction Bernstein hull."""
    poly_f64 = _chebyshev_poly_tanh(lo=lo, hi=hi, degree=degree)
    raw_bound = certify_tanh_bernstein(poly_f64, lo, hi, nsub=32, nextra=12)
    bound = _ceil_fraction(raw_bound, 10**12)
    bound_f64 = math.nextafter(math.nextafter(float(bound), math.inf), math.inf) if bound > 0 else 0.0
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": "tanh",
        "domain": [float(lo), float(hi)],
        "degree": degree,
        "poly_f64": poly_f64,
        "sup_bound": bound_f64,
        "exact_bound": str(bound),
    }
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = sha
    return payload


def _make_inputs(seed: int = 20261226):
    rng = random.Random(seed)
    features = [rng.uniform(-0.85, 0.85) for _ in range(N_APPS * N_FEATS)]
    weights = [rng.uniform(-0.6, 0.6) for _ in range(N_FEATS)]
    bias = [0.05]
    # Catastrophic cancellation test: +1e16 + 126 * 1.0 - 1e16 == 126.0 exactly (naive f64 -> 0.0)
    positions = [1e16] + [1.0] * (N_LEGS - 2) + [-1e16]
    deltas = [1.0] * N_LEGS
    return features, weights, bias, positions, deltas


def _score_python_ref(
    features: list[float],
    weights: list[float],
    bias: float,
    poly: list[float] | None = None,
) -> tuple[list[float], list[int]]:
    probs = [0.0] * N_APPS
    decs = [0] * N_APPS
    for row in range(N_APPS):
        base = row * N_FEATS
        acc = bias
        for f in range(N_FEATS):
            acc += features[base + f] * weights[f]
        if acc < -1.5:
            z = -1.5
        elif acc > 1.5:
            z = 1.5
        else:
            z = acc
        if poly is None:
            t = math.tanh(z)
        else:
            t = _horner_eval(poly, z)
        p = 0.5 * (1.0 + t)
        probs[row] = p
        if p < 0.35:
            decs[row] = 0
        elif p < 0.65:
            decs[row] = 1
        else:
            decs[row] = 2
    return probs, decs


def _verify_tamper_rejection(cert: dict, tdir: Path) -> bool:
    bad = dict(cert)
    last = bad["sha256"][-1]
    bad["sha256"] = bad["sha256"][:-1] + ("0" if last != "0" else "1")
    bad_path = tdir / "tampered_cert.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "xlc.py"),
            str(XL_SRC),
            "--cert-json",
            str(bad_path),
            "-o",
            str(tdir / "tampered.c"),
        ],
        capture_output=True,
        text=True,
    )
    return proc.returncode != 0 and "SHA-256 mismatch" in (proc.stderr + proc.stdout)


def _check_multi_targets(cert_path: Path, tdir: Path) -> dict:
    cuda_out = tdir / "risk.cu"
    wgsl_out = tdir / "risk.wgsl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "xlc_gpu.py"),
            str(XL_SRC),
            "--target",
            "cuda",
            "--cert-json",
            str(cert_path),
            "-o",
            str(cuda_out),
        ],
        check=True,
    )
    # WGSL has no f64 storage type, so emit WGSL for the f32 @certified risk scorer kernel
    src_text = XL_SRC.read_text(encoding="utf-8")
    wgsl_xl = tdir / "risk_score_only.xl"
    wgsl_src = src_text.split("@kulisch", 1)[0]
    wgsl_xl.write_text(wgsl_src, encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "xlc_gpu.py"),
            str(wgsl_xl),
            "--target",
            "wgsl",
            "--cert-json",
            str(cert_path),
            "-o",
            str(wgsl_out),
        ],
        check=True,
    )
    cuda_txt = cuda_out.read_text(encoding="utf-8")
    wgsl_txt = wgsl_out.read_text(encoding="utf-8")

    # Check freestanding WASM32 C source generation (link binary only when wasm-ld is present)
    cert_verified = load_and_verify_cert(cert_path)
    wasm_c, _wasm_manifest = xlc.compile_wasm_source(
        src_text, certs=[cert_verified], require_certs=True
    )

    wasm_bin_checked = False
    wasm_bin_bytes = None
    wasm_bin_imports = None
    wasm_ok, _wasm_detail = xlc.has_wasm_toolchain()
    if wasm_ok:
        wasm_out = tdir / "risk.wasm"
        info = xlc.compile_wasm_binary(
            src_text, str(wasm_out), certs=[cert_verified], require_certs=True
        )
        wasm_bin_checked = True
        wasm_bin_bytes = info["bytes"]
        wasm_bin_imports = info["imports"]

    return {
        "cuda_ok": "XL_CERT_TANH_SHA256" in cuda_txt and "xl_cert_eval_tanh" in cuda_txt,
        "wgsl_ok": "XL_CERT_TANH_SHA256" in wgsl_txt and "xl_cert_eval_tanh" in wgsl_txt,
        "wgsl_scope": "score_batch_certified (f32; WGSL has no f64)",
        "wasm_c_ok": "XL_CERT_TANH_SHA256" in wasm_c and "xl_cert_eval_tanh" in wasm_c,
        "wasm_bin_checked": wasm_bin_checked,
        "wasm_bin_bytes": wasm_bin_bytes,
        "wasm_bin_imports": wasm_bin_imports,
    }


def run_benchmark(
    cert_path: Path = CERT_PATH,
    rounds: int = 5,
    xl_iters: int = 200,
    py_iters: int = 20,
) -> dict:
    cert = load_and_verify_cert(cert_path)
    poly = cert["poly_f64"]
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("gcc/cc not found on PATH")

    features, weights, bias, positions, deltas = _make_inputs()

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        c_out = tdir / "risk.c"
        so_out = tdir / "librisk.so"
        man_out = tdir / "risk_manifest.json"

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "xlc.py"),
                str(XL_SRC),
                "--cert-json",
                str(cert_path),
                "--manifest",
                str(man_out),
                "-o",
                str(c_out),
            ],
            check=True,
        )
        c_txt = c_out.read_text(encoding="utf-8")
        if cert["sha256"] not in c_txt:
            raise RuntimeError("emitted C99 missing certified SHA-256 macro")

        c_flags = xlc.default_c_flags(fast_math=False)
        subprocess.run(
            [
                cc,
                *c_flags,
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{ROOT / 'runtime'}",
                str(c_out),
                "-lm",
                "-o",
                str(so_out),
            ],
            check=True,
        )

        tamper_rejected = _verify_tamper_rejection(cert, tdir)
        targets = _check_multi_targets(cert_path, tdir)

        lib = ctypes.CDLL(str(so_out))
        lib.xl_score_batch_certified.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.xl_score_batch_certified.restype = None
        lib.xl_portfolio_pnl_kulisch.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.xl_portfolio_pnl_kulisch.restype = None

        c_feat = (ctypes.c_float * len(features))(*features)
        c_w = (ctypes.c_float * len(weights))(*weights)
        c_b = (ctypes.c_float * 1)(bias[0])
        c_probs = (ctypes.c_float * N_APPS)()
        c_decs = (ctypes.c_int32 * N_APPS)()

        c_pos = (ctypes.c_double * N_LEGS)(*positions)
        c_del = (ctypes.c_double * N_LEGS)(*deltas)
        c_pnl = (ctypes.c_double * 1)()

        # Parity check: risk scorer
        lib.xl_score_batch_certified(c_feat, c_w, c_b, c_probs, c_decs)
        probs_horner, decs_horner = _score_python_ref(features, weights, bias[0], poly=poly)
        probs_libm, decs_libm = _score_python_ref(features, weights, bias[0], poly=None)

        max_diff_horner = max(abs(float(c_probs[i]) - probs_horner[i]) for i in range(N_APPS))
        max_diff_libm = max(abs(float(c_probs[i]) - probs_libm[i]) for i in range(N_APPS))
        dec_match_horner = sum(1 for i in range(N_APPS) if int(c_decs[i]) == decs_horner[i])
        dec_match_libm = sum(1 for i in range(N_APPS) if int(c_decs[i]) == decs_libm[i])

        # Parity check: Kulisch portfolio PnL vs naive IEEE-754 left-to-right float64 accumulation
        # (Python 3.12's built-in sum() uses Neumaier compensation, whereas naive C/JS/Python loops cancel)
        lib.xl_portfolio_pnl_kulisch(c_pos, c_del, c_pnl)
        naive_pnl = 0.0
        for p, d in zip(positions, deltas):
            naive_pnl += p * d
        exact_pnl = 126.0
        xl_pnl = float(c_pnl[0])

        # Warmup
        for _ in range(10):
            lib.xl_score_batch_certified(c_feat, c_w, c_b, c_probs, c_decs)
        _score_python_ref(features, weights, bias[0], poly=poly)

        # Timing (median over rounds)
        xl_us_samples: list[float] = []
        py_us_samples: list[float] = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for _ in range(xl_iters):
                lib.xl_score_batch_certified(c_feat, c_w, c_b, c_probs, c_decs)
            t1 = time.perf_counter()
            xl_us_samples.append(((t1 - t0) * 1e6) / xl_iters)

            t2 = time.perf_counter()
            for _ in range(py_iters):
                _score_python_ref(features, weights, bias[0], poly=poly)
            t3 = time.perf_counter()
            py_us_samples.append(((t3 - t2) * 1e6) / py_iters)

        xl_med_us = statistics.median(xl_us_samples)
        py_med_us = statistics.median(py_us_samples)
        speedup = py_med_us / xl_med_us
        xl_rows_per_s = int(round(N_APPS / (xl_med_us * 1e-6)))

        # Compile pure-C99 flag info
        status = (
            tamper_rejected
            and dec_match_horner == N_APPS
            and dec_match_libm == N_APPS
            and max_diff_horner < 1e-5
            and max_diff_libm < cert["sup_bound"] + 1e-5
            and abs(xl_pnl - exact_pnl) == 0.0
            and abs(naive_pnl - exact_pnl) == 126.0
            and targets["cuda_ok"]
            and targets["wgsl_ok"]
            and targets["wasm_c_ok"]
        )

        receipt = {
            "suite": "certified-risk-scorer-demo",
            "status": "PASS" if status else "FAIL",
            "environment": {
                "os": platform.system(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "cc": Path(cc).name,
                "c_flags": c_flags + ["-Wall", "-Wextra", "-Werror"],
            },
            "certificate": {
                "schema": cert["schema"],
                "name": cert["name"],
                "domain": cert["domain"],
                "degree": cert["degree"],
                "sup_bound": cert["sup_bound"],
                "sha256": cert["sha256"],
                "tamper_1bit_rejected": tamper_rejected,
            },
            "parity": {
                "batch_rows": N_APPS,
                "features_per_row": N_FEATS,
                "max_abs_diff_vs_horner": float(f"{max_diff_horner:.3e}"),
                "max_abs_diff_vs_libm_tanh": float(f"{max_diff_libm:.3e}"),
                "decisions_match_horner": f"{dec_match_horner}/{N_APPS}",
                "decisions_match_libm": f"{dec_match_libm}/{N_APPS}",
            },
            "kulisch_pnl": {
                "legs": N_LEGS,
                "exact_expected": exact_pnl,
                "naive_float64_result": naive_pnl,
                "naive_abs_error": abs(naive_pnl - exact_pnl),
                "xl_kulisch_result": xl_pnl,
                "xl_abs_error": abs(xl_pnl - exact_pnl),
            },
            "benchmark": {
                "rounds": rounds,
                "xl_iters_per_round": xl_iters,
                "py_iters_per_round": py_iters,
                "python_median_us": round(py_med_us, 2),
                "xl_c99_median_us": round(xl_med_us, 2),
                "speedup_vs_python": round(speedup, 1),
                "xl_throughput_rows_per_s": xl_rows_per_s,
            },
            "multi_target": targets,
            "xl_manifest_sha256": hashlib.sha256(man_out.read_bytes()).hexdigest(),
        }
        from xlc_core.facts import sign_facts_receipt

        return sign_facts_receipt(receipt)


def main() -> int:
    ap = argparse.ArgumentParser(description="Certified Risk Scorer XL benchmark & receipt")
    ap.add_argument("--write-cert", action="store_true", help="Regenerate examples/certified_risk_cert.json")
    ap.add_argument("--write-receipt", action="store_true", help="Write docs/receipts/certified_risk_bench.json")
    args = ap.parse_args()

    if args.write_cert or not CERT_PATH.exists():
        payload = build_cert_payload()
        CERT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    receipt = run_benchmark(cert_path=CERT_PATH)
    txt = json.dumps(receipt, indent=2) + "\n"
    if args.write_receipt:
        RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT_PATH.write_text(txt, encoding="utf-8")
    print(txt, end="")
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
