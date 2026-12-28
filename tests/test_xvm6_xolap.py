#!/usr/bin/env python3
"""Verify and benchmark unified XL kernels (XVM v6 SuperPage, XOLAP, compensated dot, B243)."""
from __future__ import annotations

import ctypes
from decimal import Decimal, getcontext
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import xlc  # noqa: E402

XL_SOURCE = xlc.find_lib_dir() / "xvm6_xolap_kernels.xl"
XLC_PATH = REPO_ROOT / "xlc.py"


@pytest.fixture(scope="module")
def lib():
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("C compiler not available")
    td = Path(tempfile.mkdtemp(prefix="xl_xvm6_xolap_"))
    try:
        c_path = td / "xvm6_xolap_kernels.c"
        m_path = td / "xvm6_xolap_kernels.json"
        so_path = td / "libxvm6_xolap_kernels.so"
        subprocess.check_call(
            [sys.executable, str(XLC_PATH), str(XL_SOURCE), "-o", str(c_path), "--manifest", str(m_path)],
            stdout=subprocess.DEVNULL,
        )
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        names = {e["name"] for e in manifest}
        assert {
            "xvm6_superpage_skip_i32",
            "xolap_zone_prune_i32",
            "xeno_compensated_dot_f64",
            "xeno_b243_pack5_i32",
        }.issubset(names)
        subprocess.check_call(
            [cc, "-O3", "-shared", "-fPIC", "-ffp-contract=off", "-I", str(REPO_ROOT / "runtime"), str(c_path), "-o", str(so_path), "-lm"]
        )
        cdll = ctypes.CDLL(str(so_path))
        cdll.xl_xvm6_superpage_skip_i32.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        cdll.xl_xvm6_superpage_skip_i32.restype = ctypes.c_int32
        cdll.xl_xolap_zone_prune_i32.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        cdll.xl_xolap_zone_prune_i32.restype = ctypes.c_int32
        f64p = ctypes.POINTER(ctypes.c_double)
        cdll.xl_xeno_compensated_dot_f64.argtypes = [f64p, f64p]
        cdll.xl_xeno_compensated_dot_f64.restype = ctypes.c_double
        cdll.xl_xeno_b243_pack5_i32.argtypes = [ctypes.c_int32] * 5
        cdll.xl_xeno_b243_pack5_i32.restype = ctypes.c_int32
        yield cdll
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_superpage_and_zone_prune(lib):
    assert lib.xl_xvm6_superpage_skip_i32(0.5, 1.0, 0.8) == 1
    assert lib.xl_xvm6_superpage_skip_i32(0.9, 1.0, 0.8) == 0
    assert lib.xl_xvm6_superpage_skip_i32(0.8, 1.0, 0.8) == 0
    assert lib.xl_xolap_zone_prune_i32(0.0, 1.0, 2.0, 5.0) == 1
    assert lib.xl_xolap_zone_prune_i32(6.0, 9.0, 2.0, 5.0) == 1
    assert lib.xl_xolap_zone_prune_i32(1.0, 3.0, 2.0, 5.0) == 0


def test_b243_pack5_exhaustive(lib):
    seen = set()
    for t4 in (-1, 0, 1):
        for t3 in (-1, 0, 1):
            for t2 in (-1, 0, 1):
                for t1 in (-1, 0, 1):
                    for t0 in (-1, 0, 1):
                        v = lib.xl_xeno_b243_pack5_i32(t0, t1, t2, t3, t4)
                        assert 0 <= v <= 242
                        seen.add(v)
    assert len(seen) == 243
    assert lib.xl_xeno_b243_pack5_i32(2, 0, 0, 0, 0) == -1
    assert lib.xl_xeno_b243_pack5_i32(-2, 0, 0, 0, 0) == -1


def test_compensated_dot_exact_cancellation_and_bench(lib):
    getcontext().prec = 80
    # Extreme cancellation: +1e16, +1.0 (x62), -1e16 => exact sum is 62.0; naive f64 returns 0.0!
    a_vals = [1e8] + [1.0] * 62 + [-1e8]
    b_vals = [1e8] + [1.0] * 62 + [1e8]
    exact = float(sum(Decimal(str(x)) * Decimal(str(y)) for x, y in zip(a_vals, b_vals)))
    naive = 0.0
    for x, y in zip(a_vals, b_vals):
        naive += x * y
    arr_a = (ctypes.c_double * 64)(*a_vals)
    arr_b = (ctypes.c_double * 64)(*b_vals)
    got = lib.xl_xeno_compensated_dot_f64(arr_a, arr_b)
    assert exact == 62.0
    assert naive == 0.0  # negative control: naive float64 catastrophically cancels
    assert math.isclose(got, exact, abs_tol=1e-12), f"got={got} expected={exact}"

    iters = 20000
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = lib.xl_xeno_compensated_dot_f64(arr_a, arr_b)
    xl_us = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        acc = 0.0
        for x, y in zip(a_vals, b_vals):
            acc += x * y
    py_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"\n[bench] compensated_dot_f64: XL={xl_us:.3f} us vs py_naive={py_us:.3f} us ({py_us / max(1e-9, xl_us):.2f}x)")
