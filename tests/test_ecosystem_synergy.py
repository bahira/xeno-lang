"""Pytest check for cross-ecosystem XL synergy kernels (C99 parity + CUDA/WGSL codegen)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from bench_ecosystem_synergy import run_benchmark


def test_ecosystem_synergy_c99_and_gpu():
    rep = run_benchmark()
    assert rep["c99"]["ok"] == 1
    assert rep["gpu_codegen"]["ok"] is True
    assert rep["gpu_codegen"]["cuda_bytes"] > 100
    assert rep["gpu_codegen"]["wgsl_bytes"] > 100
