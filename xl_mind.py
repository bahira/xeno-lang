# SPDX-License-Identifier: MIT
"""Thin CLI facade and public API re-export for XENO-MIND v3 (`xl-mind`)."""
from __future__ import annotations

from xlc_core.mind import (
    get_info,
    lie_so3_rollout,
    main,
    pot_verify_wasm,
    run_doctor,
    solve_qubo,
    tans11_compress,
    tans11_cycle_score,
    tans11_decompress,
)

__all__ = [
    "solve_qubo",
    "tans11_compress",
    "tans11_decompress",
    "tans11_cycle_score",
    "lie_so3_rollout",
    "pot_verify_wasm",
    "run_doctor",
    "get_info",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
