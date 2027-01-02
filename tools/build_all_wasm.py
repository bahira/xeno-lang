#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unified CLI to build or check all 5 freestanding 0-import WASM32 SIMD128 modules (M025):
  - xeno_qubo_bnb.wasm
  - xeno_se3_planner.wasm
  - xeno_tans11.wasm
  - xeno_lie_so3.wasm
  - xeno_freivalds.wasm

Pass `--out-dir` to target an alternate directory (default: docs/assets).
Pass `--check` to rebuild all 5 modules into a temporary directory and verify
byte-identical output against `--out-dir`.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_extra_wasm  # noqa: E402
import build_freivalds_wasm  # noqa: E402
import build_qubo_wasm  # noqa: E402
import build_se3_wasm  # noqa: E402

ALL_WASM_NAMES = (
    "xeno_qubo_bnb.wasm",
    "xeno_se3_planner.wasm",
    "xeno_tans11.wasm",
    "xeno_lie_so3.wasm",
    "xeno_freivalds.wasm",
)


def build_all_wasm(out_dir: Path) -> dict[str, dict[str, object]]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, object]] = {}

    results["xeno_qubo_bnb"] = build_qubo_wasm.build_qubo_wasm(out_dir / "xeno_qubo_bnb.wasm")
    results["xeno_se3_planner"] = build_se3_wasm.build_se3_wasm(out_dir / "xeno_se3_planner.wasm")
    extra = build_extra_wasm.build_all(out_dir)
    results.update(extra)
    results["xeno_freivalds"] = build_freivalds_wasm.build_freivalds_wasm(
        out_dir / "xeno_freivalds.wasm"
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or check all 5 freestanding 0-import Xeno-lang WASM32 SIMD128 modules"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Output directory (default: docs/assets)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild all 5 modules in a temp directory and verify byte-identical output in --out-dir",
    )
    args = parser.parse_args(argv)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="xl_all_wasm_check_") as tmp:
            tmp_dir = Path(tmp)
            results = build_all_wasm(tmp_dir)
            mismatches: list[str] = []
            for name, info in results.items():
                filename = f"{name}.wasm"
                expected_path = args.out_dir.resolve() / filename
                rebuilt_bytes = (tmp_dir / filename).read_bytes()
                if not expected_path.is_file():
                    mismatches.append(f"missing: {expected_path}")
                elif expected_path.read_bytes() != rebuilt_bytes:
                    mismatches.append(
                        f"mismatch: {expected_path} "
                        f"(existing={expected_path.stat().st_size} B, rebuilt={len(rebuilt_bytes)} B)"
                    )
                else:
                    print(
                        f"ok {filename}: {info['bytes']} bytes, "
                        f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
                        f"exports={info['exports']}"
                    )
            if mismatches:
                for msg in mismatches:
                    print(f"ERROR: {msg}", file=sys.stderr)
                return 1
        return 0

    results = build_all_wasm(args.out_dir)
    for name, info in results.items():
        print(
            f"built {args.out_dir.resolve() / (name + '.wasm')}: {info['bytes']} bytes, "
            f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
            f"exports={info['exports']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
