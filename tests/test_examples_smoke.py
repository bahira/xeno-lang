#!/usr/bin/env python3
"""Out-of-tree smoke tests covering 100% of examples/*.xl with zero repo writes."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"
BUILD_PY = EXAMPLES_DIR / "build.py"
XLC_PY = ROOT / "xlc.py"
RUNTIME_DIR = ROOT / "runtime"

RUN_EXAMPLES = (
    "hello",
    "tensor_demo",
    "autodiff_demo",
    "train_mlp",
    "train_spear_fast",
    "nn_quant_demo",
    "xeno_demo",
    "xpv4_demo",
    "spear_demo",
)

HARNESS_EXAMPLES = (
    "tiny_gpt.xl",
    "llama_tiny1m.xl",
    "llama_tiny1m_kv.xl",
    "certified_risk_scorer.xl",
    "proof_of_thought_wasm.xl",
    "proof_of_thought_v2_wasm.xl",
)


def _snapshot_build_dir() -> tuple[bool, set[str]]:
    bdir = ROOT / "build"
    if not bdir.exists():
        return False, set()
    return True, {str(p.relative_to(bdir)) for p in bdir.rglob("*")}


def _assert_build_dir_untouched(before: tuple[bool, set[str]]) -> None:
    existed, entries = before
    bdir = ROOT / "build"
    if not existed:
        assert not bdir.exists(), f"Unexpected writes into {bdir}"
    else:
        after = {str(p.relative_to(bdir)) for p in bdir.rglob("*")}
        assert after == entries, f"Unexpected changes inside {bdir}: {after ^ entries}"


def test_examples_inventory_complete() -> None:
    on_disk = {p.name for p in EXAMPLES_DIR.glob("*.xl")}
    covered = {f"{name}.xl" for name in RUN_EXAMPLES} | set(HARNESS_EXAMPLES)
    assert on_disk == covered, (
        f"examples/*.xl inventory mismatch: uncovered={sorted(on_disk - covered)}, "
        f"missing={sorted(covered - on_disk)}"
    )


@pytest.mark.parametrize("name", RUN_EXAMPLES)
def test_run_example_out_of_tree(name: str, tmp_path: Path) -> None:
    before = _snapshot_build_dir()
    out_dir = tmp_path / name
    r = subprocess.run(
        [sys.executable, str(BUILD_PY), name, "--out", str(out_dir)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert r.returncode == 0, f"{name} failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert r.stdout.strip(), f"{name} produced empty stdout"
    exe = out_dir / (f"{name}.exe" if os.name == "nt" else name)
    assert exe.is_file(), f"expected compiled binary at {exe}"
    if name == "nn_quant_demo":
        assert "nn_quant_demo:" in r.stdout
        assert "q4_ok=1" in r.stdout
    _assert_build_dir_untouched(before)


def test_tiny_gpt_infer_smoke() -> None:
    pytest.importorskip("numpy")
    before = _snapshot_build_dir()
    r = subprocess.run(
        [
            sys.executable,
            str(EXAMPLES_DIR / "tiny_gpt_infer.py"),
            "--prompt",
            "1,3,7",
            "--steps",
            "3",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert r.returncode == 0, f"tiny_gpt_infer.py failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert r.stdout.strip()
    _assert_build_dir_untouched(before)


@pytest.mark.parametrize(
    ("filename", "extra_args"),
    [
        ("llama_tiny1m.xl", []),
        ("llama_tiny1m_kv.xl", []),
        ("certified_risk_scorer.xl", ["--cert-json", str(EXAMPLES_DIR / "certified_risk_cert.json")]),
        ("proof_of_thought_wasm.xl", []),
        ("proof_of_thought_v2_wasm.xl", []),
    ],
)
def test_harness_example_compiles_cleanly(filename: str, extra_args: list[str], tmp_path: Path) -> None:
    before = _snapshot_build_dir()
    stem = Path(filename).stem
    c_path = tmp_path / f"{stem}.c"
    obj_path = tmp_path / f"{stem}.o"
    r = subprocess.run(
        [sys.executable, str(XLC_PY), str(EXAMPLES_DIR / filename), *extra_args, "-o", str(c_path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert r.returncode == 0, f"xlc failed for {filename}:\n{r.stdout}\n{r.stderr}"
    assert c_path.is_file()

    cc = shutil.which("gcc") or shutil.which("cc")
    if cc:
        rc = subprocess.run(
            [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-I", str(RUNTIME_DIR), "-c", str(c_path), "-o", str(obj_path)],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 0, f"C compile failed for {filename}:\n{rc.stderr}"
        assert obj_path.is_file()
    _assert_build_dir_untouched(before)
