# SPDX-License-Identifier: MIT
"""Static and live verification tests for Lean 4 proofs in proofs/XenoMind.lean."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PROOF_FILE = REPO_ROOT / "proofs" / "XenoMind.lean"
TOOLCHAIN_FILE = REPO_ROOT / "proofs" / "lean-toolchain"

REQUIRED_THEOREMS = (
    "cauchy_schwarz_list",
    "certstop_pair_invariance",
    "certstop_global_invariance",
    "IsSpin",
    "bnb_prune_sound",
    "decomp_add_opt",
    "lns_cond_field_delta",
    "dot3_right_cross3",
    "dot3_left_cross3",
    "lagrange3_identity",
    "bac_cab",
    "rodrigues3_norm_preserved",
    "rodrigues3_inverse",
    "revnet_exact_inverse",
    "freivalds_matvec_complete",
    "freivalds_matvec_complete_m61",
    "IsOrthogonal3",
    "mul3_assoc",
    "mul3_id_left",
    "mul3_id_right",
    "transpose3_transpose3",
    "transpose3_mul3",
    "ortho3_id",
    "ortho3_transpose",
    "ortho3_mul",
    "apply3_id",
    "apply3_mul",
    "apply3_sub",
    "ortho3_preserves_dot3",
    "ortho3_preserves_normSq3",
    "se3_compose_assoc",
    "se3_id_left",
    "se3_id_right",
    "se3_inv_left",
    "se3_inv_right",
    "se3_rel_pose_self",
    "se3_compose_preserves_ortho",
    "se3_act_compose",
    "se3_act_preserves_dist_sq",
    "boxTermMax",
    "boxDotUpper",
    "InBox",
    "box_term_admissible",
    "box_dot_upper_admissible",
    "xpv4_aabb_prune_sound",
    "xpv4_margin_prune_sound",
    "box_dot_singleton_eq",
    "fwht2",
    "fwht4",
    "dot2",
    "dot4",
    "normSq2",
    "normSq4",
    "fwht2_involution",
    "fwht4_involution",
    "fwht2_dot_scaled",
    "fwht4_dot_scaled",
    "fwht2_norm_sq",
    "fwht4_norm_sq",
    "fwht4_linearity_add",
    "fwht4_linearity_scale",
    "slackWeightsFuel",
    "slackWeights",
    "listSum",
    "canRepresent",
    "pow2Weights",
    "slack_weights_sum_eq",
    "canRepresent_le_listSum",
    "slack_weights_bounded",
    "canRepresent_append",
    "binary_prefix_complete",
    "slack_weights_complete",
    "tropAdd",
    "tropMul",
    "tropical_add_comm",
    "tropical_add_assoc",
    "tropical_add_idem",
    "tropical_mul_assoc",
    "tropical_mul_comm",
    "tropical_left_distrib",
    "tropical_right_distrib",
    "tropical_triangle_monotone",
    "Mat2.mul",
    "Mat2.det",
    "driftShear",
    "kickShear",
    "verletStep",
    "mat2Compose",
    "mat2_det_mul",
    "driftShear_det_one",
    "kickShear_det_one",
    "verlet_step_det_one",
    "symplectic_composition_det_one",
    "M61",
    "M61_pos",
    "mod61Reduce",
    "mod61Reduce_lt",
    "mod61Reduce_mod_eq",
    "mod61Reduce_eq_mod",
    "pickBest",
    "pickBest_comm",
    "pickBest_assoc",
    "pickBest_idem",
    "pickBest_score_ge_left",
    "pickBest_score_ge_right",
    "fold_pickBest_perm_invariant",
    "sumSq",
    "sumSq_append",
    "fwhtPow2",
    "fwhtPow2_length",
    "fwhtPow2_energy_scale",
    "fwht64_energy_scale",
    "minOver",
    "minOver_le",
    "partCost",
    "isNonDecreasing",
    "ValidPartition",
    "dpOpt",
    "anchorkv_dp_le_partition",
    "anchorkv_dp_monotone_k",
)

FORBIDDEN_KEYWORDS = re.compile(r"\b(sorry|axiom|admit|unsafe|implemented_by|extern)\b")


def _find_lean() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    elan_lean = pathlib.Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.is_file() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    return None


def test_lean_toolchain_pinned() -> None:
    assert TOOLCHAIN_FILE.is_file(), "proofs/lean-toolchain is missing"
    content = TOOLCHAIN_FILE.read_text(encoding="utf-8").strip()
    assert content == "leanprover/lean4:v4.16.0"


def test_xenomind_zero_sorry_zero_axiom() -> None:
    assert PROOF_FILE.is_file(), "proofs/XenoMind.lean is missing"
    text = PROOF_FILE.read_text(encoding="utf-8")
    matches = [
        (lineno, line)
        for lineno, line in enumerate(text.splitlines(), start=1)
        if FORBIDDEN_KEYWORDS.search(line)
    ]
    assert not matches, f"Forbidden Lean keywords found: {matches}"


def test_xenomind_pure_lean_core_no_mathlib() -> None:
    text = PROOF_FILE.read_text(encoding="utf-8")
    imports = [
        line.strip()
        for line in text.splitlines()
        if re.match(r"^\s*import\s+", line)
    ]
    assert not imports, f"Expected zero imports (pure Lean 4 core), got: {imports}"


def test_xenomind_required_theorems_present() -> None:
    text = PROOF_FILE.read_text(encoding="utf-8")
    missing = [
        name
        for name in REQUIRED_THEOREMS
        if not re.search(rf"\b(theorem|def|lemma)\s+{re.escape(name)}\b", text)
    ]
    assert not missing, f"Missing required Lean declarations: {missing}"


def test_xenomind_typechecks_with_lean() -> None:
    lean_bin = _find_lean()
    if lean_bin is None:
        pytest.skip("lean executable not found in PATH or ~/.elan/bin/lean")
    proc = subprocess.run(
        [lean_bin, str(PROOF_FILE)],
        cwd=PROOF_FILE.parent,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"lean failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "", f"Unexpected Lean stdout/warnings:\n{proc.stdout}"
    assert proc.stderr.strip() == "", f"Unexpected Lean stderr/warnings:\n{proc.stderr}"
