# SPDX-License-Identifier: MIT
"""Tests for runtime/xl_se3_planner.h, notebooks/xeno_se3_planner.py, and docs/xeno_se3_planner.html."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
RUNTIME_DIR = REPO_ROOT / "runtime"
HTML_PATH = REPO_ROOT / "docs" / "xeno_se3_planner.html"
WASM_PATH = REPO_ROOT / "docs" / "assets" / "xeno_qubo_bnb.wasm"
HEADER_PATH = RUNTIME_DIR / "xl_se3_planner.h"

if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

import xeno_se3_planner as se3p  # noqa: E402


@pytest.fixture(scope="module")
def planner() -> se3p.Se3PlannerLib:
    with se3p.open_se3_planner() as lib:
        yield lib


def test_c99_strict_and_macro_hygiene() -> None:
    stub = r"""
#include "xl_se3_planner.h"

int stub_call(void) {
    xl_se3_pose_t p_id, p_exp, p_inv, p_cmp;
    xl_se3_twist_t tw, tw_rt;
    xl_se3_plan_cfg_t cfg;
    xl_se3_plan_result_t res;
    int rc;

    xl_se3_identity(&p_id);
    tw.omega[0] = 0.1;
    tw.omega[1] = -0.2;
    tw.omega[2] = 0.3;
    tw.vel[0] = 0.4;
    tw.vel[1] = -0.5;
    tw.vel[2] = 0.6;
    if (xl_se3_exp(&tw, &p_exp) != XL_SE3_OK) return 1;
    if (xl_se3_log(&p_exp, &tw_rt) != XL_SE3_OK) return 2;
    if (xl_se3_inverse(&p_exp, &p_inv) != XL_SE3_OK) return 3;
    if (xl_se3_compose(&p_exp, &p_inv, &p_cmp) != XL_SE3_OK) return 4;
    if (xl_se3_ortho_err(&p_cmp) > 1e-12) return 5;
    if (xl_se3_geodesic_dist(&p_id, &p_cmp) > 1e-12) return 6;

    memset(&cfg, 0, sizeof(cfg));
    cfg.horizon = 2;
    cfg.latent_dim = 6;
    xl_se3_identity(&cfg.start_pose);
    xl_se3_identity(&cfg.goal_pose);
    cfg.latent_init[0] = 1.0;
    cfg.xi_on[0] = tw;
    cfg.xi_on[1] = tw;
    cfg.step_lin_cost[0] = -1.0;
    cfg.step_lin_cost[1] = -0.5;
    cfg.switch_penalty = 0.25;
    cfg.duty_weight = 0.5;
    cfg.m_target = 1.0;
    rc = xl_se3_plan_contacts(&cfg, &res);
    return (rc == XL_SE3_OK && res.certified == 1) ? 0 : 7;
}
"""
    with tempfile.TemporaryDirectory(prefix="xl_se3_hygiene_") as tmp:
        c_path = Path(tmp) / "stub.c"
        o_path = Path(tmp) / "stub.o"
        c_path.write_text(stub, encoding="utf-8")

        cmd = [
            "gcc",
            "-O3",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DD=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
            f"-I{RUNTIME_DIR}",
            "-c",
            str(c_path),
            "-o",
            str(o_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    # Verify zero heap API usage in header.
    hdr_text = HEADER_PATH.read_text(encoding="utf-8")
    assert not re.search(r"\b(malloc|calloc|realloc|free)\s*\(", hdr_text)


def test_se3_axioms_and_edge_angles(planner: se3p.Se3PlannerLib) -> None:
    rng = np.random.default_rng(42)
    eye3 = np.eye(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    # Zero twist
    r0, t0 = planner.exp(np.zeros(6))
    np.testing.assert_allclose(r0, eye3, atol=1e-15)
    np.testing.assert_allclose(t0, zero3, atol=1e-15)
    np.testing.assert_allclose(planner.log(r0, t0), np.zeros(6), atol=1e-15)

    # Test small angles (1e-8), Taylor/trig boundary (0.099, 0.101), and pi-adjacent.
    angles = [1e-8, 1e-6, 1e-4, 0.099, 0.1, 0.101, 1.2, math.pi - 1e-4, math.pi - 1e-7, math.pi]
    for theta in angles:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        vel = rng.normal(0.0, 1.5, size=3)
        xi = np.concatenate([axis * theta, vel])

        rot, trans = planner.exp(xi)
        assert planner.ortho_err(rot) < 1e-13

        # T * inv(T) == I and inv(T) * T == I
        ri, ti = planner.inverse(rot, trans)
        rp, tp = planner.compose(rot, trans, ri, ti)
        np.testing.assert_allclose(rp, eye3, atol=1e-13)
        np.testing.assert_allclose(tp, zero3, atol=1e-13)
        rp2, tp2 = planner.compose(ri, ti, rot, trans)
        np.testing.assert_allclose(rp2, eye3, atol=1e-13)
        np.testing.assert_allclose(tp2, zero3, atol=1e-13)

        # exp(log(T)) == T (always unambiguous even at theta == pi)
        xi_rt = planner.log(rot, trans)
        rot_rt, trans_rt = planner.exp(xi_rt)
        np.testing.assert_allclose(rot_rt, rot, atol=1e-12)
        np.testing.assert_allclose(trans_rt, trans, atol=1e-12)

        # log(exp(xi)) == xi for theta strictly below pi
        if theta < math.pi - 1e-5:
            np.testing.assert_allclose(xi_rt, xi, atol=1e-10)
            dist = planner.geodesic_dist(eye3, zero3, rot, trans)
            assert abs(dist - float(np.linalg.norm(xi))) < 1e-10
        else:
            assert abs(float(np.linalg.norm(xi_rt[:3])) - theta) < 1e-10


@pytest.mark.parametrize("scenario_name", ["quadruped_gait", "drone_6dof_dock", "arm_grasp"])
@pytest.mark.parametrize("horizon", [8, 12])
def test_plan_contacts_parity_vs_brute_force(
    planner: se3p.Se3PlannerLib,
    scenario_name: str,
    horizon: int,
) -> None:
    sc = se3p.make_scenario(scenario_name, horizon, latent_dim=24, lib=planner)
    res = planner.plan_contacts(sc, max_nodes=0)
    assert res["certified"] == 1
    assert res["max_ortho_err"] < 1e-13
    assert res["latent_norm_drift"] < 1e-12
    assert math.isfinite(res["goal_geodesic"])

    bf_mask, bf_qubo = se3p.brute_force_qubo(res["q_mat"])
    recomp = se3p.eval_qubo(res["q_mat"], res["best_mask"])
    assert abs(res["best_qubo"] - recomp) <= 1e-12 * (1.0 + abs(bf_qubo))
    assert abs(res["best_qubo"] - bf_qubo) <= 1e-10 * (1.0 + abs(bf_qubo))
    assert abs(res["best_obj"] - (bf_qubo + res["const_offset"])) <= 1e-10 * (1.0 + abs(res["best_obj"]))
    assert res["best_mask"] < (1 << horizon)
    # Verify brute-force optimal mask matches or ties best_obj.
    assert se3p.eval_qubo(res["q_mat"], bf_mask) >= res["best_qubo"] - 1e-10


@pytest.mark.parametrize("scenario_name", ["quadruped_gait", "drone_6dof_dock", "arm_grasp"])
@pytest.mark.parametrize("horizon", [16, 20])
def test_plan_contacts_certified_beats_greedy(
    planner: se3p.Se3PlannerLib,
    scenario_name: str,
    horizon: int,
) -> None:
    sc = se3p.make_scenario(scenario_name, horizon, latent_dim=24, lib=planner)
    res = planner.plan_contacts(sc, max_nodes=0)
    assert res["certified"] == 1
    assert res["max_ortho_err"] < 1e-13
    assert res["latent_norm_drift"] < 1e-12
    assert res["states_pruned"] > 0

    _, g_qubo = se3p.greedy_sequential_qubo(res["q_mat"])
    g_obj = g_qubo + res["const_offset"]
    assert res["best_obj"] < g_obj - 1e-6


def test_long_horizon_stability_and_non_mult3_latent(planner: se3p.Se3PlannerLib) -> None:
    rng = np.random.default_rng(777)
    # latent_dim=25 tests 8 SO(3) blocks + 1 invariant trailing scalar.
    h0 = rng.normal(size=25)
    for steps in (100, 500):
        twists = np.zeros((steps, 6), dtype=np.float64)
        twists[:, :3] = rng.normal(0.0, 0.14, size=(steps, 3))
        twists[:, 3:] = rng.normal(0.0, 0.08, size=(steps, 3))
        lie = planner.lie_stability_run(twists, h0)
        eul = se3p.euler_stability_run(twists, h0)
        assert lie["max_ortho_err"] < 1e-13
        assert lie["latent_norm_drift"] < 1e-12
        assert lie["final_det_err"] < 1e-13
        assert eul["max_ortho_err"] > 1.0


def test_asymmetric_j_mode_parity(planner: se3p.Se3PlannerLib) -> None:
    rng = np.random.default_rng(909)
    h = 10
    sc = se3p.make_scenario("quadruped_gait", h, latent_dim=12, lib=planner)
    sc["j_mode"] = rng.normal(0.0, 0.8, size=(h, h))
    res = planner.plan_contacts(sc, max_nodes=0)
    assert res["certified"] == 1
    _, bf_qubo = se3p.brute_force_qubo(res["q_mat"])
    assert abs(res["best_qubo"] - bf_qubo) <= 1e-10 * (1.0 + abs(bf_qubo))


_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)


class _TagBalanceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._cur_script: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "script":
            self._in_script = True
            self._cur_script = []
        if t not in _VOID_TAGS:
            self.stack.append(t)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._cur_script))
        if t in _VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"Mismatched closing tag </{t}>; stack tail={self.stack[-3:]}")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._cur_script.append(data)


def test_html_visualizer_offline_and_valid_js() -> None:
    assert HTML_PATH.exists()
    text = HTML_PATH.read_text(encoding="utf-8")

    # Zero external CDNs / external URLs
    assert "http://" not in text and "https://" not in text

    # Required backlinks
    for link in (
        "./index.html",
        "./xeno_qubo_solver.html",
        "./xeno_mind_demo.html",
        "./xeno_receipt_verifier.html",
        "./playground.html",
    ):
        assert link in text, f"Missing backlink {link}"

    # Balanced HTML tags
    parser = _TagBalanceParser()
    parser.feed(text)
    parser.close()
    assert not parser.errors, f"HTML tag errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    assert len(parser.scripts) >= 1

    # Inline JS syntax validation via node --check
    node = shutil.which("node")
    assert node is not None, "node not found on PATH"
    with tempfile.TemporaryDirectory(prefix="xl_se3_js_") as tmp:
        for idx, js in enumerate(parser.scripts):
            js_path = Path(tmp) / f"inline_{idx}.js"
            js_path.write_text(js, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"node --check failed on script {idx}:\n{proc.stderr}"


def test_html_wasm_qubo_wiring_and_parity(planner: se3p.Se3PlannerLib) -> None:
    text = HTML_PATH.read_text(encoding="utf-8")
    for sym in ("xl_qubo_wasm_reset", "xl_qubo_wasm_alloc", "xl_qubo_wasm_solve_qubo"):
        assert sym in text, f"Missing WASM export check/call {sym} in {HTML_PATH}"
    assert "xl_qubo_solve_ising" not in text, "Stale WASM export name xl_qubo_solve_ising still present"
    assert WASM_PATH.is_file(), f"Missing WASM artifact: {WASM_PATH}"

    node = shutil.which("node")
    if node is None:
        if os.environ.get("XL_REQUIRE_WASM", "") == "1":
            pytest.fail("node not found on PATH with XL_REQUIRE_WASM=1")
        pytest.skip("node not found on PATH")

    cases = []
    for scenario in ("quadruped_gait", "drone_6dof_dock", "arm_grasp"):
        h = 12
        sc = se3p.make_scenario(scenario, h, latent_dim=24, lib=planner)
        res = planner.plan_contacts(sc, max_nodes=0)
        assert res["certified"] == 1
        cases.append({
            "scenario": scenario,
            "n": h,
            "q_flat": np.asarray(res["q_mat"], dtype=np.float64).reshape(-1).tolist(),
            "c99_best_qubo": float(res["best_qubo"]),
            "c99_best_mask": int(res["best_mask"]),
        })

    js = f"""
import fs from "node:fs";
const wasmBytes = fs.readFileSync({json.dumps(str(WASM_PATH))});
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const ex = instance.exports;
const input = JSON.parse(fs.readFileSync(0, "utf8"));
function evalQubo(qFlat, n, mask) {{
  let val = 0.0;
  for (let i = 0; i < n; i++) {{
    if ((mask >>> i) & 1) {{
      val += qFlat[i * n + i];
      for (let j = i + 1; j < n; j++) {{
        if ((mask >>> j) & 1) val += qFlat[i * n + j] + qFlat[j * n + i];
      }}
    }}
  }}
  return val;
}}
const out = input.map((c) => {{
  ex.xl_qubo_wasm_reset();
  const qPtr = ex.xl_qubo_wasm_alloc(c.n * c.n * 8);
  const outPtr = ex.xl_qubo_wasm_alloc(48);
  new Float64Array(ex.memory.buffer, qPtr, c.n * c.n).set(c.q_flat);
  const rc = ex.xl_qubo_wasm_solve_qubo(qPtr, c.n, 50000000n, outPtr);
  const dv = new DataView(ex.memory.buffer, outPtr, 48);
  const maskBig = dv.getBigUint64(0, true);
  const mask = Number(maskBig) >>> 0;
  return {{
    scenario: c.scenario,
    rc,
    mask,
    best_qubo: dv.getFloat64(16, true),
    eval_qubo: evalQubo(c.q_flat, c.n, mask),
    certified: dv.getInt32(40, true) !== 0,
  }};
}});
console.log(JSON.stringify(out));
"""
    with tempfile.TemporaryDirectory(prefix="xl_se3_wasm_") as tmp:
        mjs = Path(tmp) / "check.mjs"
        mjs.write_text(js, encoding="utf-8")
        proc = subprocess.run(
            [node, str(mjs)],
            input=json.dumps(cases),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node WASM parity check failed:\n{proc.stderr}\n{proc.stdout}"
        results = json.loads(proc.stdout)

    for case, res in zip(cases, results):
        assert res["rc"] == 0, f"{case['scenario']}: rc={res['rc']}"
        assert res["certified"] is True, f"{case['scenario']}: not certified"
        assert abs(res["best_qubo"] - case["c99_best_qubo"]) <= 1e-12, (
            f"{case['scenario']}: wasm={res['best_qubo']} vs c99={case['c99_best_qubo']}"
        )
        assert abs(res["eval_qubo"] - case["c99_best_qubo"]) <= 1e-12, (
            f"{case['scenario']}: eval={res['eval_qubo']} vs c99={case['c99_best_qubo']}"
        )


def test_im019_im077_so3_validation_overflow_and_large_angle() -> None:
    c_src = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "xl_se3_planner.h"

int main(void) {
    xl_se3_pose_t bad_pose, p_out;
    xl_se3_twist_t tw, tw_out;
    xl_se3_plan_cfg_t cfg;
    double q_mat[4];
    double const_offset = 0.0;

    /* IM019: R = 0, R = diag(-1,-1,-1), R = 2*I must return XL_SE3_EINVAL */
    memset(&bad_pose, 0, sizeof(bad_pose));
    if (xl_se3_log(&bad_pose, &tw_out) != XL_SE3_EINVAL) return 1;

    xl_se3_identity(&bad_pose);
    bad_pose.rot[0] = -1.0;
    bad_pose.rot[4] = -1.0;
    bad_pose.rot[8] = -1.0;
    if (xl_se3_log(&bad_pose, &tw_out) != XL_SE3_EINVAL) return 2;

    xl_se3_identity(&bad_pose);
    bad_pose.rot[0] = 2.0;
    bad_pose.rot[4] = 2.0;
    bad_pose.rot[8] = 2.0;
    if (xl_se3_log(&bad_pose, &tw_out) != XL_SE3_EINVAL) return 3;

    /* IM077: const_offset overflow (dw=1e200, mt=1e100) must return XL_SE3_EINVAL */
    memset(&cfg, 0, sizeof(cfg));
    cfg.horizon = 2;
    cfg.duty_weight = 1e200;
    cfg.m_target = 1e100;
    if (xl_se3_compile_qubo(&cfg, q_mat, &const_offset) != XL_SE3_EINVAL) return 4;

    /* IM077: ||omega|| > 1e6 rejected cleanly; large allowed angle keeps ortho_err <= 1e-12 */
    memset(&tw, 0, sizeof(tw));
    tw.omega[0] = 1e8;
    tw.omega[1] = 1.0;
    tw.omega[2] = 0.0;
    if (xl_se3_exp(&tw, &p_out) != XL_SE3_EINVAL) return 5;

    tw.omega[0] = 1e5;
    tw.omega[1] = 1.0;
    tw.omega[2] = 0.0;
    tw.vel[0] = 0.3;
    tw.vel[1] = -0.7;
    tw.vel[2] = 1.2;
    if (xl_se3_exp(&tw, &p_out) != XL_SE3_OK) return 6;
    if (xl_se3_ortho_err(&p_out) > 1e-12) return 7;
    if (fabs(xl_se3_det3(p_out.rot) - 1.0) > 1e-12) return 8;

    /* Valid pi rotation roundtrip stays < 1e-12 */
    memset(&tw, 0, sizeof(tw));
    tw.omega[0] = 3.14159265358979323846;
    if (xl_se3_exp(&tw, &p_out) != XL_SE3_OK) return 9;
    if (xl_se3_log(&p_out, &tw_out) != XL_SE3_OK) return 10;
    if (xl_se3_ortho_err(&p_out) > 1e-12) return 11;

    puts("IM019_IM077_OK");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="xl_se3_im019_") as tmp:
        src = Path(tmp) / "im019_077.c"
        exe = Path(tmp) / "im019_077"
        src.write_text(c_src, encoding="utf-8")
        cc = subprocess.run(
            [
                "gcc", "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{RUNTIME_DIR}", str(src), "-lm", "-o", str(exe),
            ],
            capture_output=True, text=True, check=False,
        )
        assert cc.returncode == 0, cc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "IM019_IM077_OK" in run.stdout
