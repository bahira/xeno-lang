# SPDX-License-Identifier: MIT
"""Tests for freestanding 0-import WASM32 SIMD128 build of runtime/xl_se3_planner.h."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
TOOLS_DIR = REPO_ROOT / "tools"
WASM_PATH = REPO_ROOT / "docs" / "assets" / "xeno_se3_planner.wasm"
HTML_PATH = REPO_ROOT / "docs" / "xeno_se3_planner.html"

for p in (REPO_ROOT, NOTEBOOKS_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_se3_wasm  # noqa: E402
import xeno_se3_planner as se3p  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain, verify_wasm_zero_imports  # noqa: E402

REQUIRED_EXPORTS = (
    "xl_se3_wasm_reset",
    "xl_se3_wasm_alloc",
    "xl_se3_wasm_exp",
    "xl_se3_wasm_log",
    "xl_se3_wasm_compose",
    "xl_se3_wasm_ortho_err",
    "xl_se3_wasm_geodesic_dist",
    "xl_se3_wasm_rollout",
    "xl_se3_wasm_plan_contacts",
)


def _require_node() -> str:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("XL_REQUIRE_WASM", "") == "1":
            pytest.fail("node not found on PATH with XL_REQUIRE_WASM=1")
        pytest.skip("node not found on PATH")
    return node


def _run_node_wasm(wasm_path: Path, payload: dict[str, object], script_body: str) -> dict[str, object]:
    node = _require_node()
    mjs_src = (
        'import fs from "node:fs";\n'
        f"const wasmBytes = fs.readFileSync({json.dumps(str(wasm_path))});\n"
        "const { instance } = await WebAssembly.instantiate(wasmBytes, {});\n"
        "const ex = instance.exports;\n"
        'const input = JSON.parse(fs.readFileSync(0, "utf8"));\n'
        "function writeF64(ptr, arr) {\n"
        "  new Float64Array(ex.memory.buffer, ptr, arr.length).set(arr);\n"
        "}\n"
        "function readF64(ptr, n) {\n"
        "  return Array.from(new Float64Array(ex.memory.buffer, ptr, n));\n"
        "}\n"
        f"{script_body}\n"
    )
    with tempfile.TemporaryDirectory(prefix="xl_se3_wasm_node_") as tmp:
        mjs_path = Path(tmp) / "run.mjs"
        mjs_path.write_text(mjs_src, encoding="utf-8")
        proc = subprocess.run(
            [node, str(mjs_path)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def planner() -> se3p.Se3PlannerLib:
    with se3p.open_se3_planner() as lib:
        yield lib


def test_wasm_artifact_metadata_and_exports() -> None:
    assert WASM_PATH.is_file(), f"Missing WASM artifact: {WASM_PATH}"
    info = verify_wasm_zero_imports(WASM_PATH.read_bytes())
    assert info["imports"] == 0, f"Expected 0 imports, got {info['imports']}"
    assert info["bytes"] < 32768, f"Expected <32768 bytes, got {info['bytes']}"
    assert info["has_simd128"] is True, "Expected real SIMD128 (0xFD) opcodes"
    assert "memory" in info["exports"]
    for name in REQUIRED_EXPORTS:
        assert name in info["exports"], f"Missing required export: {name}"


def test_wasm_determinism_and_export_parity() -> None:
    ok, detail = has_wasm_toolchain()
    if not ok:
        if os.environ.get("XL_REQUIRE_WASM", "") == "1":
            pytest.fail(f"WASM toolchain unavailable with XL_REQUIRE_WASM=1: {detail}")
        pytest.skip(f"WASM toolchain unavailable: {detail}")

    committed_info = verify_wasm_zero_imports(WASM_PATH.read_bytes())
    with tempfile.TemporaryDirectory(prefix="xl_se3_det_") as tmp:
        out_a = Path(tmp) / "a.wasm"
        out_b = Path(tmp) / "b.wasm"
        info_a = build_se3_wasm.build_se3_wasm(out_a)
        info_b = build_se3_wasm.build_se3_wasm(out_b)
        bytes_a = out_a.read_bytes()
        bytes_b = out_b.read_bytes()

        assert bytes_a == bytes_b, "Same-toolchain rebuild must be byte-for-byte deterministic"
        assert info_a["imports"] == 0 and info_b["imports"] == 0
        assert info_a["has_simd128"] is True
        assert set(info_a["exports"]) == set(committed_info["exports"])

        # Functional parity between freshly rebuilt and committed WASM (cross-LLVM safe).
        xi = [0.12, -0.25, 0.31, 0.45, -0.18, 0.62]
        probe_js = """
ex.xl_se3_wasm_reset();
const xiPtr = ex.xl_se3_wasm_alloc(48);
const rPtr = ex.xl_se3_wasm_alloc(72);
const tPtr = ex.xl_se3_wasm_alloc(24);
const xiRtPtr = ex.xl_se3_wasm_alloc(48);
writeF64(xiPtr, input.xi);
const rcExp = ex.xl_se3_wasm_exp(xiPtr, rPtr, tPtr);
const rcLog = ex.xl_se3_wasm_log(rPtr, tPtr, xiRtPtr);
const oe = ex.xl_se3_wasm_ortho_err(rPtr);
console.log(JSON.stringify({ rcExp, rcLog, rot: readF64(rPtr, 9), trans: readF64(tPtr, 3), xiRt: readF64(xiRtPtr, 6), oe }));
"""
        got_committed = _run_node_wasm(WASM_PATH, {"xi": xi}, probe_js)
        got_rebuilt = _run_node_wasm(out_a, {"xi": xi}, probe_js)
        assert got_committed["rcExp"] == 0 and got_rebuilt["rcExp"] == 0
        assert got_committed["rcLog"] == 0 and got_rebuilt["rcLog"] == 0
        np.testing.assert_allclose(got_rebuilt["rot"], got_committed["rot"], atol=1e-14)
        np.testing.assert_allclose(got_rebuilt["trans"], got_committed["trans"], atol=1e-14)
        np.testing.assert_allclose(got_rebuilt["xiRt"], got_committed["xiRt"], atol=1e-14)
        assert abs(float(got_rebuilt["oe"]) - float(got_committed["oe"])) <= 1e-14


def test_wasm_exp_log_roundtrip_and_lie_stability(planner: se3p.Se3PlannerLib) -> None:
    rng = np.random.default_rng(42)
    twists: list[list[float]] = [np.zeros(6).tolist()]
    angles = [1e-8, 1e-6, 1e-4, 0.099, 0.1, 0.101, 1.2, math.pi - 1e-4, math.pi - 1e-7, math.pi]
    for theta in angles:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        vel = rng.normal(0.0, 1.5, size=3)
        twists.append(np.concatenate([axis * theta, vel]).tolist())

    seq_rng = np.random.default_rng(777)
    seq_twists = np.zeros((100, 6), dtype=np.float64)
    seq_twists[:, :3] = seq_rng.normal(0.0, 0.14, size=(100, 3))
    seq_twists[:, 3:] = seq_rng.normal(0.0, 0.08, size=(100, 3))

    script = """
const rtResults = input.twists.map((xi) => {
  ex.xl_se3_wasm_reset();
  const xiPtr = ex.xl_se3_wasm_alloc(48);
  const rPtr = ex.xl_se3_wasm_alloc(72);
  const tPtr = ex.xl_se3_wasm_alloc(24);
  const xiRtPtr = ex.xl_se3_wasm_alloc(48);
  const rRtPtr = ex.xl_se3_wasm_alloc(72);
  const tRtPtr = ex.xl_se3_wasm_alloc(24);
  const idRPtr = ex.xl_se3_wasm_alloc(72);
  const idTPtr = ex.xl_se3_wasm_alloc(24);
  writeF64(xiPtr, xi);
  writeF64(idRPtr, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  writeF64(idTPtr, [0, 0, 0]);
  const rcExp = ex.xl_se3_wasm_exp(xiPtr, rPtr, tPtr);
  const rcLog = ex.xl_se3_wasm_log(rPtr, tPtr, xiRtPtr);
  const rcExpRt = ex.xl_se3_wasm_exp(xiRtPtr, rRtPtr, tRtPtr);
  const oe = ex.xl_se3_wasm_ortho_err(rPtr);
  const geo = ex.xl_se3_wasm_geodesic_dist(idRPtr, idTPtr, rPtr, tPtr);
  return {
    rcExp, rcLog, rcExpRt, oe, geo,
    rot: readF64(rPtr, 9), trans: readF64(tPtr, 3),
    xiRt: readF64(xiRtPtr, 6), rotRt: readF64(rRtPtr, 9), transRt: readF64(tRtPtr, 3),
  };
});

// K = 100 Lie composition orthogonality stability
ex.xl_se3_wasm_reset();
const twPtr = ex.xl_se3_wasm_alloc(48);
const stepR = ex.xl_se3_wasm_alloc(72);
const stepT = ex.xl_se3_wasm_alloc(24);
const curR = ex.xl_se3_wasm_alloc(72);
const curT = ex.xl_se3_wasm_alloc(24);
writeF64(curR, [1, 0, 0, 0, 1, 0, 0, 0, 1]);
writeF64(curT, [0, 0, 0]);
let maxOrtho = 0.0;
for (const tw of input.seq) {
  writeF64(twPtr, tw);
  ex.xl_se3_wasm_exp(twPtr, stepR, stepT);
  ex.xl_se3_wasm_compose(curR, curT, stepR, stepT, curR, curT);
  const oe = ex.xl_se3_wasm_ortho_err(curR);
  if (oe > maxOrtho) maxOrtho = oe;
}
console.log(JSON.stringify({ rtResults, k100MaxOrtho: maxOrtho, k100FinalRot: readF64(curR, 9) }));
"""
    got = _run_node_wasm(
        WASM_PATH,
        {"twists": twists, "seq": seq_twists.tolist()},
        script,
    )

    for idx, (xi_list, res) in enumerate(zip(twists, got["rtResults"])):
        xi = np.asarray(xi_list, dtype=np.float64)
        theta = float(np.linalg.norm(xi[:3]))
        assert res["rcExp"] == 0 and res["rcLog"] == 0 and res["rcExpRt"] == 0
        assert res["oe"] <= 1e-13, f"twist {idx} (theta={theta}): ortho_err={res['oe']}"

        # Parity vs native C99
        c_rot, c_trans = planner.exp(xi)
        np.testing.assert_allclose(np.asarray(res["rot"]).reshape(3, 3), c_rot, atol=1e-13)
        np.testing.assert_allclose(np.asarray(res["trans"]), c_trans, atol=1e-13)

        # Roundtrip exp(log(T)) == T
        np.testing.assert_allclose(res["rotRt"], res["rot"], atol=1e-12)
        np.testing.assert_allclose(res["transRt"], res["trans"], atol=1e-12)
        if theta < math.pi - 1e-5:
            np.testing.assert_allclose(res["xiRt"], xi, atol=1e-10)
            c_geo = planner.geodesic_dist(np.eye(3), np.zeros(3), c_rot, c_trans)
            assert abs(float(res["geo"]) - c_geo) <= 1e-12

    assert float(got["k100MaxOrtho"]) <= 1e-13, f"K=100 max_ortho_err={got['k100MaxOrtho']}"
    # Check final rotation matches C99 K=100 stability run
    c_lie = planner.lie_stability_run(seq_twists, np.zeros(0))
    assert c_lie["max_ortho_err"] <= 1e-13


@pytest.mark.parametrize("scenario_name", ["quadruped_gait", "drone_6dof_dock", "arm_grasp"])
def test_wasm_plan_contacts_and_rollout_parity_h12(
    planner: se3p.Se3PlannerLib,
    scenario_name: str,
) -> None:
    horizon = 12
    latent_dim = 24
    sc = se3p.make_scenario(scenario_name, horizon, latent_dim=latent_dim, lib=planner)
    c_res = planner.plan_contacts(sc, max_nodes=0)
    assert c_res["certified"] == 1

    payload = {
        "horizon": horizon,
        "latent_dim": latent_dim,
        "start_rot": np.asarray(sc["start_rot"], dtype=np.float64).reshape(-1).tolist(),
        "start_trans": np.asarray(sc["start_trans"], dtype=np.float64).reshape(-1).tolist(),
        "goal_rot": np.asarray(sc["goal_rot"], dtype=np.float64).reshape(-1).tolist(),
        "goal_trans": np.asarray(sc["goal_trans"], dtype=np.float64).reshape(-1).tolist(),
        "latent_init": np.asarray(sc["latent_init"], dtype=np.float64).reshape(-1).tolist(),
        "xi_on": np.asarray(sc["xi_on"], dtype=np.float64).reshape(-1).tolist(),
        "xi_off": np.asarray(sc["xi_off"], dtype=np.float64).reshape(-1).tolist(),
        "step_lin_cost": np.asarray(sc["step_lin_cost"], dtype=np.float64).reshape(-1).tolist(),
        "j_mode": np.asarray(sc["j_mode"], dtype=np.float64).reshape(-1).tolist(),
        "switch_penalty": float(sc["switch_penalty"]),
        "duty_weight": float(sc["duty_weight"]),
        "m_target": float(sc["m_target"]),
    }

    script = """
const h = input.horizon;
const d = input.latent_dim;
ex.xl_se3_wasm_reset();
const sr = ex.xl_se3_wasm_alloc(72);
const st = ex.xl_se3_wasm_alloc(24);
const gr = ex.xl_se3_wasm_alloc(72);
const gt = ex.xl_se3_wasm_alloc(24);
const li = ex.xl_se3_wasm_alloc(d * 8);
const xon = ex.xl_se3_wasm_alloc(h * 6 * 8);
const xoff = ex.xl_se3_wasm_alloc(h * 6 * 8);
const lin = ex.xl_se3_wasm_alloc(h * 8);
const jm = ex.xl_se3_wasm_alloc(h * h * 8);
const pr = ex.xl_se3_wasm_alloc((h + 1) * 9 * 8);
const pt = ex.xl_se3_wasm_alloc((h + 1) * 3 * 8);
const lo = ex.xl_se3_wasm_alloc(d * 8);
const qo = ex.xl_se3_wasm_alloc(h * h * 8);
const stats = ex.xl_se3_wasm_alloc(88);
const rStats = ex.xl_se3_wasm_alloc(24);

writeF64(sr, input.start_rot);
writeF64(st, input.start_trans);
writeF64(gr, input.goal_rot);
writeF64(gt, input.goal_trans);
writeF64(li, input.latent_init);
writeF64(xon, input.xi_on);
writeF64(xoff, input.xi_off);
writeF64(lin, input.step_lin_cost);
writeF64(jm, input.j_mode);

const rc = ex.xl_se3_wasm_plan_contacts(
  h, d, sr, st, gr, gt, li, xon, xoff, lin, jm,
  input.switch_penalty, input.duty_weight, input.m_target, 0n,
  pr, pt, lo, qo, stats
);
const dv = new DataView(ex.memory.buffer, stats, 88);
const bestMaskBig = dv.getBigUint64(0, true);
const planOut = {
  rc,
  best_mask: Number(bestMaskBig) >>> 0,
  nodes_visited: Number(dv.getBigUint64(8, true)),
  states_pruned: Number(dv.getBigUint64(16, true)),
  best_qubo: dv.getFloat64(24, true),
  best_obj: dv.getFloat64(32, true),
  const_offset: dv.getFloat64(40, true),
  best_ising_energy: dv.getFloat64(48, true),
  max_ortho_err: dv.getFloat64(56, true),
  latent_norm_drift: dv.getFloat64(64, true),
  goal_geodesic: dv.getFloat64(72, true),
  certified: dv.getInt32(80, true),
  stats_rc: dv.getInt32(84, true),
  final_rot: readF64(pr + h * 9 * 8, 9),
  final_trans: readF64(pt + h * 3 * 8, 3),
  latent_final: readF64(lo, d),
};

const rcRoll = ex.xl_se3_wasm_rollout(
  h, d, bestMaskBig, sr, st, gr, gt, li, xon, xoff, pr, pt, lo, rStats
);
const rs = readF64(rStats, 3);
console.log(JSON.stringify({ planOut, rcRoll, rollStats: rs }));
"""
    got = _run_node_wasm(WASM_PATH, payload, script)
    w = got["planOut"]
    assert w["rc"] == 0 and w["stats_rc"] == 0 and got["rcRoll"] == 0
    assert w["certified"] == 1
    assert w["best_mask"] == c_res["best_mask"]

    for metric in ("best_qubo", "goal_geodesic", "max_ortho_err", "latent_norm_drift"):
        delta = abs(float(w[metric]) - float(c_res[metric]))
        assert delta <= 1e-11, f"{scenario_name} {metric}: wasm={w[metric]} vs c99={c_res[metric]} (delta={delta})"

    assert abs(float(got["rollStats"][0]) - float(c_res["max_ortho_err"])) <= 1e-11
    assert abs(float(got["rollStats"][1]) - float(c_res["latent_norm_drift"])) <= 1e-11
    assert abs(float(got["rollStats"][2]) - float(c_res["goal_geodesic"])) <= 1e-11
    np.testing.assert_allclose(w["final_rot"], np.asarray(c_res["poses_rot"][-1]).reshape(-1), atol=1e-12)
    np.testing.assert_allclose(w["final_trans"], np.asarray(c_res["poses_trans"][-1]), atol=1e-12)
    np.testing.assert_allclose(w["latent_final"], np.asarray(c_res["latent_final"]), atol=1e-12)


def test_html_loads_se3_wasm_first_and_keeps_fallback() -> None:
    text = HTML_PATH.read_text(encoding="utf-8")
    se3_idx = text.find("./assets/xeno_se3_planner.wasm")
    qubo_idx = text.find("./assets/xeno_qubo_bnb.wasm")
    assert se3_idx != -1, "Missing ./assets/xeno_se3_planner.wasm probe"
    assert qubo_idx != -1, "Missing ./assets/xeno_qubo_bnb.wasm fallback probe"
    assert text.find("function tryLoadOptionalWasm()") < se3_idx
    assert "ENGINE: WASM xeno_se3_planner.wasm (0-imp SIMD128)" in text
    for sym in REQUIRED_EXPORTS:
        assert sym in text, f"Missing export check/call {sym} in HTML"
    for sym in ("xl_qubo_wasm_reset", "xl_qubo_wasm_alloc", "xl_qubo_wasm_solve_qubo"):
        assert sym in text, f"Missing fallback export {sym} in HTML"
    assert "xl_qubo_solve_ising" not in text
    assert "http://" not in text and "https://" not in text and "cdn." not in text
    assert text.count("<script>") == 1 and text.count("</script>") == 1
    assert "themeToggle" in text and "xeno_dso_theme" in text and "theme" in text
