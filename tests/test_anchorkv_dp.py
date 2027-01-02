#!/usr/bin/env python3
"""Exact DP, paper-proposition, brute-force, --facts, and @prop tests for lib/anchorkv_dp.xl."""
from __future__ import annotations

import ctypes
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402
from xlc_core import check_xl_properties, verify_facts_receipt  # noqa: E402

RUNTIME_DIR = ROOT / "runtime"
XL_SRC = xlc.find_lib_dir() / "anchorkv_dp.xl"
XLC_PATH = ROOT / "xlc.py"

MAX_L = 128


def _cascade_cost(n_layers: int, demand: set[int], anchors: list[int]) -> int:
    if not demand:
        return 0
    if not anchors or anchors[0] > min(demand):
        return 10**9
    total = 0
    for idx, a in enumerate(anchors):
        t = anchors[idx + 1] if idx + 1 < len(anchors) else n_layers
        in_seg = [l for l in demand if a <= l < t]
        if in_seg:
            total += max(in_seg) - a
    return total


@pytest.fixture(scope="module")
def anchorkv_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("anchorkv_dp_build")
    c_path = build_dir / "anchorkv_dp.c"
    man_path = build_dir / "anchorkv_dp.json"
    facts_path = build_dir / "anchorkv_dp.facts.json"
    so_path = build_dir / "libanchorkv_dp.so"

    res = subprocess.run(
        [
            sys.executable,
            str(XLC_PATH),
            str(XL_SRC),
            "-o",
            str(c_path),
            "--manifest",
            str(man_path),
            "--facts",
            str(facts_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    assert verify_facts_receipt(facts)["valid"]
    assert facts["summary"]["zero_alloc_exports"] == 4
    assert facts["summary"]["zero_io_exports"] == 4
    # M009: anchorkv_plan_dp_i32 writes output array params, so 3/4 exports are inferred @pure.
    assert facts["summary"]["pure_exports"] == 3

    cc_res = subprocess.run(
        [
            "gcc",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{RUNTIME_DIR}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert cc_res.returncode == 0, cc_res.stderr

    lib = ctypes.CDLL(str(so_path))
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.xl_anchorkv_breakeven_rho_f64.argtypes = [ctypes.c_int32] * 3
    lib.xl_anchorkv_breakeven_rho_f64.restype = ctypes.c_double
    lib.xl_anchorkv_min_saving_spacing_i32.argtypes = [ctypes.c_int32] * 3
    lib.xl_anchorkv_min_saving_spacing_i32.restype = ctypes.c_int32
    lib.xl_anchorkv_segment_cost_i32.argtypes = [i32p, ctypes.c_int32, ctypes.c_int32]
    lib.xl_anchorkv_segment_cost_i32.restype = ctypes.c_int32
    lib.xl_anchorkv_plan_dp_i32.argtypes = [i32p, ctypes.c_int32, ctypes.c_int32, i32p, i32p]
    lib.xl_anchorkv_plan_dp_i32.restype = ctypes.c_int32
    return lib


def _run_dp(lib, n_layers: int, budget_k: int, demand_layers: list[int]):
    mask = np.zeros(MAX_L, dtype=np.int32)
    for l in demand_layers:
        mask[l] = 1
    out_a = np.full(MAX_L, -1, dtype=np.int32)
    out_n = np.zeros(1, dtype=np.int32)
    i32p = ctypes.POINTER(ctypes.c_int32)
    cost = int(
        lib.xl_anchorkv_plan_dp_i32(
            mask.ctypes.data_as(i32p),
            n_layers,
            budget_k,
            out_a.ctypes.data_as(i32p),
            out_n.ctypes.data_as(i32p),
        )
    )
    n_a = int(out_n[0])
    return cost, out_a[:n_a].tolist()


def test_prop1_breakeven_spacing(anchorkv_lib) -> None:
    lib = anchorkv_lib
    cases = [
        (896, 2, 64, 3.5, 4),      # Qwen2.5-0.5B
        (1152, 1, 256, 2.25, 3),   # Gemma-3-1B
        (4096, 8, 128, 2.0, 3),    # Llama-3-8B
        (576, 3, 64, 1.5, 2),      # SmolLM2-135M
    ]
    for d_model, n_kv, d_head, exp_rho, exp_s in cases:
        rho = float(lib.xl_anchorkv_breakeven_rho_f64(d_model, n_kv, d_head))
        s_min = int(lib.xl_anchorkv_min_saving_spacing_i32(d_model, n_kv, d_head))
        assert abs(rho - exp_rho) < 1e-12
        assert s_min == exp_s
    assert int(lib.xl_anchorkv_min_saving_spacing_i32(0, 2, 64)) == 0


def test_prop2_uniform_invariance(anchorkv_lib) -> None:
    lib = anchorkv_lib
    for n_layers in (12, 24, 32):
        demand = list(range(n_layers))
        for k in (1, 2, 4, 8, n_layers):
            cost, anchors = _run_dp(lib, n_layers, k, demand)
            assert cost == n_layers - k
            assert len(anchors) == k
            assert anchors[0] == 0
            assert anchors == sorted(set(anchors))


def test_prop3_gemma3_and_bruteforce_exactness(anchorkv_lib) -> None:
    lib = anchorkv_lib

    # Gemma-3-1B: L=26, S={5,11,17,23}, k=4 -> exact anchors, 0 replay vs uniform {0,6,13,19} (18)
    cost_1b, anc_1b = _run_dp(lib, 26, 4, [5, 11, 17, 23])
    assert cost_1b == 0
    assert anc_1b == [5, 11, 17, 23]
    assert _cascade_cost(26, {5, 11, 17, 23}, [0, 6, 13, 19]) == 18

    # Gemma-3-4B: L=34, S={5,11,17,23,29}, k=5 -> exact anchors, 0 replay
    cost_4b, anc_4b = _run_dp(lib, 34, 5, [5, 11, 17, 23, 29])
    assert cost_4b == 0
    assert anc_4b == [5, 11, 17, 23, 29]

    # Brute-force check over all C(10, 3) placements on 20 random non-uniform masks.
    rng = np.random.default_rng(12345)
    for _ in range(20):
        demand = sorted(i for i in range(10) if rng.random() < 0.45)
        if not demand:
            cost, anc = _run_dp(lib, 10, 3, [])
            assert cost == 0 and anc == []
            continue
        dp_cost, dp_anc = _run_dp(lib, 10, 3, demand)
        dset = set(demand)
        bf_min = min(_cascade_cost(10, dset, list(comb)) for comb in itertools.combinations(range(10), 3))
        assert dp_cost == bf_min
        assert _cascade_cost(10, dset, dp_anc) == bf_min


def test_anchorkv_wasm_emit_and_propcheck(tmp_path: Path) -> None:
    wcode, _wman, wfacts = xlc.compile_source_with_facts(
        XL_SRC.read_text(encoding="utf-8"), target="wasm"
    )
    assert wfacts["target"] == "wasm"
    assert verify_facts_receipt(wfacts)["valid"]
    assert "xl_anchorkv_plan_dp_i32" in wcode

    prop_xl = tmp_path / "anchorkv_props.xl"
    prop_xl.write_text(
        """
import anchorkv_dp

@prop
fn prop_spacing_strictly_gt_rho(d: i32, n_kv: i32, d_head: i32) -> bool {
  let dd: i32 = d
  if dd < 1 { dd = 1 }
  if dd > 16384 { dd = 16384 }
  let nk: i32 = n_kv
  if nk < 1 { nk = 1 }
  if nk > 64 { nk = 64 }
  let dh: i32 = d_head
  if dh < 16 { dh = 16 }
  if dh > 512 { dh = 512 }
  let rho: f64 = anchorkv_breakeven_rho_f64(dd, nk, dh)
  let s: i32 = anchorkv_min_saving_spacing_i32(dd, nk, dh)
  return s >= 1 && f64(s) > rho && f64(s - 1) <= rho
}
""",
        encoding="utf-8",
    )
    rep = check_xl_properties(xlc, str(prop_xl), is_path=True, runs=200, seed=20270102)
    assert rep["status"] == "PASS", rep
    assert rep["passed_props"] == 1
    assert verify_facts_receipt(rep)["valid"]
