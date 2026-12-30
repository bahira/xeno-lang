#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""ctypes parity, soundness, and adversarial gate tests for tests/dyadic_kv_carry.xl."""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime"
XL_SRC = ROOT / "tests" / "dyadic_kv_carry.xl"
XLC_PATH = ROOT / "xlc.py"

MAX_D = 64
MAX_PAIRS = 32

GATE_OFF = 0
GATE_ALWAYS = 1
GATE_CERTIFIED = 2


def _f64_arr(vals: list[float], size: int) -> ctypes.Array[ctypes.c_double]:
    buf = (ctypes.c_double * size)()
    for i, v in enumerate(vals):
        buf[i] = float(v)
    return buf


def _i64_scalar(val: int = 0) -> ctypes.Array[ctypes.c_int64]:
    return (ctypes.c_int64 * 1)(int(val))


def _f64_scalar(val: float = 0.0) -> ctypes.Array[ctypes.c_double]:
    return (ctypes.c_double * 1)(float(val))


def _rotate_rope(vec: list[float], pos: float, thetas: list[float]) -> list[float]:
    out = [0.0] * len(vec)
    for p, theta in enumerate(thetas):
        ang = pos * theta
        c = math.cos(ang)
        s = math.sin(ang)
        x0 = vec[2 * p]
        x1 = vec[2 * p + 1]
        out[2 * p] = c * x0 - s * x1
        out[2 * p + 1] = s * x0 + c * x1
    return out


def _singleton_bucket(
    k0: list[float],
    v: list[float],
    pos: float,
) -> dict[str, object]:
    d = len(k0)
    pairs = d // 2
    return {
        "m": 1,
        "sum_k": list(k0),
        "sum_v": list(v),
        "sum_p": float(pos),
        "sum_k2": [x * x for x in k0],
        "r_pair": [
            math.sqrt(k0[2 * p] * k0[2 * p] + k0[2 * p + 1] * k0[2 * p + 1])
            for p in range(pairs)
        ],
    }


def _ref_merge(
    a: dict[str, object],
    b: dict[str, object],
    d: int,
) -> dict[str, object]:
    pairs = d // 2
    ma = int(a["m"])
    mb = int(b["m"])
    if ma == 0 and mb == 0:
        return {
            "m": 0,
            "sum_k": [0.0] * d,
            "sum_v": [0.0] * d,
            "sum_p": 0.0,
            "sum_k2": [0.0] * d,
            "r_pair": [0.0] * pairs,
        }
    if ma == 0:
        return {
            "m": mb,
            "sum_k": list(b["sum_k"][:d]),
            "sum_v": list(b["sum_v"][:d]),
            "sum_p": float(b["sum_p"]),
            "sum_k2": list(b["sum_k2"][:d]),
            "r_pair": list(b["r_pair"][:pairs]),
        }
    if mb == 0:
        return {
            "m": ma,
            "sum_k": list(a["sum_k"][:d]),
            "sum_v": list(a["sum_v"][:d]),
            "sum_p": float(a["sum_p"]),
            "sum_k2": list(a["sum_k2"][:d]),
            "r_pair": list(a["r_pair"][:pairs]),
        }
    return {
        "m": ma + mb,
        "sum_k": [a["sum_k"][i] + b["sum_k"][i] for i in range(d)],
        "sum_v": [a["sum_v"][i] + b["sum_v"][i] for i in range(d)],
        "sum_p": float(a["sum_p"]) + float(b["sum_p"]),
        "sum_k2": [a["sum_k2"][i] + b["sum_k2"][i] for i in range(d)],
        "r_pair": [
            b["r_pair"][p] if b["r_pair"][p] > a["r_pair"][p] else a["r_pair"][p]
            for p in range(pairs)
        ],
    }


def _ref_gate(
    m: int,
    sum_k: list[float],
    sum_k2: list[float],
    r_pair: list[float],
    q_tilde_tb: list[float],
    inv_sqrt_d: float,
    d: int,
    gate_mode: int,
) -> tuple[int, float, float, float, float]:
    inv_m = 1.0 / float(m)
    dot_qk = 0.0
    quad_var_sum = 0.0
    for i in range(d):
        k_bar = sum_k[i] * inv_m
        qi = q_tilde_tb[i]
        raw_var = sum_k2[i] * inv_m - k_bar * k_bar
        var_pos = raw_var if raw_var > 0.0 else 0.0
        dot_qk += qi * k_bar
        quad_var_sum += qi * qi * var_pos

    pairs = d // 2
    pair_norm_sum = 0.0
    for p in range(pairs):
        q0 = q_tilde_tb[2 * p]
        q1 = q_tilde_tb[2 * p + 1]
        pair_norm_sum += math.sqrt(q0 * q0 + q1 * q1) * r_pair[p]

    mean_logit = inv_sqrt_d * dot_qk
    raw_delta = (0.5 / float(d)) * quad_var_sum
    ub_b = inv_sqrt_d * pair_norm_sum

    if gate_mode == GATE_ALWAYS:
        g_b = 1
    elif gate_mode == GATE_CERTIFIED:
        finite_ok = (
            math.isfinite(mean_logit)
            and math.isfinite(raw_delta)
            and math.isfinite(ub_b)
        )
        g_b = 1 if (finite_ok and (mean_logit + raw_delta) <= ub_b) else 0
    else:
        g_b = 0

    gated_delta = raw_delta if g_b == 1 else 0.0
    return g_b, mean_logit, gated_delta, ub_b, raw_delta


@pytest.fixture(scope="module")
def dkv_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("dyadic_kv_carry_build")
    c_path = build_dir / "dyadic_kv_carry.c"
    manifest_path = build_dir / "dyadic_kv_carry.json"
    so_path = build_dir / "libdyadic_kv_carry.so"

    assert ROOT.resolve() not in build_dir.resolve().parents
    assert build_dir.resolve() != ROOT.resolve()

    xlc_res = subprocess.run(
        [
            sys.executable,
            str(XLC_PATH),
            str(XL_SRC),
            "-o",
            str(c_path),
            "--manifest",
            str(manifest_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert xlc_res.returncode == 0, f"xlc failed:\n{xlc_res.stderr}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exports = {entry["name"] for entry in manifest}
    assert "dyadic_kv_merge_f64" in exports
    assert "dyadic_kv_cumulant_gate_f64" in exports

    c_src = c_path.read_text(encoding="utf-8")
    kernel_body = c_src[c_src.index("XL_EXPORT "):]
    for tok in ("0.0f", "1.0f", "0.5f", "sqrtf", "fmaxf"):
        assert tok not in kernel_body, f"unexpected f32 token {tok!r} in kernel body"

    cc_res = subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c99",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            f"-I{RUNTIME_DIR}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cc_res.returncode == 0, f"gcc failed:\n{cc_res.stderr}"
    assert cc_res.stderr == "", f"unexpected gcc warnings:\n{cc_res.stderr}"

    lib = ctypes.CDLL(str(so_path))
    f64p = ctypes.POINTER(ctypes.c_double)
    i64p = ctypes.POINTER(ctypes.c_int64)

    merge_fn = lib.xl_dyadic_kv_merge_f64
    merge_fn.argtypes = [
        ctypes.c_int64, f64p, f64p, ctypes.c_double, f64p, f64p,
        ctypes.c_int64, f64p, f64p, ctypes.c_double, f64p, f64p,
        ctypes.c_int32,
        i64p, f64p, f64p, f64p, f64p, f64p,
    ]
    merge_fn.restype = ctypes.c_int32

    gate_fn = lib.xl_dyadic_kv_cumulant_gate_f64
    gate_fn.argtypes = [
        ctypes.c_int64,
        f64p,
        f64p,
        f64p,
        f64p,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        f64p,
    ]
    gate_fn.restype = ctypes.c_int32

    return merge_fn, gate_fn


def _call_merge(merge_fn, a: dict[str, object], b: dict[str, object], d: int):
    out_m = _i64_scalar(0)
    out_sum_k = _f64_arr([], MAX_D)
    out_sum_v = _f64_arr([], MAX_D)
    out_sum_p = _f64_scalar(0.0)
    out_sum_k2 = _f64_arr([], MAX_D)
    out_r_pair = _f64_arr([], MAX_PAIRS)
    rc = merge_fn(
        ctypes.c_int64(int(a["m"])),
        _f64_arr(a["sum_k"], MAX_D),
        _f64_arr(a["sum_v"], MAX_D),
        ctypes.c_double(float(a["sum_p"])),
        _f64_arr(a["sum_k2"], MAX_D),
        _f64_arr(a["r_pair"], MAX_PAIRS),
        ctypes.c_int64(int(b["m"])),
        _f64_arr(b["sum_k"], MAX_D),
        _f64_arr(b["sum_v"], MAX_D),
        ctypes.c_double(float(b["sum_p"])),
        _f64_arr(b["sum_k2"], MAX_D),
        _f64_arr(b["r_pair"], MAX_PAIRS),
        ctypes.c_int32(int(d)),
        out_m,
        out_sum_k,
        out_sum_v,
        out_sum_p,
        out_sum_k2,
        out_r_pair,
    )
    pairs = max(0, d // 2)
    return int(rc), {
        "m": int(out_m[0]),
        "sum_k": [float(out_sum_k[i]) for i in range(max(0, min(d, MAX_D)))],
        "sum_v": [float(out_sum_v[i]) for i in range(max(0, min(d, MAX_D)))],
        "sum_p": float(out_sum_p[0]),
        "sum_k2": [float(out_sum_k2[i]) for i in range(max(0, min(d, MAX_D)))],
        "r_pair": [float(out_r_pair[p]) for p in range(min(pairs, MAX_PAIRS))],
    }


def _call_gate(
    gate_fn,
    m: int,
    sum_k: list[float],
    sum_k2: list[float],
    r_pair: list[float],
    q_tilde_tb: list[float],
    inv_sqrt_d: float,
    d: int,
    gate_mode: int,
) -> tuple[int, float, float, float, float]:
    out_stats = _f64_arr([], 4)
    g_b = gate_fn(
        ctypes.c_int64(int(m)),
        _f64_arr(sum_k, MAX_D),
        _f64_arr(sum_k2, MAX_D),
        _f64_arr(r_pair, MAX_PAIRS),
        _f64_arr(q_tilde_tb, MAX_D),
        ctypes.c_double(float(inv_sqrt_d)),
        ctypes.c_int32(int(d)),
        ctypes.c_int32(int(gate_mode)),
        out_stats,
    )
    return (
        int(g_b),
        float(out_stats[0]),
        float(out_stats[1]),
        float(out_stats[2]),
        float(out_stats[3]),
    )


def _assert_bucket_close(got: dict[str, object], ref: dict[str, object], d: int, tol: float = 1e-12):
    assert got["m"] == ref["m"]
    assert abs(float(got["sum_p"]) - float(ref["sum_p"])) < tol
    for i in range(d):
        assert abs(got["sum_k"][i] - ref["sum_k"][i]) < tol
        assert abs(got["sum_v"][i] - ref["sum_v"][i]) < tol
        assert abs(got["sum_k2"][i] - ref["sum_k2"][i]) < tol
    for p in range(d // 2):
        assert abs(got["r_pair"][p] - ref["r_pair"][p]) < tol


@pytest.mark.parametrize("d", [2, 16, 64])
def test_binary_carry_merge_parity_and_so2_invariance(dkv_lib, d: int):
    merge_fn, gate_fn = dkv_lib
    rng = random.Random(2026 + d)
    thetas = [10000.0 ** (-2.0 * p / d) for p in range(d // 2)]

    # Build 16 singletons, carry-merge into a 16-element dyadic tree.
    keys = [[rng.gauss(0.0, 1.5) for _ in range(d)] for _ in range(16)]
    vals = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(16)]
    xl_level = [_singleton_bucket(keys[j], vals[j], float(j)) for j in range(16)]
    py_level = [_singleton_bucket(keys[j], vals[j], float(j)) for j in range(16)]

    while len(xl_level) > 1:
        next_xl = []
        next_py = []
        for idx in range(0, len(xl_level), 2):
            rc, merged_xl = _call_merge(merge_fn, xl_level[idx], xl_level[idx + 1], d)
            assert rc == 0
            merged_py = _ref_merge(py_level[idx], py_level[idx + 1], d)
            _assert_bucket_close(merged_xl, merged_py, d)
            next_xl.append(merged_xl)
            next_py.append(merged_py)
        xl_level = next_xl
        py_level = next_py

    # Non-power-of-two carry merge (5 + 11 == 16) matches 16-bucket root.
    b5_xl = _singleton_bucket(keys[0], vals[0], 0.0)
    for j in range(1, 5):
        rc, b5_xl = _call_merge(merge_fn, b5_xl, _singleton_bucket(keys[j], vals[j], float(j)), d)
        assert rc == 0
    b11_xl = _singleton_bucket(keys[5], vals[5], 5.0)
    for j in range(6, 16):
        rc, b11_xl = _call_merge(merge_fn, b11_xl, _singleton_bucket(keys[j], vals[j], float(j)), d)
        assert rc == 0
    rc, b16_asym = _call_merge(merge_fn, b5_xl, b11_xl, d)
    assert rc == 0
    _assert_bucket_close(b16_asym, xl_level[0], d)

    # Identity merges with empty buckets (m == 0).
    empty = {
        "m": 0,
        "sum_k": [99.0] * d,
        "sum_v": [99.0] * d,
        "sum_p": 99.0,
        "sum_k2": [99.0] * d,
        "r_pair": [99.0] * (d // 2),
    }
    rc, id_ab = _call_merge(merge_fn, empty, b5_xl, d)
    assert rc == 0
    _assert_bucket_close(id_ab, b5_xl, d)
    rc, id_ba = _call_merge(merge_fn, b5_xl, empty, d)
    assert rc == 0
    _assert_bucket_close(id_ba, b5_xl, d)
    rc, id_00 = _call_merge(merge_fn, empty, empty, d)
    assert rc == 0
    _assert_bucket_close(id_00, _ref_merge(empty, empty, d), d)

    # SO(2) invariance: rotating raw keys preserves r_pair_max and UB_b.
    rot_bucket = _singleton_bucket(_rotate_rope(keys[0], 37.0, thetas), vals[0], 0.0)
    for j in range(1, 16):
        rk = _rotate_rope(keys[j], float(j * 13 + 37), thetas)
        rc, rot_bucket = _call_merge(merge_fn, rot_bucket, _singleton_bucket(rk, vals[j], float(j)), d)
        assert rc == 0
    for p in range(d // 2):
        assert abs(rot_bucket["r_pair"][p] - xl_level[0]["r_pair"][p]) < 1e-12

    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    q_raw = [rng.gauss(0.0, 1.0) for _ in range(d)]
    q_rot = _rotate_rope(q_raw, 123.0, thetas)
    _, _, _, ub_raw, _ = _call_gate(
        gate_fn, 16, xl_level[0]["sum_k"], xl_level[0]["sum_k2"],
        xl_level[0]["r_pair"], q_raw, inv_sqrt_d, d, GATE_CERTIFIED,
    )
    _, _, _, ub_rot, _ = _call_gate(
        gate_fn, 16, rot_bucket["sum_k"], rot_bucket["sum_k2"],
        rot_bucket["r_pair"], q_rot, inv_sqrt_d, d, GATE_CERTIFIED,
    )
    assert abs(ub_raw - ub_rot) < 1e-12

    # Soundness check: UB_b >= max_j <q_t, k_j> / sqrt(d) across arbitrary RoPE positions.
    t_pos = 512.0
    q_t = _rotate_rope(q_raw, t_pos, thetas)
    exact_max = max(
        sum(q_t[i] * _rotate_rope(keys[j], float(j), thetas)[i] for i in range(d)) * inv_sqrt_d
        for j in range(16)
    )
    assert ub_raw + 1e-12 >= exact_max


@pytest.mark.parametrize("d", [2, 16, 64])
def test_cumulant_gate_exact_parity_all_modes(dkv_lib, d: int):
    _, gate_fn = dkv_lib
    rng = random.Random(9001 + d)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    m = 7
    keys = [[rng.gauss(0.2, 1.3) for _ in range(d)] for _ in range(m)]
    sum_k = [sum(keys[j][i] for j in range(m)) for i in range(d)]
    sum_k2 = [sum(keys[j][i] * keys[j][i] for j in range(m)) for i in range(d)]
    r_pair = [
        max(
            math.sqrt(keys[j][2 * p] ** 2 + keys[j][2 * p + 1] ** 2)
            for j in range(m)
        )
        for p in range(d // 2)
    ]

    for scale in (0.1, 0.8, 2.5, 25.0):
        q = [rng.gauss(0.0, scale) for _ in range(d)]
        for mode in (GATE_OFF, GATE_ALWAYS, GATE_CERTIFIED, 99, -5):
            got = _call_gate(gate_fn, m, sum_k, sum_k2, r_pair, q, inv_sqrt_d, d, mode)
            ref = _ref_gate(m, sum_k, sum_k2, r_pair, q, inv_sqrt_d, d, mode)
            assert got[0] == ref[0]
            for a, b in zip(got[1:], ref[1:]):
                assert abs(a - b) < 1e-12, f"d={d} mode={mode} scale={scale}: {got} vs {ref}"


def test_negative_variance_clamping(dkv_lib):
    _, gate_fn = dkv_lib
    d = 16
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    m = 3
    # sum_k2[i]/m - (sum_k[i]/m)^2 is strictly negative in every dim.
    k_val = 10.0
    sum_k = [k_val * m] * d
    sum_k2 = [(k_val * k_val - 1e-6) * m] * d
    # Also test IEEE-754 large-offset cancellation: (1e8)^2 * 3 rounded.
    sum_k[0] = 1e8 * 3.0
    sum_k2[0] = (1e8 * 1e8) * 3.0 - 1.0
    r_pair = [math.sqrt(2.0) * 1e8] + [math.sqrt(2.0) * k_val] * (d // 2 - 1)
    q = [1.0] * d

    g_b, mean_logit, gated_delta, ub_b, raw_delta = _call_gate(
        gate_fn, m, sum_k, sum_k2, r_pair, q, inv_sqrt_d, d, GATE_CERTIFIED,
    )
    assert raw_delta == 0.0
    assert gated_delta == 0.0
    assert g_b == 1
    assert mean_logit <= ub_b + 1e-12


def test_hostile_input_guards(dkv_lib):
    merge_fn, gate_fn = dkv_lib
    z = _singleton_bucket([1.0, 2.0], [3.0, 4.0], 0.0)

    for bad_d in (0, -4, 3, 15, 66):
        rc, out = _call_merge(merge_fn, z, z, bad_d)
        assert rc == -1
        assert out["m"] == 0
        assert out["sum_p"] == 0.0

    neg_bucket = dict(z, m=-1)
    rc, out = _call_merge(merge_fn, neg_bucket, z, 2)
    assert rc == -1 and out["m"] == 0
    rc, out = _call_merge(merge_fn, z, neg_bucket, 2)
    assert rc == -1 and out["m"] == 0

    for bad_m in (0, -7):
        res = _call_gate(gate_fn, bad_m, [1.0, 1.0], [1.0, 1.0], [1.5], [1.0, 1.0], 0.5, 2, GATE_CERTIFIED)
        assert res == (-1, 0.0, 0.0, 0.0, 0.0)

    for bad_d in (0, -2, 7, 66):
        res = _call_gate(gate_fn, 4, [1.0, 1.0], [1.0, 1.0], [1.5], [1.0, 1.0], 0.5, bad_d, GATE_CERTIFIED)
        assert res == (-1, 0.0, 0.0, 0.0, 0.0)

    for bad_inv in (-0.5, float("nan"), float("inf")):
        res = _call_gate(gate_fn, 4, [1.0, 1.0], [1.0, 1.0], [1.5], [1.0, 1.0], bad_inv, 2, GATE_CERTIFIED)
        assert res == (-1, 0.0, 0.0, 0.0, 0.0)

    # NaN / Inf in bucket stats or query must fail closed (g_b == 0, gated_delta == 0.0) in CERTIFIED mode.
    for bad_val in (float("nan"), float("inf")):
        g_b, _, gated_delta, _, _ = _call_gate(
            gate_fn, 2, [bad_val, 0.0], [1.0, 1.0], [1.5], [1.0, 1.0], 0.5, 2, GATE_CERTIFIED,
        )
        assert g_b == 0 and gated_delta == 0.0
        g_b2, _, gated_delta2, _, _ = _call_gate(
            gate_fn, 2, [0.0, 0.0], [1.0, 1.0], [bad_val], [1.0, 1.0], 0.5, 2, GATE_CERTIFIED,
        )
        assert g_b2 == 0 and gated_delta2 == 0.0


def test_moderate_q_certified_activation_and_high_q_bimodal_veto(dkv_lib):
    merge_fn, gate_fn = dkv_lib
    d = 16
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    # Adversarial bimodal bucket: k_0 = +u, k_1 = -u -> mean_logit = 0, var_pos = u^2.
    u = [2.0] * d
    v = [1.0] * d
    b0 = _singleton_bucket(u, v, 0.0)
    b1 = _singleton_bucket([-x for x in u], v, 1.0)
    rc, bimodal = _call_merge(merge_fn, b0, b1, d)
    assert rc == 0 and bimodal["m"] == 2

    # 1. Moderate ||q||: Delta_b grows quadratically while UB_b grows linearly, so at
    #    moderate scale mean_logit + Delta_b <= UB_b -> certified gate activates (g_b == 1).
    q_mod = [0.5] * d
    g_mod, mean_mod, gated_mod, ub_mod, raw_mod = _call_gate(
        gate_fn, bimodal["m"], bimodal["sum_k"], bimodal["sum_k2"],
        bimodal["r_pair"], q_mod, inv_sqrt_d, d, GATE_CERTIFIED,
    )
    assert g_mod == 1
    assert raw_mod > 0.0
    assert gated_mod == raw_mod
    assert mean_mod == 0.0
    assert mean_mod + gated_mod <= ub_mod

    # 2. High ||q|| bimodal MGF blow-up: ALWAYS overshoots UB_b, CERTIFIED vetoes (g_b == 0).
    q_hi = [20.0] * d
    g_alw, mean_alw, gated_alw, ub_alw, raw_alw = _call_gate(
        gate_fn, bimodal["m"], bimodal["sum_k"], bimodal["sum_k2"],
        bimodal["r_pair"], q_hi, inv_sqrt_d, d, GATE_ALWAYS,
    )
    g_crt, mean_crt, gated_crt, ub_crt, raw_crt = _call_gate(
        gate_fn, bimodal["m"], bimodal["sum_k"], bimodal["sum_k2"],
        bimodal["r_pair"], q_hi, inv_sqrt_d, d, GATE_CERTIFIED,
    )
    assert g_alw == 1
    assert mean_alw + gated_alw > ub_alw, "expected ALWAYS mode to overshoot UB_b"
    assert g_crt == 0
    assert gated_crt == 0.0
    assert raw_crt == raw_alw
    assert mean_crt + gated_crt <= ub_crt

    # 3. Sweep 500 random queries across scales: 0 certified MGF overshoots.
    rng = random.Random(4242)
    overshoots = 0
    vetoes = 0
    activations = 0
    for trial in range(500):
        scale = 0.25 if trial < 200 else 15.0
        q_rand = [rng.gauss(0.0, scale) for _ in range(d)]
        g_b, mean_l, gated_d, ub_b, _ = _call_gate(
            gate_fn, bimodal["m"], bimodal["sum_k"], bimodal["sum_k2"],
            bimodal["r_pair"], q_rand, inv_sqrt_d, d, GATE_CERTIFIED,
        )
        if mean_l + gated_d > ub_b:
            overshoots += 1
        if g_b == 0:
            vetoes += 1
            assert gated_d == 0.0
        else:
            activations += 1
    assert overshoots == 0
    assert activations > 0
    assert vetoes > 0
    print(
        f"bimodal_sweep: mod_g={g_mod} mod_delta={gated_mod:.6f}/{ub_mod:.6f} "
        f"hi_always_overshoot={mean_alw + gated_alw - ub_alw:.6f} "
        f"activations={activations} vetoes={vetoes} overshoots={overshoots}"
    )
