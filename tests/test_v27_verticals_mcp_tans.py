# SPDX-License-Identifier: MIT
"""Tests for zero-malloc tANS-11 scratch APIs, max_per_sector > 1 slack bits, and MCP v2.7 additions."""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xlc_core import mcp_mind  # noqa: E402
from xlc_core.verticals import (  # noqa: E402
    _bounded_slack_weights,
    optimize_portfolio,
    verify_receipt,
)

_SEED_HEX = "1122334455667788" * 4


def _call_tool(
    srv: mcp_mind.McpMindServer, name: str, arguments: dict[str, Any] | None = None
) -> tuple[bool, Any]:
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments if arguments is not None else {}},
        }
    )
    assert isinstance(resp, dict) and "result" in resp, resp
    res = resp["result"]
    return bool(res["isError"]), json.loads(res["content"][0]["text"])


def _brute_portfolio_mps(
    assets: list[dict[str, Any]],
    *,
    target_k: int | None,
    risk_matrix: list[list[float]],
    conflict_pairs: list[tuple[int, int]],
    max_per_sector: int,
    risk_weight: float = 1.0,
) -> tuple[float, list[int]]:
    n = len(assets)
    conflict_set = {(min(u, v), max(u, v)) for u, v in conflict_pairs}
    best_obj = -math.inf
    best_sel: list[int] = []
    ks = [target_k] if target_k is not None else list(range(n + 1))
    for k in ks:
        for combo in itertools.combinations(range(n), k):
            sel_set = set(combo)
            if any(u in sel_set and v in sel_set for u, v in conflict_set):
                continue
            counts: dict[str, int] = {}
            ok = True
            for idx in combo:
                sec = assets[idx].get("sector")
                if sec is not None:
                    counts[sec] = counts.get(sec, 0) + 1
                    if counts[sec] > max_per_sector:
                        ok = False
                        break
            if not ok:
                continue
            gross = sum(assets[i]["expected_return"] for i in combo)
            risk = risk_weight * sum(risk_matrix[i][j] for i in combo for j in combo)
            net = gross - risk
            if net > best_obj:
                best_obj = net
                best_sel = list(combo)
    return best_obj, best_sel


# ---------------------------------------------------------------------------
# 1. Zero-malloc tANS-11 caller-scratch APIs
# ---------------------------------------------------------------------------


def test_tans11_scratch_c99_parity_alignment_errors_and_zero_malloc(tmp_path: Path) -> None:
    c_src = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime/xl_tans11.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

extern void *__real_malloc(size_t size);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void __real_free(void *ptr);

static long g_heap_calls = 0;

void *__wrap_malloc(size_t size) {
    g_heap_calls++;
    return __real_malloc(size);
}
void *__wrap_calloc(size_t nmemb, size_t size) {
    g_heap_calls++;
    return __real_calloc(nmemb, size);
}
void __wrap_free(void *ptr) {
    g_heap_calls++;
    __real_free(ptr);
}

static void check_case(const uint8_t *data, size_t len, size_t out_cap_override, size_t misalign) {
    size_t bound = xl_tans11_bound(len);
    size_t comp_len_heap = 0, comp_len_sc = 0;
    uint8_t *comp_heap = (uint8_t *)__real_malloc(bound);
    uint8_t *comp_sc = (uint8_t *)__real_malloc(bound);
    size_t c_sz = xl_tans11_compress_scratch_size(len);
    uint8_t *c_raw = (uint8_t *)__real_malloc(c_sz + 16u);
    void *c_scratch = c_raw + misalign;
    int rc;

    CHECK(comp_heap != NULL && comp_sc != NULL && c_raw != NULL);
    CHECK(c_sz > 0u);

    rc = xl_tans11_compress(data, len, comp_heap, bound, &comp_len_heap);
    CHECK(rc == XL_TANS11_OK);

    g_heap_calls = 0;
    rc = xl_tans11_compress_with_scratch(data, len, comp_sc, bound, &comp_len_sc, c_scratch, c_sz);
    CHECK(rc == XL_TANS11_OK);
    CHECK(g_heap_calls == 0);
    CHECK(comp_len_sc == comp_len_heap);
    CHECK(memcmp(comp_sc, comp_heap, comp_len_heap) == 0);

    /* Short scratch and NULL scratch -> -28 (ENOSPC) */
    if (len > 0u) {
        size_t sent = 9999u;
        CHECK(xl_tans11_compress_with_scratch(data, len, comp_sc, bound, &sent, NULL, 0u) == -28);
        CHECK(sent == 9999u);
        CHECK(xl_tans11_compress_with_scratch(data, len, comp_sc, bound, &sent, c_scratch, c_sz - 1u) == -28);
        CHECK(sent == 9999u);
    }

    size_t out_cap = (out_cap_override >= len) ? out_cap_override : len;
    uint8_t *dec_heap = (uint8_t *)__real_malloc(out_cap + 1u);
    uint8_t *dec_sc = (uint8_t *)__real_malloc(out_cap + 1u);
    size_t dec_len_heap = 0, dec_len_sc = 0;
    size_t d_sz = xl_tans11_decompress_scratch_size(comp_len_sc, out_cap);
    uint8_t *d_raw = (uint8_t *)__real_malloc(d_sz + 16u);
    void *d_scratch = d_raw + misalign;

    CHECK(dec_heap != NULL && dec_sc != NULL && d_raw != NULL && d_sz > 0u);
    rc = xl_tans11_decompress(comp_heap, comp_len_heap, dec_heap, out_cap, &dec_len_heap);
    CHECK(rc == XL_TANS11_OK && dec_len_heap == len);

    g_heap_calls = 0;
    rc = xl_tans11_decompress_with_scratch(
        comp_sc, comp_len_sc, dec_sc, out_cap, &dec_len_sc, d_scratch, d_sz);
    CHECK(rc == XL_TANS11_OK);
    CHECK(g_heap_calls == 0);
    CHECK(dec_len_sc == len);
    if (len > 0u) {
        CHECK(memcmp(dec_sc, dec_heap, len) == 0);
        CHECK(memcmp(dec_sc, data, len) == 0);
    }

    CHECK(xl_tans11_decompress_with_scratch(
        comp_sc, comp_len_sc, dec_sc, out_cap, &dec_len_sc, NULL, 0u) == -28);
    CHECK(xl_tans11_decompress_with_scratch(
        comp_sc, comp_len_sc, dec_sc, out_cap, &dec_len_sc, d_scratch, d_sz - 1u) == -28);

    __real_free(d_raw);
    __real_free(dec_sc);
    __real_free(dec_heap);
    __real_free(c_raw);
    __real_free(comp_sc);
    __real_free(comp_heap);
}

int main(void) {
    static const size_t lens[] = {0u, 1u, 2u, 7u, 8u, 9u, 13u, 64u, 65u, 513u, 4096u};
    uint8_t buf[4096];
    uint8_t cst[257];
    uint8_t all256[515];
    size_t i;

    for (i = 0u; i < sizeof(buf); i++) {
        buf[i] = (uint8_t)((i * 37u + (i >> 3) * 13u) & 0xFFu);
    }
    memset(cst, 0x42, sizeof(cst));
    for (i = 0u; i < sizeof(all256); i++) {
        all256[i] = (uint8_t)(i & 0xFFu);
    }

    /* Check overflow guards */
    CHECK(xl_tans11_compress_scratch_size(SIZE_MAX) == 0u);
    CHECK(xl_tans11_compress_scratch_size((size_t)XL_TANS11_MAX_INPUT + 1u) == 0u);
    CHECK(xl_tans11_decompress_scratch_size(SIZE_MAX, 64u) == 0u);
    CHECK(xl_tans11_decompress_scratch_size(64u, SIZE_MAX) == 0u);
    {
        uint8_t dummy[16] = {0};
        size_t out_len = 0u;
        CHECK(xl_tans11_decompress_with_scratch(dummy, 8u, dummy, SIZE_MAX, &out_len, dummy, 16u) == -28);
        CHECK(xl_tans11_compress_with_scratch(NULL, 0u, dummy, xl_tans11_bound(0u), &out_len, NULL, 0u) == -28);
    }

    for (i = 0u; i < sizeof(lens) / sizeof(lens[0]); i++) {
        size_t mis = (i % 4u) ? (i % 4u) * 2u - 1u : 0u; /* 0, 1, 3, 5 */
        check_case(buf, lens[i], 0u, mis);
    }
    /* Non-multiple-of-8 frame decoded with multiple-of-8 out_cap */
    check_case(buf, 13u, 16u, 3u);
    check_case(buf, 13u, 64u, 1u);
    /* Constant frame & full 256-symbol alphabet */
    check_case(cst, sizeof(cst), 264u, 7u);
    check_case(all256, sizeof(all256), 520u, 5u);

    puts("TANS11_SCRATCH_OK");
    return 0;
}
"""
    src_path = tmp_path / "test_tans_scratch.c"
    bin_path = tmp_path / "test_tans_scratch"
    src_path.write_text(c_src, encoding="utf-8")

    compile_proc = subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-DNDEBUG",
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
            "-I",
            str(ROOT),
            str(src_path),
            "-Wl,--wrap=malloc",
            "-Wl,--wrap=calloc",
            "-Wl,--wrap=free",
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, compile_proc.stderr
    run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0, run_proc.stdout + run_proc.stderr
    assert run_proc.stdout.strip() == "TANS11_SCRATCH_OK"

    # Legacy caller including xl_tans11.h must still compile warning-free under -Werror
    legacy_c = tmp_path / "legacy.c"
    legacy_so = tmp_path / "legacy.so"
    legacy_c.write_text(
        '#include "runtime/xl_tans11.h"\n'
        "int wrap_c(const uint8_t *s, size_t n, uint8_t *o, size_t c, size_t *ol) {\n"
        "  (void)(&xl_tans11_decompress);\n"
        "  return xl_tans11_compress(s, n, o, c, ol);\n"
        "}\n",
        encoding="utf-8",
    )
    leg_proc = subprocess.run(
        [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-DNDEBUG",
            "-shared",
            "-fPIC",
            "-I",
            str(ROOT),
            str(legacy_c),
            "-o",
            str(legacy_so),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert leg_proc.returncode == 0, leg_proc.stderr


# ---------------------------------------------------------------------------
# 2. Portfolio max_per_sector > 1 exact binary slack-bit encoding
# ---------------------------------------------------------------------------


def test_bounded_slack_weights_exact_coverage() -> None:
    for cap in range(2, 17):
        ws = _bounded_slack_weights(cap)
        assert len(ws) == cap.bit_length(), (cap, ws)
        assert sum(ws) == cap, (cap, ws)
        covered = {
            sum(w for w, bit in zip(ws, bits) if bit)
            for bits in itertools.product((0, 1), repeat=len(ws))
        }
        assert covered == set(range(cap + 1)), (cap, ws, covered)


def test_portfolio_max_per_sector_2_and_3_exact_and_receipt() -> None:
    assets = [
        {"id": "T0", "expected_return": 10.0, "sector": "tech"},
        {"id": "T1", "expected_return": 9.5, "sector": "tech"},
        {"id": "T2", "expected_return": 9.0, "sector": "tech"},
        {"id": "T3", "expected_return": 8.5, "sector": "tech"},
        {"id": "F0", "expected_return": 8.0, "sector": "fin"},
        {"id": "F1", "expected_return": 7.5, "sector": "fin"},
        {"id": "F2", "expected_return": 7.0, "sector": "fin"},
        {"id": "H0", "expected_return": 6.0, "sector": "health"},
    ]
    n = len(assets)
    risk = [[0.0] * n for _ in range(n)]
    for i in range(n):
        risk[i][i] = 0.1 * (i + 1)
        for j in range(i + 1, n):
            risk[i][j] = risk[j][i] = 0.05 if (i + j) % 2 == 0 else 0.02
    conflicts = [(0, 4)]

    # max_per_sector = 2 with target_k = 4
    r2 = optimize_portfolio(
        assets,
        target_k=4,
        risk_matrix=risk,
        conflict_pairs=conflicts,
        max_per_sector=2,
        sign_seed_hex=_SEED_HEX,
    )
    bf2_obj, _ = _brute_portfolio_mps(
        assets, target_k=4, risk_matrix=risk, conflict_pairs=conflicts, max_per_sector=2
    )
    assert r2["certified"] is True
    assert r2["audit"]["feasible"] is True
    assert r2["audit"]["max_per_sector"] == 2
    assert r2["audit"]["sector_cap_violated"] == 0
    assert r2["audit"]["slack_vars_added"] == 4  # tech (2) + fin (2); health |S|=1 needs 0
    assert len(r2["decision"]["selected_bits"]) == n
    assert r2["solver"]["n"] == n + 4
    assert math.isclose(r2["audit"]["net_objective"], bf2_obj, rel_tol=1e-9, abs_tol=1e-9)
    ver2 = verify_receipt(r2)
    assert ver2 == {
        "ok": True,
        "schema": "xl.mind.vertical.receipt.v1",
        "digest_ok": True,
        "signature_ok": True,
        "errors": [],
    }

    # max_per_sector = 3 with target_k = 5 (fin has |S|=3 <= 3 so only tech gets slack bits!)
    r3 = optimize_portfolio(
        assets,
        target_k=5,
        risk_matrix=risk,
        conflict_pairs=conflicts,
        max_per_sector=3,
        sign_seed_hex=_SEED_HEX,
    )
    bf3_obj, _ = _brute_portfolio_mps(
        assets, target_k=5, risk_matrix=risk, conflict_pairs=conflicts, max_per_sector=3
    )
    assert r3["certified"] is True
    assert r3["audit"]["feasible"] is True
    assert r3["audit"]["max_per_sector"] == 3
    assert r3["audit"]["sector_cap_violated"] == 0
    assert r3["audit"]["slack_vars_added"] == 2  # tech (2) only
    assert math.isclose(r3["audit"]["net_objective"], bf3_obj, rel_tol=1e-9, abs_tol=1e-9)
    assert verify_receipt(r3)["ok"] is True

    # max_per_sector = 4 where optimal count in tech is 2 (tests [1, 2, 1] has no gap at 2!)
    assets4 = [
        {"id": "T0", "expected_return": 10.0, "sector": "tech"},
        {"id": "T1", "expected_return": 9.0, "sector": "tech"},
        {"id": "T2", "expected_return": -5.0, "sector": "tech"},
        {"id": "T3", "expected_return": -5.0, "sector": "tech"},
        {"id": "T4", "expected_return": -5.0, "sector": "tech"},
    ]
    r4 = optimize_portfolio(assets4, target_k=None, max_per_sector=4)
    assert r4["certified"] is True
    assert r4["audit"]["feasible"] is True
    assert r4["decision"]["selected_ids"] == ["T0", "T1"]
    assert r4["audit"]["slack_vars_added"] == 3
    assert verify_receipt(r4)["ok"] is True


def test_portfolio_sector_cap_infeasible_overflow_and_legacy_compat() -> None:
    # Infeasible: 4 assets all in sector "tech", target_k=3, max_per_sector=2
    assets = [{"id": f"A{i}", "expected_return": float(10 - i), "sector": "tech"} for i in range(4)]
    rec = optimize_portfolio(assets, target_k=3, max_per_sector=2)
    assert rec["certified"] is True
    assert rec["audit"]["max_per_sector"] == 2
    assert rec["audit"]["sector_cap_violated"] > 0
    assert rec["audit"]["feasible"] is False
    assert verify_receipt(rec)["ok"] is True

    # Tamper sector_cap_violated negative / feasible mismatch / solver.n mismatch -> verifier rejects
    bad = copy.deepcopy(rec)
    bad["audit"]["sector_cap_violated"] = -1
    unsigned = {k: v for k, v in bad.items() if k not in ("decision_sha256", "signature")}
    bad["decision_sha256"] = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert verify_receipt(bad)["ok"] is False

    bad2 = copy.deepcopy(rec)
    bad2["audit"]["feasible"] = True
    assert verify_receipt(bad2)["ok"] is False

    bad_n = copy.deepcopy(rec)
    bad_n["solver"]["n"] = bad_n["audit"]["num_items"]  # omits slack_vars_added
    unsigned_n = {k: v for k, v in bad_n.items() if k not in ("decision_sha256", "signature")}
    bad_n["decision_sha256"] = hashlib.sha256(
        json.dumps(unsigned_n, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert verify_receipt(bad_n)["ok"] is False

    # Overflow n + total_slack > _MAX_N (256)
    big = [{"id": f"B{i}", "expected_return": 1.0, "sector": "s" if i < 5 else None} for i in range(255)]
    with pytest.raises(ValueError, match="256"):
        optimize_portfolio(big, max_per_sector=3)

    # Legacy max_per_sector=None receipt remains valid and has no slack keys
    r_none = optimize_portfolio(assets, target_k=2, max_per_sector=None)
    assert "max_per_sector" not in r_none["audit"]
    assert "sector_cap_violated" not in r_none["audit"]
    assert "slack_vars_added" not in r_none["audit"]
    assert verify_receipt(r_none)["ok"] is True

    # Synthesized pre-v2.7 max_per_sector=1 receipt without new audit fields stays valid
    r_legacy = optimize_portfolio(
        [{"id": "A", "expected_return": 5.0, "sector": "s"}, {"id": "B", "expected_return": 3.0, "sector": "s"}],
        max_per_sector=1,
    )
    r_legacy["audit"].pop("max_per_sector", None)
    r_legacy["audit"].pop("sector_cap_violated", None)
    unsigned_leg = {k: v for k, v in r_legacy.items() if k not in ("decision_sha256", "signature")}
    r_legacy["decision_sha256"] = hashlib.sha256(
        json.dumps(unsigned_leg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert verify_receipt(r_legacy)["ok"] is True


# ---------------------------------------------------------------------------
# 3. MCP 12th tool (xl_mind_check_xl), 4th resource, 3rd prompt
# ---------------------------------------------------------------------------


def test_mcp_check_xl_valid_errors_and_no_numpy() -> None:
    srv = mcp_mind.McpMindServer()

    good_src = """
struct Vec {
    x: f32,
    y: f32,
}

@export @pure @no_alloc @no_io
fn add_scaled(a: f32[8], b: f32[8], out: f32[8], s: f32) {
    for i in 0..8 {
        out[i] = a[i] + s * b[i];
    }
}
"""
    is_err, res = _call_tool(srv, "xl_mind_check_xl", {"source": good_src, "filename": "demo.xl"})
    assert not is_err
    assert res["ok"] is True
    assert res["error_count"] == 0
    assert res["errors"] == []
    assert len(res["structs"]) == 1 and res["structs"][0]["name"] == "Vec"
    assert len(res["exports"]) == 1
    exp = res["exports"][0]
    assert exp["name"] == "add_scaled"
    assert exp["pure"] is True
    assert exp["no_alloc"] is True
    assert exp["no_io"] is True
    assert exp["inferred_zero_alloc"] is True
    assert exp["inferred_zero_io"] is True
    assert exp["inferred_pure"] is True

    # Lex error
    is_err, lex_bad = _call_tool(srv, "xl_mind_check_xl", {"source": "fn bad() { let s = \"unterminated"})
    assert not is_err
    assert lex_bad["ok"] is False
    assert lex_bad["error_count"] == 1
    assert {"line", "col", "message"} <= set(lex_bad["errors"][0].keys())

    # Parse error
    is_err, parse_bad = _call_tool(srv, "xl_mind_check_xl", {"source": "fn broken( { }"})
    assert not is_err
    assert parse_bad["ok"] is False
    assert parse_bad["error_count"] >= 1

    # Type error
    type_src = '@export fn bad_ret() -> i32 { return "oops"; }'
    is_err, type_bad = _call_tool(srv, "xl_mind_check_xl", {"source": type_src})
    assert not is_err
    assert type_bad["ok"] is False
    assert type_bad["error_count"] >= 1

    # Zero NumPy check via subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys, json; sys.path.insert(0, {str(ROOT)!r}); "
                "sys.modules['numpy'] = None; "
                "from xlc_core import mcp_mind; "
                "srv = mcp_mind.McpMindServer(); "
                "r = srv.handle_message({'jsonrpc':'2.0','id':1,'method':'tools/call',"
                "'params':{'name':'xl_mind_check_xl','arguments':{'source':'@export @pure fn f(x: f32) -> f32 { return x; }'}}}); "
                "d = json.loads(r['result']['content'][0]['text']); "
                "assert d['ok'] is True and len(d['exports']) == 1; "
                "print('NO_NUMPY_CHECK_XL_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() == "NO_NUMPY_CHECK_XL_OK"


def test_mcp_lean_proofs_resource_and_se3_motion_audit_prompt() -> None:
    srv = mcp_mind.McpMindServer()

    r_read = srv.handle_message(
        {"jsonrpc": "2.0", "id": 10, "method": "resources/read", "params": {"uri": "xl-mind://lean-proofs"}}
    )
    assert isinstance(r_read, dict) and "result" in r_read
    data = json.loads(r_read["result"]["contents"][0]["text"])
    assert data["available"] is True
    assert data["toolchain"] == "leanprover/lean4:v4.16.0"
    assert data["imports_count"] == 0
    assert data["forbidden_keywords_clean"] is True
    assert data["forbidden_keyword_hits"] == []
    thm = data["theorems"]
    assert thm["total"] == thm["public"] + thm["private"]
    assert thm["total"] >= 97

    p_get = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "prompts/get",
            "params": {"name": "se3_motion_audit", "arguments": {"scenario": "arm_grasp", "horizon": "8"}},
        }
    )
    assert isinstance(p_get, dict) and "result" in p_get
    text = p_get["result"]["messages"][0]["content"]["text"]
    for token in (
        "xl_mind_doctor",
        "xl_mind_plan_se3",
        "emit_receipt=true",
        "xl_mind_verify_receipt",
        "max_ortho_err",
        "latent_norm_drift",
        "arm_grasp",
    ):
        assert token in text, f"Missing {token!r} in se3_motion_audit prompt"
