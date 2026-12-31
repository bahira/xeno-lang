#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CI-safe tests for notebooks/xeno_neuro_agent.py (pure NumPy + gcc, zero torch/network)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
for _p in (str(REPO_ROOT), str(NOTEBOOKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import xeno_neuro_agent as xna  # noqa: E402


def _repo_tree_snapshot(root: Path) -> set[tuple[str, int]]:
    """Capture relative file paths and mtimes (ns), skipping .git and __pycache__."""
    snap: set[tuple[str, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in (".git", "__pycache__", ".pytest_cache")
        ]
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            snap.add((str(p.relative_to(root)), int(st.st_mtime_ns)))
    return snap


def test_offline_neuro_agent_end_to_end_and_repo_hygiene() -> None:
    before = _repo_tree_snapshot(REPO_ROOT)
    res = xna.run_agent(offline=True, hf_model=None, json_out=None)
    after = _repo_tree_snapshot(REPO_ROOT)
    assert after == before, f"repo tree modified during offline run: {after ^ before}"

    assert res["mode"] == "offline"
    assert res["total_elapsed_s"] < 30.0

    # 90-instance benchmark across portfolio, placement, scheduling x NQ={16,20,24}
    bench = res["offline_benchmark"]
    assert bench["total_instances"] == 90
    sm = bench["summary"]
    assert sm["bnb_certified"] == 90
    assert sm["bnb_feasible"] == 90
    assert sm["bnb_certified_rate"] == 1.0
    assert sm["bnb_feasible_rate"] == 1.0
    assert sm["greedy_beats_bnb"] == 0
    assert sm["ls16_beats_bnb"] == 0
    assert sm["bnb_nq24_mean_ms"] < 6.0
    assert sm["bnb_nq24_max_ms"] < 6.0
    # Ensure problems are genuinely non-trivial for linear-score greedy.
    assert sm["greedy_feasible"] < 90

    for dom in xna.DOMAINS:
        d_stats = bench["per_domain"][dom]
        assert d_stats["count"] == 30
        assert d_stats["bnb_certified"] == 30
        assert d_stats["bnb_feasible"] == 30
        assert d_stats["by_nq"]["24"]["bnb_max_ms"] < 6.0

    # Offline System-1: XLQ8HModel + xlvks-v2 Q4-SPEAR + O(1) KVCowFork
    s1 = res["offline_system1_trace"]
    cfg = s1["config"]
    assert (cfg["D"], cfg["NH"], cfg["NKV"], cfg["HD"], cfg["FF"], cfg["V"], cfg["NL"]) == (
        128,
        2,
        2,
        64,
        256,
        64,
        2,
    )
    assert s1["sys_logits_finite"] is True
    kv = s1["kv_snap_q4_spear"]
    assert kv["format"] == "xlvks-v2"
    assert kv["codec"] == "q4_spear"
    assert kv["kv_pack_ratio"] > 7.0
    assert kv["file_compression_ratio"] > 4.0
    assert s1["kv_restore_ref_k_cos"] > 0.99
    assert s1["kv_restore_ref_v_cos"] > 0.99
    assert len(s1["branches"]) == 3
    for br in s1["branches"]:
        assert br["root_kv_intact"] is True
        assert br["bnb_certified"] == 1
        assert br["bnb_feasible"] is True
        assert br["bnb_elapsed_ms"] < 6.0


def test_tool_call_parser_honesty() -> None:
    good = '{"tool":"qubo_bnb","domain":"portfolio","nq":24,"target":12}'
    p_good = xna.parse_tool_call_honest(good, "portfolio", 24, 12)
    assert p_good["json_parse_ok"] is True
    assert p_good["parser_used"] == "direct_json"
    assert p_good["parsed_call"]["domain"] == "portfolio"

    bad = "I recommend picking the top assets carefully."
    p_bad = xna.parse_tool_call_honest(bad, "placement", 24, 12)
    assert p_bad["json_parse_ok"] is False
    assert p_bad["parser_used"] == "deterministic_schema_fallback"
    assert p_bad["parsed_call"]["domain"] == "placement"

    wrong_target = '{"tool":"qubo_bnb","domain":"scheduling","nq":24,"target":8}'
    p_wt = xna.parse_tool_call_honest(wrong_target, "scheduling", 24, 12)
    assert p_wt["json_parse_ok"] is False
    assert p_wt["parser_used"] == "deterministic_schema_fallback"


def test_missing_hf_cache_fails_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="local_files_only"):
        xna._resolve_local_hf_snapshot("Qwen/Qwen3-0.6B")
