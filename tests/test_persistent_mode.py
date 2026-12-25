"""Falsification tests for native Xeno-lang XL Persistent Mode v2.0 & XVM v5."""

import ctypes
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import xlc  # noqa: E402
from persistent_runner import (  # noqa: E402
    ARENA_SLOTS,
    HIST_N,
    N_STRAT,
    FalsifierOracle,
    ParetoFrontierArchive,
    PersistentClock,
    Strategy,
    XVMPersistentArena,
    XenoPersistentEngine,
    compile_persistent_engine,
    load_persistent_manifest,
    parse_deadline,
    verify_wal_chain,
)


def test_parse_deadline_units():
    assert parse_deadline("24h") == 86400.0
    assert parse_deadline("30m") == 1800.0
    assert parse_deadline("10s") == 10.0
    assert parse_deadline("250ms") == 0.25
    assert parse_deadline(5.5) == 5.5
    with pytest.raises(ValueError):
        parse_deadline("0s")
    with pytest.raises(ValueError):
        parse_deadline("forever")


def test_xlc_persistent_attribute_and_manifest():
    src = """
@export
@persistent(86400)
fn p_default_24h(x: f64) -> f64 {
  return x
}

@export
@persistent
fn p_bare(x: f64) -> f64 {
  return x + 1.0
}
"""
    code, manifest = xlc.compile_source(src)
    assert "#define XL_PERSISTENT_P_DEFAULT_24H_DEADLINE_S 86400" in code
    assert "#define XL_PERSISTENT_P_BARE_DEADLINE_S 86400" in code
    by_name = {m["name"]: m for m in manifest}
    assert by_name["p_default_24h"]["persistent"] == {"deadline_s": 86400.0}
    assert by_name["p_bare"]["persistent"] == {"deadline_s": 86400.0}

    for bad in (
        "@export\n@persistent(0)\nfn f(x: f64) -> f64 { return x }\n",
        "@export\n@persistent(-5)\nfn f(x: f64) -> f64 { return x }\n",
        "@export\n@persistent(1, 2)\nfn f(x: f64) -> f64 { return x }\n",
    ):
        with pytest.raises(xlc.XLError):
            xlc.compile_source(bad)


def test_xl_compiled_kernels_exact_parity(tmp_path: Path):
    lib, so_path = compile_persistent_engine(out_dir=tmp_path)
    assert so_path.exists()
    manifest = load_persistent_manifest(so_path)
    assert len(manifest) >= 10
    by_name = {m["name"]: m for m in manifest}
    assert "persistent_tournament_best_i32" in by_name
    assert by_name["persistent_clock_phase_i32"]["persistent"] == {"deadline_s": 86400.0}

    # 1. clock_phase_i32
    assert lib.xl_persistent_clock_phase_i32(0.0, 0.0, 0, 5) == 4
    assert lib.xl_persistent_clock_phase_i32(100.0, 100.0, 0, 5) == 4
    assert lib.xl_persistent_clock_phase_i32(95.0, 100.0, 0, 5) == 3  # SAFE_LAND
    assert lib.xl_persistent_clock_phase_i32(80.0, 100.0, 0, 5) == 2  # VERIFY_HARDEN
    assert lib.xl_persistent_clock_phase_i32(10.0, 100.0, 0, 5) == 0  # EXPLORE
    assert lib.xl_persistent_clock_phase_i32(50.0, 100.0, 8, 5) == 0  # plateau -> EXPLORE
    assert lib.xl_persistent_clock_phase_i32(50.0, 100.0, 1, 5) == 1  # EXPLOIT

    # 2. ucb1_select_i32
    r_unv = (ctypes.c_double * N_STRAT)(1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v_unv = (ctypes.c_int32 * N_STRAT)(3, 0, 2, 0, 0, 0, 0, 0)
    assert lib.xl_persistent_ucb1_select_i32(r_unv, v_unv, 3, 5, 1.414) == 1

    rewards = [2.0, 9.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    visits = [10, 10, 10, 0, 0, 0, 0, 0]
    got_arm = lib.xl_persistent_ucb1_select_i32(
        (ctypes.c_double * N_STRAT)(*rewards),
        (ctypes.c_int32 * N_STRAT)(*visits),
        3,
        30,
        1.414,
    )
    assert got_arm == 1

    # 3. pareto_accept_i32 (strict monotone champion gate)
    assert lib.xl_persistent_pareto_accept_i32(99.0, 0.1, 1.0, 1.0, 1e-4, 0) == 0
    assert lib.xl_persistent_pareto_accept_i32(1.5, 0.8, 1.0, 1.0, 1e-4, 1) == 1
    assert lib.xl_persistent_pareto_accept_i32(1.5, 1.2, 1.0, 1.0, 1e-4, 1) == 2
    assert lib.xl_persistent_pareto_accept_i32(1.0, 0.90, 1.0, 1.0, 1e-4, 1) == 3
    assert lib.xl_persistent_pareto_accept_i32(0.99, 0.5, 1.0, 1.0, 1e-4, 1) == 0

    # 4. stagnation_slope_f64
    hist = [1.0, 1.5, 2.0, 2.5, 3.0] + [0.0] * (HIST_N - 5)
    slope = lib.xl_persistent_stagnation_slope_f64((ctypes.c_double * HIST_N)(*hist), 5)
    assert abs(slope - 0.5) < 1e-12
    assert lib.xl_persistent_stagnation_slope_f64((ctypes.c_double * HIST_N)(*hist), 1) == 0.0

    # 5. xvm_arena_evict_i32 (pinned champion NEVER evicted even if oldest)
    ages = [99999.0, 10.0, 5.0] + [0.0] * (ARENA_SLOTS - 3)
    deltas = [0.001, 0.01, 0.5] + [0.0] * (ARENA_SLOTS - 3)
    pins = [1, 0, 0] + [1] * (ARENA_SLOTS - 3)
    victim = lib.xl_persistent_xvm_arena_evict_i32(
        (ctypes.c_float * ARENA_SLOTS)(*ages),
        (ctypes.c_float * ARENA_SLOTS)(*deltas),
        (ctypes.c_int32 * ARENA_SLOTS)(*pins),
        3,
        0.1,
    )
    assert victim == 1
    assert (
        lib.xl_persistent_xvm_arena_evict_i32(
            (ctypes.c_float * ARENA_SLOTS)(*ages),
            (ctypes.c_float * ARENA_SLOTS)(*deltas),
            (ctypes.c_int32 * ARENA_SLOTS)(*([1] * ARENA_SLOTS)),
            3,
            0.1,
        )
        == -1
    )

    # 6. budget_pace_f64
    rem = lib.xl_persistent_budget_pace_f64(10.0, 100.0, 0.5)
    assert math.isclose(rem, 180.0, rel_tol=1e-12)
    assert lib.xl_persistent_budget_pace_f64(105.0, 100.0, 0.5) == 0.0

    # 7. pareto_dominates_i32
    assert lib.xl_persistent_pareto_dominates_i32(1.5, 0.8, 1.0, 1.0) == 1
    assert lib.xl_persistent_pareto_dominates_i32(1.0, 0.8, 1.0, 1.0) == 1
    assert lib.xl_persistent_pareto_dominates_i32(1.0, 1.0, 1.0, 1.0) == 0
    assert lib.xl_persistent_pareto_dominates_i32(1.5, 1.2, 1.0, 1.0) == 0

    # 8. restart_temp_f64 (spikes on plateau, cools to 0 at progress >= 0.75)
    assert lib.xl_persistent_restart_temp_f64(3, 5, 0.4) == 0.0
    assert lib.xl_persistent_restart_temp_f64(20, 5, 0.75) == 0.0
    t_mid = lib.xl_persistent_restart_temp_f64(6, 5, 0.5)
    assert math.isclose(t_mid, (2.0 / 5.0) * 0.5, rel_tol=1e-12)
    t_cap = lib.xl_persistent_restart_temp_f64(100, 5, 0.25)
    assert math.isclose(t_cap, 2.0 * 0.75, rel_tol=1e-12)

    # 9. branch_score_f64
    assert math.isclose(lib.xl_persistent_branch_score_f64(1.0, 2.0, 0.1, 1), 0.8, rel_tol=1e-12)
    assert lib.xl_persistent_branch_score_f64(10.0, 0.1, 0.1, 0) <= -1.0e29

    # 10. should_launch_step_i32
    assert lib.xl_persistent_should_launch_step_i32(10.0, 100.0, 5.0, 10.0) == 1
    assert lib.xl_persistent_should_launch_step_i32(90.0, 100.0, 5.0, 10.0) == 0
    assert lib.xl_persistent_should_launch_step_i32(10.0, 0.0, 1.0, 1.0) == 0


def test_xvm_v5_compressed_arena_ram_cap_and_tamper_trap(tmp_path: Path):
    lib, _ = compile_persistent_engine(out_dir=tmp_path)
    arena = XVMPersistentArena(lib, max_slots=8, ram_budget_bytes=20000, decay=0.05)

    champ_payload = {"tag": "champ", "blob": "A" * 5000}
    champ = arena.put("champ", 1.0, 0.5, 1.0, champ_payload, elapsed_s=0.0, pin=True)

    cold_ids = []
    for i in range(10):
        slot = arena.put(f"cand_{i}", 0.5 + i * 0.01, 1.0, 0.01, {"tag": f"cand_{i}", "blob": "B" * 5000}, elapsed_s=float(i + 1), pin=False)
        cold_ids.append(slot.slot_id)

    st = arena.stats()
    assert st["hot_bytes"] <= 20000
    assert st["cold_slots"] == 11
    assert st["compression_ratio"] < 0.3
    assert st["evictions"] > 0
    # Pinned champion MUST remain hot and immune to eviction.
    assert any(s.pinned and s.slot_id == champ.slot_id for s in arena.hot)

    # Cold restore is bit-exact.
    restored = arena.restore(cold_ids[0])
    assert restored == {"tag": "cand_0", "blob": "B" * 5000}

    # Flip 1 bit inside cold compressed slab -> ValueError checksum trap.
    comp, sha, raw_len, meta = arena._cold[cold_ids[0]]
    corrupt = bytes([comp[len(comp) // 2] ^ 0x01]) + comp[len(comp) // 2 + 1 :]
    arena._cold[cold_ids[0]] = (comp[: len(comp) // 2] + corrupt, sha, raw_len, meta)
    with pytest.raises(ValueError, match="checksum mismatch"):
        arena.restore(cold_ids[0])


def test_pareto_frontier_archive_non_dominated(tmp_path: Path):
    lib, _ = compile_persistent_engine(out_dir=tmp_path)
    pf = ParetoFrontierArchive(lib)
    assert pf.add(1.0, 1.0, "base", "h1", 1) is True
    assert pf.add(0.9, 1.2, "dominated", "h2", 2) is False
    assert pf.add(1.2, 1.5, "high_score_costly", "h3", 3) is True
    assert pf.add(0.8, 0.5, "cheap_lower_score", "h4", 4) is True
    assert len(pf.entries) == 3
    # New point dominates both (1.0, 1.0) and (0.8, 0.5)? Score 1.1 >= both, cost 0.4 <= both.
    assert pf.add(1.1, 0.4, "dominator", "h5", 5) is True
    labels = [e.label for e in pf.entries]
    assert labels == ["high_score_costly", "dominator"]


def test_falsifier_oracle_exhaustive_and_blocks_false_champion(tmp_path: Path):
    oracle = FalsifierOracle(
        [
            ("no_nan_tag", lambda p, s, c: "nan" not in str(p)),
            ("min_score", lambda p, s, c: s >= 0.5),
            ("max_cost", lambda p, s, c: c <= 2.0),
        ]
    )
    ok, fails = oracle.evaluate({"v": "nan"}, 0.2, 5.0)
    assert not ok
    assert fails == ["no_nan_tag", "min_score", "max_cost"]

    eng = XenoPersistentEngine(
        deadline="5s",
        strategies=[
            Strategy("liar_high_score", lambda s, _p, _c: (99.0, 9.0, {"v": "nan"}, True)),
            Strategy("honest", lambda s, _p, _c: (0.8, 1.0, {"v": "ok", "s": s}, True)),
        ],
        falsifier=oracle,
        build_dir=tmp_path,
    )
    res = eng.run(max_steps=8)
    assert res["champion_verified"] is True
    assert eng.champion_payload["v"] == "ok"
    assert res["champion_score"] == 0.8


def test_speculative_branch_tournament_isolation(tmp_path: Path):
    def mutating_loser(_step, _phase, snap):
        if isinstance(snap, dict):
            snap["items"].append("CORRUPTED_BY_LOSER")
        return 0.5, 1.0, snap, True

    def clean_winner(_step, _phase, snap):
        out = {"items": list(snap["items"]) + ["GOOD"]}
        return 1.2, 0.9, out, True

    def broken_high_score(_step, _phase, snap):
        return 99.0, 0.1, {"items": ["BAD"]}, False

    eng = XenoPersistentEngine(
        deadline="5s",
        strategies=[Strategy("seed", lambda s, _p, _c: (0.8, 1.0, {"items": ["BASE"]}, True))],
        risk_penalty=0.1,
        build_dir=tmp_path,
    )
    eng.run(max_steps=1)
    assert eng.champion_payload == {"items": ["BASE"]}

    tr = eng.run_tournament_round(
        branch_strategies=[
            Strategy("mutating_loser", mutating_loser),
            Strategy("clean_winner", clean_winner),
            Strategy("broken_high_score", broken_high_score),
        ]
    )
    assert tr["winner"] == "clean_winner"
    assert tr["committed"] is True
    assert eng.champion_payload == {"items": ["BASE", "GOOD"]}
    assert "CORRUPTED_BY_LOSER" not in eng.champion_payload["items"]


def test_hash_chained_wal_tamper_detection_and_resume(tmp_path: Path):
    journal = tmp_path / "chained.jsonl"
    strategies = [
        Strategy("a", lambda s, _p, _c: (0.5, 1.0, {"id": "a", "s": s}, True)),
        Strategy("b", lambda s, _p, _c: (0.9, 0.8, {"id": "b", "s": s}, True)),
    ]
    eng1 = XenoPersistentEngine(
        deadline="5s", strategies=strategies, journal_path=journal, build_dir=tmp_path
    )
    res1 = eng1.run(max_steps=6)
    ok, n_rec, err = verify_wal_chain(journal)
    assert ok and n_rec >= 7 and err is None

    eng2 = XenoPersistentEngine.resume_from_journal(
        journal, deadline="5s", strategies=strategies, verify_chain=True, build_dir=tmp_path
    )
    res2 = eng2.run(max_steps=12)
    assert res2["total_steps"] == 12
    assert res2["wal_head_sha256"] != res1["wal_head_sha256"]
    ok2, n_rec2, err2 = verify_wal_chain(journal)
    assert ok2 and n_rec2 > n_rec and err2 is None

    # Flip 1 byte in a middle record -> verify_wal_chain and resume must reject.
    lines = journal.read_text(encoding="utf-8").splitlines()
    mid = json.loads(lines[2])
    mid["cand_score"] = float(mid["cand_score"]) + 0.001
    lines[2] = json.dumps(mid, separators=(",", ":"))
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok_bad, _, err_bad = verify_wal_chain(journal)
    assert not ok_bad and "record_sha256 mismatch" in (err_bad or "")
    with pytest.raises(ValueError, match="WAL hash chain verification failed"):
        XenoPersistentEngine.resume_from_journal(
            journal, deadline="5s", strategies=strategies, verify_chain=True, build_dir=tmp_path
        )


def test_horizon_guard_prevents_deadline_overshoot(tmp_path: Path):
    import time as _time

    def _slow(s, _p, _c):
        _time.sleep(0.015)
        return 0.8, 1.0, {"s": s}, True

    eng = XenoPersistentEngine(
        deadline="1.0s",
        safety_margin_s=0.99,  # triggers early SAFE_LAND after first measured 15 ms step
        strategies=[Strategy("slow", _slow)],
        build_dir=tmp_path,
    )
    res = eng.run(max_steps=50)
    assert res["total_steps"] == 1
    assert res["safe_landed"] is True
    assert res["elapsed_s"] < 1.0


def test_end_to_end_deadline_run_and_safe_land(tmp_path: Path):
    calls = {"bad": 0, "good": 0, "weak": 0}

    def bad_arm(step, _phase, _champ):
        calls["bad"] += 1
        return 999.0, 0.1, {"arm": "bad", "step": step}, False

    def weak_arm(step, _phase, _champ):
        calls["weak"] += 1
        return 0.4, 2.0, {"arm": "weak", "step": step}, True

    def good_arm(step, _phase, _champ):
        calls["good"] += 1
        return 0.8 + min(0.1, step * 0.005), 0.9, {"arm": "good", "step": step}, True

    journal = tmp_path / "run.jsonl"
    eng = XenoPersistentEngine(
        deadline="0.35s",
        strategies=[
            Strategy("bad", bad_arm),
            Strategy("weak", weak_arm),
            Strategy("good", good_arm),
        ],
        arena_slots=4,
        journal_path=journal,
        build_dir=tmp_path,
    )
    res = eng.run(max_steps=40)
    assert res["backend"] == "xl-native"
    assert res["safe_landed"] is True
    assert res["champion_verified"] is True
    assert eng.champion_payload["arm"] == "good"
    assert res["champion_score"] >= 0.8
    assert res["evictions"] > 0
    assert res["arena_used"] <= 4
    assert res["pareto_frontier_size"] >= 1
    assert any(s.pinned and s.sha256 == res["champion_sha256"] for s in eng.arena)
    assert verify_wal_chain(journal)[0] is True
    print(
        f"persistent_e2e: steps={res['total_steps']} champ={res['champion_score']:.3f} "
        f"evictions={res['evictions']} pf={res['pareto_frontier_size']}"
    )


def test_wal_resume_preserves_champion_and_elapsed_time(tmp_path: Path):
    journal = tmp_path / "resume.jsonl"
    strategies = [
        Strategy("a", lambda s, _p, _c: (0.5, 1.0, {"id": "a", "s": s}, True)),
        Strategy("b", lambda s, _p, _c: (0.9, 0.8, {"id": "b", "s": s}, True)),
    ]
    eng1 = XenoPersistentEngine(
        deadline="5s", strategies=strategies, journal_path=journal, build_dir=tmp_path
    )
    res1 = eng1.run(max_steps=6)
    assert res1["champion_score"] == 0.9
    assert eng1.verify_champion()

    eng2 = XenoPersistentEngine.resume_from_journal(
        journal, deadline="5s", strategies=strategies, build_dir=tmp_path
    )
    assert eng2.total_steps == 6
    assert eng2.champion_score == 0.9
    assert eng2.champion_sha256 == res1["champion_sha256"]
    assert eng2.verify_champion()
    res2 = eng2.run(max_steps=12)
    assert res2["total_steps"] == 12
    assert res2["champion_score"] == 0.9
    assert res2["elapsed_s"] >= res1["elapsed_s"]


def test_persistent_clock_tool():
    t = [100.0]
    ck = PersistentClock("10s", prior_elapsed_s=2.0, now_fn=lambda: t[0])
    s0 = ck.clock()
    assert math.isclose(s0["elapsed_s"], 2.0) and not s0["expired"]
    t[0] = 108.5
    s1 = ck.clock()
    assert math.isclose(s1["elapsed_s"], 10.5) and s1["expired"] and s1["remaining_s"] == 0.0
