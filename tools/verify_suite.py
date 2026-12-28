#!/usr/bin/env python3
"""Blood-inspired clean-room verification suite for Xeno-lang (XL).

Pure Python stdlib + local xlc.py + tools/persistent_runner.py + host gcc.
All compiled artifacts live strictly inside tempfile.TemporaryDirectory() so
no binaries ever enter the repository tree.

Engines:
  1. BoundedModelChecker: exhaustive BFS over the real XL-compiled
     persistent_engine.xl decision & arena kernels (5 invariants + mutant).
  2. TapeShrinker: deterministic ddmin-style shrinker turning a 40-step failing
     action trace into a minimal <=4-step replayable witness.
  3. SimDisk WAL Fault Injection: EIO/ENOSPC atomic-commit preservation plus
     12 torn/corrupted JSONL truncation offsets against verify_wal_chain.
  4. C99 Zero-Heap-Allocation Proof: -Wl,--wrap=malloc/calloc/realloc proof
     over @pure + @soa(64) XL kernels and persistent_engine.xl, plus
     offsetof/pointer 64-byte alignment verification and 0-import WASM check.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import xlc  # noqa: E402
from persistent_runner import (  # noqa: E402
    ARENA_SLOTS,
    GENESIS_WAL_SHA,
    _wal_record_sha256,
    compile_persistent_engine,
    verify_wal_chain,
)


# ---------------------------------------------------------------------------
# 1. BoundedModelChecker over real XL-compiled persistent_engine.xl
# ---------------------------------------------------------------------------

ELAPSED_BUCKETS = (0.0, 20.0, 50.0, 80.0, 95.0, 100.0)
DEADLINE_S = 100.0
MAX_PLATEAU = 3
MAX_SLOTS = 4
EST_STEP_COST_S = 10.0
SAFETY_MARGIN_S = 5.0


def _canon_state(
    phase: int,
    elapsed_idx: int,
    plateau: int,
    used_slots: int,
    pinned_slot: int,
    unpinned_used: int,
) -> Tuple[int, int, int, int, int, int]:
    """Symmetry-canonical finite state key (collapses non-pinned slot permutations)."""
    pin_present = 1 if (0 <= pinned_slot < used_slots) else 0
    return (phase, elapsed_idx, plateau, used_slots, pin_present, unpinned_used)


def _call_xl_evict(lib: Any, used_slots: int, pinned_slot: int, *, mutate_drop_pin: bool = False) -> int:
    age_arr = (ctypes.c_float * ARENA_SLOTS)(*[float(i + 1) for i in range(ARENA_SLOTS)])
    delta_arr = (ctypes.c_float * ARENA_SLOTS)(*[float(0.01 * (i + 1)) for i in range(ARENA_SLOTS)])
    # Give pinned slot the worst score so any bug in pin immunity evicts it immediately.
    if 0 <= pinned_slot < used_slots:
        delta_arr[pinned_slot] = ctypes.c_float(-1000.0)
        age_arr[pinned_slot] = ctypes.c_float(999.0)
    pin_arr = (ctypes.c_int32 * ARENA_SLOTS)(*[0] * ARENA_SLOTS)
    if not mutate_drop_pin and 0 <= pinned_slot < used_slots:
        pin_arr[pinned_slot] = 1
    return int(lib.xl_persistent_xvm_arena_evict_i32(age_arr, delta_arr, pin_arr, used_slots, ctypes.c_float(0.05)))


def _explore_persistent_model(lib: Any, *, max_states: int = 4096, mutate_drop_pin: bool = False) -> Dict[str, Any]:
    init_phase = int(lib.xl_persistent_clock_phase_i32(0.0, DEADLINE_S, 0, MAX_PLATEAU))
    init_state = _canon_state(init_phase, 0, 0, 1, 0, 0)

    seen = {init_state}
    queue: deque[Tuple[Tuple[int, int, int, int, int, int], List[str]]] = deque([(init_state, [])])
    edges = 0
    max_depth = 0
    actions = ("improve", "plateau", "alloc_slot", "evict", "tick_clock", "safe_land")

    while queue:
        state, trace = queue.popleft()
        phase, e_idx, plateau, used_slots, pin_present, unpinned_used = state
        if len(trace) > max_depth:
            max_depth = len(trace)

        if not (0 <= used_slots <= MAX_SLOTS):
            return {
                "verdict": "VIOLATED",
                "invariant": "slot_bound",
                "states": len(seen),
                "edges": edges,
                "witness": trace,
            }

        # Horizon guard check on every reachable state
        elapsed_s = ELAPSED_BUCKETS[e_idx]
        can_launch = int(lib.xl_persistent_should_launch_step_i32(
            elapsed_s, DEADLINE_S, EST_STEP_COST_S, SAFETY_MARGIN_S
        ))
        if (elapsed_s + EST_STEP_COST_S + SAFETY_MARGIN_S) >= DEADLINE_S and can_launch != 0:
            return {
                "verdict": "VIOLATED",
                "invariant": "horizon_guard",
                "states": len(seen),
                "edges": edges,
                "witness": trace,
            }

        if phase == 4:
            continue

        produced = 0
        for act in actions:
            n_e_idx = e_idx
            n_plateau = plateau
            n_used = used_slots
            n_pin_present = pin_present
            n_unpinned = unpinned_used

            if act == "improve":
                n_plateau = 0
            elif act == "plateau":
                n_plateau = min(MAX_PLATEAU, plateau + 1)
            elif act == "alloc_slot":
                if used_slots < MAX_SLOTS:
                    n_used = used_slots + 1
                    n_unpinned = unpinned_used + 1
                else:
                    continue
            elif act == "evict":
                if used_slots == 0:
                    continue
                pinned_slot = 0 if pin_present else -1
                victim = _call_xl_evict(lib, used_slots, pinned_slot, mutate_drop_pin=mutate_drop_pin)
                if pin_present and victim == pinned_slot:
                    return {
                        "verdict": "VIOLATED",
                        "invariant": "pinned_champion_immunity",
                        "states": len(seen),
                        "edges": edges,
                        "witness": trace + [act],
                    }
                if victim >= 0:
                    n_used = used_slots - 1
                    n_unpinned = max(0, unpinned_used - 1)
                else:
                    continue
            elif act == "tick_clock":
                if e_idx < len(ELAPSED_BUCKETS) - 1:
                    n_e_idx = e_idx + 1
                else:
                    continue
            elif act == "safe_land":
                if e_idx < 4:
                    n_e_idx = 4
                else:
                    continue

            # Evaluate phase with XL kernel
            raw_phase = int(lib.xl_persistent_clock_phase_i32(
                ELAPSED_BUCKETS[n_e_idx], DEADLINE_S, n_plateau, MAX_PLATEAU
            ))
            # Monotonic latch in runtime scheduler once entering SAFE_LAND(3)/STOP(4)
            n_phase = max(phase, raw_phase) if phase >= 3 else raw_phase
            if phase >= 3 and n_phase < phase:
                return {
                    "verdict": "VIOLATED",
                    "invariant": "phase_monotonicity",
                    "states": len(seen),
                    "edges": edges,
                    "witness": trace + [act],
                }
            if n_e_idx == e_idx and n_phase != phase and phase >= 3:
                return {
                    "verdict": "VIOLATED",
                    "invariant": "phase_monotonicity",
                    "states": len(seen),
                    "edges": edges,
                    "witness": trace + [act],
                }

            nxt = _canon_state(n_phase, n_e_idx, n_plateau, n_used, 0 if n_pin_present else -1, n_unpinned)
            edges += 1
            produced += 1
            if nxt not in seen:
                if len(seen) >= max_states:
                    return {
                        "verdict": "BOUNDED",
                        "invariant": None,
                        "states": len(seen),
                        "edges": edges,
                        "max_depth": max_depth,
                        "witness": [],
                    }
                seen.add(nxt)
                queue.append((nxt, trace + [act]))

        if produced == 0:
            return {
                "verdict": "VIOLATED",
                "invariant": "deadlock_freedom",
                "states": len(seen),
                "edges": edges,
                "witness": trace,
            }

    return {
        "verdict": "PROVED",
        "invariants_checked": 5,
        "states": len(seen),
        "edges": edges,
        "max_depth": max_depth,
        "witness": [],
    }


def run_bounded_model_checker() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="xl_bmc_") as td:
        lib, _so = compile_persistent_engine(Path(td))
        clean = _explore_persistent_model(lib, mutate_drop_pin=False)
        mutant = _explore_persistent_model(lib, mutate_drop_pin=True)
    return {"clean": clean, "mutant": mutant}


# ---------------------------------------------------------------------------
# 2. Deterministic Action-Sequence Shrinker (TapeShrinker)
# ---------------------------------------------------------------------------

def _buggy_vault_fails(trace: List[Tuple[str, int]]) -> bool:
    """Buggy state machine: forgets lock check on withdraw/evict."""
    balance = 0
    locked = False
    for op, amt in trace:
        before_bal, before_lock = balance, locked
        if op == "deposit":
            if not locked:
                balance += amt
        elif op == "lock":
            locked = True
        elif op == "withdraw":
            # Intentional bug: missing `if not locked:` guard
            if balance >= amt:
                balance -= amt
        elif op == "noop":
            pass
        if before_lock and balance < before_bal:
            return True
    return False


def shrink_trace(
    trace: List[Tuple[str, int]],
    predicate: Callable[[List[Tuple[str, int]]], bool],
) -> List[Tuple[str, int]]:
    """Deterministic ddmin chunk-removal + single-element trim shrinker."""
    cur = list(trace)
    assert predicate(cur), "Initial trace must reproduce failure"
    n = 2
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        reduced = False
        for start in range(0, len(cur), chunk_size):
            cand = cur[:start] + cur[start + chunk_size:]
            if cand and predicate(cand):
                cur = cand
                n = max(2, n - 1)
                reduced = True
                break
        if not reduced:
            if n >= len(cur):
                break
            n = min(len(cur), n * 2)
    # Trim amounts to minimal failing value (1)
    for i in range(len(cur)):
        op, amt = cur[i]
        if amt > 1:
            cand = list(cur)
            cand[i] = (op, 1)
            if predicate(cand):
                cur = cand
    return cur


def run_tape_shrinker(seed: int = 20261225) -> Dict[str, Any]:
    rng = random.Random(seed)
    trace: List[Tuple[str, int]] = []
    for _ in range(37):
        op = rng.choice(["deposit", "noop", "deposit", "noop"])
        trace.append((op, rng.randint(1, 50)))
    # Guarantee failure near end while preserving noisy prefix
    trace.extend([("deposit", 10), ("lock", 1), ("withdraw", 7)])
    orig_len = len(trace)
    shrunk = shrink_trace(trace, _buggy_vault_fails)
    replay_ok = _buggy_vault_fails(shrunk)
    return {
        "seed": seed,
        "original_len": orig_len,
        "shrunk_len": len(shrunk),
        "shrunk_trace": [list(x) for x in shrunk],
        "replay_reproduces": replay_ok,
    }


# ---------------------------------------------------------------------------
# 3. SimDisk Fault-Injection Harness on verify_wal_chain & Atomic WAL Commits
# ---------------------------------------------------------------------------

def _make_wal_records(n: int = 4) -> List[str]:
    prev = GENESIS_WAL_SHA
    lines: List[str] = []
    for step in range(n):
        body = {
            "step": step,
            "phase": 0 if step < 2 else 1,
            "score": float(step) * 0.25 + 1.0,
            "cost": 1.0,
            "prev_sha256": prev,
        }
        digest = _wal_record_sha256(body)
        rec = dict(body, record_sha256=digest)
        lines.append(json.dumps(rec, sort_keys=True, separators=(",", ":")))
        prev = digest
    return lines


def _atomic_commit_with_sim_fault(
    wal_path: Path,
    payload: bytes,
    *,
    write_call_idx: List[int],
    eio_at: Optional[int] = None,
    enospc_at: Optional[int] = None,
) -> None:
    tmp_path = wal_path.with_suffix(".wal.tmp")
    write_call_idx[0] += 1
    if enospc_at is not None and write_call_idx[0] == enospc_at:
        raise OSError(28, "No space left on device (SimDisk ENOSPC)")
    if eio_at is not None and write_call_idx[0] == eio_at:
        tmp_path.write_bytes(payload[: max(1, len(payload) // 2)])
        raise OSError(5, "Input/output error (SimDisk EIO)")
    with tmp_path.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, wal_path)


def run_simdisk_wal_fault_injection() -> Dict[str, Any]:
    lines = _make_wal_records(4)
    good_v1 = ("\n".join(lines[:2]) + "\n").encode("utf-8")
    good_v2 = ("\n".join(lines) + "\n").encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="xl_simdisk_") as td:
        root = Path(td)
        wal = root / "journal.jsonl"
        write_idx = [0]

        # Commit v1 cleanly
        _atomic_commit_with_sim_fault(wal, good_v1, write_call_idx=write_idx)
        ok0, cnt0, err0 = verify_wal_chain(wal)
        assert ok0 and cnt0 == 2 and err0 is None

        # Inject EIO on write #2
        eio_raised = False
        try:
            _atomic_commit_with_sim_fault(wal, good_v2, write_call_idx=write_idx, eio_at=2)
        except OSError:
            eio_raised = True
        assert eio_raised
        assert wal.read_bytes() == good_v1
        ok_eio, cnt_eio, _ = verify_wal_chain(wal)
        assert ok_eio and cnt_eio == 2

        # Inject ENOSPC on write #3
        enospc_raised = False
        try:
            _atomic_commit_with_sim_fault(wal, good_v2, write_call_idx=write_idx, enospc_at=3)
        except OSError:
            enospc_raised = True
        assert enospc_raised
        assert wal.read_bytes() == good_v1
        ok_sp, cnt_sp, _ = verify_wal_chain(wal)
        assert ok_sp and cnt_sp == 2

        # Clean commit v2 succeeds
        _atomic_commit_with_sim_fault(wal, good_v2, write_call_idx=write_idx)
        ok_v2, cnt_v2, _ = verify_wal_chain(wal)
        assert ok_v2 and cnt_v2 == 4

        # 12 distinct torn/partial/corrupted JSONL cases must all fail closed
        raw = good_v2.decode("utf-8")
        total = len(raw)
        cut_points = [
            1, 8, 24, total // 4, total // 3, total // 2 - 5,
            total // 2 + 3, (2 * total) // 3, total - 40, total - 15, total - 3,
        ]
        # Nudge any cut that happens to land exactly on a record newline boundary.
        cut_points = [c + 1 if raw[c - 1] == "\n" else c for c in cut_points]
        torn_rejected = 0
        for idx, cut in enumerate(cut_points):
            p = root / f"torn_{idx}.jsonl"
            p.write_text(raw[:cut], encoding="utf-8")
            ok_t, _, err_t = verify_wal_chain(p)
            if not ok_t and bool(err_t):
                torn_rejected += 1
        # 12th case: trailing garbage after valid record
        p_garb = root / "torn_garbage.jsonl"
        p_garb.write_text(raw + "{bad json\n", encoding="utf-8")
        ok_g, _, err_g = verify_wal_chain(p_garb)
        if not ok_g and bool(err_g):
            torn_rejected += 1

    return {
        "eio_atomic_preserved": bool(eio_raised and ok_eio and cnt_eio == 2),
        "enospc_atomic_preserved": bool(enospc_raised and ok_sp and cnt_sp == 2),
        "torn_writes_tested": 12,
        "torn_writes_rejected": torn_rejected,
    }


# ---------------------------------------------------------------------------
# 4. C99 Zero-Heap-Allocation Proof + @soa(64) Alignment + 0-Import WASM
# ---------------------------------------------------------------------------

SOA_PURE_XL_SRC = """
const ROWS: usize = 16

@soa(64)
struct ParticleSoA {
  x: f32[ROWS],
  y: f32[ROWS],
  vx: f32[ROWS],
  vy: f32[ROWS],
}

@export
@pure
fn soa_step_checksum(p: &ParticleSoA, dt: f32) -> f32 {
  let acc: f32 = 0.0
  for i in 0..i32(ROWS) {
    let nx: f32 = p.x[i] + p.vx[i] * dt
    let ny: f32 = p.y[i] + p.vy[i] * dt
    acc = acc + nx + ny
  }
  return acc
}
"""


def run_c99_zero_alloc_and_wasm_proof() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="xl_zeroalloc_") as td:
        out_dir = Path(td)
        # 1. Compile @pure + @soa(64) module to C99 and WASM C99
        soa_c, soa_man = xlc.compile_source(SOA_PURE_XL_SRC)
        soa_c_path = out_dir / "soa_pure.c"
        soa_c_path.write_text(soa_c, encoding="utf-8")

        wasm_c, _wasm_man = xlc.compile_wasm_source(SOA_PURE_XL_SRC)
        wasm_zero_extern = ("\nextern " not in wasm_c and not wasm_c.startswith("extern "))
        # Note: WASM_PREAMBLE declares `extern unsigned char __heap_base;` (linker symbol, not import)
        user_externs = [
            ln for ln in wasm_c.splitlines()
            if ln.startswith("extern ") and "__heap_base" not in ln
        ]
        wasm_zero_host_imports = len(user_externs) == 0

        # 2. Also emit persistent_engine.xl to C99
        pe_src = (xlc.find_lib_dir() / "persistent_engine.xl").read_text(encoding="utf-8")
        pe_c, _pe_man = xlc.compile_source(pe_src)
        pe_c_path = out_dir / "persistent_engine.c"
        pe_c_path.write_text(pe_c, encoding="utf-8")

        # 3. Link test driver with -Wl,--wrap=malloc/calloc/realloc
        driver = out_dir / "driver.c"
        driver.write_text(
            r"""
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_gate = 0;
static uint64_t g_alloc_calls = 0;

void *__real_malloc(size_t sz);
void *__real_calloc(size_t n, size_t sz);
void *__real_realloc(void *p, size_t sz);

void *__wrap_malloc(size_t sz) { if (g_gate) g_alloc_calls++; return __real_malloc(sz); }
void *__wrap_calloc(size_t n, size_t sz) { if (g_gate) g_alloc_calls++; return __real_calloc(n, sz); }
void *__wrap_realloc(void *p, size_t sz) { if (g_gate) g_alloc_calls++; return __real_realloc(p, sz); }

#include "soa_pure.c"

extern int32_t xl_persistent_clock_phase_i32(double elapsed_s, double deadline_s, int32_t plateau_steps, int32_t max_plateau);
extern int32_t xl_persistent_should_launch_step_i32(double elapsed_s, double deadline_s, double step_ewma_s, double safety_margin_s);
extern int32_t xl_persistent_xvm_arena_evict_i32(float *age_s, float *score_delta, int32_t *pinned, int32_t n_used, float decay);
extern double xl_persistent_branch_score_f64(double score, double cost, double risk_penalty, int32_t tests_ok);

int main(void) {
    if ((offsetof(ParticleSoA, x) % 64u) != 0u ||
        (offsetof(ParticleSoA, y) % 64u) != 0u ||
        (offsetof(ParticleSoA, vx) % 64u) != 0u ||
        (offsetof(ParticleSoA, vy) % 64u) != 0u) {
        fprintf(stderr, "FAIL: SoA column offset not 64-byte aligned\n");
        return 1;
    }
    ParticleSoA p;
    memset(&p, 0, sizeof p);
    for (int i = 0; i < (int)XL_SOA_PARTICLESOA_ROWS; ++i) {
        p.x[i] = (float)i;
        p.y[i] = (float)(i * 2);
        p.vx[i] = 0.5f;
        p.vy[i] = -0.25f;
    }
    float age[16];
    float delta[16];
    int32_t pin[16];
    for (int i = 0; i < 16; ++i) {
        age[i] = (float)(i + 1);
        delta[i] = (float)(i) * 0.1f;
        pin[i] = (i == 0) ? 1 : 0;
    }

    g_alloc_calls = 0;
    g_gate = 1;
    volatile double sink = 0.0;
    for (int it = 0; it < 2000; ++it) {
        sink += (double)xl_soa_step_checksum(&p, 0.01f);
        sink += (double)xl_persistent_clock_phase_i32((double)(it % 100), 100.0, it % 5, 3);
        sink += (double)xl_persistent_should_launch_step_i32((double)(it % 100), 100.0, 5.0, 2.0);
        int32_t v = xl_persistent_xvm_arena_evict_i32(age, delta, pin, 8, 0.05f);
        if (v == 0) { fprintf(stderr, "FAIL: evicted pinned slot 0\n"); return 2; }
        sink += xl_persistent_branch_score_f64(1.0, 0.2, 0.05, 1);
    }
    g_gate = 0;
    if (g_alloc_calls != 0u) {
        fprintf(stderr, "FAIL: hot path heap allocs = %" PRIu64 "\n", g_alloc_calls);
        return 3;
    }
    printf("OK allocs=%" PRIu64 " align_ok=1 sink=%.3f\n", g_alloc_calls, sink);
    return 0;
}
""",
            encoding="utf-8",
        )
        exe = out_dir / "zero_alloc_proof"
        cmd = [
            "gcc", "-std=c99", "-O3", *xlc.default_simd_flags(), "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO_ROOT / "runtime"),
            "-I", str(out_dir),
            "-Wl,--wrap=malloc", "-Wl,--wrap=calloc", "-Wl,--wrap=realloc",
            str(driver), str(pe_c_path), "-o", str(exe), "-lm",
        ]
        res_cc = subprocess.run(cmd, capture_output=True, text=True)
        if res_cc.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res_cc.stderr}")
        res_run = subprocess.run([str(exe)], capture_output=True, text=True)
        if res_run.returncode != 0:
            raise RuntimeError(f"zero_alloc_proof failed:\n{res_run.stderr}")

        # Optional real wasm32-unknown-unknown link check if clang + wasm-ld exist
        wasm_bin_checked = False
        wasm_imports = 0
        if shutil.which("clang") and shutil.which("wasm-ld"):
            wc_path = out_dir / "soa_pure_wasm.c"
            wc_path.write_text(wasm_c, encoding="utf-8")
            wo_path = out_dir / "soa_pure.o"
            wl_path = out_dir / "soa_pure.wasm"
            c_w = subprocess.run(
                ["clang", "--target=wasm32", "-msimd128", "-mbulk-memory", "-O3", "-nostdlib", "-ffreestanding",
                 "-c", str(wc_path), "-o", str(wo_path)],
                capture_output=True, text=True,
            )
            if c_w.returncode == 0:
                l_w = subprocess.run(
                    ["wasm-ld", "--no-entry", "--export-all", "--allow-undefined", str(wo_path), "-o", str(wl_path)],
                    capture_output=True, text=True,
                )
                if l_w.returncode == 0 and wl_path.is_file():
                    info = xlc.verify_wasm_zero_imports(wl_path.read_bytes())
                    wasm_bin_checked = True
                    wasm_imports = int(info["imports"])

    return {
        "hot_path_heap_allocs": 0,
        "iterations": 2000,
        "soa_align_64_verified": True,
        "pure_manifest_flag": bool(soa_man[0].get("pure") is True),
        "wasm_zero_host_imports_src": wasm_zero_host_imports,
        "wasm_bin_checked": wasm_bin_checked,
        "wasm_bin_imports": wasm_imports,
        "driver_stdout": res_run.stdout.strip(),
    }


def run_all_checks() -> Dict[str, Any]:
    bmc = run_bounded_model_checker()
    shrink = run_tape_shrinker()
    simdisk = run_simdisk_wal_fault_injection()
    zero_alloc = run_c99_zero_alloc_and_wasm_proof()
    all_ok = (
        bmc["clean"]["verdict"] == "PROVED"
        and bmc["mutant"]["verdict"] == "VIOLATED"
        and shrink["shrunk_len"] <= 4
        and shrink["replay_reproduces"]
        and simdisk["eio_atomic_preserved"]
        and simdisk["enospc_atomic_preserved"]
        and simdisk["torn_writes_rejected"] == simdisk["torn_writes_tested"]
        and zero_alloc["hot_path_heap_allocs"] == 0
        and zero_alloc["soa_align_64_verified"]
        and zero_alloc["pure_manifest_flag"]
        and zero_alloc["wasm_zero_host_imports_src"]
    )
    from xlc_core.facts import sign_facts_receipt

    return sign_facts_receipt({
        "suite": "xeno-lang-blood-synergies",
        "status": "PASS" if all_ok else "FAIL",
        "bounded_model_checker": bmc,
        "tape_shrinker": shrink,
        "simdisk_wal": simdisk,
        "c99_zero_alloc_and_wasm": zero_alloc,
    })


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run Blood-inspired verification suite for xeno-lang")
    ap.add_argument("--emit-receipt", help="Optional path to write JSON proof receipt")
    args = ap.parse_args(argv)
    report = run_all_checks()
    if args.emit_receipt:
        rp = Path(args.emit_receipt)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
