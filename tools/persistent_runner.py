"""Native Xeno-lang XL Persistent Mode v2.0 runner & XVM v5 compressed arena.

Provides a home-made, deadline-driven optimization runtime modeled on
persistent-mode execution (wall-clock deadline, no fixed effort cap):

- Compiles ``tests/persistent_engine.xl`` (10 ``@export`` XL kernels, including
  ``@persistent(86400)``) via ``xlc.py`` with ``--manifest`` into a temp cache
  directory outside the repository (zero stray build artifacts in git).
- Exposes ``PersistentClock`` (exact analog of an iterative ``clock`` tool:
  ``elapsed_s``, ``remaining_s``, ``progress``, ``expired``).
- ``XVMPersistentArena`` (``XVM v5``): cold ``zlib``-compressed slabs with
  ``SHA-256`` verification on every restore and strictly bounded hot RAM
  (both ``max_slots`` and ``ram_budget_bytes``), evicting via XL C99
  ``xl_persistent_xvm_arena_evict_i32`` (pinned champion immune to eviction).
- ``ParetoFrontierArchive``: non-dominated ``(score, cost)`` archive backed by
  XL C99 ``xl_persistent_pareto_dominates_i32``.
- ``FalsifierOracle``: exhaustive invariant checker (reports ALL failures).
- Speculative parallel-branch tournament (``run_tournament_round``) with deep
  copy isolation and XL C99 ``xl_persistent_branch_score_f64``.
- Plateau restart temperature (``xl_persistent_restart_temp_f64``) and horizon
  guard (``xl_persistent_should_launch_step_i32``).
- Hash-chained JSONL WAL persistence/resume (``verify_wal_chain``).

Pure Python stdlib + ctypes + ``xlc.py`` (zero third-party deps).
"""

from __future__ import annotations

import argparse
import copy
import ctypes
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "xlc.py").is_file() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import xlc  # noqa: E402

XL_SOURCE = xlc.find_lib_dir() / "persistent_engine.xl"
RUNTIME_DIR = REPO_ROOT / "runtime"

N_STRAT = 8
HIST_N = 32
ARENA_SLOTS = 16
GENESIS_WAL_SHA = "0" * 64
DEFAULT_RAM_BUDGET_BYTES = 2 * 1024 * 1024  # 2 MiB

PHASE_NAMES = {
    0: "EXPLORE",
    1: "EXPLOIT",
    2: "VERIFY_HARDEN",
    3: "SAFE_LAND",
    4: "STOP",
}

ACCEPT_NAMES = {
    0: "REJECT",
    1: "ACCEPT_PARETO",
    2: "ACCEPT_SCORE",
    3: "ACCEPT_CHEAPER",
}


def parse_deadline(spec: str | float | int) -> float:
    """Parse deadline specs like ``"24h"``, ``"30m"``, ``"10s"``, ``"250ms"``, or seconds."""
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 0.0:
            raise ValueError(f"deadline must be > 0, got {val}")
        return val
    s = str(spec).strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", s)
    if not m:
        raise ValueError(f"Invalid deadline spec: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    val = num * mult
    if val <= 0.0:
        raise ValueError(f"deadline must be > 0, got {spec!r}")
    return val


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _wal_record_sha256(rec_without_hash: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(rec_without_hash)).hexdigest()


def load_persistent_manifest(so_path: Path) -> List[Dict[str, Any]]:
    """Load the JSON manifest emitted by ``xlc.py --manifest`` next to ``so_path``."""
    manifest_path = Path(so_path).with_name("persistent_engine.json")
    if not manifest_path.is_file():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def compile_persistent_engine(out_dir: Optional[Path] = None) -> Tuple[ctypes.CDLL, Path]:
    """Compile ``tests/persistent_engine.xl`` via ``xlc.py`` into ``out_dir`` (or temp)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import xlc  # noqa: PLC0415

    c_flags = xlc.default_c_flags(fast_math=False)
    h = hashlib.sha256(XL_SOURCE.read_bytes())
    h.update(" ".join(c_flags).encode("utf-8"))
    src_hash = h.hexdigest()[:12]
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.gettempdir()) / f"xeno_xl_persistent_{src_hash}"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    c_path = target_dir / "persistent_engine.c"
    manifest_path = target_dir / "persistent_engine.json"
    lib_name = (
        "persistent_engine.dll"
        if sys.platform == "win32"
        else ("libpersistent_engine.dylib" if sys.platform == "darwin" else "libpersistent_engine.so")
    )
    so_path = target_dir / lib_name
    if not so_path.exists() or not manifest_path.exists():
        subprocess.check_call(
            [
                sys.executable,
                str(REPO_ROOT / "xlc.py"),
                str(XL_SOURCE),
                "-o",
                str(c_path),
                "--manifest",
                str(manifest_path),
            ],
            stdout=subprocess.DEVNULL,
        )
        cc = shutil.which("gcc") or shutil.which("clang") or "gcc"
        flags = [*c_flags, "-shared"]
        if sys.platform != "win32":
            flags.append("-fPIC")
        subprocess.check_call(
            [cc, *flags, f"-I{RUNTIME_DIR}", str(c_path), "-o", str(so_path), "-lm"]
        )

    lib = ctypes.CDLL(str(so_path))
    lib.xl_persistent_clock_phase_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xl_persistent_clock_phase_i32.restype = ctypes.c_int32

    lib.xl_persistent_ucb1_select_i32.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.xl_persistent_ucb1_select_i32.restype = ctypes.c_int32

    lib.xl_persistent_pareto_accept_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.xl_persistent_pareto_accept_i32.restype = ctypes.c_int32

    lib.xl_persistent_stagnation_slope_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.xl_persistent_stagnation_slope_f64.restype = ctypes.c_double

    lib.xl_persistent_xvm_arena_evict_i32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_float,
    ]
    lib.xl_persistent_xvm_arena_evict_i32.restype = ctypes.c_int32

    lib.xl_persistent_budget_pace_f64.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.xl_persistent_budget_pace_f64.restype = ctypes.c_double

    lib.xl_persistent_pareto_dominates_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.xl_persistent_pareto_dominates_i32.restype = ctypes.c_int32

    lib.xl_persistent_restart_temp_f64.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.xl_persistent_restart_temp_f64.restype = ctypes.c_double

    lib.xl_persistent_branch_score_f64.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.xl_persistent_branch_score_f64.restype = ctypes.c_double

    lib.xl_persistent_should_launch_step_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.xl_persistent_should_launch_step_i32.restype = ctypes.c_int32

    lib.xl_persistent_tournament_best_i32.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.xl_persistent_tournament_best_i32.restype = ctypes.c_int32
    return lib, so_path


class PersistentClock:
    """Wall-clock deadline tracker (analog of the Responses API ``clock`` tool)."""

    def __init__(
        self,
        deadline_s: float | str,
        *,
        prior_elapsed_s: float = 0.0,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deadline_s = parse_deadline(deadline_s)
        self.prior_elapsed_s = max(0.0, float(prior_elapsed_s))
        self._now = now_fn
        self._t0 = float(self._now())

    def clock(self) -> Dict[str, Any]:
        elapsed = self.prior_elapsed_s + max(0.0, float(self._now()) - self._t0)
        remaining = max(0.0, self.deadline_s - elapsed)
        progress = min(1.0, elapsed / self.deadline_s) if self.deadline_s > 0 else 1.0
        return {
            "elapsed_s": elapsed,
            "remaining_s": remaining,
            "deadline_s": self.deadline_s,
            "progress": progress,
            "expired": bool(elapsed >= self.deadline_s),
        }


@dataclass
class ArenaSlot:
    slot_id: int
    label: str
    score: float
    cost: float
    score_delta: float
    payload: Any
    sha256: str
    created_elapsed_s: float
    raw_bytes: int = 0
    pinned: bool = False


class XVMPersistentArena:
    """``XVM v5`` compressed checkpoint arena with bounded hot RAM & SHA-256 verification."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        *,
        max_slots: int = ARENA_SLOTS,
        ram_budget_bytes: int = DEFAULT_RAM_BUDGET_BYTES,
        decay: float = 0.05,
        zlib_level: int = 6,
    ) -> None:
        self.lib = lib
        self.max_slots = max(2, min(ARENA_SLOTS, int(max_slots)))
        self.ram_budget_bytes = max(1, int(ram_budget_bytes))
        self.decay = float(decay)
        self.zlib_level = int(zlib_level)

        self.hot: List[ArenaSlot] = []
        # slot_id -> (compressed_bytes, expected_sha256, raw_len, meta_dict)
        self._cold: Dict[int, Tuple[bytes, str, int, Dict[str, Any]]] = {}
        self.hot_bytes = 0
        self.compressed_bytes = 0
        self.raw_bytes_total = 0
        self.evictions = 0
        self.restores = 0
        self._next_slot_id = 0
        self._ev_age = (ctypes.c_float * ARENA_SLOTS)()
        self._ev_sd = (ctypes.c_float * ARENA_SLOTS)()
        self._ev_pin = (ctypes.c_int32 * ARENA_SLOTS)()

    def _pick_eviction_victim(self, elapsed_s: float) -> int:
        n = len(self.hot)
        if n == 0:
            return -1
        ev_age, ev_sd, ev_pin = self._ev_age, self._ev_sd, self._ev_pin
        for i, s in enumerate(self.hot):
            ev_age[i] = max(0.0, float(elapsed_s - s.created_elapsed_s))
            ev_sd[i] = float(s.score_delta)
            ev_pin[i] = 1 if s.pinned else 0
        for i in range(n, ARENA_SLOTS):
            ev_age[i] = 0.0
            ev_sd[i] = 0.0
            ev_pin[i] = 1
        return int(
            self.lib.xl_persistent_xvm_arena_evict_i32(
                ev_age,
                ev_sd,
                ev_pin,
                int(n),
                float(self.decay),
            )
        )

    def _evict_until_within_budget(self, incoming_bytes: int, elapsed_s: float) -> None:
        while self.hot and (
            len(self.hot) >= self.max_slots
            or (self.hot_bytes + incoming_bytes > self.ram_budget_bytes)
        ):
            victim = self._pick_eviction_victim(elapsed_s)
            if victim < 0:
                break
            removed = self.hot.pop(victim)
            self.hot_bytes -= removed.raw_bytes
            self.evictions += 1

    def put(
        self,
        label: str,
        score: float,
        cost: float,
        score_delta: float,
        payload: Any,
        elapsed_s: float,
        *,
        pin: bool = False,
    ) -> ArenaSlot:
        raw = _canonical_json(payload)
        sha = hashlib.sha256(raw).hexdigest()
        comp = zlib.compress(raw, level=self.zlib_level)
        raw_len = len(raw)

        self._next_slot_id += 1
        sid = self._next_slot_id
        meta = {
            "label": label,
            "score": float(score),
            "cost": float(cost),
            "score_delta": float(score_delta),
            "created_elapsed_s": float(elapsed_s),
        }
        self._cold[sid] = (comp, sha, raw_len, meta)
        self.compressed_bytes += len(comp)
        self.raw_bytes_total += raw_len

        if pin:
            for s in self.hot:
                s.pinned = False

        self._evict_until_within_budget(raw_len, elapsed_s)
        slot = ArenaSlot(
            slot_id=sid,
            label=label,
            score=float(score),
            cost=float(cost),
            score_delta=float(score_delta),
            payload=payload,
            sha256=sha,
            created_elapsed_s=float(elapsed_s),
            raw_bytes=raw_len,
            pinned=pin,
        )
        # Admit into hot RAM when pinned or when it fits the byte budget.
        if pin or (self.hot_bytes + raw_len <= self.ram_budget_bytes and len(self.hot) < self.max_slots):
            self.hot.append(slot)
            self.hot_bytes += raw_len
        else:
            self.evictions += 1
        return slot

    def restore(self, slot_id: int) -> Any:
        for s in self.hot:
            if s.slot_id == slot_id:
                if _payload_sha256(s.payload) != s.sha256:
                    raise ValueError(f"XVM v5 checksum mismatch on hot slot {slot_id}")
                self.restores += 1
                return s.payload
        if slot_id not in self._cold:
            raise KeyError(f"Unknown XVM v5 slot_id: {slot_id}")
        comp, expected_sha, _raw_len, _meta = self._cold[slot_id]
        try:
            raw = zlib.decompress(comp)
        except zlib.error as exc:
            raise ValueError(f"XVM v5 checksum mismatch (corrupt zlib stream) on slot {slot_id}") from exc
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"XVM v5 checksum mismatch on cold slot {slot_id}: expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
        self.restores += 1
        return json.loads(raw.decode("utf-8"))

    def stats(self) -> Dict[str, Any]:
        ratio = (
            float(self.compressed_bytes) / float(self.raw_bytes_total)
            if self.raw_bytes_total > 0
            else 1.0
        )
        return {
            "hot_slots": len(self.hot),
            "cold_slots": len(self._cold),
            "hot_bytes": self.hot_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "compressed_bytes": self.compressed_bytes,
            "raw_bytes_total": self.raw_bytes_total,
            "compression_ratio": ratio,
            "evictions": self.evictions,
            "restores": self.restores,
        }


@dataclass(frozen=True)
class ParetoEntry:
    score: float
    cost: float
    label: str
    sha256: str
    slot_id: int


class ParetoFrontierArchive:
    """Maintains strictly non-dominated verified ``(score, cost)`` entries via XL C99."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self.entries: List[ParetoEntry] = []

    def dominates(self, a_score: float, a_cost: float, b_score: float, b_cost: float) -> bool:
        return bool(
            self.lib.xl_persistent_pareto_dominates_i32(
                float(a_score), float(a_cost), float(b_score), float(b_cost)
            )
        )

    def add(self, score: float, cost: float, label: str, sha256: str, slot_id: int) -> bool:
        s_f = float(score)
        c_f = float(cost)
        for e in self.entries:
            if self.dominates(e.score, e.cost, s_f, c_f):
                return False
            if e.score == s_f and e.cost == c_f and e.sha256 == sha256:
                return False
        kept = [e for e in self.entries if not self.dominates(s_f, c_f, e.score, e.cost)]
        kept.append(ParetoEntry(score=s_f, cost=c_f, label=label, sha256=sha256, slot_id=slot_id))
        kept.sort(key=lambda e: (-e.score, e.cost))
        self.entries = kept
        return True


class FalsifierOracle:
    """Exhaustive invariant oracle: runs ALL predicates and returns EVERY failure."""

    def __init__(self, checks: List[Tuple[str, Callable[[Any, float, float], bool]]]) -> None:
        self.checks = list(checks)

    def evaluate(self, payload: Any, score: float, cost: float) -> Tuple[bool, List[str]]:
        failures: List[str] = []
        for name, pred in self.checks:
            try:
                ok = bool(pred(payload, float(score), float(cost)))
            except Exception as exc:
                ok = False
                failures.append(f"{name} (exc: {type(exc).__name__}: {exc})")
                continue
            if not ok:
                failures.append(name)
        return (len(failures) == 0), failures


def verify_wal_chain(journal_path: str | Path) -> Tuple[bool, int, Optional[str]]:
    """Verify the SHA-256 hash chain across every JSONL record in ``journal_path``."""
    jp = Path(journal_path)
    if not jp.is_file():
        return False, 0, f"missing journal: {jp}"
    expected_prev = GENESIS_WAL_SHA
    count = 0
    for lineno, line in enumerate(jp.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            return False, count, f"line {lineno}: invalid JSON ({exc})"
        if not isinstance(rec, dict):
            return False, count, f"line {lineno}: record is not a JSON object"
        got_prev = rec.get("prev_sha256")
        got_hash = rec.get("record_sha256")
        if got_prev != expected_prev:
            return False, count, f"line {lineno}: prev_sha256 mismatch"
        body = {k: v for k, v in rec.items() if k != "record_sha256"}
        calc_hash = _wal_record_sha256(body)
        if got_hash != calc_hash:
            return False, count, f"line {lineno}: record_sha256 mismatch"
        expected_prev = got_hash
        count += 1
    return True, count, None


@dataclass
class Strategy:
    name: str
    fn: Callable[[int, str, Any], Tuple[float, float, Any, bool]]


class XenoPersistentEngine:
    """Deadline-driven Persistent Mode v2.0 runtime backed by XL C99 kernels & XVM v5."""

    def __init__(
        self,
        deadline: float | str,
        strategies: List[Strategy],
        *,
        min_delta: float = 1e-6,
        explore_c: float = 1.4142135623730951,
        max_plateau: int = 6,
        arena_slots: int = ARENA_SLOTS,
        ram_budget_bytes: int = DEFAULT_RAM_BUDGET_BYTES,
        decay: float = 0.05,
        falsifier: Optional[FalsifierOracle] = None,
        safety_margin_s: float = 0.0,
        risk_penalty: float = 0.05,
        journal_path: Optional[str | Path] = None,
        prior_elapsed_s: float = 0.0,
        build_dir: Optional[Path] = None,
    ) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required")
        if len(strategies) > N_STRAT:
            raise ValueError(f"At most {N_STRAT} strategies supported by XL kernel")
        self.lib, self.so_path = compile_persistent_engine(build_dir)
        self.backend = "xl-native"
        self.strategies = list(strategies)
        self.deadline_s = parse_deadline(deadline)
        self.clock = PersistentClock(self.deadline_s, prior_elapsed_s=prior_elapsed_s)
        self.min_delta = float(min_delta)
        self.explore_c = float(explore_c)
        self.max_plateau = int(max_plateau)
        self.max_arena_slots = max(2, min(ARENA_SLOTS, int(arena_slots)))
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.decay = float(decay)
        self.falsifier = falsifier
        self.safety_margin_s = max(0.0, float(safety_margin_s))
        self.risk_penalty = float(risk_penalty)
        self.journal_path = Path(journal_path) if journal_path is not None else None

        self.xvm_arena = XVMPersistentArena(
            self.lib,
            max_slots=self.max_arena_slots,
            ram_budget_bytes=self.ram_budget_bytes,
            decay=self.decay,
        )
        self.pareto_frontier = ParetoFrontierArchive(self.lib)

        self.rewards = [0.0] * N_STRAT
        self.visits = [0] * N_STRAT
        self.total_steps = 0
        self.plateau_steps = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.safe_landed = False
        self.score_history: List[float] = []
        self.step_ewma_s: float = 0.0
        self.last_restart_temp: float = 0.0
        self.falsifier_failures: List[str] = []
        self._last_wal_sha256: str = GENESIS_WAL_SHA

        self.champion_score: float = -1.0e30
        self.champion_cost: float = 1.0e30
        self.champion_payload: Any = None
        self.champion_sha256: Optional[str] = None
        self._ucb_r = (ctypes.c_double * N_STRAT)()
        self._ucb_v = (ctypes.c_int32 * N_STRAT)()
        self._hist_buf = (ctypes.c_double * HIST_N)()
        self._tn_s = (ctypes.c_double * N_STRAT)()
        self._tn_c = (ctypes.c_double * N_STRAT)()
        self._tn_ok = (ctypes.c_int32 * N_STRAT)()

    @property
    def arena(self) -> List[ArenaSlot]:
        return self.xvm_arena.hot

    @property
    def evictions(self) -> int:
        return self.xvm_arena.evictions

    def clock_phase(self, elapsed_s: float) -> int:
        return int(
            self.lib.xl_persistent_clock_phase_i32(
                float(elapsed_s),
                float(self.deadline_s),
                int(self.plateau_steps),
                int(self.max_plateau),
            )
        )

    def should_launch_step(self, elapsed_s: float) -> bool:
        return bool(
            self.lib.xl_persistent_should_launch_step_i32(
                float(elapsed_s),
                float(self.deadline_s),
                float(self.step_ewma_s),
                float(self.safety_margin_s),
            )
        )

    def restart_temp(self, progress: float) -> float:
        return float(
            self.lib.xl_persistent_restart_temp_f64(
                int(self.plateau_steps),
                int(self.max_plateau),
                float(progress),
            )
        )

    def branch_score(
        self, score: float, cost: float, tests_ok: bool, risk_penalty: Optional[float] = None
    ) -> float:
        rp = self.risk_penalty if risk_penalty is None else float(risk_penalty)
        return float(
            self.lib.xl_persistent_branch_score_f64(
                float(score),
                float(cost),
                rp,
                1 if tests_ok else 0,
            )
        )

    def tournament_best(
        self,
        scores: List[float],
        costs: List[float],
        tests_ok: List[bool] | List[int],
        risk_penalty: Optional[float] = None,
    ) -> int:
        n = min(len(scores), len(costs), len(tests_ok), N_STRAT)
        if n <= 0:
            return -1
        ts, tc, tok = self._tn_s, self._tn_c, self._tn_ok
        for i in range(n):
            ts[i] = float(scores[i])
            tc[i] = float(costs[i])
            tok[i] = 1 if tests_ok[i] else 0
        rp = self.risk_penalty if risk_penalty is None else float(risk_penalty)
        return int(self.lib.xl_persistent_tournament_best_i32(ts, tc, tok, int(n), rp))

    def select_arm(self, explore_boost: float = 1.0) -> int:
        r_arr, v_arr = self._ucb_r, self._ucb_v
        for i in range(N_STRAT):
            r_arr[i] = self.rewards[i]
            v_arr[i] = self.visits[i]
        return int(
            self.lib.xl_persistent_ucb1_select_i32(
                r_arr,
                v_arr,
                int(len(self.strategies)),
                int(max(2, self.total_steps)),
                float(self.explore_c * explore_boost),
            )
        )

    def pareto_accept(
        self, cand_score: float, cand_cost: float, strict_tests_ok: bool
    ) -> int:
        return int(
            self.lib.xl_persistent_pareto_accept_i32(
                float(cand_score),
                float(cand_cost),
                float(self.champion_score),
                float(self.champion_cost),
                float(self.min_delta),
                1 if strict_tests_ok else 0,
            )
        )

    def stagnation_slope(self) -> float:
        tail = self.score_history[-HIST_N:]
        h_arr = self._hist_buf
        k = len(tail)
        for i in range(k):
            h_arr[i] = tail[i]
        for i in range(k, HIST_N):
            h_arr[i] = 0.0
        return float(self.lib.xl_persistent_stagnation_slope_f64(h_arr, int(k)))

    def pick_eviction_victim(self, elapsed_s: float) -> int:
        return self.xvm_arena._pick_eviction_victim(elapsed_s)

    def remaining_iters(self, elapsed_s: float, avg_step_s: float) -> float:
        return float(
            self.lib.xl_persistent_budget_pace_f64(
                float(elapsed_s), float(self.deadline_s), float(avg_step_s)
            )
        )

    def _record_arena(
        self,
        label: str,
        score: float,
        cost: float,
        delta: float,
        payload: Any,
        elapsed_s: float,
        *,
        pin: bool = False,
    ) -> ArenaSlot:
        return self.xvm_arena.put(
            label, score, cost, delta, payload, elapsed_s, pin=pin
        )

    def _append_wal(self, rec: Dict[str, Any]) -> None:
        if self.journal_path is None:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        chained = dict(rec)
        chained["prev_sha256"] = self._last_wal_sha256
        rec_hash = _wal_record_sha256(chained)
        chained["record_sha256"] = rec_hash
        self._last_wal_sha256 = rec_hash
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(chained, separators=(",", ":")) + "\n")

    def verify_champion(self) -> bool:
        if self.champion_sha256 is None:
            return False
        if _payload_sha256(self.champion_payload) != self.champion_sha256:
            return False
        if self.falsifier is not None:
            ok, failures = self.falsifier.evaluate(
                self.champion_payload, self.champion_score, self.champion_cost
            )
            if not ok:
                self.falsifier_failures = failures
                return False
        return True

    def _check_candidate(self, payload: Any, score: float, cost: float, tests_ok: bool) -> Tuple[bool, List[str]]:
        if not tests_ok:
            return False, ["strategy_tests_ok=False"]
        if self.falsifier is not None:
            ok, failures = self.falsifier.evaluate(payload, score, cost)
            if not ok:
                self.falsifier_failures = failures
                return False, failures
        return True, []

    def run_tournament_round(
        self,
        branch_strategies: Optional[List[Strategy]] = None,
        *,
        risk_penalty: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run isolated speculative branches from deepcopy(champion) and commit only the winner."""
        branches = self.strategies if branch_strategies is None else list(branch_strategies)
        if not branches:
            raise ValueError("At least one branch strategy is required")
        ck = self.clock.clock()
        phase_name = PHASE_NAMES[self.clock_phase(ck["elapsed_s"])]

        results: List[Dict[str, Any]] = []
        best_idx = -1
        best_bscore = -1.0e30
        best_bundle: Optional[Tuple[Strategy, float, float, Any, bool, List[str]]] = None

        for idx, strat in enumerate(branches):
            snapshot = copy.deepcopy(self.champion_payload)
            cand_score, cand_cost, cand_payload, raw_ok = strat.fn(
                self.total_steps, phase_name, snapshot
            )
            ok, failures = self._check_candidate(cand_payload, cand_score, cand_cost, raw_ok)
            bscore = self.branch_score(cand_score, cand_cost, ok, risk_penalty=risk_penalty)
            results.append(
                {
                    "branch": strat.name,
                    "score": float(cand_score),
                    "cost": float(cand_cost),
                    "ok": ok,
                    "failures": failures,
                    "branch_score": bscore,
                }
            )
            if ok and bscore > best_bscore:
                best_bscore = bscore
                best_idx = idx
                best_bundle = (strat, float(cand_score), float(cand_cost), cand_payload, ok, failures)

        self.total_steps += 1
        committed = False
        verdict_name = "REJECT"
        if best_bundle is not None:
            w_strat, w_score, w_cost, w_payload, w_ok, _ = best_bundle
            prev_best = self.champion_score
            verdict = self.pareto_accept(w_score, w_cost, w_ok)
            verdict_name = ACCEPT_NAMES[verdict]
            delta = float(w_score - prev_best) if prev_best > -1.0e29 else w_score
            ck_after = self.clock.clock()
            if verdict > 0:
                self.champion_score = w_score
                self.champion_cost = w_cost
                self.champion_payload = copy.deepcopy(w_payload)
                self.champion_sha256 = _payload_sha256(self.champion_payload)
                self.accepted_steps += 1
                self.plateau_steps = 0
                slot = self._record_arena(
                    w_strat.name, w_score, w_cost, max(0.0, delta), self.champion_payload, ck_after["elapsed_s"], pin=True
                )
                self.pareto_frontier.add(w_score, w_cost, w_strat.name, slot.sha256, slot.slot_id)
                committed = True
            else:
                self.rejected_steps += 1
                self.plateau_steps += 1
                slot = self._record_arena(
                    w_strat.name, w_score, w_cost, delta, w_payload, ck_after["elapsed_s"], pin=False
                )
                self.pareto_frontier.add(w_score, w_cost, w_strat.name, slot.sha256, slot.slot_id)
        else:
            self.rejected_steps += 1
            self.plateau_steps += 1

        self.score_history.append(self.champion_score)
        return {
            "winner": branches[best_idx].name if best_idx >= 0 else None,
            "winner_branch_score": best_bscore if best_idx >= 0 else None,
            "committed": committed,
            "verdict": verdict_name,
            "branches": results,
        }

    def run(
        self,
        *,
        max_steps: Optional[int] = None,
        on_safe_land: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run iterative deadline-driven optimization until deadline expires or max_steps."""
        t_start = time.monotonic()
        while True:
            if max_steps is not None and self.total_steps >= max_steps:
                break
            ck = self.clock.clock()
            phase = self.clock_phase(ck["elapsed_s"])
            if phase == 4:  # STOP
                break
            if phase == 3 and self.safe_landed:
                break
            if self.safety_margin_s > 0.0 and self.step_ewma_s > 0.0:
                if not self.should_launch_step(ck["elapsed_s"]):
                    break

            phase_name = PHASE_NAMES[phase]
            temp = self.restart_temp(ck["progress"])
            self.last_restart_temp = temp
            base_boost = 1.5 if phase == 0 else (0.5 if phase == 2 else 1.0)
            explore_boost = base_boost + temp
            arm_idx = self.select_arm(explore_boost=explore_boost)
            strat = self.strategies[arm_idx]

            t_step0 = time.monotonic()
            cand_score, cand_cost, cand_payload, raw_ok = strat.fn(
                self.total_steps, phase_name, self.champion_payload
            )
            step_dt = max(0.0, time.monotonic() - t_step0)
            self.step_ewma_s = (
                step_dt if self.total_steps == 0 else (0.7 * self.step_ewma_s + 0.3 * step_dt)
            )

            tests_ok, _fails = self._check_candidate(cand_payload, cand_score, cand_cost, raw_ok)
            prev_best = self.champion_score
            verdict = self.pareto_accept(cand_score, cand_cost, tests_ok)
            accepted = verdict > 0
            delta = float(cand_score - prev_best) if prev_best > -1.0e29 else float(cand_score)

            if accepted:
                reward = 1.0 if verdict == 1 else (0.85 if verdict == 2 else 0.7)
            elif tests_ok:
                reward = 0.1
            else:
                reward = 0.0

            self.total_steps += 1
            self.visits[arm_idx] += 1
            self.rewards[arm_idx] += reward

            ck_after = self.clock.clock()
            if accepted:
                self.champion_score = float(cand_score)
                self.champion_cost = float(cand_cost)
                self.champion_payload = cand_payload
                self.champion_sha256 = _payload_sha256(cand_payload)
                self.accepted_steps += 1
                self.plateau_steps = 0
                slot = self._record_arena(
                    strat.name,
                    cand_score,
                    cand_cost,
                    max(0.0, delta),
                    cand_payload,
                    ck_after["elapsed_s"],
                    pin=True,
                )
                self.pareto_frontier.add(cand_score, cand_cost, strat.name, slot.sha256, slot.slot_id)
            else:
                self.rejected_steps += 1
                self.plateau_steps += 1
                if tests_ok:
                    slot = self._record_arena(
                        strat.name,
                        cand_score,
                        cand_cost,
                        delta,
                        cand_payload,
                        ck_after["elapsed_s"],
                        pin=False,
                    )
                    self.pareto_frontier.add(cand_score, cand_cost, strat.name, slot.sha256, slot.slot_id)

            self.score_history.append(self.champion_score)
            self._append_wal(
                {
                    "type": "step",
                    "step": self.total_steps,
                    "phase": phase_name,
                    "arm": arm_idx,
                    "strategy": strat.name,
                    "cand_score": float(cand_score),
                    "cand_cost": float(cand_cost),
                    "tests_ok": bool(tests_ok),
                    "verdict": ACCEPT_NAMES[verdict],
                    "champion_score": self.champion_score,
                    "champion_cost": self.champion_cost,
                    "champion_sha256": self.champion_sha256,
                    "champion_payload": self.champion_payload if accepted else None,
                    "rewards": list(self.rewards),
                    "visits": list(self.visits),
                    "plateau_steps": self.plateau_steps,
                    "restart_temp": temp,
                    "elapsed_s": ck_after["elapsed_s"],
                }
            )
            if phase == 3:
                self.safe_landed = True
                break

        self.safe_landed = True
        summary = self.summary()
        summary["wall_s"] = max(0.0, time.monotonic() - t_start)
        summary["champion_verified"] = self.verify_champion()
        if on_safe_land is not None:
            on_safe_land(summary)
        self._append_wal({"type": "safe_land", **summary})
        summary["wal_head_sha256"] = self._last_wal_sha256
        return summary

    @classmethod
    def resume_from_journal(
        cls,
        journal_path: str | Path,
        deadline: float | str,
        strategies: List[Strategy],
        *,
        verify_chain: bool = True,
        **kwargs: Any,
    ) -> "XenoPersistentEngine":
        """Verify WAL chain (optional, default True) and reconstruct state to resume."""
        jp = Path(journal_path)
        if verify_chain:
            ok, _n, err = verify_wal_chain(jp)
            if not ok:
                raise ValueError(f"WAL hash chain verification failed: {err}")

        prior_elapsed = 0.0
        last_step: Optional[Dict[str, Any]] = None
        last_payload: Any = None
        last_sha: Optional[str] = None
        last_wal_sha: str = GENESIS_WAL_SHA
        score_hist: List[float] = []
        accepted = 0
        rejected = 0

        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_sha256"):
                last_wal_sha = str(rec["record_sha256"])
            if rec.get("type") == "step":
                last_step = rec
                prior_elapsed = float(rec.get("elapsed_s", prior_elapsed))
                score_hist.append(float(rec["champion_score"]))
                if rec.get("verdict") != "REJECT":
                    accepted += 1
                    last_payload = rec.get("champion_payload")
                    last_sha = rec.get("champion_sha256")
                else:
                    rejected += 1

        eng = cls(
            deadline=deadline,
            strategies=strategies,
            journal_path=jp,
            prior_elapsed_s=prior_elapsed,
            **kwargs,
        )
        eng._last_wal_sha256 = last_wal_sha
        if last_step is not None:
            eng.total_steps = int(last_step["step"])
            eng.rewards = [float(x) for x in last_step["rewards"]]
            eng.visits = [int(x) for x in last_step["visits"]]
            eng.plateau_steps = int(last_step["plateau_steps"])
            eng.accepted_steps = accepted
            eng.rejected_steps = rejected
            eng.score_history = score_hist
            eng.champion_score = float(last_step["champion_score"])
            eng.champion_cost = float(last_step["champion_cost"])
            eng.champion_payload = last_payload
            eng.champion_sha256 = last_sha
            if last_payload is not None:
                slot = eng._record_arena(
                    "resumed_champion",
                    eng.champion_score,
                    eng.champion_cost,
                    0.0,
                    last_payload,
                    prior_elapsed,
                    pin=True,
                )
                eng.pareto_frontier.add(
                    eng.champion_score, eng.champion_cost, "resumed_champion", slot.sha256, slot.slot_id
                )
        return eng

    def summary(self) -> Dict[str, Any]:
        ck = self.clock.clock()
        return {
            "backend": self.backend,
            "total_steps": self.total_steps,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "evictions": self.evictions,
            "arena_used": len(self.arena),
            "xvm_stats": self.xvm_arena.stats(),
            "pareto_frontier_size": len(self.pareto_frontier.entries),
            "champion_score": self.champion_score,
            "champion_cost": self.champion_cost,
            "champion_sha256": self.champion_sha256,
            "stagnation_slope": self.stagnation_slope(),
            "restart_temp": self.last_restart_temp,
            "step_ewma_s": self.step_ewma_s,
            "falsifier_failures": list(self.falsifier_failures),
            "wal_head_sha256": self._last_wal_sha256,
            "elapsed_s": ck["elapsed_s"],
            "deadline_s": ck["deadline_s"],
            "progress": ck["progress"],
            "safe_landed": self.safe_landed,
            "visits": dict(zip((s.name for s in self.strategies), self.visits)),
        }


def _demo(deadline: str) -> int:
    rng = random.Random(2026)

    def _make_arm(name: str, base_score: float, base_cost: float, fail_rate: float) -> Strategy:
        def _run(step: int, phase: str, _champ: Any) -> Tuple[float, float, Any, bool]:
            time.sleep(0.008)
            score = base_score + rng.uniform(-0.03, 0.05) + min(0.15, step * 0.002)
            cost = max(0.2, base_cost + rng.uniform(-0.1, 0.1))
            ok = rng.random() >= fail_rate
            return score, cost, {"strategy": name, "step": step, "phase": phase}, ok

        return Strategy(name, _run)

    strategies = [
        _make_arm("naive_scan", 0.50, 2.0, 0.0),
        _make_arm("spear_slab_fast", 0.82, 0.9, 0.05),
        _make_arm("broken_regression", 0.99, 0.5, 0.90),
        _make_arm("sam_look_tree", 0.78, 1.0, 0.02),
    ]
    eng = XenoPersistentEngine(deadline=deadline, strategies=strategies, arena_slots=6)
    res = eng.run()
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Native Xeno-lang XL Persistent Mode v2.0 runner")
    ap.add_argument("--deadline", default="0.25s", help="Deadline (e.g. 24h, 30m, 10s, 250ms)")
    ap.add_argument("--demo", action="store_true", help="Run demo loop with UCB1 & Pareto gate")
    args = ap.parse_args()
    if args.demo:
        return _demo(args.deadline)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
