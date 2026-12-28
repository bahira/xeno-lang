#!/usr/bin/env python3
"""Looped-LLM XL runtime wrapper, DP-synced depth policies, autotuner, PDL profiler, and ScaleRL-T gate.

Compiles ``tests/loop_runtime.xl`` via ``xlc.py`` into a temp cache directory
outside the repository (never writes ``.c`` or ``.so`` into the repo) and
wires the 6 exported XL kernels into:

  1. ``LoopRuntimeKernels``: typed ctypes wrapper over the compiled XL library.
  2. Stateless DP-synchronized ``DepthPolicy`` hierarchy (``Fixed``, ``Uniform``,
     ``Categorical``, ``PoissonLognormal``, ``Curriculum``, ``Schedule``,
     ``RankOverride``) plus ``parse_depth_spec(spec, seed=0)``.
  3. ``HardwareProfile``, ``probe_hardware()``, ``TunableSpec``,
     ``TunableRegistry``, and ``AutotuneCache`` (explicit args always override).
  4. ``PDLCriticalPathProfiler`` backed by ``loop_pdl_exclusive_us_f64``.
  5. ``ScaleRLTConsistencyGate`` (straight-through loss correction and
     rollout-vs-learner logprob mismatch report).

Pure Python stdlib + ctypes + ``xlc.py`` (zero third-party dependencies).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if (REPO_ROOT / "xlc.py").is_file() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import xlc  # noqa: E402

RUNTIME_DIR = REPO_ROOT / "runtime"
XL_SOURCE = xlc.find_lib_dir() / "loop_runtime.xl"
XLC_PATH = REPO_ROOT / "xlc.py"

XENO_ABI_TAG = "0x00040101u"
MAX_BATCH_DEPTHS = 64
MAX_HEAD_SCORES = 16
MAX_PDL_EVENTS = 64


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------

def _require_int(value: Any, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (got {type(value).__name__}: {value!r})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {value})")
    return int(value)


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {type(value).__name__}: {value!r})")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return fval


def _det_uniform(seed: int, step: int, micro: int, salt: str = "") -> float:
    """Stateless SHA-256 uniform RNG in [0.0, 1.0) keyed strictly by (seed, step, micro, salt)."""
    payload = f"{int(seed)}:{int(step)}:{int(micro)}:{salt}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    raw = int.from_bytes(digest[:8], "big", signed=False)
    return float(raw >> 11) / float(1 << 53)


def _det_normal(seed: int, step: int, micro: int, salt: str = "") -> float:
    """Stateless Box-Muller standard normal draw keyed by (seed, step, micro, salt)."""
    u1 = max(_det_uniform(seed, step, micro, f"{salt}:u1"), 1e-300)
    u2 = _det_uniform(seed, step, micro, f"{salt}:u2")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


# ---------------------------------------------------------------------------
# 1. XL kernel compilation and ctypes wrapper
# ---------------------------------------------------------------------------

def compile_loop_runtime_kernels(out_dir: Optional[Path | str] = None) -> Tuple[ctypes.CDLL, Path]:
    """Compile ``tests/loop_runtime.xl`` via ``xlc.py`` into a temp directory outside the repo."""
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
        else Path(tempfile.gettempdir()) / f"xeno_xl_loop_runtime_{src_hash}"
    )
    resolved_target = target_dir.resolve()
    resolved_repo = REPO_ROOT.resolve()
    if resolved_target == resolved_repo or resolved_repo in resolved_target.parents:
        raise ValueError(
            f"Refusing to emit generated C/SO inside repository: {resolved_target}"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    c_path = target_dir / "loop_runtime.c"
    manifest_path = target_dir / "loop_runtime.json"
    lib_name = (
        "loop_runtime.dll"
        if sys.platform == "win32"
        else ("libloop_runtime.dylib" if sys.platform == "darwin" else "libloop_runtime.so")
    )
    so_path = target_dir / lib_name

    if not so_path.exists() or not manifest_path.exists():
        subprocess.check_call(
            [
                sys.executable,
                str(XLC_PATH),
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

    lib.xl_loop_depth_prefix_active_i32.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xl_loop_depth_prefix_active_i32.restype = ctypes.c_int32

    lib.xl_loop_state_ckpt_rows_i64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.xl_loop_state_ckpt_rows_i64.restype = ctypes.c_int64

    lib.xl_loop_depth_head_choose_i32.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.xl_loop_depth_head_choose_i32.restype = ctypes.c_int32

    lib.xl_loop_curriculum_prob_f64.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.xl_loop_curriculum_prob_f64.restype = ctypes.c_double

    lib.xl_loop_rank_override_i32.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xl_loop_rank_override_i32.restype = ctypes.c_int32

    lib.xl_loop_pdl_exclusive_us_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xl_loop_pdl_exclusive_us_f64.restype = ctypes.c_double

    lib.xl_loop_depth_prefix_all_i32.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xl_loop_depth_prefix_all_i32.restype = None

    lib.xl_loop_pdl_exclusive_all_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.xl_loop_pdl_exclusive_all_f64.restype = None

    return lib, so_path


class LoopRuntimeKernels:
    """Thin typed wrapper over the 8 compiled native XL looped-LLM runtime kernels."""

    def __init__(self, out_dir: Optional[Path | str] = None) -> None:
        self.lib, self.so_path = compile_loop_runtime_kernels(out_dir=out_dir)
        self._depths_buf = (ctypes.c_int32 * MAX_BATCH_DEPTHS)()
        self._counts_buf = (ctypes.c_int32 * MAX_BATCH_DEPTHS)()
        self._scores_buf = (ctypes.c_double * MAX_HEAD_SCORES)()
        self._starts_buf = (ctypes.c_double * MAX_PDL_EVENTS)()
        self._ends_buf = (ctypes.c_double * MAX_PDL_EVENTS)()
        self._excl_buf = (ctypes.c_double * MAX_PDL_EVENTS)()

    def depth_prefix_active(
        self,
        depths: Sequence[int],
        loop_idx: int,
        n: Optional[int] = None,
    ) -> int:
        buf = self._depths_buf
        k = min(len(depths), MAX_BATCH_DEPTHS)
        for i in range(k):
            buf[i] = int(depths[i])
        for i in range(k, MAX_BATCH_DEPTHS):
            buf[i] = 0
        count = len(depths) if n is None else int(n)
        return int(self.lib.xl_loop_depth_prefix_active_i32(buf, count, int(loop_idx)))

    def depth_prefix_all(
        self,
        depths: Sequence[int],
        max_loops: int,
        n: Optional[int] = None,
    ) -> List[int]:
        lim_l = max(0, min(int(max_loops), MAX_BATCH_DEPTHS))
        if lim_l == 0:
            return []
        buf = self._depths_buf
        out = self._counts_buf
        k = min(len(depths), MAX_BATCH_DEPTHS)
        for i in range(k):
            buf[i] = int(depths[i])
        for i in range(k, MAX_BATCH_DEPTHS):
            buf[i] = 0
        count = len(depths) if n is None else int(n)
        self.lib.xl_loop_depth_prefix_all_i32(buf, count, lim_l, out)
        return [int(out[i]) for i in range(lim_l)]

    def state_ckpt_rows(self, stride: int, w: int, a: int, b: int) -> int:
        return int(
            self.lib.xl_loop_state_ckpt_rows_i64(
                int(stride),
                int(w),
                int(a),
                int(b),
            )
        )

    def depth_head_choose(
        self,
        scores: Sequence[float],
        k_min: int,
        tau: float,
        n_scores: Optional[int] = None,
    ) -> int:
        buf = self._scores_buf
        k = min(len(scores), MAX_HEAD_SCORES)
        for i in range(k):
            buf[i] = float(scores[i])
        for i in range(k, MAX_HEAD_SCORES):
            buf[i] = 0.0
        count = len(scores) if n_scores is None else int(n_scores)
        return int(
            self.lib.xl_loop_depth_head_choose_i32(buf, count, int(k_min), float(tau))
        )

    def curriculum_prob(self, step: int, ramp_steps: int) -> float:
        return float(self.lib.xl_loop_curriculum_prob_f64(int(step), int(ramp_steps)))

    def rank_override(
        self,
        base_depth: int,
        k_override: int,
        step: int,
        rank: int,
        world: int,
        frac_num: int,
        frac_den: int,
    ) -> int:
        return int(
            self.lib.xl_loop_rank_override_i32(
                int(base_depth),
                int(k_override),
                int(step),
                int(rank),
                int(world),
                int(frac_num),
                int(frac_den),
            )
        )

    def pdl_exclusive_us(
        self,
        starts: Sequence[float],
        ends: Sequence[float],
        idx: int,
        n: Optional[int] = None,
    ) -> float:
        s_buf = self._starts_buf
        e_buf = self._ends_buf
        ks = min(len(starts), MAX_PDL_EVENTS)
        ke = min(len(ends), MAX_PDL_EVENTS)
        for i in range(ks):
            s_buf[i] = float(starts[i])
        for i in range(ks, MAX_PDL_EVENTS):
            s_buf[i] = 0.0
        for i in range(ke):
            e_buf[i] = float(ends[i])
        for i in range(ke, MAX_PDL_EVENTS):
            e_buf[i] = 0.0
        count = min(len(starts), len(ends)) if n is None else int(n)
        return float(
            self.lib.xl_loop_pdl_exclusive_us_f64(s_buf, e_buf, count, int(idx))
        )

    def pdl_exclusive_all(
        self,
        starts: Sequence[float],
        ends: Sequence[float],
        n: Optional[int] = None,
    ) -> List[float]:
        count = min(len(starts), len(ends)) if n is None else int(n)
        lim = max(0, min(count, MAX_PDL_EVENTS))
        if lim == 0:
            return []
        s_buf = self._starts_buf
        e_buf = self._ends_buf
        out = self._excl_buf
        for i in range(lim):
            s_buf[i] = float(starts[i])
            e_buf[i] = float(ends[i])
        self.lib.xl_loop_pdl_exclusive_all_f64(s_buf, e_buf, lim, out)
        return [float(out[i]) for i in range(lim)]


# ---------------------------------------------------------------------------
# 2. Stateless DP-synchronized DepthPolicy hierarchy
# ---------------------------------------------------------------------------

class DepthPolicy:
    """Base class for stateless, DP-synchronized looped-depth policies.

    Draws depend strictly on ``(seed, step, micro)`` so all data-parallel ranks
    agree without collective communication and checkpoint resume reproduces
    identical depth sequences.
    """

    def sample(self, step: int, micro: int = 0) -> int:
        raise NotImplementedError

    def observe(self, step: int, metrics: Mapping[str, Any]) -> None:
        """Optional feedback hook for telemetry/diagnostics (does not break DP sync)."""
        _require_int(step, "step")
        if not isinstance(metrics, Mapping):
            raise ValueError("metrics must be a mapping")


class Fixed(DepthPolicy):
    def __init__(self, depth: int) -> None:
        self.depth = _require_int(depth, "depth", min_value=1)

    def sample(self, step: int, micro: int = 0) -> int:
        _ = (step, micro)
        return self.depth

    def __repr__(self) -> str:
        return f"Fixed({self.depth})"


class Uniform(DepthPolicy):
    def __init__(self, low: int, high: int, seed: int = 0) -> None:
        self.low = _require_int(low, "low", min_value=1)
        self.high = _require_int(high, "high", min_value=1)
        if self.low > self.high:
            raise ValueError(f"Uniform requires low <= high (got {self.low} > {self.high})")
        self.seed = _require_int(seed, "seed")

    def sample(self, step: int, micro: int = 0) -> int:
        span = self.high - self.low + 1
        u = _det_uniform(self.seed, step, micro, "uniform")
        idx = min(int(u * span), span - 1)
        return self.low + idx

    def __repr__(self) -> str:
        return f"Uniform(low={self.low}, high={self.high}, seed={self.seed})"


class Categorical(DepthPolicy):
    def __init__(
        self,
        depths: Sequence[int],
        weights: Sequence[float],
        seed: int = 0,
    ) -> None:
        if len(depths) == 0 or len(depths) != len(weights):
            raise ValueError("Categorical requires non-empty depths and weights of equal length")
        self.depths: Tuple[int, ...] = tuple(
            _require_int(d, f"depths[{i}]", min_value=1) for i, d in enumerate(depths)
        )
        raw_w = [_require_finite(w, f"weights[{i}]") for i, w in enumerate(weights)]
        if any(w < 0.0 for w in raw_w):
            raise ValueError("Categorical weights must be non-negative")
        total = sum(raw_w)
        if total <= 0.0:
            raise ValueError("Categorical weights must have positive sum")
        self.weights: Tuple[float, ...] = tuple(raw_w)
        cum: List[float] = []
        acc = 0.0
        for w in raw_w:
            acc += w / total
            cum.append(acc)
        cum[-1] = 1.0
        self._cdf: Tuple[float, ...] = tuple(cum)
        self.seed = _require_int(seed, "seed")

    def sample(self, step: int, micro: int = 0) -> int:
        u = _det_uniform(self.seed, step, micro, "categorical")
        for depth, p in zip(self.depths, self._cdf):
            if u < p:
                return depth
        return self.depths[-1]

    def __repr__(self) -> str:
        return f"Categorical(depths={self.depths}, weights={self.weights}, seed={self.seed})"


class PoissonLognormal(DepthPolicy):
    def __init__(
        self,
        k_min: int,
        k_max: int,
        mu: float = 0.0,
        sigma: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.k_min = _require_int(k_min, "k_min", min_value=1)
        self.k_max = _require_int(k_max, "k_max", min_value=1)
        if self.k_min > self.k_max:
            raise ValueError(f"PoissonLognormal requires k_min <= k_max ({self.k_min} > {self.k_max})")
        self.mu = _require_finite(mu, "mu")
        self.sigma = _require_finite(sigma, "sigma")
        if self.sigma < 0.0:
            raise ValueError(f"PoissonLognormal sigma must be >= 0 (got {self.sigma})")
        self.seed = _require_int(seed, "seed")

    def sample(self, step: int, micro: int = 0) -> int:
        z = _det_normal(self.seed, step, micro, "pois_ln_rate")
        # Clamp exponent to avoid overflow on extreme tail draws.
        exponent = max(min(self.mu + self.sigma * z, 20.0), -20.0)
        lam = math.exp(exponent)
        if lam <= 500.0:
            # Stateless Knuth Poisson draw.
            limit = math.exp(-lam)
            k = 0
            p = 1.0
            while True:
                k += 1
                u = _det_uniform(self.seed, step, micro, f"pois_ln:{k}")
                p *= u
                if p <= limit:
                    draw = k - 1
                    break
        else:
            zn = _det_normal(self.seed, step, micro, "pois_ln_large")
            draw = int(round(lam + math.sqrt(lam) * zn))
        if draw < self.k_min:
            return self.k_min
        if draw > self.k_max:
            return self.k_max
        return draw

    def __repr__(self) -> str:
        return (
            f"PoissonLognormal(k_min={self.k_min}, k_max={self.k_max}, "
            f"mu={self.mu}, sigma={self.sigma}, seed={self.seed})"
        )


class Curriculum(DepthPolicy):
    def __init__(
        self,
        base: DepthPolicy,
        target: DepthPolicy,
        ramp_steps: int,
        seed: int = 0,
        kernels: Optional[LoopRuntimeKernels] = None,
    ) -> None:
        self.base = base
        self.target = target
        self.ramp_steps = _require_int(ramp_steps, "ramp_steps")
        self.seed = _require_int(seed, "seed")
        self.kernels = kernels

    def prob(self, step: int) -> float:
        s = _require_int(step, "step")
        if self.kernels is not None:
            return self.kernels.curriculum_prob(s, self.ramp_steps)
        if self.ramp_steps <= 0 or s >= self.ramp_steps:
            return 1.0
        if s <= 0:
            return 0.0
        return float(s) / float(self.ramp_steps)

    def sample(self, step: int, micro: int = 0) -> int:
        p = self.prob(step)
        u = _det_uniform(self.seed, step, micro, "curriculum")
        if u < p:
            return self.target.sample(step, micro)
        return self.base.sample(step, micro)

    def observe(self, step: int, metrics: Mapping[str, Any]) -> None:
        super().observe(step, metrics)
        self.base.observe(step, metrics)
        self.target.observe(step, metrics)

    def __repr__(self) -> str:
        return (
            f"Curriculum(base={self.base!r}, target={self.target!r}, "
            f"ramp_steps={self.ramp_steps}, seed={self.seed})"
        )


class Schedule(DepthPolicy):
    def __init__(self, stages: Sequence[Tuple[int, DepthPolicy]]) -> None:
        if not stages:
            raise ValueError("Schedule requires at least one (start_step, policy) stage")
        parsed: List[Tuple[int, DepthPolicy]] = []
        seen_steps: set[int] = set()
        for start_step, policy in stages:
            st = _require_int(start_step, "start_step", min_value=0)
            if st in seen_steps:
                raise ValueError(f"Schedule contains duplicate start_step={st}")
            if not isinstance(policy, DepthPolicy):
                raise ValueError(f"Schedule stage policy must be a DepthPolicy (got {type(policy).__name__})")
            seen_steps.add(st)
            parsed.append((st, policy))
        parsed.sort(key=lambda item: item[0])
        self.stages: Tuple[Tuple[int, DepthPolicy], ...] = tuple(parsed)

    def active_policy(self, step: int) -> DepthPolicy:
        s = _require_int(step, "step")
        chosen = self.stages[0][1]
        for start_step, policy in self.stages:
            if s >= start_step:
                chosen = policy
            else:
                break
        return chosen

    def sample(self, step: int, micro: int = 0) -> int:
        return self.active_policy(step).sample(step, micro)

    def observe(self, step: int, metrics: Mapping[str, Any]) -> None:
        super().observe(step, metrics)
        self.active_policy(step).observe(step, metrics)

    def __repr__(self) -> str:
        return f"Schedule({list(self.stages)!r})"


class RankOverride(DepthPolicy):
    def __init__(
        self,
        base: DepthPolicy,
        k_override: int,
        world: int,
        frac_num: int = 1,
        frac_den: int = 4,
        *,
        rank: int = 0,
        kernels: Optional[LoopRuntimeKernels] = None,
    ) -> None:
        self.base = base
        self.k_override = _require_int(k_override, "k_override", min_value=1)
        self.world = _require_int(world, "world")
        self.frac_num = _require_int(frac_num, "frac_num")
        self.frac_den = _require_int(frac_den, "frac_den")
        self.rank = _require_int(rank, "rank")
        self.kernels = kernels

    def sample_for_rank(self, step: int, micro: int = 0, rank: Optional[int] = None) -> int:
        s = _require_int(step, "step")
        r = self.rank if rank is None else _require_int(rank, "rank")
        base_d = self.base.sample(s, micro)
        if self.kernels is not None:
            return self.kernels.rank_override(
                base_d,
                self.k_override,
                s,
                r,
                self.world,
                self.frac_num,
                self.frac_den,
            )
        if self.world <= 0 or self.frac_num <= 0 or self.frac_den <= 0:
            return base_d
        n_ov = (self.world * self.frac_num) // self.frac_den
        n_ov = max(1, min(n_ov, self.world))
        shift = ((s % self.world) * n_ov) % self.world
        d = ((r % self.world) - shift + self.world) % self.world
        return self.k_override if d < n_ov else base_d

    def sample(self, step: int, micro: int = 0) -> int:
        return self.sample_for_rank(step, micro, self.rank)

    def observe(self, step: int, metrics: Mapping[str, Any]) -> None:
        super().observe(step, metrics)
        self.base.observe(step, metrics)

    def __repr__(self) -> str:
        return (
            f"RankOverride(base={self.base!r}, k_override={self.k_override}, "
            f"world={self.world}, frac={self.frac_num}/{self.frac_den}, rank={self.rank})"
        )


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in depth spec: {text!r}")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_depth_spec(
    spec: str,
    seed: int = 0,
    kernels: Optional[LoopRuntimeKernels] = None,
) -> DepthPolicy:
    """Parse a declarative depth policy spec into a stateless ``DepthPolicy``."""
    if not isinstance(spec, str):
        raise ValueError(f"depth spec must be a string (got {type(spec).__name__})")
    raw = spec.strip()
    if not raw:
        raise ValueError("depth spec must not be empty")

    # Plain integer literal -> Fixed(k)
    if re.fullmatch(r"\d+", raw):
        return Fixed(int(raw))

    # Accept either "name(args)" or "name:args"
    if "(" in raw and raw.endswith(")"):
        idx = raw.index("(")
        name = raw[:idx].strip().lower()
        body = raw[idx + 1 : -1].strip()
    elif ":" in raw:
        name, body = raw.split(":", 1)
        name = name.strip().lower()
        body = body.strip()
    else:
        raise ValueError(f"Unrecognized depth spec: {spec!r}")

    if not body:
        raise ValueError(f"Depth spec {name!r} requires arguments: {spec!r}")

    parts = _split_top_level(body, ",")

    if name == "fixed":
        if len(parts) != 1:
            raise ValueError(f"fixed spec expects 1 argument, got {spec!r}")
        return Fixed(int(parts[0]))

    if name == "uniform":
        if len(parts) == 1 and ".." in parts[0]:
            lo_s, hi_s = parts[0].split("..", 1)
            return Uniform(int(lo_s.strip()), int(hi_s.strip()), seed=seed)
        if len(parts) != 2:
            raise ValueError(f"uniform spec expects low,high or low..high, got {spec!r}")
        return Uniform(int(parts[0]), int(parts[1]), seed=seed)

    if name == "categorical":
        depths: List[int] = []
        weights: List[float] = []
        for item in parts:
            if "=" in item:
                k_s, w_s = item.split("=", 1)
            elif ":" in item:
                k_s, w_s = item.split(":", 1)
            else:
                raise ValueError(f"Invalid categorical entry {item!r} in {spec!r}")
            depths.append(int(k_s.strip()))
            weights.append(float(w_s.strip()))
        return Categorical(depths, weights, seed=seed)

    if name in ("poisson_lognormal", "poisson-lognormal", "pois_ln"):
        pos: List[str] = []
        kw: Dict[str, str] = {}
        for item in parts:
            if "=" in item:
                k, v = item.split("=", 1)
                kw[k.strip().lower()] = v.strip()
            else:
                pos.append(item)
        if len(pos) < 2:
            raise ValueError(f"poisson_lognormal expects at least k_min,k_max: {spec!r}")
        k_min = int(pos[0])
        k_max = int(pos[1])
        mu = float(kw["mu"]) if "mu" in kw else (float(pos[2]) if len(pos) >= 3 else 0.0)
        sigma = float(kw["sigma"]) if "sigma" in kw else (float(pos[3]) if len(pos) >= 4 else 0.5)
        return PoissonLognormal(k_min, k_max, mu=mu, sigma=sigma, seed=seed)

    if name == "curriculum":
        kw_c: Dict[str, str] = {}
        pos_c: List[str] = []
        for item in parts:
            if "=" in item:
                k, v = item.split("=", 1)
                kw_c[k.strip().lower()] = v.strip()
            else:
                pos_c.append(item)
        if kw_c:
            ramp = int(kw_c["ramp"])
            base_p = parse_depth_spec(kw_c["from"], seed=seed, kernels=kernels)
            target_p = parse_depth_spec(kw_c["to"], seed=seed + 1, kernels=kernels)
        elif len(pos_c) == 3:
            ramp = int(pos_c[0])
            base_p = parse_depth_spec(pos_c[1], seed=seed, kernels=kernels)
            target_p = parse_depth_spec(pos_c[2], seed=seed + 1, kernels=kernels)
        else:
            raise ValueError(
                f"curriculum expects ramp=N,from=P,to=Q or N,P,Q: {spec!r}"
            )
        return Curriculum(base_p, target_p, ramp_steps=ramp, seed=seed, kernels=kernels)

    if name == "schedule":
        stages: List[Tuple[int, DepthPolicy]] = []
        for item in parts:
            if "=" not in item:
                raise ValueError(f"schedule stage must be step=policy, got {item!r}")
            st_s, pol_s = item.split("=", 1)
            stages.append((int(st_s.strip()), parse_depth_spec(pol_s.strip(), seed=seed, kernels=kernels)))
        return Schedule(stages)

    if name in ("rank_override", "elr"):
        kw_r: Dict[str, str] = {}
        for item in parts:
            if "=" not in item:
                raise ValueError(f"rank_override expects key=value pairs, got {item!r}")
            k, v = item.split("=", 1)
            kw_r[k.strip().lower()] = v.strip()
        if not {"base", "k", "world"}.issubset(kw_r):
            raise ValueError(f"rank_override requires base, k, and world: {spec!r}")
        base_p = parse_depth_spec(kw_r["base"], seed=seed, kernels=kernels)
        k_ov = int(kw_r["k"])
        world = int(kw_r["world"])
        frac_num, frac_den = 1, 4
        if "frac" in kw_r:
            if "/" in kw_r["frac"]:
                fn_s, fd_s = kw_r["frac"].split("/", 1)
                frac_num, frac_den = int(fn_s.strip()), int(fd_s.strip())
            else:
                raise ValueError(f"rank_override frac must be num/den, got {kw_r['frac']!r}")
        rank = int(kw_r.get("rank", "0"))
        return RankOverride(
            base_p,
            k_ov,
            world,
            frac_num=frac_num,
            frac_den=frac_den,
            rank=rank,
            kernels=kernels,
        )

    raise ValueError(f"Unknown depth policy kind {name!r} in {spec!r}")


# ---------------------------------------------------------------------------
# 3. Hardware probing, TunableRegistry, and AutotuneCache
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HardwareProfile:
    platform_system: str
    machine: str
    cpu_count: int
    python_version: str
    mem_bandwidth_gb_s: float
    dot_gflops: float
    dispatch_overhead_us: float
    abi_tag: str = XENO_ABI_TAG
    processor: str = ""

    def fingerprint(self) -> str:
        """Stable SHA-256 hardware + ABI fingerprint (excludes noisy timings)."""
        key = "|".join(
            [
                self.platform_system,
                self.machine,
                self.processor,
                str(self.cpu_count),
                self.abi_tag,
            ]
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def probe_hardware(
    *,
    mem_bytes: int = 1 << 20,
    mem_iters: int = 8,
    dot_n: int = 2048,
    dot_iters: int = 20,
    dispatch_iters: int = 5000,
    abi_tag: str = XENO_ABI_TAG,
) -> HardwareProfile:
    """Measure real host memory-copy BW, dot-product throughput, and dispatch overhead."""
    mem_bytes = _require_int(mem_bytes, "mem_bytes", min_value=1024)
    mem_iters = _require_int(mem_iters, "mem_iters", min_value=1)
    dot_n = _require_int(dot_n, "dot_n", min_value=64)
    dot_iters = _require_int(dot_iters, "dot_iters", min_value=1)
    dispatch_iters = _require_int(dispatch_iters, "dispatch_iters", min_value=100)

    # 1. Memory copy bandwidth (read + write = 2 * mem_bytes per iteration).
    src = bytearray(b"\x5a" * mem_bytes)
    dst = bytearray(mem_bytes)
    dst[:] = src  # warmup
    t0 = time.perf_counter()
    for _ in range(mem_iters):
        dst[:] = src
    dt_mem = max(time.perf_counter() - t0, 1e-12)
    mem_bw_gb_s = (2.0 * mem_bytes * mem_iters) / dt_mem / 1e9

    # 2. Dot-product floating-point throughput (2 * dot_n FLOPs per iteration).
    va = [float((i % 97) + 1) * 0.01 for i in range(dot_n)]
    vb = [float((i % 89) + 1) * 0.02 for i in range(dot_n)]
    sink = sum(map(operator.mul, va, vb))  # warmup
    t0 = time.perf_counter()
    for _ in range(dot_iters):
        sink += sum(map(operator.mul, va, vb))
    dt_dot = max(time.perf_counter() - t0, 1e-12)
    if not math.isfinite(sink):
        raise RuntimeError("dot probe produced non-finite value")
    dot_gflops = (2.0 * dot_n * dot_iters) / dt_dot / 1e9

    # 3. Call dispatch overhead (microseconds per call).
    def _noop(x: int) -> int:
        return x

    acc = 0
    _ = _noop(0)  # warmup
    t0 = time.perf_counter()
    for i in range(dispatch_iters):
        acc += _noop(i)
    dt_disp = max(time.perf_counter() - t0, 1e-12)
    if acc < 0:
        raise RuntimeError("dispatch probe corrupted accumulator")
    dispatch_overhead_us = (dt_disp * 1e6) / float(dispatch_iters)

    return HardwareProfile(
        platform_system=platform.system(),
        machine=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        python_version=platform.python_version(),
        mem_bandwidth_gb_s=mem_bw_gb_s,
        dot_gflops=dot_gflops,
        dispatch_overhead_us=dispatch_overhead_us,
        abi_tag=abi_tag,
        processor=platform.processor(),
    )


@dataclass(frozen=True)
class TunableSpec:
    name: str
    choices: Tuple[Any, ...]
    default: Any
    goals: Tuple[str, ...] = ("latency", "throughput", "memory")
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("TunableSpec.name must be a non-empty string")
        if not self.choices:
            raise ValueError(f"TunableSpec {self.name!r} must have at least one choice")
        if self.default not in self.choices:
            raise ValueError(
                f"TunableSpec {self.name!r} default {self.default!r} not in choices {self.choices!r}"
            )


class TunableRegistry:
    """Registry of autotunable runtime knobs and their legal choice domains."""

    def __init__(self, specs: Sequence[TunableSpec] = ()) -> None:
        self._specs: Dict[str, TunableSpec] = {}
        for s in specs:
            self.register(s)

    def register(self, spec: TunableSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Tunable {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> TunableSpec:
        return self._specs[name]

    def specs(self) -> Dict[str, TunableSpec]:
        return dict(self._specs)

    def default_settings(self) -> Dict[str, Any]:
        return {name: spec.default for name, spec in self._specs.items()}

    def validate(self, name: str, value: Any) -> Any:
        if name not in self._specs:
            raise KeyError(f"Unknown tunable {name!r}")
        spec = self._specs[name]
        if value not in spec.choices:
            raise ValueError(
                f"Invalid value {value!r} for tunable {name!r}; allowed: {spec.choices!r}"
            )
        return value

    def tune(
        self,
        goal: str,
        evaluator: Callable[[Mapping[str, Any]], float],
        *,
        profile: Optional[HardwareProfile] = None,
        cache: Optional["AutotuneCache"] = None,
    ) -> Dict[str, Any]:
        """Deterministic coordinate search maximizing ``evaluator(settings)``."""
        best = self.default_settings()
        best_score = _require_finite(evaluator(best), "evaluator(default)")
        for name, spec in self._specs.items():
            if goal not in spec.goals:
                continue
            for choice in spec.choices:
                if choice == best[name]:
                    continue
                cand = dict(best)
                cand[name] = choice
                score = _require_finite(evaluator(cand), f"evaluator({name}={choice!r})")
                if score > best_score:
                    best = cand
                    best_score = score
        if cache is not None and profile is not None:
            cache.put(profile, goal, best)
        return best


@dataclass
class AutotuneCache:
    """JSON-persisted autotune cache keyed by hardware fingerprint + ABI tag."""

    path: Path
    abi_tag: str = XENO_ABI_TAG
    _entries: Dict[str, Dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.load()

    def cache_key(self, profile: HardwareProfile, goal: str) -> str:
        return f"{profile.fingerprint()}:{self.abi_tag}:{goal}"

    def load(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.exists():
            self._entries = {}
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"AutotuneCache file {self.path} must contain a JSON object")
        self._entries = {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
        return dict(self._entries)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self._entries, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.path)

    def get(self, profile: HardwareProfile, goal: str) -> Optional[Dict[str, Any]]:
        entry = self._entries.get(self.cache_key(profile, goal))
        return dict(entry) if entry is not None else None

    def put(self, profile: HardwareProfile, goal: str, settings: Mapping[str, Any]) -> None:
        self._entries[self.cache_key(profile, goal)] = dict(settings)
        self.save()

    def resolve_settings(
        self,
        goal: str,
        explicit_args: Optional[Mapping[str, Any]] = None,
        *,
        profile: Optional[HardwareProfile] = None,
        registry: Optional[TunableRegistry] = None,
    ) -> Dict[str, Any]:
        """Resolve settings with precedence: explicit_args > cached tuned > defaults."""
        resolved: Dict[str, Any] = registry.default_settings() if registry is not None else {}
        if profile is not None:
            cached = self.get(profile, goal)
            if cached is not None:
                resolved.update(cached)
        if explicit_args is not None:
            for k, v in explicit_args.items():
                if v is not None:
                    resolved[k] = v
        return resolved


# ---------------------------------------------------------------------------
# 4. PDLCriticalPathProfiler (backed by compiled XL kernel)
# ---------------------------------------------------------------------------

class PDLCriticalPathProfiler:
    """Critical-path profiler for overlapping PDL stages using ``loop_pdl_exclusive_us_f64``."""

    def __init__(self, kernels: Optional[LoopRuntimeKernels] = None) -> None:
        self.kernels = kernels if kernels is not None else LoopRuntimeKernels()
        self._events: List[Tuple[str, float, float]] = []

    def record(self, name: str, start_us: float, end_us: float) -> None:
        s = _require_finite(start_us, "start_us")
        e = _require_finite(end_us, "end_us")
        if e < s:
            raise ValueError(f"Event {name!r} has end_us ({e}) < start_us ({s})")
        self._events.append((str(name), s, e))

    def clear(self) -> None:
        self._events.clear()

    def analyze(self) -> Dict[str, Any]:
        n = len(self._events)
        if n == 0:
            return {
                "events": [],
                "makespan_us": 0.0,
                "active_union_us": 0.0,
                "idle_gap_us": 0.0,
                "total_span_us": 0.0,
                "total_exclusive_us": 0.0,
                "hidden_latency_ratio": 1.0,
                "is_start_ordered": True,
                "ordered_sum_matches_active": True,
                "ordered_sum_matches_makespan": True,
                "used_xl_kernel": True,
            }

        starts = [ev[1] for ev in self._events]
        ends = [ev[2] for ev in self._events]
        used_xl = True
        xl_n = min(n, MAX_PDL_EVENTS)
        xl_excls = self.kernels.pdl_exclusive_all(starts, ends, n=xl_n)
        running_max_end = float("-inf")
        rows: List[Dict[str, Any]] = []
        total_span = 0.0
        total_excl = 0.0

        for i, (name, s, e) in enumerate(self._events):
            span_us = e - s
            if i < xl_n:
                excl_us = xl_excls[i]
            else:
                used_xl = False
                eff_start = max(s, running_max_end)
                excl_us = max(0.0, e - eff_start)
            if e > running_max_end:
                running_max_end = e
            hidden_ratio = span_us / max(excl_us, 1e-12)
            total_span += span_us
            total_excl += excl_us
            rows.append(
                {
                    "name": name,
                    "start_us": s,
                    "end_us": e,
                    "span_us": span_us,
                    "exclusive_us": excl_us,
                    "hidden_latency_ratio": hidden_ratio,
                }
            )

        makespan_us = max(ends) - min(starts)
        # Union length of all intervals [s, e] gives exact non-idle coverage.
        intervals = sorted(zip(starts, ends))
        cur_s, cur_e = intervals[0]
        active_union_us = 0.0
        for s, e in intervals[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                active_union_us += cur_e - cur_s
                cur_s, cur_e = s, e
        active_union_us += cur_e - cur_s
        idle_gap_us = max(0.0, makespan_us - active_union_us)

        is_start_ordered = all(starts[i] <= starts[i + 1] for i in range(n - 1))
        ordered_sum_matches_active = is_start_ordered and math.isclose(
            total_excl, active_union_us, rel_tol=1e-9, abs_tol=1e-9
        )
        ordered_sum_matches_makespan = is_start_ordered and math.isclose(
            total_excl, makespan_us, rel_tol=1e-9, abs_tol=1e-9
        )

        return {
            "events": rows,
            "makespan_us": makespan_us,
            "active_union_us": active_union_us,
            "idle_gap_us": idle_gap_us,
            "total_span_us": total_span,
            "total_exclusive_us": total_excl,
            "hidden_latency_ratio": total_span / max(total_excl, 1e-12),
            "is_start_ordered": is_start_ordered,
            "ordered_sum_matches_active": ordered_sum_matches_active,
            "ordered_sum_matches_makespan": ordered_sum_matches_makespan,
            "used_xl_kernel": used_xl,
        }


# ---------------------------------------------------------------------------
# 5. ScaleRLTConsistencyGate
# ---------------------------------------------------------------------------

class ScaleRLTConsistencyGate:
    """Straight-through scheduled-vs-dense loss correction and logprob mismatch gate."""

    @staticmethod
    def straight_through(
        l_sched: float,
        l_dense: float,
    ) -> Tuple[float, Callable[[float], Tuple[float, float]]]:
        """Return forward value ``l_sched`` and backward passing upstream grad to ``l_dense``."""
        ls = _require_finite(l_sched, "l_sched")
        _ = _require_finite(l_dense, "l_dense")

        def _backward(upstream_grad: float = 1.0) -> Tuple[float, float]:
            g = _require_finite(upstream_grad, "upstream_grad")
            return (0.0, g)

        return ls, _backward

    @staticmethod
    def forward_and_grad(
        l_sched: float,
        l_dense: float,
        upstream_grad: float = 1.0,
    ) -> Dict[str, float]:
        ls = _require_finite(l_sched, "l_sched")
        ld = _require_finite(l_dense, "l_dense")
        val, bwd = ScaleRLTConsistencyGate.straight_through(ls, ld)
        g_sched, g_dense = bwd(upstream_grad)
        return {
            "value": val,
            "l_sched": ls,
            "l_dense": ld,
            "st_delta": ls - ld,
            "grad_l_sched": g_sched,
            "grad_l_dense": g_dense,
        }

    @staticmethod
    def check_logprobs(
        rollout_logprobs: Sequence[float],
        learner_logprobs: Sequence[float],
        *,
        max_abs_tol: float = 0.05,
        mean_abs_tol: float = 0.01,
    ) -> Dict[str, Any]:
        """Audit rollout-vs-learner token logprobs for numerical/policy mismatch."""
        issues: List[str] = []
        n_r = len(rollout_logprobs)
        n_l = len(learner_logprobs)
        if n_r == 0 or n_l == 0:
            raise ValueError("logprob sequences must be non-empty")
        if n_r != n_l:
            raise ValueError(f"logprob length mismatch: rollout={n_r}, learner={n_l}")

        non_finite = 0
        abs_diffs: List[float] = []
        sq_diffs: List[float] = []
        kl_terms: List[float] = []
        max_ratio = 0.0

        for i, (lp_r, lp_l) in enumerate(zip(rollout_logprobs, learner_logprobs)):
            fr = float(lp_r)
            fl = float(lp_l)
            if not (math.isfinite(fr) and math.isfinite(fl)):
                non_finite += 1
                issues.append(f"index {i}: non-finite logprob (rollout={fr!r}, learner={fl!r})")
                continue
            log_r = fl - fr
            ad = abs(log_r)
            abs_diffs.append(ad)
            sq_diffs.append(log_r * log_r)
            clamped = max(min(log_r, 50.0), -50.0)
            ratio = math.exp(clamped)
            if ratio > max_ratio:
                max_ratio = ratio
            kl_terms.append(ratio - 1.0 - clamped)

        if abs_diffs:
            max_abs = max(abs_diffs)
            mean_abs = sum(abs_diffs) / float(len(abs_diffs))
            rmse = math.sqrt(sum(sq_diffs) / float(len(sq_diffs)))
            approx_kl = sum(kl_terms) / float(len(kl_terms))
        else:
            max_abs = float("inf")
            mean_abs = float("inf")
            rmse = float("inf")
            approx_kl = float("inf")

        if non_finite == 0:
            if max_abs > max_abs_tol:
                issues.append(f"max_abs_diff {max_abs:.6g} exceeds tol {max_abs_tol:.6g}")
            if mean_abs > mean_abs_tol:
                issues.append(f"mean_abs_diff {mean_abs:.6g} exceeds tol {mean_abs_tol:.6g}")

        return {
            "passed": not issues,
            "count": n_r,
            "non_finite_count": non_finite,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "rmse": rmse,
            "approx_kl": approx_kl,
            "max_ratio": max_ratio,
            "issues": issues,
        }
