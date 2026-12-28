"""Deterministic property testing and counterexample shrinking for XL kernels.

Pure Python stdlib (MIT, clean-room). Compiles generated C99 strictly inside
``tempfile.TemporaryDirectory()`` so no binaries enter the repository tree.
"""
from __future__ import annotations

import ctypes
import math
import os
import random
import subprocess
import tempfile
from typing import Any, Callable, Optional

from .facts import sign_facts_receipt

PROP_SCALAR_CTYPES: dict[str, Any] = {
    "bool": ctypes.c_bool,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "usize": ctypes.c_size_t,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
}

_UNSIGNED_TYPES = frozenset({"u32", "u64", "usize"})
_SIGNED_TYPES = frozenset({"i32", "i64"})
_FLOAT_TYPES = frozenset({"f32", "f64"})

_INT_BOUNDARY = (0, 1, -1, 2, 7, 16, 25, 31, 32, 64, 100, 1024)
_UINT_BOUNDARY = (0, 1, 2, 3, 7, 8, 16, 25, 31, 32, 64, 1024)
_FLOAT_BOUNDARY = (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 10.0, 1e-3, -1e-3, 100.0, -100.0, 0.25)


def _snap_scalar(base: str, val: Any) -> Any:
    if base == "bool":
        return bool(val)
    if base == "i32":
        return ctypes.c_int32(int(val)).value
    if base == "i64":
        return ctypes.c_int64(int(val)).value
    if base == "u32":
        return ctypes.c_uint32(max(0, int(val))).value
    if base in ("u64", "usize"):
        return ctypes.c_uint64(max(0, int(val))).value
    if base == "f32":
        return ctypes.c_float(float(val)).value
    if base == "f64":
        return float(val)
    raise ValueError(f"unsupported property scalar type: {base!r}")


def _gen_value(base: str, rng: random.Random, trial: int) -> Any:
    if base == "bool":
        return (trial % 2 == 1) if trial < 12 else rng.choice((False, True))
    if base in _UNSIGNED_TYPES:
        if trial < len(_UINT_BOUNDARY):
            return _UINT_BOUNDARY[trial]
        band = rng.random()
        if band < 0.35:
            return rng.randint(0, 64)
        if band < 0.70:
            return rng.randint(0, 10_000)
        return rng.randint(0, 1_000_000)
    if base in _SIGNED_TYPES:
        if trial < len(_INT_BOUNDARY):
            return _INT_BOUNDARY[trial]
        band = rng.random()
        if band < 0.30:
            return rng.randint(-64, 64)
        if band < 0.65:
            return rng.randint(-1000, 1000)
        if band < 0.95:
            return rng.randint(-1_000_000, 1_000_000)
        if base == "i32":
            return rng.choice((2**31 - 1, -(2**31 - 1)))
        return rng.choice((2**63 - 1, -(2**63 - 1)))
    if base in _FLOAT_TYPES:
        if trial < len(_FLOAT_BOUNDARY):
            return _snap_scalar(base, _FLOAT_BOUNDARY[trial])
        band = rng.random()
        if band < 0.35:
            v = rng.uniform(-10.0, 10.0)
        elif band < 0.75:
            v = rng.uniform(-1000.0, 1000.0)
        else:
            v = rng.uniform(-1e5, 1e5)
        return _snap_scalar(base, v)
    raise ValueError(f"unsupported property scalar type: {base!r}")


def _to_c_arg(base: str, val: Any) -> Any:
    return PROP_SCALAR_CTYPES[base](val)


def shrink_args(
    fails_fn: Callable[[tuple[Any, ...]], bool],
    failing_args: list[Any],
    param_types: list[str],
    max_steps: int = 512,
) -> tuple[list[Any], int]:
    """Deterministically minimize a failing scalar argument tuple."""
    cur = [_snap_scalar(t, v) for t, v in zip(param_types, failing_args)]
    steps = 0

    def try_cand(idx: int, val: Any) -> bool:
        nonlocal steps
        if steps >= max_steps:
            return False
        snapped = _snap_scalar(param_types[idx], val)
        if snapped == cur[idx]:
            return False
        cand = list(cur)
        cand[idx] = snapped
        steps += 1
        if fails_fn(tuple(cand)):
            cur[idx] = snapped
            return True
        return False

    improved = True
    while improved and steps < max_steps:
        improved = False
        for i, base in enumerate(param_types):
            if steps >= max_steps:
                break
            val = cur[i]
            if base == "bool":
                if val is True and try_cand(i, False):
                    improved = True
            elif base in _UNSIGNED_TYPES:
                if val > 0:
                    if try_cand(i, 0):
                        improved = True
                        continue
                    lo, hi = 0, int(val)
                    while lo + 1 < hi and steps < max_steps:
                        mid = (lo + hi) // 2
                        if try_cand(i, mid):
                            hi = int(cur[i])
                            improved = True
                        else:
                            lo = mid
                    if hi > 0 and try_cand(i, hi - 1):
                        improved = True
            elif base in _SIGNED_TYPES:
                if val != 0:
                    if try_cand(i, 0):
                        improved = True
                        continue
                    if val < 0 and try_cand(i, -int(val)):
                        improved = True
                        val = cur[i]
                    sign = -1 if val < 0 else 1
                    lo, hi = 0, abs(int(val))
                    while lo + 1 < hi and steps < max_steps:
                        mid = (lo + hi) // 2
                        if try_cand(i, sign * mid):
                            hi = abs(int(cur[i]))
                            improved = True
                        else:
                            lo = mid
                    if hi > 0 and try_cand(i, sign * (hi - 1)):
                        improved = True
            elif base in _FLOAT_TYPES:
                fval = float(val)
                if not math.isfinite(fval):
                    continue
                for probe in (0.0, 1.0, -1.0):
                    if try_cand(i, probe):
                        improved = True
                        fval = float(cur[i])
                if fval < 0.0 and try_cand(i, -fval):
                    improved = True
                    fval = float(cur[i])
                trunc = float(int(fval)) if abs(fval) < 1e15 else fval
                if trunc != fval and try_cand(i, trunc):
                    improved = True
                    fval = float(cur[i])
                lo_f, hi_f = 0.0, fval
                for _ in range(24):
                    if steps >= max_steps or hi_f == 0.0:
                        break
                    mid_f = lo_f + (hi_f - lo_f) * 0.5
                    if _snap_scalar(base, mid_f) in (_snap_scalar(base, lo_f), _snap_scalar(base, hi_f)):
                        break
                    if try_cand(i, mid_f):
                        hi_f = float(cur[i])
                        improved = True
                    else:
                        lo_f = mid_f
    return cur, steps


def check_kernel_property(
    lib_fn: Any,
    param_types: list[str],
    predicate: Callable[..., bool],
    *,
    runs: int = 200,
    seed: int = 20261228,
    name: str = "kernel",
) -> dict[str, Any]:
    """Run stratified random property checks against a ctypes-bound XL kernel."""
    rng = random.Random(seed)

    def eval_fails(args: tuple[Any, ...]) -> bool:
        c_args = [_to_c_arg(t, v) for t, v in zip(param_types, args)]
        res = lib_fn(*c_args)
        return not bool(predicate(*args, res))

    for trial in range(runs):
        args = [_gen_value(t, rng, trial) for t in param_types]
        if eval_fails(tuple(args)):
            minimal, shrink_steps = shrink_args(eval_fails, args, param_types)
            repro = eval_fails(tuple(minimal))
            return {
                "name": name,
                "status": "FAIL",
                "trials_run": trial + 1,
                "seed": seed,
                "failing_trial": trial,
                "initial_counterexample": args,
                "minimal_counterexample": minimal,
                "shrink_steps": shrink_steps,
                "replay_reproduces": repro,
            }
    return {
        "name": name,
        "status": "PASS",
        "trials_run": runs,
        "seed": seed,
    }


def _find_prop_targets(
    xlc_mod: Any,
    prog: Any,
    fn_names: Optional[list[str]],
) -> list[tuple[str, list[str], str]]:
    ck = xlc_mod.Checker(prog)
    ck.check()
    targets: list[tuple[str, list[str], str]] = []
    wanted = set(fn_names) if fn_names is not None else None
    found: set[str] = set()
    for d in prog.decls:
        if not (isinstance(d, xlc_mod.Fn) and not d.extern):
            continue
        is_selected = (d.name in wanted) if wanted is not None else ("prop" in d.attrs)
        if not is_selected:
            continue
        if d.generics:
            raise xlc_mod.XLError(
                f"@prop function {d.name!r} cannot be generic",
                d.line, d.col, getattr(d, "file", None),
            )
        params, ret = ck.fns[d.name]
        if ret.is_array or ret.ptr or ret.base not in ("bool", "i32"):
            raise xlc_mod.XLError(
                f"@prop function {d.name!r} must return bool or i32, got {ret}",
                d.line, d.col, getattr(d, "file", None),
            )
        ptypes: list[str] = []
        for pname, pt in params:
            if pt.is_array or pt.ptr or pt.base not in PROP_SCALAR_CTYPES:
                raise xlc_mod.XLError(
                    f"@prop function {d.name!r}: parameter {pname!r} must be a supported scalar, got {pt}",
                    d.line, d.col, getattr(d, "file", None),
                )
            ptypes.append(pt.base)
        targets.append((d.name, ptypes, ret.base))
        found.add(d.name)
    if wanted is not None:
        missing = sorted(wanted - found)
        if missing:
            raise xlc_mod.XLError(f"property target function(s) not found: {', '.join(missing)}")
    if not targets:
        raise xlc_mod.XLError("no @prop functions found to check")
    return targets


def check_xl_properties(
    xlc_mod: Any,
    source_or_path: str,
    *,
    is_path: bool = False,
    runs: int = 200,
    seed: int = 20261228,
    fn_names: Optional[list[str]] = None,
    cc: str = "gcc",
    runtime_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Compile an XL module in a temp dir, execute @prop checks, and sign a receipt."""
    if is_path:
        sources: dict[str, str] = {}
        prog = xlc_mod.load_modules(source_or_path, sources)
    else:
        prog = xlc_mod.Parser(xlc_mod.lex(source_or_path)).parse()
        for d in prog.decls:
            if isinstance(d, xlc_mod.Import):
                raise xlc_mod.XLError(
                    "import needs a file to resolve against: compile the file",
                    d.line, d.col,
                )

    targets = _find_prop_targets(xlc_mod, prog, fn_names)
    code, _manifest = xlc_mod.generate(prog)
    # Ensure explicitly requested non-@prop, non-@export functions are visible to ctypes.
    for fn_name, _ptypes, _ret in targets:
        sig_marker = f"static inline "
        target_tok = f" xl_{fn_name}("
        patched_lines: list[str] = []
        for ln in code.splitlines():
            if ln.startswith(sig_marker) and target_tok in ln:
                patched_lines.append("XL_EXPORT " + ln[len(sig_marker):])
            else:
                patched_lines.append(ln)
        code = "\n".join(patched_lines) + "\n"

    rt_dir = runtime_dir or os.path.join(
        os.path.dirname(os.path.abspath(xlc_mod.__file__)), "runtime"
    )
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="xl_propcheck_") as td:
        c_path = os.path.join(td, "props.c")
        so_path = os.path.join(td, "libprops.so")
        with open(c_path, "w", encoding="utf-8") as cf:
            cf.write(code)
        cmd = [
            cc, "-std=c99", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            f"-I{rt_dir}", c_path, "-o", so_path, "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise xlc_mod.XLError(f"propcheck C99 compile failed:\n{res.stderr}")
        lib = ctypes.CDLL(so_path)
        for fn_name, ptypes, ret_base in targets:
            fn = getattr(lib, f"xl_{fn_name}")
            fn.argtypes = [PROP_SCALAR_CTYPES[t] for t in ptypes]
            fn.restype = PROP_SCALAR_CTYPES[ret_base]
            prop_seed = seed
            r = check_kernel_property(
                fn,
                ptypes,
                lambda *vals: bool(vals[-1]),
                runs=runs,
                seed=prop_seed,
                name=fn_name,
            )
            results.append(r)

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = len(results) - passed
    report: dict[str, Any] = {
        "schema": "xlc.propcheck.v1",
        "xlc_version": xlc_mod.__version__,
        "status": "PASS" if failed == 0 else "FAIL",
        "seed": seed,
        "runs": runs,
        "total_props": len(results),
        "passed_props": passed,
        "failed_props": failed,
        "results": results,
    }
    return sign_facts_receipt(report)
