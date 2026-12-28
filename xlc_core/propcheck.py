"""Deterministic property testing and counterexample shrinking for XL kernels.

Pure Python stdlib (MIT, clean-room). Compiles generated C99 strictly inside
``tempfile.TemporaryDirectory()`` so no binaries enter the repository tree.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import random
import subprocess
import tempfile
from typing import Any, Callable, Optional

from .facts import sign_facts_receipt

PROP_SCALAR_CTYPES: dict[str, Any] = {
    "bool": ctypes.c_bool,
    "i8": ctypes.c_int8,
    "i16": ctypes.c_int16,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "usize": ctypes.c_size_t,
    "f32": ctypes.c_float,
    "f64": ctypes.c_double,
}

_UNSIGNED_TYPES = frozenset({"u8", "u16", "u32", "u64", "usize"})
_SIGNED_TYPES = frozenset({"i8", "i16", "i32", "i64"})
_FLOAT_TYPES = frozenset({"f32", "f64"})

_INT_LIMITS: dict[str, tuple[int, int]] = {
    "i8": (-128, 127),
    "i16": (-32768, 32767),
    "i32": (-(2**31), 2**31 - 1),
    "i64": (-(2**63), 2**63 - 1),
    "u8": (0, 255),
    "u16": (0, 65535),
    "u32": (0, 2**32 - 1),
    "u64": (0, 2**64 - 1),
    "usize": (0, (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1),
}

_INT_BOUNDARY = (0, 1, -1, 2, 7, 16, 25, 31, 32, 64, 100, 1024)
_UINT_BOUNDARY = (0, 1, 2, 3, 7, 8, 16, 25, 31, 32, 64, 1024)
_FLOAT_BOUNDARY = (0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 10.0, 1e-3, -1e-3, 100.0, -100.0, 0.25)
_SPECIAL_FLOATS = (math.inf, -math.inf, math.nan)
_SIMD_TAIL_DIMS = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64)
_MAX_ARRAY_ELEMS = 256


def _snap_scalar(base: str, val: Any) -> Any:
    if base == "bool":
        return bool(val)
    if base == "i8":
        return ctypes.c_int8(int(val)).value
    if base == "i16":
        return ctypes.c_int16(int(val)).value
    if base == "i32":
        return ctypes.c_int32(int(val)).value
    if base == "i64":
        return ctypes.c_int64(int(val)).value
    if base == "u8":
        return ctypes.c_uint8(max(0, int(val))).value
    if base == "u16":
        return ctypes.c_uint16(max(0, int(val))).value
    if base == "u32":
        return ctypes.c_uint32(max(0, int(val))).value
    if base in ("u64", "usize"):
        return ctypes.c_uint64(max(0, int(val))).value
    if base == "f32":
        return ctypes.c_float(float(val)).value
    if base == "f64":
        return float(val)
    raise ValueError(f"unsupported property scalar type: {base!r}")


def _zero_val(base: str) -> Any:
    if base == "bool":
        return False
    if base in _FLOAT_TYPES:
        return 0.0
    return 0


def _is_zero_val(base: str, val: Any) -> bool:
    if base == "bool":
        return val is False
    if base in _FLOAT_TYPES:
        return isinstance(val, (int, float)) and val == 0.0 and math.copysign(1.0, float(val)) > 0
    return val == 0


def _signed_boundaries(base: str) -> tuple[int, ...]:
    lo, hi = _INT_LIMITS[base]
    vals = [v for v in _INT_BOUNDARY if lo <= v <= hi]
    for ext in (lo, hi):
        if ext not in vals:
            vals.append(ext)
    return tuple(vals)


def _unsigned_boundaries(base: str) -> tuple[int, ...]:
    _, hi = _INT_LIMITS[base]
    vals = [v for v in _UINT_BOUNDARY if v <= hi]
    if hi not in vals:
        vals.append(hi)
    return tuple(vals)


def _float_boundaries(base: str, *, include_special_floats: bool) -> tuple[float, ...]:
    subnormal = ctypes.c_float(1.4e-45).value if base == "f32" else math.nextafter(0.0, 1.0)
    vals = list(_FLOAT_BOUNDARY) + [subnormal, -subnormal]
    if include_special_floats:
        vals.extend(_SPECIAL_FLOATS)
    return tuple(_snap_scalar(base, v) for v in vals)


def _gen_value(
    base: str,
    rng: random.Random,
    trial: int,
    *,
    include_special_floats: bool = False,
) -> Any:
    if base == "bool":
        return (trial % 2 == 1) if trial < 12 else rng.choice((False, True))
    if base in _UNSIGNED_TYPES:
        bounds = _unsigned_boundaries(base)
        if trial < len(bounds):
            return bounds[trial]
        _, hi = _INT_LIMITS[base]
        band = rng.random()
        if band < 0.35:
            return rng.randint(0, min(64, hi))
        if band < 0.70:
            return rng.randint(0, min(10_000, hi))
        if band < 0.95:
            return rng.randint(0, min(1_000_000, hi))
        return rng.choice((0, hi))
    if base in _SIGNED_TYPES:
        bounds = _signed_boundaries(base)
        if trial < len(bounds):
            return bounds[trial]
        lo, hi = _INT_LIMITS[base]
        band = rng.random()
        if band < 0.30:
            return rng.randint(max(-64, lo), min(64, hi))
        if band < 0.65:
            return rng.randint(max(-1000, lo), min(1000, hi))
        if band < 0.95:
            return rng.randint(max(-1_000_000, lo), min(1_000_000, hi))
        return rng.choice((lo, hi))
    if base in _FLOAT_TYPES:
        bounds_f = _float_boundaries(base, include_special_floats=include_special_floats)
        if trial < len(bounds_f):
            return bounds_f[trial]
        band = rng.random()
        if band < 0.35:
            v = rng.uniform(-10.0, 10.0)
        elif band < 0.75:
            v = rng.uniform(-1000.0, 1000.0)
        else:
            v = rng.uniform(-1e5, 1e5)
        return _snap_scalar(base, v)
    raise ValueError(f"unsupported property scalar type: {base!r}")


def _gen_array_elem(
    base: str,
    rng: random.Random,
    trial: int,
    *,
    include_special_floats: bool = False,
) -> Any:
    if base == "bool":
        if trial == 0:
            return False
        if trial == 1:
            return True
        return rng.choice((False, True))
    if base in _UNSIGNED_TYPES:
        if trial == 0:
            return 0
        bounds = _unsigned_boundaries(base)
        if rng.random() < 0.25:
            return rng.choice(bounds)
        _, hi = _INT_LIMITS[base]
        band = rng.random()
        if band < 0.50:
            return rng.randint(0, min(64, hi))
        if band < 0.85:
            return rng.randint(0, min(10_000, hi))
        return rng.randint(0, min(1_000_000, hi))
    if base in _SIGNED_TYPES:
        if trial == 0:
            return 0
        bounds = _signed_boundaries(base)
        if rng.random() < 0.25:
            return rng.choice(bounds)
        lo, hi = _INT_LIMITS[base]
        band = rng.random()
        if band < 0.50:
            return rng.randint(max(-64, lo), min(64, hi))
        if band < 0.85:
            return rng.randint(max(-1000, lo), min(1000, hi))
        return rng.randint(max(-1_000_000, lo), min(1_000_000, hi))
    if base in _FLOAT_TYPES:
        if trial == 0:
            return 0.0
        bounds_f = _float_boundaries(base, include_special_floats=include_special_floats)
        if rng.random() < 0.25:
            return rng.choice(bounds_f)
        band = rng.random()
        if band < 0.45:
            v = rng.uniform(-10.0, 10.0)
        elif band < 0.80:
            v = rng.uniform(-100.0, 100.0)
        else:
            v = rng.uniform(-1000.0, 1000.0)
        return _snap_scalar(base, v)
    raise ValueError(f"unsupported property scalar type: {base!r}")


def _to_c_arg(base: str, val: Any) -> Any:
    return PROP_SCALAR_CTYPES[base](val)


def _to_c_array_arg(base: str, vals: list[Any]) -> Any:
    ctype = PROP_SCALAR_CTYPES[base]
    if not vals:
        return (ctype * 1)()
    return (ctype * len(vals))(*vals)


def _find_dim_params(params: list[tuple[str, Any]]) -> dict[str, list[tuple[str, int]]]:
    """Map dynamic dimension parameter name -> [(array_param_name, axis_index)]."""
    param_map = {n: t for n, t in params}
    dim_map: dict[str, list[tuple[str, int]]] = {}
    for pn, pt in params:
        if not getattr(pt, "is_array", False):
            continue
        for axis, d in enumerate(pt.dims):
            if isinstance(d, str) and d in param_map and param_map[d].base in (
                "usize", "i32", "u32", "i64", "u64",
            ):
                dim_map.setdefault(d, []).append((pn, axis))
    return dim_map


def _resolve_shape(
    pt: Any,
    args: list[Any],
    param_index: dict[str, int],
) -> tuple[int, ...]:
    return tuple(d if isinstance(d, int) else int(args[param_index[d]]) for d in pt.dims)


def _slice_nd(
    flat: list[Any],
    old_shape: tuple[int, ...],
    new_shape: tuple[int, ...],
) -> list[Any]:
    """Slice a row-major flat buffer from ``old_shape`` to ``new_shape`` (each new_d <= old_d)."""
    if not new_shape or any(d == 0 for d in new_shape):
        return []
    if old_shape == new_shape:
        return list(flat)
    if len(old_shape) == 1:
        return list(flat[: new_shape[0]])
    ndim = len(old_shape)
    strides = [1] * ndim
    for ax in range(ndim - 2, -1, -1):
        strides[ax] = strides[ax + 1] * old_shape[ax + 1]
    out: list[Any] = []

    def _walk(ax: int, offset: int) -> None:
        if ax == ndim - 1:
            out.extend(flat[offset : offset + new_shape[ax]])
            return
        st = strides[ax]
        for idx in range(new_shape[ax]):
            _walk(ax + 1, offset + idx * st)

    _walk(0, 0)
    return out


def _gen_args_with_arrays(
    params: list[tuple[str, Any]],
    dim_map: dict[str, list[tuple[str, int]]],
    rng: random.Random,
    trial: int,
    *,
    include_special_floats: bool = False,
) -> list[Any]:
    """Generate dynamic dims first (SIMD-tail-stratified, <=256 elems/array), then values."""
    param_map = {n: t for n, t in params}
    arr_types = [pt for _pn, pt in params if getattr(pt, "is_array", False)]
    dyn_dim_names = [pn for pn, _pt in params if pn in dim_map]
    dim_vals: dict[str, int] = {}

    for d_ord, dname in enumerate(dyn_dim_names):
        dbase = param_map[dname].base
        max_v = min(_MAX_ARRAY_ELEMS, _INT_LIMITS[dbase][1])
        for pt in arr_types:
            mult = sum(1 for d in pt.dims if d == dname)
            if mult == 0:
                continue
            other_prod = 1
            for d in pt.dims:
                if d == dname:
                    continue
                if isinstance(d, int):
                    other_prod *= d
                elif d in dim_vals:
                    other_prod *= dim_vals[d]
            if other_prod == 0:
                continue
            budget = _MAX_ARRAY_ELEMS // other_prod
            if mult == 1:
                limit = budget
            else:
                limit = int(budget ** (1.0 / mult))
                while (limit + 1) ** mult <= budget:
                    limit += 1
                while limit > 0 and limit ** mult > budget:
                    limit -= 1
            if limit < max_v:
                max_v = limit

        eligible = [s for s in _SIMD_TAIL_DIMS if s <= max_v] or [0]
        if trial < len(_SIMD_TAIL_DIMS):
            if d_ord == 0:
                target = _SIMD_TAIL_DIMS[trial]
                val = target if target <= max_v else eligible[trial % len(eligible)]
            else:
                val = eligible[(trial * 5 + d_ord * 3) % len(eligible)]
        else:
            if rng.random() < 0.75:
                val = rng.choice(eligible)
            else:
                val = rng.randint(0, min(64, max_v))
        dim_vals[dname] = _snap_scalar(dbase, val)

    args: list[Any] = []
    for pn, pt in params:
        if pn in dim_vals:
            args.append(dim_vals[pn])
        elif getattr(pt, "is_array", False):
            flat = 1
            for d in pt.dims:
                flat *= d if isinstance(d, int) else int(dim_vals[d])
            args.append([
                _gen_array_elem(pt.base, rng, trial, include_special_floats=include_special_floats)
                for _ in range(flat)
            ])
        else:
            args.append(
                _gen_value(pt.base, rng, trial, include_special_floats=include_special_floats)
            )
    return args


def _shrink_scalar_slot(
    base: str,
    get_val: Callable[[], Any],
    try_val: Callable[[Any], bool],
    has_budget: Callable[[], bool],
) -> bool:
    """Shrink one scalar value (parameter or array element) toward 0."""
    improved = False
    val = get_val()
    if base == "bool":
        if val is True and try_val(False):
            improved = True
        return improved
    if base in _UNSIGNED_TYPES:
        if val > 0:
            if try_val(0):
                return True
            lo, hi = 0, int(val)
            while lo + 1 < hi and has_budget():
                mid = (lo + hi) // 2
                if try_val(mid):
                    hi = int(get_val())
                    improved = True
                else:
                    lo = mid
            if hi > 0 and try_val(hi - 1):
                improved = True
        return improved
    if base in _SIGNED_TYPES:
        if val != 0:
            if try_val(0):
                return True
            if val < 0 and try_val(-int(val)):
                improved = True
                val = get_val()
            sign = -1 if val < 0 else 1
            lo, hi = 0, abs(int(val))
            while lo + 1 < hi and has_budget():
                mid = (lo + hi) // 2
                if try_val(sign * mid):
                    hi = abs(int(get_val()))
                    improved = True
                else:
                    lo = mid
            if hi > 0 and try_val(sign * (hi - 1)):
                improved = True
        return improved
    if base in _FLOAT_TYPES:
        fval = float(val)
        if not math.isfinite(fval):
            return False
        for probe in (0.0, 1.0, -1.0):
            if try_val(probe):
                improved = True
                fval = float(get_val())
        if fval < 0.0 and try_val(-fval):
            improved = True
            fval = float(get_val())
        trunc = float(int(fval)) if abs(fval) < 1e15 else fval
        if trunc != fval and try_val(trunc):
            improved = True
            fval = float(get_val())
        lo_f, hi_f = 0.0, fval
        for _ in range(24):
            if not has_budget() or hi_f == 0.0:
                break
            mid_f = lo_f + (hi_f - lo_f) * 0.5
            if _snap_scalar(base, mid_f) in (_snap_scalar(base, lo_f), _snap_scalar(base, hi_f)):
                break
            if try_val(mid_f):
                hi_f = float(get_val())
                improved = True
            else:
                lo_f = mid_f
        return improved
    return False


def _shrink_args_with_arrays(
    fails_fn: Callable[[tuple[Any, ...]], bool],
    failing_args: list[Any],
    params: list[tuple[str, Any]],
    max_steps: int = 512,
) -> tuple[list[Any], int]:
    """Two-stage shrinker: (a) binary-search dynamic dims slicing dependent arrays,
    (b) shrink individual array elements and non-dim scalars toward 0."""
    cur: list[Any] = [
        [_snap_scalar(pt.base, e) for e in v] if getattr(pt, "is_array", False) else _snap_scalar(pt.base, v)
        for (_pn, pt), v in zip(params, failing_args)
    ]
    steps = 0
    param_index = {pn: idx for idx, (pn, _pt) in enumerate(params)}
    dim_map = _find_dim_params(params)
    dim_indices = [idx for idx, (pn, _pt) in enumerate(params) if pn in dim_map]
    arr_indices = [idx for idx, (_pn, pt) in enumerate(params) if getattr(pt, "is_array", False)]
    scalar_indices = [
        idx for idx, (pn, pt) in enumerate(params)
        if not getattr(pt, "is_array", False) and pn not in dim_map
    ]

    def has_budget() -> bool:
        return steps < max_steps

    # Stage A: binary-search dynamic dimensions toward 0 / 1, slicing dependent arrays consistently.
    def try_dim(dim_idx: int, new_d: int) -> bool:
        nonlocal steps, cur
        if steps >= max_steps:
            return False
        dname, dpt = params[dim_idx]
        snapped = _snap_scalar(dpt.base, new_d)
        if snapped < 0 or snapped >= cur[dim_idx]:
            return False
        cand = list(cur)
        cand[dim_idx] = snapped
        for arr_idx in arr_indices:
            _apn, apt = params[arr_idx]
            if dname in apt.dims:
                old_shape = _resolve_shape(apt, cur, param_index)
                new_shape = _resolve_shape(apt, cand, param_index)
                cand[arr_idx] = _slice_nd(cur[arr_idx], old_shape, new_shape)
        steps += 1
        if fails_fn(tuple(cand)):
            cur = cand
            return True
        return False

    if dim_indices:
        dim_improved = True
        while dim_improved and steps < max_steps:
            dim_improved = False
            for dim_idx in dim_indices:
                if steps >= max_steps:
                    break
                cur_d = int(cur[dim_idx])
                if cur_d <= 0:
                    continue
                if try_dim(dim_idx, 0):
                    dim_improved = True
                    continue
                if cur_d == 1:
                    continue
                if try_dim(dim_idx, 1):
                    dim_improved = True
                    continue
                lo, hi = 1, int(cur[dim_idx])
                while lo + 1 < hi and steps < max_steps:
                    mid = (lo + hi) // 2
                    if try_dim(dim_idx, mid):
                        hi = int(cur[dim_idx])
                        dim_improved = True
                    else:
                        lo = mid
            if len(dim_indices) <= 1:
                break

    # Stage B: delta-zero array ranges, then shrink remaining non-zero elements & non-dim scalars.
    def try_zero_slice(arr_idx: int, lo: int, hi: int) -> bool:
        nonlocal steps
        if steps >= max_steps or lo >= hi:
            return False
        base = params[arr_idx][1].base
        arr = cur[arr_idx]
        if all(_is_zero_val(base, arr[k]) for k in range(lo, hi)):
            return False
        z = _zero_val(base)
        new_arr = list(arr)
        for k in range(lo, hi):
            new_arr[k] = z
        cand = list(cur)
        cand[arr_idx] = new_arr
        steps += 1
        if fails_fn(tuple(cand)):
            cur[arr_idx] = new_arr
            return True
        return False

    def delta_zero(arr_idx: int, lo: int, hi: int) -> bool:
        if steps >= max_steps or lo >= hi:
            return False
        base = params[arr_idx][1].base
        arr = cur[arr_idx]
        if all(_is_zero_val(base, arr[k]) for k in range(lo, hi)):
            return False
        if try_zero_slice(arr_idx, lo, hi):
            return True
        if hi - lo <= 1:
            return False
        mid = (lo + hi) // 2
        left_ok = delta_zero(arr_idx, lo, mid)
        right_ok = delta_zero(arr_idx, mid, hi)
        return left_ok or right_ok

    def make_try_scalar(idx: int) -> Callable[[Any], bool]:
        base = params[idx][1].base

        def _try(val: Any) -> bool:
            nonlocal steps
            if steps >= max_steps:
                return False
            snapped = _snap_scalar(base, val)
            cur_v = cur[idx]
            if snapped == cur_v and not (
                base in _FLOAT_TYPES and snapped == 0.0 and math.copysign(1.0, float(cur_v)) < 0
            ):
                return False
            cand = list(cur)
            cand[idx] = snapped
            steps += 1
            if fails_fn(tuple(cand)):
                cur[idx] = snapped
                return True
            return False

        return _try

    def make_try_elem(arr_idx: int, elem_idx: int) -> Callable[[Any], bool]:
        base = params[arr_idx][1].base

        def _try(val: Any) -> bool:
            nonlocal steps
            if steps >= max_steps:
                return False
            snapped = _snap_scalar(base, val)
            cur_v = cur[arr_idx][elem_idx]
            if snapped == cur_v and not (
                base in _FLOAT_TYPES and snapped == 0.0 and math.copysign(1.0, float(cur_v)) < 0
            ):
                return False
            new_arr = list(cur[arr_idx])
            new_arr[elem_idx] = snapped
            cand = list(cur)
            cand[arr_idx] = new_arr
            steps += 1
            if fails_fn(tuple(cand)):
                cur[arr_idx] = new_arr
                return True
            return False

        return _try

    for arr_idx in arr_indices:
        if steps >= max_steps:
            break
        delta_zero(arr_idx, 0, len(cur[arr_idx]))

    improved = True
    while improved and steps < max_steps:
        improved = False
        for idx in scalar_indices:
            if steps >= max_steps:
                break
            base = params[idx][1].base
            if _shrink_scalar_slot(base, lambda i=idx: cur[i], make_try_scalar(idx), has_budget):
                improved = True
        for arr_idx in arr_indices:
            if steps >= max_steps:
                break
            base = params[arr_idx][1].base
            arr = cur[arr_idx]
            for elem_idx in range(len(arr)):
                if steps >= max_steps:
                    break
                if _is_zero_val(base, cur[arr_idx][elem_idx]):
                    continue
                if _shrink_scalar_slot(
                    base,
                    lambda ai=arr_idx, ei=elem_idx: cur[ai][ei],
                    make_try_elem(arr_idx, elem_idx),
                    has_budget,
                ):
                    improved = True

    return cur, steps


def shrink_args(
    fails_fn: Callable[[tuple[Any, ...]], bool],
    failing_args: list[Any],
    param_types: list[Any],
    max_steps: int = 512,
) -> tuple[list[Any], int]:
    """Deterministically minimize a failing argument tuple (scalars or arrays)."""
    if param_types and not isinstance(param_types[0], str):
        return _shrink_args_with_arrays(fails_fn, failing_args, param_types, max_steps=max_steps)

    cur = [_snap_scalar(t, v) for t, v in zip(param_types, failing_args)]
    steps = 0

    def has_budget() -> bool:
        return steps < max_steps

    def make_try_cand(idx: int) -> Callable[[Any], bool]:
        base = param_types[idx]

        def _try(val: Any) -> bool:
            nonlocal steps
            if steps >= max_steps:
                return False
            snapped = _snap_scalar(base, val)
            if snapped == cur[idx]:
                return False
            cand = list(cur)
            cand[idx] = snapped
            steps += 1
            if fails_fn(tuple(cand)):
                cur[idx] = snapped
                return True
            return False

        return _try

    improved = True
    while improved and steps < max_steps:
        improved = False
        for i, base in enumerate(param_types):
            if steps >= max_steps:
                break
            if _shrink_scalar_slot(base, lambda idx=i: cur[idx], make_try_cand(i), has_budget):
                improved = True
    return cur, steps


def derive_prop_seed(base_seed: int, fn_name: str) -> int:
    """Derive a deterministic per-function seed from base_seed and function name."""
    digest = hashlib.sha256(f"{base_seed}:{fn_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def check_kernel_property(
    lib_fn: Any,
    param_types: list[Any],
    predicate: Callable[..., bool],
    *,
    runs: int = 200,
    seed: int = 20261228,
    name: str = "kernel",
    include_special_floats: bool = False,
) -> dict[str, Any]:
    """Run stratified random property checks against a ctypes-bound XL kernel.

    ``param_types`` accepts either ``list[str]`` (scalar type names, backwards
    compatible) or ``list[tuple[str, Type]]`` (named scalar/array parameters).
    """
    rng = random.Random(seed)
    has_typed_params = bool(param_types) and not isinstance(param_types[0], str)

    if has_typed_params:
        params: list[tuple[str, Any]] = list(param_types)
        dim_map = _find_dim_params(params)

        def eval_fails(args: tuple[Any, ...]) -> bool:
            # Allocate fresh ctypes array buffers on every call so in-place
            # mutations inside the kernel never corrupt replay or shrinking.
            c_args = [
                _to_c_array_arg(pt.base, v) if getattr(pt, "is_array", False) else _to_c_arg(pt.base, v)
                for (_pn, pt), v in zip(params, args)
            ]
            res = lib_fn(*c_args)
            return not bool(predicate(*args, res))

        for trial in range(runs):
            args = _gen_args_with_arrays(
                params, dim_map, rng, trial, include_special_floats=include_special_floats
            )
            if eval_fails(tuple(args)):
                init_ce = [list(v) if isinstance(v, list) else v for v in args]
                minimal, shrink_steps = _shrink_args_with_arrays(eval_fails, args, params)
                repro = eval_fails(tuple(minimal))
                min_ce = [list(v) if isinstance(v, list) else v for v in minimal]
                return {
                    "name": name,
                    "status": "FAIL",
                    "trials_run": trial + 1,
                    "seed": seed,
                    "failing_trial": trial,
                    "initial_counterexample": init_ce,
                    "minimal_counterexample": min_ce,
                    "shrink_steps": shrink_steps,
                    "replay_reproduces": repro,
                }
        return {
            "name": name,
            "status": "PASS",
            "trials_run": runs,
            "seed": seed,
        }

    def eval_fails_scalar(args: tuple[Any, ...]) -> bool:
        c_args = [_to_c_arg(t, v) for t, v in zip(param_types, args)]
        res = lib_fn(*c_args)
        return not bool(predicate(*args, res))

    for trial in range(runs):
        args = [
            _gen_value(t, rng, trial, include_special_floats=include_special_floats)
            for t in param_types
        ]
        if eval_fails_scalar(tuple(args)):
            minimal, shrink_steps = shrink_args(eval_fails_scalar, args, param_types)
            repro = eval_fails_scalar(tuple(minimal))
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
) -> list[tuple[str, list[tuple[str, Any]], str]]:
    ck = xlc_mod.Checker(prog)
    ck.check()
    targets: list[tuple[str, list[tuple[str, Any]], str]] = []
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
        for pname, pt in params:
            if pt.ptr or pt.base not in PROP_SCALAR_CTYPES:
                raise xlc_mod.XLError(
                    f"@prop function {d.name!r}: parameter {pname!r} must be a supported scalar or array, got {pt}",
                    d.line, d.col, getattr(d, "file", None),
                )
        targets.append((d.name, list(params), ret.base))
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
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    runtime_dir: Optional[str] = None,
    include_special_floats: bool = False,
    sources: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Compile an XL module in a temp dir, execute @prop checks, and sign a receipt."""
    from .bindings import _detect_cc
    from .paths import default_simd_flags

    src_map: dict[str, str] = sources if sources is not None else {}
    if is_path:
        prog = xlc_mod.load_modules(source_or_path, src_map, include_dirs=include_dirs)
    else:
        src_map["<string>"] = source_or_path
        prog = xlc_mod.Parser(xlc_mod.lex(source_or_path)).parse()
        for d in prog.decls:
            if isinstance(d, xlc_mod.Import):
                raise xlc_mod.XLError(
                    "import needs a file to resolve against: compile the file",
                    d.line, d.col,
                )

    targets = _find_prop_targets(xlc_mod, prog, fn_names)
    code, _manifest = xlc_mod.generate(
        prog,
        certs=certs,
        require_certs=True,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
    )
    # Ensure explicitly requested non-@prop, non-@export functions are visible to ctypes.
    for fn_name, _params, _ret in targets:
        sig_marker = "static inline "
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
    compiler = _detect_cc(cc)
    extra_cflags = list(cflags) if cflags is not None else default_simd_flags()
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="xl_propcheck_") as td:
        c_path = os.path.join(td, "props.c")
        so_path = os.path.join(td, "libprops.so")
        with open(c_path, "w", encoding="utf-8") as cf:
            cf.write(code)
        cmd = [
            compiler, "-std=c99", "-O2", *extra_cflags, "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
            f"-I{rt_dir}", c_path, "-o", so_path, "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise xlc_mod.XLError(f"propcheck C99 compile failed:\n{res.stderr}")
        lib = ctypes.CDLL(so_path)
        for fn_name, params, ret_base in targets:
            fn = getattr(lib, f"xl_{fn_name}")
            fn.argtypes = [
                ctypes.POINTER(PROP_SCALAR_CTYPES[pt.base]) if pt.is_array else PROP_SCALAR_CTYPES[pt.base]
                for _pn, pt in params
            ]
            fn.restype = PROP_SCALAR_CTYPES[ret_base]
            prop_seed = derive_prop_seed(seed, fn_name)
            has_arrays = any(pt.is_array for _pn, pt in params)
            ptypes_arg: Any = params if has_arrays else [pt.base for _pn, pt in params]
            r = check_kernel_property(
                fn,
                ptypes_arg,
                lambda *vals: bool(vals[-1]),
                runs=runs,
                seed=prop_seed,
                name=fn_name,
                include_special_floats=include_special_floats,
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
        "include_special_floats": bool(include_special_floats),
        "total_props": len(results),
        "passed_props": passed,
        "failed_props": failed,
        "results": results,
    }
    return sign_facts_receipt(report)
