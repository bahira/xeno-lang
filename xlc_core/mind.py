# SPDX-License-Identifier: MIT
"""Unified zero-dependency Python API and CLI for XENO-MIND v3.

Uses only the Python 3.10+ standard library plus sibling `xlc_core` helpers.
Compiled C header shims are cached strictly under
`Path(tempfile.gettempdir()) / "xl_mind_cache"` and never written inside the
repository tree.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from xlc_core.paths import find_runtime_dir
from xlc_core.wasm import has_wasm_toolchain, verify_wasm_zero_imports

__all__ = [
    "solve_qubo",
    "tans11_compress",
    "tans11_decompress",
    "tans11_cycle_score",
    "lie_so3_rollout",
    "plan_se3_contacts",
    "pot_verify_wasm",
    "run_doctor",
    "get_info",
    "main",
]

_VERSION = "3.0.0"
_XPV4_ABI_EXPECTED = 0x00040101
_XL_TANS11_MAX_INPUT = 1 << 28
_XL_SO3_MAX_DIM = 256
_XL_SE3_MAX_HORIZON = 24
_XL_SE3_MAX_LATENT = 64
_VALID_SE3_SCENARIOS = ("quadruped_gait", "drone_6dof_dock", "arm_grasp")
_POT_M61 = (1 << 61) - 1
_POT_D = 64
_POT_V = 32
_VALID_TAMPERS = ("none", "logit", "weight", "state", "nonce")
_REQUIRED_POT_EXPORTS = frozenset(
    {"xl_wasm_reset", "xl_wasm_alloc", "xl_pot_step_cert", "xl_pot_verify_m61", "memory"}
)
_REQUIRED_POT_V2_EXPORTS = frozenset(
    {
        "xl_wasm_reset",
        "xl_wasm_alloc",
        "xl_pot_v2_commit_weights",
        "xl_pot_v2_step_prove",
        "xl_pot_v2_verify",
        "memory",
    }
)

_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _cache_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "xl_mind_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_cc() -> str:
    env_cc = os.environ.get("CC")
    if env_cc:
        found = shutil.which(env_cc)
        if found:
            return found
        if Path(env_cc).is_file():
            return env_cc
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C compiler found on PATH (tried CC, cc, gcc, clang)")


def _shared_lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def _is_x86_64() -> bool:
    return platform.machine().lower() in ("x86_64", "amd64", "x64")


def _extract_local_includes(c_src: str, runtime_dir: Path) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for match in re.finditer(r'^\s*#\s*include\s*"([^"]+)"', c_src, re.MULTILINE):
        inc = runtime_dir / match.group(1)
        if inc.is_file() and inc not in seen:
            seen.add(inc)
            out.append(inc)
    return out


def _compile_header_lib(
    name: str,
    c_src: str,
    extra_flags: Sequence[str] = (),
    *,
    headers: Sequence[Path] | None = None,
    link_math: bool = True,
) -> ctypes.CDLL:
    """Compile a C shim wrapping runtime headers into a cached shared library.

    Strictly caches under `tempfile.gettempdir()/xl_mind_cache`, keyed by
    SHA-256 of referenced header bytes + `c_src` + `extra_flags` + compiler path.
    """
    runtime_dir = find_runtime_dir()
    cc = _find_cc()
    hdr_paths = list(headers) if headers is not None else _extract_local_includes(c_src, runtime_dir)
    flags_tuple = tuple(str(f) for f in extra_flags)

    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(cc.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(("\0".join(flags_tuple)).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(b"1" if link_math else b"0")
    hasher.update(b"\0")
    hasher.update(c_src.encode("utf-8"))
    for hp in sorted(hdr_paths, key=lambda p: str(p)):
        hasher.update(b"\0HDR:")
        hasher.update(hp.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(hp.read_bytes())

    digest = hasher.hexdigest()[:16]
    cdir = _cache_dir()
    so_path = cdir / f"{name}_{digest}{_shared_lib_ext()}"
    key = str(so_path)

    if key in _LIB_CACHE and so_path.is_file():
        return _LIB_CACHE[key]

    if not so_path.is_file():
        pid = os.getpid()
        tmp_c = cdir / f".{name}_{digest}_{pid}.c"
        tmp_so = cdir / f".{name}_{digest}_{pid}.tmp{_shared_lib_ext()}"
        try:
            tmp_c.write_text(c_src, encoding="utf-8")
            cmd = [
                cc,
                "-std=c99",
                "-O2",
                "-shared",
                "-fPIC",
                f"-I{runtime_dir}",
                *flags_tuple,
                str(tmp_c),
                "-o",
                str(tmp_so),
            ]
            if link_math and os.name != "nt":
                cmd.append("-lm")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile {name} shim:\n"
                    f"cmd: {' '.join(cmd)}\n"
                    f"stderr: {proc.stderr.strip()}"
                )
            os.replace(tmp_so, so_path)
        finally:
            try:
                tmp_c.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
            except OSError:
                pass

    lib = ctypes.CDLL(key)
    _LIB_CACHE[key] = lib
    return lib


# ---------------------------------------------------------------------------
# Input coercion helpers (zero numpy dependency)
# ---------------------------------------------------------------------------


def _to_1d_float_list(obj: Any, name: str = "vector") -> list[float]:
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    elif isinstance(obj, memoryview):
        obj = obj.tolist()
    if not isinstance(obj, (list, tuple)):
        raise ValueError(f"{name} must be a 1D sequence of finite numbers")
    out: list[float] = []
    for i, val in enumerate(obj):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{name}[{i}] must be a real number")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{i}] must be finite")
        out.append(fv)
    return out


def _to_2d_float_list(obj: Any, n: int, name: str = "matrix") -> list[list[float]]:
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    elif isinstance(obj, memoryview):
        obj = obj.tolist()
    if not isinstance(obj, (list, tuple)):
        raise ValueError(f"{name} must be a 2D {n}x{n} matrix")
    if len(obj) == n and (n == 0 or isinstance(obj[0], (list, tuple))):
        rows: list[list[float]] = []
        for i, row in enumerate(obj):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise ValueError(f"{name}[{i}] must have length {n}")
            rows.append(_to_1d_float_list(row, f"{name}[{i}]"))
        return rows
    # Also accept flat n*n sequence.
    if len(obj) == n * n:
        flat = _to_1d_float_list(obj, name)
        return [flat[i * n : (i + 1) * n] for i in range(n)]
    raise ValueError(f"{name} must be shape ({n}, {n})")


def _to_bytes(obj: Any, name: str = "data") -> bytes:
    if isinstance(obj, bytes):
        return obj
    if isinstance(obj, bytearray):
        return bytes(obj)
    if isinstance(obj, memoryview):
        return obj.tobytes()
    if hasattr(obj, "tobytes"):
        b = obj.tobytes()
        if isinstance(b, bytes):
            return b
    if isinstance(obj, (list, tuple)):
        out = bytearray(len(obj))
        for i, v in enumerate(obj):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > 255:
                raise ValueError(f"{name}[{i}] must be an integer in [0, 255]")
            out[i] = v
        return bytes(out)
    raise ValueError(f"{name} must be bytes, bytearray, memoryview, or list of uint8")


# ---------------------------------------------------------------------------
# QUBO / Ising exact Branch-and-Bound (+ dynamic decomp support)
# ---------------------------------------------------------------------------


class _XLQuboResult(ctypes.Structure):
    _fields_ = [
        ("best_mask", ctypes.c_uint64),
        ("best_energy", ctypes.c_double),
        ("best_qubo", ctypes.c_double),
        ("nodes_visited", ctypes.c_uint64),
        ("states_pruned", ctypes.c_uint64),
        ("certified", ctypes.c_int),
    ]


_QUBO_BNB_C = r"""
#include "xl_qubo_bnb.h"

int wrap_qubo_solve_ising(
    const double *h,
    const double *j_flat,
    int nq,
    uint64_t max_nodes,
    xl_qubo_result_t *out)
{
    return xl_qubo_solve_ising(h, j_flat, nq, max_nodes, out);
}

int wrap_qubo_solve_qubo(
    const double *q_flat,
    int nq,
    uint64_t max_nodes,
    xl_qubo_result_t *out)
{
    return xl_qubo_solve_qubo(q_flat, nq, max_nodes, out);
}
"""


def _load_qubo_bnb_lib() -> ctypes.CDLL:
    lib = _compile_header_lib("xl_mind_qubo_bnb", _QUBO_BNB_C)
    lib.wrap_qubo_solve_ising.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_XLQuboResult),
    ]
    lib.wrap_qubo_solve_ising.restype = ctypes.c_int
    lib.wrap_qubo_solve_qubo.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_XLQuboResult),
    ]
    lib.wrap_qubo_solve_qubo.restype = ctypes.c_int
    return lib


def _eval_ising_offset(h_list: list[float], j_rows: list[list[float]]) -> float:
    n = len(h_list)
    c = sum(h_list)
    for i in range(n):
        for j in range(i + 1, n):
            c += 0.5 * (j_rows[i][j] + j_rows[j][i])
    return c


def _solve_qubo_decomp(
    h_list: list[float],
    j_flat_list: list[float],
    *,
    max_nodes: int,
    block_size: int,
    max_sweeps: int,
) -> dict[str, Any]:
    runtime_dir = find_runtime_dir()
    decomp_hdr = runtime_dir / "xl_qubo_decomp.h"
    if not decomp_hdr.is_file():
        raise ValueError("n > 32 requires runtime/xl_qubo_decomp.h")

    n = len(h_list)
    if n > 256:
        raise ValueError(f"n={n} exceeds XL_QUBO_DECOMP_MAX_N (256)")

    decomp_c = r"""
#include <stdint.h>
#include "xl_qubo_decomp.h"

typedef struct {
    uint64_t best_mask[XL_QUBO_DECOMP_WORDS];
    double best_energy;
    double best_qubo;
    uint64_t total_nodes_visited;
    uint64_t total_states_pruned;
    int num_components;
    int max_component_size;
    int lns_sweeps_done;
    int certified;
} wrap_decomp_out_t;

int wrap_decomp_solve_ising(
    const double *h,
    const double *j_flat,
    int n,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    wrap_decomp_out_t *out)
{
    xl_qubo_decomp_result_t res;
    int rc = xl_qubo_decomp_solve_ising(
        h, j_flat, n, block_size, max_sweeps, max_nodes_per_block, &res);
    if (rc != 0) return rc;
    for (int w = 0; w < XL_QUBO_DECOMP_WORDS; w++) {
        out->best_mask[w] = res.best_mask[w];
    }
    out->best_energy = res.best_energy;
    out->best_qubo = res.best_qubo;
    out->total_nodes_visited = res.total_nodes_visited;
    out->total_states_pruned = res.total_states_pruned;
    out->num_components = res.num_components;
    out->max_component_size = res.max_component_size;
    out->lns_sweeps_done = res.lns_sweeps_done;
    out->certified = res.certified;
    return 0;
}
"""
    headers = [decomp_hdr]
    bnb_hdr = runtime_dir / "xl_qubo_bnb.h"
    if bnb_hdr.is_file():
        headers.append(bnb_hdr)

    lib = _compile_header_lib("xl_mind_qubo_decomp", decomp_c, headers=headers)

    class _WrapOut(ctypes.Structure):
        _fields_ = [
            ("best_mask", ctypes.c_uint64 * 4),
            ("best_energy", ctypes.c_double),
            ("best_qubo", ctypes.c_double),
            ("total_nodes_visited", ctypes.c_uint64),
            ("total_states_pruned", ctypes.c_uint64),
            ("num_components", ctypes.c_int),
            ("max_component_size", ctypes.c_int),
            ("lns_sweeps_done", ctypes.c_int),
            ("certified", ctypes.c_int),
        ]

    lib.wrap_decomp_solve_ising.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_WrapOut),
    ]
    lib.wrap_decomp_solve_ising.restype = ctypes.c_int

    h_arr = (ctypes.c_double * n)(*h_list)
    j_arr = (ctypes.c_double * (n * n))(*j_flat_list)
    out = _WrapOut()
    t0 = time.perf_counter_ns()
    rc = lib.wrap_decomp_solve_ising(
        h_arr, j_arr, n, int(block_size), int(max_sweeps), int(max_nodes), ctypes.byref(out)
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if rc != 0:
        raise ValueError(f"xl_qubo_decomp_solve_ising failed with code {rc}")

    best_mask = 0
    for w in range(4):
        best_mask |= int(out.best_mask[w]) << (64 * w)
    j_rows = [j_flat_list[i * n : (i + 1) * n] for i in range(n)]
    best_energy = float(out.best_energy)
    best_qubo = best_energy - _eval_ising_offset(h_list, j_rows)
    return {
        "n": n,
        "best_mask": best_mask,
        "best_bits": [(best_mask >> i) & 1 for i in range(n)],
        "best_energy": best_energy,
        "best_qubo": best_qubo,
        "certified": bool(out.certified),
        "nodes_visited": int(out.total_nodes_visited),
        "states_pruned": int(out.total_states_pruned),
        "num_components": int(out.num_components),
        "max_component_size": int(out.max_component_size),
        "lns_sweeps_done": int(out.lns_sweeps_done),
        "elapsed_ms": elapsed_ms,
        "solver": "xl_qubo_decomp",
    }


def solve_qubo(
    h: Any,
    j_mat: Any,
    *,
    max_nodes: int = 50_000_000,
    decomp: bool = False,
    block_size: int = 20,
    max_sweeps: int = 6,
) -> dict[str, Any]:
    """Solve Ising problem `E(z) = sum h_i z_i + sum_{i<j} J_ij z_i z_j`.

    Sign convention matches `runtime/xl_qubo_bnb.h`: `z_i = 1 - 2 * x_i`
    (`bit=0 -> z=+1`, `bit=1 -> z=-1`).
    """
    if max_nodes < 0:
        raise ValueError("max_nodes must be >= 0")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if max_sweeps < 0:
        raise ValueError("max_sweeps must be >= 0")

    h_list = _to_1d_float_list(h, "h")
    n = len(h_list)
    if n < 1:
        raise ValueError("h must be non-empty")
    j_rows = _to_2d_float_list(j_mat, n, "j_mat")
    j_flat_list = [val for row in j_rows for val in row]

    if n > 32 or decomp:
        runtime_dir = find_runtime_dir()
        if not (runtime_dir / "xl_qubo_decomp.h").is_file():
            raise ValueError("n > 32 requires runtime/xl_qubo_decomp.h")
        return _solve_qubo_decomp(
            h_list,
            j_flat_list,
            max_nodes=max_nodes,
            block_size=block_size,
            max_sweeps=max_sweeps,
        )

    lib = _load_qubo_bnb_lib()
    h_arr = (ctypes.c_double * n)(*h_list)
    j_arr = (ctypes.c_double * (n * n))(*j_flat_list)
    out = _XLQuboResult()

    t0 = time.perf_counter_ns()
    rc = lib.wrap_qubo_solve_ising(h_arr, j_arr, n, int(max_nodes), ctypes.byref(out))
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if rc != 0:
        raise ValueError(f"xl_qubo_solve_ising failed with code {rc}")

    best_mask = int(out.best_mask)
    best_energy = float(out.best_energy)
    best_qubo = best_energy - _eval_ising_offset(h_list, j_rows)
    return {
        "n": n,
        "best_mask": best_mask,
        "best_bits": [(best_mask >> i) & 1 for i in range(n)],
        "best_energy": best_energy,
        "best_qubo": best_qubo,
        "certified": bool(out.certified),
        "nodes_visited": int(out.nodes_visited),
        "states_pruned": int(out.states_pruned),
        "elapsed_ms": elapsed_ms,
        "solver": "xl_qubo_bnb",
    }


def _solve_qubo_matrix(
    q_mat: Any,
    *,
    max_nodes: int = 50_000_000,
    decomp: bool = False,
    block_size: int = 20,
    max_sweeps: int = 6,
) -> dict[str, Any]:
    """Minimize `x^T Q x` over `x in {0, 1}^n`."""
    if hasattr(q_mat, "tolist"):
        q_mat = q_mat.tolist()
    if not isinstance(q_mat, (list, tuple)) or len(q_mat) == 0:
        raise ValueError("Q must be a non-empty square matrix")
    n = len(q_mat)
    q_rows = _to_2d_float_list(q_mat, n, "Q")

    if n > 32 or decomp:
        h_vec = [0.0] * n
        j_rows = [[0.0] * n for _ in range(n)]
        for i in range(n):
            row_sum = 0.0
            for j in range(n):
                if j == i:
                    continue
                j_val = 0.25 * (q_rows[i][j] + q_rows[j][i])
                j_rows[i][j] = j_val
                row_sum += j_val
            h_vec[i] = -0.5 * q_rows[i][i] - row_sum
        res = solve_qubo(
            h_vec,
            j_rows,
            max_nodes=max_nodes,
            decomp=decomp,
            block_size=block_size,
            max_sweeps=max_sweeps,
        )
        bits = res["best_bits"]
        qv = 0.0
        for i in range(n):
            if bits[i]:
                qv += q_rows[i][i]
                for j in range(i + 1, n):
                    if bits[j]:
                        qv += q_rows[i][j] + q_rows[j][i]
        res["best_qubo"] = qv
        return res

    lib = _load_qubo_bnb_lib()
    q_flat = [val for row in q_rows for val in row]
    q_arr = (ctypes.c_double * (n * n))(*q_flat)
    out = _XLQuboResult()

    t0 = time.perf_counter_ns()
    rc = lib.wrap_qubo_solve_qubo(q_arr, n, int(max_nodes), ctypes.byref(out))
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if rc != 0:
        raise ValueError(f"xl_qubo_solve_qubo failed with code {rc}")

    best_mask = int(out.best_mask)
    return {
        "n": n,
        "best_mask": best_mask,
        "best_bits": [(best_mask >> i) & 1 for i in range(n)],
        "best_energy": float(out.best_energy),
        "best_qubo": float(out.best_qubo),
        "certified": bool(out.certified),
        "nodes_visited": int(out.nodes_visited),
        "states_pruned": int(out.states_pruned),
        "elapsed_ms": elapsed_ms,
        "solver": "xl_qubo_bnb",
    }


# ---------------------------------------------------------------------------
# GPR-only tANS-11 lossless entropy codec & sterile cycle detector
# ---------------------------------------------------------------------------


_TANS11_C = r"""
#include "xl_tans11.h"

size_t wrap_tans11_bound(size_t len)
{
    return xl_tans11_bound(len);
}

int wrap_tans11_compress(
    const uint8_t *src,
    size_t len,
    uint8_t *out,
    size_t cap,
    size_t *out_len)
{
    return xl_tans11_compress(src, len, out, cap, out_len);
}

int wrap_tans11_decompress(
    const uint8_t *in_data,
    size_t in_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len)
{
    return xl_tans11_decompress(in_data, in_len, out, out_cap, out_len);
}
"""


def _load_tans11_lib() -> ctypes.CDLL:
    flags: tuple[str, ...] = ("-mno-sse", "-mno-mmx") if _is_x86_64() else ()
    lib = _compile_header_lib("xl_mind_tans11", _TANS11_C, extra_flags=flags, link_math=False)
    lib.wrap_tans11_bound.argtypes = [ctypes.c_size_t]
    lib.wrap_tans11_bound.restype = ctypes.c_size_t
    lib.wrap_tans11_compress.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.wrap_tans11_compress.restype = ctypes.c_int
    lib.wrap_tans11_decompress.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.wrap_tans11_decompress.restype = ctypes.c_int
    return lib


def tans11_compress(data: bytes | bytearray | memoryview) -> bytes:
    """Compress raw bytes with GPR-only framed 8-lane `tANS-11`."""
    raw = _to_bytes(data, "data")
    n = len(raw)
    if n > _XL_TANS11_MAX_INPUT:
        raise ValueError(f"input length {n} exceeds XL_TANS11_MAX_INPUT ({_XL_TANS11_MAX_INPUT})")

    lib = _load_tans11_lib()
    cap = int(lib.wrap_tans11_bound(n))
    if cap == 0:
        raise ValueError(f"invalid tANS-11 input length: {n}")

    out_buf = ctypes.create_string_buffer(cap)
    out_len = ctypes.c_size_t(0)
    src_ptr = raw if n > 0 else b""
    rc = lib.wrap_tans11_compress(src_ptr, n, out_buf, cap, ctypes.byref(out_len))
    if rc == -1:
        raise ValueError("xl_tans11_compress: invalid input")
    if rc == -12:
        raise MemoryError("xl_tans11_compress: out of memory")
    if rc == -28:
        raise RuntimeError("xl_tans11_compress: output buffer too small")
    if rc != 0:
        raise RuntimeError(f"xl_tans11_compress failed with code {rc}")
    return out_buf.raw[: out_len.value]


def tans11_decompress(blob: bytes | bytearray | memoryview) -> bytes:
    """Decompress a framed `XT11` `tANS-11` stream back to raw bytes."""
    raw = _to_bytes(blob, "blob")
    if len(raw) < 8 or raw[:4] != b"XT11":
        raise ValueError("xl_tans11_decompress: missing XT11 magic header")
    orig_len = int.from_bytes(raw[4:8], "little")
    if orig_len > _XL_TANS11_MAX_INPUT:
        raise ValueError(
            f"xl_tans11_decompress: orig_len {orig_len} exceeds max {_XL_TANS11_MAX_INPUT}"
        )

    lib = _load_tans11_lib()
    out_cap = max(orig_len, 1)
    out_buf = ctypes.create_string_buffer(out_cap)
    out_len = ctypes.c_size_t(0)
    rc = lib.wrap_tans11_decompress(
        raw, len(raw), out_buf, orig_len, ctypes.byref(out_len)
    )
    if rc == -1:
        raise ValueError("xl_tans11_decompress: corrupt or invalid XT11 stream")
    if rc == -12:
        raise MemoryError("xl_tans11_decompress: out of memory")
    if rc != 0:
        raise RuntimeError(f"xl_tans11_decompress failed with code {rc}")
    return out_buf.raw[: out_len.value]


def tans11_cycle_score(
    trace_u8: Sequence[bytes | bytearray | memoryview | Sequence[int]],
    *,
    threshold: float = 0.35,
) -> dict[str, Any]:
    """Compute lag-XOR `tANS-11` ratios to detect sterile reasoning cycles.

    Computes `min_{p=1..min(3, len-1)} len(tans11(last ^ prev_p)) / dim` and
    flags a sterile cycle when the minimum ratio is `<= threshold`.
    """
    frames = [_to_bytes(item, f"trace_u8[{i}]") for i, item in enumerate(trace_u8)]
    n_steps = len(frames)
    if n_steps == 0:
        raise ValueError("trace_u8 must be non-empty")
    dim = len(frames[0])
    if dim == 0:
        raise ValueError("trace_u8 frames must be non-empty")
    for i, f in enumerate(frames):
        if len(f) != dim:
            raise ValueError(f"trace_u8[{i}] length {len(f)} != expected {dim}")

    max_lag = min(3, n_steps - 1)
    if max_lag < 1:
        return {
            "n_steps": n_steps,
            "dim": dim,
            "ratios": {},
            "best_lag": None,
            "best_ratio": 1.0,
            "threshold": float(threshold),
            "is_cycle": False,
        }

    last = frames[-1]
    ratios: dict[int, float] = {}
    for p in range(1, max_lag + 1):
        prev = frames[-1 - p]
        xored = bytes(a ^ b for a, b in zip(last, prev))
        comp_len = len(tans11_compress(xored))
        ratios[p] = comp_len / float(dim)

    best_lag = min(ratios, key=lambda k: ratios[k])
    best_ratio = ratios[best_lag]
    return {
        "n_steps": n_steps,
        "dim": dim,
        "ratios": ratios,
        "best_lag": best_lag,
        "best_ratio": best_ratio,
        "threshold": float(threshold),
        "is_cycle": bool(best_ratio <= threshold),
    }


# ---------------------------------------------------------------------------
# Block-SO(3) Lie RevNet FP64 exact-invertible rollout
# ---------------------------------------------------------------------------


_LIE_SO3_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "xl_lie_so3.h"

static uint64_t mind_splitmix64(uint64_t *state)
{
    uint64_t v = (*state += 0x9E3779B97F4A7C15ULL);
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

static double mind_rand_uniform(uint64_t *state)
{
    uint64_t r = mind_splitmix64(state) >> 11;
    return (double)r * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

int wrap_lie_so3_rollout(
    size_t dim,
    size_t steps,
    double scale,
    int do_backtrack,
    double *out_norm_drift,
    double *out_backtrack_l2)
{
    size_t n_blk;
    size_t n_left;
    size_t n_right;
    size_t dim_left;
    size_t dim_right;
    size_t wg_sz;
    size_t wf_sz;
    size_t i;
    uint64_t rng = 0x51A09C317B2F4D6EULL;
    double *h0 = NULL;
    double *h = NULL;
    double *w_g = NULL;
    double *b_g = NULL;
    double *w_f = NULL;
    double *b_f = NULL;
    double n0 = 0.0;
    double nf = 0.0;
    double inv_n0;
    double inv_sl;
    double inv_sr;
    int rc = -1;

    if (!out_norm_drift || !out_backtrack_l2 || dim == 0u || dim > XL_SO3_MAX_DIM) {
        return -1;
    }

    n_blk = dim / 3u;
    n_left = n_blk / 2u;
    n_right = n_blk - n_left;
    dim_left = n_left * 3u;
    dim_right = n_right * 3u;

    wg_sz = (dim_left * dim_right > 0u) ? (dim_left * dim_right) : 1u;
    wf_sz = (dim_right * dim_left > 0u) ? (dim_right * dim_left) : 1u;

    h0 = (double *)malloc(dim * sizeof(double));
    h  = (double *)malloc(dim * sizeof(double));
    w_g = (double *)malloc(wg_sz * sizeof(double));
    b_g = (double *)malloc((dim_left > 0u ? dim_left : 1u) * sizeof(double));
    w_f = (double *)malloc(wf_sz * sizeof(double));
    b_f = (double *)malloc((dim_right > 0u ? dim_right : 1u) * sizeof(double));
    if (!h0 || !h || !w_g || !b_g || !w_f || !b_f) {
        rc = -12;
        goto cleanup;
    }

    for (i = 0u; i < dim; ++i) {
        h0[i] = mind_rand_uniform(&rng);
        n0 += h0[i] * h0[i];
    }
    n0 = sqrt(n0);
    inv_n0 = (n0 > 0.0) ? (1.0 / n0) : 1.0;
    for (i = 0u; i < dim; ++i) {
        h0[i] *= inv_n0;
        h[i] = h0[i];
    }

    inv_sr = (dim_right > 0u) ? (1.0 / sqrt((double)dim_right)) : 1.0;
    inv_sl = (dim_left > 0u) ? (1.0 / sqrt((double)dim_left)) : 1.0;
    for (i = 0u; i < dim_left * dim_right; ++i) {
        w_g[i] = mind_rand_uniform(&rng) * inv_sr;
    }
    for (i = 0u; i < dim_left; ++i) {
        b_g[i] = mind_rand_uniform(&rng) * 0.1;
    }
    for (i = 0u; i < dim_right * dim_left; ++i) {
        w_f[i] = mind_rand_uniform(&rng) * inv_sl;
    }
    for (i = 0u; i < dim_right; ++i) {
        b_f[i] = mind_rand_uniform(&rng) * 0.1;
    }

    for (i = 0u; i < steps; ++i) {
        rc = xl_block_so3_revnet_step_f64(h, h, dim, w_g, b_g, w_f, b_f, scale);
        if (rc != 0) {
            goto cleanup;
        }
    }

    for (i = 0u; i < dim; ++i) {
        nf += h[i] * h[i];
    }
    nf = sqrt(nf);
    *out_norm_drift = fabs(nf - 1.0);

    if (do_backtrack) {
        double d2 = 0.0;
        for (i = 0u; i < steps; ++i) {
            rc = xl_block_so3_revnet_inv_f64(h, h, dim, w_g, b_g, w_f, b_f, scale);
            if (rc != 0) {
                goto cleanup;
            }
        }
        for (i = 0u; i < dim; ++i) {
            double diff = h[i] - h0[i];
            d2 += diff * diff;
        }
        *out_backtrack_l2 = sqrt(d2);
    } else {
        *out_backtrack_l2 = 0.0;
    }
    rc = 0;

cleanup:
    free(h0);
    free(h);
    free(w_g);
    free(b_g);
    free(w_f);
    free(b_f);
    return rc;
}
"""


def _load_lie_so3_lib() -> ctypes.CDLL:
    lib = _compile_header_lib("xl_mind_lie_so3", _LIE_SO3_C)
    lib.wrap_lie_so3_rollout.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wrap_lie_so3_rollout.restype = ctypes.c_int
    return lib


def lie_so3_rollout(
    dim: int = 64,
    steps: int = 100,
    scale: float = 0.08,
    backtrack: bool = True,
) -> dict[str, Any]:
    """Run deterministic FP64 Block-SO(3) RevNet rollout and optional inverse."""
    if dim < 1 or dim > _XL_SO3_MAX_DIM:
        raise ValueError(f"dim must be in [1, {_XL_SO3_MAX_DIM}], got {dim}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    fscale = float(scale)
    if not math.isfinite(fscale):
        raise ValueError("scale must be finite")

    lib = _load_lie_so3_lib()
    norm_drift = ctypes.c_double(0.0)
    backtrack_l2 = ctypes.c_double(0.0)

    t0 = time.perf_counter_ns()
    rc = lib.wrap_lie_so3_rollout(
        int(dim),
        int(steps),
        fscale,
        1 if backtrack else 0,
        ctypes.byref(norm_drift),
        ctypes.byref(backtrack_l2),
    )
    elapsed_ns = time.perf_counter_ns() - t0
    if rc != 0:
        raise RuntimeError(f"xl_block_so3_revnet rollout failed with code {rc}")

    total_ops = max(1, steps * (2 if backtrack else 1))
    return {
        "dim": int(dim),
        "steps": int(steps),
        "scale": fscale,
        "norm_drift": float(norm_drift.value),
        "backtrack_l2": float(backtrack_l2.value) if backtrack else None,
        "ns_per_step": float(elapsed_ns) / float(total_ops),
    }


# ---------------------------------------------------------------------------
# Hybrid discrete-continuous SE(3) Lie transport & QUBO contact planner
# ---------------------------------------------------------------------------


_SE3_PLANNER_C = r"""
/* SPDX-License-Identifier: MIT */
#include "xl_se3_planner.h"

int wrap_se3_exp(const double xi[6], double rot_out[9], double trans_out[3])
{
    xl_se3_twist_t tw;
    xl_se3_pose_t pose;
    int rc;
    memcpy(tw.omega, xi, 3u * sizeof(double));
    memcpy(tw.vel, xi + 3, 3u * sizeof(double));
    rc = xl_se3_exp(&tw, &pose);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(rot_out, pose.rot, 9u * sizeof(double));
    memcpy(trans_out, pose.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

int wrap_se3_compose(
    const double r_a[9],
    const double t_a[3],
    const double r_b[9],
    const double t_b[3],
    double r_out[9],
    double t_out[3])
{
    xl_se3_pose_t pa, pb, pc;
    int rc;
    memcpy(pa.rot, r_a, 9u * sizeof(double));
    memcpy(pa.trans, t_a, 3u * sizeof(double));
    memcpy(pb.rot, r_b, 9u * sizeof(double));
    memcpy(pb.trans, t_b, 3u * sizeof(double));
    rc = xl_se3_compose(&pa, &pb, &pc);
    if (rc != XL_SE3_OK) {
        return rc;
    }
    memcpy(r_out, pc.rot, 9u * sizeof(double));
    memcpy(t_out, pc.trans, 3u * sizeof(double));
    return XL_SE3_OK;
}

int wrap_se3_plan_contacts(
    int horizon,
    int latent_dim,
    const double start_rot[9],
    const double start_trans[3],
    const double goal_rot[9],
    const double goal_trans[3],
    const double *latent_init,
    const double *xi_on_flat,
    const double *xi_off_flat,
    const double *step_lin_cost,
    const double *j_mode_flat,
    double switch_penalty,
    double duty_weight,
    double m_target,
    uint64_t max_nodes,
    uint64_t stats_u64[3],
    double stats_f64[7],
    int certified_out[1])
{
    xl_se3_plan_cfg_t cfg;
    xl_se3_plan_result_t res;
    int t, rc;

    if (horizon < 1 || horizon > XL_SE3_MAX_HORIZON ||
        latent_dim < 0 || latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.horizon = horizon;
    cfg.latent_dim = latent_dim;
    memcpy(cfg.start_pose.rot, start_rot, 9u * sizeof(double));
    memcpy(cfg.start_pose.trans, start_trans, 3u * sizeof(double));
    memcpy(cfg.goal_pose.rot, goal_rot, 9u * sizeof(double));
    memcpy(cfg.goal_pose.trans, goal_trans, 3u * sizeof(double));
    if (latent_dim > 0 && latent_init) {
        memcpy(cfg.latent_init, latent_init, (size_t)latent_dim * sizeof(double));
    }
    for (t = 0; t < horizon; ++t) {
        memcpy(cfg.xi_on[t].omega, xi_on_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_on[t].vel, xi_on_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].omega, xi_off_flat + (size_t)t * 6u, 3u * sizeof(double));
        memcpy(cfg.xi_off[t].vel, xi_off_flat + (size_t)t * 6u + 3u, 3u * sizeof(double));
        cfg.step_lin_cost[t] = step_lin_cost[t];
    }
    cfg.j_mode_flat = j_mode_flat;
    cfg.switch_penalty = switch_penalty;
    cfg.duty_weight = duty_weight;
    cfg.m_target = m_target;
    cfg.max_nodes = max_nodes;

    rc = xl_se3_plan_contacts(&cfg, &res);
    if (rc != XL_SE3_OK) {
        return rc;
    }

    stats_u64[0] = res.best_mask;
    stats_u64[1] = res.nodes_visited;
    stats_u64[2] = res.states_pruned;
    stats_f64[0] = res.best_qubo;
    stats_f64[1] = res.best_obj;
    stats_f64[2] = res.const_offset;
    stats_f64[3] = res.best_ising_energy;
    stats_f64[4] = res.max_ortho_err;
    stats_f64[5] = res.latent_norm_drift;
    stats_f64[6] = res.goal_geodesic;
    certified_out[0] = res.certified;
    return XL_SE3_OK;
}
"""


def _load_se3_planner_lib() -> ctypes.CDLL:
    runtime_dir = find_runtime_dir()
    headers = [
        runtime_dir / h
        for h in ("xl_se3_planner.h", "xl_lie_so3.h", "xl_qubo_bnb.h")
        if (runtime_dir / h).is_file()
    ]
    lib = _compile_header_lib("xl_mind_se3_planner", _SE3_PLANNER_C, headers=headers)
    dp = ctypes.POINTER(ctypes.c_double)
    up = ctypes.POINTER(ctypes.c_uint64)
    ip = ctypes.POINTER(ctypes.c_int)

    lib.wrap_se3_exp.argtypes = [dp, dp, dp]
    lib.wrap_se3_exp.restype = ctypes.c_int
    lib.wrap_se3_compose.argtypes = [dp, dp, dp, dp, dp, dp]
    lib.wrap_se3_compose.restype = ctypes.c_int
    lib.wrap_se3_plan_contacts.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        up,
        dp,
        ip,
    ]
    lib.wrap_se3_plan_contacts.restype = ctypes.c_int
    return lib


def _build_se3_scenario(
    scenario: str,
    horizon: int,
    latent_dim: int,
    switch_penalty: float | None,
    lib: ctypes.CDLL,
) -> dict[str, Any]:
    """Build deterministic SE(3) contact scenarios matching notebooks/xeno_se3_planner.py.

    Note: `latent_init` uses stdlib `random.Random(seed).gauss` (zero NumPy)
    normalized to ||h_0||_2 = 2.0; all twists, costs, couplings, penalties,
    and goal poses match `make_scenario()` exactly.
    """
    xi_on_flat: list[float] = []
    xi_off_flat: list[float] = []
    lin_cost: list[float] = []
    j_mode = [[0.0] * horizon for _ in range(horizon)]

    if scenario == "quadruped_gait":
        denom = max(horizon / 2.0, 1.0)
        for i in range(horizon):
            phase = 2.0 * math.pi * i / denom
            xi_on_flat.extend([
                0.04 * math.sin(phase),
                0.06 * math.cos(phase),
                0.08,
                0.22,
                0.04 * math.sin(phase),
                0.03 * abs(math.cos(phase)),
            ])
            xi_off_flat.extend([
                -0.02 * math.sin(phase),
                0.03 * math.sin(0.5 * phase),
                0.01,
                0.06,
                -0.01 * math.cos(phase),
                -0.015,
            ])
            lin_cost.append(-1.6 + 0.55 * math.sin(phase + 0.4) - 0.35 * math.cos(2.0 * phase))
        for i in range(horizon):
            for j in range(i + 1, horizon):
                dist = j - i
                if dist == 2:
                    val = -0.42
                elif dist == 3:
                    val = 0.58
                elif dist == 4:
                    val = -0.25
                else:
                    val = 0.14 * math.cos(0.9 * (i - j)) * math.exp(-0.12 * dist)
                j_mode[i][j] = val
                j_mode[j][i] = val
        default_sw = 0.65
        duty_weight = 0.45
        m_target = 0.5 * horizon
        seed = 101 + horizon

    elif scenario == "drone_6dof_dock":
        denom = max(horizon - 1, 1)
        for i in range(horizon):
            frac = i / denom
            xi_on_flat.extend([
                0.09 * math.cos(math.pi * frac),
                0.07 * math.sin(1.5 * math.pi * frac),
                0.14 * (1.0 - 0.5 * frac),
                0.18 + 0.08 * math.sin(math.pi * frac),
                0.11 * math.cos(math.pi * frac),
                0.09 * (1.0 - frac),
            ])
            xi_off_flat.extend([
                0.02 * math.sin(2.0 * math.pi * frac),
                -0.02 * math.cos(math.pi * frac),
                0.03,
                0.08,
                0.02,
                -0.01,
            ])
            lin_cost.append(
                -1.4 + 0.8 * (frac - 0.55) ** 2 + 0.4 * math.cos(2.4 * math.pi * frac)
            )
        for i in range(horizon):
            for j in range(i + 1, horizon):
                dist = j - i
                if dist in (2, 5):
                    val = 0.36
                elif dist == 3:
                    val = -0.28
                else:
                    val = 0.18 * math.sin(0.7 * (i + j))
                j_mode[i][j] = val
                j_mode[j][i] = val
        default_sw = 0.78
        duty_weight = 0.52
        m_target = float(round(0.55 * horizon))
        seed = 202 + horizon

    elif scenario == "arm_grasp":
        denom = max(horizon - 1, 1)
        for i in range(horizon):
            frac = i / denom
            xi_on_flat.extend([
                0.11 * math.sin(math.pi * frac),
                -0.09 * math.cos(1.2 * math.pi * frac),
                0.12,
                0.10 + 0.05 * math.cos(math.pi * frac),
                0.13 * math.sin(math.pi * frac),
                -0.06 * math.sin(2.0 * math.pi * frac),
            ])
            xi_off_flat.extend([
                0.015,
                -0.015,
                0.025,
                0.04,
                0.015,
                -0.01,
            ])
            lin_cost.append(
                -1.25 - 0.9 * math.exp(-8.0 * (frac - 0.72) ** 2) + 0.65 * math.sin(3.0 * math.pi * frac)
            )
        for i in range(horizon):
            for j in range(i + 1, horizon):
                dist = j - i
                val = 0.55 * math.cos(0.65 * dist) * (1.0 if (i + j) % 2 == 0 else -0.65)
                if dist == 1:
                    val -= 0.12
                j_mode[i][j] = val
                j_mode[j][i] = val
        default_sw = 0.85
        duty_weight = 0.60
        m_target = float(round(0.45 * horizon))
        seed = 303 + horizon

    else:
        raise ValueError(f"scenario must be one of {_VALID_SE3_SCENARIOS}, got {scenario!r}")

    latent_init: list[float] = []
    if latent_dim > 0:
        rng = random.Random(seed)
        raw = [rng.gauss(0.0, 1.0) for _ in range(latent_dim)]
        norm = math.sqrt(sum(v * v for v in raw))
        if norm > 0.0:
            scale = 2.0 / norm
            latent_init = [v * scale for v in raw]
        else:
            latent_init = [2.0] + [0.0] * (latent_dim - 1)

    start_rot = (ctypes.c_double * 9)(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    start_trans = (ctypes.c_double * 3)(0.0, 0.0, 0.0)

    # Reachable target goal pose rolled out from the same nominal mask as xeno_se3_planner.py.
    nom_mask = 0
    for t in range(horizon):
        if (t % 2 == 0) or (t >= horizon - max(2, horizon // 4)):
            nom_mask |= 1 << t

    cur_r = (ctypes.c_double * 9)(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    cur_t = (ctypes.c_double * 3)(0.0, 0.0, 0.0)
    dr = (ctypes.c_double * 9)()
    dt = (ctypes.c_double * 3)()
    nr = (ctypes.c_double * 9)()
    nt = (ctypes.c_double * 3)()
    for t in range(horizon):
        tw_src = xi_on_flat[t * 6 : (t + 1) * 6] if ((nom_mask >> t) & 1) else xi_off_flat[t * 6 : (t + 1) * 6]
        tw_arr = (ctypes.c_double * 6)(*tw_src)
        rc = lib.wrap_se3_exp(tw_arr, dr, dt)
        if rc != 0:
            raise RuntimeError(f"xl_se3_exp failed with code {rc}")
        rc = lib.wrap_se3_compose(cur_r, cur_t, dr, dt, nr, nt)
        if rc != 0:
            raise RuntimeError(f"xl_se3_compose failed with code {rc}")
        cur_r[:] = nr[:]
        cur_t[:] = nt[:]

    j_mode_flat = [val for row in j_mode for val in row]
    return {
        "start_rot": start_rot,
        "start_trans": start_trans,
        "goal_rot": cur_r,
        "goal_trans": cur_t,
        "latent_init": latent_init,
        "xi_on_flat": xi_on_flat,
        "xi_off_flat": xi_off_flat,
        "step_lin_cost": lin_cost,
        "j_mode_flat": j_mode_flat,
        "switch_penalty": default_sw if switch_penalty is None else float(switch_penalty),
        "duty_weight": duty_weight,
        "m_target": m_target,
    }


def plan_se3_contacts(
    scenario: str = "quadruped_gait",
    horizon: int = 12,
    switch_penalty: float | None = None,
    max_nodes: int = 0,
    latent_dim: int = 24,
) -> dict[str, Any]:
    """Plan a certified hybrid SE(3) contact schedule via `runtime/xl_se3_planner.h`."""
    if not isinstance(scenario, str) or scenario not in _VALID_SE3_SCENARIOS:
        raise ValueError(f"scenario must be one of {_VALID_SE3_SCENARIOS}, got {scenario!r}")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > _XL_SE3_MAX_HORIZON:
        raise ValueError(f"horizon must be an integer in [1, {_XL_SE3_MAX_HORIZON}], got {horizon!r}")
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim < 0 or latent_dim > _XL_SE3_MAX_LATENT:
        raise ValueError(f"latent_dim must be an integer in [0, {_XL_SE3_MAX_LATENT}], got {latent_dim!r}")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 0:
        raise ValueError(f"max_nodes must be an integer >= 0, got {max_nodes!r}")
    if switch_penalty is not None:
        if isinstance(switch_penalty, bool) or not isinstance(switch_penalty, (int, float)):
            raise ValueError(f"switch_penalty must be a finite number, got {switch_penalty!r}")
        if not math.isfinite(float(switch_penalty)):
            raise ValueError(f"switch_penalty must be finite, got {switch_penalty!r}")

    lib = _load_se3_planner_lib()
    sc = _build_se3_scenario(scenario, horizon, latent_dim, switch_penalty, lib)

    dp = ctypes.POINTER(ctypes.c_double)
    if latent_dim > 0:
        latent_arr = (ctypes.c_double * latent_dim)(*sc["latent_init"])
        latent_ptr = ctypes.cast(latent_arr, dp)
    else:
        latent_arr = None
        latent_ptr = dp()

    xi_on_arr = (ctypes.c_double * (horizon * 6))(*sc["xi_on_flat"])
    xi_off_arr = (ctypes.c_double * (horizon * 6))(*sc["xi_off_flat"])
    lin_arr = (ctypes.c_double * horizon)(*sc["step_lin_cost"])
    j_arr = (ctypes.c_double * (horizon * horizon))(*sc["j_mode_flat"])
    stats_u64 = (ctypes.c_uint64 * 3)()
    stats_f64 = (ctypes.c_double * 7)()
    cert_out = (ctypes.c_int * 1)(0)

    t0 = time.perf_counter_ns()
    rc = lib.wrap_se3_plan_contacts(
        horizon,
        latent_dim,
        sc["start_rot"],
        sc["start_trans"],
        sc["goal_rot"],
        sc["goal_trans"],
        latent_ptr,
        xi_on_arr,
        xi_off_arr,
        lin_arr,
        j_arr,
        float(sc["switch_penalty"]),
        float(sc["duty_weight"]),
        float(sc["m_target"]),
        int(max_nodes),
        stats_u64,
        stats_f64,
        cert_out,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if rc != 0:
        raise ValueError(f"xl_se3_plan_contacts failed with code {rc}")

    return {
        "scenario": scenario,
        "horizon": int(horizon),
        "latent_dim": int(latent_dim),
        "certified": bool(cert_out[0] == 1),
        "best_mask": int(stats_u64[0]),
        "best_qubo": float(stats_f64[0]),
        "best_obj": float(stats_f64[1]),
        "const_offset": float(stats_f64[2]),
        "max_ortho_err": float(stats_f64[4]),
        "latent_norm_drift": float(stats_f64[5]),
        "goal_geodesic": float(stats_f64[6]),
        "nodes_visited": int(stats_u64[1]),
        "states_pruned": int(stats_u64[2]),
        "elapsed_ms": float(elapsed_ms),
        "solver": "xl_se3_planner",
    }


def _compute_se3_switch_and_greedy(
    scenario: str,
    horizon: int,
    switch_penalty: float | None,
) -> tuple[float, float]:
    """Compute effective switch_penalty and sequential-greedy objective (zero NumPy)."""
    lib = _load_se3_planner_lib()
    sc = _build_se3_scenario(scenario, horizon, 0, switch_penalty, lib)
    sw = float(sc["switch_penalty"])
    duty = float(sc["duty_weight"])
    m_target = float(sc["m_target"])
    lin_cost = sc["step_lin_cost"]
    j_flat = sc["j_mode_flat"]

    q = [0.0] * (horizon * horizon)
    for i in range(horizon):
        q[i * horizon + i] = float(lin_cost[i])
    for t in range(horizon - 1):
        q[t * horizon + t] += sw
        q[(t + 1) * horizon + (t + 1)] += sw
        q[t * horizon + (t + 1)] -= sw
        q[(t + 1) * horizon + t] -= sw
    diag_duty = duty * (1.0 - 2.0 * m_target)
    for r in range(horizon):
        q[r * horizon + r] += diag_duty
        for c in range(r + 1, horizon):
            q[r * horizon + c] += duty
            q[c * horizon + r] += duty
    for k in range(horizon * horizon):
        q[k] += float(j_flat[k])

    mask = 0
    for t in range(horizon):
        delta = q[t * horizon + t]
        for s in range(t):
            if (mask >> s) & 1:
                delta += q[s * horizon + t] + q[t * horizon + s]
        if delta < 0.0:
            mask |= 1 << t

    q_val = 0.0
    for i in range(horizon):
        if (mask >> i) & 1:
            q_val += q[i * horizon + i]
            for j in range(i + 1, horizon):
                if (mask >> j) & 1:
                    q_val += q[i * horizon + j] + q[j * horizon + i]
    const_offset = duty * m_target * m_target
    return sw, float(q_val + const_offset)



# ---------------------------------------------------------------------------
# Freestanding 0-import WASM32 SIMD128 Proof-of-Thought verifier
# ---------------------------------------------------------------------------


_POT_NODE_SCRIPT = r"""
import fs from 'node:fs';

const wasmPath = process.argv[2];
const tamper = process.argv[3];
const D = 64;
const V = 32;
const M61 = (1n << 61n) - 1n;

const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
const ex = instance.exports;
const align8 = (n) => (n + 7) & ~7;

ex.xl_wasm_reset();
const pLogits = ex.xl_wasm_alloc(align8(V * 4));
const pHnOut = ex.xl_wasm_alloc(align8(D * 4));
const pCertOut = ex.xl_wasm_alloc(align8(4 * 4));
const pProofOut = ex.xl_wasm_alloc(align8(4 * 8));
const pHIn = ex.xl_wasm_alloc(align8(D * 4));
const pWProj = ex.xl_wasm_alloc(align8(D * D * 4));
const pWEmb = ex.xl_wasm_alloc(align8(V * D * 4));
const pHnQ = ex.xl_wasm_alloc(align8(D * 8));
const pEmbQ = ex.xl_wasm_alloc(align8(D * 8));

const buf = ex.memory.buffer;
const hnOutView = new Float32Array(buf, pHnOut, D);
const proofView = new BigUint64Array(buf, pProofOut, 4);
const hInView = new Float32Array(buf, pHIn, D);
const wProjView = new Float32Array(buf, pWProj, D * D);
const wEmbView = new Float32Array(buf, pWEmb, V * D);
const hnQView = new BigInt64Array(buf, pHnQ, D);
const embQView = new BigInt64Array(buf, pEmbQ, D);

let rng = 0xD1B54A32D192ED03n;
const mask64 = (1n << 64n) - 1n;
function nextU64() {
  rng = (rng + 0x9E3779B97F4A7C15n) & mask64;
  let z = rng;
  z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & mask64;
  z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & mask64;
  return (z ^ (z >> 31n)) & mask64;
}
function nextF32(scale) {
  const u = Number(nextU64() >> 11n) / 9007199254740992.0;
  return (u * 2.0 - 1.0) * scale;
}

const f32 = new Float32Array(1);
function roundToI64F32(x) {
  f32[0] = x;
  const v = f32[0];
  if (v >= 0) {
    f32[0] = v + 0.5;
    return BigInt(Math.trunc(f32[0]));
  }
  f32[0] = (-v) + 0.5;
  return -BigInt(Math.trunc(f32[0]));
}

for (let i = 0; i < D * D; i++) wProjView[i] = nextF32(0.05);
for (let i = 0; i < V * D; i++) wEmbView[i] = nextF32(0.125);
for (let i = 0; i < D; i++) hInView[i] = nextF32(1.0);

let prevHash = nextU64() % M61;
let challenge = (nextU64() % (M61 - 1n)) + 1n;

ex.xl_pot_step_cert(pLogits, pHnOut, pCertOut, pProofOut, pHIn, pWProj, pWEmb, prevHash, challenge);

const y1 = Number(proofView[0]);
let dotM61 = proofView[1];
const fpHn = proofView[2];
const hT = proofView[3];
for (let d = 0; d < D; d++) {
  hnQView[d] = roundToI64F32(hnOutView[d] * 1024.0);
  embQView[d] = roundToI64F32(wEmbView[y1 * D + d] * 1024.0);
}

if (tamper === 'logit') {
  dotM61 = dotM61 ^ 1n;
} else if (tamper === 'weight') {
  embQView[0] = embQView[0] ^ 1n;
} else if (tamper === 'state') {
  hnQView[0] = hnQView[0] ^ 1n;
} else if (tamper === 'nonce') {
  challenge = challenge ^ 1n;
}

const ok = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, prevHash, challenge);
process.stdout.write(JSON.stringify({
  y1,
  dot_m61: dotM61.toString(),
  fp_hn: fpHn.toString(),
  h_t: hT.toString(),
  verified: ok === 1n,
}));
"""


_POT_V2_NODE_SCRIPT = r"""
import fs from 'node:fs';

const wasmPath = process.argv[2];
const tamper = process.argv[3];
const D = 64;
const V = 32;
const M61 = (1n << 61n) - 1n;

const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
const ex = instance.exports;
const align8 = (n) => (n + 7) & ~7;

ex.xl_wasm_reset();
const pLogits = ex.xl_wasm_alloc(align8(V * 4));
const pHnOut = ex.xl_wasm_alloc(align8(D * 4));
const pCertOut = ex.xl_wasm_alloc(align8(4 * 4));
const pYM61 = ex.xl_wasm_alloc(align8(V * 8));
const pCommitOut = ex.xl_wasm_alloc(align8(8 * 4));
const pFreivalds = ex.xl_wasm_alloc(align8(4 * 8));
const pHIn = ex.xl_wasm_alloc(align8(D * 4));
const pWProj = ex.xl_wasm_alloc(align8(D * D * 4));
const pWEmb = ex.xl_wasm_alloc(align8(V * D * 4));
const pPrevCommit = ex.xl_wasm_alloc(align8(8 * 4));
const pWCommit = ex.xl_wasm_alloc(align8(8 * 4));
const pNonce = ex.xl_wasm_alloc(align8(2 * 4));
const pHnQ = ex.xl_wasm_alloc(align8(D * 4));
const pWEmbQ = ex.xl_wasm_alloc(align8(V * D * 4));

const buf = ex.memory.buffer;
const hnOutView = new Float32Array(buf, pHnOut, D);
const certView = new Float32Array(buf, pCertOut, 4);
const yM61View = new BigUint64Array(buf, pYM61, V);
const commitOutView = new Uint32Array(buf, pCommitOut, 8);
const freivaldsView = new BigUint64Array(buf, pFreivalds, 4);
const hInView = new Float32Array(buf, pHIn, D);
const wProjView = new Float32Array(buf, pWProj, D * D);
const wEmbView = new Float32Array(buf, pWEmb, V * D);
const prevCommitView = new Uint32Array(buf, pPrevCommit, 8);
const wCommitView = new Uint32Array(buf, pWCommit, 8);
const nonceView = new Uint32Array(buf, pNonce, 2);
const hnQView = new Int32Array(buf, pHnQ, D);
const wEmbQView = new Int32Array(buf, pWEmbQ, V * D);

let rng = 0xD1B54A32D192ED03n;
const mask64 = (1n << 64n) - 1n;
function nextU64() {
  rng = (rng + 0x9E3779B97F4A7C15n) & mask64;
  let z = rng;
  z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & mask64;
  z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & mask64;
  return (z ^ (z >> 31n)) & mask64;
}
function nextF32(scale) {
  const u = Number(nextU64() >> 11n) / 9007199254740992.0;
  return (u * 2.0 - 1.0) * scale;
}

const f32 = new Float32Array(1);
function roundToI32F32(x) {
  f32[0] = x;
  const v = f32[0];
  if (v >= 0) {
    f32[0] = v + 0.5;
    return Math.trunc(f32[0]) | 0;
  }
  f32[0] = (-v) + 0.5;
  return -(Math.trunc(f32[0]) | 0);
}

for (let i = 0; i < D * D; i++) wProjView[i] = nextF32(0.05);
for (let i = 0; i < V * D; i++) {
  const v = nextF32(0.125);
  wEmbView[i] = v;
  wEmbQView[i] = roundToI32F32(wEmbView[i] * 1024.0);
}
for (let i = 0; i < D; i++) hInView[i] = nextF32(1.0);
for (let i = 0; i < 8; i++) prevCommitView[i] = Number(nextU64() & 0xffffffffn) >>> 0;
nonceView[0] = Number(nextU64() & 0xffffffffn) >>> 0;
nonceView[1] = Number(nextU64() & 0xffffffffn) >>> 0;

ex.xl_pot_v2_commit_weights(pWCommit, pWEmbQ);
ex.xl_pot_v2_step_prove(
  pLogits, pHnOut, pCertOut, pYM61, pCommitOut, pFreivalds,
  pHIn, pWProj, pWEmb, pPrevCommit, pWCommit, pNonce
);

const y1 = Math.trunc(certView[0]) >>> 0;
for (let d = 0; d < D; d++) {
  hnQView[d] = roundToI32F32(hnOutView[d] * 1024.0);
}

if (tamper === 'logit') {
  yM61View[0] = (yM61View[0] + 1n) % M61;
} else if (tamper === 'weight') {
  wEmbQView[0] = (wEmbQView[0] ^ 1) | 0;
} else if (tamper === 'state') {
  hnQView[0] = (hnQView[0] ^ 1) | 0;
} else if (tamper === 'nonce') {
  nonceView[0] = (nonceView[0] ^ 1) >>> 0;
}

const ok = ex.xl_pot_v2_verify(
  pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitOut, pFreivalds
);
const commitHex = Array.from(commitOutView).map((w) => w.toString(16).padStart(8, '0')).join('');
process.stdout.write(JSON.stringify({
  scheme: 'pot_v2',
  y1,
  margin: certView[1],
  delta: certView[2],
  r_cert_global: certView[3],
  commit_sha256: commitHex,
  r1: freivaldsView[0].toString(),
  r2: freivaldsView[1].toString(),
  verified: ok === 1n,
}));
"""


def _resolve_default_pot_wasm() -> Path:
    root = _repo_root()
    prebuilt = root / "docs" / "assets" / "xeno_pot_v2.wasm"
    if prebuilt.is_file():
        return prebuilt

    xl_src_path = root / "examples" / "proof_of_thought_wasm.xl"
    if not xl_src_path.is_file():
        raise FileNotFoundError(
            f"Neither {prebuilt} nor {xl_src_path} exists"
        )

    src = xl_src_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    cached_wasm = _cache_dir() / f"xeno_pot_v2_{digest}.wasm"
    if cached_wasm.is_file():
        return cached_wasm

    ok_tc, detail = has_wasm_toolchain()
    if not ok_tc:
        raise RuntimeError(f"WASM toolchain unavailable to compile {xl_src_path}: {detail}")

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import xlc  # lazy import so CLI startup stays minimal

    tmp_wasm = _cache_dir() / f".xeno_pot_v2_{digest}_{os.getpid()}.tmp.wasm"
    try:
        xlc.compile_wasm_binary(src, str(tmp_wasm))
        os.replace(tmp_wasm, cached_wasm)
    finally:
        try:
            tmp_wasm.unlink(missing_ok=True)
        except OSError:
            pass
    return cached_wasm


def pot_verify_wasm(
    wasm_path: str | Path | None = None,
    tamper: str = "none",
) -> dict[str, Any]:
    """Verify a freestanding 0-import WASM32 SIMD128 Proof-of-Thought binary."""
    if tamper not in _VALID_TAMPERS:
        raise ValueError(f"tamper must be one of {_VALID_TAMPERS}, got {tamper!r}")

    if wasm_path is None:
        target = _resolve_default_pot_wasm()
    else:
        target = Path(wasm_path)
        if not target.is_file():
            raise FileNotFoundError(f"WASM file not found: {target}")

    wasm_size = target.stat().st_size
    if wasm_size > 16 * 1024 * 1024:
        raise ValueError(f"WASM file exceeds 16 MiB limit ({wasm_size} bytes): {target}")
    wasm_bytes = target.read_bytes()
    info = verify_wasm_zero_imports(wasm_bytes)
    zero_imports = info["imports"] == 0
    has_simd128 = bool(info["has_simd128"])
    exports = list(info["exports"])
    exp_set = set(exports)

    node = shutil.which("node")
    node_script: str | None = None
    if node is not None:
        if _REQUIRED_POT_V2_EXPORTS.issubset(exp_set):
            node_script = _POT_V2_NODE_SCRIPT
        elif _REQUIRED_POT_EXPORTS.issubset(exp_set):
            node_script = _POT_NODE_SCRIPT

    mode = "static_only"
    live_verified: bool | None = None
    live_detail: dict[str, Any] | None = None

    if node is not None and node_script is not None:
        js_path = _cache_dir() / f".pot_verify_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}.mjs"
        try:
            js_path.write_text(node_script, encoding="utf-8")
            proc = subprocess.run(
                [node, str(js_path), str(target), tamper],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                live_detail = json.loads(proc.stdout.strip())
                live_verified = bool(live_detail.get("verified"))
                mode = "live_node"
            else:
                live_detail = {"error": (proc.stderr or proc.stdout).strip()}
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            live_detail = {"error": str(exc)}
        finally:
            try:
                js_path.unlink(missing_ok=True)
            except OSError:
                pass

    if mode == "live_node":
        if tamper == "none":
            ok = zero_imports and has_simd128 and (live_verified is True)
        else:
            ok = zero_imports and has_simd128 and (live_verified is False)
        tamper_detected = bool(tamper != "none" and live_verified is False)
    else:
        ok = zero_imports and has_simd128
        tamper_detected = None

    result: dict[str, Any] = {
        "wasm_path": str(target),
        "bytes": int(info["bytes"]),
        "version": int(info["version"]),
        "imports": int(info["imports"]),
        "exports": exports,
        "zero_imports": zero_imports,
        "has_simd128": has_simd128,
        "tamper": tamper,
        "mode": mode,
        "verified": live_verified,
        "tamper_detected": tamper_detected,
        "ok": ok,
    }
    if live_detail is not None:
        result["live"] = live_detail
    return result


# ---------------------------------------------------------------------------
# Fast doctor self-test & info
# ---------------------------------------------------------------------------


_XPV4_PROBE_C = r"""
#include "xl_v04_bucket_xpv4.h"

uint32_t wrap_xpv4_abi_version(void)
{
    return (uint32_t)XL_V04_BUCKET_XPV4_ABI_VERSION;
}

int wrap_xpv4_freivalds_selftest(void)
{
    int8_t k[XL_XPV4_D];
    int16_t q[XL_XPV4_D];
    int64_t acc = 0;
    int d;
    for (d = 0; d < XL_XPV4_D; ++d) {
        k[d] = (int8_t)((d % 7) - 3);
        q[d] = (int16_t)((d % 5) - 2);
        acc += (int64_t)k[d] * (int64_t)q[d];
    }
    if (!xl_freivalds_verify_dot(k, q, acc)) return 0;
    if (xl_freivalds_verify_dot(k, q, acc + 1)) return 0;
    return 1;
}
"""


def _brute_ising_energy(h: list[float], j_mat: list[list[float]]) -> tuple[int, float]:
    n = len(h)
    best_mask = 0
    best_e = math.inf
    for mask in range(1 << n):
        z = [-1.0 if ((mask >> i) & 1) else 1.0 for i in range(n)]
        e = sum(h[i] * z[i] for i in range(n))
        for i in range(n):
            for j in range(i + 1, n):
                e += j_mat[i][j] * z[i] * z[j]
        if e < best_e:
            best_e = e
            best_mask = mask
    return best_mask, best_e


def _check_header_syntax(hdr_name: str, runtime_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    hdr_path = runtime_dir / hdr_name
    if not hdr_path.is_file():
        return {
            "name": hdr_name,
            "ok": True,
            "required": False,
            "status": "absent",
            "detail": "not present",
            "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
        }
    try:
        cc = _find_cc()
        cmd = [cc, "-std=c99", "-fsyntax-only", f"-I{runtime_dir}", str(hdr_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        ok = proc.returncode == 0
        detail = "syntax ok" if ok else proc.stderr.strip()
        return {
            "name": hdr_name,
            "ok": ok,
            "required": False,
            "status": "ok" if ok else "fail",
            "detail": detail,
            "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
        }
    except Exception as exc:
        return {
            "name": hdr_name,
            "ok": False,
            "required": False,
            "status": "fail",
            "detail": str(exc),
            "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
        }


def run_doctor() -> dict[str, Any]:
    """Run a fast (<3s) self-test across core and optional XENO-MIND v3 assets."""
    t_start = time.perf_counter_ns()
    runtime_dir = find_runtime_dir()
    checks: list[dict[str, Any]] = []

    # 1. xl_qubo_bnb.h
    t0 = time.perf_counter_ns()
    try:
        h = [0.7, -1.1, 0.3, -0.5]
        j = [
            [0.0, 0.9, -0.4, 0.2],
            [0.9, 0.0, 0.6, -0.8],
            [-0.4, 0.6, 0.0, 0.5],
            [0.2, -0.8, 0.5, 0.0],
        ]
        res = solve_qubo(h, j)
        bf_mask, bf_e = _brute_ising_energy(h, j)
        ok = (
            res["certified"]
            and res["best_mask"] == bf_mask
            and abs(res["best_energy"] - bf_e) < 1e-12
        )
        checks.append(
            {
                "name": "xl_qubo_bnb.h",
                "ok": ok,
                "required": True,
                "status": "ok" if ok else "fail",
                "detail": f"NQ=4 mask={res['best_mask']} E={res['best_energy']:.6f} certified={res['certified']}",
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "name": "xl_qubo_bnb.h",
                "ok": False,
                "required": True,
                "status": "fail",
                "detail": str(exc),
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )

    # 2. xl_lie_so3.h
    t0 = time.perf_counter_ns()
    try:
        res = lie_so3_rollout(dim=12, steps=10, scale=0.08, backtrack=True)
        bt = res["backtrack_l2"]
        ok = res["norm_drift"] < 1e-12 and bt is not None and bt < 1e-11
        checks.append(
            {
                "name": "xl_lie_so3.h",
                "ok": ok,
                "required": True,
                "status": "ok" if ok else "fail",
                "detail": f"norm_drift={res['norm_drift']:.2e} backtrack_l2={bt:.2e} ns/step={res['ns_per_step']:.1f}",
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "name": "xl_lie_so3.h",
                "ok": False,
                "required": True,
                "status": "fail",
                "detail": str(exc),
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )

    # 3. xl_tans11.h (GPR-only on x86_64)
    t0 = time.perf_counter_ns()
    try:
        sample = b"XENO-MIND-v3-tANS11-GPR!" * 16
        blob = tans11_compress(sample)
        rec = tans11_decompress(blob)
        ok = rec == sample and blob[:4] == b"XT11"
        gpr_note = "gpr-only(-mno-sse -mno-mmx)" if _is_x86_64() else "portable"
        checks.append(
            {
                "name": "xl_tans11.h",
                "ok": ok,
                "required": True,
                "status": "ok" if ok else "fail",
                "detail": f"{len(sample)}B -> {len(blob)}B lossless {gpr_note}",
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "name": "xl_tans11.h",
                "ok": False,
                "required": True,
                "status": "fail",
                "detail": str(exc),
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )

    # 4. xl_v04_bucket_xpv4.h
    t0 = time.perf_counter_ns()
    try:
        lib = _compile_header_lib("xl_mind_xpv4_probe", _XPV4_PROBE_C)
        lib.wrap_xpv4_abi_version.argtypes = []
        lib.wrap_xpv4_abi_version.restype = ctypes.c_uint32
        lib.wrap_xpv4_freivalds_selftest.argtypes = []
        lib.wrap_xpv4_freivalds_selftest.restype = ctypes.c_int
        abi = int(lib.wrap_xpv4_abi_version())
        fok = int(lib.wrap_xpv4_freivalds_selftest()) == 1
        ok = abi == _XPV4_ABI_EXPECTED and fok
        checks.append(
            {
                "name": "xl_v04_bucket_xpv4.h",
                "ok": ok,
                "required": True,
                "status": "ok" if ok else "fail",
                "detail": f"ABI=0x{abi:08x} freivalds={fok}",
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )
    except Exception as exc:
        checks.append(
            {
                "name": "xl_v04_bucket_xpv4.h",
                "ok": False,
                "required": True,
                "status": "fail",
                "detail": str(exc),
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )

    # 5. Optional dynamic headers (parallel v3 work)
    for opt_hdr in ("xl_mind_loop.h", "xl_qubo_decomp.h", "xl_se3_planner.h"):
        checks.append(_check_header_syntax(opt_hdr, runtime_dir))

    # 6. Optional prebuilt docs/assets/xeno_pot_v2.wasm
    t0 = time.perf_counter_ns()
    pot_asset = _repo_root() / "docs" / "assets" / "xeno_pot_v2.wasm"
    if pot_asset.is_file():
        try:
            pinfo = verify_wasm_zero_imports(pot_asset.read_bytes())
            pok = pinfo["imports"] == 0 and bool(pinfo["has_simd128"])
            checks.append(
                {
                    "name": "docs/assets/xeno_pot_v2.wasm",
                    "ok": pok,
                    "required": False,
                    "status": "ok" if pok else "fail",
                    "detail": f"bytes={pinfo['bytes']} imports={pinfo['imports']} simd128={pinfo['has_simd128']}",
                    "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": "docs/assets/xeno_pot_v2.wasm",
                    "ok": False,
                    "required": False,
                    "status": "fail",
                    "detail": str(exc),
                    "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
                }
            )
    else:
        checks.append(
            {
                "name": "docs/assets/xeno_pot_v2.wasm",
                "ok": True,
                "required": False,
                "status": "absent",
                "detail": "not present",
                "elapsed_ms": (time.perf_counter_ns() - t0) / 1e6,
            }
        )

    wasm_ok, wasm_detail = has_wasm_toolchain()
    all_ok = all(c["ok"] for c in checks if c["required"] or c["status"] != "absent")
    return {
        "ok": all_ok,
        "checks": checks,
        "runtime_dir": str(runtime_dir),
        "cache_dir": str(_cache_dir()),
        "wasm_toolchain": {"available": wasm_ok, "detail": wasm_detail},
        "elapsed_ms": (time.perf_counter_ns() - t_start) / 1e6,
    }


def get_info() -> dict[str, Any]:
    """Return environment, header availability, and toolchain metadata."""
    runtime_dir = find_runtime_dir()
    wasm_ok, wasm_detail = has_wasm_toolchain()
    headers = {}
    for name in (
        "xl_qubo_bnb.h",
        "xl_qubo_decomp.h",
        "xl_tans11.h",
        "xl_lie_so3.h",
        "xl_se3_planner.h",
        "xl_v04_bucket_xpv4.h",
        "xl_mind_loop.h",
    ):
        headers[name] = (runtime_dir / name).is_file()
    cc = None
    try:
        cc = _find_cc()
    except RuntimeError:
        pass
    return {
        "name": "xl-mind",
        "version": _VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runtime_dir": str(runtime_dir),
        "cache_dir": str(_cache_dir()),
        "cc": cc,
        "node": shutil.which("node"),
        "wasm_toolchain": {"available": wasm_ok, "detail": wasm_detail},
        "headers": headers,
        "xpv4_abi": f"0x{_XPV4_ABI_EXPECTED:08x}",
        "pot_asset_present": (_repo_root() / "docs" / "assets" / "xeno_pot_v2.wasm").is_file(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _emit(data: dict[str, Any], as_json: bool, text_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=False))
    else:
        for line in text_lines:
            print(line)


def _read_json_input(path_or_dash: str) -> Any:
    if path_or_dash == "-":
        raw = sys.stdin.read()
    else:
        p = Path(path_or_dash)
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")
        raw = p.read_text(encoding="utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input: {exc}") from exc


def _decode_trace_item(item: Any, idx: int) -> bytes:
    if isinstance(item, (list, tuple)):
        return _to_bytes(item, f"trace[{idx}]")
    if isinstance(item, str):
        s = item.strip()
        try:
            return bytes.fromhex(s)
        except ValueError:
            try:
                return base64.b64decode(s, validate=True)
            except Exception as exc:
                raise ValueError(f"trace[{idx}] string must be valid hex or base64") from exc
    raise ValueError(f"trace[{idx}] must be a list of uint8 ints or hex/base64 string")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xl-mind",
        description="Unified zero-dependency CLI for XENO-MIND v3.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show runtime, header, and toolchain info")
    p_info.add_argument("--json", action="store_true", help="Emit JSON output")

    p_doc = sub.add_parser("doctor", help="Run fast self-test across core headers")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_qubo = sub.add_parser("qubo", help="Solve Ising or QUBO instance exactly")
    p_qubo.add_argument("--input", required=True, help="JSON input path or '-' for stdin")
    p_qubo.add_argument("--decomp", action="store_true", help="Use decomposition solver")
    p_qubo.add_argument("--block-size", type=int, default=20, help="Decomposition block size")
    p_qubo.add_argument("--max-sweeps", type=int, default=6, help="Decomposition max sweeps")
    p_qubo.add_argument("--max-nodes", type=int, default=50_000_000, help="Max BnB nodes")
    p_qubo.add_argument("--json", action="store_true", help="Emit JSON output")

    p_tans = sub.add_parser("tans", help="GPR-only tANS-11 compress/decompress/cycle check")
    tg = p_tans.add_mutually_exclusive_group(required=True)
    tg.add_argument("--compress", metavar="IN", help="Input file to compress")
    tg.add_argument("--decompress", metavar="IN", help="XT11 file to decompress")
    tg.add_argument("--check-trace", metavar="JSON", help="JSON trace file or '-' for stdin")
    p_tans.add_argument("-o", "--output", metavar="OUT", help="Output file for compress/decompress")
    p_tans.add_argument("--threshold", type=float, default=0.35, help="Sterile cycle threshold")
    p_tans.add_argument("--json", action="store_true", help="Emit JSON output")

    p_lie = sub.add_parser("lie", help="Run deterministic FP64 Block-SO(3) RevNet rollout")
    p_lie.add_argument("--dim", type=int, default=64, help="State dimension (1..256)")
    p_lie.add_argument("--steps", type=int, default=100, help="Number of rollout steps")
    p_lie.add_argument("--scale", type=float, default=0.08, help="Rotation twist scale")
    p_lie.add_argument("--no-backtrack", action="store_true", help="Skip inverse backtrack check")
    p_lie.add_argument("--json", action="store_true", help="Emit JSON output")

    p_se3 = sub.add_parser("se3", help="Plan certified hybrid SE(3) Lie + QUBO contact schedule")
    p_se3.add_argument(
        "--scenario",
        choices=_VALID_SE3_SCENARIOS,
        default="quadruped_gait",
        help="Deterministic contact-scheduling scenario",
    )
    p_se3.add_argument("--horizon", type=int, default=12, help="Planning horizon (1..24)")
    p_se3.add_argument("--switch-penalty", type=float, default=None, help="Override mode-switch penalty")
    p_se3.add_argument("--max-nodes", type=int, default=0, help="Max B&B nodes (0 = unlimited exact)")
    p_se3.add_argument("--latent-dim", type=int, default=24, help="Block-SO(3) latent dimension (0..64)")
    p_se3.add_argument("--receipt", action="store_true", help="Emit canonical xl.mind.se3.receipt.v1 JSON receipt")
    p_se3.add_argument("--sign-seed-hex", default=None, help="Optional 64-hex-char Ed25519 seed to sign receipt (implies --receipt)")
    p_se3.add_argument("--json", action="store_true", help="Emit JSON output")

    p_pot = sub.add_parser("pot", help="Verify 0-import WASM32 SIMD128 Proof-of-Thought")
    p_pot.add_argument("--wasm", default=None, help="Path to WASM binary (optional)")
    p_pot.add_argument(
        "--tamper",
        choices=_VALID_TAMPERS,
        default="none",
        help="Optional tamper mode for live verification",
    )
    p_pot.add_argument("--json", action="store_true", help="Emit JSON output")

    sub.add_parser("mcp", help="Run zero-dependency stdio MCP 2025-06-18 server")
    sub.add_parser("mcp-config", help="Print copy-pasteable MCP client configuration JSON")

    p_vert = sub.add_parser("vertical", help="Run or verify auditable Ed25519 decision verticals")
    p_vert.add_argument(
        "domain",
        choices=("portfolio", "placement", "scheduling"),
        help="Decision vertical domain",
    )
    vg = p_vert.add_mutually_exclusive_group(required=True)
    vg.add_argument("--input", help="JSON payload (or receipt with --verify) path or '-'")
    vg.add_argument("--csv", help="CSV input path (or raw CSV text) for portfolio/placement/scheduling")
    p_vert.add_argument("--target-k", type=int, default=None, help="Target cardinality for --csv mode")
    p_vert.add_argument("--max-per-sector", type=int, default=None, help="Max assets per sector (portfolio --csv)")
    p_vert.add_argument("--verify", action="store_true", help="Verify an existing receipt JSON instead of solving")
    p_vert.add_argument("--sign-seed-hex", default=None, help="Optional 64-hex-char Ed25519 seed to sign receipt")
    p_vert.add_argument("--decomp", action="store_true", help="Force decomposition/LNS solver")
    p_vert.add_argument("--block-size", type=int, default=20, help="Decomposition block size")
    p_vert.add_argument("--max-sweeps", type=int, default=6, help="Decomposition max sweeps")
    p_vert.add_argument("--max-nodes", type=int, default=50_000_000, help="Max BnB nodes")
    p_vert.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        if args.command == "info":
            data = get_info()
            lines = [
                f"xl-mind {data['version']} (python {data['python']}, {data['machine']})",
                f"runtime_dir: {data['runtime_dir']}",
                f"cache_dir:   {data['cache_dir']}",
                f"cc:          {data['cc'] or 'missing'}",
                f"node:        {data['node'] or 'missing'}",
                f"wasm:        {data['wasm_toolchain']['available']} ({data['wasm_toolchain']['detail']})",
                f"xpv4_abi:    {data['xpv4_abi']}",
                "headers:     "
                + ", ".join(f"{k}={'ok' if v else 'absent'}" for k, v in data["headers"].items()),
            ]
            _emit(data, args.json, lines)
            return 0

        if args.command == "doctor":
            data = run_doctor()
            lines = [f"xl-mind doctor: {'OK' if data['ok'] else 'FAIL'} ({data['elapsed_ms']:.1f} ms)"]
            for chk in data["checks"]:
                tag = "PASS" if (chk["ok"] and chk["status"] == "ok") else chk["status"].upper()
                lines.append(f"  [{tag:6s}] {chk['name']}: {chk['detail']} ({chk['elapsed_ms']:.1f} ms)")
            lines.append(
                f"  wasm_toolchain: {data['wasm_toolchain']['available']} ({data['wasm_toolchain']['detail']})"
            )
            _emit(data, args.json, lines)
            return 0 if data["ok"] else 1

        if args.command == "qubo":
            payload = _read_json_input(args.input)
            if not isinstance(payload, dict):
                raise ValueError("QUBO input JSON must be an object with {h, J} or {Q}")
            if "h" in payload and ("J" in payload or "j" in payload or "j_mat" in payload):
                j_obj = payload.get("J", payload.get("j", payload.get("j_mat")))
                data = solve_qubo(
                    payload["h"],
                    j_obj,
                    max_nodes=args.max_nodes,
                    decomp=args.decomp,
                    block_size=args.block_size,
                    max_sweeps=args.max_sweeps,
                )
            elif "Q" in payload or "q" in payload:
                q_obj = payload.get("Q", payload.get("q"))
                data = _solve_qubo_matrix(
                    q_obj,
                    max_nodes=args.max_nodes,
                    decomp=args.decomp,
                    block_size=args.block_size,
                    max_sweeps=args.max_sweeps,
                )
            else:
                raise ValueError("QUBO input JSON must contain keys {h, J} or {Q}")
            lines = [
                f"solver={data['solver']} n={data['n']} certified={data['certified']}",
                f"best_mask={data['best_mask']} best_energy={data['best_energy']:.12g} best_qubo={data['best_qubo']:.12g}",
                f"nodes={data['nodes_visited']} pruned={data['states_pruned']} elapsed_ms={data['elapsed_ms']:.3f}",
            ]
            _emit(data, args.json, lines)
            return 0

        if args.command == "tans":
            if args.compress is not None:
                if not args.output:
                    raise ValueError("--output / -o is required with --compress")
                in_path = Path(args.compress)
                if not in_path.is_file():
                    raise FileNotFoundError(f"Input file not found: {in_path}")
                raw = in_path.read_bytes()
                comp = tans11_compress(raw)
                out_path = Path(args.output)
                out_path.write_bytes(comp)
                ratio = (len(comp) / len(raw)) if len(raw) > 0 else 0.0
                data = {
                    "op": "compress",
                    "input": str(in_path),
                    "output": str(out_path),
                    "in_bytes": len(raw),
                    "out_bytes": len(comp),
                    "ratio": ratio,
                }
                _emit(data, args.json, [f"compressed {len(raw)}B -> {len(comp)}B (ratio={ratio:.4f})"])
                return 0

            if args.decompress is not None:
                if not args.output:
                    raise ValueError("--output / -o is required with --decompress")
                in_path = Path(args.decompress)
                if not in_path.is_file():
                    raise FileNotFoundError(f"Input file not found: {in_path}")
                blob = in_path.read_bytes()
                raw = tans11_decompress(blob)
                out_path = Path(args.output)
                out_path.write_bytes(raw)
                data = {
                    "op": "decompress",
                    "input": str(in_path),
                    "output": str(out_path),
                    "in_bytes": len(blob),
                    "out_bytes": len(raw),
                }
                _emit(data, args.json, [f"decompressed {len(blob)}B -> {len(raw)}B"])
                return 0

            payload = _read_json_input(args.check_trace)
            if isinstance(payload, dict) and "trace" in payload:
                items = payload["trace"]
            elif isinstance(payload, list):
                items = payload
            else:
                raise ValueError("Trace JSON must be a list of frames or {'trace': [...]}")
            if not isinstance(items, list):
                raise ValueError("Trace field must be a list")
            frames = [_decode_trace_item(item, i) for i, item in enumerate(items)]
            data = tans11_cycle_score(frames, threshold=args.threshold)
            lines = [
                f"steps={data['n_steps']} dim={data['dim']} best_lag={data['best_lag']} "
                f"best_ratio={data['best_ratio']:.4f} threshold={data['threshold']:.4f} "
                f"is_cycle={data['is_cycle']}",
            ]
            _emit(data, args.json, lines)
            return 0

        if args.command == "lie":
            data = lie_so3_rollout(
                dim=args.dim,
                steps=args.steps,
                scale=args.scale,
                backtrack=not args.no_backtrack,
            )
            bt_str = f"{data['backtrack_l2']:.3e}" if data["backtrack_l2"] is not None else "skipped"
            lines = [
                f"dim={data['dim']} steps={data['steps']} scale={data['scale']}",
                f"norm_drift={data['norm_drift']:.3e} backtrack_l2={bt_str} ns_per_step={data['ns_per_step']:.1f}",
            ]
            _emit(data, args.json, lines)
            return 0

        if args.command == "se3":
            if args.receipt or args.sign_seed_hex is not None:
                from xlc_core.verticals import plan_se3_receipt

                data = plan_se3_receipt(
                    scenario=args.scenario,
                    horizon=args.horizon,
                    switch_penalty=args.switch_penalty,
                    max_nodes=args.max_nodes,
                    latent_dim=args.latent_dim,
                    sign_seed_hex=args.sign_seed_hex,
                )
                audit = data["audit"]
                lines = [
                    f"schema={data['schema']} scenario={data['scenario']} horizon={data['horizon']} "
                    f"latent_dim={data['latent_dim']} certified={audit['certified']}",
                    f"best_mask={audit['best_mask']} best_obj={audit['best_obj']:.12g} "
                    f"greedy_obj={audit['greedy_obj']:.12g}",
                    f"max_ortho_err={audit['max_ortho_err']:.3e} latent_norm_drift={audit['latent_norm_drift']:.3e} "
                    f"goal_geodesic_dist={audit['goal_geodesic_dist']:.6g}",
                    f"receipt_sha256={data['receipt_sha256']}",
                ]
                if "signature" in data:
                    lines.append(
                        f"signature={data['signature']['alg']}:{data['signature']['public_key_hex'][:16]}..."
                    )
                _emit(data, args.json, lines)
                return 0
            data = plan_se3_contacts(
                scenario=args.scenario,
                horizon=args.horizon,
                switch_penalty=args.switch_penalty,
                max_nodes=args.max_nodes,
                latent_dim=args.latent_dim,
            )
            lines = [
                f"solver={data['solver']} scenario={data['scenario']} horizon={data['horizon']} "
                f"latent_dim={data['latent_dim']} certified={data['certified']}",
                f"best_mask={data['best_mask']} best_obj={data['best_obj']:.12g} "
                f"best_qubo={data['best_qubo']:.12g} const_offset={data['const_offset']:.12g}",
                f"max_ortho_err={data['max_ortho_err']:.3e} latent_norm_drift={data['latent_norm_drift']:.3e} "
                f"goal_geodesic={data['goal_geodesic']:.6g}",
                f"nodes={data['nodes_visited']} pruned={data['states_pruned']} elapsed_ms={data['elapsed_ms']:.3f}",
            ]
            _emit(data, args.json, lines)
            return 0

        if args.command == "pot":
            data = pot_verify_wasm(wasm_path=args.wasm, tamper=args.tamper)
            lines = [
                f"wasm={data['wasm_path']} bytes={data['bytes']} mode={data['mode']}",
                f"zero_imports={data['zero_imports']} has_simd128={data['has_simd128']} "
                f"tamper={data['tamper']} verified={data['verified']} ok={data['ok']}",
            ]
            _emit(data, args.json, lines)
            return 0 if data["ok"] else 1

        if args.command == "mcp":
            from xlc_core.mcp_mind import main as mcp_main

            return int(mcp_main([]))

        if args.command == "mcp-config":
            from xlc_core.mcp_mind import print_client_config

            print(print_client_config())
            return 0

        if args.command == "vertical":
            from xlc_core.verticals import optimize_vertical, verify_receipt

            if args.csv is not None:
                if args.verify:
                    raise ValueError("--verify requires --input <receipt.json>, not --csv")
                from xlc_core.csv_vertical import optimize_csv_vertical

                data = optimize_csv_vertical(
                    args.domain,
                    args.csv,
                    target_k=args.target_k,
                    max_per_sector=args.max_per_sector,
                    max_nodes=args.max_nodes,
                    decomp=args.decomp if args.decomp else None,
                    block_size=args.block_size,
                    max_sweeps=args.max_sweeps,
                    sign_seed_hex=args.sign_seed_hex,
                )
            else:
                payload = _read_json_input(args.input)
                if not isinstance(payload, dict):
                    raise ValueError("vertical input JSON must be an object")
                if args.verify:
                    data = verify_receipt(payload)
                    lines = [
                        f"schema={data['schema']} ok={data['ok']} digest_ok={data['digest_ok']} "
                        f"signature_ok={data['signature_ok']}",
                    ]
                    if data.get("errors"):
                        lines.append("errors: " + "; ".join(data["errors"]))
                    _emit(data, args.json, lines)
                    return 0 if data["ok"] else 1
                data = optimize_vertical(
                    args.domain,
                    payload,
                    max_nodes=args.max_nodes,
                    decomp=args.decomp if args.decomp else None,
                    block_size=args.block_size,
                    max_sweeps=args.max_sweeps,
                    sign_seed_hex=args.sign_seed_hex,
                )
            audit = data["audit"]
            lines = [
                f"domain={data['domain']} certified={data['certified']} feasible={audit['feasible']} "
                f"net_objective={audit['net_objective']:.6g}",
                f"selected_ids={data['decision']['selected_ids']}",
                f"decision_sha256={data['decision_sha256']}",
            ]
            _emit(data, args.json, lines)
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"xl-mind error: {exc}", file=sys.stderr)
        return 1
