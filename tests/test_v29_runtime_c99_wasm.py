# SPDX-License-Identifier: MIT
"""Tests for v2.9 freestanding ISO C99 headers & WASM32 SIMD128 Freivalds suite:
  - runtime/xl_gf2.h         (IM029)
  - runtime/xl_assignment.h  (IN023)
  - runtime/xl_siphash.h     (IN017)
  - runtime/xl_se2_pga.h     (IM036, IN035, IN037)
  - docs/assets/xeno_freivalds.wasm + tools/build_freivalds_wasm.py (IM020)
  - tools/build_all_wasm.py  (M025)
"""
from __future__ import annotations

import ctypes
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "runtime"
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
BUILD_FREIVALDS_WASM = REPO_ROOT / "tools" / "build_freivalds_wasm.py"
BUILD_ALL_WASM = REPO_ROOT / "tools" / "build_all_wasm.py"
FREIVALDS_WASM = DOCS_ASSETS / "xeno_freivalds.wasm"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core.wasm import verify_wasm_zero_imports  # noqa: E402

FREIVALDS_MAX_BYTES = 16384
FREIVALDS_EXPORTS = (
    "memory",
    "xl_freivalds_wasm_reset",
    "xl_freivalds_wasm_alloc",
    "xl_freivalds_wasm_verify_mm_f32",
    "xl_freivalds_wasm_verify_mm_u64",
    "xl_freivalds_wasm_hash_f32",
)

ALL_WASM_MODULES = (
    ("xeno_qubo_bnb.wasm", 32768),
    ("xeno_se3_planner.wasm", 32768),
    ("xeno_tans11.wasm", 32768),
    ("xeno_lie_so3.wasm", 32768),
    ("xeno_freivalds.wasm", FREIVALDS_MAX_BYTES),
)

MACRO_HYGIENE_FLAGS = (
    "-DA=1", "-DB=1", "-DC=1", "-DD=1",
    "-DK=1", "-DQ=1", "-DU=1", "-DW=1",
)

# Official Aumasson-Bernstein SipHash-2-4 test vectors (key = 00..0f, msg = 00..len-1, little-endian u64)
SIPHASH24_VECTORS = (
    0x726fdb47dd0e0e31, 0x74f839c593dc67fd, 0x0d6c8009d9a94f5a, 0x85676696d7fb7e2d,
    0xcf2794e0277187b7, 0x18765564cd99a68d, 0xcbc9466e58fee3ce, 0xab0200f58b01d137,
    0x93f5f5799a932462, 0x9e0082df0ba9e4b0, 0x7a5dbbc594ddb9f3, 0xf4b32f46226bada7,
    0x751e8fbc860ee5fb, 0x14ea5627c0843d90, 0xf723ca908e7af2ee, 0xa129ca6149be45e5,
    0x3f2acc7f57c29bdb, 0x699ae9f52cbe4794, 0x4bc1b3f0968dd39c, 0xbb6dc91da77961bd,
    0xbed65cf21aa2ee98, 0xd0f2cbb02e3b67c7, 0x93536795e3a33e88, 0xa80c038ccd5ccec8,
    0xb8ad50c6f649af94, 0xbce192de8a85b8ea, 0x17d835b85bbb15f3, 0x2f2e6163076bcfad,
    0xde4daaaca71dc9a5, 0xa6a2506687956571, 0xad87a3535c49ef28, 0x32d892fad841c342,
    0x7127512f72f27cce, 0xa7f32346f95978e3, 0x12e0b01abb051238, 0x15e034d40fa197ae,
    0x314dffbe0815a3b4, 0x027990f029623981, 0xcadcd4e59ef40c4d, 0x9abfd8766a33735c,
    0x0e3ea96b5304a7d0, 0xad0c42d6fc585992, 0x187306c89bc215a9, 0xd4a60abcf3792b95,
    0xf935451de4f21df2, 0xa9538f0419755787, 0xdb9acddff56ca510, 0xd06c98cd5c0975eb,
    0xe612a3cb9ecba951, 0xc766e62cfcadaf96, 0xee64435a9752fe72, 0xa192d576b245165a,
    0x0a8787bf8ecb74b2, 0x81b3e73d20b49b6f, 0x7fa8220ba3b2ecea, 0x245731c13ca42499,
    0xb78dbfaf3a8d83bd, 0xea1ad565322a1a0b, 0x60e61c23a3795013, 0x6606d7e446282b93,
    0x6ca4ecb15c5f91e1, 0x9f626da15c9625f3, 0xe51b38608ef25f57, 0x958a324ceb064572,
)


def _find_cc() -> str:
    for cand in ("gcc", "clang", "cc"):
        path = shutil.which(cand)
        if path:
            return path
    pytest.skip("No C99 compiler found on PATH")
    raise AssertionError("unreachable")


def _find_cxx() -> str | None:
    for cand in ("g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def _require_wasm_toolchain() -> None:
    clang = next((shutil.which(c) for c in ("clang", "clang-18", "clang-19", "clang-17", "clang-20") if shutil.which(c)), None)
    wasm_ld = next((shutil.which(c) for c in ("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20", "wasm-ld-21", "wasm-ld-22") if shutil.which(c)), None)
    if not clang or not wasm_ld:
        if os.environ.get("XL_REQUIRE_WASM") == "1":
            pytest.fail(f"XL_REQUIRE_WASM=1 but toolchain missing: clang={clang}, wasm-ld={wasm_ld}")
        pytest.skip("clang/wasm-ld not available")


def _require_node() -> str:
    node = shutil.which("node")
    if not node:
        if os.environ.get("XL_REQUIRE_WASM") == "1":
            pytest.fail("XL_REQUIRE_WASM=1 but node not found on PATH")
        pytest.skip("node not found on PATH")
    return node


WRAPPER_C = r"""
#include "xl_gf2.h"
#include "xl_assignment.h"
#include "xl_siphash.h"
#include "xl_se2_pga.h"
#include "xl_se3_planner.h"

#include <stddef.h>
#include <stdint.h>

static uint64_t g_alloc_calls = 0ULL;

void *__real_malloc(size_t n);
void *__real_calloc(size_t cnt, size_t sz);
void *__real_realloc(void *ptr, size_t n);
void __real_free(void *ptr);

void *__wrap_malloc(size_t n) { (void)n; ++g_alloc_calls; return NULL; }
void *__wrap_calloc(size_t cnt, size_t sz) { (void)cnt; (void)sz; ++g_alloc_calls; return NULL; }
void *__wrap_realloc(void *ptr, size_t n) { (void)ptr; (void)n; ++g_alloc_calls; return NULL; }
void __wrap_free(void *ptr) { (void)ptr; ++g_alloc_calls; }

uint64_t test_alloc_calls(void) { return g_alloc_calls; }
void test_reset_alloc_calls(void) { g_alloc_calls = 0ULL; }

int api_gf2_solve(const uint64_t *rows, const uint64_t *rhs, uint32_t nr, uint32_t nc, xl_gf2_result_t *out) {
    return xl_gf2_solve_u64(rows, rhs, nr, nc, out);
}

size_t api_assign_scratch(uint32_t nr, uint32_t nc) {
    return xl_assignment_scratch_bytes(nr, nc);
}

int api_assign_solve(const double *costs, uint32_t nr, uint32_t nc, int32_t *assign, double *total, void *scr, size_t scr_b) {
    return xl_assignment_solve_f64(costs, nr, nc, assign, total, scr, scr_b);
}

uint64_t api_siphash24(const uint8_t *msg, size_t len, const uint8_t key[16]) {
    return xl_siphash24(msg, len, key);
}

int api_su2_integrate(const double q_in[4], const double omega[3], double dt, double q_out[4]) {
    return xl_su2_integrate_f64(q_in, omega, dt, q_out);
}

int api_su2_to_rot3(const double q[4], double rot[9]) {
    return xl_su2_to_rot3_f64(q, rot);
}

int api_dq_from_rt(const double q[4], const double t[3], xl_dq_t *out) {
    return xl_dq_from_rt_f64(q, t, out);
}

int api_dq_to_rt(const xl_dq_t *dq, double q[4], double t[3]) {
    return xl_dq_to_rt_f64(dq, q, t);
}

int api_dq_sclerp(const xl_dq_t *qa, const xl_dq_t *qb, double frac, xl_dq_t *out) {
    return xl_dq_sclerp_f64(qa, qb, frac, out);
}

int api_se2_exp(const xl_se2_twist_t *xi, xl_se2_pose_t *out) {
    return xl_se2_exp_f64(xi, out);
}

int api_se2_log(const xl_se2_pose_t *pose, xl_se2_twist_t *out) {
    return xl_se2_log_f64(pose, out);
}

int api_se2_compose(const xl_se2_pose_t *lhs, const xl_se2_pose_t *rhs, xl_se2_pose_t *out) {
    return xl_se2_compose_f64(lhs, rhs, out);
}

int api_se3_midpoint(const xl_se3_pose_t *pa, const xl_se3_pose_t *pb, double frac, xl_se3_pose_t *out) {
    xl_se3_pose_t pa_inv;
    xl_se3_pose_t rel;
    xl_se3_twist_t xi;
    xl_se3_pose_t step;
    int rc;
    int i;
    rc = xl_se3_inverse(pa, &pa_inv);
    if (rc != 0) return rc;
    rc = xl_se3_compose(&pa_inv, pb, &rel);
    if (rc != 0) return rc;
    rc = xl_se3_log(&rel, &xi);
    if (rc != 0) return rc;
    for (i = 0; i < 3; ++i) {
        xi.omega[i] *= frac;
        xi.vel[i] *= frac;
    }
    rc = xl_se3_exp(&xi, &step);
    if (rc != 0) return rc;
    return xl_se3_compose(pa, &step, out);
}
"""


class Gf2Result(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_uint32),
        ("nullity", ctypes.c_uint32),
        ("particular", ctypes.c_uint64),
        ("nullspace", ctypes.c_uint64 * 64),
    ]


class DualQuat(ctypes.Structure):
    _fields_ = [
        ("real_q", ctypes.c_double * 4),
        ("dual_q", ctypes.c_double * 4),
    ]


class Se2Pose(ctypes.Structure):
    _fields_ = [
        ("tx", ctypes.c_double),
        ("ty", ctypes.c_double),
        ("theta", ctypes.c_double),
    ]


class Se2Twist(ctypes.Structure):
    _fields_ = [
        ("vx", ctypes.c_double),
        ("vy", ctypes.c_double),
        ("omega", ctypes.c_double),
    ]


class Se3Pose(ctypes.Structure):
    _fields_ = [
        ("rot", ctypes.c_double * 9),
        ("trans", ctypes.c_double * 3),
    ]


@pytest.fixture(scope="module")
def native_lib() -> ctypes.CDLL:
    cc = _find_cc()
    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_v29_c99_"))
    c_path = tmp_dir / "wrap.c"
    so_path = tmp_dir / "libv29.so"
    c_path.write_text(WRAPPER_C, encoding="utf-8")

    cmd = [
        cc,
        "-std=c99",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        *MACRO_HYGIENE_FLAGS,
        f"-I{RUNTIME_DIR}",
        str(c_path),
        "-Wl,--wrap=malloc",
        "-Wl,--wrap=calloc",
        "-Wl,--wrap=realloc",
        "-Wl,--wrap=free",
        "-lm",
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C99 build failed:\n{res.stderr}"

    # Also verify C++ extern "C" compatibility.
    cxx = _find_cxx()
    if cxx:
        cpp_path = tmp_dir / "check.cpp"
        cpp_path.write_text(
            '#include "xl_gf2.h"\n'
            '#include "xl_assignment.h"\n'
            '#include "xl_siphash.h"\n'
            '#include "xl_se2_pga.h"\n'
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        cpp_res = subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *MACRO_HYGIENE_FLAGS,
             f"-I{RUNTIME_DIR}", "-fsyntax-only", str(cpp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert cpp_res.returncode == 0, f"C++ compat check failed:\n{cpp_res.stderr}"

    lib = ctypes.CDLL(str(so_path))
    lib.test_alloc_calls.restype = ctypes.c_uint64
    lib.test_reset_alloc_calls.restype = None

    lib.api_gf2_solve.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(Gf2Result),
    ]
    lib.api_gf2_solve.restype = ctypes.c_int

    lib.api_assign_scratch.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.api_assign_scratch.restype = ctypes.c_size_t

    lib.api_assign_solve.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.api_assign_solve.restype = ctypes.c_int

    lib.api_siphash24.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.api_siphash24.restype = ctypes.c_uint64

    lib.api_su2_integrate.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.api_su2_integrate.restype = ctypes.c_int

    lib.api_su2_to_rot3.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.api_su2_to_rot3.restype = ctypes.c_int

    lib.api_dq_from_rt.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(DualQuat),
    ]
    lib.api_dq_from_rt.restype = ctypes.c_int

    lib.api_dq_to_rt.argtypes = [
        ctypes.POINTER(DualQuat),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.api_dq_to_rt.restype = ctypes.c_int

    lib.api_dq_sclerp.argtypes = [
        ctypes.POINTER(DualQuat),
        ctypes.POINTER(DualQuat),
        ctypes.c_double,
        ctypes.POINTER(DualQuat),
    ]
    lib.api_dq_sclerp.restype = ctypes.c_int

    lib.api_se2_exp.argtypes = [ctypes.POINTER(Se2Twist), ctypes.POINTER(Se2Pose)]
    lib.api_se2_exp.restype = ctypes.c_int

    lib.api_se2_log.argtypes = [ctypes.POINTER(Se2Pose), ctypes.POINTER(Se2Twist)]
    lib.api_se2_log.restype = ctypes.c_int

    lib.api_se2_compose.argtypes = [
        ctypes.POINTER(Se2Pose),
        ctypes.POINTER(Se2Pose),
        ctypes.POINTER(Se2Pose),
    ]
    lib.api_se2_compose.restype = ctypes.c_int

    lib.api_se3_midpoint.argtypes = [
        ctypes.POINTER(Se3Pose),
        ctypes.POINTER(Se3Pose),
        ctypes.c_double,
        ctypes.POINTER(Se3Pose),
    ]
    lib.api_se3_midpoint.restype = ctypes.c_int

    return lib


def test_siphash24_all_64_official_vectors(native_lib: ctypes.CDLL) -> None:
    native_lib.test_reset_alloc_calls()
    key = bytes(range(16))
    for length, expected in enumerate(SIPHASH24_VECTORS):
        msg = bytes(range(length))
        got = native_lib.api_siphash24(msg if length else None, length, key)
        assert got == expected, f"SipHash-2-4 mismatch at len={length}: {got:#018x} != {expected:#018x}"

    # Null key safety
    assert native_lib.api_siphash24(b"abc", 3, None) == 0
    assert native_lib.test_alloc_calls() == 0


def _gf2_matvec(rows: list[int], x: int) -> list[int]:
    return [((r & x).bit_count() & 1) for r in rows]


def _gf2_rank(vecs: list[int]) -> int:
    basis: list[int] = []
    for v in vecs:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    return len(basis)


def test_gf2_solve_u64_exact_and_unsat(native_lib: ctypes.CDLL) -> None:
    native_lib.test_reset_alloc_calls()
    rng = random.Random(202701)

    # 1. Underdetermined random systems verifying rank, nullity, particular, and nullspace basis.
    for nr, nc in ((4, 6), (8, 12), (24, 32), (48, 64)):
        rows = [rng.getrandbits(nc) for _ in range(nr)]
        x_true = rng.getrandbits(nc)
        rhs = _gf2_matvec(rows, x_true)
        c_rows = (ctypes.c_uint64 * nr)(*rows)
        c_rhs = (ctypes.c_uint64 * nr)(*rhs)
        res = Gf2Result()
        rc = native_lib.api_gf2_solve(c_rows, c_rhs, nr, nc, ctypes.byref(res))
        assert rc == 0
        assert res.rank + res.nullity == nc
        assert _gf2_matvec(rows, res.particular) == rhs
        basis = [int(res.nullspace[i]) for i in range(res.nullity)]
        assert _gf2_rank(basis) == res.nullity
        for bv in basis:
            assert all(bit == 0 for bit in _gf2_matvec(rows, bv))

    # 2. Full-rank 64x64 permutation matrix.
    perm = list(range(64))
    rng.shuffle(perm)
    rows64 = [1 << perm[i] for i in range(64)]
    x_true64 = rng.getrandbits(64)
    rhs64 = _gf2_matvec(rows64, x_true64)
    c_rows64 = (ctypes.c_uint64 * 64)(*rows64)
    c_rhs64 = (ctypes.c_uint64 * 64)(*rhs64)
    res64 = Gf2Result()
    assert native_lib.api_gf2_solve(c_rows64, c_rhs64, 64, 64, ctypes.byref(res64)) == 0
    assert res64.rank == 64 and res64.nullity == 0
    assert res64.particular == x_true64

    # 3. Homogeneous system (rhs == NULL).
    c_hom = (ctypes.c_uint64 * 2)(0b1011, 0b0110)
    res_hom = Gf2Result()
    assert native_lib.api_gf2_solve(c_hom, None, 2, 4, ctypes.byref(res_hom)) == 0
    assert res_hom.rank == 2 and res_hom.nullity == 2 and res_hom.particular == 0
    for i in range(res_hom.nullity):
        assert _gf2_matvec([0b1011, 0b0110], int(res_hom.nullspace[i])) == [0, 0]

    # 4. Inconsistent (UNSAT == -1).
    c_unsat = (ctypes.c_uint64 * 3)(0b101, 0b011, 0b110)
    c_rhs_bad = (ctypes.c_uint64 * 3)(1, 0, 0)
    res_bad = Gf2Result()
    assert native_lib.api_gf2_solve(c_unsat, c_rhs_bad, 3, 3, ctypes.byref(res_bad)) == -1
    assert res_bad.rank == 2 and res_bad.nullity == 1

    # 5. Edge cases: n_cols=0, invalid n_cols=65.
    c_z = (ctypes.c_uint64 * 1)(1)
    assert native_lib.api_gf2_solve(c_z, c_z, 1, 0, ctypes.byref(res_bad)) == -1
    assert native_lib.api_gf2_solve(c_z, None, 1, 0, ctypes.byref(res_bad)) == 0
    assert native_lib.api_gf2_solve(c_z, None, 1, 65, ctypes.byref(res_bad)) == -2
    assert native_lib.test_alloc_calls() == 0


def _bruteforce_assignment(costs: list[list[float]]) -> float:
    nr = len(costs)
    nc = len(costs[0])
    if nr <= nc:
        return min(
            sum(costs[r][perm[r]] for r in range(nr))
            for perm in itertools.permutations(range(nc), nr)
        )
    return min(
        sum(costs[perm[c]][c] for c in range(nc))
        for perm in itertools.permutations(range(nr), nc)
    )


def test_assignment_solve_f64_exact_and_large(native_lib: ctypes.CDLL) -> None:
    native_lib.test_reset_alloc_calls()
    rng = random.Random(202702)

    # Brute-force check on square & rectangular shapes with negative costs & unaligned scratch.
    for nr, nc in ((1, 1), (4, 4), (6, 6), (3, 6), (6, 3), (4, 7), (7, 4)):
        mat = [[rng.uniform(-50.0, 50.0) for _ in range(nc)] for _ in range(nr)]
        flat = [v for row in mat for v in row]
        c_costs = (ctypes.c_double * len(flat))(*flat)
        c_assign = (ctypes.c_int32 * nr)()
        total = ctypes.c_double(0.0)
        need = native_lib.api_assign_scratch(nr, nc)
        assert need > 0
        # Deliberately pass +1 byte misaligned scratch buffer.
        raw = ctypes.create_string_buffer(need + 1)
        scr_ptr = ctypes.cast(ctypes.byref(raw, 1), ctypes.c_void_p)
        rc = native_lib.api_assign_solve(c_costs, nr, nc, c_assign, ctypes.byref(total), scr_ptr, need)
        assert rc == 0

        assigned = list(c_assign)
        used_cols = [c for c in assigned if c >= 0]
        assert len(used_cols) == min(nr, nc)
        assert len(set(used_cols)) == len(used_cols)
        assert all(0 <= c < nc for c in used_cols)
        recomp = sum(mat[r][c] for r, c in enumerate(assigned) if c >= 0)
        assert abs(total.value - recomp) < 1e-11
        exact = _bruteforce_assignment(mat)
        assert abs(total.value - exact) < 1e-9, f"({nr}x{nc}) got {total.value} != {exact}"

    # Max size 256x256 with planted optimal permutation.
    n = 256
    perm = list(range(n))
    rng.shuffle(perm)
    flat256 = [rng.uniform(10.0, 20.0) for _ in range(n * n)]
    expected_cost = 0.0
    for r in range(n):
        val = rng.uniform(-5.0, 0.0)
        flat256[r * n + perm[r]] = val
        expected_cost += val
    c_costs256 = (ctypes.c_double * (n * n))(*flat256)
    c_assign256 = (ctypes.c_int32 * n)()
    total256 = ctypes.c_double(0.0)
    need256 = native_lib.api_assign_scratch(n, n)
    raw256 = ctypes.create_string_buffer(need256)
    rc256 = native_lib.api_assign_solve(c_costs256, n, n, c_assign256, ctypes.byref(total256), raw256, need256)
    assert rc256 == 0
    assert list(c_assign256) == perm
    assert abs(total256.value - expected_cost) < 1e-10

    # Invalid inputs.
    assert native_lib.api_assign_scratch(0, 4) == 0
    assert native_lib.api_assign_scratch(257, 4) == 0
    bad_costs = (ctypes.c_double * 1)(float("nan"))
    bad_assign = (ctypes.c_int32 * 1)()
    bad_scr = ctypes.create_string_buffer(native_lib.api_assign_scratch(1, 1))
    assert native_lib.api_assign_solve(bad_costs, 1, 1, bad_assign, None, bad_scr, len(bad_scr)) == -1
    assert native_lib.api_assign_solve(c_costs256, n, n, c_assign256, None, raw256, need256 - 1) == -1
    assert native_lib.test_alloc_calls() == 0


def _quat_norm(q: list[float]) -> float:
    return math.sqrt(sum(x * x for x in q))


def test_su2_dq_sclerp_and_se2(native_lib: ctypes.CDLL) -> None:
    native_lib.test_reset_alloc_calls()
    rng = random.Random(202703)

    # 1. SU(2) integration over 10,000 steps: |norm - 1| < 1e-14, aliasing safe.
    q_buf = (ctypes.c_double * 4)(1.0, 0.0, 0.0, 0.0)
    max_norm_err = 0.0
    for step in range(10000):
        w = (ctypes.c_double * 3)(
            math.sin(step * 0.013) * 1.7,
            math.cos(step * 0.019) * 1.3,
            math.sin(step * 0.007) * 0.9,
        )
        assert native_lib.api_su2_integrate(q_buf, w, 0.005, q_buf) == 0
        max_norm_err = max(max_norm_err, abs(_quat_norm(list(q_buf)) - 1.0))
    assert max_norm_err < 1e-14, f"SU(2) norm drift {max_norm_err}"

    # Verify rot3 is proper orthogonal (R^T R = I, det = +1).
    rot = (ctypes.c_double * 9)()
    assert native_lib.api_su2_to_rot3(q_buf, rot) == 0
    rm = list(rot)
    for r in range(3):
        for c in range(3):
            dot = sum(rm[k * 3 + r] * rm[k * 3 + c] for k in range(3))
            assert abs(dot - (1.0 if r == c else 0.0)) < 1e-13
    det = (
        rm[0] * (rm[4] * rm[8] - rm[5] * rm[7])
        - rm[1] * (rm[3] * rm[8] - rm[5] * rm[6])
        + rm[2] * (rm[3] * rm[7] - rm[4] * rm[6])
    )
    assert abs(det - 1.0) < 1e-13

    # 2. Dual-quaternion ScLERP vs exact SE(3) midpoint (< 1e-13).
    cases = []
    for _ in range(30):
        qa = [rng.gauss(0.0, 1.0) for _ in range(4)]
        qb = [rng.gauss(0.0, 1.0) for _ in range(4)]
        na, nb = _quat_norm(qa), _quat_norm(qb)
        qa = [x / na for x in qa]
        qb = [x / nb for x in qb]
        if rng.random() < 0.5:
            qb = [-x for x in qb]  # Force antipodal hemisphere checks
        ta = [rng.uniform(-5.0, 5.0) for _ in range(3)]
        tb = [rng.uniform(-5.0, 5.0) for _ in range(3)]
        cases.append((qa, ta, qb, tb))
    # Pure translation & tiny rotation edge cases
    cases.append(([1.0, 0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [1.0, 0.0, 0.0, 0.0], [-4.0, 5.0, 1.0]))
    eps = 1e-9
    cases.append(([1.0, 0.0, 0.0, 0.0], [0.5, 0.2, -0.3], [math.cos(eps), math.sin(eps), 0.0, 0.0], [1.5, -1.2, 2.3]))

    for qa, ta, qb, tb in cases:
        dqa, dqb, dq_mid = DualQuat(), DualQuat(), DualQuat()
        cqa = (ctypes.c_double * 4)(*qa)
        cqb = (ctypes.c_double * 4)(*qb)
        cta = (ctypes.c_double * 3)(*ta)
        ctb = (ctypes.c_double * 3)(*tb)
        assert native_lib.api_dq_from_rt(cqa, cta, ctypes.byref(dqa)) == 0
        assert native_lib.api_dq_from_rt(cqb, ctb, ctypes.byref(dqb)) == 0
        assert native_lib.api_dq_sclerp(ctypes.byref(dqa), ctypes.byref(dqb), 0.5, ctypes.byref(dq_mid)) == 0

        qm = (ctypes.c_double * 4)()
        tm = (ctypes.c_double * 3)()
        rm_dq = (ctypes.c_double * 9)()
        assert native_lib.api_dq_to_rt(ctypes.byref(dq_mid), qm, tm) == 0
        assert native_lib.api_su2_to_rot3(qm, rm_dq) == 0
        assert abs(_quat_norm(list(qm)) - 1.0) < 1e-14

        ra, rb = (ctypes.c_double * 9)(), (ctypes.c_double * 9)()
        assert native_lib.api_su2_to_rot3(cqa, ra) == 0
        assert native_lib.api_su2_to_rot3(cqb, rb) == 0
        pa = Se3Pose(rot=ra, trans=cta)
        pb = Se3Pose(rot=rb, trans=ctb)
        pm = Se3Pose()
        assert native_lib.api_se3_midpoint(ctypes.byref(pa), ctypes.byref(pb), 0.5, ctypes.byref(pm)) == 0

        rot_err = max(abs(rm_dq[i] - pm.rot[i]) for i in range(9))
        trans_err = max(abs(tm[i] - pm.trans[i]) for i in range(3))
        assert rot_err < 1e-13, f"ScLERP rot mismatch vs SE(3): {rot_err}"
        assert trans_err < 1e-13, f"ScLERP trans mismatch vs SE(3): {trans_err}"

    # 3. Planar SE(2) exp / log / compose roundtrip & aliasing safety.
    for w_ang in (0.0, 1e-10, -1e-9, 0.73, -1.9, math.pi - 1e-5, -math.pi + 1e-5):
        xi = Se2Twist(vx=1.25, vy=-2.5, omega=w_ang)
        pose = Se2Pose()
        xi_rt = Se2Twist()
        assert native_lib.api_se2_exp(ctypes.byref(xi), ctypes.byref(pose)) == 0
        assert native_lib.api_se2_log(ctypes.byref(pose), ctypes.byref(xi_rt)) == 0
        assert abs(xi_rt.vx - xi.vx) < 1e-12
        assert abs(xi_rt.vy - xi.vy) < 1e-12
        assert abs(xi_rt.omega - xi.omega) < 1e-13

    p1 = Se2Pose(tx=1.2, ty=-0.7, theta=0.8)
    p2 = Se2Pose(tx=-0.5, ty=2.3, theta=2.6)
    p3 = Se2Pose(tx=0.4, ty=0.9, theta=-1.4)
    p12, lhs, p23, rhs = Se2Pose(), Se2Pose(), Se2Pose(), Se2Pose()
    assert native_lib.api_se2_compose(ctypes.byref(p1), ctypes.byref(p2), ctypes.byref(p12)) == 0
    assert native_lib.api_se2_compose(ctypes.byref(p12), ctypes.byref(p3), ctypes.byref(lhs)) == 0
    assert native_lib.api_se2_compose(ctypes.byref(p2), ctypes.byref(p3), ctypes.byref(p23)) == 0
    assert native_lib.api_se2_compose(ctypes.byref(p1), ctypes.byref(p23), ctypes.byref(rhs)) == 0
    assert abs(lhs.tx - rhs.tx) < 1e-13
    assert abs(lhs.ty - rhs.ty) < 1e-13
    assert abs(math.atan2(math.sin(lhs.theta - rhs.theta), math.cos(lhs.theta - rhs.theta))) < 1e-13
    # In-place aliasing check
    p_alias = Se2Pose(tx=p1.tx, ty=p1.ty, theta=p1.theta)
    assert native_lib.api_se2_compose(ctypes.byref(p_alias), ctypes.byref(p2), ctypes.byref(p_alias)) == 0
    assert abs(p_alias.tx - p12.tx) < 1e-15 and abs(p_alias.ty - p12.ty) < 1e-15

    assert native_lib.test_alloc_calls() == 0


def test_freivalds_and_all_wasm_reproducibility() -> None:
    assert FREIVALDS_WASM.is_file(), f"Missing {FREIVALDS_WASM}"
    info = verify_wasm_zero_imports(FREIVALDS_WASM.read_bytes())
    assert info["imports"] == 0
    assert info["has_simd128"] is True
    assert info["bytes"] <= FREIVALDS_MAX_BYTES
    for exp in FREIVALDS_EXPORTS:
        assert exp in info["exports"], f"Missing export {exp}"

    for name, max_b in ALL_WASM_MODULES:
        p = DOCS_ASSETS / name
        assert p.is_file(), f"Missing {p}"
        m_info = verify_wasm_zero_imports(p.read_bytes())
        assert m_info["imports"] == 0
        assert m_info["has_simd128"] is True
        assert m_info["bytes"] <= max_b

    _require_wasm_toolchain()
    # Cross-LLVM safe same-toolchain reproducibility check (NEVER compare rebuilt bytes directly vs committed .wasm).
    with tempfile.TemporaryDirectory(prefix="xl_frv_det_") as tmp:
        out_dir = Path(tmp)
        proc_build = subprocess.run(
            [sys.executable, str(BUILD_FREIVALDS_WASM), "--out-dir", str(out_dir)],
            capture_output=True, text=True, check=False,
        )
        assert proc_build.returncode == 0, f"{proc_build.stderr}\n{proc_build.stdout}"
        proc_chk = subprocess.run(
            [sys.executable, str(BUILD_FREIVALDS_WASM), "--out-dir", str(out_dir), "--check"],
            capture_output=True, text=True, check=False,
        )
        assert proc_chk.returncode == 0, f"{proc_chk.stderr}\n{proc_chk.stdout}"
        r_info = verify_wasm_zero_imports((out_dir / "xeno_freivalds.wasm").read_bytes())
        assert r_info["imports"] == 0 and r_info["has_simd128"] is True
        assert r_info["bytes"] <= FREIVALDS_MAX_BYTES
        assert set(r_info["exports"]) == set(info["exports"])

    with tempfile.TemporaryDirectory(prefix="xl_all_det_") as tmp:
        out_dir = Path(tmp)
        proc_build = subprocess.run(
            [sys.executable, str(BUILD_ALL_WASM), "--out-dir", str(out_dir)],
            capture_output=True, text=True, check=False,
        )
        assert proc_build.returncode == 0, f"{proc_build.stderr}\n{proc_build.stdout}"
        proc_chk = subprocess.run(
            [sys.executable, str(BUILD_ALL_WASM), "--out-dir", str(out_dir), "--check"],
            capture_output=True, text=True, check=False,
        )
        assert proc_chk.returncode == 0, f"{proc_chk.stderr}\n{proc_chk.stdout}"
        for name, max_b in ALL_WASM_MODULES:
            r_info = verify_wasm_zero_imports((out_dir / name).read_bytes())
            c_info = verify_wasm_zero_imports((DOCS_ASSETS / name).read_bytes())
            assert r_info["imports"] == 0 and r_info["has_simd128"] is True
            assert r_info["bytes"] <= max_b
            assert set(r_info["exports"]) == set(c_info["exports"])


def test_freivalds_wasm_node_1ulp_tamper_detection() -> None:
    node = _require_node()
    js_script = r"""
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[1]);

function makeRng(seed) {
  let s = BigInt(seed);
  return () => {
    s = (s + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
    return z ^ (z >> 31n);
  };
}

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const memBuf = ex.memory.buffer;
  const rng = makeRng(123456789);
  const N = 64;
  const K = 32;
  const M61 = 0x1FFFFFFFFFFFFFFFn;

  // 1. Exact 64x64 f32 matmul (integers representable exactly in f32) + 1-ULP tamper
  ex.xl_freivalds_wasm_reset();
  const aPtr = ex.xl_freivalds_wasm_alloc(N * N * 4);
  const bPtr = ex.xl_freivalds_wasm_alloc(N * N * 4);
  const cPtr = ex.xl_freivalds_wasm_alloc(N * N * 4);
  const aF = new Float32Array(memBuf, aPtr, N * N);
  const bF = new Float32Array(memBuf, bPtr, N * N);
  const cF = new Float32Array(memBuf, cPtr, N * N);
  const cU = new Uint32Array(memBuf, cPtr, N * N);

  for (let i = 0; i < N * N; i++) {
    aF[i] = Number((rng() % 33n) - 16n);
    bF[i] = Number((rng() % 33n) - 16n);
  }
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let acc = 0;
      for (let t = 0; t < N; t++) acc += aF[i * N + t] * bF[t * N + j];
      cF[i * N + j] = acc;
    }
  }
  const okCleanF32 = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 42n, 0.0);
  const hashClean = ex.xl_freivalds_wasm_hash_f32(cPtr, N * N, 777n);

  // Flip exactly 1 ULP on entry (37, 53)
  const victim = 37 * N + 53;
  const origBits = cU[victim];
  cU[victim] = (origBits ^ 1) >>> 0;
  const okTamper1Ulp = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 42n, 0.0);
  const hashTamper = ex.xl_freivalds_wasm_hash_f32(cPtr, N * N, 777n);
  cU[victim] = origBits;

  // Matvec (64x64 * 64x1)
  const xPtr = ex.xl_freivalds_wasm_alloc(N * 4);
  const yPtr = ex.xl_freivalds_wasm_alloc(N * 4);
  const xF = new Float32Array(memBuf, xPtr, N);
  const yF = new Float32Array(memBuf, yPtr, N);
  for (let i = 0; i < N; i++) xF[i] = Number((rng() % 17n) - 8n);
  for (let i = 0; i < N; i++) {
    let acc = 0;
    for (let t = 0; t < N; t++) acc += aF[i * N + t] * xF[t];
    yF[i] = acc;
  }
  const okMvClean = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, xPtr, yPtr, N, N, 1, K, 99n, 0.0);
  const yU = new Uint32Array(memBuf, yPtr, N);
  yU[19] = (yU[19] ^ 1) >>> 0;
  const okMvTamper = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, xPtr, yPtr, N, N, 1, K, 99n, 0.0);

  // Approximate mode with tol > 0
  for (let i = 0; i < N * N; i++) {
    aF[i] = (Number(rng() % 1000n) - 500) / 500.0;
    bF[i] = (Number(rng() % 1000n) - 500) / 500.0;
  }
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let acc = 0;
      for (let t = 0; t < N; t++) acc += aF[i * N + t] * bF[t * N + j];
      cF[i * N + j] = acc;
    }
  }
  const okApproxClean = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 11n, 1e-3);
  cF[12 * N + 21] += 0.05;
  const okApproxTamper = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 11n, 1e-3);

  // NaN rejection
  cF[0] = NaN;
  const okNan = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 11n, 1e-3);

  // 2. Exact 64x64 u64 matmul mod (2^61 - 1) with large 60-bit values
  ex.xl_freivalds_wasm_reset();
  const auPtr = ex.xl_freivalds_wasm_alloc(N * N * 8);
  const buPtr = ex.xl_freivalds_wasm_alloc(N * N * 8);
  const cuPtr = ex.xl_freivalds_wasm_alloc(N * N * 8);
  const au = new BigUint64Array(memBuf, auPtr, N * N);
  const bu = new BigUint64Array(memBuf, buPtr, N * N);
  const cu = new BigUint64Array(memBuf, cuPtr, N * N);
  for (let i = 0; i < N * N; i++) {
    au[i] = rng() % M61;
    bu[i] = rng() % M61;
  }
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let acc = 0n;
      for (let t = 0; t < N; t++) {
        acc = (acc + (au[i * N + t] * bu[t * N + j]) % M61) % M61;
      }
      cu[i * N + j] = acc;
    }
  }
  const okU64Clean = ex.xl_freivalds_wasm_verify_mm_u64(auPtr, buPtr, cuPtr, N, N, N, K, 314n);
  cu[63 * N + 63] = (cu[63 * N + 63] + 1n) % M61;
  const okU64Tamper = ex.xl_freivalds_wasm_verify_mm_u64(auPtr, buPtr, cuPtr, N, N, N, K, 314n);

  // Invalid args
  const rcBadDim = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, 0, N, N, K, 1n, 0.0);
  const rcBadTol = ex.xl_freivalds_wasm_verify_mm_f32(aPtr, bPtr, cPtr, N, N, N, K, 1n, -1.0);
  const rcBigDim = ex.xl_freivalds_wasm_verify_mm_u64(auPtr, buPtr, cuPtr, 1025, 1, 1, 1, 1n);

  console.log(JSON.stringify({
    okCleanF32, okTamper1Ulp,
    hashChanged: hashClean !== hashTamper,
    okMvClean, okMvTamper,
    okApproxClean, okApproxTamper, okNan,
    okU64Clean, okU64Tamper,
    rcBadDim, rcBadTol, rcBigDim,
  }));
})();
"""
    proc = subprocess.run(
        [node, "-e", js_script, str(FREIVALDS_WASM)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout.strip())
    assert data["okCleanF32"] == 1
    assert data["okTamper1Ulp"] == 0
    assert data["hashChanged"] is True
    assert data["okMvClean"] == 1
    assert data["okMvTamper"] == 0
    assert data["okApproxClean"] == 1
    assert data["okApproxTamper"] == 0
    assert data["okNan"] == 0
    assert data["okU64Clean"] == 1
    assert data["okU64Tamper"] == 0
    assert data["rcBadDim"] == -1
    assert data["rcBadTol"] == -1
    assert data["rcBigDim"] == -1
