#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build freestanding 0-import WASM32 binary for runtime/xl_qubo_bnb.h.

Uses only the Python 3.10+ standard library plus `xlc_core.wasm`.
Requires `clang` (wasm32 target) and `wasm-ld` on PATH.

Fixed 48-byte result struct layout written into WASM linear memory at `out_ptr`:
  offset  0: uint64 best_mask      (little-endian)
  offset  8: float64 best_energy   (little-endian)
  offset 16: float64 best_qubo     (little-endian)
  offset 24: uint64 nodes_visited  (little-endian)
  offset 32: uint64 states_pruned  (little-endian)
  offset 40: int32 certified       (1 = proven optimal, 0 = node budget hit)
  offset 44: int32 rc              (0 = XL_QUBO_OK, -1 = XL_QUBO_EINVAL)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xlc_core.wasm import verify_wasm_zero_imports  # noqa: E402

MAX_WASM_BYTES = 20 * 1024  # 20 KiB budget
INITIAL_MEMORY_BYTES = 2 * 1024 * 1024  # 2 MiB (32 WASM pages)
REQUIRED_EXPORTS = (
    "memory",
    "xl_qubo_wasm_reset",
    "xl_qubo_wasm_alloc",
    "xl_qubo_wasm_solve_ising",
    "xl_qubo_wasm_solve_qubo",
    "xl_qubo_wasm_eval_energy",
)

SHIM_STDDEF_H = """\
#ifndef XL_SHIM_STDDEF_H
#define XL_SHIM_STDDEF_H
typedef unsigned long size_t;
typedef long ptrdiff_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
#endif
"""

SHIM_STDINT_H = """\
#ifndef XL_SHIM_STDINT_H
#define XL_SHIM_STDINT_H
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long uintptr_t;
typedef long intptr_t;
#endif
"""

SHIM_FLOAT_H = """\
#ifndef XL_SHIM_FLOAT_H
#define XL_SHIM_FLOAT_H
#ifndef DBL_MAX
#define DBL_MAX __DBL_MAX__
#endif
#ifndef DBL_EPSILON
#define DBL_EPSILON __DBL_EPSILON__
#endif
#endif
"""

SHIM_MATH_H = """\
#ifndef XL_SHIM_MATH_H
#define XL_SHIM_MATH_H
static inline double xl_shim_fabs(double x) {
    return __builtin_fabs(x);
}
static inline int xl_shim_isfinite(double x) {
    return __builtin_isfinite(x);
}
#define fabs(x) xl_shim_fabs(x)
#define isfinite(x) xl_shim_isfinite(x)
#endif
"""

WRAPPER_C = """\
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>

void *memset(void *dst, int val, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    unsigned char b = (unsigned char)val;
    for (size_t i = 0; i < n; i++) {
        p[i] = b;
    }
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

#include "xl_qubo_bnb.h"

extern unsigned char __heap_base;
static size_t g_xl_qubo_bump = 0;

static inline void xl_store_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void xl_store_u64_le(uint8_t *p, uint64_t v) {
    xl_store_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    xl_store_u32_le(p + 4, (uint32_t)(v >> 32));
}

static inline void xl_store_f64_le(uint8_t *p, double v) {
    uint64_t bits = 0ULL;
    memcpy(&bits, &v, sizeof(bits));
    xl_store_u64_le(p, bits);
}

static inline void xl_pack_result(uint8_t *out_ptr, const xl_qubo_result_t *res, int rc) {
    if (!out_ptr) {
        return;
    }
    xl_store_u64_le(out_ptr + 0, res->best_mask);
    xl_store_f64_le(out_ptr + 8, res->best_energy);
    xl_store_f64_le(out_ptr + 16, res->best_qubo);
    xl_store_u64_le(out_ptr + 24, res->nodes_visited);
    xl_store_u64_le(out_ptr + 32, res->states_pruned);
    xl_store_u32_le(out_ptr + 40, (uint32_t)res->certified);
    xl_store_u32_le(out_ptr + 44, (uint32_t)rc);
}

__attribute__((export_name("xl_qubo_wasm_reset")))
void xl_qubo_wasm_reset(void) {
    g_xl_qubo_bump = 0;
}

__attribute__((export_name("xl_qubo_wasm_alloc")))
void *xl_qubo_wasm_alloc(size_t n) {
    size_t base = ((size_t)(uintptr_t)&__heap_base + 15u) & ~(size_t)15u;
    size_t cur = (g_xl_qubo_bump + 15u) & ~(size_t)15u;
    size_t aligned = (n + 15u) & ~(size_t)15u;
    if (aligned < n) {
        return NULL;
    }
    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (base > mem_bytes || cur > mem_bytes - base || aligned > mem_bytes - base - cur) {
        return NULL;
    }
    void *ptr = (void *)(uintptr_t)(base + cur);
    g_xl_qubo_bump = cur + aligned;
    return ptr;
}

__attribute__((export_name("xl_qubo_wasm_solve_ising")))
int xl_qubo_wasm_solve_ising(const double *h,
                             const double *j_flat,
                             int nq,
                             uint64_t max_nodes,
                             uint8_t *out_ptr) {
    xl_qubo_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = xl_qubo_solve_ising(h, j_flat, nq, max_nodes, &res);
    xl_pack_result(out_ptr, &res, rc);
    return rc;
}

__attribute__((export_name("xl_qubo_wasm_solve_qubo")))
int xl_qubo_wasm_solve_qubo(const double *q_flat,
                            int nq,
                            uint64_t max_nodes,
                            uint8_t *out_ptr) {
    xl_qubo_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = xl_qubo_solve_qubo(q_flat, nq, max_nodes, &res);
    xl_pack_result(out_ptr, &res, rc);
    return rc;
}

__attribute__((export_name("xl_qubo_wasm_eval_energy")))
double xl_qubo_wasm_eval_energy(const double *h,
                                const double *j_flat,
                                int nq,
                                uint64_t orig_mask) {
    if (!h || !j_flat || nq < 1 || nq > XL_QUBO_MAX_NQ) {
        return __builtin_nan("");
    }
    double j_sym[XL_QUBO_MAX_NQ * XL_QUBO_MAX_NQ];
    memset(j_sym, 0, sizeof(j_sym));
    for (int i = 0; i < nq; i++) {
        for (int j = i + 1; j < nq; j++) {
            double j_ij = j_flat[(size_t)i * (size_t)nq + (size_t)j];
            double j_ji = j_flat[(size_t)j * (size_t)nq + (size_t)i];
            double sym = 0.5 * j_ij + 0.5 * j_ji;
            j_sym[(size_t)i * XL_QUBO_MAX_NQ + (size_t)j] = sym;
            j_sym[(size_t)j * XL_QUBO_MAX_NQ + (size_t)i] = sym;
        }
    }
    return xl_qubo_eval_orig_energy(h, j_sym, nq, orig_mask);
}
"""


def _find_tool(candidates: tuple[str, ...], label: str) -> str:
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError(f"{label} not found on PATH (tried: {', '.join(candidates)})")


def build_qubo_wasm(out_path: Path, *, max_bytes: int = MAX_WASM_BYTES) -> dict[str, object]:
    clang = _find_tool(("clang", "clang-18", "clang-19", "clang-17", "clang-20"), "clang")
    wasm_ld = _find_tool(("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20"), "wasm-ld")
    runtime_dir = REPO_ROOT / "runtime"
    header = runtime_dir / "xl_qubo_bnb.h"
    if not header.is_file():
        raise FileNotFoundError(f"Missing header: {header}")

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="xl_qubo_wasm_") as tmp:
        tmp_dir = Path(tmp)
        shim_dir = tmp_dir / "include"
        shim_dir.mkdir(parents=True, exist_ok=True)
        (shim_dir / "stddef.h").write_text(SHIM_STDDEF_H, encoding="utf-8")
        (shim_dir / "stdint.h").write_text(SHIM_STDINT_H, encoding="utf-8")
        (shim_dir / "float.h").write_text(SHIM_FLOAT_H, encoding="utf-8")
        (shim_dir / "math.h").write_text(SHIM_MATH_H, encoding="utf-8")

        wrapper_c = tmp_dir / "xl_qubo_wasm_wrapper.c"
        wrapper_o = tmp_dir / "xl_qubo_wasm_wrapper.o"
        tmp_wasm = tmp_dir / "xeno_qubo_bnb.wasm"
        wrapper_c.write_text(WRAPPER_C, encoding="utf-8")

        compile_cmd = [
            clang,
            "--target=wasm32",
            "-O3",
            "-msimd128",
            "-nostdlib",
            "-fno-builtin",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{shim_dir}",
            f"-I{runtime_dir}",
            "-c",
            str(wrapper_c),
            "-o",
            str(wrapper_o),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"clang failed ({res.returncode}):\n"
                f"cmd: {' '.join(compile_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        link_cmd = [
            wasm_ld,
            "--no-entry",
            "--export-dynamic",
            "--strip-all",
            f"--initial-memory={INITIAL_MEMORY_BYTES}",
            str(wrapper_o),
            "-o",
            str(tmp_wasm),
        ]
        res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"wasm-ld failed ({res.returncode}):\n"
                f"cmd: {' '.join(link_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        wasm_bytes = tmp_wasm.read_bytes()
        info = verify_wasm_zero_imports(wasm_bytes)
        if info["imports"] != 0:
            raise RuntimeError(f"Expected 0 WASM imports, got {info['imports']}")
        if info["bytes"] >= max_bytes:
            raise RuntimeError(
                f"WASM binary exceeds size budget: {info['bytes']} B >= {max_bytes} B"
            )
        missing = [name for name in REQUIRED_EXPORTS if name not in info["exports"]]
        if missing:
            raise RuntimeError(f"Missing required WASM exports: {missing}")

        shutil.copyfile(tmp_wasm, out_path)

    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build freestanding 0-import xeno_qubo_bnb.wasm from runtime/xl_qubo_bnb.h"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "assets" / "xeno_qubo_bnb.wasm",
        help="Output .wasm file path (default: docs/assets/xeno_qubo_bnb.wasm)",
    )
    args = parser.parse_args(argv)
    info = build_qubo_wasm(args.out)
    print(
        f"built {args.out}: {info['bytes']} bytes, "
        f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
        f"exports={info['exports']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
