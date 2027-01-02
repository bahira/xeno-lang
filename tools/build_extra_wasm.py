#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build deterministic freestanding 0-import WASM32 SIMD128 binaries for:
  - docs/assets/xeno_tans11.wasm   (from runtime/xl_tans11.h)
  - docs/assets/xeno_lie_so3.wasm  (from runtime/xl_lie_so3.h)

Uses only the Python 3.10+ standard library plus `xlc_core.wasm`.
Requires `clang` (wasm32 target) and `wasm-ld` on PATH.

Pass `--check` to rebuild both modules in a temporary directory and verify
byte-identical output against the checked-in artifacts in `docs/assets/`.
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

MAX_WASM_BYTES = 32 * 1024  # 32 KiB per module budget
INITIAL_MEMORY_BYTES = 2 * 1024 * 1024  # 2 MiB (32 WASM pages)

TANS11_EXPORTS = (
    "memory",
    "xl_tans11_wasm_reset",
    "xl_tans11_wasm_alloc",
    "xl_tans11_wasm_bound",
    "xl_tans11_wasm_decompressed_size",
    "xl_tans11_wasm_compress",
    "xl_tans11_wasm_decompress",
    "xl_tans11_wasm_scratch_bytes",
)

LIE_SO3_EXPORTS = (
    "memory",
    "xl_lie_wasm_reset",
    "xl_lie_wasm_alloc",
    "xl_lie_wasm_step_f64",
    "xl_lie_wasm_step_f32",
    "xl_lie_wasm_revnet_fwd_f64",
    "xl_lie_wasm_revnet_inv_f64",
    "xl_lie_wasm_norm_f64",
)

SHIM_STDDEF_H = """\
#ifndef XL_EXTRA_SHIM_STDDEF_H
#define XL_EXTRA_SHIM_STDDEF_H
typedef unsigned long size_t;
typedef long ptrdiff_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
#endif
"""

SHIM_STDINT_H = """\
#ifndef XL_EXTRA_SHIM_STDINT_H
#define XL_EXTRA_SHIM_STDINT_H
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
#ifndef SIZE_MAX
#define SIZE_MAX ((size_t)-1)
#endif
#endif
"""

SHIM_STDLIB_H = """\
#ifndef XL_EXTRA_SHIM_STDLIB_H
#define XL_EXTRA_SHIM_STDLIB_H
#include <stddef.h>
/* Never called by scratch-based APIs; present solely so xl_tans11.h compiles freestanding. */
static inline void *malloc(size_t n) { (void)n; return NULL; }
static inline void *calloc(size_t cnt, size_t sz) { (void)cnt; (void)sz; return NULL; }
static inline void free(void *p) { (void)p; }
#endif
"""

SHIM_STRING_H = """\
#ifndef XL_EXTRA_SHIM_STRING_H
#define XL_EXTRA_SHIM_STRING_H
#include <stddef.h>
void *memset(void *dst, int val, size_t n);
void *memcpy(void *dst, const void *src, size_t n);
#endif
"""

SHIM_MATH_H = """\
#ifndef XL_EXTRA_SHIM_MATH_H
#define XL_EXTRA_SHIM_MATH_H

#ifndef NAN
#define NAN (__builtin_nan(""))
#endif
#ifndef INFINITY
#define INFINITY (__builtin_inf())
#endif

static inline double xl_shim_fabs(double x) {
    return __builtin_fabs(x);
}
static inline int xl_shim_isfinite(double x) {
    return __builtin_isfinite(x);
}
static inline int xl_shim_isnan(double x) {
    return __builtin_isnan(x);
}
static inline double xl_shim_sqrt(double x) {
    return __builtin_sqrt(x);
}
static inline float xl_shim_sqrtf(float x) {
    return __builtin_sqrtf(x);
}

static double __attribute__((noinline)) xl_shim_sin_poly(double r) {
    double z = r * r;
    double p = -1.66666666666666666667e-01
             + z * ( 8.33333333333333333333e-03
             + z * (-1.98412698412698412698e-04
             + z * ( 2.75573192239858906526e-06
             + z * (-2.50521083854417187751e-08
             + z * ( 1.60590438368216145994e-10
             + z * (-7.64716373181981647590e-13
             + z * ( 2.81145725434552076320e-15
             + z *  -8.22063524662432971696e-18)))))));
    return r + r * z * p;
}

static double __attribute__((noinline)) xl_shim_cos_poly(double r) {
    double z = r * r;
    double p =  1.38888888888888888889e-03
             + z * (-2.48015873015873015873e-05
             + z * ( 2.75573192239858906526e-07
             + z * (-2.08767569878680989792e-09
             + z * ( 1.14707455977297247139e-11
             + z * (-4.77947733238738529743e-14
             + z * ( 1.56192069685862264622e-16
             + z *  -4.11031762331216485848e-19))))));
    return 1.0 - 0.5 * z + z * z * (4.16666666666666666667e-02 - z * p);
}

static double __attribute__((noinline)) xl_shim_reduce_pio2(double x, int *quad) {
    static const double INV_PIO2 = 6.36619772367581343076e-01;
    static const double PIO2_1   = 1.57079632673412561417e+00;
    static const double PIO2_2   = 6.07710050630396597660e-11;
    static const double PIO2_2T  = 2.02226624879595063154e-21;

    double fn = __builtin_rint(x * INV_PIO2);
    long long q = (long long)fn;
    double t = x - fn * PIO2_1;
    double w = fn * PIO2_2;
    double r = t - w;
    double y = (t - r) - w;
    r = (r - fn * PIO2_2T) + y;
    *quad = (int)(q & 3LL);
    return r;
}

static double __attribute__((noinline)) xl_shim_sin(double x) {
    if (!__builtin_isfinite(x)) {
        return NAN;
    }
    if (__builtin_fabs(x) < 1e-8) {
        return x - (x * x * x) * (1.0 / 6.0);
    }
    if (__builtin_fabs(x) <= 0.78539816339744830962) {
        return xl_shim_sin_poly(x);
    }
    int q = 0;
    double r = xl_shim_reduce_pio2(x, &q);
    switch (q) {
        case 0:  return  xl_shim_sin_poly(r);
        case 1:  return  xl_shim_cos_poly(r);
        case 2:  return -xl_shim_sin_poly(r);
        default: return -xl_shim_cos_poly(r);
    }
}

static inline float xl_shim_sinf(float x) {
    return (float)xl_shim_sin((double)x);
}

static inline double xl_shim_tanh(double x) {
    if (__builtin_isnan(x)) {
        return NAN;
    }
    if (x > 20.0) {
        return 1.0;
    }
    if (x < -20.0) {
        return -1.0;
    }
    double t = x;
    int shifts = 0;
    while (__builtin_fabs(t) > 0.25 && shifts < 8) {
        t *= 0.5;
        shifts++;
    }
    double t2 = t * t;
    double r = t * (945.0 + t2 * (105.0 + t2)) / (945.0 + t2 * (420.0 + 15.0 * t2));
    while (shifts > 0) {
        r = (2.0 * r) / (1.0 + r * r);
        shifts--;
    }
    return r;
}

#define fabs(x) xl_shim_fabs(x)
#define isfinite(x) xl_shim_isfinite(x)
#define isnan(x) xl_shim_isnan(x)
#define sqrt(x) xl_shim_sqrt(x)
#define sqrtf(x) xl_shim_sqrtf(x)
#define sin(x) xl_shim_sin(x)
#define sinf(x) xl_shim_sinf(x)
#define tanh(x) xl_shim_tanh(x)
#endif
"""

TANS11_WRAPPER_C = """\
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

__attribute__((noinline))
void *memset(void *dst, int val, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    unsigned char b = (unsigned char)val;
    if (n >= 16u) {
        v128_t vec = wasm_i8x16_splat((int8_t)b);
        size_t i = 0u;
        while (i + 16u <= n) {
            wasm_v128_store(p + i, vec);
            i += 16u;
        }
        while (i < n) {
            p[i++] = b;
        }
        return dst;
    }
    for (size_t i = 0u; i < n; i++) {
        p[i] = b;
    }
    return dst;
}

__attribute__((noinline))
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (n >= 16u) {
        size_t i = 0u;
        while (i + 16u <= n) {
            wasm_v128_store(d + i, wasm_v128_load(s + i));
            i += 16u;
        }
        while (i < n) {
            d[i] = s[i];
            i++;
        }
        return dst;
    }
    for (size_t i = 0u; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

#include "xl_tans11.h"

extern unsigned char __heap_base;
static size_t g_xl_tans11_bump = 0u;

__attribute__((export_name("xl_tans11_wasm_reset")))
void xl_tans11_wasm_reset(void) {
    g_xl_tans11_bump = 0u;
}

__attribute__((export_name("xl_tans11_wasm_alloc")))
void *xl_tans11_wasm_alloc(size_t n) {
    size_t base = ((size_t)(uintptr_t)&__heap_base + 15u) & ~(size_t)15u;
    size_t cur = (g_xl_tans11_bump + 15u) & ~(size_t)15u;
    size_t aligned = (n + 15u) & ~(size_t)15u;
    if (aligned < n) {
        return NULL;
    }
    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (base > mem_bytes || cur > mem_bytes - base || aligned > mem_bytes - base - cur) {
        return NULL;
    }
    void *ptr = (void *)(uintptr_t)(base + cur);
    g_xl_tans11_bump = cur + aligned;
    return ptr;
}

__attribute__((export_name("xl_tans11_wasm_bound")))
size_t xl_tans11_wasm_bound(size_t len) {
    return xl_tans11_bound(len);
}

__attribute__((export_name("xl_tans11_wasm_decompressed_size")))
int32_t xl_tans11_wasm_decompressed_size(const uint8_t *comp, size_t comp_len) {
    if (!comp || comp_len < XL_TANS11_HDR_BYTES) {
        return -1;
    }
    if (comp[0] != (uint8_t)'X' || comp[1] != (uint8_t)'T' ||
        comp[2] != (uint8_t)'1' || comp[3] != (uint8_t)'1') {
        return -1;
    }
    uint32_t orig_len = xl_tans11_load_le32(comp + 4);
    if (orig_len > XL_TANS11_MAX_INPUT) {
        return -1;
    }
    return (int32_t)orig_len;
}

__attribute__((export_name("xl_tans11_wasm_scratch_bytes")))
size_t xl_tans11_wasm_scratch_bytes(int mode, size_t n1, size_t n2) {
    if (mode == 0) {
        return xl_tans11_compress_scratch_size(n1);
    }
    if (mode == 1) {
        return xl_tans11_decompress_scratch_size(n1, n2);
    }
    return 0u;
}

__attribute__((export_name("xl_tans11_wasm_compress")))
int xl_tans11_wasm_compress(const uint8_t *in,
                            size_t len,
                            uint8_t *out,
                            size_t cap,
                            uint32_t *out_len_ptr,
                            void *scratch,
                            size_t scratch_bytes) {
    if (!out_len_ptr) {
        return XL_TANS11_EINVAL;
    }
    size_t out_len = 0u;
    int rc = xl_tans11_compress_with_scratch(in, len, out, cap, &out_len, scratch, scratch_bytes);
    *out_len_ptr = (rc == XL_TANS11_OK) ? (uint32_t)out_len : 0u;
    return rc;
}

__attribute__((export_name("xl_tans11_wasm_decompress")))
int xl_tans11_wasm_decompress(const uint8_t *in,
                              size_t comp_len,
                              uint8_t *out,
                              size_t out_cap,
                              uint32_t *out_len_ptr,
                              void *scratch,
                              size_t scratch_bytes) {
    if (!out_len_ptr) {
        return XL_TANS11_EINVAL;
    }
    size_t out_len = 0u;
    int rc = xl_tans11_decompress_with_scratch(in, comp_len, out, out_cap, &out_len, scratch, scratch_bytes);
    *out_len_ptr = (rc == XL_TANS11_OK) ? (uint32_t)out_len : 0u;
    return rc;
}
"""

LIE_SO3_WRAPPER_C = """\
// SPDX-License-Identifier: MIT
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

__attribute__((noinline))
void *memset(void *dst, int val, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    unsigned char b = (unsigned char)val;
    for (size_t i = 0u; i < n; i++) {
        p[i] = b;
    }
    return dst;
}

__attribute__((noinline))
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0u; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

#include "xl_lie_so3.h"

extern unsigned char __heap_base;
static size_t g_xl_lie_bump = 0u;

__attribute__((export_name("xl_lie_wasm_reset")))
void xl_lie_wasm_reset(void) {
    g_xl_lie_bump = 0u;
}

__attribute__((export_name("xl_lie_wasm_alloc")))
void *xl_lie_wasm_alloc(size_t n) {
    size_t base = ((size_t)(uintptr_t)&__heap_base + 15u) & ~(size_t)15u;
    size_t cur = (g_xl_lie_bump + 15u) & ~(size_t)15u;
    size_t aligned = (n + 15u) & ~(size_t)15u;
    if (aligned < n) {
        return NULL;
    }
    size_t mem_bytes = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (base > mem_bytes || cur > mem_bytes - base || aligned > mem_bytes - base - cur) {
        return NULL;
    }
    void *ptr = (void *)(uintptr_t)(base + cur);
    g_xl_lie_bump = cur + aligned;
    return ptr;
}

__attribute__((export_name("xl_lie_wasm_step_f64")))
int xl_lie_wasm_step_f64(const double *h_in,
                         const double *omegas,
                         double *h_out,
                         size_t dim,
                         int dir) {
    if (!h_in || !omegas || !h_out || dim == 0u) {
        return -1;
    }
    xl_block_so3_step_f64(h_in, omegas, h_out, dim, dir);
    return 0;
}

__attribute__((export_name("xl_lie_wasm_step_f32")))
int xl_lie_wasm_step_f32(const float *h_in,
                         const float *omegas,
                         float *h_out,
                         size_t dim,
                         int dir) {
    if (!h_in || !omegas || !h_out || dim == 0u) {
        return -1;
    }
    xl_block_so3_step_f32(h_in, omegas, h_out, dim, dir);
    return 0;
}

__attribute__((export_name("xl_lie_wasm_revnet_fwd_f64")))
int xl_lie_wasm_revnet_fwd_f64(const double *h_in,
                               double *h_out,
                               size_t dim,
                               const double *w_g,
                               const double *b_g,
                               const double *w_f,
                               const double *b_f,
                               double scale) {
    return xl_block_so3_revnet_step_f64(h_in, h_out, dim, w_g, b_g, w_f, b_f, scale);
}

__attribute__((export_name("xl_lie_wasm_revnet_inv_f64")))
int xl_lie_wasm_revnet_inv_f64(const double *h_in,
                               double *h_out,
                               size_t dim,
                               const double *w_g,
                               const double *b_g,
                               const double *w_f,
                               const double *b_f,
                               double scale) {
    return xl_block_so3_revnet_inv_f64(h_in, h_out, dim, w_g, b_g, w_f, b_f, scale);
}

__attribute__((export_name("xl_lie_wasm_norm_f64")))
double xl_lie_wasm_norm_f64(const double *v, size_t dim) {
    if (!v || dim == 0u) {
        return 0.0;
    }
    size_t i = 0u;
    v128_t vacc = wasm_f64x2_splat(0.0);
    while (i + 2u <= dim) {
        v128_t xv = wasm_v128_load(v + i);
        vacc = wasm_f64x2_add(vacc, wasm_f64x2_mul(xv, xv));
        i += 2u;
    }
    double ss = wasm_f64x2_extract_lane(vacc, 0) + wasm_f64x2_extract_lane(vacc, 1);
    if (i < dim) {
        double x = v[i];
        ss += x * x;
    }
    return sqrt(ss);
}
"""


def _find_tool(candidates: tuple[str, ...], label: str) -> str:
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError(f"{label} not found on PATH (tried: {', '.join(candidates)})")


def _write_shims(shim_dir: Path) -> None:
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "stddef.h").write_text(SHIM_STDDEF_H, encoding="utf-8")
    (shim_dir / "stdint.h").write_text(SHIM_STDINT_H, encoding="utf-8")
    (shim_dir / "stdlib.h").write_text(SHIM_STDLIB_H, encoding="utf-8")
    (shim_dir / "string.h").write_text(SHIM_STRING_H, encoding="utf-8")
    (shim_dir / "math.h").write_text(SHIM_MATH_H, encoding="utf-8")


def _compile_module(
    *,
    name: str,
    header_name: str,
    wrapper_c: str,
    required_exports: tuple[str, ...],
    out_path: Path,
    extra_cflags: tuple[str, ...] = (),
    max_bytes: int = MAX_WASM_BYTES,
) -> dict[str, object]:
    clang = _find_tool(("clang", "clang-18", "clang-19", "clang-17", "clang-20"), "clang")
    wasm_ld = _find_tool(("wasm-ld", "wasm-ld-18", "wasm-ld-19", "wasm-ld-17", "wasm-ld-20", "wasm-ld-21", "wasm-ld-22"), "wasm-ld")
    runtime_dir = REPO_ROOT / "runtime"
    header = runtime_dir / header_name
    if not header.is_file():
        raise FileNotFoundError(f"Missing header: {header}")

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"xl_{name}_wasm_") as tmp:
        tmp_dir = Path(tmp)
        shim_dir = tmp_dir / "include"
        _write_shims(shim_dir)

        c_file = tmp_dir / f"{name}_wrapper.c"
        o_file = tmp_dir / f"{name}_wrapper.o"
        tmp_wasm = tmp_dir / f"{name}.wasm"
        c_file.write_text(wrapper_c, encoding="utf-8")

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
            *extra_cflags,
            f"-I{shim_dir}",
            f"-I{runtime_dir}",
            "-c",
            str(c_file),
            "-o",
            str(o_file),
        ]
        res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"clang failed ({res.returncode}) for {name}:\n"
                f"cmd: {' '.join(compile_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        link_cmd = [
            wasm_ld,
            "--no-entry",
            "--export-dynamic",
            "--strip-all",
            f"--initial-memory={INITIAL_MEMORY_BYTES}",
            str(o_file),
            "-o",
            str(tmp_wasm),
        ]
        res = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"wasm-ld failed ({res.returncode}) for {name}:\n"
                f"cmd: {' '.join(link_cmd)}\n"
                f"stderr:\n{res.stderr.strip()}"
            )

        wasm_bytes = tmp_wasm.read_bytes()
        info = verify_wasm_zero_imports(wasm_bytes)
        if info["imports"] != 0:
            raise RuntimeError(f"{name}: expected 0 WASM imports, got {info['imports']}")
        if info["bytes"] > max_bytes:
            raise RuntimeError(
                f"{name}: WASM binary exceeds size budget: {info['bytes']} B > {max_bytes} B"
            )
        if not info["has_simd128"]:
            raise RuntimeError(f"{name}: expected WASM binary to contain SIMD128 (0xFD) opcodes")
        missing = [exp for exp in required_exports if exp not in info["exports"]]
        if missing:
            raise RuntimeError(f"{name}: missing required WASM exports: {missing}")

        shutil.copyfile(tmp_wasm, out_path)

    return info


SPECS = (
    (
        "xeno_tans11",
        "xl_tans11.h",
        TANS11_WRAPPER_C,
        TANS11_EXPORTS,
        ("-Wno-unused-function",),
    ),
    (
        "xeno_lie_so3",
        "xl_lie_so3.h",
        LIE_SO3_WRAPPER_C,
        LIE_SO3_EXPORTS,
        (),
    ),
)


def build_all(out_dir: Path, *, max_bytes: int = MAX_WASM_BYTES) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for name, header_name, wrapper_c, required_exports, extra_cflags in SPECS:
        out_path = out_dir / f"{name}.wasm"
        results[name] = _compile_module(
            name=name,
            header_name=header_name,
            wrapper_c=wrapper_c,
            required_exports=required_exports,
            out_path=out_path,
            extra_cflags=extra_cflags,
            max_bytes=max_bytes,
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build freestanding 0-import xeno_tans11.wasm and xeno_lie_so3.wasm"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Output directory (default: docs/assets)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild into a temporary directory and verify byte-identical artifacts in --out-dir",
    )
    args = parser.parse_args(argv)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="xl_extra_wasm_check_") as tmp:
            tmp_dir = Path(tmp)
            results = build_all(tmp_dir)
            mismatches: list[str] = []
            for name, info in results.items():
                expected_path = args.out_dir.resolve() / f"{name}.wasm"
                built_bytes = (tmp_dir / f"{name}.wasm").read_bytes()
                if not expected_path.is_file():
                    mismatches.append(f"missing: {expected_path}")
                elif expected_path.read_bytes() != built_bytes:
                    mismatches.append(
                        f"mismatch: {expected_path} "
                        f"(existing={expected_path.stat().st_size} B, rebuilt={len(built_bytes)} B)"
                    )
                else:
                    print(
                        f"ok {name}.wasm: {info['bytes']} bytes, "
                        f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
                        f"exports={info['exports']}"
                    )
            if mismatches:
                for msg in mismatches:
                    print(f"ERROR: {msg}", file=sys.stderr)
                return 1
        return 0

    results = build_all(args.out_dir)
    for name, info in results.items():
        print(
            f"built {args.out_dir / (name + '.wasm')}: {info['bytes']} bytes, "
            f"imports={info['imports']}, has_simd128={info['has_simd128']}, "
            f"exports={info['exports']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
