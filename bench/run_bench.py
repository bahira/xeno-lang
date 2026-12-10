#!/usr/bin/env python3
"""XL 50-kernel benchmark runner.

Compiles bench/kernels.xl with xlc, generates a C driver from the manifest,
builds three variants and reports parity + timings:

  c_base    gcc -O2                       (the C the language claims to beat)
  c_eq      gcc -O3 -mavx2 -mfma -ffast-math  (the same flags as XL)
  cpp       g++ -O3 -mavx2 -mfma -ffast-math  (the same source through C++)
  asm       hand-written AVX2 inline asm for a subset (bench/asm_kernels.c)
  c_native  gcc -O3 -march=native -fno-tree-vectorize -fno-slp-vectorize
  xl        gcc -O3 -mavx2 -mfma -ffast-math -fopenmp-simd

Usage: python xeno-lang/bench/run_bench.py [--trials 15] [--no-native]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # xeno-lang/
REPO = ROOT.parent                              # XENO-2765/
BENCH = ROOT / "bench"
BUILD = BENCH / "build"

CTYPE = {
    "f32": "float", "f64": "double", "i8": "int8_t", "i16": "int16_t",
    "i32": "int32_t", "i64": "int64_t", "u8": "uint8_t", "u16": "uint16_t",
    "u32": "uint32_t", "u64": "uint64_t", "usize": "size_t", "bool": "bool",
    "void": "void",
}

# relative tolerance for float outputs; integer outputs must match exactly
TOL = {
    "attention_f32": 1e-3, "flash_attention_f32": 1e-3, "rope_f32": 1e-3,
    "online_softmax_f32": 1e-4, "softmax_backward_f32": 1e-4,
    "cross_entropy_f32": 1e-4, "adamw_step_f32": 1e-4,
    "histogram_softmax_f32": 1e-4, "sinkhorn_4x4_f32": 1e-4,
    "gqa_attention_f32": 1e-3, "fused_attn_kv_cache_f32": 1e-3,
    "rope_backward_f32": 1e-3, "int4_dequant_gemm_f32": 1e-4,
}
DEFAULT_TOL = 1e-5  # FUNCTIONS_50.md: elementwise tolerance; overrides below
# absolute floor for values near zero (relative error is meaningless there)
ATOL = 1e-5
POSITIVE = {"p", "prob", "probs", "scale", "mass", "v"}
# kernels whose argument semantics require positive inputs (Sinkhorn scales a
# positive matrix; on [-1, 1) a near-zero row sum explodes)
KERNEL_POSITIVE = {"sinkhorn_4x4_f32": {"in"}}
# kernels that mutate their inputs: timed with one call per rep on freshly
# initialized data (G-B4)
IN_PLACE = {"sgd_step_f32", "adamw_step_f32", "axpy_f32", "rope_f32",
            "fused_attn_kv_cache_f32", "rope_backward_f32", "fused_residual_rmsnorm_f32"}
# kernels with a hand-written AVX2 assembly implementation (bench/asm_kernels.c;
# they are checked against the C reference in tests/test_asm.c)
ASM_KERNELS = {"dot_f32", "relu_f32", "axpy_f32"}


def cdecl_arg(a: dict) -> str:
    ct = CTYPE[a["base"]]
    return f"{ct} *{a['name']}" if a["array"] else f"{ct} {a['name']}"


def cdecl(m: dict, prefix: str) -> str:
    ret = CTYPE[m["ret_base"]]
    args = ", ".join(cdecl_arg(a) for a in m["args"]) or "void"
    return f"{ret} {prefix}{m['name']}({args});"


def init_call(a: dict, seed: str, kernel: str = "") -> list[str]:
    """Return C statements that fill an argument deterministically."""
    ct = CTYPE[a["base"]]
    if a["array"]:
        positive = POSITIVE | KERNEL_POSITIVE.get(kernel, set())
        mode = 2 if a["name"] == "keep" else (1 if a["name"] in positive else 0)
        return [f"init_{a['base']}({a['name']}, {a['len']}, {seed}, {mode});"]
    # scalars
    if a["base"] in ("f32", "f64"):
        v = "0.5" if a["base"] == "f32" else "0.5"
        return [f"{a['name']} = ({ct}){v};"]
    if a["base"] == "bool":
        return [f"{a['name']} = true;"]
    return [f"{a['name']} = ({ct})5;"]


INIT_HELPERS = r"""
static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline void init_f32(float *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        double u = (double)(splitmix64(&s) >> 40) / 16777216.0;
        a[i] = (float)(pos ? (0.1 + 1.8 * u) : (2.0 * u - 1.0));
    }
}
static inline void init_f64(double *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        double u = (double)(splitmix64(&s) >> 40) / 16777216.0;
        a[i] = pos ? (0.1 + 1.8 * u) : (2.0 * u - 1.0);
    }
}
static inline void init_i8(int8_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (int8_t)((int)(splitmix64(&s) % 255) - 127);
}
static inline void init_i16(int16_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (int16_t)splitmix64(&s);
}
static inline void init_i32(int32_t *a, size_t n, uint64_t seed, int mode) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        uint64_t r = splitmix64(&s);
        a[i] = (int32_t)(mode == 2 ? (r % 2) : (r % 64));
    }
}
static inline void init_i64(int64_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (int64_t)splitmix64(&s);
}
static inline void init_u8(uint8_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (uint8_t)splitmix64(&s);
}
static inline void init_u16(uint16_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (uint16_t)(0x3F80u | (splitmix64(&s) & 0x3FFu));
}
static inline void init_u32(uint32_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (uint32_t)splitmix64(&s);
}
static inline void init_u64(uint64_t *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = splitmix64(&s);
}
static inline void init_bool(bool *a, size_t n, uint64_t seed, int pos) {
    uint64_t s = seed; (void)pos;
    for (size_t i = 0; i < n; ++i) a[i] = (splitmix64(&s) & 1) != 0;
}
"""

TIMING = r"""
#ifndef VERIFY
#ifdef _WIN32
#include <windows.h>
static double g_freq;
static double now_ns(void) {
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e9 / g_freq;
}
#else
#include <time.h>
static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif
static volatile uint64_t g_sink;
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
#endif
"""


def gen_driver(manifest: list[dict]) -> str:
    L: list[str] = []
    L.append("/* generated by run_bench.py */")
    if os.name != "nt":
        # clock_gettime and CLOCK_MONOTONIC need POSIX visibility under -std=c11,
        # and the define must come before any system header
        L.append("#define _POSIX_C_SOURCE 199309L")
    L.append("#include <stdio.h>")
    L.append("#include <stdint.h>")
    L.append("#include <stdbool.h>")
    L.append("#include <stdlib.h>")
    L.append("#include <string.h>")
    L.append("#include <math.h>")
    L.append('#include "xl_runtime.h"')
    L.append("")
    for m in manifest:
        L.append(cdecl(m, "xl_"))
    for m in manifest:
        L.append(cdecl(m, "cref_"))
    for m in manifest:
        if m["name"] in ASM_KERNELS:
            n = next(a["len"] for a in m["args"] if a["array"])
            decl = ", ".join(cdecl_arg(a) for a in m["args"]) + f", size_t n"
            L.append(f"{CTYPE[m['ret_base']]} asm_{m['name']}({decl});")
    L.append(INIT_HELPERS)
    L.append(TIMING)
    L.append("#ifdef USE_XL\n#define IMPL(n) xl_##n\n#else\n#define IMPL(n) cref_##n\n#endif")
    L.append("#define SEED 0x123456789ABCDEFULL")
    L.append("")

    for m in manifest:
        name = m["name"]
        args = m["args"]
        ret_base = m["ret_base"]
        # ---- verify ----
        L.append("#ifdef VERIFY")
        L.append(f"static int verify_{name}(void) {{")
        for a in args:
            if a["array"]:
                L.append(f"    {CTYPE[a['base']]} {a['name']}[{a['len']}];")
                L.append(f"    {CTYPE[a['base']]} ref_{a['name']}[{a['len']}];")
            else:
                L.append(f"    {CTYPE[a['base']]} {a['name']} = 0;")
        if ret_base != "void":
            L.append(f"    {CTYPE[ret_base]} _r_xl, _r_c;")
        L.append("")
        for a in args:
            L.extend("    " + s for s in init_call(a, "SEED", name))
        call_args = ", ".join(a["name"] for a in args)
        if ret_base != "void":
            L.append(f"    _r_xl = xl_{name}({call_args});")
        else:
            L.append(f"    xl_{name}({call_args});")
        for a in args:
            if a["array"]:
                L.append(f"    memcpy(ref_{a['name']}, {a['name']}, sizeof({a['name']}));")
        for a in args:
            L.extend("    " + s for s in init_call(a, "SEED", name))
        if ret_base != "void":
            L.append(f"    _r_c = cref_{name}({call_args});")
        else:
            L.append(f"    cref_{name}({call_args});")
        tol = TOL.get(name, DEFAULT_TOL)
        L.append("    double _max_abs = 0.0, _max_rel = 0.0;")
        L.append("    long _mismatch = 0, _bad = 0;")
        for a in args:
            if not a["array"]:
                continue
            if a["base"] in ("f32", "f64"):
                L.append(f"    for (size_t _i = 0; _i < {a['len']}; ++_i) {{")
                L.append(f"        if (isnan((double)ref_{a['name']}[_i]) && isnan((double){a['name']}[_i])) continue;")
                L.append(f"        double _d = fabs((double)ref_{a['name']}[_i] - (double){a['name']}[_i]);")
                L.append(f"        double _r = _d / (fabs((double){a['name']}[_i]) + 1e-6);")
                L.append("        if (_d > _max_abs) _max_abs = _d;")
                L.append("        if (_r > _max_rel) _max_rel = _r;")
                # per-element check: a good element must not mask a bad one
                L.append(f"        if (!(_d <= {ATOL!r} || _r <= {tol!r})) _bad++;")
                L.append("    }")
            else:
                L.append(f"    for (size_t _i = 0; _i < {a['len']}; ++_i)")
                L.append(f"        if (ref_{a['name']}[_i] != {a['name']}[_i]) _mismatch++;")
        if ret_base in ("f32", "f64"):
            L.append("    if (!(isnan((double)_r_xl) && isnan((double)_r_c))) { double _d = fabs((double)_r_xl - (double)_r_c);")
            L.append("      double _r = _d / (fabs((double)_r_xl) + 1e-6);")
            L.append("      if (_d > _max_abs) _max_abs = _d;")
            L.append("      if (_r > _max_rel) _max_rel = _r;")
            L.append(f"      if (!(_d <= {ATOL!r} || _r <= {tol!r})) _bad++; }}")
        elif ret_base != "void":
            L.append("    if (_r_xl != _r_c) _mismatch++;")
        L.append(f'    printf("{{\\"name\\":\\"{name}\\",\\"max_abs\\":%.6g,\\"max_rel\\":%.6g,\\"mismatch\\":%ld,\\"ok\\":%s}}\\n",')
        L.append('           _max_abs, _max_rel, _mismatch, (_bad == 0 && _mismatch == 0) ? "true" : "false");')
        L.append('    return (_bad == 0 && _mismatch == 0);')
        L.append("}")
        L.append("#endif")
        L.append("")

        # ---- bench ----
        variants = [("", f"IMPL({name})({call_args})")]
        if name in ASM_KERNELS:
            n = next(a["len"] for a in args if a["array"])
            variants.append(("_asm", f"asm_{name}({call_args}, {n})"))
        for sfx, call in variants:
            if sfx == "_asm":
                L.append("#ifdef USE_XL")  # the asm object is linked into the XL binary only
            L.append("#ifndef VERIFY")
            L.append(f"static double bench_{name}{sfx}(int trials) {{")
            for a in args:
                if a["array"]:
                    L.append(f"    static {CTYPE[a['base']]} {a['name']}[{a['len']}];")
                else:
                    L.append(f"    {CTYPE[a['base']]} {a['name']} = 0;")
            L.append("    double _times[64];")
            if ret_base != "void":
                L.append(f"    {CTYPE[ret_base]} _r;")
            for a in args:
                L.extend("    " + s for s in init_call(a, "SEED", name))
            L.append("    double _c0 = now_ns();")
            if ret_base != "void":
                L.append(f"    _r = {call};")
            else:
                L.append(f"    {call};")
            L.append("    double _c1 = now_ns();")
            L.append("    int _reps = (_c1 > _c0) ? (int)(200000.0 / (_c1 - _c0)) : 1024;")
            L.append("    /* a call shorter than the clock resolution gets a fixed rep count */")
            L.append("    if (_reps < 1) _reps = 1;")
            L.append("    if (_reps > 65536) _reps = 65536;")
            if name in IN_PLACE:
                # in-place: state must be fresh for each timed call, otherwise the
                # timed arithmetic is on inf/NaN, not on real data
                L.append("    _reps = 1;")
            L.append("    for (int _rep = 0; _rep < trials + 5; ++_rep) {")
            for a in args:
                L.extend("        " + s for s in init_call(a, "SEED + (uint64_t)_rep", name))
            L.append("        double _t0 = now_ns();")
            L.append("        for (int _q = 0; _q < _reps; ++_q) {")
            if ret_base != "void":
                L.append(f"            _r = {call};")
            else:
                L.append(f"            {call};")
            L.append("        }")
            L.append("        double _t1 = now_ns();")
            for a in args:
                if a["array"]:
                    # checksum the whole buffer, not element [0]; memcpy keeps it
                    # free of float->int UB
                    L.append(f"        for (size_t _k = 0; _k < {a['len']}; ++_k) {{")
                    L.append(f"            uint64_t _u = 0; memcpy(&_u, &{a['name']}[_k], sizeof({a['name']}[_k]));")
                    L.append("            g_sink ^= _u; }")
            if ret_base != "void":
                if ret_base in ("f32", "f64"):
                    L.append("        { uint64_t _u = 0; memcpy(&_u, &_r, sizeof(_r)); g_sink ^= _u; }")
                else:
                    L.append("        g_sink ^= (uint64_t)_r;")
            L.append("        if (_rep >= 5) _times[_rep - 5] = (_t1 - _t0) / _reps;")
            L.append("    }")
            L.append("    return median(_times, trials);")
            L.append("}")
            L.append("#endif")
            if sfx == "_asm":
                L.append("#endif")
            L.append("")

    L.append("int main(int argc, char **argv) {")
    L.append("    int trials = argc > 1 ? atoi(argv[1]) : 15;")
    L.append("    if (trials > 64) trials = 64;  /* _times[64] */")
    L.append("    if (trials < 1) trials = 1;")
    L.append("    (void)trials;")
    L.append("#if defined(_WIN32) && !defined(VERIFY)")
    L.append("    { LARGE_INTEGER f; QueryPerformanceFrequency(&f); g_freq = (double)f.QuadPart; }")
    L.append("#endif")
    L.append("#ifdef VERIFY")
    L.append("    int fails = 0;")
    for m in manifest:
        L.append(f"    fails += !verify_{m['name']}();")
    L.append('    fprintf(stderr, "parity failures: %d\\n", fails);')
    L.append("    return fails ? 1 : 0;")
    L.append("#else")
    for m in manifest:
        nm = m["name"]
        if nm in ASM_KERNELS:
            L.append("#ifdef USE_XL")
            L.append(f'    printf("{{\\"name\\":\\"{nm}\\",\\"ns\\":%.1f,\\"asm_ns\\":%.1f}}\\n", '
                     f'bench_{nm}(trials), bench_{nm}_asm(trials));')
            L.append("#else")
            L.append(f'    printf("{{\\"name\\":\\"{nm}\\",\\"ns\\":%.1f}}\\n", bench_{nm}(trials));')
            L.append("#endif")
        else:
            L.append(f'    printf("{{\\"name\\":\\"{nm}\\",\\"ns\\":%.1f}}\\n", bench_{nm}(trials));')
    L.append("    return (int)(g_sink & 0);")
    L.append("#endif")
    L.append("}")
    return "\n".join(L) + "\n"


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(cwd or REPO), capture_output=True, text=True)
    if p.returncode != 0:
        print(" ".join(cmd))
        print(p.stdout)
        print(p.stderr)
        raise SystemExit(f"command failed ({p.returncode})")
    return p


def parse_json_lines(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-native", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--module", default=str(BENCH / "kernels.xl"))
    ap.add_argument("--cref", default=str(BENCH / "cref.c"))
    ap.add_argument("--report", default=str(ROOT / "docs" / "RESULTS_50.md"))
    args = ap.parse_args()

    module = Path(args.module)
    cref = Path(args.cref)
    report = Path(args.report)

    BUILD.mkdir(parents=True, exist_ok=True)
    xl_c = BUILD / "kernels_xl.c"
    manifest_p = BUILD / "manifest.json"

    print("[1/5] compiling kernels.xl ...")
    run([sys.executable, str(ROOT / "xlc.py"), str(module),
         "-o", str(xl_c), "--manifest", str(manifest_p)])
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    # keep the canonical FUNCTIONS_50 order (the C reference declares them in it)
    order = {n: i for i, n in enumerate(re.findall(r"cref_(\w+)\(", cref.read_text(encoding="utf-8")))}
    manifest.sort(key=lambda m: order.get(m["name"], 10**6))
    print(f"      {len(manifest)} exported kernels")

    driver = BUILD / "driver.c"
    driver.write_text(gen_driver(manifest), encoding="utf-8")

    inc = ["-I", str(ROOT / "runtime")]
    common = ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror"] + inc
    # 16 MB stack: big static-shape kernels (Plato's 128x128 f64 workspaces) need
    # it. --stack is a MinGW linker option; Linux ld does not know it, and
    # Windows links the math functions implicitly while Linux needs -lm.
    link = ["-lm"] + (["-Wl,--stack,16777216"] if os.name == "nt" else [])

    print("[2/5] building verify (XL at the timed flags, C reference at -O2) ...")
    xl_flags = ["-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd"]
    # one object per implementation: the XL code under test is the one that is
    # timed, not an -O2 rebuild of it
    run(common + ["-O2", "-DVERIFY", "-c", str(driver), "-o", str(BUILD / "driver.o")])
    run(common + xl_flags + ["-c", str(xl_c), "-o", str(BUILD / "xl.o")])
    run(common + ["-O2", "-c", str(cref), "-o", str(BUILD / "cref.o")])
    run(["gcc", str(BUILD / "driver.o"), str(BUILD / "xl.o"), str(BUILD / "cref.o"),
         "-o", str(BUILD / "verify.exe")] + link)

    print("[3/5] building benches ...")
    run(common + xl_flags + ["-DUSE_XL", str(driver), str(xl_c), str(BENCH / "asm_kernels.c"),
                             "-o", str(BUILD / "bench_xl.exe")] + link)
    run(common + ["-O2", "-DUSE_C", str(driver), str(cref),
                  "-o", str(BUILD / "bench_c_base.exe")] + link)
    # equal-flags baseline: the same compiler flags as XL, so the comparison
    # isolates the language/codegen rather than the optimization level
    run(common + xl_flags + ["-DUSE_C", str(driver), str(cref),
                             "-o", str(BUILD / "bench_c_eq.exe")] + link)
    # C++ baseline: the same reference source through g++ with the XL flags
    cpp_common = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror"] + inc
    run(cpp_common + xl_flags + ["-DUSE_C", "-x", "c++", str(driver), str(cref),
                                 "-o", str(BUILD / "bench_cpp.exe")] + link)
    native_ok = False
    if not args.no_native:
        native_ok = True
        run(common + ["-O3", "-march=native", "-ffast-math", "-fno-tree-vectorize",
                      "-fno-tree-slp-vectorize", "-DUSE_C", str(driver),
                      str(cref), "-o", str(BUILD / "bench_c_native.exe")] + link)

    print("[4/5] running ...")
    parity: dict[str, dict] = {}
    if not args.skip_verify:
        p = subprocess.run([str(BUILD / "verify.exe")], cwd=str(BUILD),
                           capture_output=True, text=True)
        for row in parse_json_lines(p.stdout):
            parity[row["name"]] = row
        print("      " + p.stderr.strip())
    else:
        print("      (skipped)")

    def timed(exe: str, asm_out: dict[str, list[float]] | None = None) -> dict[str, list[float]]:
        # every round is kept, so the report can show the run-to-run spread
        vals: dict[str, list[float]] = {}
        for _ in range(args.rounds):
            p = subprocess.run([str(BUILD / exe), str(args.trials)], cwd=str(BUILD),
                               capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stdout)
                print(p.stderr)
                raise SystemExit(f"{exe} failed")
            for r in parse_json_lines(p.stdout):
                vals.setdefault(r["name"], []).append(r["ns"])
                if asm_out is not None and "asm_ns" in r:
                    asm_out.setdefault(r["name"], []).append(r["asm_ns"])
        return vals

    def best(vals: dict[str, list[float]], n: str) -> float | None:
        xs = vals.get(n) or []
        return min(xs) if xs else None

    asm_vals: dict[str, list[float]] = {}
    xl = timed("bench_xl.exe", asm_vals)
    cb = timed("bench_c_base.exe")
    ce = timed("bench_c_eq.exe")
    cpp = timed("bench_cpp.exe")
    cn = timed("bench_c_native.exe") if native_ok else {}

    print("[5/5] report ...")
    rows = []
    for m in manifest:
        n = m["name"]
        par = parity.get(n, {})
        x, c0, ceq, cppv, asmv, cnat = (best(xl, n), best(cb, n), best(ce, n),
                                       best(cpp, n), best(asm_vals, n), best(cn, n))
        xs = xl.get(n) or []
        rows.append({
            "name": n,
            "xl_ns": x,
            "c_ns": c0,
            "c_eq_ns": ceq,
            "cpp_ns": cppv,
            "asm_ns": asmv,
            "c_native_ns": cnat,
            "speedup_base": (c0 / x) if x and c0 else None,
            "speedup_eq": (ceq / x) if x and ceq else None,
            "speedup_cpp": (cppv / x) if x and cppv else None,
            "speedup_asm": (asmv / x) if x and asmv else None,
            "speedup_native": (cnat / x) if x and cnat else None,
            "xl_spread": ((max(xs) - min(xs)) / min(xs)) if len(xs) > 1 and min(xs) else None,
            "max_rel": par.get("max_rel"),
            "max_abs": par.get("max_abs"),
            "mismatch": par.get("mismatch"),
            "ok": par.get("ok"),
        })
    (BUILD / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def fmt(x):
        return "-" if x is None else f"{x:.2f}"

    def geo(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0

    sp = [r["speedup_base"] for r in rows if r["speedup_base"]]
    spe = [r["speedup_eq"] for r in rows if r["speedup_eq"]]
    spc = [r["speedup_cpp"] for r in rows if r["speedup_cpp"]]
    spa = [r["speedup_asm"] for r in rows if r["speedup_asm"]]
    spn = [r["speedup_native"] for r in rows if r["speedup_native"]]
    wins = sum(1 for x in sp if x > 1.0)
    winse = sum(1 for x in spe if x > 1.0)
    winsc = sum(1 for x in spc if x > 1.0)
    winsa = sum(1 for x in spa if x > 1.0)
    winsn = sum(1 for x in spn if x > 1.0)
    fails = [r["name"] for r in rows if r["ok"] is False]
    near = [r["name"] for r in rows if r["speedup_base"] is not None and r["speedup_base"] < 1.05]
    approx = [r["name"] for r in rows if r["max_rel"] is not None and r["max_rel"] > 0]
    spreads = sorted(r["xl_spread"] for r in rows if r["xl_spread"] is not None)
    med_spread = spreads[len(spreads) // 2] if spreads else 0.0

    def provenance() -> list[str]:
        def out(cmd: list[str]) -> str:
            return subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                                  text=True).stdout.strip()
        commit = out(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
        dirty = " (dirty)" if out(["git", "status", "--porcelain"]) else ""
        gcc = out(["gcc", "--version"]).splitlines()
        return [
            f"- Date: {datetime.datetime.now():%Y-%m-%d %H:%M}",
            f"- Commit: `{commit}`{dirty}",
            f"- Compiler: {gcc[0] if gcc else 'gcc'}",
            f"- Machine: {platform.processor() or platform.machine()}, "
            f"{platform.system()}, {os.cpu_count()} logical CPUs",
        ]

    lines = ["# XL 50-kernel benchmark results", "",
             "Generated by `xeno-lang/bench/run_bench.py`. Raw data: `bench/build/results.json`.", "",
             "## Provenance", "", *provenance(),
             f"- XL flags: `{' '.join(xl_flags)}`",
             "- C baselines: `-O2` (the language claim), the same flags as XL (equal-flags), "
             "the same source through g++ (C++), and `-O3 -march=native -ffast-math "
             "-fno-tree-vectorize -fno-tree-slp-vectorize` (native control)",
             f"- Assembly baseline: hand-written AVX2 inline asm for {len(ASM_KERNELS)} kernels "
             f"({', '.join(sorted(ASM_KERNELS))}), checked against the C reference in tests/test_asm.c",
             f"- Timings: median of {args.trials} batched runs after 5 warmups, min across "
             f"{args.rounds} process rounds", "",
             "| # | Kernel | XL ns | C -O2 | C eq | C++ | asm | C native | x vs -O2 | x vs eq | x vs C++ | x vs asm | x vs native | spread | max abs | max rel | parity |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i, r in enumerate(rows, 1):
        max_rel = "-" if r["max_rel"] is None else f"{r['max_rel']:.2e}"
        max_abs = "-" if r["max_abs"] is None else f"{r['max_abs']:.2e}"
        parity = "PASS" if r["ok"] else ("FAIL" if r["ok"] is not None else "n/a")
        spread = "-" if r["xl_spread"] is None else f"{r['xl_spread'] * 100:.0f}%"
        lines.append(f"| {i} | `{r['name']}` | {r['xl_ns'] or 0:.1f} | {r['c_ns'] or 0:.1f} | "
                     f"{r['c_eq_ns'] or 0:.1f} | {r['cpp_ns'] or 0:.1f} | {r['asm_ns'] or 0:.1f} | "
                     f"{r['c_native_ns'] or 0:.1f} | {fmt(r['speedup_base'])} | "
                     f"{fmt(r['speedup_eq'])} | {fmt(r['speedup_cpp'])} | {fmt(r['speedup_asm'])} | "
                     f"{fmt(r['speedup_native'])} | {spread} | {max_abs} | {max_rel} | {parity} |")
    lines += ["", "## Summary", "",
              f"- Kernels: **{len(rows)}**",
              f"- Parity failures: **{len(fails)}**" + (f" ({', '.join(fails)})" if fails else ""),
              f"- Beats C `-O2`: **{wins}/{len(sp)}** (geomean **{geo(sp):.2f}x**)",
              f"- Beats C with the same flags as XL: **{winse}/{len(spe)}** (geomean **{geo(spe):.2f}x**)",
              f"- Beats C++ (same source, g++): **{winsc}/{len(spc)}** (geomean **{geo(spc):.2f}x**)",
              f"- Beats hand-written AVX2 asm (subset): **{winsa}/{len(spa)}** (geomean **{geo(spa):.2f}x**)",
              f"- Beats C native: **{winsn}/{len(spn)}** (geomean **{geo(spn):.2f}x**)",
              f"- Run-to-run spread (min..max over {args.rounds} rounds): median **{med_spread * 100:.0f}%**",
              "",
              "## Caveats",
              "",
              f"- Near-ties vs C `-O2` (<1.05x, treat as noise): {', '.join(near) if near else 'none'}.",
              "- The native control has autovectorization disabled on purpose, to isolate scalar "
              "code quality; a hand-vectorized C kernel could close the gap.",
              "- Kernels with a non-zero max rel err use vectorizable fast-math primitives "
              "(`exp_fast`/`tanh_fast`/`gelu_fast`) instead of libm: "
              + (", ".join(approx) if approx else "none") + ".",
              "- Parity is per element (abs <= 1e-5 or rel <= tol), matching NaNs count as equal, "
              "and it runs on the XL build that is timed (XL at the timed flags, C reference at -O2).",
              ""]
    (report).write_text("\n".join(lines), encoding="utf-8")
    print(f"      wins vs C -O2: {wins}/{len(sp)}  geomean {geo(sp):.2f}x")
    print(f"      wins vs C equal flags: {winse}/{len(spe)}  geomean {geo(spe):.2f}x")
    print(f"      wins vs C++: {winsc}/{len(spc)}  geomean {geo(spc):.2f}x")
    print(f"      wins vs asm subset: {winsa}/{len(spa)}  geomean {geo(spa):.2f}x")
    print(f"      wins vs native: {winsn}/{len(spn)}  geomean {geo(spn):.2f}x")
    print(f"      parity failures: {len(fails)}")
    print(f"      median run-to-run spread: {med_spread * 100:.0f}%")
    print(f"      wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
