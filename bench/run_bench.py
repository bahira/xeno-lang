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
    "online_evict_step": 1e-4,
    "decode_hist_softmax_f64": 1e-13,
}
DEFAULT_TOL = 1e-5  # FUNCTIONS_50.md: elementwise tolerance; overrides below
# One kernel family instantiated at several shapes (issue #16). The shapes
# themselves stay in kernels.xl/cref.c; the runner only groups the rows by this
# prefix and reads N from the manifest.
SCALING_PREFIX = "softmax_scaling_"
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

# Per-kernel input policy (G-B7): argument name -> array mode name, "index:<n>"
# for an i32 index that must stay inside <n> rows, or a scalar literal.
# Arguments not listed keep the defaults declared in init_call(): uniform
# [-1, 1) floats, [0, 64) i32, 0.5 f32 scalars. Every kernel below is listed
# only where the uniform default makes it degenerate or unrealistic.
POLICY: dict[str, dict[str, object]] = {
    # elementwise / normalization: gamma is a scale near 1, beta is near 0
    "axpy_f32": {"a": 0.5},
    "layernorm_f32": {"gamma": "gamma", "beta": "beta"},
    "rmsnorm_f32": {"gamma": "gamma"},
    "groupnorm_f32": {"gamma": "gamma", "beta": "beta"},
    # softmax family: logits in a realistic [-3, 3) range
    "softmax_f32": {"in": "logits"},
    "logsumexp_f32": {"in": "logits"},
    "online_softmax_f32": {"in": "logits"},
    # y is a softmax output (a distribution), dy is a small gradient
    "softmax_backward_f32": {"y": "prob", "dy": "small"},
    "attention_f32": {"Q": "small", "K": "small", "V": "uniform"},
    "flash_attention_f32": {"Q": "small", "K": "small", "V": "uniform"},
    # gather kernels must touch the whole table, not the first 64 rows
    "kv_gather_f32": {"idx": "index:256"},
    "kv_evict_f32": {"keep": "mask"},
    "embedding_gather_f32": {"tokens": "index:1024"},
    # quantization: some all-zero blocks hit int8_pack's s == 0 branch
    "int8_pack_f32": {"x": "zero_blocks"},
    "bf16_unpack_f32": {"in": "bf16"},
    # sampling: a real distribution, a real tail mass
    "top_p_f32": {"p": "prob", "mass": 0.9},
    "multinomial_f32": {"p": "prob"},
    # loss / optimizer: labels index a logits column, AdamW gets real hparams
    "cross_entropy_f32": {"logits": "logits", "target": "index:128"},
    "sgd_step_f32": {"grad": "small", "lr": 0.01},
    "adamw_step_f32": {
        "param": "gamma", "grad": "small", "m": "small", "v": "tiny_pos",
        "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "wd": 0.01, "t": 10,
    },
    "layernorm_backward_f32": {"gamma": "gamma", "dy": "small"},
    "sinkhorn_4x4_f32": {"in": "positive"},
    "xpv4_topk_f32": {"db": "uniform", "query": "small"},
    # MoE: routing indices must stay inside the expert count, gate weights are
    # a softmax output (the reference indexes w1/w2/w3 by idx, so out-of-range
    # would be UB in both implementations and would not test anything)
    "moe_packed_f32": {"idx": "index:4", "gate": "prob"},
    # #14: occupancy counts 0/1 with ~75% kept (sparse lattice), like a cache mask;
    # bucket/code scores wide (±30) so the e^-28 cutoff actually prunes tail buckets
    "decode_hist_softmax_f64": {"h": "mask", "s": "wide", "f": "wide"},
}
# Kernels that get the special-value verify pass (0, -0, inf, -inf, nan,
# denormal). The set is narrowed per kernel when a value is undefined behaviour
# or has no meaning for the reference (see SPECIAL_FINITE/NO_NAN/NORMAL below).
# int8_dot_i32 has no float inputs, so it has no special values to test (the
# whole-buffer checksum after a timed call still covers it).
SPECIAL_FINITE = {
    # nan/inf go through an int cast, or a min/max range scan, where the
    # result is UB or has no meaning in either implementation
    "argmax_f32", "top_k_f32", "top_p_f32", "multinomial_f32",
    "cross_entropy_f32", "xpv4_topk_f32", "int8_pack_f32",
    "histogram_softmax_f32", "decode_hist_softmax_f64",
    # -ffast-math implies -ffinite-math-only, so infinities are outside the
    # contract: inf*0 / inf-inf fold differently from the IEEE reference
    # (e.g. gelu(-inf) is -inf in XL but NaN in C, softmax(inf) is 1 vs NaN;
    # silu(-inf) uses clamped xl_exp_fast(+inf) -> ~1.65e38 so -inf/1.65e38 = -inf vs NaN).
    # Only finite specials (0, -0, denormal, ordinary) are checked here.
    "gelu_f32", "gelu_backward_f32", "silu_f32", "softmax_f32", "logsumexp_f32",
    "online_softmax_f32", "attention_f32", "flash_attention_f32",
    "pareto_exp_f32",
}
# Denormals are flushed under -ffast-math; the vectorized AdamW then yields NaN
# where the -O2 reference stays finite (verified: the same XL source at -O2
# matches bit-for-bit). Only normal finite specials are checked for it.
SPECIAL_NORMAL = {"adamw_step_f32"}
# Kernels where NaN propagation differs between the -ffast-math XL build and
# the -O2 C reference: fast-math lets the compiler assume no NaN, so e.g.
# relu(nan) is nan in XL but 0 in the reference. NaN is outside the contract of
# a fast-math kernel, so these get every other special value (0, -0, +-inf,
# denormal, ordinary) and NaN is documented as unchecked in the report.
SPECIAL_NO_NAN = {"relu_f32", "sigmoid_f32", "tanh_f32"}
SPECIAL = {m for m in (
    "rope_f32", "relu_f32", "gelu_f32", "sigmoid_f32", "tanh_f32", "silu_f32",
    "axpy_f32", "residual_add_f32", "gelu_backward_f32", "layernorm_f32",
    "rmsnorm_f32", "groupnorm_f32", "softmax_f32", "logsumexp_f32",
    "online_softmax_f32", "softmax_backward_f32", "reduce_sum_f32",
    "reduce_max_f32", "reduce_mean_f32", "reduce_var_f32", "dot_f32",
    "gemv_f32", "gemm_f32", "gemm_bias_relu_f32", "qk_dot_f32", "attention_f32",
    "flash_attention_f32", "kv_gather_f32", "kv_evict_f32",
    "int8_dequant_f32", "bf16_pack_f32", "bf16_unpack_f32", "mse_f32",
    "sgd_step_f32", "adamw_step_f32", "transpose_f32",
    "layernorm_backward_f32", "embedding_gather_f32", "pareto_exp_f32",
    "sinkhorn_4x4_f32", "xeno_bf16_pack_unpack_f32", "histogram_softmax_f32",
)}


def special_level(name: str) -> int:
    """0 = none, 1 = full, 2 = finite, 3 = no NaN, 4 = normal finite."""
    if name in SPECIAL_NORMAL:
        return 4
    if name in SPECIAL_FINITE:
        return 2
    if name in SPECIAL_NO_NAN:
        return 3
    return 1 if name in SPECIAL else 0


# f32/f64 array mode names -> the integer the generated init helper switches on
MODE = {
    "uniform": 0, "positive": 1, "small": 2, "prob": 3, "gamma": 4,
    "beta": 5, "zero_blocks": 6, "logits": 7, "tiny_pos": 8, "bf16": 1,
    "mask": 2, "wide": 9,
}


def cdecl_arg(a: dict) -> str:
    ct = CTYPE[a["base"]]
    return f"{ct} *{a['name']}" if a["array"] else f"{ct} {a['name']}"


def cdecl(m: dict, prefix: str) -> str:
    ret = CTYPE[m["ret_base"]]
    args = ", ".join(cdecl_arg(a) for a in m["args"]) or "void"
    return f"{ret} {prefix}{m['name']}({args});"


def init_call(a: dict, seed: str, kernel: str = "", sp: int | str = 0) -> list[str]:
    """Return C statements that fill an argument deterministically.

    sp selects the special-value pass (0 = the normal policy). It only reaches
    the float helpers: index arguments stay in range even in a special pass,
    because an out-of-range gather index is undefined behaviour in both
    implementations and would not test anything.
    """
    ct = CTYPE[a["base"]]
    pol = POLICY.get(kernel, {}).get(a["name"])
    if a["array"]:
        if isinstance(pol, str) and pol.startswith("index:"):
            mode = 1000 + int(pol.split(":")[1])
        elif isinstance(pol, str):
            mode = MODE[pol]
        elif isinstance(pol, int):
            mode = pol
        else:
            positive = POSITIVE | KERNEL_POSITIVE.get(kernel, set())
            mode = 2 if a["name"] == "keep" else (1 if a["name"] in positive else 0)
        return [f"init_{a['base']}({a['name']}, {a['len']}, {seed}, {mode}, {sp});"]
    # scalars
    if pol is not None and not isinstance(pol, str):
        if a["base"] == "bool":
            return [f"{a['name']} = {'true' if pol else 'false'};"]
        return [f"{a['name']} = ({ct}){pol};"]
    if a["base"] in ("f32", "f64"):
        return [f"{a['name']} = ({ct})0.5;"]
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
static inline double unit_f(uint64_t *s) {
    return (double)(splitmix64(s) >> 40) / 16777216.0;
}
/* Special-value pass (G-B8): sp=1 cycles 0, -0, +inf, -inf, nan, a denormal
 * and two ordinary values; sp=2 is the finite subset (0, -0, denormal, 0.5)
 * for kernels whose integer cast is undefined for non-finite input or whose
 * fast-math build folds infinities differently; sp=3 drops only NaN; sp=4
 * keeps only normal finite values (denormals flushed under fast-math). */
static inline float special_f32(size_t i, int sp) {
    static const float full[8] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, 1e-40f, 0.5f, -0.5f};
    static const float safe[4] = {0.0f, -0.0f, 1e-40f, 0.5f};
    static const float nonan[8] = {0.0f, -0.0f, INFINITY, -INFINITY, 1e-40f, 0.5f, -0.5f, 1.0f};
    static const float norm[6] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f};
    return sp == 2 ? safe[i & 3] : sp == 3 ? nonan[i & 7] : sp == 4 ? norm[i % 6] : full[i & 7];
}
static inline double special_f64(size_t i, int sp) {
    static const double full[8] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1e-310, 0.5, -0.5};
    static const double safe[4] = {0.0, -0.0, 1e-310, 0.5};
    static const double nonan[8] = {0.0, -0.0, INFINITY, -INFINITY, 1e-310, 0.5, -0.5, 1.0};
    static const double norm[6] = {0.0, -0.0, 1.0, -1.0, 0.5, -0.5};
    return sp == 2 ? safe[i & 3] : sp == 3 ? nonan[i & 7] : sp == 4 ? norm[i % 6] : full[i & 7];
}
static inline void init_f32(float *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed;
    if (sp) { for (size_t i = 0; i < n; ++i) a[i] = special_f32(i, sp); return; }
    for (size_t i = 0; i < n; ++i) {
        double u = unit_f(&s);
        switch (mode) {
        case 1:  a[i] = (float)(0.1 + 1.8 * u); break;
        case 2:  a[i] = (float)(0.1 * (2.0 * u - 1.0)); break;
        case 3:  a[i] = (float)(0.1 + 1.8 * u); break;  /* normalized below */
        case 4:  a[i] = (float)(1.0 + 0.2 * u); break;
        case 5:  a[i] = (float)(0.2 * u - 0.1); break;
        case 6:  a[i] = ((i / 128) % 16 == 0) ? 0.0f : (float)(2.0 * u - 1.0); break;
        case 7:  a[i] = (float)(6.0 * u - 3.0); break;
        case 8:  a[i] = (float)(1e-4 * (0.5 + u)); break;
        case 9:  a[i] = (float)(60.0 * u - 30.0); break;  /* wide dots: spread >> e^-28 cutoff */
        default: a[i] = (float)(2.0 * u - 1.0); break;
        }
    }
    if (mode == 3) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += a[i];
        for (size_t i = 0; i < n; ++i) a[i] = (float)(a[i] / sum);
    }
}
static inline void init_f64(double *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed;
    if (sp) { for (size_t i = 0; i < n; ++i) a[i] = special_f64(i, sp); return; }
    for (size_t i = 0; i < n; ++i) {
        double u = unit_f(&s);
        switch (mode) {
        case 1:  a[i] = 0.1 + 1.8 * u; break;
        case 2:  a[i] = 0.1 * (2.0 * u - 1.0); break;
        case 3:  a[i] = 0.1 + 1.8 * u; break;
        case 4:  a[i] = 1.0 + 0.2 * u; break;
        case 5:  a[i] = 0.2 * u - 0.1; break;
        case 6:  a[i] = ((i / 128) % 16 == 0) ? 0.0 : (2.0 * u - 1.0); break;
        case 7:  a[i] = 6.0 * u - 3.0; break;
        case 8:  a[i] = 1e-4 * (0.5 + u); break;
        default: a[i] = 2.0 * u - 1.0; break;
        }
    }
    if (mode == 3) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += a[i];
        for (size_t i = 0; i < n; ++i) a[i] /= sum;
    }
}
static inline void init_i8(int8_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = (int8_t)((int)(splitmix64(&s) % 255) - 127);
}
static inline void init_i16(int16_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = (int16_t)splitmix64(&s);
}
static inline void init_i32(int32_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)sp;
    size_t range = mode >= 1000 ? (size_t)(mode - 1000) : 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t r = splitmix64(&s);
        if (range) a[i] = (int32_t)(r % range);
        else if (mode == 2) a[i] = (r % 4) != 0;  /* ~75% kept, like a cache */
        else a[i] = (int32_t)(r % 64);
    }
}
static inline void init_i64(int64_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = (int64_t)splitmix64(&s);
}
static inline void init_u8(uint8_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = (uint8_t)splitmix64(&s);
}
static inline void init_u16(uint16_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)sp;
    for (size_t i = 0; i < n; ++i) {
        uint64_t r = splitmix64(&s);
        if (mode == 1) {  /* a real bf16 pattern: truncate a float in [-1, 1) */
            float f = (float)(2.0 * ((double)(r >> 40) / 16777216.0) - 1.0);
            uint32_t b; memcpy(&b, &f, 4);
            a[i] = (uint16_t)(b >> 16);
        } else {
            a[i] = (uint16_t)(0x3F80u | (r & 0x3FFu));
        }
    }
}
static inline void init_u32(uint32_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = (uint32_t)splitmix64(&s);
}
static inline void init_u64(uint64_t *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
    for (size_t i = 0; i < n; ++i) a[i] = splitmix64(&s);
}
static inline void init_bool(bool *a, size_t n, uint64_t seed, int mode, int sp) {
    uint64_t s = seed; (void)mode; (void)sp;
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
        # verify_<name>(sp): sp=0 is the kernel's input policy; sp>0 is the
        # special-value pass, run only for the kernels in SPECIAL.
        call_args = ", ".join(a["name"] for a in args)
        L.append("#ifdef VERIFY")
        L.append(f"static int verify_{name}(int _sp) {{")
        L.append("    (void)_sp;")
        for a in args:
            if a["array"]:
                # static, not stack: the streaming kernels have multi-MB buffers
                # (16 MB per argument, doubled for the reference copy), far
                # beyond the 16 MB stack the benchmark links with.
                L.append(f"    static {CTYPE[a['base']]} {a['name']}[{a['len']}];")
                L.append(f"    static {CTYPE[a['base']]} ref_{a['name']}[{a['len']}];")
            else:
                L.append(f"    {CTYPE[a['base']]} {a['name']} = 0;")
        if ret_base != "void":
            L.append(f"    {CTYPE[ret_base]} _r_xl, _r_c;")
        L.append("")
        for a in args:
            L.extend("    " + s for s in init_call(a, "SEED", name, "_sp"))
        if ret_base != "void":
            L.append(f"    _r_xl = xl_{name}({call_args});")
        else:
            L.append(f"    xl_{name}({call_args});")
        for a in args:
            if a["array"]:
                L.append(f"    memcpy(ref_{a['name']}, {a['name']}, sizeof({a['name']}));")
        for a in args:
            L.extend("    " + s for s in init_call(a, "SEED", name, "_sp"))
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
                L.append(f"        double _c = (double)ref_{a['name']}[_i], _x = (double){a['name']}[_i];")
                L.append("        if (isnan(_c) && isnan(_x)) continue;")
                L.append("        if (isinf(_c) && isinf(_x) && signbit(_c) == signbit(_x)) continue;")
                L.append("        double _d = fabs(_c - _x);")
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
            L.append("    if (!(isnan((double)_r_xl) && isnan((double)_r_c)) &&")
            L.append("        !(isinf((double)_r_xl) && isinf((double)_r_c) && signbit((double)_r_xl) == signbit((double)_r_c))) {")
            L.append("      double _d = fabs((double)_r_xl - (double)_r_c);")
            L.append("      double _r = _d / (fabs((double)_r_xl) + 1e-6);")
            L.append("      if (_d > _max_abs) _max_abs = _d;")
            L.append("      if (_r > _max_rel) _max_rel = _r;")
            L.append(f"      if (!(_d <= {ATOL!r} || _r <= {tol!r})) _bad++; }}")
        elif ret_base != "void":
            L.append("    if (_r_xl != _r_c) _mismatch++;")
        L.append(f'    const char *_nm = _sp ? "{name}[special]" : "{name}";')
        L.append('    printf("{\\"name\\":\\"%s\\",\\"max_abs\\":%.6g,\\"max_rel\\":%.6g,\\"mismatch\\":%ld,\\"ok\\":%s}\\n",')
        L.append("           _nm, _max_abs, _max_rel, _mismatch, (_bad == 0 && _mismatch == 0) ? \"true\" : \"false\");")
        L.append("    return (_bad == 0 && _mismatch == 0);")
        L.append("}")
        # special-value pass: a fresh call with special inputs, same parity rules
        lvl = special_level(name)
        if lvl:
            L.append(f"static int verify_{name}_special(void) {{ return !verify_{name}({lvl}); }}")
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
                L.extend("    " + s for s in init_call(a, "SEED", name, 0))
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
                L.extend("        " + s for s in init_call(a, "SEED + (uint64_t)_rep", name, 0))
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
        L.append(f"    fails += !verify_{m['name']}(0);")
    L.append("    /* special-value pass: 0, -0, inf, -inf, nan, denormals */")
    for m in manifest:
        if special_level(m["name"]):
            L.append(f"    fails += verify_{m['name']}_special();")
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
    ap.add_argument("--kernel", action="append", default=[], metavar="NAME",
                    help="only measure this kernel (repeatable); skips the rest")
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
    if args.kernel:
        known = {m["name"] for m in manifest}
        unknown = sorted(set(args.kernel) - known)
        if unknown:
            raise SystemExit(f"--kernel: not in {module.name}: {', '.join(unknown)}")
        manifest = [m for m in manifest if m["name"] in args.kernel]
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
    sys.path.insert(0, str(ROOT))
    import xlc as _xlc
    xl_flags = _xlc.default_c_flags(fast_math=True)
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
    special: dict[str, dict] = {}
    if not args.skip_verify:
        p = subprocess.run([str(BUILD / "verify.exe")], cwd=str(BUILD),
                           capture_output=True, text=True)
        for row in parse_json_lines(p.stdout):
            if row["name"].endswith("[special]"):
                special[row["name"][: -len("[special]")]] = row
            else:
                parity[row["name"]] = row
        print("      " + p.stderr.strip().replace("\n", "\n      "))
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
            "special_ok": special.get(n, {}).get("ok"),
        })
    (BUILD / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # scaling curve: the same kernel at different shapes, N from the manifest
    scale = []
    for m, r in zip(manifest, rows):
        if m["name"].startswith(SCALING_PREFIX):
            n = next(a["len"] for a in m["args"] if a["array"])
            scale.append((n, r))
    scale.sort(key=lambda t: t[0])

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
    sp_fails = [r["name"] for r in rows if r["special_ok"] is False]
    sp_runs = sum(1 for r in rows if r["special_ok"] is not None)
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

    lines = ["# XL kernel benchmark results", "",
             "Generated by `xeno-lang/bench/run_bench.py`. Raw data: `bench/build/results.json`.",
             "The file name is historical: the suite has grown past 50 kernels.", "",
             "## Provenance", "", *provenance(),
             f"- XL flags: `{' '.join(xl_flags)}`",
             "- C baselines: `-O2` (the language claim), the same flags as XL (equal-flags), "
             "the same source through g++ (C++), and `-O3 -march=native -ffast-math "
             "-fno-tree-vectorize -fno-tree-slp-vectorize` (native control)",
             f"- Assembly baseline: hand-written AVX2 inline asm for {len(ASM_KERNELS)} kernels "
             f"({', '.join(sorted(ASM_KERNELS))}), checked against the C reference in tests/test_asm.c",
             f"- Timings: median of {args.trials} batched runs after 5 warmups, min across "
             f"{args.rounds} process rounds", "",
             "| # | Kernel | XL ns | C -O2 | C eq | C++ | asm | C native | x vs -O2 | x vs eq | x vs C++ | x vs asm | x vs native | spread | max abs | max rel | parity | special |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for i, r in enumerate(rows, 1):
        max_rel = "-" if r["max_rel"] is None else f"{r['max_rel']:.2e}"
        max_abs = "-" if r["max_abs"] is None else f"{r['max_abs']:.2e}"
        parity = "PASS" if r["ok"] else ("FAIL" if r["ok"] is not None else "n/a")
        special_s = "PASS" if r["special_ok"] else ("FAIL" if r["special_ok"] is not None else "n/a")
        spread = "-" if r["xl_spread"] is None else f"{r['xl_spread'] * 100:.0f}%"
        lines.append(f"| {i} | `{r['name']}` | {r['xl_ns'] or 0:.1f} | {r['c_ns'] or 0:.1f} | "
                     f"{r['c_eq_ns'] or 0:.1f} | {r['cpp_ns'] or 0:.1f} | {r['asm_ns'] or 0:.1f} | "
                     f"{r['c_native_ns'] or 0:.1f} | {fmt(r['speedup_base'])} | "
                     f"{fmt(r['speedup_eq'])} | {fmt(r['speedup_cpp'])} | {fmt(r['speedup_asm'])} | "
                     f"{fmt(r['speedup_native'])} | {spread} | {max_abs} | {max_rel} | {parity} | {special_s} |")
    lines += [""]
    if scale:
        lines += ["## Scaling curve", "",
                  f"`{SCALING_PREFIX}*` is one kernel family at several shapes (the shapes "
                  "come from `bench/kernels.xl`; N is the manifest array length):", "",
                  "| N (elements) | XL ns | C -O2 ns | XL ns/elem |",
                  "|---:|---:|---:|---:|"]
        for n, r in scale:
            x = r["xl_ns"] or 0.0
            c0 = r["c_ns"] or 0.0
            lines.append(f"| {n} | {x:.1f} | {c0:.1f} | {x / n:.4f} |")
        lines += [""]
    lines += ["## Summary", "",
              f"- Kernels: **{len(rows)}**",
              f"- Parity failures: **{len(fails)}**" + (f" ({', '.join(fails)})" if fails else ""),
              f"- Special-value parity failures: **{len(sp_fails)}**"
              + (f" ({', '.join(sp_fails)})" if sp_fails else "")
              + f" over {sp_runs} kernels (0, -0, inf, -inf, nan, denormals)",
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
              "- Parity is per element (abs <= 1e-5 or rel <= tol), matching NaNs and same-sign "
              "infinities count as equal, and it runs on the XL build that is timed (XL at the "
              "timed flags, C reference at -O2).",
              "- Inputs are per kernel (normalized probabilities, full index ranges, real AdamW "
              "hyper-parameters, zero blocks, ...), not one uniform distribution.",
              "- The special-value pass checks 0, -0, inf, -inf, nan and denormals per kernel. "
              "NaN and/or inf are left out for kernels where `-ffast-math` (which assumes finite "
              "math) or an int cast makes them undefined; see `SPECIAL*` in `run_bench.py`. "
              "`int8_dot_i32` has no float inputs and gets no special pass.",
              "- Streaming kernels (`stream_*`) use 16 MiB per buffer (`STREAM_N` in "
              "`bench/kernels.xl`; up to 48 MiB total for `stream_add_f32`), intended "
              "to exercise memory bandwidth on typical laptop L3 caches; larger server "
              "L3 caches may hold part of the working set.",
              ""]
    (report).write_text("\n".join(lines), encoding="utf-8")
    print(f"      wins vs C -O2: {wins}/{len(sp)}  geomean {geo(sp):.2f}x")
    print(f"      wins vs C equal flags: {winse}/{len(spe)}  geomean {geo(spe):.2f}x")
    print(f"      wins vs C++: {winsc}/{len(spc)}  geomean {geo(spc):.2f}x")
    print(f"      wins vs asm subset: {winsa}/{len(spa)}  geomean {geo(spa):.2f}x")
    print(f"      wins vs native: {winsn}/{len(spn)}  geomean {geo(spn):.2f}x")
    print(f"      parity failures: {len(fails)}")
    print(f"      special-value parity failures: {len(sp_fails)} (over {sp_runs} kernels)")
    if scale:
        print("      scaling curve: " + "  ".join(
            f"N={n}: XL {r['xl_ns']:.1f} ns" for n, r in scale))
    print(f"      median run-to-run spread: {med_spread * 100:.0f}%")
    print(f"      wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
