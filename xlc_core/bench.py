"""Self-contained microbenchmark harness and signed `xlc.bench.v1` receipts."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from .ast_nodes import CTYPE, Fn, Program, Type, XLError
from .bindings import (
    _detect_cc,
    _exported_items,
    _find_dim_params,
    _written_array_params,
    emit_c_header,
)
from .checker import Checker
from .codegen_c import Codegen, generate_with_facts
from .facts import sign_facts_receipt
from .paths import default_simd_flags, find_lib_dir, find_runtime_dir

DEFAULT_BENCH_DIM = 1024
_COMPILER_VERSION = "2.4.0"

_ELEM_BYTES: dict[str, int] = {
    "f32": 4,
    "f64": 8,
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "u64": 8,
    "usize": ctypes.sizeof(ctypes.c_size_t),
    "bool": 1,
}


def parse_dim_specs(specs: Optional[list[str]]) -> dict[str, int]:
    """Parse `['n=4096', 'm=64']` CLI dimension arguments into a dict."""
    out: dict[str, int] = {}
    for raw in specs or []:
        if "=" not in raw:
            raise XLError(f"invalid --dim {raw!r}: expected NAME=INT")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k or not k.isidentifier():
            raise XLError(f"invalid --dim name {k!r}: expected an identifier")
        try:
            iv = int(v.strip(), 0)
        except ValueError:
            raise XLError(f"invalid --dim value {v!r} for {k!r}: expected integer") from None
        if iv < 0:
            raise XLError(f"invalid --dim {k}={iv}: dimension must be >= 0")
        out[k] = iv
    return out


def _select_target_fn(
    prog: Program,
    ck: Checker,
    cg: Codegen,
    fn_name: Optional[str],
    xl_path: str,
) -> tuple[str, list[tuple[str, Type]], Type, Optional[Fn], bool]:
    """Return `(name, params, ret, fn_node, is_exported)`."""
    exported = _exported_items(prog, ck, cg)
    if fn_name is None:
        if not exported:
            raise XLError(f"xlc bench: no @export function found in {xl_path}")
        name, params, ret, fn = exported[0]
        return name, params, ret, fn, True
    for name, params, ret, fn in exported:
        if name == fn_name:
            return name, params, ret, fn, True
    if fn_name in ck.fns:
        params, ret = ck.fns[fn_name]
        fn_node = next((d for d in prog.decls if isinstance(d, Fn) and d.name == fn_name), None)
        return fn_name, params, ret, fn_node, False
    avail = [name for name, _, _, _ in exported]
    raise XLError(f"xlc bench: function {fn_name!r} not found in {xl_path} (exports: {avail})")


def _init_elem_expr(base: str, idx_var: str) -> str:
    if base == "f32":
        return f"(float)(0.5 + (double)({idx_var} % 97u) * 0.01)"
    if base == "f64":
        return f"(0.5 + (double)({idx_var} % 97u) * 0.01)"
    if base == "bool":
        return f"(({idx_var} & 1u) != 0u)"
    return f"({CTYPE[base]})(({idx_var} % 97u) + 1u)"


def _default_scalar_expr(base: str, override: Optional[int]) -> str:
    if base == "f32":
        return f"(float){float(override) if override is not None else 1.5!r}"
    if base == "f64":
        return f"(double){float(override) if override is not None else 1.5!r}"
    if base == "bool":
        val = bool(override) if override is not None else True
        return "true" if val else "false"
    iv = override if override is not None else 1
    return f"({CTYPE[base]}){iv}"


def _emit_bench_driver(
    *,
    fn_name: str,
    params: list[tuple[str, Type]],
    ret: Type,
    fn_node: Optional[Fn],
    is_exported: bool,
    ck: Checker,
    dims: dict[str, int],
    warmup: int,
    iters: int,
    default_dim: int = DEFAULT_BENCH_DIM,
) -> tuple[str, dict[str, int], int]:
    """Generate a self-contained C benchmark harness; return `(driver_c, resolved_dims, bytes_per_call)`."""
    dim_map = _find_dim_params(params)
    written_params = _written_array_params(fn_node, params) if fn_node is not None else set()

    resolved_dims: dict[str, int] = {}
    for dp in dim_map:
        val = int(dims.get(dp, default_dim))
        if val < 0:
            raise XLError(f"xlc bench: dimension {dp!r} must be >= 0, got {val}")
        resolved_dims[dp] = val
    for pn, pt in params:
        if pn in dims and pn not in resolved_dims and not pt.is_array and not pt.ptr:
            if pt.base in ("usize", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"):
                resolved_dims[pn] = int(dims[pn])

    if ret.is_array or ret.ptr or ret.base == "str" or ret.base.startswith("view"):
        raise XLError(f"xlc bench: unsupported return type {ret}")
    if ret.base != "void" and ret.base not in CTYPE and ret.base not in ck.structs:
        raise XLError(f"xlc bench: unsupported return type {ret}")

    lines: list[str] = [
        "#ifndef _POSIX_C_SOURCE",
        "#define _POSIX_C_SOURCE 200809L",
        "#endif",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#ifdef _WIN32",
        "#include <malloc.h>",
        "#include <windows.h>",
        "#else",
        "#include <time.h>",
        "#endif",
        '#include "module.h"' if is_exported else '#include "module.c"',
        "",
        "static void *_xl_alloc64(size_t bytes) {",
        "    size_t sz = bytes > 0u ? ((bytes + 63u) & ~(size_t)63u) : 64u;",
        "#ifdef _WIN32",
        "    void *p = _aligned_malloc(sz, 64u);",
        "    if (!p) { fprintf(stderr, \"xlc bench: allocation failed\\n\"); exit(2); }",
        "#else",
        "    void *p = NULL;",
        "    if (posix_memalign(&p, 64u, sz) != 0 || !p) {",
        "        fprintf(stderr, \"xlc bench: posix_memalign failed\\n\");",
        "        exit(2);",
        "    }",
        "#endif",
        "    memset(p, 0, sz);",
        "    return p;",
        "}",
        "",
        "static void _xl_free64(void *p) {",
        "#ifdef _WIN32",
        "    _aligned_free(p);",
        "#else",
        "    free(p);",
        "#endif",
        "}",
        "",
        "static double _xl_now_ns(void) {",
        "#ifdef _WIN32",
        "    static LARGE_INTEGER freq;",
        "    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);",
        "    LARGE_INTEGER ctr;",
        "    QueryPerformanceCounter(&ctr);",
        "    return (double)ctr.QuadPart * 1e9 / (double)freq.QuadPart;",
        "#else",
        "    struct timespec ts;",
        "    clock_gettime(CLOCK_MONOTONIC, &ts);",
        "    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;",
        "#endif",
        "}",
        "",
        "static volatile uint64_t _xl_bench_sink = 0u;",
        "",
        "int main(void) {",
    ]

    alloc_vars: list[str] = []
    call_args: list[str] = []
    sink_buffers: list[tuple[str, int]] = []
    bytes_per_call = 0

    for pn, pt in params:
        if pt.base == "str" or pt.base.startswith("view"):
            raise XLError(f"xlc bench: unsupported parameter {pn}: {pt}")
        if pt.is_array:
            if pt.base not in _ELEM_BYTES:
                raise XLError(f"xlc bench: unsupported array element type for {pn}: {pt}")
            elem_count = 1
            for d in pt.dims:
                if isinstance(d, int):
                    elem_count *= d
                else:
                    elem_count *= resolved_dims[d]
            elem_bytes = _ELEM_BYTES[pt.base]
            buf_bytes = elem_count * elem_bytes
            bytes_per_call += buf_bytes
            ct = CTYPE[pt.base]
            vname = f"_b_{pn}"
            lines.append(f"    {ct} *{vname} = ({ct} *)_xl_alloc64((size_t){elem_count}u * sizeof({ct}));")
            if elem_count > 0:
                init_expr = _init_elem_expr(pt.base, "_i")
                lines.append(f"    for (size_t _i = 0; _i < (size_t){elem_count}u; _i++) {{ {vname}[_i] = {init_expr}; }}")
            lines.append(f"    {ct} * volatile _vp_{pn} = {vname};")
            alloc_vars.append(vname)
            call_args.append(f"_vp_{pn}")
            if (not written_params or pn in written_params) and buf_bytes > 0:
                sink_buffers.append((vname, buf_bytes))
        elif pt.ptr:
            if pt.base in ck.structs:
                ct = pt.base
            elif pt.base in CTYPE:
                ct = CTYPE[pt.base]
            else:
                raise XLError(f"xlc bench: unsupported pointer parameter {pn}: {pt}")
            vname = f"_b_{pn}"
            lines.append(f"    {ct} *{vname} = ({ct} *)_xl_alloc64(sizeof({ct}));")
            lines.append(f"    {ct} * volatile _vp_{pn} = {vname};")
            alloc_vars.append(vname)
            call_args.append(f"_vp_{pn}")
            sink_buffers.append((vname, 1))
        else:
            if pt.base not in CTYPE:
                raise XLError(f"xlc bench: unsupported scalar parameter {pn}: {pt}")
            ct = CTYPE[pt.base]
            override = resolved_dims.get(pn)
            init = _default_scalar_expr(pt.base, override)
            vname = f"_s_{pn}"
            lines.append(f"    volatile {ct} {vname} = {init};")
            call_args.append(vname)

    call_expr = f"xl_{fn_name}({', '.join(call_args)})"
    if ret.base == "void":
        invoke_stmt = f"{call_expr};"
        ret_sink_decl = ""
        ret_sink_use = ""
    elif ret.base in ck.structs:
        ret_sink_decl = f"    volatile {ret.base} _xl_ret_sink;"
        invoke_stmt = f"_xl_ret_sink = {call_expr};"
        ret_sink_use = (
            "    for (size_t _b = 0; _b < sizeof(_xl_ret_sink); _b++) {\n"
            "        _xl_bench_sink ^= (uint64_t)((const volatile unsigned char *)&_xl_ret_sink)[_b];\n"
            "    }"
        )
    else:
        ret_ct = CTYPE[ret.base]
        ret_sink_decl = f"    volatile {ret_ct} _xl_ret_sink = ({ret_ct})0;"
        invoke_stmt = f"_xl_ret_sink = {call_expr};"
        ret_sink_use = (
            "    for (size_t _b = 0; _b < sizeof(_xl_ret_sink); _b++) {\n"
            "        _xl_bench_sink ^= (uint64_t)((const volatile unsigned char *)&_xl_ret_sink)[_b];\n"
            "    }"
        )

    if ret_sink_decl:
        lines.append(ret_sink_decl)

    sink_touch_lines: list[str] = []
    if ret.base == "void":
        for vname, buf_bytes in sink_buffers[:1]:
            sink_touch_lines.append(
                f"        _xl_bench_sink ^= (uint64_t)((const volatile unsigned char *){vname})[_it % (size_t){buf_bytes}u];"
            )

    lines.extend([
        f"    const int _warmup = {warmup};",
        f"    const int _iters = {iters};",
        "    int _batch = 1;",
        "    double _w0 = _xl_now_ns();",
        "    for (int _w = 0; _w < _warmup; _w++) {",
        f"        {invoke_stmt}",
        "    }",
        "    double _w1 = _xl_now_ns();",
        "    if (_warmup > 0) {",
        "        double _avg = (_w1 - _w0) / (double)_warmup;",
        "        if (_avg < 200.0) {",
        "            int _b = (int)(1000.0 / (_avg > 1.0 ? _avg : 1.0));",
        "            if (_b < 8) _b = 8;",
        "            if (_b > 1024) _b = 1024;",
        "            _batch = _b;",
        "        }",
        "    }",
        "    double *_samples = (double *)malloc((size_t)_iters * sizeof(double));",
        "    if (!_samples) { fprintf(stderr, \"xlc bench: OOM\\n\"); exit(2); }",
        "    for (int _it = 0; _it < _iters; _it++) {",
        "        double _t0 = _xl_now_ns();",
        "        for (int _k = 0; _k < _batch; _k++) {",
        f"            {invoke_stmt}",
        "        }",
        "        double _t1 = _xl_now_ns();",
        "        double _dt = (_t1 - _t0) / (double)_batch;",
        "        _samples[_it] = _dt > 0.0 ? _dt : 0.0;",
        *sink_touch_lines,
        "    }",
    ])
    if ret_sink_use:
        lines.append(ret_sink_use)
    for vname, buf_bytes in sink_buffers:
        lines.append(
            f"    _xl_bench_sink ^= (uint64_t)((const volatile unsigned char *){vname})[(size_t){buf_bytes - 1}u];"
        )
    lines.extend([
        '    printf("{\\"batch\\":%d,\\"sink\\":%llu,\\"samples_ns\\":[", _batch, (unsigned long long)_xl_bench_sink);',
        "    for (int _it = 0; _it < _iters; _it++) {",
        '        if (_it > 0) putchar(\',\');',
        '        printf("%.6f", _samples[_it]);',
        "    }",
        '    printf("]}\\n");',
        "    free(_samples);",
    ])
    for vname in alloc_vars:
        lines.append(f"    _xl_free64({vname});")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines), resolved_dims, bytes_per_call


def bench_xl_program(
    xl_path: str | Path,
    *,
    fn_name: Optional[str] = None,
    dims: Optional[dict[str, int]] = None,
    warmup: int = 20,
    iters: int = 200,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    json_out: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Compile and microbenchmark an XL kernel in a temporary directory; return signed `xlc.bench.v1`."""
    if warmup < 0:
        raise XLError(f"xlc bench: warmup must be >= 0, got {warmup}")
    if iters <= 0:
        raise XLError(f"xlc bench: iters must be >= 1, got {iters}")
    for k, v in (dims or {}).items():
        if int(v) < 0:
            raise XLError(f"xlc bench: dim {k!r} must be >= 0, got {v}")

    import xlc as xlc_mod

    xl_str = os.fspath(xl_path)
    inc = [os.fspath(d) for d in (include_dirs or []) if d]
    lib_dir = str(find_lib_dir())
    if lib_dir not in inc:
        inc.append(lib_dir)

    sources: dict[str, str] = {}
    prog = xlc_mod.load_modules(xl_str, sources, include_dirs=inc)
    c_code, _manifest, facts_report = generate_with_facts(
        prog,
        target="c",
        certs=certs or None,
        require_certs=True,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        source_name=os.path.basename(xl_str),
        compiler_version=_COMPILER_VERSION,
    )

    ck = Checker(prog)
    ck.check()
    cg = Codegen(prog, ck, bounds_check=bounds_check)
    target_name, params, ret, fn_node, is_exported = _select_target_fn(prog, ck, cg, fn_name, xl_str)

    driver_c, resolved_dims, bytes_per_call = _emit_bench_driver(
        fn_name=target_name,
        params=params,
        ret=ret,
        fn_node=fn_node,
        is_exported=is_exported,
        ck=ck,
        dims=dict(dims or {}),
        warmup=warmup,
        iters=iters,
    )

    compiler = _detect_cc(cc)
    rt_dir = find_runtime_dir()
    flags = list(cflags) if cflags is not None else ["-O3", *default_simd_flags(), "-fno-math-errno"]

    with tempfile.TemporaryDirectory(prefix="xl_bench_") as tmp:
        tdir = Path(tmp)
        mc = tdir / "module.c"
        dc = tdir / "driver.c"
        exe = tdir / ("bench.exe" if os.name == "nt" else "bench")
        mc.write_text(c_code, encoding="utf-8")
        dc.write_text(driver_c, encoding="utf-8")

        cmd = [compiler, *flags, f"-I{rt_dir}", f"-I{tdir}"]
        if is_exported:
            mh = tdir / "module.h"
            mh.write_text(
                emit_c_header(prog, ck, header_name="module.h", include_runtime=True),
                encoding="utf-8",
            )
            cmd.extend([str(mc), str(dc)])
        else:
            cmd.append(str(dc))
        cmd.extend(["-o", str(exe)])
        if os.name != "nt":
            cmd.append("-lm")

        cr = subprocess.run(cmd, capture_output=True, text=True)
        if cr.returncode != 0:
            raise XLError(f"xlc bench compile failed:\n{cr.stderr}")

        rr = subprocess.run([str(exe)], capture_output=True, text=True)
        if rr.returncode != 0:
            raise XLError(f"xlc bench run failed (rc={rr.returncode}):\n{rr.stderr}")

    raw_out = json.loads(rr.stdout.strip())
    samples = sorted(float(s) for s in raw_out["samples_ns"])
    n = len(samples)
    if n == 0:
        raise XLError("xlc bench: harness produced no timing samples")
    min_ns = samples[0]
    median_ns = samples[n // 2] if n % 2 == 1 else 0.5 * (samples[n // 2 - 1] + samples[n // 2])
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95_ns = samples[p95_idx]
    gb_per_s = (bytes_per_call / median_ns) if (bytes_per_call > 0 and median_ns > 0.0) else 0.0

    fn_fact = next(
        (f for f in facts_report.get("functions", []) if f.get("name") == target_name),
        None,
    )
    fn_simd = dict(fn_fact["simd"]) if fn_fact and "simd" in fn_fact else {
        "vectorized_loops": 0,
        "scalar_loops": 0,
        "total_for_loops": 0,
        "while_loops": 0,
        "max_lanes": 0,
        "isas": [],
        "used_stream_stores": False,
    }

    root_abs = os.path.abspath(xl_str)
    src_text = sources.get(xl_str)
    if src_text is None:
        for p, s in sources.items():
            if os.path.abspath(p) == root_abs:
                src_text = s
                break
    src_sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest() if src_text is not None else None

    report: dict[str, Any] = {
        "schema": "xlc.bench.v1",
        "xlc_version": _COMPILER_VERSION,
        "source": os.path.basename(xl_str),
        "source_sha256": src_sha,
        "function": target_name,
        "dims": resolved_dims,
        "warmup": warmup,
        "iters": iters,
        "batch": int(raw_out.get("batch", 1)),
        "cc": compiler,
        "cflags": flags,
        "bounds_check": bool(bounds_check),
        "bytes_per_call": bytes_per_call,
        "min_ns": min_ns,
        "median_ns": median_ns,
        "p95_ns": p95_ns,
        "gb_per_s": gb_per_s,
        "vectorized_loops": int(fn_simd.get("vectorized_loops", 0)),
        "scalar_loops": int(fn_simd.get("scalar_loops", 0)),
        "simd": fn_simd,
    }
    signed = sign_facts_receipt(report)
    if json_out is not None:
        out_p = Path(json_out)
        if out_p.parent and not out_p.parent.exists():
            out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")
    return signed
