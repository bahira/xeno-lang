"""Tests for @packed('fitq2'/'exl3'), dp4a_s8, dp4a_u8s8, and fitq2_hash_u32 across C99/WASM32/CUDA/WGSL."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
import xlc_gpu  # noqa: E402

FITQ2_XL = """
const N: usize = 8

@packed("fitq2")
struct Fitq2Block {
  state: u32,
  code: u32,
}

@packed("exl3")
struct Exl3Header {
  scale_bits: u16,
  flags: u8,
}

@no_alloc
@no_io
@packed("fitq2")
@export
fn fitq2_dp4a_eval(a: u32[N], b: u32[N], out_s8: i32[N], out_u8s8: i32[N], out_hash: u32[N]) -> void {
  for i in 0..N {
    out_s8[i] = dp4a_s8(a[i], b[i], 10)
    out_u8s8[i] = dp4a_u8s8(a[i], b[i], -5)
    out_hash[i] = fitq2_hash_u32(a[i], u32(i))
  }
}
"""


def _ref_dp4a_s8(a: int, b: int, acc: int) -> int:
    s = acc
    for k in range(4):
        ba = (a >> (k * 8)) & 0xFF
        bb = (b >> (k * 8)) & 0xFF
        sa = ba - 256 if ba >= 128 else ba
        sb = bb - 256 if bb >= 128 else bb
        s += sa * sb
    return s


def _ref_dp4a_u8s8(a: int, b: int, acc: int) -> int:
    s = acc
    for k in range(4):
        ua = (a >> (k * 8)) & 0xFF
        bb = (b >> (k * 8)) & 0xFF
        sb = bb - 256 if bb >= 128 else bb
        s += ua * sb
    return s


def _ref_fitq2_hash(st: int, lane: int) -> int:
    k0 = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423]
    k1 = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37]
    ph = lane & 3
    k = k1[ph] if (lane & 4) else k0[ph]
    return (st * k) & 0xFFFFFFFF


def test_fitq2_exl3_dp4a_c99_cuda_wgsl_and_wasm():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    c_code, man = xlc.compile_source(FITQ2_XL)
    assert man[0]["packed"] == "fitq2"
    assert man[0]["no_alloc"] is True and man[0]["no_io"] is True
    assert "xl_dp4a_s8" in c_code and "xl_fitq2_hash_u32" in c_code

    cu_code, cu_man = xlc_gpu.compile_gpu_source(FITQ2_XL, target="cuda")
    assert "__dp4a" in cu_code
    assert "xl_fitq2_hash_u32" in cu_code
    assert cu_man[0]["packed"] == "fitq2"

    wgsl_code, wgsl_man = xlc_gpu.compile_gpu_source(FITQ2_XL, target="wgsl")
    assert "xl_dp4a_s8" in wgsl_code and "xl_dp4a_u8s8" in wgsl_code and "xl_fitq2_hash_u32" in wgsl_code
    assert wgsl_man[0]["packed"] == "fitq2"

    a_vals = [0x01020304, 0x80FF017F, 0x12345678, 0xFFFFFFFF, 0x00000000, 0xCAFEBABE, 0x7F7F7F7F, 0x81828384]
    b_vals = [0x01FF02FE, 0x7F80FF01, 0x10203040, 0x01010101, 0x12345678, 0xDEADBEEF, 0x80808080, 0x01020304]
    exp_s8 = [_ref_dp4a_s8(a, b, 10) for a, b in zip(a_vals, b_vals)]
    exp_u8s8 = [_ref_dp4a_u8s8(a, b, -5) for a, b in zip(a_vals, b_vals)]
    exp_h = [_ref_fitq2_hash(a, i) for i, a in enumerate(a_vals)]

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        (tdir / "fitq2.c").write_text(c_code, encoding="utf-8")
        drv = tdir / "drv.c"
        exe = tdir / "drv"
        drv.write_text(
            '#include <stdio.h>\n#include <stdint.h>\n#include "fitq2.c"\n'
            'int main(void) {\n'
            f'  uint32_t a[8] = {{{",".join(str(x) + "u" for x in a_vals)}}};\n'
            f'  uint32_t b[8] = {{{",".join(str(x) + "u" for x in b_vals)}}};\n'
            '  int32_t os[8], ou[8]; uint32_t oh[8];\n'
            '  xl_fitq2_dp4a_eval(a, b, os, ou, oh);\n'
            '  for (int i = 0; i < 8; i++) printf("%d %d %u\\n", os[i], ou[i], oh[i]);\n'
            '  return 0;\n}\n',
            encoding="utf-8",
        )
        subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "runtime"), "-I", str(tdir), str(drv), "-lm", "-o", str(exe)], check=True)
        lines = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip().splitlines()
        for i, ln in enumerate(lines):
            gs, gu, gh = map(int, ln.split())
            assert (gs, gu, gh) == (exp_s8[i], exp_u8s8[i], exp_h[i]), (i, (gs, gu, gh), (exp_s8[i], exp_u8s8[i], exp_h[i]))

        ok_wasm, why = xlc.has_wasm_toolchain()
        node = shutil.which("node")
        if not ok_wasm or not node:
            if os.environ.get("XL_REQUIRE_WASM") == "1":
                pytest.fail(f"WASM toolchain unavailable: {why}")
            pytest.skip(f"WASM toolchain unavailable: {why}")
        wasm_path = tdir / "fitq2.wasm"
        winfo = xlc.compile_wasm_binary(FITQ2_XL, str(wasm_path))
        assert winfo["imports"] == 0
        js = f"""
const fs = require("fs");
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(wasm_path))}), {{}});
  const ex = instance.exports;
  const pA = ex.xl_wasm_alloc(32), pB = ex.xl_wasm_alloc(32);
  const pS = ex.xl_wasm_alloc(32), pU = ex.xl_wasm_alloc(32), pH = ex.xl_wasm_alloc(32);
  new Uint32Array(ex.memory.buffer, pA, 8).set({json.dumps(a_vals)});
  new Uint32Array(ex.memory.buffer, pB, 8).set({json.dumps(b_vals)});
  ex.xl_fitq2_dp4a_eval(pA, pB, pS, pU, pH);
  console.log(JSON.stringify({{
    s8: Array.from(new Int32Array(ex.memory.buffer, pS, 8)),
    u8s8: Array.from(new Int32Array(ex.memory.buffer, pU, 8)),
    h: Array.from(new Uint32Array(ex.memory.buffer, pH, 8)),
  }}));
}})();
"""
        wout = json.loads(subprocess.run([node, "-e", js], check=True, capture_output=True, text=True).stdout)
        assert wout["s8"] == exp_s8
        assert wout["u8s8"] == exp_u8s8
        assert wout["h"] == exp_h
