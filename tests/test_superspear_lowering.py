"""Tests for bahira/superspear -> xeno-lang auto-lowering bridge (bahira/xeno#73, SSS #7)."""
from __future__ import annotations

import json
import math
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
from xlc_core import eval_superspear_ast, lower_superspear_to_xl  # noqa: E402

# Real-world style acoustic A-weighting subtree + multi-op coverage
A_WEIGHT_LEDGER = {
    "taskId": "a_weighting_lite",
    "tree": {
        "o": "add",
        "c": [
            {
                "o": "mul",
                "c": [
                    {"o": "const", "v": 8.94351},
                    {
                        "o": "log",
                        "c": [
                            {
                                "o": "pdiv",
                                "c": [
                                    {"o": "mul", "c": [{"o": "sq", "c": [{"o": "var", "n": "x"}]}, {"o": "sq", "c": [{"o": "var", "n": "x"}]}]},
                                    {"o": "sqrt", "c": [{"o": "add", "c": [{"o": "sq", "c": [{"o": "var", "n": "x"}]}, {"o": "const", "v": 424.36}]}]},
                                ],
                            }
                        ],
                    },
                ],
            },
            {"o": "const", "v": 0.057611},
        ],
    },
}

MULTI_OP_LEDGER = {
    "taskId": "multi_op_demo",
    "tree": {
        "o": "add",
        "c": [
            {"o": "tanh", "c": [{"o": "mul", "c": [{"o": "var", "n": "x"}, {"o": "const", "v": 0.7}]}]},
            {
                "o": "sub",
                "c": [
                    {"o": "max", "c": [{"o": "relu", "c": [{"o": "var", "n": "y"}]}, {"o": "exp", "c": [{"o": "neg", "c": [{"o": "abs", "c": [{"o": "var", "n": "x"}]}]}]}]},
                    {"o": "min", "c": [{"o": "erf", "c": [{"o": "var", "n": "y"}]}, {"o": "const", "v": 0.5}]},
                ],
            },
        ],
    },
    "fast": {"deploy": True},
    "fastTree": {
        "o": "add",
        "c": [
            {"o": "tanh", "c": [{"o": "var", "n": "x"}]},
            {"o": "relu", "c": [{"o": "var", "n": "y"}]},
        ],
    },
}


def test_superspear_cli_lowering_c99_wasm_cuda_wgsl():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        jpath = tdir / "a_weight.json"
        mpath = tdir / "multi.json"
        jpath.write_text(json.dumps(A_WEIGHT_LEDGER), encoding="utf-8")
        mpath.write_text(json.dumps(MULTI_OP_LEDGER), encoding="utf-8")

        # Lower a_weighting_lite to C99 + manifest + saved .xl via CLI
        c_out = tdir / "aw.c"
        xl_out = tdir / "aw.xl"
        man_out = tdir / "aw.json"
        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(jpath), "--from-superspear",
             "--spear-n", "8", "--emit-xl", str(xl_out), "--manifest", str(man_out), "-o", str(c_out)],
            check=True,
        )
        man = json.loads(man_out.read_text(encoding="utf-8"))
        assert man[0]["name"] == "spear_a_weighting_lite"
        assert man[0]["no_alloc"] is True and man[0]["no_io"] is True
        xl_txt = xl_out.read_text(encoding="utf-8")
        assert "@no_alloc" in xl_txt and "@no_io" in xl_txt

        # Run C99 numerical parity against pure-Python AST oracle
        xs = [1.0, 10.0, 100.0, 500.0, 1000.0, 0.0, -50.0, 2000.0]
        drv = tdir / "drv.c"
        exe = tdir / "drv"
        drv.write_text(
            '#include <stdio.h>\n#include "aw.c"\n'
            'int main(void) {\n'
            f'  float x[8] = {{{",".join(str(v) + "f" for v in xs)}}};\n'
            '  float out[8];\n'
            '  xl_spear_a_weighting_lite(x, out);\n'
            '  for (int i = 0; i < 8; i++) printf("%.8g\\n", (double)out[i]);\n'
            '  return 0;\n}\n',
            encoding="utf-8",
        )
        subprocess.run([cc, "-std=c11", "-O2", "-I", str(ROOT / "runtime"), "-I", str(tdir), str(drv), "-lm", "-o", str(exe)], check=True)
        got = [float(ln) for ln in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip().splitlines()]
        for x, g in zip(xs, got):
            ref = eval_superspear_ast(A_WEIGHT_LEDGER["tree"], {"x": x})
            assert abs(g - ref) <= 1e-4 * max(1.0, abs(ref)), f"x={x}: got={g} ref={ref}"

        # --target all emits C99 + WASM C + CUDA (+ WGSL note for erf)
        all_dir = tdir / "all_out"
        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(mpath), "--from-superspear",
             "--spear-fast", "--spear-n", "8", "--target", "all", "-o", str(all_dir)],
            check=True,
        )
        assert (all_dir / "spear_multi_op_demo.c").is_file()
        assert (all_dir / "spear_multi_op_demo.wasm.c").is_file()
        assert (all_dir / "spear_multi_op_demo.cu").is_file()
        assert (all_dir / "spear_multi_op_demo.wgsl").is_file()

        # Execute WASM32 binary for multi_op_demo (champion tree with erf/tanh/exp/relu/min/max)
        ok_wasm, why = xlc.has_wasm_toolchain()
        node = shutil.which("node")
        if not ok_wasm or not node:
            if os.environ.get("XL_REQUIRE_WASM") == "1":
                pytest.fail(f"WASM toolchain unavailable: {why}")
            pytest.skip(f"WASM toolchain unavailable: {why}")
        xl_multi, meta = lower_superspear_to_xl(MULTI_OP_LEDGER, fast=False, n=8)
        wasm_path = tdir / "multi.wasm"
        winfo = xlc.compile_wasm_binary(xl_multi, str(wasm_path))
        assert winfo["imports"] == 0
        xs2 = [-2.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
        ys2 = [-1.0, 0.0, 0.2, 0.6, 1.0, 2.0, -0.3, 0.8]
        js = f"""
const fs = require("fs");
(async () => {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({json.dumps(str(wasm_path))}), {{}});
  const ex = instance.exports;
  const pX = ex.xl_wasm_alloc(32), pY = ex.xl_wasm_alloc(32), pO = ex.xl_wasm_alloc(32);
  new Float32Array(ex.memory.buffer, pX, 8).set({json.dumps(xs2)});
  new Float32Array(ex.memory.buffer, pY, 8).set({json.dumps(ys2)});
  ex.xl_{meta["fn_name"]}(pX, pY, pO);
  console.log(JSON.stringify(Array.from(new Float32Array(ex.memory.buffer, pO, 8))));
}})();
"""
        wgot = json.loads(subprocess.run([node, "-e", js], check=True, capture_output=True, text=True).stdout)
        for x, y, g in zip(xs2, ys2, wgot):
            ref = eval_superspear_ast(MULTI_OP_LEDGER["tree"], {"x": x, "y": y})
            assert math.isfinite(g) and abs(g - ref) <= 2e-3, f"({x},{y}): got={g} ref={ref}"
