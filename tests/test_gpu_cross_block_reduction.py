"""Cross-block 2-pass GPU reduction tests for CUDA & WGSL (issue #38)."""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = "const N: usize = 64\n@export\nfn scale(a: f32[N], out: f32[N]) -> void {\n  for i in 0..N { out[i] = a[i] * 2.0 }\n}\n"


def test_reduce2pass_codegen_all_ops():
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl = tdir / "k.xl"
        xl.write_text(SRC, encoding="utf-8")
        for target in ("cuda", "wgsl"):
            for op in ("sum", "prod", "max", "min"):
                out = tdir / f"k_{op}.{ 'cu' if target == 'cuda' else 'wgsl' }"
                subprocess.run(
                    [sys.executable, str(ROOT / "xlc_gpu.py"), str(xl),
                     "--target", target, "--reduce2pass", op, "-o", str(out)],
                    check=True,
                )
                txt = out.read_text(encoding="utf-8")
                assert "xl_reduce2pass_pass1" in txt
                assert "xl_reduce2pass_pass2" in txt
                assert "scratch[" in txt
                if op == "prod":
                    assert "*" in txt


def test_reduce2pass_cpu_simulator_multiblock_parity():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    sim = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float combine(int op, float a, float b) {
    if (op == 0) return a + b;
    if (op == 1) return a * b;
    if (op == 2) return a > b ? a : b;
    return a < b ? a : b;
}
static float ident(int op) {
    if (op == 0) return 0.0f;
    if (op == 1) return 1.0f;
    if (op == 2) return -3.4028234e38f;
    return 3.4028234e38f;
}

static float run_2pass(int op, const float *x, int n, int nblocks, int bsize) {
    float *scratch = (float *)malloc((size_t)nblocks * sizeof(float));
    float *smem = (float *)malloc((size_t)bsize * sizeof(float));
    int stride = nblocks * bsize;
    for (int bid = 0; bid < nblocks; bid++) {
        for (int tid = 0; tid < bsize; tid++) {
            float acc = ident(op);
            for (int i = bid * bsize + tid; i < n; i += stride) acc = combine(op, acc, x[i]);
            smem[tid] = acc;
        }
        for (int s = bsize >> 1; s > 0; s >>= 1)
            for (int tid = 0; tid < s; tid++) smem[tid] = combine(op, smem[tid], smem[tid + s]);
        scratch[bid] = smem[0];
    }
    for (int tid = 0; tid < bsize; tid++) {
        float acc = ident(op);
        for (int i = tid; i < nblocks; i += bsize) acc = combine(op, acc, scratch[i]);
        smem[tid] = acc;
    }
    for (int s = bsize >> 1; s > 0; s >>= 1)
        for (int tid = 0; tid < s; tid++) smem[tid] = combine(op, smem[tid], smem[tid + s]);
    float out = smem[0];
    free(scratch); free(smem);
    return out;
}

int main(void) {
    const int N = 1003;
    float x[1003];
    for (int i = 0; i < N; i++) x[i] = 0.5f + (float)((i * 37) % 101) * 0.01f;
    int grids[4] = {1, 4, 17, 64};
    for (int op = 0; op < 4; op++) {
        float ref = ident(op);
        for (int i = 0; i < N; i++) {
            float v = (op == 1) ? (1.0f + 0.0005f * (float)(i % 13)) : x[i];
            x[i] = v;
        }
        for (int i = 0; i < N; i++) ref = combine(op, ref, x[i]);
        for (int g = 0; g < 4; g++) {
            float got = run_2pass(op, x, N, grids[g], 64);
            float rel = fabsf(got - ref) / (fabsf(ref) + 1e-6f);
            if (rel > 1e-4f) {
                fprintf(stderr, "FAIL op=%d grid=%d got=%g ref=%g rel=%g\n", op, grids[g], got, ref, rel);
                return 1;
            }
        }
    }
    printf("PASS 2-pass multi-block simulator (4 ops x 4 grid sizes)\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "sim.c"
        exe = Path(td) / "sim"
        src.write_text(sim, encoding="utf-8")
        subprocess.run([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-lm", "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        assert "PASS" in out
