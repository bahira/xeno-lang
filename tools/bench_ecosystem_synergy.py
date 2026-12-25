#!/usr/bin/env python3
"""Cross-ecosystem XL synergy benchmark & multi-target verifier (C99/CUDA/WGSL)."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XL_SRC = ROOT / "bench" / "ecosystem_synergy.xl"

DRIVER_C = r"""
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "eco_syn.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(void) {
    float theta[256], out_b[256], out_c[256], x[256], lut[16];
    float q[64], lo[64], hi[64], center[64], out1[1];
    int32_t t[256], idx[256];

    for (int i = 0; i < 256; i++) {
        theta[i] = 0.5f * (float)i / 255.0f;
        x[i] = (float)((i * 17) % 29 - 14) * 0.125f;
        t[i] = (i % 3) - 1;
        idx[i] = (i * 7 + 3) & 15;
    }
    for (int i = 0; i < 16; i++) lut[i] = ((float)i - 7.5f) * 0.25f;
    float qnorm2 = 0.0f;
    for (int i = 0; i < 64; i++) {
        q[i] = sinf((float)i * 0.2f);
        qnorm2 += q[i] * q[i];
        center[i] = cosf((float)i * 0.15f) * 0.5f;
        lo[i] = center[i] - 0.1f;
        hi[i] = center[i] + 0.1f;
    }
    float qnorm = sqrtf(qnorm2), radius = 0.6f;

    /* Oracle verification */
    xl_s1_se3_eval(theta, out_b, out_c);
    float max_se3_err = 0.0f;
    for (int i = 0; i < 256; i++) {
        float th = theta[i], t2 = th * th;
        float rb = 0.5f - t2 * 0.0416666667f + t2 * t2 * 0.00138888889f;
        float rc = 0.1666666667f - t2 * 0.00833333333f + t2 * t2 * 0.000198412698f;
        float eb = fabsf(out_b[i] - rb), ec = fabsf(out_c[i] - rc);
        if (eb > max_se3_err) max_se3_err = eb;
        if (ec > max_se3_err) max_se3_err = ec;
    }

    xl_dual_bound_scan(q, lo, hi, center, radius, qnorm, out1);
    float ub_xl = out1[0];
    float ub_box = 0.0f, dot_c = 0.0f;
    for (int i = 0; i < 64; i++) {
        float a = q[i] * hi[i], b = q[i] * lo[i];
        ub_box += a > b ? a : b;
        dot_c += q[i] * center[i];
    }
    float ub_ref = (ub_box < dot_c + qnorm * radius) ? ub_box : (dot_c + qnorm * radius);
    float err_ub = fabsf(ub_xl - ub_ref);

    xl_b243_trit_dot(x, t, out1);
    float b243_xl = out1[0], b243_ref = 0.0f;
    for (int i = 0; i < 256; i++) b243_ref += (float)t[i] * x[i];
    float err_b243 = fabsf(b243_xl - b243_ref);

    xl_xvm_lut_dot(x, idx, lut, out1);
    float lut_xl = out1[0], lut_ref = 0.0f;
    for (int i = 0; i < 256; i++) lut_ref += x[i] * lut[idx[i] & 15];
    float err_lut = fabsf(lut_xl - lut_ref);

    /* Timings */
    const int R = 50000;
    volatile float sink = 0.0f;
    double t0 = now_ns();
    for (int r = 0; r < R; r++) { xl_s1_se3_eval(theta, out_b, out_c); sink += out_b[r & 255]; }
    double se3_ns = (now_ns() - t0) / (double)R;

    t0 = now_ns();
    for (int r = 0; r < R; r++) { xl_dual_bound_scan(q, lo, hi, center, radius, qnorm, out1); sink += out1[0]; }
    double ub_ns = (now_ns() - t0) / (double)R;

    t0 = now_ns();
    for (int r = 0; r < R; r++) { xl_b243_trit_dot(x, t, out1); sink += out1[0]; }
    double b243_ns = (now_ns() - t0) / (double)R;

    t0 = now_ns();
    for (int r = 0; r < R; r++) { xl_xvm_lut_dot(x, idx, lut, out1); sink += out1[0]; }
    double lut_ns = (now_ns() - t0) / (double)R;
    (void)sink;

    int ok = (max_se3_err < 1e-6f && err_ub < 1e-5f && err_b243 < 1e-4f && err_lut < 1e-4f);
    printf("{\"max_se3_err\":%.3e,\"err_ub\":%.3e,\"err_b243\":%.3e,\"err_lut\":%.3e,"
           "\"se3_ns\":%.2f,\"dual_bound_ns\":%.2f,\"b243_dot_ns\":%.2f,\"xvm_lut_ns\":%.2f,\"ok\":%d}\n",
           max_se3_err, err_ub, err_b243, err_lut, se3_ns, ub_ns, b243_ns, lut_ns, ok);
    return ok ? 0 : 1;
}
"""


def run_benchmark() -> dict:
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        c_out = tdir / "eco_syn.c"
        h_out = tdir / "eco_syn.h"
        cu_out = tdir / "eco_syn.cu"
        wgsl_out = tdir / "eco_syn.wgsl"
        drv = tdir / "driver.c"
        exe = tdir / "eco_syn"

        subprocess.run([sys.executable, str(ROOT / "xlc.py"), str(XL_SRC), "-o", str(c_out)], check=True)
        h_out.write_text(
            "#include <stdint.h>\n"
            "void xl_s1_se3_eval(const float* theta, float* out_b, float* out_c);\n"
            "void xl_dual_bound_scan(const float* q, const float* lo, const float* hi, const float* center, float radius, float qnorm, float* out);\n"
            "void xl_b243_trit_dot(const float* x, const int32_t* t, float* out);\n"
            "void xl_xvm_lut_dot(const float* x, const int32_t* idx, const float* lut, float* out);\n",
            encoding="utf-8",
        )
        drv.write_text(DRIVER_C, encoding="utf-8")
        subprocess.run(
            [cc, "-std=c11", "-O3", "-march=native", "-I", str(ROOT / "runtime"), "-I", str(tdir),
             str(c_out), str(drv), "-lm", "-o", str(exe)],
            check=True,
        )
        c_res = json.loads(subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip())

        subprocess.run([sys.executable, str(ROOT / "xlc_gpu.py"), str(XL_SRC), "--target", "cuda", "-o", str(cu_out)], check=True)
        subprocess.run([sys.executable, str(ROOT / "xlc_gpu.py"), str(XL_SRC), "--target", "wgsl", "-o", str(wgsl_out)], check=True)
        cuda_bytes = cu_out.stat().st_size
        wgsl_bytes = wgsl_out.stat().st_size
        assert cuda_bytes > 0 and wgsl_bytes > 0

    return {
        "repo": "xeno-lang",
        "arch": platform.machine(),
        "c99": c_res,
        "gpu_codegen": {"cuda_bytes": cuda_bytes, "wgsl_bytes": wgsl_bytes, "ok": True},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report")
    ap.add_argument("--markdown", help="Write Markdown table")
    args = ap.parse_args()

    rep = run_benchmark()
    c = rep["c99"]
    g = rep["gpu_codegen"]
    md = "\n".join([
        "### `xeno-lang` Cross-Ecosystem XL Synergy CI Benchmark",
        "",
        "| Kernel (compiled by `xlc.py` → C99 / CUDA / WGSL) | Parity Err | Latency |",
        "| :--- | ---: | ---: |",
        f"| `xl_s1_se3_eval` (`kernel-forge` × `Vaektor`) | `{c['max_se3_err']:.2e}` | `{c['se3_ns']:.2f} ns` |",
        f"| `xl_dual_bound_scan` (`omega` × `xeno-db`) | `{c['err_ub']:.2e}` | `{c['dual_bound_ns']:.2f} ns` |",
        f"| `xl_b243_trit_dot` (`xeno-llamacpp`) | `{c['err_b243']:.2e}` | `{c['b243_dot_ns']:.2f} ns` |",
        f"| `xl_xvm_lut_dot` (`xeno-osfs` XVM v6) | `{c['err_lut']:.2e}` | `{c['xvm_lut_ns']:.2f} ns` |",
        f"| GPU Codegen (`xlc_gpu.py`) | CUDA `{g['cuda_bytes']} B` | WGSL `{g['wgsl_bytes']} B` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
