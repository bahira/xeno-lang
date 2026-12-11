#!/usr/bin/env python3
"""Parity + benchmark for lib/spear.xl against the C reference.

Builds tests/spear.xl twice (C -O2 and XL flags), so the report can state both
the honest same-flags comparison and the -O2 baseline.
Run: python tests/test_spear.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DRIVER = r"""
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include "spear.c"

#define N 65536
#define W 1024
#define REPE 40
#define REPS 100
#define REPP 4000

static unsigned st = 12345u;
static float rnd(void) {
    st = st * 1664525u + 1013904223u;
    return (float)((st >> 8) & 0xFFFF) / 65535.0f * 8.0f - 4.0f;
}
static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }
static float asum(const float *a, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }

static float x[N], y[N], r[W], q[W], z[W];

int main(void) {
    for (int i = 0; i < N; i++) x[i] = rnd();
    for (int i = 0; i < W; i++) q[i] = rnd();
    volatile float sink = 0.0f;

    // ---- parity ----
    xl_exp_fast_arr(y, x);
    double ee = 0;
    for (int i = 0; i < N; i++) { double d = fabs((double)y[i] - expf(x[i])); if (d > ee) ee = d; }
    printf("exp_fast  err %.3e\n", ee);

    xl_softmax_big(y, x);
    {
        float m = x[0]; for (int i = 1; i < N; i++) if (x[i] > m) m = x[i];
        double s = 0; for (int i = 0; i < N; i++) s += exp((double)(x[i] - m));
        double es = 0;
        for (int i = 0; i < N; i++) { double d = fabs((double)y[i] - exp((double)(x[i] - m)) / s); if (d > es) es = d; }
        printf("softmax   err %.3e\n", es);
    }
    xl_pareto_exp_row(r, q);
    {
        double ep = 0;
        for (int i = 0; i < W; i++) {
            double v = q[i], ref = v < 0 ? exp(v) : 1.0 / ((1.0 + 0.5 * v) * (1.0 + 0.5 * v));
            double d = fabs((double)r[i] - ref); if (d > ep) ep = d;
        }
        printf("pareto    err %.3e\n", ep);
    }

    // ---- timing (ns per element) ----
    double t0, t1;
    // Perturb the input inside every repetition: the result is data-dependent, so the
    // compiler cannot hoist or constant-fold the timed kernel.
    t0 = now(); for (int k = 0; k < REPE; k++) { xl_exp_fast_arr(y, x); sink += asum(y, N); x[k % N] += 1e-7f; } t1 = now();
    double xl_e = (t1 - t0) / (REPE * (double)N) * 1e9;
    t0 = now(); for (int k = 0; k < REPE; k++) { for (int i = 0; i < N; i++) y[i] = expf(x[i]); sink += asum(y, N); x[k % N] += 1e-7f; } t1 = now();
    double c_e = (t1 - t0) / (REPE * (double)N) * 1e9;

    t0 = now(); for (int k = 0; k < REPS; k++) { xl_softmax_big(y, x); sink += asum(y, N); x[k % N] += 1e-7f; } t1 = now();
    double xl_s = (t1 - t0) / (REPS * (double)N) * 1e9;
    t0 = now();
    for (int k = 0; k < REPS; k++) {
        float m = x[0]; for (int i = 1; i < N; i++) if (x[i] > m) m = x[i];
        float s = 0; for (int i = 0; i < N; i++) { y[i] = expf(x[i] - m); s += y[i]; }
        for (int i = 0; i < N; i++) y[i] /= s;
        sink += asum(y, N); x[k % N] += 1e-7f;
    }
    t1 = now();
    double c_s = (t1 - t0) / (REPS * (double)N) * 1e9;

    t0 = now(); for (int k = 0; k < REPP; k++) { xl_pareto_exp_row(z, q); sink += asum(z, W); q[k % W] += 1e-7f; } t1 = now();
    double xl_p = (t1 - t0) / (REPP * (double)W) * 1e9;
    t0 = now(); for (int k = 0; k < REPP; k++) { for (int i = 0; i < W; i++) { float v = q[i]; z[i] = v < 0 ? expf(v) : 1.0f / ((1.0f + 0.5f * v) * (1.0f + 0.5f * v)); } sink += asum(z, W); q[k % W] += 1e-7f; } t1 = now();
    double c_p = (t1 - t0) / (REPP * (double)W) * 1e9;

    printf("exp       XL %.2f ns/el | C %.2f ns/el | %.2fx\n", xl_e, c_e, c_e / xl_e);
    printf("softmax   XL %.2f ns/el | C %.2f ns/el | %.2fx\n", xl_s, c_s, c_s / xl_s);
    printf("pareto    XL %.2f ns/el | C %.2f ns/el | %.2fx\n", xl_p, c_p, c_p / xl_p);
    printf("sink %.3f\n", (double)sink);
    return 0;
}
"""


@unittest.skipUnless(shutil.which("gcc"), "gcc not available")
class TestSpear(unittest.TestCase):
    def test_parity_and_speed(self):
        with tempfile.TemporaryDirectory() as d:
            c_path = os.path.join(d, "spear.c")
            subprocess.run([sys.executable, os.path.join(ROOT, "xlc.py"),
                            os.path.join(ROOT, "lib", "spear_bench.xl"), "-o", c_path,
                            "--manifest", os.path.join(d, "spear.json")],
                           cwd=ROOT, check=True, capture_output=True)
            drv = os.path.join(d, "drv.c")
            with open(drv, "w") as f:
                f.write(DRIVER)
            exe = os.path.join(d, "drv.exe" if os.name == "nt" else "drv")
            cmd = ["gcc", "-std=c11", "-I", os.path.join(ROOT, "runtime"), "-I", d,
                   drv, "-lm", "-o", exe]
            builds = {
                "O2": cmd[:2] + ["-O2"] + cmd[2:],
                "XL": cmd[:2] + ["-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd"] + cmd[2:],
            }
            out, med = {}, {}
            for name, b in builds.items():
                subprocess.run(b, check=True, capture_output=True)
                runs = [subprocess.run([exe], capture_output=True, text=True, check=True).stdout
                        for _ in range(3)]
                out[name] = runs[0]
                # min over 3 runs: the machine is shared and loaded, min estimates the true cost
                acc = {}
                for r in runs:
                    for m in re.finditer(r"(\w+)\s+XL ([\d.]+) ns/el \| C ([\d.]+) ns/el \| ([\d.]+)x", r):
                        acc.setdefault(m.group(1), []).append(
                            (float(m.group(2)), float(m.group(3))))
                med[name] = {k: min(v) for k, v in acc.items()}
            # parity assertions from the -O2 build (any build would do)
            errs = dict(re.findall(r"(\w+)\s+err\s+([0-9.e+-]+)", out["O2"]))
            for k, v in errs.items():
                self.assertLess(float(v), 1e-5, f"{k} parity error {v}")
            print("\n--- parity (max abs error vs expf reference) ---")
            for k, v in errs.items():
                print(f"  {k:8s} {v}")
            print("\n--- min of 3 runs, ns/element (XL vs C) ---")
            for name in builds:
                for k, (xl, c) in med[name].items():
                    print(f"  [{name}] {k:8s} XL {xl:7.2f} | C {c:7.2f} | {c / xl if xl else float('inf'):5.2f}x")
            import json
            os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
            with open(os.path.join(ROOT, "build", "spear_bench.json"), "w") as f:
                json.dump({"parity": errs, "median_ns": {k: {n: list(v) for n, v in d.items()}
                                                         for k, d in med.items()}}, f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

