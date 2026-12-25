#!/usr/bin/env python3
"""T4/Colab verifier for the XL GPU codegen (CUDA target).

Generates the CUDA and the C99 for the same XL kernels, writes a host driver
that runs both on the same inputs (CUDA on the GPU, C99 on the CPU), compares
them element by element and times the big elementwise kernel on both, then
compiles everything with nvcc and runs it.

    python notebooks/t4_gpu_verify.py            # full: needs nvcc + a GPU
    python notebooks/t4_gpu_verify.py --emit-only  # only generate the files

--emit-only is what can run on a machine without CUDA: it checks that xlc and
xlc_gpu accept the kernels and that the CPU reference compiles with gcc.

Nothing here is a benchmark of XL on the GPU: it is a correctness check (the
GPU kernel must match the CPU kernel of the same source) plus one timing.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import xlc          # noqa: E402
import xlc_gpu      # noqa: E402

SRC = """
@export
fn pack_and_scale(x: f32[64], out: i8[64]) {
  let m: f32 = 0.0
  for i in 0..64 {
    let v: f32 = fabs(x[i])
    if v > m { m = v }
  }
  let inv: f32 = m > 0.0 ? (127.0 / m) : 0.0
  for i in 0..64 {
    out[i] = i8(round(clamp(x[i] * inv, -127.0, 127.0)))
  }
}

@export
fn vec_silu(x: f32[128], y: f32[128]) {
  for i in 0..128 {
    y[i] = silu_fast(x[i])
  }
}

@export
fn vec_silu_big(x: f32[65536], y: f32[65536]) {
  for i in 0..65536 {
    y[i] = silu_fast(x[i])
  }
}
"""

DRIVER = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>
#include "out.cu"

extern "C" {
void xl_pack_and_scale_cpu(float *x, int8_t *out);
void xl_vec_silu_cpu(float *x, float *y);
void xl_vec_silu_big_cpu(float *x, float *y);
}

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA ERROR %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static void fill(float *a, int n, unsigned seed) {
  for (int i = 0; i < n; ++i) {
    seed = seed * 1103515245u + 12345u;
    a[i] = ((float)((seed >> 16) & 0x7fff) / 32767.0f - 0.5f) * 8.0f;
  }
}

int main(void) {
  printf("=== XL GPU verify ===\n");
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("[device] %s sm_%d%d, %d SMs, %.1f GB\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);

  const int N1 = 64, N2 = 128, N3 = 65536;
  static float hx1[N1], hx2[N2], cy2[N2];
  static float hx3[N3], hy3[N3], cy3[N3];
  static int8_t ho1[N1], co1[N1];
  fill(hx1, N1, 1); fill(hx2, N2, 2); fill(hx3, N3, 3);

  xl_pack_and_scale_cpu(hx1, co1);
  xl_vec_silu_cpu(hx2, cy2);
  xl_vec_silu_big_cpu(hx3, cy3);

  float *dx1, *dx2, *dx3, *dy2, *dy3;
  int8_t *do1;
  CHECK(cudaMalloc(&dx1, sizeof hx1)); CHECK(cudaMalloc(&do1, sizeof ho1));
  CHECK(cudaMalloc(&dx2, sizeof hx2)); CHECK(cudaMalloc(&dy2, sizeof cy2));
  CHECK(cudaMalloc(&dx3, sizeof hx3)); CHECK(cudaMalloc(&dy3, sizeof cy3));
  CHECK(cudaMemcpy(dx1, hx1, sizeof hx1, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dx2, hx2, sizeof hx2, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dx3, hx3, sizeof hx3, cudaMemcpyHostToDevice));

  // reduction kernel: exactly one block (the generated comment says so)
  xl_pack_and_scale<<<1, 256>>>(dx1, do1);
  // elementwise kernels: any grid, grid-stride covers it
  xl_vec_silu<<<2, 64>>>(dx2, dy2);
  xl_vec_silu_big<<<16, 256>>>(dx3, dy3);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  CHECK(cudaMemcpy(ho1, do1, sizeof ho1, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(hy3, dy3, sizeof hy3, cudaMemcpyDeviceToHost));
  static float hy2[N2];
  CHECK(cudaMemcpy(hy2, dy2, sizeof hy2, cudaMemcpyDeviceToHost));

  int bad1 = 0;
  for (int i = 0; i < N1; ++i) bad1 += (ho1[i] != co1[i]);
  printf("[parity] %-14s %s (%d/%d int8 equal)\n", "pack_and_scale",
         bad1 ? "FAIL" : "PASS", N1 - bad1, N1);

  float md2 = 0.0f;
  for (int i = 0; i < N2; ++i) md2 = fmaxf(md2, fabsf(hy2[i] - cy2[i]));
  printf("[parity] %-14s %s max|gpu-cpu| = %.3e\n", "vec_silu", md2 > 1e-5f ? "FAIL" : "PASS", md2);

  float md3 = 0.0f;
  for (int i = 0; i < N3; ++i) md3 = fmaxf(md3, fabsf(hy3[i] - cy3[i]));
  printf("[parity] %-14s %s max|gpu-cpu| = %.3e\n", "vec_silu_big", md3 > 1e-5f ? "FAIL" : "PASS", md3);

  // the emitted host launcher (xlc_gpu --host) must match the CPU kernel too
  static float lx2[N2], ly2[N2];
  memcpy(lx2, hx2, sizeof lx2);
  int lrc = xl_launch_vec_silu(lx2, ly2);
  float md4 = 0.0f;
  for (int i = 0; i < N2; ++i) md4 = fmaxf(md4, fabsf(ly2[i] - cy2[i]));
  printf("[launcher] %-12s %s rc=%d max|launcher-cpu| = %.3e\n", "vec_silu",
         (lrc || md4 > 1e-5f) ? "FAIL" : "PASS", lrc, md4);

  cudaEvent_t e0, e1;
  CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
  const int giters = 2000;
  CHECK(cudaEventRecord(e0));
  for (int it = 0; it < giters; ++it) xl_vec_silu_big<<<16, 256>>>(dx3, dy3);
  CHECK(cudaEventRecord(e1));
  CHECK(cudaEventSynchronize(e1));
  float gms = 0.0f;
  CHECK(cudaEventElapsedTime(&gms, e0, e1));
  gms /= giters;

  const int citers = 20;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int it = 0; it < citers; ++it) xl_vec_silu_big_cpu(hx3, hy3);
  auto t1 = std::chrono::high_resolution_clock::now();
  double cms = std::chrono::duration<double, std::milli>(t1 - t0).count() / citers;

  printf("[time]   vec_silu_big N=%d: GPU %.4f ms/iter, CPU %.4f ms/iter, GPU/CPU = %.2fx\n",
         N3, gms, cms, cms / gms);
  bool ok = bad1 == 0 && md2 <= 1e-5f && md3 <= 1e-5f && lrc == 0 && md4 <= 1e-5f;
  printf("[done] %s\n", ok ? "all parity checks passed" : "FAILURES above");
  return ok ? 0 : 1;
}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-only", action="store_true",
                    help="generate the files and compile only the CPU reference")
    ap.add_argument("--out", default=None, help="output directory (default: a temp dir)")
    ap.add_argument("--arch", default="sm_75",
                    help="CUDA target arch for nvcc (e.g. sm_75, sm_80, sm_90, sm_121, native)")
    args = ap.parse_args()

    out = args.out or tempfile.mkdtemp(prefix="xl_gpu_verify_")
    os.makedirs(out, exist_ok=True)

    c_code, _ = xlc.compile_source(SRC)
    cu_code, _ = xlc_gpu.compile_gpu_source(SRC, target="cuda", host=True)
    c_path = os.path.join(out, "out_c.c")
    cu_path = os.path.join(out, "out.cu")
    drv_path = os.path.join(out, "driver.cu")
    open(c_path, "w", encoding="utf-8", newline="\n").write(c_code)
    open(cu_path, "w", encoding="utf-8", newline="\n").write(cu_code)
    open(drv_path, "w", encoding="utf-8", newline="\n").write(DRIVER)
    print(f"[emit] {out}")

    gcc = shutil.which("gcc") or "gcc"
    obj = os.path.join(out, "out_cpu.o")
    # -mavx2/-mfma only exist on x86; aarch64 (DGX Spark) rejects them.
    arch_flags = ["-mavx2", "-mfma"] if platform.machine().lower() in ("x86_64", "amd64") else []
    cmd = [gcc, "-O3", *arch_flags, "-std=c11", "-I", os.path.join(ROOT, "runtime"),
           "-Dxl_pack_and_scale=xl_pack_and_scale_cpu",
           "-Dxl_vec_silu=xl_vec_silu_cpu",
           "-Dxl_vec_silu_big=xl_vec_silu_big_cpu",
           "-c", c_path, "-o", obj]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print("[gcc] FAILED\n" + r.stderr)
        return 1
    print(f"[gcc] CPU reference compiled: {os.path.basename(obj)}")

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13/bin/nvcc",
                     "/usr/local/cuda-13.0/bin/nvcc"):
            if os.path.exists(cand):
                nvcc = cand
                break
    if nvcc is None:
        print("[nvcc] not found: GPU part skipped (run this on the Colab T4 runtime)")
        return 0
    exe = os.path.join(out, "verify")
    r = subprocess.run([nvcc, "-O3", f"-arch={args.arch}", "-std=c++17", drv_path, obj, "-o", exe],
                       capture_output=True, text=True)
    if r.returncode:
        print("[nvcc] FAILED\n" + r.stdout + r.stderr)
        return 1
    print(f"[nvcc] {os.path.basename(exe)} built")
    if args.emit_only:
        print("[run] skipped (--emit-only)")
        return 0
    r = subprocess.run([exe], capture_output=True, text=True)
    print(r.stdout + r.stderr)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
