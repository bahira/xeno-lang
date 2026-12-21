"""Build the CPU and WebGPU variants of tools/webgpu_bench.xl at several N.

For each size: compile the XL kernel to WGSL and to C, build the CPU driver,
and splice the WGSL into a copy of tools/webgpu_bench.html under bench/build/.
Then run the CPU binaries, and open each HTML in a WebGPU browser.

    python tools/webgpu_sweep.py
"""
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import xlc  # noqa: E402

b = root / "bench" / "build"
b.mkdir(parents=True, exist_ok=True)
sizes = [65536, 262144, 1048576]
src = (root / "tools" / "webgpu_bench.xl").read_text(encoding="utf-8")
html_t = (root / "tools" / "webgpu_bench.html").read_text(encoding="utf-8")

for n in sizes:
    xl = b / f"webgpu_bench_{n}.xl"
    xl.write_text(src.replace("const N: usize = 65536", f"const N: usize = {n}"), encoding="utf-8")
    subprocess.run([sys.executable, str(root / "xlc_gpu.py"), str(xl), "--target", "wgsl",
                    "-o", str(b / f"webgpu_bench_{n}.wgsl")], check=True)
    subprocess.run([sys.executable, str(root / "xlc.py"), str(xl),
                    "-o", str(b / "webgpu_bench.c")], check=True)
    subprocess.run(["gcc", "-O3", *xlc.default_simd_flags(), "-ffast-math", "-fopenmp-simd",
                    "-I", str(root / "runtime"), "-I", str(b), f"-DN={n}",
                    str(root / "tools" / "webgpu_bench_cpu.c"), "-lm",
                    "-o", str(b / f"webgpu_bench_cpu_{n}.exe")], check=True)
    wgsl = (b / f"webgpu_bench_{n}.wgsl").read_text(encoding="utf-8")
    h = re.sub(r"const WGSL = `.*?`;", lambda m: "const WGSL = `" + wgsl + "`;", html_t, flags=re.S)
    h = h.replace("const N = 65536;", f"const N = {n};")
    h = h.replace("[1024], 50", f"[{n // 64}], 50")
    (b / f"webgpu_bench_{n}.html").write_text(h, encoding="utf-8")
print("prepared:", sizes)
