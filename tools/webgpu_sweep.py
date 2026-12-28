"""Build the CPU and WebGPU variants of tools/webgpu_bench.xl at several N.

For each size: compile the XL kernel to WGSL and to C, build the CPU driver,
and splice the WGSL into a copy of tools/webgpu_bench.html under --out
(default: $TMPDIR/xl_webgpu_sweep, outside the repository tree).
Then run the CPU binaries, and open each HTML in a WebGPU browser.

    python tools/webgpu_sweep.py [--out DIR]
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import xlc  # noqa: E402

ap = argparse.ArgumentParser(description="Build CPU and WebGPU sweep artifacts out-of-tree.")
ap.add_argument("--out", default=str(pathlib.Path(tempfile.gettempdir()) / "xl_webgpu_sweep"),
                help="output directory (default: $TMPDIR/xl_webgpu_sweep)")
args = ap.parse_args()

b = pathlib.Path(args.out)
b.mkdir(parents=True, exist_ok=True)
exe_ext = ".exe" if os.name == "nt" else ""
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
    subprocess.run(["gcc", *xlc.default_c_flags(fast_math=True),
                    "-I", str(root / "runtime"), "-I", str(b), f"-DN={n}",
                    str(root / "tools" / "webgpu_bench_cpu.c"), "-lm",
                    "-o", str(b / f"webgpu_bench_cpu_{n}{exe_ext}")], check=True)
    wgsl = (b / f"webgpu_bench_{n}.wgsl").read_text(encoding="utf-8")
    h = re.sub(r"const WGSL = `.*?`;", lambda m: "const WGSL = `" + wgsl + "`;", html_t, flags=re.S)
    h = h.replace("const N = 65536;", f"const N = {n};")
    h = h.replace("[1024], 50", f"[{n // 64}], 50")
    (b / f"webgpu_bench_{n}.html").write_text(h, encoding="utf-8")
print("prepared:", sizes, "in", str(b))
