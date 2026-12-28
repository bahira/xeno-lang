#!/usr/bin/env python3
"""Compile and run one example: python examples/build.py hello [--out DIR]

`import name` resolves `name.xl` next to the importing file (docs/LANGUAGE.md
"Modules"), so the example and a copy of lib/*.xl are staged in the output
directory (default: $TMPDIR/xl_examples_build, outside the repository tree).
The copy is taken at build time: examples always run the current lib/.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc  # noqa: E402

SRC = os.path.join(ROOT, "examples")
DEFAULT_OUT = os.path.join(tempfile.gettempdir(), "xl_examples_build")
CFLAGS = ["-std=c11", *xlc.default_c_flags(fast_math=False), "-Wall", "-Wextra"]


def main(name: str, out_dir: str = DEFAULT_OUT) -> int:
    if not os.path.exists(os.path.join(SRC, name + ".xl")):
        print(f"build.py: no such example: {name}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(os.listdir(os.path.join(ROOT, "lib"))):
        if f.endswith(".xl"):
            shutil.copy2(os.path.join(ROOT, "lib", f), os.path.join(out_dir, f))
    xl = os.path.join(out_dir, name + ".xl")
    shutil.copy2(os.path.join(SRC, name + ".xl"), xl)
    c = os.path.join(out_dir, name + ".c")
    exe = os.path.join(out_dir, name + (".exe" if os.name == "nt" else ""))
    subprocess.run([sys.executable, os.path.join(ROOT, "xlc.py"), xl, "-o", c],
                   check=True)
    subprocess.run(["gcc", *CFLAGS, "-I", os.path.join(ROOT, "runtime"), c,
                    os.path.join(SRC, "driver.c"), "-lm", "-o", exe], check=True)
    return subprocess.run([exe]).returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compile and run one XL example out-of-tree.")
    ap.add_argument("name", help="example stem under examples/")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="staging and build directory (default: $TMPDIR/xl_examples_build)")
    args = ap.parse_args()
    raise SystemExit(main(args.name, args.out))
