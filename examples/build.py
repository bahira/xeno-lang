#!/usr/bin/env python3
"""Compile and run one example: python examples/build.py hello

`import name` resolves `name.xl` next to the importing file (docs/LANGUAGE.md
"Modules"), so the example and a copy of lib/*.xl are staged in build/examples/
first. The copy is taken at build time: examples always run the current lib/.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import xlc  # noqa: E402

SRC = os.path.join(ROOT, "examples")
OUT = os.path.join(ROOT, "build", "examples")
CFLAGS = ["-std=c11", *xlc.default_c_flags(fast_math=False), "-Wall", "-Wextra"]


def main(name: str) -> int:
    if not os.path.exists(os.path.join(SRC, name + ".xl")):
        print(f"build.py: no such example: {name}", file=sys.stderr)
        return 2
    os.makedirs(OUT, exist_ok=True)
    for f in sorted(os.listdir(os.path.join(ROOT, "lib"))):
        if f.endswith(".xl"):
            shutil.copy2(os.path.join(ROOT, "lib", f), os.path.join(OUT, f))
    xl = os.path.join(OUT, name + ".xl")
    shutil.copy2(os.path.join(SRC, name + ".xl"), xl)
    c = os.path.join(OUT, name + ".c")
    exe = os.path.join(OUT, name + (".exe" if os.name == "nt" else ""))
    subprocess.run([sys.executable, os.path.join(ROOT, "xlc.py"), xl, "-o", c],
                   check=True)
    subprocess.run(["gcc", *CFLAGS, "-I", os.path.join(ROOT, "runtime"), c,
                    os.path.join(SRC, "driver.c"), "-lm", "-o", exe], check=True)
    return subprocess.run([exe]).returncode


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
