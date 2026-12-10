#!/usr/bin/env python3
"""Build libxl: compile lib/xl.c and archive it with ar.

The XL runtime is header-only (static inline), so the archive carries only the
library's non-inline entry points (the version query); the API itself is in
lib/xl.h. No build tool beyond the C toolchain is needed.

Usage: python lib/build_libxl.py [--out DIR] [--cc gcc] [--ar ar]
Prints the path of the archive it wrote.
"""
import argparse
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="build the libxl static library")
    ap.add_argument("--out", default=os.path.join(HERE, "build"),
                    help="output directory (default: lib/build)")
    ap.add_argument("--cc", default="gcc", help="C compiler")
    ap.add_argument("--ar", default="ar", help="archiver")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    obj = os.path.join(args.out, "xl.o")
    lib = os.path.join(args.out, "libxl.a")
    subprocess.run([args.cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", HERE, "-c", os.path.join(HERE, "xl.c"), "-o", obj],
                   check=True)
    if os.path.exists(lib):
        os.remove(lib)
    subprocess.run([args.ar, "rcs", lib, obj], check=True)
    print(lib)


if __name__ == "__main__":
    main()
