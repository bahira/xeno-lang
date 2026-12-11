#!/usr/bin/env python3
"""End-to-end test for the print/newline builtins: compile XL, run it, check stdout.
Run: python tests/test_print.py"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SRC = """
const N: usize = 4
@export
fn run(x: f32[N]) -> void {
  print("values:")
  for i in 0..N {
    print(" ")
    print(x[i])
  }
  newline()
  print("n=")
  print(4)
  newline()
}
"""


@unittest.skipUnless(shutil.which("gcc"), "gcc not available")
class TestPrint(unittest.TestCase):
    def test_print_roundtrip(self):
        code, manifest = xlc.compile_source(SRC)
        self.assertEqual(manifest[0]["name"], "run")
        with tempfile.TemporaryDirectory() as d:
            c_path = os.path.join(d, "k.c")
            exe = os.path.join(d, "k.exe" if os.name == "nt" else "k")
            with open(c_path, "w") as f:
                f.write(code)
                f.write("\nint main(void) { float x[4] = {1.5f, -2.0f, 0.25f, 3.0f}; xl_run(x); return 0; }\n")
            subprocess.run(["gcc", "-std=c11", "-O2", "-I", os.path.join(ROOT, "runtime"),
                            c_path, "-lm", "-o", exe], check=True)
            out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
        self.assertEqual(out, "values: 1.5 -2 0.25 3\nn=4\n")


if __name__ == "__main__":
    unittest.main()
