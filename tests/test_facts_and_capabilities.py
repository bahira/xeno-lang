"""Tests for xlc --facts, @no_alloc/@no_io capabilities, and @prop shrinking.

Runnable via plain ``python3 tests/test_facts_and_capabilities.py`` (stdlib only)
AND via ``pytest -q tests/test_facts_and_capabilities.py``.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import xlc  # noqa: E402
from xlc_core import (  # noqa: E402
    PROP_SCALAR_CTYPES,
    check_kernel_property,
    check_xl_properties,
    verify_facts_receipt,
)


class TestFactsAndCapabilities(unittest.TestCase):
    def test_no_alloc_allows_io_and_rejects_alloc_and_extern(self) -> None:
        ok_src = """
@export
@no_alloc
fn log_only(x: i32) -> i32 {
  print(x)
  newline()
  return x + 1
}
"""
        code, manifest, facts = xlc.compile_source_with_facts(ok_src)
        self.assertIn("/* @no_alloc: zero-heap-alloc */", code)
        self.assertTrue(manifest[0]["no_alloc"])
        self.assertNotIn("no_io", manifest[0])
        fn_fact = {f["name"]: f for f in facts["functions"]}["log_only"]
        self.assertTrue(fn_fact["capabilities"]["inferred_zero_alloc"])
        self.assertFalse(fn_fact["capabilities"]["inferred_zero_io"])
        self.assertFalse(fn_fact["capabilities"]["inferred_pure"])
        self.assertEqual(fn_fact["allocates"], [])
        self.assertEqual(
            [h["callee"] for h in fn_fact["io"]],
            ["newline", "print"],
        )

        bad_cases = [
            "@export\n@no_alloc\nfn f(n: usize) -> i32 { let p: &u8 = alloc(n) free(p) return 0 }\n",
            "@export\n@no_alloc\nfn f(a: str, b: str) -> usize { let c: str = str_concat(a, b) let n: usize = str_len(c) str_free(c) return n }\n",
            "fn h(n: usize) -> i32 { let p: &u8 = alloc(n) free(p) return 0 }\n@export\n@no_alloc\nfn f(n: usize) -> i32 { return h(n) }\n",
            "extern fn host_tick() -> u64\n@export\n@no_alloc\nfn f() -> u64 { return host_tick() }\n",
            "@no_alloc\nstruct S { x: f32 }\n",
            "@export\n@no_alloc(1)\nfn f(x: i32) -> i32 { return x }\n",
        ]
        for src in bad_cases:
            with self.subTest(src=src.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(src)

    def test_no_io_allows_alloc_and_rejects_io_and_extern(self) -> None:
        ok_src = """
@export
@no_io
fn heap_only(n: usize) -> i32 {
  let p: &u8 = alloc(n)
  free(p)
  return 0
}
"""
        code, manifest, facts = xlc.compile_source_with_facts(ok_src)
        self.assertIn("/* @no_io: zero-io */", code)
        self.assertTrue(manifest[0]["no_io"])
        self.assertNotIn("no_alloc", manifest[0])
        fn_fact = {f["name"]: f for f in facts["functions"]}["heap_only"]
        self.assertFalse(fn_fact["capabilities"]["inferred_zero_alloc"])
        self.assertTrue(fn_fact["capabilities"]["inferred_zero_io"])
        self.assertEqual(
            [h["callee"] for h in fn_fact["allocates"]],
            ["alloc", "free"],
        )

        bad_cases = [
            "@export\n@no_io\nfn f(x: i32) -> i32 { print(x) return x }\n",
            "@export\n@no_io\nfn f() -> i32 { newline() return 0 }\n",
            "fn h(x: i32) -> i32 { print(x) return x }\n@export\n@no_io\nfn f(x: i32) -> i32 { return h(x) }\n",
            "extern fn host_tick() -> u64\n@export\n@no_io\nfn f() -> u64 { return host_tick() }\n",
            "@no_io\nstruct S { x: f32 }\n",
            "@export\n@no_io(1)\nfn f(x: i32) -> i32 { return x }\n",
        ]
        for src in bad_cases:
            with self.subTest(src=src.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(src)

    def test_combined_no_alloc_no_io_and_invalid_prop(self) -> None:
        src = """
@export
@no_alloc
@no_io
fn strict_kernel(x: i32) -> i32 {
  return x * 2 + 1
}
"""
        code, manifest, facts = xlc.compile_source_with_facts(src)
        self.assertIn("/* @no_alloc @no_io: zero-io zero-alloc */", code)
        self.assertTrue(manifest[0]["no_alloc"])
        self.assertTrue(manifest[0]["no_io"])
        fn_fact = {f["name"]: f for f in facts["functions"]}["strict_kernel"]
        self.assertTrue(fn_fact["capabilities"]["inferred_pure"])

        bad_props = [
            "@prop\nstruct S { x: i32 }\n",
            "@prop(1)\nfn p(x: i32) -> bool { return x == x }\n",
            "@prop\nfn p(x: f32) -> f32 { return x }\n",
            "@prop\nfn p(a: &f32) -> bool { return true }\n",
            "@prop\nfn p<N: usize>(x: i32) -> bool { return x == x }\n",
        ]
        for bad in bad_props:
            with self.subTest(bad=bad.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(bad)

    def test_facts_simd_kulisch_wasm_and_receipt_tamper(self) -> None:
        src = """
const N: usize = 32

@export
@pure
fn dot32(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N {
    acc += a[i] * b[i]
  }
  return acc
}

@export
@kulisch
@pure
fn dot32_exact(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N {
    acc += a[i] * b[i]
  }
  return acc
}

fn leaf_alloc(n: usize) -> i32 {
  let p: &u8 = alloc(n)
  free(p)
  return 0
}

@export
fn noisy(n: usize) -> i32 {
  print(n)
  return leaf_alloc(n)
}
"""
        _code, _man, facts = xlc.compile_source_with_facts(src)
        self.assertEqual(facts["schema"], "xlc.facts.v1")
        self.assertTrue(verify_facts_receipt(facts)["valid"])

        by_name = {f["name"]: f for f in facts["functions"]}
        dot = by_name["dot32"]
        self.assertEqual(dot["simd"]["vectorized_loops"], 1)
        self.assertEqual(dot["simd"]["scalar_loops"], 0)
        self.assertEqual(dot["simd"]["max_lanes"], 16)
        self.assertEqual(dot["simd"]["isas"], ["avx2", "avx512", "neon", "wasm128"])
        self.assertTrue(dot["capabilities"]["inferred_pure"])

        kul = by_name["dot32_exact"]
        self.assertEqual(kul["simd"]["vectorized_loops"], 0)
        self.assertEqual(kul["simd"]["scalar_loops"], 1)
        self.assertEqual(kul["loops"][0]["reason"], "kulisch_accumulator")

        noisy = by_name["noisy"]
        self.assertFalse(noisy["capabilities"]["inferred_pure"])
        self.assertFalse(noisy["capabilities"]["inferred_zero_alloc"])
        self.assertFalse(noisy["capabilities"]["inferred_zero_io"])
        self.assertEqual(
            noisy["allocates"],
            [{"callee": "alloc", "via": "leaf_alloc"}, {"callee": "free", "via": "leaf_alloc"}],
        )
        self.assertEqual(noisy["io"], [{"callee": "print", "via": "noisy"}])

        # Tamper detection
        tampered = json.loads(json.dumps(facts))
        tampered["summary"]["vectorized_loops"] = 999
        self.assertFalse(verify_facts_receipt(tampered)["valid"])

        # Freestanding WASM target facts (0-import, no XL_EXPORT leakage)
        wasm_src = """
const N: usize = 32
@export
@no_alloc
@no_io
fn wdot(a: f32[N], b: f32[N]) -> f32 {
  let acc: f32 = 0.0
  for i in 0..N {
    acc += a[i] * b[i]
  }
  return acc
}

@prop
fn prop_refl(x: i32) -> bool {
  return x == x
}
"""
        wcode, _wman, wfacts = xlc.compile_source_with_facts(wasm_src, target="wasm")
        self.assertNotIn("XL_EXPORT", wcode)
        self.assertEqual(wfacts["target"], "wasm")
        self.assertTrue(verify_facts_receipt(wfacts)["valid"])

    def test_cli_facts_and_xeno_audit_verify_receipt(self) -> None:
        src = """
const N: usize = 16
@export
@pure
fn sum16(a: f32[N]) -> f32 {
  let s: f32 = 0.0
  for i in 0..N {
    s += a[i]
  }
  return s
}
"""
        with tempfile.TemporaryDirectory(prefix="xl_facts_cli_") as td:
            out = Path(td)
            xl_path = out / "k.xl"
            c_path = out / "k.c"
            man_path = out / "k.json"
            facts_path = out / "k.facts.json"
            xl_path.write_text(src, encoding="utf-8")

            r = subprocess.run(
                [sys.executable, str(REPO / "xlc.py"), str(xl_path),
                 "-o", str(c_path), "--manifest", str(man_path), "--facts", str(facts_path)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            facts = json.loads(facts_path.read_text(encoding="utf-8"))
            self.assertTrue(verify_facts_receipt(facts)["valid"])
            self.assertEqual(facts["summary"]["vectorized_loops"], 1)

            audit_cli = REPO.parent / "xeno-audit-cli" / "xeno_audit.py"
            if audit_cli.is_file():
                ar = subprocess.run(
                    [sys.executable, str(audit_cli), "--verify-receipt", str(facts_path)],
                    capture_output=True, text=True,
                )
                self.assertEqual(ar.returncode, 0, ar.stderr + ar.stdout)
                adata = json.loads(ar.stdout)
                self.assertTrue(adata["valid"], adata)

    def test_prop_pass_and_shrinking_counterexamples(self) -> None:
        pass_src = """
@prop
fn prop_double_add(a: i32) -> bool {
  let d: i64 = i64(a) * 2
  let s: i64 = i64(a) + i64(a)
  return d == s
}

@prop
fn prop_clamp_bounds(x: i32) -> i32 {
  let y: i32 = x
  if y < -10 { y = -10 }
  if y > 10 { y = 10 }
  if y >= -10 && y <= 10 { return 1 }
  return 0
}
"""
        pass_rep = check_xl_properties(xlc, pass_src, runs=200, seed=42)
        self.assertEqual(pass_rep["status"], "PASS", pass_rep)
        self.assertEqual(pass_rep["passed_props"], 2)
        self.assertTrue(verify_facts_receipt(pass_rep)["valid"])

        fail_src = """
@prop
fn prop_pagination(rows: u64) -> bool {
  let pages: u64 = rows / 25
  return pages * 25 >= rows
}

@prop
fn prop_threshold(x: i32) -> bool {
  return x <= 100
}

@prop
fn prop_float_cap(x: f64) -> bool {
  return x < 5.0
}
"""
        with tempfile.TemporaryDirectory(prefix="xl_prop_cli_") as td:
            out = Path(td)
            xl_path = out / "props.xl"
            prop_json = out / "props.json"
            facts_json = out / "props.facts.json"
            xl_path.write_text(fail_src, encoding="utf-8")

            r = subprocess.run(
                [sys.executable, str(REPO / "xlc.py"), str(xl_path),
                 "--check-props", "--prop-runs", "200", "--prop-seed", "20261228",
                 "--prop-json", str(prop_json), "--facts", str(facts_json)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            rep = json.loads(prop_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(verify_facts_receipt(rep)["valid"])
            by_name = {item["name"]: item for item in rep["results"]}

            self.assertEqual(by_name["prop_pagination"]["minimal_counterexample"], [1])
            self.assertTrue(by_name["prop_pagination"]["replay_reproduces"])
            self.assertEqual(by_name["prop_threshold"]["minimal_counterexample"], [101])
            self.assertTrue(by_name["prop_threshold"]["replay_reproduces"])
            fmin = by_name["prop_float_cap"]["minimal_counterexample"][0]
            self.assertGreaterEqual(fmin, 5.0)
            self.assertLessEqual(fmin, 5.5)
            self.assertTrue(by_name["prop_float_cap"]["replay_reproduces"])

            facts = json.loads(facts_json.read_text(encoding="utf-8"))
            self.assertEqual(facts["summary"]["prop_functions"], 3)
            self.assertTrue(verify_facts_receipt(facts)["valid"])

    def test_persistent_engine_kernel_invariants_via_propcheck(self) -> None:
        src_path = xlc.find_lib_dir() / "persistent_engine.xl"
        code, _manifest, _sources = xlc.compile_path(str(src_path))
        with tempfile.TemporaryDirectory(prefix="xl_prop_persist_") as td:
            c_path = Path(td) / "pe.c"
            so_path = Path(td) / "libpe.so"
            c_path.write_text(code, encoding="utf-8")
            res = subprocess.run(
                ["gcc", "-std=c99", "-O2", "-shared", "-fPIC",
                 "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO / "runtime"), str(c_path), "-o", str(so_path), "-lm"],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lib = ctypes.CDLL(str(so_path))

            evict_fn = lib.xl_persistent_xvm_arena_evict_i32
            evict_fn.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_float,
            ]
            evict_fn.restype = ctypes.c_int32
            slots = 8
            for trial in range(100):
                pinned_slot = trial % slots
                n_used = (trial % slots) + 1
                age = (ctypes.c_float * slots)(*[float((i * 7 + trial) % 13) for i in range(slots)])
                delta = (ctypes.c_float * slots)(*[float(((i + trial) % 5) - 2) * 0.25 for i in range(slots)])
                pinned = (ctypes.c_int32 * slots)(*[1 if i == pinned_slot else 0 for i in range(slots)])
                victim = evict_fn(age, delta, pinned, n_used, ctypes.c_float(0.1))
                if n_used > 1 and pinned_slot < n_used:
                    self.assertNotEqual(victim, pinned_slot, f"evicted pinned slot on trial {trial}")

            phase_fn = lib.xl_persistent_clock_phase_i32
            phase_fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32]
            phase_fn.restype = ctypes.c_int32
            r_ph = check_kernel_property(
                phase_fn,
                ["f64", "f64", "i32", "i32"],
                lambda _el, _dl, _pl, _mp, out: 0 <= out <= 4,
                runs=300,
                seed=20261228,
                name="persistent_clock_phase_i32",
            )
            self.assertEqual(r_ph["status"], "PASS", r_ph)

            self.assertIn("f32", PROP_SCALAR_CTYPES)

    def test_m009_effect_system_soundness(self) -> None:
        from xlc_core.checker import Checker
        from xlc_core.lexer import lex
        from xlc_core.parser import Parser

        bad_pure_cases = [
            # Direct param write
            "@export\n@pure\nfn f(out: f32[4]) -> void { out[0] = 1.0 }\n",
            # Transitive param write via helper
            "fn w(out: f32[4]) -> void { out[0] = 1.0 }\n@export\n@pure\nfn f(a: f32[4]) -> void { w(a) }\n",
            # view1d_set
            "@export\n@pure\nfn f(a: f32[4]) -> void { let v: view1d_f32 = view1d_make(a, 4, 1) view1d_set(v, 0, 1.0) }\n",
            # view2d_set
            "@export\n@pure\nfn f(a: f32[4]) -> void { let v: view2d_f32 = view2d_make(a, 2, 2, 2, 1) view2d_set(v, 0, 0, 1.0) }\n",
            # freivalds seed 0 (OS CSPRNG entropy/IO)
            "@export\n@pure\nfn f(c: i64[4], a: i64[4], b: i64[4]) -> i32 { return freivalds_matmul_m61(c, a, b, 2, 2, 2, 0) }\n",
            # @no_io with freivalds seed 0
            "@export\n@no_io\nfn f(c: i64[4], a: i64[4], b: i64[4]) -> i32 { return freivalds_matmul_m61(c, a, b, 2, 2, 2, 0) }\n",
            # dynamic seed could be 0 at runtime
            "@export\n@pure\nfn f(c: i64[4], a: i64[4], b: i64[4], s: u64) -> i32 { return freivalds_matmul_m61(c, a, b, 2, 2, 2, s) }\n",
        ]
        for src in bad_pure_cases:
            with self.subTest(src=src.strip()):
                with self.assertRaises(xlc.XLError):
                    xlc.compile_source(src)

        # Without @pure/@no_io, --facts accurately infers impure / non-zero-io / entropy / writes_params
        probe_src = """
@export fn f_write(out: f32[4]) -> void { out[0] = 1.0 }
@export fn f_view(a: f32[4]) -> void { let v: view1d_f32 = view1d_make(a, 4, 1) view1d_set(v, 0, 1.0) }
@export fn f_fv0(c: i64[4], a: i64[4], b: i64[4]) -> i32 { return freivalds_matmul_m61(c, a, b, 2, 2, 2, 0) }
@export @pure fn f_fv_det(c: i64[4], a: i64[4], b: i64[4]) -> i32 { return freivalds_matmul_m61(c, a, b, 2, 2, 2, 42) }
"""
        _code, _man, facts = xlc.compile_source_with_facts(probe_src)
        by_name = {f["name"]: f for f in facts["functions"]}
        self.assertFalse(by_name["f_write"]["capabilities"]["inferred_pure"])
        self.assertTrue(by_name["f_write"]["writes_params"])
        self.assertFalse(by_name["f_view"]["capabilities"]["inferred_pure"])
        self.assertTrue(by_name["f_view"]["writes_params"])
        self.assertFalse(by_name["f_fv0"]["capabilities"]["inferred_pure"])
        self.assertFalse(by_name["f_fv0"]["capabilities"]["inferred_zero_io"])
        self.assertFalse(by_name["f_fv0"]["capabilities"]["inferred_zero_entropy"])
        self.assertTrue(by_name["f_fv_det"]["capabilities"]["inferred_pure"])
        self.assertTrue(by_name["f_fv_det"]["capabilities"]["inferred_zero_io"])

        # @no_alloc @no_io violating both emits 2 distinct diagnostics in check_all()
        both_src = """
extern fn host_ext() -> i32
@export
@no_alloc
@no_io
fn f_ext() -> i32 { return host_ext() }
@export
@no_alloc
@no_io
fn f_both(n: usize) -> i32 {
  let p: &u8 = alloc(n)
  print(1)
  free(p)
  return 0
}
"""
        ck = Checker(Parser(lex(both_src)).parse())
        diags = ck.check_all()
        ext_diags = [d.msg for d in diags if "'f_ext'" in d.msg]
        both_diags = [d.msg for d in diags if "'f_both'" in d.msg]
        self.assertEqual(len(ext_diags), 2, ext_diags)
        self.assertTrue(any("@no_alloc" in m for m in ext_diags))
        self.assertTrue(any("@no_io" in m for m in ext_diags))
        self.assertEqual(len(both_diags), 2, both_diags)
        self.assertTrue(any("@no_alloc" in m for m in both_diags))
        self.assertTrue(any("@no_io" in m for m in both_diags))


if __name__ == "__main__":
    unittest.main()
