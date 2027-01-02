# SPDX-License-Identifier: MIT
"""v2.9 tests for wasm pre-flight/streaming loader, Rust FFI emitter, CMake/pkg-config, GPU build targets, dry-run, completions, and fmt --stdin-filename."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402
from xlc_core import bindings, cli  # noqa: E402
from xlc_core.ast_nodes import XLError  # noqa: E402
from xlc_core.checker import Checker  # noqa: E402
from xlc_core.codegen_c import Codegen, manifest_entries  # noqa: E402


def _run_xlc(*args: str, input_text: str | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xlc.py"), *args],
        input=input_text,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
    )


def _parse_and_check(src: str, filename: str = "mod.xl"):
    prog = xlc.Parser(xlc.lex(src), file=filename).parse()
    ck = Checker(prog)
    errs = ck.check_all()
    assert not errs, [e.msg for e in errs]
    return prog, ck


def test_m022_js_build_preflight_missing_wasm_toolchain(tmp_path: Path):
    src = "@export fn add1(x: i32) -> i32 { return x + 1 }\n"
    xl_f = tmp_path / "m022.xl"
    xl_f.write_text(src, encoding="utf-8")
    prog = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()
    out_dir = tmp_path / "should_not_exist"

    with mock.patch.object(bindings, "has_wasm_toolchain", return_value=(False, "wasm-ld not found on PATH")):
        with pytest.raises(XLError, match="wasm-ld not found on PATH"):
            bindings.build_artifacts(prog, str(xl_f), "js", str(out_dir))
    assert not out_dir.exists()


def test_n029_js_wrapper_instantiate_streaming_and_fallback(tmp_path: Path):
    src = "@export fn add_i32(a: i32, b: i32) -> i32 { return a + b }\n"
    prog, ck = _parse_and_check(src, "stream_mod.xl")
    mjs_code, _dts = bindings.emit_js_wrapper(prog, ck, wasm_file="./stream_mod.wasm", module_name="stream_mod")
    assert "WebAssembly.instantiateStreaming(" in mjs_code
    assert ".arrayBuffer()" in mjs_code
    assert "WebAssembly.instantiate(" in mjs_code

    ok_w, why = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_w or not node:
        pytest.skip(f"wasm32/node unavailable: {why}")

    xl_f = tmp_path / "stream_mod.xl"
    xl_f.write_text(src, encoding="utf-8")
    out_dir = tmp_path / "js_out"
    p = xlc.Parser(xlc.lex(src), file=str(xl_f)).parse()
    bindings.build_artifacts(p, str(xl_f), "js", str(out_dir))

    mjs_uri = (out_dir / "stream_mod.mjs").as_uri()
    wasm_path = out_dir / "stream_mod.wasm"
    script = f"""
import {{ readFile }} from 'node:fs/promises';
import {{ loadModule }} from {json.dumps(mjs_uri)};

const raw = await readFile({json.dumps(str(wasm_path))});

// 1. Streaming success path
let streamCalls = 0;
let instCalls = 0;
const origStream = WebAssembly.instantiateStreaming;
const origInst = WebAssembly.instantiate;
WebAssembly.instantiateStreaming = async (resp, imports) => {{
  streamCalls++;
  const r = await resp;
  return await origInst(await r.arrayBuffer(), imports);
}};
WebAssembly.instantiate = async (buf, imports) => {{
  // Node 22 undici lazily calls WebAssembly.instantiate(Module) for llhttp.
  if (!(buf instanceof WebAssembly.Module)) instCalls++;
  return await origInst(buf, imports);
}};
globalThis.fetch = async () => new Response(raw, {{
  status: 200,
  headers: {{ 'Content-Type': 'application/wasm' }},
}});
const m1 = await loadModule({{ source: 'https://example.test/stream_mod.wasm' }});
if (m1.add_i32(20, 22) !== 42) throw new Error('streaming result mismatch');
if (streamCalls !== 1 || instCalls !== 0) {{
  throw new Error(`expected streaming path only: stream=${{streamCalls}} inst=${{instCalls}}`);
}}

// 2. Graceful fallback when instantiateStreaming throws (e.g. bad MIME)
streamCalls = 0;
instCalls = 0;
WebAssembly.instantiateStreaming = async () => {{
  streamCalls++;
  throw new TypeError('Response has unsupported MIME type');
}};
globalThis.fetch = async () => new Response(raw, {{
  status: 200,
  headers: {{ 'Content-Type': 'application/octet-stream' }},
}});
const m2 = await loadModule({{ source: 'https://example.test/stream_mod.wasm' }});
if (m2.add_i32(19, 23) !== 42) throw new Error('fallback result mismatch');
if (streamCalls !== 1 || instCalls !== 1) {{
  throw new Error(`expected fallback path: stream=${{streamCalls}} inst=${{instCalls}}`);
}}

// 3. HTTP error still throws cleanly
globalThis.fetch = async () => new Response('missing', {{ status: 404 }});
let got404 = false;
try {{
  await loadModule({{ source: 'https://example.test/missing.wasm' }});
}} catch (e) {{
  got404 = String(e.message).includes('404');
}}
if (!got404) throw new Error('expected HTTP 404 error');

// 4. Restore and verify Node.js local file compat
WebAssembly.instantiateStreaming = origStream;
WebAssembly.instantiate = origInst;
const m3 = await loadModule();
if (m3.add_i32(1, 41) !== 42) throw new Error('local node load mismatch');
console.log('STREAMING_OK');
"""
    nr = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert nr.returncode == 0, nr.stdout + nr.stderr
    assert nr.stdout.strip() == "STREAMING_OK"


def test_n041_emit_rust_bindings_and_target_rust_build(tmp_path: Path):
    src = """
    @export
    fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }

    @export
    fn scalars(a: f64, b: i32, c: i64, d: u32, e: u64, f: usize, g: bool) -> i64 {
        return g ? c + i64(b) + i64(d) + i64(e) + i64(f) + i64(a) : 0
    }

    @export
    fn type(match: i32) -> i32 { return match + 1 }

    @export
    fn str_skip(s: str) -> usize { return str_len(s) }
    """
    prog, ck = _parse_and_check(src, "rs_ops.xl")
    cg = Codegen(prog, ck)
    man = manifest_entries(prog, ck, cg, target="c")

    # Direct 3-arg call contract
    files = bindings.emit_rust_bindings(man, "rs_ops", "rs_ops.h")
    assert set(files.keys()) == {"Cargo.toml", "build.rs", "src/lib.rs"}
    assert "[dependencies]" not in files["Cargo.toml"]
    assert 'build = "build.rs"' in files["Cargo.toml"]
    assert 'rs_ops.c' in files["build.rs"]
    lib_rs = files["src/lib.rs"]
    assert "#![allow(" in lib_rs
    assert 'extern "C"' in lib_rs
    for tok in ("f32", "f64", "i32", "i64", "u32", "u64", "usize", "bool"):
        assert tok in lib_rs
    assert "pub fn type_(match_: i32) -> i32" in lib_rs
    assert "// skipped export: str_skip (" in lib_rs

    # Full CLI build --target rust
    xl_f = tmp_path / "rs_ops.xl"
    xl_f.write_text(src, encoding="utf-8")
    out_dir = tmp_path / "rs_crate"
    rb = _run_xlc("build", str(xl_f), "--target", "rust", "-o", str(out_dir))
    assert rb.returncode == 0, rb.stderr
    assert "skipped 1 unwrapped @export(s) for target=rust: str_skip" in rb.stderr
    res = json.loads(rb.stdout)
    assert res["target"] == "rust"
    assert (out_dir / "Cargo.toml").is_file()
    assert (out_dir / "build.rs").is_file()
    assert (out_dir / "src" / "lib.rs").is_file()
    assert (out_dir / "rs_ops.c").is_file()
    assert (out_dir / "rs_ops.h").is_file()
    assert (out_dir / "runtime" / "xl_runtime.h").is_file()

    # Read-only input slices should use &[f32] in build_artifacts output
    emitted_lib = (out_dir / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "x: &[f32]" in emitted_lib and "y: &[f32]" in emitted_lib and "out: &mut [f32]" in emitted_lib

    cargo = shutil.which("cargo")
    if not cargo:
        pytest.skip("cargo not available")

    test_dir = out_dir / "tests"
    test_dir.mkdir(exist_ok=True)
    (test_dir / "smoke.rs").write_text(
        """
#[test]
fn test_saxpy_and_scalars() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let y = [10.0f32, 20.0, 30.0, 40.0];
    let mut out = [0.0f32; 4];
    rs_ops::saxpy(&mut out, &x, &y, 2.0, 4);
    assert_eq!(out, [12.0, 24.0, 36.0, 48.0]);
    assert_eq!(rs_ops::scalars(1.0, 2, 3, 4, 5, 6, true), 21);
    assert_eq!(rs_ops::scalars(1.0, 2, 3, 4, 5, 6, false), 0);
    assert_eq!(rs_ops::type_(41), 42);
}

#[test]
#[should_panic]
fn test_short_slice_panics() {
    let x = [1.0f32, 2.0];
    let y = [1.0f32, 2.0];
    let mut out = [0.0f32; 1];
    rs_ops::saxpy(&mut out, &x, &y, 1.0, 2);
}
""".lstrip(),
        encoding="utf-8",
    )
    rt = subprocess.run([cargo, "test", "--offline"], cwd=str(out_dir), capture_output=True, text=True)
    assert rt.returncode == 0, rt.stdout + rt.stderr


def test_n044_cmake_and_pkg_config_for_c_and_cpp(tmp_path: Path):
    src = "@export fn add2(a: f32, b: f32) -> f32 { return a + b }\n"
    xl_f = tmp_path / "pkg_ops.xl"
    xl_f.write_text(src, encoding="utf-8")

    c_dir = tmp_path / "c_out"
    rc = _run_xlc("build", str(xl_f), "--target", "c", "-o", str(c_dir))
    assert rc.returncode == 0, rc.stderr
    c_res = json.loads(rc.stdout)
    c_cmake = c_dir / "pkg_opsConfig.cmake"
    c_pc = c_dir / "pkg_ops.pc"
    assert c_cmake.is_file() and c_pc.is_file()
    assert c_res["cmake"] == str(c_cmake)
    assert c_res["pkg_config"] == str(c_pc)
    assert str(c_cmake) in c_res["files"] and str(c_pc) in c_res["files"]
    assert "add_library(xl::pkg_ops INTERFACE)" in c_cmake.read_text(encoding="utf-8")
    assert "Name: pkg_ops" in c_pc.read_text(encoding="utf-8")

    cpp_dir = tmp_path / "cpp_out"
    rcpp = _run_xlc("build", str(xl_f), "--target", "cpp", "-o", str(cpp_dir))
    assert rcpp.returncode == 0, rcpp.stderr
    cpp_res = json.loads(rcpp.stdout)
    cpp_cmake = cpp_dir / "pkg_opsConfig.cmake"
    cpp_pc = cpp_dir / "pkg_ops.pc"
    assert cpp_cmake.is_file() and cpp_pc.is_file()
    assert cpp_res["cmake"] == str(cpp_cmake)
    assert cpp_res["pkg_config"] == str(cpp_pc)
    cmake_txt = cpp_cmake.read_text(encoding="utf-8")
    assert "add_library(xl::pkg_ops SHARED IMPORTED)" in cmake_txt
    assert "libpkg_ops" in cmake_txt
    pc_txt = cpp_pc.read_text(encoding="utf-8")
    assert "Libs: -L${libdir} -lpkg_ops" in pc_txt

    pkg_cfg = shutil.which("pkg-config")
    if pkg_cfg:
        env = dict(os.environ, PKG_CONFIG_PATH=str(cpp_dir))
        rp = subprocess.run([pkg_cfg, "--cflags", "--libs", "pkg_ops"], env=env, capture_output=True, text=True)
        assert rp.returncode == 0, rp.stderr
        assert "-lpkg_ops" in rp.stdout and str(cpp_dir) in rp.stdout


def test_m039_xlc_build_wgsl_and_cuda_targets(tmp_path: Path):
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "gpu_hlp.xl").write_text("fn bump(x: f32) -> f32 { return x + 3.0 }\n", encoding="utf-8")
    xl_f = tmp_path / "gpu_k.xl"
    xl_f.write_text(
        "import gpu_hlp\n"
        "@export\n"
        "fn k_bump(out: f32[n], x: f32[n], n: usize) -> void {\n"
        "    for i in 0..n { out[i] = bump(x[i]) }\n"
        "}\n",
        encoding="utf-8",
    )

    wgsl_dir = tmp_path / "wgsl_out"
    rw = _run_xlc("build", str(xl_f), "-I", str(inc), "--target", "wgsl", "-o", str(wgsl_dir))
    assert rw.returncode == 0, rw.stderr
    wj = json.loads(rw.stdout)
    assert wj["target"] == "wgsl"
    wgsl_path = wgsl_dir / "gpu_k.wgsl"
    assert wgsl_path.is_file() and (wgsl_dir / "gpu_k_manifest.json").is_file()
    assert "k_bump" in wgsl_path.read_text(encoding="utf-8")

    cuda_dir = tmp_path / "cuda_out"
    rcu = _run_xlc("build", str(xl_f), "-I", str(inc), "--target", "cuda", "-o", str(cuda_dir), "--host")
    assert rcu.returncode == 0, rcu.stderr
    cj = json.loads(rcu.stdout)
    assert cj["target"] == "cuda"
    cu_path = cuda_dir / "gpu_k.cu"
    assert cu_path.is_file() and (cuda_dir / "gpu_k_manifest.json").is_file()
    assert "xl_k_bump" in cu_path.read_text(encoding="utf-8")


def test_n049_xlc_build_dry_run_all_targets_no_compiler(tmp_path: Path):
    xl_f = tmp_path / "plan_mod.xl"
    xl_f.write_text(
        "@export fn add1(x: f32) -> f32 { return x + 1.0 }\n"
        "@export fn scale(out: f32[n], x: f32[n], s: f32, n: usize) -> void { for i in 0..n { out[i] = x[i] * s } }\n"
        "fn helper(x: f32) -> f32 { return x }\n",
        encoding="utf-8",
    )

    for tgt in ("c", "cpp", "python", "js", "rust", "wgsl", "cuda"):
        out_dir = tmp_path / f"dry_{tgt}"
        r = _run_xlc("build", str(xl_f), "--target", tgt, "-o", str(out_dir), "--dry-run")
        assert r.returncode == 0, f"{tgt}: {r.stderr}"
        assert not out_dir.exists(), f"dry-run created {out_dir}"
        plan = json.loads(r.stdout)
        assert plan["schema"] == "xl.build_plan.v1"
        assert plan["target"] == tgt
        assert plan["source"] == str(xl_f)
        assert plan["out_dir"] == str(out_dir)
        assert isinstance(plan["outputs"], list) and len(plan["outputs"]) >= 2
        assert plan["exports"] == ["add1", "scale"]

    # Also verify dry-run never invokes subprocess.run (no gcc/clang)
    import xlc as xlc_mod

    with mock.patch("xlc_core.bindings.subprocess.run", side_effect=AssertionError("compiler invoked during dry-run")):
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli.main(
                ["build", str(xl_f), "--target", "cpp", "--dry-run"],
                load_modules=xlc_mod.load_modules,
                generate=xlc_mod.generate,
                generate_wasm=xlc_mod.generate_wasm,
            )
        assert rc == 0
        plan = json.loads(buf.getvalue())
        assert plan["schema"] == "xl.build_plan.v1" and plan["exports"] == ["add1", "scale"]


def test_n046_xlc_completions_bash_zsh_fish():
    expected_subs = sorted(cli.SUBCOMMANDS)
    for shell in ("bash", "zsh", "fish"):
        r = _run_xlc("completions", shell)
        assert r.returncode == 0, f"{shell}: {r.stderr}"
        txt = r.stdout
        assert txt.strip()
        for sub in expected_subs:
            assert sub in txt, f"missing subcommand {sub!r} in {shell} completions"
        for flag in ("--dry-run", "--stdin-filename", "--target", "--bounds-check", "--json"):
            assert flag in txt or (shell == "fish" and flag[2:] in txt), f"missing flag {flag!r} in {shell}"
        for tgt in ("rust", "wgsl", "cuda"):
            assert tgt in txt, f"missing build target {tgt!r} in {shell}"

        if shell == "bash":
            bash = shutil.which("bash")
            if bash:
                chk = subprocess.run([bash, "-n"], input=txt, capture_output=True, text=True)
                assert chk.returncode == 0, chk.stderr
        elif shell == "zsh":
            assert txt.startswith("#compdef xlc\n")
            assert txt.count("{") == txt.count("}")
        elif shell == "fish":
            assert "complete -c xlc" in txt

    bad = _run_xlc("completions", "powershell")
    assert bad.returncode != 0


def test_m050_xlc_fmt_stdin_filename():
    messy = "fn f(x: i32) -> i32 {\nreturn x + 1\n}\n"
    vname = "virtual/demo_mod.xl"

    r_json = _run_xlc("fmt", "-", "--json", "--stdin-filename", vname, input_text=messy)
    assert r_json.returncode == 0, r_json.stderr
    rep = json.loads(r_json.stdout)
    assert rep["schema"] == "xl.fmt.v1"
    assert rep["ok"] is True
    assert rep["files"] == [{"path": vname, "changed": True}]

    r_diff = _run_xlc("fmt", "-", "--diff", "--stdin-filename", vname, input_text=messy)
    assert r_diff.returncode == 0, r_diff.stderr
    assert f"--- a/{vname}" in r_diff.stdout
    assert f"+++ b/{vname}" in r_diff.stdout
    assert "<stdin>" not in r_diff.stdout

    r_chk = _run_xlc("fmt", "-", "--check", "--stdin-filename", vname, input_text=messy)
    assert r_chk.returncode == 1
    assert f"xlc fmt: {vname}: needs formatting" in r_chk.stderr

    # Default behavior unchanged when --stdin-filename is omitted
    r_def = _run_xlc("fmt", "-", "--json", input_text=messy)
    assert r_def.returncode == 0
    assert json.loads(r_def.stdout)["files"] == [{"path": "<stdin>", "changed": True}]
