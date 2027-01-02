# SPDX-License-Identifier: MIT
"""v2.7 tests for TypeScript .d.ts emission, C++17/20 .hpp bindings, xlc init, xlc doctor, and xlc check --json."""
from __future__ import annotations

import argparse
import json
import os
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
from xlc_core.checker import Checker  # noqa: E402


def _run_xlc(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xlc.py"), *args],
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


def test_emit_ts_declarations_type_matrix_and_skipped_exports(tmp_path: Path):
    src = """
    @export
    fn arrays_all(
        a: f32[n],
        b: f64[n],
        c: i32[n],
        d: u32[n],
        e: i8[n],
        f: u8[n],
        g: i64[n],
        h: u64[n],
        n: usize
    ) -> void {
        for i in 0..n {
            a[i] = f32(c[i])
        }
    }

    @export
    fn scalars_all(
        a: i64,
        b: u64,
        c: i32,
        d: u16,
        e: f32,
        f: f64,
        g: bool
    ) -> i64 {
        return g ? a + i64(b) : i64(c) + i64(d) + i64(e) + i64(f)
    }

    @export
    fn ret_u64(x: u64) -> u64 { return x + 1 }

    @export
    fn ret_bool(x: i32) -> bool { return x > 0 }

    @export
    fn noop() -> void {}

    @export
    fn take_str(s: str) -> usize { return str_len(s) }
    """
    prog, ck = _parse_and_check(src, "types.xl")
    dts = bindings.emit_ts_declarations(prog, ck, module_name="types")

    assert ": any;" not in dts
    assert "export interface LoadOptions {" in dts
    assert "export interface XlModule {" in dts
    assert "export function loadModule(options?: LoadOptions): Promise<XlModule>;" in dts
    assert (
        "arrays_all("
        "a?: Float32Array | number[] | null, "
        "b?: Float64Array | number[] | null, "
        "c?: Int32Array | number[] | null, "
        "d?: Uint32Array | number[] | null, "
        "e?: Int8Array | number[] | null, "
        "f?: Uint8Array | number[] | null, "
        "g?: BigInt64Array | (bigint | number)[] | null, "
        "h?: BigUint64Array | (bigint | number)[] | null, "
        "n?: number"
        "):"
    ) in dts
    assert "scalars_all(a: bigint, b: bigint, c: number, d: number, e: number, f: number, g: boolean): bigint;" in dts
    assert "ret_u64(x: bigint): bigint;" in dts
    assert "ret_bool(x: number): boolean;" in dts
    assert "noop(): void;" in dts
    assert "// skipped export: take_str (" in dts

    ok_w, why = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_w or not node:
        pytest.skip(f"wasm32/node unavailable: {why}")

    js_src = """
    @export
    fn scale_f32(out: f32[n], inp: f32[n], s: f32, n: usize) -> void {
        for i in 0..n { out[i] = inp[i] * s }
    }
    @export
    fn add_i64(a: i64, b: i64) -> i64 { return a + b }
    """
    xl_f = tmp_path / "tsmod.xl"
    xl_f.write_text(js_src, encoding="utf-8")
    out_dir = tmp_path / "js_out"
    p_js = xlc.Parser(xlc.lex(js_src), file=str(xl_f)).parse()
    res = bindings.build_artifacts(p_js, str(xl_f), "js", str(out_dir))
    assert "dts" in res
    dts_path = Path(res["dts"])
    assert dts_path.is_file() and str(dts_path) in res["files"]
    dts_txt = dts_path.read_text(encoding="utf-8")
    assert "export interface LoadOptions {" in dts_txt
    assert "export interface XlModule {" in dts_txt
    assert "export function loadModule(options?: LoadOptions): Promise<XlModule>;" in dts_txt
    assert "add_i64(a: bigint, b: bigint): bigint;" in dts_txt

    mjs_uri = (out_dir / "tsmod.mjs").as_uri()
    wasm_uri = (out_dir / "tsmod.wasm").as_uri()
    script = (
        f"import {{ loadModule }} from {json.dumps(mjs_uri)};\n"
        f"const m = await loadModule({{ source: {json.dumps(wasm_uri)} }});\n"
        "const out = m.scale_f32(null, new Float32Array([1, 2, 3]), 4.0);\n"
        "const sum = m.add_i64(10n, 32n);\n"
        "console.log(JSON.stringify({ out: Array.from(out), sum: sum.toString() }));\n"
    )
    nr = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert nr.returncode == 0, nr.stderr
    assert json.loads(nr.stdout) == {"out": [4, 8, 12], "sum": "42"}


def test_cpp17_and_cpp20_target_and_emit_cpp_header(tmp_path: Path):
    gpp = shutil.which("g++")
    if not gpp:
        pytest.skip("g++ not available")

    src = """
    struct Pair {
        a: f32,
        b: f32,
    }

    @export
    fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
        for i in 0..n { out[i] = a * x[i] + y[i] }
    }

    @export
    fn dot4(x: f32[4], y: f32[4]) -> f32 {
        let s: f32 = 0.0
        for i in 0..4 { s += x[i] * y[i] }
        return s
    }

    @export
    fn scale2d(out: f32[m][n], inp: f32[m][n], s: f32, m: usize, n: usize) -> void {
        for r in 0..m {
            for c in 0..n {
                out[r, c] = inp[r, c] * s
            }
        }
    }

    @export
    fn pair_sum(p: &Pair) -> f32 { return p.a + p.b }

    @export
    fn kw_param(namespace: i32, class: i32) -> i32 { return namespace + class }

    @export
    fn str_skip(s: str) -> usize { return str_len(s) }
    """
    xl_f = tmp_path / "vec_ops.xl"
    xl_f.write_text(src, encoding="utf-8")
    out_dir = tmp_path / "cpp_out"

    rb = _run_xlc("build", str(xl_f), "--target", "cpp", "-o", str(out_dir))
    assert rb.returncode == 0, rb.stderr
    assert "skipped 1 unwrapped @export(s) for target=cpp: str_skip" in rb.stderr
    res = json.loads(rb.stdout)
    assert res["target"] == "cpp"
    for key in ("lib", "header", "c_header"):
        assert Path(res[key]).is_file(), f"missing {key}: {res}"
    assert (out_dir / "vec_ops.c").is_file()
    assert (out_dir / "vec_ops.h").is_file()
    assert (out_dir / "vec_ops.hpp").is_file()
    assert (out_dir / "libvec_ops.so").is_file() or Path(res["lib"]).is_file()

    hpp_txt = (out_dir / "vec_ops.hpp").read_text(encoding="utf-8")
    assert "namespace xl::vec_ops {" in hpp_txt
    assert "#if __cplusplus >= 202002L" in hpp_txt
    assert "std::span<" in hpp_txt
    assert "// skipped export: str_skip (" in hpp_txt
    assert " restrict " not in hpp_txt

    # Compile and execute under C++17 (standalone .hpp with skipped str export)
    drv17 = tmp_path / "drv17.cpp"
    drv17.write_text(
        '#include <cmath>\n'
        '#include <cstdio>\n'
        '#include <vector>\n'
        '#include "vec_ops.hpp"\n'
        'int main() {\n'
        '    const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};\n'
        '    const std::vector<float> y{10.0f, 20.0f, 30.0f, 40.0f};\n'
        '    std::vector<float> out(4, 0.0f);\n'
        '    xl::vec_ops::saxpy(out.data(), x.data(), y.data(), 2.0f, out.size());\n'
        '    if (std::fabs(out[0] - 12.0f) > 1e-5f || std::fabs(out[3] - 48.0f) > 1e-5f) return 2;\n'
        '    if (std::fabs(xl::vec_ops::dot4(x.data(), y.data()) - 300.0f) > 1e-4f) return 3;\n'
        '    std::vector<float> m_in{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};\n'
        '    std::vector<float> m_out(6, 0.0f);\n'
        '    xl::vec_ops::scale2d(m_out.data(), m_in.data(), 3.0f, 2, 3);\n'
        '    if (std::fabs(m_out[5] - 18.0f) > 1e-5f) return 4;\n'
        '    Pair p{1.5f, 2.5f};\n'
        '    if (std::fabs(xl::vec_ops::pair_sum(&p) - 4.0f) > 1e-5f) return 5;\n'
        '    if (xl::vec_ops::kw_param(19, 23) != 42) return 6;\n'
        '    std::puts("CPP17_OK");\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )

    # Also confirm co-including BOTH .h and .hpp compiles cleanly when no xl_str export is present
    co_xl = tmp_path / "co_ops.xl"
    co_xl.write_text(
        "struct Pair { a: f32, b: f32 }\n"
        "@export fn pair_sum(p: &Pair) -> f32 { return p.a + p.b }\n"
        "@export fn kw_add(namespace: i32, class: i32) -> i32 { return namespace + class }\n",
        encoding="utf-8",
    )
    co_out = tmp_path / "co_out"
    rco = _run_xlc("build", str(co_xl), "--target", "cpp", "-o", str(co_out))
    assert rco.returncode == 0, rco.stderr
    co_drv = tmp_path / "co_drv.cpp"
    co_drv.write_text(
        '#include "co_ops.h"\n'
        '#include "co_ops.hpp"\n'
        'int main() { Pair p{1.0f, 2.0f}; return (xl::co_ops::pair_sum(&p) == 3.0f && xl::co_ops::kw_add(2, 3) == 5) ? 0 : 1; }\n',
        encoding="utf-8",
    )
    co_chk = subprocess.run(
        [gpp, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{co_out}", str(co_drv), "-fsyntax-only"],
        capture_output=True, text=True,
    )
    assert co_chk.returncode == 0, co_chk.stderr
    exe17 = tmp_path / "drv17"
    c17 = subprocess.run(
        [
            gpp, "-std=c++17", "-Wall", "-Wextra", "-Werror",
            f"-I{out_dir}", str(drv17),
            f"-L{out_dir}", f"-Wl,-rpath,{out_dir}", "-lvec_ops",
            "-o", str(exe17),
        ],
        capture_output=True, text=True,
    )
    assert c17.returncode == 0, c17.stderr
    r17 = subprocess.run([str(exe17)], capture_output=True, text=True)
    assert r17.returncode == 0 and r17.stdout.strip() == "CPP17_OK", r17.stdout + r17.stderr

    # Compile and execute C++20 std::span overloads if supported by host g++
    probe20 = subprocess.run(
        [gpp, "-std=c++20", "-x", "c++", "-fsyntax-only", "-"],
        input="#include <span>\nint main(){return 0;}\n",
        capture_output=True, text=True,
    )
    if probe20.returncode == 0:
        drv20 = tmp_path / "drv20.cpp"
        drv20.write_text(
            '#include <cmath>\n'
            '#include <cstdio>\n'
            '#include <span>\n'
            '#include <vector>\n'
            '#include "vec_ops.hpp"\n'
            'int main() {\n'
            '    const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};\n'
            '    const std::vector<float> y{10.0f, 20.0f, 30.0f, 40.0f};\n'
            '    std::vector<float> out(4, 0.0f);\n'
            '    xl::vec_ops::saxpy(std::span<float>(out), std::span<const float>(x), std::span<const float>(y), 2.0f);\n'
            '    if (std::fabs(out[2] - 36.0f) > 1e-5f) return 2;\n'
            '    xl::vec_ops::saxpy(std::span<float>(out), std::span<const float>(x), std::span<const float>(y), 3.0f, 4);\n'
            '    if (std::fabs(out[3] - 52.0f) > 1e-5f) return 3;\n'
            '    if (std::fabs(xl::vec_ops::dot4(std::span<const float>(x), std::span<const float>(y)) - 300.0f) > 1e-4f) return 4;\n'
            '    std::vector<float> m_in{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};\n'
            '    std::vector<float> m_out(6, 0.0f);\n'
            '    xl::vec_ops::scale2d(std::span<float>(m_out), std::span<const float>(m_in), 2.0f, 2, 3);\n'
            '    if (std::fabs(m_out[5] - 12.0f) > 1e-5f) return 5;\n'
            '    std::puts("CPP20_OK");\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        exe20 = tmp_path / "drv20"
        c20 = subprocess.run(
            [
                gpp, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                f"-I{out_dir}", str(drv20),
                f"-L{out_dir}", f"-Wl,-rpath,{out_dir}", "-lvec_ops",
                "-o", str(exe20),
            ],
            capture_output=True, text=True,
        )
        assert c20.returncode == 0, c20.stderr
        r20 = subprocess.run([str(exe20)], capture_output=True, text=True)
        assert r20.returncode == 0 and r20.stdout.strip() == "CPP20_OK", r20.stdout + r20.stderr

    # Digit-prefixed stem + C++ keyword namespace remain valid C++17
    prog_kw, ck_kw = _parse_and_check("@export fn class(x: i32) -> i32 { return x + 1 }\n", "2d.xl")
    hpp_kw = bindings.emit_cpp_header(prog_kw, ck_kw, header_name="2d.hpp", namespace="2d")
    assert "namespace xl::xl_2d {" in hpp_kw
    assert "inline int32_t class_(int32_t x) noexcept" in hpp_kw
    chk_kw = subprocess.run(
        [gpp, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-fsyntax-only", "-"],
        input=hpp_kw, capture_output=True, text=True,
    )
    assert chk_kw.returncode == 0, chk_kw.stderr


def test_xlc_init_scaffold_check_test_and_force(tmp_path: Path):
    proj = tmp_path / "my_kernel"
    ri = _run_xlc("init", str(proj), "--name", "demo-kernel")
    assert ri.returncode == 0, ri.stderr
    main_xl = proj / "main.xl"
    xl_toml = proj / "xl.toml"
    readme = proj / "README.md"
    assert main_xl.is_file() and xl_toml.is_file() and readme.is_file()

    src_txt = main_xl.read_text(encoding="utf-8")
    for tok in ("@export", "@pure", "@no_alloc", "@no_io", "@prop"):
        assert tok in src_txt
    toml_txt = xl_toml.read_text(encoding="utf-8")
    assert 'name = "demo-kernel"' in toml_txt and 'license = "MIT"' in toml_txt
    assert "MIT" in readme.read_text(encoding="utf-8")

    # Generated project passes xlc check, xlc check --json, and xlc test (incl. special floats)
    rc = _run_xlc("check", str(main_xl))
    assert rc.returncode == 0, rc.stderr
    rcj = _run_xlc("check", str(main_xl), "--json")
    assert rcj.returncode == 0, rcj.stderr
    cj = json.loads(rcj.stdout)
    assert cj["ok"] is True and "saxpy" in cj["exports"] and cj["errors"] == []

    rt = _run_xlc("test", str(main_xl), "--prop-runs", "50", "--prop-special-floats")
    assert rt.returncode == 0, rt.stdout + rt.stderr

    # Refuses non-empty dir unless --force
    refused = _run_xlc("init", str(proj))
    assert refused.returncode == 1 and "--force" in refused.stderr

    forced = _run_xlc("init", str(proj), "--force")
    assert forced.returncode == 0, forced.stderr

    # Refuses regular file target
    file_target = tmp_path / "not_a_dir"
    file_target.write_text("x", encoding="utf-8")
    bad_file = _run_xlc("init", str(file_target))
    assert bad_file.returncode == 1


def test_xlc_doctor_json_human_and_missing_cc(tmp_path: Path):
    rj = _run_xlc("doctor", "--json")
    assert rj.returncode == 0, rj.stderr
    data = json.loads(rj.stdout)
    assert data["ok"] is True
    assert data["version"] == xlc.__version__
    assert data["python"]["ok"] is True
    assert data["compilers"]["cc"] is not None
    assert set(data["compilers"]) >= {"cc", "gcc", "clang", "g++"}
    assert set(data["tools"]) >= {
        "clang_wasm32", "wasm_ld", "wasm_toolchain", "node", "nvcc", "naga", "lean"
    }
    assert data["runtime"]["ok"] is True and data["runtime"]["count"] >= 1
    assert isinstance(data["docs_wasm"], list)
    for w in data["docs_wasm"]:
        assert w["zero_imports"] is True, w

    rh = _run_xlc("doctor")
    assert rh.returncode == 0, rh.stderr
    assert "xlc doctor: OK" in rh.stdout and "runtime/*.h:" in rh.stdout

    # Missing core C compiler causes exit 1 and ok=False
    with mock.patch.object(cli.shutil, "which", return_value=None), mock.patch.object(
        cli, "has_wasm_toolchain", return_value=(False, "missing")
    ):
        rc = cli._cmd_doctor(argparse.Namespace(json=True))
    assert rc == 1

    # _find_lean discovers ~/.elan/bin/lean when PATH has no lean
    fake_home = tmp_path / "home"
    elan_dir = fake_home / ".elan" / "bin"
    elan_dir.mkdir(parents=True)
    exe = "lean.exe" if os.name == "nt" else "lean"
    fake_lean = elan_dir / exe
    fake_lean.write_text("#!/bin/sh\n", encoding="utf-8")
    with mock.patch.object(cli.shutil, "which", return_value=None), mock.patch.object(
        cli.Path, "home", return_value=fake_home
    ):
        assert cli._find_lean() == str(fake_lean)


def test_xlc_check_json_valid_parse_type_and_missing(tmp_path: Path):
    good = tmp_path / "good.xl"
    good.write_text(
        "@export fn add1(x: i32) -> i32 { return x + 1 }\n"
        "@export fn mul2(x: i32) -> i32 { return x * 2 }\n"
        "fn helper(x: i32) -> i32 { return x }\n",
        encoding="utf-8",
    )
    rg = _run_xlc("check", str(good), "--json")
    assert rg.returncode == 0, rg.stderr
    assert rg.stderr == ""
    dg = json.loads(rg.stdout)
    assert dg == {
        "ok": True,
        "file": str(good),
        "version": xlc.__version__,
        "exports": ["add1", "mul2"],
        "errors": [],
    }

    bad = tmp_path / "bad.xl"
    bad.write_text(
        "fn a( -> i32 { return 1 }\n"
        "fn b() -> i32 { return missing_sym_42 }\n",
        encoding="utf-8",
    )
    rb = _run_xlc("check", str(bad), "--json")
    assert rb.returncode == 1
    db = json.loads(rb.stdout)
    assert db["ok"] is False
    assert db["file"] == str(bad)
    assert db["version"] == xlc.__version__
    assert db["exports"] == []
    assert len(db["errors"]) >= 2
    for err in db["errors"]:
        assert {"line", "col", "message"} <= set(err)
        assert isinstance(err["line"], int) and isinstance(err["col"], int)
        assert isinstance(err["message"], str) and err["message"]
    assert any("missing_sym_42" in e["message"] for e in db["errors"])

    rm = _run_xlc("check", str(tmp_path / "does_not_exist.xl"), "--json")
    assert rm.returncode == 1
    dm = json.loads(rm.stdout)
    assert dm["ok"] is False and len(dm["errors"]) == 1
    assert {"line", "col", "message"} <= set(dm["errors"][0])
