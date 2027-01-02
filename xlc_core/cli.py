"""Unified CLI for xlc v2.0 (legacy `xlc input -o out` + build/run/check/cert/info subcommands)."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from .ast_nodes import Fn, Program, XLError
from .bench import bench_xl_program, parse_dim_specs
from .bindings import _detect_cc, build_artifacts, run_xl_program
from .certs import cert_verification_mode, load_and_verify_cert, sign_cert_payload
from .checker import Checker
from .codegen_c import (
    _checker_only_facts,
    compile_wasm_program,
    generate_with_facts,
    validate_program_certs,
)
from .ed25519 import keygen
from .facts import attach_facts_metadata
from .fmt import diff_document, format_document
from .paths import default_c_flags, default_simd_flags, find_lib_dir, find_runtime_dir
from .propcheck import check_xl_properties
from .superspear import lower_superspear_to_xl
from .wasm import has_wasm_toolchain, verify_wasm_zero_imports

VERSION = "2.9.0"
SUBCOMMANDS = {"build", "run", "check", "test", "cert", "info", "fmt", "bench", "init", "doctor", "completions"}

_BUILD_TARGETS = ("c", "cpp", "python", "js", "rust", "wgsl", "cuda")
_COMPLETION_SHELLS = ("bash", "zsh", "fish")
_CLI_SPEC: dict[str, dict[str, Any]] = {
    "build": {
        "flags": [
            "--target", "-o", "--out-dir", "-I", "--include-dir",
            "--bounds-check", "--line-directives", "--facts",
            "--cert-json", "--cert-pubkey", "--require-cert-sig",
            "--cc", "--cflags", "--dry-run", "--host", "--cuda-graph",
        ],
        "value_choices": {"--target": list(_BUILD_TARGETS)},
    },
    "run": {
        "flags": [
            "--fn", "-I", "--include-dir", "--bounds-check",
            "--cert-json", "--cert-pubkey", "--require-cert-sig",
            "--cc", "--cflags",
        ],
    },
    "check": {
        "flags": [
            "-I", "--include-dir", "--bounds-check", "--facts",
            "--cert-json", "--cert-pubkey", "--require-cert-sig", "--json",
        ],
    },
    "test": {
        "flags": [
            "-I", "--include-dir", "--prop-runs", "--prop-seed",
            "--prop-special-floats", "--prop-json", "--bounds-check",
            "--cert-json", "--cert-pubkey", "--require-cert-sig",
            "--cc", "--cflags", "--json",
        ],
    },
    "cert": {
        "subcommands": {
            "keygen": ["--out-priv", "--out-pub"],
            "sign": ["--key", "-o", "--output"],
            "verify": ["--pubkey", "--require-signature"],
        },
        "flags": [],
    },
    "info": {"flags": []},
    "fmt": {
        "flags": [
            "--check", "--diff", "-w", "--write",
            "--indent", "--json", "--stdin-filename",
        ],
    },
    "bench": {
        "flags": [
            "--fn", "--dim", "--warmup", "--iters", "--bounds-check",
            "--cc", "--cflags", "-I", "--include-dir",
            "--cert", "--cert-json", "--cert-pubkey", "--require-cert-sig", "--json",
        ],
    },
    "init": {"flags": ["--name", "--force"]},
    "doctor": {"flags": ["--json"]},
    "completions": {"positional_choices": list(_COMPLETION_SHELLS), "flags": []},
}


def generate_completions(shell: str) -> str:
    """Generate a shell completion script for bash, zsh, or fish."""
    if shell not in _COMPLETION_SHELLS:
        raise XLError(f"unsupported completion shell: {shell!r} (expected bash, zsh, or fish)")
    subcmds = sorted(_CLI_SPEC.keys())
    if shell == "bash":
        cases: list[str] = []
        for cmd in subcmds:
            spec = _CLI_SPEC[cmd]
            if cmd == "cert":
                sub_names = " ".join(sorted(spec["subcommands"].keys()))
                sub_cases = "\n".join(
                    f'        {sc}) COMPREPLY=( $(compgen -W "{" ".join(flags)}" -- "$cur") ); return 0 ;;'
                    for sc, flags in sorted(spec["subcommands"].items())
                )
                cases.append(
                    f"    cert)\n"
                    f"      case \"${{COMP_WORDS[2]}}\" in\n"
                    f"{sub_cases}\n"
                    f"        *) COMPREPLY=( $(compgen -W \"{sub_names}\" -- \"$cur\") ); return 0 ;;\n"
                    f"      esac\n"
                    f"      ;;"
                )
            elif cmd == "completions":
                sh_list = " ".join(spec["positional_choices"])
                cases.append(
                    f"    completions)\n"
                    f"      COMPREPLY=( $(compgen -W \"{sh_list}\" -- \"$cur\") )\n"
                    f"      return 0\n"
                    f"      ;;"
                )
            else:
                flags_str = " ".join(spec["flags"])
                value_block = ""
                for fl, chs in spec.get("value_choices", {}).items():
                    value_block += (
                        f'      if [[ "$prev" == "{fl}" ]]; then\n'
                        f'        COMPREPLY=( $(compgen -W "{" ".join(chs)}" -- "$cur") )\n'
                        f'        return 0\n'
                        f'      fi\n'
                    )
                cases.append(
                    f"    {cmd})\n"
                    f"{value_block}"
                    f"      if [[ \"$cur\" == -* ]]; then\n"
                    f"        COMPREPLY=( $(compgen -W \"{flags_str}\" -- \"$cur\") )\n"
                    f"        return 0\n"
                    f"      fi\n"
                    f"      COMPREPLY=( $(compgen -f -- \"$cur\") )\n"
                    f"      return 0\n"
                    f"      ;;"
                )
        global_opts = "--version --help -h"
        return "\n".join([
            "# SPDX-License-Identifier: MIT",
            "# bash completion for xlc",
            "_xlc_completions() {",
            "  local cur prev cmd",
            "  COMPREPLY=()",
            '  cur="${COMP_WORDS[COMP_CWORD]}"',
            '  prev="${COMP_WORDS[COMP_CWORD-1]}"',
            '  cmd="${COMP_WORDS[1]}"',
            "  if [[ ${COMP_CWORD} -eq 1 ]]; then",
            f'    COMPREPLY=( $(compgen -W "{" ".join(subcmds)} {global_opts}" -- "$cur") )',
            "    return 0",
            "  fi",
            '  case "$cmd" in',
            *cases,
            "    *)",
            '      COMPREPLY=( $(compgen -f -- "$cur") )',
            "      ;;",
            "  esac",
            "}",
            "complete -F _xlc_completions xlc xlc.py",
            "",
        ])

    if shell == "zsh":
        sub_desc = {
            "build": "Build C/C++/Python/JS/Rust/WGSL/CUDA artifacts",
            "run": "Compile and run a scalar XL function",
            "check": "Type-check and verify an XL program",
            "test": "Run deterministic @prop property checks",
            "cert": "Manage Ed25519 Bernstein certificates",
            "info": "Print compiler and toolchain JSON info",
            "fmt": "Format XL source files",
            "bench": "Benchmark an exported XL kernel",
            "init": "Scaffold a new XL project",
            "doctor": "Diagnose compiler, WASM, GPU, and Lean tooling",
            "completions": "Print shell completion script",
        }
        cmd_lines = "\n".join(f"    '{c}:{sub_desc.get(c, c)}'" for c in subcmds)
        case_blocks: list[str] = []
        for cmd in subcmds:
            spec = _CLI_SPEC[cmd]
            if cmd == "cert":
                sc_list = " ".join(f"'{sc}'" for sc in sorted(spec["subcommands"].keys()))
                sc_cases = "\n".join(
                    f"        {sc}) compadd -- {' '.join(flags)} ;;"
                    for sc, flags in sorted(spec["subcommands"].items())
                )
                case_blocks.append(
                    f"    cert)\n"
                    f"      if (( CURRENT == 3 )); then\n"
                    f"        local -a cert_cmds=({sc_list})\n"
                    f"        _describe 'cert subcommand' cert_cmds\n"
                    f"      else\n"
                    f"        case ${{words[3]}} in\n"
                    f"{sc_cases}\n"
                    f"        esac\n"
                    f"      fi\n"
                    f"      ;;"
                )
            elif cmd == "completions":
                sh_str = " ".join(spec["positional_choices"])
                case_blocks.append(
                    f"    completions)\n"
                    f"      compadd -- {sh_str}\n"
                    f"      ;;"
                )
            else:
                vchoices = spec.get("value_choices", {})
                vc_block = ""
                for fl, chs in vchoices.items():
                    vc_block += (
                        f"      if [[ ${{words[CURRENT-1]}} == '{fl}' ]]; then\n"
                        f"        compadd -- {' '.join(chs)}\n"
                        f"        return\n"
                        f"      fi\n"
                    )
                fl_str = " ".join(spec["flags"])
                if fl_str:
                    body = f"{vc_block}      if [[ ${{words[CURRENT]}} == -* ]]; then compadd -- {fl_str}; else _files; fi"
                else:
                    body = "      _files"
                case_blocks.append(f"    {cmd})\n{body}\n      ;;")
        return "\n".join([
            "#compdef xlc",
            "# SPDX-License-Identifier: MIT",
            "_xlc() {",
            "  local -a subcmds=(",
            cmd_lines,
            "  )",
            "  if (( CURRENT == 2 )); then",
            "    _describe 'xlc subcommand' subcmds",
            "    return",
            "  fi",
            "  case ${words[2]} in",
            *case_blocks,
            "  esac",
            "}",
            '_xlc "$@"',
            "",
        ])

    # fish
    fish_lines = [
        "# SPDX-License-Identifier: MIT",
        "# fish completion for xlc",
        f"set -l __xlc_subcmds {' '.join(subcmds)}",
        "complete -c xlc -f -n 'not __fish_seen_subcommand_from $__xlc_subcmds' -a \"$__xlc_subcmds\"",
    ]
    for cmd in subcmds:
        spec = _CLI_SPEC[cmd]
        if cmd == "cert":
            for sc, flags in sorted(spec["subcommands"].items()):
                fish_lines.append(f"complete -c xlc -f -n '__fish_seen_subcommand_from cert; and not __fish_seen_subcommand_from keygen sign verify' -a '{sc}'")
                for fl in flags:
                    if fl.startswith("--"):
                        fish_lines.append(f"complete -c xlc -n '__fish_seen_subcommand_from cert; and __fish_seen_subcommand_from {sc}' -l {fl[2:]}")
                    elif fl.startswith("-"):
                        fish_lines.append(f"complete -c xlc -n '__fish_seen_subcommand_from cert; and __fish_seen_subcommand_from {sc}' -s {fl[1:]}")
        elif cmd == "completions":
            fish_lines.append(f"complete -c xlc -f -n '__fish_seen_subcommand_from completions' -a '{' '.join(spec['positional_choices'])}'")
        else:
            vchoices = spec.get("value_choices", {})
            for fl in spec["flags"]:
                opt_flag = f"-l {fl[2:]}" if fl.startswith("--") else f"-s {fl[1:]}"
                if fl in vchoices:
                    fish_lines.append(
                        f"complete -c xlc -f -n '__fish_seen_subcommand_from {cmd}' {opt_flag} -a '{' '.join(vchoices[fl])}'"
                    )
                else:
                    fish_lines.append(
                        f"complete -c xlc -n '__fish_seen_subcommand_from {cmd}' {opt_flag}"
                    )
    fish_lines.append("")
    return "\n".join(fish_lines)


def _cmd_completions(args: argparse.Namespace) -> int:
    sys.stdout.write(generate_completions(args.shell))
    return 0


def render_error(ex: XLError, src: Optional[str], name: Optional[str] = None) -> str:
    """`line:col: message` plus the source line and a caret, when known."""
    if ex.line is None or src is None:
        return f"xlc: error: {ex.msg}"
    lines = src.splitlines()
    text = lines[ex.line - 1] if 0 < ex.line <= len(lines) else ""
    col = ex.col or 1
    where = f"{name}:{ex.line}:{col}" if name else f"{ex.line}:{col}"
    return f"xlc: error: {where}: {ex.msg}\n  {text}\n  {' ' * (col - 1)}^"


def _format_exc(ex: XLError, sources: dict[str, str], *, always_show_file: bool = False) -> str:
    src = sources.get(ex.file) if ex.file else None
    if src is None and sources:
        src = next(iter(sources.values()))
    name = os.path.basename(ex.file) if ex.file and (always_show_file or len(sources) > 1) else None
    return render_error(ex, src, name)


def _compile_gpu_source_compat(
    xlc_gpu_mod: Any,
    *,
    include_dirs: list[str],
    **kwargs: Any,
) -> tuple[str, list[dict[str, Any]]]:
    if "include_dirs" in inspect.signature(xlc_gpu_mod.compile_gpu_source).parameters:
        kwargs["include_dirs"] = include_dirs
    return xlc_gpu_mod.compile_gpu_source(**kwargs)


def _enrich_facts(
    report: dict[str, Any],
    *,
    input_path: str,
    sources: dict[str, str],
    bounds_check: bool,
    cflags: list[str],
    certs: Optional[list[dict[str, Any]]],
) -> dict[str, Any]:
    root_abs = os.path.abspath(input_path)
    src_text = sources.get(input_path)
    if src_text is None:
        for p, s in sources.items():
            if os.path.abspath(p) == root_abs:
                src_text = s
                break
    src_sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest() if src_text is not None else None
    mod_shas = {
        os.path.abspath(p): hashlib.sha256(s.encode("utf-8")).hexdigest()
        for p, s in sources.items()
    }
    return attach_facts_metadata(
        report,
        source_sha256=src_sha,
        module_sha256s=mod_shas or None,
        bounds_check=bounds_check,
        cflags=cflags,
        certs=certs or [],
    )


def _load_certs(
    paths: list[str],
    *,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> list[dict[str, Any]]:
    return [
        load_and_verify_cert(
            p,
            error_cls=XLError,
            expected_pubkey=expected_pubkey,
            require_signature=require_signature,
        )
        for p in paths
    ]


def _resolve_include_dirs(extra: list[str]) -> list[str]:
    dirs = [d for d in extra if d]
    lib_dir = str(find_lib_dir())
    if lib_dir not in dirs:
        dirs.append(lib_dir)
    return dirs


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "version": VERSION,
        "runtime_dir": str(find_runtime_dir()),
        "lib_dir": str(find_lib_dir()),
        "simd_flags": default_simd_flags(),
        "default_cflags": default_c_flags(),
        "cc": shutil.which("clang") or shutil.which("gcc") or shutil.which("cc"),
        "clang": shutil.which("clang"),
        "gcc": shutil.which("gcc"),
        "wasm_ld": shutil.which("wasm-ld") or shutil.which("wasm-ld-18"),
        "wasm_toolchain": has_wasm_toolchain(),
        "nvcc": shutil.which("nvcc"),
        "node": shutil.which("node"),
    }
    print(json.dumps(info, indent=2))
    return 0


def _find_lean() -> Optional[str]:
    found = shutil.which("lean")
    if found:
        return found
    exe = "lean.exe" if os.name == "nt" else "lean"
    elan_lean = Path.home() / ".elan" / "bin" / exe
    if elan_lean.is_file():
        return str(elan_lean)
    return None


def _probe_clang_wasm32(clang_path: Optional[str]) -> tuple[bool, str]:
    if not clang_path:
        return False, "clang not found on PATH"
    try:
        with tempfile.TemporaryDirectory(prefix="xl_wasm_probe_") as td:
            out_obj = Path(td) / "probe.o"
            r = subprocess.run(
                [clang_path, "--target=wasm32", "-ffreestanding", "-nostdlib", "-x", "c", "-c", "-", "-o", str(out_obj)],
                input="int xl_doctor_probe(void) { return 0; }\n",
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode == 0 and out_obj.is_file():
                return True, f"{clang_path} --target=wasm32"
            detail = (r.stderr or r.stdout or "exit non-zero").strip().splitlines()[0]
            return False, detail
    except (OSError, subprocess.SubprocessError) as ex:
        return False, str(ex)


def _cmd_doctor(args: argparse.Namespace) -> int:
    gcc_path = shutil.which("gcc")
    clang_path = shutil.which("clang")
    gpp_path = shutil.which("g++")
    cc_path = clang_path or gcc_path or shutil.which("cc")
    wasm32_ok, wasm32_detail = _probe_clang_wasm32(clang_path)
    wasm_ld_path = (
        shutil.which("wasm-ld")
        or shutil.which("wasm-ld-18")
        or shutil.which("wasm-ld-19")
        or shutil.which("wasm-ld-17")
        or shutil.which("wasm-ld-20")
    )
    wasm_tc_ok, wasm_tc_detail = has_wasm_toolchain()
    node_path = shutil.which("node")
    nvcc_path = shutil.which("nvcc")
    naga_path = shutil.which("naga")
    lean_path = _find_lean()

    rt_dir = find_runtime_dir()
    rt_files = sorted(p.name for p in rt_dir.glob("*.h")) if rt_dir.is_dir() else []
    rt_ok = bool(rt_files) and (rt_dir / "xl_runtime.h").is_file()

    assets_dir = Path(__file__).resolve().parent.parent / "docs" / "assets"
    docs_wasm: list[dict[str, Any]] = []
    if assets_dir.is_dir():
        for wp in sorted(assets_dir.glob("*.wasm")):
            try:
                w_info = verify_wasm_zero_imports(wp.read_bytes(), error_cls=XLError)
                docs_wasm.append({
                    "name": wp.name,
                    "bytes": w_info["bytes"],
                    "imports": w_info["imports"],
                    "has_simd128": w_info["has_simd128"],
                    "zero_imports": w_info["imports"] == 0,
                })
            except (XLError, OSError) as ex:
                docs_wasm.append({
                    "name": wp.name,
                    "zero_imports": False,
                    "error": str(ex),
                })

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 10)
    core_ok = bool(cc_path) and rt_ok

    report: dict[str, Any] = {
        "ok": core_ok,
        "version": VERSION,
        "python": {"version": py_ver, "executable": sys.executable, "ok": py_ok},
        "compilers": {
            "cc": cc_path,
            "gcc": gcc_path,
            "clang": clang_path,
            "g++": gpp_path,
        },
        "tools": {
            "clang_wasm32": {"ok": wasm32_ok, "detail": wasm32_detail},
            "wasm_ld": {"path": wasm_ld_path, "ok": bool(wasm_ld_path)},
            "wasm_toolchain": {"ok": wasm_tc_ok, "detail": wasm_tc_detail},
            "node": {"path": node_path, "ok": bool(node_path)},
            "nvcc": {"path": nvcc_path, "ok": bool(nvcc_path)},
            "naga": {"path": naga_path, "ok": bool(naga_path)},
            "lean": {"path": lean_path, "ok": bool(lean_path)},
        },
        "runtime": {
            "dir": str(rt_dir),
            "count": len(rt_files),
            "files": rt_files,
            "ok": rt_ok,
        },
        "docs_wasm": docs_wasm,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"xlc doctor v{VERSION}")
        print(f"  [{'ok' if py_ok else 'warn'}] python: {py_ver} ({sys.executable})")
        for label, path in (("gcc", gcc_path), ("clang", clang_path), ("g++", gpp_path)):
            print(f"  [{'ok' if path else 'missing'}] {label}: {path or 'not found'}")
        print(f"  [{'ok' if wasm32_ok else 'missing'}] clang --target=wasm32: {wasm32_detail}")
        print(f"  [{'ok' if wasm_ld_path else 'missing'}] wasm-ld: {wasm_ld_path or 'not found'}")
        print(f"  [{'ok' if node_path else 'missing'}] node: {node_path or 'not found'}")
        print(f"  [{'ok' if nvcc_path else 'missing'}] nvcc: {nvcc_path or 'not found'}")
        print(f"  [{'ok' if naga_path else 'missing'}] naga: {naga_path or 'not found'}")
        print(f"  [{'ok' if lean_path else 'missing'}] lean: {lean_path or 'not found'}")
        print(f"  [{'ok' if rt_ok else 'missing'}] runtime/*.h: {len(rt_files)} header(s) in {rt_dir}")
        for w in docs_wasm:
            if w.get("error"):
                print(f"  [warn] docs/assets/{w['name']}: {w['error']}")
            else:
                tag = "ok" if w["zero_imports"] else "warn"
                simd = "simd128" if w.get("has_simd128") else "no-simd128"
                print(f"  [{tag}] docs/assets/{w['name']}: {w['bytes']} B, imports={w['imports']}, {simd}")
        print(f"xlc doctor: {'OK' if core_ok else 'MISSING CORE (C compiler + runtime headers)'}")
    return 0 if core_ok else 1


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.dir)
    if target.exists() and not target.is_dir():
        raise XLError(f"xlc init: {target} exists and is not a directory")
    if target.exists() and any(target.iterdir()) and not args.force:
        raise XLError(f"xlc init: directory {target} is not empty (use --force to overwrite)")
    raw_name = args.name if args.name else target.resolve().name
    proj_name = re.sub(r"[\r\n]+", " ", raw_name).strip() or "xl_project"
    target.mkdir(parents=True, exist_ok=True)

    main_xl = (
        "// SPDX-License-Identifier: MIT\n"
        f"// {proj_name} - XL starter project\n"
        "\n"
        "@export\n"
        "@pure\n"
        "@no_alloc\n"
        "@no_io\n"
        "fn saxpy_scalar(a: f32, x: f32, y: f32) -> f32 {\n"
        "    return a * x + y\n"
        "}\n"
        "\n"
        "@export\n"
        "@no_alloc\n"
        "@no_io\n"
        "fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {\n"
        "    for i in 0..n {\n"
        "        out[i] = saxpy_scalar(a, x[i], y[i])\n"
        "    }\n"
        "}\n"
        "\n"
        "@prop\n"
        "fn prop_saxpy_scalar_identity(x: f32) -> bool {\n"
        "    return !(x == x) || saxpy_scalar(1.0, x, 0.0) == x\n"
        "}\n"
    )
    xl_toml = (
        "[package]\n"
        f"name = {json.dumps(proj_name)}\n"
        'version = "0.1.0"\n'
        'license = "MIT"\n'
        'entry = "main.xl"\n'
        "\n"
        "[build]\n"
        'target = "c"\n'
    )
    readme = (
        f"# {proj_name}\n"
        "\n"
        "Starter [XL](https://bahira.github.io/xeno-lang/) project (MIT license).\n"
        "\n"
        "## Quickstart\n"
        "\n"
        "```bash\n"
        "xlc doctor\n"
        "xlc check main.xl\n"
        "xlc test main.xl\n"
        "xlc build main.xl --target python -o dist/py\n"
        "xlc build main.xl --target cpp -o dist/cpp\n"
        "xlc build main.xl --target js -o dist/js\n"
        "```\n"
    )

    created = []
    for fname, content in (("main.xl", main_xl), ("xl.toml", xl_toml), ("README.md", readme)):
        p = target / fname
        p.write_text(content, encoding="utf-8")
        created.append(str(p))
    print(f"xlc init: initialized {proj_name!r} in {target} ({', '.join(created)})")
    return 0


def _cmd_cert(args: argparse.Namespace) -> int:
    if args.cert_cmd == "keygen":
        seed, pub = keygen()
        out = {
            "private_seed_hex": seed.hex(),
            "public_key_hex": pub.hex(),
        }
        if args.out_priv:
            p = Path(args.out_priv)
            p.write_text(seed.hex() + "\n", encoding="utf-8")
            try:
                os.chmod(p, 0o600)
            except OSError:
                pass
        if args.out_pub:
            Path(args.out_pub).write_text(pub.hex() + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0
    if args.cert_cmd == "sign":
        cert = json.loads(Path(args.input).read_text(encoding="utf-8"))
        seed_hex = Path(args.key).read_text(encoding="utf-8").strip()
        signed = sign_cert_payload(cert, seed_hex, error_cls=XLError)
        dst = Path(args.output or args.input)
        dst.write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")
        print(f"xlc cert sign: {dst} (pubkey={signed['ed25519_pubkey'][:16]}...)")
        return 0
    if args.cert_cmd == "verify":
        pub_hex = args.pubkey
        if pub_hex and os.path.isfile(pub_hex):
            pub_hex = Path(pub_hex).read_text(encoding="utf-8").strip()
        verified = load_and_verify_cert(
            args.input,
            error_cls=XLError,
            expected_pubkey=pub_hex,
            require_signature=args.require_signature,
        )
        out = {
            "name": verified["name"],
            "sha256": verified["sha256"],
            "degree": verified["degree"],
            "domain": verified["domain"],
            "sup_bound": verified["sup_bound"],
            "verification": cert_verification_mode(verified),
        }
        if verified.get("ed25519_pubkey"):
            out["ed25519_pubkey"] = verified["ed25519_pubkey"]
        print(json.dumps(out, indent=2))
        return 0
    raise XLError(f"unknown cert subcommand: {args.cert_cmd}")


def _print_prop_report(prop_report: dict[str, Any]) -> int:
    print(
        f"xlc: propcheck {prop_report['status']} "
        f"({prop_report['passed_props']}/{prop_report['total_props']} passed, "
        f"runs={prop_report['runs']}, seed={prop_report['seed']})"
    )
    for r in prop_report["results"]:
        if r["status"] != "PASS":
            print(
                f"  FAIL {r['name']}: minimal={r['minimal_counterexample']} "
                f"(from {r['initial_counterexample']} in {r['shrink_steps']} shrink steps, "
                f"replay={r['replay_reproduces']}, --prop-seed {r['seed']})",
                file=sys.stderr,
            )
    return 0 if prop_report["status"] == "PASS" else 1


def _cmd_fmt(args: argparse.Namespace) -> int:
    json_mode = bool(getattr(args, "json", False))
    try:
        if args.indent <= 0:
            raise XLError(f"xlc fmt: --indent must be >= 1, got {args.indent}")
        if args.check and args.write:
            raise XLError("xlc fmt: --check and --write cannot be used together")
        targets = list(args.files) if args.files else ["-"]
        expanded: list[str] = []
        for t in targets:
            if t == "-":
                expanded.append("-")
                continue
            p = Path(t)
            if p.is_dir():
                expanded.extend(str(f) for f in sorted(p.rglob("*.xl")))
            else:
                expanded.append(t)

        stdin_label = getattr(args, "stdin_filename", None) or "<stdin>"
        any_diff = False
        file_reports: list[dict[str, Any]] = []
        for target in expanded:
            if target == "-":
                orig = sys.stdin.read()
                formatted = format_document(orig, indent_size=args.indent)
                changed = formatted != orig
                if changed:
                    any_diff = True
                if json_mode:
                    file_reports.append({"path": stdin_label, "changed": changed})
                    continue
                if args.diff:
                    d = diff_document(orig, formatted, path=stdin_label)
                    if d:
                        sys.stdout.write(d)
                if args.check:
                    if changed:
                        print(f"xlc fmt: {stdin_label}: needs formatting", file=sys.stderr)
                elif not args.diff:
                    sys.stdout.write(formatted)
                continue

            p = Path(target)
            orig = p.read_text(encoding="utf-8")
            formatted = format_document(orig, indent_size=args.indent)
            changed = formatted != orig
            if changed:
                any_diff = True
            if json_mode:
                if args.write and changed:
                    p.write_text(formatted, encoding="utf-8")
                file_reports.append({"path": target, "changed": changed})
                continue
            if args.diff:
                d = diff_document(orig, formatted, path=target)
                if d:
                    sys.stdout.write(d)
            if args.check:
                if changed:
                    print(f"xlc fmt: {target}: needs formatting", file=sys.stderr)
            elif args.write:
                if changed:
                    p.write_text(formatted, encoding="utf-8")
            elif not args.diff:
                sys.stdout.write(formatted)

        ok = not (args.check and any_diff)
        if json_mode:
            print(json.dumps({
                "schema": "xl.fmt.v1",
                "ok": ok,
                "check": bool(args.check),
                "files": file_reports,
            }, indent=2))
        return 0 if ok else 1
    except (XLError, OSError) as ex:
        if not json_mode:
            raise
        msg = ex.msg if isinstance(ex, XLError) else str(ex)
        print(json.dumps({
            "schema": "xl.fmt.v1",
            "ok": False,
            "check": bool(args.check),
            "files": [],
            "error": msg,
        }, indent=2))
        return 1


def _cmd_bench(args: argparse.Namespace) -> int:
    inc = _resolve_include_dirs(args.include_dir)
    pub = _read_pubkey_arg(args.cert_pubkey)
    vcerts = _load_certs(
        args.cert_json,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
    )
    dims = parse_dim_specs(args.dim)
    cflags = shlex.split(args.cflags) if args.cflags else None
    rep = bench_xl_program(
        args.input,
        fn_name=args.fn,
        dims=dims,
        warmup=args.warmup,
        iters=args.iters,
        include_dirs=inc,
        certs=vcerts or None,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
        bounds_check=args.bounds_check,
        cc=args.cc,
        cflags=cflags,
        json_out=args.json_out,
    )
    dim_str = ", ".join(f"{k}={v}" for k, v in rep["dims"].items())
    dim_part = f" ({dim_str})" if dim_str else ""
    simd = rep["simd"]
    print(
        f"xlc bench: {rep['function']}{dim_part} "
        f"min={rep['min_ns']:.1f}ns median={rep['median_ns']:.1f}ns p95={rep['p95_ns']:.1f}ns "
        f"bw={rep['gb_per_s']:.2f}GB/s "
        f"simd={simd['vectorized_loops']}/{simd['total_for_loops']} vectorized"
    )
    return 0


def _error_to_dict(ex: XLError) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "line": ex.line,
        "col": ex.col,
        "message": ex.msg,
    }
    if ex.file:
        entry["file"] = ex.file
    return entry


def _cmd_check(
    args: argparse.Namespace,
    load_modules: Callable[..., Program],
    sources: dict[str, str],
) -> int:
    json_mode = bool(getattr(args, "json", False))
    try:
        inc = _resolve_include_dirs(args.include_dir)
        parse_errs: list[XLError] = []
        if "parse_errors" in inspect.signature(load_modules).parameters:
            prog = load_modules(args.input, sources, include_dirs=inc, parse_errors=parse_errs)
        else:
            prog = load_modules(args.input, sources, include_dirs=inc)
        ck = Checker(prog)
        type_errs = ck.check_all()
        errs = sorted(
            [*parse_errs, *type_errs],
            key=lambda e: (e.file or "", e.line or 0, e.col or 0),
        )
        if errs:
            if json_mode:
                print(json.dumps({
                    "ok": False,
                    "file": args.input,
                    "version": VERSION,
                    "exports": [],
                    "errors": [_error_to_dict(ex) for ex in errs],
                }, indent=2))
            else:
                for ex in errs:
                    print(_format_exc(ex, sources, always_show_file=True), file=sys.stderr)
            return 1
        pub = _read_pubkey_arg(args.cert_pubkey)
        vcerts = _load_certs(
            args.cert_json,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        if args.cert_json or args.facts:
            validate_program_certs(
                ck, vcerts,
                require_if_used=True,
                expected_pubkey=pub,
                require_signature=args.require_cert_sig,
            )
        if args.facts:
            _, _, facts_report = generate_with_facts(
                prog,
                target="c",
                certs=vcerts or None,
                require_certs=True,
                expected_pubkey=pub,
                require_signature=args.require_cert_sig,
                bounds_check=args.bounds_check,
                source_name=os.path.basename(args.input),
                compiler_version=VERSION,
            )
            facts_report = _enrich_facts(
                facts_report,
                input_path=args.input,
                sources=sources,
                bounds_check=args.bounds_check,
                cflags=default_c_flags(),
                certs=vcerts or None,
            )
            with open(args.facts, "w", encoding="utf-8") as ff:
                json.dump(facts_report, ff, indent=2)
        if json_mode:
            exports = [d.name for d in prog.decls if isinstance(d, Fn) and "export" in d.attrs]
            print(json.dumps({
                "ok": True,
                "file": args.input,
                "version": VERSION,
                "exports": exports,
                "errors": [],
            }, indent=2))
        else:
            print(f"xlc check: {args.input}: OK ({len(ck.fns)} functions)")
        return 0
    except XLError as ex:
        if not json_mode:
            raise
        print(json.dumps({
            "ok": False,
            "file": args.input,
            "version": VERSION,
            "exports": [],
            "errors": [_error_to_dict(ex)],
        }, indent=2))
        return 1
    except OSError as ex:
        if not json_mode:
            raise
        print(json.dumps({
            "ok": False,
            "file": args.input,
            "version": VERSION,
            "exports": [],
            "errors": [{"line": None, "col": None, "message": str(ex)}],
        }, indent=2))
        return 1


def _read_pubkey_arg(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    if os.path.isfile(val):
        return Path(val).read_text(encoding="utf-8").strip()
    return val.strip()


def _planned_build_outputs(input_path: str, target: str, out_dir: str) -> list[str]:
    from .bindings import _shared_lib_ext

    out = Path(out_dir)
    stem = Path(input_path).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_]", "_", stem) or "xl_module"
    ext = _shared_lib_ext()
    if target == "c":
        names = [f"{safe_stem}.c", f"{safe_stem}.h", f"{safe_stem}Config.cmake", f"{safe_stem}.pc", f"{safe_stem}_manifest.json"]
    elif target == "cpp":
        names = [
            f"{safe_stem}.c", f"{safe_stem}.h", f"lib{safe_stem}{ext}", f"{safe_stem}.hpp",
            f"{safe_stem}Config.cmake", f"{safe_stem}.pc", f"{safe_stem}_manifest.json",
        ]
    elif target == "python":
        names = [f"{safe_stem}.c", f"{safe_stem}.h", f"lib{safe_stem}{ext}", f"{safe_stem}.py", f"{safe_stem}_manifest.json"]
    elif target == "js":
        names = [f"{safe_stem}.wasm.c", f"{safe_stem}.wasm", f"{safe_stem}.mjs", f"{safe_stem}.d.ts", f"{safe_stem}_manifest.json"]
    elif target == "rust":
        names = [
            f"{safe_stem}.c", f"{safe_stem}.h", "Cargo.toml", "build.rs",
            str(Path("src") / "lib.rs"), str(Path("runtime") / "xl_runtime.h"),
            f"{safe_stem}_manifest.json",
        ]
    elif target == "wgsl":
        names = [f"{safe_stem}.wgsl", f"{safe_stem}_manifest.json"]
    elif target == "cuda":
        names = [f"{safe_stem}.cu", f"{safe_stem}_manifest.json"]
    else:
        raise XLError(f"unsupported build target: {target!r}")
    return [str(out / n) for n in names]


def _cmd_build(
    args: argparse.Namespace,
    load_modules: Callable[..., Program],
    sources: dict[str, str],
) -> int:
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run and not args.out_dir:
        raise XLError("xlc build: -o/--out-dir is required unless --dry-run is specified")
    out_dir = args.out_dir or "dist"

    inc = _resolve_include_dirs(args.include_dir)
    prog = load_modules(args.input, sources, include_dirs=inc)
    pub = _read_pubkey_arg(args.cert_pubkey)
    vcerts = _load_certs(
        args.cert_json,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
    )
    cflags = shlex.split(args.cflags) if args.cflags else None

    if dry_run:
        ck_tmp = Checker(prog)
        ck_tmp.check()
        validate_program_certs(
            ck_tmp,
            vcerts or None,
            require_if_used=True,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        exports = [d.name for d in prog.decls if isinstance(d, Fn) and "export" in d.attrs]
        plan = {
            "schema": "xl.build_plan.v1",
            "target": args.target,
            "source": args.input,
            "out_dir": out_dir,
            "outputs": _planned_build_outputs(args.input, args.target, out_dir),
            "exports": exports,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.target in ("wgsl", "cuda"):
        import xlc_gpu

        ck_tmp = Checker(prog)
        ck_tmp.check()
        validate_program_certs(
            ck_tmp,
            vcerts or None,
            require_if_used=True,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        code, man = _compile_gpu_source_compat(
            xlc_gpu,
            include_dirs=inc,
            target=args.target,
            host=bool(getattr(args, "host", False)),
            cuda_graph=bool(getattr(args, "cuda_graph", False)),
            path=args.input,
            certs=vcerts or None,
        )
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_]", "_", Path(args.input).stem) or "xl_module"
        gpu_ext = ".wgsl" if args.target == "wgsl" else ".cu"
        gpu_path = out / f"{safe_stem}{gpu_ext}"
        m_path = out / f"{safe_stem}_manifest.json"
        gpu_path.write_text(code, encoding="utf-8")
        m_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        res: dict[str, Any] = {
            "target": args.target,
            "files": [str(gpu_path), str(m_path)],
            "output": str(gpu_path),
            "manifest": man,
        }
        if args.facts:
            facts_report = _checker_only_facts(
                prog, ck_tmp, target=args.target, source_name=os.path.basename(args.input),
                compiler_version=VERSION,
            )
            facts_report = _enrich_facts(
                facts_report,
                input_path=args.input,
                sources=sources,
                bounds_check=args.bounds_check,
                cflags=list(cflags) if cflags is not None else default_c_flags(),
                certs=vcerts or None,
            )
            with open(args.facts, "w", encoding="utf-8") as ff:
                json.dump(facts_report, ff, indent=2)
        print(json.dumps(res, indent=2))
        return 0

    res = build_artifacts(
        prog,
        args.input,
        args.target,
        out_dir,
        certs=vcerts or None,
        require_certs=True,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
        bounds_check=args.bounds_check,
        line_directives=args.line_directives,
        cc=args.cc,
        cflags=cflags,
    )
    if args.facts:
        facts_target = "wasm" if args.target == "js" else "c"
        _, _, facts_report = generate_with_facts(
            prog,
            target=facts_target,
            certs=vcerts or None,
            require_certs=True,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
            bounds_check=args.bounds_check,
            line_directives=args.line_directives,
            source_name=os.path.basename(args.input),
            compiler_version=VERSION,
        )
        facts_report = _enrich_facts(
            facts_report,
            input_path=args.input,
            sources=sources,
            bounds_check=args.bounds_check,
            cflags=list(cflags) if cflags is not None else default_c_flags(),
            certs=vcerts or None,
        )
        with open(args.facts, "w", encoding="utf-8") as ff:
            json.dump(facts_report, ff, indent=2)
    skipped = res.get("skipped_exports") or []
    if skipped:
        summary = ", ".join(f"{s['name']} ({s['reason']})" for s in skipped)
        print(f"xlc build: warning: skipped {len(skipped)} unwrapped @export(s) for target={args.target}: {summary}", file=sys.stderr)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_run(
    args: argparse.Namespace,
    load_modules: Callable[..., Program],
    sources: dict[str, str],
) -> int:
    inc = _resolve_include_dirs(args.include_dir)
    prog = load_modules(args.input, sources, include_dirs=inc)
    pub = _read_pubkey_arg(args.cert_pubkey)
    vcerts = _load_certs(
        args.cert_json,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
    )
    cflags = shlex.split(args.cflags) if args.cflags else None
    fn_args = list(args.args)
    if fn_args and fn_args[0] == "--":
        fn_args = fn_args[1:]
    return run_xl_program(
        prog,
        args.input,
        fn_name=args.fn,
        fn_args=fn_args,
        certs=vcerts or None,
        require_certs=True,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
        bounds_check=args.bounds_check,
        cc=args.cc,
        cflags=cflags,
    )


def _cmd_test(args: argparse.Namespace, sources: dict[str, str]) -> int:
    import xlc as xlc_mod

    json_mode = bool(getattr(args, "json", False))
    try:
        inc = _resolve_include_dirs(args.include_dir)
        pub = _read_pubkey_arg(args.cert_pubkey)
        vcerts = _load_certs(
            args.cert_json,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        cflags = shlex.split(args.cflags) if args.cflags else default_simd_flags()
        prop_report = check_xl_properties(
            xlc_mod,
            args.input,
            is_path=True,
            runs=args.prop_runs,
            seed=args.prop_seed,
            include_dirs=inc,
            certs=vcerts or None,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
            bounds_check=args.bounds_check,
            cc=_detect_cc(args.cc),
            cflags=cflags,
            runtime_dir=str(find_runtime_dir()),
            include_special_floats=args.prop_special_floats,
            sources=sources,
        )
        if args.prop_json:
            with open(args.prop_json, "w", encoding="utf-8") as pf:
                json.dump(prop_report, pf, indent=2)
        if json_mode:
            ok = prop_report["status"] == "PASS"
            print(json.dumps({
                "schema": "xl.test.v1",
                "ok": ok,
                "total": prop_report["total_props"],
                "passed": prop_report["passed_props"],
                "failed": prop_report["failed_props"],
                "cases": prop_report["results"],
            }, indent=2))
            return 0 if ok else 1
        return _print_prop_report(prop_report)
    except (XLError, OSError, ValueError) as ex:
        if not json_mode:
            raise
        msg = ex.msg if isinstance(ex, XLError) else str(ex)
        print(json.dumps({
            "schema": "xl.test.v1",
            "ok": False,
            "total": 0,
            "passed": 0,
            "failed": 1,
            "cases": [],
            "error": msg,
        }, indent=2))
        return 1


def _run_legacy(
    argv: list[str],
    load_modules: Callable[..., Program],
    generate: Callable[..., tuple[str, list[dict[str, Any]]]],
    generate_wasm: Callable[..., tuple[str, list[dict[str, Any]]]],
) -> int:
    ap = argparse.ArgumentParser(description="XL compiler v2.0")
    ap.add_argument("--version", action="version", version=f"xlc {VERSION}")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=False)
    ap.add_argument("--target", choices=["c", "wasm", "cuda", "wgsl", "all"], default="c")
    ap.add_argument("--host", action="store_true", help="cuda: emit host launchers")
    ap.add_argument("--cuda-graph", action="store_true", help="cuda: emit CUDA Graphs capture/replay wrappers")
    ap.add_argument("--cert-json", action="append", default=[],
                    help="kernel-forge Bernstein cert JSON to verify and embed (repeatable)")
    ap.add_argument("--cert-pubkey", help="expected Ed25519 public key (hex or path)")
    ap.add_argument("--require-cert-sig", action="store_true",
                    help="require valid Ed25519 signature on embedded certs")
    ap.add_argument("-I", "--include-dir", action="append", default=[],
                    help="extra import search directory (repeatable)")
    ap.add_argument("--bounds-check", action="store_true",
                    help="emit runtime bounds checks on array accesses")
    ap.add_argument("--line-directives", action="store_true",
                    help="emit #line directives mapping generated C99 back to .xl source lines")
    ap.add_argument("--from-superspear", action="store_true",
                    help="treat input as a superspear ledger/AST JSON and lower to XL before compiling")
    ap.add_argument("--spear-fast", action="store_true",
                    help="superspear: select fastTree (when present) and emit @spear_fast")
    ap.add_argument("--spear-n", type=int, default=256,
                    help="superspear: static vector length N (default: 256)")
    ap.add_argument("--emit-xl", help="superspear: optionally save lowered .xl source to this path")
    ap.add_argument("--manifest")
    ap.add_argument("--facts", help="write signed xlc.facts.v1 JSON report to this path")
    ap.add_argument("--check-props", action="store_true",
                    help="compile in a temp dir and run deterministic @prop property checks + shrinking")
    ap.add_argument("--prop-runs", type=int, default=200,
                    help="number of stratified random trials per @prop function (default: 200)")
    ap.add_argument("--prop-seed", type=int, default=20261228,
                    help="deterministic seed for --check-props (default: 20261228)")
    ap.add_argument("--prop-special-floats", action="store_true",
                    help="include inf, -inf, and NaN in @prop float boundary trials")
    ap.add_argument("--prop-json", help="write signed xlc.propcheck.v1 JSON receipt to this path")
    ap.add_argument("--strict-types", action="store_true",
                    help="reject implicit narrowing conversions without explicit casts")
    args = ap.parse_args(argv)
    if not args.check_props and not args.facts and not args.output:
        ap.error("the following arguments are required: -o/--output")
    sources: dict[str, str] = {}
    tmp_dir_obj = None
    manifest: Any = []
    facts_report: Optional[dict[str, Any]] = None
    prop_report: Optional[dict[str, Any]] = None
    try:
        pub = _read_pubkey_arg(args.cert_pubkey)
        verified_certs = _load_certs(
            args.cert_json,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        input_path = args.input
        spear_meta: Optional[dict[str, Any]] = None
        if args.from_superspear:
            with open(args.input, "r", encoding="utf-8") as sf:
                payload = json.load(sf)
            try:
                xl_src, spear_meta = lower_superspear_to_xl(
                    payload, fast=args.spear_fast, n=args.spear_n, spear_fast=args.spear_fast
                )
            except ValueError as vex:
                raise XLError(f"--from-superspear: {vex}") from None
            if args.emit_xl:
                with open(args.emit_xl, "w", encoding="utf-8") as xf:
                    xf.write(xl_src)
                input_path = args.emit_xl
            else:
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="xl_spear_")
                input_path = os.path.join(tmp_dir_obj.name, f"{spear_meta['fn_name']}.xl")
                with open(input_path, "w", encoding="utf-8") as xf:
                    xf.write(xl_src)

        inc = _resolve_include_dirs(args.include_dir)
        prog = load_modules(input_path, sources, include_dirs=inc)
        certs_arg = verified_certs or None
        src_label = os.path.basename(input_path)

        if args.output:
            if args.target == "c":
                if args.facts:
                    code, manifest, facts_report = generate_with_facts(
                        prog, target="c", certs=certs_arg, require_certs=True,
                        expected_pubkey=pub, require_signature=args.require_cert_sig,
                        bounds_check=args.bounds_check, line_directives=args.line_directives,
                        strict_types=args.strict_types,
                        source_name=src_label, compiler_version=VERSION,
                    )
                else:
                    code, manifest = generate(
                        prog,
                        certs=certs_arg,
                        require_certs=True,
                        expected_pubkey=pub,
                        require_signature=args.require_cert_sig,
                        bounds_check=args.bounds_check,
                        line_directives=args.line_directives,
                        strict_types=args.strict_types,
                    )
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(code)
            elif args.target == "wasm":
                if args.output.endswith(".wasm"):
                    info = compile_wasm_program(
                        prog,
                        args.output,
                        certs=certs_arg,
                        require_certs=True,
                        expected_pubkey=pub,
                        require_signature=args.require_cert_sig,
                        bounds_check=args.bounds_check,
                        strict_types=args.strict_types,
                    )
                    manifest = info["manifest"]
                    if args.facts:
                        _, _, facts_report = generate_with_facts(
                            prog, target="wasm", certs=certs_arg, require_certs=True,
                            expected_pubkey=pub, require_signature=args.require_cert_sig,
                            bounds_check=args.bounds_check, strict_types=args.strict_types,
                            source_name=src_label, compiler_version=VERSION,
                        )
                else:
                    if args.facts:
                        code, manifest, facts_report = generate_with_facts(
                            prog, target="wasm", certs=certs_arg, require_certs=True,
                            expected_pubkey=pub, require_signature=args.require_cert_sig,
                            bounds_check=args.bounds_check, source_name=src_label,
                            compiler_version=VERSION,
                        )
                    else:
                        code, manifest = generate_wasm(
                            prog,
                            certs=certs_arg,
                            require_certs=True,
                            expected_pubkey=pub,
                            require_signature=args.require_cert_sig,
                            bounds_check=args.bounds_check,
                        )
                    with open(args.output, "w", encoding="utf-8") as f:
                        f.write(code)
            elif args.target in ("cuda", "wgsl"):
                import xlc_gpu
                ck_tmp = Checker(prog)
                ck_tmp.check()
                validate_program_certs(
                    ck_tmp, certs_arg,
                    require_if_used=True,
                    expected_pubkey=pub,
                    require_signature=args.require_cert_sig,
                )
                code, manifest = _compile_gpu_source_compat(
                    xlc_gpu,
                    include_dirs=inc,
                    target=args.target, host=args.host, cuda_graph=args.cuda_graph,
                    path=input_path, certs=certs_arg,
                )
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(code)
                if args.facts:
                    facts_report = _checker_only_facts(
                        prog, ck_tmp, target=args.target, source_name=src_label,
                        compiler_version=VERSION,
                    )
            else:  # all: args.output is an output directory
                import xlc_gpu
                os.makedirs(args.output, exist_ok=True)
                stem = os.path.splitext(os.path.basename(input_path))[0]
                if args.facts:
                    c_code, c_man, facts_report = generate_with_facts(
                        prog, target="c", certs=certs_arg, require_certs=True,
                        expected_pubkey=pub, require_signature=args.require_cert_sig,
                        bounds_check=args.bounds_check, line_directives=args.line_directives,
                        source_name=src_label, compiler_version=VERSION,
                    )
                else:
                    c_code, c_man = generate(
                        prog, certs=certs_arg, require_certs=True,
                        expected_pubkey=pub, require_signature=args.require_cert_sig,
                        bounds_check=args.bounds_check,
                        line_directives=args.line_directives,
                    )
                w_code, w_man = generate_wasm(
                    prog, certs=certs_arg, require_certs=True,
                    expected_pubkey=pub, require_signature=args.require_cert_sig,
                    bounds_check=args.bounds_check,
                )
                cu_code, cu_man = _compile_gpu_source_compat(
                    xlc_gpu,
                    include_dirs=inc,
                    target="cuda", host=args.host, cuda_graph=args.cuda_graph,
                    path=input_path, certs=certs_arg,
                )
                with open(os.path.join(args.output, f"{stem}.c"), "w", encoding="utf-8") as f:
                    f.write(c_code)
                with open(os.path.join(args.output, f"{stem}.wasm.c"), "w", encoding="utf-8") as f:
                    f.write(w_code)
                with open(os.path.join(args.output, f"{stem}.cu"), "w", encoding="utf-8") as f:
                    f.write(cu_code)
                manifest = {"c": c_man, "wasm": w_man, "cuda": cu_man}
                try:
                    wgsl_code, wgsl_man = _compile_gpu_source_compat(
                        xlc_gpu,
                        include_dirs=inc,
                        target="wgsl", path=input_path, certs=certs_arg,
                    )
                    with open(os.path.join(args.output, f"{stem}.wgsl"), "w", encoding="utf-8") as f:
                        f.write(wgsl_code)
                    manifest["wgsl"] = wgsl_man
                except (XLError, xlc_gpu.xlc.XLError) as wx:
                    manifest["wgsl_error"] = wx.msg
                    print(f"xlc: warning: wgsl target skipped ({wx.msg})", file=sys.stderr)
            if args.manifest:
                with open(args.manifest, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)
        elif args.facts or args.manifest:
            if args.target in ("cuda", "wgsl"):
                if args.manifest:
                    raise XLError(f"--manifest without -o is not supported for target={args.target}")
                ck_tmp = Checker(prog)
                ck_tmp.check()
                validate_program_certs(
                    ck_tmp, certs_arg,
                    require_if_used=True,
                    expected_pubkey=pub,
                    require_signature=args.require_cert_sig,
                )
                facts_report = _checker_only_facts(
                    prog, ck_tmp, target=args.target, source_name=src_label,
                    compiler_version=VERSION,
                )
            else:
                _, manifest, facts_report = generate_with_facts(
                    prog, target=args.target if args.target in ("c", "wasm") else "c",
                    certs=certs_arg, require_certs=True,
                    expected_pubkey=pub, require_signature=args.require_cert_sig,
                    bounds_check=args.bounds_check, line_directives=args.line_directives,
                    source_name=src_label, compiler_version=VERSION,
                )
                if args.manifest:
                    with open(args.manifest, "w", encoding="utf-8") as f:
                        json.dump(manifest, f, indent=2)

        if args.facts and facts_report is not None:
            facts_report = _enrich_facts(
                facts_report,
                input_path=input_path,
                sources=sources,
                bounds_check=args.bounds_check,
                cflags=default_c_flags(),
                certs=certs_arg,
            )
            with open(args.facts, "w", encoding="utf-8") as ff:
                json.dump(facts_report, ff, indent=2)

        if args.check_props:
            import xlc as xlc_mod
            prop_report = check_xl_properties(
                xlc_mod,
                input_path,
                is_path=True,
                runs=args.prop_runs,
                seed=args.prop_seed,
                include_dirs=inc,
                certs=certs_arg,
                expected_pubkey=pub,
                require_signature=args.require_cert_sig,
                bounds_check=args.bounds_check,
                cc=_detect_cc(),
                cflags=default_simd_flags(),
                runtime_dir=str(find_runtime_dir()),
                include_special_floats=args.prop_special_floats,
                sources=sources,
            )
            if args.prop_json:
                with open(args.prop_json, "w", encoding="utf-8") as pf:
                    json.dump(prop_report, pf, indent=2)
    except XLError as ex:
        print(_format_exc(ex, sources), file=sys.stderr)
        return 1
    except OSError as ex:
        print(f"xlc: error: {ex}", file=sys.stderr)
        return 1
    except RecursionError:
        print("xlc: error: input is nested too deeply to compile", file=sys.stderr)
        return 1
    except Exception as ex:
        print(f"xlc: internal error: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 2
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()
    if args.output:
        n_k = len(manifest) if isinstance(manifest, list) else len(manifest.get("c", []))
        print(f"xlc: {args.input} -> {args.output} [{args.target}] ({n_k} exported kernels)")
    if prop_report is not None:
        return _print_prop_report(prop_report)
    return 0


def main(
    argv: Optional[list[str]] = None,
    *,
    load_modules: Callable[..., Program],
    generate: Callable[..., tuple[str, list[dict[str, Any]]]],
    generate_wasm: Callable[..., tuple[str, list[dict[str, Any]]]],
) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in SUBCOMMANDS:
        sub = args_list[0]
        ap = argparse.ArgumentParser(prog=f"xlc {sub}")
        sources: dict[str, str] = {}
        try:
            if sub == "info":
                parsed = ap.parse_args(args_list[1:])
                return _cmd_info(parsed)
            if sub == "doctor":
                ap.add_argument("--json", action="store_true", help="emit machine-readable JSON diagnostics")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_doctor(parsed)
            if sub == "init":
                ap.add_argument("dir", help="directory to scaffold the new XL project into")
                ap.add_argument("--name", help="project name (default: directory basename)")
                ap.add_argument("--force", action="store_true", help="allow scaffolding into a non-empty directory")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_init(parsed)
            if sub == "check":
                ap.add_argument("input")
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--facts", help="write signed xlc.facts.v1 JSON report to this path")
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--json", action="store_true", help="emit structured JSON check result")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_check(parsed, load_modules, sources)
            if sub == "test":
                ap.add_argument("input")
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--prop-runs", type=int, default=200)
                ap.add_argument("--prop-seed", type=int, default=20261228)
                ap.add_argument("--prop-special-floats", action="store_true")
                ap.add_argument("--prop-json")
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--cc")
                ap.add_argument("--cflags")
                ap.add_argument("--json", action="store_true", help="emit structured JSON test result")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_test(parsed, sources)
            if sub == "completions":
                ap.add_argument("shell", choices=list(_COMPLETION_SHELLS), help="target shell (bash, zsh, or fish)")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_completions(parsed)
            if sub == "build":
                ap.add_argument("input")
                ap.add_argument("--target", choices=list(_BUILD_TARGETS), default="python")
                ap.add_argument("-o", "--out-dir", required=False)
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--line-directives", action="store_true")
                ap.add_argument("--facts", help="write signed xlc.facts.v1 JSON report to this path")
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--cc")
                ap.add_argument("--cflags")
                ap.add_argument("--dry-run", action="store_true", help="emit xl.build_plan.v1 JSON without compiling or writing files")
                ap.add_argument("--host", action="store_true", help="cuda: emit host launchers")
                ap.add_argument("--cuda-graph", action="store_true", help="cuda: emit CUDA Graphs capture/replay wrappers")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_build(parsed, load_modules, sources)
            if sub == "run":
                ap.add_argument("input")
                ap.add_argument("--fn", default="main")
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--cc")
                ap.add_argument("--cflags")
                run_raw = args_list[1:]
                if "--" in run_raw:
                    sep = run_raw.index("--")
                    opt_part, fn_args = run_raw[:sep], run_raw[sep + 1:]
                else:
                    opt_part, fn_args = run_raw, []
                parsed = ap.parse_args(opt_part)
                parsed.args = fn_args
                return _cmd_run(parsed, load_modules, sources)
            if sub == "fmt":
                ap.add_argument("files", nargs="*", help="files to format (or '-' for stdin)")
                ap.add_argument("--check", action="store_true", help="exit 1 if any file would be reformatted")
                ap.add_argument("--diff", action="store_true", help="print unified diff of formatting changes")
                ap.add_argument("-w", "--write", action="store_true", help="write formatted output back in place")
                ap.add_argument("--indent", type=int, default=4, help="indentation width in spaces (default: 4)")
                ap.add_argument("--json", action="store_true", help="emit structured JSON formatting report")
                ap.add_argument("--stdin-filename", default=None, help="virtual filename to report for stdin in --json/--diff/--check")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_fmt(parsed)
            if sub == "bench":
                ap.add_argument("input")
                ap.add_argument("--fn", default=None, help="function name to benchmark (default: first @export)")
                ap.add_argument("--dim", action="append", default=[], help="dynamic dimension binding NAME=INT (repeatable)")
                ap.add_argument("--warmup", type=int, default=20, help="warmup iterations (default: 20)")
                ap.add_argument("--iters", type=int, default=200, help="measured iterations (default: 200)")
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--cc")
                ap.add_argument("--cflags")
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--cert", "--cert-json", dest="cert_json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--json", dest="json_out", help="write signed xlc.bench.v1 JSON receipt to this path")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_bench(parsed)
            if sub == "cert":
                sp = ap.add_subparsers(dest="cert_cmd", required=True)
                kg = sp.add_parser("keygen")
                kg.add_argument("--out-priv")
                kg.add_argument("--out-pub")
                sg = sp.add_parser("sign")
                sg.add_argument("input")
                sg.add_argument("--key", required=True)
                sg.add_argument("-o", "--output")
                vf = sp.add_parser("verify")
                vf.add_argument("input")
                vf.add_argument("--pubkey")
                vf.add_argument("--require-signature", action="store_true")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_cert(parsed)
        except XLError as ex:
            print(_format_exc(ex, sources), file=sys.stderr)
            return 1
        except OSError as ex:
            print(f"xlc: error: {ex}", file=sys.stderr)
            return 1
        except ValueError as ex:
            print(f"xlc: error: {ex}", file=sys.stderr)
            return 1
    return _run_legacy(args_list, load_modules, generate, generate_wasm)
