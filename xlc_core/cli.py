"""Unified CLI for xlc v2.0 (legacy `xlc input -o out` + build/run/check/cert/info subcommands)."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from .ast_nodes import Import, Program, XLError
from .bindings import build_artifacts, run_xl_program
from .certs import cert_verification_mode, load_and_verify_cert, sign_cert_payload
from .checker import Checker
from .codegen_c import (
    Codegen,
    WasmCodegen,
    _checker_only_facts,
    compile_wasm_program,
    generate_with_facts,
    manifest_entries,
    validate_program_certs,
)
from .ed25519 import keygen, public_key_from_seed
from .paths import default_c_flags, default_simd_flags, find_lib_dir, find_runtime_dir
from .propcheck import check_xl_properties
from .superspear import lower_superspear_to_xl
from .wasm import has_wasm_toolchain

VERSION = "2.0.0"
SUBCOMMANDS = {"build", "run", "check", "cert", "info"}


def render_error(ex: XLError, src: Optional[str], name: Optional[str] = None) -> str:
    """`line:col: message` plus the source line and a caret, when known."""
    if ex.line is None or src is None:
        return f"xlc: error: {ex.msg}"
    lines = src.splitlines()
    text = lines[ex.line - 1] if 0 < ex.line <= len(lines) else ""
    col = ex.col or 1
    where = f"{name}:{ex.line}:{col}" if name else f"{ex.line}:{col}"
    return f"xlc: error: {where}: {ex.msg}\n  {text}\n  {' ' * (col - 1)}^"


def _format_exc(ex: XLError, sources: dict[str, str]) -> str:
    src = sources.get(ex.file) if ex.file else None
    if src is None and sources:
        src = next(iter(sources.values()))
    name = os.path.basename(ex.file) if ex.file and len(sources) > 1 else None
    return render_error(ex, src, name)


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


def _cmd_check(args: argparse.Namespace, load_modules: Callable[..., Program]) -> int:
    sources: dict[str, str] = {}
    inc = _resolve_include_dirs(args.include_dir)
    prog = load_modules(args.input, sources, include_dirs=inc)
    ck = Checker(prog)
    errs = ck.check_all()
    if errs:
        for ex in errs:
            print(_format_exc(ex, sources), file=sys.stderr)
        return 1
    if args.cert_json:
        pub = _read_pubkey_arg(args.cert_pubkey)
        vcerts = _load_certs(
            args.cert_json,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
        validate_program_certs(
            ck, vcerts,
            require_if_used=True,
            expected_pubkey=pub,
            require_signature=args.require_cert_sig,
        )
    print(f"xlc check: {args.input}: OK ({len(ck.fns)} functions)")
    return 0


def _read_pubkey_arg(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    if os.path.isfile(val):
        return Path(val).read_text(encoding="utf-8").strip()
    return val.strip()


def _cmd_build(args: argparse.Namespace, load_modules: Callable[..., Program]) -> int:
    sources: dict[str, str] = {}
    inc = _resolve_include_dirs(args.include_dir)
    prog = load_modules(args.input, sources, include_dirs=inc)
    pub = _read_pubkey_arg(args.cert_pubkey)
    vcerts = _load_certs(
        args.cert_json,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
    )
    cflags = shlex.split(args.cflags) if args.cflags else None
    res = build_artifacts(
        prog,
        args.input,
        args.target,
        args.out_dir,
        certs=vcerts or None,
        require_certs=True,
        expected_pubkey=pub,
        require_signature=args.require_cert_sig,
        bounds_check=args.bounds_check,
        line_directives=args.line_directives,
        cc=args.cc,
        cflags=cflags,
    )
    skipped = res.get("skipped_exports") or []
    if skipped:
        summary = ", ".join(f"{s['name']} ({s['reason']})" for s in skipped)
        print(f"xlc build: warning: skipped {len(skipped)} unwrapped @export(s) for target={args.target}: {summary}", file=sys.stderr)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace, load_modules: Callable[..., Program]) -> int:
    sources: dict[str, str] = {}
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
    ap.add_argument("--prop-json", help="write signed xlc.propcheck.v1 JSON receipt to this path")
    args = ap.parse_args(argv)
    if not args.check_props and not args.output:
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
                    )
                    manifest = info["manifest"]
                    if args.facts:
                        _, _, facts_report = generate_with_facts(
                            prog, target="wasm", certs=certs_arg, require_certs=True,
                            expected_pubkey=pub, require_signature=args.require_cert_sig,
                            bounds_check=args.bounds_check, source_name=src_label,
                            compiler_version=VERSION,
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
                code, manifest = xlc_gpu.compile_gpu_source(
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
                cu_code, cu_man = xlc_gpu.compile_gpu_source(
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
                    wgsl_code, wgsl_man = xlc_gpu.compile_gpu_source(
                        target="wgsl", path=input_path, certs=certs_arg,
                    )
                    with open(os.path.join(args.output, f"{stem}.wgsl"), "w", encoding="utf-8") as f:
                        f.write(wgsl_code)
                    manifest["wgsl"] = wgsl_man
                except (XLError, xlc_gpu.xlc.XLError) as wx:
                    manifest["wgsl_error"] = wx.msg
            if args.manifest:
                with open(args.manifest, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)
        elif args.facts or args.manifest:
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
                runtime_dir=str(find_runtime_dir()),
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
        if prop_report["status"] != "PASS":
            return 1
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
        try:
            if sub == "info":
                parsed = ap.parse_args(args_list[1:])
                return _cmd_info(parsed)
            if sub == "check":
                ap.add_argument("input")
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_check(parsed, load_modules)
            if sub == "build":
                ap.add_argument("input")
                ap.add_argument("--target", choices=["c", "python", "js"], default="python")
                ap.add_argument("-o", "--out-dir", required=True)
                ap.add_argument("-I", "--include-dir", action="append", default=[])
                ap.add_argument("--bounds-check", action="store_true")
                ap.add_argument("--line-directives", action="store_true")
                ap.add_argument("--cert-json", action="append", default=[])
                ap.add_argument("--cert-pubkey")
                ap.add_argument("--require-cert-sig", action="store_true")
                ap.add_argument("--cc")
                ap.add_argument("--cflags")
                parsed = ap.parse_args(args_list[1:])
                return _cmd_build(parsed, load_modules)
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
                return _cmd_run(parsed, load_modules)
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
            print(f"xlc: error: {ex.msg}", file=sys.stderr)
            return 1
        except OSError as ex:
            print(f"xlc: error: {ex}", file=sys.stderr)
            return 1
        except ValueError as ex:
            print(f"xlc: error: {ex}", file=sys.stderr)
            return 1
    return _run_legacy(args_list, load_modules, generate, generate_wasm)
