#!/usr/bin/env python3
"""XL v2.0 compiler façade — re-exports modular xlc_core subsystems."""
from __future__ import annotations

import os
import sys
from typing import Any, Optional

from xlc_core import (
    ALLOC_FNS,
    ATTRS,
    BASE_TYPES,
    C_KEYWORDS,
    CTYPE,
    Checker,
    Codegen,
    ESCAPES,
    FAST1,
    FAST2,
    HEAP_FNS,
    IO_FNS,
    IRFnInfo,
    IRLoopInfo,
    IRModule,
    JEWELS_FNS,
    KEYWORDS,
    LoopAnalyzer,
    MATH1,
    MATH2,
    MATH3,
    PACKED_FNS,
    PACKED_FORMATS,
    PROP_SCALAR_CTYPES,
    PUNCT,
    Parser,
    Program,
    RESERVED_FNS,
    SIMD_PREAMBLE,
    SPEAR1,
    SPEAR2,
    STR_FNS,
    StructDecl,
    Type,
    TypeRef,
    VIEW_FNS,
    VLANES,
    WARP_FNS,
    WASM_JEWELS_EXTENDED,
    WASM_PREAMBLE,
    WasmCodegen,
    XLError,
    _checker_only_facts,
    analyze_module,
    build_artifacts,
    build_facts_report,
    canonical_sha256,
    cert_verification_mode,
    check_kernel_property,
    check_xl_properties,
    collect_names,
    compile_and_load,
    compile_source_with_facts,
    compile_wasm_program,
    default_avx512_flags,
    default_c_flags,
    default_simd_flags,
    ed25519_keygen,
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
    emit_c_header,
    emit_cert_c,
    emit_cert_wgsl,
    emit_js_wrapper,
    emit_python_wrapper,
    eval_superspear_ast,
    find_lib_dir,
    find_runtime_dir,
    generate_with_facts,
    has_wasm_toolchain,
    jit,
    lex,
    load_and_verify_cert,
    lower_superspear_to_xl,
    manifest_entries as _manifest_entries,
    promote_numeric,
    run_xl_program,
    safe_cert_symbol,
    shrink_args,
    sign_cert_payload,
    sign_facts_receipt,
    subst_ident as _subst_ident,
    validate_program_certs as _validate_program_certs,
    verify_cert_payload,
    verify_facts_receipt,
    verify_wasm_zero_imports,
)
from xlc_core.ast_nodes import (
    AddrOf,
    ArrayLit,
    Assign,
    Bin,
    Block,
    BoolLit,
    Break,
    Call,
    Cast,
    ConstDecl,
    Continue,
    ExprStmt,
    Field,
    Fn,
    For,
    Ident,
    If,
    Import,
    Index,
    Let,
    Node,
    Num,
    Param,
    Return,
    Slice,
    StrLit,
    Ternary,
    Tok,
    Un,
    While,
    c_string,
    cval,
    is_float,
    is_heap_ptr,
    is_int,
    is_num,
    is_signed_int,
    is_str,
    lvalue_key,
    num_is_float,
    slice_span,
    unescape,
    walk_stmts,
)
from xlc_core.cli import main as _cli_main, render_error
from xlc_core.parser import parse_all
from xlc_core.wasm import _read_uleb128

__version__ = "2.8.0"

manifest_entries = _manifest_entries
validate_program_certs = _validate_program_certs
subst_ident = _subst_ident


def generate(
    prog: Program,
    *,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    strict_types: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    ck = Checker(prog, strict_types=strict_types)
    ck.check()
    verified = _validate_program_certs(
        ck,
        certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    cg = Codegen(prog, ck, bounds_check=bounds_check, line_directives=line_directives)
    cg.certs = verified
    code = cg.generate()
    manifest = _manifest_entries(prog, ck, cg, target="c", certs=verified)
    return code, manifest


def generate_wasm(
    prog: Program,
    *,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    strict_types: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    ck = Checker(prog, strict_types=strict_types)
    ck.check()
    verified = _validate_program_certs(
        ck,
        certs,
        require_if_used=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )
    cg = WasmCodegen(prog, ck, bounds_check=bounds_check)
    cg.certs = verified
    code = cg.generate()
    manifest = _manifest_entries(prog, ck, cg, target="wasm", certs=verified)
    return code, manifest


def compile_source(
    src: str,
    *,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    strict_types: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError(
                "import needs a file to resolve against: compile the file",
                d.line,
                d.col,
            )
    return generate(
        prog,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
        strict_types=strict_types,
    )


def compile_wasm_source(
    src: str,
    *,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    strict_types: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError(
                "import needs a file to resolve against: compile the file",
                d.line,
                d.col,
            )
    return generate_wasm(
        prog,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        strict_types=strict_types,
    )


def compile_wasm_binary(
    src: str,
    out_wasm: str,
    *,
    clang: str = "clang",
    extra_flags: tuple[str, ...] = (),
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    strict_types: bool = False,
) -> dict[str, Any]:
    """Compile XL source -> freestanding wasm32 -msimd128 binary, assert imports == 0."""
    prog = Parser(lex(src)).parse()
    for d in prog.decls:
        if isinstance(d, Import):
            raise XLError(
                "import needs a file to resolve against: compile the file",
                d.line,
                d.col,
            )
    return compile_wasm_program(
        prog,
        out_wasm,
        clang=clang,
        extra_flags=extra_flags,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        strict_types=strict_types,
    )


def load_modules(
    root: str,
    sources: dict[str, str],
    *,
    include_dirs: Optional[list[str]] = None,
    parse_errors: Optional[list[XLError]] = None,
) -> Program:
    """Parse `root` and everything it imports, dependencies first.

    Imports resolve as `<name>.xl` in:
      1. the importing file's directory
      2. each directory in `include_dirs`
      3. the XL stdlib directory (`find_lib_dir()`)

    When `parse_errors` is passed (a list), `Parser.parse_all()` is used so
    syntax errors are collected into `parse_errors` while valid sibling
    declarations continue to load.
    """
    decls: list[Any] = []
    done: set[str] = set()
    search_extra = [os.fspath(d) for d in (include_dirs or [])]
    lib_dir = str(find_lib_dir())
    if lib_dir not in search_extra:
        search_extra.append(lib_dir)

    def _resolve_import(importer_path: str, name: str) -> tuple[str, list[str]]:
        rel = name + ".xl"
        importer_key = os.path.normcase(os.path.abspath(importer_path))
        candidates: list[str] = []
        seen_keys: set[str] = set()

        def _add_candidate(p: str) -> None:
            norm = os.path.normpath(p)
            k = os.path.normcase(os.path.abspath(norm))
            if k not in seen_keys:
                seen_keys.add(k)
                candidates.append(norm)

        _add_candidate(os.path.join(os.path.dirname(importer_path), rel))
        for d in search_extra:
            _add_candidate(os.path.join(d, rel))

        self_match: Optional[str] = None
        for cand in candidates:
            if os.path.isfile(cand):
                if os.path.normcase(os.path.abspath(cand)) == importer_key:
                    if self_match is None:
                        self_match = cand
                    continue
                return cand, candidates
        if self_match is not None:
            return self_match, candidates
        return candidates[0], candidates

    def visit(
        path: str,
        imp: Optional[Import],
        stack: list[tuple[str, str]],
        searched: Optional[list[str]] = None,
    ) -> None:
        key = os.path.normcase(os.path.abspath(path))
        if key in done:
            return
        for k in range(len(stack)):
            if stack[k][0] == key:
                chain = " -> ".join(os.path.basename(p) for _, p in stack[k:])
                raise XLError(
                    f"import cycle: {chain} -> {os.path.basename(path)}",
                    imp.line if imp else None,
                    imp.col if imp else None,
                    imp.file if imp else path,
                )
        try:
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
        except UnicodeDecodeError as ex:
            raise XLError(
                f"cannot decode {os.path.basename(path)} as UTF-8: {ex.reason} at byte {ex.start}",
                imp.line if imp else None,
                imp.col if imp else None,
                imp.file if imp else path,
            ) from None
        except FileNotFoundError:
            if imp is None:
                raise
            searched_str = ", ".join(searched) if searched else path
            raise XLError(
                f"cannot import {imp.name!r}: not found (searched: {searched_str})",
                imp.line,
                imp.col,
                imp.file,
            ) from None
        sources[path] = src
        if parse_errors is not None:
            try:
                toks = lex(src)
            except XLError as ex:
                if ex.file is None:
                    ex.file = path
                parse_errors.append(ex)
                prog = Program([])
            else:
                prog, perrs = Parser(toks, file=path).parse_all()
                for ex in perrs:
                    if ex.file is None:
                        ex.file = path
                    parse_errors.append(ex)
        else:
            try:
                prog = Parser(lex(src), file=path).parse()
            except XLError as ex:
                if ex.file is None:
                    ex.file = path
                raise
        for d in prog.decls:
            d.file = path
        stack.append((key, path))
        for d in prog.decls:
            if isinstance(d, Import):
                target, candidates = _resolve_import(path, d.name)
                visit(target, d, stack, searched=candidates)
        stack.pop()
        done.add(key)
        decls.extend(d for d in prog.decls if not isinstance(d, Import))

    visit(root, None, [])
    return Program(decls)


def compile_path(
    path: str,
    *,
    certs: Optional[list[dict[str, Any]]] = None,
    require_certs: bool = False,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    include_dirs: Optional[list[str]] = None,
) -> tuple[str, list[dict[str, Any]], dict[str, str]]:
    """Compile a .xl file and its imports. Returns C, manifest and sources."""
    sources: dict[str, str] = {}
    prog = load_modules(path, sources, include_dirs=include_dirs)
    code, manifest = generate(
        prog,
        certs=certs,
        require_certs=require_certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
    )
    return code, manifest, sources


def main(argv: Optional[list[str]] = None) -> int:
    return _cli_main(
        argv,
        load_modules=load_modules,
        generate=generate,
        generate_wasm=generate_wasm,
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
