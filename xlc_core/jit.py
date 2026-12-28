"""Inline Python JIT compilation and disk caching for XL v2.0."""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import json
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Callable, Optional

from .ast_nodes import Import, XLError
from .bindings import build_artifacts
from .cli import VERSION
from .lexer import lex
from .parser import Parser
from .paths import default_c_flags, find_lib_dir

_MEM_CACHE: dict[str, Any] = {}
_FN_CACHE: dict[tuple[str, str], Callable[..., Any]] = {}


def _cache_key(
    source: str,
    *,
    certs: Optional[list[dict[str, Any]]],
    bounds_check: bool,
    line_directives: bool,
    cc: Optional[str],
    cflags: Optional[list[str]],
    include_dirs: Optional[list[str]],
) -> str:
    h = hashlib.sha256()
    payload = {
        "version": VERSION,
        "source": source,
        "bounds_check": bool(bounds_check),
        "line_directives": bool(line_directives),
        "cc": cc or "",
        "cflags": list(cflags) if cflags is not None else default_c_flags(),
        "include_dirs": [str(d) for d in (include_dirs or [])],
        "certs": [c.get("sha256", "") for c in (certs or [])],
    }
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def compile_and_load(
    source: str,
    *,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    bounds_check: bool = False,
    line_directives: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    cache_dir: Optional[str | Path] = None,
) -> Any:
    """Compile inline XL source to a shared library + ctypes wrapper and return the imported module."""
    key = _cache_key(
        source,
        certs=certs,
        bounds_check=bounds_check,
        line_directives=line_directives,
        cc=cc,
        cflags=cflags,
        include_dirs=include_dirs,
    )
    base_dir = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "xl_jit_cache")
    mod_dir = base_dir / key
    mod_name = f"_xl_jit_{key}"
    py_path = mod_dir / f"{mod_name}.py"

    cache_id = f"{mod_dir.resolve()}:{mod_name}"
    if cache_id in _MEM_CACHE:
        return _MEM_CACHE[cache_id]

    if not py_path.is_file():
        mod_dir.mkdir(parents=True, exist_ok=True)
        xl_path = mod_dir / f"{mod_name}.xl"
        xl_path.write_text(source, encoding="utf-8")
        # Resolve imports via xlc.load_modules when imports are present
        parsed = Parser(lex(source), file=str(xl_path)).parse()
        if any(isinstance(d, Import) for d in parsed.decls):
            import xlc
            sources: dict[str, str] = {}
            inc = [str(d) for d in (include_dirs or [])]
            lib_d = str(find_lib_dir())
            if lib_d not in inc:
                inc.append(lib_d)
            prog = xlc.load_modules(str(xl_path), sources, include_dirs=inc)
        else:
            for d in parsed.decls:
                d.file = str(xl_path)
            prog = parsed
        build_artifacts(
            prog,
            str(xl_path),
            "python",
            str(mod_dir),
            certs=certs,
            require_certs=True,
            bounds_check=bounds_check,
            line_directives=line_directives,
            cc=cc,
            cflags=cflags,
        )

    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        raise XLError(f"xlc.jit: failed to load generated module {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _MEM_CACHE[cache_id] = mod
    return mod


def jit(
    source_or_fn: Any = None,
    *,
    fn: Optional[str] = None,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    bounds_check: bool = False,
    line_directives: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    cache_dir: Optional[str | Path] = None,
) -> Any:
    """Compile inline XL source or decorate a Python function whose docstring holds XL source.

    Usage:
      mod = xlc.jit(src)
      saxpy = xlc.jit(src, fn="saxpy")

      @xlc.jit
      def saxpy(out, x, y, a, n=None):
          '''
          @export
          fn saxpy(out: f32[n], x: f32[n], y: f32[n], a: f32, n: usize) -> void {
              for i in 0..n { out[i] = a * x[i] + y[i] }
          }
          '''
    """
    opts = dict(
        include_dirs=include_dirs,
        certs=certs,
        bounds_check=bounds_check,
        line_directives=line_directives,
        cc=cc,
        cflags=cflags,
        cache_dir=cache_dir,
    )

    if isinstance(source_or_fn, str):
        mod = compile_and_load(source_or_fn, **opts)
        if fn is not None:
            if not hasattr(mod, fn):
                raise XLError(f"xlc.jit: exported function {fn!r} not found (exports: {getattr(mod, 'EXPORTS', [])})")
            return getattr(mod, fn)
        return mod

    def _decorate(py_fn: Callable[..., Any]) -> Callable[..., Any]:
        doc = inspect.getdoc(py_fn)
        if not doc:
            raise XLError(f"@xlc.jit requires XL source code in docstring of {py_fn.__name__!r}")
        src = textwrap.dedent(doc)
        target_name = fn or py_fn.__name__
        mod = compile_and_load(src, **opts)
        if not hasattr(mod, target_name):
            raise XLError(
                f"@xlc.jit: exported function {target_name!r} not found (exports: {getattr(mod, 'EXPORTS', [])})"
            )
        native_fn = getattr(mod, target_name)

        @functools.wraps(py_fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            return native_fn(*args, **kwargs)

        _wrapper.xl_module = mod  # type: ignore[attr-defined]
        _wrapper.xl_fn_name = target_name  # type: ignore[attr-defined]
        return _wrapper

    if callable(source_or_fn):
        return _decorate(source_or_fn)
    if source_or_fn is None:
        return _decorate
    raise TypeError(f"xlc.jit expected XL source str or callable, got {type(source_or_fn).__name__}")
