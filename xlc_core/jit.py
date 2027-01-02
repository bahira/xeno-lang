"""Inline Python JIT compilation and disk caching for XL v2.0."""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
import tempfile
import textwrap
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

from .ast_nodes import Import, XLError
from .bindings import _detect_cc, build_artifacts
from .cli import VERSION
from .lexer import lex
from .parser import Parser
from .paths import default_c_flags, find_lib_dir, find_runtime_dir

_DEFAULT_MEM_CACHE_MAX = 128


def _mem_cache_max() -> int:
    raw = os.environ.get("XL_JIT_MEM_CACHE_MAX")
    if raw is None or raw.strip() == "":
        return _DEFAULT_MEM_CACHE_MAX
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MEM_CACHE_MAX


_CACHE_LOCK = threading.RLock()
_MEM_CACHE: OrderedDict[str, Any] = OrderedDict()
_CACHE_HITS = 0
_CACHE_MISSES = 0
_CACHE_EVICTIONS = 0


def _drop_sys_module(cache_id: str, mod: Any) -> None:
    mod_name = cache_id.rsplit(":", 1)[-1]
    if sys.modules.get(mod_name) is mod:
        sys.modules.pop(mod_name, None)


def cache_stats() -> dict[str, int]:
    """Return in-memory JIT LRU cache occupancy and counter statistics."""
    with _CACHE_LOCK:
        return {
            "entries": len(_MEM_CACHE),
            "max_entries": _mem_cache_max(),
            "hits": _CACHE_HITS,
            "misses": _CACHE_MISSES,
            "evictions": _CACHE_EVICTIONS,
        }


def clear_cache(*, clear_disk: bool = False, cache_dir: Optional[str | Path] = None) -> int:
    """Clear the in-memory JIT cache (and optionally disk cache contents).

    Returns the number of evicted in-memory entries.
    """
    global _CACHE_HITS, _CACHE_MISSES, _CACHE_EVICTIONS
    with _CACHE_LOCK:
        removed = len(_MEM_CACHE)
        for cache_id, mod in list(_MEM_CACHE.items()):
            _drop_sys_module(cache_id, mod)
        _MEM_CACHE.clear()
        _CACHE_HITS = 0
        _CACHE_MISSES = 0
        _CACHE_EVICTIONS = 0
    if clear_disk:
        base_dir = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "xl_jit_cache")
        if base_dir.is_dir():
            for child in list(base_dir.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
    return removed


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _compiler_fingerprint(cc: Optional[str]) -> list[Any]:
    compiler = _detect_cc(cc)
    resolved = shutil.which(compiler) or compiler
    real = os.path.realpath(resolved)
    try:
        st = os.stat(real)
        return [real, st.st_size, st.st_mtime_ns]
    except OSError:
        return [real, -1, -1]


def _as_xl_path(source_or_fn: Any) -> Optional[Path]:
    if isinstance(source_or_fn, os.PathLike):
        return Path(source_or_fn)
    if (
        isinstance(source_or_fn, str)
        and "\n" not in source_or_fn
        and "\r" not in source_or_fn
        and source_or_fn.endswith(".xl")
        and Path(source_or_fn).is_file()
    ):
        return Path(source_or_fn)
    return None


def _resolve_program_and_imports(
    source: str,
    *,
    include_dirs: Optional[list[str]],
    xl_path: Optional[Path] = None,
) -> tuple[Any, list[tuple[str, str]]]:
    label = str(xl_path) if xl_path is not None else "<jit>"
    try:
        parsed = Parser(lex(source), file=label).parse()
    except XLError as ex:
        if ex.file is None:
            ex.file = label
        raise
    if not any(isinstance(d, Import) for d in parsed.decls):
        for d in parsed.decls:
            d.file = label
        return parsed, []
    import xlc

    sources: dict[str, str] = {}
    inc = [str(d) for d in (include_dirs or [])]
    lib_d = str(find_lib_dir())
    if lib_d not in inc:
        inc.append(lib_d)

    if xl_path is not None:
        prog = xlc.load_modules(str(xl_path), sources, include_dirs=inc)
        root_abs = os.path.abspath(str(xl_path))
    else:
        with tempfile.TemporaryDirectory(prefix="xl_jit_resolve_") as resolve_tmp:
            probe_xl = Path(resolve_tmp) / "_jit_probe.xl"
            probe_xl.write_text(source, encoding="utf-8")
            prog = xlc.load_modules(str(probe_xl), sources, include_dirs=inc)
            root_abs = os.path.abspath(str(probe_xl))

    dep_hashes = sorted(
        (os.path.abspath(p), hashlib.sha256(s.encode("utf-8")).hexdigest())
        for p, s in sources.items()
        if os.path.abspath(p) != root_abs
    )
    return prog, dep_hashes


def _cache_key(
    source: str,
    *,
    dep_hashes: list[tuple[str, str]],
    certs: Optional[list[dict[str, Any]]],
    expected_pubkey: Optional[str],
    require_signature: bool,
    bounds_check: bool,
    line_directives: bool,
    cc: Optional[str],
    cflags: Optional[list[str]],
    include_dirs: Optional[list[str]],
    source_path: Optional[str] = None,
) -> str:
    h = hashlib.sha256()
    rt_hash = _sha256_file(find_runtime_dir() / "xl_runtime.h")
    cert_meta = sorted(
        json.dumps(c, sort_keys=True, separators=(",", ":"))
        for c in (certs or [])
    )
    payload: dict[str, Any] = {
        "version": VERSION,
        "source": source,
        "deps": dep_hashes,
        "runtime_h_sha256": rt_hash,
        "bounds_check": bool(bounds_check),
        "line_directives": bool(line_directives),
        "cc": _compiler_fingerprint(cc),
        "cflags": list(cflags) if cflags is not None else default_c_flags(),
        "include_dirs": [os.path.abspath(str(d)) for d in (include_dirs or [])],
        "certs": cert_meta,
        "expected_pubkey": expected_pubkey or "",
        "require_signature": bool(require_signature),
    }
    if source_path is not None and line_directives:
        payload["source_path"] = source_path
    h.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()[:16]


def compile_and_load(
    source: str | os.PathLike[str],
    *,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    cache_dir: Optional[str | Path] = None,
) -> Any:
    """Compile inline XL source or a .xl file to a shared library + ctypes wrapper and return the module."""
    xl_file = _as_xl_path(source)
    if xl_file is not None:
        real_path = xl_file.resolve()
        source_text = real_path.read_text(encoding="utf-8")
        prog, dep_hashes = _resolve_program_and_imports(
            source_text, include_dirs=include_dirs, xl_path=real_path
        )
        source_path_str: Optional[str] = str(real_path)
    else:
        source_text = str(source)
        prog, dep_hashes = _resolve_program_and_imports(
            source_text, include_dirs=include_dirs, xl_path=None
        )
        source_path_str = None

    key = _cache_key(
        source_text,
        dep_hashes=dep_hashes,
        certs=certs,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
        cc=cc,
        cflags=cflags,
        include_dirs=include_dirs,
        source_path=source_path_str,
    )
    base_dir = Path(cache_dir) if cache_dir is not None else (Path(tempfile.gettempdir()) / "xl_jit_cache")
    base_dir.mkdir(parents=True, exist_ok=True)
    mod_dir = base_dir / key
    mod_name = f"_xl_jit_{key}"
    py_path = mod_dir / f"{mod_name}.py"

    global _CACHE_HITS, _CACHE_MISSES, _CACHE_EVICTIONS
    cache_id = f"{mod_dir.resolve()}:{mod_name}"
    with _CACHE_LOCK:
        cached = _MEM_CACHE.get(cache_id)
        if cached is not None:
            _MEM_CACHE.move_to_end(cache_id)
            _CACHE_HITS += 1
            return cached
        _CACHE_MISSES += 1

    if not py_path.is_file():
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=str(base_dir)))
        try:
            artifact_xl = tmp_dir / f"{mod_name}.xl"
            if source_path_str is None:
                artifact_xl.write_text(source_text, encoding="utf-8")
            build_artifacts(
                prog,
                str(artifact_xl),
                "python",
                str(tmp_dir),
                certs=certs,
                require_certs=True,
                expected_pubkey=expected_pubkey,
                require_signature=require_signature,
                bounds_check=bounds_check,
                line_directives=line_directives,
                cc=cc,
                cflags=cflags,
            )
            try:
                os.replace(tmp_dir, mod_dir)
            except OSError:
                if py_path.is_file():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                else:
                    raise
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    with _CACHE_LOCK:
        existing = _MEM_CACHE.get(cache_id)
        if existing is not None:
            _MEM_CACHE.move_to_end(cache_id)
            return existing
        spec = importlib.util.spec_from_file_location(mod_name, py_path)
        if spec is None or spec.loader is None:
            raise XLError(f"xlc.jit: failed to load generated module {py_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            if sys.modules.get(mod_name) is mod:
                sys.modules.pop(mod_name, None)
            raise
        _MEM_CACHE[cache_id] = mod
        _MEM_CACHE.move_to_end(cache_id)
        max_entries = _mem_cache_max()
        while len(_MEM_CACHE) > max_entries:
            evicted_id, evicted_mod = _MEM_CACHE.popitem(last=False)
            _CACHE_EVICTIONS += 1
            _drop_sys_module(evicted_id, evicted_mod)
        return mod


def jit(
    source_or_fn: Any = None,
    *,
    fn: Optional[str] = None,
    include_dirs: Optional[list[str]] = None,
    certs: Optional[list[dict[str, Any]]] = None,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    bounds_check: bool = False,
    line_directives: bool = False,
    cc: Optional[str] = None,
    cflags: Optional[list[str]] = None,
    cache_dir: Optional[str | Path] = None,
) -> Any:
    """Compile inline XL source, a .xl file path, or decorate a Python function whose docstring holds XL source.

    Usage:
      mod = xlc.jit(src)
      mod = xlc.jit(Path("kernels.xl"))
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
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
        bounds_check=bounds_check,
        line_directives=line_directives,
        cc=cc,
        cflags=cflags,
        cache_dir=cache_dir,
    )

    if _as_xl_path(source_or_fn) is not None or isinstance(source_or_fn, str):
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
    raise TypeError(f"xlc.jit expected XL source str, path, or callable, got {type(source_or_fn).__name__}")
