# SPDX-License-Identifier: MIT
"""v2.8 hardening tests for _pack_mat_q8h non-finite safety, WASM inspection, JIT LRU cache, and CLI --json modes."""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import xlc  # noqa: E402
from xlc_core import wasm  # noqa: E402

jit_mod = importlib.import_module("xlc_core.jit")


def _run_xlc(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xlc.py"), *args],
        input=input_text,
        capture_output=True,
        text=True,
    )


def _uleb(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _wasm_sec(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + _uleb(len(payload)) + payload


def _export_entry(name: str, kind: int = 0, idx: int = 0) -> bytes:
    raw = name.encode("utf-8")
    return _uleb(len(raw)) + raw + bytes([kind]) + _uleb(idx)


def test_pack_mat_q8h_finite_zero_nonfinite_no_warnings():
    np = pytest.importorskip("numpy")
    import models_xl_q8h

    rng = np.random.default_rng(2027)
    group = 64
    M, N = 8, 128
    mat = rng.standard_normal((M, N)).astype(np.float32) * 0.25
    mat[1, :] = 0.0  # all-zero row

    # Reference computation matching the original finite formula
    rot_ref = models_xl_q8h._fwht_unnorm_f64(mat, group)
    rg_ref = rot_ref.reshape(M * (N // group), group)
    amax_ref = np.abs(rg_ref).max(axis=1)
    sc_raw_ref = np.where(amax_ref > 0.0, amax_ref / 127.0, 1.0)
    wq_ref = np.clip(np.rint(rg_ref / sc_raw_ref[:, None]), -127.0, 127.0).astype(np.int8).ravel()
    ws_ref = np.where(amax_ref > 0.0, sc_raw_ref / float(group), 0.0).astype(np.float32)

    wq = np.empty(M * N, dtype=np.int8)
    ws = np.empty(M * (N // group), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        models_xl_q8h._pack_mat_q8h(mat, group, wq, ws, 0, 0)

    assert np.array_equal(wq, wq_ref)
    assert np.array_equal(ws, ws_ref)
    assert np.all(wq[N:2 * N] == 0)
    assert np.all(ws[2:4] == 0.0)

    # Mix finite rows with NaN, +Inf, -Inf, [+Inf, -Inf], and [+Inf, +Inf] groups
    dirty = mat.copy()
    dirty[2, 5] = np.nan
    dirty[3, 10] = np.inf
    dirty[4, 20] = -np.inf
    dirty[5, 0] = np.inf
    dirty[5, 1] = -np.inf
    dirty[6, 3] = np.inf
    dirty[6, 4] = np.inf

    wq_d = np.empty(M * N, dtype=np.int8)
    ws_d = np.empty(M * (N // group), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        models_xl_q8h._pack_mat_q8h(dirty, group, wq_d, ws_d, 0, 0)

    # Finite rows 0, 1, 7 and clean second groups of rows 2..6 stay bit-exact
    ng = N // group
    for r in (0, 1, 7):
        assert np.array_equal(wq_d[r * N:(r + 1) * N], wq_ref[r * N:(r + 1) * N])
        assert np.array_equal(ws_d[r * ng:(r + 1) * ng], ws_ref[r * ng:(r + 1) * ng])
    for r in (2, 3, 4, 5, 6):
        assert np.all(wq_d[r * N:r * N + group] == 0)
        assert ws_d[r * ng] == 0.0
        assert np.array_equal(wq_d[r * N + group:(r + 1) * N], wq_ref[r * N + group:(r + 1) * N])
        assert ws_d[r * ng + 1] == ws_ref[r * ng + 1]

    # Subnormal float64 values whose amax/127 underflows to 0.0 must not warn
    tiny = np.zeros((1, group), dtype=np.float64)
    tiny[0, 0] = 1e-322
    wq_t = np.empty(group, dtype=np.int8)
    ws_t = np.empty(1, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        models_xl_q8h._pack_mat_q8h(tiny, group, wq_t, ws_t, 0, 0)
    assert np.all(wq_t == 0)
    assert ws_t[0] == 0.0


def test_wasm_verify_sec5_sec8_dup_exports_and_leb128_overflow():
    header = b"\x00asm\x01\x00\x00\x00"

    # Minimal module preserves all 5 original keys + defaults for 3 new keys
    base_info = wasm.verify_wasm_zero_imports(header, error_cls=xlc.XLError)
    assert base_info == {
        "bytes": 8,
        "version": 1,
        "imports": 0,
        "exports": [],
        "has_simd128": False,
        "has_start_section": False,
        "duplicate_exports": [],
        "memory_limits": [],
    }

    # Section 5: 2 memories (min-only and min+max); Section 7: duplicate exports; Section 8: start
    mem_payload = _uleb(2) + bytes([0x00]) + _uleb(2) + bytes([0x01]) + _uleb(1) + _uleb(8)
    exp_payload = _uleb(6) + b"".join(
        _export_entry(name, idx=i) for i, name in enumerate(("b", "a", "b", "c", "a", "b"))
    )
    start_payload = _uleb(0)
    mod = header + _wasm_sec(5, mem_payload) + _wasm_sec(7, exp_payload) + _wasm_sec(8, start_payload)
    info = wasm.verify_wasm_zero_imports(mod, error_cls=xlc.XLError)
    assert info["bytes"] == len(mod)
    assert info["version"] == 1
    assert info["imports"] == 0
    assert info["exports"] == ["b", "a", "b", "c", "a", "b"]
    assert info["has_simd128"] is False
    assert info["has_start_section"] is True
    assert info["duplicate_exports"] == ["a", "b"]
    assert info["memory_limits"] == [
        {"min_pages": 2, "max_pages": None},
        {"min_pages": 1, "max_pages": 8},
    ]

    # Invalid memory limits flag rejected cleanly
    bad_mem = header + _wasm_sec(5, _uleb(1) + bytes([0x05, 0x01]))
    with pytest.raises(xlc.XLError, match="invalid memory limits flag"):
        wasm.verify_wasm_zero_imports(bad_mem, error_cls=xlc.XLError)

    # _read_uleb128 max valid u32 vs overflow on 5th byte
    val, end_pos = wasm._read_uleb128(b"\xFF\xFF\xFF\xFF\x0F", 0, error_cls=xlc.XLError, max_bytes=5)
    assert val == 0xFFFFFFFF and end_pos == 5

    for bad_leb in (b"\xFF\xFF\xFF\xFF\x10", b"\x80\x80\x80\x80\x80"):
        with pytest.raises(xlc.XLError, match="^invalid WASM binary: u32 LEB128 overflow$"):
            wasm._read_uleb128(bad_leb, 0, error_cls=xlc.XLError, max_bytes=5)

    # has_wasm_toolchain discovers wasm-ld-21 and wasm-ld-22
    for target_ld in ("wasm-ld-21", "wasm-ld-22"):
        def _fake_which(name: str, _target: str = target_ld) -> str | None:
            if name == "clang":
                return "/usr/bin/clang"
            if name == _target:
                return f"/usr/bin/{_target}"
            return None

        with mock.patch.object(wasm.shutil, "which", side_effect=_fake_which):
            ok, detail = wasm.has_wasm_toolchain()
        assert ok is True
        assert f"/usr/bin/{target_ld}" in detail


def test_jit_lru_eviction_stats_clear_and_thread_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_dir = tmp_path / "jit_cache"
    monkeypatch.setenv("XL_JIT_MEM_CACHE_MAX", "2")
    jit_mod.clear_cache(clear_disk=True, cache_dir=cache_dir)
    try:
        src_a = "@export fn ka(x: i32) -> i32 { return x + 1 }"
        src_b = "@export fn kb(x: i32) -> i32 { return x + 2 }"
        src_c = "@export fn kc(x: i32) -> i32 { return x + 3 }"

        mod_a = jit_mod.compile_and_load(src_a, cache_dir=cache_dir)
        mod_b = jit_mod.compile_and_load(src_b, cache_dir=cache_dir)
        assert mod_a.ka(10) == 11 and mod_b.kb(10) == 12
        assert jit_mod.cache_stats() == {
            "entries": 2,
            "max_entries": 2,
            "hits": 0,
            "misses": 2,
            "evictions": 0,
        }

        # Touch A so B becomes LRU
        mod_a2 = jit_mod.compile_and_load(src_a, cache_dir=cache_dir)
        assert mod_a2 is mod_a
        assert jit_mod.cache_stats()["hits"] == 1

        # Insert C -> B evicted, A retained
        mod_c = jit_mod.compile_and_load(src_c, cache_dir=cache_dir)
        assert mod_c.kc(10) == 13
        assert jit_mod.cache_stats() == {
            "entries": 2,
            "max_entries": 2,
            "hits": 1,
            "misses": 3,
            "evictions": 1,
        }

        # A is still a hit; B must be reloaded (miss + evict C)
        assert jit_mod.compile_and_load(src_a, cache_dir=cache_dir) is mod_a
        assert jit_mod.cache_stats()["hits"] == 2
        mod_b_reload = jit_mod.compile_and_load(src_b, cache_dir=cache_dir)
        assert mod_b_reload.kb(10) == 12
        st = jit_mod.cache_stats()
        assert st["entries"] == 2 and st["misses"] == 4 and st["evictions"] == 2

        # Clamp min capacity to 1 and fallback invalid env to 128
        monkeypatch.setenv("XL_JIT_MEM_CACHE_MAX", "0")
        assert jit_mod.cache_stats()["max_entries"] == 1
        monkeypatch.setenv("XL_JIT_MEM_CACHE_MAX", "not_an_int")
        assert jit_mod.cache_stats()["max_entries"] == 128

        # Concurrent multi-threaded access with bounded capacity
        monkeypatch.setenv("XL_JIT_MEM_CACHE_MAX", "2")
        jit_mod.clear_cache(clear_disk=False, cache_dir=cache_dir)
        specs = [
            (src_a, "ka", 1),
            (src_b, "kb", 2),
            (src_c, "kc", 3),
            ("@export fn kd(x: i32) -> i32 { return x + 4 }", "kd", 4),
        ]

        def _worker(idx: int) -> int:
            src, fname, delta = specs[idx % len(specs)]
            m = jit_mod.compile_and_load(src, cache_dir=cache_dir)
            return getattr(m, fname)(20) - delta

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(32)))
        assert results == [20] * 32
        st_mt = jit_mod.cache_stats()
        assert st_mt["entries"] <= 2
        assert st_mt["max_entries"] == 2
        assert st_mt["hits"] + st_mt["misses"] == 32

        # clear_cache(clear_disk=False) keeps disk cache; clear_disk=True wipes contents
        disk_entries = list(cache_dir.iterdir())
        assert len(disk_entries) >= 4
        cleared_mem = jit_mod.clear_cache(clear_disk=False, cache_dir=cache_dir)
        assert cleared_mem == st_mt["entries"]
        assert jit_mod.cache_stats()["entries"] == 0
        assert len(list(cache_dir.iterdir())) == len(disk_entries)

        cleared_disk = jit_mod.clear_cache(clear_disk=True, cache_dir=cache_dir)
        assert cleared_disk == 0
        assert list(cache_dir.iterdir()) == []
    finally:
        jit_mod.clear_cache(clear_disk=False, cache_dir=cache_dir)


def test_cli_test_and_fmt_json_and_non_json_preserved(tmp_path: Path):
    good_xl = tmp_path / "good_prop.xl"
    good_xl.write_text(
        "@prop fn prop_add_zero(x: i32) -> bool { return x + 0 == x }\n",
        encoding="utf-8",
    )
    bad_xl = tmp_path / "bad_prop.xl"
    bad_xl.write_text(
        "@prop fn prop_broken(x: i32) -> bool { return x == x + 1 }\n",
        encoding="utf-8",
    )

    # xlc test --json passing
    rt_ok = _run_xlc("test", str(good_xl), "--prop-runs", "20", "--json")
    assert rt_ok.returncode == 0, rt_ok.stderr + rt_ok.stdout
    assert rt_ok.stderr == ""
    data_ok = json.loads(rt_ok.stdout)
    assert data_ok["schema"] == "xl.test.v1"
    assert data_ok["ok"] is True
    assert data_ok["total"] == 1
    assert data_ok["passed"] == 1
    assert data_ok["failed"] == 0
    assert isinstance(data_ok["cases"], list) and len(data_ok["cases"]) == 1

    # xlc test --json failing
    rt_fail = _run_xlc("test", str(bad_xl), "--prop-runs", "20", "--json")
    assert rt_fail.returncode == 1
    data_fail = json.loads(rt_fail.stdout)
    assert data_fail["schema"] == "xl.test.v1"
    assert data_fail["ok"] is False
    assert data_fail["total"] == 1
    assert data_fail["passed"] == 0
    assert data_fail["failed"] == 1
    assert len(data_fail["cases"]) == 1

    # xlc test --json missing file returns valid error JSON
    rt_miss = _run_xlc("test", str(tmp_path / "missing.xl"), "--json")
    assert rt_miss.returncode == 1
    data_miss = json.loads(rt_miss.stdout)
    assert data_miss["schema"] == "xl.test.v1" and data_miss["ok"] is False

    # xlc test non-JSON preserved
    rt_plain = _run_xlc("test", str(good_xl), "--prop-runs", "10")
    assert rt_plain.returncode == 0
    assert "xlc: propcheck PASS" in rt_plain.stdout

    # xlc fmt --json / --check --json / --write --json / stdin
    messy_src = "fn f(x: i32) -> i32 {\nreturn x\n}\n"
    messy_xl = tmp_path / "messy.xl"
    messy_xl.write_text(messy_src, encoding="utf-8")

    rf_json = _run_xlc("fmt", str(messy_xl), "--json")
    assert rf_json.returncode == 0, rf_json.stderr
    assert rf_json.stderr == ""
    assert json.loads(rf_json.stdout) == {
        "schema": "xl.fmt.v1",
        "ok": True,
        "check": False,
        "files": [{"path": str(messy_xl), "changed": True}],
    }
    assert messy_xl.read_text(encoding="utf-8") == messy_src

    rf_chk = _run_xlc("fmt", str(messy_xl), "--check", "--json")
    assert rf_chk.returncode == 1
    assert rf_chk.stderr == ""
    assert json.loads(rf_chk.stdout) == {
        "schema": "xl.fmt.v1",
        "ok": False,
        "check": True,
        "files": [{"path": str(messy_xl), "changed": True}],
    }

    rf_write = _run_xlc("fmt", str(messy_xl), "--write", "--json")
    assert rf_write.returncode == 0, rf_write.stderr
    assert json.loads(rf_write.stdout) == {
        "schema": "xl.fmt.v1",
        "ok": True,
        "check": False,
        "files": [{"path": str(messy_xl), "changed": True}],
    }

    rf_clean = _run_xlc("fmt", str(messy_xl), "--check", "--json")
    assert rf_clean.returncode == 0, rf_clean.stderr
    assert json.loads(rf_clean.stdout) == {
        "schema": "xl.fmt.v1",
        "ok": True,
        "check": True,
        "files": [{"path": str(messy_xl), "changed": False}],
    }

    rf_stdin = _run_xlc("fmt", "-", "--json", input_text=messy_src)
    assert rf_stdin.returncode == 0
    assert json.loads(rf_stdin.stdout) == {
        "schema": "xl.fmt.v1",
        "ok": True,
        "check": False,
        "files": [{"path": "<stdin>", "changed": True}],
    }

    rf_stdin_chk = _run_xlc("fmt", "-", "--check", "--json", input_text=messy_src)
    assert rf_stdin_chk.returncode == 1
    assert json.loads(rf_stdin_chk.stdout)["ok"] is False

    # Non-JSON fmt preserved
    rf_plain = _run_xlc("fmt", "-", input_text=messy_src)
    assert rf_plain.returncode == 0
    assert rf_plain.stdout == "fn f(x: i32) -> i32 {\n    return x\n}\n"
    rf_plain_chk = _run_xlc("fmt", "-", "--check", input_text=messy_src)
    assert rf_plain_chk.returncode == 1
    assert "needs formatting" in rf_plain_chk.stderr
