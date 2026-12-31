# SPDX-License-Identifier: MIT
"""Tests for freestanding 0-import WASM32 SIMD128 Fiat-Shamir PoT v2 kernel & browser demo."""
from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import xeno_wasm_pot_v2 as pot2  # noqa: E402
import xlc_core  # noqa: E402

REQUIRED_EXPORTS = {
    "memory",
    "xl_wasm_reset",
    "xl_wasm_alloc",
    "xl_pot_v2_sha256_block",
    "xl_pot_v2_commit_weights",
    "xl_pot_v2_step_prove",
    "xl_pot_v2_verify",
}

VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _BalancedHTMLChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False
        self._script_buf: list[str] = []
        self.errors: list[str] = []
        self.external_urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "link", "img"):
            for k, v in attrs:
                if k.lower() in ("src", "href") and v and re.search(r"https?://", v, re.IGNORECASE):
                    self.external_urls.append(f"<{t} {k}={v!r}>")
        if t == "script":
            self._in_script = True
            self._script_buf = []
        if t not in VOID_TAGS:
            self.stack.append(t)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "link", "img"):
            for k, v in attrs:
                if k.lower() in ("src", "href") and v and re.search(r"https?://", v, re.IGNORECASE):
                    self.external_urls.append(f"<{t} {k}={v!r}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self.scripts.append("".join(self._script_buf))
            self._in_script = False
            self._script_buf = []
        if t in VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"mismatched closing tag </{t}> (stack={self.stack[-3:]})")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)


def _require_wasm_and_node() -> str:
    require = os.environ.get("XL_REQUIRE_WASM", "") == "1"
    ok_wasm, detail = xlc_core.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_wasm:
        msg = f"WASM toolchain unavailable: {detail}"
        if require:
            pytest.fail(msg)
        pytest.skip(msg)
    if not node:
        msg = "node not found on PATH"
        if require:
            pytest.fail(msg)
        pytest.skip(msg)
    return node


def test_docs_wasm_artifact_properties():
    wasm_path = ROOT / "docs" / "assets" / "xeno_pot_v2.wasm"
    assert wasm_path.is_file(), f"missing {wasm_path}"
    data = wasm_path.read_bytes()
    info = xlc_core.verify_wasm_zero_imports(data)
    assert info["imports"] == 0
    assert info["has_simd128"] is True
    assert info["bytes"] < pot2.MAX_WASM_BYTES
    assert REQUIRED_EXPORTS.issubset(set(info["exports"]))


def test_wasm_pot_v2_compile_sha256_kat_honest_and_all_attacks():
    node = _require_wasm_and_node()
    xl_path = ROOT / "examples" / "proof_of_thought_v2_wasm.xl"
    src = xl_path.read_text(encoding="utf-8")

    # Sanity check: pure freestanding XL source.
    assert src.startswith("// SPDX-License-Identifier: MIT")
    for forbidden in ("extern fn", "print(", "alloc(", "free("):
        assert forbidden not in src, f"forbidden token {forbidden!r} in {xl_path}"

    # Verify fresh compile matches committed docs/assets/xeno_pot_v2.wasm exports & size budget.
    docs_info = xlc_core.verify_wasm_zero_imports((ROOT / "docs" / "assets" / "xeno_pot_v2.wasm").read_bytes())
    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_test_wasm_pot_v2_"))
    try:
        fresh_wasm = tmp_dir / "xeno_pot_v2.wasm"
        fresh_info = pot2.compile_pot_v2_wasm(fresh_wasm)
        assert fresh_info["imports"] == 0
        assert fresh_info["has_simd128"] is True
        assert fresh_info["bytes"] < pot2.MAX_WASM_BYTES
        assert set(fresh_info["exports"]) == set(docs_info["exports"])
        assert REQUIRED_EXPORTS.issubset(set(fresh_info["exports"]))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Full suite: SHA-256 KATs (0..64B + 8192B multi-block), 16x4=64 honest proofs, 6x16=96 attacks.
    res = pot2.run_benchmark(n_chains=16, n_steps=4, seed=202607, write_docs_wasm=False)
    assert res["wasm"]["imports"] == 0
    assert res["wasm"]["has_simd128"] is True
    assert res["wasm"]["bytes"] < pot2.MAX_WASM_BYTES

    kat = res["sha256_kat"]
    assert kat["single_block_pass"] == kat["single_block_total"] == 7
    assert kat["multi_block_weights_pass"] == kat["multi_block_weights_total"] == 3
    assert kat["transcript_588B_pass"] == kat["transcript_588B_total"] == 64

    par = res["parity"]
    assert par["max_abs_err_logits"] <= 1e-4
    assert par["max_abs_err_hn_out"] <= 1e-4
    assert par["max_abs_err_delta"] <= 1e-4
    assert par["max_abs_err_margin"] <= 1e-4
    assert par["max_abs_err_r_cert_global"] <= 1e-4
    assert par["argmax_match"] == par["argmax_total"] == 64

    pot = res["proof_of_thought_v2"]
    assert pot["honest_pass"] == pot["honest_total"] == 64
    assert pot["w_commit_exact_match"] == 64
    assert pot["witness_exact_match"] == 64
    assert pot["commit_exact_match"] == 64
    assert pot["freivalds_exact_match"] == 64
    assert pot["challenges_nonzero_distinct"] == 64
    assert pot["forgery_rejected"] == pot["forgery_total"] == 96
    assert pot["false_accepts"] == 0
    for suite in ("hn_q", "w_emb_q", "y_m61", "nonce_u32", "prev_commit", "adaptive_replay"):
        assert pot["forgery_breakdown"][suite] == {"rejected": 16, "total": 16}

    # Explicit NIST SHA-256 KAT digest sanity check.
    assert hashlib.sha256(b"").hexdigest() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert hashlib.sha256(b"abc").hexdigest() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert node  # silence unused lint


def test_xeno_mind_demo_html_zero_cdn_balanced_and_js_valid():
    node = _require_wasm_and_node()
    html_path = ROOT / "docs" / "xeno_mind_demo.html"
    assert html_path.is_file(), f"missing {html_path}"
    html = html_path.read_text(encoding="utf-8")

    # Zero external CDN links anywhere in HTML.
    assert "http://" not in html.lower(), "unexpected http:// URL in xeno_mind_demo.html"
    assert "https://" not in html.lower(), "unexpected https:// URL in xeno_mind_demo.html"

    # Required features and backlinks.
    for token in (
        "WebAssembly.instantiateStreaming",
        "./assets/xeno_pot_v2.wasm",
        "./index.html",
        "./playground.html",
        "crypto.getRandomValues",
        "Run 4-step Proof-of-Thought",
        "Flip 1 bit: logit",
        "Flip 1 bit: weight",
        "Flip 1 bit: latent",
        "Replay w/ new nonce",
    ):
        assert token in html, f"missing required token {token!r} in xeno_mind_demo.html"

    parser = _BalancedHTMLChecker()
    parser.feed(html)
    parser.close()
    assert not parser.external_urls, f"external URLs found: {parser.external_urls}"
    assert not parser.errors, f"HTML tag errors: {parser.errors}"
    assert not parser.stack, f"unclosed HTML tags: {parser.stack}"
    assert len(parser.scripts) == 1, f"expected 1 inline script, found {len(parser.scripts)}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_test_demo_js_"))
    try:
        js_path = tmp_dir / "xeno_mind_demo.mjs"
        js_path.write_text(parser.scripts[0], encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}\n{proc.stdout}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
