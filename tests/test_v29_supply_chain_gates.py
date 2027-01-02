# SPDX-License-Identifier: MIT
"""v2.9 supply-chain, ABI, zero-dep, provenance, and version-parity gates.

Covers:
  - IM092: XPv4 ABI version (0x00040101u) & sizeof/offsetof invariants
  - IM095: Single-TU C99 (-Wpedantic -Werror) & C++17 (-Werror) build of all runtime/*.h + lib/xl.h
  - N050:  lib/xl.h extern "C" linkage & XL_INCLUDE_ALL_RUNTIME aggregate include
  - IM097: Zero-dependency import firewall blocking numpy/torch/scipy/pandas/markdown
  - IM098: Golden signed receipt corpus (vertical, se3, conformal) + tamper rejection
  - IM099: SPDX MIT provenance & zero GPL/copyleft check
  - IN097: CITATION.cff version & DOI (10.5281/zenodo.25120894) parity
  - IM093: tools/bump_version.py --check, drift detection, and idempotent bump
  - IM096: Zero /home/, tracked __pycache__/.pyc/.so, or on-disk .so leaks in packaged dirs
  - IN100: -W error::DeprecationWarning -W error::RuntimeWarning import canary
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_EXPECTED_DOI = "10.5281/zenodo.25120894"
_EXPECTED_SEED_HEX = "01" * 32
_LEGACY_RUNTIME_NO_SPDX = frozenset({
    "xl_runtime.h",
    "xl_v04.h",
    "xl_v04_bucket_xpv4.h",
    "xl_quad_mmr.h",
})
_COPYLEFT_RE = re.compile(
    r"\b(?:AGPL|LGPL|GPL)(?:[- ]?v?\d(?:\.\d)?)?\b|\bcopyleft\b",
    re.IGNORECASE,
)


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        pytest.skip(f"{name} not available on PATH")
    return path


def test_im092_xpv4_abi_and_struct_layout() -> None:
    cc = _require_tool("gcc")
    probe = r"""
#include <stddef.h>
#include <stdio.h>
#include "runtime/xl_v04_bucket_xpv4.h"

struct xl_float_align_probe { char c; float f; };

int main(void) {
    if (XL_V04_BUCKET_XPV4_ABI_VERSION != 0x00040101u) return 1;
    if (XL_XPV4_D != 64 || XL_XPV4_CHUNK_SZ != 16 || XL_XPV4_SP_CHUNKS != 16) return 2;
    if (XL_XPV4_SP_SZ != 256) return 3;

    /* xl_xpv4_meta_t must be an exact prefix of xl_xpv4_chunk_t (relied on by memcpy). */
    if (offsetof(xl_xpv4_meta_t, L_q) != offsetof(xl_xpv4_chunk_t, L_q)) return 10;
    if (offsetof(xl_xpv4_meta_t, U_q) != offsetof(xl_xpv4_chunk_t, U_q)) return 11;
    if (offsetof(xl_xpv4_meta_t, mu_q) != offsetof(xl_xpv4_chunk_t, mu_q)) return 12;
    if (offsetof(xl_xpv4_meta_t, scale) != offsetof(xl_xpv4_chunk_t, scale)) return 13;
    if (offsetof(xl_xpv4_meta_t, mu_scale) != offsetof(xl_xpv4_chunk_t, mu_scale)) return 14;
    if (offsetof(xl_xpv4_meta_t, radius) != offsetof(xl_xpv4_chunk_t, radius)) return 15;

    if (offsetof(xl_xpv4_meta_t, L_q) != 0) return 20;
    if (offsetof(xl_xpv4_meta_t, U_q) != 64) return 21;
    if (offsetof(xl_xpv4_meta_t, mu_q) != 128) return 22;
    if (offsetof(xl_xpv4_meta_t, scale) != 192) return 23;
    if (offsetof(xl_xpv4_meta_t, mu_scale) != 196) return 24;
    if (offsetof(xl_xpv4_meta_t, radius) != 200) return 25;
    if (sizeof(xl_xpv4_meta_t) != 204) return 26;

    size_t falign = offsetof(struct xl_float_align_probe, f);
    if (offsetof(xl_xpv4_meta_t, scale) % falign != 0) return 27;

    if (offsetof(xl_xpv4_chunk_t, k_i8) < sizeof(xl_xpv4_meta_t)) return 30;
    if (offsetof(xl_xpv4_chunk_t, k_i8) != 204) return 31;
    if (sizeof(xl_xpv4_chunk_t) != 204u + (size_t)(XL_XPV4_CHUNK_SZ * XL_XPV4_D)) return 32;

    if (sizeof(xl_xpv4_soa_index_t) == 0) return 40;
    if (sizeof(xl_xpv4_query_prep_t) < 2u * 64u * sizeof(int16_t) + 4u * sizeof(float)) return 41;
    if (sizeof(xl_xpv4_bucket_result_t) == 0) return 42;
    if (sizeof(xl_xpv4_cand_t) == 0) return 43;
    if (sizeof(xl_xpv4_topk_stats_t) == 0) return 44;

    printf("abi=0x%08x meta=%lu chunk=%lu\n",
           (unsigned)XL_V04_BUCKET_XPV4_ABI_VERSION,
           (unsigned long)sizeof(xl_xpv4_meta_t),
           (unsigned long)sizeof(xl_xpv4_chunk_t));
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "abi_probe.c"
        exe = Path(td) / "abi_probe"
        src.write_text(probe, encoding="utf-8")
        c_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror", f"-I{REPO_ROOT}", str(src), "-lm", "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert c_res.returncode == 0, f"C99 ABI probe compile failed:\n{c_res.stderr}"
        run_res = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run_res.returncode == 0, f"ABI probe failed with rc={run_res.returncode}: {run_res.stdout}{run_res.stderr}"
        assert "abi=0x00040101" in run_res.stdout


def test_im095_single_tu_c99_and_cpp17_all_runtime_headers() -> None:
    cc = _require_tool("gcc")
    cxx = _require_tool("g++")
    headers = sorted((REPO_ROOT / "runtime").glob("*.h"))
    assert len(headers) >= 11

    includes = ['#include "lib/xl.h"'] + [f'#include "runtime/{h.name}"' for h in headers]
    tu_code = "\n".join(includes) + "\nint xl_supply_chain_tu_probe(void) { return XL_VERSION; }\n"

    with tempfile.TemporaryDirectory() as td:
        c_src = Path(td) / "all_rt.c"
        cpp_src = Path(td) / "all_rt.cpp"
        c_so = Path(td) / "all_rt_c.so"
        cpp_so = Path(td) / "all_rt_cpp.so"
        c_src.write_text(tu_code, encoding="utf-8")
        cpp_src.write_text(tu_code, encoding="utf-8")

        c_res = subprocess.run(
            [
                cc, "-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                "-shared", "-fPIC", f"-I{REPO_ROOT}", str(c_src), "-lm", "-o", str(c_so),
            ],
            capture_output=True,
            text=True,
        )
        assert c_res.returncode == 0, f"gcc C99 single-TU failed:\n{c_res.stderr}"

        cpp_res = subprocess.run(
            [
                cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-shared", "-fPIC", f"-I{REPO_ROOT}", str(cpp_src), "-lm", "-o", str(cpp_so),
            ],
            capture_output=True,
            text=True,
        )
        assert cpp_res.returncode == 0, f"g++ C++17 single-TU failed:\n{cpp_res.stderr}"


def test_n050_libxl_cpp_guard_and_aggregate_include() -> None:
    cc = _require_tool("gcc")
    cxx = _require_tool("g++")
    xl_h_text = (REPO_ROOT / "lib" / "xl.h").read_text(encoding="utf-8")
    assert 'extern "C"' in xl_h_text
    assert "XL_INCLUDE_ALL_RUNTIME" in xl_h_text
    baseline_headers = (
        "xl_runtime.h",
        "xl_kv_gauge.h",
        "xl_lie_so3.h",
        "xl_mind_loop.h",
        "xl_quad_mmr.h",
        "xl_qubo_bnb.h",
        "xl_qubo_decomp.h",
        "xl_se3_planner.h",
        "xl_tans11.h",
        "xl_v04.h",
        "xl_v04_bucket_xpv4.h",
    )
    for name in baseline_headers:
        assert name in xl_h_text, f"lib/xl.h missing {name}"

    driver_cpp = r"""
#define XL_INCLUDE_ALL_RUNTIME
#include <cstring>
#include "lib/xl.h"

int main() {
    if (XL_VERSION_MAJOR != 2 || XL_VERSION_MINOR != 9 || XL_VERSION_PATCH != 0) return 1;
    if (xl_version() != XL_VERSION) return 2;
    if (std::strcmp(xl_version_string(), XL_VERSION_STRING) != 0) return 3;
    if (std::strcmp(xl_version_string(), "2.9.0") != 0) return 4;
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        xl_obj = Path(td) / "xl.o"
        cpp_src = Path(td) / "driver.cpp"
        exe = Path(td) / "driver"
        cpp_src.write_text(driver_cpp, encoding="utf-8")

        c_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-c", f"-I{REPO_ROOT}", str(REPO_ROOT / "lib" / "xl.c"), "-o", str(xl_obj)],
            capture_output=True,
            text=True,
        )
        assert c_res.returncode == 0, c_res.stderr

        cpp_res = subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{REPO_ROOT}", str(cpp_src), str(xl_obj), "-lm", "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert cpp_res.returncode == 0, f"C++ link against lib/xl.h + lib/xl.c failed:\n{cpp_res.stderr}"
        run_res = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run_res.returncode == 0, f"C++ runtime probe failed rc={run_res.returncode}"


def test_im097_zero_dep_import_firewall() -> None:
    script = f"""
import importlib
import importlib.abc
import sys
from pathlib import Path

sys.path.insert(0, {str(REPO_ROOT)!r})

BLOCKED = frozenset({{"numpy", "torch", "scipy", "pandas", "markdown"}})

class _Firewall(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError(f"import firewall blocked {{fullname!r}}")
        return None

sys.meta_path.insert(0, _Firewall())

# Import all 10 core modules via importlib (xlc_core.__init__ re-exports jit fn).
ed25519 = importlib.import_module("xlc_core.ed25519")
verticals = importlib.import_module("xlc_core.verticals")
wasm = importlib.import_module("xlc_core.wasm")
mcp_mind = importlib.import_module("xlc_core.mcp_mind")
cli = importlib.import_module("xlc_core.cli")
paths = importlib.import_module("xlc_core.paths")
jit_mod = importlib.import_module("xlc_core.jit")
fmt = importlib.import_module("xlc_core.fmt")
facts = importlib.import_module("xlc_core.facts")
csv_vertical = importlib.import_module("xlc_core.csv_vertical")

# Exercise each module under the firewall.
seed = bytes.fromhex("01" * 32)
pub = ed25519.public_key_from_seed(seed)
sig = ed25519.sign(seed, b"xl-firewall")
assert ed25519.verify(pub, b"xl-firewall", sig)

se3 = verticals.plan_se3_receipt(scenario="quadruped_gait", horizon=4, sign_seed_hex="01" * 32)
assert verticals.verify_receipt(se3)["ok"] is True

assets_dir = paths.find_assets_dir()
wasm_files = sorted(assets_dir.glob("*.wasm"))
assert wasm_files, "expected shipped .wasm asset"
wres = wasm.verify_wasm_zero_imports(wasm_files[0].read_bytes())
assert wres["imports"] == 0 and wres["duplicate_exports"] == [] and wres["has_start_section"] is False

srv = mcp_mind.McpMindServer()
resp = srv.handle_message({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": mcp_mind.PROTOCOL_VERSION, "capabilities": {{}}, "clientInfo": {{"name": "fw", "version": "1.0"}}}}}})
assert resp is not None and resp["result"]["serverInfo"]["version"] == mcp_mind.SERVER_VERSION
assert cli.VERSION == mcp_mind.SERVER_VERSION

assert paths.find_runtime_dir().is_dir()
stats = jit_mod.cache_stats()
assert isinstance(stats, dict)

formatted = fmt.format_document("@export fn add(a: f32, b: f32) -> f32 {{ return a + b }}\\n")
assert "fn add" in formatted

rep = facts.build_facts_report([], target="c", compiler_version=cli.VERSION)
assert rep["xlc_version"] == cli.VERSION

sample_csv = "id,expected_return,risk,sector\\nA,1.2,0.2,tech\\nB,0.9,0.1,health\\nC,1.0,0.15,tech\\n"
csv_res = csv_vertical.optimize_csv_vertical("portfolio", sample_csv, target_k=2, sign_seed_hex="01" * 32)
assert verticals.verify_receipt(csv_res)["ok"] is True

for b in BLOCKED:
    assert b not in sys.modules, f"blocked module leaked into sys.modules: {{b}}"
print("FIREWALL_OK")
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, f"import firewall failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FIREWALL_OK" in res.stdout


def test_im098_golden_signed_receipt_corpus() -> None:
    from xlc_core import ed25519, mcp_mind
    from xlc_core.verticals import optimize_portfolio, plan_se3_receipt, verify_receipt

    expected_pub = ed25519.public_key_from_seed(bytes.fromhex(_EXPECTED_SEED_HEX)).hex()

    # 1. Vertical receipt
    v_rec = optimize_portfolio(
        [
            {"id": "A", "expected_return": 1.4, "risk": 0.2, "sector": "tech"},
            {"id": "B", "expected_return": 1.1, "risk": 0.1, "sector": "health"},
            {"id": "C", "expected_return": 1.3, "risk": 0.25, "sector": "tech"},
        ],
        target_k=2,
        max_per_sector=1,
        sign_seed_hex=_EXPECTED_SEED_HEX,
    )
    assert v_rec["schema"] == "xl.mind.vertical.receipt.v1"
    v_chk = verify_receipt(v_rec)
    assert v_chk["ok"] is True and v_chk["digest_ok"] is True and v_chk["signature_ok"] is True
    assert v_rec["signature"]["public_key_hex"] == expected_pub
    v_tampered = dict(v_rec)
    v_tampered["target_k"] = 99
    assert verify_receipt(v_tampered)["ok"] is False

    # 2. SE(3) receipt
    s_rec = plan_se3_receipt(scenario="quadruped_gait", horizon=6, sign_seed_hex=_EXPECTED_SEED_HEX)
    assert s_rec["schema"] == "xl.mind.se3.receipt.v1"
    s_chk = verify_receipt(s_rec)
    assert s_chk["ok"] is True and s_chk["digest_ok"] is True and s_chk["signature_ok"] is True
    assert s_rec["signature"]["public_key_hex"] == expected_pub
    s_tampered = dict(s_rec)
    s_tampered["horizon"] = 7
    assert verify_receipt(s_tampered)["ok"] is False

    # 3. Conformal receipt (canonical SHA-256 + Ed25519)
    srv = mcp_mind.McpMindServer()
    resp = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "xl_mind_conformal_predict",
            "arguments": {
                "calibration_scores": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                "alpha": 0.1,
                "sign_seed_hex": _EXPECTED_SEED_HEX,
            },
        },
    })
    assert resp is not None and not resp["result"].get("isError"), resp
    c_rec = json.loads(resp["result"]["content"][0]["text"])
    assert c_rec["schema"] == "xl.mind.conformal.receipt.v1"
    assert c_rec["signature"]["public_key_hex"] == expected_pub

    def _verify_conformal(rec: dict[str, object]) -> bool:
        body = {k: v for k, v in rec.items() if k not in ("receipt_sha256", "signature")}
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest = hashlib.sha256(canon).hexdigest()
        sig = rec["signature"]
        assert isinstance(sig, dict)
        return digest == rec["receipt_sha256"] and ed25519.verify(
            bytes.fromhex(sig["public_key_hex"]),
            bytes.fromhex(digest),
            bytes.fromhex(sig["signature_hex"]),
        )

    assert _verify_conformal(c_rec) is True
    c_tampered = dict(c_rec)
    c_tampered["alpha"] = 0.25
    assert _verify_conformal(c_tampered) is False


def test_im099_spdx_mit_provenance() -> None:
    runtime_headers = sorted((REPO_ROOT / "runtime").glob("*.h"))
    assert runtime_headers
    for path in runtime_headers:
        text = path.read_text(encoding="utf-8")
        assert not _COPYLEFT_RE.search(text), f"copyleft mention in {path.relative_to(REPO_ROOT)}"
        if path.name not in _LEGACY_RUNTIME_NO_SPDX:
            assert "SPDX-License-Identifier: MIT" in text, f"missing SPDX MIT in {path.relative_to(REPO_ROOT)}"

    required_mit = [
        REPO_ROOT / "lib" / "xl.h",
        REPO_ROOT / "lib" / "tropical.xl",
        REPO_ROOT / "lib" / "symplectic.xl",
        REPO_ROOT / "tools" / "bump_version.py",
        REPO_ROOT / "tests" / "test_v29_supply_chain_gates.py",
    ]
    for path in required_mit:
        text = path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: MIT" in text, f"missing SPDX MIT in {path.relative_to(REPO_ROOT)}"
        # Avoid matching this test file's own regex literal pattern string.
        if path.name != "test_v29_supply_chain_gates.py":
            assert not _COPYLEFT_RE.search(text), f"copyleft mention in {path.relative_to(REPO_ROOT)}"


def test_in097_citation_doi_and_version_parity() -> None:
    import xlc

    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    ver_m = re.search(r"^version:\s*(\S+)\s*$", citation, re.MULTILINE)
    doi_m = re.search(r"^doi:\s*(\S+)\s*$", citation, re.MULTILINE)
    assert ver_m, "CITATION.cff missing version:"
    assert doi_m, "CITATION.cff missing doi:"

    assert ver_m.group(1) == xlc.__version__
    assert doi_m.group(1) == _EXPECTED_DOI

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["urls"]["DOI"] == f"https://doi.org/{_EXPECTED_DOI}"
    assert pyproject["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "xlc.__version__"


def test_im093_bump_version_check_and_idempotency() -> None:
    tool = REPO_ROOT / "tools" / "bump_version.py"
    assert tool.is_file()

    r_auto = subprocess.run([sys.executable, str(tool), "--check"], capture_output=True, text=True)
    assert r_auto.returncode == 0, r_auto.stdout + r_auto.stderr

    r_ver = subprocess.run([sys.executable, str(tool), "2.9.0", "--check"], capture_output=True, text=True)
    assert r_ver.returncode == 0, r_ver.stdout + r_ver.stderr

    r_bad = subprocess.run([sys.executable, str(tool), "not-a-semver", "--check"], capture_output=True, text=True)
    assert r_bad.returncode == 2

    tracked_files = [
        "xlc.py",
        "xlc_core/cli.py",
        "xlc_core/bench.py",
        "xlc_core/codegen_c.py",
        "xlc_core/mcp_mind.py",
        "lib/xl.h",
        "REPO_MANIFEST.json",
        "mcp-server.json",
        "CITATION.cff",
        "SECURITY.md",
        "editors/vscode/package.json",
        "examples/mcp/run_mcp_audit_demo.py",
        "tools/dgx_spark_bench.sh",
    ]
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = Path(td)
        for rel in tracked_files:
            dst = tmp_repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)

        r_bump1 = subprocess.run([sys.executable, str(tool), "--repo", str(tmp_repo), "3.1.4"], capture_output=True, text=True)
        assert r_bump1.returncode == 0, r_bump1.stdout + r_bump1.stderr
        assert "updated 13 file(s) to 3.1.4" in r_bump1.stdout

        r_bump2 = subprocess.run([sys.executable, str(tool), "--repo", str(tmp_repo), "3.1.4"], capture_output=True, text=True)
        assert r_bump2.returncode == 0, r_bump2.stdout + r_bump2.stderr
        assert "unchanged:" in r_bump2.stdout

        r_chk_ok = subprocess.run([sys.executable, str(tool), "--repo", str(tmp_repo), "3.1.4", "--check"], capture_output=True, text=True)
        assert r_chk_ok.returncode == 0, r_chk_ok.stdout + r_chk_ok.stderr

        r_chk_drift = subprocess.run([sys.executable, str(tool), "--repo", str(tmp_repo), "2.8.0", "--check"], capture_output=True, text=True)
        assert r_chk_drift.returncode == 1
        assert "mismatch:" in r_chk_drift.stderr


def test_im096_no_home_pycache_or_so_leaks() -> None:
    packaged_dirs = ("xlc_core", "runtime", "lib", "docs/assets", "proofs")

    # 1. No tracked __pycache__, *.pyc, or *.so files in git.
    git_res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", *packaged_dirs],
        capture_output=True,
        text=True,
    )
    assert git_res.returncode == 0, git_res.stderr
    bad_tracked = [
        line for line in git_res.stdout.splitlines()
        if "__pycache__" in line.split("/") or line.endswith((".pyc", ".so"))
    ]
    assert not bad_tracked, f"tracked cache/binary leaks: {bad_tracked}"

    # 2. No .so binaries on disk and no /home/ path leaks in packaged text files.
    binary_exts = frozenset({".wasm", ".pyc", ".pyo", ".so", ".a", ".o", ".png", ".jpg", ".gif", ".pdf"})
    so_leaks: list[str] = []
    home_leaks: list[str] = []
    for rel_dir in packaged_dirs:
        base = REPO_ROOT / rel_dir
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if "__pycache__" in p.parts or not p.is_file():
                continue
            rel = str(p.relative_to(REPO_ROOT))
            if p.suffix == ".so":
                so_leaks.append(rel)
                continue
            if p.suffix in binary_exts:
                continue
            try:
                content = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if "/home/" in content:
                home_leaks.append(rel)

    assert not so_leaks, f"unexpected .so files in packaged dirs: {so_leaks}"
    assert not home_leaks, f"/home/ path leaks in packaged dirs: {home_leaks}"


def test_in100_warning_as_error_import_canary() -> None:
    script = f"""
import importlib
import sys
sys.path.insert(0, {str(REPO_ROOT)!r})
for mod in (
    "xlc",
    "xlc_core.ed25519",
    "xlc_core.verticals",
    "xlc_core.wasm",
    "xlc_core.mcp_mind",
    "xlc_core.cli",
    "xlc_core.paths",
    "xlc_core.jit",
    "xlc_core.fmt",
    "xlc_core.facts",
    "xlc_core.csv_vertical",
    "xlc_core.codegen_c",
    "xlc_core.checker",
    "xlc_core.parser",
    "xlc_core.lexer",
    "xlc_core.bench",
    "xlc_core.mind",
):
    importlib.import_module(mod)
print("CANARY_OK")
"""
    res = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-W", "error::RuntimeWarning", "-c", script],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"warning canary failed:\n{res.stderr}"
    assert "CANARY_OK" in res.stdout
