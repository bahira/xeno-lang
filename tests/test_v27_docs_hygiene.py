# SPDX-License-Identifier: MIT
"""Documentation hygiene, citation/security version parity, and docs/site.py checks."""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc


def _load_site_module():
    spec = importlib.util.spec_from_file_location("xl_docs_site", ROOT / "docs" / "site.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_citation_cff_matches_xlc_version() -> None:
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_ver = re.search(r"^version:\s*(\S+)\s*$", text, re.M)
    assert m_ver, "missing version: field in CITATION.cff"
    assert m_ver.group(1) == xlc.__version__, (
        f"CITATION.cff version {m_ver.group(1)!r} != xlc.__version__ {xlc.__version__!r}"
    )
    assert re.search(r"^date-released:\s*\d{4}-\d{2}-\d{2}\s*$", text, re.M)
    for token in ("C99", "AVX-512", "AVX2", "WASM32", "CUDA", "WGSL", "Lean 4", "QUBO", "SE(3)", "xl-mind-mcp"):
        assert token in text, f"CITATION.cff missing keyword/topic {token!r}"


def test_security_md_matches_current_series_and_trust_boundaries() -> None:
    parts = xlc.__version__.split(".")
    assert len(parts) >= 2, f"unexpected xlc.__version__: {xlc.__version__!r}"
    supported_series = f"{parts[0]}.{parts[1]}.x"
    text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert supported_series in text, f"SECURITY.md does not list {supported_series!r}"
    assert xlc.__version__ in text, f"SECURITY.md does not list {xlc.__version__!r}"
    assert "1.4.2" not in text, "stale 1.4.2 reference left in SECURITY.md"
    assert "1.4.x" not in text, "stale 1.4.x reference left in SECURITY.md"
    for token in ("xl-mind-mcp", "WASM", "Ed25519"):
        assert token in text, f"SECURITY.md missing trust boundary section for {token!r}"


def test_docs_site_pages_and_seo_outputs(monkeypatch, tmp_path: pathlib.Path) -> None:
    site = _load_site_module()
    page_sources = {src: title for src, title in site.PAGES}
    assert "MCP.md" in page_sources
    assert page_sources["MCP.md"] == "MCP Server (xl-mind-mcp)"
    assert "XENO_MIND.md" in page_sources
    assert page_sources["XENO_MIND.md"] == "XENO-MIND v3"
    assert page_sources.get("CLI.md") == "CLI reference"

    base = "https://bahira.github.io/xeno-lang/"
    sample_xml = site.build_sitemap(["index.html", "MCP.html", "XENO_MIND.html"])
    root_el = ET.fromstring(sample_xml)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [el.text for el in root_el.findall("sm:url/sm:loc", ns)]
    assert locs == [base + "index.html", base + "MCP.html", base + "XENO_MIND.html"]

    robots_txt = site.build_robots()
    assert "User-agent: *" in robots_txt
    assert f"Sitemap: {base}sitemap.xml" in robots_txt

    if importlib.util.find_spec("markdown") is not None:
        default_out = ROOT / "docs" / "_site"
        existed_before = default_out.exists()

        out_dir = tmp_path / "_site"
        monkeypatch.setattr(site, "OUT", out_dir)
        site.main()

        assert default_out.exists() == existed_before, "docs/site.py wrote to docs/_site instead of monkeypatched OUT"
        assert (out_dir / "index.html").is_file()
        assert (out_dir / "MCP.html").is_file()
        assert (out_dir / "XENO_MIND.html").is_file()
        assert (out_dir / "dashboard.svg").is_file()

        sitemap_path = out_dir / "sitemap.xml"
        assert sitemap_path.is_file()
        rendered_el = ET.fromstring(sitemap_path.read_text(encoding="utf-8"))
        rendered_locs = [el.text for el in rendered_el.findall("sm:url/sm:loc", ns)]
        assert rendered_locs, "sitemap.xml contains no <loc> entries"
        assert all(loc and loc.startswith(base) for loc in rendered_locs), f"non-canonical sitemap URL(s): {rendered_locs}"
        for req in ("index.html", "MCP.html", "XENO_MIND.html"):
            assert base + req in rendered_locs, f"missing {base + req} in sitemap.xml"

        robots = (out_dir / "robots.txt").read_text(encoding="utf-8")
        assert "User-agent: *" in robots
        assert f"Sitemap: {base}sitemap.xml" in robots


def test_docs_content_hygiene() -> None:
    inf = (ROOT / "docs" / "INFERENCE.md").read_text(encoding="utf-8")
    assert "does not yet load Hugging Face checkpoints" not in inf
    for token in ("Qwen2.5-0.5B-Instruct", "341.8", "373.9", "275.0", "282.6", "53.48", "-60.8%", "0.999605"):
        assert token in inf, f"docs/INFERENCE.md missing {token!r}"

    cli = (ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
    for token in ("xlc init", "xlc doctor", "--json", "--target cpp", ".d.ts", "xl-mind", "--receipt", "--sign-seed-hex", "xl-mind-mcp"):
        assert token in cli, f"docs/CLI.md missing {token!r}"

    for doc_name in ("MCP.md", "API.md", "XENO_MIND.md"):
        doc = (ROOT / "docs" / doc_name).read_text(encoding="utf-8")
        for token in (
            "xl_mind_check_xl",
            "xl-mind://lean-proofs",
            "se3_motion_audit",
            "max_per_sector",
            "xl_tans11_",
            "xl.mind.se3.receipt.v1",
        ):
            assert token in doc, f"docs/{doc_name} missing {token!r}"
