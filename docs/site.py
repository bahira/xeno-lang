#!/usr/bin/env python3
"""Builds the static documentation site.

    python docs/site.py      ->  docs/_site/index.html (+ one page per doc)

No new dependency: the `markdown` package (already used by the tooling) renders
the existing docs/*.md files into a small dark-themed site.
"""
from __future__ import annotations

import html
import pathlib
import shutil

DOCS = pathlib.Path(__file__).resolve().parent
OUT = DOCS / "_site"

SITE_URL = "https://bahira.github.io/xeno-lang/"

# (source file, nav title)
PAGES = [
    ("LANGUAGE.md", "Language reference"),
    ("CLI.md", "CLI reference"),
    ("API.md", "Library & runtime API"),
    ("LSP.md", "Editor support (LSP)"),
    ("MCP.md", "MCP Server (xl-mind-mcp)"),
    ("XENO_MIND.md", "XENO-MIND v3"),
    ("VERIFIED.md", "Verified results"),
    ("INFERENCE.md", "Tiny GPT inference"),
    ("HF_TINY1M.md", "Hugging Face tiny1m"),
    ("DESIGN.md", "Design"),
    ("PLAN.md", "Plan"),
    ("PLATO_XL.md", "Plato's Key in XL"),
    ("RESULTS_50.md", "Benchmark results"),
    ("CODEX_AUDIT.md", "Codex audit"),
    ("FASTSLOT_PASS.md", "Fastslot pass"),
    ("RELEASE_v1.0.md", "Release notes v1.0"),
    ("RELEASE_v0.1.md", "Release notes v0.1"),
    ("PERSISTENT_MODE_AND_XVM_MAP.md", "Persistent Mode & XVM Map"),
    ("CI.md", "CI & Verification"),
]

STYLE = """
body { margin: 0; background: #0d1117; color: #c9d1d9;
  font: 16px/1.65 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
nav { position: fixed; top: 0; left: 0; bottom: 0; width: 260px; padding: 24px 18px;
  box-sizing: border-box; background: #161b22; border-right: 1px solid #30363d;
  overflow-y: auto; }
nav h1 { font-size: 18px; color: #e6edf3; margin: 0 0 14px; }
nav a { display: block; padding: 5px 8px; border-radius: 6px; color: #8b949e;
  text-decoration: none; }
nav a:hover { background: #21262d; color: #e6edf3; }
nav a.active { background: #388bfd22; color: #58a6ff; }
main { margin-left: 260px; padding: 40px 56px; max-width: 900px; }
h1, h2, h3 { color: #e6edf3; line-height: 1.25; }
h1 { border-bottom: 1px solid #30363d; padding-bottom: 10px; }
a { color: #58a6ff; }
code { background: #161b22; border: 1px solid #30363d; border-radius: 5px;
  padding: 1px 5px; font: 13px Consolas, monospace; }
pre { background: #161b22; border: 1px solid #30363d; border-radius: 8px;
  padding: 14px 16px; overflow-x: auto; }
pre code { border: 0; padding: 0; }
table { border-collapse: collapse; margin: 14px 0; }
th, td { border: 1px solid #30363d; padding: 6px 12px; }
th { background: #161b22; color: #e6edf3; }
blockquote { border-left: 3px solid #30363d; margin: 0; padding-left: 16px;
  color: #8b949e; }
img { max-width: 100%; }
"""


def page(title: str, body: str, current: str) -> str:
    links = []
    for p, t in [("index.md", "Overview")] + PAGES:
        href = html.escape(p[:-3] + ".html")
        cls = ' class="active"' if p == current else ""
        links.append(f'<a href="{href}"{cls}>{html.escape(t)}</a>')
    links = "\n".join(links)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} - XL</title><style>{STYLE}</style></head>
<body><nav><h1>XL docs</h1>{links}</nav>
<main>{body}</main></body></html>
"""


def build_sitemap(filenames: list[str], base_url: str = SITE_URL) -> str:
    base = base_url if base_url.endswith("/") else base_url + "/"
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ]
    for name in filenames:
        loc = html.escape(base + name.lstrip("/"))
        lines.append(f"  <url><loc>{loc}</loc></url>")
    lines.append("</urlset>")
    return "\n".join(lines) + "\n"


def build_robots(base_url: str = SITE_URL) -> str:
    base = base_url if base_url.endswith("/") else base_url + "/"
    return f"User-agent: *\nAllow: /\nSitemap: {base}sitemap.xml\n"


def main() -> None:
    import markdown

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    md = markdown.Markdown(extensions=["fenced_code", "tables", "toc"])
    readme = (DOCS.parent / "README.md").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(page("Overview", md.convert(readme), "index.md"),
                                   encoding="utf-8")
    rendered_files = ["index.html"]
    for src, title in PAGES:
        path = DOCS / src
        if not path.exists():
            continue
        md.reset()
        body = md.convert(path.read_text(encoding="utf-8"))
        out_name = src[:-3] + ".html"
        (OUT / out_name).write_text(page(title, body, src), encoding="utf-8")
        rendered_files.append(out_name)
    shutil.copy(DOCS / "dashboard.svg", OUT / "dashboard.svg")
    (OUT / "sitemap.xml").write_text(build_sitemap(rendered_files), encoding="utf-8")
    (OUT / "robots.txt").write_text(build_robots(), encoding="utf-8")
    print(f"docs site -> {OUT} ({len(rendered_files)} pages)")


if __name__ == "__main__":
    main()
