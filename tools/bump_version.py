#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Idempotent release version synchronizer and parity checker for xeno-lang.

Usage:
    python3 tools/bump_version.py <X.Y.Z>           # update all 13 tracked files
    python3 tools/bump_version.py <X.Y.Z> --check   # verify all 13 match <X.Y.Z>
    python3 tools/bump_version.py --check           # verify all 13 match xlc.__version__
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_XLC_VERSION_RE = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)


@dataclass(frozen=True)
class _Rule:
    rel_path: str
    pattern: re.Pattern[str]
    template: str
    min_matches: int = 1
    max_matches: int | None = 1


def _build_rules(major: str, minor: str, patch: str) -> list[_Rule]:
    ver = f"{major}.{minor}.{patch}"
    series = f"{major}.{minor}.x"
    return [
        _Rule(
            "xlc.py",
            re.compile(r'^(__version__\s*=\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "xlc_core/cli.py",
            re.compile(r'^(VERSION\s*=\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "xlc_core/bench.py",
            re.compile(r'^(_COMPILER_VERSION\s*=\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "xlc_core/codegen_c.py",
            re.compile(r'(compiler_version:\s*str\s*=\s*")[^"]+(")'),
            rf"\g<1>{ver}\g<2>",
            min_matches=3,
            max_matches=None,
        ),
        _Rule(
            "xlc_core/mcp_mind.py",
            re.compile(r'^(SERVER_VERSION\s*=\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "lib/xl.h",
            re.compile(r"^(#define\s+XL_VERSION_MAJOR\s+)\d+", re.MULTILINE),
            rf"\g<1>{major}",
        ),
        _Rule(
            "lib/xl.h",
            re.compile(r"^(#define\s+XL_VERSION_MINOR\s+)\d+", re.MULTILINE),
            rf"\g<1>{minor}",
        ),
        _Rule(
            "lib/xl.h",
            re.compile(r"^(#define\s+XL_VERSION_PATCH\s+)\d+", re.MULTILINE),
            rf"\g<1>{patch}",
        ),
        _Rule(
            "lib/xl.h",
            re.compile(r'^(#define\s+XL_VERSION_STRING\s+")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "REPO_MANIFEST.json",
            re.compile(r'^(\s*"version"\s*:\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "mcp-server.json",
            re.compile(r'^(\s*"version"\s*:\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "CITATION.cff",
            re.compile(r"^(version:\s*)\S+", re.MULTILINE),
            rf"\g<1>{ver}",
        ),
        _Rule(
            "SECURITY.md",
            re.compile(r"^(\|\s*)\d+\.\d+\.x(\s*\|\s*yes\s*\|)", re.MULTILINE),
            rf"\g<1>{series}\g<2>",
        ),
        _Rule(
            "SECURITY.md",
            re.compile(
                r"(latest\s+)\d+\.\d+\.x(\s+release\s+\(`)\d+\.\d+\.\d+(`)"
            ),
            rf"\g<1>{series}\g<2>{ver}\g<3>",
        ),
        _Rule(
            "editors/vscode/package.json",
            re.compile(r'^(\s*"version"\s*:\s*")[^"]+(")', re.MULTILINE),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "examples/mcp/run_mcp_audit_demo.py",
            re.compile(
                r'("clientInfo"\s*:\s*\{\s*"name"\s*:\s*"xl-mind-audit-demo"\s*,\s*"version"\s*:\s*")[^"]+(")'
            ),
            rf"\g<1>{ver}\g<2>",
        ),
        _Rule(
            "tools/dgx_spark_bench.sh",
            re.compile(r"(xeno-lang\s+\(XL\s+v)\d+\.\d+\.\d+(\))"),
            rf"\g<1>{ver}\g<2>",
        ),
    ]


def _read_xlc_version(repo_root: Path) -> str:
    xlc_path = repo_root / "xlc.py"
    if not xlc_path.is_file():
        raise ValueError(f"missing {xlc_path}")
    text = xlc_path.read_text(encoding="utf-8")
    m = _XLC_VERSION_RE.search(text)
    if not m:
        raise ValueError(f"could not find __version__ in {xlc_path}")
    return m.group(1)


def sync_versions(repo_root: Path, version: str, *, check_only: bool) -> int:
    m = _SEMVER_RE.match(version)
    if not m:
        print(f"error: invalid version {version!r} (expected X.Y.Z)", file=sys.stderr)
        return 2
    major, minor, patch = m.groups()
    rules = _build_rules(major, minor, patch)

    by_file: dict[str, list[_Rule]] = {}
    for rule in rules:
        by_file.setdefault(rule.rel_path, []).append(rule)

    errors: list[str] = []
    drifted: list[str] = []
    updated: list[str] = []

    for rel_path, file_rules in by_file.items():
        path = repo_root / rel_path
        if not path.is_file():
            errors.append(f"{rel_path}: file not found")
            continue
        original = path.read_text(encoding="utf-8")
        current = original
        file_ok = True
        for rule in file_rules:
            new_text, count = rule.pattern.subn(rule.template, current)
            if count < rule.min_matches or (
                rule.max_matches is not None and count > rule.max_matches
            ):
                errors.append(
                    f"{rel_path}: pattern {rule.pattern.pattern!r} matched {count} time(s) "
                    f"(expected {rule.min_matches}..{rule.max_matches or 'inf'})"
                )
                file_ok = False
                break
            current = new_text
        if not file_ok:
            continue
        if current != original:
            if check_only:
                drifted.append(rel_path)
            else:
                path.write_text(current, encoding="utf-8")
                updated.append(rel_path)

    for err in errors:
        print(f"error: {err}", file=sys.stderr)

    if check_only:
        for rel in drifted:
            print(f"mismatch: {rel} does not match {version}", file=sys.stderr)
        if errors or drifted:
            return 1
        print(f"ok: all {len(by_file)} files match version {version}")
        return 0

    if errors:
        return 1
    if updated:
        print(f"updated {len(updated)} file(s) to {version}: {', '.join(updated)}")
    else:
        print(f"unchanged: all {len(by_file)} files already at {version}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync or check xeno-lang release version strings across all tracked files."
    )
    parser.add_argument(
        "version",
        nargs="?",
        help="Target semantic version X.Y.Z (optional with --check; defaults to xlc.__version__)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check parity only without modifying files; exit 0 iff all files match.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of tools/).",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo.resolve()
    version = args.version
    if version is None:
        if not args.check:
            parser.error("version X.Y.Z is required unless --check is passed")
        try:
            version = _read_xlc_version(repo_root)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    return sync_versions(repo_root, version, check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
