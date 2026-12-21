#!/usr/bin/env python3
"""Clean-room OpenType 1.9 SFNT (.otf) GSUB LookupType 4 (Ligature) generator & shaper.

Compiles string -> badge token rules (zero JavaScript) into a valid OpenType SFNT binary
containing real `cmap` (format 4) and `GSUB` (ScriptList -> FeatureList `liga` -> LookupList
-> LookupType 4 LigatureSubstFormat1) tables, plus a pure-Python SFNT/GSUB parser & shaper
that executes rules directly from the binary `.otf` bytes.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import time
from typing import Iterable


def _pad4(b: bytes) -> bytes:
    rem = len(b) & 3
    return b if rem == 0 else b + (b"\x00" * (4 - rem))


def _sfnt_checksum(data: bytes) -> int:
    d = _pad4(data)
    words = struct.unpack(f">{len(d) // 4}I", d)
    return sum(words) & 0xFFFFFFFF


def _build_cmap_format4(cp_to_gid: dict[int, int]) -> bytes:
    # Build one segment per contiguous run of codepoints (plus sentinel 0xFFFF).
    cps = sorted(cp_to_gid)
    segs: list[tuple[int, int, int]] = []
    if cps:
        start = prev = cps[0]
        for cp in cps[1:]:
            if cp == prev + 1 and cp_to_gid[cp] == cp_to_gid[prev] + 1:
                prev = cp
            else:
                segs.append((start, prev, cp_to_gid[start] - start))
                start = prev = cp
        segs.append((start, prev, cp_to_gid[start] - start))
    segs.append((0xFFFF, 0xFFFF, 1))
    seg_count = len(segs)
    seg_count_x2 = seg_count * 2
    entry_sel = 0
    sr = 2
    while sr * 2 <= seg_count_x2:
        sr *= 2
        entry_sel += 1
    range_shift = seg_count_x2 - sr

    end_codes = b"".join(struct.pack(">H", e) for _, e, _ in segs)
    start_codes = b"".join(struct.pack(">H", s) for s, _, _ in segs)
    id_deltas = b"".join(struct.pack(">h", ((d + 0x8000) & 0xFFFF) - 0x8000) for _, _, d in segs)
    id_range_offs = b"\x00\x00" * seg_count
    sub = struct.pack(">HHHHHHH", 4, 16 + 8 * seg_count, 0, seg_count_x2, sr, entry_sel, range_shift)
    sub += end_codes + b"\x00\x00" + start_codes + id_deltas + id_range_offs
    # cmap header: version=0, numTables=1, (platformID=3, encodingID=1, offset=12)
    return struct.pack(">HH", 0, 1) + struct.pack(">HHI", 3, 1, 12) + sub


def _build_gsub_type4(rules: list[tuple[list[int], int]]) -> bytes:
    """Build OpenType 1.9 GSUB table with one LookupType 4 (LigatureSubstFormat1) lookup."""
    by_first: dict[int, list[tuple[list[int], int]]] = {}
    for seq, lig_gid in rules:
        if len(seq) < 2:
            raise ValueError(f"ligature rule requires >=2 glyphs, got {seq}")
        by_first.setdefault(seq[0], []).append((seq, lig_gid))
    first_gids = sorted(by_first)
    # Longest match first within each LigatureSet (standard OpenType convention).
    for g in first_gids:
        by_first[g].sort(key=lambda item: (-len(item[0]), item[0]))

    # Coverage format 1: coverageFormat=1, glyphCount, glyphArray[]
    coverage = struct.pack(">HH", 1, len(first_gids)) + b"".join(struct.pack(">H", g) for g in first_gids)

    # LigatureSet tables
    lig_sets: list[bytes] = []
    for g in first_gids:
        entries = by_first[g]
        lig_blobs: list[bytes] = []
        for seq, lig_gid in entries:
            tail = seq[1:]
            blob = struct.pack(">HH", lig_gid, len(seq)) + b"".join(struct.pack(">H", t) for t in tail)
            lig_blobs.append(blob)
        off = 2 + 2 * len(entries)
        offs = []
        for blob in lig_blobs:
            offs.append(off)
            off += len(blob)
        lset = struct.pack(">H", len(entries)) + b"".join(struct.pack(">H", o) for o in offs) + b"".join(lig_blobs)
        lig_sets.append(lset)

    # LigatureSubstFormat1: substFormat=1, coverageOffset, ligatureSetCount, ligatureSetOffsets[]
    sub_hdr_len = 6 + 2 * len(lig_sets)
    cov_off = sub_hdr_len
    cur = cov_off + len(coverage)
    lset_offs = []
    for lset in lig_sets:
        lset_offs.append(cur)
        cur += len(lset)
    subtable = (
        struct.pack(">HHH", 1, cov_off, len(lig_sets))
        + b"".join(struct.pack(">H", o) for o in lset_offs)
        + coverage
        + b"".join(lig_sets)
    )

    # Lookup table (LookupType 4, lookupFlag=0, subTableCount=1, offset=8)
    lookup = struct.pack(">HHHH", 4, 0, 1, 8) + subtable
    lookup_list = struct.pack(">HH", 1, 4) + lookup

    # FeatureList: 1 feature 'liga' -> lookupIndex 0
    feature = struct.pack(">HHH", 0, 1, 0)
    feature_list = struct.pack(">H", 1) + b"liga" + struct.pack(">H", 8) + feature

    # ScriptList: 1 script 'DFLT' -> DefaultLangSys -> featureIndex 0
    lang_sys = struct.pack(">HHHH", 0, 0xFFFF, 1, 0)
    script = struct.pack(">HH", 4, 0) + lang_sys
    script_list = struct.pack(">H", 1) + b"DFLT" + struct.pack(">H", 8) + script

    # GSUB header v1.0: major=1, minor=0, scriptListOff, featureListOff, lookupListOff
    hdr_len = 10
    sl_off = hdr_len
    fl_off = sl_off + len(script_list)
    ll_off = fl_off + len(feature_list)
    return struct.pack(">HHHHH", 1, 0, sl_off, fl_off, ll_off) + script_list + feature_list + lookup_list


def compile_rules_to_otf(rules: Iterable[tuple[str, str]]) -> tuple[bytes, dict[int, str]]:
    """Compile (pattern_str, badge_name) rules into a minimal OpenType .otf binary + gid->badge map."""
    rule_list = list(rules)
    cp_to_gid: dict[int, int] = {}
    gid = 1  # gid 0 reserved for .notdef
    for pat, _ in rule_list:
        for ch in pat:
            cp = ord(ch)
            if cp not in cp_to_gid:
                cp_to_gid[cp] = gid
                gid += 1
    badge_to_gid: dict[str, int] = {}
    gid_to_badge: dict[int, str] = {}
    for _, badge in rule_list:
        if badge not in badge_to_gid:
            badge_to_gid[badge] = gid
            gid_to_badge[gid] = badge
            gid += 1

    gsub_rules = [([cp_to_gid[ord(ch)] for ch in pat], badge_to_gid[badge]) for pat, badge in rule_list]
    cmap_bin = _build_cmap_format4(cp_to_gid)
    gsub_bin = _build_gsub_type4(gsub_rules)
    head_bin = struct.pack(
        ">IIIIHHqqhhhhHHhhh",
        0x00010000, 0x00010000, 0, 0x5F0F3CF5, 0, 1000,
        0, 0, 0, 0, 1000, 1000, 0, 8, 2, 0, 0,
    )
    maxp_bin = struct.pack(">IH", 0x00005000, gid)
    hhea_bin = struct.pack(">IhhhHhhhhhhhhhhhH", 0x00010000, 800, -200, 0, 1000, 0, 0, 1000, 1, 0, 0, 0, 0, 0, 0, 0, gid)
    hmtx_bin = struct.pack(">Hh", 500, 0) * gid
    name_bin = struct.pack(">HHH", 0, 0, 6)
    post_bin = struct.pack(">IIIhhIIIII", 0x00030000, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    cff_stub = b"\x01\x00\x04\x01\x00\x01\x01\x01"  # minimal placeholder CFF header

    tables = {
        b"CFF ": cff_stub,
        b"GSUB": gsub_bin,
        b"cmap": cmap_bin,
        b"head": head_bin,
        b"hhea": hhea_bin,
        b"hmtx": hmtx_bin,
        b"maxp": maxp_bin,
        b"name": name_bin,
        b"post": post_bin,
    }
    tags = sorted(tables)
    num_tables = len(tags)
    entry_sel = 0
    sr = 16
    while sr * 2 <= num_tables * 16:
        sr *= 2
        entry_sel += 1
    range_shift = num_tables * 16 - sr
    offset_table = struct.pack(">IHHHH", 0x4F54544F, num_tables, sr, entry_sel, range_shift)  # 'OTTO'

    cur = 12 + 16 * num_tables
    records = []
    body = bytearray()
    head_offset = 0
    for tag in tags:
        raw = tables[tag]
        if tag == b"head":
            head_offset = cur
        chk = _sfnt_checksum(raw)
        records.append(struct.pack(">4sIII", tag, chk, cur, len(raw)))
        padded = _pad4(raw)
        body.extend(padded)
        cur += len(padded)

    sfnt = bytearray(offset_table + b"".join(records) + body)
    adj = (0xB1B0AFBA - _sfnt_checksum(bytes(sfnt))) & 0xFFFFFFFF
    struct.pack_into(">I", sfnt, head_offset + 8, adj)
    return bytes(sfnt), gid_to_badge


class OtfGsubShaper:
    """Clean-room SFNT parser & GSUB LookupType 4 shaper executing directly from `.otf` bytes."""

    def __init__(self, otf_bytes: bytes, gid_to_badge: dict[int, str]) -> None:
        self.gid_to_badge = dict(gid_to_badge)
        sfnt_ver, num_tables = struct.unpack_from(">IH", otf_bytes, 0)
        if sfnt_ver != 0x4F54544F:
            raise ValueError(f"expected OTTO SFNT header, got 0x{sfnt_ver:08x}")
        dirs: dict[bytes, tuple[int, int]] = {}
        for i in range(num_tables):
            tag, _chk, off, length = struct.unpack_from(">4sIII", otf_bytes, 12 + 16 * i)
            dirs[tag] = (off, length)
        self.cp_to_gid = self._parse_cmap(otf_bytes, *dirs[b"cmap"])
        self.ligs = self._parse_gsub_type4(otf_bytes, *dirs[b"GSUB"])

    @staticmethod
    def _parse_cmap(buf: bytes, off: int, _length: int) -> dict[int, int]:
        _ver, nsub = struct.unpack_from(">HH", buf, off)
        sub_off = off + struct.unpack_from(">I", buf, off + 8)[0] if nsub else off
        fmt, _slen, _lang, segx2 = struct.unpack_from(">HHHH", buf, sub_off)
        if fmt != 4:
            raise ValueError(f"expected cmap format 4, got {fmt}")
        nseg = segx2 // 2
        p_end = sub_off + 14
        p_start = p_end + 2 * nseg + 2
        p_delta = p_start + 2 * nseg
        out: dict[int, int] = {}
        for i in range(nseg):
            end = struct.unpack_from(">H", buf, p_end + 2 * i)[0]
            start = struct.unpack_from(">H", buf, p_start + 2 * i)[0]
            delta = struct.unpack_from(">h", buf, p_delta + 2 * i)[0]
            if start == 0xFFFF and end == 0xFFFF:
                break
            for cp in range(start, end + 1):
                out[cp] = (cp + delta) & 0xFFFF
        return out

    @staticmethod
    def _parse_gsub_type4(buf: bytes, off: int, _length: int) -> dict[int, list[tuple[tuple[int, ...], int]]]:
        _maj, _min, _sl, _fl, ll_off = struct.unpack_from(">HHHHH", buf, off)
        ll = off + ll_off
        lk_count = struct.unpack_from(">H", buf, ll)[0]
        if lk_count < 1:
            return {}
        lk_off = ll + struct.unpack_from(">H", buf, ll + 2)[0]
        lk_type, _lk_flag, st_count, st_rel = struct.unpack_from(">HHHH", buf, lk_off)
        if lk_type != 4 or st_count < 1:
            return {}
        st = lk_off + st_rel
        fmt, cov_rel, lset_count = struct.unpack_from(">HHH", buf, st)
        if fmt != 1:
            return {}
        cov = st + cov_rel
        cov_fmt, gcount = struct.unpack_from(">HH", buf, cov)
        if cov_fmt != 1:
            return {}
        out: dict[int, list[tuple[tuple[int, ...], int]]] = {}
        for i in range(min(gcount, lset_count)):
            fgid = struct.unpack_from(">H", buf, cov + 4 + 2 * i)[0]
            lset = st + struct.unpack_from(">H", buf, st + 6 + 2 * i)[0]
            lig_count = struct.unpack_from(">H", buf, lset)[0]
            entries: list[tuple[tuple[int, ...], int]] = []
            for j in range(lig_count):
                lig = lset + struct.unpack_from(">H", buf, lset + 2 + 2 * j)[0]
                lig_gid, comp_count = struct.unpack_from(">HH", buf, lig)
                tail = struct.unpack_from(f">{comp_count - 1}H", buf, lig + 4)
                entries.append((tail, lig_gid))
            out[fgid] = entries
        return out

    def shape(self, text: str) -> list[int]:
        gids = [self.cp_to_gid.get(ord(ch), 0) for ch in text]
        out: list[int] = []
        i = 0
        n = len(gids)
        while i < n:
            g = gids[i]
            matched = False
            for tail, lig_gid in self.ligs.get(g, ()):
                end = i + 1 + len(tail)
                if end <= n and tuple(gids[i + 1:end]) == tail:
                    out.append(lig_gid)
                    i = end
                    matched = True
                    break
            if not matched:
                out.append(g)
                i += 1
        return out

    def classify(self, text: str) -> str | None:
        for g in self.shape(text):
            if g in self.gid_to_badge:
                return self.gid_to_badge[g]
        return None


DEFAULT_RULES = [
    ("doubleclick.net", "badge.TRACKER"),
    ("googlesyndication.com", "badge.TRACKER"),
    ("login-verify", "badge.PHISH"),
    ("paypal-secure", "badge.PHISH"),
    ("github.com", "badge.SAFE"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile clean-room GSUB LookupType 4 .otf classifier")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    otf, gid_map = compile_rules_to_otf(DEFAULT_RULES)
    pathlib.Path(args.output).write_bytes(otf)
    shaper = OtfGsubShaper(otf, gid_map)
    tests = [
        ("https://doubleclick.net/ad", "badge.TRACKER"),
        ("https://login-verify.example/", "badge.PHISH"),
        ("https://github.com/bahira/xeno-lang", "badge.SAFE"),
        ("https://example.org/", None),
    ]
    for s, want in tests:
        got = shaper.classify(s)
        assert got == want, (s, got, want)
    t0 = time.perf_counter()
    iters = 50000
    for i in range(iters):
        shaper.classify(tests[i & 3][0])
    dt = time.perf_counter() - t0
    print(f"xl_gsub_compiler: {args.output} ({len(otf)} B, {iters / dt:.0f} inputs/s, parity=4/4 PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
