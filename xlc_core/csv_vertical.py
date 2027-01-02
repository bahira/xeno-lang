# SPDX-License-Identifier: MIT
"""CSV loader and optimization entrypoint for XENO-MIND combinatorial verticals.

Uses only the Python 3.10+ standard library plus `xlc_core.verticals`.
Zero third-party dependencies.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

from xlc_core.verticals import optimize_vertical

__all__ = [
    "load_csv_vertical",
    "optimize_csv_vertical",
]

_DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "portfolio": {
        "items_key": "assets",
        "value_col": "expected_return",
        "required": frozenset({"id", "expected_return"}),
        "optional": frozenset({"sector", "risk_diag", "conflicts", "max_per_sector"}),
    },
    "placement": {
        "items_key": "jobs",
        "value_col": "priority",
        "required": frozenset({"id", "priority"}),
        "optional": frozenset({"anti_affinity"}),
    },
    "scheduling": {
        "items_key": "shifts",
        "value_col": "coverage_score",
        "required": frozenset({"id", "coverage_score"}),
        "optional": frozenset({"conflicts", "fatigue"}),
    },
}


def _read_csv_text(path_or_text: str | Path) -> str:
    if isinstance(path_or_text, Path):
        return path_or_text.read_text(encoding="utf-8-sig")
    if isinstance(path_or_text, str):
        if (
            "\n" not in path_or_text
            and "\r" not in path_or_text
            and "\x00" not in path_or_text
            and len(path_or_text) < 1024
        ):
            try:
                candidate = Path(path_or_text)
                if candidate.is_file():
                    return candidate.read_text(encoding="utf-8-sig")
            except OSError:
                pass
        return path_or_text
    raise ValueError("path_or_text must be a pathlib.Path or str")


def _parse_finite_float(raw: str, field_name: str, row_num: int) -> float:
    text = raw.strip()
    if not text:
        raise ValueError(f"Row {row_num}: {field_name} cannot be empty")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: invalid float for {field_name}: {text!r}"
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"Row {row_num}: {field_name} must be finite, got {text!r}")
    return val


def _split_tokens(raw: str) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(";") if tok.strip()]


def _dedup_undirected_pairs(
    raw_pairs: list[tuple[int, str, str, str]],
    ids: list[str],
    id_to_idx: dict[str, int],
    field_name: str,
) -> list[tuple[str, str]]:
    seen: set[tuple[int, int]] = set()
    for row_num, src_id, dst_id, _ in raw_pairs:
        if dst_id not in id_to_idx:
            raise ValueError(
                f"Row {row_num}: unknown {field_name} id {dst_id!r} referenced by {src_id!r}"
            )
        u = id_to_idx[src_id]
        v = id_to_idx[dst_id]
        if u == v:
            raise ValueError(
                f"Row {row_num}: self-loop in {field_name} for id {src_id!r}"
            )
        seen.add((u, v) if u < v else (v, u))
    return [(ids[u], ids[v]) for u, v in sorted(seen)]


def _dedup_fatigue_pairs(
    raw_tokens: list[tuple[int, str, str]],
    ids: list[str],
    id_to_idx: dict[str, int],
) -> list[tuple[str, str, float]]:
    edges: dict[tuple[int, int], float] = {}
    for row_num, src_id, token in raw_tokens:
        if token in id_to_idx:
            dst_id = token
            weight = 1.0
        elif ":" in token:
            dst_part, weight_part = token.rsplit(":", 1)
            dst_id = dst_part.strip()
            if dst_id not in id_to_idx:
                raise ValueError(
                    f"Row {row_num}: unknown fatigue id {dst_id!r} referenced by {src_id!r}"
                )
            weight = _parse_finite_float(weight_part, f"fatigue[{src_id}->{dst_id}]", row_num)
        else:
            raise ValueError(
                f"Row {row_num}: unknown fatigue id {token!r} referenced by {src_id!r}"
            )
        u = id_to_idx[src_id]
        v = id_to_idx[dst_id]
        if u == v:
            raise ValueError(
                f"Row {row_num}: self-loop in fatigue for id {src_id!r}"
            )
        key = (u, v) if u < v else (v, u)
        if key in edges:
            if not math.isclose(edges[key], weight, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(
                    f"Row {row_num}: conflicting symmetric fatigue weight for "
                    f"({ids[key[0]]!r}, {ids[key[1]]!r}): {edges[key]} vs {weight}"
                )
            continue
        edges[key] = weight
    return [(ids[u], ids[v], edges[(u, v)]) for u, v in sorted(edges)]


def _parse_positive_int(raw: str, field_name: str, row_num: int) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(f"Row {row_num}: {field_name} cannot be empty")
    try:
        val = int(text, 10)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: invalid integer for {field_name}: {text!r}"
        ) from exc
    if val < 1:
        raise ValueError(f"Row {row_num}: {field_name} must be >= 1, got {val}")
    return val


def _parse_edge_list_csv(
    edge_list_csv: str | Path,
    domain: str,
    id_to_idx: dict[str, int],
) -> tuple[list[tuple[int, str, str, str]], list[tuple[int, str, str]]]:
    """Parse a sparse `u,v[,weight]` edge-list CSV into raw conflict/fatigue records."""
    text = _read_csv_text(edge_list_csv)
    if text.startswith("\ufeff"):
        text = text[1:]

    reader = csv.reader(io.StringIO(text, newline=""))
    header: list[str] | None = None
    header_row_num = 0
    edge_conflicts: list[tuple[int, str, str, str]] = []
    edge_fatigue: list[tuple[int, str, str]] = []
    col_idx: dict[str, int] = {}
    conflict_field = "anti_affinity" if domain == "placement" else "conflicts"

    for row_num, raw_row in enumerate(reader, start=1):
        if not raw_row or all(not cell.strip() for cell in raw_row):
            continue
        if header is None:
            cleaned = [cell.strip() for cell in raw_row]
            if any(not col for col in cleaned):
                raise ValueError(f"edge_list_csv row {row_num}: empty column name in CSV header")
            if len(set(cleaned)) != len(cleaned):
                seen_cols: set[str] = set()
                dups: list[str] = []
                for col in cleaned:
                    if col in seen_cols:
                        dups.append(col)
                    seen_cols.add(col)
                raise ValueError(
                    f"edge_list_csv row {row_num}: duplicate CSV header columns: {dups}"
                )
            missing = sorted(frozenset({"u", "v"}) - set(cleaned))
            if missing:
                raise ValueError(
                    f"edge_list_csv missing required columns: {missing}"
                )
            header = cleaned
            header_row_num = row_num
            col_idx = {name: i for i, name in enumerate(header)}
            continue

        if len(raw_row) > len(header):
            raise ValueError(
                f"edge_list_csv row {row_num}: expected at most {len(header)} columns "
                f"(header at row {header_row_num}), got {len(raw_row)}"
            )

        def _ecell(col: str) -> str:
            idx = col_idx.get(col)
            if idx is None or idx >= len(raw_row):
                return ""
            return raw_row[idx].strip()

        u_id = _ecell("u")
        v_id = _ecell("v")
        if not u_id or not v_id:
            raise ValueError(f"edge_list_csv row {row_num}: u and v cannot be empty")
        if u_id not in id_to_idx:
            raise ValueError(f"edge_list_csv row {row_num}: unknown u id {u_id!r}")
        if v_id not in id_to_idx:
            raise ValueError(f"edge_list_csv row {row_num}: unknown v id {v_id!r}")
        if u_id == v_id:
            raise ValueError(f"edge_list_csv row {row_num}: self-loop for id {u_id!r}")

        w_raw = _ecell("weight")
        if w_raw:
            weight = _parse_finite_float(w_raw, f"edge_list_csv.weight[{u_id},{v_id}]", row_num)
            if domain == "scheduling":
                edge_fatigue.append((row_num, u_id, f"{v_id}:{weight!r}"))
            else:
                edge_conflicts.append((row_num, u_id, v_id, conflict_field))
        else:
            edge_conflicts.append((row_num, u_id, v_id, conflict_field))

    if header is None:
        raise ValueError("edge_list_csv input is empty (missing header row)")

    return edge_conflicts, edge_fatigue


def load_csv_vertical(
    domain: str,
    path_or_text: str | Path,
    *,
    target_k: int | None = None,
    max_per_sector: int | None = None,
    risk_weight: float = 1.0,
    fatigue_weight: float = 1.0,
    edge_list_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Load a CSV file or CSV text into a payload dict for `optimize_vertical`."""
    if not isinstance(domain, str) or domain not in _DOMAIN_SPECS:
        raise ValueError(
            f"Unsupported vertical domain {domain!r}; expected one of {sorted(_DOMAIN_SPECS)}"
        )
    if domain != "portfolio" and max_per_sector is not None:
        raise ValueError("max_per_sector is only supported for domain='portfolio'")

    spec = _DOMAIN_SPECS[domain]
    value_col: str = spec["value_col"]
    required: frozenset[str] = spec["required"]
    text = _read_csv_text(path_or_text)
    if text.startswith("\ufeff"):
        text = text[1:]

    reader = csv.reader(io.StringIO(text, newline=""))
    header: list[str] | None = None
    header_row_num = 0
    rows_with_num: list[tuple[int, list[str]]] = []

    for row_num, raw_row in enumerate(reader, start=1):
        if not raw_row or all(not cell.strip() for cell in raw_row):
            continue
        if header is None:
            cleaned = [cell.strip() for cell in raw_row]
            if any(not col for col in cleaned):
                raise ValueError(f"Row {row_num}: empty column name in CSV header")
            if len(set(cleaned)) != len(cleaned):
                seen_cols: set[str] = set()
                dups: list[str] = []
                for col in cleaned:
                    if col in seen_cols:
                        dups.append(col)
                    seen_cols.add(col)
                raise ValueError(f"Row {row_num}: duplicate CSV header columns: {dups}")
            missing = sorted(required - set(cleaned))
            if missing:
                raise ValueError(
                    f"Missing required CSV columns for {domain!r}: {missing}"
                )
            header = cleaned
            header_row_num = row_num
        else:
            if len(raw_row) > len(header):
                raise ValueError(
                    f"Row {row_num}: expected at most {len(header)} columns "
                    f"(header at row {header_row_num}), got {len(raw_row)}"
                )
            rows_with_num.append((row_num, raw_row))

    if header is None:
        raise ValueError("CSV input is empty (missing header row)")
    if not rows_with_num:
        raise ValueError("CSV input contains no data rows")

    col_idx = {name: i for i, name in enumerate(header)}
    if domain != "portfolio" and "max_per_sector" in col_idx:
        raise ValueError("max_per_sector is only supported for domain='portfolio'")

    def _cell(row: list[str], col: str) -> str:
        idx = col_idx.get(col)
        if idx is None or idx >= len(row):
            return ""
        return row[idx].strip()

    items: list[dict[str, Any]] = []
    ids: list[str] = []
    id_to_idx: dict[str, int] = {}
    risk_diag: list[float] = []
    raw_conflicts: list[tuple[int, str, str, str]] = []
    raw_fatigue: list[tuple[int, str, str]] = []
    csv_max_per_sector: int | None = None

    for row_num, raw_row in rows_with_num:
        item_id = _cell(raw_row, "id")
        if not item_id:
            raise ValueError(f"Row {row_num}: id cannot be empty")
        if item_id in id_to_idx:
            raise ValueError(f"Row {row_num}: duplicate id {item_id!r}")
        val = _parse_finite_float(_cell(raw_row, value_col), value_col, row_num)

        item: dict[str, Any] = {"id": item_id, value_col: val}
        id_to_idx[item_id] = len(ids)
        ids.append(item_id)

        if domain == "portfolio":
            sector = _cell(raw_row, "sector")
            if sector:
                item["sector"] = sector
            rd_raw = _cell(raw_row, "risk_diag")
            risk_diag.append(
                _parse_finite_float(rd_raw, "risk_diag", row_num) if rd_raw else 0.0
            )
            mps_raw = _cell(raw_row, "max_per_sector")
            if mps_raw:
                mps_val = _parse_positive_int(mps_raw, "max_per_sector", row_num)
                if csv_max_per_sector is None:
                    csv_max_per_sector = mps_val
                elif csv_max_per_sector != mps_val:
                    raise ValueError(
                        f"Row {row_num}: conflicting max_per_sector value {mps_val} "
                        f"(expected {csv_max_per_sector})"
                    )
            for tok in _split_tokens(_cell(raw_row, "conflicts")):
                raw_conflicts.append((row_num, item_id, tok, "conflicts"))
        elif domain == "placement":
            for tok in _split_tokens(_cell(raw_row, "anti_affinity")):
                raw_conflicts.append((row_num, item_id, tok, "anti_affinity"))
        else:
            for tok in _split_tokens(_cell(raw_row, "conflicts")):
                raw_conflicts.append((row_num, item_id, tok, "conflicts"))
            for tok in _split_tokens(_cell(raw_row, "fatigue")):
                raw_fatigue.append((row_num, item_id, tok))

        items.append(item)

    if edge_list_csv is not None:
        edge_conflicts, edge_fatigue = _parse_edge_list_csv(edge_list_csv, domain, id_to_idx)
        raw_conflicts.extend(edge_conflicts)
        raw_fatigue.extend(edge_fatigue)

    n = len(ids)
    if domain == "portfolio":
        if max_per_sector is not None:
            if (
                isinstance(max_per_sector, bool)
                or not isinstance(max_per_sector, int)
                or max_per_sector < 1
            ):
                raise ValueError(f"max_per_sector must be an integer >= 1, got {max_per_sector!r}")
            if csv_max_per_sector is not None and csv_max_per_sector != max_per_sector:
                raise ValueError(
                    f"conflicting max_per_sector: caller passed {max_per_sector}, "
                    f"CSV specifies {csv_max_per_sector}"
                )
            eff_max_per_sector: int | None = max_per_sector
        else:
            eff_max_per_sector = csv_max_per_sector

        risk_matrix = [
            [risk_diag[i] if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]
        conflict_pairs = _dedup_undirected_pairs(raw_conflicts, ids, id_to_idx, "conflicts")
        return {
            "assets": items,
            "target_k": target_k,
            "risk_matrix": risk_matrix,
            "conflict_pairs": conflict_pairs,
            "max_per_sector": eff_max_per_sector,
            "risk_weight": risk_weight,
        }

    if domain == "placement":
        anti_affinity_pairs = _dedup_undirected_pairs(
            raw_conflicts, ids, id_to_idx, "anti_affinity"
        )
        return {
            "jobs": items,
            "target_k": target_k,
            "anti_affinity_pairs": anti_affinity_pairs,
        }

    conflict_pairs = _dedup_undirected_pairs(raw_conflicts, ids, id_to_idx, "conflicts")
    fatigue_pairs = _dedup_fatigue_pairs(raw_fatigue, ids, id_to_idx)
    return {
        "shifts": items,
        "target_k": target_k,
        "conflict_pairs": conflict_pairs,
        "fatigue_pairs": fatigue_pairs,
        "fatigue_weight": fatigue_weight,
    }


def optimize_csv_vertical(
    domain: str,
    path_or_text: str | Path,
    *,
    target_k: int | None = None,
    max_per_sector: int | None = None,
    risk_weight: float = 1.0,
    fatigue_weight: float = 1.0,
    edge_list_csv: str | Path | None = None,
    penalty: float | None = None,
    max_nodes: int = 50_000_000,
    decomp: bool | None = None,
    block_size: int = 20,
    max_sweeps: int = 6,
    sign_seed_hex: str | None = None,
) -> dict[str, Any]:
    """Load CSV data for a vertical domain and solve it with an audit receipt."""
    payload = load_csv_vertical(
        domain,
        path_or_text,
        target_k=target_k,
        max_per_sector=max_per_sector,
        risk_weight=risk_weight,
        fatigue_weight=fatigue_weight,
        edge_list_csv=edge_list_csv,
    )
    return optimize_vertical(
        domain,
        payload,
        penalty=penalty,
        max_nodes=max_nodes,
        decomp=decomp,
        block_size=block_size,
        max_sweeps=max_sweeps,
        sign_seed_hex=sign_seed_hex,
    )
