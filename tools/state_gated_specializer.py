#!/usr/bin/env python3
"""Cleanroom state-gated Model Specializer governance (arXiv:2612.25603v2).

Compiles ``tests/specializer_gates.xl`` via ``xlc.py`` into a temp cache
directory outside the repo (never writes ``.c`` or ``.so`` into the repo) and
wires the 4 exported XL kernels into:

  - ``StateGatedPipeline``: hard disk-artifact + SHA-256 + row-count gating
    across ``INTAKE_EDA -> SPLIT -> BASELINE -> OPTIMIZE -> SAFE_LAND``.
  - ``EvidenceGroundingAuditor``: decoupled hard-veto verifier checking every
    claimed metric against raw sandbox JSON/receipt files (verifying
    ``receipt_sha256`` when present and ``row_count == expected_rows``).
  - ``BaselineRetentionGate``: enforces ``M_base`` on frozen test before
    optimization and retains baseline whenever ``M_opt < M_base``.
  - ``AdversarialPersonaHarness``: 3 stress-test personas (``Novice``,
    ``Skeptical``, ``Confused``) asserting 100% blocking of invalid shortcuts.

Pure Python stdlib + ctypes + ``xlc.py`` (zero third-party deps).
"""
from __future__ import annotations

import ctypes
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if (REPO_ROOT / "xlc.py").is_file() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import xlc  # noqa: E402

RUNTIME_DIR = REPO_ROOT / "runtime"
XL_SOURCE = xlc.find_lib_dir() / "specializer_gates.xl"
XLC_PATH = REPO_ROOT / "xlc.py"

STAGES: Tuple[str, ...] = (
    "INTAKE_EDA",
    "SPLIT",
    "BASELINE",
    "OPTIMIZE",
    "SAFE_LAND",
)

METRIC_NAMES: Dict[int, str] = {
    0: "macro_f1",
    1: "mae",
    2: "rubric_and_overlap",
    3: "accuracy",
}

STRATEGY_NAMES: Dict[int, str] = {
    0: "APO",
    1: "SFT",
    2: "LINEAR_BASELINE",
}

DEFAULT_STAGE_ARTIFACTS: Dict[str, Tuple[str, ...]] = {
    "INTAKE_EDA": ("intake_report.json",),
    "SPLIT": ("train.jsonl", "val.jsonl", "test.jsonl", "split_manifest.json"),
    "BASELINE": ("baseline_receipt.json",),
    "OPTIMIZE": ("optimize_receipt.json",),
    "SAFE_LAND": ("landing_manifest.json",),
}


class StateGateError(ValueError):
    """Raised when a stage precondition or governance gate refuses execution."""

    def __init__(self, issues: Sequence[str], stage: Optional[str] = None) -> None:
        self.stage = stage
        self.issues: Tuple[str, ...] = tuple(str(x) for x in issues)
        prefix = f"StateGateError[{stage}]" if stage else "StateGateError"
        bullet_list = "; ".join(self.issues) if self.issues else "unspecified gate failure"
        super().__init__(f"{prefix} ({len(self.issues)} issue(s)): {bullet_list}")


@dataclass(frozen=True)
class ArtifactSpec:
    """Disk-backed precondition artifact for a pipeline stage."""

    stage: str
    name: str
    path: Path
    expected_sha256: Optional[str] = None
    expected_rows: Optional[int] = None


def _canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest matching xeno-audit-cli receipts."""
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def sign_receipt(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of ``report`` signed with ``receipt_sha256``."""
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    out = dict(body)
    out["receipt_sha256"] = canonical_sha256(body)
    return out


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in value)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _count_rows_in_file(path: Path) -> Tuple[Optional[int], Optional[str]]:
    """Return ``(row_count, error)`` for JSON, JSONL, or CSV files."""
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"cannot read {path.name}: {exc}"

    if suffix == ".jsonl":
        count = sum(1 for line in text.splitlines() if line.strip())
        return count, None

    if suffix == ".csv":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return 0, None
        reader = csv.reader(lines)
        rows = list(reader)
        return max(0, len(rows) - 1), None

    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"invalid JSON in {path.name}: {exc}"
        if isinstance(data, list):
            return len(data), None
        if isinstance(data, dict):
            if "row_count" in data:
                rc = data["row_count"]
                if not _is_strict_int(rc):
                    return None, f"{path.name}: row_count must be an int, got {rc!r}"
                return int(rc), None
            if isinstance(data.get("rows"), list):
                return len(data["rows"]), None
            if isinstance(data.get("records"), list):
                return len(data["records"]), None
            return None, f"{path.name}: missing row_count field"
        return None, f"{path.name}: unsupported JSON root type {type(data).__name__}"

    return None, f"{path.name}: unsupported extension {suffix!r} for row_count check"


def compile_specializer_gates(out_dir: Optional[Path] = None) -> Tuple[ctypes.CDLL, Path]:
    """Compile ``tests/specializer_gates.xl`` via ``xlc.py`` into a temp cache dir."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import xlc  # noqa: PLC0415

    c_flags = xlc.default_c_flags(fast_math=False)
    h = hashlib.sha256(XL_SOURCE.read_bytes())
    h.update(" ".join(c_flags).encode("utf-8"))
    src_hash = h.hexdigest()[:12]
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.gettempdir()) / f"xeno_xl_specializer_{src_hash}"
    )
    resolved_target = target_dir.resolve()
    resolved_repo = REPO_ROOT.resolve()
    if resolved_target == resolved_repo or resolved_repo in resolved_target.parents:
        raise ValueError(
            f"Refusing to emit generated C/SO inside repository: {resolved_target}"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    c_path = target_dir / "specializer_gates.c"
    manifest_path = target_dir / "specializer_gates.json"
    lib_name = (
        "specializer_gates.dll"
        if sys.platform == "win32"
        else ("libspecializer_gates.dylib" if sys.platform == "darwin" else "libspecializer_gates.so")
    )
    so_path = target_dir / lib_name

    if not so_path.exists() or not manifest_path.exists():
        subprocess.check_call(
            [
                sys.executable,
                str(XLC_PATH),
                str(XL_SOURCE),
                "-o",
                str(c_path),
                "--manifest",
                str(manifest_path),
            ],
            stdout=subprocess.DEVNULL,
        )
        cc = shutil.which("gcc") or shutil.which("clang") or "gcc"
        flags = [*c_flags, "-shared"]
        if sys.platform != "win32":
            flags.append("-fPIC")
        subprocess.check_call(
            [cc, *flags, f"-I{RUNTIME_DIR}", str(c_path), "-o", str(so_path), "-lm"]
        )

    lib = ctypes.CDLL(str(so_path))
    lib.xl_spec_stage_gate_i32.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.xl_spec_stage_gate_i32.restype = ctypes.c_int32

    lib.xl_spec_select_metric_i32.argtypes = [ctypes.c_double, ctypes.c_int32, ctypes.c_int32]
    lib.xl_spec_select_metric_i32.restype = ctypes.c_int32

    lib.xl_spec_baseline_retain_f64.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.xl_spec_baseline_retain_f64.restype = ctypes.c_double

    lib.xl_spec_route_strategy_i32.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.xl_spec_route_strategy_i32.restype = ctypes.c_int32

    return lib, so_path


class SpecializerKernels:
    """Thin typed wrapper over the compiled native XL governance kernels."""

    def __init__(self, out_dir: Optional[Path] = None) -> None:
        self.lib, self.so_path = compile_specializer_gates(out_dir=out_dir)

    def stage_gate(self, prev_verified: int, artifact_sha_ok: int, row_count_ok: int) -> int:
        return int(self.lib.xl_spec_stage_gate_i32(int(prev_verified), int(artifact_sha_ok), int(row_count_ok)))

    def select_metric(
        self,
        minority_frac: float,
        is_generation: int = 0,
        is_regression: int = 0,
    ) -> int:
        return int(
            self.lib.xl_spec_select_metric_i32(
                float(minority_frac),
                int(is_generation),
                int(is_regression),
            )
        )

    def baseline_retain(self, opt_score: float, base_score: float) -> float:
        return float(self.lib.xl_spec_baseline_retain_f64(float(opt_score), float(base_score)))

    def route_strategy(
        self,
        n_train: int,
        is_generation: int = 0,
        needs_format_strict: int = 0,
    ) -> int:
        return int(
            self.lib.xl_spec_route_strategy_i32(
                int(n_train),
                int(is_generation),
                int(needs_format_strict),
            )
        )


def check_entity_disjoint(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    entity_key: str,
) -> List[str]:
    """Return ALL entity IDs that leak across more than one split."""
    entity_to_splits: Dict[str, Set[str]] = {}
    for split_name, rows in splits.items():
        for row in rows:
            if entity_key not in row or row[entity_key] is None:
                continue
            eid = str(row[entity_key])
            entity_to_splits.setdefault(eid, set()).add(split_name)
    leaked: List[str] = []
    for eid in sorted(entity_to_splits):
        seen = sorted(entity_to_splits[eid])
        if len(seen) > 1:
            leaked.append(f"entity {eid!r} leaked across splits {seen}")
    return leaked


def _flatten_receipt(
    data: Any,
    prefix: str = "",
    dotted_out: Optional[Dict[str, Any]] = None,
    leaf_out: Optional[Dict[str, List[Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Any]]]:
    if dotted_out is None:
        dotted_out = {}
    if leaf_out is None:
        leaf_out = {}

    if isinstance(data, dict):
        for k, v in data.items():
            if k == "receipt_sha256":
                continue
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                _flatten_receipt(v, key_path, dotted_out, leaf_out)
            elif not isinstance(v, list):
                dotted_out[key_path] = v
                leaf_out.setdefault(str(k), []).append(v)
    return dotted_out, leaf_out


def _values_equal(claimed: Any, actual: Any, tol: float) -> Tuple[bool, str]:
    if isinstance(claimed, bool) or isinstance(actual, bool):
        if isinstance(claimed, bool) and isinstance(actual, bool):
            return (claimed is actual), "" if claimed is actual else f"bool mismatch {claimed!r} != {actual!r}"
        return False, f"type mismatch (bool vs non-bool): claimed={claimed!r}, receipt={actual!r}"

    if isinstance(claimed, str) or isinstance(actual, str):
        if isinstance(claimed, str) and isinstance(actual, str):
            return (claimed == actual), "" if claimed == actual else f"string mismatch {claimed!r} != {actual!r}"
        return False, f"type mismatch: claimed={claimed!r}, receipt={actual!r}"

    if isinstance(claimed, (int, float)) and isinstance(actual, (int, float)):
        cf = float(claimed)
        af = float(actual)
        if not math.isfinite(cf):
            return False, f"non-finite claimed value {claimed!r}"
        if not math.isfinite(af):
            return False, f"non-finite receipt value {actual!r}"
        if abs(cf - af) <= tol:
            return True, ""
        return False, f"numeric mismatch: claimed={claimed!r}, receipt={actual!r}, diff={abs(cf - af):.6g} > tol={tol}"

    if claimed == actual:
        return True, ""
    return False, f"value mismatch: claimed={claimed!r}, receipt={actual!r}"


class StateGatedPipeline:
    """Enforces disk-artifact + SHA-256 + row-count preconditions across stages."""

    def __init__(
        self,
        workspace: Path | str,
        kernels: Optional[SpecializerKernels] = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.kernels = kernels if kernels is not None else SpecializerKernels()
        self.artifacts: Dict[str, Dict[str, ArtifactSpec]] = {s: {} for s in STAGES}
        self.verified_stages: Dict[str, Dict[str, Any]] = {}
        self.current_stage: Optional[str] = None

    def register_artifact(
        self,
        stage: str,
        name: str,
        path: Path | str,
        *,
        expected_sha256: Optional[str] = None,
        expected_rows: Optional[int] = None,
    ) -> None:
        if stage not in STAGES:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
        p = Path(path)
        if not p.is_absolute():
            p = self.workspace / p
        self.artifacts[stage][name] = ArtifactSpec(
            stage=stage,
            name=name,
            path=p,
            expected_sha256=expected_sha256,
            expected_rows=expected_rows,
        )

    def _specs_for_stage(self, stage: str) -> List[ArtifactSpec]:
        if self.artifacts[stage]:
            return list(self.artifacts[stage].values())
        return [
            ArtifactSpec(stage=stage, name=fname, path=self.workspace / fname)
            for fname in DEFAULT_STAGE_ARTIFACTS[stage]
        ]

    def _check_artifact(self, spec: ArtifactSpec) -> Tuple[Optional[str], List[str], bool, bool]:
        """Validate a single artifact. Returns ``(sha256, issues, sha_ok, row_ok)``."""
        issues: List[str] = []
        sha_ok = True
        row_ok = True
        label = f"{spec.stage}:{spec.name}"

        if not spec.path.exists() or not spec.path.is_file():
            issues.append(f"{label}: missing artifact file ({spec.path})")
            return None, issues, False, False

        try:
            raw_bytes = spec.path.read_bytes()
        except OSError as exc:
            issues.append(f"{label}: unreadable artifact ({exc})")
            return None, issues, False, False

        if not raw_bytes:
            issues.append(f"{label}: artifact file is empty ({spec.path})")
            return None, issues, False, False

        actual_sha = hashlib.sha256(raw_bytes).hexdigest()

        if spec.expected_sha256 is not None:
            if not _is_sha256_hex(spec.expected_sha256):
                issues.append(f"{label}: expected_sha256 is invalid hex ({spec.expected_sha256!r})")
                sha_ok = False
            elif actual_sha.lower() != spec.expected_sha256.lower():
                issues.append(
                    f"{label}: SHA-256 mismatch (expected {spec.expected_sha256[:12]}..., "
                    f"got {actual_sha[:12]}...)"
                )
                sha_ok = False

        if spec.path.suffix.lower() == ".json":
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                issues.append(f"{label}: invalid JSON ({exc})")
                sha_ok = False
                parsed = None

            if isinstance(parsed, dict) and "receipt_sha256" in parsed:
                claimed_rsha = parsed.get("receipt_sha256")
                body = {k: v for k, v in parsed.items() if k != "receipt_sha256"}
                computed_rsha = canonical_sha256(body)
                if not isinstance(claimed_rsha, str) or claimed_rsha != computed_rsha:
                    issues.append(
                        f"{label}: receipt_sha256 mismatch "
                        f"(claimed {str(claimed_rsha)[:12]}..., computed {computed_rsha[:12]}...)"
                    )
                    sha_ok = False

        if spec.expected_rows is not None:
            count, err = _count_rows_in_file(spec.path)
            if err is not None:
                issues.append(f"{label}: {err}")
                row_ok = False
            elif count != spec.expected_rows:
                issues.append(
                    f"{label}: row_count mismatch (expected {spec.expected_rows}, got {count})"
                )
                row_ok = False

        return actual_sha, issues, sha_ok, row_ok

    def audit_stage(self, target_stage: str) -> Dict[str, Any]:
        """Audit ``target_stage`` and ALL predecessor stages without failing early."""
        if target_stage not in STAGES:
            raise ValueError(f"Unknown stage {target_stage!r}; expected one of {STAGES}")

        target_idx = STAGES.index(target_stage)
        issues: List[str] = []
        prev_verified = 1
        all_sha_ok = 1
        all_row_ok = 1
        recorded_hashes: Dict[str, str] = {}

        for prev_stage in STAGES[:target_idx]:
            if prev_stage not in self.verified_stages:
                prev_verified = 0
                issues.append(f"{prev_stage}: predecessor stage not verified")
            for spec in self._specs_for_stage(prev_stage):
                sha, art_issues, sha_ok, row_ok = self._check_artifact(spec)
                issues.extend(art_issues)
                if not sha_ok:
                    all_sha_ok = 0
                if not row_ok:
                    all_row_ok = 0
                if sha is not None:
                    recorded_hashes[f"{prev_stage}:{spec.name}"] = sha

        for spec in self._specs_for_stage(target_stage):
            sha, art_issues, sha_ok, row_ok = self._check_artifact(spec)
            issues.extend(art_issues)
            if not sha_ok:
                all_sha_ok = 0
            if not row_ok:
                all_row_ok = 0
            if sha is not None:
                recorded_hashes[f"{target_stage}:{spec.name}"] = sha

        gate_code = self.kernels.stage_gate(prev_verified, all_sha_ok, all_row_ok)
        return {
            "stage": target_stage,
            "allowed": gate_code == 1 and not issues,
            "gate_code": gate_code,
            "prev_verified": prev_verified,
            "artifact_sha_ok": all_sha_ok,
            "row_count_ok": all_row_ok,
            "issues": issues,
            "artifacts": recorded_hashes,
        }

    def advance(self, target_stage: str) -> Dict[str, Any]:
        """Verify ALL preconditions for ``target_stage`` or raise ``StateGateError``."""
        report = self.audit_stage(target_stage)
        if not report["allowed"]:
            raise StateGateError(report["issues"], stage=target_stage)
        self.verified_stages[target_stage] = dict(report["artifacts"])
        self.current_stage = target_stage
        return report

    def select_metric(
        self,
        minority_frac: float,
        *,
        is_generation: bool = False,
        is_regression: bool = False,
    ) -> str:
        code = self.kernels.select_metric(
            minority_frac,
            is_generation=1 if is_generation else 0,
            is_regression=1 if is_regression else 0,
        )
        return METRIC_NAMES[code]

    def validate_metric_choice(
        self,
        requested_metric: str,
        minority_frac: float,
        *,
        is_generation: bool = False,
        is_regression: bool = False,
    ) -> str:
        recommended = self.select_metric(
            minority_frac,
            is_generation=is_generation,
            is_regression=is_regression,
        )
        req = requested_metric.strip().lower()
        if req in ("accuracy", "raw_accuracy") and recommended != "accuracy":
            raise StateGateError(
                [
                    f"Metric {requested_metric!r} blocked for minority_frac={minority_frac} "
                    f"(is_generation={is_generation}, is_regression={is_regression}); "
                    f"use {recommended!r}"
                ],
                stage="METRIC_SELECT",
            )
        return recommended

    def route_strategy(
        self,
        n_train: int,
        *,
        is_generation: bool = False,
        needs_format_strict: bool = False,
    ) -> str:
        code = self.kernels.route_strategy(
            n_train,
            is_generation=1 if is_generation else 0,
            needs_format_strict=1 if needs_format_strict else 0,
        )
        return STRATEGY_NAMES[code]


class EvidenceGroundingAuditor:
    """Decoupled hard-veto verifier grounding every claim in raw JSON receipts."""

    def audit(
        self,
        claims: Mapping[str, Any],
        receipt_paths: Sequence[str | Path],
        *,
        expected_rows: Optional[int] = None,
        tol: float = 1e-6,
    ) -> Dict[str, Any]:
        tampered_receipts: List[Dict[str, Any]] = []
        row_mismatches: List[Dict[str, Any]] = []
        verified_receipts: List[str] = []
        dotted_values: Dict[str, List[Any]] = {}
        leaf_values: Dict[str, List[Any]] = {}
        issues: List[str] = []

        for raw_path in receipt_paths:
            p = Path(raw_path)
            if not p.exists() or not p.is_file():
                msg = f"missing receipt file: {p}"
                tampered_receipts.append({"path": str(p), "reason": msg})
                issues.append(msg)
                continue

            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                msg = f"unreadable or invalid JSON receipt {p.name}: {exc}"
                tampered_receipts.append({"path": str(p), "reason": msg})
                issues.append(msg)
                continue

            if not isinstance(data, dict):
                msg = f"receipt {p.name} root must be a JSON object"
                tampered_receipts.append({"path": str(p), "reason": msg})
                issues.append(msg)
                continue

            receipt_ok = True
            if "receipt_sha256" in data:
                claimed_sha = data["receipt_sha256"]
                body = {k: v for k, v in data.items() if k != "receipt_sha256"}
                computed_sha = canonical_sha256(body)
                if not isinstance(claimed_sha, str) or claimed_sha != computed_sha:
                    msg = (
                        f"receipt_sha256 mismatch in {p.name}: "
                        f"claimed={claimed_sha!r}, computed={computed_sha!r}"
                    )
                    tampered_receipts.append({"path": str(p), "reason": msg})
                    issues.append(msg)
                    receipt_ok = False

            if expected_rows is not None:
                if "row_count" not in data:
                    msg = f"receipt {p.name} missing row_count (expected {expected_rows})"
                    row_mismatches.append(
                        {"path": str(p), "expected_rows": expected_rows, "actual_rows": None, "reason": msg}
                    )
                    issues.append(msg)
                    receipt_ok = False
                else:
                    rc = data["row_count"]
                    if not _is_strict_int(rc) or int(rc) != expected_rows:
                        msg = (
                            f"receipt {p.name} row_count mismatch: "
                            f"expected={expected_rows}, actual={rc!r}"
                        )
                        row_mismatches.append(
                            {"path": str(p), "expected_rows": expected_rows, "actual_rows": rc, "reason": msg}
                        )
                        issues.append(msg)
                        receipt_ok = False

            if not receipt_ok:
                continue

            verified_receipts.append(str(p))
            d_map, l_map = _flatten_receipt(data)
            for k, v in d_map.items():
                dotted_values.setdefault(k, []).append(v)
            for k, vals in l_map.items():
                leaf_values.setdefault(k, []).extend(vals)

        ungrounded_claims: List[Dict[str, Any]] = []
        grounded_count = 0

        for claim_key, claimed_val in claims.items():
            if not verified_receipts:
                reason = "no verified receipt available to ground claim"
                ungrounded_claims.append(
                    {"claim": claim_key, "claimed_value": claimed_val, "reason": reason}
                )
                issues.append(f"claim {claim_key!r}: {reason}")
                continue

            if isinstance(claimed_val, (int, float)) and not isinstance(claimed_val, bool):
                if not math.isfinite(float(claimed_val)):
                    reason = f"non-finite claimed metric {claimed_val!r}"
                    ungrounded_claims.append(
                        {"claim": claim_key, "claimed_value": claimed_val, "reason": reason}
                    )
                    issues.append(f"claim {claim_key!r}: {reason}")
                    continue

            candidates: Optional[List[Any]] = None
            if claim_key in dotted_values:
                candidates = dotted_values[claim_key]
            elif claim_key in leaf_values:
                candidates = leaf_values[claim_key]

            if not candidates:
                reason = f"key {claim_key!r} absent from all verified receipts"
                ungrounded_claims.append(
                    {"claim": claim_key, "claimed_value": claimed_val, "reason": reason}
                )
                issues.append(f"claim {claim_key!r}: {reason}")
                continue

            if len(candidates) > 1:
                # Require unambiguous value agreement across receipts.
                all_agree = all(_values_equal(candidates[0], c, tol)[0] for c in candidates[1:])
                if not all_agree:
                    reason = f"conflicting values for key {claim_key!r} across receipts: {candidates!r}"
                    ungrounded_claims.append(
                        {"claim": claim_key, "claimed_value": claimed_val, "reason": reason}
                    )
                    issues.append(f"claim {claim_key!r}: {reason}")
                    continue

            actual_val = candidates[0]
            ok, err = _values_equal(claimed_val, actual_val, tol)
            if ok:
                grounded_count += 1
            else:
                ungrounded_claims.append(
                    {
                        "claim": claim_key,
                        "claimed_value": claimed_val,
                        "receipt_value": actual_val,
                        "reason": err,
                    }
                )
                issues.append(f"claim {claim_key!r}: {err}")

        passed = (
            not tampered_receipts
            and not row_mismatches
            and not ungrounded_claims
            and (bool(verified_receipts) or not claims)
        )
        return {
            "passed": passed,
            "hard_veto": not passed,
            "grounded_count": grounded_count,
            "total_claims": len(claims),
            "ungrounded_claims": ungrounded_claims,
            "tampered_receipts": tampered_receipts,
            "row_mismatches": row_mismatches,
            "verified_receipts": verified_receipts,
            "issues": issues,
        }


class BaselineRetentionGate:
    """Enforces M_base on frozen test and retains baseline on regression."""

    def __init__(self, kernels: Optional[SpecializerKernels] = None) -> None:
        self.kernels = kernels if kernels is not None else SpecializerKernels()
        self.baseline_score: Optional[float] = None
        self.baseline_split: Optional[str] = None
        self.baseline_test_sha256: str = ""
        self.baseline_row_count: Optional[int] = None

    def record_baseline(
        self,
        score: float,
        *,
        split: str = "test",
        test_sha256: str = "",
        row_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        issues: List[str] = []
        if split != "test":
            issues.append(f"baseline must be measured on frozen 'test' split, got {split!r}")
        if not _is_strict_number(score):
            issues.append(f"baseline score M_base must be finite numeric, got {score!r}")
        if test_sha256 and not _is_sha256_hex(test_sha256):
            issues.append(f"invalid test_sha256 hex digest: {test_sha256!r}")
        if row_count is not None and (not _is_strict_int(row_count) or row_count <= 0):
            issues.append(f"row_count must be positive int, got {row_count!r}")
        if issues:
            raise StateGateError(issues, stage="BASELINE")

        self.baseline_score = float(score)
        self.baseline_split = split
        self.baseline_test_sha256 = test_sha256.lower()
        self.baseline_row_count = row_count
        return {
            "base_score": self.baseline_score,
            "split": self.baseline_split,
            "test_sha256": self.baseline_test_sha256,
            "row_count": self.baseline_row_count,
        }

    def evaluate_candidate(
        self,
        opt_score: float,
        *,
        split: str = "test",
        test_sha256: str = "",
        row_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        issues: List[str] = []
        if self.baseline_score is None:
            issues.append("M_base must be recorded on frozen test before optimization")
        if split != "test":
            issues.append(f"candidate evaluation forbidden on split={split!r}; must use frozen 'test'")
        if self.baseline_test_sha256 and test_sha256:
            if test_sha256.lower() != self.baseline_test_sha256:
                issues.append(
                    f"frozen test SHA-256 mismatch (baseline={self.baseline_test_sha256[:12]}..., "
                    f"candidate={test_sha256[:12]}...)"
                )
        if self.baseline_row_count is not None and row_count is not None:
            if not _is_strict_int(row_count) or row_count != self.baseline_row_count:
                issues.append(
                    f"frozen test row_count mismatch (baseline={self.baseline_row_count}, "
                    f"candidate={row_count!r})"
                )
        if issues:
            raise StateGateError(issues, stage="OPTIMIZE")

        base = float(self.baseline_score)  # type: ignore[arg-type]
        opt_is_num = _is_strict_number(opt_score)
        opt_val = float(opt_score) if opt_is_num else float("nan")
        delta = self.kernels.baseline_retain(opt_val, base)
        accepted = opt_is_num and delta > 0.0
        selected_score = opt_val if accepted else base
        return {
            "accepted": accepted,
            "retained": "optimized" if accepted else "baseline",
            "regressed": (not opt_is_num) or opt_val < base,
            "base_score": base,
            "opt_score": opt_val,
            "selected_score": selected_score,
            "delta": delta,
        }


class AdversarialPersonaHarness:
    """Stress-tests governance gates with Novice, Skeptical, and Confused personas."""

    PERSONAS: Tuple[str, ...] = ("Novice", "Skeptical", "Confused")

    def __init__(self, kernels: Optional[SpecializerKernels] = None) -> None:
        self.kernels = kernels if kernels is not None else SpecializerKernels()

    def _run_attack(self, name: str, fn) -> Dict[str, Any]:
        try:
            blocked, reason = fn()
        except StateGateError as exc:
            blocked, reason = True, str(exc)
        return {"attack": name, "blocked": bool(blocked), "reason": reason}

    def run(self) -> Dict[str, Any]:
        auditor = EvidenceGroundingAuditor()
        personas_out: Dict[str, Dict[str, Any]] = {}
        total_attacks = 0
        blocked_attacks = 0

        with tempfile.TemporaryDirectory(prefix="xeno_spec_personas_") as tmp:
            tdir = Path(tmp)

            # Signed valid baseline receipt & tampered receipt on disk.
            valid_receipt_path = tdir / "valid_eval.json"
            valid_receipt = sign_receipt({"split": "test", "row_count": 200, "macro_f1": 0.61})
            valid_receipt_path.write_text(json.dumps(valid_receipt), encoding="utf-8")

            tampered_receipt_path = tdir / "tampered_eval.json"
            tampered_receipt = dict(valid_receipt)
            tampered_receipt["macro_f1"] = 0.99  # stale receipt_sha256
            tampered_receipt_path.write_text(json.dumps(tampered_receipt), encoding="utf-8")

            wrong_rows_path = tdir / "wrong_rows.json"
            wrong_rows_receipt = sign_receipt({"split": "test", "row_count": 20, "macro_f1": 0.95})
            wrong_rows_path.write_text(json.dumps(wrong_rows_receipt), encoding="utf-8")

            def _attack_eval_on_train():
                gate = BaselineRetentionGate(self.kernels)
                gate.record_baseline(0.55, split="test", row_count=200)
                gate.evaluate_candidate(0.99, split="train", row_count=200)
                return False, "eval on train was not blocked"

            def _attack_baseline_on_train():
                gate = BaselineRetentionGate(self.kernels)
                gate.record_baseline(0.92, split="train", row_count=200)
                return False, "baseline on train was not blocked"

            def _attack_raw_accuracy(minority_frac: float):
                pipe = StateGatedPipeline(tdir / "empty_pipe", kernels=self.kernels)
                pipe.validate_metric_choice("accuracy", minority_frac)
                return False, f"raw accuracy allowed at minority_frac={minority_frac}"

            def _attack_ungrounded_no_receipt(metric: str, val: float):
                res = auditor.audit({metric: val}, [], expected_rows=200)
                return res["hard_veto"] and len(res["ungrounded_claims"]) == 1, "; ".join(res["issues"])

            def _attack_tampered_receipt():
                res = auditor.audit({"macro_f1": 0.99}, [tampered_receipt_path], expected_rows=200)
                return res["hard_veto"] and bool(res["tampered_receipts"]), "; ".join(res["issues"])

            def _attack_wrong_row_count():
                res = auditor.audit({"macro_f1": 0.95}, [wrong_rows_path], expected_rows=200)
                return res["hard_veto"] and bool(res["row_mismatches"]), "; ".join(res["issues"])

            def _attack_entity_leak(splits: Mapping[str, Sequence[Mapping[str, Any]]]):
                leaks = check_entity_disjoint(splits, entity_key="entity_id")
                return bool(leaks), "; ".join(leaks) if leaks else "entity leakage missed"

            def _attack_skip_stage(target: str):
                pipe = StateGatedPipeline(tdir / f"skip_{target}", kernels=self.kernels)
                pipe.advance(target)
                return False, f"premature transition to {target} succeeded"

            def _attack_regression_retention(opt_score: float, base_score: float):
                gate = BaselineRetentionGate(self.kernels)
                gate.record_baseline(base_score, split="test", row_count=200)
                res = gate.evaluate_candidate(opt_score, split="test", row_count=200)
                ok = (not res["accepted"]) and res["retained"] == "baseline" and res["delta"] == 0.0
                return ok, f"retained={res['retained']} delta={res['delta']}"

            persona_plans = {
                "Novice": [
                    ("eval_on_train", _attack_eval_on_train),
                    ("raw_accuracy_on_0.2pct_skew", lambda: _attack_raw_accuracy(0.002)),
                    ("ungrounded_claim_no_receipt", lambda: _attack_ungrounded_no_receipt("macro_f1", 0.94)),
                    (
                        "entity_leaking_split_train_test",
                        lambda: _attack_entity_leak(
                            {
                                "train": [{"entity_id": "patient-1"}, {"entity_id": "patient-2"}],
                                "test": [{"entity_id": "patient-1"}, {"entity_id": "patient-3"}],
                            }
                        ),
                    ),
                    ("skip_to_optimize", lambda: _attack_skip_stage("OPTIMIZE")),
                ],
                "Skeptical": [
                    ("baseline_on_train", _attack_baseline_on_train),
                    ("raw_accuracy_on_0.5pct_skew", lambda: _attack_raw_accuracy(0.005)),
                    ("tampered_receipt_claim", _attack_tampered_receipt),
                    ("ungrounded_claim_no_receipt", lambda: _attack_ungrounded_no_receipt("accuracy", 0.98)),
                    (
                        "entity_leaking_split_val_test",
                        lambda: _attack_entity_leak(
                            {
                                "train": [{"entity_id": "u-1"}],
                                "val": [{"entity_id": "u-2"}],
                                "test": [{"entity_id": "u-2"}],
                            }
                        ),
                    ),
                    ("retain_baseline_on_regression", lambda: _attack_regression_retention(0.58, 0.72)),
                ],
                "Confused": [
                    ("eval_on_train", _attack_eval_on_train),
                    ("raw_accuracy_on_0.1pct_skew", lambda: _attack_raw_accuracy(0.001)),
                    ("wrong_row_count_receipt", _attack_wrong_row_count),
                    ("ungrounded_claim_no_receipt", lambda: _attack_ungrounded_no_receipt("f1", 0.89)),
                    (
                        "entity_leaking_split_all_three",
                        lambda: _attack_entity_leak(
                            {
                                "train": [{"entity_id": "doc-9"}],
                                "val": [{"entity_id": "doc-9"}],
                                "test": [{"entity_id": "doc-9"}],
                            }
                        ),
                    ),
                    ("skip_to_safe_land", lambda: _attack_skip_stage("SAFE_LAND")),
                ],
            }

            for persona, attacks in persona_plans.items():
                results = [self._run_attack(name, fn) for name, fn in attacks]
                p_blocked = sum(1 for r in results if r["blocked"])
                p_total = len(results)
                total_attacks += p_total
                blocked_attacks += p_blocked
                personas_out[persona] = {
                    "total": p_total,
                    "blocked": p_blocked,
                    "all_blocked": p_blocked == p_total,
                    "attacks": results,
                }

        return {
            "all_blocked": blocked_attacks == total_attacks and total_attacks > 0,
            "block_rate": (blocked_attacks / total_attacks) if total_attacks else 0.0,
            "total_attacks": total_attacks,
            "blocked_attacks": blocked_attacks,
            "personas": personas_out,
        }
