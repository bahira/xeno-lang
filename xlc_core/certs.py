"""Cryptographic verification and multi-target Horner emitters for kernel-forge Bernstein certs."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Union

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def safe_cert_symbol(name: str) -> str:
    """Normalize a cert name to a valid lowercase C/WGSL identifier suffix."""
    return name.strip().lower().replace("-", "_")


def _fmt_f32_lit(val: float) -> str:
    if val == 0.0:
        return "0.0f"
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _fmt_f32_wgsl(val: float) -> str:
    if val == 0.0:
        return "0.0"
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _fmt_f64_lit(val: float) -> str:
    if val == 0.0:
        return "0.0"
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def verify_cert_payload(cert: dict[str, Any], error_cls: type[Exception] = ValueError) -> dict[str, Any]:
    """Validate schema, numeric bounds, and exact canonical SHA-256 of a Bernstein cert.

    Matches bahira/kernel-forge (kernelforge/bernstein.py:249-262):
        unsigned = {k: v for k, v in cert.items() if k != "sha256"}
        sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    """
    if not isinstance(cert, dict):
        raise error_cls("certificate must be a JSON object")
    sha = cert.get("sha256")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha):
        raise error_cls(f"certificate missing valid 64-hex sha256: {sha!r}")
    name = cert.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise error_cls(f"certificate invalid name: {name!r}")
    domain = cert.get("domain")
    if (
        not isinstance(domain, list)
        or len(domain) != 2
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in domain)
        or float(domain[0]) >= float(domain[1])
    ):
        raise error_cls(f"certificate {name!r}: invalid domain {domain!r} (expected finite [lo, hi] with lo < hi)")
    poly = cert.get("poly_f64")
    if (
        not isinstance(poly, list)
        or len(poly) == 0
        or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c)) for c in poly)
    ):
        raise error_cls(f"certificate {name!r}: poly_f64 must be a non-empty list of finite numbers")
    sup_bound = cert.get("sup_bound")
    if (
        not isinstance(sup_bound, (int, float))
        or isinstance(sup_bound, bool)
        or not math.isfinite(float(sup_bound))
        or float(sup_bound) < 0.0
    ):
        raise error_cls(f"certificate {name!r}: sup_bound must be finite >= 0.0, got {sup_bound!r}")

    unsigned = {k: v for k, v in cert.items() if k != "sha256"}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected = hashlib.sha256(canonical).hexdigest()
    if expected.lower() != sha.lower():
        raise error_cls(
            f"certificate {name!r}: SHA-256 mismatch (tampered payload): "
            f"expected {expected}, got {sha}"
        )

    out = dict(cert)
    out["sha256"] = expected
    out["domain"] = [float(domain[0]), float(domain[1])]
    out["poly_f64"] = [float(c) for c in poly]
    out["sup_bound"] = float(sup_bound)
    out["degree"] = int(cert.get("degree", len(poly) - 1))
    return out


def load_and_verify_cert(
    path_or_dict: Union[str, Path, dict[str, Any]],
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Load a cert JSON from path (or accept a dict) and cryptographically verify it."""
    if isinstance(path_or_dict, dict):
        data = path_or_dict
    else:
        p = Path(path_or_dict)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as ex:
            raise error_cls(f"cannot load cert JSON {path_or_dict!r}: {ex}") from None
    return verify_cert_payload(data, error_cls=error_cls)


def emit_cert_c(certs: list[dict[str, Any]], *, cuda: bool = False) -> str:
    """Emit verified macros and Horner evaluators for C99, WASM32, or CUDA."""
    if not certs:
        return ""
    qual = "static __device__ __forceinline__" if cuda else "static inline"
    lines: list[str] = []
    for raw in certs:
        c = verify_cert_payload(raw)
        sym = safe_cert_symbol(c["name"])
        up = sym.upper()
        lo, hi = c["domain"]
        poly = c["poly_f64"]
        lines.append(f"/* @certified via kernel-forge ({c.get('schema', 'kernelforge.bernstein_cert/1.0')}) */")
        lines.append(f'#define XL_CERT_{up}_SHA256 "{c["sha256"]}"')
        lines.append(f"#define XL_CERT_{up}_SUP_BOUND {repr(c['sup_bound'])}")
        lines.append(f"#define XL_CERT_{up}_DOMAIN_LO {repr(lo)}")
        lines.append(f"#define XL_CERT_{up}_DOMAIN_HI {repr(hi)}")
        lines.append(f"#define XL_CERT_{up}_DEGREE {c['degree']}")
        # f64 Horner evaluator
        lines.append(f"{qual} double xl_cert_eval_{sym}_f64(double x) {{")
        lines.append(f"    double acc = {_fmt_f64_lit(poly[-1])};")
        for coeff in reversed(poly[:-1]):
            lines.append(f"    acc = acc * x + ({_fmt_f64_lit(coeff)});")
        lines.append("    return acc;")
        lines.append("}")
        # f32 Horner evaluator
        lines.append(f"{qual} float xl_cert_eval_{sym}_f32(float x) {{")
        lines.append("    return (float)xl_cert_eval_" + sym + "_f64((double)x);")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


def emit_cert_wgsl(certs: list[dict[str, Any]]) -> str:
    """Emit verified constants and f32 Horner evaluators for WGSL shaders."""
    if not certs:
        return ""
    lines: list[str] = []
    for raw in certs:
        c = verify_cert_payload(raw)
        sym = safe_cert_symbol(c["name"])
        up = sym.upper()
        lo, hi = c["domain"]
        poly = c["poly_f64"]
        lines.append(f"// @certified via kernel-forge ({c.get('schema', 'kernelforge.bernstein_cert/1.0')})")
        lines.append(f"// XL_CERT_{up}_SHA256 = {c['sha256']}")
        lines.append(f"const XL_CERT_{up}_SUP_BOUND: f32 = {_fmt_f32_wgsl(c['sup_bound'])};")
        lines.append(f"const XL_CERT_{up}_DOMAIN_LO: f32 = {_fmt_f32_wgsl(lo)};")
        lines.append(f"const XL_CERT_{up}_DOMAIN_HI: f32 = {_fmt_f32_wgsl(hi)};")
        lines.append(f"const XL_CERT_{up}_DEGREE: u32 = {c['degree']}u;")
        lines.append(f"fn xl_cert_eval_{sym}_f32(x: f32) -> f32 {{")
        lines.append(f"    var acc: f32 = {_fmt_f32_wgsl(poly[-1])};")
        for coeff in reversed(poly[:-1]):
            lines.append(f"    acc = acc * x + ({_fmt_f32_wgsl(coeff)});")
        lines.append("    return acc;")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)
