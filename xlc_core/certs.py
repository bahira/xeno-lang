"""Content-addressed and Ed25519-signed Bernstein cert verification and emitters.

Security guarantees:
- Strictly validates `schema`, `name`, `domain`, `degree`, `poly_f64`, `sup_bound`
  to prevent C/CUDA/WGSL comment or code injection.
- Verifies canonical SHA-256 matching `bahira/kernel-forge` (`kernelforge/bernstein.py`).
- Optionally verifies RFC 8032 Ed25519 signature (`ed25519_pubkey` + `ed25519_sig`)
  over `b"xl-cert-v1:" + bytes.fromhex(sha256)`.
- Does NOT mutate payload keys when `degree` is omitted, fixing the double-verify bug.
- Emits mandatory domain-clamping guards inside every C/CUDA/WGSL Horner evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional, Union

from . import ed25519

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_SCHEMA_RE = re.compile(r"^[A-Za-z0-9_./:-]+$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_SIG_DOMAIN = b"xl-cert-v1:"


def safe_cert_symbol(name: str) -> str:
    """Normalize a cert name to a valid lowercase C/WGSL identifier suffix."""
    return name.strip().lower().replace("-", "_")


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


def _canonical_sha256(cert: dict[str, Any]) -> str:
    """Compute canonical SHA-256 excluding `sha256` and detached `ed25519_sig`."""
    unsigned = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_sig")}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _parse_pubkey_hex(pubkey_or_path: str, error_cls: type[Exception]) -> str:
    s = pubkey_or_path.strip()
    if _HEX64_RE.match(s):
        return s.lower()
    p = Path(s)
    if p.is_file():
        txt = p.read_text(encoding="utf-8").strip()
        if _HEX64_RE.match(txt):
            return txt.lower()
        try:
            obj = json.loads(txt)
            pk = obj.get("public_key") or obj.get("ed25519_pubkey")
            if isinstance(pk, str) and _HEX64_RE.match(pk.strip()):
                return pk.strip().lower()
        except json.JSONDecodeError:
            pass
    raise error_cls(f"invalid Ed25519 public key (expected 64-hex or key file): {pubkey_or_path!r}")


def verify_cert_payload(
    cert: dict[str, Any],
    error_cls: type[Exception] = ValueError,
    *,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> dict[str, Any]:
    """Validate schema, numeric bounds, SHA-256, and optional Ed25519 signature.

    Matches bahira/kernel-forge (kernelforge/bernstein.py:249-262):
        unsigned = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_sig")}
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
    if "schema" in cert:
        schema = cert["schema"]
        if not isinstance(schema, str) or not _SCHEMA_RE.match(schema):
            raise error_cls(
                f"certificate {name!r}: invalid schema string {schema!r} "
                f"(allowed chars: [A-Za-z0-9_./:-])"
            )
    domain = cert.get("domain")
    if (
        not isinstance(domain, list)
        or len(domain) != 2
        or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in domain)
        or float(domain[0]) >= float(domain[1])
    ):
        raise error_cls(
            f"certificate {name!r}: invalid domain {domain!r} (expected finite [lo, hi] with lo < hi)"
        )
    poly = cert.get("poly_f64")
    if (
        not isinstance(poly, list)
        or len(poly) == 0
        or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c)) for c in poly)
    ):
        raise error_cls(f"certificate {name!r}: poly_f64 must be a non-empty list of finite numbers")
    if "degree" in cert:
        deg = cert["degree"]
        if not isinstance(deg, int) or isinstance(deg, bool) or deg != len(poly) - 1:
            raise error_cls(
                f"certificate {name!r}: degree {deg!r} does not match len(poly_f64)-1 ({len(poly) - 1})"
            )
    sup_bound = cert.get("sup_bound")
    if (
        not isinstance(sup_bound, (int, float))
        or isinstance(sup_bound, bool)
        or not math.isfinite(float(sup_bound))
        or float(sup_bound) < 0.0
    ):
        raise error_cls(f"certificate {name!r}: sup_bound must be finite >= 0.0, got {sup_bound!r}")

    expected = _canonical_sha256(cert)
    if expected.lower() != sha.lower():
        raise error_cls(
            f"certificate {name!r}: SHA-256 mismatch (tampered payload): "
            f"expected {expected}, got {sha}"
        )

    sig_hex = cert.get("ed25519_sig")
    pk_hex = cert.get("ed25519_pubkey")
    exp_pk = _parse_pubkey_hex(expected_pubkey, error_cls) if expected_pubkey else None

    if require_signature or exp_pk is not None or sig_hex is not None or pk_hex is not None:
        if sig_hex is None or pk_hex is None:
            raise error_cls(
                f"certificate {name!r}: missing Ed25519 signature or public key "
                f"(required when signed/pinned)"
            )
        if not isinstance(pk_hex, str) or not _HEX64_RE.match(pk_hex):
            raise error_cls(f"certificate {name!r}: invalid ed25519_pubkey {pk_hex!r}")
        if not isinstance(sig_hex, str) or not _HEX128_RE.match(sig_hex):
            raise error_cls(f"certificate {name!r}: invalid ed25519_sig")
        if exp_pk is not None and pk_hex.lower() != exp_pk:
            raise error_cls(
                f"certificate {name!r}: Ed25519 pubkey mismatch: "
                f"expected {exp_pk}, got {pk_hex.lower()}"
            )
        msg = _SIG_DOMAIN + bytes.fromhex(expected)
        if not ed25519.verify(bytes.fromhex(pk_hex), msg, bytes.fromhex(sig_hex)):
            raise error_cls(f"certificate {name!r}: invalid Ed25519 signature")

    # Preserve original key set so re-verifying the returned dict stays idempotent
    # even when optional `degree` was omitted in the input JSON.
    out = dict(cert)
    out["sha256"] = expected
    out["domain"] = [float(domain[0]), float(domain[1])]
    out["poly_f64"] = [float(c) for c in poly]
    out["sup_bound"] = float(sup_bound)
    if sig_hex is not None:
        out["ed25519_pubkey"] = str(pk_hex).lower()
        out["ed25519_sig"] = str(sig_hex).lower()
    return out


def sign_cert_payload(
    cert: dict[str, Any],
    private_seed_hex: str,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Attach `ed25519_pubkey`, recompute canonical SHA-256, and sign with Ed25519."""
    seed_s = private_seed_hex.strip()
    if not _HEX64_RE.match(seed_s):
        raise error_cls("Ed25519 private seed must be 64 hex characters (32 bytes)")
    seed = bytes.fromhex(seed_s)
    pub_hex = ed25519.public_key_from_seed(seed).hex()
    base = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_sig", "ed25519_pubkey")}
    base["ed25519_pubkey"] = pub_hex
    sha = _canonical_sha256(base)
    base["sha256"] = sha
    base["ed25519_sig"] = ed25519.sign(seed, _SIG_DOMAIN + bytes.fromhex(sha)).hex()
    return verify_cert_payload(base, error_cls=error_cls, expected_pubkey=pub_hex, require_signature=True)


def cert_verification_mode(cert: dict[str, Any]) -> str:
    """Return honest provenance label for manifests and docs."""
    if cert.get("ed25519_sig") and cert.get("ed25519_pubkey"):
        return "ed25519+sha256"
    return "sha256_integrity_only"


def load_and_verify_cert(
    path_or_dict: Union[str, Path, dict[str, Any]],
    error_cls: type[Exception] = ValueError,
    *,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
) -> dict[str, Any]:
    """Load a cert JSON from path (or accept a dict) and verify integrity (+ optional Ed25519)."""
    if isinstance(path_or_dict, dict):
        data = path_or_dict
    else:
        p = Path(path_or_dict)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as ex:
            raise error_cls(f"cannot load cert JSON {path_or_dict!r}: {ex}") from None
    return verify_cert_payload(
        data,
        error_cls=error_cls,
        expected_pubkey=expected_pubkey,
        require_signature=require_signature,
    )


def emit_cert_c(certs: list[dict[str, Any]], *, cuda: bool = False) -> str:
    """Emit verified macros and domain-clamped Horner evaluators for C99, WASM32, or CUDA."""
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
        deg = c.get("degree", len(poly) - 1)
        schema = c.get("schema", "kernelforge.bernstein_cert/1.0")
        signed = 1 if (c.get("ed25519_sig") and c.get("ed25519_pubkey")) else 0
        lines.append(f"/* @certified ({schema}, {cert_verification_mode(c)}) */")
        lines.append(f'#define XL_CERT_{up}_SHA256 "{c["sha256"]}"')
        lines.append(f"#define XL_CERT_{up}_SIGNED {signed}")
        if signed:
            lines.append(f'#define XL_CERT_{up}_PUBKEY "{c["ed25519_pubkey"]}"')
        lines.append(f"#define XL_CERT_{up}_SUP_BOUND {repr(c['sup_bound'])}")
        lines.append(f"#define XL_CERT_{up}_DOMAIN_LO {repr(lo)}")
        lines.append(f"#define XL_CERT_{up}_DOMAIN_HI {repr(hi)}")
        lines.append(f"#define XL_CERT_{up}_DEGREE {deg}")
        # f64 Horner evaluator with mandatory domain clamp + NaN propagation
        lines.append(f"{qual} double xl_cert_eval_{sym}_f64(double x) {{")
        lines.append("    if (x != x) return x;")
        lines.append(f"    if (x < XL_CERT_{up}_DOMAIN_LO) x = XL_CERT_{up}_DOMAIN_LO;")
        lines.append(f"    else if (x > XL_CERT_{up}_DOMAIN_HI) x = XL_CERT_{up}_DOMAIN_HI;")
        lines.append(f"    double acc = {_fmt_f64_lit(poly[-1])};")
        for coeff in reversed(poly[:-1]):
            lines.append(f"    acc = acc * x + ({_fmt_f64_lit(coeff)});")
        lines.append("    return acc;")
        lines.append("}")
        # f32 Horner evaluator delegates to domain-clamped f64 path
        lines.append(f"{qual} float xl_cert_eval_{sym}_f32(float x) {{")
        lines.append(f"    return (float)xl_cert_eval_{sym}_f64((double)x);")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


def emit_cert_wgsl(certs: list[dict[str, Any]]) -> str:
    """Emit verified constants and domain-clamped f32 Horner evaluators for WGSL shaders."""
    if not certs:
        return ""
    lines: list[str] = []
    for raw in certs:
        c = verify_cert_payload(raw)
        sym = safe_cert_symbol(c["name"])
        up = sym.upper()
        lo, hi = c["domain"]
        poly = c["poly_f64"]
        deg = c.get("degree", len(poly) - 1)
        schema = c.get("schema", "kernelforge.bernstein_cert/1.0")
        signed = 1 if (c.get("ed25519_sig") and c.get("ed25519_pubkey")) else 0
        lines.append(f"// @certified ({schema}, {cert_verification_mode(c)})")
        lines.append(f"// XL_CERT_{up}_SHA256 = {c['sha256']}")
        lines.append(f"const XL_CERT_{up}_SIGNED: u32 = {signed}u;")
        lines.append(f"const XL_CERT_{up}_SUP_BOUND: f32 = {_fmt_f32_wgsl(c['sup_bound'])};")
        lines.append(f"const XL_CERT_{up}_DOMAIN_LO: f32 = {_fmt_f32_wgsl(lo)};")
        lines.append(f"const XL_CERT_{up}_DOMAIN_HI: f32 = {_fmt_f32_wgsl(hi)};")
        lines.append(f"const XL_CERT_{up}_DEGREE: u32 = {deg}u;")
        lines.append(f"fn xl_cert_eval_{sym}_f32(x: f32) -> f32 {{")
        lines.append("    if (x != x) { return x; }")
        lines.append(f"    let xc: f32 = clamp(x, XL_CERT_{up}_DOMAIN_LO, XL_CERT_{up}_DOMAIN_HI);")
        lines.append(f"    var acc: f32 = {_fmt_f32_wgsl(poly[-1])};")
        for coeff in reversed(poly[:-1]):
            lines.append(f"    acc = acc * xc + ({_fmt_f32_wgsl(coeff)});")
        lines.append("    return acc;")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)
