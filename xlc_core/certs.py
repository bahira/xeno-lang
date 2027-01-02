"""Content-addressed and Ed25519-signed Bernstein cert verification and emitters.

Security guarantees:
- Strictly validates `schema`, `name`, `domain`, `degree`, `poly_f64`, `sup_bound`
  to prevent C/CUDA/WGSL comment or code injection.
- Verifies canonical SHA-256 matching `bahira/kernel-forge` (`kernelforge/bernstein.py`).
- Optionally verifies RFC 8032 Ed25519 signature (`ed25519_pubkey` + `ed25519_sig`)
  over `b"xl-cert-v1:" + bytes.fromhex(ed25519_pubkey) + bytes.fromhex(sha256)`.
- Does NOT mutate payload keys when `degree` is omitted, fixing the double-verify bug.
- Emits mandatory domain-clamping guards inside every C/CUDA/WGSL Horner evaluator.
"""
from __future__ import annotations

import base64
import binascii
import ctypes
import hashlib
import json
import math
import re
import struct
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from . import ed25519

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
ALLOWED_SCHEMAS = frozenset({"kernelforge.bernstein_cert/1.0"})
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_SIG_DOMAIN = b"xl-cert-v1:"
_ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
_PEM_BEGIN = "-----BEGIN PUBLIC KEY-----"
_PEM_END = "-----END PUBLIC KEY-----"
_OPENSSH_ALG = b"ssh-ed25519"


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


def _f32_nextup(val: float) -> float:
    if not math.isfinite(val) or val <= 0.0:
        return 0.0 if val <= 0.0 else val
    f = ctypes.c_float(val).value
    if f >= val and math.isfinite(f):
        return f
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    if bits >= 0x7F7FFFFF:
        return f
    nxt = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
    return nxt if nxt >= val else struct.unpack("<f", struct.pack("<I", bits + 2))[0]


def _wgsl_f32_sup_bound(cert: dict[str, Any]) -> float:
    """Widen f64 certificate sup_bound upward to soundly cover f32 Horner rounding."""
    lo, hi = float(cert["domain"][0]), float(cert["domain"][1])
    poly = [float(c) for c in cert["poly_f64"]]
    base_sup = float(cert["sup_bound"])
    if base_sup == 0.0 and all(c == 0.0 for c in poly):
        return 0.0
    deg = len(poly) - 1
    u32 = 2.0 ** -24
    eta32 = 2.0 ** -149
    lo_f32 = float(ctypes.c_float(lo).value)
    hi_f32 = float(ctypes.c_float(hi).value)
    xmax = math.nextafter(max(abs(lo), abs(hi), abs(lo_f32), abs(hi_f32)), math.inf)
    coeff_err = 0.0
    abs_poly_hat = 0.0
    abs_deriv = 0.0
    xk = 1.0
    for k, ck in enumerate(poly):
        ck_hat = float(ctypes.c_float(ck).value)
        coeff_err += abs(ck_hat - ck) * xk
        abs_poly_hat += abs(ck_hat) * xk
        if k >= 1:
            abs_deriv += k * abs(ck) * (xk / xmax if xmax > 0.0 else 0.0)
        xk = math.nextafter(xk * xmax, math.inf) if xmax > 0.0 else 0.0
    steps = 2 * max(deg, 1)
    gamma = (steps * u32) / max(1.0 - steps * u32, 0.5)
    clamp_shift = max(abs(lo_f32 - lo), abs(hi_f32 - hi))
    horner_err = coeff_err + gamma * abs_poly_hat + (steps + 2) * eta32 + abs_deriv * clamp_shift
    total = math.nextafter(math.nextafter(base_sup + horner_err, math.inf), math.inf)
    return _f32_nextup(total)


def _canonical_sha256(cert: dict[str, Any]) -> str:
    """Compute canonical SHA-256 excluding `sha256`, `ed25519_pubkey`, and `ed25519_sig`."""
    unsigned = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_pubkey", "ed25519_sig")}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _decode_pem_pubkey_hex(text: str, error_cls: type[Exception]) -> str:
    stripped = text.strip()
    if not stripped.startswith(_PEM_BEGIN) or not stripped.endswith(_PEM_END):
        raise error_cls("invalid PEM Ed25519 public key envelope")
    body = stripped[len(_PEM_BEGIN) : -len(_PEM_END)]
    b64 = "".join(body.split())
    try:
        der = base64.b64decode(b64.encode("ascii"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        raise error_cls("invalid base64 in PEM Ed25519 public key") from None
    if len(der) != len(_ED25519_SPKI_PREFIX) + 32 or not der.startswith(_ED25519_SPKI_PREFIX):
        raise error_cls("invalid RFC 8410 Ed25519 SPKI DER payload")
    return der[len(_ED25519_SPKI_PREFIX) :].hex()


def _decode_openssh_pubkey_hex(text: str, error_cls: type[Exception]) -> str:
    parts = text.strip().split(None, 2)
    if len(parts) < 2 or parts[0] != "ssh-ed25519":
        raise error_cls("invalid OpenSSH Ed25519 public key format")
    try:
        blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        raise error_cls("invalid base64 in OpenSSH Ed25519 public key") from None
    if len(blob) < 4:
        raise error_cls("truncated OpenSSH Ed25519 public key blob")
    alg_len = struct.unpack(">I", blob[:4])[0]
    offset = 4
    if offset + alg_len + 4 > len(blob):
        raise error_cls("truncated OpenSSH Ed25519 algorithm field")
    alg = blob[offset : offset + alg_len]
    offset += alg_len
    if alg != _OPENSSH_ALG:
        raise error_cls(f"unsupported OpenSSH key type: {alg!r}")
    key_len = struct.unpack(">I", blob[offset : offset + 4])[0]
    offset += 4
    if key_len != 32 or offset + key_len != len(blob):
        raise error_cls("invalid OpenSSH Ed25519 key payload length")
    return blob[offset : offset + 32].hex()


def _parse_pubkey_text(text: str, error_cls: type[Exception]) -> Optional[str]:
    s = text.strip()
    if _HEX64_RE.match(s):
        return s.lower()
    if s.startswith(_PEM_BEGIN):
        return _decode_pem_pubkey_hex(s, error_cls)
    if s.startswith("ssh-ed25519 "):
        return _decode_openssh_pubkey_hex(s, error_cls)
    return None


def export_pubkey_pem(pubkey_hex: str, error_cls: type[Exception] = ValueError) -> str:
    """Export an Ed25519 public key as RFC 8410 SubjectPublicKeyInfo PEM."""
    norm_hex = parse_pubkey_any(pubkey_hex, error_cls=error_cls)
    der = _ED25519_SPKI_PREFIX + bytes.fromhex(norm_hex)
    b64 = base64.b64encode(der).decode("ascii")
    return f"{_PEM_BEGIN}\n{b64}\n{_PEM_END}\n"


def export_pubkey_openssh(
    pubkey_hex: str,
    comment: str = "",
    error_cls: type[Exception] = ValueError,
) -> str:
    """Export an Ed25519 public key in OpenSSH ``ssh-ed25519`` single-line format."""
    norm_hex = parse_pubkey_any(pubkey_hex, error_cls=error_cls)
    pk_bytes = bytes.fromhex(norm_hex)
    blob = (
        struct.pack(">I", len(_OPENSSH_ALG))
        + _OPENSSH_ALG
        + struct.pack(">I", len(pk_bytes))
        + pk_bytes
    )
    b64 = base64.b64encode(blob).decode("ascii")
    clean_comment = comment.strip()
    if "\n" in clean_comment or "\r" in clean_comment:
        raise error_cls("OpenSSH public key comment must not contain newlines")
    if clean_comment:
        return f"ssh-ed25519 {b64} {clean_comment}"
    return f"ssh-ed25519 {b64}"


def parse_pubkey_any(pubkey_or_path: str, error_cls: type[Exception] = ValueError) -> str:
    """Parse an Ed25519 public key from 64-hex, RFC 8410 PEM, OpenSSH, or a key file."""
    if not isinstance(pubkey_or_path, str):
        raise error_cls(f"invalid Ed25519 public key (expected string): {pubkey_or_path!r}")
    s = pubkey_or_path.strip()
    parsed = _parse_pubkey_text(s, error_cls)
    if parsed is not None:
        return parsed
    try:
        p = Path(s)
        is_file = p.is_file()
    except OSError:
        is_file = False
    if is_file:
        txt = p.read_text(encoding="utf-8").strip()
        parsed_file = _parse_pubkey_text(txt, error_cls)
        if parsed_file is not None:
            return parsed_file
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                pk = obj.get("public_key") or obj.get("ed25519_pubkey")
                if isinstance(pk, str):
                    parsed_json = _parse_pubkey_text(pk, error_cls)
                    if parsed_json is not None:
                        return parsed_json
        except json.JSONDecodeError:
            pass
    raise error_cls(
        f"invalid Ed25519 public key (expected 64-hex, PEM, OpenSSH, or key file): {pubkey_or_path!r}"
    )


def _parse_pubkey_hex(pubkey_or_path: str, error_cls: type[Exception]) -> str:
    return parse_pubkey_any(pubkey_or_path, error_cls=error_cls)


def _parse_timestamp(value: Any, field: str, error_cls: type[Exception]) -> float:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        if not math.isfinite(ts) or ts < 0.0:
            raise error_cls(f"invalid {field} timestamp: {value!r}")
        return ts
    if isinstance(value, str):
        s = value.strip()
        if not s or "\n" in s or "\r" in s:
            raise error_cls(f"invalid {field} timestamp: {value!r}")
        if s.endswith(("Z", "z")):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            raise error_cls(f"invalid ISO-8601 {field} timestamp: {value!r}") from None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise error_cls(f"invalid {field} timestamp: {value!r}")


def _validate_key_id(value: Any, error_cls: type[Exception], *, cert_name: str = "") -> str:
    prefix = f"certificate {cert_name!r}: " if cert_name else ""
    if not isinstance(value, str) or not value or not _KEY_ID_RE.match(value):
        raise error_cls(f"{prefix}invalid key_id {value!r}")
    return value


def _validate_rotation_metadata(
    cert: dict[str, Any],
    name: str,
    error_cls: type[Exception],
    *,
    revoked_key_ids: Optional[Iterable[str]] = None,
    now: Optional[Union[int, float, str, datetime]] = None,
) -> None:
    if "key_id" in cert:
        kid = _validate_key_id(cert["key_id"], error_cls, cert_name=name)
        if revoked_key_ids is not None:
            revoked = set(revoked_key_ids)
            if kid in revoked:
                raise error_cls(f"certificate {name!r}: key_id {kid!r} is revoked")

    has_issued = "issued_at" in cert
    has_expires = "expires_at" in cert
    if not has_issued and not has_expires:
        return

    iss_ts = _parse_timestamp(cert["issued_at"], "issued_at", error_cls) if has_issued else None
    exp_ts = _parse_timestamp(cert["expires_at"], "expires_at", error_cls) if has_expires else None
    if iss_ts is not None and exp_ts is not None and exp_ts <= iss_ts:
        raise error_cls(
            f"certificate {name!r}: expires_at ({cert['expires_at']!r}) must be after issued_at ({cert['issued_at']!r})"
        )
    now_ts = _parse_timestamp(now, "now", error_cls) if now is not None else time.time()
    if iss_ts is not None and now_ts < iss_ts:
        raise error_cls(f"certificate {name!r}: not yet valid (issued_at={cert['issued_at']!r})")
    if exp_ts is not None and now_ts >= exp_ts:
        raise error_cls(f"certificate {name!r}: expired (expires_at={cert['expires_at']!r})")


def verify_cert_payload(
    cert: dict[str, Any],
    error_cls: type[Exception] = ValueError,
    *,
    expected_pubkey: Optional[str] = None,
    require_signature: bool = False,
    revoked_key_ids: Optional[Iterable[str]] = None,
    now: Optional[Union[int, float, str, datetime]] = None,
) -> dict[str, Any]:
    """Validate schema, numeric bounds, SHA-256, optional rotation metadata, and Ed25519 signature.

    Matches bahira/kernel-forge (kernelforge/bernstein.py:249-262):
        unsigned = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_pubkey", "ed25519_sig")}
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
        if not isinstance(schema, str) or schema not in ALLOWED_SCHEMAS:
            raise error_cls(
                f"certificate {name!r}: unsupported schema {schema!r} "
                f"(allowed: {sorted(ALLOWED_SCHEMAS)})"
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

    _validate_rotation_metadata(cert, name, error_cls, revoked_key_ids=revoked_key_ids, now=now)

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
        msg = _SIG_DOMAIN + bytes.fromhex(pk_hex) + bytes.fromhex(expected)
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
    *,
    key_id: Optional[str] = None,
    issued_at: Optional[Union[int, float, str]] = None,
    expires_at: Optional[Union[int, float, str]] = None,
    revoked_key_ids: Optional[Iterable[str]] = None,
    now: Optional[Union[int, float, str, datetime]] = None,
) -> dict[str, Any]:
    """Attach `ed25519_pubkey` and `ed25519_sig` while preserving content-addressed `sha256`.

    Optional key-rotation metadata (`key_id`, `issued_at`, `expires_at`) is bound
    into the canonical SHA-256 and signature only when provided.
    """
    seed_s = private_seed_hex.strip()
    if not _HEX64_RE.match(seed_s):
        raise error_cls("Ed25519 private seed must be 64 hex characters (32 bytes)")
    seed = bytes.fromhex(seed_s)
    pub_bytes = ed25519.public_key_from_seed(seed)
    pub_hex = pub_bytes.hex()
    base = {k: v for k, v in cert.items() if k not in ("sha256", "ed25519_sig", "ed25519_pubkey")}
    if key_id is not None:
        base["key_id"] = _validate_key_id(key_id, error_cls)
    if issued_at is not None:
        _parse_timestamp(issued_at, "issued_at", error_cls)
        base["issued_at"] = issued_at
    if expires_at is not None:
        _parse_timestamp(expires_at, "expires_at", error_cls)
        base["expires_at"] = expires_at
    sha = _canonical_sha256(base)
    base["sha256"] = sha
    base["ed25519_pubkey"] = pub_hex
    msg = _SIG_DOMAIN + pub_bytes + bytes.fromhex(sha)
    base["ed25519_sig"] = ed25519.sign(seed, msg).hex()
    return verify_cert_payload(
        base,
        error_cls=error_cls,
        expected_pubkey=pub_hex,
        require_signature=True,
        revoked_key_ids=revoked_key_ids,
        now=now,
    )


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
    revoked_key_ids: Optional[Iterable[str]] = None,
    now: Optional[Union[int, float, str, datetime]] = None,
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
        revoked_key_ids=revoked_key_ids,
        now=now,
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
        if not cuda:
            lines.append("#if defined(__clang__)")
            lines.append("#pragma STDC FP_CONTRACT OFF")
            lines.append("#endif")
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
        wgsl_sup = _wgsl_f32_sup_bound(c)
        lines.append(f"// @certified ({schema}, {cert_verification_mode(c)})")
        lines.append(f"// XL_CERT_{up}_SHA256 = {c['sha256']}")
        lines.append(f"// f64 sup_bound={c['sup_bound']!r}, widened for f32 Horner rounding")
        lines.append(f"const XL_CERT_{up}_SIGNED: u32 = {signed}u;")
        lines.append(f"const XL_CERT_{up}_SUP_BOUND: f32 = {_fmt_f32_wgsl(wgsl_sup)};")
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


MERSENNE61_PRIME = (1 << 61) - 1
FREIVALDS_BF16_RECEIPT_SCHEMA = "xeno.freivalds.bf16.receipt.v1"
FREIVALDS_BF16_FIELD_PRIME = "2^61 - 1 (2305843009213693951)"
FREIVALDS_BF16_SCALE = "2^134 (exact integer embedding, normal & subnormal safe)"
FREIVALDS_BF16_REQUIRED_FIELDS = (
    "schema",
    "field_prime",
    "matrix_shape",
    "challenge_seeds",
    "trials_passed",
    "soundness_error_bound",
    "verify_ms",
)
_SEED_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F]{1,16}$")


def _format_m61_soundness_bound(trials_passed: int) -> str:
    bits = 61 * trials_passed
    if bits > 1022:
        return f"<= 2^-{bits}"
    return f"<= 2^-{bits} ({2.0 ** (-bits):.2e})"


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_seed(seed: Any, idx: int, error_cls: type[Exception]) -> str | int:
    if isinstance(seed, str):
        s = seed.strip()
        if not _SEED_HEX_RE.match(s):
            raise error_cls(f"freivalds_receipt challenge_seeds[{idx}] invalid hex seed: {seed!r}")
        return s.lower()
    if _is_strict_int(seed) and 0 <= seed < (1 << 64):
        return seed
    raise error_cls(f"freivalds_receipt challenge_seeds[{idx}] must be 0x-hex u64 string or u64 int, got {seed!r}")


def validate_freivalds_bf16_receipt(
    receipt: dict[str, Any],
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Validate an ``xeno.freivalds.bf16.receipt.v1`` receipt (field-compatible with superspear eval-gb10-receipt.py)."""
    if not isinstance(receipt, dict):
        raise error_cls("freivalds_receipt must be a JSON object")
    for field in FREIVALDS_BF16_REQUIRED_FIELDS:
        if field not in receipt:
            raise error_cls(f"missing freivalds_receipt field '{field}'")

    schema = receipt["schema"]
    if schema != FREIVALDS_BF16_RECEIPT_SCHEMA:
        raise error_cls(f"unexpected freivalds schema '{schema}'")

    field_prime = receipt["field_prime"]
    prime_ok = (
        (_is_strict_int(field_prime) and field_prime == MERSENNE61_PRIME)
        or (
            isinstance(field_prime, str)
            and bool(field_prime.strip())
            and (str(MERSENNE61_PRIME) in field_prime or "2^61 - 1" in field_prime or "2^61-1" in field_prime)
        )
    )
    if not prime_ok:
        raise error_cls(f"invalid freivalds_receipt field_prime: {field_prime!r}")

    shape = receipt["matrix_shape"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or not all(_is_strict_int(dim) and dim > 0 for dim in shape)
    ):
        raise error_cls(f"invalid freivalds_receipt matrix_shape: {shape!r} (expected [rows, cols] positive ints)")

    trials_passed = receipt["trials_passed"]
    if not _is_strict_int(trials_passed) or trials_passed < 2:
        raise error_cls(f"trials_passed={trials_passed!r} < 2")

    seeds = receipt["challenge_seeds"]
    if not isinstance(seeds, list) or len(seeds) < trials_passed:
        raise error_cls("challenge_seeds must cover trials_passed")
    norm_seeds = [_validate_seed(s, i, error_cls) for i, s in enumerate(seeds)]

    bound = receipt["soundness_error_bound"]
    if not isinstance(bound, str) or not bound.strip() or "\n" in bound or "\r" in bound:
        raise error_cls(f"invalid freivalds_receipt soundness_error_bound: {bound!r}")

    verify_ms = receipt["verify_ms"]
    if (
        not isinstance(verify_ms, (int, float))
        or isinstance(verify_ms, bool)
        or not math.isfinite(float(verify_ms))
        or float(verify_ms) < 0.0
    ):
        raise error_cls(f"invalid verify_ms={verify_ms!r}")

    if "commitment_sha256" in receipt:
        ch = receipt["commitment_sha256"]
        if not isinstance(ch, str) or not _HEX64_RE.match(ch):
            raise error_cls(f"invalid freivalds_receipt commitment_sha256: {ch!r}")
    if "y_head_m61" in receipt:
        yh = receipt["y_head_m61"]
        if not isinstance(yh, list) or not all(_is_strict_int(v) and 0 <= v < MERSENNE61_PRIME for v in yh):
            raise error_cls(f"invalid freivalds_receipt y_head_m61: {yh!r}")
    for opt_key in ("bf16_scale", "csprng_source", "challenge_protocol", "sha256_self_test"):
        if opt_key in receipt:
            ov = receipt[opt_key]
            if not isinstance(ov, str) or not ov.strip() or "\n" in ov or "\r" in ov:
                raise error_cls(f"invalid freivalds_receipt {opt_key}: {ov!r}")

    out = dict(receipt)
    out["matrix_shape"] = [int(shape[0]), int(shape[1])]
    out["challenge_seeds"] = norm_seeds
    out["trials_passed"] = int(trials_passed)
    out["verify_ms"] = float(verify_ms)
    if "commitment_sha256" in out:
        out["commitment_sha256"] = out["commitment_sha256"].lower()
    return out


def build_freivalds_bf16_receipt(
    matrix_shape: list[int] | tuple[int, int],
    *,
    challenge_seeds: Optional[list[str | int]] = None,
    trials_passed: int = 2,
    verify_ms: float = 0.0,
    field_prime: str = FREIVALDS_BF16_FIELD_PRIME,
    soundness_error_bound: Optional[str] = None,
    bf16_scale: Optional[str] = FREIVALDS_BF16_SCALE,
    y_head_m61: Optional[list[int]] = None,
    commitment_sha256: Optional[str] = None,
    csprng_source: Optional[str] = None,
    challenge_protocol: Optional[str] = None,
    sha256_self_test: Optional[str] = None,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Build and validate an ``xeno.freivalds.bf16.receipt.v1`` dict.

    When ``challenge_seeds`` is omitted, draws ``trials_passed`` fresh 64-bit seeds
    from ``os.urandom(8)`` (OS CSPRNG).
    """
    import os

    if not _is_strict_int(trials_passed) or trials_passed < 2:
        raise error_cls(f"trials_passed={trials_passed!r} < 2")

    if challenge_seeds is None:
        raw_seeds: list[str | int] = [
            f"0x{int.from_bytes(os.urandom(8), 'little'):016x}"
            for _ in range(trials_passed)
        ]
        if csprng_source is None:
            csprng_source = "python_os_urandom"
        if challenge_protocol is None:
            challenge_protocol = "post_commitment_os_csprng"
    else:
        raw_seeds = [
            f"0x{s:016x}" if (_is_strict_int(s) and 0 <= s < (1 << 64)) else s
            for s in challenge_seeds
        ]

    receipt: dict[str, Any] = {
        "schema": FREIVALDS_BF16_RECEIPT_SCHEMA,
        "field_prime": field_prime,
        "matrix_shape": list(matrix_shape) if isinstance(matrix_shape, (list, tuple)) else matrix_shape,
        "challenge_seeds": raw_seeds,
        "trials_passed": trials_passed,
        "soundness_error_bound": (
            soundness_error_bound
            if soundness_error_bound is not None
            else _format_m61_soundness_bound(trials_passed)
        ),
        "verify_ms": verify_ms,
    }
    if bf16_scale is not None:
        receipt["bf16_scale"] = bf16_scale
    if y_head_m61 is not None:
        receipt["y_head_m61"] = list(y_head_m61)
    if commitment_sha256 is not None:
        receipt["commitment_sha256"] = commitment_sha256
    if csprng_source is not None:
        receipt["csprng_source"] = csprng_source
    if challenge_protocol is not None:
        receipt["challenge_protocol"] = challenge_protocol
    if sha256_self_test is not None:
        receipt["sha256_self_test"] = sha256_self_test
    return validate_freivalds_bf16_receipt(receipt, error_cls=error_cls)

