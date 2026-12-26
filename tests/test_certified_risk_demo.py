"""Tests for examples/certified_risk_scorer.xl business demo & receipt."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xlc_core.certs import load_and_verify_cert  # noqa: E402

XL_SRC = ROOT / "examples" / "certified_risk_scorer.xl"
CERT_PATH = ROOT / "examples" / "certified_risk_cert.json"
RECEIPT_PATH = ROOT / "docs" / "receipts" / "certified_risk_bench.json"


def test_certified_risk_cert_and_receipt():
    cert = load_and_verify_cert(CERT_PATH)
    assert cert["name"] == "tanh"
    assert cert["degree"] == 15
    assert cert["sup_bound"] < 2e-5

    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["status"] == "PASS"
    assert receipt["certificate"]["sha256"] == cert["sha256"]
    assert receipt["certificate"]["tamper_1bit_rejected"] is True
    assert receipt["parity"]["decisions_match_horner"] == "1024/1024"
    assert receipt["parity"]["decisions_match_libm"] == "1024/1024"
    assert receipt["kulisch_pnl"]["naive_float64_result"] == 0.0
    assert receipt["kulisch_pnl"]["xl_kulisch_result"] == 126.0
    assert receipt["kulisch_pnl"]["xl_abs_error"] == 0.0
    assert receipt["multi_target"]["cuda_ok"] is True
    assert receipt["multi_target"]["wgsl_ok"] is True
    assert receipt["multi_target"]["wasm_c_ok"] is True


def test_certified_risk_tamper_rejected():
    cert = load_and_verify_cert(CERT_PATH)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        bad = dict(cert)
        bad["sha256"] = cert["sha256"][:-1] + ("0" if cert["sha256"][-1] != "0" else "1")
        bad_path = tdir / "bad_cert.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "xlc.py"),
                str(XL_SRC),
                "--cert-json",
                str(bad_path),
                "-o",
                str(tdir / "bad.c"),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "SHA-256 mismatch" in (proc.stderr + proc.stdout)


def test_certified_risk_c99_cuda_wgsl_compile():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    cert = load_and_verify_cert(CERT_PATH)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        c_out = tdir / "risk.c"
        cu_out = tdir / "risk.cu"
        wgsl_out = tdir / "risk.wgsl"
        so_out = tdir / "librisk.so"

        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(XL_SRC), "--cert-json", str(CERT_PATH), "-o", str(c_out)],
            check=True,
        )
        assert cert["sha256"] in c_out.read_text(encoding="utf-8")

        subprocess.run(
            [cc, "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'runtime'}", str(c_out), "-lm", "-o", str(so_out)],
            check=True,
        )

        subprocess.run(
            [sys.executable, str(ROOT / "xlc_gpu.py"), str(XL_SRC), "--target", "cuda", "--cert-json", str(CERT_PATH), "-o", str(cu_out)],
            check=True,
        )
        cu_txt = cu_out.read_text(encoding="utf-8")
        assert "XL_CERT_TANH_SHA256" in cu_txt and "xl_cert_eval_tanh" in cu_txt

        wgsl_xl = tdir / "score_only.xl"
        wgsl_xl.write_text(XL_SRC.read_text(encoding="utf-8").split("@kulisch", 1)[0], encoding="utf-8")
        subprocess.run(
            [sys.executable, str(ROOT / "xlc_gpu.py"), str(wgsl_xl), "--target", "wgsl", "--cert-json", str(CERT_PATH), "-o", str(wgsl_out)],
            check=True,
        )
        wgsl_txt = wgsl_out.read_text(encoding="utf-8")
        assert "XL_CERT_TANH_SHA256" in wgsl_txt and "xl_cert_eval_tanh" in wgsl_txt
