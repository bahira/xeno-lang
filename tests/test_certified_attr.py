"""Tests for @certified attribute + --cert-json embedding in xlc.py (NS-05b / #55)."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_certified_attr_embeds_sha256_and_bound():
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    payload = {
        "schema": "kernelforge.bernstein_cert/1.0",
        "name": "tanh",
        "domain": [-0.5, 0.5],
        "degree": 10,
        "poly_f64": [0.0, 1.0],
        "sup_bound": 1.234e-7,
        "exact_bound": "1234/10000000000",
    }
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["sha256"] = sha

    xl_src = (
        "const N: usize = 8\n"
        "@certified\n"
        "@export\n"
        "fn tanh_cert(x: f32[N], out: f32[N]) -> void {\n"
        "  for i in 0..N { out[i] = x[i] }\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        xl = tdir / "cert_k.xl"
        cj = tdir / "tanh_cert.json"
        c_out = tdir / "cert_k.c"
        man = tdir / "cert_k.json"
        xl.write_text(xl_src, encoding="utf-8")
        cj.write_text(json.dumps(payload), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(ROOT / "xlc.py"), str(xl),
             "--cert-json", str(cj), "--manifest", str(man), "-o", str(c_out)],
            check=True,
        )
        c_txt = c_out.read_text(encoding="utf-8")
        assert f'#define XL_CERT_TANH_SHA256 "{sha}"' in c_txt
        assert "#define XL_CERT_TANH_SUP_BOUND 1.234e-07" in c_txt
        mdata = json.loads(man.read_text(encoding="utf-8"))
        assert mdata[0]["certified"]["sha256"] == sha

        drv = tdir / "drv.c"
        exe = tdir / "drv"
        drv.write_text(
            '#include <string.h>\n#include <stdio.h>\n'
            f'#include "{c_out.name}"\n'
            f'int main(void) {{ return strcmp(XL_CERT_TANH_SHA256, "{sha}") == 0 && XL_CERT_TANH_SUP_BOUND <= 1.235e-7 ? 0 : 1; }}\n',
            encoding="utf-8",
        )
        subprocess.run([cc, "-std=c11", "-O2", "-I", str(ROOT / "runtime"), "-I", str(tdir), str(drv), "-lm", "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
