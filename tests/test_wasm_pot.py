# SPDX-License-Identifier: MIT
"""Tests for freestanding 0-import WASM32 SIMD128 Proof-of-Thought kernel."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import xeno_wasm_pot as pot  # noqa: E402
import xlc  # noqa: E402


def _require_wasm_and_node() -> str:
    require = os.environ.get("XL_REQUIRE_WASM", "") == "1"
    ok_wasm, detail = xlc.has_wasm_toolchain()
    node = shutil.which("node")
    if not ok_wasm:
        msg = f"WASM toolchain unavailable: {detail}"
        if require:
            pytest.fail(msg)
        pytest.skip(msg)
    if not node:
        msg = "node not found on PATH"
        if require:
            pytest.fail(msg)
        pytest.skip(msg)
    return node


def test_wasm_pot_zero_imports_simd128_parity_and_m61_tamper():
    node = _require_wasm_and_node()
    xl_path = ROOT / "examples" / "proof_of_thought_wasm.xl"
    src = xl_path.read_text(encoding="utf-8")

    # Sanity check: no host/libc builtins or extern fns in XL source.
    for forbidden in ("extern fn", "print(", "alloc(", "free("):
        assert forbidden not in src, f"forbidden token {forbidden!r} in {xl_path}"

    rng = np.random.default_rng(777)
    n_cases = 16
    cases = []
    cases_np = []
    for i in range(n_cases):
        w_proj = (rng.standard_normal((pot.D, pot.D)) * (0.35 / math.sqrt(pot.D))).astype(np.float32)
        w_emb = (rng.standard_normal((pot.V, pot.D)) * (1.0 / math.sqrt(pot.D))).astype(np.float32)
        h_in = rng.standard_normal(pot.D).astype(np.float32)
        h_in /= np.float32(math.sqrt(float(np.mean(h_in * h_in)) + 1e-5))
        prev_hash = int(rng.integers(0, pot.M61, dtype=np.uint64))
        challenge = int(rng.integers(1, pot.M61, dtype=np.uint64))
        # Exercise non-canonical >= M61 scalar reduction on subset of cases.
        if i % 4 == 0:
            prev_hash = min((1 << 64) - 1, prev_hash + pot.M61)
        if i % 4 == 1:
            challenge = min((1 << 64) - 1, challenge + pot.M61)
            if challenge % pot.M61 == 0:
                challenge -= 1
        cases.append({
            "w_proj": w_proj.ravel().tolist(),
            "w_emb": w_emb.ravel().tolist(),
            "h_in": h_in.tolist(),
            "prev_hash": str(prev_hash),
            "challenge": str(challenge),
        })
        cases_np.append((w_proj, w_emb, h_in, prev_hash, challenge))

    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_test_wasm_pot_"))
    try:
        wasm_path = tmp_dir / "proof_of_thought_wasm.wasm"
        info = xlc.compile_wasm_binary(src, str(wasm_path))
        assert info["imports"] == 0, f"expected 0 imports, got {info['imports']}"
        assert info["has_simd128"] is True, "expected has_simd128 == True"
        assert "xl_pot_step_cert" in info["exports"]
        assert "xl_pot_verify_m61" in info["exports"]

        payload_path = tmp_dir / "payload.json"
        out_path = tmp_dir / "out.json"
        js_path = tmp_dir / "verify_pot.mjs"

        payload_path.write_text(json.dumps({
            "D": pot.D,
            "V": pot.V,
            "M61": str(pot.M61),
            "wasm_path": str(wasm_path),
            "cases": cases,
        }), encoding="utf-8")

        js_path.write_text(r"""
import fs from 'node:fs';

const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const outPath = process.argv[3];
const D = payload.D;
const V = payload.V;
const M61 = BigInt(payload.M61);

const { instance } = await WebAssembly.instantiate(fs.readFileSync(payload.wasm_path), {});
const ex = instance.exports;
const align8 = (n) => (n + 7) & ~7;

ex.xl_wasm_reset();
const pLogits = ex.xl_wasm_alloc(align8(V * 4));
const pHnOut = ex.xl_wasm_alloc(align8(D * 4));
const pCertOut = ex.xl_wasm_alloc(align8(4 * 4));
const pProofOut = ex.xl_wasm_alloc(align8(4 * 8));
const pHIn = ex.xl_wasm_alloc(align8(D * 4));
const pWProj = ex.xl_wasm_alloc(align8(D * D * 4));
const pWEmb = ex.xl_wasm_alloc(align8(V * D * 4));
const pHnQ = ex.xl_wasm_alloc(align8(D * 8));
const pEmbQ = ex.xl_wasm_alloc(align8(D * 8));

const buf = ex.memory.buffer;
const logitsView = new Float32Array(buf, pLogits, V);
const hnOutView = new Float32Array(buf, pHnOut, D);
const certView = new Float32Array(buf, pCertOut, 4);
const proofView = new BigUint64Array(buf, pProofOut, 4);
const hInView = new Float32Array(buf, pHIn, D);
const wProjView = new Float32Array(buf, pWProj, D * D);
const wEmbView = new Float32Array(buf, pWEmb, V * D);
const hnQView = new BigInt64Array(buf, pHnQ, D);
const embQView = new BigInt64Array(buf, pEmbQ, D);

const f32 = new Float32Array(1);
function roundToI64F32(x) {
  f32[0] = x;
  const v = f32[0];
  if (v >= 0) {
    f32[0] = v + 0.5;
    return BigInt(Math.trunc(f32[0]));
  }
  f32[0] = (-v) + 0.5;
  return -BigInt(Math.trunc(f32[0]));
}

let honestOk = 0;
let tamperDetected = 0;
let nonCanonicalRejected = 0;
const stepOutputs = [];

for (let i = 0; i < payload.cases.length; i++) {
  const c = payload.cases[i];
  wProjView.set(c.w_proj);
  wEmbView.set(c.w_emb);
  hInView.set(c.h_in);
  const prevHash = BigInt(c.prev_hash);
  const challenge = BigInt(c.challenge);

  ex.xl_pot_step_cert(pLogits, pHnOut, pCertOut, pProofOut, pHIn, pWProj, pWEmb, prevHash, challenge);

  const y1 = Number(proofView[0]);
  const dotM61 = proofView[1];
  const fpHn = proofView[2];
  const hT = proofView[3];
  for (let d = 0; d < D; d++) {
    hnQView[d] = roundToI64F32(hnOutView[d] * 1024.0);
    embQView[d] = roundToI64F32(wEmbView[y1 * D + d] * 1024.0);
  }

  if (ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, prevHash, challenge) === 1n) {
    honestOk += 1;
  }

  // Non-canonical claimed_dot >= M61 must be rejected.
  if (ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61 + M61, fpHn, hT, prevHash, challenge) === 0n) {
    nonCanonicalRejected += 1;
  }

  // 16 distinct 1-LSB tampers (4 each across hn_q, emb_row_q, claimed_dot, prev_hash).
  const mode = i % 4;
  const lane = (i * 7) % D;
  let tv = 1n;
  if (mode === 0) {
    const orig = hnQView[lane];
    hnQView[lane] = orig ^ 1n;
    tv = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, prevHash, challenge);
    hnQView[lane] = orig;
  } else if (mode === 1) {
    const orig = embQView[lane];
    embQView[lane] = orig ^ 1n;
    tv = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, prevHash, challenge);
    embQView[lane] = orig;
  } else if (mode === 2) {
    tv = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61 ^ 1n, fpHn, hT, prevHash, challenge);
  } else {
    tv = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, prevHash ^ 1n, challenge);
  }
  if (tv === 0n) tamperDetected += 1;

  stepOutputs.push({
    logits: Array.from(logitsView),
    hn_out: Array.from(hnOutView),
    cert: Array.from(certView),
    proof: [proofView[0].toString(), dotM61.toString(), fpHn.toString(), hT.toString()],
  });
}

fs.writeFileSync(outPath, JSON.stringify({
  honest_ok: honestOk,
  tamper_detected: tamperDetected,
  non_canonical_rejected: nonCanonicalRejected,
  step_outputs: stepOutputs,
}));
""", encoding="utf-8")

        proc = subprocess.run(
            [node, str(js_path), str(payload_path), str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node failed:\n{proc.stderr}\n{proc.stdout}"
        res = json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    assert res["honest_ok"] == n_cases
    assert res["tamper_detected"] == n_cases
    assert res["non_canonical_rejected"] == n_cases

    for i, (w_proj, w_emb, h_in, prev_hash, challenge) in enumerate(cases_np):
        got = res["step_outputs"][i]
        got_logits = np.asarray(got["logits"], dtype=np.float32)
        got_hn = np.asarray(got["hn_out"], dtype=np.float32)
        got_y1_f, got_margin, got_delta, got_r_cert = got["cert"]
        got_proof = [int(x) for x in got["proof"]]

        ref_logits, ref_hn, ref_y1, ref_margin, ref_delta, ref_r_cert = pot.numpy_pot_step_ref(
            h_in, w_proj, w_emb
        )
        assert float(np.max(np.abs(got_logits - ref_logits))) < 1e-4
        assert float(np.max(np.abs(got_hn - ref_hn))) < 1e-4
        assert abs(got_delta - ref_delta) < 1e-4
        assert abs(got_margin - ref_margin) < 1e-4
        assert abs(got_r_cert - ref_r_cert) < 1e-4
        assert int(got_y1_f) == ref_y1
        assert got_proof[0] == ref_y1

        y1 = got_proof[0]
        hn_q = [pot.round_to_i64_f32(got_hn[d] * pot.QSCALE) for d in range(pot.D)]
        emb_q = [pot.round_to_i64_f32(w_emb[y1, d] * pot.QSCALE) for d in range(pot.D)]
        exp_dot, exp_fp, exp_ht = pot.python_m61_oracle(hn_q, emb_q, prev_hash, challenge)
        assert got_proof[1] == exp_dot
        assert got_proof[2] == exp_fp
        assert got_proof[3] == exp_ht
