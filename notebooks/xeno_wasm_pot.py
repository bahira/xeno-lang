#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freestanding 0-import WASM32 SIMD128 Proof-of-Thought verification & benchmark harness."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc  # noqa: E402

D = 64
V = 32
EPS = np.float32(1e-5)
QSCALE = np.float32(1024.0)
M61 = (1 << 61) - 1
XL_PATH = ROOT / "examples" / "proof_of_thought_wasm.xl"


def round_to_i64_f32(x: float | np.float32) -> int:
    """Symmetric half-away-from-zero rounding in FP32 matching proof_of_thought_wasm.xl."""
    xf = np.float32(x)
    half = np.float32(0.5)
    if xf >= np.float32(0.0):
        return int(np.float32(xf + half))
    return -int(np.float32(np.float32(-xf) + half))


def numpy_pot_step_ref(
    h_in: np.ndarray,
    w_proj: np.ndarray,
    w_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    """FP32 NumPy reference matching pot_step_cert."""
    h_in = np.asarray(h_in, dtype=np.float32)
    w_proj = np.asarray(w_proj, dtype=np.float32)
    w_emb = np.asarray(w_emb, dtype=np.float32)

    raw = (h_in + (w_proj @ h_in)).astype(np.float32)
    ss = np.float32(np.sum(raw.astype(np.float32) * raw.astype(np.float32), dtype=np.float32))
    rs = np.float32(math.sqrt(float(np.float32(ss / np.float32(D) + EPS))))
    hn_out = (raw / rs).astype(np.float32)
    logits = (w_emb @ hn_out).astype(np.float32)

    diff = (hn_out - h_in).astype(np.float32)
    delta = float(np.float32(math.sqrt(float(np.sum(diff * diff, dtype=np.float32)))))

    y1 = int(np.argmax(logits))
    other_logits = [float(logits[k]) for k in range(V) if k != y1]
    margin = float(np.float32(logits[y1] - np.float32(max(other_logits))))

    r_cert_global = float("inf")
    wy = w_emb[y1]
    for j in range(V):
        if j == y1:
            continue
        gap = float(np.float32(logits[y1] - logits[j]))
        wd = (wy - w_emb[j]).astype(np.float32)
        dist2 = float(np.sum(wd * wd, dtype=np.float32))
        if gap > 0.0 and dist2 > 1e-24:
            rj = float(np.float32(gap / math.sqrt(dist2)))
        else:
            rj = 0.0
        if rj < r_cert_global:
            r_cert_global = rj
    if not math.isfinite(r_cert_global):
        r_cert_global = 0.0
    return logits, hn_out, y1, margin, delta, r_cert_global


def python_m61_oracle(
    hn_q: list[int],
    emb_row_q: list[int],
    prev_hash: int,
    challenge: int,
) -> tuple[int, int, int]:
    """Exact F_{2^61 - 1} oracle returning (dot_m61, fp_hn, H_t)."""
    prev_h = prev_hash % M61
    ch = challenge % M61
    dot_m61 = 0
    fp_hn = 0
    ch_pow = 1
    for d in range(D):
        hm = hn_q[d] % M61
        em = emb_row_q[d] % M61
        dot_m61 = (dot_m61 + hm * em) % M61
        fp_hn = (fp_hn + hm * ch_pow) % M61
        ch_pow = (ch_pow * ch) % M61
    h_t = (prev_h * ch + dot_m61 + fp_hn) % M61
    return dot_m61, fp_hn, h_t


def _build_node_script() -> str:
    return r"""
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';

const payloadPath = process.argv[2];
const outPath = process.argv[3];
const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf8'));

const D = payload.D;
const V = payload.V;
const M61 = (1n << 61n) - 1n;

const wasmBytes = fs.readFileSync(payload.wasm_path);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;

const align8 = (n) => (n + 7) & ~7;

// Allocate all buffers upfront before creating typed array views.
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

const f32Half = new Float32Array(1);
function roundToI64F32(x) {
  f32Half[0] = x;
  const v = f32Half[0];
  if (v >= 0) {
    f32Half[0] = v + 0.5;
    return BigInt(Math.trunc(f32Half[0]));
  }
  f32Half[0] = (-v) + 0.5;
  return -BigInt(Math.trunc(f32Half[0]));
}

const results = [];
let honestPass = 0;
let honestTotal = 0;
const tamperStats = {
  hn_q: { detected: 0, total: 0 },
  emb_row_q: { detected: 0, total: 0 },
  claimed_dot: { detected: 0, total: 0 },
  prev_hash: { detected: 0, total: 0 },
};

const chains = payload.chains;
const nChains = chains.length;
const nSteps = chains[0].challenges.length;

for (let c = 0; c < nChains; c++) {
  const chn = chains[c];
  wProjView.set(chn.w_proj);
  wEmbView.set(chn.w_emb);
  hInView.set(chn.h0);

  let prevHash = BigInt(chn.prev_hash0);
  const chainSteps = [];

  for (let s = 0; s < nSteps; s++) {
    const challenge = BigInt(chn.challenges[s]);
    const stepPrevHash = prevHash;
    ex.xl_pot_step_cert(
      pLogits, pHnOut, pCertOut, pProofOut,
      pHIn, pWProj, pWEmb, stepPrevHash, challenge
    );

    const logits = Array.from(logitsView);
    const hnOut = Array.from(hnOutView);
    const cert = Array.from(certView);
    const y1 = Number(proofView[0]);
    const dotM61 = proofView[1];
    const fpHn = proofView[2];
    const hT = proofView[3];

    // Quantize with exact same symmetric FP32 rule as XL kernel.
    for (let d = 0; d < D; d++) {
      hnQView[d] = roundToI64F32(hnOut[d] * 1024.0);
      embQView[d] = roundToI64F32(wEmbView[y1 * D + d] * 1024.0);
    }

    const okHonest = ex.xl_pot_verify_m61(
      pHnQ, pEmbQ, dotM61, fpHn, hT, stepPrevHash, challenge
    );
    honestTotal += 1;
    if (okHonest === 1n) honestPass += 1;

    // Inject 64 adversarial 1-LSB tampers across chains (step 0):
    // 16 on hn_q, 16 on emb_row_q, 16 on claimed_dot, 16 on prev_hash.
    if (s === 0 && c < 64) {
      const bucket = Math.floor(c / 16);
      const lane = c % D;
      let okTamper = 1n;
      if (bucket === 0) {
        const orig = hnQView[lane];
        hnQView[lane] = orig ^ 1n;
        okTamper = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, stepPrevHash, challenge);
        hnQView[lane] = orig;
        tamperStats.hn_q.total += 1;
        if (okTamper === 0n) tamperStats.hn_q.detected += 1;
      } else if (bucket === 1) {
        const orig = embQView[lane];
        embQView[lane] = orig ^ 1n;
        okTamper = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, stepPrevHash, challenge);
        embQView[lane] = orig;
        tamperStats.emb_row_q.total += 1;
        if (okTamper === 0n) tamperStats.emb_row_q.detected += 1;
      } else if (bucket === 2) {
        const badDot = dotM61 ^ 1n;
        okTamper = ex.xl_pot_verify_m61(pHnQ, pEmbQ, badDot, fpHn, hT, stepPrevHash, challenge);
        tamperStats.claimed_dot.total += 1;
        if (okTamper === 0n) tamperStats.claimed_dot.detected += 1;
      } else {
        const badPrev = stepPrevHash ^ 1n;
        okTamper = ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotM61, fpHn, hT, badPrev, challenge);
        tamperStats.prev_hash.total += 1;
        if (okTamper === 0n) tamperStats.prev_hash.detected += 1;
      }
    }

    chainSteps.push({
      logits,
      hn_out: hnOut,
      cert,
      proof: [proofView[0].toString(), dotM61.toString(), fpHn.toString(), hT.toString()],
      ok_honest: okHonest === 1n ? 1 : 0,
    });

    // Advance chain state.
    hInView.set(hnOutView);
    prevHash = hT;
  }
  results.push(chainSteps);
}

// Microbenchmark: warm up then time repeated batches of xl_pot_step_cert and xl_pot_verify_m61.
wProjView.set(chains[0].w_proj);
wEmbView.set(chains[0].w_emb);
hInView.set(chains[0].h0);
const benchCh = BigInt(chains[0].challenges[0]);
let benchPrev = BigInt(chains[0].prev_hash0);

for (let i = 0; i < 64; i++) {
  ex.xl_pot_step_cert(pLogits, pHnOut, pCertOut, pProofOut, pHIn, pWProj, pWEmb, benchPrev, benchCh);
  benchPrev = proofView[3];
}
for (let d = 0; d < D; d++) {
  hnQView[d] = roundToI64F32(hnOutView[d] * 1024.0);
  embQView[d] = roundToI64F32(wEmbView[Number(proofView[0]) * D + d] * 1024.0);
}

const batch = 256;
const repeats = 25;
const stepSamplesUs = [];
const verifySamplesUs = [];

for (let r = 0; r < repeats; r++) {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < batch; i++) {
    ex.xl_pot_step_cert(pLogits, pHnOut, pCertOut, pProofOut, pHIn, pWProj, pWEmb, benchPrev, benchCh);
    benchPrev = proofView[3];
  }
  const t1 = process.hrtime.bigint();
  stepSamplesUs.push(Number(t1 - t0) / 1000.0 / batch);
}

let sink = 0n;
const dotB = proofView[1];
const fpB = proofView[2];
const htB = proofView[3];
for (let r = 0; r < repeats; r++) {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < batch; i++) {
    sink ^= ex.xl_pot_verify_m61(pHnQ, pEmbQ, dotB, fpB, htB, benchPrev, benchCh);
  }
  const t1 = process.hrtime.bigint();
  verifySamplesUs.push(Number(t1 - t0) / 1000.0 / batch);
}

fs.writeFileSync(outPath, JSON.stringify({
  node_version: process.version,
  honest_pass: honestPass,
  honest_total: honestTotal,
  tamper_stats: tamperStats,
  step_samples_us: stepSamplesUs,
  verify_samples_us: verifySamplesUs,
  verify_sink: sink.toString(),
  results,
}));
"""


def run_benchmark(
    n_chains: int = 64,
    n_steps: int = 4,
    seed: int = 20261231,
) -> dict[str, Any]:
    ok_wasm, detail = xlc.has_wasm_toolchain()
    if not ok_wasm:
        raise RuntimeError(f"WASM toolchain unavailable: {detail}")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node not found on PATH")

    src = XL_PATH.read_text(encoding="utf-8")
    rng = np.random.default_rng(seed)

    chains: list[dict[str, Any]] = []
    chains_np: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int]]] = []
    for c in range(n_chains):
        w_proj = (rng.standard_normal((D, D)) * (0.35 / math.sqrt(D))).astype(np.float32)
        w_emb = (rng.standard_normal((V, D)) * (1.0 / math.sqrt(D))).astype(np.float32)
        h0 = rng.standard_normal(D).astype(np.float32)
        h0 /= np.float32(math.sqrt(float(np.mean(h0 * h0)) + 1e-5))
        # Mix canonical (< M61) and non-canonical (>= M61) u64 inputs; keep challenge % M61 != 0.
        raw_prev = int(rng.integers(0, M61, dtype=np.uint64))
        if c % 5 == 0:
            raw_prev = min((1 << 64) - 1, raw_prev + M61)
        challenges: list[int] = []
        for s in range(n_steps):
            ch = int(rng.integers(1, M61, dtype=np.uint64))
            if (c + s) % 7 == 0:
                ch = min((1 << 64) - 1, ch + M61)
                if ch % M61 == 0:
                    ch -= 1
            challenges.append(ch)
        chains.append({
            "w_proj": w_proj.ravel().tolist(),
            "w_emb": w_emb.ravel().tolist(),
            "h0": h0.tolist(),
            "prev_hash0": str(raw_prev),
            "challenges": [str(x) for x in challenges],
        })
        chains_np.append((w_proj, w_emb, h0, raw_prev, challenges))

    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_wasm_pot_"))
    try:
        wasm_path = tmp_dir / "proof_of_thought_wasm.wasm"
        info = xlc.compile_wasm_binary(src, str(wasm_path))
        assert info["imports"] == 0, f"expected 0 imports, got {info['imports']}"
        assert info["has_simd128"] is True, "expected has_simd128 == True"

        payload_path = tmp_dir / "payload.json"
        out_path = tmp_dir / "out.json"
        js_path = tmp_dir / "run_pot.mjs"

        payload_path.write_text(json.dumps({
            "D": D,
            "V": V,
            "wasm_path": str(wasm_path),
            "chains": chains,
        }), encoding="utf-8")
        js_path.write_text(_build_node_script(), encoding="utf-8")

        proc = subprocess.run(
            [node, str(js_path), str(payload_path), str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Node.js harness failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

        raw_out = json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    max_err_logits = 0.0
    max_err_hn = 0.0
    max_err_delta = 0.0
    max_err_margin = 0.0
    max_err_r_cert = 0.0
    argmax_match = 0
    proof_oracle_match = 0
    total_thoughts = n_chains * n_steps

    for c in range(n_chains):
        w_proj, w_emb, h0, prev_hash0, challenges = chains_np[c]
        h_cur = h0.copy()
        prev_h_wasm = prev_hash0
        for s in range(n_steps):
            got = raw_out["results"][c][s]
            got_logits = np.asarray(got["logits"], dtype=np.float32)
            got_hn = np.asarray(got["hn_out"], dtype=np.float32)
            got_y1_f, got_margin, got_delta, got_r_cert = got["cert"]
            got_proof = [int(x) for x in got["proof"]]

            ref_logits, ref_hn, ref_y1, ref_margin, ref_delta, ref_r_cert = numpy_pot_step_ref(
                h_cur, w_proj, w_emb
            )
            max_err_logits = max(max_err_logits, float(np.max(np.abs(got_logits - ref_logits))))
            max_err_hn = max(max_err_hn, float(np.max(np.abs(got_hn - ref_hn))))
            max_err_delta = max(max_err_delta, abs(got_delta - ref_delta))
            max_err_margin = max(max_err_margin, abs(got_margin - ref_margin))
            max_err_r_cert = max(max_err_r_cert, abs(got_r_cert - ref_r_cert))
            if int(got_y1_f) == ref_y1 and got_proof[0] == ref_y1:
                argmax_match += 1

            # Verify exact M61 oracle against WASM's quantized hn_out & w_emb[y1].
            y1 = got_proof[0]
            hn_q = [round_to_i64_f32(got_hn[d] * QSCALE) for d in range(D)]
            emb_q = [round_to_i64_f32(w_emb[y1, d] * QSCALE) for d in range(D)]
            exp_dot, exp_fp, exp_ht = python_m61_oracle(hn_q, emb_q, prev_h_wasm, challenges[s])
            if got_proof[1] == exp_dot and got_proof[2] == exp_fp and got_proof[3] == exp_ht:
                proof_oracle_match += 1

            h_cur = ref_hn
            prev_h_wasm = got_proof[3]

    tamper_stats = raw_out["tamper_stats"]
    tamper_detected = sum(v["detected"] for v in tamper_stats.values())
    tamper_total = sum(v["total"] for v in tamper_stats.values())
    median_step_us = float(statistics.median(raw_out["step_samples_us"]))
    median_verify_us = float(statistics.median(raw_out["verify_samples_us"]))

    result = {
        "schema": "xeno.wasm.pot.v2",
        "kernel": str(XL_PATH.relative_to(ROOT)),
        "node_version": raw_out["node_version"],
        "dims": {"D": D, "V": V, "qscale": float(QSCALE), "eps": float(EPS), "field_prime": str(M61)},
        "wasm": {
            "bytes": int(info["bytes"]),
            "version": int(info["version"]),
            "imports": int(info["imports"]),
            "has_simd128": bool(info["has_simd128"]),
            "exports": info["exports"],
        },
        "chains": n_chains,
        "steps_per_chain": n_steps,
        "total_thoughts": total_thoughts,
        "parity": {
            "max_abs_err_logits": max_err_logits,
            "max_abs_err_hn_out": max_err_hn,
            "max_abs_err_delta": max_err_delta,
            "max_abs_err_margin": max_err_margin,
            "max_abs_err_r_cert_global": max_err_r_cert,
            "argmax_match": argmax_match,
            "argmax_total": total_thoughts,
            "tolerance": 1e-4,
        },
        "proof_of_thought": {
            "honest_pass": int(raw_out["honest_pass"]),
            "honest_total": int(raw_out["honest_total"]),
            "oracle_exact_match": proof_oracle_match,
            "oracle_total": total_thoughts,
            "tamper_detected": tamper_detected,
            "tamper_total": tamper_total,
            "false_accepts": tamper_total - tamper_detected,
            "tamper_breakdown": tamper_stats,
        },
        "perf": {
            "median_us_per_thought": round(median_step_us, 4),
            "median_us_per_verify": round(median_verify_us, 4),
            "min_us_per_thought": round(float(min(raw_out["step_samples_us"])), 4),
            "max_us_per_thought": round(float(max(raw_out["step_samples_us"])), 4),
        },
    }

    assert max_err_logits < 1e-4, f"logits err {max_err_logits} >= 1e-4"
    assert max_err_hn < 1e-4, f"hn_out err {max_err_hn} >= 1e-4"
    assert max_err_delta < 1e-4, f"delta err {max_err_delta} >= 1e-4"
    assert max_err_r_cert < 1e-4, f"r_cert_global err {max_err_r_cert} >= 1e-4"
    assert argmax_match == total_thoughts, f"argmax match {argmax_match}/{total_thoughts}"
    assert proof_oracle_match == total_thoughts, f"oracle match {proof_oracle_match}/{total_thoughts}"
    assert raw_out["honest_pass"] == total_thoughts, f"honest pass {raw_out['honest_pass']}/{total_thoughts}"
    assert tamper_detected == tamper_total == 64, f"tamper {tamper_detected}/{tamper_total}"
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="WASM32 SIMD128 Proof-of-Thought benchmark & verifier")
    ap.add_argument("--json", dest="json_path", type=str, default=None, help="Output JSON path")
    args = ap.parse_args()

    res = run_benchmark()
    text = json.dumps(res, indent=2)
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
