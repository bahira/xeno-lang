#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freestanding 0-import WASM32 SIMD128 Fiat-Shamir PoT v2 verification & benchmark harness."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import xlc_core  # noqa: E402

D = 64
V = 32
EPS = np.float32(1e-5)
QSCALE = np.float32(1024.0)
M61 = (1 << 61) - 1
MAX_WASM_BYTES = 25 * 1024
XL_PATH = ROOT / "examples" / "proof_of_thought_v2_wasm.xl"
DOCS_WASM_PATH = ROOT / "docs" / "assets" / "xeno_pot_v2.wasm"


def round_to_i32_f32(x: float | np.float32) -> int:
    """Symmetric half-away-from-zero rounding in FP32 matching proof_of_thought_v2_wasm.xl."""
    xf = np.float32(x)
    half = np.float32(0.5)
    if xf >= np.float32(0.0):
        return int(np.float32(xf + half))
    return -int(np.float32(np.float32(-xf) + half))


def pack_msg_words_be(msg: bytes, *, dirty_tail: bool = False) -> list[int]:
    """Pack up to 64 bytes big-endian into 16 u32 words."""
    assert len(msg) <= 64
    buf = bytearray(64)
    buf[: len(msg)] = msg
    if dirty_tail and len(msg) < 64:
        # Fill unused bytes past msg length to prove kernel masks stale trailing bits.
        for i in range(len(msg), 64):
            buf[i] = 0xAA
    return list(struct.unpack(">16I", bytes(buf)))


def sha256_words_be(data: bytes) -> list[int]:
    """Exact FIPS 180-4 SHA-256 digest as 8 big-endian u32 words."""
    return list(struct.unpack(">8I", hashlib.sha256(data).digest()))


def sha256_commit_weights_oracle(w_emb_q: np.ndarray) -> list[int]:
    """Oracle for pot_v2_commit_weights: row-major V*D i32 two's-complement big-endian."""
    arr = np.asarray(w_emb_q, dtype=">i4")
    assert arr.shape == (V, D)
    return sha256_words_be(arr.tobytes())


def sha256_transcript_oracle(
    prev_commit: list[int],
    w_commit: list[int],
    nonce_u32: list[int],
    y1: int,
    hn_q: list[int],
    y_m61: list[int],
) -> list[int]:
    """Oracle for SHA-256(prev_commit || w_commit || nonce || y1 || hn_q || y_m61)."""
    buf = bytearray()
    for w in prev_commit:
        buf += struct.pack(">I", int(w) & 0xFFFFFFFF)
    for w in w_commit:
        buf += struct.pack(">I", int(w) & 0xFFFFFFFF)
    for w in nonce_u32:
        buf += struct.pack(">I", int(w) & 0xFFFFFFFF)
    buf += struct.pack(">I", int(y1) & 0xFFFFFFFF)
    for x in hn_q:
        buf += struct.pack(">i", int(x))
    for y in y_m61:
        buf += struct.pack(">Q", int(y))
    return sha256_words_be(bytes(buf))


def derive_challenges_oracle(commit_words: list[int]) -> tuple[int, int]:
    """Derive dual non-zero Fiat-Shamir challenges (r1, r2) in F_{M61}^*."""
    r1_raw = ((int(commit_words[0]) & 0xFFFFFFFF) << 32) | (int(commit_words[1]) & 0xFFFFFFFF)
    r2_raw = ((int(commit_words[2]) & 0xFFFFFFFF) << 32) | (int(commit_words[3]) & 0xFFFFFFFF)
    r1 = (r1_raw % (M61 - 1)) + 1
    r2 = (r2_raw % (M61 - 1)) + 1
    return r1, r2


def numpy_pot_v2_step_ref(
    h_in: np.ndarray,
    w_proj: np.ndarray,
    w_emb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    """FP32 NumPy reference matching residual + RMSNorm + LM-head + global Cauchy-Schwarz radius."""
    h_in = np.asarray(h_in, dtype=np.float32)
    w_proj = np.asarray(w_proj, dtype=np.float32)
    w_emb = np.asarray(w_emb, dtype=np.float32)

    raw = (h_in + (w_proj @ h_in)).astype(np.float32)
    ss = np.float32(np.sum(raw * raw, dtype=np.float32))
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


def python_pot_v2_oracle(
    hn_out: np.ndarray,
    w_emb: np.ndarray,
    y1: int,
    prev_commit: list[int],
    w_commit: list[int],
    nonce_u32: list[int],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Exact oracle returning (hn_q, y_m61, commit_words, freivalds=[r1, r2, lhs1, lhs2])."""
    hn_q = [round_to_i32_f32(hn_out[j] * QSCALE) for j in range(D)]
    hn_m = [x % M61 for x in hn_q]
    y_m61: list[int] = []
    for k in range(V):
        acc = 0
        for j in range(D):
            wq = round_to_i32_f32(w_emb[k, j] * QSCALE)
            acc = (acc + (wq % M61) * hn_m[j]) % M61
        y_m61.append(acc)
    commit_words = sha256_transcript_oracle(prev_commit, w_commit, nonce_u32, y1, hn_q, y_m61)
    r1, r2 = derive_challenges_oracle(commit_words)
    lhs1 = 0
    lhs2 = 0
    r1_pow = 1
    r2_pow = 1
    for k in range(V):
        lhs1 = (lhs1 + r1_pow * y_m61[k]) % M61
        lhs2 = (lhs2 + r2_pow * y_m61[k]) % M61
        r1_pow = (r1_pow * r1) % M61
        r2_pow = (r2_pow * r2) % M61
    return hn_q, y_m61, commit_words, [r1, r2, lhs1, lhs2]


def compile_pot_v2_wasm(out_wasm: Path) -> dict[str, Any]:
    """Compile examples/proof_of_thought_v2_wasm.xl via xlc_core.compile_wasm_program."""
    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    src = XL_PATH.read_text(encoding="utf-8")
    prog = xlc_core.Parser(xlc_core.lex(src)).parse()
    info = xlc_core.compile_wasm_program(prog, str(out_wasm))
    assert info["imports"] == 0, f"expected 0 imports, got {info['imports']}"
    assert info["has_simd128"] is True, "expected has_simd128 == True"
    assert info["bytes"] < MAX_WASM_BYTES, f"WASM size {info['bytes']} >= {MAX_WASM_BYTES}"
    return info


def _build_node_script() -> str:
    return r"""
import fs from 'node:fs';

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

ex.xl_wasm_reset();
const pDigest = ex.xl_wasm_alloc(align8(8 * 4));
const pMsgWords = ex.xl_wasm_alloc(align8(16 * 4));
const pLogits = ex.xl_wasm_alloc(align8(V * 4));
const pHnOut = ex.xl_wasm_alloc(align8(D * 4));
const pCertOut = ex.xl_wasm_alloc(align8(4 * 4));
const pYM61 = ex.xl_wasm_alloc(align8(V * 8));
const pCommitOut = ex.xl_wasm_alloc(align8(8 * 4));
const pFreivOut = ex.xl_wasm_alloc(align8(4 * 8));
const pHIn = ex.xl_wasm_alloc(align8(D * 4));
const pWProj = ex.xl_wasm_alloc(align8(D * D * 4));
const pWEmb = ex.xl_wasm_alloc(align8(V * D * 4));
const pWEmbQ = ex.xl_wasm_alloc(align8(V * D * 4));
const pHnQ = ex.xl_wasm_alloc(align8(D * 4));
const pPrevCommit = ex.xl_wasm_alloc(align8(8 * 4));
const pWCommit = ex.xl_wasm_alloc(align8(8 * 4));
const pNonce = ex.xl_wasm_alloc(align8(2 * 4));
const pNonceBad = ex.xl_wasm_alloc(align8(2 * 4));
const pPrevBad = ex.xl_wasm_alloc(align8(8 * 4));
const pFreivClaim = ex.xl_wasm_alloc(align8(4 * 8));
const pCommitClaim = ex.xl_wasm_alloc(align8(8 * 4));
const pWCommitBad = ex.xl_wasm_alloc(align8(8 * 4));

const buf = ex.memory.buffer;
const digestView = new Uint32Array(buf, pDigest, 8);
const msgWordsView = new Uint32Array(buf, pMsgWords, 16);
const logitsView = new Float32Array(buf, pLogits, V);
const hnOutView = new Float32Array(buf, pHnOut, D);
const certView = new Float32Array(buf, pCertOut, 4);
const yM61View = new BigUint64Array(buf, pYM61, V);
const commitOutView = new Uint32Array(buf, pCommitOut, 8);
const freivOutView = new BigUint64Array(buf, pFreivOut, 4);
const hInView = new Float32Array(buf, pHIn, D);
const wProjView = new Float32Array(buf, pWProj, D * D);
const wEmbView = new Float32Array(buf, pWEmb, V * D);
const wEmbQView = new Int32Array(buf, pWEmbQ, V * D);
const hnQView = new Int32Array(buf, pHnQ, D);
const prevCommitView = new Uint32Array(buf, pPrevCommit, 8);
const wCommitView = new Uint32Array(buf, pWCommit, 8);
const nonceView = new Uint32Array(buf, pNonce, 2);
const nonceBadView = new Uint32Array(buf, pNonceBad, 2);
const prevBadView = new Uint32Array(buf, pPrevBad, 8);
const freivClaimView = new BigUint64Array(buf, pFreivClaim, 4);
const commitClaimView = new Uint32Array(buf, pCommitClaim, 8);
const wCommitBadView = new Uint32Array(buf, pWCommitBad, 8);

const f32Tmp = new Float32Array(1);
function roundToI32F32(x) {
  f32Tmp[0] = x;
  const v = f32Tmp[0];
  if (v >= 0) {
    f32Tmp[0] = v + 0.5;
    return Math.trunc(f32Tmp[0]) | 0;
  }
  f32Tmp[0] = (-v) + 0.5;
  return (-Math.trunc(f32Tmp[0])) | 0;
}

// 1. FIPS 180-4 SHA-256 single-block KATs
const shaBlockResults = [];
for (const kv of payload.sha_block_kats) {
  msgWordsView.set(kv.words);
  ex.xl_pot_v2_sha256_block(pDigest, pMsgWords, kv.len >>> 0);
  shaBlockResults.push({
    name: kv.name,
    got: Array.from(digestView),
  });
}

// 2. Multi-block weight commitment KATs (8192B = 128 x 64B blocks)
const shaWeightResults = [];
for (const wk of payload.sha_weight_kats) {
  wEmbQView.set(wk.w_emb_q);
  ex.xl_pot_v2_commit_weights(pDigest, pWEmbQ);
  shaWeightResults.push({
    name: wk.name,
    got: Array.from(digestView),
  });
}

// 3. Honest 64 chains x 4 steps = 256 proofs + 6 adversarial suites x 16 = 96 attacks
const chains = payload.chains;
const nChains = chains.length;
const nSteps = chains[0].nonces.length;

let honestPass = 0;
let honestTotal = 0;
const results = [];

const attackStats = {
  hn_q: { rejected: 0, total: 0 },
  w_emb_q: { rejected: 0, total: 0 },
  y_m61: { rejected: 0, total: 0 },
  nonce_u32: { rejected: 0, total: 0 },
  prev_commit: { rejected: 0, total: 0 },
  adaptive_replay: { rejected: 0, total: 0 },
};

const bonusChecks = {
  non_canonical_y_m61_rejected: 0,
  non_canonical_y_m61_total: 0,
  tampered_y1_rejected: 0,
  tampered_y1_total: 0,
  tampered_w_commit_rejected: 0,
  tampered_w_commit_total: 0,
  tampered_freivalds_rejected: 0,
  tampered_freivalds_total: 0,
};

for (let c = 0; c < nChains; c++) {
  const chn = chains[c];
  wProjView.set(chn.w_proj);
  wEmbView.set(chn.w_emb);
  for (let i = 0; i < V * D; i++) {
    wEmbQView[i] = roundToI32F32(wEmbView[i] * 1024.0);
  }
  ex.xl_pot_v2_commit_weights(pWCommit, pWEmbQ);
  const wCommitSaved = Array.from(wCommitView);

  hInView.set(chn.h0);
  prevCommitView.set(chn.prev_commit0);

  const chainSteps = [];
  for (let s = 0; s < nSteps; s++) {
    const stepPrev = Array.from(prevCommitView);
    const stepNonce = chn.nonces[s];
    nonceView.set(stepNonce);

    ex.xl_pot_v2_step_prove(
      pLogits, pHnOut, pCertOut, pYM61, pCommitOut, pFreivOut,
      pHIn, pWProj, pWEmb, pPrevCommit, pWCommit, pNonce
    );

    const logits = Array.from(logitsView);
    const hnOut = Array.from(hnOutView);
    const cert = Array.from(certView);
    const y1 = (cert[0] | 0) >>> 0;
    const commit = Array.from(commitOutView);
    const freiv = [
      freivOutView[0], freivOutView[1], freivOutView[2], freivOutView[3]
    ];

    for (let j = 0; j < D; j++) {
      hnQView[j] = roundToI32F32(hnOut[j] * 1024.0);
    }
    commitClaimView.set(commit);
    freivClaimView.set(freiv);

    const okHonest = ex.xl_pot_v2_verify(
      pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce,
      y1, pCommitClaim, pFreivClaim
    );
    honestTotal += 1;
    if (okHonest === 1n) honestPass += 1;

    // On step 0 of first 16 chains, execute ALL 6 adversarial forgery suites (6 x 16 = 96 attacks).
    if (s === 0 && c < 16) {
      const lane = (c * 5) % D;
      const row = (c * 3) % V;
      const bitPos = c % 31;

      // (1) Flip 1 bit in hn_q
      {
        const orig = hnQView[lane];
        hnQView[lane] = orig ^ (1 << (bitPos % 16));
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        hnQView[lane] = orig;
        attackStats.hn_q.total += 1;
        if (ok === 0n) attackStats.hn_q.rejected += 1;
      }
      // (2) Flip 1 bit in w_emb_q
      {
        const idx = row * D + lane;
        const orig = wEmbQView[idx];
        wEmbQView[idx] = orig ^ (1 << (bitPos % 16));
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        wEmbQView[idx] = orig;
        attackStats.w_emb_q.total += 1;
        if (ok === 0n) attackStats.w_emb_q.rejected += 1;
      }
      // (3) Flip 1 bit in y_m61
      {
        const orig = yM61View[row];
        yM61View[row] = orig ^ (1n << BigInt(c % 60));
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        yM61View[row] = orig;
        attackStats.y_m61.total += 1;
        if (ok === 0n) attackStats.y_m61.rejected += 1;
      }
      // (4) Flip 1 bit in nonce_u32
      {
        nonceBadView.set(stepNonce);
        nonceBadView[c % 2] ^= (1 << bitPos);
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonceBad, y1, pCommitClaim, pFreivClaim);
        attackStats.nonce_u32.total += 1;
        if (ok === 0n) attackStats.nonce_u32.rejected += 1;
      }
      // (5) Flip 1 bit in prev_commit
      {
        prevBadView.set(stepPrev);
        prevBadView[c % 8] ^= (1 << bitPos);
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevBad, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        attackStats.prev_commit.total += 1;
        if (ok === 0n) attackStats.prev_commit.rejected += 1;
      }
      // (6) Adaptive replay with fresh verifier nonce'
      {
        nonceBadView.set(chn.replay_nonce);
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonceBad, y1, pCommitClaim, pFreivClaim);
        attackStats.adaptive_replay.total += 1;
        if (ok === 0n) attackStats.adaptive_replay.rejected += 1;
      }

      // Bonus invariant checks
      {
        const orig = yM61View[row];
        yM61View[row] = orig + M61;
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        yM61View[row] = orig;
        bonusChecks.non_canonical_y_m61_total += 1;
        if (ok === 0n) bonusChecks.non_canonical_y_m61_rejected += 1;
      }
      {
        const badY1 = (y1 + 1) % V;
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, badY1, pCommitClaim, pFreivClaim);
        bonusChecks.tampered_y1_total += 1;
        if (ok === 0n) bonusChecks.tampered_y1_rejected += 1;
      }
      {
        wCommitBadView.set(wCommitSaved);
        wCommitBadView[c % 8] ^= 1;
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommitBad, pNonce, y1, pCommitClaim, pFreivClaim);
        bonusChecks.tampered_w_commit_total += 1;
        if (ok === 0n) bonusChecks.tampered_w_commit_rejected += 1;
      }
      {
        const fi = c % 4;
        const orig = freivClaimView[fi];
        freivClaimView[fi] = orig ^ 1n;
        const ok = ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, y1, pCommitClaim, pFreivClaim);
        freivClaimView[fi] = orig;
        bonusChecks.tampered_freivalds_total += 1;
        if (ok === 0n) bonusChecks.tampered_freivalds_rejected += 1;
      }
    }

    chainSteps.push({
      logits,
      hn_out: hnOut,
      cert,
      y_m61: Array.from(yM61View, (x) => x.toString()),
      commit,
      freivalds: freiv.map((x) => x.toString()),
      w_commit: wCommitSaved,
      ok_honest: okHonest === 1n ? 1 : 0,
    });

    // Advance chain
    hInView.set(hnOutView);
    prevCommitView.set(commitOutView);
  }
  results.push(chainSteps);
}

// 4. Latency microbenchmark
wProjView.set(chains[0].w_proj);
wEmbView.set(chains[0].w_emb);
for (let i = 0; i < V * D; i++) {
  wEmbQView[i] = roundToI32F32(wEmbView[i] * 1024.0);
}
ex.xl_pot_v2_commit_weights(pWCommit, pWEmbQ);
hInView.set(chains[0].h0);
prevCommitView.set(chains[0].prev_commit0);
nonceView.set(chains[0].nonces[0]);

for (let i = 0; i < 32; i++) {
  ex.xl_pot_v2_step_prove(
    pLogits, pHnOut, pCertOut, pYM61, pCommitOut, pFreivOut,
    pHIn, pWProj, pWEmb, pPrevCommit, pWCommit, pNonce
  );
}
for (let j = 0; j < D; j++) hnQView[j] = roundToI32F32(hnOutView[j] * 1024.0);
const benchY1 = (certView[0] | 0) >>> 0;
commitClaimView.set(commitOutView);
freivClaimView.set(freivOutView);
for (let i = 0; i < 32; i++) {
  ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, benchY1, pCommitClaim, pFreivClaim);
}

const batch = 64;
const repeats = 21;
const proveSamplesUs = [];
const verifySamplesUs = [];
let sink = 0n;

for (let r = 0; r < repeats; r++) {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < batch; i++) {
    ex.xl_pot_v2_step_prove(
      pLogits, pHnOut, pCertOut, pYM61, pCommitOut, pFreivOut,
      pHIn, pWProj, pWEmb, pPrevCommit, pWCommit, pNonce
    );
  }
  const t1 = process.hrtime.bigint();
  proveSamplesUs.push(Number(t1 - t0) / 1000.0 / batch);
}

for (let j = 0; j < D; j++) hnQView[j] = roundToI32F32(hnOutView[j] * 1024.0);
const bY1 = (certView[0] | 0) >>> 0;
commitClaimView.set(commitOutView);
freivClaimView.set(freivOutView);

for (let r = 0; r < repeats; r++) {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < batch; i++) {
    sink ^= ex.xl_pot_v2_verify(pHnQ, pYM61, pWEmbQ, pPrevCommit, pWCommit, pNonce, bY1, pCommitClaim, pFreivClaim);
  }
  const t1 = process.hrtime.bigint();
  verifySamplesUs.push(Number(t1 - t0) / 1000.0 / batch);
}

fs.writeFileSync(outPath, JSON.stringify({
  node_version: process.version,
  sha_block_results: shaBlockResults,
  sha_weight_results: shaWeightResults,
  honest_pass: honestPass,
  honest_total: honestTotal,
  attack_stats: attackStats,
  bonus_checks: bonusChecks,
  prove_samples_us: proveSamplesUs,
  verify_samples_us: verifySamplesUs,
  verify_sink: sink.toString(),
  results,
}));
"""


def run_benchmark(
    n_chains: int = 64,
    n_steps: int = 4,
    seed: int = 20261231,
    write_docs_wasm: bool = False,
) -> dict[str, Any]:
    ok_wasm, detail = xlc_core.has_wasm_toolchain()
    if not ok_wasm:
        raise RuntimeError(f"WASM toolchain unavailable: {detail}")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("node not found on PATH")

    rng = np.random.default_rng(seed)

    # Single-block SHA-256 KATs (0..64B, including dirty trailing bytes past length)
    sha_block_specs = [
        ("empty_0B", b"", False),
        ("abc_3B", b"abc", True),
        ("abcd_4B", b"abcd", False),
        ("fox_43B", b"The quick brown fox jumps over the lazy dog", True),
        ("pad_55B", b"a" * 55, True),
        ("two_block_56B", b"b" * 56, False),
        ("exact_64B", bytes(range(64)), False),
    ]
    sha_block_kats = [
        {
            "name": name,
            "len": len(msg),
            "words": pack_msg_words_be(msg, dirty_tail=dirty),
            "expected": sha256_words_be(msg),
        }
        for name, msg, dirty in sha_block_specs
    ]

    # Multi-block weight commitment KATs (8192 bytes = 128 x 64B = 64 x 128B blocks)
    w_zero = np.zeros((V, D), dtype=np.int32)
    w_seq = np.arange(-(V * D // 2), V * D // 2, dtype=np.int32).reshape(V, D)
    w_extremes = rng.integers(-100000, 100000, size=(V, D), dtype=np.int32)
    w_extremes[0, 0] = -2147483648
    w_extremes[V - 1, D - 1] = 2147483647
    sha_weight_kats = [
        {"name": "zeros_8192B", "w_emb_q": w_zero.ravel().tolist(), "expected": sha256_commit_weights_oracle(w_zero)},
        {"name": "signed_seq_8192B", "w_emb_q": w_seq.ravel().tolist(), "expected": sha256_commit_weights_oracle(w_seq)},
        {"name": "extremes_8192B", "w_emb_q": w_extremes.ravel().tolist(), "expected": sha256_commit_weights_oracle(w_extremes)},
    ]

    # 64 chains x 4 steps = 256 honest proofs
    chains: list[dict[str, Any]] = []
    chains_np: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[list[int]]]] = []
    for c in range(n_chains):
        w_proj = (rng.standard_normal((D, D)) * (0.35 / math.sqrt(D))).astype(np.float32)
        w_emb = (rng.standard_normal((V, D)) * (1.0 / math.sqrt(D))).astype(np.float32)
        h0 = rng.standard_normal(D).astype(np.float32)
        h0 /= np.float32(math.sqrt(float(np.mean(h0 * h0)) + 1e-5))
        prev_commit0 = [int(x) for x in rng.integers(0, 1 << 32, size=8, dtype=np.uint64)]
        nonces = [[int(x) for x in rng.integers(0, 1 << 32, size=2, dtype=np.uint64)] for _ in range(n_steps)]
        replay_nonce = [nonces[0][0] ^ 0xA5A5A5A5, nonces[0][1] ^ 0x5A5A5A5A]
        if replay_nonce == nonces[0]:
            replay_nonce[0] ^= 1
        chains.append({
            "w_proj": w_proj.ravel().tolist(),
            "w_emb": w_emb.ravel().tolist(),
            "h0": h0.tolist(),
            "prev_commit0": prev_commit0,
            "nonces": nonces,
            "replay_nonce": replay_nonce,
        })
        chains_np.append((w_proj, w_emb, h0, prev_commit0, nonces))

    tmp_dir = Path(tempfile.mkdtemp(prefix="xl_wasm_pot_v2_"))
    try:
        wasm_path = DOCS_WASM_PATH if write_docs_wasm else (tmp_dir / "xeno_pot_v2.wasm")
        info = compile_pot_v2_wasm(wasm_path)

        payload_path = tmp_dir / "payload.json"
        out_path = tmp_dir / "out.json"
        js_path = tmp_dir / "run_pot_v2.mjs"

        payload_path.write_text(json.dumps({
            "D": D,
            "V": V,
            "wasm_path": str(wasm_path),
            "sha_block_kats": [{"name": k["name"], "len": k["len"], "words": k["words"]} for k in sha_block_kats],
            "sha_weight_kats": [{"name": k["name"], "w_emb_q": k["w_emb_q"]} for k in sha_weight_kats],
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

    # Verify SHA-256 KATs
    sha_block_pass = 0
    for spec, res in zip(sha_block_kats, raw_out["sha_block_results"]):
        if res["got"] == spec["expected"]:
            sha_block_pass += 1
        else:
            raise AssertionError(f"SHA-256 block KAT failed for {spec['name']}: got={res['got']} exp={spec['expected']}")

    sha_weight_pass = 0
    for spec, res in zip(sha_weight_kats, raw_out["sha_weight_results"]):
        if res["got"] == spec["expected"]:
            sha_weight_pass += 1
        else:
            raise AssertionError(f"SHA-256 weight KAT failed for {spec['name']}: got={res['got']} exp={spec['expected']}")

    # Verify all 256 honest proof steps against FP32 NumPy + SHA-256 + M61 oracles
    max_err_logits = 0.0
    max_err_hn = 0.0
    max_err_delta = 0.0
    max_err_margin = 0.0
    max_err_r_cert = 0.0
    argmax_match = 0
    w_commit_match = 0
    witness_match = 0
    commit_match = 0
    freivalds_match = 0
    challenges_nonzero_distinct = 0
    total_thoughts = n_chains * n_steps

    for c in range(n_chains):
        w_proj, w_emb, h0, prev_commit0, nonces = chains_np[c]
        w_emb_q = np.vectorize(round_to_i32_f32)(w_emb * QSCALE).astype(np.int32)
        exp_w_commit = sha256_commit_weights_oracle(w_emb_q)
        h_cur = h0.copy()
        prev_c_wasm = list(prev_commit0)

        for s in range(n_steps):
            got = raw_out["results"][c][s]
            got_logits = np.asarray(got["logits"], dtype=np.float32)
            got_hn = np.asarray(got["hn_out"], dtype=np.float32)
            got_y1_f, got_margin, got_delta, got_r_cert = got["cert"]
            got_y1 = int(got_y1_f)
            got_y_m61 = [int(x) for x in got["y_m61"]]
            got_commit = [int(x) for x in got["commit"]]
            got_freiv = [int(x) for x in got["freivalds"]]
            got_w_commit = [int(x) for x in got["w_commit"]]

            ref_logits, ref_hn, ref_y1, ref_margin, ref_delta, ref_r_cert = numpy_pot_v2_step_ref(
                h_cur, w_proj, w_emb
            )
            max_err_logits = max(max_err_logits, float(np.max(np.abs(got_logits - ref_logits))))
            max_err_hn = max(max_err_hn, float(np.max(np.abs(got_hn - ref_hn))))
            max_err_delta = max(max_err_delta, abs(got_delta - ref_delta))
            max_err_margin = max(max_err_margin, abs(got_margin - ref_margin))
            max_err_r_cert = max(max_err_r_cert, abs(got_r_cert - ref_r_cert))
            if got_y1 == ref_y1:
                argmax_match += 1

            if got_w_commit == exp_w_commit:
                w_commit_match += 1

            _, exp_y_m61, exp_commit, exp_freiv = python_pot_v2_oracle(
                got_hn, w_emb, got_y1, prev_c_wasm, exp_w_commit, nonces[s]
            )
            if got_y_m61 == exp_y_m61:
                witness_match += 1
            if got_commit == exp_commit:
                commit_match += 1
            if got_freiv == exp_freiv:
                freivalds_match += 1
            if got_freiv[0] != 0 and got_freiv[1] != 0 and got_freiv[0] != got_freiv[1] and got_freiv[0] < M61 and got_freiv[1] < M61:
                challenges_nonzero_distinct += 1

            h_cur = ref_hn
            prev_c_wasm = got_commit

    attack_stats = raw_out["attack_stats"]
    attack_rejected = sum(v["rejected"] for v in attack_stats.values())
    attack_total = sum(v["total"] for v in attack_stats.values())
    median_prove_us = float(statistics.median(raw_out["prove_samples_us"]))
    median_verify_us = float(statistics.median(raw_out["verify_samples_us"]))

    result = {
        "schema": "xeno.wasm.pot.v2.fiat_shamir",
        "kernel": str(XL_PATH.relative_to(ROOT)),
        "wasm_artifact": str(DOCS_WASM_PATH.relative_to(ROOT)) if write_docs_wasm else None,
        "node_version": raw_out["node_version"],
        "dims": {"D": D, "V": V, "qscale": float(QSCALE), "eps": float(EPS), "field_prime": str(M61)},
        "wasm": {
            "bytes": int(info["bytes"]),
            "max_bytes": MAX_WASM_BYTES,
            "version": int(info["version"]),
            "imports": int(info["imports"]),
            "has_simd128": bool(info["has_simd128"]),
            "exports": info["exports"],
        },
        "sha256_kat": {
            "single_block_pass": sha_block_pass,
            "single_block_total": len(sha_block_kats),
            "multi_block_weights_pass": sha_weight_pass,
            "multi_block_weights_total": len(sha_weight_kats),
            "transcript_588B_pass": commit_match,
            "transcript_588B_total": total_thoughts,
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
        "proof_of_thought_v2": {
            "honest_pass": int(raw_out["honest_pass"]),
            "honest_total": int(raw_out["honest_total"]),
            "w_commit_exact_match": w_commit_match,
            "witness_exact_match": witness_match,
            "commit_exact_match": commit_match,
            "freivalds_exact_match": freivalds_match,
            "challenges_nonzero_distinct": challenges_nonzero_distinct,
            "oracle_total": total_thoughts,
            "forgery_rejected": attack_rejected,
            "forgery_total": attack_total,
            "false_accepts": attack_total - attack_rejected,
            "forgery_breakdown": attack_stats,
            "bonus_checks": raw_out["bonus_checks"],
        },
        "perf": {
            "median_us_per_prove": round(median_prove_us, 4),
            "median_us_per_verify": round(median_verify_us, 4),
            "min_us_per_prove": round(float(min(raw_out["prove_samples_us"])), 4),
            "max_us_per_prove": round(float(max(raw_out["prove_samples_us"])), 4),
            "min_us_per_verify": round(float(min(raw_out["verify_samples_us"])), 4),
            "max_us_per_verify": round(float(max(raw_out["verify_samples_us"])), 4),
        },
    }

    assert max_err_logits <= 1e-4, f"logits err {max_err_logits} > 1e-4"
    assert max_err_hn <= 1e-4, f"hn_out err {max_err_hn} > 1e-4"
    assert max_err_delta <= 1e-4, f"delta err {max_err_delta} > 1e-4"
    assert max_err_margin <= 1e-4, f"margin err {max_err_margin} > 1e-4"
    assert max_err_r_cert <= 1e-4, f"r_cert_global err {max_err_r_cert} > 1e-4"
    assert argmax_match == total_thoughts, f"argmax {argmax_match}/{total_thoughts}"
    assert w_commit_match == total_thoughts, f"w_commit {w_commit_match}/{total_thoughts}"
    assert witness_match == total_thoughts, f"witness {witness_match}/{total_thoughts}"
    assert commit_match == total_thoughts, f"commit {commit_match}/{total_thoughts}"
    assert freivalds_match == total_thoughts, f"freivalds {freivalds_match}/{total_thoughts}"
    assert raw_out["honest_pass"] == total_thoughts, f"honest {raw_out['honest_pass']}/{total_thoughts}"
    assert attack_rejected == attack_total == 96, f"forgery {attack_rejected}/{attack_total}"
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="WASM32 SIMD128 Fiat-Shamir PoT v2 verifier & benchmark")
    ap.add_argument("--write-docs-wasm", action="store_true", help="Write compiled binary to docs/assets/xeno_pot_v2.wasm")
    ap.add_argument("--json", dest="json_path", type=str, default=None, help="Output JSON path")
    args = ap.parse_args()

    res = run_benchmark(write_docs_wasm=args.write_docs_wasm)
    text = json.dumps(res, indent=2)
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
