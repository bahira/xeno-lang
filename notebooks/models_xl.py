#!/usr/bin/env python3
"""Run a real small transformer through XL, one token at a time.

Builds an XL decoder (RMSNorm, RoPE, GQA attention with a KV cache, SwiGLU)
specialized to a model config, compiles it with `xlc` to a shared library,
feeds it a Hugging Face checkpoint and compares it with the reference.

    python notebooks/models_xl.py --self-test
        tiny random config, XL vs a numpy reference (no download, no torch)

    python notebooks/models_xl.py --hf Qwen/Qwen2.5-0.5B-Instruct
        real checkpoint, XL vs transformers (needs torch + transformers)

The weight layout is one flat f32 array, documented by `layout()`; the same
layout drives the XL constants, the numpy reference and the HF mapping, so a
shape mistake fails the parity check instead of silently shifting weights.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import xlc  # noqa: E402


def f32_to_bf16_u16(x: np.ndarray, *, chunk: int = 4_194_304) -> np.ndarray:
    """Exact IEEE round-to-nearest-even f32 -> bf16 (u16 bits), matching xl_f32_to_bf16.

    Processes large arrays in bounded-RAM chunks to avoid multi-GiB temporary copies.
    """
    arr = np.asarray(x, dtype=np.float32)
    shape = arr.shape
    flat = np.ascontiguousarray(arr).ravel()
    u = flat.view(np.uint32)
    out = np.empty(u.size, dtype=np.uint16)
    c = max(int(chunk), 1)
    with np.errstate(over="ignore"):
        for start in range(0, u.size, c):
            sl = u[start:start + c]
            nan = (
                ((sl & np.uint32(0x7F800000)) == np.uint32(0x7F800000))
                & ((sl & np.uint32(0x007FFFFF)) != np.uint32(0))
            )
            rne = (sl + np.uint32(0x7FFF) + ((sl >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
            qnan = (sl >> np.uint32(16)) | np.uint32(0x0040)
            out[start:start + c] = np.where(nan, qnan, rne).astype(np.uint16)
    return out.reshape(shape)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    """Exact bf16 (u16 bits) -> f32."""
    return (np.ascontiguousarray(u, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _tensors_tied(a, b) -> bool:
    """True when two torch tensors or numpy arrays share shape and identical values/storage."""
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return False
    if hasattr(a, "data_ptr") and hasattr(b, "data_ptr"):
        if a.data_ptr() == b.data_ptr() and getattr(a, "dtype", None) == getattr(b, "dtype", None):
            return True
    if hasattr(a, "equal"):
        return bool(a.equal(b))
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


@dataclass
class Config:
    name: str = "test"
    D: int = 32           # hidden
    NH: int = 2           # query heads
    NKV: int = 1          # kv heads
    HD: int = 16          # head dim
    FF: int = 64
    V: int = 32           # vocab
    NL: int = 2           # layers
    SMAX: int = 8         # max positions
    theta: float = 10000.0
    bias: bool = True     # q/k/v biases (Qwen2 family)
    tied: bool = False    # lm_head shares the embedding
    eps: float = 1e-6
    layer_types: tuple[str, ...] = ()   # per layer "attn" or "conv"; empty = all "attn"
    conv_k: int = 3                    # depthwise conv width (LFM2 conv_L_cache)
    conv_bias: bool = False            # biases in the conv block (in_proj/conv/out_proj)
    qk_norm: bool = False              # per-head RMSNorm on q and k before RoPE (LFM2)


def layer_types(c: Config) -> tuple[str, ...]:
    return c.layer_types or ("attn",) * c.NL


# --------------------------------------------------------------------------
# Layout: the single flat weight array, shared by XL, numpy and HF
# --------------------------------------------------------------------------

def layout(c: Config) -> dict:
    """Offsets (in floats) of every weight inside the flat array.

    tok_emb [V][D]
    per layer (type-dependent order, L[i] holds the absolute offsets):
      common  rms1 [D] ... rms2 [D], wgate [FF][D], wup [FF][D], wdown [D][FF]
      attn    wq [QD][D], wk [KV][D], wv [KV][D], wo [D][QD],
              (bq [QD], bk [KV], bv [KV]) if bias, (qn [HD], kn [HD]) if qk_norm
      conv    win [3D][D], wcv [D][K], wout [D][D],
              (bin [3D], bcv [D], bout [D]) if conv_bias
    rms [D], lm_head [V][D] (absent when tied: it reuses tok_emb)
    """
    QD = c.NH * c.HD
    KV = c.NKV * c.HD
    assert c.D > 0 and QD > 0 and KV > 0 and c.HD > 0 and c.HD % 2 == 0, "invalid D/NH/NKV/HD"
    assert 0 < c.NKV <= c.NH and c.NH % c.NKV == 0, "NH must be a multiple of NKV"
    B = 1 if c.bias else 0
    CB = 1 if c.conv_bias else 0
    K = max(c.conv_k, 1)
    off: dict = {"CK": K, "QD": QD}
    o = c.V * c.D
    off["EMB"] = 0
    layers = []
    for t in layer_types(c):
        li = {"R1": o}
        o += c.D
        if t == "attn":
            for name, n in (("WQ", QD * c.D), ("WK", KV * c.D), ("WV", KV * c.D), ("WO", c.D * QD),
                            ("BQ", B * QD), ("BK", B * KV), ("BV", B * KV),
                            ("QN", c.HD if c.qk_norm else 0), ("KN", c.HD if c.qk_norm else 0)):
                li[name] = o
                o += n
        else:
            for name, n in (("WIN", 3 * c.D * c.D), ("WCV", c.D * K), ("WOUT", c.D * c.D),
                            ("BIN", CB * 3 * c.D), ("BCV", CB * c.D), ("BOUT", CB * c.D)):
                li[name] = o
                o += n
        li["R2"] = o
        o += c.D
        for name, n in (("GATE", c.FF * c.D), ("UP", c.FF * c.D), ("DOWN", c.D * c.FF)):
            li[name] = o
            o += n
        layers.append(li)
    off["L"] = layers
    off["NORM"] = o
    off["LM"] = off["EMB"] if c.tied else off["NORM"] + c.D
    off["WT"] = off["NORM"] + c.D + (0 if c.tied else c.V * c.D)
    off["SCALE"] = 1.0 / np.sqrt(c.HD)
    off["G"] = c.NH // c.NKV
    return off


# --------------------------------------------------------------------------
# XL source
# --------------------------------------------------------------------------

_PREFILL_TB = 6


def _smax_pad(smax: int, tb: int = _PREFILL_TB) -> int:
    sp = ((smax + tb - 1) // tb) * tb
    if smax >= 16 and sp % 16 == 0:
        sp += tb
    return sp


TEMPLATE = r"""
// generated by notebooks/models_xl.py - decoder step for {name}
// one token at a time, KV cache in kc/vc, weights in one flat {wty} array w

const D: usize = {D}
const QD: usize = {QD}
const NH: usize = {NH}
const NKV: usize = {NKV}
const HD: usize = {HD}
const KV: usize = {KV}
const FF: usize = {FF}
const V: usize = {V}
const NL: usize = {NL}
const SMAX: usize = {SMAX}
const SMAX_P: usize = {SMAX_P}
const TB: usize = 6
const THETA: f32 = {theta}
const SCALE: f32 = {scale}
const G: usize = {G}
const EPS: f32 = {eps}
const HALF: usize = HD / 2

const EMB: usize = {EMB}
const NORM: usize = {NORM}
const LM: usize = {LM}
const WT: usize = {WT}
const CK: usize = {CK}
const CK1: usize = CK - 1
const W3: usize = 3 * D

fn rmsnorm(out: f32[D], x: f32[D], w: {wty}[WT], off: usize) -> void {{
  let s: f64 = 0.0
  for d in 0..D {{
    let xd: f64 = f64(x[d])
    s += xd * xd
  }}
  let rs: f32 = f32(sqrt(s / f64(D) + f64(EPS)))
  for d in 0..D {{ out[d] = x[d] / rs * {w_off_d} }}
}}

// RMSNorm of one head (LFM2 q/k norm): x at `xo`, weights at `off`, HD wide
fn rmsnorm_hd<S: usize>(x: f32[S], xo: usize, w: {wty}[WT], off: usize) -> void {{
  let s: f64 = 0.0
  for d in 0..HD {{
    let xd: f64 = f64(x[xo + d])
    s += xd * xd
  }}
  let rs: f32 = f32(sqrt(s / f64(HD) + f64(EPS)))
  for d in 0..HD {{ x[xo + d] = x[xo + d] / rs * {w_off_d} }}
}}

{matvec_def}

fn addb<M: usize>(x: f32[M], w: {wty}[WT], off: usize) -> void {{
  for i in 0..M {{ x[i] += {w_off_i} }}
}}

// rotary embedding tables for one token position (computed once across all layers)
fn rope_sincos(rcos: f32[HALF], rsin: f32[HALF], pos: usize) -> void {{
  for d in 0..HALF {{
    let inv: f32 = 1.0 / pow(THETA, f32(2 * d) / f32(HD))
    let ang: f32 = f32(pos) * inv
    rcos[d] = cos(ang)
    rsin[d] = sin(ang)
  }}
}}

// rotary embedding of one head: pairs (d, d + HD/2), HF rotate_half order
fn rope<S: usize>(x: f32[S], rcos: f32[HALF], rsin: f32[HALF], off: usize) -> void {{
  for d in 0..HALF {{
    let c: f32 = rcos[d]
    let s: f32 = rsin[d]
    let a: f32 = x[off + d]
    let b: f32 = x[off + d + HALF]
    x[off + d] = a * c - b * s
    x[off + d + HALF] = b * c + a * s
  }}
}}

fn attention(out: f32[QD], q: f32[QD], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
             layer: usize, npos: usize) -> void {{
  let s: f32[SMAX]
  for hh in 0..NH {{
    let kvh: usize = hh / G
    let ho: usize = hh * HD
    let ko: usize = kvh * HD
    for t in 0..npos {{
      let acc: f32 = 0.0
      for d in 0..HD {{ acc += q[ho + d] * kc[layer][t][ko + d] }}
      s[t] = acc * SCALE
    }}
    let mx: f32 = s[0]
    for t in 1..npos {{ if s[t] > mx {{ mx = s[t] }} }}
    let sum: f32 = 0.0
    for t in 0..npos {{
      s[t] = exp_fast(s[t] - mx)
      sum += s[t]
    }}
    let inv_sum: f32 = 1.0 / sum
    for d in 0..HD {{ out[ho + d] = 0.0 }}
    for t in 0..npos {{
      let st: f32 = s[t] * inv_sum
      for d in 0..HD {{ out[ho + d] += st * vc[layer][t][ko + d] }}
    }}
  }}
}}

@export
fn forward_hidden_vec(hn_out: f32[D], h_in: f32[D], pos: usize[1], w: {wty}[WT],
                      kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let h: f32[D]
  for d in 0..D {{ h[d] = h_in[d] }}
  let rcos: f32[HALF]
  let rsin: f32[HALF]
  rope_sincos(rcos, rsin, pos[0])
{body}
  let hn: f32[D]
  rmsnorm(hn, h, w, NORM)
  for d in 0..D {{ hn_out[d] = hn[d] }}
}}

fn forward_hidden(hn_out: f32[D], tok: usize[1], pos: usize[1], w: {wty}[WT],
                  kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let h_in: f32[D]
  for d in 0..D {{ h_in[d] = {w_emb} }}
  forward_hidden_vec(hn_out, h_in, pos, w, kc, vc, cc)
}}

@export
fn forward(logits: f32[V], hn_out: f32[D], tok: usize[1], pos: usize[1], w: {wty}[WT],
           kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  forward_hidden(hn_out, tok, pos, w, kc, vc, cc)
  matvec(logits, w, LM, hn_out)
}}

@export
fn forward_embed(logits: f32[V], hn_out: f32[D], h_in: f32[D], pos: usize[1], w: {wty}[WT],
                 kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  forward_hidden_vec(hn_out, h_in, pos, w, kc, vc, cc)
  matvec(logits, w, LM, hn_out)
}}

@export
fn lm_head_proj(logits: f32[V], hn_in: f32[D], w: {wty}[WT]) -> void {{
  matvec(logits, w, LM, hn_in)
}}

@export
fn think_latent(hn_out: f32[D], h_init: f32[D], start_pos: usize, n_steps: usize,
                w: {wty}[WT], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let cur: f32[D]
  for d in 0..D {{ cur[d] = h_init[d] }}
  if n_steps == 0 {{
    for d in 0..D {{ hn_out[d] = cur[d] }}
    return
  }}
  let pb: usize[1]
  for step in 0..n_steps {{
    pb[0] = start_pos + step
    forward_hidden_vec(hn_out, cur, pb, w, kc, vc, cc)
    for d in 0..D {{ cur[d] = hn_out[d] }}
  }}
}}

@export
fn think_latent_cert(logits: f32[V], hn_out: f32[D], k_out: usize[1],
                     h_init: f32[D], start_pos: usize, k_max: usize, alpha: f32,
                     w: {wty}[WT], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let cur: f32[D]
  for d in 0..D {{ cur[d] = h_init[d] }}
  k_out[0] = usize(0)
  lm_head_proj(logits, cur, w)
  let y1_prev: usize = 0
  let best_prev: f32 = logits[0]
  for vi in 1..V {{
    if logits[vi] > best_prev {{
      best_prev = logits[vi]
      y1_prev = vi
    }}
  }}
  if k_max == 0 {{
    for d in 0..D {{ hn_out[d] = cur[d] }}
    return
  }}
  let pb: usize[1]
  let alpha64: f64 = f64(alpha)
  for step in 0..k_max {{
    pb[0] = start_pos + step
    forward_hidden_vec(hn_out, cur, pb, w, kc, vc, cc)
    lm_head_proj(logits, hn_out, w)
    let d2: f64 = 0.0
    for d in 0..D {{
      let dh: f64 = f64(hn_out[d]) - f64(cur[d])
      d2 += dh * dh
    }}
    let delta: f64 = sqrt(d2)
    let y1: usize = 0
    let best_lg: f32 = logits[0]
    for vi in 1..V {{
      if logits[vi] > best_lg {{
        best_lg = logits[vi]
        y1 = vi
      }}
    }}
    let best_lg64: f64 = f64(best_lg)
    let r_cert: f64 = 0.0
    let has_r: usize = 0
    let y1_base: usize = LM + y1 * D
    for j in 0..V {{
      if j == y1 {{
        continue
      }}
      let j_base: usize = LM + j * D
      let dist2: f64 = 0.0
      for d in 0..D {{
        let dw: f64 = f64({w_y1}) - f64({w_j})
        dist2 += dw * dw
      }}
      let mj: f64 = best_lg64 - f64(logits[j])
      if dist2 <= 1e-30 {{
        if mj <= 0.0 {{
          r_cert = 0.0
          has_r = 1
          break
        }}
        continue
      }}
      let rj: f64 = mj / sqrt(dist2)
      if rj < 0.0 {{
        rj = 0.0
      }}
      if has_r == 0 || rj < r_cert {{
        r_cert = rj
        has_r = 1
      }}
    }}
    if has_r == 0 {{
      r_cert = 0.0
    }}
    k_out[0] = step + usize(1)
    for d in 0..D {{ cur[d] = hn_out[d] }}
    if y1 == y1_prev && delta < alpha64 * r_cert {{
      break
    }}
    y1_prev = y1
  }}
}}

@export
fn prefill_tokens(logits: f32[V], hn_out: f32[D], toks: usize[SMAX], ntok: usize, start_pos: usize,
                  w: {wty}[WT], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let tb: usize[1]
  let pb: usize[1]
  for i in 0..ntok {{
    tb[0] = toks[i]
    pb[0] = start_pos + i
    forward_hidden(hn_out, tb, pb, w, kc, vc, cc)
  }}
  if ntok > 0 {{
    matvec(logits, w, LM, hn_out)
  }}
}}

@export
fn generate_greedy(out_toks: usize[SMAX], logits: f32[V], hn_out: f32[D],
                   seed_tok: usize, start_pos: usize, ngen: usize,
                   w: {wty}[WT], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D]) -> void {{
  let tb: usize[1]
  let pb: usize[1]
  let cur: usize = seed_tok
  for step in 0..ngen {{
    if step == 0 {{
      out_toks[0] = cur
    }} else {{
      tb[0] = cur
      pb[0] = start_pos + step - 1
      forward(logits, hn_out, tb, pb, w, kc, vc, cc)
      let best_i: usize = 0
      let best_v: f32 = logits[0]
      for vi in 1..V {{
        if logits[vi] > best_v {{
          best_v = logits[vi]
          best_i = vi
        }}
      }}
      cur = best_i
      out_toks[step] = cur
    }}
  }}
}}
{prefill_batched_def}
"""


# Layer snippets: XL braces are doubled because these go through .format().
# Variable names carry the layer index so the unrolled layers never collide.

ATTN_LAYER = """
  // layer {i}: attention
  let n_{i}: f32[D]
  rmsnorm(n_{i}, h, w, {R1})
  let q_{i}: f32[QD]
  let k_{i}: f32[KV]
  let v_{i}: f32[KV]
  matvec(q_{i}, w, {WQ}, n_{i})
  matvec(k_{i}, w, {WK}, n_{i})
  matvec(v_{i}, w, {WV}, n_{i})
{bias}
{qknorm}
  for hh in 0..NH {{ rope(q_{i}, rcos, rsin, hh * HD) }}
  for hh in 0..NKV {{ rope(k_{i}, rcos, rsin, hh * HD) }}
  for d in 0..KV {{
    kc[{i}][pos[0]][d] = k_{i}[d]
    vc[{i}][pos[0]][d] = v_{i}[d]
  }}
  let att_{i}: f32[QD]
  attention(att_{i}, q_{i}, kc, vc, {i}, pos[0] + 1)
  let o_{i}: f32[D]
  matvec(o_{i}, w, {WO}, att_{i})
  for d in 0..D {{ h[d] += o_{i}[d] }}
"""

CONV_LAYER = """
  // layer {i}: short convolution (depthwise, causal, width CK)
  let n_{i}: f32[D]
  rmsnorm(n_{i}, h, w, {R1})
  let bc_{i}: f32[W3]
  matvec(bc_{i}, w, {WIN}, n_{i})
{bin}
  let gx_{i}: f32[D]
  for d in 0..D {{ gx_{i}[d] = bc_{i}[d] * bc_{i}[2 * D + d] }}
  for d in 0..D {{
    for j in 0..CK1 {{ cc[{i}][j][d] = cc[{i}][j + 1][d] }}
    cc[{i}][CK1][d] = gx_{i}[d]
  }}
  let cv_{i}: f32[D]
  for d in 0..D {{
    let acc: f32 = 0.0
    for j in 0..CK {{ acc += {wcv_expr} * cc[{i}][j][d] }}
{bcv}
    cv_{i}[d] = acc * bc_{i}[D + d]
  }}
  let o_{i}: f32[D]
  matvec(o_{i}, w, {WOUT}, cv_{i})
{bout}
  for d in 0..D {{ h[d] += o_{i}[d] }}
"""

MLP_LAYER = """
  let n2_{i}: f32[D]
  rmsnorm(n2_{i}, h, w, {R2})
  let g_{i}: f32[FF]
  let u_{i}: f32[FF]
  matvec(g_{i}, w, {GATE}, n2_{i})
  matvec(u_{i}, w, {UP}, n2_{i})
  for f in 0..FF {{ g_{i}[f] = swiglu_fast(g_{i}[f], u_{i}[f]) }}
  let m_{i}: f32[D]
  matvec(m_{i}, w, {DOWN}, g_{i})
  for d in 0..D {{ h[d] += m_{i}[d] }}
"""


def _matvec_xl(wty: str, wr, matvec_attr: str, mr: int) -> str:
    """Emit MR-row register-blocked matvec (reuses x[k] across MR output rows) with exact tail."""
    row_decls = "\n".join(f"    let row{r}: usize = off + (i * {mr} + {r}) * N" for r in range(mr))
    acc_decls = "\n".join(f"    let a{r}: f32 = 0.0" for r in range(mr))
    k_body = "\n".join(f"      a{r} += {wr(f'w[row{r} + k]')} * xv" for r in range(mr))
    stores = "\n".join(f"    out[i * {mr} + {r}] = a{r}" for r in range(mr))
    return f"""{matvec_attr}fn matvec<M: usize, N: usize>(out: f32[M], w: {wty}[WT], off: usize, x: f32[N]) -> void {{
  let mg: usize = M / {mr}
  for i in 0..mg {{
{row_decls}
{acc_decls}
    for k in 0..N {{
      let xv: f32 = x[k]
{k_body}
    }}
{stores}
  }}
  let rem_start: usize = mg * {mr}
  for i in rem_start..M {{
    let row: usize = off + i * N
    let acc: f32 = 0.0
    for k in 0..N {{ acc += {wr("w[row + k]")} * x[k] }}
    out[i] = acc
  }}
}}"""


def _mm_batch_xl(wty: str, wr, matvec_attr: str, mr: int = 4, tb: int = 8) -> str:
    """Emit Order-B tiled batched matmul: 1 weight pass across all prompt blocks (MR rows x TB tokens)."""
    row_decls = "\n".join(f"    let row{r}: usize = off + (i * {mr} + {r}) * N" for r in range(mr))
    acc_decls = "\n".join(f"      let a{r}_{t}: f32 = 0.0" for r in range(mr) for t in range(tb))
    k_wv = "\n".join(f"        let wv{r}: f32 = {wr(f'w[row{r} + k]')}" for r in range(mr))
    k_body = "\n".join(
        f"        a{r}_{t} += wv{r} * x[base + {t}, k]" for r in range(mr) for t in range(tb)
    )
    stores = "\n".join(
        f"      out[i * {mr} + {r}, base + {t}] = a{r}_{t}" for r in range(mr) for t in range(tb)
    )
    t_acc = "\n".join(f"      let a{t}: f32 = 0.0" for t in range(tb))
    t_body = "\n".join(f"        a{t} += wv * x[base + {t}, k]" for t in range(tb))
    t_stores = "\n".join(f"      out[i, base + {t}] = a{t}" for t in range(tb))
    return f"""{matvec_attr}fn mm_batch<M: usize, N: usize>(out: f32[M][SMAX_P], w: {wty}[WT], off: usize, x: f32[SMAX_P][N], nblk: usize) -> void {{
  let mg: usize = M / {mr}
  for i in 0..mg {{
{row_decls}
    for blk in 0..nblk {{
      let base: usize = blk * {tb}
{acc_decls}
      for k in 0..N {{
{k_wv}
{k_body}
      }}
{stores}
    }}
  }}
  let rem_start: usize = mg * {mr}
  for i in rem_start..M {{
    let row: usize = off + i * N
    for blk in 0..nblk {{
      let base: usize = blk * {tb}
{t_acc}
      for k in 0..N {{
        let wv: f32 = {wr("w[row + k]")}
{t_body}
      }}
{t_stores}
    }}
  }}
}}"""


def _prefill_batched_xl(c: Config, off: dict, wty: str, wr, matvec_attr: str) -> str:
    ltypes = layer_types(c)
    has_attn = any(t == "attn" for t in ltypes)
    has_conv = any(t == "conv" for t in ltypes)
    tb = _PREFILL_TB
    mm_fn = _mm_batch_xl(wty, wr, matvec_attr, mr=4, tb=tb)

    attn_fn = ""
    if has_attn:
        bias_qkv = ""
        if c.bias:
            bias_qkv = (
                "    addb(qt, w, bq)\n"
                "    addb(kt, w, bk)\n"
                "    addb(vt, w, bv)\n"
            )
        qkn_blk = ""
        if c.qk_norm:
            qkn_blk = (
                "    for hh in 0..NH { rmsnorm_hd(qt, hh * HD, w, qn) }\n"
                "    for hh in 0..NKV { rmsnorm_hd(kt, hh * HD, w, kn) }\n"
            )
        extra_sig = ""
        if c.bias:
            extra_sig += ", bq: usize, bk: usize, bv: usize"
        if c.qk_norm:
            extra_sig += ", qn: usize, kn: usize"
        attn_fn = f"""
{matvec_attr}fn attention_batch(
    out: f32[SMAX_P][QD], q_b: f32[QD][SMAX_P],
    kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
    layer: usize, ntok: usize, start_pos: usize) -> void {{
  for t in 0..ntok {{
    let qt: f32[QD]
    let attt: f32[QD]
    for d in 0..QD {{ qt[d] = q_b[d, t] }}
    attention(attt, qt, kc, vc, layer, start_pos + t + 1)
    for d in 0..QD {{ out[t, d] = attt[d] }}
  }}
}}

fn prefill_attn_layer(
    layer: usize, ntok: usize, nblk: usize, npad: usize, start_pos: usize,
    w: {wty}[WT], r1: usize, wq: usize, wk: usize, wv: usize, wo: usize{extra_sig},
    kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    q_b: f32[QD][SMAX_P], k_b: f32[KV][SMAX_P], v_b: f32[KV][SMAX_P],
    att_b: f32[SMAX_P][QD], o_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, w, r1, ntok, npad)
  mm_batch(q_b, w, wq, n_b, nblk)
  mm_batch(k_b, w, wk, n_b, nblk)
  mm_batch(v_b, w, wv, n_b, nblk)
  let qt: f32[QD]
  let kt: f32[KV]
  let vt: f32[KV]
  let rcos: f32[HALF]
  let rsin: f32[HALF]
  let inv: f32[HALF]
  for d in 0..HALF {{ inv[d] = 1.0 / pow(THETA, f32(2 * d) / f32(HD)) }}
  for t in 0..ntok {{
    let pos: usize = start_pos + t
    let pf: f32 = f32(pos)
    for d in 0..HALF {{
      let ang: f32 = pf * inv[d]
      rcos[d] = cos(ang)
      rsin[d] = sin(ang)
    }}
    for d in 0..QD {{ qt[d] = q_b[d, t] }}
    for d in 0..KV {{
      kt[d] = k_b[d, t]
      vt[d] = v_b[d, t]
    }}
{bias_qkv}{qkn_blk}    for hh in 0..NH {{ rope(qt, rcos, rsin, hh * HD) }}
    for hh in 0..NKV {{ rope(kt, rcos, rsin, hh * HD) }}
    for d in 0..QD {{ q_b[d, t] = qt[d] }}
    for d in 0..KV {{
      kc[layer][pos][d] = kt[d]
      vc[layer][pos][d] = vt[d]
    }}
  }}
  attention_batch(att_b, q_b, kc, vc, layer, ntok, start_pos)
  for t in ntok..npad {{
    for d in 0..QD {{ att_b[t, d] = 0.0 }}
  }}
  mm_batch(o_b, w, wo, att_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{ h_b[t, d] += o_b[d, t] }}
  }}
}}
"""

    conv_fn = ""
    if has_conv:
        extra_csig = ", bin: usize, bcv: usize, bout: usize" if c.conv_bias else ""
        c_bin = "    addb(bct, w, bin)\n" if c.conv_bias else ""
        c_bcv = f"      acc += {wr('w[bcv + d]')}\n" if c.conv_bias else ""
        c_bout = "      h_b[t, d] += o_b[d, t] + " + wr("w[bout + d]") if c.conv_bias else "      h_b[t, d] += o_b[d, t]"
        conv_fn = f"""
fn prefill_conv_layer(
    layer: usize, ntok: usize, nblk: usize, npad: usize,
    w: {wty}[WT], r1: usize, win: usize, wcv: usize, wout: usize{extra_csig},
    cc: f32[NL][CK][D],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    bc_b: f32[W3][SMAX_P], cv_b: f32[SMAX_P][D], o_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, w, r1, ntok, npad)
  mm_batch(bc_b, w, win, n_b, nblk)
  let bct: f32[W3]
  for t in 0..ntok {{
    for d in 0..W3 {{ bct[d] = bc_b[d, t] }}
{c_bin}    for d in 0..D {{
      let gx: f32 = bct[d] * bct[2 * D + d]
      for j in 0..CK1 {{ cc[layer][j][d] = cc[layer][j + 1][d] }}
      cc[layer][CK1][d] = gx
      let acc: f32 = 0.0
      for j in 0..CK {{ acc += {wr("w[wcv + d * CK + j]")} * cc[layer][j][d] }}
{c_bcv}      cv_b[t, d] = acc * bct[D + d]
    }}
  }}
  for t in ntok..npad {{
    for d in 0..D {{ cv_b[t, d] = 0.0 }}
  }}
  mm_batch(o_b, w, wout, cv_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{
{c_bout}
    }}
  }}
}}
"""

    calls = []
    for i, t in enumerate(ltypes):
        li = {k: f"usize({v})" for k, v in off["L"][i].items()}
        if t == "attn":
            extra_args = ""
            if c.bias:
                extra_args += f", {li['BQ']}, {li['BK']}, {li['BV']}"
            if c.qk_norm:
                extra_args += f", {li['QN']}, {li['KN']}"
            calls.append(
                f"  prefill_attn_layer(usize({i}), ntok, nblk, npad, start_pos, w, "
                f"{li['R1']}, {li['WQ']}, {li['WK']}, {li['WV']}, {li['WO']}{extra_args}, "
                f"kc, vc, h_b, n_b, q_b, k_b, v_b, att_b, o_b)"
            )
        else:
            extra_cargs = f", {li['BIN']}, {li['BCV']}, {li['BOUT']}" if c.conv_bias else ""
            calls.append(
                f"  prefill_conv_layer(usize({i}), ntok, nblk, npad, w, "
                f"{li['R1']}, {li['WIN']}, {li['WCV']}, {li['WOUT']}{extra_cargs}, "
                f"cc, h_b, n_b, bc_b, cv_b, o_b)"
            )
        calls.append(
            f"  prefill_mlp_layer(ntok, nblk, npad, w, "
            f"{li['R2']}, {li['GATE']}, {li['UP']}, {li['DOWN']}, "
            f"h_b, n_b, g_b, u_b, act_b, m_b)"
        )

    bc_param = ", bc_b: f32[W3][SMAX_P], cv_b: f32[SMAX_P][D]" if has_conv else ""
    return f"""
{mm_fn}

fn rmsnorm_batch(out: f32[SMAX_P][D], x: f32[SMAX_P][D], w: {wty}[WT], off: usize, ntok: usize, npad: usize) -> void {{
  for t in 0..ntok {{
    let s: f64 = 0.0
    for d in 0..D {{
      let xd: f64 = f64(x[t, d])
      s += xd * xd
    }}
    let rs: f32 = f32(sqrt(s / f64(D) + f64(EPS)))
    for d in 0..D {{ out[t, d] = x[t, d] / rs * {wr("w[off + d]")} }}
  }}
  for t in ntok..npad {{
    for d in 0..D {{ out[t, d] = 0.0 }}
  }}
}}

{matvec_attr}fn silu_tpose_batch(
    act_b: f32[SMAX_P][FF], g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    tb_blk: usize, fg: usize) -> void {{
  for blk in 0..tb_blk {{
    let t0: usize = blk * 16
    let tmp: f32[16][16]
    for fb in 0..fg {{
      let f0: usize = fb * 16
      for r in 0..16 {{
        let fr: usize = f0 + r
        for c in 0..16 {{
          tmp[r, c] = swiglu_fast(g_b[fr, t0 + c], u_b[fr, t0 + c])
        }}
      }}
      for c in 0..16 {{
        let tc: usize = t0 + c
        for r in 0..16 {{
          act_b[tc, f0 + r] = tmp[r, c]
        }}
      }}
    }}
  }}
}}
{attn_fn}{conv_fn}
fn prefill_mlp_layer(
    ntok: usize, nblk: usize, npad: usize,
    w: {wty}[WT], r2: usize, gate: usize, up: usize, down: usize,
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    act_b: f32[SMAX_P][FF], m_b: f32[D][SMAX_P]) -> void {{
  rmsnorm_batch(n_b, h_b, w, r2, ntok, npad)
  mm_batch(g_b, w, gate, n_b, nblk)
  mm_batch(u_b, w, up, n_b, nblk)
  let tb_blk: usize = ntok / 16
  let t_rem: usize = tb_blk * 16
  let fg: usize = FF / 16
  let f_rem: usize = fg * 16
  if tb_blk > 0 && fg > 0 {{
    silu_tpose_batch(act_b, g_b, u_b, tb_blk, fg)
  }}
  for t in 0..t_rem {{
    for f in f_rem..FF {{
      act_b[t, f] = swiglu_fast(g_b[f, t], u_b[f, t])
    }}
  }}
  for t in t_rem..ntok {{
    for f in 0..FF {{
      act_b[t, f] = swiglu_fast(g_b[f, t], u_b[f, t])
    }}
  }}
  for t in ntok..npad {{
    for f in 0..FF {{ act_b[t, f] = 0.0 }}
  }}
  mm_batch(m_b, w, down, act_b, nblk)
  for t in 0..ntok {{
    for d in 0..D {{ h_b[t, d] += m_b[d, t] }}
  }}
}}

@export
fn prefill_batched(
    logits: f32[V], hn_out: f32[D], toks: usize[SMAX], ntok: usize, start_pos: usize,
    w: {wty}[WT], kc: f32[NL][SMAX][KV], vc: f32[NL][SMAX][KV], cc: f32[NL][CK][D],
    h_b: f32[SMAX_P][D], n_b: f32[SMAX_P][D],
    q_b: f32[QD][SMAX_P], k_b: f32[KV][SMAX_P], v_b: f32[KV][SMAX_P],
    att_b: f32[SMAX_P][QD], o_b: f32[D][SMAX_P],
    g_b: f32[FF][SMAX_P], u_b: f32[FF][SMAX_P],
    act_b: f32[SMAX_P][FF], m_b: f32[D][SMAX_P]{bc_param}) -> void {{
  if ntok == 0 {{ return }}
  let nblk: usize = (ntok + {tb - 1}) / {tb}
  let npad: usize = nblk * {tb}
  for t in 0..ntok {{
    let tk: usize = toks[t]
    for d in 0..D {{ h_b[t, d] = {wr("w[tk * D + d]")} }}
  }}
  for t in ntok..npad {{
    for d in 0..D {{ h_b[t, d] = 0.0 }}
  }}
{chr(10).join(calls)}
  let h_last: f32[D]
  let last: usize = ntok - 1
  for d in 0..D {{ h_last[d] = h_b[last, d] }}
  rmsnorm(hn_out, h_last, w, NORM)
  matvec(logits, w, LM, hn_out)
}}
"""


def xl_source(c: Config, *, parallel_shards: int = 0, dtype: str = "f32") -> str:
    if dtype not in ("f32", "bf16"):
        raise ValueError(f"unsupported weight dtype: {dtype!r} (expected 'f32' or 'bf16')")
    if parallel_shards < 0 or parallel_shards > 64:
        raise ValueError(f"parallel_shards must be in 0..64, got {parallel_shards}")
    wty = "f32" if dtype == "f32" else "u16"

    def wr(expr: str) -> str:
        return expr if dtype == "f32" else f"bf16_to_f32({expr})"

    matvec_attr = f"@parallel_det({parallel_shards})\n" if parallel_shards > 0 else ""
    mr_mv = 2 if dtype == "bf16" else 4
    smax_p = _smax_pad(c.SMAX)
    off = layout(c)
    parts = []
    for i, t in enumerate(layer_types(c)):
        # offsets are usize in the XL signatures, and bare literals are i32
        li = {k: f"usize({v})" for k, v in off["L"][i].items()}
        if t == "attn":
            bias = ""
            if c.bias:
                bias = (f"  addb(q_{i}, w, {li['BQ']})\n"
                        f"  addb(k_{i}, w, {li['BK']})\n"
                        f"  addb(v_{i}, w, {li['BV']})")
            qknorm = ""
            if c.qk_norm:
                qknorm = (f"  for hh in 0..NH {{ rmsnorm_hd(q_{i}, hh * HD, w, {li['QN']}) }}\n"
                          f"  for hh in 0..NKV {{ rmsnorm_hd(k_{i}, hh * HD, w, {li['KN']}) }}")
            parts.append(ATTN_LAYER.format(i=i, bias=bias, qknorm=qknorm, **li))
        else:
            bin_ = f"  addb(bc_{i}, w, {li['BIN']})" if c.conv_bias else ""
            bcv_expr = wr(f"w[{li['BCV']} + d]")
            bcv = f"    acc += {bcv_expr}" if c.conv_bias else ""
            bout = f"  addb(o_{i}, w, {li['BOUT']})" if c.conv_bias else ""
            wcv_expr = wr(f"w[{li['WCV']} + d * CK + j]")
            parts.append(CONV_LAYER.format(i=i, bin=bin_, bcv=bcv, bout=bout, wcv_expr=wcv_expr, **li))
        parts.append(MLP_LAYER.format(i=i, **li))
    return TEMPLATE.format(
        name=c.name, D=c.D, QD=c.NH * c.HD, NH=c.NH, NKV=c.NKV, HD=c.HD, KV=c.NKV * c.HD, FF=c.FF,
        V=c.V, NL=c.NL, SMAX=c.SMAX, SMAX_P=smax_p,
        theta=repr(float(c.theta)), scale=repr(float(off["SCALE"])),
        G=off["G"], eps=repr(float(c.eps)), CK=off["CK"], body="\n".join(parts),
        EMB=off["EMB"], NORM=off["NORM"], LM=off["LM"], WT=off["WT"],
        wty=wty,
        matvec_def=_matvec_xl(wty, wr, matvec_attr, mr=mr_mv),
        prefill_batched_def=_prefill_batched_xl(c, off, wty, wr, matvec_attr),
        w_off_d=wr("w[off + d]"),
        w_off_i=wr("w[off + i]"),
        w_emb=wr("w[tok[0] * D + d]"),
        w_y1=wr("w[y1_base + d]"),
        w_j=wr("w[j_base + d]"),
    )


# --------------------------------------------------------------------------
# XL runner (compile once, call per token)
# --------------------------------------------------------------------------

class XLModel:
    def __init__(
        self,
        c: Config,
        weights: np.ndarray,
        *,
        dtype: str = "f32",
        openmp: bool = False,
        threads: int | None = None,
        fast_math: bool = False,
    ) -> None:
        if dtype not in ("f32", "bf16"):
            raise ValueError(f"unsupported weight dtype: {dtype!r} (expected 'f32' or 'bf16')")
        self.c = c
        self.off = layout(c)
        self.dtype = dtype
        self.openmp = bool(openmp)
        self.fast_math = bool(fast_math)
        self._has_conv = any(t == "conv" for t in layer_types(c))
        self._smax_p = _smax_pad(c.SMAX)
        self._ws: tuple[np.ndarray, ...] | None = None
        w_np_dtype = np.float32 if dtype == "f32" else np.uint16
        self.weights = np.ascontiguousarray(weights, dtype=w_np_dtype)
        assert self.weights.size == self.off["WT"]
        self.kc = np.zeros((c.NL, c.SMAX, c.NKV * c.HD), np.float32)
        self.vc = np.zeros_like(self.kc)
        self.cc = np.zeros((c.NL, self.off["CK"], c.D), np.float32)
        shards = 0 if not self.openmp else max(1, min(int(threads or os.cpu_count() or 4), 64))
        self.parallel_shards = shards
        self._tmp = tempfile.mkdtemp(prefix="models_xl_")
        code, _manifest = xlc.compile_source(xl_source(c, parallel_shards=shards, dtype=dtype))
        c_path = os.path.join(self._tmp, "model.c")
        with open(c_path, "w", encoding="utf-8") as fh:
            fh.write(code)
        ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
        lib_path = os.path.join(self._tmp, "model" + ext)
        cmd = [
            "gcc",
            *xlc.default_c_flags(fast_math=self.fast_math, openmp=self.openmp),
            "-std=c11",
            "-I",
            os.path.join(ROOT, "runtime"),
            c_path,
            "-lm",
            "-o",
            lib_path,
        ]
        if sys.platform == "win32":
            cmd[1:1] = ["-shared", "-static", "-Wl,--export-all-symbols"]
        else:
            cmd[1:1] = ["-shared", "-fPIC"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("gcc failed:\n" + r.stderr[-3000:])
        self.lib = ctypes.CDLL(lib_path)
        F = ctypes.POINTER(ctypes.c_float)
        W = ctypes.POINTER(ctypes.c_float) if dtype == "f32" else ctypes.POINTER(ctypes.c_uint16)
        U = ctypes.POINTER(ctypes.c_size_t)
        self._w_ctype = W
        self.lib.xl_forward.argtypes = [F, F, U, U, W, F, F, F]
        self.lib.xl_forward.restype = None
        self.lib.xl_prefill_tokens.argtypes = [F, F, U, ctypes.c_size_t, ctypes.c_size_t, W, F, F, F]
        self.lib.xl_prefill_tokens.restype = None
        ws_n = 13 if self._has_conv else 11
        self.lib.xl_prefill_batched.argtypes = [
            F, F, U, ctypes.c_size_t, ctypes.c_size_t, W, F, F, F, *([F] * ws_n)
        ]
        self.lib.xl_prefill_batched.restype = None
        self.lib.xl_generate_greedy.argtypes = [U, F, F, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, W, F, F, F]
        self.lib.xl_generate_greedy.restype = None
        self.lib.xl_forward_hidden_vec.argtypes = [F, F, U, W, F, F, F]
        self.lib.xl_forward_hidden_vec.restype = None
        self.lib.xl_forward_embed.argtypes = [F, F, F, U, W, F, F, F]
        self.lib.xl_forward_embed.restype = None
        self.lib.xl_lm_head_proj.argtypes = [F, F, W]
        self.lib.xl_lm_head_proj.restype = None
        self.lib.xl_think_latent.argtypes = [F, F, ctypes.c_size_t, ctypes.c_size_t, W, F, F, F]
        self.lib.xl_think_latent.restype = None
        self.lib.xl_think_latent_cert.argtypes = [F, F, U, F, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, W, F, F, F]
        self.lib.xl_think_latent_cert.restype = None
        self.logits = np.zeros(c.V, np.float32)
        self.hn = np.zeros(c.D, np.float32)
        self._tok = np.zeros(1, np.uintp)
        self._pos = np.zeros(1, np.uintp)
        self._k_out = np.zeros(1, np.uintp)
        self._toks_buf = np.zeros(c.SMAX, np.uintp)
        self._out_toks = np.zeros(c.SMAX, np.uintp)
        if self.openmp and threads is not None:
            self.set_threads(int(threads))

    def _ensure_prefill_ws(self) -> tuple[np.ndarray, ...]:
        if self._ws is None:
            c = self.c
            sp = self._smax_p
            qd = c.NH * c.HD
            kv = c.NKV * c.HD
            bufs = [
                np.zeros((sp, c.D), np.float32),    # h_b
                np.zeros((sp, c.D), np.float32),    # n_b
                np.zeros((qd, sp), np.float32),     # q_b
                np.zeros((kv, sp), np.float32),     # k_b
                np.zeros((kv, sp), np.float32),     # v_b
                np.zeros((sp, qd), np.float32),     # att_b
                np.zeros((c.D, sp), np.float32),    # o_b
                np.zeros((c.FF, sp), np.float32),   # g_b
                np.zeros((c.FF, sp), np.float32),   # u_b
                np.zeros((sp, c.FF), np.float32),   # act_b
                np.zeros((c.D, sp), np.float32),    # m_b
            ]
            if self._has_conv:
                bufs.append(np.zeros((3 * c.D, sp), np.float32))  # bc_b
                bufs.append(np.zeros((sp, c.D), np.float32))      # cv_b
            self._ws = tuple(bufs)
        return self._ws

    def set_threads(self, n: int) -> None:
        if not self.openmp:
            return
        try:
            fn = getattr(self.lib, "omp_set_num_threads", None)
            if fn is None:
                fn = ctypes.CDLL("libgomp.so.1").omp_set_num_threads
            fn.argtypes = [ctypes.c_int]
            fn.restype = None
            fn(int(n))
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_tmp", None):
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = ""

    def step(self, token: int, pos: int) -> np.ndarray:
        self._tok[0] = token
        self._pos[0] = pos
        F = ctypes.POINTER(ctypes.c_float)
        U = ctypes.POINTER(ctypes.c_size_t)
        self.lib.xl_forward(
            self.logits.ctypes.data_as(F),
            self.hn.ctypes.data_as(F),
            self._tok.ctypes.data_as(U),
            self._pos.ctypes.data_as(U),
            self.weights.ctypes.data_as(self._w_ctype),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        return self.logits.copy()

    def _as_d_vec(self, arr: np.ndarray, *, avoid: tuple[np.ndarray, ...] = ()) -> np.ndarray:
        v = np.ascontiguousarray(arr, dtype=np.float32)
        if v.shape != (self.c.D,):
            raise ValueError(f"expected shape ({self.c.D},), got {v.shape}")
        for buf in avoid:
            if np.shares_memory(v, buf):
                v = v.copy()
                break
        return v

    def embed_row(self, token: int) -> np.ndarray:
        t = int(token)
        if not (0 <= t < self.c.V):
            raise ValueError(f"token {t} out of range [0, {self.c.V})")
        d = self.c.D
        sl = self.weights[t * d : (t + 1) * d]
        if self.dtype == "bf16":
            return bf16_u16_to_f32(sl)
        return np.array(sl, dtype=np.float32, copy=True)

    def project_logits(self, hn: np.ndarray) -> np.ndarray:
        v = self._as_d_vec(hn, avoid=(self.logits,))
        F = ctypes.POINTER(ctypes.c_float)
        self.lib.xl_lm_head_proj(
            self.logits.ctypes.data_as(F),
            v.ctypes.data_as(F),
            self.weights.ctypes.data_as(self._w_ctype),
        )
        return self.logits.copy()

    def step_embed(self, h_in: np.ndarray, pos: int, *, compute_logits: bool = False) -> np.ndarray:
        p = int(pos)
        if not (0 <= p < self.c.SMAX):
            raise ValueError(f"pos {p} out of range [0, {self.c.SMAX})")
        v = self._as_d_vec(h_in, avoid=(self.hn, self.logits))
        self._pos[0] = p
        F = ctypes.POINTER(ctypes.c_float)
        U = ctypes.POINTER(ctypes.c_size_t)
        if compute_logits:
            self.lib.xl_forward_embed(
                self.logits.ctypes.data_as(F),
                self.hn.ctypes.data_as(F),
                v.ctypes.data_as(F),
                self._pos.ctypes.data_as(U),
                self.weights.ctypes.data_as(self._w_ctype),
                self.kc.ctypes.data_as(F),
                self.vc.ctypes.data_as(F),
                self.cc.ctypes.data_as(F),
            )
            return self.logits.copy()
        self.lib.xl_forward_hidden_vec(
            self.hn.ctypes.data_as(F),
            v.ctypes.data_as(F),
            self._pos.ctypes.data_as(U),
            self.weights.ctypes.data_as(self._w_ctype),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        return self.hn.copy()

    def think_latent(
        self, h_init: np.ndarray, start_pos: int, n_steps: int, *, compute_logits: bool = False
    ) -> np.ndarray:
        sp = int(start_pos)
        ns = int(n_steps)
        if ns < 0:
            raise ValueError(f"n_steps must be >= 0, got {ns}")
        if sp < 0 or sp + ns > self.c.SMAX:
            raise ValueError(f"range [{sp}, {sp + ns}) exceeds SMAX={self.c.SMAX}")
        v = self._as_d_vec(h_init, avoid=(self.hn, self.logits))
        F = ctypes.POINTER(ctypes.c_float)
        self.lib.xl_think_latent(
            self.hn.ctypes.data_as(F),
            v.ctypes.data_as(F),
            sp,
            ns,
            self.weights.ctypes.data_as(self._w_ctype),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        if compute_logits:
            self.lib.xl_lm_head_proj(
                self.logits.ctypes.data_as(F),
                self.hn.ctypes.data_as(F),
                self.weights.ctypes.data_as(self._w_ctype),
            )
            return self.logits.copy()
        return self.hn.copy()

    def think_latent_cert(
        self, h_init: np.ndarray, start_pos: int, k_max: int, *, alpha: float = 0.5
    ) -> tuple[np.ndarray, int]:
        sp = int(start_pos)
        km = int(k_max)
        a = float(alpha)
        if km < 0:
            raise ValueError(f"k_max must be >= 0, got {km}")
        if sp < 0 or sp + km > self.c.SMAX:
            raise ValueError(f"range [{sp}, {sp + km}) exceeds SMAX={self.c.SMAX}")
        if not math.isfinite(a) or a < 0.0:
            raise ValueError(f"alpha must be finite and >= 0.0, got {a}")
        v = self._as_d_vec(h_init, avoid=(self.hn, self.logits))
        F = ctypes.POINTER(ctypes.c_float)
        U = ctypes.POINTER(ctypes.c_size_t)
        self.lib.xl_think_latent_cert(
            self.logits.ctypes.data_as(F),
            self.hn.ctypes.data_as(F),
            self._k_out.ctypes.data_as(U),
            v.ctypes.data_as(F),
            sp,
            km,
            ctypes.c_float(a),
            self.weights.ctypes.data_as(self._w_ctype),
            self.kc.ctypes.data_as(F),
            self.vc.ctypes.data_as(F),
            self.cc.ctypes.data_as(F),
        )
        return self.logits.copy(), int(self._k_out[0])

    def prefill(self, tokens: list[int], start_pos: int = 0, *, batched: bool = True) -> np.ndarray:
        ntok = len(tokens)
        if 0 < ntok <= self.c.SMAX and start_pos + ntok <= self.c.SMAX:
            self._toks_buf[:ntok] = tokens
            F = ctypes.POINTER(ctypes.c_float)
            U = ctypes.POINTER(ctypes.c_size_t)
            if batched and ntok >= 2:
                ws = self._ensure_prefill_ws()
                self.lib.xl_prefill_batched(
                    self.logits.ctypes.data_as(F),
                    self.hn.ctypes.data_as(F),
                    self._toks_buf.ctypes.data_as(U),
                    ntok,
                    start_pos,
                    self.weights.ctypes.data_as(self._w_ctype),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                    *(b.ctypes.data_as(F) for b in ws),
                )
            else:
                self.lib.xl_prefill_tokens(
                    self.logits.ctypes.data_as(F),
                    self.hn.ctypes.data_as(F),
                    self._toks_buf.ctypes.data_as(U),
                    ntok,
                    start_pos,
                    self.weights.ctypes.data_as(self._w_ctype),
                    self.kc.ctypes.data_as(F),
                    self.vc.ctypes.data_as(F),
                    self.cc.ctypes.data_as(F),
                )
            return self.logits.copy()
        out = None
        for i, t in enumerate(tokens):
            out = self.step(t, start_pos + i)
        return out

    def generate_greedy(self, seed_tok: int, start_pos: int, ngen: int) -> list[int]:
        if ngen <= 0:
            return []
        if ngen <= self.c.SMAX and (ngen == 1 or start_pos + ngen - 1 <= self.c.SMAX):
            F = ctypes.POINTER(ctypes.c_float)
            U = ctypes.POINTER(ctypes.c_size_t)
            self.lib.xl_generate_greedy(
                self._out_toks.ctypes.data_as(U),
                self.logits.ctypes.data_as(F),
                self.hn.ctypes.data_as(F),
                int(seed_tok),
                int(start_pos),
                int(ngen),
                self.weights.ctypes.data_as(self._w_ctype),
                self.kc.ctypes.data_as(F),
                self.vc.ctypes.data_as(F),
                self.cc.ctypes.data_as(F),
            )
            return [int(self._out_toks[i]) for i in range(ngen)]
        out = [int(seed_tok)]
        for step in range(ngen - 1):
            lg = self.step(out[-1], start_pos + step)
            out.append(int(lg.argmax()))
        return out


# --------------------------------------------------------------------------
# numpy reference of the same math and layout
# --------------------------------------------------------------------------

def reference_step(c: Config, w: np.ndarray, kc: np.ndarray, vc: np.ndarray, cc: np.ndarray,
                   token: int, pos: int) -> np.ndarray:
    off = layout(c)
    D, QD, KV, FF, V = c.D, c.NH * c.HD, c.NKV * c.HD, c.FF, c.V
    h = w[token * D:(token + 1) * D].astype(np.float64).copy()
    npos = pos + 1
    for layer, t in enumerate(layer_types(c)):
        li = off["L"][layer]

        def rmsnorm(x, o):
            rs = np.sqrt((x * x).mean() + c.eps)
            return x / rs * w[o:o + D]

        def matvec(o, x, M, N):
            return w[o:o + M * N].reshape(M, N) @ x

        n = rmsnorm(h, li["R1"])
        if t == "attn":
            q = matvec(li["WQ"], n, QD, D)
            k = matvec(li["WK"], n, KV, D)
            v = matvec(li["WV"], n, KV, D)
            if c.bias:
                q += w[li["BQ"]:li["BQ"] + QD]
                k += w[li["BK"]:li["BK"] + KV]
                v += w[li["BV"]:li["BV"] + KV]
            if c.qk_norm:
                for hh in range(c.NH):
                    s = q[hh * c.HD:(hh + 1) * c.HD]
                    q[hh * c.HD:(hh + 1) * c.HD] = (s / np.sqrt((s * s).mean() + c.eps)
                                                  * w[li["QN"]:li["QN"] + c.HD])
                for hh in range(c.NKV):
                    s = k[hh * c.HD:(hh + 1) * c.HD]
                    k[hh * c.HD:(hh + 1) * c.HD] = (s / np.sqrt((s * s).mean() + c.eps)
                                                  * w[li["KN"]:li["KN"] + c.HD])

            def rope(x, o):
                for d in range(c.HD // 2):
                    inv = 1.0 / c.theta ** (2 * d / c.HD)
                    ang = pos * inv
                    a, bb = x[o + d], x[o + d + c.HD // 2]
                    x[o + d] = a * np.cos(ang) - bb * np.sin(ang)
                    x[o + d + c.HD // 2] = bb * np.cos(ang) + a * np.sin(ang)

            for hh in range(c.NH):
                rope(q, hh * c.HD)
            for hh in range(c.NKV):
                rope(k, hh * c.HD)
            kc[layer, pos] = k
            vc[layer, pos] = v

            att = np.zeros(QD)
            for hh in range(c.NH):
                kvh = hh // off["G"]
                ho, ko = hh * c.HD, kvh * c.HD
                s = np.array([float(np.dot(q[ho:ho + c.HD], kc[layer, tt, ko:ko + c.HD]))
                              for tt in range(npos)]) * off["SCALE"]
                p = np.exp(s - s.max())
                p /= p.sum()
                att[ho:ho + c.HD] = sum(p[tt] * vc[layer, tt, ko:ko + c.HD] for tt in range(npos))
            h = h + matvec(li["WO"], att, D, QD)
        else:
            bc = matvec(li["WIN"], n, 3 * D, D)
            if c.conv_bias:
                bc += w[li["BIN"]:li["BIN"] + 3 * D]
            gx = bc[:D] * bc[2 * D:]
            K = off["CK"]
            for d in range(D):
                cc[layer, :K - 1, d] = cc[layer, 1:K, d]
                cc[layer, K - 1, d] = gx[d]
            cw = w[li["WCV"]:li["WCV"] + D * K].reshape(D, K)
            cv = (cw * cc[layer].T).sum(axis=1)
            if c.conv_bias:
                cv += w[li["BCV"]:li["BCV"] + D]
            cv = cv * bc[D:2 * D]
            o = matvec(li["WOUT"], cv, D, D)
            if c.conv_bias:
                o += w[li["BOUT"]:li["BOUT"] + D]
            h = h + o

        n2 = rmsnorm(h, li["R2"])
        g = matvec(li["GATE"], n2, FF, D)
        u = matvec(li["UP"], n2, FF, D)
        g = g / (1 + np.exp(-g)) * u
        h = h + matvec(li["DOWN"], g, D, FF)

    hn = rmsnorm(h, off["NORM"])
    return w[off["LM"]:off["LM"] + V * D].reshape(V, D) @ hn


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------

def random_weights(c: Config, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(layout(c)["WT"]) * 0.1).astype(np.float32)


def self_test(c: Config, *, dtype: str = "f32", openmp: bool = False, threads: int | None = None) -> int:
    print(f"self-test {c.name}: D={c.D} NH={c.NH} NKV={c.NKV} HD={c.HD} FF={c.FF} V={c.V} NL={c.NL} bias={c.bias} tied={c.tied} dtype={dtype} openmp={openmp}")
    w_f32 = random_weights(c)
    if dtype == "bf16":
        w_xl = f32_to_bf16_u16(w_f32)
        w_ref = bf16_u16_to_f32(w_xl)
    else:
        w_xl = w_f32
        w_ref = w_f32
    xl = XLModel(c, w_xl, dtype=dtype, openmp=openmp, threads=threads)
    try:
        kc = np.zeros_like(xl.kc, dtype=np.float64)
        vc = np.zeros_like(xl.vc, dtype=np.float64)
        cc = np.zeros_like(xl.cc, dtype=np.float64)
        tokens = [3, 7, 0, 1, 5, 2, 6, 4][:c.SMAX]
        worst = 0.0
        for pos, t in enumerate(tokens):
            got = xl.step(t, pos)
            ref = reference_step(c, w_ref, kc, vc, cc, t, pos)
            d = np.abs(got - ref).max()
            worst = max(worst, float(d))
            print(f"  pos {pos} tok {t}: max |xl - ref| = {d:.3e}  argmax {int(got.argmax())} / {int(ref.argmax())}")
        ok = worst < 1e-4
        print("SELF-TEST", "PASS" if ok else "FAIL", f"(worst {worst:.3e})")
        return 0 if ok else 1
    finally:
        xl.close()


def _first(sd, *names):
    """The first key present in the state dict (model families name things differently)."""
    for n in names:
        if n in sd:
            return n
    raise KeyError(f"none of {names} in the state dict")


def _find_key(d, key):
    """First value of `key` anywhere in a nested dict (config formats move)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(d, (list, tuple)):
        for v in d:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def config_from_hf(m) -> Config:
    h = m.config
    SUPPORTED = {"qwen2", "qwen3", "llama", "lfm2"}
    mt = getattr(h, "model_type", "?")
    if mt not in SUPPORTED:
        raise SystemExit(
            f"architecture {mt!r} is not supported by this decoder template "
            f"(supported: {sorted(SUPPORTED)} - attention + RMSNorm + RoPE + SwiGLU, "
            f"with the LFM2 hybrid conv block).")
    raw = h.to_dict() if hasattr(h, "to_dict") else dict(h)
    # transformers moves these around between versions: read the raw dict
    theta = _find_key(raw, "rope_theta")
    D = h.hidden_size
    NH = h.num_attention_heads
    NKV = getattr(h, "num_key_value_heads", NH) or NH
    HD = getattr(h, "head_dim", D // NH) or D // NH
    if D <= 0 or NH <= 0 or NKV <= 0 or HD <= 0 or HD % 2 != 0 or NH % NKV != 0:
        raise SystemExit(
            f"architecture {mt!r} has invalid attention dims D={D}, NH={NH}, NKV={NKV}, HD={HD} "
            f"(requires positive dims, even HD, and NH divisible by NKV).")
    c = Config(
        name=m.config.name_or_path if hasattr(m.config, "name_or_path") else "hf",
        D=D, NH=NH, NKV=NKV, HD=HD,
        FF=h.intermediate_size, V=h.vocab_size, NL=h.num_hidden_layers,
        SMAX=64, theta=float(theta) if theta else 10000.0,
        bias=False,  # corrected from the state dict in hf_run
        tied=bool(_find_key(raw, "tie_word_embeddings") or False),
        eps=float(getattr(h, "norm_eps", None) or getattr(h, "rms_norm_eps", 1e-6)),
    )
    if mt == "qwen3":
        c.qk_norm = True
    elif mt == "lfm2":
        lt = getattr(h, "layer_types", None) or ()
        c.layer_types = tuple("attn" if t == "full_attention" else "conv" for t in lt)
        c.conv_k = int(getattr(h, "conv_L_cache", 3) or 3)
        c.conv_bias = bool(getattr(h, "conv_bias", False))  # corrected from the state dict
        c.qk_norm = True
    return c


def config_from_state_dict(c: Config, sd: dict) -> Config:
    """The state dict is the ground truth for what the config cannot be trusted on."""
    c.bias = any(k.endswith("self_attn.q_proj.bias") for k in sd)
    if "lm_head.weight" not in sd:
        c.tied = True
    elif "model.embed_tokens.weight" in sd:
        c.tied = _tensors_tied(sd["lm_head.weight"], sd["model.embed_tokens.weight"])
    else:
        c.tied = False
    c.qk_norm = any(
        k.endswith(("self_attn.q_layernorm.weight", "self_attn.q_norm.weight")) for k in sd
    )
    if c.layer_types:
        c.conv_bias = any(k.endswith("conv.conv.bias") for k in sd)
    ff = [k for k in sd if k.endswith(("mlp.gate_proj.weight", "feed_forward.w1.weight", "mlp.w1.weight"))]
    if ff:  # the MLP width is adjusted by the model, not by the raw config value
        c.FF = int(sd[ff[0]].shape[0])
    return c


def hf_weights(c: Config, sd: dict, *, dtype: str = "f32") -> np.ndarray:
    if dtype not in ("f32", "bf16"):
        raise ValueError(f"unsupported weight dtype: {dtype!r} (expected 'f32' or 'bf16')")
    off = layout(c)
    w = np.zeros(off["WT"], np.float32 if dtype == "f32" else np.uint16)

    def put(name, o):
        t = sd[name]
        if dtype == "bf16":
            if str(getattr(t, "dtype", "")) == "torch.bfloat16":
                import torch
                a = t.detach().cpu().view(torch.int16).numpy().view(np.uint16).ravel()
            else:
                raw = t.detach().cpu().float().numpy() if hasattr(t, "detach") else np.asarray(t, dtype=np.float32)
                a = f32_to_bf16_u16(raw.ravel())
        else:
            raw = t.detach().cpu() if hasattr(t, "detach") else t
            a = np.asarray(raw, dtype=np.float32).ravel()
        w[o:o + a.size] = a

    put("model.embed_tokens.weight", off["EMB"])
    if not c.tied:
        put("lm_head.weight" if "lm_head.weight" in sd else "model.embed_tokens.weight", off["LM"])
    for i, t in enumerate(layer_types(c)):
        li = off["L"][i]
        p = f"model.layers.{i}"
        put(_first(sd, f"{p}.input_layernorm.weight", f"{p}.operator_norm.weight"), li["R1"])
        if t == "attn":
            for field, pre in (("WQ", "q_proj"), ("WK", "k_proj"), ("WV", "v_proj"), ("WO", "o_proj")):
                put(_first(sd, f"{p}.self_attn.{pre}.weight", f"{p}.self_attn.out_proj.weight"
                          if pre == "o_proj" else f"{p}.self_attn.{pre}.weight"), li[field])
                bname = f"{p}.self_attn.{'out_proj' if pre == 'o_proj' else pre}.bias"
                if bname in sd and "B" + field[1] in li:
                    put(bname, li["B" + field[1]])
            if c.qk_norm:
                put(_first(sd, f"{p}.self_attn.q_layernorm.weight", f"{p}.self_attn.q_norm.weight"), li["QN"])
                put(_first(sd, f"{p}.self_attn.k_layernorm.weight", f"{p}.self_attn.k_norm.weight"), li["KN"])
        else:
            put(f"{p}.conv.in_proj.weight", li["WIN"])
            put(f"{p}.conv.conv.weight", li["WCV"])
            put(f"{p}.conv.out_proj.weight", li["WOUT"])
            if c.conv_bias:
                put(f"{p}.conv.in_proj.bias", li["BIN"])
                put(f"{p}.conv.conv.bias", li["BCV"])
                put(f"{p}.conv.out_proj.bias", li["BOUT"])
        put(_first(sd, f"{p}.post_attention_layernorm.weight", f"{p}.ffn_norm.weight"), li["R2"])
        # SwiGLU: gate/up/down (Qwen) or w1/w3/w2 (LFM2 feed_forward)
        put(_first(sd, f"{p}.mlp.gate_proj.weight", f"{p}.feed_forward.w1.weight", f"{p}.mlp.w1.weight"), li["GATE"])
        put(_first(sd, f"{p}.mlp.up_proj.weight", f"{p}.feed_forward.w3.weight", f"{p}.mlp.w3.weight"), li["UP"])
        put(_first(sd, f"{p}.mlp.down_proj.weight", f"{p}.feed_forward.w2.weight", f"{p}.mlp.w2.weight"), li["DOWN"])
    put(_first(sd, "model.norm.weight", "model.embedding_norm.weight"), off["NORM"])
    return w


def hf_run(
    model_id: str,
    n_gen: int = 5,
    *,
    dtype: str = "f32",
    openmp: bool = False,
    threads: int | None = None,
    q8_group: int | None = None,
    q8_cache: str | None = None,
    no_vnni: bool = False,
    omega_lm_head: bool = False,
) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if omega_lm_head and dtype != "q8h":
        raise ValueError("omega_lm_head=True requires dtype='q8h'")

    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    hf.eval()
    c = config_from_hf(hf)
    c.SMAX = 128
    sd = hf.state_dict()
    # the state dict is the ground truth for what the config cannot be trusted on
    c = config_from_state_dict(c, sd)
    print(f"{model_id}: {c}")
    print(f"  theta={c.theta} (config), bias={c.bias}, tied={c.tied}, dtype={dtype}, openmp={openmp}")
    if dtype == "q8h":
        import models_xl_q8h
        if q8_cache and Path(q8_cache).is_file():
            qw = models_xl_q8h.load_q8h(q8_cache, c)
            if q8_group is not None and qw.group != q8_group:
                raise ValueError(
                    f"q8h cache group mismatch in {q8_cache}: cache has group={qw.group}, "
                    f"requested q8_group={q8_group}"
                )
            print(f"  loaded q8h cache: {q8_cache} ({qw.nbytes / 1024**2:.1f} MiB)")
        else:
            eff_group = 64 if q8_group is None else q8_group
            qw = models_xl_q8h.state_dict_to_q8h(c, sd, group=eff_group)
            if q8_cache:
                models_xl_q8h.save_q8h(q8_cache, c, qw)
                print(f"  saved q8h cache: {q8_cache} ({qw.nbytes / 1024**2:.1f} MiB)")
        xl = models_xl_q8h.XLQ8HModel(
            c, qw, openmp=openmp, threads=threads,
            use_vnni=False if no_vnni else None,
            omega_lm_head=omega_lm_head,
        )
        print(f"  q8h vnni={xl.use_vnni}, group={xl.group}, omega_lm_head={xl.omega_lm_head}")
    else:
        w = hf_weights(c, sd, dtype=dtype)
        xl = XLModel(c, w, dtype=dtype, openmp=openmp, threads=threads)
    try:
        prompt = "The capital of France is"
        ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
        print("prompt tokens:", ids)

        got = xl.prefill(ids)
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0, -1].numpy()
        d = np.abs(got - ref).max()
        scale = np.abs(ref).max()
        print(f"prefill logits: max |xl - hf| = {d:.3e} (scale {scale:.3f}), "
              f"argmax {int(got.argmax())} / {int(ref.argmax())}")

        xl_tokens = xl.generate_greedy(int(got.argmax()), len(ids), n_gen)
        hf_tokens = hf.generate(
            torch.tensor([ids]),
            max_new_tokens=n_gen,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tok.eos_token_id or 0,
        )[0, len(ids):].tolist()
        print("XL greedy:", xl_tokens, "->", repr(tok.decode(xl_tokens)))
        print("HF greedy:", hf_tokens, "->", repr(tok.decode(hf_tokens)))
        ok = int(got.argmax()) == int(ref.argmax()) and xl_tokens == hf_tokens
        print("HF PARITY", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        xl.close()


def hf_tiny() -> int:
    """Parity against a tiny randomly-initialized Lfm2 from transformers: no download."""
    import torch
    from transformers import Lfm2Config, Lfm2ForCausalLM

    torch.manual_seed(0)
    hc = Lfm2Config(
        vocab_size=48, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        conv_L_cache=3, max_position_embeddings=64, tie_word_embeddings=False,
    )
    hf = Lfm2ForCausalLM(hc).eval()
    c = config_from_hf(hf)
    c.SMAX = 16
    sd = hf.state_dict()
    c = config_from_state_dict(c, sd)
    print(f"tiny lfm2: {c}")
    w = hf_weights(c, sd)
    xl = XLModel(c, w)
    try:
        ids = [5, 11, 0, 7, 2]
        got = xl.prefill(ids)
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0, -1].numpy()
        d = float(np.abs(got - ref).max())
        scale = float(np.abs(ref).max())
        print(f"prefill logits: max |xl - hf| = {d:.3e} (scale {scale:.3f}), "
              f"argmax {int(got.argmax())} / {int(ref.argmax())}")
        ok = d < 2e-3 * max(scale, 1.0) and int(got.argmax()) == int(ref.argmax())
        print("LFM2 TINY PARITY", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        xl.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--hf", default=None, help="Hugging Face model id")
    ap.add_argument("--hf-tiny", action="store_true", help="tiny random Lfm2 vs transformers, no download")
    ap.add_argument("--gen", type=int, default=5)
    ap.add_argument("--dtype", choices=("f32", "bf16", "q8h"), default="f32")
    ap.add_argument("--q8-group", type=int, default=None, help="Q8H group size (default: 64 when packing, verified when loading --q8-cache)")
    ap.add_argument("--q8-cache", default=None, help="path to .q8h SHA-256 verified weight cache")
    ap.add_argument("--no-vnni", action="store_true", help="disable AVX-512 VNNI dispatch in q8h mode")
    ap.add_argument("--omega-lm-head", action="store_true", help="enable opt-in Split-4bit Q8H-VNNI LM-head pruning (+13.9%% RAM)")
    ap.add_argument("--openmp", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.omega_lm_head and args.dtype != "q8h":
        ap.error("--omega-lm-head requires --dtype q8h")
    if args.hf_tiny:
        return hf_tiny()
    if args.hf:
        return hf_run(
            args.hf, args.gen, dtype=args.dtype, openmp=args.openmp,
            threads=args.threads, q8_group=args.q8_group,
            q8_cache=args.q8_cache, no_vnni=args.no_vnni,
            omega_lm_head=args.omega_lm_head,
        )
    if args.dtype == "q8h":
        ap.error("--dtype q8h is supported with --hf or via notebooks/models_xl_q8h.py")
    rc = 0
    for c in (Config(),
              Config(name="tied-no-bias-mha", NH=4, NKV=4, HD=8, bias=False, tied=True, SMAX=16, theta=500000.0),
              Config(name="wide-gqa", D=64, NH=8, NKV=2, HD=8, FF=128, V=64, NL=1, SMAX=32),
              Config(name="lfm2-mixed", NL=4, layer_types=("conv", "attn", "conv", "attn"),
                     conv_k=3, qk_norm=True, SMAX=16),
              # > 20 layers: the unrolled per-layer names must not collide (n_2 + n2_0 was n20)
              Config(name="deep-24", NL=24, D=16, NH=2, NKV=1, HD=8, FF=16, V=8, SMAX=4),
              # SmolLM2-style 30-layer GQA precision check (f64 rmsnorm + exact exp)
              Config(name="smollm2-30", NL=30, D=32, NH=4, NKV=2, HD=8, FF=64, V=16, SMAX=8, theta=100000.0)):
        rc |= self_test(c, dtype=args.dtype, openmp=args.openmp, threads=args.threads)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
