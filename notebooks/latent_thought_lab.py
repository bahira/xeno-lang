#!/usr/bin/env python3
"""Falsifiable experiments on continuous latent thought vs discrete CoT (MIT, clean-room).

Tests Yann LeCun's thesis ("chain of thought is a hack, because real thinking doesn't
happen in words") on two complementary fronts using xeno-lang compiled XL runtimes:

- Experiment A (frozen Qwen/Qwen3-0.6B via XL Q8H-VNNI 4T):
    * Latency benchmark: discrete step() (with LM head) vs think_latent() (no LM head)
      on an exact 32-token prompt prefix.
    * 20 deterministic reasoning problems (10 two-step arithmetic, 10 two-hop lookup)
      with clean 2-shot terse / CoT prompts:
        A0_system1    : direct greedy answer (max 8 toks)
        A1_cot        : discrete Chain-of-Thought (max 36 toks)
        A2_raw_latent : negative control K=4 raw hn feedback (tracks cosine & norm drift)
        A3_soft_top8  : K=4 top-8 softmax convex embedding superposition
        A4_cow_branch : KVCowFork (page_size=16, B=3) energy-scored CoT branching

- Experiment B (trained matched-parameter MicroXLTransformer, online zero-memorization):
    * B1 Multi-Hop Chains (H in {1,2,3} train, OOD H=4):
        - M0_chains  (K=0 direct, scratch)
        - M2_scratch (K=3 latent, scratch, no curriculum — negative control)
        - M1_chains  (discrete CoT, scratch)
        - M2_chains  (COCONUT staged curriculum from M1_chains, K in {0..4} scaling)
    * B2 Branching DAGs with Dead-End Traps off src + decoy TOK_GOAL (compute-matched):
        - M0_br (K=0 direct, 1000 branching steps from base)
        - M1_br (discrete CoT, 1400 branching steps from base)
        - M2_br (COCONUT curriculum, 1400 branching steps from base, K in {0..4})
    * Linear BFS frontier superposition probe on ev_br3 (joint, true_only, trap_only)
    * Export M0_br, M1_br, M2_br, M2_chains to compiled XLModel (f32), verify < 1e-4
      parity and 32/32 answer match, and benchmark median/p95 us/query.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import models_xl  # noqa: E402
from models_xl import Config, XLModel, layout  # noqa: E402
from xl_kv_snap import KVCowFork  # noqa: E402

# --------------------------------------------------------------------------
# Experiment B vocabulary and config
# --------------------------------------------------------------------------

N_NODES = 12
TOK_BOS = 12
TOK_SEP = 13
TOK_Q = 14
TOK_EOS = 17
TOK_PAD = 18
TOK_GOAL = 19
VOCAB_SIZE = 32


def micro_xl_config() -> Config:
    return Config(
        name="micro-xl-latent",
        D=64,
        NH=4,
        NKV=4,
        HD=16,
        FF=128,
        V=VOCAB_SIZE,
        NL=2,
        SMAX=64,
        bias=False,
        tied=True,
        eps=1e-5,
        theta=10000.0,
    )


# --------------------------------------------------------------------------
# Online BFS-verified graph generators (fixed edge count per regime)
# --------------------------------------------------------------------------


def _bfs_dist(adj: dict[int, list[int]], start: int) -> dict[int, int]:
    dist = {start: 0}
    queue = [start]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def gen_chains_batch(
    B: int,
    rng: np.random.Generator,
    *,
    hops_choices: tuple[int, ...] = (1, 2, 3),
    n_nodes: int = N_NODES,
    n_edges: int = 6,
) -> tuple[Any, Any, list[list[int]], list[dict[int, int]]]:
    """Generate disjoint multi-hop chains with fixed edge count (zero padding)."""
    import torch

    P = 1 + 3 * n_edges + 2
    prompts = np.empty((B, P), dtype=np.int64)
    tgts = np.empty(B, dtype=np.int64)
    paths: list[list[int]] = []
    hop_nodes: list[dict[int, int]] = []

    i = 0
    while i < B:
        hops = int(hops_choices[int(rng.integers(0, len(hops_choices)))])
        perm = rng.permutation(n_nodes).tolist()
        if hops + 1 > n_nodes:
            raise ValueError(f"hops={hops} exceeds n_nodes={n_nodes}")
        tp = perm[: hops + 1]
        src, tg = tp[0], tp[-1]
        rem = perm[hops + 1 :]
        edges = [(tp[k], tp[k + 1]) for k in range(hops)]
        edge_set = set(edges)

        need = n_edges - len(edges)
        idx = 0
        while need > 0 and len(rem) - idx - 1 > 0:
            clen = min(need, len(rem) - idx - 1, int(rng.integers(1, 3)))
            for k in range(clen):
                e = (rem[idx + k], rem[idx + k + 1])
                edges.append(e)
                edge_set.add(e)
            idx += clen + 1
            need -= clen
        # Extend decoy chain inside rem if random splits ran short of nodes
        if len(edges) < n_edges:
            dec_nodes = rem
            for a_i in range(len(dec_nodes)):
                for b_i in range(a_i + 1, len(dec_nodes)):
                    if len(edges) >= n_edges:
                        break
                    e = (dec_nodes[a_i], dec_nodes[b_i])
                    if e not in edge_set:
                        edges.append(e)
                        edge_set.add(e)
                if len(edges) >= n_edges:
                    break
        if len(edges) != n_edges:
            continue

        ord_e = rng.permutation(n_edges)
        row = prompts[i]
        row[0] = TOK_BOS
        p = 1
        for ei in ord_e:
            u, v = edges[int(ei)]
            row[p] = u
            row[p + 1] = v
            row[p + 2] = TOK_SEP
            p += 3
        row[p] = TOK_Q
        row[p + 1] = src
        tgts[i] = tg
        paths.append(tp[1:] + [TOK_EOS])
        hop_nodes.append({k: tp[k] for k in range(1, hops + 1)})
        i += 1

    return torch.from_numpy(prompts), torch.from_numpy(tgts), paths, hop_nodes


def gen_branch_dag_batch(
    B: int,
    rng: np.random.Generator,
    *,
    hops_choices: tuple[int, ...] = (1, 2, 3),
    n_nodes: int = N_NODES,
    n_edges: int = 8,
) -> tuple[
    Any,
    Any,
    list[list[int]],
    list[dict[int, list[int]]],
    list[dict[int, list[int]]],
    list[dict[int, list[int]]],
]:
    """Generate branching DAGs where src has both a true path to TOK_GOAL and a dead-end trap.

    - True branch: src -> p1 -> ... -> tg -> TOK_GOAL
    - Unreachable decoy chain: d0 -> ... -> tb -> TOK_GOAL
    - Dead-end trap off src: src -> t1 -> ... -> t_m (no TOK_GOAL)
    """
    import torch

    P = 1 + 3 * n_edges + 2
    prompts = np.empty((B, P), dtype=np.int64)
    tgts = np.empty(B, dtype=np.int64)
    paths: list[list[int]] = []
    frontiers: list[dict[int, list[int]]] = []
    true_by_hop: list[dict[int, list[int]]] = []
    trap_by_hop: list[dict[int, list[int]]] = []

    i = 0
    while i < B:
        hops = int(hops_choices[int(rng.integers(0, len(hops_choices)))])
        perm = rng.permutation(n_nodes).tolist()
        tp = perm[: hops + 1]
        src, tg = tp[0], tp[-1]
        rem = perm[hops + 1 :]
        dlen = 1 if hops >= 3 else 2
        if len(rem) < dlen + 2:
            continue
        dec = rem[: dlen + 1]
        rem = rem[dlen + 1 :]
        tb = dec[-1]

        edges = [(tp[k], tp[k + 1]) for k in range(hops)] + [(tg, TOK_GOAL)]
        edges += [(dec[k], dec[k + 1]) for k in range(dlen)] + [(tb, TOK_GOAL)]
        t_need = n_edges - len(edges)
        if t_need < 1 or len(rem) < t_need:
            continue
        cur = src
        trap: list[int] = []
        for k in range(t_need):
            nxt = rem[k]
            edges.append((cur, nxt))
            trap.append(nxt)
            cur = nxt

        ord_e = rng.permutation(n_edges)
        row = prompts[i]
        row[0] = TOK_BOS
        p = 1
        for ei in ord_e:
            u, v = edges[int(ei)]
            row[p] = u
            row[p + 1] = v
            row[p + 2] = TOK_SEP
            p += 3
        row[p] = TOK_Q
        row[p + 1] = src
        tgts[i] = tg
        paths.append(tp[1:] + [TOK_EOS])

        t_map: dict[int, list[int]] = {}
        r_map: dict[int, list[int]] = {}
        f_map: dict[int, list[int]] = {}
        for k in (1, 2, 3):
            tv = [tp[k]] if k <= hops else []
            rv = [trap[k - 1]] if k <= len(trap) else []
            t_map[k] = tv
            r_map[k] = rv
            f_map[k] = sorted(tv + rv)
        true_by_hop.append(t_map)
        trap_by_hop.append(r_map)
        frontiers.append(f_map)
        i += 1

    return torch.from_numpy(prompts), torch.from_numpy(tgts), paths, frontiers, true_by_hop, trap_by_hop


def verify_graph_batch(prompts: Any, tgts: Any, *, is_branch: bool = False) -> None:
    """Assert BFS reachability and structural trap invariants on a generated batch."""
    arr = prompts.numpy() if hasattr(prompts, "numpy") else np.asarray(prompts)
    tgt_arr = tgts.numpy() if hasattr(tgts, "numpy") else np.asarray(tgts)
    for idx in range(arr.shape[0]):
        row = arr[idx].tolist()
        assert row[0] == TOK_BOS
        assert row[-2] == TOK_Q
        src = int(row[-1])
        tg = int(tgt_arr[idx])
        edges_raw = row[1:-2]
        assert len(edges_raw) % 3 == 0
        adj: dict[int, list[int]] = {}
        nodes_seen: set[int] = {src}
        goal_holders: list[int] = []
        for j in range(0, len(edges_raw), 3):
            u, v, sep = int(edges_raw[j]), int(edges_raw[j + 1]), int(edges_raw[j + 2])
            assert sep == TOK_SEP
            adj.setdefault(u, []).append(v)
            nodes_seen.add(u)
            if v == TOK_GOAL:
                goal_holders.append(u)
            else:
                nodes_seen.add(v)
        dist = _bfs_dist(adj, src)
        assert tg in dist, f"sample {idx}: target {tg} unreachable from {src}"
        if not is_branch:
            assert not adj.get(tg), f"sample {idx}: chain target {tg} has outgoing edge"
            sinks = [v for v in nodes_seen if not adj.get(v)]
            assert len(sinks) >= 2, f"sample {idx}: expected >=2 sinks, got {sinks}"
        else:
            assert len(adj.get(src, ())) >= 2, f"sample {idx}: expected branching at src={src}"
            assert tg in goal_holders, f"sample {idx}: target {tg} missing TOK_GOAL edge"
            decoy_goals = [u for u in goal_holders if u != tg and u not in dist]
            assert len(decoy_goals) >= 1, f"sample {idx}: missing unreachable decoy TOK_GOAL"


# --------------------------------------------------------------------------
# PyTorch MicroXLTransformer (bit-for-bit matched to models_xl.py)
# --------------------------------------------------------------------------


def _build_micro_xl_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MicroRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xd = x.double()
            rs = torch.sqrt(xd.pow(2).mean(dim=-1, keepdim=True) + float(self.eps)).to(x.dtype)
            return (x / rs) * self.weight

    def apply_split_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        a = x[..., :half]
        b = x[..., half:]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    class MicroBlock(nn.Module):
        def __init__(self, cfg: Config) -> None:
            super().__init__()
            D, QD, KV, FF = cfg.D, cfg.NH * cfg.HD, cfg.NKV * cfg.HD, cfg.FF
            self.cfg = cfg
            self.r1 = MicroRMSNorm(D, cfg.eps)
            self.wq = nn.Linear(D, QD, bias=False)
            self.wk = nn.Linear(D, KV, bias=False)
            self.wv = nn.Linear(D, KV, bias=False)
            self.wo = nn.Linear(QD, D, bias=False)
            self.r2 = MicroRMSNorm(D, cfg.eps)
            self.gate = nn.Linear(D, FF, bias=False)
            self.up = nn.Linear(D, FF, bias=False)
            self.down = nn.Linear(FF, D, bias=False)

        def forward(
            self,
            h: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            B, T, _ = h.shape
            c = self.cfg
            g_rep = c.NH // c.NKV
            n = self.r1(h)
            q = apply_split_rope(self.wq(n).view(B, T, c.NH, c.HD).transpose(1, 2), cos, sin)
            k = apply_split_rope(self.wk(n).view(B, T, c.NKV, c.HD).transpose(1, 2), cos, sin)
            v = self.wv(n).view(B, T, c.NKV, c.HD).transpose(1, 2)
            if g_rep > 1:
                k = k.repeat_interleave(g_rep, dim=1)
                v = v.repeat_interleave(g_rep, dim=1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(c.HD))
            scores = scores.masked_fill(~attn_mask, float("-inf"))
            att = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(B, T, c.NH * c.HD)
            h = h + self.wo(att)
            n2 = self.r2(h)
            return h + self.down(F.silu(self.gate(n2)) * self.up(n2))

    class MicroXLTransformer(nn.Module):
        def __init__(self, cfg: Config) -> None:
            super().__init__()
            assert not cfg.bias and cfg.tied and not cfg.qk_norm
            assert all(t == "attn" for t in models_xl.layer_types(cfg))
            self.cfg = cfg
            self.emb = nn.Embedding(cfg.V, cfg.D)
            self.blocks = nn.ModuleList([MicroBlock(cfg) for _ in range(cfg.NL)])
            self.norm = MicroRMSNorm(cfg.D, cfg.eps)
            self._init_weights()

            half = cfg.HD // 2
            d = torch.arange(half, dtype=torch.float64)
            inv = 1.0 / (float(cfg.theta) ** (2.0 * d / float(cfg.HD)))
            pos = torch.arange(cfg.SMAX, dtype=torch.float64).unsqueeze(1)
            ang = pos * inv.unsqueeze(0)
            self.register_buffer("rope_cos", torch.cos(ang).float().view(1, 1, cfg.SMAX, half), persistent=False)
            self.register_buffer("rope_sin", torch.sin(ang).float().view(1, 1, cfg.SMAX, half), persistent=False)

        def _init_weights(self) -> None:
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            for blk in self.blocks:
                for lin in (blk.wq, blk.wk, blk.wv, blk.wo, blk.gate, blk.up, blk.down):
                    nn.init.normal_(lin.weight, mean=0.0, std=0.08)
                nn.init.ones_(blk.r1.weight)
                nn.init.ones_(blk.r2.weight)
            nn.init.ones_(self.norm.weight)

        def forward_embeds(self, x: torch.Tensor) -> torch.Tensor:
            T = x.shape[1]
            cos = self.rope_cos[:, :, :T, :]
            sin = self.rope_sin[:, :, :T, :]
            mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device)).view(1, 1, T, T)
            h = x
            for blk in self.blocks:
                h = blk(h, cos, sin, mask)
            return self.norm(h)

        def project_logits(self, hn: torch.Tensor) -> torch.Tensor:
            return F.linear(hn, self.emb.weight)

        def forward_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            hn = self.forward_embeds(self.emb(tokens))
            return self.project_logits(hn), hn

        def forward_prefix_kv(
            self, prompt_tokens: torch.Tensor
        ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
            B, P = prompt_tokens.shape
            c = self.cfg
            g_rep = c.NH // c.NKV
            h = self.emb(prompt_tokens)
            cos_p = self.rope_cos[:, :, :P, :]
            sin_p = self.rope_sin[:, :, :P, :]
            mask = torch.tril(torch.ones((P, P), dtype=torch.bool, device=h.device)).view(1, 1, P, P)
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in self.blocks:
                n = blk.r1(h)
                q = apply_split_rope(blk.wq(n).view(B, P, c.NH, c.HD).transpose(1, 2), cos_p, sin_p)
                k = apply_split_rope(blk.wk(n).view(B, P, c.NKV, c.HD).transpose(1, 2), cos_p, sin_p)
                v = blk.wv(n).view(B, P, c.NKV, c.HD).transpose(1, 2)
                ks.append(k)
                vs.append(v)
                ke = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
                ve = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v
                sc = (torch.matmul(q, ke.transpose(-2, -1)) / math.sqrt(float(c.HD))).masked_fill(~mask, float("-inf"))
                att = torch.matmul(F.softmax(sc, dim=-1), ve).transpose(1, 2).contiguous().view(B, P, c.NH * c.HD)
                h = h + blk.wo(att)
                n2 = blk.r2(h)
                h = h + blk.down(F.silu(blk.gate(n2)) * blk.up(n2))
            return self.norm(h[:, -1:, :]), ks, vs

        def step_kv(
            self,
            x_vec: torch.Tensor,
            pos: int,
            ks: list[torch.Tensor],
            vs: list[torch.Tensor],
        ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
            B = x_vec.shape[0]
            c = self.cfg
            g_rep = c.NH // c.NKV
            cs = self.rope_cos[:, :, pos : pos + 1, :]
            sn = self.rope_sin[:, :, pos : pos + 1, :]
            x = x_vec
            new_ks: list[torch.Tensor] = []
            new_vs: list[torch.Tensor] = []
            for li, blk in enumerate(self.blocks):
                n = blk.r1(x)
                q = apply_split_rope(blk.wq(n).view(B, 1, c.NH, c.HD).transpose(1, 2), cs, sn)
                k1 = apply_split_rope(blk.wk(n).view(B, 1, c.NKV, c.HD).transpose(1, 2), cs, sn)
                v1 = blk.wv(n).view(B, 1, c.NKV, c.HD).transpose(1, 2)
                k = torch.cat((ks[li], k1), dim=2)
                v = torch.cat((vs[li], v1), dim=2)
                new_ks.append(k)
                new_vs.append(v)
                ke = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
                ve = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v
                sc = torch.matmul(q, ke.transpose(-2, -1)) / math.sqrt(float(c.HD))
                att = torch.matmul(F.softmax(sc, dim=-1), ve).transpose(1, 2).contiguous().view(B, 1, c.NH * c.HD)
                x = x + blk.wo(att)
                n2 = blk.r2(x)
                x = x + blk.down(F.silu(blk.gate(n2)) * blk.up(n2))
            return self.norm(x), new_ks, new_vs

        def forward_latent(
            self,
            prompt_tokens: torch.Tensor,
            n_latent: int,
            *,
            return_trace: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
            """Differentiable KV-cached latent rollout matching XLModel.prefill + think_latent."""
            P = prompt_tokens.shape[1]
            hn, ks, vs = self.forward_prefix_kv(prompt_tokens)
            trace = [hn[:, 0, :]] if return_trace else []
            for s in range(n_latent):
                hn, ks, vs = self.step_kv(hn, P + s, ks, vs)
                if return_trace:
                    trace.append(hn[:, 0, :])
            last_hn = hn[:, 0, :]
            return self.project_logits(last_hn), last_hn, trace

        def forward_coconut_stage(
            self,
            prompt_tokens: torch.Tensor,
            n_latent: int,
            tail_tokens: torch.Tensor,
        ) -> torch.Tensor:
            """Run n_latent continuous steps then teacher-force discrete tail_tokens."""
            P = prompt_tokens.shape[1]
            hn, ks, vs = self.forward_prefix_kv(prompt_tokens)
            for s in range(n_latent):
                hn, ks, vs = self.step_kv(hn, P + s, ks, vs)
            L = tail_tokens.shape[1]
            logits_list = [self.project_logits(hn[:, 0, :])]
            for j in range(L - 1):
                emb_in = self.emb(tail_tokens[:, j].clamp(min=0)).unsqueeze(1)
                hn, ks, vs = self.step_kv(emb_in, P + n_latent + j, ks, vs)
                logits_list.append(self.project_logits(hn[:, 0, :]))
            return torch.stack(logits_list, dim=1)

    return MicroXLTransformer


_MICRO_CLS = None


def MicroXLTransformer(cfg: Config):
    global _MICRO_CLS
    if _MICRO_CLS is None:
        _MICRO_CLS = _build_micro_xl_class()
    return _MICRO_CLS(cfg)


def export_to_models_xl_weights(pt_model: Any, cfg: Config) -> np.ndarray:
    """Export MicroXLTransformer parameters into flat models_xl f32 layout."""
    off = layout(cfg)
    w = np.zeros(off["WT"], dtype=np.float32)

    def put(offset: int, t: Any) -> None:
        arr = t.detach().cpu().float().numpy().ravel()
        w[offset : offset + arr.size] = arr

    put(off["EMB"], pt_model.emb.weight)
    put(off["NORM"], pt_model.norm.weight)
    for i, blk in enumerate(pt_model.blocks):
        li = off["L"][i]
        put(li["R1"], blk.r1.weight)
        put(li["WQ"], blk.wq.weight)
        put(li["WK"], blk.wk.weight)
        put(li["WV"], blk.wv.weight)
        put(li["WO"], blk.wo.weight)
        put(li["R2"], blk.r2.weight)
        put(li["GATE"], blk.gate.weight)
        put(li["UP"], blk.up.weight)
        put(li["DOWN"], blk.down.weight)
    return w


# --------------------------------------------------------------------------
# Linear probe helpers (closed-form ridge + rank AUROC in pure NumPy)
# --------------------------------------------------------------------------


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    rank_sum = float(ranks[pos].sum())
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_ridge_probe_metrics(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, lam: float = 1.0
) -> dict[str, Any]:
    ones_tr = np.ones((X_tr.shape[0], 1), dtype=np.float64)
    ones_te = np.ones((X_te.shape[0], 1), dtype=np.float64)
    Xb_tr = np.hstack((X_tr.astype(np.float64), ones_tr))
    Xb_te = np.hstack((X_te.astype(np.float64), ones_te))
    d = Xb_tr.shape[1]
    reg = lam * np.eye(d, dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb_tr.T @ Xb_tr + reg, Xb_tr.T @ Y_tr.astype(np.float64))
    preds = Xb_te @ W
    aurocs = []
    f1s = []
    for c_idx in range(Y_te.shape[1]):
        yt = Y_te[:, c_idx]
        yp = preds[:, c_idx]
        a = _binary_auroc(yt, yp)
        if a is not None:
            aurocs.append(a)
        yhat = (yp >= 0.5).astype(np.int32)
        tp = int(((yhat == 1) & (yt == 1)).sum())
        fp = int(((yhat == 1) & (yt == 0)).sum())
        fn = int(((yhat == 0) & (yt == 1)).sum())
        if 2 * tp + fp + fn > 0:
            f1s.append((2.0 * tp) / (2.0 * tp + fp + fn))
    return {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else None,
        "macro_f1": float(np.mean(f1s)) if f1s else None,
        "n_valid_classes": len(aurocs),
    }


def _node_targets(node_maps: list[dict[int, list[int]]], hop: int) -> np.ndarray:
    Y = np.zeros((len(node_maps), N_NODES), dtype=np.float32)
    for i, nm in enumerate(node_maps):
        for v in nm.get(hop, ()):
            Y[i, v] = 1.0
    return Y


# --------------------------------------------------------------------------
# Experiment B helpers (online warmup + cosine training, eval, XL export)
# --------------------------------------------------------------------------


def _set_lr(opt: Any, lr: float, step: int, total_steps: int, warmup: int) -> None:
    if step <= warmup:
        cur = lr * step / max(1, warmup)
    else:
        prog = (step - warmup) / max(1, total_steps - warmup)
        cur = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
    for pg in opt.param_groups:
        pg["lr"] = cur


def _eval_latent(model: Any, prompts: Any, tgts: Any, n_latent: int) -> float:
    import torch

    model.eval()
    with torch.no_grad():
        lg, _, _ = model.forward_latent(prompts, n_latent)
        return float((lg.argmax(dim=-1) == tgts).float().mean().item())


def _eval_cot(model: Any, prompts: Any, tgts: Any, *, max_steps: int = 6) -> float:
    import torch

    model.eval()
    with torch.no_grad():
        seq = prompts.clone()
        B_ = seq.shape[0]
        done = torch.zeros(B_, dtype=torch.bool)
        last_node = torch.full((B_,), -1, dtype=torch.long)
        for _ in range(max_steps):
            lg, _ = model.forward_tokens(seq)
            nx = lg[:, -1].argmax(dim=-1)
            is_eos = nx == TOK_EOS
            last_node = torch.where((~done) & (~is_eos), nx, last_node)
            done = done | is_eos
            seq = torch.cat((seq, nx.unsqueeze(1)), dim=1)
        return float((last_node == tgts).float().mean().item())


def _train_cot_steps(
    model: Any,
    batch_fn,
    *,
    steps: int,
    lr: float,
    warmup: int,
    cfg: Config,
) -> float:
    import torch
    import torch.nn.functional as F

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    last_loss = 0.0
    for st in range(1, steps + 1):
        model.train()
        toks, paths = batch_fn()
        B_, P = toks.shape
        ml = P + max(len(p) for p in paths)
        inp = torch.full((B_, ml - 1), TOK_PAD, dtype=torch.long)
        tgt = torch.full((B_, ml - 1), -100, dtype=torch.long)
        inp[:, :P] = toks
        for j, pth in enumerate(paths):
            L = len(pth)
            if L > 1:
                inp[j, P : P + L - 1] = torch.tensor(pth[:-1], dtype=torch.long)
            tgt[j, P - 1 : P - 1 + L] = torch.tensor(pth, dtype=torch.long)
        _set_lr(opt, lr, st, steps, warmup)
        lg, _ = model.forward_tokens(inp)
        loss = F.cross_entropy(lg.view(-1, cfg.V), tgt.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def _train_latent_steps(
    model: Any,
    batch_fn,
    *,
    n_latent: int,
    steps: int,
    lr: float,
    warmup: int,
) -> float:
    import torch
    import torch.nn.functional as F

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    last_loss = 0.0
    for st in range(1, steps + 1):
        model.train()
        toks, tgts = batch_fn()
        _set_lr(opt, lr, st, steps, warmup)
        lg, _, _ = model.forward_latent(toks, n_latent)
        loss = F.cross_entropy(lg, tgts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    return last_loss


def _train_coconut_curriculum(
    model: Any,
    batch_fn,
    stages: list[tuple[int, int, int, float]],
    cfg: Config,
) -> list[dict[str, float]]:
    """Run staged COCONUT replacement: (n_latent, drop_k, n_steps, lr)."""
    import torch
    import torch.nn.functional as F

    logs: list[dict[str, float]] = []
    for stage_idx, (n_lat, drop_k, n_st, lr_s) in enumerate(stages, start=1):
        opt = torch.optim.AdamW(model.parameters(), lr=lr_s, weight_decay=0.01)
        is_final = stage_idx == len(stages)
        warmup = min(30, max(5, n_st // 8))
        last_loss = 0.0
        for st in range(1, n_st + 1):
            model.train()
            toks, tgts, paths = batch_fn()
            _set_lr(opt, lr_s, st, n_st, warmup)
            if not is_final:
                tails: list[list[int]] = []
                for pth in paths:
                    nodes = pth[:-1]
                    rem_nodes = nodes[min(drop_k, len(nodes) - 1) :]
                    tails.append(rem_nodes + [TOK_EOS])
                ml = max(len(x) for x in tails)
                tt = torch.full((toks.shape[0], ml), -100, dtype=torch.long)
                for j, tl in enumerate(tails):
                    tt[j, : len(tl)] = torch.tensor(tl, dtype=torch.long)
                lg = model.forward_coconut_stage(toks, n_lat, tt)
                loss = F.cross_entropy(lg.reshape(-1, cfg.V), tt.reshape(-1), ignore_index=-100)
            else:
                lg, _, _ = model.forward_latent(toks, n_lat)
                loss = F.cross_entropy(lg, tgts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
        logs.append({"stage": float(stage_idx), "n_latent": float(n_lat), "steps": float(n_st), "final_loss": last_loss})
    return logs


def _verify_and_bench_xl_export(
    cfg: Config,
    pt_model: Any,
    prompts: Any,
    *,
    mode: str,  # "m0", "m1", "m2"
    n_latent: int = 3,
    n_check: int = 32,
) -> dict[str, Any]:
    import torch

    sub_p = prompts[:n_check]
    w = export_to_models_xl_weights(pt_model, cfg)
    xm = XLModel(cfg, w, dtype="f32", openmp=False)
    pt_model.eval()
    try:
        max_abs = 0.0
        matches = 0
        rows = [sub_p[i].tolist() for i in range(n_check)]
        with torch.no_grad():
            for i, p_list in enumerate(rows):
                xm.kc.fill(0.0)
                xm.vc.fill(0.0)
                xm.cc.fill(0.0)
                P = len(p_list)
                t_one = sub_p[i : i + 1]
                if mode == "m0":
                    xl_lg = xm.prefill(p_list)
                    pt_lg, _ = pt_model.forward_tokens(t_one)
                    pt_vec = pt_lg[0, -1].numpy()
                    max_abs = max(max_abs, float(np.abs(xl_lg - pt_vec).max()))
                    matches += int(int(xl_lg.argmax()) == int(pt_vec.argmax()))
                elif mode == "m2":
                    xm.prefill(p_list)
                    xl_lg = xm.think_latent(xm.hn, P, n_latent, compute_logits=True)
                    pt_lg, _, _ = pt_model.forward_latent(t_one, n_latent)
                    pt_vec = pt_lg[0].numpy()
                    max_abs = max(max_abs, float(np.abs(xl_lg - pt_vec).max()))
                    matches += int(int(xl_lg.argmax()) == int(pt_vec.argmax()))
                else:  # m1 CoT greedy decode until TOK_EOS
                    xl_lg = xm.prefill(p_list)
                    pt_seq = list(p_list)
                    pt_lg_all, _ = pt_model.forward_tokens(t_one)
                    pt_vec = pt_lg_all[0, -1].numpy()
                    max_abs = max(max_abs, float(np.abs(xl_lg - pt_vec).max()))
                    xl_last = -1
                    pt_last = -1
                    xl_done = False
                    pt_done = False
                    pos = P
                    cur_xl = xl_lg
                    cur_pt = pt_vec
                    for _ in range(6):
                        nx = int(cur_xl.argmax())
                        np_ = int(cur_pt.argmax())
                        if not xl_done:
                            if nx == TOK_EOS:
                                xl_done = True
                            else:
                                xl_last = nx
                        if not pt_done:
                            if np_ == TOK_EOS:
                                pt_done = True
                            else:
                                pt_last = np_
                        if xl_done and pt_done:
                            break
                        if pos >= cfg.SMAX:
                            break
                        cur_xl = xm.step(nx, pos)
                        pt_seq.append(np_)
                        pt_lg_all, _ = pt_model.forward_tokens(torch.tensor([pt_seq], dtype=torch.long))
                        cur_pt = pt_lg_all[0, -1].numpy()
                        max_abs = max(max_abs, float(np.abs(cur_xl - cur_pt).max()))
                        pos += 1
                    matches += int(xl_last == pt_last)

        # Warmup
        for p_list in rows[:4]:
            xm.kc.fill(0.0)
            xm.vc.fill(0.0)
            xm.cc.fill(0.0)
            xm.prefill(p_list)
            if mode == "m2":
                xm.think_latent(xm.hn, len(p_list), n_latent, compute_logits=True)

        times_us: list[float] = []
        think_only_us: list[float] = []
        for _ in range(3):
            for p_list in rows:
                xm.kc.fill(0.0)
                xm.vc.fill(0.0)
                xm.cc.fill(0.0)
                P = len(p_list)
                t0 = time.perf_counter_ns()
                lg = xm.prefill(p_list)
                if mode == "m2":
                    tt0 = time.perf_counter_ns()
                    xm.think_latent(xm.hn, P, n_latent, compute_logits=True)
                    think_only_us.append((time.perf_counter_ns() - tt0) / 1e3)
                elif mode == "m1":
                    pos = P
                    for _st in range(6):
                        nx = int(lg.argmax())
                        if nx == TOK_EOS or pos >= cfg.SMAX:
                            break
                        lg = xm.step(nx, pos)
                        pos += 1
                times_us.append((time.perf_counter_ns() - t0) / 1e3)

        out: dict[str, Any] = {
            "n_checked": n_check,
            "max_abs_diff": max_abs,
            "answer_match_count": matches,
            "answer_match_pct": 100.0 * matches / n_check,
            "median_us_per_query": float(np.median(times_us)),
            "p95_us_per_query": float(np.percentile(times_us, 95)),
        }
        if think_only_us:
            out["median_think_only_us"] = float(np.median(think_only_us))
        return out
    finally:
        xm.close()


def run_exp_b() -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    cfg = micro_xl_config()
    bs = 128

    torch.manual_seed(0)
    rand_m = MicroXLTransformer(cfg)
    n_params = sum(p.numel() for p in rand_m.parameters())
    print(f"[Exp B] MicroXLTransformer params={n_params:,} | NL={cfg.NL} D={cfg.D} NH={cfg.NH} NKV={cfg.NKV} threads=1")

    # Deterministic eval sets (B=256 each)
    ev_c1 = gen_chains_batch(256, np.random.default_rng(201), hops_choices=(1,))
    ev_c2 = gen_chains_batch(256, np.random.default_rng(202), hops_choices=(2,))
    ev_c3 = gen_chains_batch(256, np.random.default_rng(203), hops_choices=(3,))
    ev_c4 = gen_chains_batch(256, np.random.default_rng(204), hops_choices=(4,))
    ev_br1 = gen_branch_dag_batch(256, np.random.default_rng(301), hops_choices=(1,))
    ev_br2 = gen_branch_dag_batch(256, np.random.default_rng(302), hops_choices=(2,))
    ev_br3 = gen_branch_dag_batch(256, np.random.default_rng(303), hops_choices=(3,))
    ev_br4 = gen_branch_dag_batch(256, np.random.default_rng(304), hops_choices=(4,), n_edges=9)

    # ---- Sub-suite B1: Multi-hop chains ----
    rng_m0 = np.random.default_rng(11)
    torch.manual_seed(11)
    m0_ch = MicroXLTransformer(cfg)
    t0 = time.perf_counter()
    _train_latent_steps(
        m0_ch, lambda: gen_chains_batch(bs, rng_m0)[:2], n_latent=0, steps=500, lr=4e-3, warmup=50
    )
    t_m0_ch = time.perf_counter() - t0

    rng_ms = np.random.default_rng(13)
    torch.manual_seed(13)
    m2_scr = MicroXLTransformer(cfg)
    t0 = time.perf_counter()
    _train_latent_steps(
        m2_scr, lambda: gen_chains_batch(bs, rng_ms)[:2], n_latent=3, steps=500, lr=4e-3, warmup=50
    )
    t_m2_scr = time.perf_counter() - t0

    rng_m1 = np.random.default_rng(12)
    torch.manual_seed(12)
    m1_ch = MicroXLTransformer(cfg)
    t0 = time.perf_counter()
    _train_cot_steps(
        m1_ch, lambda: (lambda x: (x[0], x[2]))(gen_chains_batch(bs, rng_m1)), steps=500, lr=4e-3, warmup=50, cfg=cfg
    )
    t_m1_ch = time.perf_counter() - t0

    m2_ch = copy.deepcopy(m1_ch)
    rng_m2 = np.random.default_rng(14)
    t0 = time.perf_counter()
    c_stages = [(1, 1, 200, 2e-3), (2, 2, 200, 2e-3), (3, 3, 300, 2e-3)]
    c_logs = _train_coconut_curriculum(m2_ch, lambda: gen_chains_batch(bs, rng_m2)[:3], c_stages, cfg)
    t_m2_ch = time.perf_counter() - t0

    def _eval_chain_lat(mod, k):
        return {
            "H1": _eval_latent(mod, ev_c1[0], ev_c1[1], k),
            "H2": _eval_latent(mod, ev_c2[0], ev_c2[1], k),
            "H3": _eval_latent(mod, ev_c3[0], ev_c3[1], k),
            "OOD4": _eval_latent(mod, ev_c4[0], ev_c4[1], k),
        }

    b1_res = {
        "M0_chains": _eval_chain_lat(m0_ch, 0),
        "M2_scratch": _eval_chain_lat(m2_scr, 3),
        "M1_chains": {
            "H1": _eval_cot(m1_ch, ev_c1[0], ev_c1[1]),
            "H2": _eval_cot(m1_ch, ev_c2[0], ev_c2[1]),
            "H3": _eval_cot(m1_ch, ev_c3[0], ev_c3[1]),
            "OOD4": _eval_cot(m1_ch, ev_c4[0], ev_c4[1]),
        },
        "M2_chains_k3": _eval_chain_lat(m2_ch, 3),
        "M2_chains_k4": _eval_chain_lat(m2_ch, 4),
        "M2_chains_k_scaling": {f"K={k}": _eval_chain_lat(m2_ch, k) for k in (0, 1, 2, 3, 4)},
        "curriculum_logs": c_logs,
        "train_seconds": {"M0_chains": t_m0_ch, "M2_scratch": t_m2_scr, "M1_chains": t_m1_ch, "M2_chains": t_m2_ch},
    }
    print(
        f"[Exp B1 Chains] M0={b1_res['M0_chains']['H3']:.3f} M2_scr={b1_res['M2_scratch']['H3']:.3f} "
        f"M1={b1_res['M1_chains']['H3']:.3f}/OOD4={b1_res['M1_chains']['OOD4']:.3f} "
        f"M2(K=3)={b1_res['M2_chains_k3']['H3']:.3f}/OOD4(K=4)={b1_res['M2_chains_k4']['OOD4']:.3f}"
    )

    # ---- Sub-suite B2: Branching DAGs with dead-end traps (compute-matched 1400 branching steps) ----
    rng_s0b = np.random.default_rng(21)
    m1_s0b = copy.deepcopy(m1_ch)
    t0 = time.perf_counter()
    _train_cot_steps(
        m1_s0b, lambda: (lambda x: (x[0], x[2]))(gen_branch_dag_batch(bs, rng_s0b)), steps=500, lr=3e-3, warmup=40, cfg=cfg
    )
    t_s0b = time.perf_counter() - t0

    # M1_br: +900 branching CoT steps => 1400 total branching steps
    rng_b1 = np.random.default_rng(22)
    m1_br = copy.deepcopy(m1_s0b)
    t0 = time.perf_counter()
    _train_cot_steps(
        m1_br, lambda: (lambda x: (x[0], x[2]))(gen_branch_dag_batch(bs, rng_b1)), steps=900, lr=2.5e-3, warmup=40, cfg=cfg
    )
    t_m1_br = t_s0b + (time.perf_counter() - t0)

    # M0_br: 1000 branching K=0 steps from base
    rng_b0 = np.random.default_rng(20)
    m0_br = copy.deepcopy(m1_ch)
    t0 = time.perf_counter()
    _train_latent_steps(
        m0_br, lambda: gen_branch_dag_batch(bs, rng_b0)[:2], n_latent=0, steps=1000, lr=3e-3, warmup=40
    )
    t_m0_br = time.perf_counter() - t0

    # M2_br: COCONUT curriculum +250 +250 +400 => 1400 total branching steps (compute-matched to M1_br)
    rng_b2 = np.random.default_rng(23)
    m2_br = copy.deepcopy(m1_s0b)
    t0 = time.perf_counter()
    br_stages = [(1, 1, 250, 2.5e-3), (2, 2, 250, 2.5e-3), (3, 3, 400, 2.5e-3)]
    br_logs = _train_coconut_curriculum(m2_br, lambda: gen_branch_dag_batch(bs, rng_b2)[:3], br_stages, cfg)
    t_m2_br = t_s0b + (time.perf_counter() - t0)

    def _eval_br_lat(mod, k):
        return {
            "BR1": _eval_latent(mod, ev_br1[0], ev_br1[1], k),
            "BR2": _eval_latent(mod, ev_br2[0], ev_br2[1], k),
            "BR3": _eval_latent(mod, ev_br3[0], ev_br3[1], k),
            "OOD_BR4": _eval_latent(mod, ev_br4[0], ev_br4[1], k),
        }

    b2_res = {
        "branch_steps": {"M0_br": 1000, "M1_br": 1400, "M2_br": 1400},
        "M0_br": _eval_br_lat(m0_br, 0),
        "M1_br": {
            "BR1": _eval_cot(m1_br, ev_br1[0], ev_br1[1]),
            "BR2": _eval_cot(m1_br, ev_br2[0], ev_br2[1]),
            "BR3": _eval_cot(m1_br, ev_br3[0], ev_br3[1]),
            "OOD_BR4": _eval_cot(m1_br, ev_br4[0], ev_br4[1]),
        },
        "M2_br_k3": _eval_br_lat(m2_br, 3),
        "M2_br_k4": _eval_br_lat(m2_br, 4),
        "M2_br_k_scaling": {f"K={k}": _eval_br_lat(m2_br, k) for k in (0, 1, 2, 3, 4)},
        "curriculum_logs": br_logs,
        "train_seconds": {"M0_br": t_m0_br, "M1_br": t_m1_br, "M2_br": t_m2_br},
    }
    print(
        f"[Exp B2 Branch] M0={b2_res['M0_br']['BR2']:.3f}/{b2_res['M0_br']['BR3']:.3f} | "
        f"M1(1400st)={b2_res['M1_br']['BR1']:.3f}/{b2_res['M1_br']['BR2']:.3f}/{b2_res['M1_br']['BR3']:.3f} | "
        f"M2(1400st,K=3)={b2_res['M2_br_k3']['BR1']:.3f}/{b2_res['M2_br_k3']['BR2']:.3f}/{b2_res['M2_br_k3']['BR3']:.3f} "
        f"(OOD_BR4 K=4: {b2_res['M2_br_k4']['OOD_BR4']:.3f})"
    )

    # ---- BFS Frontier Superposition Probe on ev_br3 (180 train / 76 test) ----
    m2_br.eval()
    m0_br.eval()
    rand_m.eval()
    with torch.no_grad():
        _, _, tr_m2 = m2_br.forward_latent(ev_br3[0], 3, return_trace=True)
        _, _, tr_m0 = m0_br.forward_latent(ev_br3[0], 3, return_trace=True)
        _, _, tr_rd = rand_m.forward_latent(ev_br3[0], 3, return_trace=True)
    tr_m2_np = [t.numpy() for t in tr_m2]
    tr_m0_np = [t.numpy() for t in tr_m0]
    tr_rd_np = [t.numpy() for t in tr_rd]

    n_ptr = 180
    probe_out: dict[str, Any] = {}
    for view_name, maps in (
        ("frontier", ev_br3[3]),
        ("true_only", ev_br3[4]),
        ("trap_only", ev_br3[5]),
    ):
        probe_out[view_name] = {}
        for hop in (1, 2, 3):
            Y = _node_targets(maps, hop)
            if int(Y[:n_ptr].sum()) == 0 or int(Y[n_ptr:].sum()) == 0:
                continue
            probe_out[view_name][f"hop_{hop}"] = {
                "m2_h0": _fit_ridge_probe_metrics(tr_m2_np[0][:n_ptr], Y[:n_ptr], tr_m2_np[0][n_ptr:], Y[n_ptr:]),
                "m2_h1": _fit_ridge_probe_metrics(tr_m2_np[1][:n_ptr], Y[:n_ptr], tr_m2_np[1][n_ptr:], Y[n_ptr:]),
                "m2_h2": _fit_ridge_probe_metrics(tr_m2_np[2][:n_ptr], Y[:n_ptr], tr_m2_np[2][n_ptr:], Y[n_ptr:]),
                "m2_h3": _fit_ridge_probe_metrics(tr_m2_np[3][:n_ptr], Y[:n_ptr], tr_m2_np[3][n_ptr:], Y[n_ptr:]),
                "m0_h0": _fit_ridge_probe_metrics(tr_m0_np[0][:n_ptr], Y[:n_ptr], tr_m0_np[0][n_ptr:], Y[n_ptr:]),
                "rand_hk": _fit_ridge_probe_metrics(tr_rd_np[hop][:n_ptr], Y[:n_ptr], tr_rd_np[hop][n_ptr:], Y[n_ptr:]),
            }

    # ---- Export to compiled XLModel (f32), verify < 1e-4 parity & us/query ----
    xl_exports = {
        "M0_br": _verify_and_bench_xl_export(cfg, m0_br, ev_br3[0], mode="m0", n_check=32),
        "M1_br": _verify_and_bench_xl_export(cfg, m1_br, ev_br3[0], mode="m1", n_check=32),
        "M2_br_k3": _verify_and_bench_xl_export(cfg, m2_br, ev_br3[0], mode="m2", n_latent=3, n_check=32),
        "M2_chains_k4_ood4": _verify_and_bench_xl_export(cfg, m2_ch, ev_c4[0], mode="m2", n_latent=4, n_check=32),
    }
    for name, xr in xl_exports.items():
        print(
            f"[Exp B XL] {name:18s}: max_abs={xr['max_abs_diff']:.2e} "
            f"match={xr['answer_match_count']}/{xr['n_checked']} "
            f"med={xr['median_us_per_query']:.1f} us"
            + (f" (think={xr['median_think_only_us']:.1f} us)" if "median_think_only_us" in xr else "")
        )

    return {
        "config": {
            "D": cfg.D,
            "NH": cfg.NH,
            "NKV": cfg.NKV,
            "HD": cfg.HD,
            "FF": cfg.FF,
            "V": cfg.V,
            "NL": cfg.NL,
            "SMAX": cfg.SMAX,
            "n_params": n_params,
            "batch_size": bs,
            "torch_threads": 1,
        },
        "b1_chains": b1_res,
        "b2_branching": b2_res,
        "bfs_frontier_probe_br3": probe_out,
        "xl_export_and_bench": xl_exports,
    }


# --------------------------------------------------------------------------
# Experiment A: Frozen Qwen/Qwen3-0.6B (XL Q8H-VNNI 4T)
# --------------------------------------------------------------------------

ARITH_BASE_TMPL = (
    "Q: What is (5 + 3) * 2?\nA: 16\n"
    "Q: What is (10 - 4) * 3?\nA: 18\n"
    "Q: {q}\nA:"
)
ARITH_COT_TMPL = (
    "Q: What is (5 + 3) * 2?\nSteps: 5 + 3 = 8; 8 * 2 = 16. Answer: 16\n"
    "Q: What is (10 - 4) * 3?\nSteps: 10 - 4 = 6; 6 * 3 = 18. Answer: 18\n"
    "Q: {q}\nSteps:"
)
LOOKUP_BASE_TMPL = (
    "Q: Tom lives in Rome. Rome is in Italy. Which country does Tom live in?\nA: Italy\n"
    "Q: Mia owns a Poodle. A Poodle is a dog. What type of animal does Mia own?\nA: dog\n"
    "Q: {q}\nA:"
)
LOOKUP_COT_TMPL = (
    "Q: Tom lives in Rome. Rome is in Italy. Which country does Tom live in?\nSteps: Tom -> Rome -> Italy. Answer: Italy\n"
    "Q: Mia owns a Poodle. A Poodle is a dog. What type of animal does Mia own?\nSteps: Mia -> Poodle -> dog. Answer: dog\n"
    "Q: {q}\nSteps:"
)


def _exp_a_problems() -> list[dict[str, Any]]:
    arith = [
        ("What is (14 + 9) * 3?", "69"),
        ("What is (27 - 12) * 4?", "60"),
        ("What is (18 + 7) * 5?", "125"),
        ("What is (31 - 16) * 6?", "90"),
        ("What is (12 + 19) * 2?", "62"),
        ("What is (45 - 18) * 3?", "81"),
        ("What is (16 + 8) * 4?", "96"),
        ("What is (50 - 23) * 2?", "54"),
        ("What is (11 + 14) * 7?", "175"),
        ("What is (36 - 19) * 5?", "85"),
    ]
    lookup = [
        ("Alice lives in Lyon. Lyon is in France. Which country does Alice live in?", "france"),
        ("Benoit works at Orion. Orion is headquartered in Madrid. Which city is Benoit's company headquartered in?", "madrid"),
        ("Clara owns a Husky. A Husky is a dog. What type of animal does Clara own?", "dog"),
        ("David reads Chronicle. Chronicle is published in Tokyo. Where is Chronicle published?", "tokyo"),
        ("Elena studies Physics. Physics is taught in Hall B. Which hall teaches Elena's subject?", "hall b"),
        ("Farid drives a Sedan. A Sedan has four wheels. How many wheels does Farid's vehicle have?", "four"),
        ("Grace visits Prado. Prado is a museum. What kind of place does Grace visit?", "museum"),
        ("Hugo plays Cello. Cello uses strings. What does Hugo's instrument use?", "strings"),
        ("Ines drinks Matcha. Matcha comes from Japan. Which country does Ines's drink come from?", "japan"),
        ("Jules flies to Zurich. Zurich is in Switzerland. Which country is Jules flying to?", "switzerland"),
    ]
    out: list[dict[str, Any]] = []
    for idx, (q, ans) in enumerate(arith):
        out.append({"id": f"arith_{idx}", "kind": "arith", "question": q, "answer": ans})
    for idx, (q, ans) in enumerate(lookup):
        out.append({"id": f"lookup_{idx}", "kind": "lookup", "question": q, "answer": ans})
    return out


def _score_answer(kind: str, text: str, target: str) -> bool:
    if kind == "arith":
        nums = re.findall(r"-?\d+", text)
        return bool(nums and nums[-1] == target)
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if target == "four":
        return bool(re.search(r"\b(four|4)\b", low))
    return bool(re.search(r"\b" + re.escape(target) + r"\b", low))


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = float(x.max())
    z = x - m
    return z - math.log(float(np.exp(z).sum()))


def _greedy_decode(
    xl: Any,
    logits: np.ndarray,
    start_pos: int,
    max_new: int,
    eos_ids: set[int],
    nl_ids: set[int],
) -> list[int]:
    out: list[int] = []
    pos = start_pos
    lg = logits
    for _ in range(max_new):
        nxt = int(lg.argmax())
        out.append(nxt)
        if nxt in eos_ids or (nxt in nl_ids and len(out) > 1) or pos >= xl.c.SMAX:
            break
        lg = xl.step(nxt, pos)
        pos += 1
    return out


def run_exp_a(model_id: str = "Qwen/Qwen3-0.6B", threads: int = 4) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import models_xl_q8h

    print(f"[Exp A] Loading {model_id} in BF16 -> streaming Q8H ({threads}T)...")
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    hf.eval()
    cfg = models_xl.config_from_hf(hf)
    cfg.SMAX = 256
    sd = hf.state_dict()
    cfg = models_xl.config_from_state_dict(cfg, sd)
    qw = models_xl_q8h.state_dict_to_q8h(cfg, sd, group=64)
    del hf, sd
    gc.collect()

    xl = models_xl_q8h.XLQ8HModel(cfg, qw, openmp=True, threads=threads)
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    if getattr(tok, "pad_token_id", None) is not None:
        eos_ids.add(tok.pad_token_id)
    nl_ids = set(tok.encode("\n", add_special_tokens=False))

    try:
        # 1. Step latency benchmark from an exact 32-token prompt prefix
        speed_text = (
            "The quick brown fox jumps over the lazy dog in a quiet forest near a cold river "
            "while the bright stars shine quietly across the dark northern sky above the tall "
            "pine trees and winter snow covering the silent mountain valley tonight."
        )
        speed_ids = tok(speed_text, return_tensors="pt").input_ids[0].tolist()
        assert len(speed_ids) >= 32, f"speed_prompt too short: {len(speed_ids)} tokens"
        speed_prompt = speed_ids[:32]
        P0 = len(speed_prompt)
        n_steps = 24
        rounds = 3
        disc_ms: list[float] = []
        lat_ms: list[float] = []

        # Warmup
        xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
        lg = xl.prefill(speed_prompt)
        xl.step(int(lg.argmax()), P0)
        xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
        xl.prefill(speed_prompt)
        xl.think_latent(xl.hn, P0, 4, compute_logits=False)

        for _ in range(rounds):
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            lg = xl.prefill(speed_prompt)
            pos = P0
            t0 = time.perf_counter()
            for _s in range(n_steps):
                nxt = int(lg.argmax())
                lg = xl.step(nxt, pos)
                pos += 1
            disc_ms.append((time.perf_counter() - t0) * 1e3 / n_steps)

            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            xl.prefill(speed_prompt)
            h0 = xl.hn.copy()
            t0 = time.perf_counter()
            xl.think_latent(h0, P0, n_steps, compute_logits=False)
            lat_ms.append((time.perf_counter() - t0) * 1e3 / n_steps)

        speed = {
            "prompt_len": P0,
            "n_steps": n_steps,
            "rounds": rounds,
            "discrete_ms_per_step": float(np.median(disc_ms)),
            "latent_ms_per_step": float(np.median(lat_ms)),
            "speedup_latent_vs_discrete": float(np.median(disc_ms) / np.median(lat_ms)),
        }
        print(
            f"[Exp A] Speed (P={P0}): discrete={speed['discrete_ms_per_step']:.2f} ms/step "
            f"vs latent={speed['latent_ms_per_step']:.2f} ms/step "
            f"({speed['speedup_latent_vs_discrete']:.2f}x)"
        )

        # 2. 20 deterministic reasoning problems (2-shot terse / CoT prompts)
        problems = _exp_a_problems()
        methods = ("A0_system1", "A1_cot", "A2_raw_latent", "A3_soft_top8", "A4_cow_branch")
        results: dict[str, dict[str, Any]] = {
            m: {"correct": 0, "arith": 0, "lookup": 0, "lat_ms": [], "samples": []} for m in methods
        }
        a2_cos_list: list[float] = []
        a2_norm_ratios: list[float] = []
        a3_entropies: list[float] = []
        a4_total_cow_copies = 0
        a4_max_pool_pages = 0

        for prob in problems:
            is_arith = prob["kind"] == "arith"
            base_prompt = (ARITH_BASE_TMPL if is_arith else LOOKUP_BASE_TMPL).format(q=prob["question"])
            cot_prompt = (ARITH_COT_TMPL if is_arith else LOOKUP_COT_TMPL).format(q=prob["question"])
            ids_base = tok(base_prompt, return_tensors="pt").input_ids[0].tolist()
            ids_cot = tok(cot_prompt, return_tensors="pt").input_ids[0].tolist()
            P = len(ids_base)
            Pc = len(ids_cot)

            # A0: System 1 direct answer (max 8 toks)
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            t0 = time.perf_counter()
            lg0 = xl.prefill(ids_base)
            gen0 = _greedy_decode(xl, lg0, P, 8, eos_ids, nl_ids)
            ms0 = (time.perf_counter() - t0) * 1e3
            txt0 = tok.decode(gen0, skip_special_tokens=True).split("\n")[0]
            ok0 = _score_answer(prob["kind"], txt0, prob["answer"])
            results["A0_system1"]["correct"] += int(ok0)
            results["A0_system1"][prob["kind"]] += int(ok0)
            results["A0_system1"]["lat_ms"].append(ms0)
            results["A0_system1"]["samples"].append({"id": prob["id"], "ok": ok0, "out": txt0[:80]})

            # A1: Discrete CoT (max 36 toks)
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            t0 = time.perf_counter()
            lg1 = xl.prefill(ids_cot)
            gen1 = _greedy_decode(xl, lg1, Pc, 36, eos_ids, nl_ids)
            ms1 = (time.perf_counter() - t0) * 1e3
            txt1 = tok.decode(gen1, skip_special_tokens=True).split("\n")[0]
            ok1 = _score_answer(prob["kind"], txt1, prob["answer"])
            results["A1_cot"]["correct"] += int(ok1)
            results["A1_cot"][prob["kind"]] += int(ok1)
            results["A1_cot"]["lat_ms"].append(ms1)
            results["A1_cot"]["samples"].append({"id": prob["id"], "ok": ok1, "out": txt1[:120]})

            # A2: Raw latent feedback (negative control, K=4)
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            t0 = time.perf_counter()
            xl.prefill(ids_base)
            h0 = xl.hn.copy()
            h4 = xl.think_latent(h0, P, 4, compute_logits=False)
            n0 = float(np.linalg.norm(h0)) + 1e-12
            n4 = float(np.linalg.norm(h4))
            cos04 = float(np.dot(h0, h4) / (n0 * (n4 + 1e-12)))
            a2_cos_list.append(cos04)
            a2_norm_ratios.append(n4 / n0)
            lg2 = xl.project_logits(h4)
            gen2 = _greedy_decode(xl, lg2, P + 4, 8, eos_ids, nl_ids)
            ms2 = (time.perf_counter() - t0) * 1e3
            txt2 = tok.decode(gen2, skip_special_tokens=True).split("\n")[0]
            ok2 = _score_answer(prob["kind"], txt2, prob["answer"])
            results["A2_raw_latent"]["correct"] += int(ok2)
            results["A2_raw_latent"][prob["kind"]] += int(ok2)
            results["A2_raw_latent"]["lat_ms"].append(ms2)
            results["A2_raw_latent"]["samples"].append(
                {"id": prob["id"], "ok": ok2, "out": txt2[:80], "cos_h0_h4": round(cos04, 4), "norm_ratio": round(n4 / n0, 4)}
            )

            # A3: Top-8 soft-embedding convex superposition (K=4)
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            t0 = time.perf_counter()
            lg_cur = xl.prefill(ids_base)
            for step_i in range(4):
                top_idx = np.argpartition(lg_cur, -8)[-8:]
                top_vals = lg_cur[top_idx].astype(np.float64)
                top_vals -= top_vals.max()
                p_top = np.exp(top_vals)
                p_top /= p_top.sum()
                a3_entropies.append(float(-(p_top * np.log(p_top + 1e-12)).sum()))
                e_soft = np.zeros(cfg.D, dtype=np.float32)
                for ti, wi in zip(top_idx.tolist(), p_top.tolist()):
                    e_soft += float(wi) * xl.embed_row(ti)
                lg_cur = xl.step_embed(e_soft, P + step_i, compute_logits=True)
            gen3 = _greedy_decode(xl, lg_cur, P + 4, 8, eos_ids, nl_ids)
            ms3 = (time.perf_counter() - t0) * 1e3
            txt3 = tok.decode(gen3, skip_special_tokens=True).split("\n")[0]
            ok3 = _score_answer(prob["kind"], txt3, prob["answer"])
            results["A3_soft_top8"]["correct"] += int(ok3)
            results["A3_soft_top8"][prob["kind"]] += int(ok3)
            results["A3_soft_top8"]["lat_ms"].append(ms3)
            results["A3_soft_top8"]["samples"].append({"id": prob["id"], "ok": ok3, "out": txt3[:80]})

            # A4: KVCowFork energy-scored branching on CoT prompt (B=3, max 28 toks, mean log-prob)
            xl.kc.fill(0.0); xl.vc.fill(0.0); xl.cc.fill(0.0)
            t0 = time.perf_counter()
            lg_root = xl.prefill(ids_cot)
            lsm_root = _log_softmax_np(lg_root)
            cands = np.argsort(lg_root)[-3:][::-1].tolist()
            base_fork = KVCowFork.from_model(xl, Pc, page_size=16)
            best_score = -1e30
            best_txt = ""
            for cand_tok in cands:
                br = base_fork.fork()
                br.materialize(xl)
                score = float(lsm_root[cand_tok])
                btoks = [cand_tok]
                pos_b = Pc
                lg_b = xl.step(cand_tok, pos_b)
                pos_b += 1
                for _ in range(28):
                    lsm_b = _log_softmax_np(lg_b)
                    nxt = int(lg_b.argmax())
                    btoks.append(nxt)
                    score += float(lsm_b[nxt])
                    if nxt in eos_ids or nxt in nl_ids or pos_b >= cfg.SMAX:
                        break
                    lg_b = xl.step(nxt, pos_b)
                    pos_b += 1
                br.capture_from_model(xl, pos_b, start_pos=Pc)
                a4_max_pool_pages = max(a4_max_pool_pages, br.pool_page_count)
                mean_sc = score / max(1, len(btoks))
                if mean_sc > best_score:
                    best_score = mean_sc
                    best_txt = tok.decode(btoks, skip_special_tokens=True).split("\n")[0]
                br.release()
            a4_total_cow_copies += base_fork.cow_page_copies
            base_fork.release()
            ms4 = (time.perf_counter() - t0) * 1e3
            ok4 = _score_answer(prob["kind"], best_txt, prob["answer"])
            results["A4_cow_branch"]["correct"] += int(ok4)
            results["A4_cow_branch"][prob["kind"]] += int(ok4)
            results["A4_cow_branch"]["lat_ms"].append(ms4)
            results["A4_cow_branch"]["samples"].append(
                {"id": prob["id"], "ok": ok4, "out": best_txt[:120], "best_mean_logp": round(best_score, 4)}
            )

        summary: dict[str, Any] = {}
        for m in methods:
            r = results[m]
            summary[m] = {
                "correct": r["correct"],
                "total": len(problems),
                "acc": r["correct"] / len(problems),
                "arith": r["arith"],
                "lookup": r["lookup"],
                "median_ms": float(np.median(r["lat_ms"])),
                "samples": r["samples"],
            }
            print(
                f"[Exp A] {m:14s}: {r['correct']:2d}/20 "
                f"(arith {r['arith']:2d}/10, lookup {r['lookup']:2d}/10) "
                f"median={summary[m]['median_ms']:.1f} ms"
            )

        return {
            "model_id": model_id,
            "q8h_vnni": bool(xl.use_vnni),
            "threads": threads,
            "speed": speed,
            "diagnostics": {
                "A2_mean_cos_h0_h4": float(np.mean(a2_cos_list)),
                "A2_mean_norm_ratio_h4_h0": float(np.mean(a2_norm_ratios)),
                "A3_mean_top8_entropy": float(np.mean(a3_entropies)),
                "A4_total_cow_page_copies": int(a4_total_cow_copies),
                "A4_max_pool_pages": int(a4_max_pool_pages),
            },
            "methods": summary,
        }
    finally:
        xl.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Continuous latent thought vs discrete CoT lab")
    ap.add_argument("--exp", choices=("a", "b", "all"), default="all")
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    payload: dict[str, Any] = {"exp": args.exp}
    if args.exp in ("a", "all"):
        payload["exp_a"] = run_exp_a(model_id=args.model_id, threads=args.threads)
    if args.exp in ("b", "all"):
        payload["exp_b"] = run_exp_b()

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
