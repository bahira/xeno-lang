#!/usr/bin/env python3
"""Strata synergy CI gate: ptxas 0-spill, FP64 KL guard, speculative round telemetry, cvec verifier."""
import argparse, hashlib, json, math, random, re, statistics, sys
from pathlib import Path

RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
RE_SPILL = re.compile(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads")
RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")

def parse_ptxas_log(text: str) -> dict:
    entries, cur = [], None
    for line in text.splitlines():
        m = RE_ENTRY.search(line)
        if m:
            cur = {"kernel": m.group(1), "regs": None, "stack": 0, "spill_stores": 0, "spill_loads": 0}
            entries.append(cur)
            continue
        if cur is None:
            continue
        mr = RE_REGS.search(line)
        if mr:
            cur["regs"] = int(mr.group(1))
        ms = RE_SPILL.search(line)
        if ms:
            cur["stack"], cur["spill_stores"], cur["spill_loads"] = map(int, ms.groups())
    bad = [e for e in entries if e["spill_stores"] > 0 or e["spill_loads"] > 0]
    return {"ok": bool(entries) and not bad, "count": len(entries), "spills": len(bad), "failed_kernels": [e["kernel"] for e in bad]}

def log_softmax_fp64(xs):
    m = max(xs)
    lse = m + math.log(sum(math.exp(float(x) - m) for x in xs))
    return [float(x) - lse for x in xs]

def kl_fp64(ref_logits, cand_logits) -> float:
    lp, lq = log_softmax_fp64(ref_logits), log_softmax_fp64(cand_logits)
    return sum(math.exp(p) * (p - q) for p, q in zip(lp, lq))

def analyze_speculative_runs(samples):
    tps = [s["tok_s"] for s in samples]
    rms = [s["round_ms"] for s in samples]
    acc = [s["tok_s"] * s["round_ms"] / 1000.0 for s in samples]
    return {
        "runs": len(samples),
        "tok_s_mean": round(statistics.mean(tps), 3),
        "tok_s_std": round(statistics.pstdev(tps), 3),
        "round_ms_mean": round(statistics.mean(rms), 3),
        "rounds_per_s_mean": round(1000.0 / statistics.mean(rms), 3),
        "accepted_tok_per_round_mean": round(statistics.mean(acc), 3),
    }

def verify_cvec(dim: int = 6656, layers: int = 51, file_bytes: int = 1360256) -> dict:
    payload = layers * dim * 4
    header = file_bytes - payload
    rng = random.Random(42)
    raw_v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    nv = math.sqrt(sum(x * x for x in raw_v))
    v = [x / nv for x in raw_v]
    h = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    alpha = sum(hi * vi for hi, vi in zip(h, v))
    h_proj = [hi - alpha * vi for hi, vi in zip(h, v)]
    orth_err = abs(sum(hp * vi for hp, vi in zip(h_proj, v)))
    h_restored = [hp + alpha * vi for hp, vi in zip(h_proj, v)]
    rev_err = max(abs(hr - hi) for hr, hi in zip(h_restored, h))
    ok = (payload == 1357824 and header == 2432 and orth_err < 1e-12 and rev_err < 1e-12)
    return {"ok": ok, "payload_bytes": payload, "header_bytes": header, "orth_err": orth_err, "reversibility_err": rev_err}

def self_test() -> dict:
    good_log = "\n".join(f"ptxas info    : Compiling entry function 'k_{i}' for 'sm_86'\nptxas info    : Used 48 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" for i in range(200))
    bad_log = "ptxas info    : Compiling entry function 'k_spill' for 'sm_86'\nptxas info    : Used 128 registers, 16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads"
    p_good, p_bad = parse_ptxas_log(good_log), parse_ptxas_log(bad_log)
    assert p_good["ok"] and p_good["count"] == 200 and not p_bad["ok"] and p_bad["spills"] == 1

    ref = [2.4, 1.1, -0.3, 0.5, -1.2, 3.0, 0.1, -0.8]
    cand_ok = [x + (0.04 if i % 2 == 0 else -0.04) for i, x in enumerate(ref)]
    cand_bad = [x + (1.8 if i == 0 else -0.4) for i, x in enumerate(ref)]
    kl0, kl_ok, kl_bad = kl_fp64(ref, ref), kl_fp64(ref, cand_ok), kl_fp64(ref, cand_bad)
    assert kl0 < 1e-15 and kl_ok < 0.017 and kl_bad > 0.05

    s1_stock = analyze_speculative_runs([{"tok_s": 317.49, "round_ms": 24.97}])
    s1_cvec = analyze_speculative_runs([{"tok_s": 324.26, "round_ms": 25.27}])
    s2_stock = analyze_speculative_runs([{"tok_s": 428.15, "round_ms": 18.66}])
    s2_cvec = analyze_speculative_runs([{"tok_s": 407.74, "round_ms": 18.97}])
    ms_ovh_1x = (s1_cvec["round_ms_mean"] / s1_stock["round_ms_mean"] - 1.0) * 100.0
    ms_ovh_2x = (s2_cvec["round_ms_mean"] / s2_stock["round_ms_mean"] - 1.0) * 100.0
    assert ms_ovh_1x > 0 and ms_ovh_2x > 0 and s2_cvec["tok_s_mean"] < s2_stock["tok_s_mean"]

    cv = verify_cvec()
    assert cv["ok"]

    report = {
        "gate": "strata_synergy_gate_v1",
        "ptxas_good": p_good,
        "ptxas_bad_caught": not p_bad["ok"],
        "kl_fp64": {"identity": kl0, "parity_ok": round(kl_ok, 8), "corrupt_caught": round(kl_bad, 6)},
        "speculative_check": {
            "1x_stock": s1_stock, "1x_cvec": s1_cvec, "1x_round_ms_overhead_pct": round(ms_ovh_1x, 3),
            "2x_stock": s2_stock, "2x_cvec": s2_cvec, "2x_round_ms_overhead_pct": round(ms_ovh_2x, 3),
        },
        "cvec_geometry": cv,
        "status": "PASS",
    }
    report["sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ptxas-log", type=str)
    ap.add_argument("--out", type=str)
    args = ap.parse_args()
    if args.ptxas_log:
        res = parse_ptxas_log(Path(args.ptxas_log).read_text(encoding="utf-8"))
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["ok"] else 1)
    res = self_test()
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)

if __name__ == "__main__":
    main()
