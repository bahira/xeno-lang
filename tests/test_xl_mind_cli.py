# SPDX-License-Identifier: MIT
"""Zero-dependency tests for XENO-MIND v3 unified CLI (`xl_mind.py` / `xlc_core.mind`).

Must pass with bare Python 3.10+ (NO numpy / torch):
    uv run --no-project --with pytest pytest tests/test_xl_mind_cli.py -q
"""
from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import xl_mind  # noqa: E402
from xlc_core import mind  # noqa: E402
from xlc_core.wasm import has_wasm_toolchain  # noqa: E402


def _run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "xl_mind.py"), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )


def _brute_ising(h: list[float], j_mat: list[list[float]]) -> tuple[int, float]:
    n = len(h)
    best_mask = 0
    best_e = math.inf
    for mask in range(1 << n):
        z = [-1.0 if ((mask >> i) & 1) else 1.0 for i in range(n)]
        e = sum(h[i] * z[i] for i in range(n))
        for i in range(n):
            for j in range(i + 1, n):
                e += j_mat[i][j] * z[i] * z[j]
        if e < best_e:
            best_e = e
            best_mask = mask
    return best_mask, best_e


def _brute_qubo(q_mat: list[list[float]]) -> tuple[int, float]:
    n = len(q_mat)
    best_mask = 0
    best_q = math.inf
    for mask in range(1 << n):
        x = [(mask >> i) & 1 for i in range(n)]
        qv = 0.0
        for i in range(n):
            if x[i]:
                qv += q_mat[i][i]
                for j in range(i + 1, n):
                    if x[j]:
                        qv += q_mat[i][j] + q_mat[j][i]
        if qv < best_q:
            best_q = qv
            best_mask = mask
    return best_mask, best_q


def test_zero_third_party_imports_and_cache_outside_repo():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, %r); "
                "import xl_mind; "
                "assert 'numpy' not in sys.modules, 'numpy imported'; "
                "assert 'torch' not in sys.modules, 'torch imported'; "
                "print(xl_mind.get_info()['cache_dir'])"
            )
            % str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cache_path = Path(proc.stdout.strip()).resolve()
    repo_resolved = ROOT.resolve()
    assert cache_path != repo_resolved
    assert repo_resolved not in cache_path.parents
    assert cache_path.name == "xl_mind_cache"


def test_info_and_doctor_cli():
    p_info = _run_cli("info", "--json")
    assert p_info.returncode == 0, p_info.stderr
    info = json.loads(p_info.stdout)
    assert info["name"] == "xl-mind"
    assert info["xpv4_abi"] == "0x00040101"
    assert info["headers"]["xl_qubo_bnb.h"] is True
    assert info["headers"]["xl_tans11.h"] is True
    assert info["headers"]["xl_lie_so3.h"] is True
    assert info["headers"]["xl_v04_bucket_xpv4.h"] is True

    p_doc = _run_cli("doctor", "--json")
    assert p_doc.returncode == 0, f"doctor failed:\n{p_doc.stdout}\n{p_doc.stderr}"
    doc = json.loads(p_doc.stdout)
    assert doc["ok"] is True
    assert doc["elapsed_ms"] < 3000.0
    by_name = {c["name"]: c for c in doc["checks"]}
    for req in ("xl_qubo_bnb.h", "xl_lie_so3.h", "xl_tans11.h", "xl_v04_bucket_xpv4.h"):
        assert by_name[req]["ok"] is True
        assert by_name[req]["status"] == "ok"


def test_qubo_nq8_exact_match_and_cli():
    rng = random.Random(2026)
    n = 8
    h = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(n)]
    j_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            val = round(rng.uniform(-1.0, 1.0), 4)
            j_mat[i][j] = val
            j_mat[j][i] = val

    bf_mask, bf_e = _brute_ising(h, j_mat)
    res = xl_mind.solve_qubo(h, j_mat)
    assert res["n"] == n
    assert res["certified"] is True
    assert res["solver"] == "xl_qubo_bnb"
    assert res["best_mask"] == bf_mask
    assert res["best_bits"] == [(bf_mask >> i) & 1 for i in range(n)]
    assert abs(res["best_energy"] - bf_e) < 1e-11

    # CLI via stdin '-'
    p_ising = _run_cli("qubo", "--input", "-", "--json", stdin_text=json.dumps({"h": h, "J": j_mat}))
    assert p_ising.returncode == 0, p_ising.stderr
    cli_res = json.loads(p_ising.stdout)
    assert cli_res["best_mask"] == bf_mask
    assert abs(cli_res["best_energy"] - bf_e) < 1e-11

    # CLI with QUBO matrix {Q}
    q_mat = [[round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)] for _ in range(n)]
    bf_q_mask, bf_q_val = _brute_qubo(q_mat)
    p_q = _run_cli("qubo", "--input", "-", "--json", stdin_text=json.dumps({"Q": q_mat}))
    assert p_q.returncode == 0, p_q.stderr
    q_res = json.loads(p_q.stdout)
    assert q_res["best_mask"] == bf_q_mask
    assert abs(q_res["best_qubo"] - bf_q_val) < 1e-10

    # Verify xl_qubo_decomp.h integration on n=40 (five independent 8-spin blocks)
    if (Path(mind.find_runtime_dir()) / "xl_qubo_decomp.h").is_file():
        n40 = 40
        h40: list[float] = []
        j40 = [[0.0] * n40 for _ in range(n40)]
        exp_mask40 = 0
        exp_e40 = 0.0
        for blk in range(5):
            hb = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(8)]
            jb = [[0.0] * 8 for _ in range(8)]
            for i in range(8):
                for j in range(i + 1, 8):
                    val = round(rng.uniform(-1.0, 1.0), 4)
                    jb[i][j] = val
                    jb[j][i] = val
                    j40[blk * 8 + i][blk * 8 + j] = val
                    j40[blk * 8 + j][blk * 8 + i] = val
            h40.extend(hb)
            bm, be = _brute_ising(hb, jb)
            exp_mask40 |= bm << (blk * 8)
            exp_e40 += be
        d_res = xl_mind.solve_qubo(h40, j40, decomp=True, block_size=12, max_sweeps=6)
        assert d_res["solver"] == "xl_qubo_decomp"
        assert d_res["n"] == n40
        assert d_res["certified"] is True
        assert d_res["best_mask"] == exp_mask40
        assert d_res["best_bits"] == [(exp_mask40 >> i) & 1 for i in range(n40)]
        assert abs(d_res["best_energy"] - exp_e40) < 1e-10
        assert d_res["num_components"] == 5
    else:
        with pytest.raises(ValueError, match="xl_qubo_decomp.h"):
            xl_mind.solve_qubo([0.1] * 36, [[0.0] * 36 for _ in range(36)])


def test_tans_roundtrip_and_sterile_cycle_detection(tmp_path: Path):
    rng = random.Random(42)
    payloads = [
        b"",
        b"\x00",
        b"A" * 64,
        b"hello\x00world\x00!",  # embedded NUL bytes + non-multiple-of-8 tail
        bytes(rng.randrange(256) for _ in range(131)),
        (b"XENO-MIND-v3-tANS11!" * 20) + b"\x00\xff\x01",
    ]
    for data in payloads:
        blob = xl_mind.tans11_compress(data)
        assert blob[:4] == b"XT11"
        assert xl_mind.tans11_decompress(blob) == data

    # CLI compress / decompress round-trip
    src_file = tmp_path / "in.bin"
    comp_file = tmp_path / "out.xt11"
    dec_file = tmp_path / "out.bin"
    sample = (b"\x00\x01\x02\x03" * 64) + b"tail7"
    src_file.write_bytes(sample)

    p_c = _run_cli("tans", "--compress", str(src_file), "-o", str(comp_file), "--json")
    assert p_c.returncode == 0, p_c.stderr
    p_d = _run_cli("tans", "--decompress", str(comp_file), "-o", str(dec_file), "--json")
    assert p_d.returncode == 0, p_d.stderr
    assert dec_file.read_bytes() == sample

    # Corrupt stream raises ValueError
    with pytest.raises(ValueError):
        xl_mind.tans11_decompress(b"BAD!1234")

    # Sterile 2-cycle detection: [A, B, A, B] -> lag 2 XOR is all zeros -> low ratio
    a = bytes((i * 17 + 3) & 0xFF for i in range(64))
    b = bytes((i * 31 + 9) & 0xFF for i in range(64))
    cycle_trace = [a, b, a, b]
    cyc = xl_mind.tans11_cycle_score(cycle_trace, threshold=0.35)
    assert cyc["is_cycle"] is True
    assert cyc["best_lag"] == 2
    assert cyc["best_ratio"] <= 0.35

    # Non-cyclic random trace should NOT flag sterile cycle
    rand_trace = [bytes(rng.randrange(256) for _ in range(128)) for _ in range(5)]
    ncyc = xl_mind.tans11_cycle_score(rand_trace, threshold=0.35)
    assert ncyc["is_cycle"] is False
    assert ncyc["best_ratio"] > 0.35

    # CLI --check-trace via JSON
    trace_json = json.dumps([list(f) for f in cycle_trace])
    p_t = _run_cli("tans", "--check-trace", "-", "--threshold", "0.35", "--json", stdin_text=trace_json)
    assert p_t.returncode == 0, p_t.stderr
    t_res = json.loads(p_t.stdout)
    assert t_res["is_cycle"] is True
    assert t_res["best_lag"] == 2


def test_lie_so3_rollout_norm_and_backtrack():
    res = xl_mind.lie_so3_rollout(dim=64, steps=100, scale=0.08, backtrack=True)
    assert res["dim"] == 64
    assert res["steps"] == 100
    assert res["norm_drift"] < 1e-12
    assert res["backtrack_l2"] is not None
    assert res["backtrack_l2"] < 1e-11
    assert res["ns_per_step"] > 0.0

    p_lie = _run_cli("lie", "--dim", "64", "--steps", "20", "--scale", "0.08", "--no-backtrack", "--json")
    assert p_lie.returncode == 0, p_lie.stderr
    cli_res = json.loads(p_lie.stdout)
    assert cli_res["norm_drift"] < 1e-12
    assert cli_res["backtrack_l2"] is None

    with pytest.raises(ValueError):
        xl_mind.lie_so3_rollout(dim=0)


def test_pot_verify_static_live_and_missing_file():
    # Missing file returns clean non-zero exit code & raises FileNotFoundError
    missing = Path(tempfile.gettempdir()) / "definitely_missing_xl_mind_pot_12345.wasm"
    with pytest.raises(FileNotFoundError):
        xl_mind.pot_verify_wasm(missing)
    p_miss = _run_cli("pot", "--wasm", str(missing))
    assert p_miss.returncode != 0
    assert p_miss.stderr.strip() != ""

    # Static check on a custom WASM binary without PoT exports
    unified_wasm = ROOT / "docs" / "assets" / "xl_unified.wasm"
    if unified_wasm.is_file():
        st = xl_mind.pot_verify_wasm(unified_wasm)
        assert st["zero_imports"] is True
        assert st["mode"] == "static_only"
        assert st["ok"] is True

    # Default PoT check (uses docs/assets/xeno_pot_v2.wasm or compiles proof_of_thought_wasm.xl)
    ok_tc, _ = has_wasm_toolchain()
    prebuilt = ROOT / "docs" / "assets" / "xeno_pot_v2.wasm"
    if prebuilt.is_file() or ok_tc:
        res_ok = xl_mind.pot_verify_wasm(tamper="none")
        assert res_ok["zero_imports"] is True
        assert res_ok["has_simd128"] is True
        assert res_ok["ok"] is True
        if shutil.which("node"):
            assert res_ok["mode"] == "live_node"
            assert res_ok["verified"] is True
            for tamper_kind in ("logit", "weight", "state", "nonce"):
                res_t = xl_mind.pot_verify_wasm(tamper=tamper_kind)
                assert res_t["tamper_detected"] is True
                assert res_t["ok"] is True


def test_invalid_cli_args_and_json_exit_nonzero(tmp_path: Path):
    # Invalid JSON on stdin
    p_bad_json = _run_cli("qubo", "--input", "-", stdin_text="{not valid json")
    assert p_bad_json.returncode != 0
    assert p_bad_json.stderr.strip() != ""

    # Missing required keys
    p_bad_keys = _run_cli("qubo", "--input", "-", stdin_text='{"foo": 1}')
    assert p_bad_keys.returncode != 0
    assert p_bad_keys.stderr.strip() != ""

    # Missing input file
    p_no_file = _run_cli("qubo", "--input", str(tmp_path / "nope.json"))
    assert p_no_file.returncode != 0
    assert p_no_file.stderr.strip() != ""

    # Missing -o for tans --compress
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    p_no_out = _run_cli("tans", "--compress", str(f))
    assert p_no_out.returncode != 0
    assert p_no_out.stderr.strip() != ""

    # Invalid subcommand / tamper choice
    p_bad_tamper = _run_cli("pot", "--tamper", "bogus")
    assert p_bad_tamper.returncode != 0
    assert p_bad_tamper.stderr.strip() != ""

    # Invalid trace JSON
    p_bad_trace = _run_cli("tans", "--check-trace", "-", stdin_text="[999]")
    assert p_bad_trace.returncode != 0
    assert p_bad_trace.stderr.strip() != ""
