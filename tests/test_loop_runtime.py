#!/usr/bin/env python3
"""Tests for native XL looped-LLM runtime kernels and tools/loop_autotuner.py."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.loop_autotuner import (  # noqa: E402
    AutotuneCache,
    Categorical,
    Curriculum,
    Fixed,
    HardwareProfile,
    LoopRuntimeKernels,
    PDLCriticalPathProfiler,
    PoissonLognormal,
    RankOverride,
    ScaleRLTConsistencyGate,
    Schedule,
    TunableRegistry,
    TunableSpec,
    Uniform,
    XENO_ABI_TAG,
    XLC_PATH,
    XL_SOURCE,
    compile_loop_runtime_kernels,
    parse_depth_spec,
    probe_hardware,
)


@pytest.fixture(scope="module")
def kernels() -> LoopRuntimeKernels:
    k = LoopRuntimeKernels()
    resolved_so = k.so_path.resolve()
    resolved_repo = REPO_ROOT.resolve()
    assert resolved_repo not in resolved_so.parents
    assert resolved_so.is_file()
    return k


def test_compile_refuses_repo_output_dir():
    with pytest.raises(ValueError, match="inside repository"):
        compile_loop_runtime_kernels(out_dir=REPO_ROOT / "tests" / "should_not_exist")
    with pytest.raises(ValueError, match="inside repository"):
        compile_loop_runtime_kernels(out_dir=REPO_ROOT)


def test_manifest_zero_warnings_and_no_f_suffix_in_f64(kernels: LoopRuntimeKernels, tmp_path: Path):
    manifest_path = kernels.so_path.with_name("loop_runtime.json")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = {entry["name"] for entry in manifest}
    assert names == {
        "loop_depth_prefix_active_i32",
        "loop_state_ckpt_rows_i64",
        "loop_depth_head_choose_i32",
        "loop_curriculum_prob_f64",
        "loop_rank_override_i32",
        "loop_pdl_exclusive_us_f64",
        "loop_depth_prefix_all_i32",
        "loop_pdl_exclusive_all_f64",
    }

    c_path = tmp_path / "loop_runtime.c"
    m_path = tmp_path / "loop_runtime.json"
    so_path = tmp_path / "libloop_runtime_strict.so"
    subprocess.check_call(
        [
            sys.executable,
            str(XLC_PATH),
            str(XL_SOURCE),
            "-o",
            str(c_path),
            "--manifest",
            str(m_path),
        ],
        stdout=subprocess.DEVNULL,
    )
    c_src = c_path.read_text(encoding="utf-8")
    kernel_body = c_src[c_src.index("XL_EXPORT "):]
    # Ensure no f-suffix float literals leak into f64 kernels (ignore SIMD_PREAMBLE f32 helpers).
    assert "0.0f" not in kernel_body
    assert "1.0f" not in kernel_body
    cc = shutil.which("gcc") or shutil.which("clang") or "gcc"
    res = subprocess.run(
        [
            cc,
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'runtime'}",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Strict C compile failed:\n{res.stderr}"
    assert res.stderr == ""


def test_xl_depth_prefix_active_i32(kernels: LoopRuntimeKernels):
    depths = [6, 6, 4, 4, 3, 2, 1, 1]
    assert kernels.depth_prefix_active(depths, 0) == 8
    assert kernels.depth_prefix_active(depths, 1) == 6
    assert kernels.depth_prefix_active(depths, 2) == 5
    assert kernels.depth_prefix_active(depths, 3) == 4
    assert kernels.depth_prefix_active(depths, 4) == 2
    assert kernels.depth_prefix_active(depths, 5) == 2
    assert kernels.depth_prefix_active(depths, 6) == 0
    # Invalid bounds
    assert kernels.depth_prefix_active(depths, -1) == 0
    assert kernels.depth_prefix_active(depths, 0, n=0) == 0
    assert kernels.depth_prefix_active(depths, 0, n=-5) == 0
    # Clamp at 64
    big = [5] * 80
    assert kernels.depth_prefix_active(big, 4) == 64
    assert kernels.depth_prefix_active(big, 4, n=100) == 64


def test_xl_state_ckpt_rows_i64(kernels: LoopRuntimeKernels):
    def _brute(stride: int, w: int, a: int, b: int) -> int:
        if b <= a or stride <= 0 or w <= 0:
            return 0
        eff_w = min(w, stride)
        return sum(1 for pos in range(max(0, a), b) if (pos % stride) >= (stride - eff_w))

    for stride in (1, 4, 7, 16):
        for w in (1, 2, 5, 16, 20):
            for a in (-3, 0, 1, 3, 7, 15, 29):
                for b in (0, 1, 4, 8, 16, 33, 64):
                    assert kernels.state_ckpt_rows(stride, w, a, b) == _brute(stride, w, a, b), (
                        f"mismatch for stride={stride}, w={w}, a={a}, b={b}"
                    )

    # Invalid inputs
    assert kernels.state_ckpt_rows(0, 4, 0, 10) == 0
    assert kernels.state_ckpt_rows(8, 0, 0, 10) == 0
    assert kernels.state_ckpt_rows(-8, 4, 0, 10) == 0
    assert kernels.state_ckpt_rows(8, 4, 10, 10) == 0
    assert kernels.state_ckpt_rows(8, 4, 12, 5) == 0

    # Large 64-bit interval (> 2**32) — O(1) exact analytical check
    stride = 1 << 20
    w = 13
    n_periods = 1 << 16  # total span = 2**36
    b = n_periods * stride + (stride - w) + 7
    assert kernels.state_ckpt_rows(stride, w, 0, b) == n_periods * w + 7


def test_xl_depth_head_choose_i32(kernels: LoopRuntimeKernels):
    scores = [0.95, 0.80, 0.49, 0.10]
    assert kernels.depth_head_choose(scores, k_min=2, tau=0.50) == 4
    assert kernels.depth_head_choose(scores, k_min=2, tau=0.96) == 2
    assert kernels.depth_head_choose(scores, k_min=2, tau=0.05) == 6
    # Empty / non-positive count
    assert kernels.depth_head_choose(scores, k_min=3, tau=0.5, n_scores=0) == 3
    assert kernels.depth_head_choose(scores, k_min=3, tau=0.5, n_scores=-2) == 3
    # NaN does not prematurely trigger exit
    assert kernels.depth_head_choose([float("nan"), 0.8, 0.2], k_min=1, tau=0.5) == 3
    # Clamp at 16
    assert kernels.depth_head_choose([0.9] * 20, k_min=1, tau=0.5) == 17


def test_xl_curriculum_prob_f64(kernels: LoopRuntimeKernels):
    assert kernels.curriculum_prob(0, 0) == 1.0
    assert kernels.curriculum_prob(5, -10) == 1.0
    assert kernels.curriculum_prob(-5, 100) == 0.0
    assert kernels.curriculum_prob(0, 100) == 0.0
    assert kernels.curriculum_prob(100, 100) == 1.0
    assert kernels.curriculum_prob(250, 100) == 1.0
    for step, ramp in ((1, 3), (3, 7), (17, 100), (99, 100)):
        got = kernels.curriculum_prob(step, ramp)
        exp = float(step) / float(ramp)
        assert abs(got - exp) < 1e-12, f"step={step}, ramp={ramp}: got={got}, exp={exp}"


def test_xl_rank_override_i32(kernels: LoopRuntimeKernels):
    # Invalid guards -> base_depth
    assert kernels.rank_override(4, 8, 0, 0, 0, 1, 4) == 4
    assert kernels.rank_override(4, 8, 0, 0, 8, 0, 4) == 4
    assert kernels.rank_override(4, 8, 0, 0, 8, 1, 0) == 4

    # world=8, frac=1/4 -> exactly 2 ranks overridden per step, rotating cleanly
    world = 8
    seen_counts = [0] * world
    for step in range(4):
        ov = [
            r
            for r in range(world)
            if kernels.rank_override(2, 8, step, r, world, 1, 4) == 8
        ]
        assert len(ov) == 2
        for r in ov:
            seen_counts[r] += 1
    assert seen_counts == [1] * world

    # Negative step / rank handled cleanly (no negative modulo bug)
    for step in (-10, -1, 0, 1, 10):
        ov = [
            r
            for r in range(-8, 0)
            if kernels.rank_override(2, 6, step, r, 8, 1, 4) == 6
        ]
        assert len(ov) == 2

    # Clamp n_ov to [1, world]
    assert kernels.rank_override(2, 6, 0, 0, 8, 1, 1000) == 6
    assert sum(kernels.rank_override(2, 6, 0, r, 8, 1, 1000) == 6 for r in range(8)) == 1
    assert all(kernels.rank_override(2, 6, 0, r, 8, 5, 1) == 6 for r in range(8))


def test_xl_pdl_exclusive_us_f64(kernels: LoopRuntimeKernels):
    starts = [0.0, 2.0, 4.0, 15.0]
    ends = [10.0, 5.0, 12.0, 20.0]
    assert abs(kernels.pdl_exclusive_us(starts, ends, 0) - 10.0) < 1e-12
    assert abs(kernels.pdl_exclusive_us(starts, ends, 1) - 0.0) < 1e-12
    assert abs(kernels.pdl_exclusive_us(starts, ends, 2) - 2.0) < 1e-12
    assert abs(kernels.pdl_exclusive_us(starts, ends, 3) - 5.0) < 1e-12
    # Non-zero origin timestamp
    assert abs(kernels.pdl_exclusive_us([100.25], [103.75], 0) - 3.5) < 1e-12
    # Invalid indices / sizes
    assert kernels.pdl_exclusive_us(starts, ends, -1) == 0.0
    assert kernels.pdl_exclusive_us(starts, ends, 4) == 0.0
    assert kernels.pdl_exclusive_us(starts, ends, 0, n=0) == 0.0
    assert kernels.pdl_exclusive_us([float("nan")], [1.0], 0) == 0.0


def test_depth_policies_stateless_dp_sync_and_parse(kernels: LoopRuntimeKernels):
    # Statelessness & DP sync across call order and observe() hooks
    u1 = Uniform(2, 6, seed=42)
    u2 = Uniform(2, 6, seed=42)
    seq1 = [u1.sample(step, micro) for step in range(20) for micro in range(4)]
    u1.observe(19, {"loss": 1.23})
    seq2 = [u2.sample(step, micro) for step in reversed(range(20)) for micro in reversed(range(4))]
    assert seq1 == list(reversed(seq2))
    assert all(2 <= d <= 6 for d in seq1)
    assert len(set(seq1)) == 5

    # Categorical covers weights deterministically
    cat = Categorical([1, 2, 8], [0.0, 0.25, 0.75], seed=7)
    draws = [cat.sample(s, 0) for s in range(400)]
    assert 1 not in draws
    assert 2 in draws and 8 in draws
    assert 250 <= draws.count(8) <= 350

    # PoissonLognormal bounds & determinism
    pl1 = PoissonLognormal(1, 12, mu=1.2, sigma=0.4, seed=99)
    pl2 = PoissonLognormal(1, 12, mu=1.2, sigma=0.4, seed=99)
    pdraws1 = [pl1.sample(s, m) for s in range(30) for m in range(2)]
    pdraws2 = [pl2.sample(s, m) for s in range(30) for m in range(2)]
    assert pdraws1 == pdraws2
    assert all(1 <= d <= 12 for d in pdraws1)
    # Large lambda branch (> 500) stays bounded and deterministic
    pl_big = PoissonLognormal(1, 32, mu=8.0, sigma=0.0, seed=5)
    assert pl_big.sample(0, 0) == 32

    # Curriculum ramp endpoints & midpoint
    curr = Curriculum(Fixed(2), Fixed(6), ramp_steps=100, seed=11, kernels=kernels)
    assert all(curr.sample(0, m) == 2 for m in range(20))
    assert all(curr.sample(100, m) == 6 for m in range(20))
    mid = [curr.sample(50, m) for m in range(200)]
    assert 60 <= mid.count(6) <= 140

    # Schedule transitions
    sched = Schedule([(0, Fixed(2)), (50, Fixed(4)), (100, Fixed(8))])
    assert sched.sample(0) == 2
    assert sched.sample(49) == 2
    assert sched.sample(50) == 4
    assert sched.sample(99) == 4
    assert sched.sample(100) == 8

    # RankOverride rotating across ranks
    ro = RankOverride(Fixed(2), 8, world=8, frac_num=1, frac_den=4, kernels=kernels)
    assert sum(ro.sample_for_rank(0, 0, rank=r) == 8 for r in range(8)) == 2

    # parse_depth_spec round-trip & invalid rejections
    assert parse_depth_spec("4").sample(0) == 4
    assert isinstance(parse_depth_spec("fixed:3"), Fixed)
    assert isinstance(parse_depth_spec("uniform:2..6", seed=1), Uniform)
    assert isinstance(parse_depth_spec("categorical:1=0.2,4=0.8", seed=1), Categorical)
    assert isinstance(parse_depth_spec("poisson_lognormal(1,8,mu=0.5,sigma=0.3)", seed=1), PoissonLognormal)
    assert isinstance(parse_depth_spec("curriculum:ramp=100,from=2,to=6", seed=1, kernels=kernels), Curriculum)
    assert isinstance(parse_depth_spec("schedule:0=2,100=4,500=8"), Schedule)
    assert isinstance(parse_depth_spec("rank_override:base=2,k=8,world=8,frac=1/4", kernels=kernels), RankOverride)
    for bad in ("", "unknown:1", "fixed:0", "uniform:6,2", "categorical:1=-1"):
        with pytest.raises(ValueError):
            parse_depth_spec(bad)
    with pytest.raises(ValueError):
        Fixed(True)  # type: ignore[arg-type]


def test_hardware_probe_registry_and_autotune_cache(tmp_path: Path):
    profile = probe_hardware(mem_bytes=64 * 1024, mem_iters=2, dot_n=512, dot_iters=5, dispatch_iters=500)
    assert profile.mem_bandwidth_gb_s > 0.0 and math.isfinite(profile.mem_bandwidth_gb_s)
    assert profile.dot_gflops > 0.0 and math.isfinite(profile.dot_gflops)
    assert profile.dispatch_overhead_us > 0.0 and math.isfinite(profile.dispatch_overhead_us)
    assert profile.abi_tag == XENO_ABI_TAG
    fp1 = profile.fingerprint()
    other_abi = HardwareProfile(
        platform_system=profile.platform_system,
        machine=profile.machine,
        cpu_count=profile.cpu_count,
        python_version=profile.python_version,
        mem_bandwidth_gb_s=profile.mem_bandwidth_gb_s,
        dot_gflops=profile.dot_gflops,
        dispatch_overhead_us=profile.dispatch_overhead_us,
        abi_tag="0xdeadbeefu",
        processor=profile.processor,
    )
    assert fp1 != other_abi.fingerprint()

    reg = TunableRegistry(
        [
            TunableSpec("k_chunk", (32, 64, 128), default=64),
            TunableSpec("use_pdl", (False, True), default=False),
            TunableSpec("state_stride", (0, 128, 256), default=128),
        ]
    )
    cache_path = tmp_path / "autotune_cache.json"
    cache = AutotuneCache(cache_path)

    best = reg.tune(
        "throughput",
        lambda cfg: (10.0 if cfg["k_chunk"] == 128 else 1.0)
        + (5.0 if cfg["use_pdl"] else 0.0)
        + (2.0 if cfg["state_stride"] == 256 else 0.0),
        profile=profile,
        cache=cache,
    )
    assert best == {"k_chunk": 128, "use_pdl": True, "state_stride": 256}
    assert cache_path.is_file()

    # Reload from disk and verify explicit args (including falsy 0 / False) ALWAYS override.
    reloaded = AutotuneCache(cache_path)
    resolved = reloaded.resolve_settings(
        "throughput",
        explicit_args={"k_chunk": 32, "use_pdl": False, "state_stride": 0, "ignored_none": None},
        profile=profile,
        registry=reg,
    )
    assert resolved == {"k_chunk": 32, "use_pdl": False, "state_stride": 0}
    # Different ABI profile misses cache and returns defaults.
    assert reloaded.resolve_settings("throughput", profile=other_abi, registry=reg) == reg.default_settings()


def test_pdl_critical_path_profiler(kernels: LoopRuntimeKernels):
    prof = PDLCriticalPathProfiler(kernels=kernels)
    empty = prof.analyze()
    assert empty["makespan_us"] == 0.0
    assert empty["ordered_sum_matches_makespan"] is True

    # Overlapping contiguous start-ordered trace: sum(exclusive_us) == makespan_us
    prof.record("attn", 0.0, 10.0)
    prof.record("prefetch", 2.0, 6.0)   # fully hidden
    prof.record("ffn", 4.0, 14.0)       # 6us hidden, 4us exclusive
    prof.record("norm", 12.0, 17.0)     # 2us hidden, 3us exclusive
    rep = prof.analyze()
    assert rep["used_xl_kernel"] is True
    assert rep["is_start_ordered"] is True
    assert rep["ordered_sum_matches_makespan"] is True
    assert math.isclose(rep["makespan_us"], 17.0, abs_tol=1e-12)
    assert math.isclose(rep["total_exclusive_us"], 17.0, abs_tol=1e-12)
    assert math.isclose(rep["total_span_us"], 29.0, abs_tol=1e-12)
    assert rep["hidden_latency_ratio"] > 1.7
    assert math.isclose(rep["events"][1]["exclusive_us"], 0.0, abs_tol=1e-12)
    assert math.isclose(rep["events"][2]["exclusive_us"], 4.0, abs_tol=1e-12)
    assert math.isclose(rep["events"][3]["exclusive_us"], 3.0, abs_tol=1e-12)

    # Trace with idle gap: sum(exclusive_us) == active_union_us
    prof.clear()
    prof.record("a", 0.0, 5.0)
    prof.record("b", 8.0, 12.0)
    gap_rep = prof.analyze()
    assert math.isclose(gap_rep["makespan_us"], 12.0, abs_tol=1e-12)
    assert math.isclose(gap_rep["active_union_us"], 9.0, abs_tol=1e-12)
    assert math.isclose(gap_rep["idle_gap_us"], 3.0, abs_tol=1e-12)
    assert gap_rep["ordered_sum_matches_active"] is True
    assert gap_rep["ordered_sum_matches_makespan"] is False

    # Invalid event rejected
    with pytest.raises(ValueError, match="end_us"):
        prof.record("bad", 5.0, 4.0)


def test_scalerl_t_consistency_gate():
    gate = ScaleRLTConsistencyGate()
    val, bwd = gate.straight_through(l_sched=2.35, l_dense=1.10)
    assert val == 2.35
    g_sched, g_dense = bwd(0.75)
    assert g_sched == 0.0
    assert g_dense == 0.75

    fg = gate.forward_and_grad(2.35, 1.10, upstream_grad=2.0)
    assert fg["value"] == 2.35
    assert fg["grad_l_sched"] == 0.0
    assert fg["grad_l_dense"] == 2.0
    assert math.isclose(fg["st_delta"], 1.25, abs_tol=1e-12)

    ok = gate.check_logprobs([-1.0, -2.0, -0.5], [-1.01, -1.99, -0.505])
    assert ok["passed"] is True
    assert ok["non_finite_count"] == 0
    assert ok["approx_kl"] >= 0.0

    bad = gate.check_logprobs([-1.0, -2.0], [-1.2, -1.7], max_abs_tol=0.05, mean_abs_tol=0.01)
    assert bad["passed"] is False
    assert len(bad["issues"]) == 2

    nonfin = gate.check_logprobs([-1.0, float("nan")], [-1.0, -1.0])
    assert nonfin["passed"] is False
    assert nonfin["non_finite_count"] == 1

    with pytest.raises(ValueError, match="length mismatch"):
        gate.check_logprobs([-1.0], [-1.0, -2.0])
