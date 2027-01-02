"""Tests for runtime/xl_tans11.h and notebooks/xeno_tans_halting.py."""

from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "notebooks"))

import xeno_tans_halting as th  # noqa: E402


@pytest.fixture(scope="module")
def codec():
    with th.Tans11Codec() as c:
        yield c


def test_strict_c99_and_macro_hygiene() -> None:
    tmpdir = tempfile.mkdtemp(prefix="xl_tans11_hygiene_")
    try:
        src = Path(tmpdir) / "hygiene.c"
        so_default = Path(tmpdir) / "default.so"
        so_hygiene = Path(tmpdir) / "hygiene.so"
        src.write_text(th.WRAPPER_C, encoding="utf-8")

        base_cmd = [
            "gcc",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-O3",
            "-shared",
            "-fPIC",
            "-I",
            str(REPO_ROOT),
            str(src),
        ]
        # Without -mno-sse (portable strict C99 check)
        p1 = subprocess.run(
            base_cmd + ["-o", str(so_default)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, f"strict C99 compile failed: {p1.stderr}"

        # With single-letter uppercase macro hygiene stress flags
        hygiene_flags = [
            "-DA=1",
            "-DB=1",
            "-DC=1",
            "-DD=1",
            "-DK=1",
            "-DQ=1",
            "-DU=1",
            "-DW=1",
        ]
        p2 = subprocess.run(
            base_cmd + hygiene_flags + ["-o", str(so_hygiene)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, f"macro-hygiene compile failed: {p2.stderr}"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_gpr_only_objdump_when_available(codec: th.Tans11Codec) -> None:
    report = codec.objdump_report
    if not report["available"]:
        pytest.skip("objdump not available")
    assert report["gpr_only_verified"] is True, (
        f"Unexpected FP/SIMD instructions: {report['sample_hits']}"
    )


def test_bitlen32_and_bound(codec: th.Tans11Codec) -> None:
    assert codec.bitlen32(0) == 0
    assert codec.bitlen32(1) == 1
    assert codec.bitlen32(2) == 2
    assert codec.bitlen32(3) == 2
    assert codec.bitlen32(2047) == 11
    assert codec.bitlen32(2048) == 12
    assert codec.bitlen32(0xFFFFFFFF) == 32

    assert codec.bound(0) == 8 + 864 + 32
    assert codec.bound(1) == 8 + 864 + ((8 * 11 + 7) // 8) + 32
    assert codec.bound((1 << 28) + 1) == 0


@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 65])
def test_edge_lengths_roundtrip(codec: th.Tans11Codec, length: int) -> None:
    rng = np.random.default_rng(1000 + length)
    data = rng.integers(0, 256, size=length, dtype=np.uint8).tobytes()
    blob = codec.compress(data)
    assert blob[:4] == b"XT11"
    (orig_len,) = struct.unpack("<I", blob[4:8])
    assert orig_len == length
    if length == 0:
        assert len(blob) == 8
    out = codec.decompress(blob, length)
    assert out == data


@pytest.mark.parametrize("length", [1, 7, 8, 64, 1024])
def test_constant_0x42_roundtrip(codec: th.Tans11Codec, length: int) -> None:
    data = bytes([0x42]) * length
    blob = codec.compress(data)
    assert len(blob) == 10
    assert blob[:4] == b"XT11"
    assert blob[8] == 0xFF
    assert blob[9] == 0x42
    assert codec.decompress(blob, length) == data


@pytest.mark.parametrize("repeats", [1, 2, 16])
def test_all_256_alphabet_and_odd_tail(codec: th.Tans11Codec, repeats: int) -> None:
    base = bytes(range(256)) * repeats
    for extra in (b"", b"\xaa", b"\x00\xff\x7f"):
        data = base + extra
        blob = codec.compress(data)
        assert codec.decompress(blob, len(data)) == data


def test_random_64k_and_skewed_compression(codec: th.Tans11Codec) -> None:
    rng = np.random.default_rng(424242)
    rand_64k = rng.integers(0, 256, size=65536, dtype=np.uint8).tobytes()
    blob = codec.compress(rand_64k)
    assert codec.decompress(blob, len(rand_64k)) == rand_64k

    # Highly skewed distribution must compress significantly
    skewed = rng.choice([0, 1, 2, 3], size=16384, p=[0.85, 0.08, 0.05, 0.02]).astype(
        np.uint8
    ).tobytes()
    s_blob = codec.compress(skewed)
    assert codec.decompress(s_blob, len(skewed)) == skewed
    assert len(s_blob) < len(skewed) // 3


def test_tiny_cap_and_null_guards(codec: th.Tans11Codec) -> None:
    data = b"XENO-MIND-v2-tANS11!" * 4
    bound = codec.bound(len(data))
    sentinel = b"\x5a" * (bound + 16)

    for cap in (0, 1, 7, 8, 16, bound - 1):
        out_buf = ctypes.create_string_buffer(sentinel, len(sentinel))
        out_len = ctypes.c_size_t(999)
        rc = codec._lib.xl_tans11_abi_compress(
            ctypes.c_char_p(data), len(data), out_buf, cap, ctypes.byref(out_len)
        )
        assert rc == -28
        # Verify zero bytes were mutated in out_buf before cap check
        assert out_buf.raw == sentinel
        assert out_len.value == 999

    # Null output / null src with non-zero len / oversized n
    out_buf = ctypes.create_string_buffer(bound)
    out_len = ctypes.c_size_t(0)
    assert (
        codec._lib.xl_tans11_abi_compress(
            ctypes.c_char_p(data), len(data), None, bound, ctypes.byref(out_len)
        )
        == -1
    )
    assert (
        codec._lib.xl_tans11_abi_compress(
            None, 8, out_buf, bound, ctypes.byref(out_len)
        )
        == -1
    )
    assert (
        codec._lib.xl_tans11_abi_compress(
            ctypes.c_char_p(data), (1 << 28) + 1, out_buf, bound, ctypes.byref(out_len)
        )
        == -1
    )
    # n == 0 with NULL src pointer must succeed
    rc_zero = codec._lib.xl_tans11_abi_compress(
        None, 0, out_buf, codec.bound(0), ctypes.byref(out_len)
    )
    assert rc_zero == 0
    assert out_len.value == 8
    assert out_buf.raw[:8] == b"XT11\x00\x00\x00\x00"


def test_corrupt_and_truncated_streams_rejected(codec: th.Tans11Codec) -> None:
    rng = np.random.default_rng(99)
    data = rng.integers(0, 32, size=512, dtype=np.uint8).tobytes()
    good = codec.compress(data)

    # Too short
    for k in (0, 1, 4, 7):
        rc, _ = codec.decompress_raw(good[:k], len(data))
        assert rc == -1

    # Bad magic
    bad_magic = b"XT12" + good[4:]
    rc, _ = codec.decompress_raw(bad_magic, len(data))
    assert rc == -1

    # Output buffer too small
    rc, _ = codec.decompress_raw(good, len(data) - 1)
    assert rc == -1

    # Truncated valid stream (even 1 byte short)
    rc, _ = codec.decompress_raw(good[:-1], len(data))
    assert rc == -1
    rc, _ = codec.decompress_raw(good[: len(good) // 2], len(data))
    assert rc == -1

    # Invalid stream type byte
    bad_type = good[:8] + b"\x02" + good[9:]
    rc, _ = codec.decompress_raw(bad_type, len(data))
    assert rc == -1

    # Forged norm table whose sum != 2048
    forged_sum = b"XT11" + struct.pack("<I", 64) + bytes([0x01, 1, 0, 0x00, 0x04, 1, 0x01, 0x04]) + b"\x00" * 64
    rc, _ = codec.decompress_raw(forged_sum, 64)
    assert rc == -1

    # Forged duplicate symbol in norm table
    forged_dup = b"XT11" + struct.pack("<I", 64) + bytes([0x01, 1, 5, 0x00, 0x04, 5, 0x00, 0x04]) + b"\x00" * 64
    rc, _ = codec.decompress_raw(forged_dup, 64)
    assert rc == -1

    # Forged zero-frequency symbol in norm table
    forged_zero = b"XT11" + struct.pack("<I", 64) + bytes([0x01, 1, 5, 0x00, 0x00, 6, 0x00, 0x08]) + b"\x00" * 64
    rc, _ = codec.decompress_raw(forged_zero, 64)
    assert rc == -1

    # Forged lane length exceeding payload
    hdr_sym = b"XT11" + struct.pack("<I", 64) + bytes([0x01, 1, 0, 0x00, 0x04, 1, 0x00, 0x04])
    lane_hdr = b"\x00" * 16 + struct.pack("<I", 99999) + b"\x00" * 28
    rc, _ = codec.decompress_raw(hdr_sym + lane_hdr, 64)
    assert rc == -1

    # Header claiming orig_len > MAX_INPUT
    huge = b"XT11" + struct.pack("<I", (1 << 28) + 16) + good[8:]
    rc, _ = codec.decompress_raw(huge, 1024)
    assert rc == -1


def test_cycle_vs_noise_separation_and_roundtrip() -> None:
    res = th.run_benchmark(n_per_class=64, steps=16, dim=64, seed=20261231)

    assert res["roundtrip"]["lossless_100pct"] is True
    assert res["roundtrip"]["passed"] == 320
    assert res["roundtrip"]["random_64k_ok"] is True

    pc = res["per_class"]
    # Sterile cycles must have strictly lower raw tANS-11 compression ratio than noise & active
    noise_raw = pc["divergent_noise"]["tans_raw_ratio"]["median"]
    active_raw = pc["active_multihop"]["tans_raw_ratio"]["median"]
    cyc2_raw = pc["sterile_2cycle"]["tans_raw_ratio"]["median"]
    cyc3_raw = pc["sterile_3cycle"]["tans_raw_ratio"]["median"]
    assert cyc2_raw < noise_raw
    assert cyc3_raw < noise_raw
    assert cyc2_raw < active_raw
    assert cyc3_raw < active_raw

    # Lag-XOR residual must strongly outperform L2-delta on sterile cycles
    auroc = res["auroc_lower_is_positive"]
    assert auroc["tans_raw_ratio"]["cycles_vs_active_noise"] > 0.90
    assert auroc["tans_lag_residual_ratio"]["cycles_vs_active_noise"] > 0.99
    assert auroc["tans_lag_residual_ratio"]["all_halted_vs_active_noise"] > 0.99
    assert auroc["tans_lag_residual_ratio"]["cycles_vs_active_noise"] > auroc["l2_delta"]["cycles_vs_active_noise"]


def test_im078_trailing_bytes_and_header_only_werror(codec: th.Tans11Codec) -> None:
    # 1. Header-only TU compiles cleanly under strict C99 -Wall -Wextra -Werror
    with tempfile.TemporaryDirectory(prefix="xl_tans11_im078_") as tmp:
        hdr_c = Path(tmp) / "only_hdr.c"
        hdr_o = Path(tmp) / "only_hdr.o"
        hdr_c.write_text('#include "runtime/xl_tans11.h"\n', encoding="utf-8")
        cc = subprocess.run(
            ["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-c", "-I", str(REPO_ROOT), str(hdr_c), "-o", str(hdr_o)],
            capture_output=True, text=True, check=False,
        )
        assert cc.returncode == 0, cc.stderr

        # 2. Trailing junk rejected across all 3 modes in both heap and scratch decoders
        rng = np.random.default_rng(78)
        gen_data = rng.integers(0, 16, size=16, dtype=np.uint8).tobytes()
        f_zero = codec.compress(b"") + b"\x00"
        f_const = codec.compress(b"\x42" * 4) + b"\xAA"
        f_gen = codec.compress(gen_data) + b"\x55"
        for frame, cap in ((f_zero, 4), (f_const, 4), (f_gen, 16)):
            rc, _ = codec.decompress_raw(frame, cap)
            assert rc == -1

        sc_test = Path(tmp) / "im078_sc.c"
        sc_bin = Path(tmp) / "im078_sc"
        sc_test.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime/xl_tans11.h"

static int check_reject_trailing(const uint8_t *src, size_t len, uint8_t junk) {
    size_t bound = xl_tans11_bound(len);
    uint8_t *comp = (uint8_t *)malloc(bound + 4u);
    uint8_t *out = (uint8_t *)malloc(len + 16u);
    size_t comp_len = 0u, out_len = 999u;
    if (!comp || !out) return 1;
    if (xl_tans11_compress(src, len, comp, bound, &comp_len) != XL_TANS11_OK) return 2;
    comp[comp_len] = junk;
    if (xl_tans11_decompress(comp, comp_len + 1u, out, len + 16u, &out_len) != XL_TANS11_EINVAL) return 3;
    size_t d_sz = xl_tans11_decompress_scratch_size(comp_len + 1u, len + 16u);
    uint8_t *sc = (uint8_t *)malloc(d_sz);
    if (!sc) return 4;
    if (xl_tans11_decompress_with_scratch(comp, comp_len + 1u, out, len + 16u, &out_len, sc, d_sz) != XL_TANS11_EINVAL) return 5;
    free(sc);
    free(out);
    free(comp);
    return 0;
}

int main(void) {
    uint8_t cst[4] = {0x42, 0x42, 0x42, 0x42};
    uint8_t gen[16];
    for (size_t i = 0; i < 16; ++i) gen[i] = (uint8_t)(i & 7u);
    if (check_reject_trailing(NULL, 0u, 0x00u) != 0) return 10;
    if (check_reject_trailing(cst, 4u, 0xAAu) != 0) return 20;
    if (check_reject_trailing(gen, 16u, 0x55u) != 0) return 30;
    puts("IM078_OK");
    return 0;
}
""",
            encoding="utf-8",
        )
        cc2 = subprocess.run(
            [
                "gcc", "-std=c99", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                "-I", str(REPO_ROOT), str(sc_test), "-o", str(sc_bin),
            ],
            capture_output=True, text=True, check=False,
        )
        assert cc2.returncode == 0, cc2.stderr
        run = subprocess.run([str(sc_bin)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "IM078_OK" in run.stdout
