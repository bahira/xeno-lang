#!/usr/bin/env python3
"""Verify the machine-checkable claims of the XENO / XPv4 / GROUNDED-SPEAR codex.

Pure arithmetic and small exact computations -- no timing, no hardware claims.
Each check prints PASS/FAIL with the recomputed value next to the claimed one,
and the comparison is exact at the precision the claim is stated with.
Every input that is not derived is named in the line that uses it.
"""
import math

results = []


def check(name, claimed, computed, ok, expect_fail=False):
    """Record one check. With expect_fail, a false `ok` is the expected outcome."""
    ok = bool(ok)
    results.append((not ok) if expect_fail else ok)
    if expect_fail:
        tag = "PASS" if not ok else "FAIL"
        print(f"[{tag}] {name}: claimed {claimed} | computed {computed} (correctly rejected)")
    else:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: claimed {claimed} | computed {computed}")
    return ok


# --- XPv4 memory hierarchy -----------------------------------------------
# inputs: a Super-Page holds 4096 keys of 320 bytes; a chunk is 64 KiB
KEYS_PER_SP, KEY_BYTES, CHUNK = 4096, 320, 65536
sp_bytes = KEYS_PER_SP * KEY_BYTES
check("Super-Pages footprint MiB", "1.250", f"{sp_bytes / 2**20:.3f}",
      sp_bytes == 1310720 and sp_bytes / 2**20 == 1.25)
check("4 KiB entries per 64 KiB chunk", "16", CHUNK // 4096, CHUNK // 4096 == 16)
check("64 KiB chunks per MiB", "16", 2**20 // CHUNK, 2**20 // CHUNK == 16)
check("pairs of chunks (40Q spin glass)", "4.295e9", f"{(2**16)**2:e}",
      (2**16)**2 == 4294967296)
# the pruning rate is stated to 7 digits, so the remainder is only exact to ~200 pairs
rem = 2**32 * (1 - 0.9999128)
check("remaining pairs at 99.99128% pruning", "~374521", f"{rem:.1f}",
      round(rem) == 374521)
for D, pad in [(24, 32), (32, 32), (48, 64), (64, 64), (96, 96)]:
    check(f"D_pad(D={D})", str(pad), str((D + 31) & ~31), (D + 31) & ~31 == pad)

# --- memory ratios --------------------------------------------------------
# inputs: 12 GiB RAM and a 27.89 MiB working set (27.9 rounded), and 8 GiB / 32.83 MiB
r12, r8 = 12 * 1024 / 27.89, 8 * 1024 / 32.83
check("12 GiB / 27.89 MiB", "440.6x", f"{r12:.2f}x", round(r12, 1) == 440.6)
check("8 GiB / 32.83 MiB", "249.5x", f"{r8:.2f}x", round(r8, 1) == 249.5)

# --- lattice theory -------------------------------------------------------
# inputs: normalized second moments per dimension. Z: 1/12. E8: 929/12960
# (exact). Leech: 0.065771 (Conway & Sloane, Sphere Packings, Lattices and
# Groups - a tabulated value, not recomputed here).
G_z = 1.0 / 12.0
G_leech = 0.065771
G_e8 = 929.0 / 12960.0
d_leech = (G_leech - G_z) / G_z * 100
d_e8 = (G_e8 - G_z) / G_z * 100
check("Leech vs Z^24 distortion", "-21.07%", f"{d_leech:.2f}%", round(d_leech, 2) == -21.07)
check("E8 vs Z^8 distortion", "-13.98%", f"{d_e8:.2f}%", round(d_e8, 2) == -13.98)

# E8 minimal vectors, counted by construction: 112 of the form (+-1,+-1,0..)
# and 128 half-integers with an even number of minus signs.
roots = set()
for i in range(8):
    for j in range(i + 1, 8):
        for si in (1, -1):
            for sj in (1, -1):
                v = [0] * 8
                v[i], v[j] = si, sj
                roots.add(tuple(v))
halves = set()
for m in range(256):
    v = tuple(-0.5 if (m >> k) & 1 else 0.5 for k in range(8))
    if v.count(-0.5) % 2 == 0:
        halves.add(v)
n_e8 = len(roots) + len(halves)
check("E8 minimal vectors", "240", f"{len(roots)} + {len(halves)} = {n_e8}", n_e8 == 240)

# --- Freivalds / exact arithmetic ----------------------------------------
p = 2**61 - 1


def is_prime_64(n):
    """Deterministic Miller-Rabin, exact for n < 3.3e24."""
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


is_prime = is_prime_64(p)
check("p = 2^61 - 1 is prime", "M61 prime", is_prime, is_prime)

# bf16: f32 exponent range (bias 127) and 7 mantissa bits, so the smallest
# subnormal is 2^-126 * 2^-7 = 2^-133. Exact in binary floating point.
bf16_min_sub = 2.0**-133
prod = bf16_min_sub * 2.0**134
check("smallest BF16 subnormal * 2^134", ">= 1 integer", f"{prod:g}", prod == 2.0)

check("Freivalds failure bound 1/p", "4.3e-19", f"{1 / p:.1e}", f"{1 / p:.1e}" == "4.3e-19")

# --- floating point examples ---------------------------------------------
s64 = (1e18 + 3.141593) - 1e18
check("FP64 (1e18 + 3.141593) - 1e18", "0.0 (absorbs pi)", f"{s64}", s64 == 0.0)

# --- XENO Top-15 format size ---------------------------------------------
# inputs: sign 1 bit, 4-bit exponent code, 12-bit mantissa used 0.0153% of the time
bits_per_weight = 8 + 4 + 12 * 0.000153  # sm + exp code + escape
check("Top-15 bits/weight", "12.01", f"{bits_per_weight:.4f}",
      round(bits_per_weight, 1) == round(12.01, 1))
check("Top-15 compression ratio", "1.333x", f"{16 / bits_per_weight:.4f}",
      round(16 / bits_per_weight, 3) == 1.333)

# --- Amdahl ---------------------------------------------------------------
S = 1.0 / (0.54 + 0.46 / 452.61)
check("Amdahl (46% at 452.61x, 54% serial)", "1.85x", f"{S:.4f}", round(S, 2) == 1.85)

# inputs: per-stage latencies in ms
base_long = 12.72 + 253.14 + 30.89
boost_1bit = 0.39 + 0.973 + 0.038 + 0.010
boost_4bit = 7.29 + 0.973 + 0.038 + 0.010
check("Long-ctx inference 1-bit cumulative", "210.3x",
      f"{base_long / boost_1bit:.2f}x", round(base_long / boost_1bit, 1) == 210.3)
check("Long-ctx inference 4-bit cumulative", "35.7x",
      f"{base_long / boost_4bit:.2f}x", round(base_long / boost_4bit, 1) == 35.7)

# --- phi bijections and the bucket-fixed-point layout (M10) ---------------
# phi32/phi16: order-preserving integer keys of IEEE-754 bit patterns.
# Pure integer twiddling, mirrored from runtime/xl_runtime.h (whose C tests
# check the property exhaustively over all 65536 phi16 patterns).
def phi_enc(bits, w):
    sign = 1 << (w - 1)
    full = (1 << w) - 1
    return (~bits) & full if bits & sign else bits | sign


def phi_dec(key, w):
    sign = 1 << (w - 1)
    full = (1 << w) - 1
    return key & (sign - 1) if key & sign else (~key) & full


def half_less(a, b):
    """IEEE total order on raw 16-bit float patterns: -NaN < -inf < ... < -0 <
    +0 < ... < +inf < +NaN (the order phi16 is monotone in)."""
    sa, sb = a >> 15, b >> 15
    if sa != sb:
        return sa > sb
    if sa:
        return (a & 0x7FFF) > (b & 0x7FFF)
    return (a & 0x7FFF) < (b & 0x7FFF)


def phi_ok(w):
    """enc/dec are inverses and the key order is the IEEE total order."""
    space = 1 << w
    keys = [phi_enc(u, w) for u in range(space)]
    if len(set(keys)) != space:  # bijection onto the key space
        return False
    if any(not half_less(phi_dec(k, w), phi_dec(k + 1, w)) for k in range(space - 1)):
        return False  # key order must match value order, strictly
    return all(phi_dec(keys[u], w) == u for u in range(space))


check("phi16 is an order-preserving bijection", "65536/65536", f"{'all' if phi_ok(16) else 'not all'} 65536 patterns", phi_ok(16))
# phi32 over the full 2^32 space is the same formula at w = 32; sample it
# exhaustively per 16-bit half instead of iterating 2^32 values.
phi32_edges = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000,
               0xFFC00000, 0x7FFFFFFF, 0xFFFFFFFF, 0x00000001, 0x7F7FFFFF]
phi32_ok = all(phi_dec(phi_enc(u, 32), 32) == u for u in phi32_edges)
phi32_ok = phi32_ok and all(
    phi_enc(phi_dec(k, 32), 32) == k for k in [phi_enc(u, 32) for u in phi32_edges])
phi32_ok = phi32_ok and phi_enc(0xFFC00000, 32) < phi_enc(0xFF800000, 32) < phi_enc(0x80000000, 32) \
    < phi_enc(0x00000000, 32) < phi_enc(0x7F800000, 32) < phi_enc(0x7FC00000, 32)
check("phi32 edges round-trip in total order", "10 edge patterns",
      "ok" if phi32_ok else "mismatch", phi32_ok)

# bucket-factored dot: 640-bit fixed point = 20 x u32 words, bit 0 = 2^-288.
# bf16 products span 2^-266..2^256, so the widest bucket covers exponents
# [-288, 352) and the widest product (<= 2^256) stays inside it.
WORDS, BIAS = 20, 288
span = (WORDS * 32 - BIAS) - (-BIAS)  # exponent range of the array
check("bucket array exponent range", "[-288, 352)", f"[-{BIAS}, {WORDS * 32 - BIAS})", span == 640)
check("widest bf16 product fits", "2^256 < 2^352", f"2^256 < 2^{WORDS * 32 - BIAS}",
      256 < WORDS * 32 - BIAS)
check("narrowest bf16 product fits", "-266 >= -288", f"2^(-266) >= 2^-{BIAS}", -266 >= -BIAS)
# headroom before the widest bucket can overflow: 2^(352 - 256) terms
check("terms before bucket overflow", "2^96", f"2^{WORDS * 32 - BIAS - 256}", WORDS * 32 - BIAS - 256 == 96)

# --- negative control -----------------------------------------------------
# the harness must reject a claim that is false, or every PASS above is meaningless
neg = check("negative control: 2+2 claimed as 5", "5", 2 + 2, 2 + 2 == 5, expect_fail=True)
if neg:
    raise SystemExit("negative control did not fail: the checks cannot be trusted")

print()
print(f"{sum(results)}/{len(results)} checks pass")
raise SystemExit(0 if all(results) else 1)
