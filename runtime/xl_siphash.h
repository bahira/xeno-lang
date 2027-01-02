/*
 * runtime/xl_siphash.h — Standalone SipHash-2-4 PRF (ISO C99, Zero Malloc)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room implementation of Aumasson & Bernstein's SipHash-2-4 keyed
 * pseudorandom function (2 compression rounds per 8-byte block, 4 finalization
 * rounds). Endian-independent via explicit little-endian byte loads.
 *
 * Zero heap allocation, zero globals, zero VLAs, macro-hygiene safe
 * (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1), strict ISO C99.
 */

#ifndef XL_SIPHASH_H
#define XL_SIPHASH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t xl_siphash_rotl64(uint64_t val, uint32_t shift) {
    return (val << shift) | (val >> (64u - shift));
}

static inline uint64_t xl_siphash_rd64_le(const uint8_t *src) {
    return ((uint64_t)src[0])
         | ((uint64_t)src[1] << 8)
         | ((uint64_t)src[2] << 16)
         | ((uint64_t)src[3] << 24)
         | ((uint64_t)src[4] << 32)
         | ((uint64_t)src[5] << 40)
         | ((uint64_t)src[6] << 48)
         | ((uint64_t)src[7] << 56);
}

static inline void xl_siphash_round(
    uint64_t *st0,
    uint64_t *st1,
    uint64_t *st2,
    uint64_t *st3) {
    uint64_t v0 = *st0;
    uint64_t v1 = *st1;
    uint64_t v2 = *st2;
    uint64_t v3 = *st3;

    v0 += v1;
    v1 = xl_siphash_rotl64(v1, 13u);
    v1 ^= v0;
    v0 = xl_siphash_rotl64(v0, 32u);

    v2 += v3;
    v3 = xl_siphash_rotl64(v3, 16u);
    v3 ^= v2;

    v0 += v3;
    v3 = xl_siphash_rotl64(v3, 21u);
    v3 ^= v0;

    v2 += v1;
    v1 = xl_siphash_rotl64(v1, 17u);
    v1 ^= v2;
    v2 = xl_siphash_rotl64(v2, 32u);

    *st0 = v0;
    *st1 = v1;
    *st2 = v2;
    *st3 = v3;
}

/*
 * Compute SipHash-2-4 tag for `msg[0..len)` under 128-bit `key[0..16)`.
 * If `msg == NULL && len == 0`, hashes the empty message.
 * If `key == NULL`, returns 0.
 */
static inline uint64_t xl_siphash24(
    const uint8_t *msg,
    size_t len,
    const uint8_t key[16]) {
    uint64_t k0;
    uint64_t k1;
    uint64_t s0;
    uint64_t s1;
    uint64_t s2;
    uint64_t s3;
    size_t n_blocks;
    size_t blk_idx;
    size_t tail_off;
    size_t rem;
    size_t idx;
    uint64_t last;

    if (!key || (len > 0u && !msg)) {
        return 0ULL;
    }

    k0 = xl_siphash_rd64_le(key);
    k1 = xl_siphash_rd64_le(key + 8u);

    s0 = 0x736f6d6570736575ULL ^ k0;
    s1 = 0x646f72616e646f6dULL ^ k1;
    s2 = 0x6c7967656e657261ULL ^ k0;
    s3 = 0x7465646279746573ULL ^ k1;

    n_blocks = len >> 3;
    for (blk_idx = 0u; blk_idx < n_blocks; ++blk_idx) {
        uint64_t word = xl_siphash_rd64_le(msg + (blk_idx << 3));
        s3 ^= word;
        xl_siphash_round(&s0, &s1, &s2, &s3);
        xl_siphash_round(&s0, &s1, &s2, &s3);
        s0 ^= word;
    }

    last = ((uint64_t)len & 0xffULL) << 56;
    tail_off = n_blocks << 3;
    rem = len & 7u;
    for (idx = 0u; idx < rem; ++idx) {
        last |= ((uint64_t)msg[tail_off + idx]) << (idx * 8u);
    }

    s3 ^= last;
    xl_siphash_round(&s0, &s1, &s2, &s3);
    xl_siphash_round(&s0, &s1, &s2, &s3);
    s0 ^= last;

    s2 ^= 0xffULL;
    xl_siphash_round(&s0, &s1, &s2, &s3);
    xl_siphash_round(&s0, &s1, &s2, &s3);
    xl_siphash_round(&s0, &s1, &s2, &s3);
    xl_siphash_round(&s0, &s1, &s2, &s3);

    return s0 ^ s1 ^ s2 ^ s3;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_SIPHASH_H */
