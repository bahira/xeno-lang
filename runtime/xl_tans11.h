// SPDX-License-Identifier: MIT
// xl_tans11.h - Safe framed 8-lane tANS-11 lossless entropy codec.
//
// Clean-room adaptation from bahira/xeno-zcomp/xt_tans.h (MIT).
// Pure GPR-only integer ISO C99: zero FPU/float/double, zero SIMD intrinsics.
//
// Fixes relative to xt_tans.h:
//   - Portable xl_tans11_bitlen32() with v == 0 guard and ISO C99 fallback.
//   - Pre-checks cap >= xl_tans11_bound(n) before writing any output byte.
//   - Handles n == 0 safely (writes 8-byte 'XT11' header with orig_len == 0).
//   - Pads non-multiple-of-8 tails cleanly instead of truncating n % 8 bytes.
//   - Validates header magic, orig_len, ns, duplicate symbols, sum(norm) == 2048,
//     lane bounds, and end-of-stream state on decompression.
//   - Uses +16 trailing zero bytes on decode buffer and bounds-checked LE word loads.
//   - Avoids single-letter uppercase identifiers for macro hygiene.
//
// Frame format (all integers little-endian):
//   [0..3]  magic = {'X', 'T', '1', '1'}
//   [4..7]  orig_len (uint32_t LE)
//   [8..]   tANS-11 payload:
//             - Constant (ns == 1): {0xFF, byte}
//             - General  (ns >= 1): {0x01, ns - 1, (sym, norm_lo, norm_hi) * ns,
//                                    hdr[8 * uint16_le], len[8 * uint32_le],
//                                    lane_bytes[0..7]}
//
// Return codes:
//     0 : success
//    -1 : EINVAL (null pointer, invalid frame, corrupt/truncated stream, n > max)
//   -12 : ENOMEM (allocation failure)
//   -28 : ENOSPC (output capacity smaller than xl_tans11_bound(n))

#ifndef XL_TANS11_H
#define XL_TANS11_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_TANS11_LOG       11u
#define XL_TANS11_L         (1u << XL_TANS11_LOG)
#define XL_TANS11_SP        ((XL_TANS11_L >> 1) + (XL_TANS11_L >> 3) + 3u)
#define XL_TANS11_HDR_BYTES 8u
#define XL_TANS11_MAX_INPUT (1u << 28)

#define XL_TANS11_OK     0
#define XL_TANS11_EINVAL (-1)
#define XL_TANS11_ENOMEM (-12)
#define XL_TANS11_ENOSPC (-28)

static inline uint32_t xl_tans11_bitlen32(uint32_t val)
{
    if (val == 0u) {
        return 0u;
    }
#if defined(__GNUC__) || defined(__clang__)
    return 32u - (uint32_t)__builtin_clz(val);
#else
    {
        uint32_t bits = 0u;
        while (val != 0u) {
            bits++;
            val >>= 1;
        }
        return bits;
    }
#endif
}

static inline uint64_t xl_tans11_bzhi(uint64_t word, uint32_t nbits)
{
    return (nbits >= 64u) ? word : (word & ((1ULL << nbits) - 1ULL));
}

static inline uint16_t xl_tans11_load_le16(const uint8_t *src)
{
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8));
}

static inline void xl_tans11_store_le16(uint8_t *dst, uint16_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
}

static inline uint32_t xl_tans11_load_le32(const uint8_t *src)
{
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

static inline void xl_tans11_store_le32(uint8_t *dst, uint32_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
}

static inline uint64_t xl_tans11_load_le64(const uint8_t *src)
{
    return (uint64_t)src[0] |
           ((uint64_t)src[1] << 8) |
           ((uint64_t)src[2] << 16) |
           ((uint64_t)src[3] << 24) |
           ((uint64_t)src[4] << 32) |
           ((uint64_t)src[5] << 40) |
           ((uint64_t)src[6] << 48) |
           ((uint64_t)src[7] << 56);
}

static inline void xl_tans11_store_le64(uint8_t *dst, uint64_t val)
{
    dst[0] = (uint8_t)(val & 0xFFu);
    dst[1] = (uint8_t)((val >> 8) & 0xFFu);
    dst[2] = (uint8_t)((val >> 16) & 0xFFu);
    dst[3] = (uint8_t)((val >> 24) & 0xFFu);
    dst[4] = (uint8_t)((val >> 32) & 0xFFu);
    dst[5] = (uint8_t)((val >> 40) & 0xFFu);
    dst[6] = (uint8_t)((val >> 48) & 0xFFu);
    dst[7] = (uint8_t)((val >> 56) & 0xFFu);
}

static inline size_t xl_tans11_pad8(size_t len)
{
    return (len + 7u) & ~(size_t)7u;
}

static inline size_t xl_tans11_bound(size_t len)
{
    size_t padded;
    size_t body_bits_bytes;
    size_t total;

    if (len > (size_t)XL_TANS11_MAX_INPUT) {
        return 0u;
    }
    padded = xl_tans11_pad8(len);
    if (padded > ((SIZE_MAX - 7u) / 11u)) {
        return 0u;
    }
    body_bits_bytes = (padded * 11u + 7u) / 8u;
    if (body_bits_bytes > (SIZE_MAX - (XL_TANS11_HDR_BYTES + 864u + 32u))) {
        return 0u;
    }
    total = XL_TANS11_HDR_BYTES + 864u + body_bits_bytes + 32u;
    return total;
}

static inline void xl_tans11_norm(const uint32_t cnt[256], uint16_t norm[256])
{
    uint64_t tot = 0u;
    uint32_t sym;
    int32_t rem = (int32_t)XL_TANS11_L;

    for (sym = 0u; sym < 256u; sym++) {
        tot += (uint64_t)cnt[sym];
    }
    if (tot == 0u) {
        memset(norm, 0, 256u * sizeof(uint16_t));
        norm[0] = (uint16_t)XL_TANS11_L;
        return;
    }
    for (sym = 0u; sym < 256u; sym++) {
        uint32_t freq;
        if (cnt[sym] == 0u) {
            norm[sym] = 0u;
            continue;
        }
        freq = (uint32_t)(((uint64_t)cnt[sym] * (uint64_t)XL_TANS11_L) / tot);
        if (freq == 0u) {
            freq = 1u;
        }
        norm[sym] = (uint16_t)freq;
        rem -= (int32_t)freq;
    }
    while (rem > 0) {
        int32_t best = -1;
        for (sym = 0u; sym < 256u; sym++) {
            if (cnt[sym] != 0u) {
                if (best < 0 ||
                    ((uint64_t)cnt[sym] * (uint64_t)norm[best]) >
                        ((uint64_t)cnt[best] * (uint64_t)norm[sym])) {
                    best = (int32_t)sym;
                }
            }
        }
        norm[best]++;
        rem--;
    }
    while (rem < 0) {
        int32_t best = -1;
        for (sym = 0u; sym < 256u; sym++) {
            if (norm[sym] > 1u) {
                if (best < 0 || norm[sym] > norm[best]) {
                    best = (int32_t)sym;
                }
            }
        }
        norm[best]--;
        rem++;
    }
}

struct xl_tans11_enc {
    uint32_t ss[256];
    uint32_t nsub[256];
    int32_t d_nb[256];
    int32_t d_fs[256];
};

static inline size_t xl_tans11_align8_up(size_t n, int *ok)
{
    if (n > (SIZE_MAX - 7u)) {
        *ok = 0;
        return 0u;
    }
    return (n + 7u) & ~(size_t)7u;
}

static inline size_t xl_tans11_add_align8(size_t total, size_t bytes, int *ok)
{
    size_t aligned = xl_tans11_align8_up(bytes, ok);
    if (!(*ok) || aligned > (SIZE_MAX - total)) {
        *ok = 0;
        return 0u;
    }
    return total + aligned;
}

static inline uint8_t *xl_tans11_scratch_align_base(
    void *scratch,
    size_t scratch_bytes,
    size_t *avail_out)
{
    uintptr_t raw = (uintptr_t)scratch;
    size_t rem = (size_t)(raw & (uintptr_t)7u);
    size_t pad = (rem == 0u) ? 0u : (8u - rem);
    if (pad > scratch_bytes) {
        *avail_out = 0u;
        return NULL;
    }
    *avail_out = scratch_bytes - pad;
    return ((uint8_t *)scratch) + pad;
}

static inline uint8_t *xl_tans11_scratch_take(
    uint8_t **cursor,
    size_t *avail,
    size_t bytes,
    int *ok)
{
    size_t need = xl_tans11_align8_up(bytes, ok);
    uint8_t *ptr;
    if (!(*ok) || need > *avail) {
        *ok = 0;
        return NULL;
    }
    ptr = *cursor;
    *cursor += need;
    *avail -= need;
    return ptr;
}

static inline size_t xl_tans11_compress_scratch_size(size_t len)
{
    int ok = 1;
    size_t padded;
    size_t pad_bytes;
    size_t lanes_len;
    size_t raw_sc;
    size_t sc_cap;
    size_t total = 7u; /* base pointer alignment slack */

    if (len > (size_t)XL_TANS11_MAX_INPUT) {
        return 0u;
    }
    padded = xl_tans11_pad8(len);
    pad_bytes = (padded != len) ? padded : 0u;
    lanes_len = padded / 8u;
    if (lanes_len > (SIZE_MAX / (size_t)XL_TANS11_LOG)) {
        return 0u;
    }
    raw_sc = (lanes_len * (size_t)XL_TANS11_LOG) / 8u;
    if (raw_sc > (SIZE_MAX - 16u)) {
        return 0u;
    }
    sc_cap = raw_sc + 16u;

    total = xl_tans11_add_align8(total, pad_bytes, &ok);
    total = xl_tans11_add_align8(total, 256u * sizeof(uint32_t), &ok);
    total = xl_tans11_add_align8(total, 256u * sizeof(uint16_t), &ok);
    total = xl_tans11_add_align8(total, (size_t)XL_TANS11_L, &ok);
    total = xl_tans11_add_align8(total, (size_t)XL_TANS11_L * sizeof(uint16_t), &ok);
    total = xl_tans11_add_align8(total, sizeof(struct xl_tans11_enc), &ok);
    total = xl_tans11_add_align8(total, sc_cap, &ok);
    return ok ? total : 0u;
}

static inline int xl_tans11_compress_core(
    const uint8_t *src,
    size_t len,
    size_t padded,
    uint8_t *out,
    size_t cap,
    size_t *out_len,
    uint8_t *pad_buf,
    uint32_t *cnt,
    uint16_t *norm,
    uint8_t *ts,
    uint16_t *et,
    struct xl_tans11_enc *enc,
    uint8_t *sc,
    size_t sc_cap)
{
    const uint8_t *work;
    size_t lanes_len;
    uint8_t *payload;
    size_t payload_cap;
    size_t hp;
    size_t ts_off = 0u;
    size_t i;
    uint32_t sym;
    uint32_t ns = 0u;
    uint32_t tot = 0u;
    uint32_t pos = 0u;
    uint32_t lane;

    if (padded != len) {
        uint8_t fill = src[len - 1u];
        memcpy(pad_buf, src, len);
        memset(pad_buf + len, (int)fill, padded - len);
        work = pad_buf;
    } else {
        work = src;
    }

    for (i = 0u; i < padded; i++) {
        cnt[work[i]]++;
    }
    xl_tans11_norm(cnt, norm);

    for (sym = 0u; sym < 256u; sym++) {
        if (norm[sym] != 0u) {
            ns++;
        }
    }

    payload = out + XL_TANS11_HDR_BYTES;
    payload_cap = cap - XL_TANS11_HDR_BYTES;

    if (ns == 1u) {
        out[0] = (uint8_t)'X';
        out[1] = (uint8_t)'T';
        out[2] = (uint8_t)'1';
        out[3] = (uint8_t)'1';
        xl_tans11_store_le32(out + 4, (uint32_t)len);
        payload[0] = 0xFFu;
        payload[1] = work[0];
        *out_len = XL_TANS11_HDR_BYTES + 2u;
        return XL_TANS11_OK;
    }

    lanes_len = padded / 8u;
    for (sym = 0u; sym < 256u; sym++) {
        uint16_t idx;
        for (idx = 0u; idx < norm[sym]; idx++) {
            ts[pos] = (uint8_t)sym;
            pos = (pos + XL_TANS11_SP) & (XL_TANS11_L - 1u);
        }
    }
    for (sym = 0u; sym < 256u; sym++) {
        enc->ss[sym] = tot;
        tot += (uint32_t)norm[sym];
        enc->nsub[sym] = (uint32_t)norm[sym];
    }
    for (i = 0u; i < XL_TANS11_L; i++) {
        uint8_t sbyte = ts[i];
        uint32_t slot = enc->ss[sbyte] + (enc->nsub[sbyte] - (uint32_t)norm[sbyte]);
        enc->nsub[sbyte]++;
        et[slot] = (uint16_t)(XL_TANS11_L + (uint32_t)i);
    }
    for (sym = 0u; sym < 256u; sym++) {
        uint32_t freq = (uint32_t)norm[sym];
        int32_t shift_m;
        if (freq == 0u) {
            continue;
        }
        shift_m = (int32_t)XL_TANS11_LOG - (int32_t)(xl_tans11_bitlen32(freq) - 1u);
        enc->d_nb[sym] = (shift_m << 16) - (int32_t)(freq << (uint32_t)shift_m);
        enc->d_fs[sym] = (int32_t)enc->ss[sym] - (int32_t)freq;
    }

    payload[0] = 0x01u;
    payload[1] = (uint8_t)(ns - 1u);
    hp = 2u;
    for (sym = 0u; sym < 256u; sym++) {
        if (norm[sym] != 0u) {
            payload[hp++] = (uint8_t)sym;
            xl_tans11_store_le16(payload + hp, norm[sym]);
            hp += 2u;
        }
    }

    {
        uint8_t *hdrb = payload + hp;
        uint8_t *lenb = payload + hp + 16u;
        uint8_t *so = payload + hp + 48u;
        size_t so_cap;

        if (hp + 48u > payload_cap) {
            return XL_TANS11_ENOSPC;
        }
        so_cap = payload_cap - (hp + 48u);

        for (lane = 0u; lane < 8u; lane++) {
            uint32_t state = XL_TANS11_L;
            size_t rp = 0u;
            uint64_t bb = 0u;
            int32_t bc = 0;
            size_t step;
            uint32_t ibp = 0u;
            size_t sl = 0u;
            uint16_t hv;
            size_t rev;

            for (step = lanes_len; step > 0u; step--) {
                uint8_t sbyte = work[(step - 1u) * 8u + lane];
                int32_t tmp = (int32_t)state + enc->d_nb[sbyte];
                uint32_t nb = (uint32_t)tmp >> 16;
                int32_t slot_idx;

                bb = (bb << nb) | (uint64_t)(state & ((1u << nb) - 1u));
                bc += (int32_t)nb;
                while (bc >= 8) {
                    bc -= 8;
                    if (rp >= sc_cap) {
                        return XL_TANS11_ENOSPC;
                    }
                    sc[rp++] = (uint8_t)((bb >> (uint32_t)bc) & 0xFFu);
                    bb &= (1ULL << (uint32_t)bc) - 1ULL;
                }
                slot_idx = enc->d_fs[sbyte] + (int32_t)(state >> nb);
                state = (uint32_t)et[slot_idx];
            }

            if (ts_off + rp + ((bc > 0) ? 1u : 0u) + 16u > so_cap) {
                return XL_TANS11_ENOSPC;
            }
            if (bc > 0) {
                so[ts_off + sl++] = (uint8_t)((bb << (uint32_t)(8 - bc)) & 0xFFu);
                ibp = (uint32_t)(8 - bc);
            }
            for (rev = rp; rev > 0u; rev--) {
                so[ts_off + sl++] = sc[rev - 1u];
            }
            hv = (uint16_t)(((state - XL_TANS11_L) & 0x7FFu) | ((ibp & 7u) << 11));
            xl_tans11_store_le16(hdrb + 2u * lane, hv);
            xl_tans11_store_le32(lenb + 4u * lane, (uint32_t)sl);
            ts_off += sl;
        }
        memset(so + ts_off, 0, 16u);
    }

    out[0] = (uint8_t)'X';
    out[1] = (uint8_t)'T';
    out[2] = (uint8_t)'1';
    out[3] = (uint8_t)'1';
    xl_tans11_store_le32(out + 4, (uint32_t)len);
    *out_len = XL_TANS11_HDR_BYTES + hp + 48u + ts_off;
    return XL_TANS11_OK;
}

static inline int xl_tans11_compress_with_scratch(
    const uint8_t *in,
    size_t len,
    uint8_t *out,
    size_t cap,
    size_t *out_len,
    void *scratch,
    size_t scratch_bytes)
{
    size_t bound;
    size_t req;
    size_t padded;
    size_t pad_bytes;
    size_t lanes_len;
    size_t sc_cap;
    size_t avail = 0u;
    uint8_t *cursor;
    uint8_t *pad_buf = NULL;
    uint32_t *cnt;
    uint16_t *norm;
    uint8_t *ts;
    uint16_t *et;
    struct xl_tans11_enc *enc;
    uint8_t *sc;
    int ok = 1;

    if (out == NULL || out_len == NULL) {
        return XL_TANS11_EINVAL;
    }
    if (len > 0u && in == NULL) {
        return XL_TANS11_EINVAL;
    }
    bound = xl_tans11_bound(len);
    if (bound == 0u) {
        return XL_TANS11_EINVAL;
    }
    if (cap < bound) {
        return XL_TANS11_ENOSPC;
    }
    req = xl_tans11_compress_scratch_size(len);
    if (req == 0u || scratch == NULL || scratch_bytes < req) {
        return XL_TANS11_ENOSPC;
    }

    if (len == 0u) {
        out[0] = (uint8_t)'X';
        out[1] = (uint8_t)'T';
        out[2] = (uint8_t)'1';
        out[3] = (uint8_t)'1';
        xl_tans11_store_le32(out + 4, 0u);
        *out_len = XL_TANS11_HDR_BYTES;
        return XL_TANS11_OK;
    }

    cursor = xl_tans11_scratch_align_base(scratch, scratch_bytes, &avail);
    if (cursor == NULL) {
        return XL_TANS11_ENOSPC;
    }

    padded = xl_tans11_pad8(len);
    pad_bytes = (padded != len) ? padded : 0u;
    lanes_len = padded / 8u;
    sc_cap = (lanes_len * (size_t)XL_TANS11_LOG) / 8u + 16u;

    if (pad_bytes > 0u) {
        pad_buf = xl_tans11_scratch_take(&cursor, &avail, pad_bytes, &ok);
    }
    cnt = (uint32_t *)xl_tans11_scratch_take(&cursor, &avail, 256u * sizeof(uint32_t), &ok);
    norm = (uint16_t *)xl_tans11_scratch_take(&cursor, &avail, 256u * sizeof(uint16_t), &ok);
    ts = xl_tans11_scratch_take(&cursor, &avail, (size_t)XL_TANS11_L, &ok);
    et = (uint16_t *)xl_tans11_scratch_take(&cursor, &avail, (size_t)XL_TANS11_L * sizeof(uint16_t), &ok);
    enc = (struct xl_tans11_enc *)xl_tans11_scratch_take(&cursor, &avail, sizeof(struct xl_tans11_enc), &ok);
    sc = xl_tans11_scratch_take(&cursor, &avail, sc_cap, &ok);
    if (!ok) {
        return XL_TANS11_ENOSPC;
    }

    memset(cnt, 0, 256u * sizeof(uint32_t));
    memset(norm, 0, 256u * sizeof(uint16_t));
    memset(enc, 0, sizeof(struct xl_tans11_enc));

    return xl_tans11_compress_core(
        in, len, padded, out, cap, out_len,
        pad_buf, cnt, norm, ts, et, enc, sc, sc_cap);
}

static inline int xl_tans11_compress(
    const uint8_t *src,
    size_t len,
    uint8_t *out,
    size_t cap,
    size_t *out_len)
{
    size_t bound;
    size_t padded;
    size_t lanes_len;
    size_t sc_cap;
    uint8_t *pad_buf = NULL;
    uint8_t *sc = NULL;
    uint32_t *cnt = NULL;
    uint16_t *norm = NULL;
    uint8_t *ts = NULL;
    uint16_t *et = NULL;
    struct xl_tans11_enc *enc = NULL;
    int ret = XL_TANS11_EINVAL;

    if (out == NULL || out_len == NULL) {
        return XL_TANS11_EINVAL;
    }
    if (len > 0u && src == NULL) {
        return XL_TANS11_EINVAL;
    }
    bound = xl_tans11_bound(len);
    if (bound == 0u) {
        return XL_TANS11_EINVAL;
    }
    if (cap < bound) {
        return XL_TANS11_ENOSPC;
    }

    if (len == 0u) {
        out[0] = (uint8_t)'X';
        out[1] = (uint8_t)'T';
        out[2] = (uint8_t)'1';
        out[3] = (uint8_t)'1';
        xl_tans11_store_le32(out + 4, 0u);
        *out_len = XL_TANS11_HDR_BYTES;
        return XL_TANS11_OK;
    }

    padded = xl_tans11_pad8(len);
    lanes_len = padded / 8u;
    sc_cap = (lanes_len * (size_t)XL_TANS11_LOG) / 8u + 16u;

    if (padded != len) {
        pad_buf = (uint8_t *)malloc(padded);
        if (pad_buf == NULL) {
            return XL_TANS11_ENOMEM;
        }
    }
    cnt = (uint32_t *)calloc(256u, sizeof(uint32_t));
    norm = (uint16_t *)calloc(256u, sizeof(uint16_t));
    ts = (uint8_t *)malloc(XL_TANS11_L);
    et = (uint16_t *)malloc(XL_TANS11_L * sizeof(uint16_t));
    enc = (struct xl_tans11_enc *)calloc(1u, sizeof(struct xl_tans11_enc));
    sc = (uint8_t *)malloc(sc_cap);
    if (cnt == NULL || norm == NULL || ts == NULL || et == NULL || enc == NULL || sc == NULL) {
        ret = XL_TANS11_ENOMEM;
        goto cleanup;
    }

    ret = xl_tans11_compress_core(
        src, len, padded, out, cap, out_len,
        pad_buf, cnt, norm, ts, et, enc, sc, sc_cap);

cleanup:
    free(pad_buf);
    free(sc);
    free(ts);
    free(et);
    free(enc);
    free(norm);
    free(cnt);
    return ret;
}

static inline size_t xl_tans11_decompress_scratch_size(size_t comp_len, size_t out_cap)
{
    int ok = 1;
    size_t payload_len;
    size_t in_buf_bytes;
    size_t padded_out;
    size_t total = 7u; /* base pointer alignment slack */

    payload_len = (comp_len > (size_t)XL_TANS11_HDR_BYTES)
                      ? (comp_len - (size_t)XL_TANS11_HDR_BYTES)
                      : 0u;
    if (payload_len > (SIZE_MAX - 16u)) {
        return 0u;
    }
    in_buf_bytes = payload_len + 16u;
    padded_out = xl_tans11_align8_up(out_cap, &ok);
    if (!ok) {
        return 0u;
    }

    total = xl_tans11_add_align8(total, in_buf_bytes, &ok);
    total = xl_tans11_add_align8(total, 256u * sizeof(uint16_t), &ok);
    total = xl_tans11_add_align8(total, 256u * sizeof(uint8_t), &ok);
    total = xl_tans11_add_align8(total, (size_t)XL_TANS11_L, &ok);
    total = xl_tans11_add_align8(total, (size_t)XL_TANS11_L * sizeof(uint32_t), &ok);
    total = xl_tans11_add_align8(total, 256u * sizeof(uint32_t), &ok);
    total = xl_tans11_add_align8(total, padded_out, &ok);
    return ok ? total : 0u;
}

static inline int xl_tans11_decompress_core(
    const uint8_t *in_buf,
    size_t payload_len,
    uint32_t orig_len,
    uint8_t *out,
    size_t *out_len,
    uint16_t *norm,
    uint8_t *seen,
    uint8_t *ts,
    uint32_t *tbl,
    uint32_t *nsub,
    uint8_t *dec_buf)
{
    size_t padded;
    size_t lanes_len;
    uint8_t *dst;
    uint32_t ns;
    uint32_t sum = 0u;
    uint32_t sym;
    uint32_t pos = 2u;
    uint32_t spread = 0u;
    uint32_t lane;
    size_t cur_off;
    const uint8_t *hdrb;
    const uint8_t *lenb;
    const uint8_t *ptrs[8];
    const uint8_t *lane_end[8];
    uint32_t st[8];
    uint32_t bp[8];
    size_t step = 0u;
    int use_dec_buf;

    ns = (uint32_t)in_buf[1] + 1u;
    if ((size_t)pos + (size_t)ns * 3u > payload_len) {
        return XL_TANS11_EINVAL;
    }
    for (sym = 0u; sym < ns; sym++) {
        uint8_t sbyte = in_buf[pos++];
        uint16_t freq = xl_tans11_load_le16(in_buf + pos);
        pos += 2u;
        if (seen[sbyte] != 0u || freq == 0u || freq > XL_TANS11_L) {
            return XL_TANS11_EINVAL;
        }
        seen[sbyte] = 1u;
        norm[sbyte] = freq;
        sum += (uint32_t)freq;
    }
    if (sum != XL_TANS11_L) {
        return XL_TANS11_EINVAL;
    }
    if ((size_t)pos + 48u > payload_len) {
        return XL_TANS11_EINVAL;
    }

    hdrb = in_buf + pos;
    lenb = in_buf + pos + 16u;
    cur_off = (size_t)pos + 48u;
    for (lane = 0u; lane < 8u; lane++) {
        uint16_t hv = xl_tans11_load_le16(hdrb + 2u * lane);
        uint32_t lv = xl_tans11_load_le32(lenb + 4u * lane);
        if ((size_t)lv > payload_len - cur_off) {
            return XL_TANS11_EINVAL;
        }
        ptrs[lane] = in_buf + cur_off;
        lane_end[lane] = in_buf + cur_off + lv;
        cur_off += (size_t)lv;
        st[lane] = (uint32_t)(hv & 0x7FFu);
        bp[lane] = (uint32_t)((hv >> 11) & 7u);
    }
    if (cur_off != payload_len) {
        return XL_TANS11_EINVAL;
    }

    for (sym = 0u; sym < 256u; sym++) {
        uint16_t idx;
        for (idx = 0u; idx < norm[sym]; idx++) {
            ts[spread] = (uint8_t)sym;
            spread = (spread + XL_TANS11_SP) & (XL_TANS11_L - 1u);
        }
    }
    for (sym = 0u; sym < 256u; sym++) {
        nsub[sym] = (uint32_t)norm[sym];
    }
    for (sym = 0u; sym < XL_TANS11_L; sym++) {
        uint8_t sbyte = ts[sym];
        uint32_t sub = nsub[sbyte]++;
        uint32_t nb = XL_TANS11_LOG - (xl_tans11_bitlen32(sub) - 1u);
        tbl[sym] = (((sub << nb) - XL_TANS11_L) << 20) | (nb << 16) | (uint32_t)sbyte;
    }

    padded = xl_tans11_pad8((size_t)orig_len);
    use_dec_buf = (padded != (size_t)orig_len);
    dst = use_dec_buf ? dec_buf : out;

    lanes_len = padded / 8u;
    while (step + 5u <= lanes_len) {
        uint64_t w0, w1, w2, w3, w4, w5, w6, w7;
        int32_t iter;

        for (lane = 0u; lane < 8u; lane++) {
            if (ptrs[lane] > lane_end[lane]) {
                return XL_TANS11_EINVAL;
            }
        }
        w0 = xl_tans11_load_le64(ptrs[0]);
        w1 = xl_tans11_load_le64(ptrs[1]);
        w2 = xl_tans11_load_le64(ptrs[2]);
        w3 = xl_tans11_load_le64(ptrs[3]);
        w4 = xl_tans11_load_le64(ptrs[4]);
        w5 = xl_tans11_load_le64(ptrs[5]);
        w6 = xl_tans11_load_le64(ptrs[6]);
        w7 = xl_tans11_load_le64(ptrs[7]);

        for (iter = 0; iter < 5; iter++) {
            uint32_t e0 = tbl[st[0]], e1 = tbl[st[1]], e2 = tbl[st[2]], e3 = tbl[st[3]];
            uint32_t e4 = tbl[st[4]], e5 = tbl[st[5]], e6 = tbl[st[6]], e7 = tbl[st[7]];
            uint64_t pk = (uint64_t)(uint8_t)e0 |
                          ((uint64_t)(uint8_t)e1 << 8) |
                          ((uint64_t)(uint8_t)e2 << 16) |
                          ((uint64_t)(uint8_t)e3 << 24) |
                          ((uint64_t)(uint8_t)e4 << 32) |
                          ((uint64_t)(uint8_t)e5 << 40) |
                          ((uint64_t)(uint8_t)e6 << 48) |
                          ((uint64_t)(uint8_t)e7 << 56);
            uint32_t n0 = (e0 >> 16) & 0xFu, n1 = (e1 >> 16) & 0xFu;
            uint32_t n2 = (e2 >> 16) & 0xFu, n3 = (e3 >> 16) & 0xFu;
            uint32_t n4 = (e4 >> 16) & 0xFu, n5 = (e5 >> 16) & 0xFu;
            uint32_t n6 = (e6 >> 16) & 0xFu, n7 = (e7 >> 16) & 0xFu;

            xl_tans11_store_le64(dst + (step + (size_t)iter) * 8u, pk);
            st[0] = (e0 >> 20) + (uint32_t)xl_tans11_bzhi(w0 >> bp[0], n0); bp[0] += n0;
            st[1] = (e1 >> 20) + (uint32_t)xl_tans11_bzhi(w1 >> bp[1], n1); bp[1] += n1;
            st[2] = (e2 >> 20) + (uint32_t)xl_tans11_bzhi(w2 >> bp[2], n2); bp[2] += n2;
            st[3] = (e3 >> 20) + (uint32_t)xl_tans11_bzhi(w3 >> bp[3], n3); bp[3] += n3;
            st[4] = (e4 >> 20) + (uint32_t)xl_tans11_bzhi(w4 >> bp[4], n4); bp[4] += n4;
            st[5] = (e5 >> 20) + (uint32_t)xl_tans11_bzhi(w5 >> bp[5], n5); bp[5] += n5;
            st[6] = (e6 >> 20) + (uint32_t)xl_tans11_bzhi(w6 >> bp[6], n6); bp[6] += n6;
            st[7] = (e7 >> 20) + (uint32_t)xl_tans11_bzhi(w7 >> bp[7], n7); bp[7] += n7;
        }
        for (lane = 0u; lane < 8u; lane++) {
            ptrs[lane] += (bp[lane] >> 3);
            bp[lane] &= 7u;
        }
        step += 5u;
    }

    if (step < lanes_len) {
        uint64_t ws[8];

        for (lane = 0u; lane < 8u; lane++) {
            if (ptrs[lane] > lane_end[lane]) {
                return XL_TANS11_EINVAL;
            }
            ws[lane] = xl_tans11_load_le64(ptrs[lane]);
        }
        while (step < lanes_len) {
            uint64_t pk = 0u;
            for (lane = 0u; lane < 8u; lane++) {
                uint32_t entry = tbl[st[lane]];
                uint32_t nb = (entry >> 16) & 0xFu;
                pk |= ((uint64_t)(uint8_t)entry) << (lane * 8u);
                st[lane] = (entry >> 20) + (uint32_t)xl_tans11_bzhi(ws[lane] >> bp[lane], nb);
                bp[lane] += nb;
            }
            xl_tans11_store_le64(dst + step * 8u, pk);
            step++;
        }
        for (lane = 0u; lane < 8u; lane++) {
            ptrs[lane] += (bp[lane] >> 3);
            bp[lane] &= 7u;
        }
    }

    for (lane = 0u; lane < 8u; lane++) {
        if (st[lane] != 0u || ptrs[lane] != lane_end[lane] || bp[lane] != 0u) {
            return XL_TANS11_EINVAL;
        }
    }

    if (use_dec_buf) {
        memcpy(out, dec_buf, (size_t)orig_len);
    }
    *out_len = (size_t)orig_len;
    return XL_TANS11_OK;
}

static inline int xl_tans11_decompress_with_scratch(
    const uint8_t *in,
    size_t comp_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len,
    void *scratch,
    size_t scratch_bytes)
{
    uint32_t orig_len;
    size_t payload_len;
    size_t req;
    size_t avail = 0u;
    size_t padded_out;
    uint8_t *cursor;
    uint8_t *in_buf;
    uint16_t *norm;
    uint8_t *seen;
    uint8_t *ts;
    uint32_t *tbl;
    uint32_t *nsub;
    uint8_t *dec_buf = NULL;
    int ok = 1;

    if (in == NULL || out_len == NULL || comp_len < XL_TANS11_HDR_BYTES) {
        return XL_TANS11_EINVAL;
    }
    req = xl_tans11_decompress_scratch_size(comp_len, out_cap);
    if (req == 0u || scratch == NULL || scratch_bytes < req) {
        return XL_TANS11_ENOSPC;
    }
    if (in[0] != (uint8_t)'X' || in[1] != (uint8_t)'T' ||
        in[2] != (uint8_t)'1' || in[3] != (uint8_t)'1') {
        return XL_TANS11_EINVAL;
    }
    orig_len = xl_tans11_load_le32(in + 4);
    if (orig_len > XL_TANS11_MAX_INPUT || (size_t)orig_len > out_cap) {
        return XL_TANS11_EINVAL;
    }
    if (orig_len == 0u) {
        if (comp_len != XL_TANS11_HDR_BYTES) {
            return XL_TANS11_EINVAL;
        }
        *out_len = 0u;
        return XL_TANS11_OK;
    }
    if (out == NULL) {
        return XL_TANS11_EINVAL;
    }

    payload_len = comp_len - XL_TANS11_HDR_BYTES;
    if (payload_len < 2u) {
        return XL_TANS11_EINVAL;
    }

    cursor = xl_tans11_scratch_align_base(scratch, scratch_bytes, &avail);
    if (cursor == NULL) {
        return XL_TANS11_ENOSPC;
    }
    padded_out = xl_tans11_pad8(out_cap);

    in_buf = xl_tans11_scratch_take(&cursor, &avail, payload_len + 16u, &ok);
    norm = (uint16_t *)xl_tans11_scratch_take(&cursor, &avail, 256u * sizeof(uint16_t), &ok);
    seen = xl_tans11_scratch_take(&cursor, &avail, 256u * sizeof(uint8_t), &ok);
    ts = xl_tans11_scratch_take(&cursor, &avail, (size_t)XL_TANS11_L, &ok);
    tbl = (uint32_t *)xl_tans11_scratch_take(&cursor, &avail, (size_t)XL_TANS11_L * sizeof(uint32_t), &ok);
    nsub = (uint32_t *)xl_tans11_scratch_take(&cursor, &avail, 256u * sizeof(uint32_t), &ok);
    if (padded_out > 0u) {
        dec_buf = xl_tans11_scratch_take(&cursor, &avail, padded_out, &ok);
    }
    if (!ok) {
        return XL_TANS11_ENOSPC;
    }

    memcpy(in_buf, in + XL_TANS11_HDR_BYTES, payload_len);
    memset(in_buf + payload_len, 0, 16u);

    if (in_buf[0] == 0xFFu) {
        if (payload_len != 2u) {
            return XL_TANS11_EINVAL;
        }
        memset(out, (int)in_buf[1], (size_t)orig_len);
        *out_len = (size_t)orig_len;
        return XL_TANS11_OK;
    }
    if (in_buf[0] != 0x01u) {
        return XL_TANS11_EINVAL;
    }

    memset(norm, 0, 256u * sizeof(uint16_t));
    memset(seen, 0, 256u * sizeof(uint8_t));

    return xl_tans11_decompress_core(
        in_buf, payload_len, orig_len, out, out_len,
        norm, seen, ts, tbl, nsub, dec_buf);
}

static inline int xl_tans11_decompress(
    const uint8_t *in_data,
    size_t in_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len)
{
    uint32_t orig_len;
    size_t payload_len;
    size_t padded;
    uint8_t *in_buf = NULL;
    uint8_t *dec_buf = NULL;
    uint16_t *norm = NULL;
    uint8_t *seen = NULL;
    uint8_t *ts = NULL;
    uint32_t *tbl = NULL;
    uint32_t *nsub = NULL;
    int ret = XL_TANS11_EINVAL;

    if (in_data == NULL || out_len == NULL || in_len < XL_TANS11_HDR_BYTES) {
        return XL_TANS11_EINVAL;
    }
    if (in_data[0] != (uint8_t)'X' || in_data[1] != (uint8_t)'T' ||
        in_data[2] != (uint8_t)'1' || in_data[3] != (uint8_t)'1') {
        return XL_TANS11_EINVAL;
    }
    orig_len = xl_tans11_load_le32(in_data + 4);
    if (orig_len > XL_TANS11_MAX_INPUT || (size_t)orig_len > out_cap) {
        return XL_TANS11_EINVAL;
    }
    if (orig_len == 0u) {
        if (in_len != XL_TANS11_HDR_BYTES) {
            return XL_TANS11_EINVAL;
        }
        *out_len = 0u;
        return XL_TANS11_OK;
    }
    if (out == NULL) {
        return XL_TANS11_EINVAL;
    }

    payload_len = in_len - XL_TANS11_HDR_BYTES;
    if (payload_len < 2u) {
        return XL_TANS11_EINVAL;
    }

    in_buf = (uint8_t *)malloc(payload_len + 16u);
    if (in_buf == NULL) {
        return XL_TANS11_ENOMEM;
    }
    memcpy(in_buf, in_data + XL_TANS11_HDR_BYTES, payload_len);
    memset(in_buf + payload_len, 0, 16u);

    if (in_buf[0] == 0xFFu) {
        if (payload_len != 2u) {
            free(in_buf);
            return XL_TANS11_EINVAL;
        }
        memset(out, (int)in_buf[1], (size_t)orig_len);
        *out_len = (size_t)orig_len;
        free(in_buf);
        return XL_TANS11_OK;
    }
    if (in_buf[0] != 0x01u) {
        free(in_buf);
        return XL_TANS11_EINVAL;
    }

    norm = (uint16_t *)calloc(256u, sizeof(uint16_t));
    seen = (uint8_t *)calloc(256u, sizeof(uint8_t));
    ts = (uint8_t *)malloc(XL_TANS11_L);
    tbl = (uint32_t *)malloc(XL_TANS11_L * sizeof(uint32_t));
    nsub = (uint32_t *)malloc(256u * sizeof(uint32_t));
    if (norm == NULL || seen == NULL || ts == NULL || tbl == NULL || nsub == NULL) {
        ret = XL_TANS11_ENOMEM;
        goto cleanup;
    }

    padded = xl_tans11_pad8((size_t)orig_len);
    if (padded != (size_t)orig_len) {
        dec_buf = (uint8_t *)malloc(padded);
        if (dec_buf == NULL) {
            ret = XL_TANS11_ENOMEM;
            goto cleanup;
        }
    }

    ret = xl_tans11_decompress_core(
        in_buf, payload_len, orig_len, out, out_len,
        norm, seen, ts, tbl, nsub, dec_buf);

cleanup:
    free(dec_buf);
    free(in_buf);
    free(norm);
    free(seen);
    free(ts);
    free(tbl);
    free(nsub);
    return ret;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_TANS11_H */
