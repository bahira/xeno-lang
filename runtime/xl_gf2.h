/*
 * runtime/xl_gf2.h — Exact Gaussian Elimination over GF(2) (up to 64x64)
 *
 * SPDX-License-Identifier: MIT
 *
 * Freestanding zero-allocation ISO C99 header implementing Reduced Row Echelon
 * Form (RREF) over GF(2) for systems up to 64 rows by 64 columns. Produces:
 *   - Exact matrix rank and nullity (rank + nullity == n_cols)
 *   - Particular solution vector (bit j = x_j, free variables = 0)
 *   - Exact linearly independent nullspace basis vectors
 *   - Exact UNSAT detection (returns XL_GF2_UNSAT = -1)
 *
 * Zero heap allocation, zero globals, zero VLAs, macro-hygiene safe
 * (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1), strict ISO C99.
 */

#ifndef XL_GF2_H
#define XL_GF2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_GF2_MAX_DIM 64u
#define XL_GF2_OK 0
#define XL_GF2_UNSAT (-1)
#define XL_GF2_EINVAL (-2)

typedef struct {
    uint32_t rank;
    uint32_t nullity;
    uint64_t particular;
    uint64_t nullspace[XL_GF2_MAX_DIM];
} xl_gf2_result_t;

static inline uint64_t xl_gf2_col_mask(uint32_t n_cols) {
    if (n_cols == 0u) {
        return 0ULL;
    }
    if (n_cols >= XL_GF2_MAX_DIM) {
        return ~0ULL;
    }
    return (1ULL << n_cols) - 1ULL;
}

static inline uint64_t xl_gf2_parity_u64(uint64_t bits) {
    bits ^= bits >> 32;
    bits ^= bits >> 16;
    bits ^= bits >> 8;
    bits ^= bits >> 4;
    bits ^= bits >> 2;
    bits ^= bits >> 1;
    return bits & 1ULL;
}

/*
 * Solve M * x = rhs over GF(2) where row r of M is packed into the low n_cols
 * bits of rows[r] (bit c corresponds to column c), and rhs[r] & 1 is the
 * right-hand side bit for equation r. If rhs == NULL, solves the homogeneous
 * system M * x = 0.
 *
 * Returns:
 *   XL_GF2_OK     (0)  if consistent; populates rank, nullity, particular, nullspace
 *   XL_GF2_UNSAT  (-1) if inconsistent; populates rank, nullity, zeroes particular/nullspace
 *   XL_GF2_EINVAL (-2) if arguments are invalid (e.g., n_rows > 64 or n_cols > 64)
 */
static inline int xl_gf2_solve_u64(
    const uint64_t *rows,
    const uint64_t *rhs,
    uint32_t n_rows,
    uint32_t n_cols,
    xl_gf2_result_t *out) {
    uint64_t work_rows[XL_GF2_MAX_DIM];
    uint8_t work_rhs[XL_GF2_MAX_DIM];
    int32_t pivot_col_for_row[XL_GF2_MAX_DIM];
    int32_t pivot_row_for_col[XL_GF2_MAX_DIM];
    uint64_t mask;
    uint32_t r_idx;
    uint32_t c_idx;
    uint32_t pivot_row;
    uint32_t null_idx;
    uint64_t part;

    if (!out || n_rows > XL_GF2_MAX_DIM || n_cols > XL_GF2_MAX_DIM) {
        return XL_GF2_EINVAL;
    }
    if (n_rows > 0u && !rows) {
        return XL_GF2_EINVAL;
    }

    out->rank = 0u;
    out->nullity = n_cols;
    out->particular = 0ULL;
    for (c_idx = 0u; c_idx < XL_GF2_MAX_DIM; ++c_idx) {
        out->nullspace[c_idx] = 0ULL;
        pivot_col_for_row[c_idx] = -1;
        pivot_row_for_col[c_idx] = -1;
    }

    if (n_cols == 0u) {
        if (rhs) {
            for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
                if ((rhs[r_idx] & 1ULL) != 0ULL) {
                    return XL_GF2_UNSAT;
                }
            }
        }
        return XL_GF2_OK;
    }

    mask = xl_gf2_col_mask(n_cols);
    for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
        work_rows[r_idx] = rows[r_idx] & mask;
        work_rhs[r_idx] = rhs ? (uint8_t)(rhs[r_idx] & 1ULL) : 0u;
    }

    pivot_row = 0u;
    for (c_idx = 0u; c_idx < n_cols && pivot_row < n_rows; ++c_idx) {
        uint64_t bit = 1ULL << c_idx;
        uint32_t sel = pivot_row;

        while (sel < n_rows && (work_rows[sel] & bit) == 0ULL) {
            ++sel;
        }
        if (sel == n_rows) {
            continue;
        }

        if (sel != pivot_row) {
            uint64_t tmp_row = work_rows[pivot_row];
            uint8_t tmp_rhs = work_rhs[pivot_row];
            work_rows[pivot_row] = work_rows[sel];
            work_rows[sel] = tmp_row;
            work_rhs[pivot_row] = work_rhs[sel];
            work_rhs[sel] = tmp_rhs;
        }

        for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
            if (r_idx != pivot_row && (work_rows[r_idx] & bit) != 0ULL) {
                work_rows[r_idx] ^= work_rows[pivot_row];
                work_rhs[r_idx] ^= work_rhs[pivot_row];
            }
        }

        pivot_col_for_row[pivot_row] = (int32_t)c_idx;
        pivot_row_for_col[c_idx] = (int32_t)pivot_row;
        ++pivot_row;
    }

    out->rank = pivot_row;
    out->nullity = n_cols - pivot_row;

    for (r_idx = pivot_row; r_idx < n_rows; ++r_idx) {
        if (work_rhs[r_idx] != 0u) {
            return XL_GF2_UNSAT;
        }
    }

    part = 0ULL;
    for (r_idx = 0u; r_idx < pivot_row; ++r_idx) {
        if (work_rhs[r_idx] != 0u) {
            part |= (1ULL << (uint32_t)pivot_col_for_row[r_idx]);
        }
    }
    out->particular = part;

    null_idx = 0u;
    for (c_idx = 0u; c_idx < n_cols; ++c_idx) {
        uint64_t basis;
        if (pivot_row_for_col[c_idx] >= 0) {
            continue;
        }
        basis = 1ULL << c_idx;
        for (r_idx = 0u; r_idx < pivot_row; ++r_idx) {
            if ((work_rows[r_idx] & (1ULL << c_idx)) != 0ULL) {
                basis |= (1ULL << (uint32_t)pivot_col_for_row[r_idx]);
            }
        }
        out->nullspace[null_idx++] = basis;
    }

    return XL_GF2_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_GF2_H */
