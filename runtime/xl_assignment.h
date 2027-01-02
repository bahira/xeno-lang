/*
 * runtime/xl_assignment.h — Exact O(N^3) Hungarian / Kuhn-Munkres Min-Cost
 *                           Linear Assignment (Rectangular & Square, ISO C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Freestanding zero-allocation ISO C99 header implementing the potential-based
 * Jonker-Volgenant / Kuhn-Munkres algorithm for rectangular and square cost
 * matrices up to 256 x 256 using caller-supplied scratch memory.
 *
 * Zero heap allocation, zero globals, zero VLAs, macro-hygiene safe
 * (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1), strict ISO C99.
 */

#ifndef XL_ASSIGNMENT_H
#define XL_ASSIGNMENT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_ASSIGN_MAX_N 256u
#define XL_ASSIGN_OK 0
#define XL_ASSIGN_EINVAL (-1)

/*
 * Compute required scratch buffer size in bytes (including alignment slack so
 * any byte-aligned caller buffer can be used safely). Returns 0 if dimensions
 * are zero or exceed XL_ASSIGN_MAX_N.
 */
static inline size_t xl_assignment_scratch_bytes(uint32_t n_rows, uint32_t n_cols) {
    size_t dim;
    size_t span;
    size_t bytes;

    if (n_rows == 0u || n_cols == 0u ||
        n_rows > XL_ASSIGN_MAX_N || n_cols > XL_ASSIGN_MAX_N) {
        return 0u;
    }

    dim = (n_rows >= n_cols) ? (size_t)n_rows : (size_t)n_cols;
    span = dim + 1u;
    /* 3 double arrays + 2 int32_t arrays + 1 uint8_t array + 7B align slack. */
    bytes = 3u * span * sizeof(double)
          + 2u * span * sizeof(int32_t)
          + span * sizeof(uint8_t)
          + 7u;
    return bytes;
}

/*
 * Solve min-cost linear assignment on row-major n_rows x n_cols matrix `costs`:
 *   - If n_rows <= n_cols, every row r in [0, n_rows) is matched to a unique
 *     column row_assign[r] in [0, n_cols).
 *   - If n_rows > n_cols, every column c in [0, n_cols) is matched to a unique
 *     row r (row_assign[r] = c); unmatched rows receive row_assign[r] = -1.
 *
 * All entries of `costs` must be finite. Caller supplies `scratch` with at
 * least xl_assignment_scratch_bytes(n_rows, n_cols) bytes.
 *
 * Returns XL_ASSIGN_OK (0) on success, XL_ASSIGN_EINVAL (-1) on invalid input.
 */
static inline int xl_assignment_solve_f64(
    const double *costs,
    uint32_t n_rows,
    uint32_t n_cols,
    int32_t *row_assign,
    double *out_total_cost,
    void *scratch,
    size_t scratch_bytes) {
    size_t need;
    uintptr_t raw_addr;
    uintptr_t aligned_addr;
    uint8_t *base;
    uint32_t t_rows;
    uint32_t t_cols;
    int transposed;
    size_t span;
    double *pot_u;
    double *pot_v;
    double *minv;
    int32_t *match_col;
    int32_t *way;
    uint8_t *used;
    uint32_t r_idx;
    uint32_t c_idx;
    uint32_t i_idx;
    uint32_t j_idx;
    double total_cost;

    if (!costs || !row_assign || !scratch) {
        return XL_ASSIGN_EINVAL;
    }
    need = xl_assignment_scratch_bytes(n_rows, n_cols);
    if (need == 0u || scratch_bytes < need) {
        return XL_ASSIGN_EINVAL;
    }

    for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
        for (c_idx = 0u; c_idx < n_cols; ++c_idx) {
            double val = costs[(size_t)r_idx * (size_t)n_cols + (size_t)c_idx];
            if (!isfinite(val)) {
                return XL_ASSIGN_EINVAL;
            }
        }
    }

    transposed = (n_rows > n_cols) ? 1 : 0;
    t_rows = transposed ? n_cols : n_rows;
    t_cols = transposed ? n_rows : n_cols;
    span = (size_t)t_cols + 1u;

    raw_addr = (uintptr_t)scratch;
    aligned_addr = (raw_addr + (uintptr_t)7u) & ~(uintptr_t)7u;
    base = (uint8_t *)aligned_addr;

    pot_u = (double *)(void *)base;
    pot_v = pot_u + span;
    minv = pot_v + span;
    match_col = (int32_t *)(void *)(minv + span);
    way = match_col + span;
    used = (uint8_t *)(void *)(way + span);

    for (j_idx = 0u; j_idx <= t_cols; ++j_idx) {
        pot_u[j_idx] = 0.0;
        pot_v[j_idx] = 0.0;
        match_col[j_idx] = 0;
        way[j_idx] = 0;
    }

    for (i_idx = 1u; i_idx <= t_rows; ++i_idx) {
        uint32_t cur_col = 0u;
        match_col[0] = (int32_t)i_idx;

        for (j_idx = 0u; j_idx <= t_cols; ++j_idx) {
            minv[j_idx] = HUGE_VAL;
            used[j_idx] = 0u;
        }

        do {
            uint32_t cur_row = (uint32_t)match_col[cur_col];
            double delta = HUGE_VAL;
            uint32_t next_col = 0u;

            used[cur_col] = 1u;
            for (j_idx = 1u; j_idx <= t_cols; ++j_idx) {
                if (!used[j_idx]) {
                    size_t cost_off = transposed
                        ? ((size_t)(j_idx - 1u) * (size_t)n_cols + (size_t)(cur_row - 1u))
                        : ((size_t)(cur_row - 1u) * (size_t)n_cols + (size_t)(j_idx - 1u));
                    double reduced = costs[cost_off] - pot_u[cur_row] - pot_v[j_idx];
                    if (reduced < minv[j_idx]) {
                        minv[j_idx] = reduced;
                        way[j_idx] = (int32_t)cur_col;
                    }
                    if (minv[j_idx] < delta) {
                        delta = minv[j_idx];
                        next_col = j_idx;
                    }
                }
            }

            if (next_col == 0u || !isfinite(delta)) {
                return XL_ASSIGN_EINVAL;
            }

            for (j_idx = 0u; j_idx <= t_cols; ++j_idx) {
                if (used[j_idx]) {
                    pot_u[(uint32_t)match_col[j_idx]] += delta;
                    pot_v[j_idx] -= delta;
                } else {
                    minv[j_idx] -= delta;
                }
            }
            cur_col = next_col;
        } while (match_col[cur_col] != 0);

        do {
            uint32_t prev_col = (uint32_t)way[cur_col];
            match_col[cur_col] = match_col[prev_col];
            cur_col = prev_col;
        } while (cur_col != 0u);
    }

    for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
        row_assign[r_idx] = -1;
    }

    for (j_idx = 1u; j_idx <= t_cols; ++j_idx) {
        if (match_col[j_idx] > 0) {
            uint32_t tr = (uint32_t)(match_col[j_idx] - 1);
            uint32_t tc = j_idx - 1u;
            if (transposed) {
                row_assign[tc] = (int32_t)tr;
            } else {
                row_assign[tr] = (int32_t)tc;
            }
        }
    }

    total_cost = 0.0;
    for (r_idx = 0u; r_idx < n_rows; ++r_idx) {
        if (row_assign[r_idx] >= 0) {
            total_cost += costs[(size_t)r_idx * (size_t)n_cols + (size_t)row_assign[r_idx]];
        }
    }
    if (out_total_cost) {
        *out_total_cost = total_cost;
    }

    return XL_ASSIGN_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_ASSIGNMENT_H */
