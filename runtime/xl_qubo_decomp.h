// SPDX-License-Identifier: MIT
#ifndef XL_QUBO_DECOMP_H
#define XL_QUBO_DECOMP_H

#include "xl_qubo_bnb.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_QUBO_DECOMP_MAX_N 256
#define XL_QUBO_DECOMP_WORDS 4
#define XL_QUBO_DECOMP_OK 0
#define XL_QUBO_DECOMP_EINVAL (-1)
#define XL_QUBO_DECOMP_MIN_BLOCK 4
#define XL_QUBO_DECOMP_MAX_BLOCK 24
#define XL_QUBO_DECOMP_EDGE_EPS 0.0
#define XL_QUBO_DECOMP_ACCEPT_EPS 1e-12
#define XL_QUBO_DECOMP_LS_RESTARTS 16

typedef struct {
    uint64_t best_mask[XL_QUBO_DECOMP_WORDS];
    double best_energy;
    double best_qubo;
    uint64_t total_nodes_visited;
    uint64_t total_states_pruned;
    int num_components;
    int max_component_size;
    int lns_sweeps_done;
    int certified;
} xl_qubo_decomp_result_t;

static inline int xl_qubo_decomp_get_bit(
    const uint64_t mask[XL_QUBO_DECOMP_WORDS],
    int idx) {
    return (int)((mask[(unsigned)idx >> 6] >> ((unsigned)idx & 63u)) & 1ULL);
}

static inline void xl_qubo_decomp_set_bit(
    uint64_t mask[XL_QUBO_DECOMP_WORDS],
    int idx,
    int bit) {
    unsigned word_idx = (unsigned)idx >> 6;
    uint64_t bit_val = 1ULL << ((unsigned)idx & 63u);
    if (bit) {
        mask[word_idx] |= bit_val;
    } else {
        mask[word_idx] &= ~bit_val;
    }
}

static inline double xl_qubo_decomp_sym_entry(
    const double *mat,
    int n,
    double half_scale,
    int row_idx,
    int col_idx) {
    if (row_idx == col_idx) {
        return 0.0;
    }
    return half_scale * mat[(size_t)row_idx * (size_t)n + (size_t)col_idx] +
           half_scale * mat[(size_t)col_idx * (size_t)n + (size_t)row_idx];
}

static inline double xl_qubo_decomp_eval_energy_scaled(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const uint64_t mask[XL_QUBO_DECOMP_WORDS]) {
    double spin[XL_QUBO_DECOMP_MAX_N];
    double energy = 0.0;
    for (int i = 0; i < n; i++) {
        spin[i] = xl_qubo_decomp_get_bit(mask, i) ? -1.0 : 1.0;
        energy += h[i] * spin[i];
    }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double j_val = xl_qubo_decomp_sym_entry(mat, n, half_scale, i, j);
            energy += j_val * (spin[i] * spin[j]);
        }
    }
    return energy;
}

/* Sign convention matching xl_qubo_bnb.h:
 *   z_i = 1 - 2 * x_i  (bit=0 => z=+1.0, bit=1 => z=-1.0)
 *   E(z) = sum_i h_i * z_i + sum_{i<j} J_sym[i,j] * z_i * z_j
 * where J_sym[i,j] = 0.5 * J[i*n+j] + 0.5 * J[j*n+i]. */
static inline double xl_qubo_decomp_eval_energy(
    const double *h,
    const double *j_mat,
    int n,
    const uint64_t mask[XL_QUBO_DECOMP_WORDS]) {
    if (!h || !j_mat || !mask || n <= 0 || n > XL_QUBO_DECOMP_MAX_N) {
        return 0.0;
    }
    return xl_qubo_decomp_eval_energy_scaled(h, j_mat, n, 0.5, mask);
}

static inline double xl_qubo_decomp_eval_comp_energy(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const int *comp_nodes,
    int comp_len,
    const double *comp_spin) {
    double energy = 0.0;
    for (int a = 0; a < comp_len; a++) {
        int u_idx = comp_nodes[a];
        energy += h[u_idx] * comp_spin[a];
    }
    for (int a = 0; a < comp_len; a++) {
        int u_idx = comp_nodes[a];
        for (int b = a + 1; b < comp_len; b++) {
            int v_idx = comp_nodes[b];
            double j_val = xl_qubo_decomp_sym_entry(
                mat, n, half_scale, u_idx, v_idx);
            energy += j_val * (comp_spin[a] * comp_spin[b]);
        }
    }
    return energy;
}

static inline void xl_qubo_decomp_rebuild_fields(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const int *comp_nodes,
    int comp_len,
    const double *comp_spin,
    double *loc_field) {
    for (int a = 0; a < comp_len; a++) {
        int u_idx = comp_nodes[a];
        double field = h[u_idx];
        for (int b = 0; b < comp_len; b++) {
            if (b != a) {
                int v_idx = comp_nodes[b];
                field += xl_qubo_decomp_sym_entry(
                             mat, n, half_scale, u_idx, v_idx) *
                         comp_spin[b];
            }
        }
        loc_field[a] = field;
    }
}

static inline void xl_qubo_decomp_polish_1flip(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const int *comp_nodes,
    int comp_len,
    double *comp_spin,
    double *loc_field,
    double *cur_energy) {
    double start_spin[XL_QUBO_DECOMP_MAX_N];
    double start_energy = xl_qubo_decomp_eval_comp_energy(
        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin);
    double energy = start_energy;
    memcpy(start_spin, comp_spin, (size_t)comp_len * sizeof(double));
    xl_qubo_decomp_rebuild_fields(
        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin, loc_field);

    int max_steps = 32 * comp_len;
    for (int step = 0; step < max_steps; step++) {
        double best_delta = -XL_QUBO_DECOMP_ACCEPT_EPS * (1.0 + fabs(energy));
        int best_local = -1;
        for (int a = 0; a < comp_len; a++) {
            double delta = -2.0 * comp_spin[a] * loc_field[a];
            if (delta < best_delta) {
                best_delta = delta;
                best_local = a;
            }
        }
        if (best_local < 0) {
            break;
        }
        double new_spin = -comp_spin[best_local];
        int u_idx = comp_nodes[best_local];
        comp_spin[best_local] = new_spin;
        energy += best_delta;
        double two_new = 2.0 * new_spin;
        for (int b = 0; b < comp_len; b++) {
            if (b != best_local) {
                int v_idx = comp_nodes[b];
                double j_val = xl_qubo_decomp_sym_entry(
                    mat, n, half_scale, u_idx, v_idx);
                loc_field[b] += two_new * j_val;
            }
        }
    }

    double final_energy = xl_qubo_decomp_eval_comp_energy(
        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin);
    if (final_energy < start_energy) {
        *cur_energy = final_energy;
    } else {
        memcpy(comp_spin, start_spin, (size_t)comp_len * sizeof(double));
        *cur_energy = start_energy;
    }
}

static inline void xl_qubo_decomp_warm_start_comp(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const int *comp_nodes,
    int comp_len,
    double *best_spin,
    double *best_energy) {
    double trial_spin[XL_QUBO_DECOMP_MAX_N];
    double loc_field[XL_QUBO_DECOMP_MAX_N];
    uint64_t rng_state = 0xD1B54A32D192ED03ULL;

    for (int a = 0; a < comp_len; a++) {
        best_spin[a] = 1.0;
    }
    double best_e = xl_qubo_decomp_eval_comp_energy(
        h, mat, n, half_scale, comp_nodes, comp_len, best_spin);

    for (int restart = 0; restart < XL_QUBO_DECOMP_LS_RESTARTS; restart++) {
        if (restart == 0) {
            for (int a = 0; a < comp_len; a++) {
                trial_spin[a] = 1.0;
            }
        } else if (restart == 1) {
            for (int a = 0; a < comp_len; a++) {
                trial_spin[a] = -1.0;
            }
        } else if (restart == 2) {
            for (int a = 0; a < comp_len; a++) {
                int u_idx = comp_nodes[a];
                trial_spin[a] = (h[u_idx] >= 0.0) ? -1.0 : 1.0;
            }
        } else {
            uint64_t bits = 0ULL;
            for (int a = 0; a < comp_len; a++) {
                if ((a & 63) == 0) {
                    bits = xl_qubo_splitmix64(&rng_state);
                }
                trial_spin[a] = ((bits >> (unsigned)(a & 63)) & 1ULL)
                                    ? -1.0
                                    : 1.0;
            }
        }

        double trial_e = 0.0;
        xl_qubo_decomp_polish_1flip(
            h, mat, n, half_scale, comp_nodes, comp_len,
            trial_spin, loc_field, &trial_e);

        if (trial_e < best_e) {
            best_e = trial_e;
            for (int a = 0; a < comp_len; a++) {
                best_spin[a] = trial_spin[a];
            }
        }
    }

    *best_energy = best_e;
}

static inline int xl_qubo_decomp_solve_large_comp(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    const int *comp_nodes,
    int comp_len,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    uint64_t mask_out[XL_QUBO_DECOMP_WORDS],
    uint64_t *total_nodes,
    uint64_t *total_pruned,
    int *sweeps_done) {
    int blk_lim = block_size;
    if (blk_lim < XL_QUBO_DECOMP_MIN_BLOCK) {
        blk_lim = XL_QUBO_DECOMP_MIN_BLOCK;
    }
    if (blk_lim > XL_QUBO_DECOMP_MAX_BLOCK) {
        blk_lim = XL_QUBO_DECOMP_MAX_BLOCK;
    }
    if (blk_lim > comp_len) {
        blk_lim = comp_len;
    }

    double comp_spin[XL_QUBO_DECOMP_MAX_N];
    double loc_field[XL_QUBO_DECOMP_MAX_N];
    double cur_energy = 0.0;
    xl_qubo_decomp_warm_start_comp(
        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin, &cur_energy);
    xl_qubo_decomp_rebuild_fields(
        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin, loc_field);

    uint64_t rng_state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)comp_len;
    int no_improve_sweeps = 0;
    int done = 0;
    int sweep_limit = (max_sweeps > 0) ? max_sweeps : 0;

    for (int sweep = 0; sweep < sweep_limit; sweep++) {
        uint8_t covered[XL_QUBO_DECOMP_MAX_N];
        memset(covered, 0, (size_t)comp_len);
        int covered_count = 0;
        int sweep_improved = 0;
        int blk_count = 0;

        while (covered_count < comp_len && blk_count < comp_len) {
            int seed_local = -1;
            if ((sweep & 1) == 0) {
                double best_viol = -DBL_MAX;
                int offset = (int)(xl_qubo_splitmix64(&rng_state) %
                                   (uint64_t)comp_len);
                for (int step = 0; step < comp_len; step++) {
                    int a = (offset + step) % comp_len;
                    if (covered[a]) {
                        continue;
                    }
                    double viol = comp_spin[a] * loc_field[a];
                    if (viol > best_viol) {
                        best_viol = viol;
                        seed_local = a;
                    }
                }
            } else {
                int start_idx = (blk_count * blk_lim + sweep * 5) % comp_len;
                for (int step = 0; step < comp_len; step++) {
                    int a = (start_idx + step) % comp_len;
                    if (!covered[a]) {
                        seed_local = a;
                        break;
                    }
                }
            }

            if (seed_local < 0) {
                break;
            }

            uint8_t in_block[XL_QUBO_DECOMP_MAX_N];
            double conn_score[XL_QUBO_DECOMP_MAX_N];
            int block_local[XL_QUBO_DECOMP_MAX_BLOCK];
            memset(in_block, 0, (size_t)comp_len);
            memset(conn_score, 0, (size_t)comp_len * sizeof(double));

            int blk_len = 0;
            block_local[blk_len++] = seed_local;
            in_block[seed_local] = 1u;
            int seed_global = comp_nodes[seed_local];
            for (int b = 0; b < comp_len; b++) {
                if (b != seed_local) {
                    int v_idx = comp_nodes[b];
                    conn_score[b] = fabs(xl_qubo_decomp_sym_entry(
                        mat, n, half_scale, seed_global, v_idx));
                }
            }

            while (blk_len < blk_lim) {
                int pick = -1;
                double pick_score = -1.0;
                double tie_phase = (double)(xl_qubo_splitmix64(&rng_state) &
                                            1023ULL) *
                                   1e-9;
                for (int b = 0; b < comp_len; b++) {
                    if (in_block[b]) {
                        continue;
                    }
                    double weight = covered[b] ? 0.65 : 1.5;
                    double viol = comp_spin[b] * loc_field[b];
                    double bonus = (viol > 0.0) ? (0.05 * viol) : 0.0;
                    double score = conn_score[b] * weight + bonus;
                    if (score > pick_score + tie_phase) {
                        pick_score = score;
                        pick = b;
                    }
                }
                if (pick < 0) {
                    break;
                }
                block_local[blk_len++] = pick;
                in_block[pick] = 1u;
                int pick_global = comp_nodes[pick];
                for (int b = 0; b < comp_len; b++) {
                    if (!in_block[b]) {
                        int v_idx = comp_nodes[b];
                        conn_score[b] += fabs(xl_qubo_decomp_sym_entry(
                            mat, n, half_scale, pick_global, v_idx));
                    }
                }
            }

            for (int a = 0; a < blk_len; a++) {
                int loc_idx = block_local[a];
                if (!covered[loc_idx]) {
                    covered[loc_idx] = 1u;
                    covered_count++;
                }
            }
            blk_count++;

            /* Exact conditional field:
             * h_sub[a] = h[u] + sum_{v in C \ block} J_sym(u, v) * spin[v]. */
            double h_sub[XL_QUBO_DECOMP_MAX_BLOCK];
            double j_sub[XL_QUBO_DECOMP_MAX_BLOCK * XL_QUBO_DECOMP_MAX_BLOCK];
            double cur_block_spin[XL_QUBO_DECOMP_MAX_BLOCK];
            for (int a = 0; a < blk_len; a++) {
                int loc_a = block_local[a];
                int u_idx = comp_nodes[loc_a];
                cur_block_spin[a] = comp_spin[loc_a];
                double hf = h[u_idx];
                for (int c_idx = 0; c_idx < comp_len; c_idx++) {
                    if (!in_block[c_idx]) {
                        int v_idx = comp_nodes[c_idx];
                        hf += xl_qubo_decomp_sym_entry(
                                  mat, n, half_scale, u_idx, v_idx) *
                              comp_spin[c_idx];
                    }
                }
                h_sub[a] = hf;
                for (int b = 0; b < blk_len; b++) {
                    if (a == b) {
                        j_sub[(size_t)a * (size_t)blk_len + (size_t)b] = 0.0;
                    } else {
                        int w_idx = comp_nodes[block_local[b]];
                        j_sub[(size_t)a * (size_t)blk_len + (size_t)b] =
                            xl_qubo_decomp_sym_entry(
                                mat, n, half_scale, u_idx, w_idx);
                    }
                }
            }

            double cur_block_e = 0.0;
            for (int a = 0; a < blk_len; a++) {
                cur_block_e += h_sub[a] * cur_block_spin[a];
            }
            for (int a = 0; a < blk_len; a++) {
                for (int b = a + 1; b < blk_len; b++) {
                    cur_block_e +=
                        j_sub[(size_t)a * (size_t)blk_len + (size_t)b] *
                        (cur_block_spin[a] * cur_block_spin[b]);
                }
            }

            xl_qubo_result_t sub_res;
            int rc = xl_qubo_solve_ising(
                h_sub, j_sub, blk_len, max_nodes_per_block, &sub_res);
            if (rc != XL_QUBO_OK) {
                return rc;
            }
            *total_nodes += sub_res.nodes_visited;
            *total_pruned += sub_res.states_pruned;

            if (sub_res.best_energy <
                cur_block_e - XL_QUBO_DECOMP_ACCEPT_EPS) {
                double saved_spin[XL_QUBO_DECOMP_MAX_BLOCK];
                int changed = 0;
                for (int a = 0; a < blk_len; a++) {
                    int loc_a = block_local[a];
                    double new_z =
                        ((sub_res.best_mask >> (unsigned)a) & 1ULL) ? -1.0
                                                                    : 1.0;
                    saved_spin[a] = comp_spin[loc_a];
                    if (new_z != comp_spin[loc_a]) {
                        comp_spin[loc_a] = new_z;
                        changed = 1;
                    }
                }
                if (changed) {
                    double cand_e = xl_qubo_decomp_eval_comp_energy(
                        h, mat, n, half_scale, comp_nodes, comp_len, comp_spin);
                    if (cand_e < cur_energy - XL_QUBO_DECOMP_ACCEPT_EPS) {
                        cur_energy = cand_e;
                        sweep_improved = 1;
                        xl_qubo_decomp_rebuild_fields(
                            h, mat, n, half_scale, comp_nodes, comp_len,
                            comp_spin, loc_field);
                    } else {
                        for (int a = 0; a < blk_len; a++) {
                            comp_spin[block_local[a]] = saved_spin[a];
                        }
                    }
                }
            }
        }

        if (sweep_improved) {
            double pre_polish_e = cur_energy;
            xl_qubo_decomp_polish_1flip(
                h, mat, n, half_scale, comp_nodes, comp_len,
                comp_spin, loc_field, &cur_energy);
            if (cur_energy > pre_polish_e) {
                cur_energy = pre_polish_e;
            }
            xl_qubo_decomp_rebuild_fields(
                h, mat, n, half_scale, comp_nodes, comp_len,
                comp_spin, loc_field);
            no_improve_sweeps = 0;
        } else {
            no_improve_sweeps++;
        }
        done++;
        if (no_improve_sweeps >= 2) {
            break;
        }
    }

    for (int a = 0; a < comp_len; a++) {
        int bit = (comp_spin[a] < 0.0) ? 1 : 0;
        xl_qubo_decomp_set_bit(mask_out, comp_nodes[a], bit);
    }
    *sweeps_done = done;
    return XL_QUBO_DECOMP_OK;
}

static inline int xl_qubo_decomp_solve_ising_impl(
    const double *h,
    const double *mat,
    int n,
    double half_scale,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    double edge_tol,
    xl_qubo_decomp_result_t *out) {
    if (!h || !mat || !out || n <= 0 || n > XL_QUBO_DECOMP_MAX_N) {
        return XL_QUBO_DECOMP_EINVAL;
    }
    if (!isfinite(edge_tol) || edge_tol < 0.0) {
        return XL_QUBO_DECOMP_EINVAL;
    }

    for (int i = 0; i < n; i++) {
        if (!isfinite(h[i])) {
            return XL_QUBO_DECOMP_EINVAL;
        }
        for (int j = 0; j < n; j++) {
            if (!isfinite(mat[(size_t)i * (size_t)n + (size_t)j])) {
                return XL_QUBO_DECOMP_EINVAL;
            }
        }
    }

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double sym = xl_qubo_decomp_sym_entry(mat, n, half_scale, i, j);
            if (!isfinite(sym)) {
                return XL_QUBO_DECOMP_EINVAL;
            }
        }
    }

    memset(out, 0, sizeof(*out));
    uint8_t visited[XL_QUBO_DECOMP_MAX_N];
    int comp_id[XL_QUBO_DECOMP_MAX_N];
    int queue[XL_QUBO_DECOMP_MAX_N];
    int comp_nodes[XL_QUBO_DECOMP_MAX_N];
    memset(visited, 0, (size_t)n);
    for (int i = 0; i < n; i++) {
        comp_id[i] = -1;
    }

    int all_certified = 1;
    int num_components = 0;
    int max_comp_size = 0;
    int max_lns_sweeps = 0;

    for (int root = 0; root < n; root++) {
        if (visited[root]) {
            continue;
        }

        int q_head = 0;
        int q_tail = 0;
        int comp_len = 0;
        visited[root] = 1u;
        comp_id[root] = num_components;
        queue[q_tail++] = root;

        while (q_head < q_tail) {
            int u_idx = queue[q_head++];
            comp_nodes[comp_len++] = u_idx;
            for (int v_idx = 0; v_idx < n; v_idx++) {
                if (visited[v_idx] || v_idx == u_idx) {
                    continue;
                }
                double sym = xl_qubo_decomp_sym_entry(
                    mat, n, half_scale, u_idx, v_idx);
                if (fabs(sym) > edge_tol) {
                    visited[v_idx] = 1u;
                    comp_id[v_idx] = num_components;
                    queue[q_tail++] = v_idx;
                }
            }
        }

        num_components++;
        if (comp_len > max_comp_size) {
            max_comp_size = comp_len;
        }

        if (comp_len <= XL_QUBO_MAX_NQ) {
            double h_sub[XL_QUBO_MAX_NQ];
            double j_sub[XL_QUBO_MAX_NQ * XL_QUBO_MAX_NQ];
            for (int a = 0; a < comp_len; a++) {
                int u_idx = comp_nodes[a];
                h_sub[a] = h[u_idx];
                for (int b = 0; b < comp_len; b++) {
                    if (a == b) {
                        j_sub[(size_t)a * (size_t)comp_len + (size_t)b] = 0.0;
                    } else {
                        int v_idx = comp_nodes[b];
                        j_sub[(size_t)a * (size_t)comp_len + (size_t)b] =
                            xl_qubo_decomp_sym_entry(
                                mat, n, half_scale, u_idx, v_idx);
                    }
                }
            }

            xl_qubo_result_t sub_res;
            int rc = xl_qubo_solve_ising(
                h_sub, j_sub, comp_len, max_nodes_per_block, &sub_res);
            if (rc != XL_QUBO_OK) {
                return rc;
            }
            for (int a = 0; a < comp_len; a++) {
                int bit = (int)((sub_res.best_mask >> (unsigned)a) & 1ULL);
                xl_qubo_decomp_set_bit(out->best_mask, comp_nodes[a], bit);
            }
            out->total_nodes_visited += sub_res.nodes_visited;
            out->total_states_pruned += sub_res.states_pruned;
            all_certified &= (sub_res.certified ? 1 : 0);
        } else {
            all_certified = 0;
            int comp_sweeps = 0;
            int rc = xl_qubo_decomp_solve_large_comp(
                h, mat, n, half_scale, comp_nodes, comp_len,
                block_size, max_sweeps, max_nodes_per_block,
                out->best_mask, &out->total_nodes_visited,
                &out->total_states_pruned, &comp_sweeps);
            if (rc != XL_QUBO_DECOMP_OK) {
                return rc;
            }
            if (comp_sweeps > max_lns_sweeps) {
                max_lns_sweeps = comp_sweeps;
            }
        }
    }

    if (edge_tol > 0.0 && all_certified) {
        for (int i = 0; i < n && all_certified; i++) {
            for (int j = i + 1; j < n; j++) {
                if (comp_id[i] != comp_id[j]) {
                    double sym = xl_qubo_decomp_sym_entry(
                        mat, n, half_scale, i, j);
                    if (fabs(sym) > 0.0) {
                        all_certified = 0;
                        break;
                    }
                }
            }
        }
    }

    double full_energy = xl_qubo_decomp_eval_energy_scaled(
        h, mat, n, half_scale, out->best_mask);
    if (!isfinite(full_energy)) {
        return XL_QUBO_DECOMP_EINVAL;
    }

    out->best_energy = full_energy;
    out->best_qubo = 0.0;
    out->num_components = num_components;
    out->max_component_size = max_comp_size;
    out->lns_sweeps_done = max_lns_sweeps;
    out->certified = all_certified ? 1 : 0;
    return XL_QUBO_DECOMP_OK;
}

static inline int xl_qubo_decomp_solve_ising_tol(
    const double *h,
    const double *j_mat,
    int n,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    double edge_tol,
    xl_qubo_decomp_result_t *out) {
    return xl_qubo_decomp_solve_ising_impl(
        h, j_mat, n, 0.5, block_size, max_sweeps, max_nodes_per_block,
        edge_tol, out);
}

static inline int xl_qubo_decomp_solve_ising(
    const double *h,
    const double *j_mat,
    int n,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    xl_qubo_decomp_result_t *out) {
    return xl_qubo_decomp_solve_ising_impl(
        h, j_mat, n, 0.5, block_size, max_sweeps, max_nodes_per_block,
        XL_QUBO_DECOMP_EDGE_EPS, out);
}

/* Exact QUBO-to-Ising reduction matching xl_qubo_bnb.h verbatim:
 *   x_i = (1 - z_i) / 2  (bit=0 => x=0, z=+1; bit=1 => x=1, z=-1)
 *   J_ij = 0.25 * Q_ij + 0.25 * Q_ji  (i != j)
 *   h_i  = -0.5 * Q_ii - sum_{j != i} J_ij
 * Minimizes x^T Q x = sum_i Q_ii x_i + sum_{i<j} (Q_ij + Q_ji) x_i x_j. */
static inline int xl_qubo_decomp_solve_qubo_tol(
    const double *q_mat,
    int n,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    double edge_tol,
    xl_qubo_decomp_result_t *out) {
    if (!q_mat || !out || n <= 0 || n > XL_QUBO_DECOMP_MAX_N) {
        return XL_QUBO_DECOMP_EINVAL;
    }
    if (!isfinite(edge_tol) || edge_tol < 0.0) {
        return XL_QUBO_DECOMP_EINVAL;
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (!isfinite(q_mat[(size_t)i * (size_t)n + (size_t)j])) {
                return XL_QUBO_DECOMP_EINVAL;
            }
        }
    }

    double h_vec[XL_QUBO_DECOMP_MAX_N];
    for (int i = 0; i < n; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            double j_val = xl_qubo_decomp_sym_entry(q_mat, n, 0.25, i, j);
            if (!isfinite(j_val)) {
                return XL_QUBO_DECOMP_EINVAL;
            }
            row_sum += j_val;
        }
        double q_ii = q_mat[(size_t)i * (size_t)n + (size_t)i];
        h_vec[i] = -0.5 * q_ii - row_sum;
        if (!isfinite(h_vec[i])) {
            return XL_QUBO_DECOMP_EINVAL;
        }
    }

    int rc = xl_qubo_decomp_solve_ising_impl(
        h_vec, q_mat, n, 0.25, block_size, max_sweeps,
        max_nodes_per_block, edge_tol, out);
    if (rc != XL_QUBO_DECOMP_OK) {
        return rc;
    }

    double qubo_val = 0.0;
    for (int i = 0; i < n; i++) {
        if (xl_qubo_decomp_get_bit(out->best_mask, i)) {
            qubo_val += q_mat[(size_t)i * (size_t)n + (size_t)i];
            for (int j = i + 1; j < n; j++) {
                if (xl_qubo_decomp_get_bit(out->best_mask, j)) {
                    qubo_val += q_mat[(size_t)i * (size_t)n + (size_t)j] +
                                q_mat[(size_t)j * (size_t)n + (size_t)i];
                }
            }
        }
    }
    if (!isfinite(qubo_val)) {
        return XL_QUBO_DECOMP_EINVAL;
    }
    out->best_qubo = qubo_val;
    return XL_QUBO_DECOMP_OK;
}

static inline int xl_qubo_decomp_solve_qubo(
    const double *q_mat,
    int n,
    int block_size,
    int max_sweeps,
    uint64_t max_nodes_per_block,
    xl_qubo_decomp_result_t *out) {
    return xl_qubo_decomp_solve_qubo_tol(
        q_mat, n, block_size, max_sweeps, max_nodes_per_block,
        XL_QUBO_DECOMP_EDGE_EPS, out);
}

#ifdef __cplusplus
}
#endif

#endif /* XL_QUBO_DECOMP_H */
