// SPDX-License-Identifier: MIT
#ifndef XL_QUBO_BNB_H
#define XL_QUBO_BNB_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_QUBO_MAX_NQ 32
#define XL_QUBO_LEAF_REM 4
#define XL_QUBO_OK 0
#define XL_QUBO_EINVAL -1

typedef struct {
    int nq;
    int order[XL_QUBO_MAX_NQ];
    double ho[XL_QUBO_MAX_NQ];
    double Jo[XL_QUBO_MAX_NQ][XL_QUBO_MAX_NQ];
    double rem_pair_abs[XL_QUBO_MAX_NQ + 1];
    double f_stack[XL_QUBO_MAX_NQ][XL_QUBO_MAX_NQ];
    double gamma;
    uint64_t max_nodes;
    uint64_t nodes_visited;
    uint64_t states_pruned;
    int budget_hit;
    double best_score;
    uint64_t best_perm;
} xl_qubo_ctx_t;

typedef struct {
    uint64_t best_mask;
    double best_energy;
    double best_qubo;
    uint64_t nodes_visited;
    uint64_t states_pruned;
    int certified;
} xl_qubo_result_t;

static inline uint64_t xl_qubo_splitmix64(uint64_t *state) {
    uint64_t val = (*state += 0x9E3779B97F4A7C15ULL);
    val = (val ^ (val >> 30)) * 0xBF58476D1CE4E5B9ULL;
    val = (val ^ (val >> 27)) * 0x94D049BB133111EBULL;
    return val ^ (val >> 31);
}

static inline double xl_qubo_eval_perm_score(const xl_qubo_ctx_t *ctx,
                                             uint64_t perm_mask) {
    double spin[XL_QUBO_MAX_NQ];
    double score = 0.0;
    for (int i = 0; i < ctx->nq; i++) {
        spin[i] = ((perm_mask >> (unsigned)i) & 1ULL) ? -1.0 : 1.0;
        score -= ctx->ho[i] * spin[i];
    }
    for (int i = 0; i < ctx->nq; i++) {
        for (int j = i + 1; j < ctx->nq; j++) {
            score -= ctx->Jo[i][j] * (spin[i] * spin[j]);
        }
    }
    return score;
}

static inline double xl_qubo_eval_orig_energy(
    const double *h,
    const double *j_sym_flat,
    int nq,
    uint64_t orig_mask) {
    double spin[XL_QUBO_MAX_NQ];
    double energy = 0.0;
    for (int i = 0; i < nq; i++) {
        spin[i] = ((orig_mask >> (unsigned)i) & 1ULL) ? -1.0 : 1.0;
        energy += h[i] * spin[i];
    }
    for (int i = 0; i < nq; i++) {
        for (int j = i + 1; j < nq; j++) {
            energy += j_sym_flat[(size_t)i * XL_QUBO_MAX_NQ + (size_t)j] *
                      (spin[i] * spin[j]);
        }
    }
    return energy;
}

static inline uint64_t xl_qubo_perm_to_orig(const int *order, int nq,
                                            uint64_t perm_mask) {
    uint64_t orig = 0ULL;
    for (int d = 0; d < nq; d++) {
        if ((perm_mask >> (unsigned)d) & 1ULL) {
            orig |= (1ULL << (unsigned)order[d]);
        }
    }
    return orig;
}

static inline void xl_qubo_warm_start(xl_qubo_ctx_t *ctx) {
    uint64_t rng_state = 0xD1B54A32D192ED03ULL;
    uint64_t mask_all = (ctx->nq >= 64) ? ~0ULL : ((1ULL << (unsigned)ctx->nq) - 1ULL);

    ctx->best_perm = 0ULL;
    ctx->best_score = xl_qubo_eval_perm_score(ctx, 0ULL);

    for (int r = 0; r < 16; r++) {
        uint64_t mask;
        if (r == 0) {
            mask = 0ULL;
        } else if (r == 1) {
            mask = mask_all;
        } else {
            mask = xl_qubo_splitmix64(&rng_state) & mask_all;
        }

        double cur_score = xl_qubo_eval_perm_score(ctx, mask);
        int max_steps = 64 * ctx->nq;
        for (int step = 0; step < max_steps; step++) {
            double spin[XL_QUBO_MAX_NQ];
            for (int i = 0; i < ctx->nq; i++) {
                spin[i] = ((mask >> (unsigned)i) & 1ULL) ? -1.0 : 1.0;
            }

            double best_delta = 1e-15 * (1.0 + fabs(cur_score));
            int best_i = -1;
            for (int i = 0; i < ctx->nq; i++) {
                double field = -ctx->ho[i];
                for (int j = 0; j < ctx->nq; j++) {
                    if (j != i) {
                        field -= ctx->Jo[i][j] * spin[j];
                    }
                }
                double delta = -2.0 * spin[i] * field;
                if (delta > best_delta) {
                    best_delta = delta;
                    best_i = i;
                }
            }

            if (best_i < 0) {
                break;
            }
            mask ^= (1ULL << (unsigned)best_i);
            cur_score += best_delta;
        }

        double exact_cur = xl_qubo_eval_perm_score(ctx, mask);
        if (exact_cur > ctx->best_score) {
            ctx->best_score = exact_cur;
            ctx->best_perm = mask;
        }
    }
}

/* Exact DFS Branch-and-Bound in O(NQ^2) preallocated context memory.
 * Invariant at depth d:
 *   score(z) = c + sum_{j>=d} f[j] * z_j - sum_{d<=a<b<nq} Jo[a][b] * z_a * z_b
 * where f = ctx->f_stack[d]. */
static inline void xl_qubo_dfs(xl_qubo_ctx_t *ctx, int d, double c,
                               uint64_t prefix) {
    if (ctx->max_nodes > 0 && ctx->nodes_visited >= ctx->max_nodes) {
        ctx->budget_hit = 1;
        return;
    }
    ctx->nodes_visited++;

    int nq = ctx->nq;
    int rem = nq - d;
    const double *f = ctx->f_stack[d];

    if (rem <= XL_QUBO_LEAF_REM) {
        uint32_t n_comp = 1u << (unsigned)rem;
        for (uint32_t m = 0; m < n_comp; m++) {
            double z_rem[XL_QUBO_LEAF_REM];
            double s = c;
            for (int a = 0; a < rem; a++) {
                z_rem[a] = ((m >> (unsigned)a) & 1u) ? -1.0 : 1.0;
                s += f[d + a] * z_rem[a];
            }
            for (int a = 0; a < rem; a++) {
                for (int b = a + 1; b < rem; b++) {
                    s -= ctx->Jo[d + a][d + b] * (z_rem[a] * z_rem[b]);
                }
            }
            if (s > ctx->best_score) {
                ctx->best_score = s;
                ctx->best_perm = prefix | ((uint64_t)m << (unsigned)d);
            }
        }
        return;
    }

    double lin = 0.0;
    for (int j = d; j < nq; j++) {
        lin += fabs(f[j]);
    }
    double ub = c + lin + ctx->rem_pair_abs[d] + ctx->gamma;
    if (ub < ctx->best_score) {
        if (rem < 64) {
            ctx->states_pruned += (1ULL << (unsigned)rem);
        }
        return;
    }

    /* Explore sign aligned with current effective field f[d] first. */
    int first_bit = (f[d] >= 0.0) ? 0 : 1; /* bit 0 => z=+1, bit 1 => z=-1 */
    double *f_next = ctx->f_stack[d + 1];
    for (int k = 0; k < 2; k++) {
        if (ctx->budget_hit) {
            return;
        }
        int bit = first_bit ^ k;
        double zd = bit ? -1.0 : 1.0;
        double c_child = c + f[d] * zd;
        uint64_t p_child = bit ? (prefix | (1ULL << (unsigned)d)) : prefix;
        for (int j = d + 1; j < nq; j++) {
            f_next[j] = f[j] - ctx->Jo[d][j] * zd;
        }
        xl_qubo_dfs(ctx, d + 1, c_child, p_child);
    }
}

/* Sign convention:
 *   z_i = 1 - 2 * x_i  (bit=0 => z=+1, bit=1 => z=-1)
 *   E(z) = sum_i h_i * z_i + sum_{i<j} J_ij * z_i * z_j
 * Solver maximizes score(z) = -E(z). */
static inline int xl_qubo_solve_ising(const double *h, const double *J_flat,
                                      int nq, uint64_t max_nodes,
                                      xl_qubo_result_t *out) {
    if (!h || !J_flat || !out || nq < 1 || nq > XL_QUBO_MAX_NQ) {
        return XL_QUBO_EINVAL;
    }

    for (int i = 0; i < nq; i++) {
        if (!isfinite(h[i])) {
            return XL_QUBO_EINVAL;
        }
        for (int j = 0; j < nq; j++) {
            if (!isfinite(J_flat[(size_t)i * (size_t)nq + (size_t)j])) {
                return XL_QUBO_EINVAL;
            }
        }
    }

    double J_sym[XL_QUBO_MAX_NQ][XL_QUBO_MAX_NQ];
    for (int i = 0; i < nq; i++) {
        J_sym[i][i] = 0.0;
        for (int j = i + 1; j < nq; j++) {
            double j_ij = J_flat[(size_t)i * (size_t)nq + (size_t)j];
            double j_ji = J_flat[(size_t)j * (size_t)nq + (size_t)i];
            double sym = 0.5 * j_ij + 0.5 * j_ji;
            if (!isfinite(sym)) {
                return XL_QUBO_EINVAL;
            }
            J_sym[i][j] = sym;
            J_sym[j][i] = sym;
        }
    }

    xl_qubo_ctx_t ctx;
    ctx.nq = nq;
    ctx.max_nodes = max_nodes;
    ctx.nodes_visited = 0ULL;
    ctx.states_pruned = 0ULL;
    ctx.budget_hit = 0;
    ctx.best_score = -DBL_MAX;
    ctx.best_perm = 0ULL;

    double weight[XL_QUBO_MAX_NQ];
    for (int i = 0; i < nq; i++) {
        ctx.order[i] = i;
        double w = fabs(h[i]);
        for (int j = 0; j < nq; j++) {
            if (j != i) {
                w += fabs(J_sym[i][j]);
            }
        }
        if (!isfinite(w)) {
            return XL_QUBO_EINVAL;
        }
        weight[i] = w;
    }

    /* Sort spins descending by |h_i| + sum_{j!=i} |J_sym[i][j]|. */
    for (int i = 0; i < nq; i++) {
        int best = i;
        for (int j = i + 1; j < nq; j++) {
            if (weight[ctx.order[j]] > weight[ctx.order[best]]) {
                best = j;
            }
        }
        int tmp = ctx.order[i];
        ctx.order[i] = ctx.order[best];
        ctx.order[best] = tmp;
    }

    double abs_sum = 0.0;
    for (int a = 0; a < nq; a++) {
        ctx.ho[a] = h[ctx.order[a]];
        abs_sum += fabs(ctx.ho[a]);
        for (int b = 0; b < nq; b++) {
            ctx.Jo[a][b] = J_sym[ctx.order[a]][ctx.order[b]];
            if (b > a) {
                abs_sum += fabs(ctx.Jo[a][b]);
            }
        }
    }
    if (!isfinite(abs_sum) || !isfinite(abs_sum * 8.0)) {
        return XL_QUBO_EINVAL;
    }

    ctx.rem_pair_abs[nq] = 0.0;
    for (int d = nq - 1; d >= 0; d--) {
        double s = ctx.rem_pair_abs[d + 1];
        for (int j = d + 1; j < nq; j++) {
            s += fabs(ctx.Jo[d][j]);
        }
        ctx.rem_pair_abs[d] = s;
    }

    /* Outward FP64 rounding guard strictly dominating Higham's error bound
     * for nq <= 32 (max terms = 32 + 496 = 528; 256 * DBL_EPSILON * (1 + nq)
     * gives ~1.88e-12 relative margin at nq=32 vs ~2.98e-13 worst-case). */
    double gamma_fac = 256.0 * DBL_EPSILON * (1.0 + (double)nq);
    if (gamma_fac > 0.25) {
        gamma_fac = 0.25;
    }
    ctx.gamma = gamma_fac * abs_sum;
    if (!isfinite(ctx.gamma)) {
        return XL_QUBO_EINVAL;
    }

    xl_qubo_warm_start(&ctx);

    for (int j = 0; j < nq; j++) {
        ctx.f_stack[0][j] = -ctx.ho[j];
    }
    xl_qubo_dfs(&ctx, 0, 0.0, 0ULL);

    uint64_t best_orig = xl_qubo_perm_to_orig(ctx.order, nq, ctx.best_perm);
    out->best_mask = best_orig;
    out->best_energy = xl_qubo_eval_orig_energy(h, &J_sym[0][0], nq, best_orig);
    out->best_qubo = 0.0;
    out->nodes_visited = ctx.nodes_visited;
    out->states_pruned = ctx.states_pruned;
    out->certified = ctx.budget_hit ? 0 : 1;
    return XL_QUBO_OK;
}

/* Minimizes x^T Q x = sum_i Q_ii * x_i + sum_{i<j} (Q_ij + Q_ji) * x_i * x_j
 * over x_i in {0, 1}. */
static inline int xl_qubo_solve_qubo(const double *q_flat, int nq,
                                     uint64_t max_nodes,
                                     xl_qubo_result_t *out) {
    if (!q_flat || !out || nq < 1 || nq > XL_QUBO_MAX_NQ) {
        return XL_QUBO_EINVAL;
    }

    for (int i = 0; i < nq; i++) {
        for (int j = 0; j < nq; j++) {
            if (!isfinite(q_flat[(size_t)i * (size_t)nq + (size_t)j])) {
                return XL_QUBO_EINVAL;
            }
        }
    }

    double h_vec[XL_QUBO_MAX_NQ];
    double j_flat[XL_QUBO_MAX_NQ * XL_QUBO_MAX_NQ];
    for (int i = 0; i < nq; i++) {
        j_flat[(size_t)i * (size_t)nq + (size_t)i] = 0.0;
        double row_sum = 0.0;
        for (int j = 0; j < nq; j++) {
            if (j == i) {
                continue;
            }
            double q_ij = q_flat[(size_t)i * (size_t)nq + (size_t)j];
            double q_ji = q_flat[(size_t)j * (size_t)nq + (size_t)i];
            double j_val = 0.25 * q_ij + 0.25 * q_ji;
            if (!isfinite(j_val)) {
                return XL_QUBO_EINVAL;
            }
            j_flat[(size_t)i * (size_t)nq + (size_t)j] = j_val;
            row_sum += j_val;
        }
        double q_ii = q_flat[(size_t)i * (size_t)nq + (size_t)i];
        h_vec[i] = -0.5 * q_ii - row_sum;
        if (!isfinite(h_vec[i])) {
            return XL_QUBO_EINVAL;
        }
    }

    int rc = xl_qubo_solve_ising(h_vec, j_flat, nq, max_nodes, out);
    if (rc != XL_QUBO_OK) {
        return rc;
    }

    /* Direct evaluation of x^T Q x for exact FP64 objective value. */
    double qubo_val = 0.0;
    for (int i = 0; i < nq; i++) {
        if ((out->best_mask >> (unsigned)i) & 1ULL) {
            qubo_val += q_flat[(size_t)i * (size_t)nq + (size_t)i];
            for (int j = i + 1; j < nq; j++) {
                if ((out->best_mask >> (unsigned)j) & 1ULL) {
                    qubo_val += q_flat[(size_t)i * (size_t)nq + (size_t)j] +
                                q_flat[(size_t)j * (size_t)nq + (size_t)i];
                }
            }
        }
    }
    out->best_qubo = qubo_val;
    return XL_QUBO_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_QUBO_BNB_H */
