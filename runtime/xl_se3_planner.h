// SPDX-License-Identifier: MIT
/*
 * runtime/xl_se3_planner.h — Certified Hybrid SE(3) Lie Transport &
 *                            Contact-Schedule QUBO Planner (ISO C99)
 *
 * Clean-room standalone header combining:
 *   - Exact FP64 SE(3) exp/log/compose/inverse/geodesic primitives (adapted
 *     from MIT Lie group math in bahira/Vaektor, safe near theta -> 0 and
 *     theta -> pi via Taylor expansion + Shepperd quaternion extraction)
 *   - Certified global-optimum discrete contact scheduling compiled to QUBO
 *     and solved via xl_qubo_solve_ising (runtime/xl_qubo_bnb.h)
 *   - Norm-preserving coupled latent transport via xl_block_so3_step_f64
 *     (runtime/xl_lie_so3.h)
 *
 * Zero heap allocation, zero globals, zero VLAs, macro-hygiene safe
 * (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1), strict ISO C99.
 */

#ifndef XL_SE3_PLANNER_H
#define XL_SE3_PLANNER_H

#include "xl_lie_so3.h"
#include "xl_qubo_bnb.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_SE3_MAX_HORIZON 24
#define XL_SE3_MAX_LATENT 64
#define XL_SE3_OK 0
#define XL_SE3_EINVAL -1
#define XL_SE3_MAX_OMEGA_NORM 1e6

typedef struct {
    double rot[9];   /* row-major 3x3 rotation matrix in SO(3) */
    double trans[3]; /* translation vector in R^3 */
} xl_se3_pose_t;

typedef struct {
    double omega[3]; /* angular velocity / axis-angle vector in so(3) */
    double vel[3];   /* linear velocity / screw translation part in R^3 */
} xl_se3_twist_t;

typedef struct {
    int horizon;                                /* 1..XL_SE3_MAX_HORIZON (24) */
    int latent_dim;                             /* 0..XL_SE3_MAX_LATENT (64) */
    xl_se3_pose_t start_pose;
    xl_se3_pose_t goal_pose;
    double latent_init[XL_SE3_MAX_LATENT];
    xl_se3_twist_t xi_on[XL_SE3_MAX_HORIZON];
    xl_se3_twist_t xi_off[XL_SE3_MAX_HORIZON];
    double step_lin_cost[XL_SE3_MAX_HORIZON];   /* linear cost for x_t = 1 */
    const double *j_mode_flat;                  /* optional HxH coupling matrix */
    double switch_penalty;                      /* penalty for x_t != x_{t-1} */
    double duty_weight;                         /* weight on (sum x_t - m_target)^2 */
    double m_target;                            /* target active contact count */
    uint64_t max_nodes;                         /* 0 = unlimited exact B&B */
} xl_se3_plan_cfg_t;

typedef struct {
    uint64_t best_mask;                         /* bit t=1 => xi_on[t], 0 => xi_off[t] */
    double best_qubo;                           /* exact x^T Q x at best_mask */
    double best_obj;                            /* exact total obj incl. const_offset */
    double const_offset;                        /* duty_weight * m_target^2 */
    double best_ising_energy;                   /* exact Ising energy from B&B */
    xl_se3_pose_t poses[XL_SE3_MAX_HORIZON + 1];
    double latent_final[XL_SE3_MAX_LATENT];
    double max_ortho_err;                       /* max_t ||R_t^T R_t - I||_F */
    double latent_norm_drift;                   /* | ||h_H||_2 - ||h_0||_2 | */
    double goal_geodesic;                       /* ||log(T_H^{-1} T_goal)||_2 */
    uint64_t nodes_visited;
    uint64_t states_pruned;
    int certified;
    double q_mat[XL_SE3_MAX_HORIZON * XL_SE3_MAX_HORIZON];
} xl_se3_plan_result_t;

static inline void xl_se3_cross3(const double lhs[3], const double rhs[3],
                                 double out[3]) {
    out[0] = lhs[1] * rhs[2] - lhs[2] * rhs[1];
    out[1] = lhs[2] * rhs[0] - lhs[0] * rhs[2];
    out[2] = lhs[0] * rhs[1] - lhs[1] * rhs[0];
}

static inline int xl_se3_all_finite(const double *buf, size_t count) {
    size_t idx;
    for (idx = 0u; idx < count; ++idx) {
        if (!isfinite(buf[idx])) {
            return 0;
        }
    }
    return 1;
}

static inline double xl_se3_vec_norm(const double *buf, size_t count) {
    double acc = 0.0;
    size_t idx;
    for (idx = 0u; idx < count; ++idx) {
        acc += buf[idx] * buf[idx];
    }
    return sqrt(acc);
}

static inline void xl_se3_identity(xl_se3_pose_t *out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->rot[0] = 1.0;
    out->rot[4] = 1.0;
    out->rot[8] = 1.0;
}

static inline double xl_se3_det3(const double rot[9]) {
    return rot[0] * (rot[4] * rot[8] - rot[5] * rot[7]) -
           rot[1] * (rot[3] * rot[8] - rot[5] * rot[6]) +
           rot[2] * (rot[3] * rot[7] - rot[4] * rot[6]);
}

/*
 * Exact FP64 SE(3) exponential map: exp([omega, vel]^).
 * Rejects ||omega|| > XL_SE3_MAX_OMEGA_NORM (1e6) to prevent catastrophic angle
 * precision loss in Rodrigues/trig evaluation. Uses 5-term even Taylor expansions
 * for theta < 0.1 (truncation < 2e-20), unit axis u = omega / theta for
 * theta >= 0.1, and cancellation-free diagonal sq_val = -(a_j^2 + a_k^2).
 */
static inline int xl_se3_exp(const xl_se3_twist_t *xi, xl_se3_pose_t *out) {
    double wx, wy, wz, vx, vy, vz;
    double th, th2;
    double axis[3];
    double coef_a, coef_b, coef_c;
    double skew[9];
    double cross1[3], cross2[3];
    double vel_in[3];
    xl_se3_pose_t tmp;
    int row, col;

    if (!xi || !out) {
        return XL_SE3_EINVAL;
    }
    if (!xl_se3_all_finite(xi->omega, 3u) || !xl_se3_all_finite(xi->vel, 3u)) {
        return XL_SE3_EINVAL;
    }

    wx = xi->omega[0];
    wy = xi->omega[1];
    wz = xi->omega[2];
    vx = xi->vel[0];
    vy = xi->vel[1];
    vz = xi->vel[2];
    vel_in[0] = vx;
    vel_in[1] = vy;
    vel_in[2] = vz;

    th = hypot(hypot(wx, wy), wz);
    if (!isfinite(th) || th > XL_SE3_MAX_OMEGA_NORM) {
        return XL_SE3_EINVAL;
    }
    th2 = th * th;

    if (th < 0.1) {
        double th4 = th2 * th2;
        double th6 = th4 * th2;
        double th8 = th4 * th4;
        axis[0] = wx;
        axis[1] = wy;
        axis[2] = wz;
        coef_a = 1.0 - th2 / 6.0 + th4 / 120.0 - th6 / 5040.0 +
                 th8 / 362880.0;
        coef_b = 0.5 - th2 / 24.0 + th4 / 720.0 - th6 / 40320.0 +
                 th8 / 3628800.0;
        coef_c = (1.0 / 6.0) - th2 / 120.0 + th4 / 5040.0 - th6 / 362880.0 +
                 th8 / 39916800.0;
    } else {
        double half = 0.5 * th;
        double sh = sin(half);
        double sn = sin(th);
        double inv_th = 1.0 / th;
        axis[0] = wx * inv_th;
        axis[1] = wy * inv_th;
        axis[2] = wz * inv_th;
        coef_a = sn;
        coef_b = 2.0 * sh * sh;
        coef_c = 1.0 - sn * inv_th;
    }

    skew[0] = 0.0;
    skew[1] = -axis[2];
    skew[2] = axis[1];
    skew[3] = axis[2];
    skew[4] = 0.0;
    skew[5] = -axis[0];
    skew[6] = -axis[1];
    skew[7] = axis[0];
    skew[8] = 0.0;

    for (row = 0; row < 3; ++row) {
        for (col = 0; col < 3; ++col) {
            int idx = row * 3 + col;
            double delta = (row == col) ? 1.0 : 0.0;
            double sq_val;
            if (row == col) {
                int j1 = (row + 1) % 3;
                int j2 = (row + 2) % 3;
                sq_val = -(axis[j1] * axis[j1] + axis[j2] * axis[j2]);
            } else {
                sq_val = axis[row] * axis[col];
            }
            tmp.rot[idx] = delta + coef_a * skew[idx] + coef_b * sq_val;
        }
    }

    xl_se3_cross3(axis, vel_in, cross1);
    xl_se3_cross3(axis, cross1, cross2);
    if (th < 0.1) {
        tmp.trans[0] = vx + coef_b * cross1[0] + coef_c * cross2[0];
        tmp.trans[1] = vy + coef_b * cross1[1] + coef_c * cross2[1];
        tmp.trans[2] = vz + coef_b * cross1[2] + coef_c * cross2[2];
    } else {
        double v_coef_b = coef_b / th;
        tmp.trans[0] = vx + v_coef_b * cross1[0] + coef_c * cross2[0];
        tmp.trans[1] = vy + v_coef_b * cross1[1] + coef_c * cross2[1];
        tmp.trans[2] = vz + v_coef_b * cross1[2] + coef_c * cross2[2];
    }

    if (!xl_se3_all_finite(tmp.rot, 9u) || !xl_se3_all_finite(tmp.trans, 3u)) {
        return XL_SE3_EINVAL;
    }

    *out = tmp;
    return XL_SE3_OK;
}

/*
 * Exact FP64 SE(3) logarithm map: log(T) -> [omega, vel].
 * Validates R in SO(3) (||R^T R - I||_F <= 1e-6 and |det(R) - 1| <= 1e-6),
 * extracts unit quaternion via Shepperd's method (numerically stable near
 * theta = 0 and theta = pi), then applies V^{-1}(omega) with a 5-term even
 * Taylor expansion for theta < 0.1.
 */
static inline int xl_se3_log(const xl_se3_pose_t *pose, xl_se3_twist_t *out) {
    const double *rm;
    double trace;
    double qw, qx, qy, qz;
    double qnorm, vnorm, th, th2, scale, coef_d;
    double omega_vec[3];
    double cross1[3], cross2[3];
    xl_se3_twist_t tmp;

    if (!pose || !out) {
        return XL_SE3_EINVAL;
    }
    if (!xl_se3_all_finite(pose->rot, 9u) ||
        !xl_se3_all_finite(pose->trans, 3u)) {
        return XL_SE3_EINVAL;
    }
    {
        double det_r = xl_se3_det3(pose->rot);
        double ortho_err = 0.0;
        double sum_sq = 0.0;
        int row, col, mid;
        for (row = 0; row < 3; ++row) {
            for (col = 0; col < 3; ++col) {
                double gram = 0.0;
                double diff;
                for (mid = 0; mid < 3; ++mid) {
                    gram += pose->rot[mid * 3 + row] * pose->rot[mid * 3 + col];
                }
                diff = gram - ((row == col) ? 1.0 : 0.0);
                sum_sq += diff * diff;
            }
        }
        ortho_err = sqrt(sum_sq);
        if (!isfinite(ortho_err) || ortho_err > 1e-6 ||
            !isfinite(det_r) || fabs(det_r - 1.0) > 1e-6) {
            return XL_SE3_EINVAL;
        }
    }

    rm = pose->rot;
    trace = rm[0] + rm[4] + rm[8];

    if (trace > 0.0) {
        double sf = sqrt(trace + 1.0) * 2.0;
        qw = 0.25 * sf;
        qx = (rm[7] - rm[5]) / sf;
        qy = (rm[2] - rm[6]) / sf;
        qz = (rm[3] - rm[1]) / sf;
    } else if (rm[0] > rm[4] && rm[0] > rm[8]) {
        double sf = sqrt(1.0 + rm[0] - rm[4] - rm[8]) * 2.0;
        qw = (rm[7] - rm[5]) / sf;
        qx = 0.25 * sf;
        qy = (rm[1] + rm[3]) / sf;
        qz = (rm[2] + rm[6]) / sf;
    } else if (rm[4] > rm[8]) {
        double sf = sqrt(1.0 + rm[4] - rm[0] - rm[8]) * 2.0;
        qw = (rm[2] - rm[6]) / sf;
        qx = (rm[1] + rm[3]) / sf;
        qy = 0.25 * sf;
        qz = (rm[5] + rm[7]) / sf;
    } else {
        double sf = sqrt(1.0 + rm[8] - rm[0] - rm[4]) * 2.0;
        qw = (rm[3] - rm[1]) / sf;
        qx = (rm[2] + rm[6]) / sf;
        qy = (rm[5] + rm[7]) / sf;
        qz = 0.25 * sf;
    }

    qnorm = hypot(hypot(qw, qx), hypot(qy, qz));
    if (!(qnorm > 0.0) || !isfinite(qnorm)) {
        return XL_SE3_EINVAL;
    }
    qw /= qnorm;
    qx /= qnorm;
    qy /= qnorm;
    qz /= qnorm;

    /* Canonical double-cover sign (matches Vaektor half-turn convention). */
    if (qw < 0.0 ||
        (qw == 0.0 && (qx < 0.0 || (qx == 0.0 && (qy < 0.0 ||
                                                   (qy == 0.0 && qz < 0.0)))))) {
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }

    vnorm = hypot(hypot(qx, qy), qz);
    th = 2.0 * atan2(vnorm, qw);
    th2 = th * th;
    scale = (vnorm < 1e-8) ? 2.0 : (th / vnorm);

    omega_vec[0] = qx * scale;
    omega_vec[1] = qy * scale;
    omega_vec[2] = qz * scale;

    if (th < 0.1) {
        double th4 = th2 * th2;
        double th6 = th4 * th2;
        double th8 = th4 * th4;
        coef_d = (1.0 / 12.0) + th2 / 720.0 + th4 / 30240.0 +
                 th6 / 1209600.0 + th8 / 47900160.0;
    } else {
        coef_d = (1.0 - 0.5 * scale * qw) / th2;
    }

    xl_se3_cross3(omega_vec, pose->trans, cross1);
    xl_se3_cross3(omega_vec, cross1, cross2);

    tmp.omega[0] = omega_vec[0];
    tmp.omega[1] = omega_vec[1];
    tmp.omega[2] = omega_vec[2];
    tmp.vel[0] = pose->trans[0] - 0.5 * cross1[0] + coef_d * cross2[0];
    tmp.vel[1] = pose->trans[1] - 0.5 * cross1[1] + coef_d * cross2[1];
    tmp.vel[2] = pose->trans[2] - 0.5 * cross1[2] + coef_d * cross2[2];

    if (!xl_se3_all_finite(tmp.omega, 3u) || !xl_se3_all_finite(tmp.vel, 3u)) {
        return XL_SE3_EINVAL;
    }

    *out = tmp;
    return XL_SE3_OK;
}

/* Safe for aliased out == lhs or out == rhs. */
static inline int xl_se3_compose(const xl_se3_pose_t *lhs,
                                 const xl_se3_pose_t *rhs,
                                 xl_se3_pose_t *out) {
    xl_se3_pose_t tmp;
    int row, col, mid;

    if (!lhs || !rhs || !out) {
        return XL_SE3_EINVAL;
    }

    for (row = 0; row < 3; ++row) {
        for (col = 0; col < 3; ++col) {
            double acc = 0.0;
            for (mid = 0; mid < 3; ++mid) {
                acc += lhs->rot[row * 3 + mid] * rhs->rot[mid * 3 + col];
            }
            tmp.rot[row * 3 + col] = acc;
        }
        tmp.trans[row] = lhs->trans[row] +
                         lhs->rot[row * 3 + 0] * rhs->trans[0] +
                         lhs->rot[row * 3 + 1] * rhs->trans[1] +
                         lhs->rot[row * 3 + 2] * rhs->trans[2];
    }

    *out = tmp;
    return XL_SE3_OK;
}

/* Safe for aliased out == pose. */
static inline int xl_se3_inverse(const xl_se3_pose_t *pose,
                                 xl_se3_pose_t *out) {
    xl_se3_pose_t tmp;
    int row, col;

    if (!pose || !out) {
        return XL_SE3_EINVAL;
    }

    for (row = 0; row < 3; ++row) {
        for (col = 0; col < 3; ++col) {
            tmp.rot[row * 3 + col] = pose->rot[col * 3 + row];
        }
    }
    for (row = 0; row < 3; ++row) {
        tmp.trans[row] = -(tmp.rot[row * 3 + 0] * pose->trans[0] +
                           tmp.rot[row * 3 + 1] * pose->trans[1] +
                           tmp.rot[row * 3 + 2] * pose->trans[2]);
    }

    *out = tmp;
    return XL_SE3_OK;
}

/* Frobenius norm ||R^T R - I||_F. */
static inline double xl_se3_ortho_err(const xl_se3_pose_t *pose) {
    double sum_sq = 0.0;
    int row, col, mid;

    if (!pose) {
        return NAN;
    }

    for (row = 0; row < 3; ++row) {
        for (col = 0; col < 3; ++col) {
            double gram = 0.0;
            double diff;
            for (mid = 0; mid < 3; ++mid) {
                gram += pose->rot[mid * 3 + row] * pose->rot[mid * 3 + col];
            }
            diff = gram - ((row == col) ? 1.0 : 0.0);
            sum_sq += diff * diff;
        }
    }
    return sqrt(sum_sq);
}

/* Geodesic twist norm ||log(T_a^{-1} T_b)||_2. */
static inline double xl_se3_geodesic_dist(const xl_se3_pose_t *pose_a,
                                          const xl_se3_pose_t *pose_b) {
    xl_se3_pose_t inv_a, rel;
    xl_se3_twist_t xi;
    double sq;

    if (!pose_a || !pose_b) {
        return NAN;
    }
    if (xl_se3_inverse(pose_a, &inv_a) != XL_SE3_OK ||
        xl_se3_compose(&inv_a, pose_b, &rel) != XL_SE3_OK ||
        xl_se3_log(&rel, &xi) != XL_SE3_OK) {
        return NAN;
    }

    sq = xi.omega[0] * xi.omega[0] + xi.omega[1] * xi.omega[1] +
         xi.omega[2] * xi.omega[2] + xi.vel[0] * xi.vel[0] +
         xi.vel[1] * xi.vel[1] + xi.vel[2] * xi.vel[2];
    return sqrt(sq);
}

static inline double xl_se3_eval_qubo(const double *q_mat, int horizon,
                                      uint64_t mask) {
    double val = 0.0;
    int idx_i, idx_j;
    for (idx_i = 0; idx_i < horizon; ++idx_i) {
        if ((mask >> (unsigned)idx_i) & 1ULL) {
            val += q_mat[(size_t)idx_i * (size_t)horizon + (size_t)idx_i];
            for (idx_j = idx_i + 1; idx_j < horizon; ++idx_j) {
                if ((mask >> (unsigned)idx_j) & 1ULL) {
                    val += q_mat[(size_t)idx_i * (size_t)horizon + (size_t)idx_j] +
                           q_mat[(size_t)idx_j * (size_t)horizon + (size_t)idx_i];
                }
            }
        }
    }
    return val;
}

/*
 * Compile contact-schedule QUBO matrix Q (symmetric, horizon x horizon) and
 * constant offset = duty_weight * m_target^2.
 */
static inline int xl_se3_compile_qubo(const xl_se3_plan_cfg_t *cfg,
                                      double *q_out,
                                      double *const_offset_out) {
    int hz;
    int idx_i, idx_j;
    double sw, dw, mt;

    if (!cfg || !q_out || !const_offset_out) {
        return XL_SE3_EINVAL;
    }
    hz = cfg->horizon;
    if (hz < 1 || hz > XL_SE3_MAX_HORIZON) {
        return XL_SE3_EINVAL;
    }
    if (!xl_se3_all_finite(cfg->step_lin_cost, (size_t)hz) ||
        !isfinite(cfg->switch_penalty) || !isfinite(cfg->duty_weight) ||
        !isfinite(cfg->m_target)) {
        return XL_SE3_EINVAL;
    }

    memset(q_out, 0, (size_t)hz * (size_t)hz * sizeof(double));
    sw = cfg->switch_penalty;
    dw = cfg->duty_weight;
    mt = cfg->m_target;

    for (idx_i = 0; idx_i < hz; ++idx_i) {
        q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_i] = cfg->step_lin_cost[idx_i];
    }

    /* Mode-switch penalty: sw * sum_{t=0}^{hz-2} (x_{t+1} - x_t)^2. */
    for (idx_i = 0; idx_i + 1 < hz; ++idx_i) {
        int next = idx_i + 1;
        q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_i] += sw;
        q_out[(size_t)next * (size_t)hz + (size_t)next] += sw;
        q_out[(size_t)idx_i * (size_t)hz + (size_t)next] -= sw;
        q_out[(size_t)next * (size_t)hz + (size_t)idx_i] -= sw;
    }

    /* Target duty penalty: dw * (sum_t x_t - m_target)^2. */
    for (idx_i = 0; idx_i < hz; ++idx_i) {
        q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_i] += dw * (1.0 - 2.0 * mt);
        for (idx_j = idx_i + 1; idx_j < hz; ++idx_j) {
            q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_j] += dw;
            q_out[(size_t)idx_j * (size_t)hz + (size_t)idx_i] += dw;
        }
    }

    /* Optional quadratic mode coupling matrix J_mode (symmetrized). */
    if (cfg->j_mode_flat) {
        for (idx_i = 0; idx_i < hz; ++idx_i) {
            double diag = cfg->j_mode_flat[(size_t)idx_i * (size_t)hz + (size_t)idx_i];
            if (!isfinite(diag)) {
                return XL_SE3_EINVAL;
            }
            q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_i] += diag;
            for (idx_j = idx_i + 1; idx_j < hz; ++idx_j) {
                double val_ij = cfg->j_mode_flat[(size_t)idx_i * (size_t)hz + (size_t)idx_j];
                double val_ji = cfg->j_mode_flat[(size_t)idx_j * (size_t)hz + (size_t)idx_i];
                double sym;
                if (!isfinite(val_ij) || !isfinite(val_ji)) {
                    return XL_SE3_EINVAL;
                }
                sym = 0.5 * val_ij + 0.5 * val_ji;
                q_out[(size_t)idx_i * (size_t)hz + (size_t)idx_j] += sym;
                q_out[(size_t)idx_j * (size_t)hz + (size_t)idx_i] += sym;
            }
        }
    }

    if (!xl_se3_all_finite(q_out, (size_t)hz * (size_t)hz)) {
        return XL_SE3_EINVAL;
    }

    *const_offset_out = dw * mt * mt;
    if (!isfinite(*const_offset_out)) {
        return XL_SE3_EINVAL;
    }
    return XL_SE3_OK;
}

/*
 * Roll out an arbitrary binary contact schedule on SE(3) with coupled
 * norm-preserving Block-SO(3) latent state transport.
 */
static inline int xl_se3_rollout(const xl_se3_plan_cfg_t *cfg,
                                 uint64_t mask,
                                 xl_se3_pose_t poses_out[XL_SE3_MAX_HORIZON + 1],
                                 double latent_out[XL_SE3_MAX_LATENT],
                                 double *max_ortho_err_out,
                                 double *latent_norm_drift_out,
                                 double *goal_geodesic_out) {
    int hz, dim, step, blk;
    double latent_buf[XL_SE3_MAX_LATENT];
    double omegas[XL_SE3_MAX_LATENT];
    double norm_init = 0.0;
    double max_err = 0.0;

    if (!cfg || !poses_out || !latent_out ||
        !max_ortho_err_out || !latent_norm_drift_out || !goal_geodesic_out) {
        return XL_SE3_EINVAL;
    }
    hz = cfg->horizon;
    dim = cfg->latent_dim;
    if (hz < 1 || hz > XL_SE3_MAX_HORIZON || dim < 0 || dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }

    poses_out[0] = cfg->start_pose;
    max_err = xl_se3_ortho_err(&poses_out[0]);
    if (!isfinite(max_err)) {
        return XL_SE3_EINVAL;
    }

    if (dim > 0) {
        if (!xl_se3_all_finite(cfg->latent_init, (size_t)dim)) {
            return XL_SE3_EINVAL;
        }
        memcpy(latent_buf, cfg->latent_init, (size_t)dim * sizeof(double));
        norm_init = xl_se3_vec_norm(latent_buf, (size_t)dim);
    }

    for (step = 0; step < hz; ++step) {
        const xl_se3_twist_t *xi = ((mask >> (unsigned)step) & 1ULL)
                                       ? &cfg->xi_on[step]
                                       : &cfg->xi_off[step];
        xl_se3_pose_t delta_pose;
        double err;

        if (xl_se3_exp(xi, &delta_pose) != XL_SE3_OK ||
            xl_se3_compose(&poses_out[step], &delta_pose, &poses_out[step + 1]) != XL_SE3_OK) {
            return XL_SE3_EINVAL;
        }

        err = xl_se3_ortho_err(&poses_out[step + 1]);
        if (!isfinite(err)) {
            return XL_SE3_EINVAL;
        }
        if (err > max_err) {
            max_err = err;
        }

        if (dim > 0) {
            int n_blk = dim / 3;
            memset(omegas, 0, (size_t)dim * sizeof(double));
            for (blk = 0; blk < n_blk; ++blk) {
                size_t off = (size_t)blk * 3u;
                omegas[off] = xi->omega[0];
                omegas[off + 1u] = xi->omega[1];
                omegas[off + 2u] = xi->omega[2];
            }
            xl_block_so3_step_f64(latent_buf, omegas, latent_buf, (size_t)dim, 1);
        }
    }

    if (dim > 0) {
        memcpy(latent_out, latent_buf, (size_t)dim * sizeof(double));
        *latent_norm_drift_out = fabs(xl_se3_vec_norm(latent_buf, (size_t)dim) - norm_init);
    } else {
        *latent_norm_drift_out = 0.0;
    }

    *max_ortho_err_out = max_err;
    *goal_geodesic_out = xl_se3_geodesic_dist(&poses_out[hz], &cfg->goal_pose);
    if (!isfinite(*goal_geodesic_out)) {
        return XL_SE3_EINVAL;
    }
    return XL_SE3_OK;
}

/*
 * Hybrid Discrete-Continuous SE(3) Contact Planner.
 * Compiles the contact-schedule QUBO, maps directly to Ising (h, J), solves
 * to certified global optimality via xl_qubo_solve_ising, and rolls out the
 * optimal SE(3) trajectory + norm-preserving Block-SO(3) latent state.
 */
static inline int xl_se3_plan_contacts(const xl_se3_plan_cfg_t *cfg,
                                       xl_se3_plan_result_t *out) {
    int hz, idx_i, idx_j;
    double const_offset = 0.0;
    double h_vec[XL_SE3_MAX_HORIZON];
    double j_flat[XL_SE3_MAX_HORIZON * XL_SE3_MAX_HORIZON];
    xl_qubo_result_t qres;
    int rc;

    if (!cfg || !out) {
        return XL_SE3_EINVAL;
    }
    hz = cfg->horizon;
    if (hz < 1 || hz > XL_SE3_MAX_HORIZON ||
        cfg->latent_dim < 0 || cfg->latent_dim > XL_SE3_MAX_LATENT) {
        return XL_SE3_EINVAL;
    }

    memset(out, 0, sizeof(*out));
    rc = xl_se3_compile_qubo(cfg, out->q_mat, &const_offset);
    if (rc != XL_SE3_OK) {
        return rc;
    }

    /* Exact QUBO -> Ising mapping: x_i = (1 - z_i) / 2. */
    for (idx_i = 0; idx_i < hz; ++idx_i) {
        double row_sum = 0.0;
        j_flat[(size_t)idx_i * (size_t)hz + (size_t)idx_i] = 0.0;
        for (idx_j = 0; idx_j < hz; ++idx_j) {
            double q_ij, q_ji, j_val;
            if (idx_j == idx_i) {
                continue;
            }
            q_ij = out->q_mat[(size_t)idx_i * (size_t)hz + (size_t)idx_j];
            q_ji = out->q_mat[(size_t)idx_j * (size_t)hz + (size_t)idx_i];
            j_val = 0.25 * q_ij + 0.25 * q_ji;
            if (!isfinite(j_val)) {
                return XL_SE3_EINVAL;
            }
            j_flat[(size_t)idx_i * (size_t)hz + (size_t)idx_j] = j_val;
            row_sum += j_val;
        }
        h_vec[idx_i] = -0.5 * out->q_mat[(size_t)idx_i * (size_t)hz + (size_t)idx_i] -
                       row_sum;
        if (!isfinite(h_vec[idx_i])) {
            return XL_SE3_EINVAL;
        }
    }

    rc = xl_qubo_solve_ising(h_vec, j_flat, hz, cfg->max_nodes, &qres);
    if (rc != XL_QUBO_OK) {
        return XL_SE3_EINVAL;
    }

    out->best_mask = qres.best_mask;
    out->best_qubo = xl_se3_eval_qubo(out->q_mat, hz, qres.best_mask);
    out->const_offset = const_offset;
    out->best_obj = out->best_qubo + const_offset;
    if (!isfinite(out->best_qubo) || !isfinite(out->best_obj)) {
        return XL_SE3_EINVAL;
    }
    out->best_ising_energy = qres.best_energy;
    out->nodes_visited = qres.nodes_visited;
    out->states_pruned = qres.states_pruned;
    out->certified = qres.certified;

    rc = xl_se3_rollout(cfg, out->best_mask, out->poses, out->latent_final,
                        &out->max_ortho_err, &out->latent_norm_drift,
                        &out->goal_geodesic);
    if (rc != XL_SE3_OK) {
        return rc;
    }

    return XL_SE3_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_SE3_PLANNER_H */
