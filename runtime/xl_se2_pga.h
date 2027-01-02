/*
 * runtime/xl_se2_pga.h — SU(2) Quaternion Integration, Dual-Quaternion ScLERP,
 *                        and Planar SE(2) Lie Group Primitives (ISO C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room standalone header covering:
 *   - IM036: SU(2) unit-quaternion exponential integration & SO(3) conversion
 *   - IN035: Unit dual-quaternion Screw Linear Interpolation (ScLERP) matching
 *            exact SE(3) geodesic interpolation
 *   - IN037: Planar SE(2) exp / log / compose safe near theta -> 0 and +-pi
 *
 * Quaternion layout throughout is scalar-first: (w, x, y, z).
 * Zero heap allocation, zero globals, zero VLAs, macro-hygiene safe
 * (-DA=1 -DB=1 -DC=1 -DD=1 -DK=1 -DQ=1 -DU=1 -DW=1), strict ISO C99.
 */

#ifndef XL_SE2_PGA_H
#define XL_SE2_PGA_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XL_SE2_PGA_OK 0
#define XL_SE2_PGA_EINVAL (-1)
#define XL_SE2_PGA_PI 3.1415926535897932384626433832795
#define XL_SE2_PGA_TWO_PI 6.283185307179586476925286766559

typedef struct {
    double real_q[4]; /* unit rotation quaternion (w, x, y, z) */
    double dual_q[4]; /* dual part 0.5 * (0, tx, ty, tz) * real_q */
} xl_dq_t;

typedef struct {
    double tx;
    double ty;
    double theta; /* radians in (-pi, pi] */
} xl_se2_pose_t;

typedef struct {
    double vx;
    double vy;
    double omega; /* radians */
} xl_se2_twist_t;

static inline int xl_se2_pga_all_finite(const double *vals, size_t count) {
    size_t idx;
    for (idx = 0u; idx < count; ++idx) {
        if (!isfinite(vals[idx])) {
            return 0;
        }
    }
    return 1;
}

static inline void xl_quat_mul_raw(
    const double lhs[4],
    const double rhs[4],
    double out[4]) {
    double rw = lhs[0] * rhs[0] - lhs[1] * rhs[1] - lhs[2] * rhs[2] - lhs[3] * rhs[3];
    double rx = lhs[0] * rhs[1] + lhs[1] * rhs[0] + lhs[2] * rhs[3] - lhs[3] * rhs[2];
    double ry = lhs[0] * rhs[2] - lhs[1] * rhs[3] + lhs[2] * rhs[0] + lhs[3] * rhs[1];
    double rz = lhs[0] * rhs[3] + lhs[1] * rhs[2] - lhs[2] * rhs[1] + lhs[3] * rhs[0];
    out[0] = rw;
    out[1] = rx;
    out[2] = ry;
    out[3] = rz;
}

static inline void xl_quat_conj_raw(const double src[4], double out[4]) {
    out[0] = src[0];
    out[1] = -src[1];
    out[2] = -src[2];
    out[3] = -src[3];
}

static inline int xl_quat_norm_raw(const double src[4], double out[4]) {
    double n2;
    double norm;
    double inv_n;

    if (!xl_se2_pga_all_finite(src, 4u)) {
        return XL_SE2_PGA_EINVAL;
    }
    n2 = src[0] * src[0] + src[1] * src[1] + src[2] * src[2] + src[3] * src[3];
    norm = sqrt(n2);
    if (!(norm > 1e-15) || !isfinite(norm)) {
        return XL_SE2_PGA_EINVAL;
    }
    inv_n = 1.0 / norm;
    out[0] = src[0] * inv_n;
    out[1] = src[1] * inv_n;
    out[2] = src[2] * inv_n;
    out[3] = src[3] * inv_n;
    return XL_SE2_PGA_OK;
}

static inline void xl_vec3_cross_raw(
    const double lhs[3],
    const double rhs[3],
    double out[3]) {
    double cx = lhs[1] * rhs[2] - lhs[2] * rhs[1];
    double cy = lhs[2] * rhs[0] - lhs[0] * rhs[2];
    double cz = lhs[0] * rhs[1] - lhs[1] * rhs[0];
    out[0] = cx;
    out[1] = cy;
    out[2] = cz;
}

/*
 * Exact SU(2) exponential integration:
 *   quat_out = normalize(normalize(quat_in) * exp(0.5 * omega * dt))
 * Preserves unit norm to | ||q|| - 1 | < 1e-14. Safe for quat_in == quat_out.
 */
static inline int xl_su2_integrate_f64(
    const double quat_in[4],
    const double omega[3],
    double dt,
    double quat_out[4]) {
    double q_base[4];
    double half_vec[3];
    double dq[4];
    double prod[4];
    double h2;
    double scale;

    if (!quat_in || !omega || !quat_out || !isfinite(dt) ||
        !xl_se2_pga_all_finite(omega, 3u)) {
        return XL_SE2_PGA_EINVAL;
    }
    if (xl_quat_norm_raw(quat_in, q_base) != XL_SE2_PGA_OK) {
        return XL_SE2_PGA_EINVAL;
    }

    half_vec[0] = 0.5 * omega[0] * dt;
    half_vec[1] = 0.5 * omega[1] * dt;
    half_vec[2] = 0.5 * omega[2] * dt;
    h2 = half_vec[0] * half_vec[0]
       + half_vec[1] * half_vec[1]
       + half_vec[2] * half_vec[2];

    if (h2 < 1e-16) {
        double h4 = h2 * h2;
        dq[0] = 1.0 - 0.5 * h2 + h4 / 24.0;
        scale = 1.0 - h2 / 6.0 + h4 / 120.0;
    } else {
        double half_ang = sqrt(h2);
        dq[0] = cos(half_ang);
        scale = sin(half_ang) / half_ang;
    }
    dq[1] = half_vec[0] * scale;
    dq[2] = half_vec[1] * scale;
    dq[3] = half_vec[2] * scale;

    xl_quat_mul_raw(q_base, dq, prod);
    return xl_quat_norm_raw(prod, quat_out);
}

/*
 * Convert quaternion (w, x, y, z) to row-major 3x3 SO(3) rotation matrix.
 */
static inline int xl_su2_to_rot3_f64(
    const double quat[4],
    double rot3_out[9]) {
    double qn[4];
    double rw, rx, ry, rz;
    double xx, yy, zz, xy, xz, yz, wx, wy, wz;

    if (!quat || !rot3_out) {
        return XL_SE2_PGA_EINVAL;
    }
    if (xl_quat_norm_raw(quat, qn) != XL_SE2_PGA_OK) {
        return XL_SE2_PGA_EINVAL;
    }

    rw = qn[0];
    rx = qn[1];
    ry = qn[2];
    rz = qn[3];

    xx = rx * rx;
    yy = ry * ry;
    zz = rz * rz;
    xy = rx * ry;
    xz = rx * rz;
    yz = ry * rz;
    wx = rw * rx;
    wy = rw * ry;
    wz = rw * rz;

    rot3_out[0] = 1.0 - 2.0 * (yy + zz);
    rot3_out[1] = 2.0 * (xy - wz);
    rot3_out[2] = 2.0 * (xz + wy);
    rot3_out[3] = 2.0 * (xy + wz);
    rot3_out[4] = 1.0 - 2.0 * (xx + zz);
    rot3_out[5] = 2.0 * (yz - wx);
    rot3_out[6] = 2.0 * (xz - wy);
    rot3_out[7] = 2.0 * (yz + wx);
    rot3_out[8] = 1.0 - 2.0 * (xx + yy);
    return XL_SE2_PGA_OK;
}

static inline int xl_dq_normalize_raw(const xl_dq_t *src, xl_dq_t *out) {
    double n2;
    double norm;
    double inv_n;
    double rd;
    size_t idx;

    if (!src || !out ||
        !xl_se2_pga_all_finite(src->real_q, 4u) ||
        !xl_se2_pga_all_finite(src->dual_q, 4u)) {
        return XL_SE2_PGA_EINVAL;
    }
    n2 = src->real_q[0] * src->real_q[0]
       + src->real_q[1] * src->real_q[1]
       + src->real_q[2] * src->real_q[2]
       + src->real_q[3] * src->real_q[3];
    norm = sqrt(n2);
    if (!(norm > 1e-15) || !isfinite(norm)) {
        return XL_SE2_PGA_EINVAL;
    }
    inv_n = 1.0 / norm;
    for (idx = 0u; idx < 4u; ++idx) {
        out->real_q[idx] = src->real_q[idx] * inv_n;
        out->dual_q[idx] = src->dual_q[idx] * inv_n;
    }
    /* Enforce Plucker orthogonality real_q . dual_q = 0. */
    rd = out->real_q[0] * out->dual_q[0]
       + out->real_q[1] * out->dual_q[1]
       + out->real_q[2] * out->dual_q[2]
       + out->real_q[3] * out->dual_q[3];
    for (idx = 0u; idx < 4u; ++idx) {
        out->dual_q[idx] -= rd * out->real_q[idx];
    }
    return XL_SE2_PGA_OK;
}

static inline int xl_dq_from_rt_f64(
    const double quat[4],
    const double trans[3],
    xl_dq_t *out) {
    double rn[4];
    double tq[4];
    double prod[4];

    if (!quat || !trans || !out || !xl_se2_pga_all_finite(trans, 3u)) {
        return XL_SE2_PGA_EINVAL;
    }
    if (xl_quat_norm_raw(quat, rn) != XL_SE2_PGA_OK) {
        return XL_SE2_PGA_EINVAL;
    }
    tq[0] = 0.0;
    tq[1] = 0.5 * trans[0];
    tq[2] = 0.5 * trans[1];
    tq[3] = 0.5 * trans[2];
    xl_quat_mul_raw(tq, rn, prod);
    out->real_q[0] = rn[0];
    out->real_q[1] = rn[1];
    out->real_q[2] = rn[2];
    out->real_q[3] = rn[3];
    out->dual_q[0] = prod[0];
    out->dual_q[1] = prod[1];
    out->dual_q[2] = prod[2];
    out->dual_q[3] = prod[3];
    return XL_SE2_PGA_OK;
}

static inline int xl_dq_to_rt_f64(
    const xl_dq_t *dq,
    double quat_out[4],
    double trans_out[3]) {
    xl_dq_t norm_dq;
    double r_conj[4];
    double tq[4];

    if (!dq || !quat_out || !trans_out) {
        return XL_SE2_PGA_EINVAL;
    }
    if (xl_dq_normalize_raw(dq, &norm_dq) != XL_SE2_PGA_OK) {
        return XL_SE2_PGA_EINVAL;
    }
    quat_out[0] = norm_dq.real_q[0];
    quat_out[1] = norm_dq.real_q[1];
    quat_out[2] = norm_dq.real_q[2];
    quat_out[3] = norm_dq.real_q[3];

    xl_quat_conj_raw(norm_dq.real_q, r_conj);
    xl_quat_mul_raw(norm_dq.dual_q, r_conj, tq);
    trans_out[0] = 2.0 * tq[1];
    trans_out[1] = 2.0 * tq[2];
    trans_out[2] = 2.0 * tq[3];
    return XL_SE2_PGA_OK;
}

/*
 * Dual-quaternion Screw Linear Interpolation (ScLERP):
 *   out = qa * (conj(qa) * qb)^frac
 * Matches exact SE(3) geodesic interpolation T_a * exp(frac * log(T_a^{-1} T_b))
 * to < 1e-13 across both small rotations (theta -> 0) and general screws.
 * Safe when `out` aliases `dq_a` or `dq_b`.
 */
static inline int xl_dq_sclerp_f64(
    const xl_dq_t *dq_a,
    const xl_dq_t *dq_b,
    double frac,
    xl_dq_t *out) {
    xl_dq_t na;
    xl_dq_t nb;
    xl_dq_t rel;
    xl_dq_t pow_dq;
    xl_dq_t res;
    double ra_conj[4];
    double da_conj[4];
    double tmp1[4];
    double tmp2[4];
    double dot_r;
    double v_norm2;
    double v_norm;
    size_t idx;

    if (!dq_a || !dq_b || !out || !isfinite(frac)) {
        return XL_SE2_PGA_EINVAL;
    }
    if (xl_dq_normalize_raw(dq_a, &na) != XL_SE2_PGA_OK ||
        xl_dq_normalize_raw(dq_b, &nb) != XL_SE2_PGA_OK) {
        return XL_SE2_PGA_EINVAL;
    }

    /* Shortest-path double-cover hemisphere selection. */
    dot_r = na.real_q[0] * nb.real_q[0]
          + na.real_q[1] * nb.real_q[1]
          + na.real_q[2] * nb.real_q[2]
          + na.real_q[3] * nb.real_q[3];
    if (dot_r < 0.0) {
        for (idx = 0u; idx < 4u; ++idx) {
            nb.real_q[idx] = -nb.real_q[idx];
            nb.dual_q[idx] = -nb.dual_q[idx];
        }
    }

    /* rel = conj(na) * nb */
    xl_quat_conj_raw(na.real_q, ra_conj);
    xl_quat_conj_raw(na.dual_q, da_conj);
    xl_quat_mul_raw(ra_conj, nb.real_q, rel.real_q);
    xl_quat_mul_raw(ra_conj, nb.dual_q, tmp1);
    xl_quat_mul_raw(da_conj, nb.real_q, tmp2);
    for (idx = 0u; idx < 4u; ++idx) {
        rel.dual_q[idx] = tmp1[idx] + tmp2[idx];
    }

    v_norm2 = rel.real_q[1] * rel.real_q[1]
            + rel.real_q[2] * rel.real_q[2]
            + rel.real_q[3] * rel.real_q[3];
    v_norm = sqrt(v_norm2);

    if (v_norm < 1e-7) {
        /* Near-zero rotation: exact SE(3) Taylor expansion avoids 0/0. */
        double r_conj[4];
        double tq[4];
        double t_vec[3];
        double omega[3];
        double w_cross_t[3];
        double w_cross_wt[3];
        double t_frac[3];
        double half_t[4];
        double half_ang = atan2(v_norm, rel.real_q[0]);
        double half_scale = (v_norm > 0.0) ? (2.0 * half_ang / v_norm) : 2.0;
        double f_half = frac * half_ang;
        double r_scale = (v_norm > 0.0) ? (sin(f_half) / v_norm) : frac;

        pow_dq.real_q[0] = cos(f_half);
        pow_dq.real_q[1] = rel.real_q[1] * r_scale;
        pow_dq.real_q[2] = rel.real_q[2] * r_scale;
        pow_dq.real_q[3] = rel.real_q[3] * r_scale;

        xl_quat_conj_raw(rel.real_q, r_conj);
        xl_quat_mul_raw(rel.dual_q, r_conj, tq);
        t_vec[0] = 2.0 * tq[1];
        t_vec[1] = 2.0 * tq[2];
        t_vec[2] = 2.0 * tq[3];

        omega[0] = rel.real_q[1] * half_scale;
        omega[1] = rel.real_q[2] * half_scale;
        omega[2] = rel.real_q[3] * half_scale;

        xl_vec3_cross_raw(omega, t_vec, w_cross_t);
        xl_vec3_cross_raw(omega, w_cross_t, w_cross_wt);
        {
            double c1 = 0.5 * frac * (frac - 1.0);
            double c2 = frac * (2.0 * frac * frac - 3.0 * frac + 1.0) / 12.0;
            t_frac[0] = frac * t_vec[0] + c1 * w_cross_t[0] + c2 * w_cross_wt[0];
            t_frac[1] = frac * t_vec[1] + c1 * w_cross_t[1] + c2 * w_cross_wt[1];
            t_frac[2] = frac * t_vec[2] + c1 * w_cross_t[2] + c2 * w_cross_wt[2];
        }

        half_t[0] = 0.0;
        half_t[1] = 0.5 * t_frac[0];
        half_t[2] = 0.5 * t_frac[1];
        half_t[3] = 0.5 * t_frac[2];
        xl_quat_mul_raw(half_t, pow_dq.real_q, pow_dq.dual_q);
    } else {
        double inv_v = 1.0 / v_norm;
        double axis_x = rel.real_q[1] * inv_v;
        double axis_y = rel.real_q[2] * inv_v;
        double axis_z = rel.real_q[3] * inv_v;
        double half_ang = atan2(v_norm, rel.real_q[0]);
        double pitch = -2.0 * rel.dual_q[0] * inv_v;
        double mom_x = (rel.dual_q[1] - axis_x * (0.5 * pitch * rel.real_q[0])) * inv_v;
        double mom_y = (rel.dual_q[2] - axis_y * (0.5 * pitch * rel.real_q[0])) * inv_v;
        double mom_z = (rel.dual_q[3] - axis_z * (0.5 * pitch * rel.real_q[0])) * inv_v;
        double cf = cos(frac * half_ang);
        double sf = sin(frac * half_ang);
        double half_fp = 0.5 * frac * pitch;

        pow_dq.real_q[0] = cf;
        pow_dq.real_q[1] = sf * axis_x;
        pow_dq.real_q[2] = sf * axis_y;
        pow_dq.real_q[3] = sf * axis_z;
        pow_dq.dual_q[0] = -half_fp * sf;
        pow_dq.dual_q[1] = sf * mom_x + half_fp * cf * axis_x;
        pow_dq.dual_q[2] = sf * mom_y + half_fp * cf * axis_y;
        pow_dq.dual_q[3] = sf * mom_z + half_fp * cf * axis_z;
    }

    /* res = na * pow_dq */
    xl_quat_mul_raw(na.real_q, pow_dq.real_q, res.real_q);
    xl_quat_mul_raw(na.real_q, pow_dq.dual_q, tmp1);
    xl_quat_mul_raw(na.dual_q, pow_dq.real_q, tmp2);
    for (idx = 0u; idx < 4u; ++idx) {
        res.dual_q[idx] = tmp1[idx] + tmp2[idx];
    }

    return xl_dq_normalize_raw(&res, out);
}

static inline double xl_se2_wrap_pi(double angle) {
    double wrapped;
    if (angle >= -XL_SE2_PGA_PI && angle <= XL_SE2_PGA_PI) {
        return angle;
    }
    wrapped = fmod(angle + XL_SE2_PGA_PI, XL_SE2_PGA_TWO_PI);
    if (wrapped < 0.0) {
        wrapped += XL_SE2_PGA_TWO_PI;
    }
    return wrapped - XL_SE2_PGA_PI;
}

/*
 * Planar SE(2) exponential map: exp(vx, vy, omega) -> (tx, ty, theta).
 */
static inline int xl_se2_exp_f64(
    const xl_se2_twist_t *xi,
    xl_se2_pose_t *out) {
    double w_ang;
    double w2;
    double sin_term;
    double cos_term;

    if (!xi || !out ||
        !isfinite(xi->vx) || !isfinite(xi->vy) || !isfinite(xi->omega)) {
        return XL_SE2_PGA_EINVAL;
    }

    w_ang = xi->omega;
    w2 = w_ang * w_ang;
    if (fabs(w_ang) < 1e-7) {
        double w4 = w2 * w2;
        sin_term = 1.0 - w2 / 6.0 + w4 / 120.0;
        cos_term = 0.5 * w_ang - (w_ang * w2) / 24.0 + (w_ang * w4) / 720.0;
    } else {
        sin_term = sin(w_ang) / w_ang;
        cos_term = (1.0 - cos(w_ang)) / w_ang;
    }

    out->tx = sin_term * xi->vx - cos_term * xi->vy;
    out->ty = cos_term * xi->vx + sin_term * xi->vy;
    out->theta = xl_se2_wrap_pi(w_ang);
    return XL_SE2_PGA_OK;
}

/*
 * Planar SE(2) logarithm map: log(tx, ty, theta) -> (vx, vy, omega).
 */
static inline int xl_se2_log_f64(
    const xl_se2_pose_t *pose,
    xl_se2_twist_t *out) {
    double th;
    double half_th;
    double p_coef;

    if (!pose || !out ||
        !isfinite(pose->tx) || !isfinite(pose->ty) || !isfinite(pose->theta)) {
        return XL_SE2_PGA_EINVAL;
    }

    th = xl_se2_wrap_pi(pose->theta);
    half_th = 0.5 * th;
    if (fabs(th) < 1e-7) {
        double t2 = th * th;
        p_coef = 1.0 - t2 / 12.0 - (t2 * t2) / 720.0;
    } else {
        double denom = 1.0 - cos(th);
        p_coef = (half_th * sin(th)) / denom;
    }

    out->vx = p_coef * pose->tx + half_th * pose->ty;
    out->vy = -half_th * pose->tx + p_coef * pose->ty;
    out->omega = th;
    return XL_SE2_PGA_OK;
}

/*
 * Planar SE(2) group composition: out = lhs * rhs.
 * Safe when `out` aliases `lhs` or `rhs`.
 */
static inline int xl_se2_compose_f64(
    const xl_se2_pose_t *lhs,
    const xl_se2_pose_t *rhs,
    xl_se2_pose_t *out) {
    double cs;
    double sn;
    double tx;
    double ty;
    double th;

    if (!lhs || !rhs || !out ||
        !isfinite(lhs->tx) || !isfinite(lhs->ty) || !isfinite(lhs->theta) ||
        !isfinite(rhs->tx) || !isfinite(rhs->ty) || !isfinite(rhs->theta)) {
        return XL_SE2_PGA_EINVAL;
    }

    cs = cos(lhs->theta);
    sn = sin(lhs->theta);
    tx = lhs->tx + cs * rhs->tx - sn * rhs->ty;
    ty = lhs->ty + sn * rhs->tx + cs * rhs->ty;
    th = xl_se2_wrap_pi(lhs->theta + rhs->theta);

    out->tx = tx;
    out->ty = ty;
    out->theta = th;
    return XL_SE2_PGA_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XL_SE2_PGA_H */
