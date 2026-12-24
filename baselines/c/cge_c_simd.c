/*
 * Matched NEON-Intrinsics C Baseline (-O3 -mcpu=native, <arm_neon.h>)
 * for GTAP-Style Multi-Region Multi-Sector CGE.
 *
 * Uses the EXACT same 4-row x 4-column register-blocked 128-bit NEON FP64 (`float64x2_t`)
 * LU trailing update, 4-wide NEON back-substitution, NEON AXPY/smoothing/extrapolation,
 * identical binary I/O, and identical CNTVCT_EL0 compute-only timer boundary as `dist/cge_arm64`.
 * Note: assemble_and_solve calls scalar libm exp()/log(), whereas `dist/cge_arm64` uses an
 * inline 4-wide NEON `.2d` exp kernel (`_exp_vec_2d`).
 */

#include <arm_neon.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_reps_strict(const char *s, uint64_t *out) {
    if (!s || !isdigit((unsigned char)s[0])) return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val == 0) return 0;
    *out = (uint64_t)val;
    return 1;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

typedef struct {
    uint64_t R, S, RS, RRS, RSS, M, STRIDE, N_ext, n_scen, euler_steps;
    uint64_t g3[3], g4[4];
    const double *L0, *K0, *Z0, *C0, *X0, *T0, *sva, *sa, *T1_all;
    double *Q0, *Lbar, *Kbar, *Y0, *az, *alpha, *u0_ext, *v0;
    double *A, *b, *mult, *levels, *Tcur, *vcur, *dv, *du0, *du;
    double **act;
    double *u_prev, *u_curr, *u_next, *g_acc;
    double *sL, *sK, *wL, *rK, *phiZ, *phiC, *mu, *psi, *Vland, *Rtar;
} CgeCtx;

static int validate_array(const double *a, uint64_t n, int strict_pos) {
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
        if (strict_pos ? !(a[i] > 0.0) : !(a[i] >= 0.0)) return 0;
    }
    return 1;
}

static inline void vec_axpy_neon(double *dst, const double *a, const double *b, uint64_t n, double alpha) {
    float64x2_t va = vdupq_n_f64(alpha);
    uint64_t i = 0;
    for (; i + 1 < n; i += 2) {
        float64x2_t x = vld1q_f64(a + i);
        float64x2_t y = vld1q_f64(b + i);
        vst1q_f64(dst + i, vfmaq_f64(x, va, y));
    }
    if (i < n) dst[i] = a[i] + alpha * b[i];
}

static int lu_solve_neon(CgeCtx *c) {
    const uint64_t M = c->M;
    const uint64_t STR = c->STRIDE;
    double *A = c->A;
    double *b = c->b;
    double *mult = c->mult;

    for (uint64_t k = 0; k < M; k++) {
        uint64_t best = k;
        double best_abs = -1.0;
        for (uint64_t i = k; i < M; i++) {
            double v = A[i * STR + k];
            if (!isfinite(v)) return 0;
            double av = fabs(v);
            if (av > best_abs) {
                best_abs = av;
                best = i;
            }
        }
        if (!(best_abs > 1e-14)) return 0;

        if (best != k) {
            double *rk = A + k * STR;
            double *rb = A + best * STR;
            uint64_t j = k;
            for (; j + 1 < M; j += 2) {
                float64x2_t t0 = vld1q_f64(rk + j);
                float64x2_t t1 = vld1q_f64(rb + j);
                vst1q_f64(rk + j, t1);
                vst1q_f64(rb + j, t0);
            }
            if (j < M) {
                double tmp = rk[j];
                rk[j] = rb[j];
                rb[j] = tmp;
            }
            double tb = b[k];
            b[k] = b[best];
            b[best] = tb;
        }

        double *rk = A + k * STR;
        double inv_piv = 1.0 / rk[k];
        double bk = b[k];
        uint64_t n_act = 0;
        for (uint64_t i = k + 1; i < M; i++) {
            double *ri = A + i * STR;
            double v = ri[k];
            if (v == 0.0) continue;
            double m = v * inv_piv;
            mult[n_act] = m;
            c->act[n_act] = ri;
            n_act++;
            ri[k] = 0.0;
            b[i] -= m * bk;
        }

        // 4-row x 4-column register-blocked 128-bit NEON trailing update over active rows
        uint64_t idx = 0;
        for (; idx + 3 < n_act; idx += 4) {
            float64x2_t m0 = vdupq_n_f64(mult[idx]);
            float64x2_t m1 = vdupq_n_f64(mult[idx + 1]);
            float64x2_t m2 = vdupq_n_f64(mult[idx + 2]);
            float64x2_t m3 = vdupq_n_f64(mult[idx + 3]);
            double *r0 = c->act[idx];
            double *r1 = c->act[idx + 1];
            double *r2 = c->act[idx + 2];
            double *r3 = c->act[idx + 3];

            uint64_t j = k + 1;
            for (; j + 3 < M; j += 4) {
                float64x2_t p0 = vld1q_f64(rk + j);
                float64x2_t p1 = vld1q_f64(rk + j + 2);
                vst1q_f64(r0 + j,     vfmsq_f64(vld1q_f64(r0 + j),     m0, p0));
                vst1q_f64(r0 + j + 2, vfmsq_f64(vld1q_f64(r0 + j + 2), m0, p1));
                vst1q_f64(r1 + j,     vfmsq_f64(vld1q_f64(r1 + j),     m1, p0));
                vst1q_f64(r1 + j + 2, vfmsq_f64(vld1q_f64(r1 + j + 2), m1, p1));
                vst1q_f64(r2 + j,     vfmsq_f64(vld1q_f64(r2 + j),     m2, p0));
                vst1q_f64(r2 + j + 2, vfmsq_f64(vld1q_f64(r2 + j + 2), m2, p1));
                vst1q_f64(r3 + j,     vfmsq_f64(vld1q_f64(r3 + j),     m3, p0));
                vst1q_f64(r3 + j + 2, vfmsq_f64(vld1q_f64(r3 + j + 2), m3, p1));
            }
            for (; j + 1 < M; j += 2) {
                float64x2_t p0 = vld1q_f64(rk + j);
                vst1q_f64(r0 + j, vfmsq_f64(vld1q_f64(r0 + j), m0, p0));
                vst1q_f64(r1 + j, vfmsq_f64(vld1q_f64(r1 + j), m1, p0));
                vst1q_f64(r2 + j, vfmsq_f64(vld1q_f64(r2 + j), m2, p0));
                vst1q_f64(r3 + j, vfmsq_f64(vld1q_f64(r3 + j), m3, p0));
            }
            if (j < M) {
                double pj = rk[j];
                r0[j] -= mult[idx] * pj;
                r1[j] -= mult[idx + 1] * pj;
                r2[j] -= mult[idx + 2] * pj;
                r3[j] -= mult[idx + 3] * pj;
            }
        }
        for (; idx < n_act; idx++) {
            float64x2_t m0 = vdupq_n_f64(mult[idx]);
            double *r0 = c->act[idx];
            uint64_t j = k + 1;
            for (; j + 1 < M; j += 2) {
                float64x2_t p0 = vld1q_f64(rk + j);
                vst1q_f64(r0 + j, vfmsq_f64(vld1q_f64(r0 + j), m0, p0));
            }
            if (j < M) r0[j] -= mult[idx] * rk[j];
        }
    }

    // 4-wide NEON back-substitution
    for (int64_t i = (int64_t)M - 1; i >= 0; i--) {
        const double *ri = A + (uint64_t)i * STR;
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        uint64_t j = (uint64_t)i + 1;
        for (; j + 3 < M; j += 4) {
            acc0 = vfmaq_f64(acc0, vld1q_f64(ri + j), vld1q_f64(b + j));
            acc1 = vfmaq_f64(acc1, vld1q_f64(ri + j + 2), vld1q_f64(b + j + 2));
        }
        for (; j + 1 < M; j += 2) {
            acc0 = vfmaq_f64(acc0, vld1q_f64(ri + j), vld1q_f64(b + j));
        }
        double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
        if (j < M) sum += ri[j] * b[j];
        b[i] = (b[i] - sum) / ri[i];
        if (!isfinite(b[i])) return 0;
    }
    return 1;
}

static int assemble_and_solve(CgeCtx *c, const double *u_ext, const double *v_cur, const double *dv, double *du_out) {
    const uint64_t R = c->R, S = c->S, RS = c->RS, RRS = c->RRS, M = c->M, STR = c->STRIDE, N_ext = c->N_ext;

    for (uint64_t i = 0; i < N_ext; i++) c->levels[i] = exp(u_ext[i]);
    for (uint64_t i = 0; i < RRS; i++) c->Tcur[i] = exp(v_cur[i]);

    const double *w = c->levels;
    const double *r_fac = w + R;
    const double *pS = r_fac + R;
    const double *pA = pS + RS;
    const double *Q = pA + RS;
    const double *Y = Q + RS;
    const double *L = c->levels + M;
    const double *K = L + RS;
    const double *X = K + RS;
    const double *T = c->Tcur;

    for (uint64_t reg = 0; reg < R; reg++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t idx = reg * S + i;
            double wl = w[reg] * L[idx];
            double rk = r_fac[reg] * K[idx];
            double va = wl + rk;
            c->wL[idx] = wl;
            c->rK[idx] = rk;
            c->sL[idx] = wl / va;
            c->sK[idx] = rk / va;
        }
    }

    for (uint64_t s = 0; s < R; s++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t si = s * S + i;
            double Ccur = c->alpha[si] * Y[s] / pA[si];
            double Dcur = Ccur;
            for (uint64_t j = 0; j < S; j++) {
                uint64_t sij = si * S + j;
                double zc = c->az[sij] * Q[s * S + j];
                c->phiZ[sij] = zc;
                Dcur += zc;
            }
            double invD = 1.0 / Dcur;
            c->phiC[si] = Ccur * invD;
            for (uint64_t j = 0; j < S; j++) c->phiZ[si * S + j] *= invD;
        }
    }

    for (uint64_t o = 0; o < R; o++) {
        for (uint64_t i = 0; i < S; i++) {
            double ps = pS[o * S + i];
            double sumX = 0.0;
            for (uint64_t d = 0; d < R; d++) {
                uint64_t idx = (o * R + d) * S + i;
                double xv = X[idx], tv = T[idx];
                sumX += xv;
                double px = ps * xv;
                c->Vland[idx] = px * tv;
                c->Rtar[idx] = px * (tv - 1.0);
            }
            double invX = 1.0 / sumX;
            for (uint64_t d = 0; d < R; d++) {
                uint64_t idx = (o * R + d) * S + i;
                c->psi[idx] = X[idx] * invX;
            }
        }
    }
    for (uint64_t d = 0; d < R; d++) {
        for (uint64_t i = 0; i < S; i++) {
            double vdest = 0.0;
            for (uint64_t o = 0; o < R; o++) vdest += c->Vland[(o * R + d) * S + i];
            double invV = 1.0 / vdest;
            for (uint64_t o = 0; o < R; o++) {
                uint64_t idx = (o * R + d) * S + i;
                c->mu[idx] = c->Vland[idx] * invV;
            }
        }
    }

    memset(c->A, 0, M * STR * sizeof(double));
    memset(c->b, 0, STR * sizeof(double));

    const uint64_t off_w = 0, off_r = R, off_pS = 2 * R, off_pA = 2 * R + RS;
    const uint64_t off_Q = 2 * R + 2 * RS, off_Y = 2 * R + 3 * RS;

    c->A[0] = 1.0;
    for (uint64_t reg = 1; reg < R; reg++) {
        double *row = c->A + (off_w + reg) * STR;
        double Ltot = 0.0, coeff = 0.0;
        for (uint64_t i = 0; i < S; i++) {
            uint64_t idx = reg * S + i;
            Ltot += L[idx];
            coeff += L[idx] * c->sva[i] * c->sK[idx];
        }
        double invL = 1.0 / Ltot;
        coeff *= invL;
        row[off_w + reg] = -coeff;
        row[off_r + reg] = coeff;
        for (uint64_t i = 0; i < S; i++) row[off_Q + reg * S + i] = L[reg * S + i] * invL;
    }
    for (uint64_t reg = 0; reg < R; reg++) {
        double *row = c->A + (off_r + reg) * STR;
        double Ktot = 0.0, coeff = 0.0;
        for (uint64_t i = 0; i < S; i++) {
            uint64_t idx = reg * S + i;
            Ktot += K[idx];
            coeff += K[idx] * c->sva[i] * c->sL[idx];
        }
        double invK = 1.0 / Ktot;
        coeff *= invK;
        row[off_w + reg] = coeff;
        row[off_r + reg] = -coeff;
        for (uint64_t i = 0; i < S; i++) row[off_Q + reg * S + i] = K[reg * S + i] * invK;
    }
    for (uint64_t reg = 0; reg < R; reg++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t ri = reg * S + i;
            double *row = c->A + (off_pS + ri) * STR;
            double invValQ = 1.0 / (pS[ri] * Q[ri]);
            double invPS = 1.0 / pS[ri];
            row[off_pS + ri] = 1.0;
            row[off_w + reg] = -c->wL[ri] * invValQ;
            row[off_r + reg] = -c->rK[ri] * invValQ;
            for (uint64_t j = 0; j < S; j++) {
                uint64_t rj = reg * S + j;
                row[off_pA + rj] = -(pA[rj] * c->az[rj * S + i]) * invPS;
            }
        }
    }
    for (uint64_t d = 0; d < R; d++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t di = d * S + i, r_idx = off_pA + di;
            double *row = c->A + r_idx * STR;
            row[r_idx] = 1.0;
            double rhs = 0.0;
            for (uint64_t o = 0; o < R; o++) {
                uint64_t odi = (o * R + d) * S + i;
                double mv = c->mu[odi];
                row[off_pS + o * S + i] = -mv;
                rhs += mv * dv[odi];
            }
            c->b[r_idx] = rhs;
        }
    }
    for (uint64_t o = 0; o < R; o++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t oi = o * S + i, r_idx = off_Q + oi;
            double *row = c->A + r_idx * STR;
            double sa = c->sa[i];
            row[r_idx] = 1.0;
            row[off_pS + oi] = sa;
            double rhs = 0.0;
            for (uint64_t d = 0; d < R; d++) {
                uint64_t odi = (o * R + d) * S + i;
                double pv = c->psi[odi];
                uint64_t di = d * S + i;
                double pc = c->phiC[di];
                row[off_Y + d] -= pv * pc;
                row[off_pA + di] -= pv * (sa - pc);
                for (uint64_t j = 0; j < S; j++) row[off_Q + d * S + j] -= pv * c->phiZ[di * S + j];
                rhs -= sa * pv * dv[odi];
            }
            c->b[r_idx] = rhs;
        }
    }
    for (uint64_t d = 0; d < R; d++) {
        uint64_t r_idx = off_Y + d;
        double *row = c->A + r_idx * STR;
        double invY = 1.0 / Y[d];
        row[off_w + d] = -(w[d] * c->Lbar[d]) * invY;
        row[off_r + d] = -(r_fac[d] * c->Kbar[d]) * invY;
        double y_diag = 1.0, rhs = 0.0;
        for (uint64_t i = 0; i < S; i++) {
            double sa = c->sa[i], rtar_i = 0.0;
            for (uint64_t o = 0; o < R; o++) {
                uint64_t odi = (o * R + d) * S + i;
                double rt = c->Rtar[odi];
                rtar_i += rt;
                row[off_pS + o * S + i] -= rt * (1.0 - sa) * invY;
                rhs += (c->Vland[odi] - sa * rt) * dv[odi] * invY;
            }
            double rtar_y = rtar_i * invY;
            uint64_t di = d * S + i;
            double pc = c->phiC[di];
            y_diag -= rtar_y * pc;
            row[off_pA + di] -= rtar_y * (sa - pc);
            for (uint64_t j = 0; j < S; j++) row[off_Q + d * S + j] -= rtar_y * c->phiZ[di * S + j];
        }
        row[r_idx] = y_diag;
        c->b[r_idx] = rhs;
    }

    if (!lu_solve_neon(c)) return 0;

    memcpy(du_out, c->b, M * sizeof(double));
    const double *dw = du_out, *dr = du_out + off_r, *dpS = du_out + off_pS;
    const double *dpA = du_out + off_pA, *dQ = du_out + off_Q, *dY = du_out + off_Y;
    double *dL = du_out + M, *dK = dL + RS, *dX = dK + RS;

    for (uint64_t reg = 0; reg < R; reg++) {
        double diff_wr = dw[reg] - dr[reg];
        for (uint64_t i = 0; i < S; i++) {
            uint64_t idx = reg * S + i;
            double term = c->sva[i] * diff_wr;
            dL[idx] = dQ[idx] - c->sK[idx] * term;
            dK[idx] = dQ[idx] + c->sL[idx] * term;
        }
    }
    for (uint64_t d = 0; d < R; d++) {
        for (uint64_t i = 0; i < S; i++) {
            uint64_t di = d * S + i;
            double dD = c->phiC[di] * (dY[d] - dpA[di]);
            for (uint64_t j = 0; j < S; j++) dD += c->phiZ[di * S + j] * dQ[d * S + j];
            double sa = c->sa[i];
            for (uint64_t o = 0; o < R; o++) {
                uint64_t odi = (o * R + d) * S + i;
                dX[odi] = dD + sa * (dpA[di] - dpS[o * S + i] - dv[odi]);
            }
        }
    }
    return 1;
}

static int gragg_single(CgeCtx *c, uint64_t n_steps, double *dst_core) {
    const uint64_t N_ext = c->N_ext, RRS = c->RRS, M = c->M;
    double h = 1.0 / (double)n_steps;
    double h2 = 2.0 * h;

    double *up = c->u_prev, *uc = c->u_curr, *un = c->u_next;
    memcpy(up, c->u0_ext, N_ext * sizeof(double));
    vec_axpy_neon(uc, c->u0_ext, c->du0, N_ext, h);

    for (uint64_t k = 1; k < n_steps; k++) {
        vec_axpy_neon(c->vcur, c->v0, c->dv, RRS, (double)k * h);
        if (!assemble_and_solve(c, uc, c->vcur, c->dv, c->du)) return 0;
        vec_axpy_neon(un, up, c->du, N_ext, h2);
        double *tmp = up; up = uc; uc = un; un = tmp;
    }

    vec_axpy_neon(c->vcur, c->v0, c->dv, RRS, 1.0);
    if (!assemble_and_solve(c, uc, c->vcur, c->dv, c->du)) return 0;

    float64x2_t vh = vdupq_n_f64(h);
    float64x2_t vhalf = vdupq_n_f64(0.5);
    uint64_t i = 0;
    for (; i + 1 < M; i += 2) {
        float64x2_t s = vaddq_f64(vld1q_f64(uc + i), vld1q_f64(up + i));
        s = vfmaq_f64(s, vh, vld1q_f64(c->du + i));
        vst1q_f64(dst_core + i, vmulq_f64(s, vhalf));
    }
    if (i < M) dst_core[i] = 0.5 * (uc[i] + up[i] + h * c->du[i]);
    return 1;
}

static void lagrange_weights(const uint64_t *steps, int k, double *w) {
    double x[4];
    for (int i = 0; i < k; i++) x[i] = 1.0 / ((double)steps[i] * (double)steps[i]);
    for (int i = 0; i < k; i++) {
        double num = 1.0, den = 1.0;
        for (int j = 0; j < k; j++) {
            if (i != j) { num *= -x[j]; den *= (x[i] - x[j]); }
        }
        w[i] = num / den;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    uint64_t reps = 1;
    if (argc >= 4) {
        if (!parse_reps_strict(argv[3], &reps)) return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 2;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 64) { fclose(fp); return 2; }

    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return 6; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return 2; }
    fclose(fp);

    if (memcmp(buf, "CGESIL01", 8) != 0) { free(buf); return 2; }
    uint64_t hdr[7];
    memcpy(hdr, buf + 8, 56);
    CgeCtx c;
    memset(&c, 0, sizeof(c));
    c.R = hdr[0]; c.S = hdr[1]; c.n_scen = hdr[2]; c.euler_steps = hdr[4];
    c.g3[0] = hdr[5] & 0xFFFF; c.g3[1] = (hdr[5] >> 16) & 0xFFFF; c.g3[2] = (hdr[5] >> 32) & 0xFFFF;
    c.g4[0] = hdr[6] & 0xFFFF; c.g4[1] = (hdr[6] >> 16) & 0xFFFF;
    c.g4[2] = (hdr[6] >> 32) & 0xFFFF; c.g4[3] = (hdr[6] >> 48) & 0xFFFF;

    if (c.R < 2 || c.R > 32 || c.S < 1 || c.S > 32 || c.n_scen < 1 || c.n_scen > 1000 ||
        c.euler_steps < 1 || c.euler_steps > 1024) { free(buf); return 2; }
    for (int i = 0; i < 3; i++) if (c.g3[i] < 2 || c.g3[i] > 256 || (c.g3[i] & 1)) { free(buf); return 2; }
    if (c.g3[0] >= c.g3[1] || c.g3[1] >= c.g3[2]) { free(buf); return 2; }
    for (int i = 0; i < 4; i++) if (c.g4[i] < 2 || c.g4[i] > 256 || (c.g4[i] & 1)) { free(buf); return 2; }
    if (c.g4[0] >= c.g4[1] || c.g4[1] >= c.g4[2] || c.g4[2] >= c.g4[3]) { free(buf); return 2; }

    c.RS = c.R * c.S; c.RRS = c.R * c.R * c.S; c.RSS = c.R * c.S * c.S;
    c.M = 3 * c.R + 3 * c.RS; c.STRIDE = (c.M + 3) & ~3ULL; c.N_ext = c.M + 2 * c.RS + c.RRS;

    uint64_t expect = 64 + 8 * (3 * c.RS + c.RSS + (2 + c.n_scen) * c.RRS + 2 * c.S);
    if ((uint64_t)fsz != expect) { free(buf); return 2; }

    const double *p = (const double *)(buf + 64);
    c.L0 = p; p += c.RS; c.K0 = p; p += c.RS; c.Z0 = p; p += c.RSS;
    c.C0 = p; p += c.RS; c.X0 = p; p += c.RRS; c.T0 = p; p += c.RRS;
    c.sva = p; p += c.S; c.sa = p; p += c.S; c.T1_all = p;

    if (!validate_array(c.L0, c.RS, 1) || !validate_array(c.K0, c.RS, 1) ||
        !validate_array(c.Z0, c.RSS, 0) || !validate_array(c.C0, c.RS, 1) ||
        !validate_array(c.X0, c.RRS, 1) || !validate_array(c.T0, c.RRS, 1) ||
        !validate_array(c.sva, c.S, 1) || !validate_array(c.sa, c.S, 1) ||
        !validate_array(c.T1_all, c.n_scen * c.RRS, 1)) { free(buf); return 3; }

    c.Q0 = calloc(c.RS, sizeof(double)); c.Lbar = calloc(c.R, sizeof(double));
    c.Kbar = calloc(c.R, sizeof(double)); c.Y0 = calloc(c.R, sizeof(double));
    c.az = calloc(c.RSS, sizeof(double)); c.alpha = calloc(c.RS, sizeof(double));
    c.u0_ext = calloc(c.N_ext, sizeof(double)); c.v0 = calloc(c.RRS, sizeof(double));
    c.A = aligned_alloc(64, ((c.M * c.STRIDE * sizeof(double) + 63) & ~63ULL));
    c.b = aligned_alloc(64, ((c.STRIDE * sizeof(double) + 63) & ~63ULL));
    c.mult = aligned_alloc(64, ((c.STRIDE * sizeof(double) + 63) & ~63ULL));
    c.act = malloc(c.STRIDE * sizeof(double *));
    c.levels = malloc(c.N_ext * sizeof(double)); c.Tcur = malloc(c.RRS * sizeof(double));
    c.vcur = malloc(c.RRS * sizeof(double)); c.dv = malloc(c.RRS * sizeof(double));
    c.du0 = malloc(c.N_ext * sizeof(double)); c.du = malloc(c.N_ext * sizeof(double));
    c.u_prev = malloc(c.N_ext * sizeof(double)); c.u_curr = malloc(c.N_ext * sizeof(double));
    c.u_next = malloc(c.N_ext * sizeof(double)); c.g_acc = malloc(4 * c.STRIDE * sizeof(double));
    c.sL = malloc(c.RS * sizeof(double)); c.sK = malloc(c.RS * sizeof(double));
    c.wL = malloc(c.RS * sizeof(double)); c.rK = malloc(c.RS * sizeof(double));
    c.phiZ = malloc(c.RSS * sizeof(double)); c.phiC = malloc(c.RS * sizeof(double));
    c.mu = malloc(c.RRS * sizeof(double)); c.psi = malloc(c.RRS * sizeof(double));
    c.Vland = malloc(c.RRS * sizeof(double)); c.Rtar = malloc(c.RRS * sizeof(double));

    uint64_t out_bytes = 64 + 4 * c.n_scen * c.M * sizeof(double);
    uint8_t *out_buf = malloc(out_bytes);
    if (!c.Q0 || !c.Lbar || !c.Kbar || !c.Y0 || !c.az || !c.alpha || !c.u0_ext || !c.v0 ||
        !c.A || !c.b || !c.mult || !c.act || !c.levels || !c.Tcur || !c.vcur || !c.dv ||
        !c.du0 || !c.du || !c.u_prev || !c.u_curr || !c.u_next || !c.g_acc ||
        !c.sL || !c.sK || !c.wL || !c.rK || !c.phiZ || !c.phiC || !c.mu || !c.psi ||
        !c.Vland || !c.Rtar || !out_buf) {
        return 6;
    }
    double *out_data = (double *)(out_buf + 64);

    for (uint64_t r = 0; r < c.R; r++) {
        for (uint64_t i = 0; i < c.S; i++) {
            double q = 0.0;
            for (uint64_t s = 0; s < c.R; s++) q += c.X0[(r * c.R + s) * c.S + i];
            c.Q0[r * c.S + i] = q;
            c.Lbar[r] += c.L0[r * c.S + i];
            c.Kbar[r] += c.K0[r * c.S + i];
            c.Y0[r] += c.C0[r * c.S + i];
        }
    }
    for (uint64_t s = 0; s < c.R; s++) {
        for (uint64_t i = 0; i < c.S; i++) {
            uint64_t si = s * c.S + i;
            c.alpha[si] = c.C0[si] / c.Y0[s];
            for (uint64_t j = 0; j < c.S; j++) {
                uint64_t sji = (s * c.S + j) * c.S + i;
                c.az[sji] = c.Z0[sji] / c.Q0[si];
            }
        }
    }
    uint64_t off = 2 * c.R + 2 * c.RS;
    for (uint64_t i = 0; i < c.RS; i++) c.u0_ext[off++] = log(c.Q0[i]);
    for (uint64_t i = 0; i < c.R; i++) c.u0_ext[off++] = log(c.Y0[i]);
    for (uint64_t i = 0; i < c.RS; i++) c.u0_ext[off++] = log(c.L0[i]);
    for (uint64_t i = 0; i < c.RS; i++) c.u0_ext[off++] = log(c.K0[i]);
    for (uint64_t i = 0; i < c.RRS; i++) c.u0_ext[off++] = log(c.X0[i]);
    for (uint64_t i = 0; i < c.RRS; i++) c.v0[i] = log(c.T0[i]);

    double w3[3], w4[4];
    lagrange_weights(c.g3, 3, w3);
    lagrange_weights(c.g4, 4, w4);
    float64x2_t vw3_0 = vdupq_n_f64(w3[0]), vw3_1 = vdupq_n_f64(w3[1]), vw3_2 = vdupq_n_f64(w3[2]);
    float64x2_t vw4_0 = vdupq_n_f64(w4[0]), vw4_1 = vdupq_n_f64(w4[1]), vw4_2 = vdupq_n_f64(w4[2]), vw4_3 = vdupq_n_f64(w4[3]);

    // === TIMED COMPUTE-ONLY LOOP ===
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();
    uint64_t blk = c.n_scen * c.M;

    for (uint64_t rep = 0; rep < reps; rep++) {
        for (uint64_t sc = 0; sc < c.n_scen; sc++) {
            const double *T1 = c.T1_all + sc * c.RRS;
            for (uint64_t i = 0; i < c.RRS; i++) c.dv[i] = log(T1[i]) - c.v0[i];

            if (!assemble_and_solve(&c, c.u0_ext, c.v0, c.dv, c.du0)) return 7;

            double *oj = out_data + sc * c.M;
            double *oe = out_data + blk + sc * c.M;
            double *og3 = out_data + 2 * blk + sc * c.M;
            double *og4 = out_data + 3 * blk + sc * c.M;

            vec_axpy_neon(oj, c.u0_ext, c.du0, c.M, 1.0);

            double he = 1.0 / (double)c.euler_steps;
            vec_axpy_neon(c.u_curr, c.u0_ext, c.du0, c.N_ext, he);
            for (uint64_t k = 1; k < c.euler_steps; k++) {
                vec_axpy_neon(c.vcur, c.v0, c.dv, c.RRS, (double)k * he);
                if (!assemble_and_solve(&c, c.u_curr, c.vcur, c.dv, c.du)) return 7;
                vec_axpy_neon(c.u_curr, c.u_curr, c.du, c.N_ext, he);
            }
            memcpy(oe, c.u_curr, c.M * sizeof(double));

            double *s0 = c.g_acc, *s1 = c.g_acc + c.STRIDE;
            double *s2 = c.g_acc + 2 * c.STRIDE, *s3 = c.g_acc + 3 * c.STRIDE;
            if (!gragg_single(&c, c.g3[0], s0)) return 7;
            if (!gragg_single(&c, c.g3[1], s1)) return 7;
            if (!gragg_single(&c, c.g3[2], s2)) return 7;
            uint64_t i = 0;
            for (; i + 1 < c.M; i += 2) {
                float64x2_t acc = vmulq_f64(vld1q_f64(s0 + i), vw3_0);
                acc = vfmaq_f64(acc, vld1q_f64(s1 + i), vw3_1);
                acc = vfmaq_f64(acc, vld1q_f64(s2 + i), vw3_2);
                vst1q_f64(og3 + i, acc);
            }
            if (i < c.M) og3[i] = w3[0] * s0[i] + w3[1] * s1[i] + w3[2] * s2[i];

            if (c.g4[0] == c.g3[1]) {
                memcpy(s0, s1, c.M * sizeof(double));
            } else {
                if (!gragg_single(&c, c.g4[0], s0)) return 7;
            }
            if (!gragg_single(&c, c.g4[1], s1)) return 7;
            if (!gragg_single(&c, c.g4[2], s2)) return 7;
            if (!gragg_single(&c, c.g4[3], s3)) return 7;
            i = 0;
            for (; i + 1 < c.M; i += 2) {
                float64x2_t acc = vmulq_f64(vld1q_f64(s0 + i), vw4_0);
                acc = vfmaq_f64(acc, vld1q_f64(s1 + i), vw4_1);
                acc = vfmaq_f64(acc, vld1q_f64(s2 + i), vw4_2);
                acc = vfmaq_f64(acc, vld1q_f64(s3 + i), vw4_3);
                vst1q_f64(og4 + i, acc);
            }
            if (i < c.M) og4[i] = w4[0] * s0[i] + w4[1] * s1[i] + w4[2] * s2[i] + w4[3] * s3[i];
        }
    }
    uint64_t ticks = read_cntvct() - t0;

    memcpy(out_buf, "CGEOUT01", 8);
    uint64_t ohdr[7] = {c.R, c.S, c.n_scen, c.M, reps, ticks, freq};
    memcpy(out_buf + 8, ohdr, 56);

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) return 4;
    if (fwrite(out_buf, 1, out_bytes, fo) != out_bytes) { fclose(fo); return 5; }
    fclose(fo);

    double ms = 1000.0 * (double)ticks / (double)freq;
    printf("cge_c_simd: scenarios=%llu reps=%llu compute_ms=%.9f\n",
           (unsigned long long)c.n_scen, (unsigned long long)reps, ms);
    return 0;
}
