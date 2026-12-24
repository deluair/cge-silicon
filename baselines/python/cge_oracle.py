#!/usr/bin/env python3
"""Independent Python Nonlinear CGE Oracle (scipy.optimize.root) & GEMPACK Reference Solver.

Implements:
  1. Exact Full Nonlinear GTAP-style CGE Equilibrium solved directly via scipy.optimize.root
     (Powell hybrid / Trust-Region Newton) with zero linearization.
  2. Exact GEMPACK-style Linearized Multi-Step Integration:
       - Johansen (1-step linearized)
       - Euler (N-step midpoint/forward integration in log-levels)
       - Gragg (N1, N2, N3 modified midpoint + Richardson Extrapolation eliminating O(h^2) & O(h^4))
  3. Exact Walras' Law closure check (dropped USA labor market clearing residual),
     Hicksian Equivalent Variation (%EV), and Terms of Trade (%ToT).
"""

from __future__ import annotations

import pathlib
import struct
import time

import numpy as np
from scipy.optimize import root

BIN_MAGIC = b"CGESIL01"


def load_cge_binary(path: pathlib.Path) -> dict:
    """Load packed binary CGE input payload."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("Payload shorter than 64-byte header")
    magic, R, S, n_scen, mode_flags, euler_steps, g3_packed, g4_packed = struct.unpack("<8sQQQQQQQ", raw[:64])
    if magic != BIN_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    g1 = g3_packed & 0xFFFF
    g2 = (g3_packed >> 16) & 0xFFFF
    g3 = (g3_packed >> 32) & 0xFFFF
    m1 = g4_packed & 0xFFFF
    m2 = (g4_packed >> 16) & 0xFFFF
    m3 = (g4_packed >> 32) & 0xFFFF
    m4 = (g4_packed >> 48) & 0xFFFF

    off = 64

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=cnt, offset=off).reshape(shape).copy()
        off += cnt * 8
        return arr

    L0 = take((R, S))
    K0 = take((R, S))
    Z0 = take((R, S, S))
    C0 = take((R, S))
    X0 = take((R, R, S))
    T0 = take((R, R, S))
    sigma_va = take((S,))
    sigma_a = take((S,))
    T1_all = take((n_scen, R, R, S))
    if off != len(raw):
        raise ValueError(f"Unexpected trailing bytes: expected {off}, got {len(raw)}")

    return {
        "R": R,
        "S": S,
        "n_scenarios": n_scen,
        "mode_flags": mode_flags,
        "euler_steps": euler_steps,
        "gragg3_steps": (g1, g2, g3),
        "gragg4_steps": (m1, m2, m3, m4),
        "L0": L0,
        "K0": K0,
        "Z0": Z0,
        "C0": C0,
        "X0": X0,
        "T0": T0,
        "sigma_va": sigma_va,
        "sigma_a": sigma_a,
        "T1_all": T1_all,
    }


class CGEModel:
    """GTAP-style Multi-Region Multi-Sector CGE Model (CES VA, Leontief top, Armington trade)."""

    def __init__(self, data: dict) -> None:
        self.R = int(data["R"])
        self.S = int(data["S"])
        self.M = 3 * self.R + 3 * self.R * self.S  # 126 for 6x6
        self.L0 = data["L0"].astype(np.float64)
        self.K0 = data["K0"].astype(np.float64)
        self.Z0 = data["Z0"].astype(np.float64)
        self.C0 = data["C0"].astype(np.float64)
        self.X0 = data["X0"].astype(np.float64)
        self.T0 = data["T0"].astype(np.float64)
        self.sigma_va = data["sigma_va"].astype(np.float64)
        self.sigma_a = data["sigma_a"].astype(np.float64)

        # Calibrated baseline levels and fixed technology/preference shares
        self.Q0 = self.X0.sum(axis=1)  # (R, S)
        self.D0 = (self.T0 * self.X0).sum(axis=0)  # (R, S) market-price absorption
        self.VA0 = self.L0 + self.K0  # (R, S)
        self.Lbar = self.L0.sum(axis=1)  # (R,)
        self.Kbar = self.K0.sum(axis=1)  # (R,)
        self.Y0 = self.C0.sum(axis=1)  # (R,)
        self.tar0 = ((self.T0 - 1.0) * self.X0).sum(axis=(0, 2))  # (R,) destination tariff rev
        self.B0 = self.Y0 - (self.Lbar + self.Kbar + self.tar0)  # (R,) fixed CA deficit (sum = 0)

        self.a_va = self.VA0 / self.Q0  # (R, S)
        self.a_z = self.Z0 / self.Q0[:, None, :]  # (R, j, i)
        self.beta_L = self.L0 / self.VA0  # (R, S)
        self.beta_K = self.K0 / self.VA0  # (R, S)
        self.gamma = (self.T0 * self.X0) / self.D0[None, :, :]  # (r, s, i)
        self.alpha = self.C0 / self.Y0[:, None]  # (R, S)

        # Extended state layout:
        #   u[0 : M]                  = [ln w (R), ln r (R), ln pS (RS), ln pA (RS), ln Q (RS), ln Y (R)]
        #   u[M : M+RS]               = ln L (RS)
        #   u[M+RS : M+2RS]           = ln K (RS)
        #   u[M+2RS : M+2RS+RRS]      = ln X (RRS)
        self.N_ext = self.M + 2 * self.R * self.S + self.R * self.R * self.S

        self.u0_core = np.concatenate([
            np.zeros(self.R),  # ln w0 = 0
            np.zeros(self.R),  # ln r0 = 0
            np.zeros(self.R * self.S),  # ln pS0 = 0
            np.zeros(self.R * self.S),  # ln pA0 = 0
            np.log(self.Q0).ravel(),
            np.log(self.Y0),
        ])
        self.u0_ext = np.concatenate([
            self.u0_core,
            np.log(self.L0).ravel(),
            np.log(self.K0).ravel(),
            np.log(self.X0).ravel(),
        ])
        self.v0 = np.log(self.T0)

    def unpack_core(self, u: np.ndarray) -> tuple[np.ndarray, ...]:
        R, S = self.R, self.S
        RS = R * S
        w = np.exp(u[0:R])
        r = np.exp(u[R : 2 * R])
        pS = np.exp(u[2 * R : 2 * R + RS]).reshape(R, S)
        pA = np.exp(u[2 * R + RS : 2 * R + 2 * RS]).reshape(R, S)
        Q = np.exp(u[2 * R + 2 * RS : 2 * R + 3 * RS]).reshape(R, S)
        Y = np.exp(u[2 * R + 3 * RS : 3 * R + 3 * RS])
        return w, r, pS, pA, Q, Y

    def nonlinear_residuals(self, u: np.ndarray, T1: np.ndarray, b0_index: str = "w_USA") -> np.ndarray:
        """Exact nonlinear equilibrium equations F(u; T1) = 0 (dimension M = 126).

        `b0_index` selects the price/wage unit in which exogenous current-account transfers `B0`
        are held fixed:
          - "w_USA"       : fixed in USA wage units (w[0] = 1, baseline numeraire)
          - "w_CHN"       : indexed to CHN wage w[1]
          - "w_ROW"       : indexed to ROW wage w[-1]
          - "w_Lweighted" : indexed to global labor-income-weighted wage sum(w*Lbar)/sum(Lbar)
        """
        w, r, pS, pA, Q, Y = self.unpack_core(u)

        # CES Value-Added price and factor demands
        one_minus_sva = 1.0 - self.sigma_va[None, :]
        pVA = (
            self.beta_L * (w[:, None] ** one_minus_sva)
            + self.beta_K * (r[:, None] ** one_minus_sva)
        ) ** (1.0 / one_minus_sva)
        L = self.a_va * Q * self.beta_L * ((pVA / w[:, None]) ** self.sigma_va[None, :])
        K = self.a_va * Q * self.beta_K * ((pVA / r[:, None]) ** self.sigma_va[None, :])

        # Armington composite price & bilateral trade demands
        T_rel = T1 / self.T0  # (r, s, i)
        pM = pS[:, None, :] * T_rel  # landed normalized price
        one_minus_sa = 1.0 - self.sigma_a[None, None, :]
        pA_rhs = (np.sum(self.gamma * (pM ** one_minus_sa), axis=0)) ** (1.0 / (1.0 - self.sigma_a[None, :]))

        # Total composite Armington demand D[s, i]
        D = np.einsum("sji,si->sj", self.a_z, Q) + (self.alpha * Y[:, None]) / pA
        X = (self.gamma / self.T0) * ((pA[None, :, :] / pM) ** self.sigma_a[None, None, :]) * D[None, :, :]

        # Block 1: Labor clearing (row 0 replaced by numeraire u_w0 = 0)
        res_L = (L.sum(axis=1) - self.Lbar) / self.Lbar
        res_L[0] = u[0]  # numeraire w_0 = 1

        # Block 2: Capital clearing
        res_K = (K.sum(axis=1) - self.Kbar) / self.Kbar

        # Block 3: Zero profit
        unit_cost = self.a_va * pVA + np.einsum("rji,rj->ri", self.a_z, pA)
        res_zp = (pS - unit_cost) / pS

        # Block 4: Armington composite price
        res_pA = (pA - pA_rhs) / pA

        # Block 5: Commodity market clearing
        res_Q = (Q - X.sum(axis=1)) / Q

        # Block 6: Regional income balance (B0 indexed per b0_index)
        if b0_index == "w_USA":
            b0_scale = w[0]
        elif b0_index == "w_CHN":
            b0_scale = w[1]
        elif b0_index == "w_ROW":
            b0_scale = w[-1]
        elif b0_index == "w_Lweighted":
            b0_scale = float(np.sum(w * self.Lbar) / np.sum(self.Lbar))
        else:
            raise ValueError(f"Unknown b0_index: {b0_index!r}")

        tar_rev = np.sum((T1 - 1.0) * pS[:, None, :] * X, axis=(0, 2))
        res_Y = (Y - (w * self.Lbar + r * self.Kbar + tar_rev + b0_scale * self.B0)) / Y

        return np.concatenate([
            res_L,
            res_K,
            res_zp.ravel(),
            res_pA.ravel(),
            res_Q.ravel(),
            res_Y,
        ])

    def walras_residual(self, u: np.ndarray, T1: np.ndarray) -> float:
        """Evaluate the dropped Walras' Law equation (USA Labor market clearing relative error)."""
        w, r, _, _, Q, _ = self.unpack_core(u)
        one_minus_sva = 1.0 - self.sigma_va[None, :]
        pVA = (
            self.beta_L * (w[:, None] ** one_minus_sva)
            + self.beta_K * (r[:, None] ** one_minus_sva)
        ) ** (1.0 / one_minus_sva)
        L0_dem = np.sum(self.a_va[0] * Q[0] * self.beta_L[0] * ((pVA[0] / w[0]) ** self.sigma_va))
        return float(abs(L0_dem - self.Lbar[0]) / self.Lbar[0])

    def solve_nonlinear_exact(self, T1: np.ndarray, b0_index: str = "w_USA") -> tuple[np.ndarray, float, float]:
        """Solve exact nonlinear CGE equilibrium via scipy.optimize.root."""
        sol = root(self.nonlinear_residuals, self.u0_core.copy(), args=(T1, b0_index), method="hybr", tol=1e-14)
        if not sol.success:
            sol = root(self.nonlinear_residuals, sol.x, args=(T1, b0_index), method="lm", tol=1e-14)
        max_res = float(np.max(np.abs(self.nonlinear_residuals(sol.x, T1, b0_index))))
        walras = self.walras_residual(sol.x, T1)
        return sol.x, max_res, walras

    def numeraire_sensitivity(self, T1: np.ndarray, regions: list[str]) -> dict[str, dict]:
        """Solve exact nonlinear CGE across four B0 numeraire indexation closures."""
        out: dict[str, dict] = {}
        for mode in ("w_USA", "w_CHN", "w_ROW", "w_Lweighted"):
            u_nl, max_res, walras = self.solve_nonlinear_exact(T1, b0_index=mode)
            ev_pct, tot_pct = self.compute_welfare_tot(u_nl)
            out[mode] = {
                "max_nl_residual": max_res,
                "walras_residual": walras,
                "ev_pct": {reg: round(float(ev_pct[i]), 6) for i, reg in enumerate(regions)},
                "tot_pct": {reg: round(float(tot_pct[i]), 6) for i, reg in enumerate(regions)},
            }
        return out

    def linearized_rhs_and_derivative(self, u_ext: np.ndarray, v: np.ndarray, dv: np.ndarray) -> np.ndarray:
        """Assemble exact Jacobian A(X, T) * du = B(X, T) * dv, solve via LU, return du_ext.

        Uses ONLY current levels exp(u_ext) and exp(v) — zero pow(), zero log()!
        """
        R, S, M = self.R, self.S, self.M
        RS = R * S
        RRS = R * R * S

        # Unpack levels via exp()
        levels = np.exp(u_ext)
        w = levels[0:R]
        r = levels[R : 2 * R]
        pS = levels[2 * R : 2 * R + RS].reshape(R, S)
        pA = levels[2 * R + RS : 2 * R + 2 * RS].reshape(R, S)
        Q = levels[2 * R + 2 * RS : 2 * R + 3 * RS].reshape(R, S)
        Y = levels[2 * R + 3 * RS : M]
        L = levels[M : M + RS].reshape(R, S)
        K = levels[M + RS : M + 2 * RS].reshape(R, S)
        X = levels[M + 2 * RS : M + 2 * RS + RRS].reshape(R, R, S)
        T = np.exp(v)  # (R, R, S)

        # Derived shares at current state
        wL = w[:, None] * L
        rK = r[:, None] * K
        va_val = wL + rK
        sL = wL / va_val
        sK = rK / va_val

        # Intermediate & final Armington demand shares
        Z_cur = self.a_z * Q[:, None, :]  # (s, j, i)
        C_cur = (self.alpha * Y[:, None]) / pA  # (s, i)
        D_cur = Z_cur.sum(axis=2) + C_cur  # (s, i)
        phi_Z = Z_cur / D_cur[:, :, None]  # (s, i, j): share of sector j's interm demand in D[s,i]
        phi_C = C_cur / D_cur  # (s, i)

        # Bilateral trade value & quantity shares
        V_land = pS[:, None, :] * T * X  # (r, s, i)
        R_tar = pS[:, None, :] * (T - 1.0) * X  # (r, s, i)
        V_dest = V_land.sum(axis=0)  # (s, i)
        mu = V_land / V_dest[None, :, :]  # (r, s, i)
        psi = X / X.sum(axis=1, keepdims=True)  # (r, s, i)

        A = np.zeros((M, M), dtype=np.float64)
        b = np.zeros(M, dtype=np.float64)

        off_w = 0
        off_r = R
        off_pS = 2 * R
        off_pA = 2 * R + RS
        off_Q = 2 * R + 2 * RS
        off_Y = 2 * R + 3 * RS

        # Block 1: Labor market clearing (row 0 = numeraire dw_0 = 0)
        A[0, 0] = 1.0
        Ltot = L.sum(axis=1)
        l_coeff = (L * self.sigma_va[None, :] * sK).sum(axis=1) / Ltot
        for reg in range(1, R):
            A[off_w + reg, off_w + reg] = -l_coeff[reg]
            A[off_w + reg, off_r + reg] = l_coeff[reg]
            A[off_w + reg, off_Q + reg * S : off_Q + (reg + 1) * S] = L[reg] / Ltot[reg]

        # Block 2: Capital market clearing
        Ktot = K.sum(axis=1)
        k_coeff = (K * self.sigma_va[None, :] * sL).sum(axis=1) / Ktot
        for reg in range(R):
            A[off_r + reg, off_w + reg] = k_coeff[reg]
            A[off_r + reg, off_r + reg] = -k_coeff[reg]
            A[off_r + reg, off_Q + reg * S : off_Q + (reg + 1) * S] = K[reg] / Ktot[reg]

        # Block 3: Zero profit in production (vectorized)
        pS_rows = np.arange(off_pS, off_pS + RS)
        A[pS_rows, pS_rows] = 1.0
        val_Q = pS * Q
        reg_idx = np.repeat(np.arange(R), S)
        A[pS_rows, off_w + reg_idx] = -(wL / val_Q).ravel()
        A[pS_rows, off_r + reg_idx] = -(rK / val_Q).ravel()
        for reg in range(R):
            r0 = off_pS + reg * S
            c0 = off_pA + reg * S
            # A[r0+i, c0+j] = -(pA[reg, j] * a_z[reg, j, i]) / pS[reg, i]
            A[r0 : r0 + S, c0 : c0 + S] = -(pA[reg, :, None] * self.a_z[reg]).T / pS[reg, :, None]

        # Block 4: Armington composite price (vectorized)
        pA_rows = np.arange(off_pA, off_pA + RS)
        A[pA_rows, pA_rows] = 1.0
        for dest in range(R):
            r0 = off_pA + dest * S
            for orig in range(R):
                c0 = off_pS + orig * S
                A[r0 : r0 + S, c0 : c0 + S] = -np.diag(mu[orig, dest])
        b[off_pA : off_pA + RS] = (mu * dv).sum(axis=0).ravel()

        # Block 5: Commodity market clearing (vectorized)
        Q_rows = np.arange(off_Q, off_Q + RS)
        A[Q_rows, Q_rows] = 1.0
        A[Q_rows, pS_rows] = np.tile(self.sigma_a, R)
        # -psi[orig, dest, i] * phi_Z[dest, i, j]
        A_QQ = -np.einsum("rsi,sij->risj", psi, phi_Z).reshape(RS, RS)
        A[off_Q : off_Q + RS, off_Q : off_Q + RS] += A_QQ
        A[off_Q : off_Q + RS, off_Y : off_Y + R] = -(psi * phi_C[None, :, :]).transpose(0, 2, 1).reshape(RS, R)
        A_QpA = -(psi * (self.sigma_a[None, None, :] - phi_C[None, :, :]))
        for orig in range(R):
            r0 = off_Q + orig * S
            for dest in range(R):
                c0 = off_pA + dest * S
                A[r0 : r0 + S, c0 : c0 + S] = np.diag(A_QpA[orig, dest])
        b[off_Q : off_Q + RS] = -(self.sigma_a[None, None, :] * psi * dv).sum(axis=1).ravel()

        # Block 6: Regional income balance (vectorized)
        inv_Y = 1.0 / Y
        Y_rows = np.arange(off_Y, off_Y + R)
        A[Y_rows, np.arange(R)] = -(w * self.Lbar) * inv_Y
        A[Y_rows, R + np.arange(R)] = -(r * self.Kbar) * inv_Y
        A[off_Y : off_Y + R, off_pS : off_pS + RS] = -(
            R_tar * (1.0 - self.sigma_a[None, None, :])
        ).transpose(1, 0, 2).reshape(R, RS) * inv_Y[:, None]
        rtar_dest = R_tar.sum(axis=0)  # (R, S)
        rtar_y = rtar_dest * inv_Y[:, None]
        A[Y_rows, Y_rows] = 1.0 - (rtar_y * phi_C).sum(axis=1)
        for dest in range(R):
            row = off_Y + dest
            A[row, off_pA + dest * S : off_pA + (dest + 1) * S] = -rtar_y[dest] * (self.sigma_a - phi_C[dest])
            A[row, off_Q + dest * S : off_Q + (dest + 1) * S] = -(rtar_y[dest, :, None] * phi_Z[dest]).sum(axis=0)
        b[off_Y : off_Y + R] = ((V_land - self.sigma_a[None, None, :] * R_tar) * dv).sum(axis=(0, 2)) * inv_Y

        du_core = np.linalg.solve(A, b)

        # Compute explicit auxiliary log-derivatives d(ln L), d(ln K), d(ln X)
        dw = du_core[off_w : off_w + R]
        dr = du_core[off_r : off_r + R]
        dpS = du_core[off_pS : off_pS + RS].reshape(R, S)
        dpA = du_core[off_pA : off_pA + RS].reshape(R, S)
        dQ = du_core[off_Q : off_Q + RS].reshape(R, S)
        dY = du_core[off_Y : off_Y + R]

        dL = dQ - self.sigma_va[None, :] * sK * (dw[:, None] - dr[:, None])
        dK = dQ + self.sigma_va[None, :] * sL * (dw[:, None] - dr[:, None])

        dD = np.einsum("sij,sj->si", phi_Z, dQ) + phi_C * (dY[:, None] - dpA)
        dX = dD[None, :, :] + self.sigma_a[None, None, :] * (dpA[None, :, :] - dpS[:, None, :] - dv)

        return np.concatenate([du_core, dL.ravel(), dK.ravel(), dX.ravel()])

    def solve_johansen(self, T1: np.ndarray) -> np.ndarray:
        """1-step Johansen linearized equilibrium (returns log-levels u_core)."""
        v0 = np.log(self.T0)
        dv = np.log(T1) - v0
        du = self.linearized_rhs_and_derivative(self.u0_ext, v0, dv)
        return (self.u0_ext + du)[: self.M]

    def solve_euler(self, T1: np.ndarray, n_steps: int) -> np.ndarray:
        """N-step Euler integration in log-levels (returns u_core)."""
        v0 = np.log(self.T0)
        dv = np.log(T1) - v0
        h = 1.0 / n_steps
        u = self.u0_ext.copy()
        for k in range(n_steps):
            v_k = v0 + (k * h) * dv
            du = self.linearized_rhs_and_derivative(u, v_k, dv)
            u = u + h * du
        return u[: self.M]

    def solve_gragg_single(self, T1: np.ndarray, n_steps: int) -> np.ndarray:
        """Single Gragg modified midpoint pass with N even substeps (returns u_core)."""
        v0 = np.log(self.T0)
        dv = np.log(T1) - v0
        h = 1.0 / n_steps
        u_prev = self.u0_ext.copy()
        du0 = self.linearized_rhs_and_derivative(u_prev, v0, dv)
        u_curr = u_prev + h * du0
        for k in range(1, n_steps):
            v_k = v0 + (k * h) * dv
            du_k = self.linearized_rhs_and_derivative(u_curr, v_k, dv)
            u_next = u_prev + (2.0 * h) * du_k
            u_prev = u_curr
            u_curr = u_next
        du_n = self.linearized_rhs_and_derivative(u_curr, v0 + dv, dv)
        u_smooth = 0.5 * (u_curr + u_prev + h * du_n)
        return u_smooth[: self.M]

    def solve_gragg_extrap(self, T1: np.ndarray, steps: tuple[int, ...]) -> np.ndarray:
        """GEMPACK-style Gragg Richardson Extrapolation for arbitrary 3- or 4-level step schedules."""
        gs = [self.solve_gragg_single(T1, n) for n in steps]
        xs = [1.0 / (n * n) for n in steps]
        out = np.zeros(self.M, dtype=np.float64)
        for i in range(len(steps)):
            num, den = 1.0, 1.0
            for j in range(len(steps)):
                if i != j:
                    num *= -xs[j]
                    den *= xs[i] - xs[j]
            out += (num / den) * gs[i]
        return out

    @staticmethod
    def _lagrange_weights(steps: tuple[int, ...]) -> list[float]:
        xs = [1.0 / (n * n) for n in steps]
        w: list[float] = []
        for i in range(len(steps)):
            num, den = 1.0, 1.0
            for j in range(len(steps)):
                if i != j:
                    num *= -xs[j]
                    den *= xs[i] - xs[j]
            w.append(num / den)
        return w

    def _gragg_single_with_du0(self, dv: np.ndarray, du0: np.ndarray, n_steps: int) -> np.ndarray:
        """Single Gragg modified midpoint pass reusing cached du0 (exact n_steps LU solves)."""
        v0 = self.v0
        h = 1.0 / n_steps
        u_prev = self.u0_ext.copy()
        u_curr = u_prev + h * du0
        for k in range(1, n_steps):
            v_k = v0 + (k * h) * dv
            du_k = self.linearized_rhs_and_derivative(u_curr, v_k, dv)
            u_next = u_prev + (2.0 * h) * du_k
            u_prev = u_curr
            u_curr = u_next
        du_n = self.linearized_rhs_and_derivative(u_curr, v0 + dv, dv)
        return (0.5 * (u_curr + u_prev + h * du_n))[: self.M]

    def solve_all_four_matched(
        self,
        T1: np.ndarray,
        euler_steps: int,
        gragg3_steps: tuple[int, int, int],
        gragg4_steps: tuple[int, int, int, int],
        w3: list[float] | None = None,
        w4: list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run all 4 linearized methods with exact workload parity to native binaries (56 LU solves/scen).

        Reuses the initial baseline derivative `du0` across Johansen, Euler, Gragg-3, and Gragg-4,
        and reuses the shared `g4[0] == g3[1]` modified-midpoint pass (1,120 LU solves / 20 scenarios).
        """
        if w3 is None:
            w3 = self._lagrange_weights(gragg3_steps)
        if w4 is None:
            w4 = self._lagrange_weights(gragg4_steps)

        v0 = self.v0
        dv = np.log(T1) - v0
        du0 = self.linearized_rhs_and_derivative(self.u0_ext, v0, dv)

        # 1. Johansen
        u_joh = (self.u0_ext + du0)[: self.M]

        # 2. Euler (reusing du0 for k = 0)
        he = 1.0 / euler_steps
        u_eul = self.u0_ext + he * du0
        for k in range(1, euler_steps):
            du_k = self.linearized_rhs_and_derivative(u_eul, v0 + (k * he) * dv, dv)
            u_eul = u_eul + he * du_k
        u_eul_core = u_eul[: self.M]

        # 3. Gragg-3
        s0 = self._gragg_single_with_du0(dv, du0, gragg3_steps[0])
        s1 = self._gragg_single_with_du0(dv, du0, gragg3_steps[1])
        s2 = self._gragg_single_with_du0(dv, du0, gragg3_steps[2])
        u_g3 = w3[0] * s0 + w3[1] * s1 + w3[2] * s2

        # 4. Gragg-4 (reuse s1 if g4[0] == g3[1])
        g4_0 = s1 if gragg4_steps[0] == gragg3_steps[1] else self._gragg_single_with_du0(dv, du0, gragg4_steps[0])
        g4_1 = self._gragg_single_with_du0(dv, du0, gragg4_steps[1])
        g4_2 = self._gragg_single_with_du0(dv, du0, gragg4_steps[2])
        g4_3 = self._gragg_single_with_du0(dv, du0, gragg4_steps[3])
        u_g4 = w4[0] * g4_0 + w4[1] * g4_1 + w4[2] * g4_2 + w4[3] * g4_3

        return u_joh, u_eul_core, u_g3, u_g4

    def compute_welfare_tot(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact Hicksian Equivalent Variation (%EV) and Terms-of-Trade (%ToT) per region."""
        _, _, pS, pA, _, Y = self.unpack_core(u)
        # Cobb-Douglas exact CPI
        cpi = np.prod(pA ** self.alpha, axis=1)
        ev_pct = 100.0 * ((Y / cpi) / self.Y0 - 1.0)

        # Terms of Trade: Laspeyres export price index / import price index (ex-domestic)
        R = self.R
        tot_pct = np.zeros(R, dtype=np.float64)
        for reg in range(R):
            exp_num, exp_den = 0.0, 0.0
            imp_num, imp_den = 0.0, 0.0
            for other in range(R):
                if other == reg:
                    continue
                exp_num += float(np.sum(pS[reg] * self.X0[reg, other]))
                exp_den += float(np.sum(self.X0[reg, other]))
                imp_num += float(np.sum(pS[other] * self.X0[other, reg]))
                imp_den += float(np.sum(self.X0[other, reg]))
            p_exp = exp_num / exp_den
            p_imp = imp_num / imp_den
            tot_pct[reg] = 100.0 * (p_exp / p_imp - 1.0)
        return ev_pct, tot_pct


def main() -> None:
    bin_path = pathlib.Path(__file__).resolve().parent.parent.parent / "data" / "cge_oecd_icio_2020.bin"
    data = load_cge_binary(bin_path)
    model = CGEModel(data)
    T1_all = data["T1_all"]

    t0 = time.perf_counter()
    max_nl_res = 0.0
    max_walras = 0.0
    max_err_joh = 0.0
    max_err_eul8 = 0.0
    max_err_gragg246 = 0.0
    max_err_gragg4812 = 0.0

    for sc in range(data["n_scenarios"]):
        T1 = T1_all[sc]
        u_nl, nl_res, walras = model.solve_nonlinear_exact(T1)
        u_joh = model.solve_johansen(T1)
        u_eul = model.solve_euler(T1, 8)
        u_g246 = model.solve_gragg_extrap(T1, (2, 4, 6))
        u_g4 = model.solve_gragg_extrap(T1, data["gragg4_steps"])

        err_j = float(np.max(np.abs(u_joh - u_nl)))
        err_e = float(np.max(np.abs(u_eul - u_nl)))
        err_g246 = float(np.max(np.abs(u_g246 - u_nl)))
        err_g4 = float(np.max(np.abs(u_g4 - u_nl)))

        max_nl_res = max(max_nl_res, nl_res)
        max_walras = max(max_walras, walras)
        max_err_joh = max(max_err_joh, err_j)
        max_err_eul8 = max(max_err_eul8, err_e)
        max_err_gragg246 = max(max_err_gragg246, err_g246)
        max_err_gragg4812 = max(max_err_gragg4812, err_g4)

        if sc in (4, 9, 14, 19):
            ev, tot = model.compute_welfare_tot(u_g4)
            print(
                f"Scen {sc:2d}: Joh={err_j:.3e} | Eul8={err_e:.3e} | Gragg(2-4-6)={err_g246:.3e} | "
                f"Gragg(4-8-12-16)={err_g4:.3e} | Walras={walras:.3e}"
            )
            print("   EV% :", np.round(ev, 4))
            print("   ToT%:", np.round(tot, 4))

    elapsed = time.perf_counter() - t0
    print("\n=== 20-SCENARIO ORACLE SUMMARY ===")
    print(f"Max nonlinear residual (scipy.root): {max_nl_res:.3e}")
    print(f"Max Walras closure residual        : {max_walras:.3e}")
    print(f"Max error Johansen (1-step)        : {max_err_joh:.3e}")
    print(f"Max error Euler (8-step)           : {max_err_eul8:.3e}")
    print(f"Max error Gragg (2-4-6)            : {max_err_gragg246:.3e}")
    print(f"Max error Gragg (4-8-12-16)        : {max_err_gragg4812:.3e}")
    print(f"Total Python oracle elapsed        : {elapsed * 1000:.2f} ms")


if __name__ == "__main__":
    main()
