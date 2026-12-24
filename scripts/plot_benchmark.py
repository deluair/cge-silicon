#!/usr/bin/env python3
"""Generate publication-quality 3-panel dark editorial figure `assets/cge_benchmark.png`.

Reads 100% of plotted values directly from `data/benchmark_results.json` (1:1 match).
"""

from __future__ import annotations

import json
import os
import pathlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cge_silicon")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "cge_benchmark.png"


def main() -> None:
    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    scenarios = res["scenarios"]
    cbam = [s for s in scenarios if s["group"] == "EUR_CBAM"]
    uschn_25 = next(s for s in scenarios if s["group"] == "US_CHN_TARIFF" and abs(s["rate"] - 0.25) < 1e-6)
    cbam_25 = next(s for s in scenarios if s["group"] == "EUR_CBAM" and abs(s["rate"] - 0.25) < 1e-6)

    # Dark editorial palette
    BG = "#0D1117"
    PANEL = "#161B22"
    GRID = "#262E3A"
    TEXT = "#E6EDF3"
    MUTED = "#8B949E"
    C_ARM = "#58A6FF"
    C_SIMD = "#3FB950"
    C_SCALAR = "#D29922"
    C_PY = "#F778BA"
    C_NL = "#BC8CFF"
    C_RED = "#F85149"

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16.2, 8.8), dpi=180)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.46)

    # ---- Panel A (Top-Left): Linearization Error Decay (EU CBAM +5% to +50%) ----
    ax1 = fig.add_subplot(gs[0, 0])
    rates = [s["rate"] * 100.0 for s in cbam]
    ax1.semilogy(rates, [s["err_johansen"] for s in cbam], "-o", color=C_RED, lw=2.2, ms=5, label="Johansen (1-step)")
    ax1.semilogy(rates, [s["err_euler8"] for s in cbam], "-s", color=C_SCALAR, lw=2.2, ms=5, label="Euler (8-step)")
    ax1.semilogy(rates, [s["err_gragg_2_4_6"] for s in cbam], "-^", color=C_SIMD, lw=2.2, ms=5.5, label="Gragg (2-4-6, O(h⁶))")
    ax1.semilogy(rates, [s["err_gragg_4_8_12_16"] for s in cbam], "-D", color=C_ARM, lw=2.4, ms=5, label="Gragg (4-8-12-16, O(h⁸))")
    ax1.axhline(1e-11, color=C_NL, ls="--", lw=1.2, alpha=0.85)
    ax1.text(28.0, 2.5e-11, "1e-11 exact-nonlinear gate", color=C_NL, fontsize=8.5, fontweight="bold")
    ax1.set_title("A. Linearization Error vs Exact Nonlinear CGE (EU CBAM Sweep)", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax1.set_xlabel("Border Carbon Levy Shock (%)", fontsize=9.5)
    ax1.set_ylabel("Max |u_method - u_SciPy| (log-level)", fontsize=9.5)
    ax1.set_ylim(1e-16, 1.0)
    ax1.set_xlim(3, 52)
    ax1.grid(True, which="major", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5, ncol=2)

    # ---- Panel B (Bottom-Left): Regional Welfare (%EV) & ToT (%ToT) at +25% Shocks ----
    ax2 = fig.add_subplot(gs[1, 0])
    regs = ["USA", "CHN", "EUR", "IND", "EAP", "ROW"]
    x = np.arange(len(regs))
    ev_us = [uschn_25["ev_pct"][r] for r in regs]
    ev_cb = [cbam_25["ev_pct"][r] for r in regs]
    b1 = ax2.bar(x - 0.21, ev_us, width=0.38, color=C_ARM, label="US–CHN +25% Tariff (%EV)")
    b2 = ax2.bar(x + 0.21, ev_cb, width=0.38, color=C_SIMD, label="EU CBAM +25% Levy (%EV)")
    ax2.axhline(0.0, color=MUTED, lw=0.9)
    for bar_idx, (bar, scen) in enumerate([(b1, uschn_25), (b2, cbam_25)]):
        for rect, r in zip(bar, regs):
            h = rect.get_height()
            tot_v = scen["tot_pct"][r]
            va = "bottom" if h >= 0 else "top"
            # Extra vertical stagger for EAP where both bars are small & negative
            dy = 0.02 if h >= 0 else (-0.09 if (r == "EAP" and bar_idx == 1) else -0.022)
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + dy,
                f"{h:+.2f}%\nToT {tot_v:+.1f}%",
                ha="center",
                va=va,
                fontsize=6.8,
                color=TEXT,
            )
    ax2.set_title(
        "B. Regional Welfare (%EV) & ToT at +25% Shocks (B₀ fixed in w_USA)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(regs, fontsize=9.5, fontweight="bold", color=TEXT)
    ax2.set_ylabel("Hicksian Equivalent Variation (%EV)", fontsize=9.5)
    ax2.set_ylim(-0.62, 0.78)
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5)

    # ---- Panel C (Right, spanning both rows): Compute Throughput Benchmark ----
    ax3 = fig.add_subplot(gs[:, 1])
    t = res["timings_ms_per_20scen_sweep"]
    labels = [
        f"ARM64 NEON (raw)\n{res['binary']['total_bytes']:,} B, 1,120 LU",
        "NEON-C (-O3)\n<arm_neon.h>, 1,120 LU",
        "Scalar-C (-O3)\n-mcpu=native, 1,120 LU",
        "Python NumPy\n4-method, 1,120 LU",
        "Python SciPy*\n1 NL root / scen*",
    ]
    ms_vals = [
        t["arm64_neon"]["median_ms"],
        t["neon_c"]["median_ms"],
        t["scalar_c"]["median_ms"],
        t["python_numpy_gempack"]["median_ms"],
        t["python_scipy_nonlinear"]["median_ms"],
    ]
    scen_s = [
        t["arm64_neon"]["scenarios_per_sec"],
        t["neon_c"]["scenarios_per_sec"],
        t["scalar_c"]["scenarios_per_sec"],
        t["python_numpy_gempack"]["scenarios_per_sec"],
        t["python_scipy_nonlinear"]["scenarios_per_sec"],
    ]
    colors = [C_ARM, C_SIMD, C_SCALAR, C_PY, C_NL]
    y = np.arange(len(labels))
    bars = ax3.barh(y, scen_s, height=0.55, color=colors, edgecolor="#0D1117", lw=1.0)
    ax3.set_xscale("log")
    ax3.invert_yaxis()
    ax3.set_yticks(y)
    ax3.set_yticklabels(labels, fontsize=8.8, fontweight="bold", color=TEXT)
    ax3.set_xlabel("Throughput (Scenarios / sec, log scale)", fontsize=9.5)
    ax3.set_title(
        f"C. 20-Scenario CGE Throughput ({res['hardware']['cpu']})",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
        loc="left",
    )
    ax3.set_xlim(0.25, max(scen_s) * 48.0)
    ax3.grid(True, axis="x", which="major", alpha=0.5)

    base_ms = ms_vals[0]
    for idx_b, (bar, ms, sps) in enumerate(zip(bars, ms_vals, scen_s)):
        ratio = ms / base_ms
        if idx_b == 0:
            tag = "baseline"
        elif abs(ratio - 1.0) < 0.006:
            tag = "~1.00x (tie)"
        elif ratio > 1.0:
            tag = f"{ratio:.2f}x slower"
        else:
            tag = f"{1.0 / ratio:.2f}x faster"
        ax3.text(
            sps * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            f"{sps:,.1f} scen/s\n({ms:,.1f} ms, {tag})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=TEXT,
            fontweight="bold",
        )
    ax3.text(
        0.0,
        -0.085,
        "*Native & NumPy run 4 linearized methods (1,120 LU/sweep); SciPy runs 20 single NL roots.",
        transform=ax3.transAxes,
        fontsize=7.6,
        color=MUTED,
        ha="left",
    )

    # Summary footer banner
    p = res["parity"]
    u = res["transcendental_ulp"]
    hw = res["hardware"]
    f_arm = hw.get("cntfrq_hz_arm64", hw["cntfrq_hz"])
    f_c = hw.get("cntfrq_hz_neon_c", f_arm)
    freq_str = f"{f_arm // 1_000_000} MHz" if f_arm == f_c else f"{f_arm // 1_000_000} MHz raw / {f_c // 1_000_000} MHz C"
    fig.suptitle(
        "cge-silicon: GTAP-Style Multi-Region CGE (OECD ICIO 2020, 6×6) in Raw ARM64 NEON",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        (
            f"Parity Class {p['parity_class']} | Max |ARM64 - Py| = {p['max_abs_arm64_vs_python_linearized']:.2e} | "
            f"Max |Gragg4 - SciPy NL| = {p['max_abs_gragg4_vs_scipy_nl']:.2e} | "
            f"Walras Res = {p['max_walras_residual_arm64']:.2e} | "
            f"exp_2d = {u['exp_vec_2d_max_ulp']:.2f} ULP, log_d = {u['log_d_max_ulp']:.2f} ULP | "
            f"CNTVCT_EL0 ({freq_str}, {res['workload']['interleaved_rounds']}×{res['workload']['reps_per_trial']} interleaved)"
        ),
        ha="center",
        fontsize=8.3,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.06, right=0.975, top=0.90, bottom=0.115)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
