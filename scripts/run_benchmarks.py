#!/usr/bin/env python3
"""Interleaved equal-rep benchmark & full parity/economics telemetry exporter.

Measures compute-only latency (allocation & SAM calibration OUTSIDE timer) across:
  1. ARM64 NEON (`dist/cge_arm64`, raw 16.6 KiB Mach-O, zero libc/libm)
  2. NEON-C (`build/cge_c_simd`, clang -O3 -mcpu=native + <arm_neon.h>)
  3. Scalar-C (`build/cge_c`, clang -O3 -mcpu=native)
  4. Python SciPy Nonlinear Root (`scipy.optimize.root`, 20 scenarios)
  5. Python NumPy GEMPACK Linearized (exact matched 20-scenario 4-method sweep)

Computes `parity_class` dynamically from actual measured errors (never hardcoded).
Writes `data/benchmark_results.json` with LF line endings.
"""

from __future__ import annotations

import json
import math
import pathlib
import platform
import statistics
import struct
import subprocess
import tempfile
import time

import numpy as np

from baselines.python.cge_oracle import CGEModel, load_cge_binary
from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.build_cge import emit_exp_d_subroutine, emit_exp_vec_2d_subroutine, emit_log_d_subroutine
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_BIN = ROOT / "data" / "cge_oecd_icio_2020.bin"
SAM_JSON = ROOT / "data" / "oecd_icio_2020_sam.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

ARM64_BIN = ROOT / "dist" / "cge_arm64"
SIMD_C_BIN = ROOT / "build" / "cge_c_simd"
SCALAR_C_BIN = ROOT / "build" / "cge_c"


def read_out_header_and_data(path: pathlib.Path) -> tuple[dict, np.ndarray]:
    raw = path.read_bytes()
    magic, R, S, n_scen, M, reps, ticks, freq = struct.unpack("<8sQQQQQQQ", raw[:64])
    assert magic == b"CGEOUT01"
    arr = np.frombuffer(raw, dtype="<f8", offset=64).reshape(4, n_scen, M).copy()
    ms_per_rep = (1000.0 * ticks / freq) / reps
    return {
        "R": R,
        "S": S,
        "n_scen": n_scen,
        "M": M,
        "reps": reps,
        "ticks": ticks,
        "freq": freq,
        "ms_per_sweep": ms_per_rep,
    }, arr


def measure_transcendental_ulps() -> dict:
    """Measure exact hardware ULP error of _exp_d, _exp_vec_2d, and _log_d on 10,000 points + boundaries."""
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        exp_main = np.linspace(-50.0, 50.0, 10000, dtype=np.float64)
        exp_edge = np.array([709.5, 709.78, -720.0], dtype=np.float64)
        exp_xs = np.concatenate([exp_main, exp_edge])
        log_main = np.geomspace(1e-12, 1e12, 10000, dtype=np.float64)
        log_edge = np.array([1e-308, 1e-310, 1e-320, 5e-324], dtype=np.float64)
        log_xs = np.concatenate([log_main, log_edge])
        n_exp, n_log = len(exp_xs), len(log_xs)
        n_exp_main, n_log_main = len(exp_main), len(log_main)
        in_bin = tdir / "ulp_in.bin"
        out_bin = tdir / "ulp_out.bin"
        in_bin.write_bytes(
            struct.pack("<QQ", n_exp, n_log)
            + exp_xs.tobytes()
            + log_xs.tobytes()
        )
        asm = Arm64Asm()
        asm.label("_main")
        asm.stp_pre(FP, LR, SP, -16)
        asm.ldr(20, 1, 8)
        asm.ldr(21, 1, 16)
        asm.mov(0, 20)
        asm.movz(1, 16)
        asm.bl("_open_mmap_ro")
        asm.mov(22, 0)
        asm.ldr(23, 22, 0)
        asm.ldr(24, 22, 8)
        asm.add_imm(25, 22, 16)
        asm.add(26, 25, 23, 3)
        asm.lsl_imm(0, 23, 1)
        asm.add(0, 0, 24)
        asm.lsl_imm(27, 0, 3)
        asm.mov_imm64(1, 0x3FFF)
        asm.add(1, 27, 1)
        asm.mov_imm64(2, ~0x3FFF)
        asm.and_reg(1, 1, 2)
        emit_mmap_anon(asm, 1, 28, err_code=6)

        asm.movz(19, 0)
        asm.label("_e1")
        asm.cmp(19, 23)
        asm.b_cond("hs", "_e2")
        asm.ldr_d_reg_lsl3(0, 25, 19)
        asm.bl("_exp_d")
        asm.str_d_reg_lsl3(0, 28, 19)
        asm.add_imm(19, 19, 1)
        asm.b("_e1")

        asm.label("_e2")
        asm.mov(0, 25)
        asm.add(1, 28, 23, 3)
        asm.mov(2, 23)
        asm.bl("_exp_vec_2d")

        asm.add(1, 28, 23, 4)
        asm.movz(19, 0)
        asm.label("_l1")
        asm.cmp(19, 24)
        asm.b_cond("hs", "_wr")
        asm.ldr_d_reg_lsl3(0, 26, 19)
        asm.bl("_log_d")
        asm.str_d_reg_lsl3(0, 1, 19)
        asm.add_imm(19, 19, 1)
        asm.b("_l1")

        asm.label("_wr")
        asm.mov(0, 21)
        asm.mov(1, 28)
        asm.mov(2, 27)
        asm.bl("_write_file")
        emit_exit(asm, 0)

        emit_open_lseek_mmap_ro_subroutine(asm)
        emit_write_file_subroutine(asm)
        emit_exp_d_subroutine(asm)
        emit_exp_vec_2d_subroutine(asm)
        emit_log_d_subroutine(asm)

        raw, clen = asm.assemble()
        tb = tdir / "ulp_measure"
        emit_macho_arm64(raw, clen, tb, identifier="ulp_measure")
        subprocess.run([str(tb), str(in_bin), str(out_bin)], check=True, timeout=5)
        out = np.frombuffer(out_bin.read_bytes(), dtype="<f8")

        def ulp_stats(got: np.ndarray, ref: np.ndarray) -> float:
            vals = []
            for g, r in zip(got, ref):
                assert math.isfinite(float(g)), f"Non-finite transcendental output {g} for ref {r}"
                if r != 0.0:
                    vals.append(abs(float(g) - float(r)) / math.ulp(float(r)))
            return float(max(vals))

        ref_exp = np.exp(exp_xs)
        ref_log = np.log(log_xs)
        out_exp_s = out[:n_exp]
        out_exp_v = out[n_exp : 2 * n_exp]
        out_log_s = out[2 * n_exp :]

        return {
            "reference": "NumPy FP64 (libm)",
            "n_points": n_exp_main,
            "exp_domain": "[-50.0, 50.0] + boundary {709.5, 709.78, -720.0}",
            "log_domain": "[1e-12, 1e12] + subnormals {1e-308, 1e-310, 1e-320, 5e-324}",
            "exp_d_max_ulp": round(ulp_stats(out_exp_s[:n_exp_main], ref_exp[:n_exp_main]), 4),
            "exp_vec_2d_max_ulp": round(ulp_stats(out_exp_v[:n_exp_main], ref_exp[:n_exp_main]), 4),
            "log_d_max_ulp": round(ulp_stats(out_log_s[:n_log_main], ref_log[:n_log_main]), 4),
            "exp_d_boundary_max_ulp": round(ulp_stats(out_exp_s[n_exp_main:], ref_exp[n_exp_main:]), 4),
            "exp_vec_2d_boundary_max_ulp": round(ulp_stats(out_exp_v[n_exp_main:], ref_exp[n_exp_main:]), 4),
            "log_d_subnormal_max_ulp": round(ulp_stats(out_log_s[n_log_main:], ref_log[n_log_main:]), 4),
        }


def main() -> None:
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    dis = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    neon_2d_count = sum(1 for ln in dis.splitlines() if ".2d" in ln)
    inst_count = sum(1 for ln in dis.splitlines() if ln.startswith("00000001"))

    data = load_cge_binary(DATA_BIN)
    sam_meta = json.loads(SAM_JSON.read_text(encoding="utf-8"))
    model = CGEModel(data)
    n_scen = data["n_scenarios"]

    # 1. Interleaved equal-rep trials (10 rounds x 3 reps = 30 full 20-scenario sweeps each)
    n_rounds = 10
    reps_per_trial = 3
    times_arm: list[float] = []
    times_simd: list[float] = []
    times_c: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        p_arm = tdir / "arm.bin"
        p_simd = tdir / "simd.bin"
        p_c = tdir / "c.bin"

        # 1 warm-up round (unmeasured)
        for b, p in [(ARM64_BIN, p_arm), (SIMD_C_BIN, p_simd), (SCALAR_C_BIN, p_c)]:
            subprocess.run([str(b), str(DATA_BIN), str(p), "1"], check=True, capture_output=True)

        # Interleaved rotation across rounds to eliminate thermal/frequency ordering bias
        bins = [("arm64", ARM64_BIN, p_arm), ("neon_c", SIMD_C_BIN, p_simd), ("scalar_c", SCALAR_C_BIN, p_c)]
        for rd in range(n_rounds):
            order = bins[rd % 3 :] + bins[: rd % 3]
            for name, b, p in order:
                subprocess.run([str(b), str(DATA_BIN), str(p), str(reps_per_trial)], check=True, capture_output=True)
                hdr, _ = read_out_header_and_data(p)
                if name == "arm64":
                    times_arm.append(hdr["ms_per_sweep"])
                elif name == "neon_c":
                    times_simd.append(hdr["ms_per_sweep"])
                else:
                    times_c.append(hdr["ms_per_sweep"])

        hdr_arm, arr_arm = read_out_header_and_data(p_arm)
        hdr_simd, arr_simd = read_out_header_and_data(p_simd)
        hdr_c, arr_c = read_out_header_and_data(p_c)

    # 2. Time Python SciPy nonlinear root (3 trials of 20 single NL roots)
    times_scipy_nl: list[float] = []
    u_nl_all = np.zeros((n_scen, model.M), dtype=np.float64)
    max_nl_res = 0.0
    max_nl_walras = 0.0
    for trial in range(3):
        t0 = time.perf_counter()
        for sc in range(n_scen):
            u_nl, nl_res, nl_w = model.solve_nonlinear_exact(data["T1_all"][sc])
            if trial == 0:
                u_nl_all[sc] = u_nl
                max_nl_res = max(max_nl_res, nl_res)
                max_nl_walras = max(max_nl_walras, nl_w)
        times_scipy_nl.append((time.perf_counter() - t0) * 1000.0)

    # 3. Time Python NumPy GEMPACK linearized solver (EXACT matched 1,120 LU solves/sweep, 3 trials!)
    w3 = model._lagrange_weights(data["gragg3_steps"])
    w4 = model._lagrange_weights(data["gragg4_steps"])
    times_py_gempack: list[float] = []
    py_arr = np.zeros((4, n_scen, model.M), dtype=np.float64)
    for trial in range(3):
        t0 = time.perf_counter()
        for sc in range(n_scen):
            T1 = data["T1_all"][sc]
            u_j, u_e, u_g3, u_g4 = model.solve_all_four_matched(
                T1,
                data["euler_steps"],
                data["gragg3_steps"],
                data["gragg4_steps"],
                w3=w3,
                w4=w4,
            )
            if trial == 0:
                py_arr[0, sc] = u_j
                py_arr[1, sc] = u_e
                py_arr[2, sc] = u_g3
                py_arr[3, sc] = u_g4
        times_py_gempack.append((time.perf_counter() - t0) * 1000.0)

    # 4. Exact parity & error decay telemetry across ALL engines
    max_arm_vs_py = float(np.max(np.abs(arr_arm - py_arr)))
    max_simd_vs_py = float(np.max(np.abs(arr_simd - py_arr)))
    max_c_vs_py = float(np.max(np.abs(arr_c - py_arr)))
    max_arm_vs_simd = float(np.max(np.abs(arr_arm - arr_simd)))
    max_arm_vs_c = float(np.max(np.abs(arr_arm - arr_c)))

    def max_rel_nonzero(a: np.ndarray, ref: np.ndarray) -> float:
        nz = ref != 0.0
        assert float(np.max(np.abs(a[~nz] - ref[~nz]))) == 0.0
        return float(np.max(np.abs(a[nz] - ref[nz]) / np.abs(ref[nz])))

    max_rel_arm_vs_simd = max_rel_nonzero(arr_arm, arr_simd)
    max_rel_arm_vs_py = max_rel_nonzero(arr_arm, py_arr)
    max_rel_simd_vs_py = max_rel_nonzero(arr_simd, py_arr)

    per_scen = []
    max_err_joh_nl = 0.0
    max_err_eul_nl = 0.0
    max_err_g3_nl = 0.0
    max_err_g4_nl = 0.0
    max_walras_arm = 0.0

    for sc in range(n_scen):
        T1 = data["T1_all"][sc]
        ej = float(np.max(np.abs(arr_arm[0, sc] - u_nl_all[sc])))
        ee = float(np.max(np.abs(arr_arm[1, sc] - u_nl_all[sc])))
        eg3 = float(np.max(np.abs(arr_arm[2, sc] - u_nl_all[sc])))
        eg4 = float(np.max(np.abs(arr_arm[3, sc] - u_nl_all[sc])))
        wa = model.walras_residual(arr_arm[3, sc], T1)
        ev_pct, tot_pct = model.compute_welfare_tot(arr_arm[3, sc])
        ev_joh, _ = model.compute_welfare_tot(arr_arm[0, sc])

        max_err_joh_nl = max(max_err_joh_nl, ej)
        max_err_eul_nl = max(max_err_eul_nl, ee)
        max_err_g3_nl = max(max_err_g3_nl, eg3)
        max_err_g4_nl = max(max_err_g4_nl, eg4)
        max_walras_arm = max(max_walras_arm, wa)

        sc_meta = sam_meta["scenarios"][sc]
        per_scen.append({
            "id": sc,
            "group": sc_meta["group"],
            "name": sc_meta["name"],
            "rate": sc_meta["rate"],
            "err_johansen": ej,
            "err_euler8": ee,
            "err_gragg_2_4_6": eg3,
            "err_gragg_4_8_12_16": eg4,
            "walras_residual": wa,
            "ev_pct": {reg: round(float(ev_pct[r]), 6) for r, reg in enumerate(sam_meta["regions"])},
            "ev_pct_johansen": {reg: round(float(ev_joh[r]), 6) for r, reg in enumerate(sam_meta["regions"])},
            "tot_pct": {reg: round(float(tot_pct[r]), 6) for r, reg in enumerate(sam_meta["regions"])},
        })

    # 5. Numeraire sensitivity of exogenous current-account transfers B0
    numeraire_sens = {
        "us_chn_25": model.numeraire_sensitivity(data["T1_all"][4], sam_meta["regions"]),
        "us_chn_50": model.numeraire_sensitivity(data["T1_all"][9], sam_meta["regions"]),
        "eur_cbam_25": model.numeraire_sensitivity(data["T1_all"][14], sam_meta["regions"]),
        "eur_cbam_35": model.numeraire_sensitivity(data["T1_all"][16], sam_meta["regions"]),
        "eur_cbam_50": model.numeraire_sensitivity(data["T1_all"][19], sam_meta["regions"]),
    }

    # Dynamic parity_class computation across ALL engines (never hardcoded!)
    if (
        max_arm_vs_py < 1e-12
        and max_simd_vs_py < 1e-12
        and max_c_vs_py < 1e-12
        and max_arm_vs_simd < 1e-12
        and max_arm_vs_c < 1e-12
        and max_err_g4_nl < 1e-10
        and max_walras_arm < 1e-11
    ):
        parity_class = "A"
    elif max_arm_vs_py < 1e-9 and max_c_vs_py < 1e-9 and max_err_g4_nl < 1e-8:
        parity_class = "B"
    else:
        parity_class = "C"

    med_arm = statistics.median(times_arm)
    med_simd = statistics.median(times_simd)
    med_c = statistics.median(times_c)
    med_scipy_nl = statistics.median(times_scipy_nl)
    med_py_gempack = statistics.median(times_py_gempack)

    ulps = measure_transcendental_ulps()

    results = {
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "macos_version": platform.mac_ver()[0],
            "clang": clang_ver,
            "cntfrq_hz": hdr_arm["freq"],
            "cntvct_resolution_ns": round(1e9 / hdr_arm["freq"], 3),
            "cntfrq_hz_arm64": hdr_arm["freq"],
            "cntvct_resolution_ns_arm64": round(1e9 / hdr_arm["freq"], 3),
            "cntfrq_hz_neon_c": hdr_simd["freq"],
            "cntvct_resolution_ns_neon_c": round(1e9 / hdr_simd["freq"], 3),
            "cntfrq_hz_scalar_c": hdr_c["freq"],
            "cntvct_resolution_ns_scalar_c": round(1e9 / hdr_c["freq"], 3),
            "cntfrq_note": (
                "Both raw ARM64 and C execute identical mrs CNTFRQ_EL0/CNTVCT_EL0 instructions; "
                "XNU exposes 24 MHz to SDK 14.0 Mach-O binaries (dist/cge_arm64) and 1 GHz to "
                f"current-SDK Clang binaries on {cpu_brand}; each engine normalizes ticks by its own CNTFRQ_EL0."
            ),
        },
        "binary": {
            "path": "dist/cge_arm64",
            "total_bytes": ARM64_BIN.stat().st_size,
            "total_kib": round(ARM64_BIN.stat().st_size / 1024.0, 2),
            "instruction_count": inst_count,
            "neon_2d_opcode_count": neon_2d_count,
        },
        "workload": {
            "regions": data["R"],
            "sectors": data["S"],
            "linear_vars_M": model.M,
            "extended_vars_N": model.N_ext,
            "n_scenarios": n_scen,
            "methods": ["Johansen (1-step)", "Euler (8-step)", "Gragg (2-4-6)", "Gragg (4-8-12-16)"],
            "lu_solves_per_sweep": n_scen * (1 + (data["euler_steps"] - 1) + (2 + 4 + 6) + (8 + 12 + 16)),
            "numpy_lu_solves_per_sweep": n_scen * (1 + (data["euler_steps"] - 1) + (2 + 4 + 6) + (8 + 12 + 16)),
            "scipy_nl_roots_per_sweep": n_scen,
            "interleaved_rounds": n_rounds,
            "reps_per_trial": reps_per_trial,
            "python_trials": 3,
        },
        "transcendental_ulp": ulps,
        "parity": {
            "parity_class": parity_class,
            "max_abs_arm64_vs_python_linearized": max_arm_vs_py,
            "max_abs_neon_c_vs_python_linearized": max_simd_vs_py,
            "max_abs_scalar_c_vs_python_linearized": max_c_vs_py,
            "max_abs_arm64_vs_neon_c": max_arm_vs_simd,
            "max_rel_arm64_vs_neon_c": max_rel_arm_vs_simd,
            "max_abs_arm64_vs_scalar_c": max_arm_vs_c,
            "max_rel_arm64_vs_python_linearized": max_rel_arm_vs_py,
            "max_rel_neon_c_vs_python_linearized": max_rel_simd_vs_py,
            "max_abs_johansen_vs_scipy_nl": max_err_joh_nl,
            "max_abs_euler8_vs_scipy_nl": max_err_eul_nl,
            "max_abs_gragg246_vs_scipy_nl": max_err_g3_nl,
            "max_abs_gragg4_vs_scipy_nl": max_err_g4_nl,
            "max_walras_residual_arm64": max_walras_arm,
            "max_scipy_nl_residual": max_nl_res,
            "max_scipy_nl_walras": max_nl_walras,
        },
        "numeraire_sensitivity": numeraire_sens,
        "timings_ms_per_20scen_sweep": {
            "arm64_neon": {
                "median_ms": round(med_arm, 4),
                "min_ms": round(min(times_arm), 4),
                "max_ms": round(max(times_arm), 4),
                "scenarios_per_sec": round(n_scen / (med_arm / 1000.0), 2),
                "trials_ms": [round(x, 4) for x in times_arm],
            },
            "neon_c": {
                "median_ms": round(med_simd, 4),
                "min_ms": round(min(times_simd), 4),
                "max_ms": round(max(times_simd), 4),
                "scenarios_per_sec": round(n_scen / (med_simd / 1000.0), 2),
                "trials_ms": [round(x, 4) for x in times_simd],
            },
            "scalar_c": {
                "median_ms": round(med_c, 4),
                "min_ms": round(min(times_c), 4),
                "max_ms": round(max(times_c), 4),
                "scenarios_per_sec": round(n_scen / (med_c / 1000.0), 2),
                "trials_ms": [round(x, 4) for x in times_c],
            },
            "python_scipy_nonlinear": {
                "median_ms": round(med_scipy_nl, 4),
                "min_ms": round(min(times_scipy_nl), 4),
                "max_ms": round(max(times_scipy_nl), 4),
                "scenarios_per_sec": round(n_scen / (med_scipy_nl / 1000.0), 2),
                "trials_ms": [round(x, 4) for x in times_scipy_nl],
            },
            "python_numpy_gempack": {
                "median_ms": round(med_py_gempack, 4),
                "min_ms": round(min(times_py_gempack), 4),
                "max_ms": round(max(times_py_gempack), 4),
                "scenarios_per_sec": round(n_scen / (med_py_gempack / 1000.0), 2),
                "trials_ms": [round(x, 4) for x in times_py_gempack],
            },
        },
        "speedups_arm64_vs": {
            "neon_c": round(med_simd / med_arm, 3),
            "scalar_c": round(med_c / med_arm, 3),
            "python_scipy_nonlinear": round(med_scipy_nl / med_arm, 2),
            "python_numpy_gempack": round(med_py_gempack / med_arm, 2),
        },
        "scenarios": per_scen,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"  CPU               : {cpu_brand}")
    print(f"  Timer freq        : ARM64={hdr_arm['freq']:,} Hz, NEON-C={hdr_simd['freq']:,} Hz, Scalar-C={hdr_c['freq']:,} Hz")
    print(f"  Binary            : {ARM64_BIN.stat().st_size:,} B ({ARM64_BIN.stat().st_size/1024:.2f} KiB), {inst_count} insns, {neon_2d_count} NEON .2d ops")
    print(
        f"  Transcendentals   : exp_d={ulps['exp_d_max_ulp']} ULP (edge={ulps['exp_d_boundary_max_ulp']}), "
        f"exp_2d={ulps['exp_vec_2d_max_ulp']} ULP (edge={ulps['exp_vec_2d_boundary_max_ulp']}), "
        f"log_d={ulps['log_d_max_ulp']} ULP (subnorm={ulps['log_d_subnormal_max_ulp']})"
    )
    print(f"  Parity Class      : {parity_class}")
    print(f"  |ARM64 - Py|      : {max_arm_vs_py:.3e} | |NEON-C - Py|: {max_simd_vs_py:.3e} | |Scalar-C - Py|: {max_c_vs_py:.3e}")
    print(
        f"  |ARM64 - NEON-C|  : abs={max_arm_vs_simd:.3e} rel={max_rel_arm_vs_simd:.3e} "
        f"| |ARM64 - Scalar-C|: {max_arm_vs_c:.3e}"
    )
    print(f"  |Gragg4 - SciPy|  : {max_err_g4_nl:.3e} | Walras={max_walras_arm:.3e}")
    print(f"  ARM64 NEON median : {med_arm:.2f} ms ({n_scen/(med_arm/1000):.1f} scen/s)")
    print(f"  NEON-C median     : {med_simd:.2f} ms ({med_simd/med_arm:.3f}x vs ARM64)")
    print(f"  Scalar-C median   : {med_c:.2f} ms ({med_c/med_arm:.3f}x vs ARM64)")
    print(f"  Py NumPy GEMPACK  : {med_py_gempack:.2f} ms ({med_py_gempack/med_arm:.2f}x vs ARM64, 1,120 LU)")
    print(f"  SciPy NL median   : {med_scipy_nl:.2f} ms ({med_scipy_nl/med_arm:.2f}x vs ARM64, 20 NL roots)")


if __name__ == "__main__":
    main()
