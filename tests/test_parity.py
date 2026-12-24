"""Full FP64 parity, nonlinear convergence, Walras closure, ULP, and safety tests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.python.cge_oracle import CGEModel, load_cge_binary
from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.build_cge import (
    CTX_A,
    CTX_ACT,
    CTX_B,
    CTX_HEADER_SIZE,
    CTX_M,
    CTX_MULT,
    CTX_STRIDE,
    emit_exp_d_subroutine,
    emit_exp_vec_2d_subroutine,
    emit_log_d_subroutine,
    emit_lu_solve_subroutine,
)
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_BIN = ROOT / "data" / "cge_oecd_icio_2020.bin"
MANIFEST = ROOT / "data" / "manifest.json"
ARM64_BIN = ROOT / "dist" / "cge_arm64"
SIMD_C_BIN = ROOT / "build" / "cge_c_simd"
SCALAR_C_BIN = ROOT / "build" / "cge_c"
NATIVE_BINS = [("arm64", ARM64_BIN), ("neon_c", SIMD_C_BIN), ("scalar_c", SCALAR_C_BIN)]


def _read_out_bin(path: pathlib.Path) -> tuple[dict, np.ndarray]:
    raw = path.read_bytes()
    assert len(raw) >= 64
    magic, R, S, n_scen, M, reps, ticks, freq = struct.unpack("<8sQQQQQQQ", raw[:64])
    assert magic == b"CGEOUT01"
    arr = np.frombuffer(raw, dtype="<f8", offset=64).reshape(4, n_scen, M).copy()
    hdr = {
        "R": R,
        "S": S,
        "n_scen": n_scen,
        "M": M,
        "reps": reps,
        "ticks": ticks,
        "freq": freq,
    }
    return hdr, arr


def test_manifest_read_only_hashes_and_independent_sam_balance() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert "NOT Proprietary GTAP" in manifest["model_label"]
    for rel, meta in manifest["files"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing manifest file: {rel}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert fp.stat().st_size == meta["bytes"] and digest == meta["sha256"], (
            f"SHA-256 mismatch on {rel}: expected {meta['sha256']}, got {digest}"
        )

    # Independently recompute SAM balance directly from packed binary payload
    d = load_cge_binary(DATA_BIN)
    Q0 = d["X0"].sum(axis=1)
    D0 = (d["T0"] * d["X0"]).sum(axis=0)
    err_zp = float(np.max(np.abs(Q0 - (d["L0"] + d["K0"] + d["Z0"].sum(axis=1)))))
    err_arm = float(np.max(np.abs(D0 - (d["Z0"].sum(axis=2) + d["C0"]))))
    tar0 = ((d["T0"] - 1.0) * d["X0"]).sum(axis=(0, 2))
    B0 = d["C0"].sum(axis=1) - (d["L0"] + d["K0"]).sum(axis=1) - tar0
    err_ca = float(abs(B0.sum()))
    assert max(err_zp, err_arm, err_ca) < 1e-12

    # Independently cross-check CSV totals against binary payload
    with (ROOT / "data" / "oecd_icio_2020_sam_factors_fd.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    csv_gdp = sum(float(r["labor_usd_tn"]) + float(r["capital_usd_tn"]) for r in rows)
    csv_fd = sum(float(r["final_demand_usd_tn"]) for r in rows)
    csv_out = sum(float(r["gross_output_usd_tn"]) for r in rows)
    assert abs(csv_gdp - float((d["L0"] + d["K0"]).sum())) < 1e-11
    assert abs(csv_fd - float(d["C0"].sum())) < 1e-11
    assert abs(csv_out - float(Q0.sum())) < 1e-11
    assert abs(csv_gdp - csv_fd) < 1e-11


def test_transcendental_exp_log_ulp_and_printer_guards() -> None:
    """Directly execute raw ARM64 _exp_d, _exp_vec_2d, _log_d, and _print_f64 including boundaries/subnormals."""
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        exp_xs = np.concatenate([
            np.linspace(-50.0, 50.0, 1000, dtype=np.float64),
            np.array(
                [0.0, -0.0, 1.0, -1.0, 0.34657359, -0.34657359, 699.9, -699.9, 709.0, 709.5, 709.78, -708.0, -720.0],
                dtype=np.float64,
            ),
        ])
        log_xs = np.concatenate([
            np.geomspace(1e-12, 1e12, 1000, dtype=np.float64),
            np.array(
                [0.5, 0.7071067811865476, 1.0, 1.4142135623730951, 2.0, math.e, 1e-308, 1e-310, 1e-320, 5e-324],
                dtype=np.float64,
            ),
        ])
        n_exp = len(exp_xs)
        n_log = len(log_xs)
        in_bin = tdir / "ulp_in.bin"
        out_bin = tdir / "ulp_out.bin"
        in_bin.write_bytes(
            struct.pack("<QQ", n_exp, n_log)
            + np.ascontiguousarray(exp_xs, dtype="<f8").tobytes()
            + np.ascontiguousarray(log_xs, dtype="<f8").tobytes()
        )

        asm = Arm64Asm()
        asm.add_u64_const("_t_nan", 0x7FF8000000000000)
        asm.add_u64_const("_t_pinf", 0x7FF0000000000000)
        asm.add_u64_const("_t_ninf", 0xFFF0000000000000)
        asm.add_f64_const("_t_big", 1e12)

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
        asm.label("_u_e1")
        asm.cmp(19, 23)
        asm.b_cond("hs", "_u_e2")
        asm.ldr_d_reg_lsl3(0, 25, 19)
        asm.bl("_exp_d")
        asm.str_d_reg_lsl3(0, 28, 19)
        asm.add_imm(19, 19, 1)
        asm.b("_u_e1")

        asm.label("_u_e2")
        asm.mov(0, 25)
        asm.add(1, 28, 23, 3)
        asm.mov(2, 23)
        asm.bl("_exp_vec_2d")

        asm.add(1, 28, 23, 4)
        asm.movz(19, 0)
        asm.label("_u_l1")
        asm.cmp(19, 24)
        asm.b_cond("hs", "_u_write")
        asm.ldr_d_reg_lsl3(0, 26, 19)
        asm.bl("_log_d")
        asm.str_d_reg_lsl3(0, 1, 19)
        asm.add_imm(19, 19, 1)
        asm.b("_u_l1")

        asm.label("_u_write")
        asm.mov(0, 21)
        asm.mov(1, 28)
        asm.mov(2, 27)
        asm.bl("_write_file")

        for lbl, sep in [("_t_nan", b","), ("_t_pinf", b","), ("_t_ninf", b","), ("_t_big", b"\n")]:
            asm.ldr_d_lit(0, lbl)
            asm.bl("_print_f64")
            emit_write_literal(asm, f"_sep_{lbl}", sep)

        emit_exit(asm, 0)
        emit_open_lseek_mmap_ro_subroutine(asm)
        emit_write_file_subroutine(asm)
        emit_print_f64_subroutine(asm)
        emit_exp_d_subroutine(asm)
        emit_exp_vec_2d_subroutine(asm)
        emit_log_d_subroutine(asm)

        raw, clen = asm.assemble()
        test_bin = tdir / "ulp_harness"
        emit_macho_arm64(raw, clen, test_bin, identifier="ulp_harness")

        res = subprocess.run(
            [str(test_bin), str(in_bin), str(out_bin)],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        assert res.stdout.strip() == "nan,inf,-inf,overflow", f"Unexpected printer output: {res.stdout!r}"

        out_arr = np.frombuffer(out_bin.read_bytes(), dtype="<f8")
        exp_scalar = out_arr[:n_exp]
        exp_vec = out_arr[n_exp : 2 * n_exp]
        log_scalar = out_arr[2 * n_exp :]

        assert np.all(np.isfinite(exp_scalar))
        assert np.all(np.isfinite(exp_vec))
        assert np.all(np.isfinite(log_scalar))

        def max_ulp(got: np.ndarray, ref: np.ndarray) -> int:
            worst = 0
            for g, r in zip(got, ref):
                u = abs(float(g) - float(r)) / math.ulp(float(r)) if r != 0.0 else (0.0 if g == 0.0 else 9999.0)
                worst = max(worst, int(math.ceil(u - 1e-12)))
            return worst

        ref_exp = np.exp(exp_xs)
        ref_log = np.log(log_xs)
        ulp_exp_s = max_ulp(exp_scalar, ref_exp)
        ulp_exp_v = max_ulp(exp_vec, ref_exp)
        ulp_log_s = max_ulp(log_scalar, ref_log)
        assert ulp_exp_s <= 2 and ulp_exp_v <= 2 and ulp_log_s <= 2, (
            f"ULP bound exceeded: exp_s={ulp_exp_s}, exp_v={ulp_exp_v}, log_s={ulp_log_s}"
        )


def test_full_20_scenario_parity_ev_and_nonlinear_convergence() -> None:
    data = load_cge_binary(DATA_BIN)
    model = CGEModel(data)
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        out_arm = tdir / "arm.bin"
        out_simd = tdir / "simd.bin"
        out_c = tdir / "c.bin"

        subprocess.run([str(ARM64_BIN), str(DATA_BIN), str(out_arm), "1"], check=True, timeout=15)
        subprocess.run([str(SIMD_C_BIN), str(DATA_BIN), str(out_simd), "1"], check=True, timeout=15)
        subprocess.run([str(SCALAR_C_BIN), str(DATA_BIN), str(out_c), "1"], check=True, timeout=15)

        h_a, a_arr = _read_out_bin(out_arm)
        _, s_arr = _read_out_bin(out_simd)
        _, c_arr = _read_out_bin(out_c)

        assert h_a["R"] == 6 and h_a["S"] == 6 and h_a["n_scen"] == 20 and h_a["M"] == 126
        assert float(np.max(np.abs(a_arr - s_arr))) < 1e-13
        assert float(np.max(np.abs(a_arr - c_arr))) < 1e-13

        max_py_arm = 0.0
        max_py_simd = 0.0
        max_py_c = 0.0
        max_nl_g4 = 0.0
        max_walras = 0.0
        max_ev_err = 0.0

        for sc in range(data["n_scenarios"]):
            T1 = data["T1_all"][sc]
            u_nl, nl_res, nl_walras = model.solve_nonlinear_exact(T1)
            assert nl_res < 1e-13 and nl_walras < 1e-13

            u_j, u_e, u_g3, u_g4 = model.solve_all_four_matched(
                T1,
                data["euler_steps"],
                data["gragg3_steps"],
                data["gragg4_steps"],
            )
            py_sc = np.stack([u_j, u_e, u_g3, u_g4], axis=0)

            max_py_arm = max(max_py_arm, float(np.max(np.abs(a_arr[:, sc] - py_sc))))
            max_py_simd = max(max_py_simd, float(np.max(np.abs(s_arr[:, sc] - py_sc))))
            max_py_c = max(max_py_c, float(np.max(np.abs(c_arr[:, sc] - py_sc))))

            err_j_nl = float(np.max(np.abs(a_arr[0, sc] - u_nl)))
            err_e_nl = float(np.max(np.abs(a_arr[1, sc] - u_nl)))
            err_g3_nl = float(np.max(np.abs(a_arr[2, sc] - u_nl)))
            err_g4_nl = float(np.max(np.abs(a_arr[3, sc] - u_nl)))

            assert err_g4_nl < err_g3_nl and err_g3_nl < err_e_nl and err_e_nl < err_j_nl, (
                f"Non-monotone error decay on scen {sc}: {err_g4_nl}, {err_g3_nl}, {err_e_nl}, {err_j_nl}"
            )
            max_nl_g4 = max(max_nl_g4, err_g4_nl)
            max_walras = max(max_walras, model.walras_residual(a_arr[3, sc], T1))

            # Independent Hicksian EV verification via Cobb-Douglas expenditure function e(p0, V1) - Y0
            _, _, _, pA_nl, _, Y_nl = model.unpack_core(u_nl)
            # Baseline pA0 == 1.0, so indirect utility V1 = Y1 * prod((pA1/alpha)^(-alpha)),
            # and e(p0=1, V1) = V1 * prod((1/alpha)^alpha) = Y1 * prod(pA1^(-alpha))
            ev_indep = 100.0 * ((Y_nl * np.prod(pA_nl ** (-model.alpha), axis=1)) / model.Y0 - 1.0)
            ev_arm, _ = model.compute_welfare_tot(a_arr[3, sc])
            max_ev_err = max(max_ev_err, float(np.max(np.abs(ev_arm - ev_indep))))

        assert max_py_arm < 1e-13 and max_py_simd < 1e-13 and max_py_c < 1e-13
        assert max_nl_g4 < 1e-11 and max_walras < 1e-11
        assert max_ev_err < 1e-9, f"Independent EV parity error too large: {max_ev_err}"


def test_numeraire_sensitivity_and_cbam_peak() -> None:
    """Verify B0 numeraire sensitivity (USA %EV sign flip at +50%) and EU CBAM peak at +35%."""
    data = load_cge_binary(DATA_BIN)
    model = CGEModel(data)
    regs = ["USA", "CHN", "EUR", "IND", "EAP", "ROW"]

    sens_50 = model.numeraire_sensitivity(data["T1_all"][9], regs)
    for mode, res in sens_50.items():
        assert res["max_nl_residual"] < 1e-13, f"Residual failed for {mode}"
        assert res["walras_residual"] < 1e-13, f"Walras failed for {mode}"

    # Verify documented sign flip of USA %EV at US-CHN +50% across closures
    assert sens_50["w_USA"]["ev_pct"]["USA"] > 0.0
    assert sens_50["w_CHN"]["ev_pct"]["USA"] < 0.0
    assert sens_50["w_ROW"]["ev_pct"]["USA"] < 0.0
    assert sens_50["w_Lweighted"]["ev_pct"]["USA"] < 0.0

    # Verify EU CBAM optimal-tariff peak is at +35% (scen 16), NOT +25% (scen 14)
    ev_cbam = []
    for sc in range(10, 20):
        u_nl, _, _ = model.solve_nonlinear_exact(data["T1_all"][sc])
        ev, _ = model.compute_welfare_tot(u_nl)
        ev_cbam.append(float(ev[2]))  # EUR = index 2
    peak_idx = int(np.argmax(ev_cbam))
    assert peak_idx == 6, f"Expected EU CBAM peak at index 6 (+35%), got index {peak_idx}"
    assert ev_cbam[6] > ev_cbam[4] and ev_cbam[6] > ev_cbam[7]


def test_nonzero_baseline_tariff_t0_path_all_engines() -> None:
    """Verify exact parity when baseline tariffs T0 != 1.0 across ARM64, NEON-C, and Scalar-C."""
    data = load_cge_binary(DATA_BIN)
    R, S = data["R"], data["S"]
    X0 = data["X0"].copy()
    Z0 = data["Z0"].copy()
    T0 = np.ones((R, R, S), dtype=np.float64)
    for o in range(R):
        for d in range(R):
            if o != d:
                T0[o, d, :] = 1.05
    D0 = (T0 * X0).sum(axis=0)
    C0 = D0 - Z0.sum(axis=2)
    assert float(C0.min()) > 0.0
    T1 = T0.copy()
    T1[1, 0, 2] = 1.30
    T1[0, 1, 2] = 1.30

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        in_p = tdir / "t0_in.bin"
        g3 = 2 | (4 << 16) | (6 << 32)
        g4 = 4 | (8 << 16) | (12 << 32) | (16 << 48)
        hdr = struct.pack("<8sQQQQQQQ", b"CGESIL01", R, S, 1, 15, 8, g3, g4)
        in_p.write_bytes(b"".join([
            hdr,
            data["L0"].tobytes(),
            data["K0"].tobytes(),
            Z0.tobytes(),
            C0.tobytes(),
            X0.tobytes(),
            T0.tobytes(),
            data["sigma_va"].tobytes(),
            data["sigma_a"].tobytes(),
            T1.tobytes(),
        ]))
        m = CGEModel(load_cge_binary(in_p))
        u_nl, nl_res, walras = m.solve_nonlinear_exact(T1)
        assert nl_res < 1e-13 and walras < 1e-13

        for name, bpath in NATIVE_BINS:
            out_p = tdir / f"t0_out_{name}.bin"
            subprocess.run([str(bpath), str(in_p), str(out_p), "1"], check=True, timeout=5)
            _, arr = _read_out_bin(out_p)
            assert float(np.max(np.abs(arr[3, 0] - u_nl))) < 1e-11, f"{name} failed nonzero T0 parity"
            assert m.walras_residual(arr[3, 0], T1) < 1e-11, f"{name} failed nonzero T0 Walras"


@pytest.mark.parametrize(
    ("case", "expected_rc"),
    [
        ("missing_args", 1),
        ("zero_reps", 1),
        ("bad_reps", 1),
        ("trailing_reps", 1),
        ("overflow_reps", 1),
        ("missing_file", 2),
        ("short_header", 2),
        ("truncated_payload", 2),
        ("bad_magic", 2),
        ("bad_R", 2),
        ("odd_gragg", 2),
        ("nan_L0", 3),
        ("inf_X0", 3),
        ("neg_K0", 3),
        ("zero_T1", 3),
    ],
)
def test_adversarial_malformed_inputs_exact_exit_codes(case: str, expected_rc: int) -> None:
    """Assert EXACT deterministic exit codes (never crashes/signals) across ARM64, NEON-C, Scalar-C."""
    raw = bytearray(DATA_BIN.read_bytes())
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        bad_in = tdir / "bad.bin"
        out_p = tdir / "out.bin"

        if case == "short_header":
            bad_in.write_bytes(raw[:32])
        elif case == "truncated_payload":
            bad_in.write_bytes(raw[:-8])
        elif case == "bad_magic":
            raw[0:8] = b"BADMAGIC"
            bad_in.write_bytes(raw)
        elif case == "bad_R":
            struct.pack_into("<Q", raw, 8, 99)
            bad_in.write_bytes(raw)
        elif case == "odd_gragg":
            struct.pack_into("<Q", raw, 48, 3 | (4 << 16) | (6 << 32))
            bad_in.write_bytes(raw)
        elif case == "nan_L0":
            struct.pack_into("<d", raw, 64, float("nan"))
            bad_in.write_bytes(raw)
        elif case == "inf_X0":
            struct.pack_into("<d", raw, 64 + 324 * 8, float("inf"))
            bad_in.write_bytes(raw)
        elif case == "neg_K0":
            struct.pack_into("<d", raw, 64 + 36 * 8, -1.0)
            bad_in.write_bytes(raw)
        elif case == "zero_T1":
            struct.pack_into("<d", raw, len(raw) - 8, 0.0)
            bad_in.write_bytes(raw)

        for name, bpath in NATIVE_BINS:
            if case == "missing_args":
                cmd = [str(bpath)]
            elif case == "zero_reps":
                cmd = [str(bpath), str(DATA_BIN), str(out_p), "0"]
            elif case == "bad_reps":
                cmd = [str(bpath), str(DATA_BIN), str(out_p), "abc"]
            elif case == "trailing_reps":
                cmd = [str(bpath), str(DATA_BIN), str(out_p), "1bad"]
            elif case == "overflow_reps":
                cmd = [str(bpath), str(DATA_BIN), str(out_p), "18446744073709551617"]
            elif case == "missing_file":
                cmd = [str(bpath), str(tdir / "nope.bin"), str(out_p)]
            else:
                cmd = [str(bpath), str(bad_in), str(out_p), "1"]

            r = subprocess.run(cmd, capture_output=True, timeout=5, check=False)
            assert r.returncode == expected_rc, (
                f"{name} on {case}: expected exact exit code {expected_rc}, got {r.returncode}"
            )


def test_singular_jacobian_pivot_guard_exits_7_all_engines() -> None:
    """Strictly positive finite SAM with rank-deficient Jacobian must exit 7 across all 3 native engines."""
    data = load_cge_binary(DATA_BIN)
    R, S = data["R"], data["S"]
    va = data["L0"] + data["K0"]
    L0 = 0.5 * va
    K0 = 0.5 * va
    sva = np.full(S, 1e-300, dtype=np.float64)
    T1 = data["T1_all"][0:1]

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        in_p = tdir / "sing.bin"
        out_p = tdir / "sing_out.bin"
        g3 = 2 | (4 << 16) | (6 << 32)
        g4 = 4 | (8 << 16) | (12 << 32) | (16 << 48)
        hdr = struct.pack("<8sQQQQQQQ", b"CGESIL01", R, S, 1, 15, 8, g3, g4)
        in_p.write_bytes(b"".join([
            hdr,
            L0.tobytes(),
            K0.tobytes(),
            data["Z0"].tobytes(),
            data["C0"].tobytes(),
            data["X0"].tobytes(),
            data["T0"].tobytes(),
            sva.tobytes(),
            data["sigma_a"].tobytes(),
            T1.tobytes(),
        ]))
        for name, bpath in NATIVE_BINS:
            r = subprocess.run([str(bpath), str(in_p), str(out_p), "1"], capture_output=True, timeout=5, check=False)
            assert r.returncode == 7, f"{name}: expected singular-matrix exit code 7, got {r.returncode}"


def test_arm64_lu_rejects_infinite_solution_with_exit_7() -> None:
    """Directly verify ARM64 _lu_solve rejects ±Inf back-substitution overflow (1e305 / 1e-10 = +Inf) with rc=7."""
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        asm = Arm64Asm()
        asm.add_f64_const("_inf_piv", 1e-10)
        asm.add_f64_const("_inf_rhs", 1e305)
        asm.add_f64_const("_inf_one", 1.0)

        asm.label("_main")
        asm.stp_pre(FP, LR, SP, -16)
        asm.movz(1, 0x4000)
        emit_mmap_anon(asm, 1, 19, err_code=6)

        # M = 2, STRIDE = 4
        asm.movz(0, 2)
        asm.str(0, 19, CTX_M)
        asm.movz(0, 4)
        asm.str(0, 19, CTX_STRIDE)

        # Slice pointers after CTX_HEADER_SIZE: A (+0), b (+256), mult (+320), act (+384)
        asm.add_imm(0, 19, CTX_HEADER_SIZE)
        asm.str(0, 19, CTX_A)
        asm.add_imm(1, 0, 256)
        asm.str(1, 19, CTX_B)
        asm.add_imm(2, 0, 320)
        asm.str(2, 19, CTX_MULT)
        asm.add_imm(3, 0, 384)
        asm.str(3, 19, CTX_ACT)

        # A = [[1e-10, 0], [0, 1.0]] (row stride = 4 doubles = 32 bytes), b = [1e305, 1.0]
        asm.ldr_d_lit(0, "_inf_piv")
        asm.str_d(0, 0, 0)         # A[0, 0] = 1e-10
        asm.ldr_d_lit(0, "_inf_one")
        asm.str_d(0, 0, 40)        # A[1, 1] = 1.0 (offset 32 + 8)
        asm.ldr_d_lit(0, "_inf_rhs")
        asm.str_d(0, 1, 0)         # b[0] = 1e305 -> b[0]/A[0,0] = +Inf!
        asm.ldr_d_lit(0, "_inf_one")
        asm.str_d(0, 1, 8)         # b[1] = 1.0

        asm.bl("_lu_solve")
        emit_exit(asm, 0)
        emit_lu_solve_subroutine(asm)

        raw, clen = asm.assemble()
        tb = tdir / "lu_inf_test"
        emit_macho_arm64(raw, clen, tb, identifier="lu_inf_test")
        r = subprocess.run([str(tb)], capture_output=True, timeout=5, check=False)
        assert r.returncode == 7, f"Expected exit code 7 on +Inf LU solution, got {r.returncode}"
