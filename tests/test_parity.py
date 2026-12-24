"""Full FP64 parity, nonlinear convergence, Walras closure, ULP, and safety tests."""

from __future__ import annotations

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
from silicon.build_cge import emit_exp_d_subroutine, emit_exp_vec_2d_subroutine, emit_log_d_subroutine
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


def test_manifest_read_only_hashes_and_sam_balance() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert "NOT Proprietary GTAP" in manifest["model_label"]
    assert manifest["sam_balance"]["max_sam_balance_err_usd_tn"] < 1e-12
    for rel, meta in manifest["files"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing manifest file: {rel}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert fp.stat().st_size == meta["bytes"] and digest == meta["sha256"], (
            f"SHA-256 mismatch on {rel}: expected {meta['sha256']}, got {digest}"
        )


def test_transcendental_exp_log_ulp_and_printer_guards() -> None:
    """Directly execute our raw ARM64 _exp_d, _exp_vec_2d, _log_d, and _print_f64 on hardware."""
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        # Build a small test binary that maps an input float64 array [N_exp + N_log],
        # writes [exp_d(x), exp_vec_2d(x), log_d(y)] to output file, AND prints NaN/+Inf/-Inf/overflow.
        exp_xs = np.concatenate([
            np.linspace(-50.0, 50.0, 1000, dtype=np.float64),
            np.array([0.0, -0.0, 1.0, -1.0, 0.34657359, -0.34657359, 699.9, -699.9, 709.0, -708.0], dtype=np.float64),
        ])
        log_xs = np.concatenate([
            np.geomspace(1e-12, 1e12, 1000, dtype=np.float64),
            np.array([0.5, 0.7071067811865476, 1.0, 1.4142135623730951, 2.0, math.e], dtype=np.float64),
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
        asm.ldr(20, 1, 8)   # argv[1]
        asm.ldr(21, 1, 16)  # argv[2]
        asm.mov(0, 20)
        asm.movz(1, 16)
        asm.bl("_open_mmap_ro")
        asm.mov(22, 0)      # in_ptr
        asm.ldr(23, 22, 0)  # n_exp
        asm.ldr(24, 22, 8)  # n_log
        asm.add_imm(25, 22, 16)  # exp_xs
        asm.add(26, 25, 23, 3)   # log_xs

        # Output: (2*n_exp + n_log) * 8 bytes
        asm.lsl_imm(0, 23, 1)
        asm.add(0, 0, 24)
        asm.lsl_imm(27, 0, 3)
        asm.mov_imm64(1, 0x3FFF)
        asm.add(1, 27, 1)
        asm.mov_imm64(2, ~0x3FFF)
        asm.and_reg(1, 1, 2)
        emit_mmap_anon(asm, 1, 28, err_code=6)

        # 1. Scalar _exp_d loop
        asm.movz(19, 0)
        asm.label("_u_e1")
        asm.cmp(19, 23)
        asm.b_cond("hs", "_u_e2")
        asm.ldr_d_reg_lsl3(0, 25, 19)
        asm.bl("_exp_d")
        asm.str_d_reg_lsl3(0, 28, 19)
        asm.add_imm(19, 19, 1)
        asm.b("_u_e1")

        # 2. Vector _exp_vec_2d
        asm.label("_u_e2")
        asm.mov(0, 25)
        asm.add(1, 28, 23, 3)
        asm.mov(2, 23)
        asm.bl("_exp_vec_2d")

        # 3. Scalar _log_d loop
        asm.add(1, 28, 23, 4)  # out + 2*n_exp*8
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

        # Test _print_f64 edge guards (nan, inf, -inf, overflow)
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

        res = subprocess.run([str(test_bin), str(in_bin), str(out_bin)], capture_output=True, text=True, timeout=5, check=True)
        assert res.stdout.strip() == "nan,inf,-inf,overflow", f"Unexpected printer output: {res.stdout!r}"

        out_arr = np.frombuffer(out_bin.read_bytes(), dtype="<f8")
        exp_scalar = out_arr[:n_exp]
        exp_vec = out_arr[n_exp : 2 * n_exp]
        log_scalar = out_arr[2 * n_exp :]

        def max_ulp(got: np.ndarray, ref: np.ndarray) -> int:
            worst = 0
            for g, r in zip(got, ref):
                u = abs(g - r) / math.ulp(r) if r != 0.0 else (0.0 if g == 0.0 else 9999.0)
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


def test_full_20_scenario_parity_and_nonlinear_convergence() -> None:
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

        # Verify against Python linearized solver and independent SciPy nonlinear root oracle
        max_py_joh = 0.0
        max_py_eul = 0.0
        max_py_g3 = 0.0
        max_py_g4 = 0.0
        max_nl_g4 = 0.0
        max_walras = 0.0

        for sc in range(data["n_scenarios"]):
            T1 = data["T1_all"][sc]
            u_nl, nl_res, nl_walras = model.solve_nonlinear_exact(T1)
            assert nl_res < 1e-13 and nl_walras < 1e-13

            u_j = model.solve_johansen(T1)
            u_e = model.solve_euler(T1, data["euler_steps"])
            u_g3 = model.solve_gragg_extrap(T1, data["gragg3_steps"])
            u_g4 = model.solve_gragg_extrap(T1, data["gragg4_steps"])

            max_py_joh = max(max_py_joh, float(np.max(np.abs(a_arr[0, sc] - u_j))))
            max_py_eul = max(max_py_eul, float(np.max(np.abs(a_arr[1, sc] - u_e))))
            max_py_g3 = max(max_py_g3, float(np.max(np.abs(a_arr[2, sc] - u_g3))))
            max_py_g4 = max(max_py_g4, float(np.max(np.abs(a_arr[3, sc] - u_g4))))

            err_j_nl = float(np.max(np.abs(a_arr[0, sc] - u_nl)))
            err_e_nl = float(np.max(np.abs(a_arr[1, sc] - u_nl)))
            err_g3_nl = float(np.max(np.abs(a_arr[2, sc] - u_nl)))
            err_g4_nl = float(np.max(np.abs(a_arr[3, sc] - u_nl)))

            # Strict monotone error decay: Gragg4 < Gragg3 < Euler-8 < Johansen
            assert err_g4_nl < err_g3_nl and err_g3_nl < err_e_nl and err_e_nl < err_j_nl, (
                f"Non-monotone error decay on scen {sc}: {err_g4_nl}, {err_g3_nl}, {err_e_nl}, {err_j_nl}"
            )
            max_nl_g4 = max(max_nl_g4, err_g4_nl)
            max_walras = max(max_walras, model.walras_residual(a_arr[3, sc], T1))

        assert max_py_joh < 1e-13 and max_py_eul < 1e-13 and max_py_g3 < 1e-13 and max_py_g4 < 1e-13
        assert max_nl_g4 < 1e-11 and max_walras < 1e-11


def test_nonzero_baseline_tariff_t0_path() -> None:
    """Verify exact parity when baseline tariffs T0 != 1.0 (tests non-unit T0 code path)."""
    data = load_cge_binary(DATA_BIN)
    R, S = data["R"], data["S"]
    X0 = data["X0"].copy()
    Z0 = data["Z0"].copy()
    T0 = np.ones((R, R, S), dtype=np.float64)
    for o in range(R):
        for d in range(R):
            if o != d:
                T0[o, d, :] = 1.05  # 5% baseline MFN tariff on all imports
    D0 = (T0 * X0).sum(axis=0)
    C0 = D0 - Z0.sum(axis=2)
    assert float(C0.min()) > 0.0
    T1 = T0.copy()
    T1[1, 0, 2] = 1.30  # escalate CHN->USA HMF tariff from 5% to 30%
    T1[0, 1, 2] = 1.30

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        in_p = tdir / "t0_in.bin"
        out_p = tdir / "t0_out.bin"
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
        subprocess.run([str(ARM64_BIN), str(in_p), str(out_p), "1"], check=True, timeout=5)
        _, a_arr = _read_out_bin(out_p)
        m = CGEModel(load_cge_binary(in_p))
        u_nl, nl_res, walras = m.solve_nonlinear_exact(T1)
        assert nl_res < 1e-13 and walras < 1e-13
        assert float(np.max(np.abs(a_arr[3, 0] - u_nl))) < 1e-11
        assert m.walras_residual(a_arr[3, 0], T1) < 1e-11


@pytest.mark.parametrize("case", [
    "missing_args",
    "zero_reps",
    "bad_reps",
    "missing_file",
    "short_header",
    "truncated_payload",
    "bad_magic",
    "bad_R",
    "odd_gragg",
    "nan_L0",
    "inf_X0",
    "neg_K0",
    "zero_T1",
])
def test_adversarial_malformed_inputs_exit_nonzero(case: str) -> None:
    raw = bytearray(DATA_BIN.read_bytes())
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        bad_in = tdir / "bad.bin"
        out_p = tdir / "out.bin"

        if case == "missing_args":
            r = subprocess.run([str(ARM64_BIN)], capture_output=True, timeout=5, check=False)
            assert r.returncode != 0
            return
        if case == "zero_reps":
            r = subprocess.run([str(ARM64_BIN), str(DATA_BIN), str(out_p), "0"], capture_output=True, timeout=5, check=False)
            assert r.returncode != 0
            return
        if case == "bad_reps":
            r = subprocess.run([str(ARM64_BIN), str(DATA_BIN), str(out_p), "abc"], capture_output=True, timeout=5, check=False)
            assert r.returncode != 0
            return
        if case == "missing_file":
            r = subprocess.run([str(ARM64_BIN), str(tdir / "nope.bin"), str(out_p)], capture_output=True, timeout=5, check=False)
            assert r.returncode != 0
            return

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
            # L0(36)+K0(36)+Z0(216)+C0(36) = 324 doubles -> X0 starts at 64 + 324*8
            struct.pack_into("<d", raw, 64 + 324 * 8, float("inf"))
            bad_in.write_bytes(raw)
        elif case == "neg_K0":
            struct.pack_into("<d", raw, 64 + 36 * 8, -1.0)
            bad_in.write_bytes(raw)
        elif case == "zero_T1":
            # T1_all starts at end - 20*216*8
            struct.pack_into("<d", raw, len(raw) - 8, 0.0)
            bad_in.write_bytes(raw)

        r = subprocess.run([str(ARM64_BIN), str(bad_in), str(out_p), "1"], capture_output=True, timeout=5, check=False)
        assert r.returncode != 0, f"Case {case} unexpectedly succeeded (rc=0)"


def test_singular_jacobian_pivot_guard_exits_7() -> None:
    """Strictly positive finite SAM with rank-deficient Jacobian (sigma_va->0, L0==K0) must exit 7."""
    data = load_cge_binary(DATA_BIN)
    R, S = data["R"], data["S"]
    va = data["L0"] + data["K0"]
    L0 = 0.5 * va
    K0 = 0.5 * va
    sva = np.full(S, 1e-300, dtype=np.float64)  # strictly positive, makes L & K clearing rows identical!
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
        r = subprocess.run([str(ARM64_BIN), str(in_p), str(out_p), "1"], capture_output=True, timeout=5, check=False)
        assert r.returncode == 7, f"Expected singular-matrix exit code 7, got {r.returncode}"
