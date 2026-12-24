#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON Mach-O executable emitter for GTAP-Style Multi-Region CGE.

Zero C compiler, zero assembler, zero linker, zero libc/libm calls!
Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 executable (`dist/cge_arm64`, <= 64 KiB)
directly from 32-bit AArch64 instruction words via XNU `svc #0x80` syscalls.

Features:
  - Full GEMPACK-style multi-step linearized CGE engine:
      1. Johansen 1-step linearized equilibrium
      2. Euler N-step log-level integration
      3. Gragg 3-level (2-4-6) Richardson Extrapolation (O(h^6))
      4. Gragg 4-level (4-8-12-16) Richardson Extrapolation (O(h^8), < 1e-11 vs nonlinear root)
  - Pure ARM64 IEEE-754 `exp_d` & `exp_vec_2d` (Cody-Waite + degree-13 Horner, <= 1.0 ULP vs NumPy)
    and `log_d` (range-reduced degree-19 odd Horner with subnormal handling, <= 2.0 ULP vs NumPy)
  - 4-row x 4-column register-blocked 128-bit NEON `.2d` LU factorization with partial pivoting
  - Hardware `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only cycle timer (allocations outside timer)
  - Full input validation (magic, dimensions, overflow-checked file size, finite & positive checks,
    NaN-propagating pivot & singularity guard, non-zero exit codes on malformed/singular inputs).
"""

from __future__ import annotations

import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# CTX struct field byte offsets from callee-saved base pointer X19
CTX_R = 0
CTX_S = 8
CTX_RS = 16
CTX_RRS = 24
CTX_RSS = 32
CTX_M = 40
CTX_STRIDE = 48
CTX_NEXT = 56
CTX_NSCEN = 64
CTX_EULER = 72
CTX_G3_1 = 80
CTX_G3_2 = 88
CTX_G3_3 = 96
CTX_G4_1 = 104
CTX_G4_2 = 112
CTX_G4_3 = 120
CTX_G4_4 = 128
CTX_REPS = 136
CTX_IN_PTR = 144
CTX_OUT_PATH = 152

CTX_L0 = 160
CTX_K0 = 168
CTX_Z0 = 176
CTX_C0 = 184
CTX_X0 = 192
CTX_T0 = 200
CTX_SVA = 208
CTX_SA = 216
CTX_T1_ALL = 224

CTX_Q0 = 232
CTX_D0 = 240
CTX_LBAR = 248
CTX_KBAR = 256
CTX_Y0 = 264
CTX_AZ = 272
CTX_ALPHA = 280
CTX_U0_EXT = 288
CTX_V0 = 296

CTX_A = 312
CTX_B = 320
CTX_MULT = 328
CTX_LEVELS = 336
CTX_TCUR = 344
CTX_VCUR = 352
CTX_DV = 360
CTX_DU0 = 368
CTX_DU = 376
CTX_UPREV = 384
CTX_UCURR = 392
CTX_UNEXT = 400
CTX_GACC = 408

CTX_SL = 416
CTX_SK = 424
CTX_WL = 432
CTX_RK = 440
CTX_PHIZ = 448
CTX_PHIC = 456
CTX_MU = 464
CTX_PSI = 472
CTX_VLAND = 480
CTX_RTAR = 488

CTX_OUT_BUF = 496
CTX_OUT_BYTES = 504
CTX_TICKS = 512
CTX_FREQ = 520
CTX_ACT = 528
CTX_HEADER_SIZE = 576  # 32-byte aligned


def emit_exp_d_subroutine(asm: Arm64Asm) -> None:
    """Emit pure ARM64 FP64 exp(d0) -> d0 (<= 1.0 ULP vs NumPy across normal & near-overflow range).

    Uses Cody-Waite two-part ln(2) range reduction + degree-13 Horner Taylor polynomial
    on [-ln(2)/2, +ln(2)/2], plus split 2^k scaling for both subnormal (k < -1022) and
    near-overflow (k >= 1024, e.g. x in [709.436, 709.7827]). Zero libm calls.
    Preserves x19-x28, d8-d15; clobbers x9-x12, d0-d5.
    """
    asm.add_f64_const("_exp_inv_ln2", 1.44269504088896340736)
    # Exact 86-bit Cody-Waite split of ln(2): LN2_HI has bottom 21 mantissa bits = 0 (exact k*LN2_HI)
    # Verified with 50-digit Decimal: (LN2_HI + LN2_LO) - ln(2) = -1.16e-26
    asm.add_u64_const("_exp_ln2_hi", 0x3FE62E42FEE00000)
    asm.add_u64_const("_exp_ln2_lo", 0x3DEA39EF35793C76)
    # Largest IEEE-754 double whose exp(x) is finite (0x40862E42FEFA39EF ≈ 709.78271289338397)
    asm.add_u64_const("_exp_ovf", 0x40862E42FEFA39EF)
    asm.add_f64_const("_exp_udf", -745.1332191019412)
    asm.add_u64_const("_exp_pinf", 0x7FF0000000000000)
    asm.add_f64_const("_exp_zero", 0.0)
    asm.add_f64_const("_exp_one", 1.0)
    # 1/k! table for k = 13 down to 2
    fact = 1
    inv_facts = []
    for k in range(1, 14):
        fact *= k
        if k >= 2:
            inv_facts.append(1.0 / fact)
    for idx, val in enumerate(reversed(inv_facts)):
        asm.add_f64_const(f"_exp_c{13 - idx}", val)

    asm.label("_exp_d")
    # NaN check: ordered compare d0 with itself
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_exp_ret")

    # Overflow check: d0 > 709.7827 -> +inf
    asm.ldr_d_lit(1, "_exp_ovf")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_exp_not_ovf")
    asm.ldr_d_lit(0, "_exp_pinf")
    asm.ret()

    asm.label("_exp_not_ovf")
    # Underflow check: d0 < -745.1332 -> 0.0
    asm.ldr_d_lit(1, "_exp_udf")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_exp_in_range")
    asm.ldr_d_lit(0, "_exp_zero")
    asm.ret()

    asm.label("_exp_in_range")
    # k = round_nearest(x * (1/ln2))
    asm.ldr_d_lit(1, "_exp_inv_ln2")
    asm.fmul_d(2, 0, 1)
    asm.fcvtns_x_d(9, 2)  # x9 = k (signed int64)
    asm.scvtf_d_x(2, 9)  # d2 = float(k)

    # r = (x - k * LN2_HI) - k * LN2_LO
    asm.ldr_d_lit(3, "_exp_ln2_hi")
    asm.fmsub_d(1, 2, 3, 0)  # d1 = x - k * LN2_HI
    asm.ldr_d_lit(3, "_exp_ln2_lo")
    asm.fmsub_d(1, 2, 3, 1)  # d1 = r, |r| <= 0.346574

    # Degree-13 Horner: p = 1 + r*(1 + r*(c2 + r*(c3 + ... + r*c13)))
    asm.ldr_d_lit(0, "_exp_c13")
    for k in range(12, 1, -1):
        asm.ldr_d_lit(2, f"_exp_c{k}")
        asm.fmadd_d(0, 0, 1, 2)
    asm.ldr_d_lit(2, "_exp_one")
    asm.fmadd_d(0, 0, 1, 2)  # p = 1 + r*(...)
    asm.fmadd_d(0, 0, 1, 2)  # exp(r) = 1 + r*p

    # Scale by 2^k (handle subnormal k < -1022 and near-overflow k >= 1024 via split scaling)
    asm.mov_imm64(10, -1022)
    asm.cmp(9, 10)
    asm.b_cond("lt", "_exp_subnorm")
    asm.movz(10, 1024)
    asm.cmp(9, 10)
    asm.b_cond("ge", "_exp_hi_scale")
    # Normal range (-1022 <= k <= 1023): scale = bitcast((k + 1023) << 52)
    asm.add_imm(10, 9, 1023)
    asm.lsl_imm(10, 10, 52)
    asm.fmov_d_x(3, 10)
    asm.fmul_d(0, 0, 3)
    asm.ret()

    asm.label("_exp_hi_scale")
    # Near-overflow range (k == 1024, exp(r) < 1): split 2^k = 2^(k - 512) * 2^512
    asm.sub_imm(10, 9, 512)
    asm.add_imm(10, 10, 1023)
    asm.lsl_imm(10, 10, 52)
    asm.fmov_d_x(3, 10)
    asm.fmul_d(0, 0, 3)
    asm.movz(11, 1535)  # 1023 + 512 = 1535 -> 2^512
    asm.lsl_imm(11, 11, 52)
    asm.fmov_d_x(4, 11)
    asm.fmul_d(0, 0, 4)
    asm.ret()

    asm.label("_exp_subnorm")
    # Split 2^k = 2^(-512) * 2^(k + 512)
    asm.add_imm(10, 9, 1023)
    asm.add_imm(10, 10, 512)
    asm.lsl_imm(10, 10, 52)
    asm.fmov_d_x(3, 10)
    asm.fmul_d(0, 0, 3)
    asm.movz(11, 511)  # 1023 - 512 = 511
    asm.lsl_imm(11, 11, 52)
    asm.fmov_d_x(4, 11)
    asm.fmul_d(0, 0, 4)

    asm.label("_exp_ret")
    asm.ret()


def emit_exp_vec_2d_subroutine(asm: Arm64Asm) -> None:
    """4-wide interleaved 128-bit NEON `.2d` vectorized exp(src[0..n-1]) -> dst[0..n-1] (<= 1.0 ULP vs NumPy).

    Keeps all Cody-Waite & degree-13 Horner constants register-resident in v16..v31 across the loop.
    Falls back to scalar `_exp_d` for any lane with |x| >= 700 or NaN/Inf, and for odd tail.
    Input: x0 = src, x1 = dst, x2 = count.
    Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x11, v0-v7, v16-v31.
    """
    asm.add_f64_const("_exp_safe_hi", 700.0)
    asm.add_u64_const("_exp_bias1023", 1023)

    asm.label("_exp_vec_2d")
    asm.stp_pre(FP, LR, SP, -16)

    # Load all polynomial & range-reduction constants ONCE into v16..v31 (zero rodata loads in loop!)
    asm.ldr_d_lit(16, "_exp_inv_ln2");  asm.dup_2d_elem0(16, 16)
    asm.ldr_d_lit(17, "_exp_ln2_hi");   asm.dup_2d_elem0(17, 17)
    asm.ldr_d_lit(18, "_exp_ln2_lo");   asm.dup_2d_elem0(18, 18)
    asm.ldr_d_lit(19, "_exp_one");      asm.dup_2d_elem0(19, 19)
    asm.ldr_d_lit(20, "_exp_safe_hi");  asm.dup_2d_elem0(20, 20)
    asm.ldr_d_lit(21, "_exp_bias1023"); asm.dup_2d_elem0(21, 21)
    # v22..v31 = c13, c12, c11, c10, c9, c8, c7, c6, c5, c4; load c3, c2 in loop? Wait: we have 10 regs
    # (v22..v31 = c11..c2 = 10 coeffs! And c13, c12 are tiny: keep c11..c2 in v22..v31 -> only 2 loads!)
    # Even better: v22..v31 = c11, c10, c9, c8, c7, c6, c5, c4, c3, c2!
    for idx, k in enumerate(range(11, 1, -1)):
        vreg = 22 + idx
        asm.ldr_d_lit(vreg, f"_exp_c{k}")
        asm.dup_2d_elem0(vreg, vreg)
    # Put c13 and c12 in v6, v7? We only need v0..v5 as temporaries!
    asm.ldr_d_lit(6, "_exp_c13"); asm.dup_2d_elem0(6, 6)
    asm.ldr_d_lit(7, "_exp_c12"); asm.dup_2d_elem0(7, 7)

    asm.label("_ev_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_ev_loop2")

    # Load 4 doubles (2x 128-bit NEON vectors) -> hides 4-cycle FMA Horner latency across 2 independent chains!
    asm.ldp_q(0, 1, 0, 0)           # v0 = x_a, v1 = x_b
    asm.fabs_2d(4, 0)
    asm.fabs_2d(5, 1)
    asm.fcmgt_2d(4, 20, 4)
    asm.fcmgt_2d(5, 20, 5)
    asm.and_v16b(4, 4, 5)
    asm.fmov_x_d(9, 4)
    asm.umov_x_d1(10, 4)
    asm.and_reg(9, 9, 10)
    asm.cmn_imm(9, 1)
    asm.b_cond("ne", "_ev_loop2")   # fallback to 2-wide/scalar guard if any lane >= 700 or NaN

    # Range reduction for both vectors a (v0) and b (v1)
    asm.fmul_2d(2, 0, 16)
    asm.fmul_2d(3, 1, 16)
    asm.fcvtns_2d(2, 2)             # k_a
    asm.fcvtns_2d(3, 3)             # k_b
    asm.scvtf_2d(4, 2)              # fk_a
    asm.scvtf_2d(5, 3)              # fk_b
    # Scale factors ((k + 1023) << 52) saved on stack [SP-32] while Horner runs
    asm.add_2d(2, 2, 21)
    asm.add_2d(3, 3, 21)
    asm.shl_2d_52(2, 2)
    asm.shl_2d_52(3, 3)
    asm.sub_imm(SP, SP, 32)
    asm.stp_q(2, 3, SP, 0)

    # r_a = x_a - fk_a*LN2_HI - fk_a*LN2_LO (in v0), r_b in v1
    asm.fmls_2d(0, 4, 17)
    asm.fmls_2d(1, 5, 17)
    asm.fmls_2d(0, 4, 18)
    asm.fmls_2d(1, 5, 18)

    # Interleaved degree-13 Horner on (v0, v1) with alternating accumulators (v2,v3) <-> (v4,v5)
    asm.orr_v16b(2, 7, 7)
    asm.orr_v16b(3, 7, 7)
    asm.fmla_2d(2, 0, 6)            # c12 + r_a * c13
    asm.fmla_2d(3, 1, 6)            # c12 + r_b * c13
    cur_a, cur_b, nxt_a, nxt_b = 2, 3, 4, 5
    for vreg in range(22, 32):
        asm.orr_v16b(nxt_a, vreg, vreg)
        asm.orr_v16b(nxt_b, vreg, vreg)
        asm.fmla_2d(nxt_a, 0, cur_a)
        asm.fmla_2d(nxt_b, 1, cur_b)
        cur_a, cur_b, nxt_a, nxt_b = nxt_a, nxt_b, cur_a, cur_b
    # p = 1 + r*p; exp(r) = 1 + r*p
    asm.orr_v16b(nxt_a, 19, 19)
    asm.orr_v16b(nxt_b, 19, 19)
    asm.fmla_2d(nxt_a, 0, cur_a)
    asm.fmla_2d(nxt_b, 1, cur_b)
    asm.orr_v16b(cur_a, 19, 19)
    asm.orr_v16b(cur_b, 19, 19)
    asm.fmla_2d(cur_a, 0, nxt_a)
    asm.fmla_2d(cur_b, 1, nxt_b)

    # Restore 2^k scales and multiply
    asm.ldp_q(nxt_a, nxt_b, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.fmul_2d(cur_a, cur_a, nxt_a)
    asm.fmul_2d(cur_b, cur_b, nxt_b)
    asm.stp_q_post(cur_a, cur_b, 1, 32)
    asm.add_imm(0, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_ev_loop4")

    asm.label("_ev_loop2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_ev_tail")

    asm.ldr_q(0, 0, 0)              # v0.2d = [x0, x1]
    # Fast-path guard: check BOTH lanes finite and |x| < 700.0 (NaN -> 0 -> slow path!)
    asm.fabs_2d(4, 0)
    asm.fcmgt_2d(4, 20, 4)          # all-1s per lane iff 700.0 > |x|
    asm.fmov_x_d(9, 4)              # lane 0 mask
    asm.umov_x_d1(10, 4)            # lane 1 mask
    asm.and_reg(9, 9, 10)
    asm.cmn_imm(9, 1)               # Z=1 iff x9 == 0xFFFF_FFFF_FFFF_FFFF
    asm.b_cond("ne", "_ev_slow2")

    # Fast 2-wide NEON Cody-Waite range reduction
    asm.fmul_2d(1, 0, 16)           # x * inv_ln2
    asm.fcvtns_2d(2, 1)             # v2.2d = k (int64x2)
    asm.scvtf_2d(3, 2)              # v3.2d = float(k)
    asm.orr_v16b(1, 0, 0)           # v1 = x
    asm.fmls_2d(1, 3, 17)           # r = x - k * LN2_HI
    asm.fmls_2d(1, 3, 18)           # r = r - k * LN2_LO

    # Degree-13 Horner alternating v4 <-> v5 (zero extra moves!)
    asm.orr_v16b(4, 7, 7)
    asm.fmla_2d(4, 1, 6)
    ca, na = 4, 5
    for vreg in range(22, 32):
        asm.orr_v16b(na, vreg, vreg)
        asm.fmla_2d(na, 1, ca)
        ca, na = na, ca
    asm.orr_v16b(na, 19, 19)
    asm.fmla_2d(na, 1, ca)
    asm.orr_v16b(ca, 19, 19)
    asm.fmla_2d(ca, 1, na)

    # Scale by 2^k in 2-wide NEON: ((k + 1023) << 52)
    asm.add_2d(2, 2, 21)
    asm.shl_2d_52(2, 2)
    asm.fmul_2d(ca, ca, 2)
    asm.str_q_post(ca, 1, 16)
    asm.add_imm(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_ev_loop2")

    asm.label("_ev_slow2")
    # Save x0, x1, x2 and process 2 elements via exact scalar _exp_d (preserving v6, v7, v16..v31!)
    asm.stp_pre(0, 1, SP, -16)
    asm.stp_pre(2, 17, SP, -16)
    asm.ldr_d(0, 0, 0)
    asm.bl("_exp_d")
    asm.ldr(1, SP, 24)              # dst
    asm.str_d(0, 1, 0)
    asm.ldr(0, SP, 16)              # src
    asm.ldr_d(0, 0, 8)
    asm.bl("_exp_d")
    asm.ldp_post(2, 17, SP, 16)
    asm.ldp_post(0, 1, SP, 16)
    asm.str_d(0, 1, 8)
    asm.add_imm(0, 0, 16)
    asm.add_imm(1, 1, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_ev_loop2")

    asm.label("_ev_tail")
    asm.cbz(2, "_ev_done")
    asm.stp_pre(1, 17, SP, -16)
    asm.ldr_d(0, 0, 0)
    asm.bl("_exp_d")
    asm.ldp_post(1, 17, SP, 16)
    asm.str_d(0, 1, 0)

    asm.label("_ev_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_log_d_subroutine(asm: Arm64Asm) -> None:
    """Emit pure ARM64 FP64 ln(d0) -> d0 (<= 2.0 ULP vs NumPy for all positive finite d0, incl. subnormals).

    Normalizes positive subnormals by multiplying by exact 2^54 (subtracting 54 from exponent),
    range-reduces m into [sqrt(0.5), sqrt(2)], computes s = (m - 1)/(m + 1) (|s| <= 0.17157),
    evaluates degree-19 odd Horner series 2*s*(1 + s^2/3 + ... + s^18/19) + e*LN2.
    Preserves x19-x28, d8-d15; clobbers x9-x13, d0-d5.
    """
    asm.add_f64_const("_log_sqrt2", 1.41421356237309504880)
    asm.add_f64_const("_log_half", 0.5)
    asm.add_f64_const("_log_one", 1.0)
    asm.add_f64_const("_log_two", 2.0)
    asm.add_f64_const("_log_two54", float(1 << 54))
    for k in range(19, 1, -2):
        asm.add_f64_const(f"_log_c{k}", 1.0 / k)

    asm.label("_log_d")
    # Validate d0 > 0 and finite (else exit code 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_log_pos")
    emit_exit(asm, 3)

    asm.label("_log_pos")
    asm.fmov_x_d(9, 0)
    asm.lsr_imm(10, 9, 52)
    asm.movz(11, 0x7FF)
    asm.and_reg(10, 10, 11)
    asm.cmp(10, 11)
    asm.b_cond("ne", "_log_finite")
    emit_exit(asm, 3)

    asm.label("_log_finite")
    # Handle positive subnormals (exp_bits == 0) by exact 2^54 scaling
    asm.cbnz(10, "_log_normal")
    asm.ldr_d_lit(1, "_log_two54")
    asm.fmul_d(0, 0, 1)
    asm.fmov_x_d(9, 0)
    asm.lsr_imm(10, 9, 52)
    asm.and_reg(10, 10, 11)
    # Unbiased exponent e = exp_bits - 1023 - 54 = exp_bits - 1077
    asm.sub_imm(10, 10, 1077)
    asm.b("_log_extract_m")

    asm.label("_log_normal")
    # Unbiased exponent e = exp_bits - 1023 in x10
    asm.sub_imm(10, 10, 1023)

    asm.label("_log_extract_m")
    # Extract mantissa m in [1.0, 2.0): clear top 12 bits, OR with 0x3FF0000000000000
    asm.mov_imm64(11, 0x000FFFFFFFFFFFFF)
    asm.and_reg(12, 9, 11)
    asm.mov_imm64(13, 0x3FF0000000000000)
    asm.orr_reg(12, 12, 13)
    asm.fmov_d_x(1, 12)  # d1 = m in [1, 2)

    # If m >= sqrt(2), m *= 0.5 and e += 1
    asm.ldr_d_lit(2, "_log_sqrt2")
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_log_m_ready")
    asm.ldr_d_lit(2, "_log_half")
    asm.fmul_d(1, 1, 2)
    asm.add_imm(10, 10, 1)

    asm.label("_log_m_ready")
    # s = (m - 1) / (m + 1), s2 = s * s
    asm.ldr_d_lit(2, "_log_one")
    asm.fsub_d(3, 1, 2)  # m - 1
    asm.fadd_d(4, 1, 2)  # m + 1
    asm.fdiv_d(1, 3, 4)  # d1 = s
    asm.fmul_d(2, 1, 1)  # d2 = s^2

    # Horner in s^2: p = 1/19, p = p*s2 + 1/17, ..., p = p*s2 + 1.0
    asm.ldr_d_lit(0, "_log_c19")
    for k in range(17, 1, -2):
        asm.ldr_d_lit(3, f"_log_c{k}")
        asm.fmadd_d(0, 0, 2, 3)
    asm.ldr_d_lit(3, "_log_one")
    asm.fmadd_d(0, 0, 2, 3)

    # ln(m) = (2 * s) * p
    asm.ldr_d_lit(3, "_log_two")
    asm.fmul_d(1, 1, 3)  # 2*s
    asm.fmul_d(0, 0, 1)  # d0 = ln(m)

    # Add e * LN2_LO then e * LN2_HI
    asm.scvtf_d_x(4, 10)
    asm.ldr_d_lit(3, "_exp_ln2_lo")
    asm.fmadd_d(0, 4, 3, 0)
    asm.ldr_d_lit(3, "_exp_ln2_hi")
    asm.fmadd_d(0, 4, 3, 0)
    asm.ret()


def emit_validate_array_subroutine(asm: Arm64Asm) -> None:
    """Validate float64 array: x0 = ptr, x1 = count, x2 = mode (0: finite & >= 0, 1: finite & > 0).

    Exits with code 3 on any NaN, Inf, or sign violation.
    Preserves x19-x28; clobbers x0-x5, d0.
    """
    asm.label("_validate_f64")
    asm.movz(3, 0)  # idx = 0
    asm.mov_imm64(4, 0x7FF0000000000000)

    asm.label("_val_loop")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_val_done")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    # Check finite: (bits & 0x7FF0...) != 0x7FF0...
    asm.fmov_x_d(5, 0)
    asm.and_reg(5, 5, 4)
    asm.cmp(5, 4)
    asm.b_cond("ne", "_val_fin_ok")
    emit_exit(asm, 3)

    asm.label("_val_fin_ok")
    asm.fcmp_d_zero(0)
    asm.cbnz(2, "_val_strict_pos")
    # mode 0: require >= 0 (ordered ge; NaN already excluded)
    asm.b_cond("ge", "_val_next")
    emit_exit(asm, 3)

    asm.label("_val_strict_pos")
    # mode 1: require > 0 (ordered gt)
    asm.b_cond("gt", "_val_next")
    emit_exit(asm, 3)

    asm.label("_val_next")
    asm.add_imm(3, 3, 1)
    asm.b("_val_loop")

    asm.label("_val_done")
    asm.ret()


def emit_lu_solve_subroutine(asm: Arm64Asm) -> None:
    """Register-blocked 4-row x 4-col 128-bit NEON `.2d` LU solver with partial pivoting.

    Solves A * x = b in-place (solution written to CTX_B[0..M-1]).
    Guards against NaN (`b.vs`) and singular pivots (`|piv| <= 1e-14`) with exit code 7.
    Uses CTX (x19): CTX_A, CTX_B, CTX_MULT, CTX_M, CTX_STRIDE.
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.add_f64_const("_lu_piv_eps", 1e-14)
    asm.add_f64_const("_lu_neg1", -1.0)
    asm.add_f64_const("_lu_one", 1.0)
    asm.add_f64_const("_lu_zero", 0.0)

    asm.label("_lu_solve")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 17, SP, -16)
    # Save callee-saved d8-d15
    asm.sub_imm(SP, SP, 64)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)
    asm.stp_d(12, 13, SP, 32)
    asm.stp_d(14, 15, SP, 48)

    asm.ldr(20, 19, CTX_A)       # x20 = A base
    asm.ldr(21, 19, CTX_B)       # x21 = b base
    asm.ldr(22, 19, CTX_MULT)    # x22 = mult base
    asm.ldr(23, 19, CTX_M)       # x23 = M
    asm.ldr(24, 19, CTX_STRIDE)  # x24 = STRIDE (doubles)
    asm.lsl_imm(25, 24, 3)       # x25 = row_bytes = STRIDE * 8

    # Outer pivot loop k = 0 .. M-1 (x26 = k, x27 = &A[k, 0])
    asm.movz(26, 0)
    asm.mov(27, 20)

    asm.label("_lu_k_loop")
    asm.cmp(26, 23)
    asm.b_cond("hs", "_lu_backsub")

    # 1. Partial pivoting: scan i = k .. M-1 for max |A[i, k]|
    asm.mov(0, 26)            # x0 = best_row = k
    asm.ldr_d_lit(0, "_lu_neg1")  # d0 = best_abs = -1.0
    asm.mov(1, 26)            # x1 = i = k
    asm.add(2, 27, 26, 3)     # x2 = &A[i, k]

    asm.label("_lu_piv_scan")
    asm.cmp(1, 23)
    asm.b_cond("hs", "_lu_piv_done")
    asm.ldr_d(1, 2, 0)
    # Explicit finite guard on A[i, k] (rejects BOTH NaN and ±Inf, matching C isfinite())
    asm.fmov_x_d(9, 1)
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.and_reg(9, 9, 10)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_lu_piv_not_nan")
    emit_exit(asm, 7)

    asm.label("_lu_piv_not_nan")
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_lu_piv_next")  # if val <= best_abs, skip (both finite here)
    asm.fmov_d(0, 1)
    asm.mov(0, 1)  # best_row = i

    asm.label("_lu_piv_next")
    asm.add_imm(1, 1, 1)
    asm.add(2, 2, 25)  # next row same col
    asm.b("_lu_piv_scan")

    asm.label("_lu_piv_done")
    # Guard singularity: require best_abs > 1e-14 (ordered gt)
    asm.ldr_d_lit(1, "_lu_piv_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_lu_piv_ok")
    emit_exit(asm, 7)

    asm.label("_lu_piv_ok")
    # 2. Swap row k and best_row (x0) across columns k .. M-1, plus b[k] <-> b[best_row]
    asm.cmp(0, 26)
    asm.b_cond("eq", "_lu_no_swap")

    asm.madd(1, 0, 25, 20)   # x1 = &A[best_row, 0]
    asm.add(2, 27, 26, 3)    # x2 = &A[k, k]
    asm.add(3, 1, 26, 3)     # x3 = &A[best_row, k]
    asm.sub(4, 23, 26)       # x4 = rem = M - k

    asm.label("_lu_swap_q")
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_lu_swap_tail")
    asm.ldr_q(0, 2, 0)
    asm.ldr_q(1, 3, 0)
    asm.str_q_post(1, 2, 16)
    asm.str_q_post(0, 3, 16)
    asm.sub_imm(4, 4, 2)
    asm.b("_lu_swap_q")

    asm.label("_lu_swap_tail")
    asm.cbz(4, "_lu_swap_b")
    asm.ldr_d(0, 2, 0)
    asm.ldr_d(1, 3, 0)
    asm.str_d(1, 2, 0)
    asm.str_d(0, 3, 0)

    asm.label("_lu_swap_b")
    asm.ldr_d_reg_lsl3(0, 21, 26)
    asm.ldr_d_reg_lsl3(1, 21, 0)
    asm.str_d_reg_lsl3(1, 21, 26)
    asm.str_d_reg_lsl3(0, 21, 0)

    asm.label("_lu_no_swap")
    # 3. Compute inv_piv = 1.0 / A[k, k], compact non-zero multipliers (act_ptr[n_act], mult[n_act]),
    #    and update b[i] -= m_i * b[k]. (CGE Jacobians are ~80% sparse in factor/price columns!)
    asm.ldr_d_reg_lsl3(2, 27, 26)   # d2 = A[k, k]
    asm.ldr_d_lit(3, "_lu_one")
    asm.fdiv_d(2, 3, 2)             # d2 = inv_piv
    asm.ldr_d_reg_lsl3(3, 21, 26)   # d3 = b[k]

    asm.add_imm(1, 26, 1)           # x1 = i = k + 1
    asm.add(2, 27, 25)              # x2 = &A[k+1, 0]
    asm.add(2, 2, 26, 3)            # x2 = &A[k+1, k]
    asm.ldr_d_lit(4, "_lu_zero")
    asm.ldr(12, 19, CTX_ACT)        # x12 = act_ptr array (pointers to &A[i, k+1])
    asm.movz(13, 0)                 # x13 = n_act = 0

    asm.label("_lu_mult_loop")
    asm.cmp(1, 23)
    asm.b_cond("hs", "_lu_mult_done")
    asm.ldr_d(0, 2, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_lu_mult_next")
    asm.fmul_d(0, 0, 2)             # m_i = A[i, k] * inv_piv
    asm.str_d_reg_lsl3(0, 22, 13)   # mult[n_act] = m_i
    asm.add_imm(14, 2, 8)           # &A[i, k+1]
    asm.str_reg_lsl3(14, 12, 13)    # act[n_act] = &A[i, k+1]
    asm.add_imm(13, 13, 1)          # n_act++
    asm.str_d(4, 2, 0)              # zero A[i, k]
    asm.ldr_d_reg_lsl3(1, 21, 1)    # b[i]
    asm.fmsub_d(1, 0, 3, 1)         # b[i] -= m_i * b[k]
    asm.str_d_reg_lsl3(1, 21, 1)
    asm.label("_lu_mult_next")
    asm.add_imm(1, 1, 1)
    asm.add(2, 2, 25)
    asm.b("_lu_mult_loop")

    asm.label("_lu_mult_done")
    # 4. 4-row x 4-col (2x NEON .2d) register-blocked trailing update over n_act active rows
    asm.cbz(13, "_lu_k_next")
    asm.add_imm(1, 26, 1)           # k + 1
    asm.sub(28, 23, 1)              # x28 = rem_cols = M - (k + 1)
    asm.cbz(28, "_lu_k_next")

    # x3 = &A[k, k+1] (pivot row start)
    asm.add(3, 27, 1, 3)
    asm.movz(1, 0)                  # x1 = idx = 0 .. n_act-1

    asm.label("_lu_4row_loop")
    asm.add_imm(5, 1, 3)
    asm.cmp(5, 13)
    asm.b_cond("hs", "_lu_1row_loop")

    # Broadcast 4 compacted multipliers into v0.2d, v1.2d, v2.2d, v3.2d
    asm.add(5, 22, 1, 3)            # &mult[idx]
    asm.ldp_d(0, 1, 5, 0)
    asm.ldp_d(2, 3, 5, 16)
    asm.dup_2d_elem0(0, 0)
    asm.dup_2d_elem0(1, 1)
    asm.dup_2d_elem0(2, 2)
    asm.dup_2d_elem0(3, 3)

    # Load 4 compacted row pointers directly from act[idx..idx+3]
    asm.add(5, 12, 1, 3)
    asm.ldp(7, 8, 5, 0)             # r0, r1
    asm.ldp(9, 10, 5, 16)           # r2, r3
    asm.mov(6, 3)                   # p_piv = &A[k, k+1]
    asm.mov(11, 28)                 # col counter

    asm.label("_lu_4x4_col")
    asm.cmp_imm(11, 4)
    asm.b_cond("lo", "_lu_4x2_col")
    # Load 4 doubles (2 NEON 128-bit vectors) from pivot row ONCE -> 4x register reuse!
    asm.ldp_q_post(4, 5, 6, 32)
    # Row 0
    asm.ldp_q(8, 9, 7, 0)
    asm.fmls_2d(8, 0, 4)
    asm.fmls_2d(9, 0, 5)
    asm.stp_q_post(8, 9, 7, 32)
    # Row 1
    asm.ldp_q(10, 11, 8, 0)
    asm.fmls_2d(10, 1, 4)
    asm.fmls_2d(11, 1, 5)
    asm.stp_q_post(10, 11, 8, 32)
    # Row 2
    asm.ldp_q(12, 13, 9, 0)
    asm.fmls_2d(12, 2, 4)
    asm.fmls_2d(13, 2, 5)
    asm.stp_q_post(12, 13, 9, 32)
    # Row 3
    asm.ldp_q(14, 15, 10, 0)
    asm.fmls_2d(14, 3, 4)
    asm.fmls_2d(15, 3, 5)
    asm.stp_q_post(14, 15, 10, 32)
    asm.sub_imm(11, 11, 4)
    asm.b("_lu_4x4_col")

    asm.label("_lu_4x2_col")
    asm.cmp_imm(11, 2)
    asm.b_cond("lo", "_lu_4x1_col")
    asm.ldr_q_post(4, 6, 16)
    asm.ldr_q(8, 7, 0)
    asm.fmls_2d(8, 0, 4)
    asm.str_q_post(8, 7, 16)
    asm.ldr_q(10, 8, 0)
    asm.fmls_2d(10, 1, 4)
    asm.str_q_post(10, 8, 16)
    asm.ldr_q(12, 9, 0)
    asm.fmls_2d(12, 2, 4)
    asm.str_q_post(12, 9, 16)
    asm.ldr_q(14, 10, 0)
    asm.fmls_2d(14, 3, 4)
    asm.str_q_post(14, 10, 16)
    asm.sub_imm(11, 11, 2)

    asm.label("_lu_4x1_col")
    asm.cbz(11, "_lu_4row_next")
    asm.ldr_d(4, 6, 0)
    asm.ldr_d(8, 7, 0)
    asm.fmsub_d(8, 0, 4, 8)
    asm.str_d(8, 7, 0)
    asm.ldr_d(10, 8, 0)
    asm.fmsub_d(10, 1, 4, 10)
    asm.str_d(10, 8, 0)
    asm.ldr_d(12, 9, 0)
    asm.fmsub_d(12, 2, 4, 12)
    asm.str_d(12, 9, 0)
    asm.ldr_d(14, 10, 0)
    asm.fmsub_d(14, 3, 4, 14)
    asm.str_d(14, 10, 0)

    asm.label("_lu_4row_next")
    asm.add_imm(1, 1, 4)
    asm.b("_lu_4row_loop")

    # Remaining 0..3 active rows: 1-row NEON .2d loop
    asm.label("_lu_1row_loop")
    asm.cmp(1, 13)
    asm.b_cond("hs", "_lu_k_next")
    asm.ldr_d_reg_lsl3(0, 22, 1)
    asm.dup_2d_elem0(0, 0)
    asm.mov(6, 3)
    asm.ldr_reg_lsl3(7, 12, 1)
    asm.mov(11, 28)

    asm.label("_lu_1x2_col")
    asm.cmp_imm(11, 2)
    asm.b_cond("lo", "_lu_1x1_col")
    asm.ldr_q_post(4, 6, 16)
    asm.ldr_q(8, 7, 0)
    asm.fmls_2d(8, 0, 4)
    asm.str_q_post(8, 7, 16)
    asm.sub_imm(11, 11, 2)
    asm.b("_lu_1x2_col")

    asm.label("_lu_1x1_col")
    asm.cbz(11, "_lu_1row_next")
    asm.ldr_d(4, 6, 0)
    asm.ldr_d(8, 7, 0)
    asm.fmsub_d(8, 0, 4, 8)
    asm.str_d(8, 7, 0)

    asm.label("_lu_1row_next")
    asm.add_imm(1, 1, 1)
    asm.b("_lu_1row_loop")

    asm.label("_lu_k_next")
    asm.add_imm(26, 26, 1)
    asm.add(27, 27, 25)
    asm.b("_lu_k_loop")

    # 5. Back-substitution with 4-wide NEON .2d dot product
    asm.label("_lu_backsub")
    asm.sub_imm(26, 23, 1)          # i = M - 1
    asm.madd(27, 26, 25, 20)        # &A[M-1, 0]

    asm.label("_lu_bs_loop")
    asm.add_imm(1, 26, 1)           # j = i + 1
    asm.sub(2, 23, 1)               # cnt = M - (i + 1)
    asm.add(3, 27, 1, 3)            # &A[i, i+1]
    asm.add(4, 21, 1, 3)            # &b[i+1]
    asm.eor_v16b(0, 0, 0)           # acc0 = [0, 0]
    asm.eor_v16b(1, 1, 1)           # acc1 = [0, 0]

    asm.label("_lu_bs_q4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_lu_bs_q2")
    asm.ldp_q_post(2, 3, 3, 32)
    asm.ldp_q_post(4, 5, 4, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.sub_imm(2, 2, 4)
    asm.b("_lu_bs_q4")

    asm.label("_lu_bs_q2")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_lu_bs_tail")
    asm.ldr_q_post(2, 3, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.fmla_2d(0, 2, 4)
    asm.sub_imm(2, 2, 2)

    asm.label("_lu_bs_tail")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)               # d0 = horizontal dot sum
    asm.cbz(2, "_lu_bs_div")
    asm.ldr_d(2, 3, 0)
    asm.ldr_d(4, 4, 0)
    asm.fmadd_d(0, 2, 4, 0)

    asm.label("_lu_bs_div")
    asm.ldr_d_reg_lsl3(1, 21, 26)   # b[i]
    asm.fsub_d(1, 1, 0)             # b[i] - sum
    asm.ldr_d_reg_lsl3(2, 27, 26)   # A[i, i]
    asm.fdiv_d(1, 1, 2)
    # Verify finite solution (rejects BOTH NaN and ±Inf via exponent mask 0x7FF, matching C isfinite())
    asm.fmov_x_d(9, 1)
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.and_reg(9, 9, 10)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_lu_bs_fin")
    emit_exit(asm, 7)

    asm.label("_lu_bs_fin")
    asm.str_d_reg_lsl3(1, 21, 26)
    asm.cbz(26, "_lu_done")
    asm.sub_imm(26, 26, 1)
    asm.sub(27, 27, 25)
    asm.b("_lu_bs_loop")

    asm.label("_lu_done")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(12, 13, SP, 32)
    asm.ldp_d(14, 15, SP, 48)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(28, 17, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_assemble_and_solve_subroutine(asm: Arm64Asm) -> None:
    """Assemble exact CGE linearized Jacobian A(X, T)*du = B(X, T)*dv, solve via NEON LU,
    and compute auxiliary log-derivatives dL, dK, dX.

    Input:
      x0 = u_ext_ptr (N_ext doubles)
      x1 = v_cur_ptr (RRS doubles)
      x2 = dv_ptr    (RRS doubles)
      x3 = du_out_ptr (N_ext doubles)
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_assemble_and_solve")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 17, SP, -16)
    asm.sub_imm(SP, SP, 128)  # local spills: [SP+0..31]=args, [SP+32..95]=d8-d15, [SP+96..127]=offsets
    asm.stp(0, 1, SP, 0)      # [SP+0]=u_ext, [SP+8]=v_cur
    asm.stp(2, 3, SP, 16)     # [SP+16]=dv,   [SP+24]=du_out
    asm.stp_d(8, 9, SP, 32)
    asm.stp_d(10, 11, SP, 48)
    asm.stp_d(12, 13, SP, 64)
    asm.stp_d(14, 15, SP, 80)

    # 1. Compute levels[0..N_ext-1] = exp(u_ext) and Tcur[0..RRS-1] = exp(v_cur) via 2-wide NEON!
    asm.ldr(1, 19, CTX_LEVELS)     # dst = levels
    asm.ldr(2, 19, CTX_NEXT)       # count = N_ext (x0 already = u_ext)
    asm.bl("_exp_vec_2d")

    asm.ldr(0, SP, 8)              # src = v_cur
    asm.ldr(1, 19, CTX_TCUR)       # dst = Tcur
    asm.ldr(2, 19, CTX_RRS)        # count = RRS
    asm.bl("_exp_vec_2d")

    # 2. Precompute level-slice base pointers in stack [SP+96..127] or derive from CTX_LEVELS:
    #    w  = levels + 0
    #    r  = levels + R*8
    #    pS = levels + 2R*8
    #    pA = levels + (2R+RS)*8
    #    Q  = levels + (2R+2RS)*8
    #    Y  = levels + (2R+3RS)*8
    #    L  = levels + M*8
    #    K  = levels + (M+RS)*8
    #    X  = levels + (M+2RS)*8
    asm.label("_as_shares_init")
    asm.ldr(20, 19, CTX_R)         # x20 = R
    asm.ldr(21, 19, CTX_S)         # x21 = S
    asm.ldr(22, 19, CTX_RS)        # x22 = RS
    asm.ldr(23, 19, CTX_LEVELS)    # x23 = levels (= w)
    asm.ldr(24, 19, CTX_M)         # x24 = M

    # 2a. Compute wL, rK, sL, sK for r in 0..R-1, i in 0..S-1
    asm.add(0, 23, 24, 3)          # x0 = &L[0]
    asm.add(1, 0, 22, 3)           # x1 = &K[0]
    asm.ldr(2, 19, CTX_WL)
    asm.ldr(3, 19, CTX_RK)
    asm.ldr(4, 19, CTX_SL)
    asm.ldr(5, 19, CTX_SK)
    asm.add(6, 23, 20, 3)          # x6 = &r[0]
    asm.movz(7, 0)                 # reg = 0

    asm.label("_as_va_r")
    asm.cmp(7, 20)
    asm.b_cond("hs", "_as_phi_init")
    asm.ldr_d_reg_lsl3(0, 23, 7)   # d0 = w[reg]
    asm.ldr_d_reg_lsl3(1, 6, 7)    # d1 = r[reg]
    asm.mul(8, 7, 21)              # base_idx = reg * S
    asm.movz(9, 0)                 # i = 0
    asm.label("_as_va_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_as_va_r_next")
    asm.add(10, 8, 9)              # idx = reg*S + i
    asm.ldr_d_reg_lsl3(2, 0, 10)   # L[idx]
    asm.ldr_d_reg_lsl3(3, 1, 10)   # K[idx]
    asm.fmul_d(2, 2, 0)            # wL
    asm.fmul_d(3, 3, 1)            # rK
    asm.fadd_d(4, 2, 3)            # va = wL + rK
    asm.fdiv_d(5, 2, 4)            # sL
    asm.fdiv_d(6, 3, 4)            # sK
    asm.str_d_reg_lsl3(2, 2, 10)
    asm.str_d_reg_lsl3(3, 3, 10)
    asm.str_d_reg_lsl3(5, 4, 10)
    asm.str_d_reg_lsl3(6, 5, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_as_va_i")
    asm.label("_as_va_r_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_va_r")

    # 2b. Compute phiZ[s, i, j] and phiC[s, i]
    #     Z_cur[s, i, j] = a_z[s, i, j] * Q[s, j], C_cur[s, i] = alpha[s, i] * Y[s] / pA[s, i]
    #     D_cur[s, i] = sum_j Z_cur[s, i, j] + C_cur[s, i]
    asm.label("_as_phi_init")
    # Compute base pointers for pA, Q, Y
    asm.lsl_imm(0, 20, 1)          # 2R
    asm.add(0, 0, 22)              # 2R + RS
    asm.add(25, 23, 0, 3)          # x25 = &pA[0]
    asm.add(26, 25, 22, 3)         # x26 = &Q[0]
    asm.add(27, 26, 22, 3)         # x27 = &Y[0]
    asm.ldr(0, 19, CTX_AZ)
    asm.ldr(1, 19, CTX_ALPHA)
    asm.ldr(2, 19, CTX_PHIZ)
    asm.ldr(3, 19, CTX_PHIC)

    asm.movz(7, 0)                 # dest s = 0
    asm.label("_as_phi_s")
    asm.cmp(7, 20)
    asm.b_cond("hs", "_as_trade_init")
    asm.ldr_d_reg_lsl3(0, 27, 7)   # d0 = Y[s]
    asm.mul(8, 7, 21)              # s*S
    asm.movz(9, 0)                 # i = 0
    asm.label("_as_phi_i")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_as_phi_s_next")
    asm.add(10, 8, 9)              # si = s*S + i
    asm.ldr_d_reg_lsl3(1, 1, 10)   # alpha[s,i]
    asm.fmul_d(1, 1, 0)            # alpha*Y
    asm.ldr_d_reg_lsl3(2, 25, 10)  # pA[s,i]
    asm.fdiv_d(1, 1, 2)            # d1 = C_cur[s,i]
    asm.fmov_d(2, 1)               # d2 = D_cur accumulator = C_cur

    asm.mul(11, 10, 21)            # (s*S + i)*S = base for [s, i, j]
    asm.movz(12, 0)                # j = 0
    asm.label("_as_phi_j1")
    asm.cmp(12, 21)
    asm.b_cond("hs", "_as_phi_norm")
    asm.add(13, 11, 12)            # sij
    asm.add(14, 8, 12)             # sj = s*S + j
    asm.ldr_d_reg_lsl3(3, 0, 13)   # a_z[s,i,j]
    asm.ldr_d_reg_lsl3(4, 26, 14)  # Q[s,j]
    asm.fmul_d(3, 3, 4)            # Z_cur[s,i,j]
    asm.str_d_reg_lsl3(3, 2, 13)   # temp store Z_cur in phiZ
    asm.fadd_d(2, 2, 3)            # D_cur += Z_cur
    asm.add_imm(12, 12, 1)
    asm.b("_as_phi_j1")

    asm.label("_as_phi_norm")
    asm.ldr_d_lit(5, "_lu_one")
    asm.fdiv_d(5, 5, 2)            # inv_D = 1 / D_cur
    asm.fmul_d(1, 1, 5)
    asm.str_d_reg_lsl3(1, 3, 10)   # phiC[s,i] = C_cur / D_cur
    asm.movz(12, 0)
    asm.label("_as_phi_j2")
    asm.cmp(12, 21)
    asm.b_cond("hs", "_as_phi_i_next")
    asm.add(13, 11, 12)
    asm.ldr_d_reg_lsl3(3, 2, 13)
    asm.fmul_d(3, 3, 5)
    asm.str_d_reg_lsl3(3, 2, 13)   # phiZ[s,i,j] = Z_cur / D_cur
    asm.add_imm(12, 12, 1)
    asm.b("_as_phi_j2")

    asm.label("_as_phi_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_as_phi_i")
    asm.label("_as_phi_s_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_phi_s")

    # 2c. Compute V_land[r,s,i], R_tar[r,s,i], mu[r,s,i], psi[r,s,i]
    #     Index (r, s, i) = (r*R + s)*S + i
    asm.label("_as_trade_init")
    asm.add(25, 23, 20, 4)         # x25 = &pS[0] = levels + 2R*8
    asm.add(0, 24, 22, 1)          # M + 2*RS
    asm.add(26, 23, 0, 3)          # x26 = &X[0]
    asm.ldr(27, 19, CTX_TCUR)      # x27 = &T[0]
    asm.ldr(0, 19, CTX_VLAND)
    asm.ldr(1, 19, CTX_RTAR)
    asm.ldr(2, 19, CTX_MU)
    asm.ldr(3, 19, CTX_PSI)
    asm.ldr_d_lit(7, "_lu_one")    # d7 = 1.0

    # First pass over (r, s, i): compute V_land = pS[r,i]*T*X, R_tar = pS[r,i]*(T-1)*X
    # and normalize psi[r, s, i] = X[r,s,i] / sum_s X[r,s,i]
    asm.movz(7, 0)                 # orig r = 0
    asm.label("_as_tr_r")
    asm.cmp(7, 20)
    asm.b_cond("hs", "_as_mu_init")
    asm.mul(8, 7, 21)              # r*S
    asm.mul(9, 7, 20)              # r*R
    asm.movz(10, 0)                # i = 0
    asm.label("_as_tr_i")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_as_tr_r_next")
    asm.add(11, 8, 10)             # ri = r*S + i
    asm.ldr_d_reg_lsl3(0, 25, 11)  # d0 = pS[r,i]
    asm.ldr_d_lit(1, "_lu_zero")   # d1 = sum_s X[r,s,i]
    asm.movz(12, 0)                # dest s = 0
    asm.label("_as_tr_s1")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_as_tr_s2_init")
    asm.add(13, 9, 12)             # r*R + s
    asm.madd(13, 13, 21, 10)       # rsi = (r*R + s)*S + i
    asm.ldr_d_reg_lsl3(2, 26, 13)  # X
    asm.ldr_d_reg_lsl3(3, 27, 13)  # T
    asm.fadd_d(1, 1, 2)            # sumX += X
    asm.fmul_d(4, 0, 2)            # pS * X
    asm.fmul_d(5, 4, 3)            # V_land = pS * X * T
    asm.fsub_d(6, 3, 7)            # T - 1
    asm.fmul_d(6, 4, 6)            # R_tar = pS * X * (T - 1)
    asm.str_d_reg_lsl3(5, 0, 13)
    asm.str_d_reg_lsl3(6, 1, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_as_tr_s1")

    asm.label("_as_tr_s2_init")
    asm.fdiv_d(1, 7, 1)            # inv_sumX = 1 / sumX
    asm.movz(12, 0)
    asm.label("_as_tr_s2")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_as_tr_i_next")
    asm.add(13, 9, 12)
    asm.madd(13, 13, 21, 10)
    asm.ldr_d_reg_lsl3(2, 26, 13)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 3, 13)   # psi[r,s,i]
    asm.add_imm(12, 12, 1)
    asm.b("_as_tr_s2")

    asm.label("_as_tr_i_next")
    asm.add_imm(10, 10, 1)
    asm.b("_as_tr_i")
    asm.label("_as_tr_r_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_tr_r")

    # Second pass: mu[r,s,i] = V_land[r,s,i] / sum_r V_land[r,s,i]
    asm.label("_as_mu_init")
    asm.movz(7, 0)                 # dest s = 0
    asm.label("_as_mu_s")
    asm.cmp(7, 20)
    asm.b_cond("hs", "_as_zero_Ab")
    asm.movz(10, 0)                # i = 0
    asm.label("_as_mu_i")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_as_mu_s_next")
    asm.ldr_d_lit(1, "_lu_zero")   # V_dest sum
    asm.movz(12, 0)                # orig r = 0
    asm.label("_as_mu_r1")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_as_mu_r2_init")
    asm.madd(13, 12, 20, 7)        # r*R + s
    asm.madd(13, 13, 21, 10)       # rsi
    asm.ldr_d_reg_lsl3(2, 0, 13)   # V_land
    asm.fadd_d(1, 1, 2)
    asm.add_imm(12, 12, 1)
    asm.b("_as_mu_r1")

    asm.label("_as_mu_r2_init")
    asm.fdiv_d(1, 7, 1)            # inv_Vdest
    asm.movz(12, 0)
    asm.label("_as_mu_r2")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_as_mu_i_next")
    asm.madd(13, 12, 20, 7)
    asm.madd(13, 13, 21, 10)
    asm.ldr_d_reg_lsl3(2, 0, 13)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 2, 13)   # mu[r,s,i]
    asm.add_imm(12, 12, 1)
    asm.b("_as_mu_r2")

    asm.label("_as_mu_i_next")
    asm.add_imm(10, 10, 1)
    asm.b("_as_mu_i")
    asm.label("_as_mu_s_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_mu_s")

    # 3. Zero A[0..M*STRIDE-1] and b[0..STRIDE-1] via 256-bit NEON stp_q
    asm.label("_as_zero_Ab")
    asm.ldr(0, 19, CTX_A)
    asm.ldr(1, 19, CTX_STRIDE)
    asm.mul(2, 24, 1)              # M * STRIDE doubles
    asm.eor_v16b(0, 0, 0)
    asm.label("_as_zA")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_as_zb_init")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_as_zA")

    asm.label("_as_zb_init")
    asm.ldr(0, 19, CTX_B)
    asm.mov(2, 1)                  # STRIDE doubles (multiple of 4)
    asm.label("_as_zb")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_as_blocks")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_as_zb")

    # 4. Assemble all 6 Jacobian blocks!
    #    Keep: x20=R, x21=S, x22=RS, x23=levels, x24=M
    #          x25 = A base, x26 = row_bytes (STRIDE*8), x27 = b base
    #    Column block offsets (in doubles):
    #      off_w  = 0
    #      off_r  = R
    #      off_pS = 2*R
    #      off_pA = 2*R + RS
    #      off_Q  = 2*R + 2*RS
    #      off_Y  = 2*R + 3*RS
    asm.label("_as_blocks")
    asm.ldr(25, 19, CTX_A)
    asm.ldr(26, 19, CTX_STRIDE)
    asm.lsl_imm(26, 26, 3)         # row_bytes
    asm.ldr(27, 19, CTX_B)
    asm.ldr_d_lit(8, "_lu_one")    # d8 = 1.0 (preserved)

    # --- Block 1: Labor clearing (row 0 = numeraire A[0,0] = 1.0) ---
    asm.str_d(8, 25, 0)            # A[0, 0] = 1.0
    asm.add(0, 23, 24, 3)          # x0 = &L[0]
    asm.ldr(1, 19, CTX_SVA)        # x1 = &sigma_va[0]
    asm.ldr(2, 19, CTX_SK)         # x2 = &sK[0]
    asm.lsl_imm(3, 20, 1)
    asm.add(3, 3, 22, 1)           # x3 = off_Q = 2R + 2RS
    asm.movz(4, 1)                 # reg = 1 .. R-1

    asm.label("_as_b1_r")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_b2_init")
    asm.madd(5, 4, 26, 25)         # row_ptr = &A[reg, 0]
    asm.mul(6, 4, 21)              # reg * S
    asm.ldr_d_lit(0, "_lu_zero")   # Ltot
    asm.ldr_d_lit(1, "_lu_zero")   # sum L*sva*sK
    asm.movz(7, 0)
    asm.label("_as_b1_s1")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b1_fill")
    asm.add(8, 6, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)    # L[r,i]
    asm.fadd_d(0, 0, 2)
    asm.ldr_d_reg_lsl3(3, 1, 7)    # sigma_va[i]
    asm.ldr_d_reg_lsl3(4, 2, 8)    # sK[r,i]
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(1, 2, 4, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b1_s1")

    asm.label("_as_b1_fill")
    asm.fdiv_d(0, 8, 0)            # inv_Ltot
    asm.fmul_d(1, 1, 0)            # coeff
    asm.fneg_d(2, 1)
    asm.str_d_reg_lsl3(2, 5, 4)    # A[reg, off_w + reg] = -coeff
    asm.add(9, 20, 4)
    asm.str_d_reg_lsl3(1, 5, 9)    # A[reg, off_r + reg] = +coeff
    asm.movz(7, 0)
    asm.label("_as_b1_s2")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b1_next")
    asm.add(8, 6, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)
    asm.fmul_d(2, 2, 0)            # L[r,i] / Ltot
    asm.add(9, 3, 8)               # off_Q + reg*S + i
    asm.str_d_reg_lsl3(2, 5, 9)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b1_s2")
    asm.label("_as_b1_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_b1_r")

    # --- Block 2: Capital clearing (rows R .. 2R-1) ---
    asm.label("_as_b2_init")
    asm.add(0, 24, 22)             # M + RS
    asm.add(0, 23, 0, 3)           # x0 = &K[0]
    asm.ldr(1, 19, CTX_SVA)
    asm.ldr(2, 19, CTX_SL)
    asm.movz(4, 0)                 # reg = 0 .. R-1

    asm.label("_as_b2_r")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_b3_init")
    asm.add(9, 20, 4)              # row = R + reg
    asm.madd(5, 9, 26, 25)         # row_ptr
    asm.mul(6, 4, 21)
    asm.ldr_d_lit(0, "_lu_zero")   # Ktot
    asm.ldr_d_lit(1, "_lu_zero")   # sum K*sva*sL
    asm.movz(7, 0)
    asm.label("_as_b2_s1")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b2_fill")
    asm.add(8, 6, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)
    asm.fadd_d(0, 0, 2)
    asm.ldr_d_reg_lsl3(3, 1, 7)
    asm.ldr_d_reg_lsl3(4, 2, 8)
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(1, 2, 4, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b2_s1")

    asm.label("_as_b2_fill")
    asm.fdiv_d(0, 8, 0)            # inv_Ktot
    asm.fmul_d(1, 1, 0)            # coeff
    asm.fneg_d(2, 1)
    asm.str_d_reg_lsl3(1, 5, 4)    # A[R+reg, off_w + reg] = +coeff
    asm.str_d_reg_lsl3(2, 5, 9)    # A[R+reg, off_r + reg] = -coeff
    asm.movz(7, 0)
    asm.label("_as_b2_s2")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b2_next")
    asm.add(8, 6, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)
    asm.fmul_d(2, 2, 0)
    asm.add(10, 3, 8)              # off_Q + reg*S + i
    asm.str_d_reg_lsl3(2, 5, 10)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b2_s2")
    asm.label("_as_b2_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_b2_r")

    # --- Block 3: Zero Profit (rows 2R .. 2R+RS-1) ---
    asm.label("_as_b3_init")
    asm.ldr(0, 19, CTX_WL)
    asm.ldr(1, 19, CTX_RK)
    asm.ldr(2, 19, CTX_AZ)
    asm.lsl_imm(3, 20, 1)          # x3 = off_pS = 2R
    asm.add(14, 3, 22)             # x14 = off_pA = 2R + RS
    asm.add(15, 23, 3, 3)          # x15 = &pS[0]
    asm.add(16, 23, 14, 3)         # x16 = &pA[0]
    asm.add(17, 16, 22, 3)         # x17 = &Q[0]

    asm.movz(4, 0)                 # reg = 0..R-1
    asm.label("_as_b3_r")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_b4_init")
    asm.mul(6, 4, 21)              # reg*S
    asm.movz(7, 0)                 # i = 0..S-1
    asm.label("_as_b3_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b3_r_next")
    asm.add(8, 6, 7)               # ri = reg*S + i
    asm.add(9, 3, 8)               # row = off_pS + ri
    asm.madd(5, 9, 26, 25)         # row_ptr
    asm.str_d_reg_lsl3(8, 5, 9)    # diag = 1.0
    asm.ldr_d_reg_lsl3(0, 15, 8)   # pS[r,i]
    asm.ldr_d_reg_lsl3(1, 17, 8)   # Q[r,i]
    asm.fmul_d(2, 0, 1)            # val_Q = pS * Q
    asm.fdiv_d(2, 8, 2)            # inv_valQ
    asm.ldr_d_reg_lsl3(3, 0, 8)    # wL
    asm.fmul_d(3, 3, 2)
    asm.fneg_d(3, 3)
    asm.str_d_reg_lsl3(3, 5, 4)    # A[row, off_w + reg] = -wL/valQ
    asm.ldr_d_reg_lsl3(3, 1, 8)    # rK
    asm.fmul_d(3, 3, 2)
    asm.fneg_d(3, 3)
    asm.add(10, 20, 4)
    asm.str_d_reg_lsl3(3, 5, 10)   # A[row, off_r + reg] = -rK/valQ

    asm.fdiv_d(4, 8, 0)            # inv_pS = 1 / pS[r,i]
    asm.movz(10, 0)                # j = 0..S-1
    asm.label("_as_b3_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_as_b3_i_next")
    asm.add(11, 6, 10)             # rj = reg*S + j
    asm.madd(12, 11, 21, 7)        # (reg*S + j)*S + i = a_z[reg, j, i]
    asm.ldr_d_reg_lsl3(3, 2, 12)   # a_z[reg,j,i]
    asm.ldr_d_reg_lsl3(5, 16, 11)  # pA[reg,j]
    asm.fmul_d(3, 3, 5)
    asm.fmul_d(3, 3, 4)
    asm.fneg_d(3, 3)
    asm.add(13, 14, 11)            # off_pA + rj
    asm.str_d_reg_lsl3(3, 5, 13)
    asm.add_imm(10, 10, 1)
    asm.b("_as_b3_j")

    asm.label("_as_b3_i_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_b3_i")
    asm.label("_as_b3_r_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_b3_r")

    # --- Block 4: Armington Composite Price (rows 2R+RS .. 2R+2RS-1) ---
    asm.label("_as_b4_init")
    asm.ldr(0, 19, CTX_MU)
    asm.ldr(1, SP, 16)             # x1 = dv_ptr
    asm.lsl_imm(3, 20, 1)          # off_pS = 2R
    asm.add(14, 3, 22)             # off_pA = 2R + RS
    asm.movz(4, 0)                 # dest s = 0..R-1
    asm.label("_as_b4_s")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_b5_init")
    asm.mul(6, 4, 21)              # s*S
    asm.movz(7, 0)                 # i = 0..S-1
    asm.label("_as_b4_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b4_s_next")
    asm.add(8, 6, 7)               # si = s*S + i
    asm.add(9, 14, 8)              # row = off_pA + si
    asm.madd(5, 9, 26, 25)         # row_ptr
    asm.str_d_reg_lsl3(8, 5, 9)    # diag = 1.0
    asm.ldr_d_lit(0, "_lu_zero")   # rhs = 0
    asm.movz(10, 0)                # orig r = 0..R-1
    asm.label("_as_b4_r")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_as_b4_store_b")
    asm.madd(11, 10, 20, 4)        # r*R + s
    asm.madd(11, 11, 21, 7)        # rsi
    asm.ldr_d_reg_lsl3(1, 0, 11)   # mu[r,s,i]
    asm.fneg_d(2, 1)
    asm.madd(12, 10, 21, 7)        # r*S + i
    asm.add(12, 3, 12)             # off_pS + r*S + i
    asm.str_d_reg_lsl3(2, 5, 12)
    asm.ldr_d_reg_lsl3(3, 1, 11)   # dv[r,s,i]
    asm.fmadd_d(0, 1, 3, 0)
    asm.add_imm(10, 10, 1)
    asm.b("_as_b4_r")

    asm.label("_as_b4_store_b")
    asm.str_d_reg_lsl3(0, 27, 9)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b4_i")
    asm.label("_as_b4_s_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_b4_s")

    # --- Block 5: Commodity Market Clearing (rows 2R+2RS .. 2R+3RS-1) ---
    asm.label("_as_b5_init")
    asm.ldr(0, 19, CTX_PSI)
    asm.ldr(1, 19, CTX_PHIZ)
    asm.ldr(2, 19, CTX_PHIC)
    asm.ldr(3, 19, CTX_SA)
    asm.ldr(28, SP, 16)            # dv_ptr

    # Save block column offsets on stack [SP+96..127]
    asm.lsl_imm(10, 20, 1)         # off_pS = 2R
    asm.add(11, 10, 22)            # off_pA = 2R + RS
    asm.add(12, 11, 22)            # off_Q  = 2R + 2RS
    asm.add(13, 12, 22)            # off_Y  = 2R + 3RS
    asm.stp(10, 11, SP, 96)
    asm.stp(12, 13, SP, 112)

    asm.movz(4, 0)                 # orig r = 0..R-1
    asm.label("_as_b5_r")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_b6_init")
    asm.mul(6, 4, 21)              # r*S
    asm.movz(7, 0)                 # i = 0..S-1
    asm.label("_as_b5_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b5_r_next")
    asm.add(8, 6, 7)               # ri = r*S + i
    asm.ldr(12, SP, 112)           # off_Q
    asm.add(9, 12, 8)              # row = off_Q + ri
    asm.madd(5, 9, 26, 25)         # row_ptr
    asm.ldr_d_reg_lsl3(9, 3, 7)    # d9 = sa = sigma_a[i]
    asm.str_d_reg_lsl3(8, 5, 9)    # A[row, off_Q + ri] = 1.0
    asm.ldr(10, SP, 96)            # off_pS
    asm.add(10, 10, 8)
    asm.str_d_reg_lsl3(9, 5, 10)   # A[row, off_pS + ri] = sa

    asm.ldr_d_lit(10, "_lu_zero")  # d10 = rhs = 0
    asm.movz(10, 0)                # dest s = 0..R-1
    asm.label("_as_b5_s")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_as_b5_store_b")
    asm.madd(11, 4, 20, 10)        # r*R + s
    asm.madd(11, 11, 21, 7)        # rsi
    asm.ldr_d_reg_lsl3(11, 0, 11)  # d11 = p_val = psi[r,s,i]
    # rhs -= sa * p_val * dv[r,s,i]
    asm.ldr_d_reg_lsl3(0, 28, 11)  # dv
    asm.fmul_d(0, 0, 9)            # sa * dv
    asm.fmsub_d(10, 11, 0, 10)     # rhs -= p_val * sa * dv

    asm.mul(14, 10, 21)            # s*S
    asm.add(15, 14, 7)             # si = s*S + i
    asm.ldr_d_reg_lsl3(12, 2, 15)  # d12 = phiC[s,i]

    # A[row, off_Y + s] -= p_val * phiC[s,i]
    asm.ldr(16, SP, 120)           # off_Y
    asm.add(16, 16, 10)
    asm.ldr_d_reg_lsl3(0, 5, 16)
    asm.fmsub_d(0, 11, 12, 0)
    asm.str_d_reg_lsl3(0, 5, 16)

    # A[row, off_pA + s*S + i] -= p_val * (sa - phiC[s,i])
    asm.ldr(16, SP, 104)           # off_pA
    asm.add(16, 16, 15)
    asm.fsub_d(1, 9, 12)           # sa - phiC
    asm.ldr_d_reg_lsl3(0, 5, 16)
    asm.fmsub_d(0, 11, 1, 0)
    asm.str_d_reg_lsl3(0, 5, 16)

    # For j = 0..S-1: A[row, off_Q + s*S + j] -= p_val * phiZ[s, i, j]
    asm.mul(17, 15, 21)            # (s*S + i)*S
    asm.ldr(16, SP, 112)           # off_Q
    asm.add(16, 16, 14)            # off_Q + s*S
    asm.movz(12, 0)                # j = 0
    asm.label("_as_b5_j")
    asm.cmp(12, 21)
    asm.b_cond("hs", "_as_b5_s_next")
    asm.add(13, 17, 12)            # sij
    asm.ldr_d_reg_lsl3(1, 1, 13)   # phiZ[s,i,j]
    asm.add(13, 16, 12)            # off_Q + s*S + j
    asm.ldr_d_reg_lsl3(0, 5, 13)
    asm.fmsub_d(0, 11, 1, 0)
    asm.str_d_reg_lsl3(0, 5, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_as_b5_j")

    asm.label("_as_b5_s_next")
    asm.add_imm(10, 10, 1)
    asm.b("_as_b5_s")

    asm.label("_as_b5_store_b")
    asm.str_d_reg_lsl3(10, 27, 9)
    asm.add_imm(7, 7, 1)
    asm.b("_as_b5_i")
    asm.label("_as_b5_r_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_b5_r")

    # --- Block 6: Regional Income Balance (rows 2R+3RS .. 3R+3RS-1) ---
    asm.label("_as_b6_init")
    asm.ldr(0, 19, CTX_RTAR)
    asm.ldr(1, 19, CTX_VLAND)
    asm.ldr(2, 19, CTX_PHIC)
    asm.ldr(3, 19, CTX_PHIZ)
    asm.ldr(28, SP, 16)            # dv_ptr

    asm.movz(4, 0)                 # dest s = 0..R-1
    asm.label("_as_b6_s")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_call_lu")
    asm.ldr(13, SP, 120)           # off_Y
    asm.add(9, 13, 4)              # row = off_Y + s
    asm.madd(5, 9, 26, 25)         # row_ptr

    # inv_Y = 1 / Y[s]
    asm.ldr_d_reg_lsl3(0, 23, 9)   # levels[off_Y + s] = Y[s]
    asm.fdiv_d(9, 8, 0)            # d9 = inv_Y

    # A[row, off_w + s] = -(w[s] * Lbar[s]) * inv_Y
    asm.ldr(14, 19, CTX_LBAR)
    asm.ldr_d_reg_lsl3(0, 23, 4)   # w[s]
    asm.ldr_d_reg_lsl3(1, 14, 4)   # Lbar[s]
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 9)
    asm.fneg_d(0, 0)
    asm.str_d_reg_lsl3(0, 5, 4)

    # A[row, off_r + s] = -(r[s] * Kbar[s]) * inv_Y
    asm.ldr(14, 19, CTX_KBAR)
    asm.add(15, 20, 4)             # off_r + s
    asm.ldr_d_reg_lsl3(0, 23, 15)  # r[s]
    asm.ldr_d_reg_lsl3(1, 14, 4)   # Kbar[s]
    asm.fmul_d(0, 0, 1)
    asm.fmul_d(0, 0, 9)
    asm.fneg_d(0, 0)
    asm.str_d_reg_lsl3(0, 5, 15)

    asm.fmov_d(10, 8)              # d10 = y_diag = 1.0
    asm.ldr_d_lit(11, "_lu_zero")  # d11 = rhs = 0.0
    asm.mul(6, 4, 21)              # s*S
    asm.movz(7, 0)                 # i = 0..S-1
    asm.label("_as_b6_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_b6_store")
    asm.ldr(14, 19, CTX_SA)
    asm.ldr_d_reg_lsl3(12, 14, 7)  # d12 = sa = sigma_a[i]
    asm.fsub_d(13, 8, 12)          # d13 = 1 - sa
    asm.ldr_d_lit(14, "_lu_zero")  # d14 = rtar_i = 0

    asm.movz(10, 0)                # orig r = 0..R-1
    asm.label("_as_b6_r")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_as_b6_i_terms")
    asm.madd(11, 10, 20, 4)        # r*R + s
    asm.madd(11, 11, 21, 7)        # rsi
    asm.ldr_d_reg_lsl3(0, 0, 11)   # rt = R_tar[r,s,i]
    asm.fadd_d(14, 14, 0)          # rtar_i += rt

    # A[row, off_pS + r*S + i] -= rt * (1 - sa) * inv_Y
    asm.ldr(15, SP, 96)            # off_pS
    asm.madd(16, 10, 21, 7)        # r*S + i
    asm.add(15, 15, 16)
    asm.fmul_d(1, 0, 13)
    asm.fmul_d(1, 1, 9)
    asm.ldr_d_reg_lsl3(2, 5, 15)
    asm.fsub_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 5, 15)

    # rhs += (V_land[r,s,i] - sa * rt) * dv[r,s,i] * inv_Y
    asm.ldr_d_reg_lsl3(1, 1, 11)   # V_land
    asm.fmsub_d(1, 12, 0, 1)       # V_land - sa * rt
    asm.ldr_d_reg_lsl3(2, 28, 11)  # dv
    asm.fmul_d(1, 1, 2)
    asm.fmadd_d(11, 1, 9, 11)      # rhs += ... * inv_Y
    asm.add_imm(10, 10, 1)
    asm.b("_as_b6_r")

    asm.label("_as_b6_i_terms")
    # d15 = rtar_i * inv_Y
    asm.fmul_d(15, 14, 9)
    asm.add(16, 6, 7)              # si = s*S + i
    asm.ldr_d_reg_lsl3(0, 2, 16)   # phiC[s,i]
    # y_diag -= rtar_i * inv_Y * phiC[s,i]
    asm.fmsub_d(10, 15, 0, 10)
    # A[row, off_pA + si] -= rtar_i * inv_Y * (sa - phiC[s,i])
    asm.ldr(14, SP, 104)           # off_pA
    asm.add(14, 14, 16)
    asm.fsub_d(1, 12, 0)           # sa - phiC
    asm.ldr_d_reg_lsl3(2, 5, 14)
    asm.fmsub_d(2, 15, 1, 2)
    asm.str_d_reg_lsl3(2, 5, 14)

    # For j = 0..S-1: A[row, off_Q + s*S + j] -= rtar_i * inv_Y * phiZ[s, i, j]
    asm.mul(17, 16, 21)            # (s*S + i)*S
    asm.ldr(14, SP, 112)           # off_Q
    asm.add(14, 14, 6)             # off_Q + s*S
    asm.movz(10, 0)
    asm.label("_as_b6_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_as_b6_i_next")
    asm.add(11, 17, 10)            # sij
    asm.ldr_d_reg_lsl3(0, 3, 11)   # phiZ[s,i,j]
    asm.add(12, 14, 10)            # off_Q + s*S + j
    asm.ldr_d_reg_lsl3(2, 5, 12)
    asm.fmsub_d(2, 15, 0, 2)
    asm.str_d_reg_lsl3(2, 5, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_as_b6_j")

    asm.label("_as_b6_i_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_b6_i")

    asm.label("_as_b6_store")
    asm.str_d_reg_lsl3(10, 5, 9)   # A[row, off_Y + s] = y_diag
    asm.str_d_reg_lsl3(11, 27, 9)  # b[row] = rhs
    asm.add_imm(4, 4, 1)
    asm.b("_as_b6_s")

    # 5. Solve A * du_core = b via NEON LU!
    asm.label("_as_call_lu")
    asm.bl("_lu_solve")

    # 6. Copy du_core (b[0..M-1]) to du_out[0..M-1] via NEON .2d
    asm.ldr(0, 19, CTX_B)
    asm.ldr(1, SP, 24)             # du_out
    asm.mov(2, 24)                 # M
    asm.label("_as_cp_q")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_as_cp_tail")
    asm.ldr_q_post(0, 0, 16)
    asm.str_q_post(0, 1, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_as_cp_q")
    asm.label("_as_cp_tail")
    asm.cbz(2, "_as_aux_init")
    asm.ldr_d(0, 0, 0)
    asm.str_d(0, 1, 0)

    # 7. Compute auxiliary log-derivatives:
    #    dL[r,i] = dQ[r,i] - sigma_va[i] * sK[r,i] * (dw[r] - dr[r])
    #    dK[r,i] = dQ[r,i] + sigma_va[i] * sL[r,i] * (dw[r] - dr[r])
    #    dD[s,i] = sum_j phiZ[s,i,j]*dQ[s,j] + phiC[s,i]*(dY[s] - dpA[s,i])
    #    dX[r,s,i] = dD[s,i] + sigma_a[i] * (dpA[s,i] - dpS[r,i] - dv[r,s,i])
    asm.label("_as_aux_init")
    asm.ldr(25, SP, 24)            # x25 = du_out (= du_core)
    asm.add(26, 25, 24, 3)         # x26 = &dL[0]
    asm.add(27, 26, 22, 3)         # x27 = &dK[0]
    asm.ldr(0, 19, CTX_SVA)
    asm.ldr(1, 19, CTX_SL)
    asm.ldr(2, 19, CTX_SK)
    asm.ldr(3, SP, 112)            # off_Q

    asm.movz(4, 0)                 # reg = 0..R-1
    asm.label("_as_aux_lk_r")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_aux_x_init")
    asm.ldr_d_reg_lsl3(0, 25, 4)   # dw[r]
    asm.add(5, 20, 4)
    asm.ldr_d_reg_lsl3(1, 25, 5)   # dr[r]
    asm.fsub_d(0, 0, 1)            # dw - dr
    asm.mul(6, 4, 21)              # r*S
    asm.movz(7, 0)
    asm.label("_as_aux_lk_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_aux_lk_r_next")
    asm.add(8, 6, 7)               # ri
    asm.add(9, 3, 8)               # off_Q + ri
    asm.ldr_d_reg_lsl3(1, 25, 9)   # dQ[r,i]
    asm.ldr_d_reg_lsl3(2, 0, 7)    # sigma_va[i]
    asm.fmul_d(2, 2, 0)            # sigma_va * (dw - dr)
    asm.ldr_d_reg_lsl3(3, 2, 8)    # sK[r,i]
    asm.fmsub_d(4, 2, 3, 1)        # dL = dQ - sK*sva*(dw-dr)
    asm.str_d_reg_lsl3(4, 26, 8)
    asm.ldr_d_reg_lsl3(3, 1, 8)    # sL[r,i]
    asm.fmadd_d(4, 2, 3, 1)        # dK = dQ + sL*sva*(dw-dr)
    asm.str_d_reg_lsl3(4, 27, 8)
    asm.add_imm(7, 7, 1)
    asm.b("_as_aux_lk_i")
    asm.label("_as_aux_lk_r_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_aux_lk_r")

    # Compute dX[r,s,i] for each (s, i), looping over r
    asm.label("_as_aux_x_init")
    asm.add(26, 27, 22, 3)         # x26 = &dX[0] = du_out + (M + 2*RS)*8
    asm.ldr(0, 19, CTX_PHIZ)
    asm.ldr(1, 19, CTX_PHIC)
    asm.ldr(2, 19, CTX_SA)
    asm.ldr(28, SP, 16)            # dv_ptr

    asm.movz(4, 0)                 # dest s = 0..R-1
    asm.label("_as_aux_x_s")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_as_done")
    asm.ldr(13, SP, 120)           # off_Y
    asm.add(13, 13, 4)
    asm.ldr_d_reg_lsl3(8, 25, 13)  # d8 = dY[s]
    asm.mul(6, 4, 21)              # s*S
    asm.movz(7, 0)                 # i = 0..S-1
    asm.label("_as_aux_x_i")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_as_aux_x_s_next")
    asm.add(8, 6, 7)               # si = s*S + i
    asm.ldr(11, SP, 104)           # off_pA
    asm.add(11, 11, 8)
    asm.ldr_d_reg_lsl3(9, 25, 11)  # d9 = dpA[s,i]
    # dD = phiC[s,i] * (dY[s] - dpA[s,i]) + sum_j phiZ[s,i,j] * dQ[s,j]
    asm.fsub_d(0, 8, 9)
    asm.ldr_d_reg_lsl3(1, 1, 8)    # phiC[s,i]
    asm.fmul_d(10, 0, 1)           # d10 = dD acc
    asm.mul(9, 8, 21)              # (s*S + i)*S
    asm.ldr(12, SP, 112)           # off_Q
    asm.add(12, 12, 6)             # off_Q + s*S
    asm.movz(10, 0)                # j = 0
    asm.label("_as_aux_x_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_as_aux_x_r_init")
    asm.add(14, 9, 10)
    asm.ldr_d_reg_lsl3(0, 0, 14)   # phiZ[s,i,j]
    asm.add(15, 12, 10)
    asm.ldr_d_reg_lsl3(1, 25, 15)  # dQ[s,j]
    asm.fmadd_d(10, 0, 1, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_as_aux_x_j")

    asm.label("_as_aux_x_r_init")
    asm.ldr_d_reg_lsl3(11, 2, 7)   # d11 = sa = sigma_a[i]
    asm.ldr(14, SP, 96)            # off_pS
    asm.movz(10, 0)                # orig r = 0..R-1
    asm.label("_as_aux_x_r")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_as_aux_x_i_next")
    asm.madd(15, 10, 21, 7)        # r*S + i
    asm.add(15, 14, 15)            # off_pS + r*S + i
    asm.ldr_d_reg_lsl3(0, 25, 15)  # dpS[r,i]
    asm.madd(16, 10, 20, 4)        # r*R + s
    asm.madd(16, 16, 21, 7)        # rsi
    asm.ldr_d_reg_lsl3(1, 28, 16)  # dv[r,s,i]
    asm.fsub_d(2, 9, 0)            # dpA - dpS
    asm.fsub_d(2, 2, 1)            # dpA - dpS - dv
    asm.fmadd_d(2, 11, 2, 10)      # dX = dD + sa*(dpA - dpS - dv)
    asm.str_d_reg_lsl3(2, 26, 16)
    asm.add_imm(10, 10, 1)
    asm.b("_as_aux_x_r")

    asm.label("_as_aux_x_i_next")
    asm.add_imm(7, 7, 1)
    asm.b("_as_aux_x_i")
    asm.label("_as_aux_x_s_next")
    asm.add_imm(4, 4, 1)
    asm.b("_as_aux_x_s")

    asm.label("_as_done")
    asm.ldp_d(8, 9, SP, 32)
    asm.ldp_d(10, 11, SP, 48)
    asm.ldp_d(12, 13, SP, 64)
    asm.ldp_d(14, 15, SP, 80)
    asm.add_imm(SP, SP, 128)
    asm.ldp_post(28, 17, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_vec_axpy_subroutine(asm: Arm64Asm) -> None:
    """NEON .2d: dst[i] = a[i] + alpha * b[i] for i = 0..n-1.

    Input: x0 = dst, x1 = a, x2 = b, x3 = n, d0 = alpha.
    Preserves x19-x28, d8-d15; clobbers x0-x3, v0-v3.
    """
    asm.label("_vec_axpy")
    asm.dup_2d_elem0(0, 0)
    asm.label("_axpy_q")
    asm.cmp_imm(3, 2)
    asm.b_cond("lo", "_axpy_tail")
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fmla_2d(1, 0, 2)
    asm.str_q_post(1, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b("_axpy_q")
    asm.label("_axpy_tail")
    asm.cbz(3, "_axpy_done")
    asm.ldr_d(1, 1, 0)
    asm.ldr_d(2, 2, 0)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d(1, 0, 0)
    asm.label("_axpy_done")
    asm.ret()


def emit_gragg_single_subroutine(asm: Arm64Asm) -> None:
    """Single Gragg modified midpoint pass with N even substeps, reusing cached du0 at u0.

    Input: x0 = n_steps, x1 = dst_core_ptr (writes M doubles).
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.add_f64_const("_gr_half", 0.5)
    asm.add_f64_const("_gr_two", 2.0)

    asm.label("_gragg_single")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.mov(20, 0)                  # x20 = n_steps
    asm.mov(21, 1)                  # x21 = dst_core_ptr
    asm.ldr(22, 19, CTX_NEXT)       # x22 = N_ext
    asm.ldr(23, 19, CTX_RRS)        # x23 = RRS

    # h = 1.0 / n_steps (d8), 2h (d9)
    asm.ucvtf_d_x(0, 20)
    asm.ldr_d_lit(1, "_lu_one")
    asm.fdiv_d(8, 1, 0)             # d8 = h
    asm.ldr_d_lit(2, "_gr_two")
    asm.fmul_d(9, 8, 2)             # d9 = 2*h

    # u_prev = copy(u0_ext); u_curr = u0_ext + h * du0
    asm.ldr(0, 19, CTX_UPREV)
    asm.ldr(1, 19, CTX_U0_EXT)
    asm.mov(2, 22)
    asm.label("_gr_cp_u0")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_gr_cp_u0_t")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_gr_cp_u0")
    asm.label("_gr_cp_u0_t")
    asm.cbz(2, "_gr_step0")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)

    asm.label("_gr_step0")
    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_U0_EXT)
    asm.ldr(2, 19, CTX_DU0)
    asm.mov(3, 22)
    asm.fmov_d(0, 8)                # alpha = h
    asm.bl("_vec_axpy")

    # Leapfrog loop k = 1 .. n_steps - 1
    asm.movz(24, 1)
    asm.label("_gr_loop")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_gr_smooth")

    # v_cur = v0 + (k * h) * dv
    asm.ucvtf_d_x(0, 24)
    asm.fmul_d(0, 0, 8)             # k * h
    asm.ldr(0, 19, CTX_VCUR)
    asm.ldr(1, 19, CTX_V0)
    asm.ldr(2, 19, CTX_DV)
    asm.mov(3, 23)
    asm.bl("_vec_axpy")

    # du = assemble_and_solve(u_curr, v_cur, dv, p_du)
    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_VCUR)
    asm.ldr(2, 19, CTX_DV)
    asm.ldr(3, 19, CTX_DU)
    asm.bl("_assemble_and_solve")

    # u_next = u_prev + 2h * du
    asm.ldr(0, 19, CTX_UNEXT)
    asm.ldr(1, 19, CTX_UPREV)
    asm.ldr(2, 19, CTX_DU)
    asm.mov(3, 22)
    asm.fmov_d(0, 9)                # 2h
    asm.bl("_vec_axpy")

    # Rotate pointers in CTX: (u_prev, u_curr, u_next) <- (u_curr, u_next, u_prev)
    asm.ldr(0, 19, CTX_UPREV)
    asm.ldr(1, 19, CTX_UCURR)
    asm.ldr(2, 19, CTX_UNEXT)
    asm.str(1, 19, CTX_UPREV)
    asm.str(2, 19, CTX_UCURR)
    asm.str(0, 19, CTX_UNEXT)

    asm.add_imm(24, 24, 1)
    asm.b("_gr_loop")

    # Final smoothing step at lam = 1.0: v_cur = v0 + 1.0 * dv
    asm.label("_gr_smooth")
    asm.ldr(0, 19, CTX_VCUR)
    asm.ldr(1, 19, CTX_V0)
    asm.ldr(2, 19, CTX_DV)
    asm.mov(3, 23)
    asm.ldr_d_lit(0, "_lu_one")
    asm.bl("_vec_axpy")

    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_VCUR)
    asm.ldr(2, 19, CTX_DV)
    asm.ldr(3, 19, CTX_DU)
    asm.bl("_assemble_and_solve")

    # dst_core[i] = 0.5 * (u_curr[i] + u_prev[i] + h * du[i]) for i = 0..M-1 (NEON .2d)
    asm.mov(0, 21)                  # dst
    asm.ldr(1, 19, CTX_UCURR)
    asm.ldr(2, 19, CTX_UPREV)
    asm.ldr(3, 19, CTX_DU)
    asm.ldr(4, 19, CTX_M)
    asm.dup_2d_elem0(4, 8)          # v4 = [h, h]
    asm.ldr_d_lit(5, "_gr_half")
    asm.dup_2d_elem0(5, 5)          # v5 = [0.5, 0.5]

    asm.label("_gr_sm_q")
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_gr_sm_tail")
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 3, 16)
    asm.fadd_2d(0, 0, 1)
    asm.fmla_2d(0, 4, 2)
    asm.fmul_2d(0, 0, 5)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(4, 4, 2)
    asm.b("_gr_sm_q")

    asm.label("_gr_sm_tail")
    asm.cbz(4, "_gr_done")
    asm.ldr_d(0, 1, 0)
    asm.ldr_d(1, 2, 0)
    asm.ldr_d(2, 3, 0)
    asm.fadd_d(0, 0, 1)
    asm.fmadd_d(0, 4, 2, 0)
    asm.fmul_d(0, 0, 5)
    asm.str_d(0, 0, 0)

    asm.label("_gr_done")
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_parse_u64_subroutine(asm: Arm64Asm) -> None:
    """Parse ASCII decimal uint64 from NUL-terminated string x0 -> x0 with overflow check. Exits 1 on invalid."""
    asm.label("_parse_u64")
    asm.movz(1, 0)                  # acc = 0
    asm.movz(2, 0)                  # count = 0
    asm.movz(4, 10)
    asm.mov_imm64(5, 0x1999999999999999)  # UINT64_MAX // 10 = 1844674407370955161
    asm.label("_pu_loop")
    asm.ldrb(3, 0, 0)
    asm.cbz(3, "_pu_done")
    asm.sub_imm(3, 3, 48)
    asm.cmp_imm(3, 9)
    asm.b_cond("hi", "_pu_err")
    # Overflow check before acc = acc * 10 + digit (UINT64_MAX = 18446744073709551615)
    asm.cmp(1, 5)
    asm.b_cond("hi", "_pu_err")
    asm.b_cond("lo", "_pu_mul_ok")
    asm.cmp_imm(3, 5)
    asm.b_cond("hi", "_pu_err")
    asm.label("_pu_mul_ok")
    asm.madd(1, 1, 4, 3)
    asm.add_imm(0, 0, 1)
    asm.add_imm(2, 2, 1)
    asm.b("_pu_loop")
    asm.label("_pu_err")
    emit_exit(asm, 1)
    asm.label("_pu_done")
    asm.cbz(2, "_pu_err")
    asm.mov(0, 1)
    asm.ret()


def build_cge_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit standalone signed ARM64+NEON Mach-O executable `dist/cge_arm64`."""
    asm = Arm64Asm()

    # Constants
    asm.add_rodata("_magic_in", b"CGESIL01", align=8)
    asm.add_rodata("_magic_out", b"CGEOUT01", align=8)
    asm.add_f64_const("_ms_scale", 1000.0)

    # =================== ENTRY POINT ===================
    # On macOS LC_MAIN: x0 = argc, x1 = argv
    asm.label("_main")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(FP, SP)

    # Require argc >= 3 (prog, input.bin, output.bin, [reps])
    asm.cmp_imm(0, 3)
    asm.b_cond("hs", "_args_ok")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.mov(20, 0)                  # x20 = argc
    asm.mov(21, 1)                  # x21 = argv
    asm.ldr(22, 21, 8)              # x22 = argv[1] (input path)
    asm.ldr(23, 21, 16)             # x23 = argv[2] (output path)
    asm.movz(24, 1)                 # x24 = reps (default 1)
    asm.cmp_imm(20, 4)
    asm.b_cond("lo", "_open_input")
    asm.ldr(0, 21, 24)              # argv[3]
    asm.bl("_parse_u64")
    asm.cbnz(0, "_reps_nz")
    emit_exit(asm, 1)
    asm.label("_reps_nz")
    asm.mov(24, 0)

    # 1. Open, lseek, validate >= 64 bytes, and mmap RO input file
    asm.label("_open_input")
    asm.mov(0, 22)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(25, 0)                  # x25 = in_ptr
    asm.mov(26, 1)                  # x26 = file_size

    # Validate magic "CGESIL01"
    asm.ldr(0, 25, 0)
    asm.adr(1, "_magic_in")
    asm.ldr(1, 1, 0)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 2)

    asm.label("_magic_ok")
    # Load and bounds-check header fields:
    # R in [2, 32], S in [1, 32], n_scen in [1, 1000], euler in [1, 1024]
    asm.ldr(0, 25, 8)               # R
    asm.ldr(1, 25, 16)              # S
    asm.ldr(2, 25, 24)              # n_scen
    asm.ldr(3, 25, 40)              # euler_steps
    asm.ldr(4, 25, 48)              # g3_packed
    asm.ldr(5, 25, 56)              # g4_packed

    asm.cmp_imm(0, 2)
    asm.b_cond("lo", "_hdr_bad")
    asm.cmp_imm(0, 32)
    asm.b_cond("hi", "_hdr_bad")
    asm.cmp_imm(1, 1)
    asm.b_cond("lo", "_hdr_bad")
    asm.cmp_imm(1, 32)
    asm.b_cond("hi", "_hdr_bad")
    asm.cmp_imm(2, 1)
    asm.b_cond("lo", "_hdr_bad")
    asm.cmp_imm(2, 1000)
    asm.b_cond("hi", "_hdr_bad")
    asm.cmp_imm(3, 1)
    asm.b_cond("lo", "_hdr_bad")
    asm.cmp_imm(3, 1024)
    asm.b_cond("hi", "_hdr_bad")

    # Unpack and validate Gragg-3 (g3_1 < g3_2 < g3_3 <= 256, all even >= 2)
    # and Gragg-4 (g4_1 < g4_2 < g4_3 < g4_4 <= 256, all even >= 2)
    asm.ubfx(6, 4, 0, 16)
    asm.ubfx(7, 4, 16, 16)
    asm.ubfx(8, 4, 32, 16)
    asm.ubfx(9, 5, 0, 16)
    asm.ubfx(10, 5, 16, 16)
    asm.ubfx(11, 5, 32, 16)
    asm.ubfx(12, 5, 48, 16)

    for reg_n in (6, 7, 8, 9, 10, 11, 12):
        asm.cmp_imm(reg_n, 2)
        asm.b_cond("lo", "_hdr_bad")
        asm.cmp_imm(reg_n, 256)
        asm.b_cond("hi", "_hdr_bad")
        asm.tbnz(reg_n, 0, "_hdr_bad")  # must be even
    asm.cmp(6, 7)
    asm.b_cond("hs", "_hdr_bad")
    asm.cmp(7, 8)
    asm.b_cond("hs", "_hdr_bad")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_hdr_bad")
    asm.cmp(10, 11)
    asm.b_cond("hs", "_hdr_bad")
    asm.cmp(11, 12)
    asm.b_cond("hs", "_hdr_bad")

    # Compute expected payload size with zero overflow (R,S <= 32, n_scen <= 1000):
    # total_doubles = 3*RS + RSS + (2 + n_scen)*RRS + 2*S
    asm.mul(13, 0, 1)               # RS = R * S
    asm.mul(14, 13, 0)              # RRS = R * R * S
    asm.mul(15, 13, 1)              # RSS = R * S * S
    asm.add_imm(16, 2, 2)           # 2 + n_scen
    asm.mul(16, 16, 14)             # (2 + n_scen) * RRS
    asm.add(16, 16, 15)             # + RSS
    asm.add(16, 16, 13)             # + 1*RS
    asm.add(16, 16, 13, 1)          # + 2*RS (= 3*RS)
    asm.add(16, 16, 1, 1)           # + 2*S
    asm.lsl_imm(16, 16, 3)          # * 8 bytes
    asm.add_imm(16, 16, 64)         # + 64-byte header
    asm.cmp(26, 16)
    asm.b_cond("eq", "_size_ok")

    asm.label("_hdr_bad")
    emit_exit(asm, 2)

    # 2. Compute workspace size and mmap anonymous RW memory -> X19 (CTX)
    asm.label("_size_ok")
    # Save header unpacked ints briefly in stack before SYS_mmap clobbers x0-x5
    asm.sub_imm(SP, SP, 128)
    asm.stp(0, 1, SP, 0)            # R, S
    asm.stp(2, 3, SP, 16)           # n_scen, euler
    asm.stp(6, 7, SP, 32)           # g3_1, g3_2
    asm.stp(8, 9, SP, 48)           # g3_3, g4_1
    asm.stp(10, 11, SP, 64)         # g4_2, g4_3
    asm.stp(12, 13, SP, 80)         # g4_4, RS
    asm.stp(14, 15, SP, 96)         # RRS, RSS

    # M = 3*R + 3*RS, STRIDE = (M + 3) & ~3, N_ext = M + 2*RS + RRS
    asm.add(27, 0, 13)              # R + RS
    asm.add(27, 27, 27, 1)          # M = 3*(R + RS)
    asm.add_imm(28, 27, 3)
    asm.mov_imm64(16, ~3)
    asm.and_reg(28, 28, 16)         # STRIDE
    asm.add(17, 27, 13, 1)          # M + 2*RS
    asm.add(17, 17, 14)             # N_ext

    # Workspace size generous upper bound (all 32-byte aligned):
    # CTX_HEADER_SIZE + (M*STRIDE + 8*STRIDE + 8*N_ext + 10*RRS + 10*RS + 4*RSS + 4*R + 512)*8
    asm.mul(1, 27, 28)              # M * STRIDE
    asm.add(1, 1, 28, 3)            # + 8*STRIDE
    asm.add(1, 1, 17, 3)            # + 8*N_ext
    asm.movz(2, 10)
    asm.madd(1, 14, 2, 1)           # + 10*RRS
    asm.madd(1, 13, 2, 1)           # + 10*RS
    asm.add(1, 1, 15, 2)            # + 4*RSS
    asm.add(1, 1, 0, 2)             # + 4*R
    asm.add_imm(1, 1, 512)
    asm.lsl_imm(1, 1, 3)
    asm.add_imm(1, 1, CTX_HEADER_SIZE)
    # Round up to 16 KiB page
    asm.mov_imm64(2, 0x3FFF)
    asm.add(1, 1, 2)
    asm.mov_imm64(2, ~0x3FFF)
    asm.and_reg(1, 1, 2)
    emit_mmap_anon(asm, 1, 19, err_code=6)

    # Populate CTX header at X19
    asm.ldp(0, 1, SP, 0)
    asm.str(0, 19, CTX_R)
    asm.str(1, 19, CTX_S)
    asm.ldp(2, 3, SP, 16)
    asm.str(2, 19, CTX_NSCEN)
    asm.str(3, 19, CTX_EULER)
    asm.ldp(6, 7, SP, 32)
    asm.str(6, 19, CTX_G3_1)
    asm.str(7, 19, CTX_G3_2)
    asm.ldp(8, 9, SP, 48)
    asm.str(8, 19, CTX_G3_3)
    asm.str(9, 19, CTX_G4_1)
    asm.ldp(10, 11, SP, 64)
    asm.str(10, 19, CTX_G4_2)
    asm.str(11, 19, CTX_G4_3)
    asm.ldp(12, 13, SP, 80)
    asm.str(12, 19, CTX_G4_4)
    asm.str(13, 19, CTX_RS)
    asm.ldp(14, 15, SP, 96)
    asm.str(14, 19, CTX_RRS)
    asm.str(15, 19, CTX_RSS)
    asm.add_imm(SP, SP, 128)

    asm.str(27, 19, CTX_M)
    asm.str(28, 19, CTX_STRIDE)
    asm.add(17, 27, 13, 1)
    asm.add(17, 17, 14)
    asm.str(17, 19, CTX_NEXT)
    asm.str(24, 19, CTX_REPS)
    asm.str(25, 19, CTX_IN_PTR)
    asm.str(23, 19, CTX_OUT_PATH)

    # Set input array pointers from in_ptr + 64
    asm.add_imm(4, 25, 64)
    asm.str(4, 19, CTX_L0)
    asm.add(4, 4, 13, 3)            # + RS*8
    asm.str(4, 19, CTX_K0)
    asm.add(4, 4, 13, 3)            # + RS*8
    asm.str(4, 19, CTX_Z0)
    asm.add(4, 4, 15, 3)            # + RSS*8
    asm.str(4, 19, CTX_C0)
    asm.add(4, 4, 13, 3)            # + RS*8
    asm.str(4, 19, CTX_X0)
    asm.add(4, 4, 14, 3)            # + RRS*8
    asm.str(4, 19, CTX_T0)
    asm.add(4, 4, 14, 3)            # + RRS*8
    asm.str(4, 19, CTX_SVA)
    asm.add(4, 4, 1, 3)             # + S*8
    asm.str(4, 19, CTX_SA)
    asm.add(4, 4, 1, 3)             # + S*8
    asm.str(4, 19, CTX_T1_ALL)

    # Carve 32-byte aligned workspace slices starting at X19 + CTX_HEADER_SIZE
    asm.add_imm(4, 19, CTX_HEADER_SIZE)
    asm.mov_imm64(5, ~31)

    def alloc_slice(ctx_off: int, count_reg: int) -> None:
        asm.str(4, 19, ctx_off)
        asm.add(4, 4, count_reg, 3)
        asm.add_imm(4, 4, 31)
        asm.and_reg(4, 4, 5)

    # Load dims into registers: x0=R, x1=S, x13=RS, x14=RRS, x15=RSS, x27=M, x28=STRIDE, x17=N_ext
    alloc_slice(CTX_Q0, 13)
    alloc_slice(CTX_D0, 13)
    alloc_slice(CTX_LBAR, 0)
    alloc_slice(CTX_KBAR, 0)
    alloc_slice(CTX_Y0, 0)
    alloc_slice(CTX_AZ, 15)
    alloc_slice(CTX_ALPHA, 13)
    alloc_slice(CTX_U0_EXT, 17)
    alloc_slice(CTX_V0, 14)

    asm.mul(6, 27, 28)              # M * STRIDE
    alloc_slice(CTX_A, 6)
    alloc_slice(CTX_B, 28)
    alloc_slice(CTX_MULT, 28)
    alloc_slice(CTX_ACT, 28)
    alloc_slice(CTX_LEVELS, 17)
    alloc_slice(CTX_TCUR, 14)
    alloc_slice(CTX_VCUR, 14)
    alloc_slice(CTX_DV, 14)
    alloc_slice(CTX_DU0, 17)
    alloc_slice(CTX_DU, 17)
    alloc_slice(CTX_UPREV, 17)
    alloc_slice(CTX_UCURR, 17)
    alloc_slice(CTX_UNEXT, 17)
    asm.lsl_imm(6, 28, 2)           # 4 * STRIDE
    alloc_slice(CTX_GACC, 6)

    alloc_slice(CTX_SL, 13)
    alloc_slice(CTX_SK, 13)
    alloc_slice(CTX_WL, 13)
    alloc_slice(CTX_RK, 13)
    alloc_slice(CTX_PHIZ, 15)
    alloc_slice(CTX_PHIC, 13)
    alloc_slice(CTX_MU, 14)
    alloc_slice(CTX_PSI, 14)
    alloc_slice(CTX_VLAND, 14)
    alloc_slice(CTX_RTAR, 14)

    # Allocate output buffer (OUTSIDE timer!): 64 + 4 * n_scen * M * 8 bytes
    asm.ldr(0, 19, CTX_NSCEN)
    asm.ldr(1, 19, CTX_M)
    asm.mul(2, 0, 1)                # n_scen * M
    asm.lsl_imm(2, 2, 5)            # * 4 * 8 = * 32 bytes
    asm.add_imm(2, 2, 64)
    asm.str(2, 19, CTX_OUT_BYTES)
    # Page-align mmap size
    asm.mov_imm64(3, 0x3FFF)
    asm.add(1, 2, 3)
    asm.mov_imm64(3, ~0x3FFF)
    asm.and_reg(1, 1, 3)
    emit_mmap_anon(asm, 1, 20, err_code=6)
    asm.str(20, 19, CTX_OUT_BUF)

    # 3. Validate ALL input floats (finite + positivity/non-negativity)
    for ctx_ptr, ctx_cnt, mode in [
        (CTX_L0, CTX_RS, 1),
        (CTX_K0, CTX_RS, 1),
        (CTX_Z0, CTX_RSS, 0),
        (CTX_C0, CTX_RS, 1),
        (CTX_X0, CTX_RRS, 1),
        (CTX_T0, CTX_RRS, 1),
        (CTX_SVA, CTX_S, 1),
        (CTX_SA, CTX_S, 1),
    ]:
        asm.ldr(0, 19, ctx_ptr)
        asm.ldr(1, 19, ctx_cnt)
        asm.movz(2, mode)
        asm.bl("_validate_f64")

    # Validate T1_all (n_scen * RRS, strictly positive & finite)
    asm.ldr(0, 19, CTX_T1_ALL)
    asm.ldr(1, 19, CTX_NSCEN)
    asm.ldr(2, 19, CTX_RRS)
    asm.mul(1, 1, 2)
    asm.movz(2, 1)
    asm.bl("_validate_f64")

    # 4. Calibrate static SAM parameters (OUTSIDE timer):
    #    Q0[r,i] = sum_s X0[r,s,i], Lbar[r], Kbar[r], Y0[r], a_z, alpha, u0_ext, v0
    asm.ldr(20, 19, CTX_R)
    asm.ldr(21, 19, CTX_S)
    asm.ldr(22, 19, CTX_RS)
    asm.ldr(23, 19, CTX_M)

    # Q0[r,i] = sum_s X0[r,s,i]
    asm.ldr(0, 19, CTX_X0)
    asm.ldr(1, 19, CTX_Q0)
    asm.movz(2, 0)                  # r
    asm.label("_cal_q_r")
    asm.cmp(2, 20)
    asm.b_cond("hs", "_cal_lky")
    asm.movz(3, 0)                  # i
    asm.label("_cal_q_i")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_cal_q_r_next")
    asm.ldr_d_lit(0, "_lu_zero")
    asm.movz(4, 0)                  # s
    asm.label("_cal_q_s")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_cal_q_store")
    asm.madd(5, 2, 20, 4)
    asm.madd(5, 5, 21, 3)
    asm.ldr_d_reg_lsl3(1, 0, 5)
    asm.fadd_d(0, 0, 1)
    asm.add_imm(4, 4, 1)
    asm.b("_cal_q_s")
    asm.label("_cal_q_store")
    asm.madd(5, 2, 21, 3)
    asm.str_d_reg_lsl3(0, 1, 5)
    asm.add_imm(3, 3, 1)
    asm.b("_cal_q_i")
    asm.label("_cal_q_r_next")
    asm.add_imm(2, 2, 1)
    asm.b("_cal_q_r")

    # Lbar[r], Kbar[r], Y0[r]
    asm.label("_cal_lky")
    asm.ldr(0, 19, CTX_L0)
    asm.ldr(1, 19, CTX_K0)
    asm.ldr(2, 19, CTX_C0)
    asm.ldr(3, 19, CTX_LBAR)
    asm.ldr(4, 19, CTX_KBAR)
    asm.ldr(5, 19, CTX_Y0)
    asm.movz(6, 0)                  # r
    asm.label("_cal_lky_r")
    asm.cmp(6, 20)
    asm.b_cond("hs", "_cal_az_alpha")
    asm.ldr_d_lit(0, "_lu_zero")
    asm.ldr_d_lit(1, "_lu_zero")
    asm.ldr_d_lit(2, "_lu_zero")
    asm.mul(7, 6, 21)
    asm.movz(8, 0)
    asm.label("_cal_lky_i")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_cal_lky_store")
    asm.add(9, 7, 8)
    asm.ldr_d_reg_lsl3(3, 0, 9)
    asm.fadd_d(0, 0, 3)
    asm.ldr_d_reg_lsl3(3, 1, 9)
    asm.fadd_d(1, 1, 3)
    asm.ldr_d_reg_lsl3(3, 2, 9)
    asm.fadd_d(2, 2, 3)
    asm.add_imm(8, 8, 1)
    asm.b("_cal_lky_i")
    asm.label("_cal_lky_store")
    asm.str_d_reg_lsl3(0, 3, 6)
    asm.str_d_reg_lsl3(1, 4, 6)
    asm.str_d_reg_lsl3(2, 5, 6)
    asm.add_imm(6, 6, 1)
    asm.b("_cal_lky_r")

    # a_z[s, j, i] = Z0[s, j, i] / Q0[s, i]; alpha[s, i] = C0[s, i] / Y0[s]
    asm.label("_cal_az_alpha")
    asm.ldr(0, 19, CTX_Z0)
    asm.ldr(1, 19, CTX_Q0)
    asm.ldr(2, 19, CTX_AZ)
    asm.ldr(3, 19, CTX_C0)
    asm.ldr(4, 19, CTX_Y0)
    asm.ldr(5, 19, CTX_ALPHA)
    asm.movz(6, 0)                  # s
    asm.label("_cal_az_s")
    asm.cmp(6, 20)
    asm.b_cond("hs", "_cal_u0_init")
    asm.ldr_d_reg_lsl3(0, 4, 6)     # Y0[s]
    asm.mul(7, 6, 21)               # s*S
    asm.movz(8, 0)                  # i
    asm.label("_cal_az_i")
    asm.cmp(8, 21)
    asm.b_cond("hs", "_cal_az_s_next")
    asm.add(9, 7, 8)                # si
    asm.ldr_d_reg_lsl3(1, 3, 9)     # C0[s,i]
    asm.fdiv_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 5, 9)     # alpha[s,i]
    asm.ldr_d_reg_lsl3(2, 1, 9)     # Q0[s,i]
    asm.movz(10, 0)                 # j
    asm.label("_cal_az_j")
    asm.cmp(10, 21)
    asm.b_cond("hs", "_cal_az_i_next")
    asm.add(11, 7, 10)              # s*S + j
    asm.madd(11, 11, 21, 8)         # (s*S + j)*S + i
    asm.ldr_d_reg_lsl3(3, 0, 11)    # Z0[s,j,i]
    asm.fdiv_d(3, 3, 2)
    asm.str_d_reg_lsl3(3, 2, 11)    # a_z[s,j,i]
    asm.add_imm(10, 10, 1)
    asm.b("_cal_az_j")
    asm.label("_cal_az_i_next")
    asm.add_imm(8, 8, 1)
    asm.b("_cal_az_i")
    asm.label("_cal_az_s_next")
    asm.add_imm(6, 6, 1)
    asm.b("_cal_az_s")

    # Build u0_ext = [0 (2R+2RS), ln Q0 (RS), ln Y0 (R), ln L0 (RS), ln K0 (RS), ln X0 (RRS)]
    # and v0 = ln T0 (RRS)
    asm.label("_cal_u0_init")
    asm.ldr(24, 19, CTX_U0_EXT)
    asm.lsl_imm(25, 20, 1)
    asm.add(25, 25, 22, 1)          # 2R + 2RS zeros
    asm.ldr_d_lit(0, "_lu_zero")
    asm.movz(26, 0)
    asm.label("_cal_u0_z")
    asm.cmp(26, 25)
    asm.b_cond("hs", "_cal_u0_logs")
    asm.str_d_reg_lsl3(0, 24, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_cal_u0_z")

    # Helper to append log(src[0..cnt-1]) into u0_ext starting at index x26
    asm.label("_cal_u0_logs")
    for lbl, src_ctx, cnt_ctx in [
        ("q0", CTX_Q0, CTX_RS),
        ("y0", CTX_Y0, CTX_R),
        ("l0", CTX_L0, CTX_RS),
        ("k0", CTX_K0, CTX_RS),
        ("x0", CTX_X0, CTX_RRS),
    ]:
        asm.ldr(27, 19, src_ctx)
        asm.ldr(28, 19, cnt_ctx)
        asm.movz(25, 0)
        asm.label(f"_cal_log_{lbl}")
        asm.cmp(25, 28)
        asm.b_cond("hs", f"_cal_log_{lbl}_done")
        asm.ldr_d_reg_lsl3(0, 27, 25)
        asm.bl("_log_d")
        asm.str_d_reg_lsl3(0, 24, 26)
        asm.add_imm(25, 25, 1)
        asm.add_imm(26, 26, 1)
        asm.b(f"_cal_log_{lbl}")
        asm.label(f"_cal_log_{lbl}_done")

    # v0 = log(T0)
    asm.ldr(24, 19, CTX_V0)
    asm.ldr(27, 19, CTX_T0)
    asm.ldr(28, 19, CTX_RRS)
    asm.movz(25, 0)
    asm.label("_cal_log_t0")
    asm.cmp(25, 28)
    asm.b_cond("hs", "_prep_weights")
    asm.ldr_d_reg_lsl3(0, 27, 25)
    asm.bl("_log_d")
    asm.str_d_reg_lsl3(0, 24, 25)
    asm.add_imm(25, 25, 1)
    asm.b("_cal_log_t0")

    # Compute Richardson extrapolation weights ONCE on stack OUTSIDE timer (matching C baselines!)
    # 7 float64 weights: [SP+0..23] = w3_0..2, [SP+32..63] = w4_0..3
    asm.label("_prep_weights")
    asm.sub_imm(SP, SP, 64)

    # Helper to compute x_k = 1 / (n_k * n_k)
    def load_x(dreg: int, ctx_off: int) -> None:
        asm.ldr(0, 19, ctx_off)
        asm.mul(0, 0, 0)
        asm.ucvtf_d_x(dreg, 0)
        asm.ldr_d_lit(7, "_lu_one")
        asm.fdiv_d(dreg, 7, dreg)

    # Gragg-3 weights: w_i = prod_{j!=i} (-x_j) / prod_{j!=i} (x_i - x_j)
    load_x(0, CTX_G3_1)
    load_x(1, CTX_G3_2)
    load_x(2, CTX_G3_3)
    # w0 = (x1*x2) / ((x0-x1)*(x0-x2))
    asm.fmul_d(3, 1, 2)
    asm.fsub_d(4, 0, 1)
    asm.fsub_d(5, 0, 2)
    asm.fmul_d(4, 4, 5)
    asm.fdiv_d(3, 3, 4)
    asm.str_d(3, SP, 0)
    # w1 = (x0*x2) / ((x1-x0)*(x1-x2))
    asm.fmul_d(3, 0, 2)
    asm.fsub_d(4, 1, 0)
    asm.fsub_d(5, 1, 2)
    asm.fmul_d(4, 4, 5)
    asm.fdiv_d(3, 3, 4)
    asm.str_d(3, SP, 8)
    # w2 = (x0*x1) / ((x2-x0)*(x2-x1))
    asm.fmul_d(3, 0, 1)
    asm.fsub_d(4, 2, 0)
    asm.fsub_d(5, 2, 1)
    asm.fmul_d(4, 4, 5)
    asm.fdiv_d(3, 3, 4)
    asm.str_d(3, SP, 16)

    # Gragg-4 weights: w_i = (-1)^3 * prod_{j!=i} x_j / prod_{j!=i} (x_i - x_j)
    load_x(0, CTX_G4_1)
    load_x(1, CTX_G4_2)
    load_x(2, CTX_G4_3)
    load_x(3, CTX_G4_4)
    for idx, (xi, others) in enumerate([(0, (1, 2, 3)), (1, (0, 2, 3)), (2, (0, 1, 3)), (3, (0, 1, 2))]):
        j0, j1, j2 = others
        asm.fmul_d(4, j0, j1)
        asm.fmul_d(4, 4, j2)
        asm.fneg_d(4, 4)            # (-x_j0)*(-x_j1)*(-x_j2) = -prod
        asm.fsub_d(5, xi, j0)
        asm.fsub_d(6, xi, j1)
        asm.fmul_d(5, 5, 6)
        asm.fsub_d(6, xi, j2)
        asm.fmul_d(5, 5, 6)
        asm.fdiv_d(4, 4, 5)
        asm.str_d(4, SP, 32 + idx * 8)

    # =================== TIMED COMPUTE-ONLY KERNEL ===================
    asm.label("_start_timer")
    asm.mrs_cntfrq_el0(0)
    asm.str(0, 19, CTX_FREQ)
    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, CTX_TICKS)       # save start_tick temporarily

    # Outer repetitions loop: rep = 0 .. reps-1
    asm.movz(20, 0)                 # x20 = rep
    asm.label("_rep_loop")
    asm.ldr(0, 19, CTX_REPS)
    asm.cmp(20, 0)
    asm.b_cond("hs", "_stop_timer")

    # Scenario loop: sc = 0 .. n_scen-1
    asm.movz(21, 0)                 # x21 = sc
    asm.label("_sc_loop")
    asm.ldr(0, 19, CTX_NSCEN)
    asm.cmp(21, 0)
    asm.b_cond("hs", "_rep_next")

    # 1. Compute dv = log(T1[sc]) - v0
    asm.ldr(22, 19, CTX_RRS)
    asm.ldr(23, 19, CTX_T1_ALL)
    asm.mul(0, 21, 22)
    asm.add(23, 23, 0, 3)           # &T1_all[sc, 0]
    asm.ldr(24, 19, CTX_V0)
    asm.ldr(25, 19, CTX_DV)
    asm.movz(26, 0)
    asm.label("_sc_dv_loop")
    asm.cmp(26, 22)
    asm.b_cond("hs", "_sc_solve_du0")
    asm.ldr_d_reg_lsl3(0, 23, 26)
    asm.bl("_log_d")
    asm.ldr_d_reg_lsl3(1, 24, 26)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 25, 26)
    asm.add_imm(26, 26, 1)
    asm.b("_sc_dv_loop")

    # 2. Solve initial baseline derivative du0 ONCE per scenario (reused by all 4 methods!)
    asm.label("_sc_solve_du0")
    asm.ldr(0, 19, CTX_U0_EXT)
    asm.ldr(1, 19, CTX_V0)
    asm.ldr(2, 19, CTX_DV)
    asm.ldr(3, 19, CTX_DU0)
    asm.bl("_assemble_and_solve")

    # Compute output base pointers for this scenario:
    #   block_stride = n_scen * M * 8
    #   out_base = CTX_OUT_BUF + 64 + sc * M * 8
    asm.ldr(22, 19, CTX_M)
    asm.ldr(23, 19, CTX_NSCEN)
    asm.mul(24, 23, 22)
    asm.lsl_imm(24, 24, 3)          # x24 = block_bytes = n_scen * M * 8
    asm.ldr(25, 19, CTX_OUT_BUF)
    asm.add_imm(25, 25, 64)
    asm.mul(0, 21, 22)
    asm.add(25, 25, 0, 3)           # x25 = out_joh[sc]

    # 3. Johansen 1-step: out_joh[sc] = u0_ext[0..M-1] + 1.0 * du0[0..M-1]
    asm.mov(0, 25)
    asm.ldr(1, 19, CTX_U0_EXT)
    asm.ldr(2, 19, CTX_DU0)
    asm.mov(3, 22)
    asm.ldr_d_lit(0, "_lu_one")
    asm.bl("_vec_axpy")

    # 4. Euler N-step (reusing du0 for k = 0!)
    asm.ldr(26, 19, CTX_EULER)      # N_euler
    asm.ucvtf_d_x(0, 26)
    asm.ldr_d_lit(1, "_lu_one")
    asm.fdiv_d(8, 1, 0)             # d8 = h_eul = 1 / N_euler

    # u_curr = u0_ext + h_eul * du0
    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_U0_EXT)
    asm.ldr(2, 19, CTX_DU0)
    asm.ldr(3, 19, CTX_NEXT)
    asm.fmov_d(0, 8)
    asm.bl("_vec_axpy")

    asm.movz(27, 1)                 # k = 1 .. N_euler - 1
    asm.label("_eul_loop")
    asm.cmp(27, 26)
    asm.b_cond("hs", "_eul_store")
    asm.ucvtf_d_x(0, 27)
    asm.fmul_d(0, 0, 8)             # k * h_eul
    asm.ldr(0, 19, CTX_VCUR)
    asm.ldr(1, 19, CTX_V0)
    asm.ldr(2, 19, CTX_DV)
    asm.ldr(3, 19, CTX_RRS)
    asm.bl("_vec_axpy")

    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_VCUR)
    asm.ldr(2, 19, CTX_DV)
    asm.ldr(3, 19, CTX_DU)
    asm.bl("_assemble_and_solve")

    asm.ldr(0, 19, CTX_UCURR)
    asm.ldr(1, 19, CTX_UCURR)
    asm.ldr(2, 19, CTX_DU)
    asm.ldr(3, 19, CTX_NEXT)
    asm.fmov_d(0, 8)
    asm.bl("_vec_axpy")
    asm.add_imm(27, 27, 1)
    asm.b("_eul_loop")

    asm.label("_eul_store")
    # Copy u_curr[0..M-1] -> out_eul[sc] = x25 + x24
    asm.add(0, 25, 24)
    asm.ldr(1, 19, CTX_UCURR)
    asm.mov(2, 22)
    asm.label("_eul_cp_q")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_eul_cp_t")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_eul_cp_q")
    asm.label("_eul_cp_t")
    asm.cbz(2, "_gragg3_run")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)

    # 5. Gragg-3 (g3_1, g3_2, g3_3) -> slots 0, 1, 2 in CTX_GACC
    asm.label("_gragg3_run")
    asm.ldr(26, 19, CTX_GACC)
    asm.ldr(27, 19, CTX_STRIDE)
    asm.lsl_imm(27, 27, 3)          # slot_bytes = STRIDE * 8

    asm.ldr(0, 19, CTX_G3_1)
    asm.mov(1, 26)                  # slot 0
    asm.bl("_gragg_single")

    asm.ldr(0, 19, CTX_G3_2)
    asm.add(1, 26, 27)              # slot 1
    asm.bl("_gragg_single")

    asm.ldr(0, 19, CTX_G3_3)
    asm.add(1, 26, 27, 1)           # slot 2
    asm.bl("_gragg_single")

    # Combine slot 0, 1, 2 with w3_0, w3_1, w3_2 -> out_g246[sc] = x25 + 2*x24 (NEON .2d)
    asm.add(0, 25, 24, 1)
    asm.mov(1, 26)                  # slot 0
    asm.add(2, 26, 27)              # slot 1
    asm.add(3, 26, 27, 1)           # slot 2
    asm.mov(4, 22)                  # M
    asm.ldr_d(0, SP, 0)
    asm.ldr_d(1, SP, 8)
    asm.ldr_d(2, SP, 16)
    asm.dup_2d_elem0(0, 0)
    asm.dup_2d_elem0(1, 1)
    asm.dup_2d_elem0(2, 2)

    asm.label("_g3_comb_q")
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_g3_comb_t")
    asm.ldr_q_post(3, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.ldr_q_post(5, 3, 16)
    asm.fmul_2d(3, 3, 0)
    asm.fmla_2d(3, 4, 1)
    asm.fmla_2d(3, 5, 2)
    asm.str_q_post(3, 0, 16)
    asm.sub_imm(4, 4, 2)
    asm.b("_g3_comb_q")
    asm.label("_g3_comb_t")
    asm.cbz(4, "_gragg4_run")
    asm.ldr_d(3, 1, 0)
    asm.ldr_d(4, 2, 0)
    asm.ldr_d(5, 3, 0)
    asm.fmul_d(3, 3, 0)
    asm.fmadd_d(3, 4, 1, 3)
    asm.fmadd_d(3, 5, 2, 3)
    asm.str_d(3, 0, 0)

    # 6. Gragg-4 (g4_1, g4_2, g4_3, g4_4): reuse slot 1 if g4_1 == g3_2!
    asm.label("_gragg4_run")
    asm.ldr(0, 19, CTX_G4_1)
    asm.ldr(1, 19, CTX_G3_2)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_g4_comp_s0")
    # Reuse slot 1 -> copy slot 1 into slot 0
    asm.mov(0, 26)
    asm.add(1, 26, 27)
    asm.mov(2, 22)
    asm.label("_g4_reuse_cp")
    asm.cmp_imm(2, 2)
    asm.b_cond("lo", "_g4_reuse_t")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b("_g4_reuse_cp")
    asm.label("_g4_reuse_t")
    asm.cbz(2, "_g4_s1")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)
    asm.b("_g4_s1")

    asm.label("_g4_comp_s0")
    asm.mov(1, 26)
    asm.bl("_gragg_single")

    asm.label("_g4_s1")
    asm.ldr(0, 19, CTX_G4_2)
    asm.add(1, 26, 27)              # slot 1
    asm.bl("_gragg_single")

    asm.ldr(0, 19, CTX_G4_3)
    asm.add(1, 26, 27, 1)           # slot 2
    asm.bl("_gragg_single")

    asm.ldr(0, 19, CTX_G4_4)
    asm.add(1, 26, 27, 1)
    asm.add(1, 1, 27)               # slot 3
    asm.bl("_gragg_single")

    # Combine slots 0,1,2,3 with w4_0..3 -> out_g4[sc] = x25 + 3*x24 (NEON .2d)
    asm.add(0, 25, 24)
    asm.add(0, 0, 24, 1)            # x25 + 3*x24
    asm.mov(1, 26)                  # slot 0
    asm.add(2, 26, 27)              # slot 1
    asm.add(3, 26, 27, 1)           # slot 2
    asm.add(4, 3, 27)               # slot 3
    asm.mov(5, 22)                  # M
    asm.ldr_d(0, SP, 32)
    asm.ldr_d(1, SP, 40)
    asm.ldr_d(2, SP, 48)
    asm.ldr_d(3, SP, 56)
    asm.dup_2d_elem0(0, 0)
    asm.dup_2d_elem0(1, 1)
    asm.dup_2d_elem0(2, 2)
    asm.dup_2d_elem0(3, 3)

    asm.label("_g4_comb_q")
    asm.cmp_imm(5, 2)
    asm.b_cond("lo", "_g4_comb_t")
    asm.ldr_q_post(4, 1, 16)
    asm.ldr_q_post(5, 2, 16)
    asm.ldr_q_post(6, 3, 16)
    asm.ldr_q_post(7, 4, 16)
    asm.fmul_2d(4, 4, 0)
    asm.fmla_2d(4, 5, 1)
    asm.fmla_2d(4, 6, 2)
    asm.fmla_2d(4, 7, 3)
    asm.str_q_post(4, 0, 16)
    asm.sub_imm(5, 5, 2)
    asm.b("_g4_comb_q")
    asm.label("_g4_comb_t")
    asm.cbz(5, "_sc_next")
    asm.ldr_d(4, 1, 0)
    asm.ldr_d(5, 2, 0)
    asm.ldr_d(6, 3, 0)
    asm.ldr_d(7, 4, 0)
    asm.fmul_d(4, 4, 0)
    asm.fmadd_d(4, 5, 1, 4)
    asm.fmadd_d(4, 6, 2, 4)
    asm.fmadd_d(4, 7, 3, 4)
    asm.str_d(4, 0, 0)

    asm.label("_sc_next")
    asm.add_imm(21, 21, 1)
    asm.b("_sc_loop")

    asm.label("_rep_next")
    asm.add_imm(20, 20, 1)
    asm.b("_rep_loop")

    # =================== STOP TIMER & WRITE OUTPUT ===================
    asm.label("_stop_timer")
    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.ldr(1, 19, CTX_TICKS)
    asm.sub(0, 0, 1)
    asm.str(0, 19, CTX_TICKS)
    asm.add_imm(SP, SP, 64)

    # Write 64-byte output header
    asm.ldr(20, 19, CTX_OUT_BUF)
    asm.adr(1, "_magic_out")
    asm.ldr(1, 1, 0)
    asm.str(1, 20, 0)
    asm.ldr(1, 19, CTX_R)
    asm.str(1, 20, 8)
    asm.ldr(1, 19, CTX_S)
    asm.str(1, 20, 16)
    asm.ldr(1, 19, CTX_NSCEN)
    asm.str(1, 20, 24)
    asm.ldr(1, 19, CTX_M)
    asm.str(1, 20, 32)
    asm.ldr(1, 19, CTX_REPS)
    asm.str(1, 20, 40)
    asm.ldr(1, 19, CTX_TICKS)
    asm.str(1, 20, 48)
    asm.ldr(1, 19, CTX_FREQ)
    asm.str(1, 20, 56)

    # Flush output binary via raw XNU SYS_open + SYS_write loop + SYS_close
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.mov(1, 20)
    asm.ldr(2, 19, CTX_OUT_BYTES)
    asm.bl("_write_file")

    # Print clean 1-line status to stdout (zero libc printf!)
    emit_write_literal(asm, "_s_hdr", b"cge_arm64: scenarios=")
    asm.ldr(0, 19, CTX_NSCEN)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_reps", b" reps=")
    asm.ldr(0, 19, CTX_REPS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_s_ms", b" compute_ms=")
    asm.ldr(0, 19, CTX_TICKS)
    asm.ldr(1, 19, CTX_FREQ)
    asm.ucvtf_d_x(0, 0)
    asm.ucvtf_d_x(1, 1)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(2, "_ms_scale")
    asm.fmul_d(0, 0, 2)
    asm.bl("_print_f64")
    emit_write_literal(asm, "_s_nl", b"\n")

    emit_exit(asm, 0)

    # =================== SUBROUTINES ===================
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_parse_u64_subroutine(asm)
    emit_validate_array_subroutine(asm)
    emit_exp_d_subroutine(asm)
    emit_exp_vec_2d_subroutine(asm)
    emit_log_d_subroutine(asm)
    emit_vec_axpy_subroutine(asm)
    emit_lu_solve_subroutine(asm)
    emit_assemble_and_solve_subroutine(asm)
    emit_gragg_single_subroutine(asm)

    raw_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(raw_bytes, code_len, out_path, identifier="cge_arm64")
    return info


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "dist" / "cge_arm64"
    info = build_cge_binary(out)
    print(f"Built {info['binary']}:")
    print(f"  total_bytes       : {info['total_bytes']:,} (limit 65,536)")
    print(f"  code_bytes        : {info['code_bytes']:,} ({info['instruction_count']} ARM64 instructions)")
    print(f"  rodata_bytes      : {info['rodata_bytes']:,}")
    print(f"  sha256            : {info['sha256']}")


if __name__ == "__main__":
    main()
