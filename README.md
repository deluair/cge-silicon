# cge-silicon

![cge-silicon header](assets/header.jpg)

**GTAP-Style Multi-Region Multi-Sector Linearized CGE (Johansen, Euler & Gragg Richardson Extrapolation) in Raw ARM64 + 128-bit NEON Machine Code**

> **Database Disclosure:** `cge-silicon` implements a **GTAP-style open-source CGE model** calibrated directly to the public **OECD Inter-Country Input-Output (ICIO) Tables, 2023 Edition (year 2020)**. It does **not** use, derive from, or redistribute any proprietary GTAP database. Factor labor/capital splits are calibrated to published Penn World Table 10.01 / OECD STAN sectoral shares, and CES/Armington substitution elasticities follow standard published GTAP literature (Hertel 1997).

`dist/cge_arm64` is a **16,630-byte** standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable emitted directly from 32-bit AArch64 machine-code words in pure Python (`silicon/build_cge.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`, and zero `libm` calls** (direct XNU `svc #0x80` syscalls).

---

## Highlights & Verified Results (Apple M4)

![cge-silicon benchmark](assets/cge_benchmark.png)

- **Exact Balanced Global SAM (OECD ICIO 2020):** 6 regions (`USA, CHN, EUR, IND, EAP, ROW`) × 6 sectors (`AGR, ENE, HMF, LMF, TRN, SRV`), World Gross Output **$166.4886T**, World GDP **$82.0496T**, max row-minus-column SAM balance error **`3.553e-15` USD trillion** (`< 1e-12`).
- **GEMPACK-Style Multi-Step Linearized Solver (`M = 126` core variables, `N = 414` extended log-state):** Runs **Johansen (1-step)**, **Euler (8-step)**, **Gragg (2-4-6, $O(h^6)$)**, and **Gragg (4-8-12-16, $O(h^8)$)** across **20 counterfactual tariff & EU CBAM scenarios** (+5% to +50%, **1,120** `126 × 126` Jacobian assemblies + LU solves per sweep).
- **Parity Class A (dynamically computed):**
  - Max `|ARM64 - Python Linearized|` across all 10,080 FP64 outputs: **`3.11e-15`**
  - Max `|ARM64 - NEON-C|` and `|ARM64 - Scalar-C|`: **`2.22e-15`**
  - Max `|ARM64 Gragg (4-8-12-16) - SciPy Nonlinear Root|` up to +50% shock: **`8.73e-12`** (`< 1e-11`!)
  - Max dropped **Walras' Law closure residual** (USA labor market clearing): **`1.89e-12`**
- **Hardware-Verified Pure ARM64 Transcendentals (10,000 test points, zero `libm`):**
  - `_exp_d` (scalar Cody-Waite 86-bit `ln(2)` + degree-13 Horner): **`1.00 ULP`** max error
  - `_exp_vec_2d` (4-wide interleaved 128-bit NEON `.2d` register-resident `exp`): **`1.00 ULP`** max error
  - `_log_d` (range-reduced degree-19 odd Horner): **`2.00 ULP`** max error
- **Honest Matched Compute-Only Throughput (Apple M4, `10 × 3` interleaved reps):**
  - **`dist/cge_arm64` (16.6 KiB raw Mach-O):** **`42.00 ms`** (`476.2 scen/s`) — **virtual dead heat (`~1.00×`) with Apple Clang 21 `-O3 -mcpu=native` NEON-C (`41.89 ms`)**, **`1.02×`** faster than Scalar-C (`42.74 ms`), **`21.2×`** faster than vectorized NumPy GEMPACK (`889.83 ms`), and **`69.0×`** faster than `scipy.optimize.root` (`2,897.15 ms`).

---

## Economic Model & GEMPACK Multi-Step Integration

### Multi-Region Multi-Sector Structure (`R = 6`, `S = 6`, `F = 2`)

Every region $r \in \{\text{USA, CHN, EUR, IND, EAP, ROW}\}$ produces 6 sectoral commodities $i \in \{\text{AGR, ENE, HMF, LMF, TRN, SRV}\}$ with mobile domestic Labor $L$ and Capital $K$ (fixed endowments $\bar{L}_r, \bar{K}_r$):

1. **Nested Production:** Top nest Leontief between composite Value Added $VA_{r,i}$ and Armington intermediates $Z_{r,j,i}$; lower nest CES between Labor and Capital with sectoral elasticity $\sigma^{VA}_i \in [0.20, 1.40]$.
2. **Armington Bilateral Trade:** Regional absorption $D_{s,i}$ combines domestic and imported varieties from all 6 origin regions $r$ via a CES Armington aggregator with elasticity $\sigma^A_i \in [1.90, 5.00]$ and bilateral ad-valorem tariff/CBAM power $T_{r,s,i} = 1 + \tau_{r,s,i}$.
3. **Zero-Profit Pricing & Market Clearing:** Producer prices $p^S_{r,i}$ equal unit production costs; Armington prices $p^A_{s,i}$ equal unit landed CES costs; sectoral output clears global bilateral demands $Q_{r,i} = \sum_s X_{r,s,i}$; factor markets clear within each region.
4. **Regional Income, Tariff/CBAM Rebate & Walras Closure:** Regional expenditure $Y_s = w_s \bar{L}_s + r_s \bar{K}_s + \sum_{r,i} (T_{r,s,i}-1) p^S_{r,i} X_{r,s,i} + \bar{B}_s$ (with real 2020 current-account transfers $\sum_s \bar{B}_s = 0$ indexed to the numeraire $w_{\text{USA}} = 1$). Cobb-Douglas final demand yields closed-form Hicksian Equivalent Variation (%EV) and exact Walras' Law closure on the dropped USA labor equation.

### Why Gragg Extrapolation Matters (Linearization Drift on +25% / +50% Shocks)

Integrating the exact percentage-change Jacobian $A(X, T)\,\dot{u} = B(X, T)\,\Delta \ln T$ in log-level coordinates $u = \ln X$ along $\lambda \in [0, 1]$ gives a symmetric modified midpoint ODE whose Gragg error expands strictly in even powers of $h = 1/N$ ($c_2 h^2 + c_4 h^4 + c_6 h^6 + \dots$). Combining $N \in \{2,4,6\}$ eliminates $O(h^2)$ and $O(h^4)$ (leaving $O(h^6)$); combining $N \in \{4,8,12,16\}$ eliminates $O(h^6)$ as well (leaving $O(h^8)$):

| Scenario | Shock | Johansen (1-step) | Euler (8-step) | Gragg (2-4-6) | Gragg (4-8-12-16) | Walras Res | Joh %EV vs Exact %EV |
|---|---|---:|---:|---:|---:|---:|---|
| US–CHN Tariff | +25% | `9.23e-03` | `1.15e-03` | `2.29e-09` | `1.73e-14` | `1.40e-16` | USA: `+0.244%` vs **`+0.086%`** |
| US–CHN Tariff | +50% | `2.79e-02` | `3.33e-03` | `9.53e-08` | `2.98e-12` | `1.53e-13` | USA: `+0.445%` vs **`+0.022%`** |
| EU CBAM Levy | +25% | `2.28e-02` | `3.20e-03` | `2.34e-09` | `6.62e-14` | `1.48e-14` | EUR: `+1.047%` vs **`+0.553%`** |
| EU CBAM Levy | +50% | `7.71e-02` | `1.12e-02` | `1.32e-07` | `8.73e-12` | `1.89e-12` | EUR: `+1.911%` vs **`+0.509%`** |

1-step Johansen misses quadratic Harberger deadweight loss and tariff-base erosion completely — predicting `+0.445%` USA welfare at +50% tariffs (20× above the exact `+0.022%`) and monotonically rising EU welfare at +50% CBAM when true EU welfare has already turned downward past its optimal-tariff peak (`+0.553%` at +25% to `+0.509%` at +50%).

---

## Verified Parity & Benchmark Tables

### Compute-Only Performance (Apple M4, `macOS`, Interleaved `10 × 3` Trials)

All native binaries share identical binary I/O, identical active-row sparse-multiplier LU pivoting, and identical hardware `CNTVCT_EL0` compute-only timer boundaries (`24 MHz`, `41.667 ns` tick resolution; all `mmap`/`malloc`, input validation, and static SAM calibration occur **outside** the timer):

| Engine | Binary / Toolchain | Median (ms / 20 scen) | Min / Max (ms) | Throughput (scen/s) | Speedup vs Engine | Max Error vs Python |
|---|---|---:|---:|---:|---:|---:|
| **ARM64 NEON (raw)** | `dist/cge_arm64` (`16,630 B`, `2,552` ops, `131` `.2d` ops, `0` libc/libm) | **42.00** | 41.24 / 42.53 | **476.2** | `1.00×` (baseline) | `3.11e-15` |
| **NEON-C (`-O3`)** | Apple clang 21 `-O3 -mcpu=native` + `<arm_neon.h>` + `libm` | **41.89** | 41.52 / 42.51 | **477.4** | `0.998×` (~tie) | `2.22e-15` |
| **Scalar-C (`-O3`)** | Apple clang 21 `-O3 -mcpu=native` + `libm` | **42.74** | 42.21 / 43.20 | **468.0** | `1.018×` | `2.22e-15` |
| **Python NumPy** | Vectorized NumPy GEMPACK (exact matched 4-method sweep) | **889.83** | — | **22.5** | `21.19×` | `0.00e+00` (ref) |
| **Python SciPy NL** | `scipy.optimize.root(method="hybr", tol=1e-14)` (20 NL roots) | **2,897.15** | — | **6.9** | `68.98×` | `8.73e-12` (vs Gragg4) |

> **Mach-O `LC_LOAD_DYLIB` Qualification:** macOS ARM64 requires `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` for `dyld` process launch on Darwin 27+. However, `nm -u dist/cge_arm64` exits `0` with **empty output** — `dist/cge_arm64` imports and invokes **zero** `libc`, `libm`, or `libSystem` symbols; every OS call executes direct `svc #0x80` XNU traps and every `exp`/`log` executes inline ARM64+NEON machine code.

---

## Raw ARM64 + 128-bit NEON Disassembly (`otool -tvj dist/cge_arm64`)

### 1. Register-Blocked 4-Row × 4-Column NEON `.2d` LU Trailing Update (`_lu_4x4_col`)

Loads 4 pivot-row FP64 values (`q4, q5`) once per iteration and applies 8 independent 128-bit fused multiply-subtract (`fmls.2d`) instructions across 4 active rows:

| Address | Hex Word | ARM64 Instruction | Role |
|---|---|---|---|
| `0x1000029d8` | `acc114c4` | `ldp q4, q5, [x6], #0x20` | Load 4 pivot-row doubles (`A[k, j..j+3]`) once |
| `0x1000029dc` | `ad4024e8` | `ldp q8, q9, [x7]` | Load active row 0 (`4 × FP64`) |
| `0x1000029e0` | `4ee4cc08` | `fmls.2d v8, v0, v4` | Row 0 low `2 × FP64` FMA subtract |
| `0x1000029e4` | `4ee5cc09` | `fmls.2d v9, v0, v5` | Row 0 high `2 × FP64` FMA subtract |
| `0x1000029e8` | `ac8124e8` | `stp q8, q9, [x7], #0x20` | Store row 0, post-increment 32 bytes |
| `0x1000029ec` | `ad402d0a` | `ldp q10, q11, [x8]` | Load active row 1 (`4 × FP64`) |
| `0x1000029f0` | `4ee4cc2a` | `fmls.2d v10, v1, v4` | Row 1 low `2 × FP64` FMA subtract |
| `0x1000029f4` | `4ee5cc2b` | `fmls.2d v11, v1, v5` | Row 1 high `2 × FP64` FMA subtract |
| `0x1000029f8` | `ac812d0a` | `stp q10, q11, [x8], #0x20` | Store row 1, post-increment 32 bytes |
| `0x1000029fc` | `ad40352c` | `ldp q12, q13, [x9]` | Load active row 2 (`4 × FP64`) |
| `0x100002a00` | `4ee4cc4c` | `fmls.2d v12, v2, v4` | Row 2 low `2 × FP64` FMA subtract |
| `0x100002a04` | `4ee5cc4d` | `fmls.2d v13, v2, v5` | Row 2 high `2 × FP64` FMA subtract |
| `0x100002a08` | `ac81352c` | `stp q12, q13, [x9], #0x20` | Store row 2, post-increment 32 bytes |
| `0x100002a0c` | `ad403d4e` | `ldp q14, q15, [x10]` | Load active row 3 (`4 × FP64`) |
| `0x100002a10` | `4ee4cc6e` | `fmls.2d v14, v3, v4` | Row 3 low `2 × FP64` FMA subtract |
| `0x100002a14` | `4ee5cc6f` | `fmls.2d v15, v3, v5` | Row 3 high `2 × FP64` FMA subtract |
| `0x100002a18` | `ac813d4e` | `stp q14, q15, [x10], #0x20` | Store row 3, post-increment 32 bytes |

### 2. Interleaved 4-Wide NEON `.2d` Cody-Waite `exp()` Kernel (`_exp_vec_2d`, `1.00 ULP`)

| Address | Hex Word | ARM64 Instruction | Role |
|---|---|---|---|
| `0x100002470` | `6e70dc02` | `fmul.2d v2, v0, v16` | `x_a * (1/ln 2)` (`v16..v31` register-resident) |
| `0x100002478` | `4e61a842` | `fcvtns.2d v2, v2` | Round-to-nearest integer exponent `k_a` |
| `0x100002480` | `4e61d844` | `scvtf.2d v4, v2` | Float `k_a` for 86-bit Cody-Waite reduction |
| `0x100002488` | `4ef58442` | `add.2d v2, v2, v21` | `k_a + 1023` IEEE-754 exponent bias |
| `0x100002490` | `4f745442` | `shl.2d v2, v2, #0x34` | Bit-construct `2^(k_a)` scale vector |
| `0x1000024a0` | `4ef1cc80` | `fmls.2d v0, v4, v17` | `r_a = x_a - k_a * LN2_HI` (exact) |
| `0x1000024a8` | `4ef2cc80` | `fmls.2d v0, v4, v18` | `r_a -= k_a * LN2_LO` (86-bit accuracy) |
| `0x1000024b8` | `4e66cc02` | `fmla.2d v2, v0, v6` | Interleaved degree-13 Horner chain (`1.0 ULP`) |

---

## Quick Start & 6-Gate Local Verification

```bash
# Run all 6 verification gates (read-only manifest check, raw Mach-O build, C builds,
# 23 pytest parity/ULP/Walras/singularity/malformed-input tests, telemetry check, cost guard)
./scripts/verify.sh

# Run the standalone raw ARM64 binary directly (zero compiler/runtime dependencies)
./dist/cge_arm64 data/cge_oecd_icio_2020.bin /tmp/cge_out.bin 1

# Re-run interleaved benchmarks & regenerate assets/cge_benchmark.png
PYTHONPATH=. python3 scripts/run_benchmarks.py
PYTHONPATH=. python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Where NEON-C Slightly Wins (`~0.26%`):** On Apple M4, Apple Clang 21 `-O3 -mcpu=native` (`build/cge_c_simd`, `41.89 ms`) edges out raw hand-emitted `dist/cge_arm64` (`42.00 ms`) by `0.10 ms` (`0.26%` — inside run-to-run variance). Clang's instruction scheduler and loop-invariant code motion across the scalar Jacobian assembly blocks slightly offset our zero-PLT inline 4-wide NEON `_exp_vec_2d` advantage. Scalar-C (`42.74 ms`) is within `1.8%` because Clang `-O3` auto-vectorizes its inner elimination loop cleanly.
2. **Dense Active-Row LU vs Sparse Direct Solvers at Large Scale:** At `M = 126` (`128 KiB` matrix, fully L1-cache resident on M4), dense 4-row active-compacted NEON LU takes only ~`37 µs` per step and beats sparse symbolic-factorization overhead. For full-scale GTAP 11 disaggregations (`141 regions × 65 sectors`, `M > 50,000`), sparse multifrontal solvers (SuiteSparse/UMFPACK, KLU, or GEMPACK's condensed sparse Markowitz LU) win by orders of magnitude in both FLOPs and memory.
3. **Platform & Syscall Portability:** `dist/cge_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU BSD syscall ABI `svc #0x80`). Linux AArch64 or x86_64 users can compile the matched portable C baselines (`baselines/c/cge_c.c`) or run the Python oracle (`baselines/python/cge_oracle.py`).
4. **Model Closure & Data Calibration Scope:** This is a comparative-static, constant-returns-to-scale GTAP-style CGE model with mobile domestic factors, Leontief top-level intermediates, Cobb-Douglas regional demand, and fixed real current-account transfers (`B0`). It omits international transport margins, land/natural-resource specific factors, CDE/LES non-homothetic household preferences, capital accumulation dynamics, and bilateral base-year applied tariff wedges from proprietary GTAP/MAcMap databases (though the solver natively supports arbitrary non-unit `T0 != 1`, verified in `tests/test_parity.py`).
5. **Timer Resolution:** `CNTVCT_EL0` ticks at `24 MHz` (`41.667 ns`), which is orders of magnitude finer than our `42 ms` sweep (`~1,008,000` ticks per sweep) but unsuitable for sub-100 ns micro-instruction timing without multi-rep loops.

---

## Repository Layout

- `silicon/`: Zero-compiler raw ARM64+NEON assembler (`arm64.py`), Mach-O + SHA-256 `LC_CODE_SIGNATURE` emitter (`macho.py`), XNU syscall runtime (`runtime_helpers.py`), and CGE binary builder (`build_cge.py`).
- `dist/cge_arm64`: Standalone signed `16,630 B` ARM64+NEON executable (`0` libc/libm imports).
- `baselines/c/`: Matched `cge_c.c` (Scalar-C) and `cge_c_simd.c` (`<arm_neon.h>` NEON-C) baselines.
- `baselines/python/cge_oracle.py`: Independent full nonlinear `scipy.optimize.root` oracle + vectorized NumPy GEMPACK reference solver.
- `data/`: Balanced OECD ICIO 2020 6×6 SAM CSVs, binary payload (`cge_oecd_icio_2020.bin`), pinned `manifest.json`, and `benchmark_results.json`.
- `scripts/`: `build_sam.py`, `run_benchmarks.py`, `plot_benchmark.py`, and 6-gate local CI `verify.sh`.
- `tests/`: `test_binary_hygiene.py` and `test_parity.py` (23 tests covering hygiene, reg-31 safety, ULP bounds, 20-scenario parity, Walras closure, nonzero `T0`, singularity, and malformed inputs).

## License

MIT License — see [LICENSE](LICENSE).
