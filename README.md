# cge-silicon

![cge-silicon header](assets/header.jpg)

**GTAP-Style Multi-Region Multi-Sector Linearized CGE (Johansen, Euler & Gragg Richardson Extrapolation) in Raw ARM64 + 128-bit NEON Machine Code**

> **Database & Parameter Disclosure:** `cge-silicon` implements a **GTAP-style open-source CGE model** calibrated directly to the public **OECD Inter-Country Input-Output (ICIO) Tables, 2023 Edition (year 2020)**. It does **not** use, derive from, or redistribute any proprietary GTAP database. Factor labor/capital value-added splits and CES/Armington substitution elasticities are **author-set representative parameters** informed by Penn World Table 10.01 (covering through 2019), OECD STAN sectoral patterns, and standard GTAP literature (Hertel 1997) — not machine-extracted from a pinned external table. Intermediate taxes less subsidies (`TLS`) from OECD ICIO are folded into residual value added `VA0` (and split into `L0`/`K0`), while final-demand product taxes are excluded from basic-price `C0`, qualifying reported GDP and inferred current-account transfers `B0`.

`dist/cge_arm64` is a **16,630-byte (`16.24 KiB`)** standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable emitted directly from 32-bit AArch64 machine-code words in pure Python (`silicon/build_cge.py`) — **zero C compiler, zero assembler, zero linker, zero `libc`, and zero `libm` calls** (direct XNU `svc #0x80` syscalls).

---

## Highlights & Verified Results (Apple M5 Max)

![cge-silicon benchmark](assets/cge_benchmark.png)

- **Balanced Global SAM (OECD ICIO 2020):** 6 regions (`USA, CHN, EUR, IND, EAP, ROW`) × 6 sectors (`AGR, ENE, HMF, LMF, TRN, SRV`), World Gross Output **$166.4886T**, World Value Added (incl. intermediate `TLS`) **$82.0496T**, independently recomputed max row-minus-column SAM balance error **`3.553e-15` USD trillion** (`< 1e-12`).
- **GEMPACK-Style Multi-Step Linearized Solver (`M = 126` core variables, `N = 414` extended log-state):** Runs **Johansen (1-step)**, **Euler (8-step)**, **Gragg (2-4-6, $O(h^6)$)**, and **Gragg (4-8-12-16, $O(h^8)$)** across **20 counterfactual tariff & border-levy scenarios** (+5% to +50%, **1,120** `126 × 126` Jacobian assemblies + LU solves per sweep).
- **Parity Class A (dynamically computed across all engines, strict IEEE-754 — zero `-ffast-math`):**
  - Max `|ARM64 - Python Linearized|` across all 10,080 FP64 outputs: **`3.11e-15`** (`max_rel = 7.14e-12`)
  - Max `|Fair NEON-C - Python Linearized|` (`max_rel = 1.07e-11`) and `|Scalar-C - Python Linearized|`: **`2.66e-15`**
  - Max `|ARM64 - Fair NEON-C|` (`max_rel = 8.60e-12`, `0.0` on all 80 numeraire entries) and `|ARM64 - Scalar-C|`: **`2.22e-15`**
  - Max `|ARM64 Gragg (4-8-12-16) - SciPy Nonlinear Root|` up to +50% shock: **`8.73e-12`** (`< 1e-11`)
  - Max dropped **Walras' Law closure residual** (USA labor market clearing): **`1.89e-12`**
- **Hardware-Verified Pure ARM64 Transcendentals (10,000 points + boundaries/subnormals vs NumPy FP64 `libm`, zero `libm` calls):**
  - `_exp_d` (`[-50, 50]` + `{709.5, 709.78, -720.0}`): **`1.00 ULP`** max (`0.00 ULP` on boundary points)
  - `_exp_vec_2d` (4-wide interleaved 128-bit NEON `.2d` register-resident `exp`): **`1.00 ULP`** max (`0.00 ULP` on boundary points)
  - `_log_d` (`[1e-12, 1e12]` + subnormals `{1e-308, 1e-310, 1e-320, 5e-324}`): **`2.00 ULP`** max (`0.00 ULP` on subnormals)
- **Matched Compute-Only Throughput (Apple M5 Max, `10 × 3` interleaved native reps, `3` Python trials):**
  - **`dist/cge_arm64` (`16.24 KiB` raw Mach-O, 1,120 LU solves):** **`37.52 ms`** (`533.0 scen/s`) — **`0.993×`** vs fair matched Apple Clang 21 `-O3 -mcpu=native` NEON-C (`37.26 ms`, statistical tie with Fair NEON-C `0.7%` faster), **`1.036×`** vs portable Scalar-C (`38.88 ms`), **`5.58×`** faster than matched vectorized NumPy GEMPACK (`209.30 ms`, identical 1,120 LU solves), and **`5.82×`** faster than `scipy.optimize.root` (`218.32 ms`, 20 single nonlinear roots).

---

## Economic Model & GEMPACK Multi-Step Integration

### Multi-Region Multi-Sector Structure (`R = 6`, `S = 6`, `F = 2`)

Every region $r \in \{\text{USA, CHN, EUR, IND, EAP, ROW}\}$ produces 6 sectoral commodities $i \in \{\text{AGR, ENE, HMF, LMF, TRN, SRV}\}$ with mobile domestic Labor $L$ and Capital $K$ (fixed endowments $\bar{L}_r, \bar{K}_r$):

1. **Nested Production:** Top nest Leontief between composite Value Added $VA_{r,i}$ and Armington intermediates $Z_{r,j,i}$; lower nest CES between Labor and Capital with sectoral elasticity $\sigma^{VA}_i \in [0.20, 1.40]$. Output is perfectly transformable across domestic and export destinations (no CET supply nest).
2. **Single-Nest Armington Bilateral Trade:** Regional absorption $D_{s,i}$ combines domestic and imported varieties from all 6 origin regions $r$ via a single-nest CES Armington aggregator with elasticity $\sigma^A_i \in [1.90, 5.00]$ and bilateral ad-valorem tariff/levy power $T_{r,s,i} = 1 + \tau_{r,s,i}$.
3. **Zero-Profit Pricing & Market Clearing:** Producer prices $p^S_{r,i}$ equal unit production costs; Armington prices $p^A_{s,i}$ equal unit landed CES costs; sectoral output clears global bilateral demands $Q_{r,i} = \sum_s X_{r,s,i}$; factor markets clear within each region.
4. **Regional Income, Tariff Rebate & Walras Closure:** Regional expenditure $Y_s = w_s \bar{L}_s + r_s \bar{K}_s + \sum_{r,i} (T_{r,s,i}-1) p^S_{r,i} X_{r,s,i} + w_{\text{USA}}\bar{B}_s$, where exogenous 2020 current-account transfers ($\sum_s \bar{B}_s = 0$) are held **fixed in numeraire (`w_USA`) units** (NOT real goods; see numeraire sensitivity below). Cobb-Douglas final demand yields closed-form Hicksian Equivalent Variation (%EV) and exact Walras' Law closure on the dropped USA labor equation.

### Why Gragg Extrapolation Matters (Linearization Drift on +25% / +50% Shocks)

Integrating the exact percentage-change Jacobian $A(X, T)\,\dot{u} = B(X, T)\,\Delta \ln T$ in log-level coordinates $u = \ln X$ along $\lambda \in [0, 1]$ gives a symmetric modified midpoint ODE whose Gragg error expands strictly in even powers of $h = 1/N$ ($c_2 h^2 + c_4 h^4 + c_6 h^6 + \dots$). Combining $N \in \{2,4,6\}$ eliminates $O(h^2)$ and $O(h^4)$ (leaving $O(h^6)$); combining $N \in \{4,8,12,16\}$ eliminates $O(h^6)$ as well (leaving $O(h^8)$):

| Scenario | Shock | Johansen (1-step) | Euler (8-step) | Gragg (2-4-6) | Gragg (4-8-12-16) | Walras Res | Joh %EV vs Gragg-4 %EV (`B0` in `w_USA`) |
|---|---|---:|---:|---:|---:|---:|---|
| US–CHN Tariff | +25% | `9.23e-03` | `1.15e-03` | `2.29e-09` | `1.73e-14` | `1.40e-16` | USA: `+0.244%` vs `+0.086%` |
| US–CHN Tariff | +50% | `2.79e-02` | `3.33e-03` | `9.53e-08` | `2.98e-12` | `1.53e-13` | USA: `+0.445%` vs `+0.022%` |
| EU Border Levy (CBAM proxy) | +25% | `2.28e-02` | `3.20e-03` | `2.34e-09` | `6.62e-14` | `1.48e-14` | EUR: `+1.047%` vs `+0.553%` |
| EU Border Levy (CBAM proxy) | +35% | `4.19e-02` | `6.00e-03` | `1.68e-08` | `8.82e-13` | `1.95e-13` | EUR: `+1.411%` vs **`+0.571%`** (peak) |
| EU Border Levy (CBAM proxy) | +50% | `7.71e-02` | `1.12e-02` | `1.32e-07` | `8.73e-12` | `1.89e-12` | EUR: `+1.911%` vs `+0.509%` |

Under the baseline `w_USA`-indexed `B0` closure, 1-step Johansen misses quadratic Harberger deadweight loss and tariff-base erosion — predicting `+0.445%` USA EV at +50% tariffs versus `+0.022%` from Gragg-4/SciPy NL, and monotonically rising EU EV at +50% when nonlinear EU EV actually peaks at **`+0.5708%` at +35%** (`+0.5529%` at +25%, `+0.5702%` at +30%, **`+0.5708%` at +35%**, `+0.5588%` at +40%, `+0.5089%` at +50%).

### Numeraire Sensitivity of Exogenous Current-Account Transfers (`B0`)

Because nonzero baseline trade imbalances ($\bar{B}_{\text{USA}} = +\$0.634\text{T}$, $\bar{B}_{\text{CHN}} = -\$0.409\text{T}$, $\bar{B}_{\text{EUR}} = -\$0.471\text{T}$) are held fixed in nominal units of a chosen numeraire, **the sign of regional welfare (%EV) in the US–CHN tariff scenarios depends on which price/wage indexes `B0`**. Re-solving the exact nonlinear oracle (`scipy.optimize.root`, all residuals `<= 1.1e-15`, Walras residuals `<= 1.1e-15`) across four `B0` indexation closures:

| Scenario | Region | `B0` in `w_USA` (shipped) | `B0` in `w_CHN` | `B0` in `w_ROW` | `B0` in Labor-Weighted Global Wage |
|---|---|---:|---:|---:|---:|
| US–CHN Tariff +25% | **USA %EV** | **`+0.086%`** | `-0.019%` | `+0.044%` | `+0.042%` |
| US–CHN Tariff +50% | **USA %EV** | **`+0.022%`** | **`-0.130%`** | **`-0.038%`** | **`-0.041%`** |
| US–CHN Tariff +25% | **EUR %EV** | `-0.042%` | `+0.080%` | `+0.008%` | `+0.009%` |
| US–CHN Tariff +50% | **EUR %EV** | `-0.057%` | `+0.120%` | `+0.013%` | `+0.016%` |
| EU Border Levy +35% | **EUR %EV** | `+0.571%` | `+0.566%` | `+0.600%` | `+0.543%` |

Accordingly, the `+0.022%` USA figure at +50% is strictly conditional on the `w_USA` numeraire closure (not a closure-invariant welfare prediction); under `w_CHN`, `w_ROW`, or the labor-income-weighted global wage index, USA welfare turns negative (`-0.038%` to `-0.130%`) and EUR welfare flips positive (`+0.013%` to `+0.120%`). The numerical solver's job is exact convergence to the stated equilibrium system (achieved to `8.73e-12`).

---

## Verified Parity & Benchmark Tables

### Compute-Only Performance (Apple M5 Max, `Darwin 27.3.0`, Interleaved `10 × 3` Native / `3` Python Trials)

All native binaries share identical binary I/O, identical active-row sparse-multiplier LU pivoting, identical 4-wide NEON Cody-Waite `exp()` (in both raw ARM64 and Fair NEON-C under strict IEEE-754 — **never `-ffast-math`**), identical Richardson weight pre-computation **outside** the timer, and identical hardware `CNTVCT_EL0` compute-only timer boundaries (all `mmap`/`malloc`, input validation, static SAM calibration, and Richardson weights occur **outside** the timer). Both raw ARM64 and Clang binaries execute identical `mrs CNTFRQ_EL0` / `mrs CNTVCT_EL0` instructions; on Apple M5 Max, XNU exposes `24 MHz` (`41.667 ns`) to SDK 14.0 Mach-O binaries (`dist/cge_arm64`) and `1,000 MHz` (`1.000 ns`) to SDK 27.3 Clang binaries (`build/cge_c*`), and each engine normalizes ticks by its own hardware `CNTFRQ_EL0`:

| Engine | Binary / Toolchain & Workload | Median (ms / 20 scen) | Min / Max (ms) | Throughput (scen/s) | Fair-C / Engine vs ARM64 | Max Abs / Rel vs Python Lin. |
|---|---|---:|---:|---:|---:|---:|
| **ARM64 NEON (raw)** | `dist/cge_arm64` (`16,630 B` / `16.24 KiB`, `2,588` ops, `131` `.2d` ops, 1,120 LU) | **37.52** | 36.25 / 38.06 | **533.0** | `1.000×` (baseline) | `3.11e-15` / `7.14e-12` |
| **Fair NEON-C (`-O3`)** | Apple clang 21 `-O3 -mcpu=native` + `<arm_neon.h>` (`exp_vec_2d_neon`, `restrict` LU), 1,120 LU | **37.26** | 37.07 / 38.25 | **536.7** | **`0.993×`** (`0.7%` faster) | `2.66e-15` / `1.07e-11` |
| **Scalar-C (`-O3`)** | Apple clang 21 `-O3 -mcpu=native` + scalar `libm`, 1,120 LU | **38.88** | 38.71 / 40.64 | **514.4** | `1.036×` | `2.66e-15` |
| **Python NumPy** | Vectorized NumPy GEMPACK (matched 4-method, 1,120 LU, 3 trials) | **209.30** | 209.07 / 211.34 | **95.6** | `5.58×` | `0.00e+00` (ref) |
| **Python SciPy NL\*** | `scipy.optimize.root(method="hybr", tol=1e-14)` (20 single NL roots\*, 3 trials) | **218.32** | 217.06 / 232.08 | **91.6** | `5.82×` | `8.73e-12` (vs Gragg4) |

\*Note: Native engines and Python NumPy run the full 4-method linearized sweep (`1,120` LU solves per 20 scenarios), whereas Python SciPy solves 20 individual nonlinear root problems (1 root per scenario). Direct ARM64 vs Fair NEON-C FP64 parity across all 10,080 outputs: **`max_abs = 2.22e-15`**, **`max_rel = 8.60e-12`** (`0.0` on all 80 numeraire entries; Parity Class A).

> **Fair-C Parity Re-Audit & Root-Cause Note:** An earlier Apple M5 run reported `1.067×` (`46.16 ms` ARM64 vs `49.24 ms` NEON-C; `1.039×` on M5 Max prior to audit). Disassembly and profiling of the prior `baselines/c/cge_c_simd.c` uncovered two concrete C handicaps relative to `dist/cge_arm64`: (1) `705,600` scalar `libm` `exp()` calls per sweep (`~1.1 ms`) vs ARM64's inline 4-wide NEON `_exp_vec_2d`, and (2) missing `restrict` qualifiers, `&A[i, 0]` vs `&A[i, k+1]` active-row pointers, and forced inlining of `lu_solve_neon` into `assemble_and_solve`, which triggered 8 register spills per pivot, `c->act` stack reloads, and serialized `q16/q17` load-FMA-store chains (`~1.7 ms`). Removing both handicaps under strict IEEE-754 (`-O3 -mcpu=native`, zero `-ffast-math`, matched `1.00 ULP` `exp_vec_2d_neon`, `restrict` pointers, `noinline` `lu_solve_neon`) brings Fair NEON-C to **`37.26 ms` vs `37.52 ms` ARM64 (`0.993×`, statistical tie with LLVM `0.7%` faster)**.

> **Mach-O `LC_LOAD_DYLIB` Qualification:** macOS ARM64 requires `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` for `dyld` process launch on Darwin 27+. However, `nm -u dist/cge_arm64` exits `0` with **empty output** — `dist/cge_arm64` imports and invokes **zero** `libc`, `libm`, or `libSystem` symbols; every OS call executes direct `svc #0x80` XNU traps and every `exp`/`log` executes inline ARM64+NEON machine code.

---

## Raw ARM64 + 128-bit NEON Disassembly (`otool -tvj dist/cge_arm64`)

### 1. Register-Blocked 4-Row × 4-Column NEON `.2d` LU Trailing Update (`_lu_4x4_col`)

Loads 4 pivot-row FP64 values (`q4, q5`) once per iteration and applies 8 independent 128-bit fused multiply-subtract (`fmls.2d`) instructions across 4 active rows:

| Address | Hex Word | ARM64 Instruction | Role |
|---|---|---|---|
| `0x100002a5c` | `acc114c4` | `ldp q4, q5, [x6], #0x20` | Load 4 pivot-row doubles (`A[k, j..j+3]`) once |
| `0x100002a60` | `ad4024e8` | `ldp q8, q9, [x7]` | Load active row 0 (`4 × FP64`) |
| `0x100002a64` | `4ee4cc08` | `fmls.2d v8, v0, v4` | Row 0 low `2 × FP64` FMA subtract |
| `0x100002a68` | `4ee5cc09` | `fmls.2d v9, v0, v5` | Row 0 high `2 × FP64` FMA subtract |
| `0x100002a6c` | `ac8124e8` | `stp q8, q9, [x7], #0x20` | Store row 0, post-increment 32 bytes |
| `0x100002a70` | `ad402d0a` | `ldp q10, q11, [x8]` | Load active row 1 (`4 × FP64`) |
| `0x100002a74` | `4ee4cc2a` | `fmls.2d v10, v1, v4` | Row 1 low `2 × FP64` FMA subtract |
| `0x100002a78` | `4ee5cc2b` | `fmls.2d v11, v1, v5` | Row 1 high `2 × FP64` FMA subtract |
| `0x100002a7c` | `ac812d0a` | `stp q10, q11, [x8], #0x20` | Store row 1, post-increment 32 bytes |
| `0x100002a80` | `ad40352c` | `ldp q12, q13, [x9]` | Load active row 2 (`4 × FP64`) |
| `0x100002a84` | `4ee4cc4c` | `fmls.2d v12, v2, v4` | Row 2 low `2 × FP64` FMA subtract |
| `0x100002a88` | `4ee5cc4d` | `fmls.2d v13, v2, v5` | Row 2 high `2 × FP64` FMA subtract |
| `0x100002a8c` | `ac81352c` | `stp q12, q13, [x9], #0x20` | Store row 2, post-increment 32 bytes |
| `0x100002a90` | `ad403d4e` | `ldp q14, q15, [x10]` | Load active row 3 (`4 × FP64`) |
| `0x100002a94` | `4ee4cc6e` | `fmls.2d v14, v3, v4` | Row 3 low `2 × FP64` FMA subtract |
| `0x100002a98` | `4ee5cc6f` | `fmls.2d v15, v3, v5` | Row 3 high `2 × FP64` FMA subtract |
| `0x100002a9c` | `ac813d4e` | `stp q14, q15, [x10], #0x20` | Store row 3, post-increment 32 bytes |

### 2. Interleaved 4-Wide NEON `.2d` Cody-Waite `exp()` Kernel (`_exp_vec_2d`, `1.00 ULP`)

| Address | Hex Word | ARM64 Instruction | Role |
|---|---|---|---|
| `0x1000024c8` | `6e70dc02` | `fmul.2d v2, v0, v16` | `x_a * (1/ln 2)` (`v16..v31` register-resident) |
| `0x1000024d0` | `4e61a842` | `fcvtns.2d v2, v2` | Round-to-nearest integer exponent `k_a` |
| `0x1000024d8` | `4e61d844` | `scvtf.2d v4, v2` | Float `k_a` for 86-bit Cody-Waite reduction |
| `0x1000024e0` | `4ef58442` | `add.2d v2, v2, v21` | `k_a + 1023` IEEE-754 exponent bias |
| `0x1000024e8` | `4f745442` | `shl.2d v2, v2, #0x34` | Bit-construct `2^(k_a)` scale vector |
| `0x1000024f8` | `4ef1cc80` | `fmls.2d v0, v4, v17` | `r_a = x_a - k_a * LN2_HI` (exact) |
| `0x100002500` | `4ef2cc80` | `fmls.2d v0, v4, v18` | `r_a -= k_a * LN2_LO` (86-bit accuracy) |
| `0x100002510` | `4e66cc02` | `fmla.2d v2, v0, v6` | Interleaved degree-13 Horner chain (`1.00 ULP`) |

---

## Quick Start & 6-Gate Local Verification

```bash
# Run all 6 verification gates (read-only manifest & independent SAM check, raw Mach-O build,
# C builds, full parity/ULP/Walras/EV/numeraire/nonzero-T0/malformed/Inf-LU pytest suite,
# strict Class A telemetry check, zero-workflow cost guard)
./scripts/verify.sh

# Run the standalone raw ARM64 binary directly (zero compiler/runtime dependencies)
./dist/cge_arm64 data/cge_oecd_icio_2020.bin /tmp/cge_out.bin 1

# Re-run interleaved benchmarks & regenerate assets/cge_benchmark.png
PYTHONPATH=. python3 scripts/run_benchmarks.py
PYTHONPATH=. python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations & Where We Lose

1. **Fair-C Parity & Where LLVM Wins:** On Apple M5 Max, once `baselines/c/cge_c_simd.c` is given the same 4-wide NEON `exp_vec_2d_neon` kernel, `restrict` row pointers (`&A[i, k+1]`), and a non-spilling `lu_solve_neon` under strict IEEE-754 (`-O3 -mcpu=native`), Apple Clang 21 (`37.26 ms`) edges out raw hand-written ARM64 (`37.52 ms`, **`0.993×`**) by hoisting all 5 `ldp` pairs up front in the 4×4 LU inner loop across 10 independent NEON registers (`q18..q27`). Portable Scalar-C (`38.88 ms`, `1.036×`) trails by only `3.6%`.
2. **Dense Active-Row LU vs Sparse Direct Solvers at Large Scale:** At `M = 126`, the padded Jacobian occupies `126 × 128 × 8 = 126.0 KiB` (nearly filling Apple Silicon's `128 KiB` L1D cache, so the full solver working set is L1/L2-resident), and one complete Jacobian assembly + LU solve step takes `~33.5 µs` (`37.52 ms / 1,120`; isolated LU share in Fair NEON-C is ~`88%`). For full-scale GTAP 11 disaggregations (`141 regions × 65 sectors`, giving `3R + 3RS = 27,918` core variables under this implementation's formulation), dense `O(M^3)` LU is infeasible and sparse multifrontal solvers (SuiteSparse/UMFPACK, KLU, or GEMPACK's condensed Markowitz LU) win by orders of magnitude.
3. **Platform & Syscall Portability:** `dist/cge_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU BSD syscall ABI `svc #0x80`). Linux AArch64 and x86_64 users can compile the portable Scalar-C baseline (`baselines/c/cge_c.c`, which guards `CNTVCT_EL0` with `#if defined(__aarch64__)` and falls back to `clock_gettime(CLOCK_MONOTONIC)`) or run the Python oracle (`baselines/python/cge_oracle.py`).
4. **Economic Model & Policy Scope Limitations:**
   - **No CET supply transformation:** Sectoral output is perfectly transformable across domestic and export markets.
   - **Single-nest Armington CES:** Domestic and all foreign varieties enter a single CES nest rather than GTAP's two-level domestic-vs-import then by-origin nest.
   - **Flat ad-valorem border levy ("CBAM proxy"):** Scenarios 10–19 impose uniform ad-valorem tariffs on all non-EU `ENE` and `HMF` imports rather than true embedded-carbon-intensity pricing (`tCO2/USD × EUR/tCO2`).
   - **Numeraire-sensitive current-account closure:** Exogenous `B0` is fixed in `w_USA` units; regional %EV signs in US–CHN scenarios depend on the choice of numeraire (documented in the table above).
   - **No elasticity sensitivity sweep:** All 20 scenarios use one author-set vector of `(sigma_va, sigma_a)` informed by Hertel (1997); elasticity sensitivity is not evaluated here.
   - **Accounting & baseline simplifications:** Intermediate `TLS` is folded into `VA0`, final-demand product taxes are excluded from basic-price `C0`, and international transport margins, land/resource specific factors, non-homothetic CDE/LES demand, capital accumulation, and proprietary GTAP/MAcMap base-year tariff wedges are omitted (though the solver supports arbitrary `T0 != 1`, verified across all 3 native engines in `tests/test_parity.py`).
5. **Timer Resolution & SDK Frequency Scaling:** `dist/cge_arm64` (`LC_BUILD_VERSION` macOS 14.0 SDK) reads `CNTVCT_EL0` at `24 MHz` (`41.667 ns`), while Clang SDK 27.3 binaries read `CNTVCT_EL0` at `1,000 MHz` (`1.000 ns`) on Apple M5 Max; both are orders of magnitude finer than our `~37.5 ms` sweeps (`> 900k` ticks) but unsuitable for sub-100 ns micro-benchmarking without multi-rep loops.

---

## Repository Layout

- `silicon/`: Zero-compiler raw ARM64+NEON assembler with SP/XZR type safety (`arm64.py`), Mach-O + SHA-256 `LC_CODE_SIGNATURE` emitter (`macho.py`), XNU syscall runtime (`runtime_helpers.py`), and CGE binary builder (`build_cge.py`).
- `dist/cge_arm64`: Standalone signed `16,630 B` (`16.24 KiB`) ARM64+NEON executable (`0` libc/libm imports).
- `baselines/c/`: Portable `cge_c.c` (Scalar-C, AArch64 + x86_64) and `cge_c_simd.c` (`<arm_neon.h>` NEON-C) baselines.
- `baselines/python/cge_oracle.py`: Independent full nonlinear `scipy.optimize.root` oracle (with multi-numeraire `B0` closure support) + workload-matched vectorized NumPy GEMPACK solver.
- `data/`: Balanced OECD ICIO 2020 6×6 SAM CSVs, binary payload (`cge_oecd_icio_2020.bin`), pinned `manifest.json`, and `benchmark_results.json`.
- `scripts/`: `build_sam.py` (with SHA-256 verification), `run_benchmarks.py`, `plot_benchmark.py`, and 6-gate local CI `verify.sh`.
- `tests/`: `test_binary_hygiene.py` and `test_parity.py` (covering hygiene, SP/XZR & full reg-31 audit, CSV leak scan, boundary/subnormal ULP bounds, 20-scenario parity, independent SAM & Hicksian EV assertions, numeraire sensitivity, nonzero `T0` across all 3 native engines, exact deterministic exit codes on malformed inputs, singularity, and ARM64 `±Inf` LU rejection).

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (cge-silicon):** **No for general production (`0.993×`, statistical tie — Fair NEON-C / LLVM is 0.7% faster) — Rust / C with explicit NEON intrinsics is the clear pragmatic choice.** Once the C baseline matches the 4-wide NEON `exp()` kernel, `restrict` row pointers, and non-spilling LU structure under strict IEEE-754 (`-O3 -mcpu=native`), Apple Clang 21 slightly beats raw hand-written ARM64 (`37.26 ms` vs `37.52 ms`), while portable Scalar-C already comes within `3.6%` (`38.88 ms`). Virtually 100% of the `5.6×–5.8×` speedup over Python comes from leaving interpreted runtimes, sparse-multiplier LU pivoting, and 128-bit NEON vectorization — all equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,630 B` zero-libc/zero-libm Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Fair Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`GTAP-style CGE 20-scenario 4-method Gragg (1,120 LU)`, Apple M5 Max) | **`37.52 ms`** (`1.000×`) | **`37.26 ms`** (**`0.993×`**, LLVM `0.7%` faster) | `38.88 ms` (`1.036×`) | 209.30 ms (`5.58×` vs Python NumPy; `5.82×` vs 218.32 ms SciPy NL) |
| **Binary Footprint & Imports** | **`16,630 B`**, `236` NEON/Q ops, **`0` libc/libm imports** | `51,016 B` (`clang`/LLVM; same backend as `rustc`) | `50,872 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — see [LICENSE](LICENSE).
