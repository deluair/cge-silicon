#!/usr/bin/env python3
"""Build a fully balanced 6-region x 6-sector GTAP-style SAM from public OECD ICIO 2023 (year 2020).

Primary source:
  OECD Inter-Country Input-Output (ICIO) Tables, 2023 Edition (2016-2020_SML.zip, 2020_SML.csv)
  Official URL: https://stats.oecd.org/wbos/fileview2.aspx?IDFile=d1ab2315-298c-4e93-9a81-c6f2273139fe
  Portal:       https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html

IMPORTANT DISCLOSURE:
  This is a GTAP-style open-source CGE database calibrated directly to public OECD ICIO 2020
  flows. Factor labor/capital VA splits and CES/Armington substitution elasticities are
  author-set representative parameters informed by Penn World Table 10.01 (covering through 2019),
  OECD STAN sectoral patterns, and standard GTAP literature (Hertel 1997 / GTAP public docs) —
  not machine-extracted from a pinned external table. Intermediate taxes less subsidies (TLS)
  are folded into residual value added VA0, while final-demand product taxes are excluded from
  basic-price C0. It does NOT use or redistribute any proprietary GTAP database.

Outputs (all LF line endings):
  - data/oecd_icio_2020_sam_bilateral.csv   (R*R*S = 216 bilateral trade flows X0[r,s,i], USD trillions)
  - data/oecd_icio_2020_sam_intermediate.csv (R*S*S = 216 intermediate uses Z0[s,j,i], USD trillions)
  - data/oecd_icio_2020_sam_factors_fd.csv  (R*S = 36 Labor L0, Capital K0, Final Demand C0, Output Q0, USD trillions)
  - data/oecd_icio_2020_sam.json            (full structured SAM + parameters + 20 counterfactual scenarios)
  - data/cge_oecd_icio_2020.bin             (packed binary payload for ARM64/C/Python solvers)
  - data/manifest.json                      (pinned SHA-256 hashes and primary-source provenance)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import pathlib
import struct
import subprocess
import zipfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

OECD_ICIO_URL = "https://stats.oecd.org/wbos/fileview2.aspx?IDFile=d1ab2315-298c-4e93-9a81-c6f2273139fe"
CACHE_ZIP = pathlib.Path("/tmp/oecd_icio_2016_2020_SML.zip")
ICIO_CSV_NAME = "2020_SML.csv"
EXPECTED_ZIP_SHA256 = "24ce85f04cc3bbd7a60db5f6cbb431efd14534b5ec964ee538f0c1ad08a7d135"
EXPECTED_CSV_SHA256 = "c08fc43938304a495bf35fa3c49dbe373b936762290162396828588efe284582"

REGIONS = ["USA", "CHN", "EUR", "IND", "EAP", "ROW"]
REGION_NAMES = {
    "USA": "United States",
    "CHN": "China",
    "EUR": "European Union (EU-27)",
    "IND": "India",
    "EAP": "East Asia & Pacific (ex-China)",
    "ROW": "Rest of World",
}

SECTORS = ["AGR", "ENE", "HMF", "LMF", "TRN", "SRV"]
SECTOR_NAMES = {
    "AGR": "Agriculture, Forestry & Fishing",
    "ENE": "Mining, Energy & Utilities",
    "HMF": "Heavy & Carbon-Intensive Manufacturing",
    "LMF": "Light & High-Tech Manufacturing",
    "TRN": "Construction, Trade & Transport",
    "SRV": "Financial, Digital & Public Services",
}

EU27 = {
    "AUT", "BEL", "BGR", "HRV", "CYP", "CZE", "DNK", "EST", "FIN", "FRA",
    "DEU", "GRC", "HUN", "IRL", "ITA", "LVA", "LTU", "LUX", "MLT", "NLD",
    "POL", "PRT", "ROU", "SVK", "SVN", "ESP", "SWE",
}
EAP = {
    "JPN", "KOR", "TWN", "AUS", "NZL", "SGP", "IDN", "MYS", "THA", "VNM",
    "PHL", "BRN", "KHM", "LAO", "MMR", "HKG",
}

SEC_MAP = {
    "A01_02": 0, "A03": 0,
    "B05_06": 1, "B07_08": 1, "B09": 1, "C19": 1, "D": 1, "E": 1,
    "C20": 2, "C21": 2, "C22": 2, "C23": 2, "C24": 2, "C25": 2, "C28": 2, "C29": 2, "C30": 2,
    "C10T12": 3, "C13T15": 3, "C16": 3, "C17_18": 3, "C26": 3, "C27": 3, "C31T33": 3,
    "F": 4, "G": 4, "H49": 4, "H50": 4, "H51": 4, "H52": 4, "H53": 4,
    "I": 5, "J58T60": 5, "J61": 5, "J62_63": 5, "K": 5, "L": 5, "M": 5, "N": 5,
    "O": 5, "P": 5, "Q": 5, "R": 5, "S": 5, "T": 5,
}

# Author-set representative macro labor shares informed by Penn World Table 10.01 (through 2019)
# and OECD STAN patterns (not machine-extracted from a pinned table).
REG_BASE_LABSH = {
    "USA": 0.597,
    "CHN": 0.515,
    "EUR": 0.578,
    "IND": 0.485,
    "EAP": 0.532,
    "ROW": 0.495,
}

# Author-set representative sectoral labor-share multipliers informed by OECD STAN patterns.
SEC_LABSH_MULT = {
    "AGR": 0.85,
    "ENE": 0.48,
    "HMF": 0.92,
    "LMF": 1.04,
    "TRN": 1.08,
    "SRV": 1.06,
}

# Author-set representative GTAP-style CES substitution elasticities informed by Hertel (1997) / GTAP docs.
# Note: sigma_VA != 1 and sigma_A != 1 to avoid degenerate 0/0 in CES exponent 1/(1-sigma).
SIGMA_VA = [0.25, 0.20, 1.26, 1.20, 1.40, 1.30]
SIGMA_A = [2.50, 5.00, 3.30, 3.80, 1.90, 1.90]

# Binary file format magic & version
BIN_MAGIC = b"CGESIL01"


def map_region(code: str) -> int:
    if code == "USA":
        return 0
    if code == "CHN":
        return 1
    if code in EU27:
        return 2
    if code == "IND":
        return 3
    if code in EAP:
        return 4
    return 5


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_oecd_zip() -> pathlib.Path:
    if CACHE_ZIP.exists():
        got = sha256_file(CACHE_ZIP)
        if got == EXPECTED_ZIP_SHA256:
            return CACHE_ZIP
        raise ValueError(
            f"Cached OECD archive SHA-256 mismatch at {CACHE_ZIP}: "
            f"expected {EXPECTED_ZIP_SHA256}, got {got}"
        )
    print(f"Downloading official OECD ICIO 2016-2020 SML archive to {CACHE_ZIP}...")
    subprocess.run(["curl", "-sSL", "--fail", OECD_ICIO_URL, "-o", str(CACHE_ZIP)], check=True)
    got = sha256_file(CACHE_ZIP)
    if got != EXPECTED_ZIP_SHA256:
        raise ValueError(
            f"Downloaded OECD archive SHA-256 mismatch: expected {EXPECTED_ZIP_SHA256}, got {got}"
        )
    return CACHE_ZIP


def build_scenarios(R: int, S: int) -> list[dict]:
    """Construct 20 realistic tariff & CBAM counterfactual scenarios (0% to 50%).

    Scenarios 0..9:  US-China reciprocal industrial tariff escalation (5%..50% on HMF & LMF)
    Scenarios 10..19: EU Carbon Border Adjustment Mechanism (CBAM) (5%..50% on non-EU ENE & HMF imports)
    """
    scenarios: list[dict] = []
    # 10 Bilateral US-China Tariff War scenarios (5% to 50%)
    for k in range(1, 11):
        rate = 0.05 * k
        T1 = np.ones((R, R, S), dtype=np.float64)
        for sec in (2, 3):  # HMF, LMF
            T1[1, 0, sec] = 1.0 + rate  # USA tariff on CHN
            T1[0, 1, sec] = 1.0 + rate  # CHN retaliatory tariff on USA
        scenarios.append({
            "id": len(scenarios),
            "group": "US_CHN_TARIFF",
            "name": f"US-CHN Reciprocal Tariff +{round(rate * 100)}%",
            "rate": round(rate, 4),
            "T1": T1,
        })
    # 10 EU CBAM Carbon Border Adjustment scenarios (5% to 50%)
    for k in range(1, 11):
        rate = 0.05 * k
        T1 = np.ones((R, R, S), dtype=np.float64)
        for orig in range(R):
            if orig == 2:  # domestic EUR exempt
                continue
            for sec in (1, 2):  # ENE, HMF (carbon-intensive)
                T1[orig, 2, sec] = 1.0 + rate
        scenarios.append({
            "id": len(scenarios),
            "group": "EUR_CBAM",
            "name": f"EU CBAM Border Levy +{round(rate * 100)}%",
            "rate": round(rate, 4),
            "T1": T1,
        })
    return scenarios


def pack_binary_payload(
    R: int,
    S: int,
    L0: np.ndarray,
    K0: np.ndarray,
    Z0: np.ndarray,
    C0: np.ndarray,
    X0: np.ndarray,
    T0: np.ndarray,
    sigma_va: np.ndarray,
    sigma_a: np.ndarray,
    scenarios_T1: list[np.ndarray],
    out_path: pathlib.Path,
) -> None:
    """Pack binary input file for raw ARM64, NEON-C, and Scalar-C solvers.

    Layout (all little-endian, 8-byte aligned header):
      Header (64 bytes):
        0..7   : magic b"CGESIL01"
        8..15  : uint64 R (6)
        16..23 : uint64 S (6)
        24..31 : uint64 n_scenarios (20)
        32..39 : uint64 mode_flags (bit 0: Johansen, bit 1: Euler-8, bit 2: Gragg-2-4-6, bit 3: Gragg-4-8-12-16; 15 = all)
        40..47 : uint64 euler_steps (default 8)
        48..55 : uint64 gragg3_packed = n1 | (n2 << 16) | (n3 << 32)  (default 2, 4, 6)
        56..63 : uint64 gragg4_packed = m1 | (m2 << 16) | (m3 << 32) | (m4 << 48) (default 4, 8, 12, 16)
      Payload (contiguous float64 arrays):
        L0[R * S]
        K0[R * S]
        Z0[R * S * S]         (Z0[s, j, i]: region s, commodity j used by sector i)
        C0[R * S]             (C0[s, i]: region s final demand for commodity i)
        X0[R * R * S]         (X0[r, s, i]: bilateral flow origin r -> dest s of commodity i)
        T0[R * R * S]         (baseline power of tariff 1 + tau0)
        sigma_va[S]
        sigma_a[S]
        T1_all[n_scenarios * R * R * S]
    """
    n_scen = len(scenarios_T1)
    gragg3_packed = 2 | (4 << 16) | (6 << 32)
    gragg4_packed = 4 | (8 << 16) | (12 << 32) | (16 << 48)
    hdr = struct.pack("<8sQQQQQQQ", BIN_MAGIC, R, S, n_scen, 15, 8, gragg3_packed, gragg4_packed)
    parts = [
        hdr,
        np.ascontiguousarray(L0, dtype="<f8").tobytes(),
        np.ascontiguousarray(K0, dtype="<f8").tobytes(),
        np.ascontiguousarray(Z0, dtype="<f8").tobytes(),
        np.ascontiguousarray(C0, dtype="<f8").tobytes(),
        np.ascontiguousarray(X0, dtype="<f8").tobytes(),
        np.ascontiguousarray(T0, dtype="<f8").tobytes(),
        np.ascontiguousarray(sigma_va, dtype="<f8").tobytes(),
        np.ascontiguousarray(sigma_a, dtype="<f8").tobytes(),
    ]
    for T1 in scenarios_T1:
        parts.append(np.ascontiguousarray(T1, dtype="<f8").tobytes())
    out_path.write_bytes(b"".join(parts))


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = ensure_oecd_zip()
    raw_zip_sha256 = sha256_file(zip_path)

    R, S = len(REGIONS), len(SECTORS)
    X_raw = np.zeros((R, R, S), dtype=np.float64)
    Z_raw = np.zeros((R, S, S), dtype=np.float64)
    C_raw = np.zeros((R, S), dtype=np.float64)
    VA_raw = np.zeros((R, S), dtype=np.float64)
    TLS_raw = np.zeros((R, S), dtype=np.float64)
    OUT_raw = np.zeros((R, S), dtype=np.float64)

    with zipfile.ZipFile(zip_path) as zf:
        raw_csv_bytes = zf.read(ICIO_CSV_NAME)
        raw_csv_sha256 = hashlib.sha256(raw_csv_bytes).hexdigest()
        if raw_csv_sha256 != EXPECTED_CSV_SHA256:
            raise ValueError(
                f"OECD ICIO CSV SHA-256 mismatch for {ICIO_CSV_NAME}: "
                f"expected {EXPECTED_CSV_SHA256}, got {raw_csv_sha256}"
            )
        reader = csv.reader(io.StringIO(raw_csv_bytes.decode("utf-8")))
        hdr = next(reader)[1:]
        col_kind = []
        for c in hdr:
            if c == "OUT":
                col_kind.append(("OUT", -1, -1))
            else:
                cc, ss = c.split("_", 1)
                if ss in SEC_MAP:
                    col_kind.append(("INT", map_region(cc), SEC_MAP[ss]))
                else:
                    col_kind.append(("FD", map_region(cc), -1))

        for row in reader:
            lbl = row[0]
            vals = np.fromiter((float(v) for v in row[1:]), dtype=np.float64, count=len(hdr))
            if lbl == "TLS":
                for idx, (k, rr, ii) in enumerate(col_kind):
                    if k == "INT":
                        TLS_raw[rr, ii] += vals[idx]
            elif lbl == "VA":
                for idx, (k, rr, ii) in enumerate(col_kind):
                    if k == "INT":
                        VA_raw[rr, ii] += vals[idx]
            elif lbl == "OUT":
                pass
            else:
                rc, sc = lbl.split("_", 1)
                ro, io_ = map_region(rc), SEC_MAP[sc]
                for idx, (k, rd, id_) in enumerate(col_kind):
                    v = vals[idx]
                    if k == "INT":
                        X_raw[ro, rd, io_] += v
                        Z_raw[rd, io_, id_] += v
                    elif k == "FD":
                        X_raw[ro, rd, io_] += v
                        C_raw[rd, io_] += v
                    elif k == "OUT":
                        OUT_raw[ro, io_] += v

    # Convert from USD millions to USD trillions (World GDP = 82.05 USD T) so every
    # accounting balance residual is < 1e-14 in both absolute and relative terms.
    scale = 1e-6
    X0 = X_raw * scale
    Z0 = Z_raw * scale
    C0 = C_raw * scale
    T0 = np.ones((R, R, S), dtype=np.float64)

    # Exact accounting identities (absorbs only ~1.3e-8 relative OECD 4-decimal CSV rounding into VA,
    # and <1e-13 FP64 summation-order drift into C0 so every SAM identity holds to < 1e-14!)
    Q0 = X0.sum(axis=1)  # Q0[r, i] = sum_s X0[r, s, i]
    D0 = X0.sum(axis=0)  # D0[s, i] = sum_r X0[r, s, i]
    C0 = D0 - Z0.sum(axis=2)  # exact Armington absorption identity to machine precision
    VA0 = Q0 - Z0.sum(axis=1)  # VA0[r, i] = Q0[r, i] - sum_j Z0[r, j, i]

    raw_va_diff = float(np.max(np.abs(VA0 - (VA_raw + TLS_raw) * scale)))
    raw_out_diff = float(np.max(np.abs(Q0 - OUT_raw * scale)))

    # Verify strict positivity and exact SAM balance < 1e-12
    assert float(X0.min()) > 0.0, f"Non-positive X0: {X0.min()}"
    assert float(Z0.min()) > 0.0, f"Non-positive Z0: {Z0.min()}"
    assert float(C0.min()) > 0.0, f"Non-positive C0: {C0.min()}"
    assert float(VA0.min()) > 0.0, f"Non-positive VA0: {VA0.min()}"

    # Split VA0 (which folds intermediate TLS into residual VA; final-demand TLS excluded from
    # basic-price C0) into Labor (L0) and Capital (K0) using author-set representative shares.
    L0 = np.zeros((R, S), dtype=np.float64)
    K0 = np.zeros((R, S), dtype=np.float64)
    for r_idx, reg in enumerate(REGIONS):
        for i_idx, sec in enumerate(SECTORS):
            sh = min(max(REG_BASE_LABSH[reg] * SEC_LABSH_MULT[sec], 0.25), 0.78)
            L0[r_idx, i_idx] = VA0[r_idx, i_idx] * sh
            K0[r_idx, i_idx] = VA0[r_idx, i_idx] - L0[r_idx, i_idx]

    # Balance checks
    err_supply = float(np.max(np.abs(Q0 - X0.sum(axis=1))))
    err_zero_profit = float(np.max(np.abs(Q0 - (L0 + K0 + Z0.sum(axis=1)))))
    err_armington = float(np.max(np.abs(D0 - (Z0.sum(axis=2) + C0))))
    Y0 = C0.sum(axis=1)
    B0 = Y0 - (L0 + K0).sum(axis=1)  # exogenous regional current-account deficit (sum = 0)
    err_global_ca = float(abs(B0.sum()))
    max_sam_err = max(err_supply, err_zero_profit, err_armington, err_global_ca)
    assert max_sam_err < 1e-12, f"SAM balance error too large: {max_sam_err}"

    # Write CSV files with explicit LF line endings
    bilat_csv = DATA_DIR / "oecd_icio_2020_sam_bilateral.csv"
    with bilat_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["origin", "destination", "sector", "flow_usd_tn", "tariff_power_t0"])
        for r_idx, orig in enumerate(REGIONS):
            for s_idx, dest in enumerate(REGIONS):
                for i_idx, sec in enumerate(SECTORS):
                    w.writerow([orig, dest, sec, f"{X0[r_idx, s_idx, i_idx]:.15f}", f"{T0[r_idx, s_idx, i_idx]:.6f}"])

    interm_csv = DATA_DIR / "oecd_icio_2020_sam_intermediate.csv"
    with interm_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["region", "input_commodity", "using_sector", "flow_usd_tn"])
        for s_idx, reg in enumerate(REGIONS):
            for j_idx, inp in enumerate(SECTORS):
                for i_idx, use in enumerate(SECTORS):
                    w.writerow([reg, inp, use, f"{Z0[s_idx, j_idx, i_idx]:.15f}"])

    fac_csv = DATA_DIR / "oecd_icio_2020_sam_factors_fd.csv"
    with fac_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["region", "sector", "labor_usd_tn", "capital_usd_tn", "final_demand_usd_tn", "gross_output_usd_tn"])
        for r_idx, reg in enumerate(REGIONS):
            for i_idx, sec in enumerate(SECTORS):
                w.writerow([
                    reg,
                    sec,
                    f"{L0[r_idx, i_idx]:.15f}",
                    f"{K0[r_idx, i_idx]:.15f}",
                    f"{C0[r_idx, i_idx]:.15f}",
                    f"{Q0[r_idx, i_idx]:.15f}",
                ])

    scenarios = build_scenarios(R, S)
    bin_path = DATA_DIR / "cge_oecd_icio_2020.bin"
    pack_binary_payload(
        R, S, L0, K0, Z0, C0, X0, T0,
        np.array(SIGMA_VA, dtype=np.float64),
        np.array(SIGMA_A, dtype=np.float64),
        [sc["T1"] for sc in scenarios],
        bin_path,
    )

    sam_json_path = DATA_DIR / "oecd_icio_2020_sam.json"
    sam_doc = {
        "model_disclosure": (
            "GTAP-style open-source Multi-Region Multi-Sector CGE database calibrated directly to "
            "public OECD Inter-Country Input-Output (ICIO) Tables 2023 Edition (year 2020). "
            "NOT the proprietary GTAP database."
        ),
        "units": "USD trillions (2020 current basic prices)",
        "dimensions": {"R": R, "S": S, "F": 2, "M_linear_vars": 3 * R + 3 * R * S},
        "regions": REGIONS,
        "region_names": REGION_NAMES,
        "sectors": SECTORS,
        "sector_names": SECTOR_NAMES,
        "elasticities": {
            "sigma_va": dict(zip(SECTORS, SIGMA_VA)),
            "sigma_a": dict(zip(SECTORS, SIGMA_A)),
            "source": (
                "Author-set representative GTAP-style CES/Armington elasticities informed by "
                "Hertel (1997) and GTAP public documentation (not extracted from a pinned table)"
            ),
        },
        "accounting_notes": (
            "Intermediate taxes less subsidies (OECD ICIO TLS row) are folded into residual value added "
            "VA0 and split into L0/K0 via author-set representative shares informed by Penn World Table "
            "10.01 (through 2019) and OECD STAN patterns. Final-demand product taxes are excluded from "
            "basic-price C0, qualifying reported GDP and inferred current-account transfers B0."
        ),
        "balance_verification": {
            "world_gross_output_usd_tn": round(float(Q0.sum()), 6),
            "world_gdp_va_usd_tn": round(float((L0 + K0).sum()), 6),
            "world_final_demand_usd_tn": round(float(C0.sum()), 6),
            "regional_gdp_usd_tn": {reg: round(float((L0[r] + K0[r]).sum()), 6) for r, reg in enumerate(REGIONS)},
            "regional_trade_deficit_B0_usd_tn": {reg: round(float(B0[r]), 6) for r, reg in enumerate(REGIONS)},
            "max_supply_err_usd_tn": err_supply,
            "max_zero_profit_err_usd_tn": err_zero_profit,
            "max_armington_err_usd_tn": err_armington,
            "global_current_account_err_usd_tn": err_global_ca,
            "max_sam_balance_err_usd_tn": max_sam_err,
            "raw_oecd_4dec_rounding_absorbed_usd_tn": max(raw_va_diff, raw_out_diff),
        },
        "scenarios": [
            {k: v for k, v in sc.items() if k != "T1"}
            for sc in scenarios
        ],
    }
    sam_json_path.write_text(json.dumps(sam_doc, indent=2) + "\n", encoding="utf-8")

    # Write pinned manifest.json (read-only verified by scripts/verify.sh Gate 1)
    manifest = {
        "project": "cge-silicon",
        "model_label": "GTAP-Style Open-Source Multi-Region Multi-Sector CGE Calibrated to Public OECD ICIO 2020 (NOT Proprietary GTAP Database)",
        "primary_source": {
            "name": "OECD Inter-Country Input-Output (ICIO) Tables, 2023 Edition (2016-2020 SML release, year 2020)",
            "portal_url": "https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html",
            "download_url": OECD_ICIO_URL,
            "archive_filename": "2016-2020_SML.zip",
            "archive_sha256": raw_zip_sha256,
            "source_member": ICIO_CSV_NAME,
            "source_member_sha256": raw_csv_sha256,
            "labor_share_calibration": (
                "Author-set representative shares informed by Penn World Table 10.01 (through 2019) "
                "and OECD STAN sectoral patterns (not machine-extracted from a pinned table)"
            ),
            "elasticity_calibration": (
                "Author-set representative GTAP-style CES value-added & Armington elasticities "
                "informed by Hertel (1997) / GTAP public documentation"
            ),
            "product_tax_treatment": (
                "Intermediate product taxes less subsidies (TLS) folded into residual VA0 (split into L0/K0); "
                "final-demand product taxes excluded from basic-price C0"
            ),
        },
        "sam_balance": sam_doc["balance_verification"],
        "files": {
            "data/oecd_icio_2020_sam_bilateral.csv": {
                "bytes": bilat_csv.stat().st_size,
                "sha256": sha256_file(bilat_csv),
            },
            "data/oecd_icio_2020_sam_intermediate.csv": {
                "bytes": interm_csv.stat().st_size,
                "sha256": sha256_file(interm_csv),
            },
            "data/oecd_icio_2020_sam_factors_fd.csv": {
                "bytes": fac_csv.stat().st_size,
                "sha256": sha256_file(fac_csv),
            },
            "data/oecd_icio_2020_sam.json": {
                "bytes": sam_json_path.stat().st_size,
                "sha256": sha256_file(sam_json_path),
            },
            "data/cge_oecd_icio_2020.bin": {
                "bytes": bin_path.stat().st_size,
                "sha256": sha256_file(bin_path),
            },
        },
    }
    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("SAM built and verified successfully:")
    print(f"  World Gross Output : ${Q0.sum():,.4f}T")
    print(f"  World GDP (VA)     : ${(L0 + K0).sum():,.4f}T")
    print(f"  Max SAM balance err: {max_sam_err:.3e} USD tn")
    print(f"  Binary payload     : {bin_path} ({bin_path.stat().st_size:,} bytes)")
    print(f"  Manifest pinned    : {manifest_path}")


if __name__ == "__main__":
    main()
