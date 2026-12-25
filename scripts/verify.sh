#!/usr/bin/env bash
# Audit-proof 6-gate local CI verification script for deluair/cge-silicon.
# Works cleanly for both local runs and external contributors (zero hardcoded user paths).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -n "${PYTHON:-}" ]; then
    PY="$PYTHON"
elif [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
else
    PY="python3"
fi

echo "=== Gate 1: Read-Only Pinned Manifest & Independent SAM Balance Check ==="
PYTHONPATH=. "$PY" - <<'PY'
import hashlib, json, pathlib
import numpy as np
from baselines.python.cge_oracle import load_cge_binary

root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
assert "NOT Proprietary GTAP" in manifest["model_label"]
for rel, meta in manifest["files"].items():
    p = root / rel
    assert p.exists(), f"Missing file: {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert p.stat().st_size == meta["bytes"] and h == meta["sha256"], (
        f"Pinned hash mismatch for {rel}: expected {meta['sha256']}, got {h}"
    )

# Independently recompute SAM accounting balance from binary payload (never trust manifest alone)
d = load_cge_binary(root / "data" / "cge_oecd_icio_2020.bin")
Q0 = d["X0"].sum(axis=1)
D0 = (d["T0"] * d["X0"]).sum(axis=0)
err_zp = float(np.max(np.abs(Q0 - (d["L0"] + d["K0"] + d["Z0"].sum(axis=1)))))
err_arm = float(np.max(np.abs(D0 - (d["Z0"].sum(axis=2) + d["C0"]))))
B0 = d["C0"].sum(axis=1) - (d["L0"] + d["K0"]).sum(axis=1) - ((d["T0"] - 1.0) * d["X0"]).sum(axis=(0, 2))
err_ca = float(abs(B0.sum()))
bal = max(err_zp, err_arm, err_ca)
assert bal < 1e-12, f"Independent SAM balance error {bal} >= 1e-12"
print(f"Gate 1 PASS: {len(manifest['files'])} pinned files verified read-only; independent max SAM err = {bal:.3e} USD tn")
PY

echo "=== Gate 2: Raw ARM64+NEON Mach-O Build & Binary Hygiene ==="
PYTHONPATH=. "$PY" silicon/build_cge.py
BIN="dist/cge_arm64"
SIZE=$(wc -c < "$BIN" | tr -d ' ')
if [ "$SIZE" -gt 65536 ]; then
    echo "FAIL: $BIN size $SIZE > 65536 bytes" >&2
    exit 1
fi
NM_OUT=$(nm -u "$BIN")
if [ -n "$NM_OUT" ]; then
    echo "FAIL: undefined symbols in $BIN:" >&2
    echo "$NM_OUT" >&2
    exit 1
fi
codesign -vvv "$BIN"
NEON_CNT=$(otool -tvj "$BIN" | grep -c '\.2d' || true)
if [ "$NEON_CNT" -lt 50 ]; then
    echo "FAIL: insufficient NEON .2d opcodes ($NEON_CNT < 50)" >&2
    exit 1
fi
echo "Gate 2 PASS: $BIN = ${SIZE} B, 0 undef symbols, valid codesign, ${NEON_CNT} NEON .2d ops"

echo "=== Gate 3: Matched C Baselines Build (Scalar-C & NEON-C) ==="
mkdir -p build
clang -O3 -mcpu=native -Wall -Wextra -Werror -o build/cge_c baselines/c/cge_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror -o build/cge_c_simd baselines/c/cge_c_simd.c -lm
echo "Gate 3 PASS: build/cge_c and build/cge_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo "=== Gate 4: Full Parity, ULP, Walras, Nonzero-T0 & Safety Test Suite ==="
PYTHONPATH=. "$PY" -m pytest -v tests/

echo "=== Gate 5: Benchmark Telemetry & Publication Visual Check ==="
"$PY" - <<'PY'
import json, pathlib
res = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
pc = res["parity"]["parity_class"]
assert pc == "A", f"Expected strict parity class A, got: {pc}"
assert res["parity"]["max_abs_arm64_vs_python_linearized"] < 1e-12
assert res["parity"]["max_abs_neon_c_vs_python_linearized"] < 1e-12
assert res["parity"]["max_abs_scalar_c_vs_python_linearized"] < 1e-12
assert res["parity"]["max_abs_arm64_vs_neon_c"] < 1e-12
assert res["parity"]["max_rel_arm64_vs_neon_c"] < 1e-10
assert res["parity"]["max_abs_arm64_vs_scalar_c"] < 1e-12
assert res["parity"]["max_abs_gragg4_vs_scipy_nl"] < 1e-11
assert res["parity"]["max_walras_residual_arm64"] < 1e-11
assert "numeraire_sensitivity" in res and "us_chn_50" in res["numeraire_sensitivity"]
t = res["timings_ms_per_20scen_sweep"]
arm_ms = t["arm64_neon"]["median_ms"]
fair_ms = t["neon_c"]["median_ms"]
ratio = fair_ms / arm_ms
png = pathlib.Path("assets/cge_benchmark.png")
assert png.exists() and png.stat().st_size > 20000
assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
hdr = pathlib.Path("assets/header.jpg")
assert hdr.exists() and hdr.stat().st_size > 10000
print(
    f"Gate 5 PASS: parity_class={pc}, ARM64={arm_ms:.2f} ms vs Fair NEON-C={fair_ms:.2f} ms "
    f"(ratio={ratio:.3f}x, max_abs={res['parity']['max_abs_arm64_vs_neon_c']:.2e}, "
    f"max_rel={res['parity']['max_rel_arm64_vs_neon_c']:.2e}), "
    f"PNG={png.stat().st_size:,} B, header={hdr.stat().st_size:,} B"
)
PY

echo "=== Gate 6: Zero-Workflow & Cost Guard Check ==="
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
    echo "FAIL: .github/workflows must not contain billable hosted CI workflows" >&2
    exit 1
fi
if [ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ] && gh auth status >/dev/null 2>&1; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi
echo "Gate 6 PASS: zero billable workflows, local CI verified"
echo "ALL 6 GATES PASSED."
