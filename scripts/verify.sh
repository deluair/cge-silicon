#!/usr/bin/env bash
# Audit-proof 6-gate local CI verification script for deluair/cge-silicon.
# Works cleanly for both local runs and external contributors (zero hardcoded user paths).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Read-Only Pinned Manifest & SAM Balance Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
assert "NOT Proprietary GTAP" in manifest["model_label"]
bal = manifest["sam_balance"]["max_sam_balance_err_usd_tn"]
assert bal < 1e-12, f"SAM balance error {bal} >= 1e-12"
for rel, meta in manifest["files"].items():
    p = root / rel
    assert p.exists(), f"Missing file: {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert p.stat().st_size == meta["bytes"] and h == meta["sha256"], (
        f"Pinned hash mismatch for {rel}: expected {meta['sha256']}, got {h}"
    )
print(f"Gate 1 PASS: {len(manifest['files'])} pinned files verified read-only; max SAM err = {bal:.3e} USD tn")
PY

echo "=== Gate 2: Raw ARM64+NEON Mach-O Build & Binary Hygiene ==="
PYTHONPATH=. python3 silicon/build_cge.py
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
PYTHONPATH=. python3 -m pytest -v tests/

echo "=== Gate 5: Benchmark Telemetry & Publication Visual Check ==="
python3 - <<'PY'
import json, pathlib
res = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
pc = res["parity"]["parity_class"]
assert pc in ("A", "B"), f"Unexpected parity class: {pc}"
assert res["parity"]["max_abs_arm64_vs_python_linearized"] < 1e-12
assert res["parity"]["max_abs_gragg4_vs_scipy_nl"] < 1e-11
assert res["parity"]["max_walras_residual_arm64"] < 1e-11
png = pathlib.Path("assets/cge_benchmark.png")
assert png.exists() and png.stat().st_size > 20000
assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
print(f"Gate 5 PASS: parity_class={pc}, PNG={png.stat().st_size:,} B")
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
