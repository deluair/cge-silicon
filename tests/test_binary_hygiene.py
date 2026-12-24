"""Adversarial binary hygiene, reg-31 safety, codesign, and zero-leak tests."""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

from silicon.arm64 import SP, XZR, Arm64Asm

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "dist" / "cge_arm64"


def test_binary_exists_and_size_limit() -> None:
    assert BIN.exists(), f"Missing binary: {BIN}"
    size = BIN.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} exceeds 65,536 B budget"


def test_zero_undefined_symbols() -> None:
    res = subprocess.run(["nm", "-u", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    assert res.stdout.strip() == "", f"Undefined external symbols found:\n{res.stdout}"


def test_valid_adhoc_codesign() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"codesign verification failed:\n{res.stderr}"
    combined = res.stdout + res.stderr
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


def test_assembler_enforces_sp_xzr_separation() -> None:
    """Verify Arm64Asm rejects accidental SP/XZR misuse at assembly time."""
    asm = Arm64Asm()
    with pytest.raises(ValueError):
        asm.add(0, 1, SP)
    with pytest.raises(ValueError):
        asm.sub(0, 1, SP)
    with pytest.raises(ValueError):
        asm.mov(0, XZR)
    with pytest.raises(ValueError):
        asm.orr_reg(0, 1, SP)
    with pytest.raises(ValueError):
        asm.add_imm(XZR, 0, 16)


def test_disassembly_neon_opcodes_and_full_reg31_hygiene() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN)], text=True)
    lines = dis.splitlines()

    neon_2d_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_2d_lines) >= 50, f"Expected >= 50 genuine 128-bit NEON .2d opcodes, found {len(neon_2d_lines)}"

    bad_ops = [ln for ln in lines if re.search(r"\t(\.long|udf)\b", ln)]
    assert bad_ops == [], "Invalid/undefined opcodes in disassembly:\n" + "\n".join(bad_ops[:10])

    dup_ldp = [ln for ln in lines if re.search(r"\bldp\b\s+(\w+),\s*\1,", ln)]
    assert dup_ldp == [], "Duplicate destination register in LDP:\n" + "\n".join(dup_ldp[:10])

    # Full reg-31 audit: EVERY line referencing sp, xzr, or wzr must match an explicit safe pattern.
    safe_sp_re = re.compile(
        r"\t(stp|ldp|str|ldr)\s+.+\[sp(?:,\s*#-?0x[0-9a-f]+)?\]"
        r"|\t(add|sub)\s+(sp|x\d+),\s*sp,\s*#0x[0-9a-f]+"
        r"|\tmov\s+(x29|fp|sp),\s*(sp|x29|fp)\b"
    )
    safe_zr_re = re.compile(r"\t(cmp|cmn|neg|str|stp)\b")

    reg31_hazards = []
    for ln in lines:
        if re.search(r"\b(fmaxnm|fminnm)\b", ln):
            reg31_hazards.append(ln)
            continue
        if re.search(r"\bsp\b", ln) and not safe_sp_re.search(ln):
            reg31_hazards.append(f"unexpected SP use: {ln}")
        if re.search(r"\b[xw]zr\b", ln) and not safe_zr_re.search(ln):
            reg31_hazards.append(f"unexpected ZR use: {ln}")
    assert reg31_hazards == [], "Reg-31 / fmaxnm hazards found:\n" + "\n".join(reg31_hazards[:15])


def test_no_github_workflows_and_zero_personal_leaks() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists() or list(wf_dir.iterdir()) == [], "Billable .github/workflows must not exist"

    leak_re = re.compile(
        r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@(?:gmail|yahoo|outlook|hotmail)\.com",
        re.IGNORECASE,
    )
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh", ".csv", ".txt", ".yaml", ".yml"}
    skip_dirs = {".git", ".venv", "build", "dist", "assets", "__pycache__", ".pytest_cache"}

    leaks = []
    for p in ROOT.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix in exts:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(txt.splitlines(), 1):
                if leak_re.search(line):
                    leaks.append(f"{p.relative_to(ROOT)}:{idx}: {line.strip()[:120]}")
    assert leaks == [], "Personal path or email leaks detected:\n" + "\n".join(leaks[:15])
