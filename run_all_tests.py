#!/usr/bin/env python3
"""
VoiceGuard — single-command verification runner (Phase 6).

Executes all test suites in order and prints a clean PASS/FAIL summary table.
Exits non-zero if any suite fails.

Suites (run in order):
  1. experiments/e0_e1_audio/test_audio_branch.py
  2. experiments/e2_e3_asr_fraud/test_fraud_branch.py
  3. experiments/e4_e5_policy/test_decision_engine.py
  4. backend/test_backend.py
  5. (optional, --with-frontend) frontend: npm run build

Usage:
    python run_all_tests.py
    python run_all_tests.py --with-frontend
    python run_all_tests.py --with-frontend --keep-going
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# (label, command argv, optional working dir) — executed in order.
PY_SUITES = [
    ("Audio Branch (E0/E1)", [sys.executable, "-m", "pytest",
                               "experiments/e0_e1_audio/test_audio_branch.py", "-q"]),
    ("Fraud Branch (E2/E3)", [sys.executable, "-m", "pytest",
                               "experiments/e2_e3_asr_fraud/test_fraud_branch.py", "-q"]),
    ("Decision Engine (E4/E5)", [sys.executable, "-m", "pytest",
                                 "experiments/e4_e5_policy/test_decision_engine.py", "-q"]),
    ("Backend (Phase 5A)", [sys.executable, "-m", "pytest",
                            "backend/test_backend.py", "-q"]),
]


def _parse_pytest_summary(text: str) -> str:
    """Extract a compact summary line like '31 passed' from pytest output."""
    # Look for the last line containing 'passed' or 'failed' or 'error'.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        low = ln.lower()
        if "passed" in low or "failed" in low or "error" in low:
            # collapse whitespace
            return " ".join(ln.split())
    return (lines[-1] if lines else "no output")[:120]


def run_suite(label: str, argv: list[str], cwd: Path) -> tuple[bool, str]:
    """Run one suite; return (passed, summary_line)."""
    print(f"\n▶ Running: {label}")
    print(f"  $ {' '.join(argv)}")
    try:
        proc = subprocess.run(
            argv, cwd=str(cwd), capture_output=True, text=True, timeout=600
        )
    except FileNotFoundError as exc:
        return False, f"command not found: {exc}"
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>600s)"

    tail = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    summary = _parse_pytest_summary(tail)
    passed = proc.returncode == 0
    # Show a short tail of output for context.
    for ln in tail.splitlines()[-6:]:
        if ln.strip():
            print(f"  | {ln.strip()}")
    return passed, summary


def run_frontend_build(cwd: Path) -> tuple[bool, str]:
    """Run `npm run build` in frontend/."""
    label = "Frontend build (npm run build)"
    print(f"\n▶ Running: {label}")
    npm = shutil.which("npm")
    if not npm:
        return False, "npm not found on PATH"
    argv = [npm, "run", "build"]
    print(f"  $ {' '.join(argv)}  (in frontend/)")
    try:
        proc = subprocess.run(
            argv, cwd=str(cwd / "frontend"), capture_output=True, text=True, timeout=600
        )
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>600s)"
    tail = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    for ln in tail.splitlines()[-6:]:
        if ln.strip():
            print(f"  | {ln.strip()}")
    summary = "build succeeded" if proc.returncode == 0 else "build failed"
    return proc.returncode == 0, summary


def print_table(results: list[tuple[str, bool, str]]) -> None:
    """Print a clean PASS/FAIL summary table."""
    print("\n" + "=" * 78)
    print("VoiceGuard — Test Summary")
    print("=" * 78)
    width = max(len(label) for label, _, _ in results)
    for label, passed, summary in results:
        status = "PASS" if passed else "FAIL"
        status_color = "\033[32m" if passed else "\033[31m"
        reset = "\033[0m"
        print(f"  {label.ljust(width)}  [{status_color}{status}{reset}]  {summary}")
    print("=" * 78)
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"  {passed}/{total} suites passed")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceGuard full test runner.")
    parser.add_argument("--with-frontend", action="store_true",
                        help="also run `npm run build` in frontend/")
    parser.add_argument("--keep-going", action="store_true",
                        help="continue running remaining suites after a failure "
                             "(default: stop at first failure)")
    args = parser.parse_args()

    # Sanity: pytest must be available.
    if subprocess.run(
        [sys.executable, "-m", "pytest", "--version"],
        capture_output=True, text=True,
    ).returncode != 0:
        print("ERROR: pytest is not installed. Install it with: pip install pytest",
              file=sys.stderr)
        return 2

    results: list[tuple[str, bool, str]] = []
    any_failed = False

    for label, argv in PY_SUITES:
        passed, summary = run_suite(label, argv, REPO_ROOT)
        results.append((label, passed, summary))
        if not passed:
            any_failed = True
            if not args.keep_going:
                print("\n✖ Stopping at first failure (use --keep-going to continue).")
                break

    if args.with_frontend:
        passed, summary = run_frontend_build(REPO_ROOT)
        results.append(("Frontend build", passed, summary))
        if not passed:
            any_failed = True

    print_table(results)
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
