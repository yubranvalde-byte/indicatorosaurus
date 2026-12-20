#!/usr/bin/env python3
"""
verify_all.py
=============
Unified offline regression runner for AlphaQuant.
Executes all 6 verification suites in isolated subprocesses, verifies byte-for-byte
SHA-256 immutability of all 4 live Parquet files before and after, and prints a
consolidated summary table.
"""

import os
import subprocess
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import (  # noqa: E402
    LIVE_PARQUET_PATHS,
    PROJECT_ROOT,
    assert_parquet_hashes_unchanged,
    snapshot_parquet_hashes,
)

VERIFY_SCRIPTS = (
    "verify_price_resolver.py",
    "verify_portfolio_ledger.py",
    "verify_portfolio_analytics.py",
    "verify_portfolio_api.py",
    "verify_screener_backtest_etl.py",
    "verify_security_ui_memory.py",
)


def main() -> int:
    print("=" * 72)
    print("AlphaQuant Unified Verification Runner (verify_all.py)")
    print("=" * 72)

    hashes_before = snapshot_parquet_hashes(LIVE_PARQUET_PATHS)
    results = []
    overall_start = time.perf_counter()

    for script_name in VERIFY_SCRIPTS:
        script_path = os.path.join(SCRIPTS_DIR, script_name)
        print(f"\n>>> Running scripts/{script_name} ...")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, script_path],
            cwd=PROJECT_ROOT,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        results.append((script_name, proc.returncode, elapsed))
        status = "PASS" if proc.returncode == 0 else f"FAIL (rc={proc.returncode})"
        print(f"<<< {script_name}: {status} in {elapsed:.2f}s")

    total_elapsed = time.perf_counter() - overall_start

    parquet_ok = True
    parquet_err = ""
    try:
        hashes_after = assert_parquet_hashes_unchanged(hashes_before, LIVE_PARQUET_PATHS)
    except AssertionError as exc:
        parquet_ok = False
        parquet_err = str(exc)
        hashes_after = snapshot_parquet_hashes(LIVE_PARQUET_PATHS)

    print("\n" + "=" * 72)
    print("SUMMARY TABLE")
    print("=" * 72)
    print(f"{'Script':<36} {'Exit':>6} {'Time (s)':>10}  Status")
    print(f"{'-' * 36} {'-' * 6} {'-' * 10}  {'-' * 10}")
    any_failed = False
    for script_name, rc, elapsed in results:
        status = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            any_failed = True
        print(f"{script_name:<36} {rc:>6} {elapsed:>10.2f}  {status}")
    print(f"{'-' * 36} {'-' * 6} {'-' * 10}  {'-' * 10}")
    print(f"{'TOTAL':<36} {'0' if not any_failed else 'ERR':>6} {total_elapsed:>10.2f}")

    print("\nLIVE PARQUET SHA-256 VERIFICATION:")
    for path in LIVE_PARQUET_PATHS:
        rel = os.path.relpath(path, PROJECT_ROOT)
        b_hash = hashes_before.get(path) or "<MISSING>"
        a_hash = hashes_after.get(path) or "<MISSING>"
        match = "UNCHANGED" if b_hash == a_hash else "MUTATED"
        print(f"  [{match:<9}] {rel}: {a_hash[:16]}...")

    if not parquet_ok:
        print(f"\n[ERROR] {parquet_err}")
        return 1
    if any_failed:
        print("\n[ERROR] One or more verification scripts failed.")
        return 1

    print("\n[OK] All 6 verification suites passed and all 4 live Parquet SHA-256 hashes are unchanged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
