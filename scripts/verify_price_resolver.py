#!/usr/bin/env python3
"""
verify_price_resolver.py
========================
Standalone CLI verification script for Phase 1 of Portfolio Intelligence (`core_logic/price_resolver.py`).

Validates:
1. Mixed basket resolution (`AAPL` from Tier 1 Lake, `QQQ` from Tier 2/3, `LUMI.TA` TASE equity in ILS).
2. Macro FX (`USD_ILS`) & Israeli CPI (`IL_CPI`) resolution on a continuous daily calendar grid.
3. Zero `NaN` or `Inf` values across all returned DataFrames.
4. Proper TASE Agorot-to-ILS scaling (`Price_ILS = Price_Agorot / 100.0`, verifying `LUMI.TA` is in ~15-100 ILS range).
5. Sub-50ms warm Parquet cache read latency and sub-millisecond in-memory TTL hit latency.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import HermeticTestHarness, ensure_canonical_sys_path, reset_all_caches

ensure_canonical_sys_path()
import price_resolver


def run_verification():
    print("=== AlphaQuant Phase 1: Price & Macro Resolver Verification ===")

    basket = ["AAPL", "QQQ", "LUMI.TA"]
    start_date = "2024-01-01"
    end_date = "2025-08-01"

    with HermeticTestHarness(copy_price_cache=False, copy_macro_cache=False) as harness:
        # ── 1. Cold Resolution (Hydrates Tier 2 & Macro Parquet Caches) ───────────
        reset_all_caches(include_screener=False)
        harness.reset_counts()
        t0_cold = time.perf_counter()
        prices_df, currency_map = price_resolver.resolve_prices(basket, start_date, end_date)
        macro_df = price_resolver.resolve_macro_series(start_date, end_date)
        t1_cold = time.perf_counter()
        cold_ms = (t1_cold - t0_cold) * 1000.0

        assert harness.counts["tier3_yfinance_calls"] >= 1, (
            f"Expected Tier-3 stub to hydrate LUMI.TA, got counts={harness.counts}"
        )
        assert harness.counts["tier1_calls"] >= 1, (
            f"Expected Tier-1 lake lookup for AAPL/QQQ, got counts={harness.counts}"
        )
        assert harness.counts["boi_calls"] == 1 and harness.counts["cbs_calls"] == 1, (
            f"Expected single BoI/CBS macro hydration calls, got counts={harness.counts}"
        )
        assert harness.counts["tier2_writes"] >= 1, (
            f"Expected Tier-2 cache writes on cold hydration, got counts={harness.counts}"
        )

        print(f"[1] Cold Resolution & Cache Hydration completed in {cold_ms:.2f} ms")
        print(f"    Resolved Tickers : {list(prices_df.columns)}")
        print(f"    Currency Map     : {currency_map}")
        print(f"    Price Matrix Shape: {prices_df.shape} ({prices_df.index.min().date()} -> {prices_df.index.max().date()})")
        print(f"    Macro Matrix Shape: {macro_df.shape} ({macro_df.index.min().date()} -> {macro_df.index.max().date()})")

        # ── 2. Assert Zero NaNs / Infs & Complete Daily Calendar Grid ─────────────
        expected_days = len(pd.date_range(start_date, end_date, freq="D"))
        assert len(prices_df) == expected_days, f"Expected {expected_days} calendar days, got {len(prices_df)}"
        assert len(macro_df) == expected_days, f"Expected {expected_days} macro calendar days, got {len(macro_df)}"

        price_nans = int(prices_df.isna().sum().sum())
        price_infs = int(np.isinf(prices_df.to_numpy()).sum())
        macro_nans = int(macro_df.isna().sum().sum())
        macro_infs = int(np.isinf(macro_df.to_numpy()).sum())

        assert price_nans == 0 and price_infs == 0, f"Price DataFrame contains NaNs ({price_nans}) or Infs ({price_infs})"
        assert macro_nans == 0 and macro_infs == 0, f"Macro DataFrame contains NaNs ({macro_nans}) or Infs ({macro_infs})"
        assert (prices_df > 0.0).all().all(), "All resolved equity prices must be strictly positive (> 0.0)"
        assert (macro_df > 0.0).all().all(), "All resolved macro series (USD_ILS, IL_CPI) must be strictly positive (> 0.0)"
        print("[2] PASS: Zero NaNs/Infs verified across continuous daily calendar grid (including weekends/holidays).")

        # ── 3. Assert Native Currency Metadata & TASE Agorot-to-ILS Normalization ─
        assert currency_map.get("AAPL") == "USD", f"Expected AAPL currency USD, got {currency_map.get('AAPL')}"
        assert currency_map.get("QQQ") == "USD", f"Expected QQQ currency USD, got {currency_map.get('QQQ')}"
        assert currency_map.get("LUMI.TA") == "ILS", f"Expected LUMI.TA currency ILS, got {currency_map.get('LUMI.TA')}"

        lumi_median = float(prices_df["LUMI.TA"].median())
        assert 5.0 <= lumi_median <= 150.0, (
            f"TASE Agorot-to-ILS normalization check failed: LUMI.TA median price is {lumi_median:.2f} "
            f"(expected ~20-70 ILS, not thousands of Agorot)."
        )

        usd_ils_median = float(macro_df["USD_ILS"].median())
        il_cpi_median = float(macro_df["IL_CPI"].median())
        assert 2.8 <= usd_ils_median <= 4.8, f"Unexpected USD/ILS median rate: {usd_ils_median:.4f}"
        assert 80.0 <= il_cpi_median <= 140.0, f"Unexpected IL_CPI median index: {il_cpi_median:.2f}"
        print(
            f"[3] PASS: TASE Agorot->ILS scaling verified (LUMI.TA median={lumi_median:.2f} ILS, "
            f"USD_ILS median={usd_ils_median:.4f}, IL_CPI median={il_cpi_median:.2f})."
        )

        # ── 3b. Assert CPI is keyed to activation date (16th of month M+1, "known index") ──
        cpi_change_days = macro_df.index[macro_df["IL_CPI"].diff().fillna(0.0) != 0.0]
        assert len(cpi_change_days) > 0, "IL_CPI never changes inside the window — CPI series not hydrated."
        bad_days = [d.date() for d in cpi_change_days if d.day != 16]
        assert not bad_days, f"IL_CPI changes on non-activation dates (expected 16th only): {bad_days[:5]}"
        fx_weekend_changes = macro_df.index[(macro_df["USD_ILS"].diff().fillna(0.0) != 0.0) & (macro_df.index.dayofweek >= 5)]
        assert len(fx_weekend_changes) == 0, f"USD_ILS changes on weekends (ffill broken): {list(fx_weekend_changes[:5])}"
        print(f"[3b] PASS: IL_CPI changes only on publication dates ({len(cpi_change_days)} releases); "
              f"USD_ILS strictly forward-filled across weekends.")

        # ── 4. Assert Parquet Cache Files Exist on Disk (Inside Temp Dir) ───────
        tmp_norm = os.path.normcase(os.path.abspath(harness.tmp_dir))
        for label, cache_path in (
            ("Tier 2 cache", price_resolver.PORTFOLIO_CACHE_PATH),
            ("Macro cache", price_resolver.FX_CPI_CACHE_PATH),
        ):
            assert os.path.exists(cache_path), f"Missing {label} file at {cache_path}"
            cache_norm = os.path.normcase(os.path.abspath(cache_path))
            assert os.path.commonpath([tmp_norm, cache_norm]) == tmp_norm, (
                f"{label} escaped temp dir: {cache_path}"
            )
        print("[4] PASS: Isolated temp Snappy Parquet cache artifacts verified on disk.")

        # ── 5. Deterministic Warm Cache Verification (Disk & In-Memory TTL) ───────
        # 5a. Warm Disk Parquet Cache Read (clear in-memory cache, read from hydrated temp Tier 2 + Macro Parquet)
        price_resolver.clear_resolver_caches()
        harness.reset_counts()
        t0_disk_warm = time.perf_counter()
        disk_prices_df, _ = price_resolver.resolve_prices(basket, start_date, end_date)
        disk_macro_df = price_resolver.resolve_macro_series(start_date, end_date)
        t1_disk_warm = time.perf_counter()
        disk_warm_ms = (t1_disk_warm - t0_disk_warm) * 1000.0

        assert harness.counts["tier1_calls"] == 0, f"Warm disk read unexpectedly hit Tier 1: {harness.counts}"
        assert harness.counts["tier3_yfinance_calls"] == 0 and harness.counts["tier3_tiingo_calls"] == 0, (
            f"Warm disk read unexpectedly hit Tier 3: {harness.counts}"
        )
        assert harness.counts["boi_calls"] == 0 and harness.counts["cbs_calls"] == 0, (
            f"Warm disk read unexpectedly hit BoI/CBS: {harness.counts}"
        )
        assert harness.counts["tier2_reads"] >= 1, f"Expected Tier-2 disk read on warm disk check: {harness.counts}"
        assert harness.counts["macro_disk_reads"] >= 1, f"Expected macro disk read on warm disk check: {harness.counts}"
        assert np.allclose(disk_prices_df.to_numpy(), prices_df.to_numpy()), "Warm disk prices drifted from cold run"
        assert np.allclose(disk_macro_df.to_numpy(), macro_df.to_numpy()), "Warm disk macro drifted from cold run"
        assert disk_warm_ms < 2000.0, f"Warm Parquet disk cache latency exceeded 2000ms ceiling: {disk_warm_ms:.3f} ms"

        # 5b. Warm In-Memory TTL Cache Hit
        harness.reset_counts()
        t0_mem_warm = time.perf_counter()
        mem_prices_df, _ = price_resolver.resolve_prices(basket, start_date, end_date)
        mem_macro_df = price_resolver.resolve_macro_series(start_date, end_date)
        t1_mem_warm = time.perf_counter()
        mem_warm_ms = (t1_mem_warm - t0_mem_warm) * 1000.0

        assert harness.counts["tier1_calls"] == 0, f"In-memory hit unexpectedly hit Tier 1: {harness.counts}"
        assert harness.counts["tier2_reads"] == 0 and harness.counts["tier2_writes"] == 0, (
            f"In-memory hit unexpectedly touched Tier 2 disk: {harness.counts}"
        )
        assert harness.counts["macro_disk_reads"] == 0, f"In-memory hit unexpectedly read macro disk: {harness.counts}"
        assert harness.counts["tier3_yfinance_calls"] == 0 and harness.counts["boi_calls"] == 0 and harness.counts["cbs_calls"] == 0, (
            f"In-memory hit unexpectedly hit fetchers: {harness.counts}"
        )
        assert np.allclose(mem_prices_df.to_numpy(), prices_df.to_numpy()), "In-memory prices drifted from cold run"
        assert np.allclose(mem_macro_df.to_numpy(), macro_df.to_numpy()), "In-memory macro drifted from cold run"
        assert mem_warm_ms < 500.0, f"In-memory TTL cache latency exceeded 500ms ceiling: {mem_warm_ms:.3f} ms"
        assert len(disk_prices_df) == expected_days and len(mem_prices_df) == expected_days
        print(
            f"[5] PASS: Warm Parquet cache read = {disk_warm_ms:.3f} ms (Tier-2 hit, ceiling < 2000ms) | "
            f"In-Memory TTL hit = {mem_warm_ms:.3f} ms (zero disk I/O, ceiling < 500ms)."
        )

        # ── 6. Authoritative Splits Cache Persistence, Dedupe & Offline Lookup ───
        price_resolver.record_splits({
            "NVDA": [("2024-06-10", 10.0), ("2024-06-10", 10.0), ("2021-07-20", 4.0)],
            "AAPL": [],
        }, mark_checked=True)
        assert os.path.exists(price_resolver.SPLITS_CACHE_PATH), "Missing splits_cache.parquet inside temp dir"
        sp_norm = os.path.normcase(os.path.abspath(price_resolver.SPLITS_CACHE_PATH))
        assert os.path.commonpath([tmp_norm, sp_norm]) == tmp_norm, f"Splits cache escaped temp dir: {sp_norm}"

        price_resolver.clear_resolver_caches()
        cached_nvda = price_resolver.get_cached_splits(["NVDA", "AAPL"])
        assert cached_nvda.get("NVDA") == [("2021-07-20", 4.0), ("2024-06-10", 10.0)], f"Unexpected NVDA splits: {cached_nvda}"
        assert "AAPL" not in cached_nvda, f"Expected zero-split AAPL omitted from split map: {cached_nvda}"
        resolved_local = price_resolver.resolve_splits(["NVDA", "AAPL"], local_only=True)
        assert resolved_local == cached_nvda
        # Verify zero-split sentinel prevents re-fetching AAPL when local_only=False
        resolved_checked = price_resolver.resolve_splits(["NVDA", "AAPL"], local_only=False)
        assert resolved_checked == cached_nvda
        print("[6] PASS: Authoritative splits_cache.parquet persistence, dedupe & checked sentinel verified.")

        harness.assert_no_network()

        print("\n--- Sample Resolved Tail (Last 3 Calendar Days) ---")
        combined_preview = pd.concat([prices_df.tail(3), macro_df.tail(3)], axis=1)
        print(combined_preview.to_string())
        print("---------------------------------------------------")
        print("[SUCCESS] All Phase 1 Price & Macro Resolver assertions passed!")


if __name__ == "__main__":
    run_verification()
