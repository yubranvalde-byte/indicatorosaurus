#!/usr/bin/env python3
"""
verify_portfolio_ledger.py
==========================
Checkpoint 1 Verification Suite for Phase 2 of Portfolio Intelligence (`core_logic/portfolio_ledger.py`).

Validates exact ILS/USD FIFO accounting across the 4 mandatory Israeli capital gains tax edge cases
plus structural ledger invariants:
  1. USD Gain + USD Appreciation (FX_sell > FX_buy):
     Verifies currency gain is classified as exempt inflationary gain and 25% tax applies strictly to real gain.
  2. USD Gain + USD Depreciation (FX_sell < FX_buy):
     Verifies floor at InflationaryRatio = 1.0 so tax is capped at 25% of nominal ILS gain.
  3. USD Loss + Sharp USD Appreciation (resulting in nominal ILS gain):
     Verifies zero real tax liability (entire nominal ILS gain is inflationary exempt).
  4. YTD Tax Shield Offset & Multi-Year Loss Carry-Forward:
     Verifies realized capital losses offset subsequent realized real gains within the same tax year
     and carry forward across calendar years when unused.
  5. Additional Structural Tests:
     - Partial FIFO lot consumption with proportional buy/sell fee allocation.
     - TASE (.TA) ILS security indexed by Israeli CPI (`IL_CPI`).
     - Oversell prevention (`ValueError` when selling more than open position).
     - Dividend 25% withholding tax tracking and cash balance updates.
     - Atomic Parquet & deterministic CSV round-trip persistence.
     - Current Portfolio Snapshot valuation & Tax-Loss Harvesting (TLH) candidate detection.
     - Zero NaN / Inf values across all DataFrames and summary outputs.
"""

import math
import os
import sys
import warnings
import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import HermeticTestHarness, ensure_canonical_sys_path, reset_all_caches

ensure_canonical_sys_path()
from portfolio_ledger import PortfolioLedger, compute_israeli_lot_tax

TOL = 1e-6


def _assert_close(actual: float, expected: float, label: str, tol: float = TOL) -> None:
    assert math.isclose(actual, expected, rel_tol=tol, abs_tol=tol), (
        f"[ASSERTION FAILED] {label}: expected {expected:.6f}, got {actual:.6f} (diff={abs(actual - expected):.6g})"
    )


def _assert_no_nan_inf(df: pd.DataFrame, label: str) -> None:
    if df.empty:
        return
    num_df = df.select_dtypes(include=[np.number])
    n_nan = int(num_df.isna().sum().sum())
    n_inf = int(np.isinf(num_df.to_numpy()).sum())
    assert n_nan == 0 and n_inf == 0, f"[ASSERTION FAILED] {label} has NaNs ({n_nan}) or Infs ({n_inf})"


def _build_mock_macro_provider(point_overrides: dict):
    """
    Create a deterministic macro provider over [start_date, end_date] where specific dates
    take exact `(fx, cpi)` pairs from `point_overrides` and forward-fill chronologically.
    """
    def _provider(start_date, end_date) -> pd.DataFrame:
        s_ts = pd.Timestamp(start_date).normalize()
        e_ts = pd.Timestamp(end_date).normalize()
        all_dates = sorted([pd.Timestamp(k).normalize() for k in point_overrides.keys()])
        grid_start = min([s_ts] + all_dates)
        grid_end = max([e_ts] + all_dates)
        grid = pd.date_range(grid_start, grid_end, freq="D")

        fx_s = pd.Series(dtype="float64", index=grid)
        cpi_s = pd.Series(dtype="float64", index=grid)
        for dt_str, (fx_val, cpi_val) in sorted(point_overrides.items()):
            ts = pd.Timestamp(dt_str).normalize()
            fx_s.loc[ts] = float(fx_val)
            cpi_s.loc[ts] = float(cpi_val)

        fx_s = fx_s.ffill().bfill()
        cpi_s = cpi_s.ffill().bfill()
        return pd.DataFrame({"USD_ILS": fx_s, "IL_CPI": cpi_s}, index=grid)

    return _provider


def test_case_1_usd_gain_plus_usd_appreciation(tmp_dir: str) -> None:
    """
    Case 1: USD Gain + USD Appreciation (FX_sell > FX_buy)
    - BUY 10 AAPL @ $100 on 2024-01-10, fee=$0, FX_buy = 3.50 -> OriginalCost = 3,500 ILS
    - SELL 10 AAPL @ $120 on 2024-06-10, fee=$0, FX_sell = 3.70 -> Proceeds = 4,440 ILS
    - InflationaryRatio = 3.70 / 3.50 = 1.057142857
    - AdjustedCost = 3,500 * (3.70 / 3.50) = 3,700 ILS
    - Nominal Gain = 940 ILS
    - Inflationary Exempt Gain = 3,700 - 3,500 = 200 ILS
    - Real Taxable Gain = 4,440 - 3,700 = 740 ILS (=$200 * 3.70)
    - Tax (25%) = 185 ILS
    """
    macro = _build_mock_macro_provider({
        "2024-01-10": (3.50, 100.0),
        "2024-06-10": (3.70, 101.5),
    })
    ledger_path = os.path.join(tmp_dir, "case1.parquet")
    ledger = PortfolioLedger(path=ledger_path, macro_provider=macro)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ledger.add_transaction("2024-01-10", "AAPL", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger.add_transaction("2024-06-10", "AAPL", "SELL", quantity=10, price=120.0, fee=0.0, currency="USD")

    rl = ledger.realized_lots()
    assert len(rl) == 1
    row = rl.iloc[0]

    _assert_close(row["original_cost_ils"], 3500.0, "Case 1 OriginalCost ILS")
    _assert_close(row["proceeds_ils"], 4440.0, "Case 1 Proceeds ILS")
    _assert_close(row["inflationary_ratio"], 3.70 / 3.50, "Case 1 InflationaryRatio")
    _assert_close(row["adjusted_cost_ils"], 3700.0, "Case 1 AdjustedCost ILS")
    _assert_close(row["inflationary_gain_ils"], 200.0, "Case 1 Inflationary Exempt Gain ILS")
    _assert_close(row["real_gain_ils"], 740.0, "Case 1 Real Taxable Gain ILS")
    _assert_close(row["real_loss_ils"], 0.0, "Case 1 Real Loss ILS")
    _assert_close(row["tax_ils"], 185.0, "Case 1 Tax (25%) ILS")

    summary = ledger.tax_summary(2024).iloc[0]
    _assert_close(summary["capital_gains_tax_ils"], 185.0, "Case 1 Annual Tax Summary ILS")
    print("[PASS] Case 1: USD Gain + USD Appreciation -> Real Gain=740.00 ILS, Exempt=200.00 ILS, Tax=185.00 ILS")


def test_case_2_usd_gain_plus_usd_depreciation(tmp_dir: str) -> None:
    """
    Case 2: USD Gain + USD Depreciation (FX_sell < FX_buy)
    - BUY 10 AAPL @ $100 on 2024-01-10, FX_buy = 3.70 -> OriginalCost = 3,700 ILS
    - SELL 10 AAPL @ $120 on 2024-06-10, FX_sell = 3.50 -> Proceeds = 4,200 ILS
    - InflationaryRatio = max(1.0, 3.50 / 3.70) = 1.0
    - AdjustedCost = 3,700 * 1.0 = 3,700 ILS
    - Real Taxable Gain = 4,200 - 3,700 = 500 ILS (capped at nominal ILS gain)
    - Inflationary Exempt Gain = 0.0 ILS
    - Tax (25%) = 125 ILS
    """
    macro = _build_mock_macro_provider({
        "2024-01-10": (3.70, 100.0),
        "2024-06-10": (3.50, 101.5),
    })
    ledger_path = os.path.join(tmp_dir, "case2.parquet")
    ledger = PortfolioLedger(path=ledger_path, macro_provider=macro)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ledger.add_transaction("2024-01-10", "AAPL", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger.add_transaction("2024-06-10", "AAPL", "SELL", quantity=10, price=120.0, fee=0.0, currency="USD")

    row = ledger.realized_lots().iloc[0]
    _assert_close(row["original_cost_ils"], 3700.0, "Case 2 OriginalCost ILS")
    _assert_close(row["proceeds_ils"], 4200.0, "Case 2 Proceeds ILS")
    _assert_close(row["inflationary_ratio"], 1.0, "Case 2 InflationaryRatio Floor=1.0")
    _assert_close(row["adjusted_cost_ils"], 3700.0, "Case 2 AdjustedCost ILS")
    _assert_close(row["inflationary_gain_ils"], 0.0, "Case 2 Inflationary Exempt Gain ILS")
    _assert_close(row["real_gain_ils"], 500.0, "Case 2 Real Taxable Gain ILS")
    _assert_close(row["tax_ils"], 125.0, "Case 2 Tax (25%) ILS")
    print("[PASS] Case 2: USD Gain + USD Depreciation -> Ratio Floor=1.0, Real Gain=500.00 ILS, Tax=125.00 ILS")


def test_case_3_usd_loss_plus_sharp_usd_appreciation(tmp_dir: str) -> None:
    """
    Case 3: USD Loss + Sharp USD Appreciation (Nominal ILS Gain, Real Economic Loss)
    - BUY 10 AAPL @ $100 on 2024-01-10, FX_buy = 3.00 -> OriginalCost = 3,000 ILS
    - SELL 10 AAPL @ $95 on 2024-06-10, FX_sell = 3.60 -> Proceeds = 3,420 ILS
    - Nominal ILS Gain = +420 ILS (even though stock dropped 5% in USD)
    - AdjustedCost = 3,000 * (3.60 / 3.00) = 3,600 ILS
    - Because OriginalCost (3,000) <= Proceeds (3,420) < AdjustedCost (3,600):
      Real Taxable Gain = 0.0 ILS, Inflationary Exempt Gain = 420.0 ILS, Real Loss = 0.0 ILS, Tax = 0.0 ILS.
    """
    macro = _build_mock_macro_provider({
        "2024-01-10": (3.00, 100.0),
        "2024-06-10": (3.60, 101.5),
    })
    ledger_path = os.path.join(tmp_dir, "case3.parquet")
    ledger = PortfolioLedger(path=ledger_path, macro_provider=macro)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ledger.add_transaction("2024-01-10", "AAPL", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger.add_transaction("2024-06-10", "AAPL", "SELL", quantity=10, price=95.0, fee=0.0, currency="USD")

    row = ledger.realized_lots().iloc[0]
    _assert_close(row["original_cost_ils"], 3000.0, "Case 3 OriginalCost ILS")
    _assert_close(row["proceeds_ils"], 3420.0, "Case 3 Proceeds ILS")
    _assert_close(row["nominal_gain_ils"], 420.0, "Case 3 Nominal ILS Gain")
    _assert_close(row["adjusted_cost_ils"], 3600.0, "Case 3 AdjustedCost ILS")
    _assert_close(row["real_gain_ils"], 0.0, "Case 3 Real Taxable Gain ILS")
    _assert_close(row["inflationary_gain_ils"], 420.0, "Case 3 Inflationary Exempt Gain ILS")
    _assert_close(row["real_loss_ils"], 0.0, "Case 3 Real Loss ILS")
    _assert_close(row["tax_ils"], 0.0, "Case 3 Zero Tax Liability")
    print("[PASS] Case 3: USD Loss + Sharp USD Appreciation -> Nominal=+420.00 ILS, Real=0.00 ILS, Exempt=420.00 ILS, Tax=0.00 ILS")


def test_case_4_ytd_tax_shield_and_carry_forward(tmp_dir: str) -> None:
    """
    Case 4: YTD Tax Shield Offset & Multi-Year Loss Carry-Forward
    Part A (Same-Year Offset in 2024):
      - Trade 1 (Loss): BUY 10 NVDA @ $100 (FX=3.50 -> 3,500 ILS), SELL @ $71.4285714286 (FX=3.50 -> 2,500 ILS)
        -> Real Capital Loss = -1,000 ILS.
      - Trade 2 (Gain): BUY 10 MSFT @ $200 (FX=3.50 -> 7,000 ILS), SELL @ $285.7142857143 (FX=3.50 -> 10,000 ILS)
        -> Real Capital Gain = +3,000 ILS.
      - Net 2024 Taxable Gain = 3,000 - 1,000 = 2,000 ILS -> 25% Tax = 500 ILS (Shield saved 250 ILS).
    Part B (Carry-Forward from 2024 into 2025):
      - Separate ledger where 2024 has a net -1,500 ILS loss, and 2025 realizes +2,500 ILS real gain.
      - Verifies 2025 carries in 1,500 ILS shield, leaving 1,000 ILS taxable -> 250 ILS tax.
    """
    macro = _build_mock_macro_provider({
        "2024-01-15": (3.50, 100.0),
        "2024-03-15": (3.50, 100.0),
        "2024-06-15": (3.50, 100.0),
        "2024-09-15": (3.50, 100.0),
        "2025-02-15": (3.50, 102.0),
        "2025-07-15": (3.50, 102.0),
    })

    # Part A: Same-year YTD Tax Shield
    ledger_a = PortfolioLedger(path=os.path.join(tmp_dir, "case4a.parquet"), macro_provider=macro)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ledger_a.add_transaction("2024-01-15", "NVDA", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger_a.add_transaction("2024-03-15", "NVDA", "SELL", quantity=10, price=250.0 / 3.5, fee=0.0, currency="USD")
        ledger_a.add_transaction("2024-06-15", "MSFT", "BUY", quantity=10, price=200.0, fee=0.0, currency="USD")
        ledger_a.add_transaction("2024-09-15", "MSFT", "SELL", quantity=10, price=1000.0 / 3.5, fee=0.0, currency="USD")

    sum_a = ledger_a.tax_summary(2024).iloc[0]
    _assert_close(sum_a["real_gains_ils"], 3000.0, "Case 4A Real Gains ILS")
    _assert_close(sum_a["real_losses_ils"], 1000.0, "Case 4A Real Losses ILS")
    _assert_close(sum_a["shield_used_current_year_ils"], 1000.0, "Case 4A YTD Shield Used ILS")
    _assert_close(sum_a["taxable_real_gain_ils"], 2000.0, "Case 4A Net Taxable Gain ILS")
    _assert_close(sum_a["capital_gains_tax_ils"], 500.0, "Case 4A Net Tax Liability ILS")

    # Part B: Multi-year Carry-Forward
    ledger_b = PortfolioLedger(path=os.path.join(tmp_dir, "case4b.parquet"), macro_provider=macro, carry_forward_losses=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 2024: Real loss of 1,500 ILS (Buy 3,500 ILS -> Sell 2,000 ILS)
        ledger_b.add_transaction("2024-01-15", "AMD", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger_b.add_transaction("2024-06-15", "AMD", "SELL", quantity=10, price=200.0 / 3.5, fee=0.0, currency="USD")
        # 2025: Real gain of 2,500 ILS (Buy 3,500 ILS -> Sell 6,000 ILS)
        ledger_b.add_transaction("2025-02-15", "META", "BUY", quantity=10, price=100.0, fee=0.0, currency="USD")
        ledger_b.add_transaction("2025-07-15", "META", "SELL", quantity=10, price=600.0 / 3.5, fee=0.0, currency="USD")

    sum_b_2024 = ledger_b.tax_summary(2024).iloc[0]
    sum_b_2025 = ledger_b.tax_summary(2025).iloc[0]
    _assert_close(sum_b_2024["loss_carry_out_ils"], 1500.0, "Case 4B 2024 Carry-Out ILS")
    _assert_close(sum_b_2025["loss_carry_in_ils"], 1500.0, "Case 4B 2025 Carry-In ILS")
    _assert_close(sum_b_2025["shield_used_carry_forward_ils"], 1500.0, "Case 4B 2025 Carry-Forward Shield Used ILS")
    _assert_close(sum_b_2025["taxable_real_gain_ils"], 1000.0, "Case 4B 2025 Net Taxable Gain ILS")
    _assert_close(sum_b_2025["capital_gains_tax_ils"], 250.0, "Case 4B 2025 Net Tax ILS")
    print("[PASS] Case 4: YTD Tax Shield & Loss Carry-Forward -> Same-Year Net Tax=500.00 ILS, Multi-Year Carry Tax=250.00 ILS")


def test_fifo_partial_lots_tase_cpi_dividends_and_snapshot(tmp_dir: str) -> None:
    """
    Comprehensive structural test:
    - Partial FIFO lot consumption with proportional fee splitting.
    - TASE (.TA) security in ILS indexed by Israeli CPI.
    - Dividend 25% withholding & cash tracking.
    - Oversell protection (`ValueError`).
    - Parquet & CSV round-trip export/import.
    - Portfolio snapshot valuation & Tax-Loss Harvesting (TLH) candidate identification.
    """
    macro = _build_mock_macro_provider({
        "2024-01-10": (3.60, 100.0),
        "2024-04-10": (3.60, 101.0),
        "2024-08-10": (3.60, 103.0),
        "2024-11-10": (3.60, 104.0),
    })
    ledger_path = os.path.join(tmp_dir, "structural.parquet")
    ledger = PortfolioLedger(path=ledger_path, macro_provider=macro)

    # 1. Deposit USD and ILS cash
    ledger.add_transaction("2024-01-10", "CASH", "CASH_DEPOSIT", quantity=10000.0, currency="USD")
    ledger.add_transaction("2024-01-10", "CASH", "CASH_DEPOSIT", quantity=20000.0, currency="ILS")

    # 2. Buy 2 FIFO lots of QQQ (Lot 1: 10 shares @ $100 + $10 fee; Lot 2: 10 shares @ $120 + $10 fee)
    ledger.add_transaction("2024-01-10", "QQQ", "BUY", quantity=10.0, price=100.0, fee=10.0, currency="USD")
    ledger.add_transaction("2024-04-10", "QQQ", "BUY", quantity=10.0, price=120.0, fee=10.0, currency="USD")

    # 3. Partial SELL of 15 shares @ $150 + $15 fee -> consumes 100% of Lot 1 (10 sh) and 50% of Lot 2 (5 sh)
    ledger.add_transaction("2024-08-10", "QQQ", "SELL", quantity=15.0, price=150.0, fee=15.0, currency="USD")

    rl = ledger.realized_lots()
    assert len(rl) == 2, f"Expected 2 FIFO lot slices consumed, got {len(rl)}"
    # Slice 1: 10 shares from Lot 1 (buy_fee=10, sell_fee=10) -> Cost=(1000+10)*3.6=3636, Proceeds=(1500-10)*3.6=5364
    _assert_close(rl.iloc[0]["quantity"], 10.0, "FIFO Slice 1 Qty")
    _assert_close(rl.iloc[0]["original_cost_ils"], 3636.0, "FIFO Slice 1 Cost ILS")
    _assert_close(rl.iloc[0]["proceeds_ils"], 5364.0, "FIFO Slice 1 Proceeds ILS")
    # Slice 2: 5 shares from Lot 2 (buy_fee=5, sell_fee=5) -> Cost=(600+5)*3.6=2178, Proceeds=(750-5)*3.6=2682
    _assert_close(rl.iloc[1]["quantity"], 5.0, "FIFO Slice 2 Qty")
    _assert_close(rl.iloc[1]["original_cost_ils"], 2178.0, "FIFO Slice 2 Cost ILS")
    _assert_close(rl.iloc[1]["proceeds_ils"], 2682.0, "FIFO Slice 2 Proceeds ILS")

    # 4. TASE (.TA) security in ILS indexed by CPI (CPI_buy=100 -> CPI_sell=103 => +3% inflation adjustment)
    ledger.add_transaction("2024-01-10", "LUMI.TA", "BUY", quantity=100.0, price=30.0, fee=0.0, currency="ILS")
    ledger.add_transaction("2024-08-10", "LUMI.TA", "SELL", quantity=50.0, price=33.0, fee=0.0, currency="ILS")
    tase_row = ledger.realized_lots().iloc[2]
    # 50 sh @ 30 ILS = 1,500 ILS cost; CPI ratio = 103/100 = 1.03 -> AdjustedCost = 1,545 ILS; Proceeds = 1,650 ILS
    _assert_close(tase_row["original_cost_ils"], 1500.0, "TASE OriginalCost ILS")
    _assert_close(tase_row["adjusted_cost_ils"], 1545.0, "TASE CPI-AdjustedCost ILS")
    _assert_close(tase_row["inflationary_gain_ils"], 45.0, "TASE CPI Exempt Gain ILS")
    _assert_close(tase_row["real_gain_ils"], 105.0, "TASE Real Gain ILS")
    _assert_close(tase_row["tax_ils"], 26.25, "TASE Real Tax ILS")

    # 5. Dividend with 25% withholding
    ledger.add_transaction("2024-08-10", "QQQ", "DIVIDEND", quantity=5.0, price=2.0, fee=0.0, currency="USD")
    div_df = ledger.dividends()
    assert len(div_df) == 1
    _assert_close(div_df.iloc[0]["gross_ils"], 36.0, "Dividend Gross ILS")
    _assert_close(div_df.iloc[0]["withholding_ils"], 9.0, "Dividend 25% Withholding ILS")

    # 6. Oversell guard must raise ValueError and leave state untouched
    try:
        ledger.add_transaction("2024-11-10", "QQQ", "SELL", quantity=999.0, price=150.0, currency="USD")
        raise AssertionError("Oversell did not raise ValueError!")
    except ValueError:
        pass

    # 7. Snapshot with a losing lot to verify Tax-Loss Harvesting (TLH) candidate detection
    snap = ledger.snapshot(as_of="2024-11-10", market_prices={"QQQ": 100.0, "LUMI.TA": 35.0})
    _assert_no_nan_inf(snap["positions"], "Snapshot Positions")
    _assert_no_nan_inf(snap["lots"], "Snapshot Lots")
    _assert_no_nan_inf(snap["tlh_candidates"], "Snapshot TLH Candidates")
    assert len(snap["tlh_candidates"]) == 1 and snap["tlh_candidates"].iloc[0]["ticker"] == "QQQ"

    # 8. Deterministic CSV export & re-import round-trip
    csv_path = os.path.join(tmp_dir, "roundtrip.csv")
    ledger.export_csv(csv_path)
    reloaded = PortfolioLedger(path=os.path.join(tmp_dir, "reloaded.parquet"), macro_provider=macro)
    n_imp = reloaded.import_csv(csv_path, replace=True, allow_file_path=True)
    assert n_imp == len(ledger.transactions())
    _assert_close(
        reloaded.tax_summary(2024).iloc[0]["capital_gains_tax_ils"],
        ledger.tax_summary(2024).iloc[0]["capital_gains_tax_ils"],
        "CSV Round-Trip Annual Tax Match",
    )
    print("[PASS] Case 5: Partial FIFO Lots, TASE CPI Indexation, 25% Dividend Tax, Oversell Guard, TLH & CSV Round-Trip")


def test_case_6_yahoo_finance_fault_tolerant_csv_importer(tmp_dir: str) -> None:
    """
    Case 6: Yahoo Finance `portfolio.csv` Fault-Tolerant Importer & Row-by-Row Diagnostic Report
    Verifies:
      - Fuzzy header mapping (`Symbol`, `Date` [quote date] vs `Trade Date` [`YYYYMMDD`], `Purchase Price`, `Commission`, `Transaction Type`, `Comment`).
      - Reverse-chronological sorting (`SELL` appearing before `BUY` in CSV and same-day round-trip `BUY` before `SELL`).
      - Fractional dust tolerance (`<= 1e-6` shares: `LAZRQ` bought `73.867` sh, sold `73.8670005` sh -> clamped to `73.867`).
      - Skipping rows with `0.0` Purchase Price (`Line 5 (XLK): Missing/Invalid Purchase Price (0.0)`).
      - Skipping watchlist rows missing `Trade Date`, `Transaction Type`, `Quantity`, `Purchase Price` (`Line 6 (BTC-USD)`).
      - Skipping genuine oversell (`> 1e-6` shares: `Line 7 (NVDA)` selling `50` sh when `10` sh held).
    """
    macro = _build_mock_macro_provider({
        "2023-12-05": (3.70, 100.0),
        "2024-02-15": (3.65, 101.0),
        "2024-05-20": (3.68, 102.0),
        "2024-09-10": (3.72, 103.0),
    })
    yahoo_csv = "\n".join([
        "Symbol,Current Price,Date,Time,Change,Open,High,Low,Volume,Trade Date,Purchase Price,Quantity,Commission,High Limit,Low Limit,Comment,Transaction Type",
        "LAZRQ,0.85,2025/05/01,16:00 EDT,-0.02,0.87,0.88,0.84,1200000,20240910,1.10,73.8670005,1.50,,,Broker dust-rounded sell,SELL",
        "LAZRQ,0.85,2025/05/01,16:00 EDT,-0.02,0.87,0.88,0.84,1200000,20231205.0,2.50,73.867,1.50,,,Original fractional buy,BUY",
        "NVDA,115.0,2025/05/01,16:00 EDT,1.20,114.0,116.0,113.5,45000000,20240215,85.00,10.0,,0,0,Core AI position,BUY",
        "XLK,210.0,2025/05/01,16:00 EDT,0.50,209.0,211.0,208.5,5000000,20240520,0.0,15.0,0.0,,,Zero price row,BUY",
        "BTC-USD,95000.0,2025/05/01,16:00 EDT,500.0,94500.0,95500.0,94000.0,100000,,,,,,,,",
        "NVDA,115.0,2025/05/01,16:00 EDT,1.20,114.0,116.0,113.5,45000000,20240910,110.00,50.0,1.0,,,Unrecorded pre-split oversell,SELL",
        "LUMI.TA,35.0,2025/05/01,16:00 EDT,0.10,34.8,35.2,34.7,900000,15/02/2024,30.00,100.0,10.0,,,TASE auto ILS inference,BUY",
    ])

    ledger = PortfolioLedger(path=os.path.join(tmp_dir, "yahoo.parquet"), macro_provider=macro)
    report = ledger.import_csv(yahoo_csv, replace=True, return_report=True)

    assert report["status"] == "partial"
    assert report["total_rows"] == 7
    assert report["imported_count"] == 4, f"Expected 4 valid rows imported, got {report}"
    assert report["skipped_count"] == 3, f"Expected 3 skipped rows, got {report}"

    skipped_by_line = {r["line"]: r for r in report["skipped_rows"]}
    assert 5 in skipped_by_line and skipped_by_line[5]["symbol"] == "XLK"
    assert "Purchase Price (0.0)" in skipped_by_line[5]["reason"]

    assert 6 in skipped_by_line and skipped_by_line[6]["symbol"] == "BTC-USD"
    assert set(skipped_by_line[6]["missing_fields"]) == {"Trade Date", "Transaction Type", "Quantity", "Purchase Price"}

    assert 7 in skipped_by_line and skipped_by_line[7]["symbol"] == "NVDA"
    assert "Oversell" in skipped_by_line[7]["reason"]

    # Verify LAZRQ lot was closed cleanly with 0 open shares and 73.867 realized quantity
    rl = ledger.realized_lots()
    assert len(rl) == 1 and rl.iloc[0]["ticker"] == "LAZRQ"
    _assert_close(rl.iloc[0]["quantity"], 73.867, "LAZRQ Clamped Fractional Sell Qty")

    tx_df = ledger.transactions()
    lumi_tx = tx_df[tx_df["ticker"] == "LUMI.TA"].iloc[0]
    assert lumi_tx["currency"] == "ILS" and lumi_tx["date"] == "2024-02-15"
    print("[PASS] Case 6: Yahoo Finance Fault-Tolerant CSV Importer, Dust Clamping (<=1e-6) & Diagnostic Report")


def test_case_7_zero_price_split_folding_and_pre_split_basis_alignment(tmp_dir: str) -> None:
    """
    Case 7: Corporate Action Split Folding (`XLK`) & Heuristic Pass B Disabled (`NVDA`)
    Verifies:
      1. Zero-Price Split Row Folding (`XLK`):
         - `2024-03-31 BUY 12 @ 209.80` + `2025-12-02 BUY 12 @ 0.0` folds into `24.0` open shares
           at `$104.90` avg cost ($2,517.60 total cost preserved, 0 skipped rows, no $0 row emitted).
      2. Heuristic Pass B disabled (`NVDA`):
         - Without an explicit split row or `split_events` table, authentic `NVDA` rows
           (`4 @ $402.00`, `4 @ $450.00`, `5 @ $499.00`, `SELL 13 @ $521.00`) remain unmutated
           and preserve exact Section 88 tax and 3-Bucket cash invariance.
    """
    macro = _build_mock_macro_provider({
        "2023-08-10": (3.70, 100.0),
        "2023-10-12": (3.95, 100.5),
        "2023-11-20": (3.73, 101.0),
        "2024-01-11": (3.74, 101.2),
        "2024-03-31": (3.68, 101.8),
        "2025-12-02": (3.65, 104.0),
    })

    # Mock price provider returning split-adjusted NVDA prices (~$42-$54.73) and post-split XLK (~$105-$140)
    def _mock_split_adjusted_prices(tickers, start_date, end_date):
        s_ts = pd.Timestamp(start_date).normalize()
        e_ts = pd.Timestamp(end_date).normalize()
        grid = pd.date_range(s_ts, e_ts, freq="D")
        df = pd.DataFrame(index=grid, dtype="float64")
        if "NVDA" in tickers:
            nvda_s = pd.Series(45.0, index=grid, dtype="float64")
            for dt_s, px in [
                ("2023-08-10", 42.38),
                ("2023-10-12", 46.94),
                ("2023-11-20", 50.41),
                ("2024-01-11", 54.73),
            ]:
                ts = pd.Timestamp(dt_s)
                if ts in nvda_s.index:
                    nvda_s.loc[ts] = px
            df["NVDA"] = nvda_s
        if "XLK" in tickers:
            xlk_s = pd.Series(105.0, index=grid, dtype="float64")
            for dt_s, px in [("2024-03-31", 104.90), ("2025-12-02", 140.00)]:
                ts = pd.Timestamp(dt_s)
                if ts in xlk_s.index:
                    xlk_s.loc[ts] = px
            df["XLK"] = xlk_s
        return df, {t: "USD" for t in tickers}

    split_csv = "\n".join([
        "Symbol,Trade Date,Purchase Price,Quantity,Commission,Transaction Type",
        "XLK,20251202,0.0,12.0,0.0,BUY",
        "XLK,20240331,209.80,12.0,0.0,BUY",
        "NVDA,20240111,521.00,13.0,1.30,SELL",
        "NVDA,20231120,499.00,5.0,0.50,BUY",
        "NVDA,20231012,450.00,4.0,0.40,BUY",
        "NVDA,20230810,402.00,4.0,0.40,BUY",
    ])

    ledger = PortfolioLedger(
        path=os.path.join(tmp_dir, "split_case7.parquet"),
        macro_provider=macro,
        price_provider=_mock_split_adjusted_prices,
    )
    rep = ledger.import_csv(split_csv, replace=True, return_report=True)

    assert rep["status"] == "success", f"Expected clean import with folded split row, got {rep}"
    assert rep["skipped_count"] == 0, f"Expected 0 skipped rows, got {rep['skipped_rows']}"
    assert rep["imported_count"] == 5, f"Expected 5 transactions (1 folded XLK split + 4 NVDA), got {rep['imported_count']}"

    tx_df = ledger.transactions()
    xlk_rows = tx_df[tx_df["ticker"] == "XLK"]
    assert len(xlk_rows) == 1, f"Expected single folded XLK BUY lot, got {len(xlk_rows)}"
    _assert_close(float(xlk_rows.iloc[0]["quantity"]), 24.0, "XLK Folded Open Quantity (24.0)")
    _assert_close(float(xlk_rows.iloc[0]["price"]), 104.90, "XLK Folded Avg Cost ($104.90)")
    _assert_close(float(xlk_rows.iloc[0]["quantity"] * xlk_rows.iloc[0]["price"]), 12.0 * 209.80, "XLK Total Cost Invariance")

    nvda_rows = tx_df[tx_df["ticker"] == "NVDA"].sort_values("date")
    assert len(nvda_rows) == 4
    _assert_close(float(nvda_rows.iloc[0]["quantity"]), 4.0, "NVDA Lot 1 Unmutated Qty")
    _assert_close(float(nvda_rows.iloc[0]["price"]), 402.00, "NVDA Lot 1 Unmutated Price")
    _assert_close(float(nvda_rows.iloc[1]["quantity"]), 4.0, "NVDA Lot 2 Unmutated Qty")
    _assert_close(float(nvda_rows.iloc[1]["price"]), 450.00, "NVDA Lot 2 Unmutated Price")
    _assert_close(float(nvda_rows.iloc[2]["quantity"]), 5.0, "NVDA Lot 3 Unmutated Qty")
    _assert_close(float(nvda_rows.iloc[2]["price"]), 499.00, "NVDA Lot 3 Unmutated Price")
    _assert_close(float(nvda_rows.iloc[3]["quantity"]), 13.0, "NVDA SELL Unmutated Qty")
    _assert_close(float(nvda_rows.iloc[3]["price"]), 521.00, "NVDA SELL Unmutated Price")

    # Verify Israeli Section 88 tax and 3-Bucket cash invariance against unscaled reference
    ref_ledger = PortfolioLedger(path=os.path.join(tmp_dir, "ref_unscaled.parquet"), macro_provider=macro)
    ref_ledger.add_transaction("2023-08-10", "NVDA", "BUY", quantity=4.0, price=402.00, fee=0.40, currency="USD")
    ref_ledger.add_transaction("2023-10-12", "NVDA", "BUY", quantity=4.0, price=450.00, fee=0.40, currency="USD")
    ref_ledger.add_transaction("2023-11-20", "NVDA", "BUY", quantity=5.0, price=499.00, fee=0.50, currency="USD")
    ref_ledger.add_transaction("2024-01-11", "NVDA", "SELL", quantity=13.0, price=521.00, fee=1.30, currency="USD")
    ref_ledger.add_transaction("2024-03-31", "XLK", "BUY", quantity=12.0, price=209.80, fee=0.0, currency="USD")

    _assert_close(
        ledger.tax_summary(2024).iloc[0]["capital_gains_tax_ils"],
        ref_ledger.tax_summary(2024).iloc[0]["capital_gains_tax_ils"],
        "Section 88 Capital Gains Tax Invariance under 10:1 Split Alignment",
    )
    _assert_close(
        ledger.capital_buckets()["available_cash"]["USD"],
        ref_ledger.capital_buckets()["available_cash"]["USD"],
        "3-Bucket Available Cash Invariance",
    )
    _assert_close(
        ledger.capital_buckets()["total_invested_capital"]["USD"],
        ref_ledger.capital_buckets()["total_invested_capital"]["USD"],
        "3-Bucket Total Invested Capital Invariance",
    )
    print("[PASS] Case 7: Zero-Price Split Row Folding (XLK 24 sh @ $104.90) & Heuristic Pass B Disabled (NVDA)")


def test_case_8_tase_implicit_agorot_csv_normalization(tmp_dir: str) -> None:
    """
    Case 8: Implicit-Currency `.TA` Agorot-to-ILS Normalization on Yahoo Finance CSV Import
    Verifies:
      - Yahoo Finance `.TA` CSV without a `Currency` column auto-normalizes Agorot share prices
        by / 100.0 into ILS using offline local cache anchors and CSV cohort propagation.
      - Commissions (`fee`) remain unscaled in ILS (e.g. `5.0`, not `0.05`).
      - Cost basis, realized P&L, snapshot cost, and `available_cash["ILS"]` match normalized ILS.
      - Warnings and `normalized_agorot_rows` surface every auto-normalized row.
      - Explicit `Currency=ILS` rows are trusted without false-positive scaling; explicit `Currency=ILA`
        still divides by 100.0.
      - Zero external network calls.
    """
    macro = _build_mock_macro_provider({
        "2024-02-01": (3.70, 100.0),
        "2024-05-01": (3.70, 101.0),
        "2024-08-01": (3.70, 102.0),
    })

    def _mock_tase_prices(tickers, start_date, end_date):
        s_ts = pd.Timestamp(start_date).normalize()
        e_ts = pd.Timestamp(end_date).normalize()
        grid = pd.date_range(s_ts, e_ts, freq="D")
        df = pd.DataFrame(index=grid, dtype="float64")
        ref_map = {"PEAX.TA": 5.50, "KMDA.TA": 23.80, "HIPR.TA": 36.80}
        for t in tickers:
            if t in ref_map:
                df[t] = ref_map[t]
        return df, {t: "ILS" for t in tickers}

    yahoo_ta_csv = "\n".join([
        "Symbol,Trade Date,Purchase Price,Quantity,Commission,Transaction Type",
        "PEAX.TA,20240201,540.0,100,5.0,BUY",
        "PEAX.TA,20240501,600.0,40,5.0,SELL",
        "KMDA.TA,20240201,2350.0,50,5.0,BUY",
        "HIPR.TA,20240201,3650.0,20,5.0,BUY",
        "HIPR.TA,20240801,3800.0,20,5.0,SELL",
        "UNCA.TA,20240201,540.0,10,5.0,BUY",
    ])

    ledger = PortfolioLedger(
        path=os.path.join(tmp_dir, "tase_agorot.parquet"),
        macro_provider=macro,
        price_provider=_mock_tase_prices,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = ledger.import_csv(yahoo_ta_csv, replace=True, return_report=True)

    assert report["status"] == "success" and report["imported_count"] == 6 and report["skipped_count"] == 0
    assert len(report["normalized_agorot_rows"]) == 6, f"Expected 6 normalized rows, got {report}"
    assert len(report["warnings"]) == 6, f"Expected 6 warnings, got {report}"
    assert any("Auto-normalized implicit Agorot price" in str(w.message) for w in caught)

    methods_by_sym = {r["symbol"]: r["method"] for r in report["normalized_agorot_rows"]}
    assert methods_by_sym["PEAX.TA"] == "local_cache"
    assert methods_by_sym["KMDA.TA"] == "local_cache"
    assert methods_by_sym["HIPR.TA"] == "local_cache"
    assert methods_by_sym["UNCA.TA"] == "csv_cohort"

    tx_df = ledger.transactions()
    assert (tx_df["currency"] == "ILS").all()
    assert (tx_df["fee"] == 5.0).all(), "Commissions must NOT be scaled by 1/100"

    peax_buy = tx_df[(tx_df["ticker"] == "PEAX.TA") & (tx_df["tx_type"] == "BUY")].iloc[0]
    peax_sell = tx_df[(tx_df["ticker"] == "PEAX.TA") & (tx_df["tx_type"] == "SELL")].iloc[0]
    kmda_buy = tx_df[(tx_df["ticker"] == "KMDA.TA") & (tx_df["tx_type"] == "BUY")].iloc[0]
    hipr_buy = tx_df[(tx_df["ticker"] == "HIPR.TA") & (tx_df["tx_type"] == "BUY")].iloc[0]
    hipr_sell = tx_df[(tx_df["ticker"] == "HIPR.TA") & (tx_df["tx_type"] == "SELL")].iloc[0]
    unca_buy = tx_df[(tx_df["ticker"] == "UNCA.TA") & (tx_df["tx_type"] == "BUY")].iloc[0]
    _assert_close(float(peax_buy["price"]), 5.40, "PEAX.TA BUY normalized price")
    _assert_close(float(peax_sell["price"]), 6.00, "PEAX.TA SELL normalized price")
    _assert_close(float(kmda_buy["price"]), 23.50, "KMDA.TA BUY normalized price")
    _assert_close(float(hipr_buy["price"]), 36.50, "HIPR.TA BUY normalized price")
    _assert_close(float(hipr_sell["price"]), 38.00, "HIPR.TA SELL normalized price")
    _assert_close(float(unca_buy["price"]), 5.40, "UNCA.TA BUY cohort-normalized price")

    # Verify realized P&L in normalized ILS
    # PEAX.TA: 40 sh bought @ 5.40 + 40/100 * 5.0 fee = 218.00 ILS; sold @ 6.00 - 5.0 fee = 235.00 ILS -> nominal +17.00 ILS
    #   CPI ratio = 101/100 = 1.01 -> AdjustedCost = 220.18 ILS -> real gain = 14.82 ILS
    # HIPR.TA: 20 sh bought @ 36.50 + 5.0 fee = 735.00 ILS; sold @ 38.00 - 5.0 fee = 755.00 ILS -> nominal +20.00 ILS
    #   CPI ratio = 102/100 = 1.02 -> AdjustedCost = 749.70 ILS -> real gain = 5.30 ILS
    rl = ledger.realized_lots()
    assert len(rl) == 2
    r_peax = rl[rl["ticker"] == "PEAX.TA"].iloc[0]
    r_hipr = rl[rl["ticker"] == "HIPR.TA"].iloc[0]
    _assert_close(float(r_peax["original_cost_ils"]), 218.00, "PEAX.TA Realized OriginalCost ILS")
    _assert_close(float(r_peax["proceeds_ils"]), 235.00, "PEAX.TA Realized Proceeds ILS")
    _assert_close(float(r_peax["nominal_gain_ils"]), 17.00, "PEAX.TA Realized Nominal Gain ILS")
    _assert_close(float(r_peax["real_gain_ils"]), 14.82, "PEAX.TA Realized Real Gain ILS")
    _assert_close(float(r_hipr["original_cost_ils"]), 735.00, "HIPR.TA Realized OriginalCost ILS")
    _assert_close(float(r_hipr["proceeds_ils"]), 755.00, "HIPR.TA Realized Proceeds ILS")
    _assert_close(float(r_hipr["nominal_gain_ils"]), 20.00, "HIPR.TA Realized Nominal Gain ILS")
    _assert_close(float(r_hipr["real_gain_ils"]), 5.30, "HIPR.TA Realized Real Gain ILS")

    # Verify available cash in normalized ILS:
    # 2024-05-01 PEAX sell adds 235.00 ILS; 2024-08-01 HIPR sell adds 755.00 ILS -> 990.00 ILS
    # (No earlier BUY was funded from cash, so all BUYs drew external capital.)
    _assert_close(ledger.capital_buckets()["available_cash"]["ILS"], 990.00, "Available Cash ILS (normalized)")

    # Verify snapshot open cost basis in normalized ILS:
    # PEAX remaining 60 sh: 60*5.40 + 3.0 = 327.00
    # KMDA open 50 sh: 50*23.50 + 5.0 = 1180.00
    # UNCA open 10 sh: 10*5.40 + 5.0 = 59.00  -> total = 1566.00 ILS
    snap = ledger.snapshot(as_of="2024-08-01", market_prices={"PEAX.TA": 6.00, "KMDA.TA": 24.00, "UNCA.TA": 5.40})
    _assert_close(snap["totals"]["cost_ils"], 1566.00, "Snapshot Open Cost Basis ILS (normalized)")

    # Verify explicit currency semantics are preserved:
    # Currency=ILS is trusted as ILS (no auto-scaling); Currency=ILA divides by 100.0
    explicit_csv = "\n".join([
        "Symbol,Trade Date,Purchase Price,Quantity,Commission,Currency,Transaction Type",
        "NICE.TA,20240201,600.0,10,5.0,ILS,BUY",
        "PEAX.TA,20240201,540.0,10,5.0,ILA,BUY",
    ])
    exp_ledger = PortfolioLedger(
        path=os.path.join(tmp_dir, "tase_explicit.parquet"),
        macro_provider=macro,
        price_provider=_mock_tase_prices,
    )
    exp_report = exp_ledger.import_csv(explicit_csv, replace=True, return_report=True)
    assert exp_report["status"] == "success" and exp_report["imported_count"] == 2
    assert len(exp_report["normalized_agorot_rows"]) == 0
    assert len(exp_report["warnings"]) == 0
    exp_tx = exp_ledger.transactions()
    _assert_close(float(exp_tx[exp_tx["ticker"] == "NICE.TA"].iloc[0]["price"]), 600.0, "Explicit ILS preserved")
    _assert_close(float(exp_tx[exp_tx["ticker"] == "PEAX.TA"].iloc[0]["price"]), 5.40, "Explicit ILA divided by 100")
    assert (exp_tx["fee"] == 5.0).all()

    print("[PASS] Case 8: Implicit-Currency .TA Agorot Normalization, Unscaled Fees, Warnings & Explicit Currency Preservation")


def test_case_9_fractional_dust_clamping_and_split_alignment(tmp_dir: str) -> None:
    """
    Case 9: Fractional Rounding Dust Clamping (`LAZRQ`) & Price-Verified Split Alignment (`NVDA` vs `SCHG`)
    Verifies:
      - `LAZRQ` BUY 73.867, SELL 73.870 (+0.003 sh = 0.004% <= 0.1% and <= 0.01 sh) clamps cleanly
        to 0.0 open shares with an informational warning in both `import_csv` and `add_transaction`.
      - Genuine oversells (`BUY 10`, `SELL 10.05`; `BUY 1`, `SELL 1.005`; `BUY 1000`, `SELL 1000.5`)
        are strictly rejected.
      - Pre-split `NVDA` (`4 @ $402`, `4 @ $450`, `5 @ $499`, `SELL 13 @ $521`) with authoritative
        `2024-06-10` 10:1 split aligns to `40 @ $40.20`, `40 @ $45.00`, `50 @ $49.90`, `SELL 130 @ $52.10`
        while preserving cost basis, realized P&L, Israeli Section 88 tax, and 3-Bucket cash invariance.
      - Already split-adjusted `SCHG` (`BUY 40 @ $25.00` against `$25.00` split-adjusted price) is NOT
        double-adjusted.
    """
    import price_resolver

    macro = _build_mock_macro_provider({
        "2023-08-10": (3.70, 100.0),
        "2023-10-12": (3.95, 100.5),
        "2023-11-20": (3.73, 101.0),
        "2024-01-11": (3.74, 101.2),
        "2024-05-01": (3.72, 102.0),
    })

    # 1. Fractional dust clamp via import_csv (LAZRQ: 73.867 -> SELL 73.870)
    dust_csv = "\n".join([
        "Symbol,Trade Date,Purchase Price,Quantity,Commission,Transaction Type",
        "LAZRQ,20230810,2.50,73.867,1.0,BUY",
        "LAZRQ,20240111,1.10,73.870,1.0,SELL",
    ])
    led_dust = PortfolioLedger(path=os.path.join(tmp_dir, "case9_dust.parquet"), macro_provider=macro)
    with warnings.catch_warnings(record=True) as caught_csv:
        warnings.simplefilter("always")
        rep = led_dust.import_csv(dust_csv, replace=True, return_report=True)
    assert rep["status"] == "success" and rep["imported_count"] == 2 and rep["skipped_count"] == 0, rep
    assert any("Clamped SELL quantity" in w and "LAZRQ" in w for w in rep["warnings"]), rep["warnings"]
    assert any("Clamped SELL quantity" in str(w.message) for w in caught_csv)
    snap_dust = led_dust.snapshot(as_of="2024-01-15")
    assert snap_dust["positions"].empty, "LAZRQ position should close cleanly to 0.0 open shares"
    _assert_close(float(led_dust.realized_lots().iloc[0]["quantity"]), 73.867, "LAZRQ clamped realized qty")

    # Also verify direct add_transaction clamps dust and rejects genuine oversells
    led_direct = PortfolioLedger(path=os.path.join(tmp_dir, "case9_direct.parquet"), macro_provider=macro)
    led_direct.add_transaction("2023-08-10", "LAZRQ", "BUY", quantity=73.867, price=2.50, fee=1.0, currency="USD")
    with warnings.catch_warnings(record=True) as caught_direct:
        warnings.simplefilter("always")
        led_direct.add_transaction("2024-01-11", "LAZRQ", "SELL", quantity=73.870, price=1.10, fee=1.0, currency="USD")
    assert any("Clamped LAZRQ SELL" in str(w.message) for w in caught_direct)
    assert led_direct.snapshot(as_of="2024-01-15")["positions"].empty

    for bad_label, b_qty, s_qty in (
        ("relative+abs exceed (10 vs 10.05)", 10.0, 10.05),
        ("relative exceed (1 vs 1.005)", 1.0, 1.005),
        ("abs exceed (1000 vs 1000.5)", 1000.0, 1000.5),
    ):
        led_bad = PortfolioLedger(path=os.path.join(tmp_dir, f"case9_bad_{int(b_qty)}.parquet"), macro_provider=macro)
        led_bad.add_transaction("2023-08-10", "AAPL", "BUY", quantity=b_qty, price=100.0, fee=0.0, currency="USD")
        try:
            led_bad.add_transaction("2024-01-11", "AAPL", "SELL", quantity=s_qty, price=110.0, fee=0.0, currency="USD")
            raise AssertionError(f"Expected ValueError for genuine oversell: {bad_label}")
        except ValueError:
            pass

    # 2. Authoritative price-verified split alignment (NVDA 10:1 aligned; SCHG 4:1 NOT double-adjusted)
    price_resolver.record_splits({
        "NVDA": [("2024-06-10", 10.0)],
        "SCHG": [("2024-10-10", 4.0)],
    })

    def _mock_split_px(tickers, start_date, end_date):
        grid = pd.date_range(pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize(), freq="D")
        df = pd.DataFrame(index=grid, dtype="float64")
        if "NVDA" in tickers:
            nv = pd.Series(45.0, index=grid, dtype="float64")
            for dt_s, px in [("2023-08-10", 42.38), ("2023-10-12", 46.94), ("2023-11-20", 50.41), ("2024-01-11", 54.73)]:
                ts = pd.Timestamp(dt_s)
                if ts in nv.index:
                    nv.loc[ts] = px
            df["NVDA"] = nv
        if "SCHG" in tickers:
            df["SCHG"] = 25.00
        return df, {t: "USD" for t in tickers}

    sp_csv = "\n".join([
        "Symbol,Trade Date,Purchase Price,Quantity,Commission,Transaction Type",
        "NVDA,20230810,402.00,4.0,0.40,BUY",
        "NVDA,20231012,450.00,4.0,0.40,BUY",
        "NVDA,20231120,499.00,5.0,0.50,BUY",
        "NVDA,20240111,521.00,13.0,1.30,SELL",
        "SCHG,20240501,25.00,40.0,0.00,BUY",
    ])
    led_sp = PortfolioLedger(
        path=os.path.join(tmp_dir, "case9_sp.parquet"),
        macro_provider=macro,
        price_provider=_mock_split_px,
    )
    sp_rep = led_sp.import_csv(sp_csv, replace=True, return_report=True)
    assert sp_rep["status"] == "success" and sp_rep["imported_count"] == 5

    tx_sp = led_sp.transactions()
    nvda_tx = tx_sp[tx_sp["ticker"] == "NVDA"].sort_values("date")
    _assert_close(float(nvda_tx.iloc[0]["quantity"]), 40.0, "NVDA Lot 1 aligned qty")
    _assert_close(float(nvda_tx.iloc[0]["price"]), 40.20, "NVDA Lot 1 aligned price")
    _assert_close(float(nvda_tx.iloc[3]["quantity"]), 130.0, "NVDA SELL aligned qty")
    _assert_close(float(nvda_tx.iloc[3]["price"]), 52.10, "NVDA SELL aligned price")

    schg_tx = tx_sp[tx_sp["ticker"] == "SCHG"].iloc[0]
    _assert_close(float(schg_tx["quantity"]), 40.0, "SCHG already-adjusted qty untouched")
    _assert_close(float(schg_tx["price"]), 25.00, "SCHG already-adjusted price untouched")

    # Compare against unscaled reference for exact tax & 3-bucket cash invariance
    led_ref = PortfolioLedger(path=os.path.join(tmp_dir, "case9_ref.parquet"), macro_provider=macro)
    led_ref.add_transaction("2023-08-10", "NVDA", "BUY", quantity=4.0, price=402.00, fee=0.40, currency="USD")
    led_ref.add_transaction("2023-10-12", "NVDA", "BUY", quantity=4.0, price=450.00, fee=0.40, currency="USD")
    led_ref.add_transaction("2023-11-20", "NVDA", "BUY", quantity=5.0, price=499.00, fee=0.50, currency="USD")
    led_ref.add_transaction("2024-01-11", "NVDA", "SELL", quantity=13.0, price=521.00, fee=1.30, currency="USD")
    led_ref.add_transaction("2024-05-01", "SCHG", "BUY", quantity=40.0, price=25.00, fee=0.00, currency="USD")

    _assert_close(
        float(led_sp.tax_summary(2024).iloc[0]["capital_gains_tax_ils"]),
        float(led_ref.tax_summary(2024).iloc[0]["capital_gains_tax_ils"]),
        "Case 9 Section 88 Tax Invariance",
    )
    _assert_close(
        float(led_sp.realized_lots()["original_cost_ils"].sum()),
        float(led_ref.realized_lots()["original_cost_ils"].sum()),
        "Case 9 Cost Basis Invariance",
    )
    _assert_close(
        float(led_sp.realized_lots()["proceeds_ils"].sum()),
        float(led_ref.realized_lots()["proceeds_ils"].sum()),
        "Case 9 Proceeds Invariance",
    )
    _assert_close(
        led_sp.capital_buckets()["available_cash"]["USD"],
        led_ref.capital_buckets()["available_cash"]["USD"],
        "Case 9 Available Cash Invariance",
    )
    _assert_close(
        led_sp.capital_buckets()["total_invested_capital"]["USD"],
        led_ref.capital_buckets()["total_invested_capital"]["USD"],
        "Case 9 Total Invested Capital Invariance",
    )
    print("[PASS] Case 9: Fractional Dust Clamping (LAZRQ), Oversell Rejection, & Authoritative Split Alignment (NVDA/SCHG)")


def run_all_tests() -> None:
    print("=== AlphaQuant Phase 2: Portfolio Ledger & Israeli Tax Verification Suite ===")
    with HermeticTestHarness(copy_price_cache=True, copy_macro_cache=True) as harness:
        tmp_dir = harness.tmp_dir
        for test_fn in (
            test_case_1_usd_gain_plus_usd_appreciation,
            test_case_2_usd_gain_plus_usd_depreciation,
            test_case_3_usd_loss_plus_sharp_usd_appreciation,
            test_case_4_ytd_tax_shield_and_carry_forward,
            test_fifo_partial_lots_tase_cpi_dividends_and_snapshot,
            test_case_6_yahoo_finance_fault_tolerant_csv_importer,
            test_case_7_zero_price_split_folding_and_pre_split_basis_alignment,
            test_case_8_tase_implicit_agorot_csv_normalization,
            test_case_9_fractional_dust_clamping_and_split_alignment,
        ):
            reset_all_caches(include_screener=False)
            test_fn(tmp_dir)
        harness.assert_no_network()
    print("-----------------------------------------------------------------------------")
    print("[SUCCESS] All Phase 2 Portfolio Ledger & Israeli Tax assertions passed!")


if __name__ == "__main__":
    run_all_tests()
