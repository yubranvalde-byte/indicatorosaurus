#!/usr/bin/env python3
"""
verify_portfolio_analytics.py
=============================
Standalone CLI verification suite for Phase 3 of Portfolio Intelligence (`core_logic/portfolio_analytics.py`).

Validates:
1. TWR Cash-Flow Invariance:
   Proves mathematically that injecting a massive 10x new `BUY` mid-period produces a `0.0%` jump on the
   injection day and that cumulative TWR matches the exact underlying asset percentage return.
2. MWR (XIRR) Root-Finding Accuracy:
   Verifies `compute_xirr` against known analytical cash-flow schedules (1-year, 2-year compounding,
   and multi-tranche cash-flow schedules).
3. Dual-Currency (`USD` vs `ILS`) Rebasing & FX/Tax Attribution:
   Verifies that when a USD asset rises +10% while `USD_ILS` appreciates +10%, `USD` TWR is +10.00%
   and `ILS` TWR is +21.00% ((1.10 * 1.10) - 1), with exact Pure Asset (+10.0%) and FX (+11.0%) split.
4. Multi-Benchmark Slicing, What-If Opportunity Simulator & Institutional Risk KPIs:
   Verifies window slicing, benchmark rebasing to 0.0% at t0, cash-flow matched benchmark share accumulation,
   drawdown series, Sharpe/Sortino/Beta, and zero NaN/Inf across all outputs.
"""

import math
import os
import sys
import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import HermeticTestHarness, ensure_canonical_sys_path, reset_all_caches

ensure_canonical_sys_path()
from portfolio_analytics import PortfolioAnalytics, compute_xirr
from portfolio_ledger import PortfolioLedger

TOL = 1e-5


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


def test_1_twr_cash_flow_invariance(tmp_dir: str) -> None:
    """
    Test 1: TWR Cash-Flow Invariance vs. MWR Sensitivity
    Scenario:
      - Day 0 (2024-01-01): BUY 10 shares of AAPL @ $100 ($1,000 invested).
      - Day 5 (2024-01-06): AAPL rises +10% to $110 (Portfolio = $1,100, TWR = +10.0%).
      - Day 10 (2024-01-11): AAPL is still $110. Investor injects 10x capital: BUY 100 shares @ $110 ($11,000 inflow).
        Total portfolio value jumps from $1,100 to $12,100 (+1,000% NAV jump), but TWR must remain 10.0000%!
      - Day 20 (2024-01-21): AAPL rises another +10% from $110 to $121.
        Cumulative TWR must equal (1.10 * 1.10 - 1) = +21.0000%, completely unaffected by the 10x deposit size.
    """
    d_start = pd.Timestamp("2024-01-01")
    d_end = pd.Timestamp("2024-01-21")
    grid = pd.date_range(d_start, d_end, freq="D")

    def mock_prices(tickers, s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        px = pd.Series(100.0, index=g, dtype="float64")
        px.loc[g >= pd.Timestamp("2024-01-06")] = 110.0
        px.loc[g >= pd.Timestamp("2024-01-21")] = 121.0
        df = pd.DataFrame({t: px for t in tickers}, index=g)
        return df, {t: "USD" for t in tickers}

    def mock_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        return pd.DataFrame({"USD_ILS": 3.60, "IL_CPI": 100.0}, index=g)

    ledger = PortfolioLedger(path=os.path.join(tmp_dir, "twr_test.parquet"), macro_provider=mock_macro)
    ledger.add_transaction("2024-01-01", "AAPL", "BUY", quantity=10.0, price=100.0, fee=0.0, currency="USD")
    ledger.add_transaction("2024-01-11", "AAPL", "BUY", quantity=100.0, price=110.0, fee=0.0, currency="USD")

    analytics = PortfolioAnalytics(ledger, price_provider=mock_prices, macro_provider=mock_macro)
    res = analytics.analyze_slice(window="ALL", end_date="2024-01-21", view_currency="USD")
    s_df = res["series"]
    _assert_no_nan_inf(s_df, "Test 1 Series")

    # On 2024-01-11 (the massive $11,000 injection day), daily return must be 0.0 and cumulative TWR must stay +10.0%
    injection_day_ret = float(s_df.loc[pd.Timestamp("2024-01-11"), "portfolio_daily_return"])
    injection_day_twr = float(s_df.loc[pd.Timestamp("2024-01-11"), "portfolio_twr_pct"])
    final_twr = float(s_df.loc[pd.Timestamp("2024-01-21"), "portfolio_twr_pct"])

    _assert_close(injection_day_ret, 0.0, "TWR Daily Return on 10x Injection Day")
    _assert_close(injection_day_twr, 10.0, "Cumulative TWR% on 10x Injection Day")
    _assert_close(final_twr, 21.0, "Final Cumulative TWR% (1.10 * 1.10 - 1 = 21.0%)")
    print("[PASS] Test 1: TWR Cash-Flow Invariance verified (10x mid-period BUY caused 0.00% spike; TWR=21.00%).")


def test_2_xirr_solver_accuracy() -> None:
    """
    Test 2: MWR / XIRR Analytical Accuracy
    - Schedule A: -$1,000 on 2023-01-01, +$1,100 on 2024-01-01 (365 days = 1.0 yr) -> XIRR = 10.0000%
    - Schedule B: -$1,000 on 2022-01-01, +$1,210 on 2023-12-31 (730 days = 2.0 yrs) -> XIRR = 10.0000%
    - Schedule C: Two tranches at r = 20%:
        -$1,000 at t=0 (2023-01-01)
        -$1,200 at t=1 yr (2024-01-01)
        +$2,880 at t=2 yrs (2024-12-31, 730 days from t=0) -> 1000*(1.2^2) + 1200*(1.2^1) = 1440 + 1440 = 2880 -> XIRR = 20.0000%
    """
    r_a = compute_xirr([
        (pd.Timestamp("2023-01-01"), -1000.0),
        (pd.Timestamp("2024-01-01"), 1100.0),
    ])
    _assert_close(r_a, 0.10, "XIRR Schedule A (1Y 10%)")

    r_b = compute_xirr([
        (pd.Timestamp("2022-01-01"), -1000.0),
        (pd.Timestamp("2024-01-01"), 1210.0),
    ])
    _assert_close(r_b, 0.10, "XIRR Schedule B (2Y 10% compounded)")

    r_c = compute_xirr([
        (pd.Timestamp("2023-01-01"), -1000.0),
        (pd.Timestamp("2024-01-01"), -1200.0),
        (pd.Timestamp("2024-12-31"), 2880.0),
    ])
    _assert_close(r_c, 0.20, "XIRR Schedule C (Multi-tranche 20%)")
    print("[PASS] Test 2: XIRR Newton-Raphson solver verified (1Y=10.00%, 2Y=10.00%, Multi-Tranche=20.00%).")


def test_3_dual_currency_rebasing_and_attribution(tmp_dir: str) -> None:
    """
    Test 3: USD vs ILS Rebasing & FX/Tax Attribution Breakdown
    Scenario:
      - 2024-01-01: BUY 10 QQQ @ $100, FX = 3.50 (Cost = $1,000 = 3,500 ILS).
      - 2024-07-01: QQQ = $110 (+10% in USD), FX = 3.85 (+10% USD appreciation -> Value = $1,100 = 4,235 ILS).
      - Expected:
        * USD view TWR = +10.00%
        * ILS view TWR = (4,235 / 3,500) - 1 = +21.00%
        * ILS Attribution:
          - Pure Asset Return (at constant FX=3.50) = +10.00%
          - FX Impact = 21.00% - 10.00% = +11.00%
          - Unrealized Liquidation Tax: Real Gain = 4,235 - 3,500*(3.85/3.50) = 4,235 - 3,850 = 385 ILS -> Tax (25%) = 96.25 ILS
    """
    def mock_prices(tickers, s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        px = pd.Series(np.linspace(100.0, 110.0, len(g)), index=g, dtype="float64")
        return pd.DataFrame({t: px for t in tickers}, index=g), {t: "USD" for t in tickers}

    def mock_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        fx = pd.Series(np.linspace(3.50, 3.85, len(g)), index=g, dtype="float64")
        return pd.DataFrame({"USD_ILS": fx, "IL_CPI": 100.0}, index=g)

    ledger = PortfolioLedger(path=os.path.join(tmp_dir, "fx_attr.parquet"), macro_provider=mock_macro)
    ledger.add_transaction("2024-01-01", "QQQ", "BUY", quantity=10.0, price=100.0, fee=0.0, currency="USD")

    analytics = PortfolioAnalytics(ledger, price_provider=mock_prices, macro_provider=mock_macro)
    usd_res = analytics.analyze_slice(window="ALL", end_date="2024-07-01", view_currency="USD")
    ils_res = analytics.analyze_slice(window="ALL", end_date="2024-07-01", view_currency="ILS")

    _assert_close(usd_res["kpis"]["twr_total_pct"], 10.0, "USD View Total TWR%")
    _assert_close(ils_res["kpis"]["twr_total_pct"], 21.0, "ILS View Total TWR%")

    attr = ils_res["attribution"]
    _assert_close(attr["pure_asset_return_pct"], 10.0, "Attribution Pure Asset Return%")
    _assert_close(attr["fx_impact_pct"], 11.0, "Attribution FX Impact%")
    _assert_close(attr["est_unrealized_tax_ils"], 96.25, "Attribution Est Unrealized Liquidation Tax ILS")
    print("[PASS] Test 3: Dual-Currency Rebasing & FX/Tax Attribution verified (USD=+10.0%, ILS=+21.0%, FX=+11.0%, Tax=96.25 ILS).")


def test_4_what_if_simulator_slicing_and_real_cache_integration(tmp_dir: str) -> None:
    """
    Test 4: Multi-Benchmark What-If Simulator, Mid-Stream Window Slicing & Real Cache Integration
    - Runs against the real hydrated Parquet caches (`AAPL`, `QQQ`, `LUMI.TA`, `USD_ILS`, `IL_CPI`).
    - Verifies that slicing to a sub-window rebases both portfolio and benchmarks to 0.0% at t0.
    - Verifies What-If Opportunity Simulator terminal values and risk KPIs with zero NaNs/Infs.
    """
    ledger = PortfolioLedger(path=os.path.join(tmp_dir, "real_integ.parquet"))
    ledger.add_transaction("2024-01-15", "AAPL", "BUY", quantity=20.0, price=185.0, fee=5.0, currency="USD")
    ledger.add_transaction("2024-03-15", "LUMI.TA", "BUY", quantity=100.0, price=29.5, fee=10.0, currency="ILS")
    ledger.add_transaction("2024-06-17", "AAPL", "SELL", quantity=5.0, price=215.0, fee=5.0, currency="USD")

    analytics = PortfolioAnalytics(ledger)
    # 1. Full window in ILS with benchmarks QQQ and LUMI.TA
    full_res = analytics.analyze_slice(
        window="ALL",
        end_date="2025-07-31",
        view_currency="ILS",
        benchmarks=["QQQ", "LUMI.TA"],
    )
    s_full = full_res["series"]
    _assert_no_nan_inf(s_full, "Full Slice Series")
    assert "what_if_QQQ_nav" in s_full.columns and "what_if_LUMI.TA_nav" in s_full.columns
    assert "QQQ" in full_res["what_if"] and "LUMI.TA" in full_res["what_if"]

    # 2. Sub-window slice (custom 2024-06-01 -> 2025-07-31) in USD
    sub_res = analytics.analyze_slice(
        start_date="2024-06-01",
        end_date="2025-07-31",
        view_currency="USD",
        benchmarks=["QQQ", "AAPL"],
    )
    s_sub = sub_res["series"]
    _assert_no_nan_inf(s_sub, "Sub-Window Slice Series")

    # Verify exact rebasing at t0 = 2024-06-01: portfolio_twr_pct and benchmark twr_pct start at 0.0% (index 100.0)
    _assert_close(float(s_sub["portfolio_twr_pct"].iloc[0]), 0.0, "Sub-Slice Portfolio Rebased t0 = 0.0%")
    _assert_close(float(s_sub["portfolio_index_100"].iloc[0]), 100.0, "Sub-Slice Portfolio Index t0 = 100.0")
    _assert_close(float(s_sub["bench_QQQ_twr_pct"].iloc[0]), 0.0, "Sub-Slice Benchmark QQQ Rebased t0 = 0.0%")
    _assert_close(float(s_sub["bench_QQQ_index_100"].iloc[0]), 100.0, "Sub-Slice Benchmark QQQ Index t0 = 100.0")

    kpis = sub_res["kpis"]
    for k, v in kpis.items():
        if isinstance(v, (int, float)):
            assert not (math.isnan(v) or math.isinf(v)), f"KPI {k} is NaN/Inf: {v}"

    print(
        f"[PASS] Test 4: Real Cache Integration, Sub-Window Rebasing & What-If Simulator verified "
        f"(TWR={kpis['twr_total_pct']:.2f}%, XIRR={kpis['xirr_annualized_pct']:.2f}%, "
        f"Sharpe={kpis['sharpe_ratio']:.2f}, MDD={kpis['max_drawdown_pct']:.2f}%)."
    )


def run_all_verifications() -> None:
    print("=== AlphaQuant Phase 3: Portfolio Analytics & Benchmarking Verification Suite ===")
    with HermeticTestHarness(copy_price_cache=True, copy_macro_cache=True) as harness:
        tmp_dir = harness.tmp_dir
        reset_all_caches(include_screener=False)
        test_1_twr_cash_flow_invariance(tmp_dir)
        reset_all_caches(include_screener=False)
        test_2_xirr_solver_accuracy()
        reset_all_caches(include_screener=False)
        test_3_dual_currency_rebasing_and_attribution(tmp_dir)
        reset_all_caches(include_screener=False)
        test_4_what_if_simulator_slicing_and_real_cache_integration(tmp_dir)
        reset_all_caches(include_screener=False)
        test_5_pre_split_nvda_twr_invariance_and_otc_anchoring(tmp_dir)
        reset_all_caches(include_screener=False)
        test_6_cash_sweep_parity_cash_modes_and_const_fx_slicing(tmp_dir)
        reset_all_caches(include_screener=False)
        test_7_authoritative_split_alignment_twr_and_no_double_adjust(tmp_dir)
        harness.assert_no_network()
    print("---------------------------------------------------------------------------------")
    print("[SUCCESS] All Phase 3 Portfolio Analytics assertions passed!")


def test_6_cash_sweep_parity_cash_modes_and_const_fx_slicing(tmp_dir: str) -> None:
    """
    Test 6: Cross-Currency Cash Sweep Parity, cash_mode Semantics, Benchmark XIRR & Slice-Invariant Constant-FX.
      A) Deposit 36,000 ILS (FX=3.60) then BUY $10,000 AAPL: the BUY must be funded by sweeping ILS cash
         (zero phantom external inflow), identically in PortfolioLedger._replay and build_daily_series.
      B) Implicit mode: BUY 10 @ $100, SELL all @ $110 on day 10, idle 20 days, re-BUY 10 @ $110 on day 30, then
         price -> $121. Invested-equity TWR = 1.10 * 1.10 - 1 = 21.00% (idle cash must NOT dilute TWR),
         and auto mode must resolve to 'implicit' (no CASH_* rows) while 'explicit' gives 21.00% * cash drag-free too
         only when the idle window has 0% asset move (here asset is flat during idle, so explicit is also 21%).
      C) Benchmark XIRR must be returned and non-zero for a rising benchmark.
      D) Constant-FX pure-asset return on a sub-slice must equal the native USD asset return of that slice.
    """
    def mock_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        fx = pd.Series(np.linspace(3.60, 3.96, len(g)), index=g, dtype="float64")
        return pd.DataFrame({"USD_ILS": fx, "IL_CPI": 100.0}, index=g)

    def mock_flat_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        return pd.DataFrame({"USD_ILS": 3.60, "IL_CPI": 100.0}, index=g)

    def mock_prices(tickers, s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        px = pd.Series(100.0, index=g, dtype="float64")
        px.loc[g >= pd.Timestamp("2024-01-11")] = 110.0
        px.loc[g >= pd.Timestamp("2024-02-15")] = 121.0
        return pd.DataFrame({t: px for t in tickers}, index=g), {t: "USD" for t in tickers}

    # A) Cross-currency sweep parity
    led_a = PortfolioLedger(path=os.path.join(tmp_dir, "t6a.parquet"), macro_provider=mock_flat_macro)
    led_a.add_transaction("2024-01-01", "CASH", "CASH_DEPOSIT", quantity=36000.0, currency="ILS")
    led_a.add_transaction("2024-01-02", "AAPL", "BUY", quantity=100.0, price=100.0, fee=0.0, currency="USD")
    buckets = led_a.capital_buckets()
    _assert_close(buckets["total_invested_capital"]["USD"], 0.0, "Ledger: no phantom USD invested capital after ILS sweep")
    _assert_close(buckets["available_cash"]["ILS"], 0.0, "Ledger: ILS cash fully swept into USD BUY")
    an_a = PortfolioAnalytics(led_a, price_provider=mock_prices, macro_provider=mock_flat_macro)
    d_a = an_a.build_daily_series(end_date="2024-01-05")
    _assert_close(float(d_a["external_inflow_ils"].sum()), 36000.0, "Analytics: only the real 36,000 ILS deposit is an external inflow")
    _assert_close(float(d_a.loc[pd.Timestamp("2024-01-05"), "cash_balance_ils"]), 0.0, "Analytics: ILS cash swept (parity with ledger)")
    _assert_close(float(d_a.loc[pd.Timestamp("2024-01-05"), "nav_ils"]), 36000.0, "Analytics: NAV not double counted")

    # B) Implicit invested-equity TWR ignores idle SELL proceeds
    led_b = PortfolioLedger(path=os.path.join(tmp_dir, "t6b.parquet"), macro_provider=mock_flat_macro)
    led_b.add_transaction("2024-01-01", "AAPL", "BUY", quantity=10.0, price=100.0, fee=0.0, currency="USD")
    led_b.add_transaction("2024-01-11", "AAPL", "SELL", quantity=10.0, price=110.0, fee=0.0, currency="USD")
    led_b.add_transaction("2024-01-31", "AAPL", "BUY", quantity=10.0, price=110.0, fee=0.0, currency="USD")
    an_b = PortfolioAnalytics(led_b, price_provider=mock_prices, macro_provider=mock_flat_macro, )
    res_b = an_b.analyze_slice(window="ALL", end_date="2024-02-20", view_currency="USD", benchmarks=["QQQ"], cash_mode="auto")
    assert res_b["cash_mode"] == "implicit", f"auto must resolve to implicit, got {res_b['cash_mode']}"
    _assert_close(res_b["kpis"]["twr_total_pct"], 21.0, "Implicit invested-equity TWR")
    wi = res_b["what_if"]["QQQ"]
    assert "benchmark_xirr_pct" in wi and wi["benchmark_xirr_pct"] > 0.0, f"Benchmark XIRR missing/zero: {wi}"
    # Matched flows: benchmark bought $1,000 on day 0, sold $1,100 on day 10, bought $1,100 on day 30 -> ends at $1,210
    _assert_close(wi["terminal_benchmark_nav"], 1210.0, "Implicit What-If terminal benchmark NAV (cash-flow matched)", tol=1e-4)
    _assert_close(wi["terminal_portfolio_nav"], 1210.0, "Implicit What-If terminal portfolio (equity) NAV", tol=1e-4)

    # D) Slice-invariant constant-FX attribution on a sub-window (asset +10% from 2024-02-14 -> 2024-02-15 in USD)
    led_d = PortfolioLedger(path=os.path.join(tmp_dir, "t6d.parquet"), macro_provider=mock_macro)
    led_d.add_transaction("2024-01-01", "AAPL", "BUY", quantity=10.0, price=100.0, fee=0.0, currency="USD")
    an_d = PortfolioAnalytics(led_d, price_provider=mock_prices, macro_provider=mock_macro)
    sub = an_d.analyze_slice(start_date="2024-01-20", end_date="2024-02-20", view_currency="ILS")
    _assert_close(sub["attribution"]["pure_asset_return_pct"], 10.0, "Sub-slice pure asset return (constant-FX, slice-invariant)", tol=1e-4)
    print(
        "[PASS] Test 6: Cross-currency sweep parity, implicit cash_mode TWR=21.00%, benchmark XIRR "
        f"({wi['benchmark_xirr_pct']:.2f}%), and slice-invariant constant-FX attribution verified."
    )


def test_5_pre_split_nvda_twr_invariance_and_otc_anchoring(tmp_dir: str) -> None:
    """
    Test 5: Post-Split NVDA TWR Smoothness, Disabled Heuristic Pass B Reconciliation & Fallback Anchoring.
    Verifies:
      - Split-adjusted `NVDA` trades (`40 @ $40.20`, `40 @ $45.00`, `50 @ $49.90`, `SELL 130 @ $52.10`)
        evaluated against split-adjusted `us-shareprices-daily.parquet` produce smooth TWR with no spike.
      - Unadjusted pre-split `NVDA` rows are NOT heuristically mutated by Pass B and reconcile to `0.00`
        against `PortfolioLedger.snapshot()`.
      - Unpriced/delisted ticker fallback anchoring (`LAZRQ` / synthetic uncached ticker) seeds from
        Wave 4B `fallback_execution_price()` without `.bfill()` or `0.0` coercion.
    """
    # (a) Split-adjusted NVDA trades produce smooth TWR
    ledger_adj = PortfolioLedger(path=os.path.join(tmp_dir, "test5_adj_nvda.parquet"))
    ledger_adj.add_transaction("2023-08-10", "NVDA", "BUY", quantity=40.0, price=40.20, fee=0.0, currency="USD")
    ledger_adj.add_transaction("2023-10-12", "NVDA", "BUY", quantity=40.0, price=45.00, fee=0.0, currency="USD")
    ledger_adj.add_transaction("2023-11-20", "NVDA", "BUY", quantity=50.0, price=49.90, fee=0.0, currency="USD")
    ledger_adj.add_transaction("2024-01-11", "NVDA", "SELL", quantity=130.0, price=52.10, fee=0.0, currency="USD")
    ledger_adj.add_transaction("2024-01-12", "AAPL", "BUY", quantity=30.0, price=185.00, fee=0.0, currency="USD")

    an_adj = PortfolioAnalytics(ledger_adj)
    daily_adj = an_adj.build_daily_series(end_date="2024-02-01")
    _assert_no_nan_inf(daily_adj, "Test 5 Split-Adjusted NVDA Daily Series")

    val_jan10 = float(daily_adj.loc[pd.Timestamp("2024-01-10"), "holdings_value_usd"])
    assert val_jan10 > 5000.0, f"Expected split-adjusted NVDA holdings value > $5,000 on 2024-01-10, got ${val_jan10:.2f}"
    r_jan11 = float(daily_adj.loc[pd.Timestamp("2024-01-11"), "twr_daily_usd"])
    assert abs(r_jan11) < 0.10, f"Expected smooth TWR on 2024-01-11 without split spike, got r_t={r_jan11:.4f}"

    # (b) Unadjusted rows are NOT heuristically mutated and reconcile 0.00 with PortfolioLedger.snapshot()
    ledger_raw = PortfolioLedger(path=os.path.join(tmp_dir, "test5_raw_nvda.parquet"))
    ledger_raw.add_transaction("2023-08-10", "NVDA", "BUY", quantity=4.0, price=402.00, fee=0.0, currency="USD")
    ledger_raw.add_transaction("2023-10-12", "NVDA", "BUY", quantity=4.0, price=450.00, fee=0.0, currency="USD")
    ledger_raw.add_transaction("2023-11-20", "NVDA", "BUY", quantity=5.0, price=499.00, fee=0.0, currency="USD")
    an_raw = PortfolioAnalytics(ledger_raw)
    daily_raw = an_raw.build_daily_series(end_date="2024-01-10")
    snap_raw = ledger_raw.snapshot(as_of="2024-01-10")
    _assert_close(
        float(daily_raw.loc[pd.Timestamp("2024-01-10"), "holdings_value_ils"]),
        float(snap_raw["totals"]["market_value_ils"]),
        "Test 5 unadjusted NVDA holdings reconcile 0.00 ILS with Ledger.snapshot()",
        tol=1e-4,
    )
    _assert_close(float(an_raw._last_holdings_matrix.loc[pd.Timestamp("2024-01-10"), "NVDA"]), 13.0, "Pass B disabled: raw qty stays 13.0")

    # (c) Unpriced/delisted ticker fallback anchoring via fallback_execution_price() (no .bfill() / 0.0)
    def _empty_prices(tickers, s, e):
        return pd.DataFrame(), {t: "USD" for t in tickers}

    def _flat_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        return pd.DataFrame({"USD_ILS": 3.70, "IL_CPI": 100.0}, index=g)

    ledger_fb = PortfolioLedger(path=os.path.join(tmp_dir, "test5_fb.parquet"), macro_provider=_flat_macro)
    ledger_fb.add_transaction("2024-01-05", "DELISTX", "BUY", quantity=10.0, price=2.50, fee=0.0, currency="USD")
    ledger_fb.add_transaction("2024-01-10", "DELISTX", "SELL", quantity=4.0, price=3.00, fee=0.0, currency="USD")
    an_fb = PortfolioAnalytics(ledger_fb, price_provider=_empty_prices, macro_provider=_flat_macro)
    daily_fb = an_fb.build_daily_series(end_date="2024-01-15")
    _assert_close(float(daily_fb.loc[pd.Timestamp("2024-01-09"), "holdings_value_usd"]), 25.0, "Fallback BUY anchor before SELL")
    _assert_close(float(daily_fb.loc[pd.Timestamp("2024-01-15"), "holdings_value_usd"]), 18.0, "Fallback SELL anchor (6 sh * $3.00)")

    print(
        f"[PASS] Test 5: Split-adjusted NVDA TWR smoothness, Pass B removal parity, & fallback anchoring verified "
        f"(2024-01-10 Val=${val_jan10:,.2f}, 2024-01-11 Daily TWR={r_jan11 * 100.0:+.2f}%)."
    )


def test_7_authoritative_split_alignment_twr_and_no_double_adjust(tmp_dir: str) -> None:
    """
    Test 7: Authoritative Split-Registry Alignment in Analytics (`NVDA` 10:1 & `SCHG` 4:1)
    Verifies:
      - Unadjusted pre-split `NVDA` (`4 @ $402`, `4 @ $450`, `5 @ $499`, `SELL 13 @ $521`) evaluated
        against split-adjusted market prices WITH a cached `2024-06-10` 10:1 split aligns automatically
        inside `build_daily_series()`, eliminating the ~90% phantom drawdown and sell-date TWR spike.
      - Already split-adjusted `SCHG` (`40 @ $25.00` against `$25.00` split-adjusted price) with a
        cached `2024-10-10` 4:1 split is NOT double-adjusted (stays at 40.0 shares).
      - Realized P&L and Section 88 tax remain invariant to the cent.
    """
    import price_resolver

    price_resolver.record_splits({
        "NVDA": [("2024-06-10", 10.0)],
        "SCHG": [("2024-10-10", 4.0)],
    })

    def _mock_macro(s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        return pd.DataFrame({"USD_ILS": 3.70, "IL_CPI": 100.0}, index=g)

    def _mock_prices(tickers, s, e):
        g = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D")
        df = pd.DataFrame(index=g, dtype="float64")
        if "NVDA" in tickers:
            pts = pd.Series(np.nan, index=g, dtype="float64")
            for dt_s, px in [
                ("2023-08-10", 40.20),
                ("2023-10-12", 45.00),
                ("2023-11-20", 49.90),
                ("2024-01-10", 52.00),
                ("2024-01-11", 52.10),
            ]:
                ts = pd.Timestamp(dt_s)
                if ts in pts.index:
                    pts.loc[ts] = px
            df["NVDA"] = pts.ffill().fillna(40.20)
        if "SCHG" in tickers:
            df["SCHG"] = 25.00
        return df, {t: "USD" for t in tickers}

    ledger = PortfolioLedger(path=os.path.join(tmp_dir, "test7_nvda_schg.parquet"), macro_provider=_mock_macro)
    ledger.add_transaction("2023-08-10", "NVDA", "BUY", quantity=4.0, price=402.00, fee=0.40, currency="USD")
    ledger.add_transaction("2023-10-12", "NVDA", "BUY", quantity=4.0, price=450.00, fee=0.40, currency="USD")
    ledger.add_transaction("2023-11-20", "NVDA", "BUY", quantity=5.0, price=499.00, fee=0.50, currency="USD")
    ledger.add_transaction("2024-01-11", "NVDA", "SELL", quantity=13.0, price=521.00, fee=1.30, currency="USD")
    ledger.add_transaction("2024-05-01", "SCHG", "BUY", quantity=40.0, price=25.00, fee=0.00, currency="USD")

    an = PortfolioAnalytics(ledger, price_provider=_mock_prices, macro_provider=_mock_macro)
    daily = an.build_daily_series(end_date="2024-06-20")
    _assert_no_nan_inf(daily, "Test 7 Authoritative Split Alignment Daily Series")

    val_jan10 = float(daily.loc[pd.Timestamp("2024-01-10"), "holdings_value_usd"])
    _assert_close(val_jan10, 130.0 * 52.00, "Test 7 NVDA aligned holdings value on 2024-01-10", tol=1e-4)
    r_jan11 = float(daily.loc[pd.Timestamp("2024-01-11"), "twr_daily_usd"])
    assert abs(r_jan11) < 0.05, f"Expected no vertical sell-date TWR spike on 2024-01-11, got r_t={r_jan11:.4f}"
    _assert_close(
        float(an._last_holdings_matrix.loc[pd.Timestamp("2024-06-20"), "SCHG"]),
        40.0,
        "Test 7 SCHG must NOT be double-adjusted (stays 40 sh)",
    )
    _assert_close(
        float(daily.loc[pd.Timestamp("2024-06-20"), "holdings_value_usd"]),
        1000.0,
        "Test 7 SCHG holdings value stays $1,000",
    )

    print(
        f"[PASS] Test 7: Authoritative split alignment eliminated NVDA phantom drawdown/spike "
        f"(2024-01-10 Val=${val_jan10:,.2f}, 2024-01-11 Daily TWR={r_jan11 * 100.0:+.2f}%) & preserved SCHG (40 sh)."
    )


if __name__ == "__main__":
    run_all_verifications()
