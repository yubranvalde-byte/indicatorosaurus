#!/usr/bin/env python3
"""
verify_screener_backtest_etl.py
===============================
Audit Wave 8 permanent hermetic regression suite covering:
  1. ETL & CSV dataset invariants (`data/historical_fundamental_data.csv`).
  2. Screener `/api/calculate` contract, monotonicity, cache hits, tie-breaking,
     weight safety, proxy-ticker collision safety, 80-byte C-FFI ABI alignment,
     and live C-vs-NumPy numeric parity (automatically run whenever `lib is not None`).
  3. `POST /api/backtest` API contract (3Y/5Y without `tickers`, `cost_bps`,
     all UI-consumed metrics keys, `performance_series`, empty-quarter warnings,
     and warm result cache hit).

Strictly offline & hermetic via `HermeticTestHarness`, with live Parquet SHA-256
immutability checks before and after execution.
"""

import ctypes
import math
import os
import sys

import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import (  # noqa: E402
    DATA_DIR,
    HermeticTestHarness,
    PROJECT_ROOT,
    assert_parquet_hashes_unchanged,
    ensure_canonical_sys_path,
    reset_all_caches,
    snapshot_parquet_hashes,
)

ensure_canonical_sys_path()

import api.main as api_main  # noqa: E402
import backtest_engine  # noqa: E402
import financial_module  # noqa: E402

FUNDAMENTAL_CSV_PATH = os.path.join(DATA_DIR, "historical_fundamental_data.csv")
EXPECTED_COLUMNS = [
    "Ticker", "GICS_Sector", "Quarter_End_Date", "Publish_Date",
    "TrailingPE", "EV_EBITDA", "FCFYield", "RevenueGrowth",
    "EPSGrowth", "GrossMargin", "OperatingMargin", "ROIC",
    "NetDebt_EBITDA", "ShareholderYield", "FiveYDivGrowth", "PayoutRatio",
    "Beta", "RSI", "PriceVs200SMA", "RelativeStrength",
    "CurrentRatio", "MarketCap", "EBITDA", "Total_Equity",
    "FCF", "EBIT", "Interest_Expense", "Filing_Price",
    "Shares", "NetDebt",
]
MAX_CSV_SIZE_MB = 25.0

REQUIRED_BACKTEST_METRICS = (
    "portfolio_sharpe",
    "spy_sharpe",
    "portfolio_max_drawdown",
    "spy_max_drawdown",
    "total_alpha",
    "portfolio_beta",
    "cost_bps",
    "avg_quarterly_turnover",
)


def _assert_finite_number(val, label: str) -> float:
    assert isinstance(val, (int, float)) and not isinstance(val, bool), f"{label} must be numeric, got {type(val)}"
    fval = float(val)
    assert math.isfinite(fval), f"{label} must be finite, got {val}"
    return fval


def test_etl_csv_invariants() -> None:
    print("\n[Suite 1] ETL & CSV Dataset Invariants...")
    assert os.path.exists(FUNDAMENTAL_CSV_PATH), f"Missing fundamental CSV: {FUNDAMENTAL_CSV_PATH}"

    size_mb = os.path.getsize(FUNDAMENTAL_CSV_PATH) / (1024.0 * 1024.0)
    assert size_mb < MAX_CSV_SIZE_MB, f"Fundamental CSV too large for Render 512MB: {size_mb:.2f} MB >= {MAX_CSV_SIZE_MB} MB"

    df = pd.read_csv(FUNDAMENTAL_CSV_PATH, low_memory=False)
    assert not df.empty, "Fundamental CSV must not be empty"
    assert len(df.columns) == 30, f"Expected 30 columns, got {len(df.columns)}: {list(df.columns)}"
    assert list(df.columns) == EXPECTED_COLUMNS, f"Schema drift: {list(df.columns)} != {EXPECTED_COLUMNS}"

    tickers = set(df["Ticker"].astype(str).str.strip().unique())
    for sym in ("AAPL", "AMZN", "TSLA", "MSFT"):
        assert sym in tickers, f"Required ticker {sym} missing from fundamental CSV"

    mc = pd.to_numeric(df["MarketCap"], errors="coerce")
    sub_1b_tickers = df.loc[(mc > 0) & (mc < 1e9), "Ticker"].nunique()
    assert sub_1b_tickers > 0, "Expected sub-$1B MarketCap tickers in fundamental CSV"

    q_end = pd.to_datetime(df["Quarter_End_Date"], errors="coerce")
    pub_dt = pd.to_datetime(df["Publish_Date"], errors="coerce")
    valid_dates = q_end.notna() & pub_dt.notna()
    lookahead_rows = int((pub_dt[valid_dates] < q_end[valid_dates]).sum())
    assert lookahead_rows == 0, f"Zero look-ahead violation: {lookahead_rows} rows have Publish_Date < Quarter_End_Date"

    msft_rows = df.loc[df["Ticker"] == "MSFT"].copy()
    msft_rows["_pub"] = pd.to_datetime(msft_rows["Publish_Date"], errors="coerce")
    msft_latest = msft_rows.sort_values("_pub").iloc[-1]
    msft_ebitda = float(msft_latest["EBITDA"])
    msft_ebit = float(msft_latest["EBIT"])
    assert math.isfinite(msft_ebitda) and math.isfinite(msft_ebit) and msft_ebitda > msft_ebit, (
        f"MSFT EBITDA ({msft_ebitda}) must exceed EBIT ({msft_ebit})"
    )

    div_vals = pd.to_numeric(df["FiveYDivGrowth"], errors="coerce").dropna()
    rs_vals = pd.to_numeric(df["RelativeStrength"], errors="coerce").dropna()
    assert len(div_vals) > 0 and np.isfinite(div_vals).any(), "FiveYDivGrowth has no finite values"
    assert len(rs_vals) > 0 and np.isfinite(rs_vals).any(), "RelativeStrength has no finite values"

    # NetDebt_EBITDA sign invariant when EBITDA > 0 and |NetDebt| > 1
    ebitda = pd.to_numeric(df["EBITDA"], errors="coerce")
    net_debt = pd.to_numeric(df["NetDebt"], errors="coerce")
    nd_ebitda = pd.to_numeric(df["NetDebt_EBITDA"], errors="coerce")
    nd_mask = (ebitda > 0) & net_debt.notna() & nd_ebitda.notna() & (net_debt.abs() > 1.0) & (nd_ebitda.abs() > 1e-6)
    nd_mismatch = int((np.sign(net_debt[nd_mask]) != np.sign(nd_ebitda[nd_mask])).sum())
    assert nd_mismatch == 0, f"NetDebt_EBITDA sign mismatch on {nd_mismatch} positive-EBITDA rows"

    # ROIC sign invariant on MSFT and positive-equity rows
    msft_roic = float(msft_latest["ROIC"])
    assert math.isfinite(msft_roic) and msft_roic > 0.0, f"MSFT ROIC expected > 0, got {msft_roic}"
    if float(msft_latest["NetDebt"]) < 0:
        assert float(msft_latest["NetDebt_EBITDA"]) < 0.0, "MSFT net-cash row must have negative NetDebt_EBITDA"

    equity = pd.to_numeric(df["Total_Equity"], errors="coerce")
    ebit = pd.to_numeric(df["EBIT"], errors="coerce")
    roic = pd.to_numeric(df["ROIC"], errors="coerce")
    roic_mask = (equity > 0) & ebit.notna() & roic.notna() & (ebit.abs() > 1.0) & (roic.abs() > 1e-6)
    roic_agree_ratio = float((np.sign(ebit[roic_mask]) == np.sign(roic[roic_mask])).mean())
    assert roic_agree_ratio >= 0.90, (
        f"ROIC vs EBIT sign agreement too low on positive-equity rows: {roic_agree_ratio:.3f}"
    )

    print(
        f"  [PASS] CSV schema=30 cols, rows={len(df)}, size={size_mb:.2f} MB, "
        f"sub-$1B tickers={sub_1b_tickers}, lookahead=0, ROIC sign agree={roic_agree_ratio:.3f}"
    )


def _make_synthetic_norm_df(rows: list) -> pd.DataFrame:
    data = []
    for ticker, ind_vals in rows:
        rec = {"Ticker": ticker}
        for col, val in zip(financial_module.INDICATOR_COLUMNS, ind_vals):
            rec[col] = float(val)
        data.append(rec)
    return pd.DataFrame(data)


def test_screener_and_c_ffi_parity(client) -> None:
    print("\n[Suite 2] Screener & C-FFI / Fallback Parity...")

    # ABI struct & NumPy structured dtype alignment (80-byte contract)
    assert ctypes.sizeof(financial_module.Stock) == 80, "Stock ctypes struct must be 80 bytes"
    assert financial_module.STOCK_STRUCT_DTYPE.itemsize == 80, "STOCK_STRUCT_DTYPE must be 80 bytes"
    assert financial_module.STOCK_STRUCT_DTYPE.isalignedstruct, "STOCK_STRUCT_DTYPE must be aligned"
    assert financial_module.STOCK_STRUCT_DTYPE.fields["ticker"][1] == financial_module.Stock.ticker.offset == 0
    assert financial_module.STOCK_STRUCT_DTYPE.fields["indicators"][1] == financial_module.Stock.indicators.offset == 8
    assert financial_module.STOCK_STRUCT_DTYPE.fields["final_score"][1] == financial_module.Stock.final_score.offset == 72

    # Strategy presets
    preset_weights = {
        "deep-value": [30, 30, 20, 5, 5, 0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0],
        "momentum": [0, 0, 0, 10, 10, 0, 0, 0, 0, 0, 0, 0, 10, 20, 25, 25],
        "quality": [5, 5, 5, 5, 5, 20, 20, 20, 10, 0, 0, 0, 5, 0, 0, 0],
    }
    for strat, weights in preset_weights.items():
        resp = client.post("/api/calculate", json={"strategy": strat, "weights": weights})
        assert resp.status_code == 200, f"Preset {strat} failed: {resp.status_code} {resp.get_data(as_text=True)[:200]}"
        assert resp.is_json, f"Preset {strat} must return JSON"
        body = resp.get_json()
        results = body.get("results", [])
        assert len(results) > 0, f"Preset {strat} returned empty results"
        scores = []
        for item in results:
            sc = _assert_finite_number(float(item["score"]), f"{strat}.{item['ticker']}.score")
            assert 0.0 <= sc <= 100.0, f"{strat} score out of [0,100]: {sc}"
            scores.append(sc)
        assert scores == sorted(scores, reverse=True), f"Preset {strat} scores are not descending"

    # Market cap filters
    small_resp = client.post("/api/calculate", json={
        "strategy": "deep-value",
        "weights": preset_weights["deep-value"],
        "max_market_cap": 800e6,
    })
    assert small_resp.status_code == 200
    small_results = small_resp.get_json()["results"]
    assert len(small_results) > 0, "max_market_cap=800e6 returned no small-cap stocks"
    for item in small_results:
        mc_val = _assert_finite_number(item["marketCap"], "small_cap.marketCap")
        assert 0.0 < mc_val <= 800e6 + 1.0, f"Small-cap filter violated: {item['ticker']} mc={mc_val}"

    mega_resp = client.post("/api/calculate", json={
        "strategy": "quality",
        "weights": preset_weights["quality"],
        "min_market_cap": 1e12,
    })
    assert mega_resp.status_code == 200
    mega_results = mega_resp.get_json()["results"]
    assert len(mega_results) > 0, "min_market_cap=1T returned no mega-cap stocks"
    for item in mega_results:
        mc_val = _assert_finite_number(item["marketCap"], "mega_cap.marketCap")
        assert mc_val >= 1e12 - 1.0, f"Mega-cap filter violated: {item['ticker']} mc={mc_val}"

    # Warm LRU cache hit on /api/calculate
    cache_payload = {"strategy": "quality", "weights": preset_weights["quality"], "min_market_cap": 500e9}
    r1 = client.post("/api/calculate", json=cache_payload)
    assert r1.status_code == 200
    size_after_1 = len(api_main._calculate_result_cache)
    r2 = client.post("/api/calculate", json=cache_payload)
    assert r2.status_code == 200
    size_after_2 = len(api_main._calculate_result_cache)
    assert size_after_2 == size_after_1, f"Warm cache grew: {size_after_1} -> {size_after_2}"
    assert r1.get_data() == r2.get_data(), "Warm /api/calculate cache hit bytes differ"

    # Monotonic scoring curve (synthetic 3-stock batch)
    mono_df = _make_synthetic_norm_df([
        ("LOW", [20.0] * 16),
        ("HIGH", [80.0] * 16),
        ("MID", [50.0] * 16),
    ])
    mono_out = financial_module.run_financial_engine(mono_df, [1.0] * 16)
    assert [r["Ticker"] for r in mono_out] == ["HIGH", "MID", "LOW"], f"Monotonicity broken: {mono_out}"
    assert mono_out[0]["FinalScore"] > mono_out[1]["FinalScore"] > mono_out[2]["FinalScore"]

    # Deterministic (score desc, ticker asc) tie-breaking
    tie_df = _make_synthetic_norm_df([
        ("CCC", [55.0] * 16),
        ("AAA", [55.0] * 16),
        ("BBB", [55.0] * 16),
    ])
    tie_out = financial_module.run_financial_engine(tie_df, [2.0] * 16)
    assert [r["Ticker"] for r in tie_out] == ["AAA", "BBB", "CCC"], f"Tie-break order broken: {tie_out}"

    # Weight safety at API boundary
    neg_resp = client.post("/api/calculate", json={"strategy": "quality", "weights": [-1.0] + [1.0] * 15})
    assert neg_resp.status_code == 400 and neg_resp.is_json, f"Negative weight should be 400 JSON, got {neg_resp.status_code}"

    zero_resp = client.post("/api/calculate", json={"strategy": "quality", "weights": [0.0] * 16})
    assert zero_resp.status_code == 200 and zero_resp.is_json, f"Zero weights should return 200 JSON, got {zero_resp.status_code}"
    zero_results = zero_resp.get_json().get("results", [])
    assert len(zero_results) > 0, "Zero weights returned empty results"
    for item in zero_results[:10]:
        sc = _assert_finite_number(float(item["score"]), "zero_weight.score")
        assert sc == 0.0, f"Expected 0.0 score under zero weights, got {sc}"
    zero_tickers = [item["ticker"] for item in zero_results]
    assert zero_tickers == sorted(zero_tickers), "Zero-weight tie-break must be ascending ticker"

    cancel_resp = client.post("/api/calculate", json={"strategy": "quality", "weights": [-1.0, 1.0] + [0.0] * 14})
    assert cancel_resp.status_code == 400 and cancel_resp.is_json, f"Cancelling weights should be 400 JSON, got {cancel_resp.status_code}"

    huge_resp = client.post("/api/calculate", json={"strategy": "quality", "weights": [1e308] * 16})
    assert huge_resp.status_code in (200, 400) and huge_resp.is_json, f"1e308 weights unexpected status: {huge_resp.status_code}"
    if huge_resp.status_code == 200:
        for item in huge_resp.get_json()["results"][:10]:
            sc = _assert_finite_number(float(item["score"]), "huge_weight.score")
            assert 0.0 <= sc <= 100.0

    # Direct kernel overflow safety with 1e308 weights
    huge_out = financial_module.run_financial_engine(mono_df, [1e308] * 16)
    for row in huge_out:
        sc = _assert_finite_number(row["FinalScore"], "direct_huge.FinalScore")
        assert 0.0 <= sc <= 100.0

    # ~00002 proxy-ticker collision safety
    collision_tickers = ["~00000", "~00001", "~00002", "VERYLONGTICKER1", "VERYLONGTICKER2"]
    col_df = _make_synthetic_norm_df([(t, [float(40 + i * 5)] * 16) for i, t in enumerate(collision_tickers)])
    col_out = financial_module.run_financial_engine(col_df, [1.0] * 16)
    out_tickers = [r["Ticker"] for r in col_out]
    assert set(out_tickers) == set(collision_tickers) and len(out_tickers) == len(collision_tickers), (
        f"Proxy-ticker collision detected: {out_tickers}"
    )

    # Automatic C-vs-NumPy numeric parity whenever compiled shared library is loaded
    if financial_module.lib is not None:
        parity_df = _make_synthetic_norm_df([
            ("AAPL", [float((i * 7 + 13) % 97) for i in range(16)]),
            ("MSFT", [float((i * 11 + 29) % 97) for i in range(16)]),
            ("VERYLONGTICKER1", [float((i * 5 + 41) % 97) for i in range(16)]),
            ("~00002", [float((i * 5 + 41) % 97) for i in range(16)]),
            ("BRK.B", [float((i * 3 + 53) % 97) for i in range(16)]),
        ])
        parity_w = [float(i + 1) for i in range(16)]
        c_out = financial_module.run_financial_engine(parity_df, parity_w)
        orig_lib = financial_module.lib
        try:
            financial_module.lib = None
            np_out = financial_module.run_financial_engine(parity_df, parity_w)
        finally:
            financial_module.lib = orig_lib

        assert [r["Ticker"] for r in c_out] == [r["Ticker"] for r in np_out], (
            f"C vs NumPy ticker order mismatch: C={[r['Ticker'] for r in c_out]} NP={[r['Ticker'] for r in np_out]}"
        )
        c_scores = np.array([r["FinalScore"] for r in c_out], dtype=np.float64)
        np_scores = np.array([r["FinalScore"] for r in np_out], dtype=np.float64)
        assert np.allclose(c_scores, np_scores, atol=1e-4), (
            f"C vs NumPy score mismatch: C={c_scores} NP={np_scores}"
        )
        parity_note = "C-vs-NumPy LIVE PARITY PASSED"
    else:
        parity_note = "C lib absent on host (NumPy fallback verified; live C parity runs on Linux)"

    print(f"  [PASS] Presets, cap filters, cache hit, monotonicity, tie-breaks, collisions, ABI=80B ({parity_note})")


def test_backtest_api_contract(client) -> None:
    print("\n[Suite 3] POST /api/backtest API Contract...")
    weights = [10.0] * 16

    for window in ("3y", "5y"):
        payload = {
            "time_window": window,
            "strategy": "quality",
            "weights": weights,
            "cost_bps": 15.0,
        }
        assert "tickers" not in payload
        resp = client.post("/api/backtest", json=payload)
        assert resp.status_code == 200 and resp.is_json, f"Backtest {window} failed: {resp.status_code} {resp.get_data(as_text=True)[:200]}"
        body = resp.get_json()
        metrics = body.get("metrics")
        assert isinstance(metrics, dict), f"Backtest {window} missing metrics dict"
        for key in REQUIRED_BACKTEST_METRICS:
            assert key in metrics, f"Backtest {window} missing UI-consumed metric '{key}'"
            _assert_finite_number(metrics[key], f"backtest.{window}.metrics.{key}")
        assert abs(float(metrics["cost_bps"]) - 15.0) < 1e-6, (
            f"cost_bps not forwarded properly: expected 15.0, got {metrics['cost_bps']}"
        )

        series = body.get("performance_series")
        assert isinstance(series, list) and len(series) > 0, f"Backtest {window} performance_series must be non-empty"
        for row in (series[0], series[len(series) // 2], series[-1]):
            assert isinstance(row.get("date"), str) and len(row["date"]) == 10
            _assert_finite_number(row.get("portfolio_return"), f"backtest.{window}.portfolio_return")
            _assert_finite_number(row.get("spy_return"), f"backtest.{window}.spy_return")

    # Warm result cache hit check
    bt_payload = {"time_window": "3y", "strategy": "quality", "weights": weights, "cost_bps": 15.0}
    size_before = len(backtest_engine._BACKTEST_RESULT_CACHE)
    warm_resp = client.post("/api/backtest", json=bt_payload)
    assert warm_resp.status_code == 200
    size_after = len(backtest_engine._BACKTEST_RESULT_CACHE)
    assert size_after == size_before, f"Backtest result cache grew on warm hit: {size_before} -> {size_after}"

    # Empty-quarter cash + warnings path (impossible min_market_cap)
    empty_resp = client.post("/api/backtest", json={
        "time_window": "3y",
        "strategy": "quality",
        "weights": weights,
        "min_market_cap": 1e16,
        "cost_bps": 10.0,
    })
    assert empty_resp.status_code == 200 and empty_resp.is_json, (
        f"Empty-quarter backtest failed: {empty_resp.status_code} {empty_resp.get_data(as_text=True)[:200]}"
    )
    empty_body = empty_resp.get_json()
    warnings_list = empty_body.get("warnings", [])
    empty_quarters = empty_body.get("metrics", {}).get("empty_quarters", 0)
    assert (isinstance(warnings_list, list) and len(warnings_list) > 0) or empty_quarters > 0, (
        f"Expected empty-quarter warning or count > 0, got warnings={warnings_list}, empty_quarters={empty_quarters}"
    )

    print(f"  [PASS] 3Y & 5Y contracts, cost_bps=15.0, warm cache hit, empty-quarter warnings={len(warnings_list)}")


def main() -> None:
    print("=" * 72)
    print("AlphaQuant Wave 8 — Screener, Backtest & ETL Regression Suite")
    print("=" * 72)

    hashes_before = snapshot_parquet_hashes()
    with HermeticTestHarness(copy_price_cache=True, copy_macro_cache=True, reset_caches_on_enter=True) as harness:
        orig_ledger_cfg = api_main.app.config.get("PORTFOLIO_LEDGER_PATH")
        orig_testing = api_main.app.config.get("TESTING")
        api_main.app.config["PORTFOLIO_LEDGER_PATH"] = harness.ledger_path
        api_main.app.config["TESTING"] = True
        try:
            reset_all_caches()
            client = api_main.app.test_client()

            test_etl_csv_invariants()
            test_screener_and_c_ffi_parity(client)
            test_backtest_api_contract(client)

            harness.assert_no_network()
        finally:
            api_main.app.config["TESTING"] = orig_testing
            if orig_ledger_cfg is None:
                api_main.app.config.pop("PORTFOLIO_LEDGER_PATH", None)
            else:
                api_main.app.config["PORTFOLIO_LEDGER_PATH"] = orig_ledger_cfg

    assert_parquet_hashes_unchanged(hashes_before)
    print("\n[OK] All Suites 1-3 passed (0 network calls, all 4 live Parquet SHA-256 unchanged).")


if __name__ == "__main__":
    main()
