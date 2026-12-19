#!/usr/bin/env python3
"""
run_rolling_backtest.py
=======================
Deterministic execution wrapper for running multi-factor rolling-window strategy backtests.
Supports selecting strategy preset, trailing window ('3y' or '5y'), and customizable weight vectors.
"""

import sys
import os
import argparse
import math

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "core_logic"))

from backtest_engine import run_backtest

# Preset 16-indicator weight vectors matching frontend/templates/index.html PROFILES
STRATEGY_PRESET_WEIGHTS = {
    "deep-value":   [25.0, 20.0, 25.0,  0.0,  5.0,  0.0,  0.0,  0.0, 15.0, 10.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0],
    "hyper-growth": [ 0.0,  0.0, 20.0, 25.0, 25.0, 15.0,  0.0, 15.0,  0.0,  0.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0],
    "momentum":     [ 0.0,  0.0,  0.0, 10.0, 10.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0, 30.0, 20.0, 30.0],
    "income":       [ 5.0,  0.0, 35.0,  0.0,  0.0,  0.0,  0.0,  0.0, 10.0, 20.0, 15.0, 10.0, 0.0,  0.0,  0.0,  5.0],
    "quality":      [15.0, 10.0, 20.0, 10.0, 15.0, 10.0, 10.0, 10.0,  0.0,  0.0,  0.0,  0.0, 0.0,  0.0,  0.0,  0.0],
}

REQUIRED_METRIC_KEYS = (
    "portfolio_sharpe",
    "spy_sharpe",
    "portfolio_max_drawdown",
    "spy_max_drawdown",
    "total_alpha",
    "jensen_alpha",
    "excess_return",
    "portfolio_beta",
    "portfolio_annualized_return",
    "spy_annualized_return",
    "portfolio_volatility",
    "spy_volatility",
    "cost_bps",
    "avg_quarterly_turnover",
    "total_turnover",
    "total_cost_drag_pct",
    "empty_quarters",
    "rebalance_count",
)


def _parse_weights_arg(raw: str | None, strategy: str) -> list[float]:
    if raw is None or not raw.strip():
        return list(STRATEGY_PRESET_WEIGHTS[strategy])
    val = raw.strip().lower()
    if val == "uniform":
        return [1.0] * 16
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 16:
        raise ValueError(f"--weights must be 'uniform' or 16 comma-separated floats, got {len(parts)}")
    parsed = [float(p) for p in parts]
    if any(not math.isfinite(w) or w < 0.0 for w in parsed):
        raise ValueError("--weights entries must be finite non-negative numbers")
    return parsed


def main():
    parser = argparse.ArgumentParser(description="AlphaQuant Rolling Backtest Runner")
    parser.add_argument("--strategy", type=str, default="momentum",
                        choices=["deep-value", "hyper-growth", "momentum", "income", "quality"],
                        help="Strategy preset identifier")
    parser.add_argument("--window", type=str, default="3y", choices=["1y", "3y", "5y"],
                        help="Historical backtest window ('1y', '3y', or '5y')")
    parser.add_argument("--min-cap", type=float, default=1e9,
                        help="Minimum market cap filter (default: $1B)")
    parser.add_argument("--max-cap", type=float, default=None,
                        help="Maximum market cap filter (optional)")
    parser.add_argument("--cost-bps", type=float, default=10.0,
                        help="One-way transaction cost in basis points (default: 10.0)")
    parser.add_argument("--weights", type=str, default=None,
                        help="Optional override: 'uniform' or 16 comma-separated non-negative floats")
    parser.add_argument("--sectors", type=str, default=None,
                        help="Optional comma-separated GICS sector whitelist")

    args = parser.parse_args()

    try:
        weights = _parse_weights_arg(args.weights, args.strategy)
        allowed_sectors = [s.strip() for s in args.sectors.split(",") if s.strip()] if args.sectors else None

        print("=== AlphaQuant Rolling Backtest Execution ===")
        print(f"Strategy: {args.strategy}")
        print(f"Window:   {args.window}")
        print(f"Min Cap:  ${args.min_cap:,.0f}")
        if args.max_cap is not None:
            print(f"Max Cap:  ${args.max_cap:,.0f}")
        if allowed_sectors:
            print(f"Sectors:  {', '.join(allowed_sectors)}")
        print(f"Cost:     {args.cost_bps:.2f} bps/side")
        print(f"Weights:  {'custom/uniform' if args.weights else 'strategy preset'} ({[int(w) if w.is_integer() else w for w in weights]})")
        print("=============================================")

        results = run_backtest(
            time_window=args.window,
            weights=weights,
            strategy=args.strategy,
            allowed_sectors=allowed_sectors,
            min_market_cap=args.min_cap,
            max_market_cap=args.max_cap,
            cost_bps=args.cost_bps,
        )

        series = results.get("performance_series", [])
        metrics = results.get("metrics", {})
        warnings_list = results.get("warnings", [])

        assert isinstance(series, list) and len(series) >= 2, "performance_series must contain at least 2 entries"
        assert series[0]["portfolio_return"] == 1.0, f"Expected Day-0 portfolio_return == 1.0, got {series[0]['portfolio_return']}"
        assert series[0]["spy_return"] == 1.0, f"Expected Day-0 spy_return == 1.0, got {series[0]['spy_return']}"
        for key in REQUIRED_METRIC_KEYS:
            assert key in metrics, f"Missing required metric key: {key}"
            val = metrics[key]
            assert isinstance(val, (int, float)) and math.isfinite(val), f"Non-finite metric '{key}': {val}"

        eff_start = metrics.get("effective_start_date", series[0]["date"])
        eff_end = metrics.get("effective_end_date", series[-1]["date"])
        cal_yrs = metrics.get("calendar_years", 0.0)
        port_ann = metrics["portfolio_annualized_return"]
        spy_ann = metrics["spy_annualized_return"]
        jensen_alpha = metrics["jensen_alpha"]
        excess_ret = metrics["excess_return"]
        port_beta = metrics["portfolio_beta"]
        port_vol = metrics["portfolio_volatility"]
        spy_vol = metrics["spy_volatility"]
        port_sharpe = metrics["portfolio_sharpe"]
        spy_sharpe = metrics["spy_sharpe"]
        port_mdd = metrics["portfolio_max_drawdown"]
        spy_mdd = metrics["spy_max_drawdown"]
        avg_to = metrics["avg_quarterly_turnover"]
        total_to = metrics["total_turnover"]
        cost_drag_pct = metrics["total_cost_drag_pct"]
        empty_q = metrics["empty_quarters"]
        reb_cnt = metrics["rebalance_count"]

        print("\n--- Backtest Performance Summary ---")
        print(f"Effective Period:           {eff_start} -> {eff_end} ({metrics.get('trading_days', len(series))} trading days, {cal_yrs:.2f} yrs)")
        print(f"Strategy CAGR (Net):        {port_ann * 100:.2f}% (Vol: {port_vol * 100:.2f}%)")
        print(f"Benchmark SPY CAGR:         {spy_ann * 100:.2f}% (Vol: {spy_vol * 100:.2f}%)")
        print(f"CAPM Jensen's Alpha:        {jensen_alpha * 100:+.2f}% (Beta: {port_beta:.3f})")
        print(f"Simple Excess Return:       {excess_ret * 100:+.2f}%")
        print(f"Strategy Sharpe (Arith):    {port_sharpe:.2f} (SPY: {spy_sharpe:.2f})")
        print(f"Strategy Max Drawdown:      {port_mdd * 100:.2f}% (SPY: {spy_mdd * 100:.2f}%)")
        print(f"Rebalances / Turnover:      {reb_cnt} rebalances | Avg 1-way {avg_to * 100:.2f}% | Total {total_to * 100:.2f}%")
        print(f"Total Cost Drag (Cum pp):   {cost_drag_pct:.4f} pp (@ {metrics['cost_bps']:.2f} bps/side)")
        print(f"Empty Cash Quarters:        {empty_q}")
        if warnings_list:
            print("\nWarnings:")
            for w in warnings_list:
                print(f"  - [{w.get('code', 'WARN')}] {w.get('message', w)}")
        print("------------------------------------")
        print("[SUCCESS] Rolling backtest execution completed successfully.")

    except Exception as e:
        print(f"[ERROR] Backtest execution failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
