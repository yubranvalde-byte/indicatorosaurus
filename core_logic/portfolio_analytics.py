"""
portfolio_analytics.py
======================
Portfolio Intelligence — Phase 3:
Vectorized daily time-series reconstruction, TWR vs. MWR (XIRR) mathematical engine,
FX & tax attribution breakdown, time-slicing/rebasing, multi-asset benchmarking,
and cash-flow matched What-If opportunity simulator.

Key Capabilities:
1. Vectorized Daily Holdings Matrix (N_days x M_tickers) & Dual-Currency Valuation (USD & ILS):
   - Supports both Explicit Cash Mode (when CASH_DEPOSIT/CASH_WITHDRAWAL exist) and
     Implicit Invested-Equity Mode (default when only BUY/SELL/DIVIDEND exist).
2. TWR vs. MWR (XIRR) Mathematical Engine:
   - Exact daily sub-period Time-Weighted Return (TWR):
       r_t = (V_t - V_{t-1} - CF_t) / (V_{t-1} + max(0.0, CF_t))
       R_TWR,t = prod_{k=1..t}(1 + r_k) - 1
   - Exact Money-Weighted Return (MWR / XIRR) via Newton-Raphson + Brent/bisection fallback.
   - FX & Tax Attribution Breakdown (in ILS view): Pure Asset Return, FX Impact, and Tax & Fee Drag.
3. Time-Slicing, Rebasing & Multi-Benchmark Comparison:
   - Window presets ('1M', '3M', '6M', 'YTD', '1Y', '3Y', '5Y', 'ALL') and custom [start_date, end_date].
   - Rebases portfolio and up to 3 benchmark tickers to 0.0% (and index 100.0) at slice start t_0.
   - What-If Opportunity Simulator: Simulates investing every historical net external cash flow into
     each benchmark ticker on the exact same dates.
   - Institutional Risk KPIs: Annualized Return, Volatility, Sharpe (Rf=4%), Sortino, Beta, Alpha,
     Underwater Drawdown series, Maximum Drawdown (MDD), and realized Win-Rate / Payoff Ratio.
"""

import math
import os
import threading
import time
from collections import OrderedDict, deque
import numpy as np
import pandas as pd

from financial_module import (
    INDICATOR_COLUMNS,
    NUM_INDICATORS,
    _scalar_float,
    _clean_frame,
    _release_arrow_memory,
    _to_naive_ts,
    compute_live_technical_indicators,
    ensure_tech_cache,
    get_cached_fundamental_snapshot,
    normalize_stocks,
    run_financial_engine,
    sanitize_for_json,
)
from portfolio_ledger import (
    CAPITAL_GAINS_TAX_RATE,
    CASH_TX_TYPES,
    DIVIDEND_WITHHOLDING_RATE,
    PortfolioLedger,
    QTY_EPSILON,
    ROUNDING_TOLERANCE,
    align_pre_split_dataframe,
    compute_israeli_lot_tax,
    fallback_execution_price,
    is_sell_rounding_dust,
    sort_transactions_chronologically,
    sweep_available_cash,
)

RISK_FREE_ANNUAL = 0.04
RISK_FREE_RATES = {"USD": 0.04, "ILS": 0.0425}
TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.0
WINDOW_PRESETS = ("1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "ALL")
INDICATOR_INDEX = {col: idx for idx, col in enumerate(INDICATOR_COLUMNS)}
_ANALYTICS_CACHE_TTL = 300.0
_DNA_SCORES_MAX_WEIGHTS = 16
_DNA_CACHE_LOCK = threading.RLock()

# 5 Composite Factor Pillars mapping the 16 C-FFI indicators
FACTOR_PILLARS = {
    "Valuation": ["TrailingPE", "EV_EBITDA", "FCFYield"],
    "Growth": ["RevenueGrowth", "EPSGrowth"],
    "Quality": ["GrossMargin", "OperatingMargin", "ROIC"],
    "Safety & Income": ["NetDebt_EBITDA", "ShareholderYield", "FiveYDivGrowth", "PayoutRatio", "Beta"],
    "Momentum": ["RSI", "PriceVs200SMA", "RelativeStrength"],
}

KNOWN_ETF_TICKERS = frozenset({
    "SPY", "QQQ", "QQQM", "SMH", "IWM", "DIA", "VOO", "VTI", "SOXX", "ARKK",
    "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "GLD", "SLV", "TLT", "IEF", "SHY", "HYG", "LQD", "EEM", "EFA", "VEA", "VWO",
    "SCHD", "VIG", "VYM", "JEPI", "JEPQ", "SPLG", "IVV", "ITOT", "SCHB", "SCHX",
    "SCHG", "VUG", "VTV", "VB", "VO", "VXUS", "IXUS", "VT", "TQQQ", "SQQQ",
    "SOXL", "AGG", "BND", "SGOV", "BIL", "SHV", "TIP", "VNQ", "XBI", "IBB",
    "KRE", "KBE", "GDX", "USO", "IBIT", "FBTC", "RSP", "MTUM", "QUAL", "VLUE",
    "USMV", "COWZ", "AVUV", "DFAC", "MOAT", "BOTZ", "HACK", "CIBR", "ICLN",
    "TAN", "LIT", "URA", "COPX", "XOP", "OIH", "XHB", "ITB", "JETS", "ITA", "PAVE",
})

_UNIVERSE_DNA_CACHE = {
    "timestamp": 0.0,
    "norm_by_ticker": {},
    "raw_by_ticker": {},
    "meta_by_ticker": {},
    "baseline_indicators": {},
    "baseline_ind_vec": None,
    "baseline_pillars": {},
    "scores_by_weights": OrderedDict(),
}
_DNA_CACHE_TTL = 1800.0


def _call_price_provider(provider, tickers: list, start_date, end_date, allow_partial: bool = True):
    """Call a price provider with `allow_partial` when supported, falling back cleanly for 3-arg mocks."""
    if not tickers:
        return pd.DataFrame(), {}
    try:
        try:
            res = provider(tickers, start_date, end_date, allow_partial=allow_partial)
        except TypeError:
            res = provider(tickers, start_date, end_date)
    except RuntimeError:
        if not allow_partial:
            raise
        from price_resolver import resolve_prices
        if provider is resolve_prices:
            return pd.DataFrame(), {}
        try:
            res = resolve_prices(tickers, start_date, end_date, allow_partial=True)
        except RuntimeError:
            return pd.DataFrame(), {}
    if res is None:
        return pd.DataFrame(), {}
    px_df, curr_map = res
    return (px_df if px_df is not None else pd.DataFrame()), dict(curr_map or {})


def _sanitize_weights_16(weights_16) -> np.ndarray:
    """
    Sanitize a 16-element factor weight vector identically to Wave 2 `run_financial_engine`:
    non-negative, finite, max-weight scaled, with <= 1e-12 total-weight guard falling back to uniform 1/16.
    """
    if weights_16 is None:
        return np.full(NUM_INDICATORS, 1.0 / NUM_INDICATORS, dtype=np.float64)
    try:
        seq = list(weights_16)
    except TypeError:
        return np.full(NUM_INDICATORS, 1.0 / NUM_INDICATORS, dtype=np.float64)
    if len(seq) != NUM_INDICATORS:
        return np.full(NUM_INDICATORS, 1.0 / NUM_INDICATORS, dtype=np.float64)
    raw = [_scalar_float(w, 0.0) for w in seq]
    w_arr = np.array([w if (math.isfinite(w) and w >= 0.0) else 0.0 for w in raw], dtype=np.float64)
    max_w = float(np.max(w_arr)) if len(w_arr) else 0.0
    if max_w <= 0.0:
        return np.full(NUM_INDICATORS, 1.0 / NUM_INDICATORS, dtype=np.float64)
    scaled_w = w_arr / max_w
    scaled_total = float(np.sum(scaled_w))
    if (not math.isfinite(scaled_total)) or scaled_total <= 0.0 or (max_w < 1.0 and (scaled_total * max_w) <= 1e-12):
        return np.full(NUM_INDICATORS, 1.0 / NUM_INDICATORS, dtype=np.float64)
    return scaled_w / scaled_total


def _compute_weighted_pillars(ind_vec_16: np.ndarray, w_norm: np.ndarray, decimals: int = 2) -> dict[str, float]:
    """Compute 5-pillar scores from an unrounded 16-indicator vector weighted by active `w_norm`."""
    pillars = {}
    for p_name, p_cols in FACTOR_PILLARS.items():
        idxs = [INDICATOR_INDEX[c] for c in p_cols]
        p_vals = np.asarray(ind_vec_16[idxs], dtype=np.float64)
        p_w = np.asarray(w_norm[idxs], dtype=np.float64)
        pw_sum = float(np.sum(p_w))
        if pw_sum > 1e-12:
            val = float(np.dot(p_vals, p_w) / pw_sum)
        else:
            val = float(np.mean(p_vals)) if len(p_vals) else 0.0
        pillars[p_name] = _scalar_float(round(val, decimals), 50.0)
    return pillars


# ─── Date & Window Helpers ────────────────────────────────────────────────────

def resolve_window_bounds(
    inception_date: pd.Timestamp,
    end_date: pd.Timestamp,
    window: str = "ALL",
    custom_start=None,
    custom_end=None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Resolve (t0, t1) slice bounds for a preset window or custom [start, end] range."""
    inc = _to_naive_ts(inception_date)
    t1 = _to_naive_ts(custom_end) if custom_end is not None else _to_naive_ts(end_date)
    if t1 < inc:
        t1 = inc

    if custom_start is not None:
        t0 = max(inc, _to_naive_ts(custom_start))
        return (min(t0, t1), t1)

    w = str(window or "ALL").upper().strip()
    if w == "1M":
        t0 = t1 - pd.DateOffset(months=1)
    elif w == "3M":
        t0 = t1 - pd.DateOffset(months=3)
    elif w == "6M":
        t0 = t1 - pd.DateOffset(months=6)
    elif w == "YTD":
        t0 = pd.Timestamp(year=t1.year, month=1, day=1)
    elif w == "1Y":
        t0 = t1 - pd.DateOffset(years=1)
    elif w == "3Y":
        t0 = t1 - pd.DateOffset(years=3)
    elif w == "5Y":
        t0 = t1 - pd.DateOffset(years=5)
    else:
        t0 = inc

    t0 = max(inc, _to_naive_ts(t0))
    return (min(t0, t1), t1)


# ─── MWR / XIRR Root-Finding Engine ───────────────────────────────────────────

def compute_xirr(cash_flows: list[tuple[pd.Timestamp, float]], guess: float = 0.10) -> float | None:
    """
    Compute annualized Internal Rate of Return (XIRR) over irregularly spaced dated cash flows.
    Convention:
      - Contributions into the portfolio are NEGATIVE (CF < 0).
      - Withdrawals and terminal portfolio valuation are POSITIVE (CF > 0).
    Solves: sum_k [ CF_k / (1 + r)^((d_k - d_0) / 365.0) ] = 0
    Uses Newton-Raphson with analytical derivative and bracketed bisection fallback.
    Returns `None` when undefined or genuinely unbounded/non-convergent within [-99.9%, +10,000%].
    """
    if not cash_flows or len(cash_flows) < 2:
        return None

    # Aggregate cash flows occurring on the exact same calendar date
    by_date: dict[pd.Timestamp, float] = {}
    for dt, amt in cash_flows:
        ts = _to_naive_ts(dt)
        by_date[ts] = by_date.get(ts, 0.0) + _scalar_float(amt)

    dates = sorted(by_date.keys())
    amounts = np.array([by_date[d] for d in dates], dtype=np.float64)

    # Filter out zero entries
    nonzero = np.abs(amounts) > 1e-9
    if nonzero.sum() < 2:
        return None
    amounts = amounts[nonzero]
    dates = [d for d, keep in zip(dates, nonzero) if keep]

    # XIRR requires at least one negative and one positive cash flow
    if not (np.any(amounts < 0.0) and np.any(amounts > 0.0)):
        return None

    d0 = dates[0]
    years = np.array([(d - d0).days / CALENDAR_DAYS_PER_YEAR for d in dates], dtype=np.float64)
    if np.max(years) <= 0.0:
        return None

    def _npv_and_deriv(r: float) -> tuple[float, float]:
        base = 1.0 + r
        if base <= 1e-6:
            return float("inf"), 0.0
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            disc = np.power(base, -years)
            f_val = float(np.dot(amounts, disc))
            df_val = float(np.dot(amounts, -years * disc / base))
        return f_val, df_val

    # 1. Newton-Raphson iterations
    r = float(guess)
    for _ in range(80):
        f_val, df_val = _npv_and_deriv(r)
        if math.isfinite(f_val) and abs(f_val) < 1e-7:
            return _scalar_float(r)
        if (not math.isfinite(df_val)) or abs(df_val) < 1e-12:
            break
        step = f_val / df_val
        if not math.isfinite(step):
            break
        r_next = r - step
        if r_next <= -0.9999:
            r_next = max(-0.9999, (r - 0.9999) * 0.5)
        elif r_next > 100.0:
            r_next = min(100.0, r + 5.0)
        if abs(r_next - r) < 1e-9:
            f_next, _ = _npv_and_deriv(r_next)
            if math.isfinite(f_next) and abs(f_next) < 1e-7:
                return _scalar_float(r_next)
            break
        r = r_next

    # 2. Bracketed Bisection Fallback over [-0.999, 100.0]
    grid = [-0.999, -0.99, -0.90, -0.75, -0.50, -0.25, 0.0, 0.10, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    vals = [_npv_and_deriv(g)[0] for g in grid]
    lo, hi, f_lo = None, None, None
    for i in range(len(grid) - 1):
        vi, vn = vals[i], vals[i + 1]
        if math.isfinite(vi) and vi == 0.0:
            return _scalar_float(grid[i])
        if math.isfinite(vi) and math.isfinite(vn) and ((vi < 0.0 < vn) or (vi > 0.0 > vn)):
            lo, hi = grid[i], grid[i + 1]
            f_lo = vi
            break

    if lo is None or hi is None or f_lo is None:
        return None

    mid = 0.5 * (lo + hi)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        f_mid, _ = _npv_and_deriv(mid)
        if math.isfinite(f_mid) and abs(f_mid) < 1e-7:
            return _scalar_float(mid)
        if (hi - lo) < 1e-10:
            return _scalar_float(mid) if (math.isfinite(f_mid) and abs(f_mid) < 1e-7) else None
        if not math.isfinite(f_mid):
            return None
        if (f_lo < 0.0 and f_mid < 0.0) or (f_lo > 0.0 and f_mid > 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid

    f_final, _ = _npv_and_deriv(mid)
    return _scalar_float(mid) if (math.isfinite(f_final) and abs(f_final) < 1e-7) else None


def _modified_dietz_capital_base(
    v_start: float,
    dated_external_flows: pd.Series,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
) -> tuple[float, float]:
    """
    Compute `(total_cf, capital_base)` for Modified Dietz over `[t0, t1]`.
    When `v_start <= 1e-9` (inception or post-liquidation empty opening period), anchors the
    time-weighting window at the first positive cash-flow date so capital is never diluted across empty days.
    """
    cf_s = dated_external_flows.loc[t0:t1]
    if cf_s.empty:
        return 0.0, float(v_start) if v_start > 1e-9 else 0.0

    if v_start <= 1e-9:
        pos_idx = cf_s.index[cf_s > 1e-9]
        if len(pos_idx) == 0:
            return float(cf_s.sum()), 0.0
        eff_start = pos_idx[0]
        cf_s = cf_s.loc[eff_start:t1]
        cf_vals = cf_s.to_numpy(dtype=np.float64)
        total_cf = float(np.sum(cf_vals))
        span_days = float((t1 - eff_start).days)
        if span_days <= 0.0:
            day_offsets = np.ones(len(cf_s), dtype=np.float64)
        else:
            day_offsets = np.array([(t1 - d).days / span_days for d in cf_s.index], dtype=np.float64)
    else:
        total_days = max(1.0, float((t1 - t0).days))
        cf_vals = cf_s.to_numpy(dtype=np.float64)
        total_cf = float(np.sum(cf_vals))
        day_offsets = np.array([(t1 - d).days / total_days for d in cf_s.index], dtype=np.float64)

    weighted_cf = float(np.dot(cf_vals, day_offsets))
    denom = v_start + weighted_cf
    if denom <= 1e-9:
        denom = max(v_start + float(np.sum(np.maximum(0.0, cf_vals))), 0.0)
    return total_cf, float(denom)


def compute_modified_dietz_return(
    v_start: float,
    v_end: float,
    dated_external_flows: pd.Series,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
) -> float:
    """
    Compute total Money-Weighted Return (Modified Dietz) over [t0, t1]:
      R_Dietz = (V_end - V_start - sum(CF)) / (V_start + sum(w_t * CF_t))
    where w_t = (t1 - t) / (t1 - t0), and when V_start == 0 the window anchors at the first positive CF.
    """
    total_cf, denom = _modified_dietz_capital_base(v_start, dated_external_flows, t0, t1)
    if denom <= 1e-9:
        return 0.0
    return _scalar_float((v_end - v_start - total_cf) / denom)


# ─── Vectorized Daily Time-Series Reconstruction Engine ──────────────────────

class PortfolioAnalytics:
    """
    Vectorized daily time-series reconstruction, TWR/XIRR performance attribution,
    and multi-asset benchmark comparison engine built on top of `PortfolioLedger`.
    """

    def __init__(
        self,
        ledger: PortfolioLedger,
        price_provider=None,
        macro_provider=None,
    ):
        self.ledger = ledger
        self._has_custom_price_provider = price_provider is not None
        if price_provider is None:
            from price_resolver import resolve_prices as price_provider
        self.price_provider = price_provider
        self.macro_provider = macro_provider or ledger.macro_provider
        self._lock = threading.RLock()
        self._cached_daily_series: OrderedDict = OrderedDict()
        self._cached_daily_series_ts: dict = {}
        self._cached_slices: OrderedDict = OrderedDict()
        self._cached_slices_ts: dict = {}
        self._cached_quant_dna: OrderedDict = OrderedDict()
        self._cached_quant_dna_ts: dict = {}

    def invalidate_cache(self):
        """Invalidate memoized daily time series when the underlying ledger mutates."""
        with self._lock:
            self._cached_daily_series.clear()
            self._cached_daily_series_ts.clear()
            self._cached_slices.clear()
            self._cached_slices_ts.clear()
            self._cached_quant_dna.clear()
            self._cached_quant_dna_ts.clear()
        _release_arrow_memory()

    def _compute_cumulative_net_realized_tax_series(
        self,
        daily_grid: pd.DatetimeIndex,
        t_end_str: str,
    ) -> np.ndarray:
        """
        Compute cumulative daily net Section 92 realized CGT (ILS) in a single O(N_realized)
        chronological pass grouped by tax year (matching `ledger.tax_summary()` with zero per-day FIFO replays).
        """
        n_days = len(daily_grid)
        if n_days == 0:
            return np.zeros(0, dtype=np.float64)

        rl_df = self.ledger.realized_lots()
        if rl_df.empty:
            return np.zeros(n_days, dtype=np.float64)

        rl_sub = rl_df[rl_df["sell_date"].astype(str) <= t_end_str].copy()
        if rl_sub.empty:
            return np.zeros(n_days, dtype=np.float64)

        rl_sub["sell_ts"] = pd.to_datetime(rl_sub["sell_date"]).dt.normalize()
        rl_sub["tax_year"] = rl_sub["tax_year"].astype(int)
        rl_sub["gain_pos"] = np.maximum(0.0, rl_sub["real_gain_ils"].to_numpy(dtype=np.float64))
        rl_sub["loss_pos"] = np.maximum(0.0, -rl_sub["real_loss_ils"].to_numpy(dtype=np.float64))

        daily_agg = (
            rl_sub.groupby(["tax_year", "sell_ts"], as_index=False)[["gain_pos", "loss_pos"]]
            .sum()
            .sort_values(["tax_year", "sell_ts"], kind="mergesort")
        )

        div_gross_by_year: dict[int, float] = {}
        if self.ledger.offset_dividends:
            div_df = self.ledger.dividends()
            if not div_df.empty:
                div_sub = div_df[div_df["date"].astype(str) <= t_end_str]
                if not div_sub.empty:
                    div_gross_by_year = {
                        int(y): float(v)
                        for y, v in div_sub.groupby(div_sub["tax_year"].astype(int))["gross_ils"].sum().items()
                    }

        event_years = sorted(set(daily_agg["tax_year"].tolist()) | set(div_gross_by_year.keys()))
        cum_tax_by_date: dict[pd.Timestamp, float] = {}
        carry = 0.0
        cum_tax_prior_years = 0.0
        carry_fwd = bool(self.ledger.carry_forward_losses)
        offset_div = bool(self.ledger.offset_dividends)

        for y in event_years:
            carry_in = carry if carry_fwd else 0.0
            yr_rows = daily_agg[daily_agg["tax_year"] == y]
            ytd_gains = 0.0
            ytd_losses = 0.0
            for row in yr_rows.itertuples(index=False):
                ytd_gains += float(row.gain_pos)
                ytd_losses += float(row.loss_pos)
                shield_cur = min(ytd_gains, ytd_losses)
                shield_carry = min(ytd_gains - shield_cur, carry_in)
                taxable_ytd = max(0.0, ytd_gains - shield_cur - shield_carry)
                cum_tax_by_date[row.sell_ts] = cum_tax_prior_years + CAPITAL_GAINS_TAX_RATE * taxable_ytd

            shield_cur_eoy = min(ytd_gains, ytd_losses)
            shield_carry_eoy = min(ytd_gains - shield_cur_eoy, carry_in)
            taxable_eoy = max(0.0, ytd_gains - shield_cur_eoy - shield_carry_eoy)
            leftover_cur = ytd_losses - shield_cur_eoy
            div_offset = min(leftover_cur, div_gross_by_year.get(y, 0.0)) if offset_div else 0.0
            leftover_cur -= div_offset
            carry = (carry_in - shield_carry_eoy + leftover_cur) if carry_fwd else 0.0
            cum_tax_prior_years += CAPITAL_GAINS_TAX_RATE * taxable_eoy

        if not cum_tax_by_date:
            return np.zeros(n_days, dtype=np.float64)

        tax_s = pd.Series(cum_tax_by_date, dtype="float64").sort_index()
        tax_aligned = tax_s.reindex(tax_s.index.union(daily_grid)).sort_index().ffill().fillna(0.0).reindex(daily_grid)
        return tax_aligned.to_numpy(dtype=np.float64)

    def build_daily_series(self, end_date=None, cash_mode: str = "auto") -> pd.DataFrame:
        """
        Reconstruct a continuous daily portfolio time-series DataFrame from the first
        transaction date through `end_date` in both `USD` and `ILS`.

        cash_mode:
          - 'auto': explicit cash if any CASH_DEPOSIT/WITHDRAWAL exists, else implicit
          - 'explicit': forces explicit cash accounting
          - 'implicit': forces implicit invested-equity accounting
        """
        today_ts = pd.Timestamp.now().normalize()
        end_norm = _to_naive_ts(end_date) if end_date is not None else None
        end_ts_key = end_norm.strftime("%Y-%m-%d") if end_norm is not None else "latest"
        day_bucket = today_ts.strftime("%Y-%m-%d") if (end_norm is None or end_norm >= today_ts - pd.Timedelta(days=7)) else "hist"
        mut_ver = getattr(self.ledger, "_mutation_version", -1)
        tx_count = len(self.ledger._tx) if hasattr(self.ledger, "_tx") else -1
        cache_key = (
            mut_ver,
            tx_count,
            end_ts_key,
            str(cash_mode).lower(),
            day_bucket,
            id(self.price_provider),
            id(self.macro_provider),
        )
        now = time.time()
        with self._lock:
            cached = self._cached_daily_series.get(cache_key)
            cached_ts = self._cached_daily_series_ts.get(cache_key, 0.0)
            if cached is not None and (now - cached_ts) < _ANALYTICS_CACHE_TTL:
                self._cached_daily_series.move_to_end(cache_key)
                return cached.copy()

        tx_df = self.ledger.transactions()
        if tx_df.empty:
            return pd.DataFrame()

        t_start = _to_naive_ts(tx_df["date"].min())
        t_end = end_norm if end_norm is not None else max(_to_naive_ts(tx_df["date"].max()), today_ts)
        if t_end < t_start:
            t_end = t_start
        t_end_str = t_end.strftime("%Y-%m-%d")

        tx_in_range = tx_df[tx_df["date"] <= t_end_str].copy()
        if tx_in_range.empty:
            return pd.DataFrame()

        daily_grid = pd.date_range(t_start, t_end, freq="D")
        n_days = len(daily_grid)

        # 1. Resolve Macro Series (USD_ILS, IL_CPI) on continuous daily grid
        macro_df = self.macro_provider(t_start, t_end)
        if macro_df is None or macro_df.empty:
            raise RuntimeError("macro_provider returned no USD_ILS / IL_CPI data.")
        macro_aligned = (
            macro_df.reindex(macro_df.index.union(daily_grid))
            .sort_index()
            .ffill()
            .reindex(daily_grid)
            .fillna(0.0)
        )
        fx_vec = macro_aligned["USD_ILS"].to_numpy(dtype=np.float64)
        cpi_vec = macro_aligned["IL_CPI"].to_numpy(dtype=np.float64)
        safe_fx = np.where(fx_vec > 1e-9, fx_vec, 1.0)
        fx0 = float(fx_vec[0])

        # 2. Canonical chronological ordering (Pass B heuristic split-scaling removed per Wave 4B/5)
        tx_sorted = sort_transactions_chronologically(tx_in_range, tie_breaker="tx_id")
        tx_sorted["tx_date"] = pd.to_datetime(tx_sorted["date"]).dt.normalize()

        sec_tx = tx_sorted[tx_sorted["tx_type"].isin(["BUY", "SELL"])].copy()
        sec_tickers = sorted(sec_tx["ticker"].unique().tolist()) if not sec_tx.empty else []
        ticker_to_col = {t: idx for idx, t in enumerate(sec_tickers)}

        if sec_tickers:
            px_df, curr_map = _call_price_provider(self.price_provider, sec_tickers, t_start, t_end, allow_partial=True)
            for t in sec_tickers:
                if t not in curr_map:
                    curr_map[t] = "ILS" if t.endswith(".TA") else "USD"

            if not px_df.empty:
                px_raw = px_df.reindex(daily_grid).reindex(columns=sec_tickers).astype(np.float64)
            else:
                px_raw = pd.DataFrame(np.nan, index=daily_grid, columns=sec_tickers, dtype=np.float64)

            px_raw = px_raw.where(px_raw > 0.0, np.nan)
            px_mkt = px_raw.ffill()

            # Unpriced-ticker fallback via Wave 4B `fallback_execution_price()` (exact parity with Ledger snapshot)
            for t in sec_tickers:
                t_tx = sec_tx[sec_tx["ticker"] == t]
                if t_tx.empty:
                    continue
                first_tx_ts = t_tx["tx_date"].min()
                if px_mkt.loc[first_tx_ts:, t].isna().any():
                    exec_s = pd.Series(np.nan, index=daily_grid, dtype=np.float64)
                    for dt_val in sorted(t_tx["tx_date"].unique()):
                        dt_ts = pd.Timestamp(dt_val).normalize()
                        fb_px = fallback_execution_price(t_tx, t, dt_ts.strftime("%Y-%m-%d"))
                        if fb_px > 0.0 and dt_ts in exec_s.index:
                            exec_s.at[dt_ts] = fb_px
                    px_mkt[t] = px_mkt[t].combine_first(exec_s.ffill())

            px_aligned = px_mkt.fillna(0.0)[sec_tickers].astype(np.float64)
            is_usd_mask = np.array([curr_map.get(t, "USD") == "USD" for t in sec_tickers], dtype=bool)

            # Authoritative split alignment (hydrated once per ticker on default provider; offline otherwise)
            try:
                from price_resolver import get_cached_splits, resolve_prices as _default_resolve_px, resolve_splits
                if self.price_provider is _default_resolve_px:
                    split_events = resolve_splits(sec_tickers, local_only=False)
                else:
                    split_events = get_cached_splits(sec_tickers)
                if split_events:
                    tx_sorted = align_pre_split_dataframe(tx_sorted, px_df=px_aligned, split_events=split_events)
                    tx_sorted["tx_date"] = pd.to_datetime(tx_sorted["date"]).dt.normalize()
                    sec_tx = tx_sorted[tx_sorted["tx_type"].isin(["BUY", "SELL"])].copy()
            except Exception:
                pass
        else:
            px_aligned = pd.DataFrame(index=daily_grid)
            is_usd_mask = np.array([], dtype=bool)

        # 3. Chronological 3-Bucket Capital Engine Replay (exact parity with PortfolioLedger._replay)
        mode_clean = str(cash_mode or "auto").strip().lower()
        has_explicit_cash_tx = bool(tx_sorted["tx_type"].isin(CASH_TX_TYPES).any())
        if mode_clean == "auto":
            effective_cash_mode = "explicit" if has_explicit_cash_tx else "implicit"
        elif mode_clean in ("explicit", "implicit"):
            effective_cash_mode = mode_clean
        else:
            effective_cash_mode = "explicit" if has_explicit_cash_tx else "implicit"

        tx_by_day = {}
        for r in tx_sorted.itertuples(index=False):
            tx_by_day.setdefault(r.tx_date, []).append(r)

        avail_cash = {"USD": 0.0, "ILS": 0.0}
        cum_invested = {"USD": 0.0, "ILS": 0.0}
        cum_withdrawn = {"USD": 0.0, "ILS": 0.0}
        open_qty: dict[str, float] = {}
        qty_deltas_arr = np.zeros((n_days, len(sec_tickers)), dtype=np.float64)

        cash_bal_usd = np.zeros(n_days, dtype=np.float64)
        cash_bal_ils = np.zeros(n_days, dtype=np.float64)
        cash_bal_const_fx_ils = np.zeros(n_days, dtype=np.float64)

        ext_inflow_usd = np.zeros(n_days, dtype=np.float64)
        ext_inflow_ils = np.zeros(n_days, dtype=np.float64)
        ext_inflow_const_fx_ils = np.zeros(n_days, dtype=np.float64)

        withdrawal_usd = np.zeros(n_days, dtype=np.float64)
        withdrawal_ils = np.zeros(n_days, dtype=np.float64)
        withdrawal_const_fx_ils = np.zeros(n_days, dtype=np.float64)

        eq_cf_usd = np.zeros(n_days, dtype=np.float64)
        eq_cf_ils = np.zeros(n_days, dtype=np.float64)
        eq_cf_const_fx_ils = np.zeros(n_days, dtype=np.float64)
        eq_inflow_usd = np.zeros(n_days, dtype=np.float64)
        eq_inflow_ils = np.zeros(n_days, dtype=np.float64)
        eq_inflow_const_fx_ils = np.zeros(n_days, dtype=np.float64)
        eq_wdr_usd = np.zeros(n_days, dtype=np.float64)
        eq_wdr_ils = np.zeros(n_days, dtype=np.float64)

        usd_cash_eod = np.zeros(n_days, dtype=np.float64)

        cum_div_usd = np.zeros(n_days, dtype=np.float64)
        cum_div_ils = np.zeros(n_days, dtype=np.float64)
        cum_div_const_fx_ils = np.zeros(n_days, dtype=np.float64)

        fee_day_ils = np.zeros(n_days, dtype=np.float64)
        exp_fee_day_ils = np.zeros(n_days, dtype=np.float64)
        imp_fee_day_ils = np.zeros(n_days, dtype=np.float64)
        div_wh_day_ils = np.zeros(n_days, dtype=np.float64)

        tot_div_usd = 0.0
        tot_div_ils = 0.0
        tot_div_const_fx_ils = 0.0

        for day_idx, d_ts in enumerate(daily_grid):
            fx_t = float(safe_fx[day_idx])
            day_txs = tx_by_day.get(d_ts, [])

            day_inflow_usd = 0.0
            day_inflow_ils = 0.0
            day_wdr_usd = 0.0
            day_wdr_ils = 0.0

            day_eq_buy_usd = 0.0
            day_eq_buy_ils = 0.0
            day_eq_sell_usd = 0.0
            day_eq_sell_ils = 0.0
            day_div_usd = 0.0
            day_div_ils = 0.0

            for r in day_txs:
                cur = r.currency
                q = float(r.quantity)
                p = float(r.price)
                fee = float(r.fee)
                tt = r.tx_type
                conv = fx_t if cur == "USD" else 1.0
                fee_ils = fee * conv
                fee_day_ils[day_idx] += fee_ils

                if tt == "CASH_DEPOSIT":
                    net_dep = max(0.0, q - fee)
                    eff_dep_fee = max(0.0, q - net_dep)
                    avail_cash[cur] += net_dep
                    cum_invested[cur] += q
                    exp_fee_day_ils[day_idx] += eff_dep_fee * conv
                    if cur == "USD":
                        day_inflow_usd += q
                    else:
                        day_inflow_ils += q

                elif tt == "CASH_WITHDRAWAL":
                    debit = q + fee
                    shortfall = sweep_available_cash(avail_cash, cur, debit, fx_t)
                    swept = max(0.0, debit - shortfall)
                    actual_wdr = max(0.0, swept - fee)
                    eff_wdr_fee = max(0.0, swept - actual_wdr)
                    cum_withdrawn[cur] += actual_wdr
                    exp_fee_day_ils[day_idx] += eff_wdr_fee * conv
                    if cur == "USD":
                        day_wdr_usd += actual_wdr
                    else:
                        day_wdr_ils += actual_wdr

                elif tt == "SELL":
                    t_sym = r.ticker
                    held = open_qty.get(t_sym, 0.0)
                    actual_sell_qty = held if is_sell_rounding_dust(q, held) else q
                    open_qty[t_sym] = max(0.0, held - actual_sell_qty)
                    if t_sym in ticker_to_col:
                        qty_deltas_arr[day_idx, ticker_to_col[t_sym]] -= actual_sell_qty
                    net_proceeds = max(0.0, actual_sell_qty * p - fee)
                    avail_cash[cur] += net_proceeds
                    exp_fee_day_ils[day_idx] += fee_ils
                    imp_fee_day_ils[day_idx] += fee_ils
                    if cur == "USD":
                        day_eq_sell_usd += net_proceeds
                    else:
                        day_eq_sell_ils += net_proceeds

                elif tt == "DIVIDEND":
                    gross_native = q * p
                    withholding_native = DIVIDEND_WITHHOLDING_RATE * gross_native
                    withholding_ils = withholding_native * conv
                    net_div = max(0.0, gross_native - withholding_native - fee)
                    avail_cash[cur] += net_div
                    div_wh_day_ils[day_idx] += withholding_ils
                    exp_fee_day_ils[day_idx] += fee_ils
                    imp_fee_day_ils[day_idx] += fee_ils
                    if cur == "USD":
                        day_div_usd += net_div
                        tot_div_usd += net_div
                        tot_div_ils += net_div * fx_t
                        tot_div_const_fx_ils += net_div * fx0
                    else:
                        day_div_ils += net_div
                        tot_div_usd += net_div / fx_t
                        tot_div_ils += net_div
                        tot_div_const_fx_ils += net_div

                elif tt == "BUY":
                    t_sym = r.ticker
                    open_qty[t_sym] = open_qty.get(t_sym, 0.0) + q
                    if t_sym in ticker_to_col:
                        qty_deltas_arr[day_idx, ticker_to_col[t_sym]] += q
                    cost = q * p + fee
                    exp_fee_day_ils[day_idx] += fee_ils
                    imp_fee_day_ils[day_idx] += fee_ils
                    if cur == "USD":
                        day_eq_buy_usd += cost
                    else:
                        day_eq_buy_ils += cost
                    shortfall = sweep_available_cash(avail_cash, cur, cost, fx_t)
                    if shortfall > QTY_EPSILON:
                        cum_invested[cur] += shortfall
                        if cur == "USD":
                            day_inflow_usd += shortfall
                        else:
                            day_inflow_ils += shortfall

            # End of day t balances (available cash is strictly >= 0)
            cash_bal_usd[day_idx] = max(0.0, avail_cash["USD"] + (avail_cash["ILS"] / fx_t))
            cash_bal_ils[day_idx] = max(0.0, (avail_cash["USD"] * fx_t) + avail_cash["ILS"])
            cash_bal_const_fx_ils[day_idx] = max(0.0, (avail_cash["USD"] * fx0) + avail_cash["ILS"])

            ext_inflow_usd[day_idx] = day_inflow_usd + (day_inflow_ils / fx_t)
            ext_inflow_ils[day_idx] = (day_inflow_usd * fx_t) + day_inflow_ils
            ext_inflow_const_fx_ils[day_idx] = (day_inflow_usd * fx0) + day_inflow_ils

            withdrawal_usd[day_idx] = day_wdr_usd + (day_wdr_ils / fx_t)
            withdrawal_ils[day_idx] = (day_wdr_usd * fx_t) + day_wdr_ils
            withdrawal_const_fx_ils[day_idx] = (day_wdr_usd * fx0) + day_wdr_ils

            net_eq_trade_usd = (day_eq_buy_usd - day_eq_sell_usd) + ((day_eq_buy_ils - day_eq_sell_ils) / fx_t)
            net_eq_trade_ils = ((day_eq_buy_usd - day_eq_sell_usd) * fx_t) + (day_eq_buy_ils - day_eq_sell_ils)
            net_eq_trade_const_fx = ((day_eq_buy_usd - day_eq_sell_usd) * fx0) + (day_eq_buy_ils - day_eq_sell_ils)

            div_tot_day_usd = day_div_usd + (day_div_ils / fx_t)
            div_tot_day_ils = (day_div_usd * fx_t) + day_div_ils
            div_tot_day_const_fx = (day_div_usd * fx0) + day_div_ils

            eq_cf_usd[day_idx] = net_eq_trade_usd - div_tot_day_usd
            eq_cf_ils[day_idx] = net_eq_trade_ils - div_tot_day_ils
            eq_cf_const_fx_ils[day_idx] = net_eq_trade_const_fx - div_tot_day_const_fx

            eq_inflow_usd[day_idx] = max(0.0, net_eq_trade_usd)
            eq_inflow_ils[day_idx] = max(0.0, net_eq_trade_ils)
            eq_inflow_const_fx_ils[day_idx] = max(0.0, net_eq_trade_const_fx)
            eq_wdr_usd[day_idx] = max(0.0, -net_eq_trade_usd) + div_tot_day_usd
            eq_wdr_ils[day_idx] = max(0.0, -net_eq_trade_ils) + div_tot_day_ils

            usd_cash_eod[day_idx] = avail_cash["USD"]

            cum_div_usd[day_idx] = tot_div_usd
            cum_div_ils[day_idx] = tot_div_ils
            cum_div_const_fx_ils[day_idx] = tot_div_const_fx_ils

        if sec_tickers:
            holdings_arr = np.maximum(0.0, np.cumsum(qty_deltas_arr, axis=0))
            holdings_matrix = pd.DataFrame(holdings_arr, index=daily_grid, columns=sec_tickers)
            native_val_matrix = holdings_arr * px_aligned.to_numpy(dtype=np.float64)
            usd_tickers_val_usd = native_val_matrix[:, is_usd_mask].sum(axis=1) if is_usd_mask.any() else np.zeros(n_days)
            ils_tickers_val_ils = native_val_matrix[:, ~is_usd_mask].sum(axis=1) if (~is_usd_mask).any() else np.zeros(n_days)
            holdings_val_usd = usd_tickers_val_usd + (ils_tickers_val_ils / safe_fx)
            holdings_val_ils = (usd_tickers_val_usd * fx_vec) + ils_tickers_val_ils
            holdings_val_const_fx_ils = (usd_tickers_val_usd * fx0) + ils_tickers_val_ils
        else:
            holdings_matrix = pd.DataFrame(index=daily_grid)
            holdings_val_usd = np.zeros(n_days, dtype=np.float64)
            holdings_val_ils = np.zeros(n_days, dtype=np.float64)
            holdings_val_const_fx_ils = np.zeros(n_days, dtype=np.float64)
            usd_tickers_val_usd = np.zeros(n_days, dtype=np.float64)

        nav_usd = holdings_val_usd + cash_bal_usd
        nav_ils = holdings_val_ils + cash_bal_ils
        nav_const_fx_ils = holdings_val_const_fx_ils + cash_bal_const_fx_ils

        ext_cf_usd = ext_inflow_usd - withdrawal_usd
        ext_cf_ils = ext_inflow_ils - withdrawal_ils
        ext_cf_const_fx_ils = ext_inflow_const_fx_ils - withdrawal_const_fx_ils

        invested_cap_usd = np.cumsum(ext_inflow_usd)
        invested_cap_ils = np.cumsum(ext_inflow_ils)
        withdrawn_cap_usd = np.cumsum(withdrawal_usd)
        withdrawn_cap_ils = np.cumsum(withdrawal_ils)
        wealth_created_usd = (nav_usd + withdrawn_cap_usd) - invested_cap_usd
        wealth_created_ils = (nav_ils + withdrawn_cap_ils) - invested_cap_ils

        # 4. Vectorized Time-Weighted Return (TWR) Calculation — post-friction & pre-friction gross
        if effective_cash_mode == "implicit":
            mode_nav_usd, mode_nav_ils = holdings_val_usd, holdings_val_ils
            mode_inflow_usd, mode_inflow_ils = eq_inflow_usd, eq_inflow_ils
            mode_wdr_usd, mode_wdr_ils = eq_wdr_usd, eq_wdr_ils
            mode_cf_usd, mode_cf_ils = eq_cf_usd, eq_cf_ils
            usd_bucket_native = usd_tickers_val_usd
            mode_fee_day_ils = imp_fee_day_ils
        else:
            mode_nav_usd, mode_nav_ils = nav_usd, nav_ils
            mode_inflow_usd, mode_inflow_ils = ext_inflow_usd, ext_inflow_ils
            mode_wdr_usd, mode_wdr_ils = withdrawal_usd, withdrawal_ils
            mode_cf_usd, mode_cf_ils = ext_cf_usd, ext_cf_ils
            usd_bucket_native = usd_tickers_val_usd + usd_cash_eod
            mode_fee_day_ils = exp_fee_day_ils

        mode_friction_day_ils = mode_fee_day_ils + div_wh_day_ils

        twr_daily_usd, twr_cum_usd = self._compute_vectorized_twr(mode_nav_usd, mode_cf_usd, mode_inflow_usd)
        twr_daily_ils, twr_cum_ils = self._compute_vectorized_twr(mode_nav_ils, mode_cf_ils, mode_inflow_ils)
        twr_daily_const_fx, twr_cum_const_fx = self._compute_const_fx_twr(
            mode_nav_ils, mode_cf_ils, mode_inflow_ils, usd_bucket_native, fx_vec
        )

        # Pre-friction (pre-fee & pre-dividend-withholding) gross TWR for exact attribution without double-counting
        twr_daily_ils_gross, twr_cum_ils_gross = self._compute_vectorized_twr(
            mode_nav_ils, mode_cf_ils - mode_friction_day_ils, mode_inflow_ils
        )
        twr_daily_const_fx_gross, twr_cum_const_fx_gross = self._compute_const_fx_twr(
            mode_nav_ils, mode_cf_ils - mode_friction_day_ils, mode_inflow_ils, usd_bucket_native, fx_vec
        )

        # 5. Cumulative Fees, Dividend Withholding & Net Section 92 Realized CGT Series (O(N_realized))
        cum_fees_ils = np.cumsum(fee_day_ils)
        cum_mode_fees_ils = np.cumsum(mode_fee_day_ils)
        cum_div_wh_ils = np.cumsum(div_wh_day_ils)
        daily_realized_tax = self._compute_cumulative_net_realized_tax_series(daily_grid, t_end_str)

        out = pd.DataFrame(
            {
                "holdings_value_usd": holdings_val_usd,
                "holdings_value_ils": holdings_val_ils,
                "cash_balance_usd": cash_bal_usd,
                "cash_balance_ils": cash_bal_ils,
                "available_cash_usd": cash_bal_usd,
                "available_cash_ils": cash_bal_ils,
                "cumulative_dividends_usd": cum_div_usd,
                "cumulative_dividends_ils": cum_div_ils,
                "cumulative_dividend_withholding_ils": cum_div_wh_ils,
                "invested_capital_usd": invested_cap_usd,
                "invested_capital_ils": invested_cap_ils,
                "withdrawn_capital_usd": withdrawn_cap_usd,
                "withdrawn_capital_ils": withdrawn_cap_ils,
                "total_wealth_created_usd": wealth_created_usd,
                "total_wealth_created_ils": wealth_created_ils,
                "cost_basis_usd": invested_cap_usd,
                "cost_basis_ils": invested_cap_ils,
                "nav_usd": nav_usd,
                "nav_ils": nav_ils,
                "nav_const_fx_ils": nav_const_fx_ils,
                "external_inflow_usd": ext_inflow_usd,
                "external_inflow_ils": ext_inflow_ils,
                "withdrawal_usd": withdrawal_usd,
                "withdrawal_ils": withdrawal_ils,
                "external_cf_usd": ext_cf_usd,
                "external_cf_ils": ext_cf_ils,
                "external_cf_const_fx_ils": ext_cf_const_fx_ils,
                "twr_daily_usd": twr_daily_usd,
                "twr_daily_ils": twr_daily_ils,
                "twr_daily_const_fx": twr_daily_const_fx,
                "twr_daily_ils_gross": twr_daily_ils_gross,
                "twr_daily_const_fx_gross": twr_daily_const_fx_gross,
                "twr_cum_usd": twr_cum_usd,
                "twr_cum_ils": twr_cum_ils,
                "twr_cum_const_fx": twr_cum_const_fx,
                "twr_cum_ils_gross": twr_cum_ils_gross,
                "twr_cum_const_fx_gross": twr_cum_const_fx_gross,
                "cumulative_fees_ils": cum_fees_ils,
                "cumulative_mode_fees_ils": cum_mode_fees_ils,
                "cumulative_realized_tax_ils": daily_realized_tax,
                "mode_nav_usd": mode_nav_usd,
                "mode_nav_ils": mode_nav_ils,
                "mode_inflow_usd": mode_inflow_usd,
                "mode_inflow_ils": mode_inflow_ils,
                "mode_withdrawal_usd": mode_wdr_usd,
                "mode_withdrawal_ils": mode_wdr_ils,
                "mode_cf_usd": mode_cf_usd,
                "mode_cf_ils": mode_cf_ils,
                "usd_ils": fx_vec,
                "il_cpi": cpi_vec,
            },
            index=daily_grid,
        )
        out.index.name = "Date"
        out.attrs["effective_cash_mode"] = effective_cash_mode
        out.attrs["has_explicit_cash_flows"] = bool(has_explicit_cash_tx)
        cleaned_out = _clean_frame(out)
        with self._lock:
            self._last_holdings_matrix = holdings_matrix
            while len(self._cached_daily_series) >= 4:
                old_k, _ = self._cached_daily_series.popitem(last=False)
                self._cached_daily_series_ts.pop(old_k, None)
            self._cached_daily_series[cache_key] = cleaned_out.copy()
            self._cached_daily_series_ts[cache_key] = now
        return cleaned_out

    @staticmethod
    def _compute_vectorized_twr(nav: np.ndarray, ext_cf: np.ndarray, ext_inflow: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorized daily sub-period Time-Weighted Return (TWR):
          r_t = (V_t - V_{t-1} - CF_t) / (V_{t-1} + max(0.0, inflow_t))
          R_TWR,t = prod_{k=0..t}(1 + r_k) - 1
        """
        n = len(nav)
        if n == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        v_prev = np.empty(n, dtype=np.float64)
        v_prev[0] = 0.0
        if n > 1:
            v_prev[1:] = nav[:-1]

        inflow = ext_inflow if ext_inflow is not None else np.maximum(0.0, ext_cf)
        denom = v_prev + inflow
        numer = nav - v_prev - ext_cf
        safe_denom = np.where(denom > 1e-9, denom, 1.0)

        r_daily = np.where(denom > 1e-9, numer / safe_denom, 0.0)
        r_daily = np.nan_to_num(r_daily, nan=0.0, posinf=0.0, neginf=0.0)
        r_daily = np.clip(r_daily, -0.9999, 100.0)

        cum_growth = np.cumprod(1.0 + r_daily)
        twr_cum = cum_growth - 1.0
        return r_daily, twr_cum

    @staticmethod
    def _compute_const_fx_twr(
        nav_ils: np.ndarray,
        cf_ils: np.ndarray,
        inflow_ils: np.ndarray,
        usd_bucket_native: np.ndarray,
        fx_vec: np.ndarray,
        usd_bucket_flow: np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Slice-invariant pure-asset (local-currency) daily TWR in the ILS view:
          V_{t-1}^{reval} = V_{t-1} + U_{t-1} * (FX_t - FX_{t-1})
          r_t^{local}     = (V_t - V_{t-1}^{reval} - CF_t) / (V_{t-1}^{reval} + inflow_t)
        Revaluing overnight USD exposure at FX_t in BOTH numerator and denominator ensures
        0.00 bps drift on trade/dividend days with FX jumps.
        """
        del usd_bucket_flow  # retained strictly for backward-compatible signature
        n = len(nav_ils)
        if n == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

        v_prev = np.zeros(n, dtype=np.float64)
        u_prev = np.zeros(n, dtype=np.float64)
        fx_prev = np.empty(n, dtype=np.float64)
        fx_prev[0] = fx_vec[0]
        if n > 1:
            v_prev[1:] = nav_ils[:-1]
            u_prev[1:] = usd_bucket_native[:-1]
            fx_prev[1:] = fx_vec[:-1]

        v_prev_reval = v_prev + u_prev * (fx_vec - fx_prev)
        denom = v_prev_reval + inflow_ils
        numer = nav_ils - v_prev_reval - cf_ils
        safe_denom = np.where(denom > 1e-9, denom, 1.0)

        r_daily = np.where(denom > 1e-9, numer / safe_denom, 0.0)
        r_daily = np.nan_to_num(r_daily, nan=0.0, posinf=0.0, neginf=0.0)
        r_daily = np.clip(r_daily, -0.9999, 100.0)
        return r_daily, np.cumprod(1.0 + r_daily) - 1.0

    # ── Slicing, Rebasing, Attribution & Multi-Benchmark Engine ──────────────

    def analyze_slice(
        self,
        window: str = "ALL",
        start_date=None,
        end_date=None,
        view_currency: str = "ILS",
        benchmarks: list[str] = None,
        cash_mode: str = "auto",
    ) -> dict:
        """
        Slice the portfolio time-series to `[t0, t1]` (via preset `window` or custom `[start_date, end_date]`),
        rebase portfolio TWR and up to 3 benchmark tickers to `0.0%` (and base `100.0`) at `t0` in `view_currency`,
        run the What-If Cash-Flow Matched Opportunity Simulator, and compute full institutional risk KPIs.
        """
        view_cur = str(view_currency or "ILS").upper().strip()
        if view_cur not in ("USD", "ILS"):
            raise ValueError(f"view_currency must be 'USD' or 'ILS' (got {view_currency}).")

        today_ts = pd.Timestamp.now().normalize()
        end_norm = _to_naive_ts(end_date) if end_date is not None else None
        day_bucket = today_ts.strftime("%Y-%m-%d") if (end_norm is None or end_norm >= today_ts - pd.Timedelta(days=7)) else "hist"
        bench_tuple = tuple(str(b).upper().strip() for b in (benchmarks or []) if str(b).strip())[:3]
        mut_ver = getattr(self.ledger, "_mutation_version", -1)
        tx_count = len(self.ledger._tx) if hasattr(self.ledger, "_tx") else -1
        slice_cache_key = (
            mut_ver,
            tx_count,
            str(window),
            str(start_date),
            str(end_date),
            view_cur,
            bench_tuple,
            str(cash_mode),
            day_bucket,
            id(self.price_provider),
            id(self.macro_provider),
        )
        now = time.time()
        with self._lock:
            cached_slice = self._cached_slices.get(slice_cache_key)
            cached_slice_ts = self._cached_slices_ts.get(slice_cache_key, 0.0)
            if cached_slice is not None and (now - cached_slice_ts) < _ANALYTICS_CACHE_TTL:
                self._cached_slices.move_to_end(slice_cache_key)
                return cached_slice

        daily_df = self.build_daily_series(end_date=end_date, cash_mode=cash_mode)
        if daily_df.empty:
            return {"series": pd.DataFrame(), "kpis": {}, "attribution": {}, "what_if": {}}

        inception_ts = daily_df.index[0]
        full_end_ts = daily_df.index[-1]
        t0, t1 = resolve_window_bounds(inception_ts, full_end_ts, window=window, custom_start=start_date, custom_end=end_date)

        slice_df = daily_df.loc[t0:t1].copy()
        slice_grid = slice_df.index
        cur_lower = view_cur.lower()
        is_sub_slice = t0 > inception_ts
        t_prev = (t0 - pd.Timedelta(days=1)) if is_sub_slice else None

        active_nav_col = f"mode_nav_{cur_lower}"
        active_inflow_col = f"mode_inflow_{cur_lower}"
        active_wdr_col = f"mode_withdrawal_{cur_lower}"
        active_cf_col = f"mode_cf_{cur_lower}"
        twr_daily_col = f"twr_daily_{cur_lower}"
        twr_cum_col = f"twr_cum_{cur_lower}"

        # Unified measurement interval:
        #   - On window="ALL" (t0 == inception): base_growth = 1.0 (preserves Day-0 intraday P&L & fees).
        #   - On sub-slice (t0 > inception): rebase cleanly from prior close t0 - 1d.
        base_growth = (1.0 + float(daily_df.loc[t_prev, twr_cum_col])) if is_sub_slice else 1.0
        if abs(base_growth) < 1e-9:
            base_growth = 1.0
        rebased_port_twr = (1.0 + slice_df[twr_cum_col].to_numpy(dtype=np.float64)) / base_growth - 1.0
        rebased_port_index_100 = 100.0 * (1.0 + rebased_port_twr)

        # Underwater drawdown series anchored at >= 1.0
        growth_curve = 1.0 + rebased_port_twr
        running_peak = np.maximum(1.0, np.maximum.accumulate(growth_curve))
        safe_peak = np.where(running_peak > 1e-9, running_peak, 1.0)
        drawdown_series = np.where(running_peak > 1e-9, (growth_curve - running_peak) / safe_peak, 0.0)

        out_series = pd.DataFrame(
            {
                "nav": slice_df[active_nav_col].to_numpy(dtype=np.float64),
                "port_nav": slice_df[active_nav_col].to_numpy(dtype=np.float64),
                "holdings_value": slice_df[f"holdings_value_{cur_lower}"].to_numpy(dtype=np.float64),
                "cash_balance": slice_df[f"cash_balance_{cur_lower}"].to_numpy(dtype=np.float64),
                "available_cash": slice_df[f"cash_balance_{cur_lower}"].to_numpy(dtype=np.float64),
                "invested_capital": slice_df[f"invested_capital_{cur_lower}"].to_numpy(dtype=np.float64),
                "withdrawn_capital": slice_df[f"withdrawn_capital_{cur_lower}"].to_numpy(dtype=np.float64),
                "total_wealth_created": slice_df[f"total_wealth_created_{cur_lower}"].to_numpy(dtype=np.float64),
                "cost_basis": slice_df[f"invested_capital_{cur_lower}"].to_numpy(dtype=np.float64),
                "external_cf": slice_df[active_cf_col].to_numpy(dtype=np.float64),
                "external_inflow": slice_df[active_inflow_col].to_numpy(dtype=np.float64),
                "withdrawal": slice_df[active_wdr_col].to_numpy(dtype=np.float64),
                "portfolio_daily_return": slice_df[twr_daily_col].to_numpy(dtype=np.float64),
                "portfolio_twr_pct": rebased_port_twr * 100.0,
                "port_twr_rebased_pct": rebased_port_twr * 100.0,
                "portfolio_index_100": rebased_port_index_100,
                "portfolio_drawdown_pct": drawdown_series * 100.0,
                "port_drawdown_pct": drawdown_series * 100.0,
                "usd_ils": slice_df["usd_ils"].to_numpy(dtype=np.float64),
                "il_cpi": slice_df["il_cpi"].to_numpy(dtype=np.float64),
            },
            index=slice_grid,
        )
        out_series.index.name = "Date"

        # ── Multi-Benchmark Rebasing & Cash-Flow Matched What-If Simulator ───
        term_port_nav = float(slice_df[active_nav_col].iloc[-1]) if len(slice_df) else 0.0
        bench_list = list(bench_tuple)
        what_if_results = {}
        bench_unrealized_tax_view: dict[str, float] = {}
        primary_bench_daily_ret = None
        primary_bench_total_ret = 0.0
        primary_bench_ann_ret = 0.0
        n_cal_days_span = max(1, (t1 - t_prev).days if is_sub_slice else (t1 - t0).days)

        if bench_list:
            bench_fetch_start = t_prev if is_sub_slice else t0
            b_px_df, b_curr_map = _call_price_provider(self.price_provider, bench_list, bench_fetch_start, t1, allow_partial=True)
            bench_grid = daily_df.loc[bench_fetch_start:t1].index
            if not b_px_df.empty:
                b_px_full = b_px_df.reindex(bench_grid).ffill().fillna(0.0)
            else:
                b_px_full = pd.DataFrame(index=bench_grid)

            fx_full = daily_df.loc[bench_grid, "usd_ils"].to_numpy(dtype=np.float64)
            safe_fx_full = np.where(fx_full > 1e-9, fx_full, 1.0)
            fx_slice = slice_df["usd_ils"].to_numpy(dtype=np.float64)
            cpi_slice = slice_df["il_cpi"].to_numpy(dtype=np.float64)
            inflow_vec = slice_df[active_inflow_col].to_numpy(dtype=np.float64)
            wdr_vec = slice_df[active_wdr_col].to_numpy(dtype=np.float64)
            v_before_t0 = max(0.0, float(daily_df.loc[t_prev, active_nav_col])) if is_sub_slice else 0.0
            fx_prev_val = float(daily_df.loc[t_prev, "usd_ils"]) if is_sub_slice else 0.0
            cpi_prev_val = float(daily_df.loc[t_prev, "il_cpi"]) if is_sub_slice else 0.0

            for b_sym in bench_list:
                if b_sym not in b_px_full.columns:
                    continue
                b_native_full = b_px_full[b_sym].to_numpy(dtype=np.float64)
                b_cur = b_curr_map.get(b_sym, "ILS" if b_sym.endswith(".TA") else "USD")

                # Convert benchmark price into view_currency (masked division)
                if b_cur == view_cur:
                    b_view_full = b_native_full
                elif b_cur == "USD" and view_cur == "ILS":
                    b_view_full = b_native_full * fx_full
                else:
                    b_view_full = b_native_full / safe_fx_full

                if is_sub_slice:
                    b_view_prev = float(b_view_full[0])
                    b_native_prev = float(b_native_full[0])
                    b_view_px = b_view_full[1:]
                    b_native_slice = b_native_full[1:]
                else:
                    b_view_prev = 0.0
                    b_native_prev = 0.0
                    b_view_px = b_view_full
                    b_native_slice = b_native_full

                n_pts = len(b_view_px)
                if n_pts == 0:
                    continue

                # Determine valid anchor price without `p0 = 1.0` sentinel
                if is_sub_slice and b_view_prev > 1e-9:
                    p0 = b_view_prev
                    first_valid_idx = 0
                else:
                    pos_indices = np.flatnonzero(b_view_px > 1e-9)
                    if len(pos_indices) == 0:
                        continue
                    first_valid_idx = int(pos_indices[0])
                    p0 = float(b_view_px[first_valid_idx])

                b_rebased_ret = np.zeros(n_pts, dtype=np.float64)
                b_rebased_ret[first_valid_idx:] = (b_view_px[first_valid_idx:] / p0) - 1.0

                b_daily_ret = np.zeros(n_pts, dtype=np.float64)
                if is_sub_slice and b_view_prev > 1e-9:
                    b_daily_ret[0] = (b_view_px[0] - b_view_prev) / b_view_prev
                if n_pts > 1:
                    prev_p = b_view_px[:-1]
                    safe_prev = np.where(prev_p > 1e-9, prev_p, 1.0)
                    b_daily_ret[1:] = np.where(prev_p > 1e-9, (b_view_px[1:] - prev_p) / safe_prev, 0.0)

                out_series[f"bench_{b_sym}_twr_pct"] = b_rebased_ret * 100.0
                out_series[f"bench_{b_sym}_rebased_pct"] = b_rebased_ret * 100.0
                out_series[f"bench_{b_sym}_index_100"] = 100.0 * (1.0 + b_rebased_ret)

                if primary_bench_daily_ret is None:
                    primary_bench_daily_ret = b_daily_ret
                    primary_bench_total_ret = float(b_rebased_ret[-1])
                    n_years_slice = n_cal_days_span / CALENDAR_DAYS_PER_YEAR
                    primary_bench_ann_ret = float((1.0 + max(-0.9999, primary_bench_total_ret)) ** (1.0 / n_years_slice) - 1.0)

                # What-If Opportunity Simulator with clamped withdrawals & synthetic FIFO Section 88 tax lots
                cum_shares = np.zeros(n_pts, dtype=np.float64)
                curr_shares = 0.0
                bench_lots = deque()  # [qty, native_buy_px, fx_buy, cpi_buy]
                bench_dated_cfs: list[tuple[pd.Timestamp, float]] = []
                actual_inflow_sum = 0.0

                if is_sub_slice and v_before_t0 > 1e-9 and b_view_prev > 1e-9 and b_native_prev > 1e-9:
                    sh_seed = v_before_t0 / b_view_prev
                    curr_shares = sh_seed
                    actual_inflow_sum += v_before_t0
                    bench_lots.append([sh_seed, b_native_prev, fx_prev_val, cpi_prev_val])
                    bench_dated_cfs.append((t_prev, -v_before_t0))

                for i in range(n_pts):
                    p_i = float(b_view_px[i])
                    nat_i = float(b_native_slice[i])
                    act_in = 0.0
                    act_out = 0.0
                    if p_i > 1e-9 and nat_i > 1e-9:
                        if inflow_vec[i] > 1e-9:
                            sh_buy = inflow_vec[i] / p_i
                            curr_shares += sh_buy
                            act_in = float(inflow_vec[i])
                            bench_lots.append([sh_buy, nat_i, float(fx_slice[i]), float(cpi_slice[i])])
                        if wdr_vec[i] > 1e-9 and curr_shares > 1e-9:
                            sh_sell = min(curr_shares, wdr_vec[i] / p_i)
                            curr_shares = max(0.0, curr_shares - sh_sell)
                            act_out = sh_sell * p_i
                            rem_sell = sh_sell
                            while rem_sell > QTY_EPSILON and bench_lots:
                                head = bench_lots[0]
                                take = min(head[0], rem_sell)
                                head[0] -= take
                                rem_sell -= take
                                if head[0] <= QTY_EPSILON:
                                    bench_lots.popleft()
                    actual_inflow_sum += act_in
                    net_b_cf = act_in - act_out
                    if abs(net_b_cf) > 1e-9:
                        bench_dated_cfs.append((slice_grid[i], -net_b_cf))
                    cum_shares[i] = curr_shares

                what_if_nav = cum_shares * b_view_px
                out_series[f"what_if_{b_sym}_nav"] = what_if_nav

                term_bench_nav = float(what_if_nav[-1])
                bench_dated_cfs.append((t1, term_bench_nav))
                bench_xirr_ann = compute_xirr(bench_dated_cfs)
                bench_xirr_pct = _scalar_float(bench_xirr_ann * 100.0) if bench_xirr_ann is not None else None

                # Section 88 FX/CPI-adjusted liquidation tax for benchmark open lots at t1
                b_native_t1 = float(b_native_slice[-1])
                fx_t1 = float(fx_slice[-1])
                cpi_t1 = float(cpi_slice[-1])
                b_real_gains_ils = 0.0
                b_real_losses_ils = 0.0
                if bench_lots and b_native_t1 > 1e-9:
                    for lot_qty, lot_nat_px, lot_fx, lot_cpi in bench_lots:
                        if lot_qty <= QTY_EPSILON:
                            continue
                        if b_cur == "USD" and (lot_fx <= 0.0 or fx_t1 <= 0.0):
                            continue
                        if b_cur != "USD" and (lot_cpi <= 0.0 or cpi_t1 <= 0.0):
                            continue
                        m_lot = compute_israeli_lot_tax(
                            lot_qty, lot_nat_px, 0.0, b_native_t1, 0.0, b_cur, lot_fx, fx_t1, lot_cpi, cpi_t1
                        )
                        b_real_gains_ils += m_lot["real_gain_ils"]
                        b_real_losses_ils += m_lot["real_loss_ils"]
                b_tax_ils = CAPITAL_GAINS_TAX_RATE * max(0.0, b_real_gains_ils + b_real_losses_ils)
                bench_unrealized_tax_view[b_sym] = b_tax_ils if view_cur == "ILS" else (b_tax_ils / max(fx_t1, 1e-9))

                what_if_results[b_sym] = {
                    "benchmark": b_sym,
                    "currency": view_cur,
                    "terminal_benchmark_nav": _scalar_float(term_bench_nav),
                    "terminal_portfolio_nav": _scalar_float(term_port_nav),
                    "excess_value_created": _scalar_float(term_port_nav - term_bench_nav),
                    "total_invested": _scalar_float(max(0.0, actual_inflow_sum)),
                    "benchmark_twr_pct": _scalar_float(b_rebased_ret[-1] * 100.0),
                    "benchmark_xirr_pct": bench_xirr_pct,
                    "xirr_pct": bench_xirr_pct,
                }

        # ── MWR (XIRR & Modified Dietz) on the Slice (mode-consistent capital flows) ──
        dated_cfs: list[tuple[pd.Timestamp, float]] = []
        if is_sub_slice:
            v_start = float(daily_df.loc[t_prev, active_nav_col])
            if v_start > 1e-9:
                dated_cfs.append((t_prev, -v_start))
        else:
            v_start = 0.0

        inflow_s = slice_df[active_inflow_col]
        wdr_s = slice_df[active_wdr_col]

        for dt in slice_grid:
            net_ext = float(inflow_s.loc[dt]) - float(wdr_s.loc[dt])
            if abs(net_ext) > 1e-9:
                dated_cfs.append((dt, -net_ext))

        v_end = float(slice_df[active_nav_col].iloc[-1])
        dated_cfs.append((t1, v_end))

        xirr_annual = compute_xirr(dated_cfs)
        dietz_start = t_prev if is_sub_slice else t0
        mwr_dietz = compute_modified_dietz_return(v_start, v_end, slice_df[active_cf_col], dietz_start, t1)

        # ── Institutional Risk & Return KPIs ─────────────────────────────────
        kpis = self._compute_slice_kpis(
            slice_df=slice_df,
            rebased_port_twr=rebased_port_twr,
            drawdown_series=drawdown_series,
            twr_daily_col=twr_daily_col,
            xirr_annual=xirr_annual,
            mwr_dietz=mwr_dietz,
            primary_bench_daily_ret=primary_bench_daily_ret,
            primary_bench_ann_ret=primary_bench_ann_ret,
            primary_bench_total_ret=primary_bench_total_ret,
            t0=t0,
            t1=t1,
            view_currency=view_cur,
            is_sub_slice=is_sub_slice,
            t_prev=t_prev,
        )

        # ── FX & Tax Attribution Breakdown (ILS View) ────────────────────────
        attribution = self._compute_ils_attribution(daily_df, slice_df, t0, t1)

        # ── After-Tax Alternative Comparison Enrichment (Section 88 adjusted) ─
        last_fx = float(slice_df["usd_ils"].iloc[-1]) if len(slice_df) else 3.7
        port_unrealized_tax_ils = float(attribution.get("est_unrealized_tax_ils", 0.0) or 0.0)
        port_unrealized_tax_view = port_unrealized_tax_ils if view_cur == "ILS" else (port_unrealized_tax_ils / max(last_fx, 1e-9))
        term_port_after_tax = max(0.0, term_port_nav - port_unrealized_tax_view)

        for b_sym, b_dict in what_if_results.items():
            b_nav = float(b_dict.get("terminal_benchmark_nav", 0.0))
            b_unrealized_tax = float(bench_unrealized_tax_view.get(b_sym, 0.0))
            b_nav_after_tax = max(0.0, b_nav - b_unrealized_tax)
            b_dict["after_tax_terminal_benchmark_nav"] = _scalar_float(b_nav_after_tax)
            b_dict["after_tax_terminal_portfolio_nav"] = _scalar_float(term_port_after_tax)
            b_dict["after_tax_excess_value"] = _scalar_float(term_port_after_tax - b_nav_after_tax)

        cleaned_series = _clean_frame(out_series)
        eff_mode = str(daily_df.attrs.get("effective_cash_mode", "implicit"))
        has_explicit_cash = bool(daily_df.attrs.get("has_explicit_cash_flows", False))
        res_dict = {
            "window": window,
            "start_date": t0.strftime("%Y-%m-%d"),
            "end_date": t1.strftime("%Y-%m-%d"),
            "view_currency": view_cur,
            "cash_mode": eff_mode,
            "resolved_cash_mode": eff_mode,
            "has_explicit_cash_flows": has_explicit_cash,
            "series": cleaned_series,
            "series_clean": sanitize_for_json(cleaned_series),
            "kpis": kpis,
            "attribution": attribution,
            "what_if": what_if_results,
        }
        with self._lock:
            while len(self._cached_slices) >= 8:
                old_k, _ = self._cached_slices.popitem(last=False)
                self._cached_slices_ts.pop(old_k, None)
            self._cached_slices[slice_cache_key] = res_dict
            self._cached_slices_ts[slice_cache_key] = now
        return res_dict

    # Alias for API/consumer consistency
    slice_and_rebase = analyze_slice

    def _compute_slice_kpis(
        self,
        slice_df: pd.DataFrame,
        rebased_port_twr: np.ndarray,
        drawdown_series: np.ndarray,
        twr_daily_col: str,
        xirr_annual: float | None,
        mwr_dietz: float,
        primary_bench_daily_ret: np.ndarray | None,
        primary_bench_ann_ret: float,
        primary_bench_total_ret: float,
        t0: pd.Timestamp,
        t1: pd.Timestamp,
        view_currency: str,
        is_sub_slice: bool = False,
        t_prev: pd.Timestamp | None = None,
    ) -> dict:
        total_twr = float(rebased_port_twr[-1]) if len(rebased_port_twr) else 0.0
        n_cal_days = max(1, (t1 - t_prev).days if (is_sub_slice and t_prev is not None) else (t1 - t0).days)
        years = n_cal_days / CALENDAR_DAYS_PER_YEAR
        can_annualize = n_cal_days >= 30
        rf_annual = RISK_FREE_RATES.get(view_currency, RISK_FREE_ANNUAL)

        # Active return slice: sub-slices include day t0 (t0-1d -> t0); ALL drops day-0 inception anchor
        r_daily = slice_df[twr_daily_col].to_numpy(dtype=np.float64)
        if is_sub_slice:
            r_active = r_daily
            active_idx = slice_df.index
            b_active = primary_bench_daily_ret
        else:
            r_active = r_daily[1:] if len(r_daily) > 1 else r_daily
            active_idx = slice_df.index[1:] if len(slice_df.index) > 1 else slice_df.index
            b_active = (
                primary_bench_daily_ret[1:]
                if (primary_bench_daily_ret is not None and len(primary_bench_daily_ret) > 1)
                else primary_bench_daily_ret
            )

        port_has_sun = bool(np.any((active_idx.dayofweek == 6) & (np.abs(r_active) > 1e-12)))
        port_has_fri = bool(np.any((active_idx.dayofweek == 4) & (np.abs(r_active) > 1e-12)))
        if port_has_sun and not port_has_fri:
            cal_mask = np.isin(active_idx.dayofweek, [6, 0, 1, 2, 3])
            periods_per_year = TRADING_DAYS_PER_YEAR
        elif port_has_sun and port_has_fri:
            cal_mask = np.isin(active_idx.dayofweek, [6, 0, 1, 2, 3, 4])
            periods_per_year = TRADING_DAYS_PER_YEAR * (6.0 / 5.0)
        else:
            cal_mask = np.isin(active_idx.dayofweek, [0, 1, 2, 3, 4])
            periods_per_year = TRADING_DAYS_PER_YEAR

        mkt_mask = cal_mask | (np.abs(r_active) > 1e-12)
        r_mkt = r_active[mkt_mask] if np.sum(mkt_mask) >= 2 else r_active

        max_dd = float(np.min(drawdown_series)) if len(drawdown_series) else 0.0

        # Beta vs. primary benchmark (weekly W-THU compounding when cross-calendar TASE/US detected)
        beta = 0.0
        if b_active is not None and len(b_active) == len(r_active) and len(r_active) > 1:
            bench_has_sun = bool(np.any((active_idx.dayofweek == 6) & (np.abs(b_active) > 1e-12)))
            bench_has_fri = bool(np.any((active_idx.dayofweek == 4) & (np.abs(b_active) > 1e-12)))
            is_cross_cal = (port_has_sun != bench_has_sun) or (port_has_fri != bench_has_fri)

            used_sync_beta = False
            if is_cross_cal:
                pair_df = pd.DataFrame(
                    {"r_g": 1.0 + np.clip(r_active, -0.9999, 100.0), "b_g": 1.0 + np.clip(b_active, -0.9999, 100.0)},
                    index=active_idx,
                )
                wk_grp = pair_df.resample("W-THU")
                wk_counts = wk_grp.size()
                wk = wk_grp.prod() - 1.0
                wk_full = wk[wk_counts >= 5]
                if len(wk_full) >= 4:
                    wk_use = wk_full
                elif len(wk) >= 4:
                    wk_use = wk
                else:
                    wk_use = pd.DataFrame()

                if len(wk_use) >= 4:
                    b_w = wk_use["b_g"].to_numpy(dtype=np.float64)
                    r_w = wk_use["r_g"].to_numpy(dtype=np.float64)
                    b_var_w = float(np.var(b_w, ddof=1))
                    if b_var_w > 1e-12:
                        beta = float(np.cov(r_w, b_w, ddof=1)[0, 1]) / b_var_w
                        used_sync_beta = True
                if not used_sync_beta:
                    joint = (np.abs(r_active) > 1e-12) & (np.abs(b_active) > 1e-12)
                    j_idx = np.flatnonzero(joint)
                    if len(j_idx) >= 3:
                        r_seg, b_seg = [], []
                        prev_pos = 0
                        for pos in j_idx:
                            r_seg.append(float(np.prod(1.0 + r_active[prev_pos : pos + 1]) - 1.0))
                            b_seg.append(float(np.prod(1.0 + b_active[prev_pos : pos + 1]) - 1.0))
                            prev_pos = pos + 1
                        b_seg_arr = np.asarray(b_seg, dtype=np.float64)
                        r_seg_arr = np.asarray(r_seg, dtype=np.float64)
                        b_var_s = float(np.var(b_seg_arr, ddof=1))
                        if b_var_s > 1e-12:
                            beta = float(np.cov(r_seg_arr, b_seg_arr, ddof=1)[0, 1]) / b_var_s
                            used_sync_beta = True

            if not used_sync_beta:
                b_mask = (np.abs(b_active) > 1e-12) | (np.abs(r_active) > 1e-12)
                r_b = r_active[b_mask] if np.sum(b_mask) >= 2 else r_active
                b_b = b_active[b_mask] if np.sum(b_mask) >= 2 else b_active
                b_var = float(np.var(b_b, ddof=1)) if len(b_b) > 1 else 0.0
                if b_var > 1e-12:
                    beta = float(np.cov(r_b, b_b, ddof=1)[0, 1]) / b_var

        if can_annualize:
            ann_twr_val = float((1.0 + max(-0.9999, total_twr)) ** (1.0 / years) - 1.0)
            ann_factor = math.sqrt(periods_per_year)
            vol_ann_val = float(np.std(r_mkt, ddof=1) * ann_factor) if len(r_mkt) > 1 else 0.0
            sharpe_val = (ann_twr_val - rf_annual) / vol_ann_val if vol_ann_val > 1e-9 else 0.0
            daily_rf = rf_annual / periods_per_year
            downside_diff = np.minimum(0.0, r_mkt - daily_rf)
            downside_dev = float(math.sqrt(np.mean(downside_diff ** 2)) * ann_factor) if len(r_mkt) > 0 else 0.0
            sortino_val = (ann_twr_val - rf_annual) / downside_dev if downside_dev > 1e-9 else 0.0
            alpha_val = (
                ann_twr_val - (rf_annual + beta * (primary_bench_ann_ret - rf_annual))
                if (b_active is not None and len(b_active) == len(r_active) and len(r_active) > 1)
                else 0.0
            )
            twr_annualized_pct = _scalar_float(ann_twr_val * 100.0)
            annualized_volatility_pct = _scalar_float(vol_ann_val * 100.0)
            sharpe_ratio = _scalar_float(sharpe_val)
            sortino_ratio = _scalar_float(sortino_val)
            alpha_annualized_pct = _scalar_float(alpha_val * 100.0)
        else:
            twr_annualized_pct = None
            annualized_volatility_pct = None
            sharpe_ratio = None
            sortino_ratio = None
            alpha_annualized_pct = None

        # Realized Trade Win-Rate & Payoff Ratio inside [t0, t1] (grouped by sell_tx_id, honoring view_currency)
        rl_df = self.ledger.realized_lots()
        win_rate = 0.0
        payoff_ratio = None
        n_closed_trades = 0
        if not rl_df.empty:
            in_win = rl_df[(rl_df["sell_date"] >= t0.strftime("%Y-%m-%d")) & (rl_df["sell_date"] <= t1.strftime("%Y-%m-%d"))]
            if not in_win.empty:
                in_win = in_win.copy()
                if view_currency == "USD":
                    fx_s = in_win["fx_sell"].to_numpy(dtype=np.float64)
                    fx_b = in_win["fx_buy"].to_numpy(dtype=np.float64)
                    safe_fx_s = np.where(fx_s > 1e-9, fx_s, 1.0)
                    safe_fx_b = np.where(fx_b > 1e-9, fx_b, 1.0)
                    proc_usd = np.where(fx_s > 1e-9, in_win["proceeds_ils"].to_numpy(dtype=np.float64) / safe_fx_s, 0.0)
                    cost_usd = np.where(fx_b > 1e-9, in_win["original_cost_ils"].to_numpy(dtype=np.float64) / safe_fx_b, 0.0)
                    in_win["_trade_pnl"] = proc_usd - cost_usd
                else:
                    in_win["_trade_pnl"] = in_win["nominal_gain_ils"].to_numpy(dtype=np.float64)

                if "sell_tx_id" in in_win.columns:
                    trade_pnls = in_win.groupby("sell_tx_id")["_trade_pnl"].sum().to_numpy(dtype=np.float64)
                else:
                    trade_pnls = in_win["_trade_pnl"].to_numpy(dtype=np.float64)

                n_closed_trades = len(trade_pnls)
                if n_closed_trades > 0:
                    wins = trade_pnls[trade_pnls > 1e-9]
                    losses = -trade_pnls[trade_pnls < -1e-9]
                    win_rate = float(len(wins) / n_closed_trades)
                    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
                    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
                    payoff_ratio = _scalar_float(avg_win / avg_loss) if (len(losses) > 0 and avg_loss > 1e-9) else None

        return {
            "view_currency": view_currency,
            "twr_total_pct": _scalar_float(total_twr * 100.0),
            "twr_annualized_pct": twr_annualized_pct,
            "xirr_annualized_pct": _scalar_float(xirr_annual * 100.0) if xirr_annual is not None else None,
            "mwr_dietz_total_pct": _scalar_float(mwr_dietz * 100.0),
            "annualized_volatility_pct": annualized_volatility_pct,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown_pct": _scalar_float(max_dd * 100.0),
            "beta_vs_benchmark": _scalar_float(beta),
            "alpha_annualized_pct": alpha_annualized_pct,
            "benchmark_total_return_pct": _scalar_float(primary_bench_total_ret * 100.0),
            "closed_lots_count": int(n_closed_trades),
            "closed_trades_count": int(n_closed_trades),
            "win_rate_pct": _scalar_float(win_rate * 100.0),
            "payoff_ratio": payoff_ratio,
        }

    def _compute_ils_attribution(
        self,
        daily_df: pd.DataFrame,
        slice_df: pd.DataFrame,
        t0: pd.Timestamp,
        t1: pd.Timestamp,
    ) -> dict:
        """
        Reconciled ILS return waterfall over `[t0, t1]`:
          gross_ils_twr = pure_asset_return + fx_impact
          net_after_tax_twr = gross_ils_twr + fee_and_withholding_drag + cgt_drag
        Uses pre-friction TWR to avoid 2x fee/withholding double-counting, net Section 92 realized CGT,
        incremental unrealized tax delta on sub-slices, and an uncompressed time-weighted capital base.
        """
        is_sub_slice = t0 > daily_df.index[0]
        t_prev = (t0 - pd.Timedelta(days=1)) if is_sub_slice else None

        base_gross_ils = (1.0 + float(daily_df.loc[t_prev, "twr_cum_ils_gross"])) if is_sub_slice else 1.0
        base_const = (1.0 + float(daily_df.loc[t_prev, "twr_cum_const_fx_gross"])) if is_sub_slice else 1.0
        base_post_ils = (1.0 + float(daily_df.loc[t_prev, "twr_cum_ils"])) if is_sub_slice else 1.0
        if abs(base_gross_ils) < 1e-9:
            base_gross_ils = 1.0
        if abs(base_const) < 1e-9:
            base_const = 1.0
        if abs(base_post_ils) < 1e-9:
            base_post_ils = 1.0

        gross_ils_twr = (1.0 + float(slice_df["twr_cum_ils_gross"].iloc[-1])) / base_gross_ils - 1.0
        pure_asset_twr = (1.0 + float(slice_df["twr_cum_const_fx_gross"].iloc[-1])) / base_const - 1.0
        fx_impact_twr = gross_ils_twr - pure_asset_twr
        post_friction_ils_twr = (1.0 + float(slice_df["twr_cum_ils"].iloc[-1])) / base_post_ils - 1.0
        fee_and_withholding_drag = post_friction_ils_twr - gross_ils_twr

        # Dollar components incurred inside [t0, t1]
        fees_before = float(daily_df.loc[t_prev, "cumulative_fees_ils"]) if is_sub_slice else 0.0
        div_wh_before = float(daily_df.loc[t_prev, "cumulative_dividend_withholding_ils"]) if is_sub_slice else 0.0
        tax_before = float(daily_df.loc[t_prev, "cumulative_realized_tax_ils"]) if is_sub_slice else 0.0
        fees_in_slice = float(slice_df["cumulative_fees_ils"].iloc[-1]) - fees_before
        div_wh_in_slice = float(slice_df["cumulative_dividend_withholding_ils"].iloc[-1]) - div_wh_before
        realized_tax_in_slice = float(slice_df["cumulative_realized_tax_ils"].iloc[-1]) - tax_before

        # Point-in-time unrealized liquidation tax at t1 and incremental delta for sub-slices
        snap_provider = self.price_provider if self._has_custom_price_provider else None
        snap_t1 = self.ledger.snapshot(as_of=t1, price_provider=snap_provider)
        est_unrealized_tax_t1 = _scalar_float(snap_t1["totals"].get("est_liquidation_tax_ils", 0.0))
        if is_sub_slice:
            snap_prev = self.ledger.snapshot(as_of=t_prev, price_provider=snap_provider)
            est_unrealized_tax_prev = _scalar_float(snap_prev["totals"].get("est_liquidation_tax_ils", 0.0))
        else:
            est_unrealized_tax_prev = 0.0
        unrealized_tax_delta_ils = est_unrealized_tax_t1 - est_unrealized_tax_prev

        # Uncompressed CGT drag relative to slice time-weighted capital base
        v_start_ils = float(daily_df.loc[t_prev, "mode_nav_ils"]) if is_sub_slice else 0.0
        dietz_start = t_prev if is_sub_slice else t0
        _, cap_base_ils = _modified_dietz_capital_base(v_start_ils, slice_df["mode_cf_ils"], dietz_start, t1)
        if cap_base_ils <= 1e-9:
            cap_base_ils = max(float(slice_df["mode_nav_ils"].mean()), 1.0)

        cgt_drag = -((realized_tax_in_slice + unrealized_tax_delta_ils) / cap_base_ils)
        tax_and_fee_drag_pct = (fee_and_withholding_drag + cgt_drag) * 100.0
        net_after_tax_twr_pct = (gross_ils_twr * 100.0) + tax_and_fee_drag_pct

        return {
            "gross_ils_twr_pct": _scalar_float(gross_ils_twr * 100.0),
            "pure_asset_return_pct": _scalar_float(pure_asset_twr * 100.0),
            "fx_impact_pct": _scalar_float(fx_impact_twr * 100.0),
            "fees_ils": _scalar_float(fees_in_slice),
            "dividend_withholding_ils": _scalar_float(div_wh_in_slice),
            "realized_tax_ils": _scalar_float(realized_tax_in_slice),
            "est_unrealized_tax_ils": _scalar_float(est_unrealized_tax_t1),
            "unrealized_tax_delta_ils": _scalar_float(unrealized_tax_delta_ils),
            "tax_and_fee_drag_pct": _scalar_float(tax_and_fee_drag_pct),
            "net_after_tax_twr_pct": _scalar_float(net_after_tax_twr_pct),
        }

    def compute_quant_dna(
        self,
        as_of=None,
        weights_16: list[float] | None = None,
        view_currency: str = "ILS",
        precomputed_snapshot: dict | None = None,
    ) -> dict:
        """Memoized wrapper around `compute_portfolio_quant_dna` tied to ledger version & TTL."""
        view_cur = str(view_currency or "ILS").upper().strip()
        w_norm = _sanitize_weights_16(weights_16)
        w_tuple = tuple(round(float(w), 6) for w in w_norm)
        today_ts = pd.Timestamp.now().normalize()
        as_of_norm = _to_naive_ts(as_of) if as_of is not None else None
        day_bucket = today_ts.strftime("%Y-%m-%d") if (as_of_norm is None or as_of_norm >= today_ts - pd.Timedelta(days=7)) else "hist"
        mut_ver = getattr(self.ledger, "_mutation_version", -1)
        tx_count = len(self.ledger._tx) if hasattr(self.ledger, "_tx") else -1
        cache_key = (
            mut_ver,
            tx_count,
            str(as_of),
            view_cur,
            w_tuple,
            day_bucket,
            id(self.price_provider),
            id(self.macro_provider),
        )
        now = time.time()
        if precomputed_snapshot is None:
            with self._lock:
                cached = self._cached_quant_dna.get(cache_key)
                cached_ts = self._cached_quant_dna_ts.get(cache_key, 0.0)
                if cached is not None and (now - cached_ts) < _ANALYTICS_CACHE_TTL:
                    self._cached_quant_dna.move_to_end(cache_key)
                    return cached

        res = compute_portfolio_quant_dna(
            ledger=self.ledger,
            as_of=as_of,
            weights_16=w_norm.tolist(),
            view_currency=view_cur,
            price_provider=self.price_provider if self._has_custom_price_provider else None,
            precomputed_snapshot=precomputed_snapshot,
        )
        if precomputed_snapshot is None:
            with self._lock:
                while len(self._cached_quant_dna) >= 4:
                    old_k, _ = self._cached_quant_dna.popitem(last=False)
                    self._cached_quant_dna_ts.pop(old_k, None)
                self._cached_quant_dna[cache_key] = res
                self._cached_quant_dna_ts[cache_key] = now
        return res


# ─── Phase 6: Portfolio Factor DNA (C-FFI) & GICS Sector Attribution ──────────

def _get_universe_quant_baseline(weights_16: list[float]) -> dict:
    """
    Hydrate and cache the normalized 16-indicator fundamental universe (with `skip_gatekeepers=True`
    so existing holdings are never censored) and execute the 80-byte C-FFI `Stock` scoring kernel.
    Computes a Market-Cap-Weighted baseline across finite `MarketCap > 0` equities and caches up to
    `_DNA_SCORES_MAX_WEIGHTS` distinct weight vectors via a thread-safe LRU `OrderedDict`.
    """
    global _UNIVERSE_DNA_CACHE
    now = time.time()

    w_norm_arr = _sanitize_weights_16(weights_16)
    w_norm = w_norm_arr.tolist()
    w_key = tuple(round(float(x), 6) for x in w_norm)

    with _DNA_CACHE_LOCK:
        scores_lru = _UNIVERSE_DNA_CACHE["scores_by_weights"]
        if not isinstance(scores_lru, OrderedDict):
            scores_lru = OrderedDict(scores_lru)
            _UNIVERSE_DNA_CACHE["scores_by_weights"] = scores_lru

        cached_ind_vec = _UNIVERSE_DNA_CACHE.get("baseline_ind_vec")
        if (
            _UNIVERSE_DNA_CACHE["norm_by_ticker"]
            and cached_ind_vec is not None
            and (now - _UNIVERSE_DNA_CACHE["timestamp"]) < _DNA_CACHE_TTL
        ):
            if w_key in scores_lru:
                scores_lru.move_to_end(w_key)
            else:
                norm_list = list(_UNIVERSE_DNA_CACHE["norm_by_ticker"].values())
                scored = run_financial_engine(norm_list, w_norm)
                while len(scores_lru) >= _DNA_SCORES_MAX_WEIGHTS:
                    scores_lru.popitem(last=False)
                scores_lru[w_key] = {
                    str(s["Ticker"]).upper(): _scalar_float(s["FinalScore"]) for s in scored
                }
            baseline_pillars = _compute_weighted_pillars(cached_ind_vec, w_norm_arr, decimals=2)
            return {
                "norm_by_ticker": _UNIVERSE_DNA_CACHE["norm_by_ticker"],
                "raw_by_ticker": _UNIVERSE_DNA_CACHE["raw_by_ticker"],
                "meta_by_ticker": _UNIVERSE_DNA_CACHE["meta_by_ticker"],
                "baseline_indicators": _UNIVERSE_DNA_CACHE["baseline_indicators"],
                "baseline_ind_vec": cached_ind_vec,
                "baseline_pillars": baseline_pillars,
                "scores_map": scores_lru[w_key],
                "weights_normalized": w_norm,
            }

        base_dir = os.path.dirname(os.path.abspath(__file__))
        primary_csv = os.path.abspath(os.path.join(base_dir, "..", "data", "historical_fundamental_data.csv"))
        fallback_csv = os.path.abspath(os.path.join(base_dir, "..", "data", "market_data.csv"))
        csv_path = primary_csv if os.path.exists(primary_csv) else fallback_csv

        stocks_df, err = get_cached_fundamental_snapshot(csv_path)
        if err or stocks_df is None or stocks_df.empty:
            fallback_vec = np.full(NUM_INDICATORS, 50.0, dtype=np.float64)
            return {
                "norm_by_ticker": {},
                "raw_by_ticker": {},
                "meta_by_ticker": {},
                "baseline_indicators": {c: 50.0 for c in INDICATOR_COLUMNS},
                "baseline_ind_vec": fallback_vec,
                "baseline_pillars": {p: 50.0 for p in FACTOR_PILLARS},
                "scores_map": {},
                "weights_normalized": w_norm,
            }

        stocks_df = stocks_df.copy()
        stocks_df["Ticker"] = stocks_df["Ticker"].astype(str).str.upper().str.strip()

        # Enrich GICS Sector & LongName metadata and backfill missing non-ETF equities from market_data.csv
        if os.path.exists(fallback_csv) and csv_path != fallback_csv:
            try:
                mkt_df = pd.read_csv(fallback_csv)
                if not mkt_df.empty and "Ticker" in mkt_df.columns:
                    mkt_df["Ticker"] = mkt_df["Ticker"].astype(str).str.upper().str.strip()
                    if "ForwardPE" in mkt_df.columns and "TrailingPE" not in mkt_df.columns:
                        mkt_df["TrailingPE"] = mkt_df["ForwardPE"]
                    # Never fabricate NetDebt_EBITDA from DebtToEquity % points (Wave 5 [P1-5])
                    if "NetDebt_EBITDA" not in mkt_df.columns:
                        mkt_df["NetDebt_EBITDA"] = np.nan

                    mkt_mc = pd.to_numeric(mkt_df.get("MarketCap", 0.0), errors="coerce").fillna(0.0)
                    mkt_eq_df = mkt_df[(mkt_mc > 0.0) & (~mkt_df["Ticker"].isin(KNOWN_ETF_TICKERS))].copy()

                    sec_map = dict(zip(mkt_df["Ticker"], mkt_df.get("Sector", pd.Series(dtype=str)).fillna("")))
                    name_map = dict(zip(mkt_df["Ticker"], mkt_df.get("LongName", mkt_df["Ticker"]).fillna("")))

                    mapped_sec = stocks_df["Ticker"].map(sec_map)
                    stocks_df["Sector"] = np.where(
                        mapped_sec.notna() & (mapped_sec != ""),
                        mapped_sec,
                        stocks_df.get("Sector", "Other"),
                    )
                    mapped_name = stocks_df["Ticker"].map(name_map)
                    stocks_df["LongName"] = np.where(
                        mapped_name.notna() & (mapped_name != ""),
                        mapped_name,
                        stocks_df.get("LongName", stocks_df["Ticker"]),
                    )

                    existing_set = set(stocks_df["Ticker"])
                    missing_mkt = mkt_eq_df[~mkt_eq_df["Ticker"].isin(existing_set)].copy()
                    if not missing_mkt.empty:
                        stocks_df = pd.concat([stocks_df, missing_mkt], ignore_index=True)
            except Exception:
                pass

        ensure_tech_cache()
        surviving_tickers = stocks_df["Ticker"].astype(str).tolist()
        tech_map = compute_live_technical_indicators(surviving_tickers)
        if tech_map:
            tech_df = pd.DataFrame.from_dict(tech_map, orient="index")
            tech_df.index.name = "Ticker"
            stocks_df = stocks_df.set_index("Ticker")
            for col in ("RelativeStrength", "PriceVs200SMA", "RSI", "Beta"):
                if col in tech_df.columns:
                    if col in stocks_df.columns:
                        stocks_df[col] = tech_df[col].combine_first(stocks_df[col])
                    else:
                        stocks_df[col] = tech_df[col]
            stocks_df = stocks_df.reset_index()

        # Preserve genuine NaNs so Wave 2 `normalize_stocks` maps missing factors to neutral 50.0
        normalized_stocks = normalize_stocks(
            stocks_df,
            strategy=None,
            allowed_sectors=None,
            min_market_cap=None,
            max_market_cap=None,
            global_stocks_list=stocks_df,
            use_live_tech_cache=False,
            skip_gatekeepers=True,
        )

        norm_by_ticker = {str(s["Ticker"]).upper(): s for s in normalized_stocks}
        raw_by_ticker = {}
        meta_by_ticker = {
            str(r["Ticker"]).upper(): {
                "longName": str(r.get("LongName", "") or ""),
                "sector": str(r.get("Sector", "") or "Unclassified").strip() or "Unclassified",
                "marketCap": _scalar_float(r.get("MarketCap", 0.0)),
            }
            for r in stocks_df[["Ticker", "LongName", "Sector", "MarketCap"]].to_dict(orient="records")
        }

        # Vectorized Market-Cap-Weighted Baseline across the normalized equity universe (N x 16)
        norm_df = pd.DataFrame(normalized_stocks)
        if not norm_df.empty:
            mat_16 = norm_df[INDICATOR_COLUMNS].to_numpy(dtype=np.float64)
            mc_vec = np.array(
                [meta_by_ticker.get(str(t).upper(), {}).get("marketCap", 0.0) for t in norm_df["Ticker"]],
                dtype=np.float64,
            )
            cap_valid = np.isfinite(mc_vec) & (mc_vec > 0.0)
            finite_mat = np.isfinite(mat_16)
            w_mat = np.where(finite_mat & cap_valid[:, None], mc_vec[:, None], 0.0)
            w_col_sum = np.sum(w_mat, axis=0)
            safe_mat = np.where(finite_mat, mat_16, 0.0)
            safe_w_sum = np.where(w_col_sum > 0.0, w_col_sum, 1.0)
            cap_means = np.where(w_col_sum > 0.0, np.sum(safe_mat * w_mat, axis=0) / safe_w_sum, np.nan)
            eq_fallback = np.where(
                np.sum(finite_mat, axis=0) > 0,
                np.sum(safe_mat, axis=0) / np.where(np.sum(finite_mat, axis=0) > 0, np.sum(finite_mat, axis=0), 1.0),
                50.0,
            )
            baseline_ind_vec = np.where(np.isfinite(cap_means), cap_means, eq_fallback)
            baseline_indicators = {
                col: _scalar_float(round(float(baseline_ind_vec[idx]), 2), 50.0)
                for idx, col in enumerate(INDICATOR_COLUMNS)
            }
        else:
            baseline_ind_vec = np.full(NUM_INDICATORS, 50.0, dtype=np.float64)
            baseline_indicators = {c: 50.0 for c in INDICATOR_COLUMNS}

        baseline_pillars = _compute_weighted_pillars(baseline_ind_vec, w_norm_arr, decimals=2)

        scored = run_financial_engine(normalized_stocks, w_norm)
        scores_map = {str(s["Ticker"]).upper(): _scalar_float(s["FinalScore"]) for s in scored}

        del stocks_df, normalized_stocks, norm_df
        _release_arrow_memory()

        _UNIVERSE_DNA_CACHE["timestamp"] = now
        _UNIVERSE_DNA_CACHE["norm_by_ticker"] = norm_by_ticker
        _UNIVERSE_DNA_CACHE["raw_by_ticker"] = raw_by_ticker
        _UNIVERSE_DNA_CACHE["meta_by_ticker"] = meta_by_ticker
        _UNIVERSE_DNA_CACHE["baseline_indicators"] = baseline_indicators
        _UNIVERSE_DNA_CACHE["baseline_ind_vec"] = baseline_ind_vec
        _UNIVERSE_DNA_CACHE["baseline_pillars"] = baseline_pillars
        _UNIVERSE_DNA_CACHE["scores_by_weights"] = OrderedDict([(w_key, scores_map)])

        return {
            "norm_by_ticker": norm_by_ticker,
            "raw_by_ticker": raw_by_ticker,
            "meta_by_ticker": meta_by_ticker,
            "baseline_indicators": baseline_indicators,
            "baseline_ind_vec": baseline_ind_vec,
            "baseline_pillars": baseline_pillars,
            "scores_map": scores_map,
            "weights_normalized": w_norm,
        }


def compute_portfolio_quant_dna(
    ledger: PortfolioLedger,
    as_of=None,
    weights_16: list[float] | None = None,
    view_currency: str = "ILS",
    price_provider=None,
    precomputed_snapshot: dict | None = None,
) -> dict:
    """
    Compute Phase 6 Portfolio Factor DNA, Per-Holding C-FFI Quant Scores,
    5-Pillar Radar Profile, and GICS Sector Attribution (including Cash sector row).
    """
    view_cur = str(view_currency or "ILS").upper().strip()
    if view_cur not in ("USD", "ILS"):
        raise ValueError(f"view_currency must be 'USD' or 'ILS' (got {view_currency}).")

    cur_lower = view_cur.lower()
    w_norm_arr = _sanitize_weights_16(weights_16)

    tx_df = ledger.transactions()
    if tx_df.empty and not _UNIVERSE_DNA_CACHE.get("norm_by_ticker"):
        baseline_indicators = {c: 50.0 for c in INDICATOR_COLUMNS}
        baseline_pillars = {p: 50.0 for p in FACTOR_PILLARS}
        return sanitize_for_json({
            "as_of": as_of or pd.Timestamp.now().strftime("%Y-%m-%d"),
            "view_currency": view_cur,
            "portfolio_quant_score": 0.0,
            "benchmark_quant_score": _scalar_float(float(np.dot(
                np.array([baseline_indicators[c] for c in INDICATOR_COLUMNS], dtype=np.float64),
                w_norm_arr,
            ))),
            "factor_coverage_pct": 0.0,
            "factor_coverage_equity_pct": 0.0,
            "factor_coverage_nav_pct": 0.0,
            "covered_holdings_count": 0,
            "total_holdings_count": 0,
            "pillars": {p: 0.0 for p in FACTOR_PILLARS},
            "benchmark_pillars": baseline_pillars,
            "pillar_tilts": {p: 0.0 for p in FACTOR_PILLARS},
            "indicators": {c: 0.0 for c in INDICATOR_COLUMNS},
            "benchmark_indicators": baseline_indicators,
            "holdings_dna": [],
            "sector_attribution": [],
        })

    uni = _get_universe_quant_baseline(w_norm_arr.tolist())
    norm_by_ticker = uni["norm_by_ticker"]
    meta_by_ticker = uni["meta_by_ticker"]
    baseline_indicators = uni["baseline_indicators"]
    baseline_ind_vec = uni.get("baseline_ind_vec")
    if baseline_ind_vec is None:
        baseline_ind_vec = np.array([baseline_indicators[c] for c in INDICATOR_COLUMNS], dtype=np.float64)
    baseline_pillars = uni["baseline_pillars"]
    scores_map = uni["scores_map"]
    w_norm = np.asarray(uni["weights_normalized"], dtype=np.float64)

    bench_score = _scalar_float(round(float(np.dot(baseline_ind_vec, w_norm)), 2))

    if tx_df.empty:
        return sanitize_for_json({
            "as_of": as_of or pd.Timestamp.now().strftime("%Y-%m-%d"),
            "view_currency": view_cur,
            "portfolio_quant_score": 0.0,
            "benchmark_quant_score": bench_score,
            "factor_coverage_pct": 0.0,
            "factor_coverage_equity_pct": 0.0,
            "factor_coverage_nav_pct": 0.0,
            "covered_holdings_count": 0,
            "total_holdings_count": 0,
            "pillars": {p: 0.0 for p in FACTOR_PILLARS},
            "benchmark_pillars": baseline_pillars,
            "pillar_tilts": {p: 0.0 for p in FACTOR_PILLARS},
            "indicators": {c: 0.0 for c in INDICATOR_COLUMNS},
            "benchmark_indicators": baseline_indicators,
            "holdings_dna": [],
            "sector_attribution": [],
        })

    snap = precomputed_snapshot if precomputed_snapshot is not None else ledger.snapshot(as_of=as_of, price_provider=price_provider)
    pos_df = snap["positions"]
    snap_as_of = snap["as_of"]
    totals_raw = snap.get("totals", {}) or {}
    available_cash_view = max(0.0, _scalar_float(totals_raw.get(f"available_cash_{cur_lower}", 0.0)))

    if pos_df.empty:
        sector_rows = []
        if available_cash_view > 1e-9:
            sector_rows.append({
                "sector": "Cash",
                "asset_class": "CASH",
                "weight_pct": 100.0,
                "weight_nav_pct": 100.0,
                "weight_equity_pct": 0.0,
                "market_value": _scalar_float(round(available_cash_view, 2)),
                "cost_basis": _scalar_float(round(available_cash_view, 2)),
                "unrealized_pnl": 0.0,
                "unrealized_pnl_pct": 0.0,
                "market_value_view": _scalar_float(round(available_cash_view, 2)),
                "cost_basis_view": _scalar_float(round(available_cash_view, 2)),
                "unrealized_pnl_view": 0.0,
                "sector_return_pct": 0.0,
                "pnl_contribution_pct": 0.0,
                "avg_quant_score": None,
                "holdings_count": 0,
                "tickers": ["CASH"],
            })
        return sanitize_for_json({
            "as_of": snap_as_of,
            "view_currency": view_cur,
            "portfolio_quant_score": 0.0,
            "benchmark_quant_score": bench_score,
            "factor_coverage_pct": 0.0,
            "factor_coverage_equity_pct": 0.0,
            "factor_coverage_nav_pct": 0.0,
            "covered_holdings_count": 0,
            "total_holdings_count": 0,
            "pillars": {p: 0.0 for p in FACTOR_PILLARS},
            "benchmark_pillars": baseline_pillars,
            "pillar_tilts": {p: 0.0 for p in FACTOR_PILLARS},
            "indicators": {c: 0.0 for c in INDICATOR_COLUMNS},
            "benchmark_indicators": baseline_indicators,
            "holdings_dna": [],
            "sector_attribution": sector_rows,
        })

    mv_col = "market_value_ils" if view_cur == "ILS" else "market_value_usd"
    cost_col = "cost_ils" if view_cur == "ILS" else "cost_usd"

    total_mv = _scalar_float(pos_df[mv_col].sum())
    total_cost = _scalar_float(pos_df[cost_col].sum())
    total_nav = total_mv + available_cash_view

    holdings_dna = []
    covered_mvs = []
    covered_scores = []
    covered_ind_rows = []
    sector_buckets: dict[str, dict] = {}

    for _, row in pos_df.iterrows():
        ticker = str(row["ticker"]).upper().strip()
        mv_view = _scalar_float(row[mv_col])
        cost_view = _scalar_float(row[cost_col])
        unr_pnl_view = mv_view - cost_view
        weight_nav_pct = (mv_view / total_nav * 100.0) if abs(total_nav) > 1e-9 else 0.0
        weight_equity_pct = (mv_view / total_mv * 100.0) if abs(total_mv) > 1e-9 else 0.0

        meta_entry = meta_by_ticker.get(ticker, {})
        is_tase = ticker.endswith(".TA")
        is_etf = (not is_tase) and (ticker in KNOWN_ETF_TICKERS)
        is_covered = (ticker in norm_by_ticker) and (not is_etf) and (not is_tase)

        if is_covered:
            norm_entry = norm_by_ticker[ticker]
            asset_class = "COVERED_EQUITY"
            sector = str(meta_entry.get("sector") or "Unclassified").strip() or "Unclassified"
            long_name = str(meta_entry.get("longName") or ticker)
            q_score_raw = scores_map.get(ticker, 0.0)
            q_score = _scalar_float(round(q_score_raw, 2))
            if q_score >= 70.0:
                q_status = "STRONG"
            elif q_score >= 45.0:
                q_status = "NEUTRAL"
            else:
                q_status = "WARNING"

            ind_vec = np.array([_scalar_float(norm_entry.get(c, 0.0)) for c in INDICATOR_COLUMNS], dtype=np.float64)
            ind_dict = {c: _scalar_float(round(float(ind_vec[idx]), 1)) for idx, c in enumerate(INDICATOR_COLUMNS)}
            h_pillars = _compute_weighted_pillars(ind_vec, w_norm, decimals=2)

            covered_mvs.append(mv_view)
            covered_scores.append(q_score_raw)
            covered_ind_rows.append(ind_vec)
        elif is_etf:
            asset_class = "ETF"
            sector = "Unclassified / ETF / TASE"
            long_name = str(meta_entry.get("longName") or ticker)
            q_score = None
            q_status = "ETF"
            ind_dict = {}
            h_pillars = {}
        elif is_tase:
            asset_class = "TASE_EQUITY"
            sector = "Unclassified / ETF / TASE"
            long_name = str(meta_entry.get("longName") or ticker)
            q_score = None
            q_status = "TASE_EQUITY"
            ind_dict = {}
            h_pillars = {}
        else:
            asset_class = "UNCOVERED_EQUITY"
            sector = str(meta_entry.get("sector") or "").strip() or "Unclassified"
            long_name = str(meta_entry.get("longName") or ticker)
            q_score = None
            q_status = "UNCOVERED_EQUITY"
            ind_dict = {}
            h_pillars = {}

        holdings_dna.append({
            "ticker": ticker,
            "long_name": long_name,
            "sector": sector,
            "asset_class": asset_class,
            "is_covered": bool(is_covered),
            "quant_score": q_score,
            "quant_status": q_status,
            "weight_pct": _scalar_float(round(weight_nav_pct, 2)),
            "weight_nav_pct": _scalar_float(round(weight_nav_pct, 2)),
            "weight_equity_pct": _scalar_float(round(weight_equity_pct, 2)),
            "market_value_view": _scalar_float(round(mv_view, 2)),
            "unrealized_pnl_view": _scalar_float(round(unr_pnl_view, 2)),
            "pillars": h_pillars,
            "indicators": ind_dict,
        })

        # Accumulate GICS Sector bucket
        if sector not in sector_buckets:
            sector_buckets[sector] = {
                "sector": sector,
                "market_value_view": 0.0,
                "cost_basis_view": 0.0,
                "unrealized_pnl_view": 0.0,
                "covered_abs_mv": 0.0,
                "weighted_score_sum": 0.0,
                "covered_scores_list": [],
                "holdings_count": 0,
                "tickers": [],
            }
        b = sector_buckets[sector]
        b["market_value_view"] += mv_view
        b["cost_basis_view"] += cost_view
        b["unrealized_pnl_view"] += unr_pnl_view
        b["holdings_count"] += 1
        b["tickers"].append(ticker)
        if is_covered and q_score is not None:
            abs_mv = abs(mv_view)
            b["covered_abs_mv"] += abs_mv
            b["weighted_score_sum"] += abs_mv * q_score
            b["covered_scores_list"].append(q_score)

    # Vectorized Portfolio Factor DNA across covered equities
    cov_mvs_arr = np.asarray(covered_mvs, dtype=np.float64) if covered_mvs else np.zeros(0, dtype=np.float64)
    pos_cov_sum = float(np.sum(np.maximum(0.0, cov_mvs_arr)))
    covered_mv_total = float(np.sum(cov_mvs_arr))
    factor_coverage_equity_pct = (pos_cov_sum / total_mv * 100.0) if total_mv > 1e-9 else 0.0
    factor_coverage_nav_pct = (pos_cov_sum / total_nav * 100.0) if total_nav > 1e-9 else 0.0

    if covered_mvs and (pos_cov_sum > 1e-9 or float(np.sum(np.abs(cov_mvs_arr))) > 1e-9):
        if pos_cov_sum > 1e-9:
            w_cov = np.maximum(0.0, cov_mvs_arr) / pos_cov_sum
        else:
            w_cov = np.abs(cov_mvs_arr) / float(np.sum(np.abs(cov_mvs_arr)))
        scores_vec = np.asarray(covered_scores, dtype=np.float64)
        ind_mat = np.vstack(covered_ind_rows)  # shape: (K_cov, 16)

        port_quant_score = _scalar_float(round(float(np.dot(w_cov, scores_vec)), 2))
        port_ind_vec = np.dot(w_cov, ind_mat)  # unrounded (16,)
        port_indicators = {
            c: _scalar_float(round(float(port_ind_vec[idx]), 2))
            for idx, c in enumerate(INDICATOR_COLUMNS)
        }
        port_pillars = _compute_weighted_pillars(port_ind_vec, w_norm, decimals=2)
        pillar_tilts = {
            p_name: _scalar_float(round(port_pillars[p_name] - baseline_pillars.get(p_name, 50.0), 2))
            for p_name in FACTOR_PILLARS
        }
    else:
        port_quant_score = 0.0
        port_indicators = {c: 0.0 for c in INDICATOR_COLUMNS}
        port_pillars = {p: 0.0 for p in FACTOR_PILLARS}
        pillar_tilts = {p: 0.0 for p in FACTOR_PILLARS}

    # Finalize GICS Sector Attribution array (includes dedicated Cash row; NAV weights sum to 100.0%)
    sector_list = []
    for sec_name, b in sector_buckets.items():
        s_mv = b["market_value_view"]
        s_cost = b["cost_basis_view"]
        s_pnl = b["unrealized_pnl_view"]
        s_weight_nav = (s_mv / total_nav * 100.0) if abs(total_nav) > 1e-9 else 0.0
        s_weight_eq = (s_mv / total_mv * 100.0) if abs(total_mv) > 1e-9 else 0.0
        s_ret_pct = (s_pnl / s_cost * 100.0) if s_cost > 1e-9 else 0.0
        s_contrib_pct = (s_pnl / total_cost * 100.0) if total_cost > 1e-9 else 0.0
        if b["covered_abs_mv"] > 1e-9:
            s_avg_score = b["weighted_score_sum"] / b["covered_abs_mv"]
        elif b["covered_scores_list"]:
            s_avg_score = float(np.mean(b["covered_scores_list"]))
        else:
            s_avg_score = None

        sector_list.append({
            "sector": sec_name,
            "weight_pct": _scalar_float(round(s_weight_nav, 4)),
            "weight_nav_pct": _scalar_float(round(s_weight_nav, 4)),
            "weight_equity_pct": _scalar_float(round(s_weight_eq, 4)),
            "market_value": _scalar_float(round(s_mv, 2)),
            "cost_basis": _scalar_float(round(s_cost, 2)),
            "unrealized_pnl": _scalar_float(round(s_pnl, 2)),
            "unrealized_pnl_pct": _scalar_float(round(s_ret_pct, 2)),
            "market_value_view": _scalar_float(round(s_mv, 2)),
            "cost_basis_view": _scalar_float(round(s_cost, 2)),
            "unrealized_pnl_view": _scalar_float(round(s_pnl, 2)),
            "sector_return_pct": _scalar_float(round(s_ret_pct, 2)),
            "pnl_contribution_pct": _scalar_float(round(s_contrib_pct, 2)),
            "avg_quant_score": _scalar_float(round(s_avg_score, 2)) if s_avg_score is not None else None,
            "holdings_count": int(b["holdings_count"]),
            "tickers": b["tickers"],
        })

    if available_cash_view > 1e-9:
        c_weight_nav = (available_cash_view / total_nav * 100.0) if abs(total_nav) > 1e-9 else 0.0
        sector_list.append({
            "sector": "Cash",
            "asset_class": "CASH",
            "weight_pct": _scalar_float(round(c_weight_nav, 4)),
            "weight_nav_pct": _scalar_float(round(c_weight_nav, 4)),
            "weight_equity_pct": 0.0,
            "market_value": _scalar_float(round(available_cash_view, 2)),
            "cost_basis": _scalar_float(round(available_cash_view, 2)),
            "unrealized_pnl": 0.0,
            "unrealized_pnl_pct": 0.0,
            "market_value_view": _scalar_float(round(available_cash_view, 2)),
            "cost_basis_view": _scalar_float(round(available_cash_view, 2)),
            "unrealized_pnl_view": 0.0,
            "sector_return_pct": 0.0,
            "pnl_contribution_pct": 0.0,
            "avg_quant_score": None,
            "holdings_count": 0,
            "tickers": ["CASH"],
        })

    sector_list.sort(key=lambda x: x["weight_nav_pct"], reverse=True)
    if sector_list and abs(total_nav) > 1e-9:
        # Ensure exact 100.0% NAV-weight sum after rounding without clamping signed values to 0.0
        sum_other_nav = sum(s["weight_nav_pct"] for s in sector_list[1:])
        adj_nav = _scalar_float(round(100.0 - sum_other_nav, 4))
        sector_list[0]["weight_nav_pct"] = adj_nav
        sector_list[0]["weight_pct"] = adj_nav

    eq_rows = [s for s in sector_list if s["sector"] != "Cash"]
    if eq_rows and abs(total_mv) > 1e-9:
        eq_rows_sorted = sorted(eq_rows, key=lambda x: x["weight_equity_pct"], reverse=True)
        sum_other_eq = sum(s["weight_equity_pct"] for s in eq_rows_sorted[1:])
        eq_rows_sorted[0]["weight_equity_pct"] = _scalar_float(round(100.0 - sum_other_eq, 4))

    return sanitize_for_json({
        "as_of": snap_as_of,
        "view_currency": view_cur,
        "portfolio_quant_score": port_quant_score,
        "benchmark_quant_score": bench_score,
        "factor_coverage_pct": _scalar_float(round(factor_coverage_equity_pct, 2)),
        "factor_coverage_equity_pct": _scalar_float(round(factor_coverage_equity_pct, 2)),
        "factor_coverage_nav_pct": _scalar_float(round(factor_coverage_nav_pct, 2)),
        "covered_holdings_count": len(covered_mvs),
        "total_holdings_count": len(holdings_dna),
        "pillars": port_pillars,
        "benchmark_pillars": baseline_pillars,
        "pillar_tilts": pillar_tilts,
        "indicators": port_indicators,
        "benchmark_indicators": baseline_indicators,
        "holdings_dna": holdings_dna,
        "sector_attribution": sector_list,
    })
