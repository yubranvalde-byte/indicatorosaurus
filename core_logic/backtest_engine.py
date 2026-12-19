from collections import OrderedDict
import math
import os
import time
import numpy as np
import pandas as pd
from financial_module import (
    normalize_stocks,
    run_financial_engine,
    compute_vectorized_tech_series,
    discover_parquet_max_date,
    load_parquet_price_matrix,
    filter_stale_filings,
    apply_mark_to_market_vectorized,
    VALID_STRATEGIES,
    STALENESS_MAX_DAYS,
    _release_arrow_memory,
    _safe_float,
    _scalar_float,
)

RISK_FREE_ANNUAL = 0.04
TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.25

# In-memory cache for historical fundamentals and daily price/volume matrices across backtest runs
_BACKTEST_DATA_CACHE = {
    'fund_df': None,
    'fund_mtime': 0.0,
    'price_df': None,
    'volume_df': None,
    'spy_s': None,
    'price_mtime': 0.0,
}

# Bounded LRU cache for completed backtest payloads (eliminates redundant ~2s warm recomputations)
_BACKTEST_RESULT_CACHE = OrderedDict()
_BACKTEST_RESULT_CACHE_MAX = 16


def clear_backtest_caches():
    """Clear in-memory backtest data and result caches and release Arrow/OS memory."""
    global _BACKTEST_DATA_CACHE, _BACKTEST_RESULT_CACHE
    for key in ('fund_df', 'price_df', 'volume_df', 'spy_s'):
        _BACKTEST_DATA_CACHE[key] = None
    _BACKTEST_DATA_CACHE['fund_mtime'] = 0.0
    _BACKTEST_DATA_CACHE['price_mtime'] = 0.0
    _BACKTEST_RESULT_CACHE.clear()
    _release_arrow_memory(run_gc=True)


def _clone_backtest_result(payload: dict) -> dict:
    """Return an isolated copy of a cached backtest payload so callers cannot mutate cache state."""
    return {
        "performance_series": [dict(row) for row in payload.get("performance_series", [])],
        "warnings": [dict(w) for w in payload.get("warnings", [])],
        "metrics": dict(payload.get("metrics", {})),
    }


def _get_backtest_datasets():
    """
    Load and cache historical fundamentals (with point-in-time Effective_Date),
    daily SimFin price and volume matrices (Date x Ticker, float32), and SPY benchmark series.
    """
    global _BACKTEST_DATA_CACHE, _BACKTEST_RESULT_CACHE
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)

    csv_candidates = [
        os.path.join(project_root, 'data', 'historical_fundamental_data.csv'),
        os.path.join('data', 'historical_fundamental_data.csv'),
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if not csv_path:
        raise ValueError("Historical fundamental data file not found. Please run the ingestion process first.")

    needed_fund_cols = {
        'Ticker', 'GICS_Sector', 'Sector', 'Quarter_End_Date', 'Publish_Date', 'MarketCap', 'EBITDA',
        'TrailingPE', 'EV_EBITDA', 'FCFYield', 'RevenueGrowth', 'EPSGrowth',
        'GrossMargin', 'OperatingMargin', 'ROIC', 'NetDebt_EBITDA', 'ShareholderYield',
        'FiveYDivGrowth', 'PayoutRatio', 'Beta', 'RSI', 'PriceVs200SMA',
        'RelativeStrength', 'CurrentRatio', 'Total_Equity', 'FCF', 'EBIT', 'Interest_Expense',
        'Filing_Price', 'NetDebt',
    }

    fund_mtime = os.path.getmtime(csv_path)
    if _BACKTEST_DATA_CACHE['fund_df'] is None or _BACKTEST_DATA_CACHE['fund_mtime'] != fund_mtime:
        t0_csv = time.perf_counter()
        df = pd.read_csv(csv_path, usecols=lambda c: c in needed_fund_cols)
        if df.empty:
            raise ValueError("Historical fundamental data file is empty.")

        float_cols = df.select_dtypes(include=['float64']).columns
        if not float_cols.empty:
            df[float_cols] = df[float_cols].astype('float32')

        df['Ticker'] = df['Ticker'].astype(str).str.strip().str.upper()
        if 'Sector' not in df.columns:
            df['Sector'] = df['GICS_Sector'].fillna('').astype(str).str.strip() if 'GICS_Sector' in df.columns else ''
        else:
            df['Sector'] = df['Sector'].fillna(df.get('GICS_Sector', '')).astype(str).str.strip()

        df['Quarter_End_Date'] = pd.to_datetime(df['Quarter_End_Date']).dt.tz_localize(None)

        # Point-in-Time Effective_Date resolution (Publish_Date -> raw SimFin Publish Date -> Quarter_End_Date + 45d lag)
        if 'Publish_Date' in df.columns:
            df['Effective_Date'] = pd.to_datetime(df['Publish_Date'], errors='coerce').dt.tz_localize(None)
            df['Effective_Date'] = df['Effective_Date'].fillna(df['Quarter_End_Date'] + pd.Timedelta(days=45))
        else:
            inc_candidates = [
                os.path.join(project_root, 'data', 'raw_simfin', 'us-income-ttm.csv'),
                os.path.join('data', 'raw_simfin', 'us-income-ttm.csv'),
            ]
            inc_path = next((p for p in inc_candidates if os.path.exists(p)), None)
            if inc_path:
                try:
                    inc_df = pd.read_csv(inc_path, sep=';', usecols=['Ticker', 'Report Date', 'Publish Date'])
                    inc_df['Ticker'] = inc_df['Ticker'].astype(str).str.strip().str.upper()
                    inc_df['Quarter_End_Date'] = pd.to_datetime(inc_df['Report Date'], errors='coerce').dt.tz_localize(None)
                    inc_df['Pub_DT'] = pd.to_datetime(inc_df['Publish Date'], errors='coerce').dt.tz_localize(None)
                    inc_df = inc_df.dropna(subset=['Ticker', 'Quarter_End_Date']).drop_duplicates(
                        subset=['Ticker', 'Quarter_End_Date'], keep='last'
                    )
                    df = df.merge(inc_df[['Ticker', 'Quarter_End_Date', 'Pub_DT']], on=['Ticker', 'Quarter_End_Date'], how='left')
                    df['Effective_Date'] = df['Pub_DT'].fillna(df['Quarter_End_Date'] + pd.Timedelta(days=45))
                    df.drop(columns=['Pub_DT'], inplace=True, errors='ignore')
                except Exception:
                    df['Effective_Date'] = df['Quarter_End_Date'] + pd.Timedelta(days=45)
            else:
                df['Effective_Date'] = df['Quarter_End_Date'] + pd.Timedelta(days=45)

        # Ensure Effective_Date is never earlier than Quarter_End_Date
        df['Effective_Date'] = df[['Quarter_End_Date', 'Effective_Date']].max(axis=1)
        df = df[df['MarketCap'].fillna(0.0) > 0.0].copy()
        df.sort_values(['Quarter_End_Date', 'Effective_Date'], inplace=True)
        df.reset_index(drop=True, inplace=True)

        _BACKTEST_DATA_CACHE['fund_df'] = df
        _BACKTEST_DATA_CACHE['fund_mtime'] = fund_mtime
        _BACKTEST_RESULT_CACHE.clear()
        t1_csv = time.perf_counter()
        print(f"[PROFILER] Backtest Fundamental CSV Loading & PIT Alignment: {t1_csv - t0_csv:.3f}s")
    else:
        df = _BACKTEST_DATA_CACHE['fund_df']

    parquet_candidates = [
        os.path.join(project_root, 'data', 'us-shareprices-daily.parquet'),
        os.path.join(project_root, 'data', 'raw_simfin', 'us-shareprices-daily.parquet'),
        os.path.join('data', 'us-shareprices-daily.parquet'),
        os.path.join('data', 'raw_simfin', 'us-shareprices-daily.parquet'),
    ]
    simfin_parquet_path = next((p for p in parquet_candidates if os.path.exists(p)), None)
    simfin_csv_candidates = [
        os.path.join(project_root, 'data', 'raw_simfin', 'us-shareprices-daily.csv'),
        os.path.join('data', 'raw_simfin', 'us-shareprices-daily.csv'),
    ]
    simfin_csv_path = next((p for p in simfin_csv_candidates if os.path.exists(p)), None)

    spy_candidates = [
        os.path.join(project_root, 'data', 'spy_historical.csv'),
        os.path.join('data', 'spy_historical.csv'),
    ]
    spy_path = next((p for p in spy_candidates if os.path.exists(p)), None)
    if not spy_path:
        raise ValueError("Benchmark SPY historical data is missing.")

    price_source_path = simfin_parquet_path or simfin_csv_path
    if not price_source_path:
        raise ValueError("Historical price data is missing for selected target universe.")

    price_mtime = os.path.getmtime(price_source_path)
    if (
        _BACKTEST_DATA_CACHE['price_df'] is None
        or _BACKTEST_DATA_CACHE['volume_df'] is None
        or _BACKTEST_DATA_CACHE['spy_s'] is None
        or _BACKTEST_DATA_CACHE['price_mtime'] != price_mtime
    ):
        t0_p2 = time.perf_counter()
        universe_tickers = df['Ticker'].unique().tolist()
        if simfin_parquet_path:
            max_ds_date = discover_parquet_max_date(simfin_parquet_path)
            min_fund_dt = df['Quarter_End_Date'].min() if not df.empty else (max_ds_date - pd.DateOffset(years=5))
            min_parquet_date = min(min_fund_dt, max_ds_date - pd.DateOffset(years=6)) - pd.Timedelta(days=370)
            price_df, volume_df = load_parquet_price_matrix(
                simfin_parquet_path,
                tickers=universe_tickers,
                min_date=min_parquet_date,
                include_volume=True,
            )
        else:
            raw_p = pd.read_csv(
                simfin_csv_path,
                sep=';',
                usecols=['Date', 'Ticker', 'Adj. Close', 'Close', 'Volume'],
                dtype={'Close': 'float32', 'Adj. Close': 'float32', 'Volume': 'float32'},
            )
            raw_p['Ticker'] = raw_p['Ticker'].astype(str).str.strip().str.upper()
            raw_p = raw_p[raw_p['Ticker'].isin(universe_tickers)]
            raw_p['Date'] = pd.to_datetime(raw_p['Date']).dt.tz_localize(None)
            raw_p['Price'] = raw_p['Adj. Close'].fillna(raw_p['Close']).astype('float32')
            raw_p.drop(columns=['Adj. Close', 'Close'], inplace=True, errors='ignore')
            price_df = raw_p.pivot(index='Date', columns='Ticker', values='Price').sort_index().astype('float32')
            volume_df = raw_p.pivot(index='Date', columns='Ticker', values='Volume').reindex(
                index=price_df.index, columns=price_df.columns
            ).astype('float32')
            del raw_p
        _release_arrow_memory()

        spy_df = pd.read_csv(spy_path, usecols=['Date', 'SPY_Adj_Close'], dtype={'SPY_Adj_Close': 'float32'})
        spy_df['Date'] = pd.to_datetime(spy_df['Date']).dt.tz_localize(None)
        spy_s = spy_df.set_index('Date')['SPY_Adj_Close'].sort_index().astype('float32')
        del spy_df

        _BACKTEST_DATA_CACHE['price_df'] = price_df
        _BACKTEST_DATA_CACHE['volume_df'] = volume_df
        _BACKTEST_DATA_CACHE['spy_s'] = spy_s
        _BACKTEST_DATA_CACHE['price_mtime'] = price_mtime
        _BACKTEST_RESULT_CACHE.clear()
        t1_p2 = time.perf_counter()
        print(f"[PROFILER] Backtest Price+Volume Matrix Hydration ({len(price_df.columns)} tickers): {t1_p2 - t0_p2:.3f}s")
    else:
        price_df = _BACKTEST_DATA_CACHE['price_df']
        volume_df = _BACKTEST_DATA_CACHE['volume_df']
        spy_s = _BACKTEST_DATA_CACHE['spy_s']

    return df, price_df, volume_df, spy_s


def run_backtest(
    tickers=None,
    time_window='3y',
    weights=None,
    strategy=None,
    allowed_sectors=None,
    min_market_cap=None,
    max_market_cap=None,
    cost_bps=10.0,
):
    """
    Perform a point-in-time (PIT) quarterly drifting Buy-and-Hold simulation aligned
    with the live Screener pipeline (Wave 2 helpers, strict < T_k filing lag, 270-day
    staleness cutoff, rebalance-date Mark-to-Market, 20-day PIT ADTV >= $5M gatekeeper,
    zero-look-ahead anchor tradability, cash-freeze delisting/halt preservation, and
    transparent one-way transaction cost deduction).

    Note: `tickers` is a deprecated legacy parameter intentionally ignored so that
    live-snapshot tickers passed by `/api/backtest` never introduce look-ahead bias
    into historical point-in-time screening.
    """
    # 1. Clean and validate inputs
    window_clean = str(time_window or '3y').strip().lower()
    if window_clean not in ('1y', '3y', '5y', '10y'):
        window_clean = '3y'

    if weights is None or len(weights) != 16:
        weights_clean = [1.0] * 16
    else:
        weights_clean = [max(0.0, _safe_float(w, 0.0)) for w in weights]

    if strategy is None:
        strategy_norm = None
    else:
        s_clean = str(strategy).strip().lower().replace('_', '-')
        if not s_clean or s_clean == 'custom':
            strategy_norm = None
        elif s_clean in VALID_STRATEGIES:
            strategy_norm = s_clean
        else:
            strategy_norm = None

    if allowed_sectors is None:
        allowed_sectors_clean = None
    elif isinstance(allowed_sectors, str):
        s_val = allowed_sectors.strip()
        allowed_sectors_clean = [s_val] if s_val else None
    else:
        cleaned_list = [str(s).strip() for s in allowed_sectors if s and str(s).strip()]
        allowed_sectors_clean = cleaned_list if cleaned_list else None

    min_cap_clean = None
    if min_market_cap is not None:
        try:
            min_cap_clean = float(min_market_cap)
        except (ValueError, TypeError):
            raise ValueError("min_market_cap must be a finite numeric value.")
        if not math.isfinite(min_cap_clean):
            raise ValueError("min_market_cap must be a finite numeric value.")

    max_cap_clean = None
    if max_market_cap is not None:
        try:
            max_cap_clean = float(max_market_cap)
        except (ValueError, TypeError):
            raise ValueError("max_market_cap must be a finite numeric value.")
        if not math.isfinite(max_cap_clean):
            raise ValueError("max_market_cap must be a finite numeric value.")

    if min_cap_clean is not None and max_cap_clean is not None and min_cap_clean > max_cap_clean:
        raise ValueError("min_market_cap cannot be greater than max_market_cap.")

    try:
        cost_bps_clean = float(cost_bps)
    except (ValueError, TypeError):
        raise ValueError("cost_bps must be a finite non-negative numeric value.")
    if not math.isfinite(cost_bps_clean) or cost_bps_clean < 0.0:
        raise ValueError("cost_bps must be a finite non-negative numeric value.")

    df, full_price_df, full_volume_df, spy_full = _get_backtest_datasets()
    if df.empty or full_price_df.empty:
        raise ValueError("Historical fundamental or price dataset is empty.")

    # Check bounded LRU result cache
    sectors_key = tuple(sorted(s.lower() for s in allowed_sectors_clean)) if allowed_sectors_clean else None
    min_cap_key = round(min_cap_clean, 2) if min_cap_clean is not None else None
    max_cap_key = round(max_cap_clean, 2) if max_cap_clean is not None else None
    cache_key = (
        _BACKTEST_DATA_CACHE['fund_mtime'],
        _BACKTEST_DATA_CACHE['price_mtime'],
        window_clean,
        tuple(round(w, 6) for w in weights_clean),
        strategy_norm,
        sectors_key,
        min_cap_key,
        max_cap_key,
        round(cost_bps_clean, 6),
    )
    if cache_key in _BACKTEST_RESULT_CACHE:
        _BACKTEST_RESULT_CACHE.move_to_end(cache_key)
        return _clone_backtest_result(_BACKTEST_RESULT_CACHE[cache_key])

    # Determine rebalancing frequency based on strategy profile
    rebalance_freqs = {
        'momentum': 3,
        'hyper-growth': 6,
        'quality': 6,
        'deep-value': 3,
        'income': 3,
        'custom': 3,
    }
    strategy_clean = strategy_norm or 'custom'
    freq_months = rebalance_freqs.get(strategy_clean, 3)

    # Align simulation bounds strictly to actual offline trading sessions (zero datetime.now() dependence)
    trading_cal = full_price_df.index
    spy_valid = spy_full.dropna()
    spy_valid = spy_valid[np.isfinite(spy_valid.to_numpy(dtype=np.float64)) & (spy_valid.to_numpy(dtype=np.float64) > 0.0)]
    if spy_valid.empty:
        raise ValueError("Benchmark SPY historical data contains no valid positive prices.")

    max_price_date = pd.Timestamp(trading_cal[-1]).tz_localize(None)
    max_spy_date = pd.Timestamp(spy_valid.index[-1]).tz_localize(None)
    raw_end = min(max_price_date, max_spy_date)
    end_pos = int(trading_cal.searchsorted(raw_end, side='right')) - 1
    if end_pos < 0:
        raise ValueError("No valid trading sessions available on or before benchmark end date.")
    end_date = pd.Timestamp(trading_cal[end_pos]).tz_localize(None)

    years_map = {'1y': 1, '3y': 3, '5y': 5, '10y': 10}
    target_start = (end_date - pd.DateOffset(years=years_map[window_clean])).tz_localize(None)

    # Earliest trading day strictly after >= 100 unique tickers have published filings (strict < T_0)
    first_eff = df.groupby('Ticker')['Effective_Date'].min().sort_values()
    min_pit_eff = first_eff.iloc[min(100, len(first_eff)) - 1]
    pit_pos = int(trading_cal.searchsorted(min_pit_eff, side='right'))
    if pit_pos >= len(trading_cal):
        raise ValueError("No trading sessions exist after minimum PIT fundamental coverage date.")

    min_avail = max(
        pd.Timestamp(trading_cal[pit_pos]).tz_localize(None),
        pd.Timestamp(trading_cal[0]).tz_localize(None),
        pd.Timestamp(spy_valid.index[0]).tz_localize(None),
    )

    if target_start <= min_avail:
        start_pos = int(trading_cal.searchsorted(min_avail, side='left'))
    else:
        start_pos = int(trading_cal.searchsorted(target_start, side='right')) - 1

    if start_pos < 0 or start_pos >= len(trading_cal):
        raise ValueError("No matching historical trading anchor in the selected time window.")
    start_anchor = pd.Timestamp(trading_cal[start_pos]).tz_localize(None)
    if start_anchor >= end_date:
        raise ValueError("No matching historical quarter anchors in the selected time window.")

    warnings_list = []
    if (start_anchor - target_start).days > 7:
        warnings_list.append({
            "code": "WINDOW_TRUNCATED",
            "requested_start": target_start.strftime('%Y-%m-%d'),
            "effective_start": start_anchor.strftime('%Y-%m-%d'),
            "message": (
                f"Requested {window_clean} window start ({target_start.strftime('%Y-%m-%d')}) "
                f"was truncated to {start_anchor.strftime('%Y-%m-%d')} due to point-in-time filing availability."
            ),
        })

    # Build trading-session-aligned rebalance schedule spaced by `freq_months` months
    selected_anchors = [start_anchor]
    step_k = 1
    while True:
        cal_dt = (start_anchor + pd.DateOffset(months=freq_months * step_k)).tz_localize(None)
        if cal_dt >= end_date:
            break
        pos = int(trading_cal.searchsorted(cal_dt, side='right')) - 1
        if pos >= 0:
            snapped = pd.Timestamp(trading_cal[pos]).tz_localize(None)
            if snapped > selected_anchors[-1] and snapped < end_date:
                selected_anchors.append(snapped)
        step_k += 1

    # ── PHASE 1: Point-in-Time Fundamental & Technical Screening ─────────────
    periods = []
    for k, t_k in enumerate(selected_anchors):
        t_k_dt = pd.Timestamp(t_k).tz_localize(None)
        hold_end = pd.Timestamp(selected_anchors[k + 1]).tz_localize(None) if k < len(selected_anchors) - 1 else end_date
        if t_k_dt < hold_end:
            periods.append({
                'anchor': t_k_dt,
                'end': hold_end,
                'tickers': [],
            })

    if not periods:
        raise ValueError("No valid holding periods exist in the selected time window.")

    empty_quarters = 0
    needed_tickers = set()

    t0_phase1 = time.perf_counter()
    for p in periods:
        t0_q = time.perf_counter()
        t_k = p['anchor']

        # Strict < t_k lag prevents after-hours filings on rebalance day from leaking into Close(t_k)
        panel_slice = df[df['Effective_Date'] < t_k]
        if panel_slice.empty:
            empty_quarters += 1
            warnings_list.append({
                "code": "EMPTY_QUARTER_CASH",
                "date": t_k.strftime('%Y-%m-%d'),
                "period_end": p['end'].strftime('%Y-%m-%d'),
                "message": (
                    f"No qualifying equities at rebalance {t_k.strftime('%Y-%m-%d')}; "
                    f"holding 100% cash (0.0% return) through {p['end'].strftime('%Y-%m-%d')}."
                ),
            })
            continue

        snapshot_df = panel_slice.drop_duplicates(subset=['Ticker'], keep='last').copy()

        # 270-day staleness cutoff (matches Wave 2 Screener contract)
        snapshot_df = filter_stale_filings(
            snapshot_df, t_k, max_age_days=STALENESS_MAX_DAYS, date_col='Effective_Date'
        )
        if snapshot_df.empty:
            empty_quarters += 1
            warnings_list.append({
                "code": "EMPTY_QUARTER_CASH",
                "date": t_k.strftime('%Y-%m-%d'),
                "period_end": p['end'].strftime('%Y-%m-%d'),
                "message": (
                    f"No qualifying equities at rebalance {t_k.strftime('%Y-%m-%d')}; "
                    f"holding 100% cash (0.0% return) through {p['end'].strftime('%Y-%m-%d')}."
                ),
            })
            continue

        # Zero-look-ahead exact anchor-day close (lag=0, no 5-day tail ffill) prevents post-delisting zombies
        anchor_px_raw = full_price_df.loc[t_k]
        anchor_px = anchor_px_raw.where(np.isfinite(anchor_px_raw) & (anchor_px_raw > 0.0))

        # Trailing 20-day PIT ADTV (price * volume, preserving NaN)
        p20 = full_price_df.loc[:t_k].tail(20)
        v20 = full_volume_df.loc[:t_k].tail(20)
        adtv_20 = (p20 * v20).mean(axis=0).astype('float32')

        snapshot_df['LatestPrice'] = snapshot_df['Ticker'].map(anchor_px).astype('float32')
        snapshot_df['ADTV'] = snapshot_df['Ticker'].map(adtv_20).astype('float32')

        # Rebalance-date Mark-to-Market rescaling before pruning and screening
        snapshot_df = apply_mark_to_market_vectorized(snapshot_df, anchor_px)

        # Recompute Point-in-Time Technical Indicators strictly from prices <= t_k (preserving NaN)
        price_slice = full_price_df.loc[:t_k].tail(260)
        spy_slice = spy_full.loc[:t_k].tail(260)
        valid_cols = [t for t in snapshot_df['Ticker'].tolist() if t in price_slice.columns]
        if len(price_slice) >= 2 and len(spy_slice) >= 2 and valid_cols:
            rs_s, sma_s, rsi_s, beta_s, _ = compute_vectorized_tech_series(
                price_slice[valid_cols], spy_slice, log_diag=False
            )
            snapshot_df['RelativeStrength'] = snapshot_df['Ticker'].map(rs_s).astype('float32')
            snapshot_df['PriceVs200SMA'] = snapshot_df['Ticker'].map(sma_s).astype('float32')
            snapshot_df['RSI'] = snapshot_df['Ticker'].map(rsi_s).astype('float32')
            snapshot_df['Beta'] = snapshot_df['Ticker'].map(beta_s).astype('float32')
        else:
            for col in ('RelativeStrength', 'PriceVs200SMA', 'RSI', 'Beta'):
                snapshot_df[col] = np.float32(np.nan)

        top_10 = []
        try:
            normalized_snapshot = normalize_stocks(
                snapshot_df,
                strategy=strategy_norm,
                allowed_sectors=allowed_sectors_clean,
                min_market_cap=min_cap_clean,
                max_market_cap=max_cap_clean,
                global_stocks_list=snapshot_df,
                use_live_tech_cache=False,
                return_df=True,
            )

            if not normalized_snapshot.empty:
                scored_stocks = run_financial_engine(normalized_snapshot, weights_clean)
                for s in scored_stocks:
                    sym = s['Ticker']
                    px_val = anchor_px.get(sym, np.nan)
                    if sym in full_price_df.columns and pd.notna(px_val) and float(px_val) > 0.0:
                        top_10.append(sym)
                        if len(top_10) >= 10:
                            break
                del scored_stocks
            del normalized_snapshot
        except Exception as e:
            print(f"Error scoring portfolio at {t_k}: {e}")
            top_10 = []
        del snapshot_df

        if top_10:
            p['tickers'] = top_10
            needed_tickers.update(top_10)
        else:
            p['tickers'] = []
            empty_quarters += 1
            warnings_list.append({
                "code": "EMPTY_QUARTER_CASH",
                "date": t_k.strftime('%Y-%m-%d'),
                "period_end": p['end'].strftime('%Y-%m-%d'),
                "message": (
                    f"No qualifying equities at rebalance {t_k.strftime('%Y-%m-%d')}; "
                    f"holding 100% cash (0.0% return) through {p['end'].strftime('%Y-%m-%d')}."
                ),
            })

        t1_q = time.perf_counter()
        print(f"[PROFILER] Quarter {t_k.date()} Processing: {t1_q - t0_q:.3f}s ({len(top_10)} selected)")

    t1_phase1 = time.perf_counter()
    print(f"[PROFILER] Phase 1 Total Fundamental Screening: {t1_phase1 - t0_phase1:.3f}s")
    print(f"[Backtest Engine] Identified {len(needed_tickers)} unique equities across {len(periods)} periods ({empty_quarters} empty cash quarters).")

    # ── PHASE 2: Quarterly Drifting Buy-and-Hold Simulation (Cash-Freeze) ────
    t0_p2 = time.perf_counter()
    sim_dates = full_price_df.loc[start_anchor:end_date].index
    n_sim = len(sim_dates)
    if n_sim < 2:
        raise ValueError("Insufficient trading days in the selected time window.")

    # Align SPY strictly forward-filled from historical closes (zero bfill look-ahead)
    spy_aligned_full = spy_full.reindex(trading_cal).ffill()
    spy_px = spy_aligned_full.loc[sim_dates].to_numpy(dtype=np.float64)
    if not (np.isfinite(spy_px[0]) and spy_px[0] > 0.0):
        raise ValueError(f"Benchmark SPY price missing on effective start date {start_anchor.strftime('%Y-%m-%d')}.")
    spy_px = pd.Series(spy_px).ffill().to_numpy(dtype=np.float64)
    spy_cum = spy_px / spy_px[0]

    port_equity = np.ones(n_sim, dtype=np.float64)
    e_net_cur = 1.0
    e_gross_cur = 1.0
    w_drifted = {}
    w_cash_drifted = 1.0
    rebalance_turnovers = []
    cost_rate_per_unit = cost_bps_clean / 10000.0

    for k, p in enumerate(periods):
        t_k = p['anchor']
        t_next = p['end']
        tickers_k = p['tickers']

        n_k = len(tickers_k)
        w_target = {t: 1.0 / n_k for t in tickers_k} if n_k > 0 else {}
        w_cash_target = 0.0 if n_k > 0 else 1.0

        # Exact equity traded notional fraction: sum_i |w_target_i - w_drifted_i|
        all_keys = set(w_drifted.keys()) | set(w_target.keys())
        traded_fraction = sum(abs(w_target.get(t, 0.0) - w_drifted.get(t, 0.0)) for t in all_keys)
        one_way_to = 0.5 * (traded_fraction + abs(w_cash_target - w_cash_drifted))
        if k >= 1:
            rebalance_turnovers.append(one_way_to)

        cost_rate = min(max(traded_fraction * cost_rate_per_unit, 0.0), 1.0)
        e_net_post = e_net_cur * (1.0 - cost_rate)
        e_gross_post = e_gross_cur

        hold_mask = (sim_dates > t_k) & (sim_dates <= t_next)
        n_hold = int(hold_mask.sum())
        if n_hold == 0:
            continue

        if n_k == 0:
            # 100% cash (0.0% intra-quarter return)
            port_equity[hold_mask] = e_net_post
            e_net_cur = e_net_post
            e_gross_cur = e_gross_post
            w_drifted = {}
            w_cash_drifted = 1.0
        else:
            # Intra-quarter ffill (no limit) freezes mid-quarter delistings at last traded cash value
            # and preserves >5-day halt reopen jumps/crashes exactly on reopen day.
            sub_px_df = full_price_df.loc[t_k:t_next, tickers_k]
            sub_px_clean = sub_px_df.where(np.isfinite(sub_px_df) & (sub_px_df > 0.0)).ffill()
            p_entry = sub_px_clean.iloc[0].to_numpy(dtype=np.float64)
            p_hold = sub_px_clean.iloc[1:].to_numpy(dtype=np.float64)
            if len(p_hold) != n_hold:
                raise ValueError(f"Holding period alignment mismatch at {t_k.strftime('%Y-%m-%d')}: {len(p_hold)} vs {n_hold}.")

            price_rel = p_hold / p_entry[None, :]
            sleeve_vals_net = (e_net_post / n_k) * price_rel
            e_period_net = sleeve_vals_net.sum(axis=1)
            port_equity[hold_mask] = e_period_net

            e_net_cur = float(e_period_net[-1])
            e_gross_cur = float(((e_gross_post / n_k) * price_rel[-1]).sum())
            if e_net_cur > 1e-12:
                w_drifted = {t: float(sleeve_vals_net[-1, j] / e_net_cur) for j, t in enumerate(tickers_k)}
                w_cash_drifted = 0.0
            else:
                w_drifted = {}
                w_cash_drifted = 1.0

    t1_p2 = time.perf_counter()
    print(f"[PROFILER] Phase 2 Drifting B&H Simulation ({n_sim} trading days): {t1_p2 - t0_p2:.3f}s")

    # ── KPI Calculation (exclude synthetic Day-0 0.0 return) ─────────────────
    r_p = port_equity[1:] / np.maximum(port_equity[:-1], 1e-12) - 1.0
    r_spy = spy_cum[1:] / np.maximum(spy_cum[:-1], 1e-12) - 1.0
    r_p = np.nan_to_num(r_p, nan=0.0, posinf=0.0, neginf=0.0)
    r_spy = np.nan_to_num(r_spy, nan=0.0, posinf=0.0, neginf=0.0)

    cal_days = int((sim_dates[-1] - sim_dates[0]).days)
    cal_years = (cal_days / CALENDAR_DAYS_PER_YEAR) if cal_days > 0 else max(len(r_p) / TRADING_DAYS_PER_YEAR, 1.0 / CALENDAR_DAYS_PER_YEAR)

    p_last = max(0.0001, _safe_float(port_equity[-1], 1.0))
    s_last = max(0.0001, _safe_float(spy_cum[-1], 1.0))
    port_ann_return = _safe_float(p_last ** (1.0 / cal_years) - 1.0, 0.0)
    spy_ann_return = _safe_float(s_last ** (1.0 / cal_years) - 1.0, 0.0)

    port_vol = _safe_float(float(np.std(r_p, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(r_p) > 1 else 0.0, 0.0)
    spy_vol = _safe_float(float(np.std(r_spy, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(r_spy) > 1 else 0.0, 0.0)

    port_sharpe = _safe_float((float(np.mean(r_p)) * TRADING_DAYS_PER_YEAR - RISK_FREE_ANNUAL) / port_vol if port_vol > 1e-12 else 0.0, 0.0)
    spy_sharpe = _safe_float((float(np.mean(r_spy)) * TRADING_DAYS_PER_YEAR - RISK_FREE_ANNUAL) / spy_vol if spy_vol > 1e-12 else 0.0, 0.0)

    spy_var = float(np.var(r_spy, ddof=1)) if len(r_spy) > 1 else 0.0
    if spy_var > 1e-12:
        cov_ps = float(np.cov(r_p, r_spy, ddof=1)[0, 1])
        port_beta = _safe_float(cov_ps / spy_var, 0.0)
    else:
        port_beta = 0.0

    jensen_alpha = _safe_float(port_ann_return - (RISK_FREE_ANNUAL + port_beta * (spy_ann_return - RISK_FREE_ANNUAL)), 0.0)
    excess_return = _safe_float(port_ann_return - spy_ann_return, 0.0)

    port_peak = np.maximum.accumulate(port_equity)
    port_max_dd = _safe_float(float(np.min((port_equity - port_peak) / np.maximum(port_peak, 1e-12))), 0.0)
    spy_peak = np.maximum.accumulate(spy_cum)
    spy_max_dd = _safe_float(float(np.min((spy_cum - spy_peak) / np.maximum(spy_peak, 1e-12))), 0.0)

    rebalance_count = len(rebalance_turnovers)
    total_turnover = _safe_float(sum(rebalance_turnovers), 0.0)
    avg_quarterly_turnover = _safe_float(total_turnover / rebalance_count if rebalance_count > 0 else 0.0, 0.0)
    total_cost_drag_pct = _safe_float((e_gross_cur - e_net_cur) * 100.0, 0.0)

    # Format output series vectorized
    date_strs = sim_dates.strftime('%Y-%m-%d')
    p_vals = np.round(port_equity, 4)
    s_vals = np.round(spy_cum, 4)
    performance_series = [
        {"date": d_s, "portfolio_return": float(p_v), "spy_return": float(s_v)}
        for d_s, p_v, s_v in zip(date_strs, p_vals, s_vals)
    ]

    result = {
        "performance_series": performance_series,
        "warnings": warnings_list,
        "metrics": {
            "portfolio_sharpe": round(port_sharpe, 4),
            "spy_sharpe": round(spy_sharpe, 4),
            "portfolio_max_drawdown": round(port_max_dd, 4),
            "spy_max_drawdown": round(spy_max_dd, 4),
            "total_alpha": round(jensen_alpha, 4),
            "jensen_alpha": round(jensen_alpha, 4),
            "excess_return": round(excess_return, 4),
            "portfolio_beta": round(port_beta, 4),
            "portfolio_annualized_return": round(port_ann_return, 4),
            "spy_annualized_return": round(spy_ann_return, 4),
            "portfolio_volatility": round(port_vol, 4),
            "spy_volatility": round(spy_vol, 4),
            "cost_bps": round(cost_bps_clean, 4),
            "avg_quarterly_turnover": round(avg_quarterly_turnover, 4),
            "total_turnover": round(total_turnover, 4),
            "total_cost_drag_pct": round(total_cost_drag_pct, 4),
            "empty_quarters": int(empty_quarters),
            "rebalance_count": int(rebalance_count),
            "effective_start_date": sim_dates[0].strftime('%Y-%m-%d'),
            "effective_end_date": sim_dates[-1].strftime('%Y-%m-%d'),
            "requested_window": window_clean,
            "trading_days": int(n_sim),
            "calendar_years": round(cal_years, 4),
        },
    }

    _BACKTEST_RESULT_CACHE[cache_key] = _clone_backtest_result(result)
    _BACKTEST_RESULT_CACHE.move_to_end(cache_key)
    while len(_BACKTEST_RESULT_CACHE) > _BACKTEST_RESULT_CACHE_MAX:
        _BACKTEST_RESULT_CACHE.popitem(last=False)

    _release_arrow_memory()
    return result

