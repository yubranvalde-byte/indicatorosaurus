import ctypes
import os
import math
import statistics
import csv
import gc
import time
import requests
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Configure PyArrow to use the system memory allocator and single-threaded I/O
# so temporary Parquet buffers are returned immediately to the OS instead of retained
# across multi-thread arenas.
try:
    if hasattr(pa, "set_memory_pool"):
        pa.set_memory_pool(pa.system_memory_pool())
    if hasattr(pa, "set_cpu_count"):
        pa.set_cpu_count(1)
    if hasattr(pa, "set_io_thread_count"):
        pa.set_io_thread_count(1)
except Exception:
    pass


_libc_malloc_trim = None
if os.name != "nt":
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _libc.malloc_trim.argtypes = [ctypes.c_size_t]
        _libc.malloc_trim.restype = ctypes.c_int
        _libc_malloc_trim = _libc.malloc_trim
    except Exception:
        _libc_malloc_trim = None


def _release_arrow_memory(run_gc: bool = False):
    """Explicitly release unused PyArrow memory pool buffers and glibc heap arenas back to the OS."""
    if run_gc:
        gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if _libc_malloc_trim is not None:
        try:
            _libc_malloc_trim(0)
        except Exception:
            pass


def discover_parquet_max_date(parquet_path: str) -> pd.Timestamp:
    """
    Discover the maximum Date in a Parquet file in O(1) memory (~0 MB RAM)
    by inspecting PyArrow ParquetFile row-group footer statistics without reading
    data pages into Pandas.
    """
    pf = pq.ParquetFile(parquet_path)
    md = pf.metadata
    max_dt = None
    for r in range(md.num_row_groups):
        rg = md.row_group(r)
        for c in range(rg.num_columns):
            col_meta = rg.column(c)
            if col_meta.path_in_schema == "Date" and col_meta.statistics and col_meta.statistics.has_min_max:
                val = pd.Timestamp(col_meta.statistics.max)
                if max_dt is None or val > max_dt:
                    max_dt = val
    if max_dt is not None:
        if max_dt.tz is not None:
            max_dt = max_dt.tz_localize(None)
        return max_dt.normalize()
    return pd.Timestamp.now().normalize()

# ─── Constants ────────────────────────────────────────────────────────────────

NUM_INDICATORS = 16

# Strict column order matching fetch_static_data.py CSV_HEADER (positions 1-16)
INDICATOR_COLUMNS = [
    'TrailingPE',        # indicators[0]
    'EV_EBITDA',         # indicators[1] (replaced PEGRatio)
    'FCFYield',          # indicators[2]
    'RevenueGrowth',     # indicators[3]
    'EPSGrowth',         # indicators[4]
    'GrossMargin',       # indicators[5]
    'OperatingMargin',   # indicators[6]
    'ROIC',              # indicators[7]
    'NetDebt_EBITDA',    # indicators[8]
    'ShareholderYield',  # indicators[9] (replaced DividendYield)
    'FiveYDivGrowth',    # indicators[10]
    'PayoutRatio',       # indicators[11]
    'Beta',              # indicators[12]
    'RSI',               # indicators[13]
    'PriceVs200SMA',     # indicators[14]
    'RelativeStrength',  # indicators[15]
]

# Directionality flags: True = lower is better (inverted Sigmoid normalization)
LOWER_IS_BETTER = {
    'TrailingPE':     True,
    'EV_EBITDA':      True,
    'NetDebt_EBITDA': True,
    'Beta':           True,  # Defensive low-volatility (aligns with Safety & Income pillar)
}

STALENESS_MAX_DAYS = 270

# ─── Knock-out Filter Registry ────────────────────────────────────────────────
# Declarative Boolean gates applied PER STRATEGY before normalization.
# Each rule is a (column, operator, threshold) tuple evaluated against raw CSV values.
# Stocks failing ANY rule in their strategy's list are dropped entirely.
# 'CurrentRatio' is read from the CSV but is NOT in INDICATOR_COLUMNS —
# it acts as a pure filter gate and is never packed into the C struct.
INTRINSIC_KNOCKOUTS = {
    'deep-value': [
        ('FCFYield',         '>',  0.0   ),  # Must generate positive free cash flow
        ('OperatingMargin',  '>',  0.0   ),  # Must be profitable from core operations
    ],
    'hyper-growth': [
        ('RevenueGrowth',    '>',  0.0   ),  # Top-line must not be shrinking
        ('GrossMargin',      '>',  0.20  ),  # Baseline pricing power: >20%
    ],
    'income': [
        ('PayoutRatio',      '>',  0.0   ),  # Must have earnings (pays a dividend)
        ('PayoutRatio',      '<',  0.85  ),  # Sustainable payout: ceiling at 85%
        ('ShareholderYield', '>',  0.015 ),  # Minimum 1.5% annual shareholder yield
    ],
    'quality': [
        ('ROIC',             '>',  0.08  ),  # Return on assets proxy must exceed 8%
        ('CurrentRatio',     '>',  1.0   ),  # Short-term liquidity: assets > liabilities
    ],
}

DERIVED_KNOCKOUTS = {
    'momentum': [
        ('PriceVs200SMA',    '>',   1.0   ),  # Stock must trade strictly above its 200-day SMA
    ],
}

VALID_STRATEGIES = frozenset(list(INTRINSIC_KNOCKOUTS.keys()) + list(DERIVED_KNOCKOUTS.keys()))

# ─── Statistical Normalization Config (Phase 1) ────────────────────────────────
# Optimal bounds [L, U] and decay rates (sigma_L, sigma_R) for piecewise gaussian metrics.
# Goldilocks scope is strictly limited to PayoutRatio and RSI; all other indicators use monotonic Sigmoids.
GOLDILOCKS_PARAMS = {
    'PayoutRatio': {'L': 0.35, 'U': 0.70, 'sigma_L': 0.25, 'sigma_R': 0.20},
    'RSI':         {'L': 45.0, 'U': 60.0, 'sigma_L': 15.0, 'sigma_R': 10.0},
}

# ─── In-Memory TTL Cache & Tiingo API Ingestion ──────────────────────────────

_LIVE_DATA_CACHE = {
    'data': None,
    'timestamp': 0.0
}

_TECH_DATA_CACHE = {
    'price_df': None,
    'volume_df': None,
    'spy_s': None,
    'latest_prices': None,
    'adtv_series': None,
    'tech_map': None,
    'max_date': None,
    'timestamp': 0.0
}
CACHE_TTL_SECONDS = 1800.0  # 30 minutes TTL


def fetch_tiingo_live_data(tiingo_key, tickers_list, batch_size=50):
    """
    Fetches real-time stock prices from Tiingo API in chunks/batches of `batch_size` (default 50)
    to prevent HTTP 414 URI Too Long errors when querying large universes.
    Returns dictionary mapping upper-case ticker -> {'price': float32, 'volume': float32}.
    Explicitly frees HTTP buffers to prevent RAM bloat on Render.
    """
    if not tiingo_key or not tickers_list:
        return {}

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Token {tiingo_key}'
    }

    price_map = {}
    total_tickers = len(tickers_list)

    for i in range(0, total_tickers, batch_size):
        batch = tickers_list[i:i + batch_size]
        tickers_str = ",".join(batch)
        url = f"https://api.tiingo.com/iex/?tickers={tickers_str}"
        
        resp = None
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    if isinstance(data, list):
                        for item in data:
                            t_sym = str(item.get('ticker', '')).upper().strip()
                            p = item.get('last') or item.get('tngoLast') or item.get('prevClose')
                            v = item.get('volume', 0.0)
                            if t_sym and p is not None:
                                try:
                                    price_map[t_sym] = {
                                        'price': _safe_float(p),
                                        'volume': _safe_float(v)
                                    }
                                except (ValueError, TypeError):
                                    pass
                    del data
                except Exception as json_err:
                    print(f"[Tiingo API Warning] Batch {i//batch_size + 1} JSON decode failed: {json_err}")
            elif resp.status_code == 429:
                print("[Tiingo API Warning] Rate limit (HTTP 429) hit. Stopping API requests and returning accumulated quotes.")
                break
            else:
                print(f"[Tiingo API Warning] Batch {i//batch_size + 1} returned status code {resp.status_code}.")
        except Exception as e:
            print(f"[Tiingo API Error] Batch {i//batch_size + 1} failed: {e}")
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
                del resp
            time.sleep(0.15)  # Rate limit throttle delay (150ms) between batch HTTP requests

    gc.collect()
    if price_map:
        print(f"[Tiingo API] Successfully fetched real-time quotes for {len(price_map)} tickers in batches of {batch_size}.")
    return price_map


def _get_universe_ticker_whitelist(base_dir: str) -> list[str]:
    """
    Return the deduplicated list of upper-case ticker symbols in the fundamental/market
    universe so PyArrow Parquet reads only decompress relevant equities (~1,866 tickers)
    instead of all 5,000+ tickers in the raw SimFin lake.
    """
    tickers: set[str] = set()
    cached_df = _LIVE_DATA_CACHE.get('data')
    if isinstance(cached_df, pd.DataFrame) and not cached_df.empty and 'Ticker' in cached_df.columns:
        tickers.update(cached_df['Ticker'].dropna().astype(str).str.upper().str.strip().tolist())

    for fname in ('historical_fundamental_data.csv', 'market_data.csv'):
        fpath = os.path.join(base_dir, '..', 'data', fname)
        if os.path.exists(fpath):
            try:
                t_df = pd.read_csv(fpath, usecols=['Ticker'])
                if not t_df.empty:
                    tickers.update(t_df['Ticker'].dropna().astype(str).str.upper().str.strip().tolist())
            except Exception:
                pass
    tickers.discard('')
    return sorted(tickers)


def load_parquet_price_matrix(
    parquet_path: str,
    tickers: list[str] | None = None,
    min_date: pd.Timestamp | None = None,
    include_volume: bool = False,
    tail_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Build a (Date x Ticker) float32 price matrix (and optional volume matrix) directly
    by streaming PyArrow Parquet row groups one at a time (~200k rows / ~3MB per batch).
    Maps Ticker symbols to integer column indices purely in C++ via `pyarrow.compute.index_in`
    without ever allocating millions of Python `str` objects or calling `DataFrame.pivot()`.
    """
    pf = pq.ParquetFile(parquet_path)
    md = pf.metadata

    if not tickers:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        tickers = _get_universe_ticker_whitelist(base_dir)
    sorted_tickers = sorted(set(str(t).strip().upper() for t in (tickers or []) if t))
    if not sorted_tickers:
        return pd.DataFrame(), (pd.DataFrame() if include_volume else None)

    n_tickers = len(sorted_tickers)
    pa_tickers = pa.array(sorted_tickers, type=pa.string())

    min_ts = pd.Timestamp(min_date).tz_localize(None) if min_date is not None else None
    min_dt64 = min_ts.to_datetime64() if min_ts is not None else None

    date_col_idx = None
    if md.num_row_groups > 0:
        rg0 = md.row_group(0)
        for c in range(rg0.num_columns):
            if rg0.column(c).path_in_schema == "Date":
                date_col_idx = c
                break

    cols_to_read = ['Date', 'Ticker', 'Adj. Close', 'Close']
    if include_volume:
        cols_to_read.append('Volume')

    date_blocks: list[np.ndarray] = []
    p_blocks: list[np.ndarray] = []
    v_blocks: list[np.ndarray] = []

    for r in range(md.num_row_groups):
        if min_ts is not None and date_col_idx is not None:
            col_meta = md.row_group(r).column(date_col_idx)
            if col_meta.statistics and col_meta.statistics.has_min_max:
                rg_max = pd.Timestamp(col_meta.statistics.max).tz_localize(None)
                if rg_max < min_ts:
                    continue

        tbl = pf.read_row_group(r, columns=cols_to_read)
        if tbl.num_rows == 0:
            del tbl
            continue

        upper_tickers = pc.utf8_upper(tbl['Ticker'])
        col_idx_arr = pc.index_in(upper_tickers, value_set=pa_tickers)
        del upper_tickers
        valid_mask = pc.is_valid(col_idx_arr)
        tbl = tbl.filter(valid_mask)
        col_idx_arr = col_idx_arr.filter(valid_mask)
        del valid_mask

        if tbl.num_rows == 0:
            del tbl, col_idx_arr
            continue

        dates_np = tbl['Date'].to_numpy(zero_copy_only=False)
        col_idx_np = col_idx_arr.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        adj_np = tbl['Adj. Close'].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        close_np = tbl['Close'].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        price_np = np.where(np.isnan(adj_np), close_np, adj_np)
        if include_volume:
            vol_np = pc.cast(tbl['Volume'], pa.float32()).to_numpy(zero_copy_only=False)
        else:
            vol_np = None

        del tbl, col_idx_arr, adj_np, close_np

        if min_dt64 is not None and len(dates_np) > 0 and dates_np[0] < min_dt64:
            d_mask = dates_np >= min_dt64
            if not d_mask.any():
                del dates_np, col_idx_np, price_np, vol_np
                continue
            dates_np = dates_np[d_mask]
            col_idx_np = col_idx_np[d_mask]
            price_np = price_np[d_mask]
            if include_volume and vol_np is not None:
                vol_np = vol_np[d_mask]
            del d_mask

        rg_dates, inv_row = np.unique(dates_np, return_inverse=True)
        rg_p_mat = np.full((len(rg_dates), n_tickers), np.nan, dtype=np.float32)
        rg_p_mat[inv_row, col_idx_np] = price_np
        if include_volume and vol_np is not None:
            rg_v_mat = np.full((len(rg_dates), n_tickers), np.nan, dtype=np.float32)
            rg_v_mat[inv_row, col_idx_np] = vol_np
        else:
            rg_v_mat = None

        del dates_np, col_idx_np, price_np, vol_np, inv_row

        if date_blocks and rg_dates[0] == date_blocks[-1][-1]:
            valid_p = ~np.isnan(rg_p_mat[0])
            p_blocks[-1][-1, valid_p] = rg_p_mat[0, valid_p]
            if include_volume and rg_v_mat is not None:
                valid_v = ~np.isnan(rg_v_mat[0])
                v_blocks[-1][-1, valid_v] = rg_v_mat[0, valid_v]
            rg_dates = rg_dates[1:]
            rg_p_mat = rg_p_mat[1:]
            if include_volume and rg_v_mat is not None:
                rg_v_mat = rg_v_mat[1:]

        if len(rg_dates) > 0:
            date_blocks.append(rg_dates)
            p_blocks.append(rg_p_mat)
            if include_volume and rg_v_mat is not None:
                v_blocks.append(rg_v_mat)

    del pf, md, pa_tickers
    if not date_blocks:
        _release_arrow_memory()
        return pd.DataFrame(), (pd.DataFrame() if include_volume else None)

    full_dates = pd.DatetimeIndex(np.concatenate(date_blocks)).tz_localize(None)
    full_p_mat = np.vstack(p_blocks)
    del date_blocks, p_blocks
    if include_volume:
        full_v_mat = np.vstack(v_blocks)
        del v_blocks
    else:
        full_v_mat = None

    if not full_dates.is_monotonic_increasing:
        order = np.argsort(full_dates.values)
        full_dates = full_dates[order]
        full_p_mat = full_p_mat[order]
        if full_v_mat is not None:
            full_v_mat = full_v_mat[order]

    if tail_rows is not None and len(full_dates) > tail_rows:
        full_dates = full_dates[-tail_rows:]
        full_p_mat = full_p_mat[-tail_rows:]
        if full_v_mat is not None:
            full_v_mat = full_v_mat[-tail_rows:]

    valid_cols = ~np.isnan(full_p_mat).all(axis=0)
    if not valid_cols.all():
        active_tickers = [t for t, keep in zip(sorted_tickers, valid_cols) if keep]
        full_p_mat = np.ascontiguousarray(full_p_mat[:, valid_cols], dtype=np.float32)
        if full_v_mat is not None:
            full_v_mat = np.ascontiguousarray(full_v_mat[:, valid_cols], dtype=np.float32)
    else:
        active_tickers = sorted_tickers

    price_df = pd.DataFrame(full_p_mat, index=full_dates, columns=active_tickers, copy=False)
    price_df.index.name = 'Date'
    price_df.columns.name = 'Ticker'

    if include_volume and full_v_mat is not None:
        volume_df = pd.DataFrame(full_v_mat, index=full_dates, columns=active_tickers, copy=False)
        volume_df.index.name = 'Date'
        volume_df.columns.name = 'Ticker'
    else:
        volume_df = None

    _release_arrow_memory()
    return price_df, volume_df


def ensure_tech_cache():
    """
    Hydrates _TECH_DATA_CACHE from us-shareprices-daily.parquet and spy_historical.csv if missing or expired (30m TTL).
    Strictly bounds memory (<512MB Render limit) by:
      1. Discovering the Parquet max date from footer statistics in O(1) memory (~0 MB).
      2. Streaming matching row groups via `load_parquet_price_matrix` (zero Python string explosion, zero DataFrame.pivot).
      3. Pre-computing 1D Series (latest_prices, adtv_series) and tech_map immediately,
         then freeing the 2D price/volume matrices and releasing Arrow pool memory.
    Returns tuple of (price_df, volume_df, spy_s).
    """
    global _TECH_DATA_CACHE
    now = time.time()

    if (_TECH_DATA_CACHE.get('tech_map') is not None and
        _TECH_DATA_CACHE.get('latest_prices') is not None and
        _TECH_DATA_CACHE.get('adtv_series') is not None and
        _TECH_DATA_CACHE.get('spy_s') is not None and
        (now - _TECH_DATA_CACHE['timestamp']) < CACHE_TTL_SECONDS):
        print(f"[CACHE HIT] Technical Data Cache valid ({int(now - _TECH_DATA_CACHE['timestamp'])}s old).")
        return _TECH_DATA_CACHE['price_df'], _TECH_DATA_CACHE['volume_df'], _TECH_DATA_CACHE['spy_s']

    print("[CACHE MISS] Technical Data Cache expired or uninitialized. Reading Parquet/CSV...")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    simfin_parquet_candidates = [
        os.path.join(base_dir, '..', 'data', 'us-shareprices-daily.parquet'),
        os.path.join(base_dir, '..', 'data', 'raw_simfin', 'us-shareprices-daily.parquet'),
    ]
    simfin_parquet_path = next((p for p in simfin_parquet_candidates if os.path.exists(p)), None)

    spy_candidates = [
        os.path.join(base_dir, '..', 'data', 'spy_historical.csv'),
    ]
    spy_path = next((p for p in spy_candidates if os.path.exists(p)), None)

    if not simfin_parquet_path or not spy_path:
        print(f"CRITICAL PATH WARNING: Data files missing for technical indicator computation. Parquet: '{simfin_parquet_path}', SPY: '{spy_path}'")
        return None, None, None

    try:
        t0_io = time.perf_counter()
        # Discover terminal date from Parquet footer metadata in O(1) RAM without loading 6.2M rows
        max_ds_date = discover_parquet_max_date(simfin_parquet_path)
        wall_now = pd.Timestamp.now().normalize()
        effective_end = min(wall_now, max_ds_date)
        min_date = effective_end - pd.Timedelta(days=370)

        ticker_whitelist = _get_universe_ticker_whitelist(base_dir)
        full_price_df, full_volume_df = load_parquet_price_matrix(
            simfin_parquet_path,
            tickers=ticker_whitelist,
            min_date=min_date,
            include_volume=True,
            tail_rows=260,
        )
        if full_price_df.empty:
            _release_arrow_memory()
            return None, None, None

        # Load SPY benchmark history
        spy_df = pd.read_csv(spy_path, usecols=['Date', 'SPY_Adj_Close'])
        spy_df['Date'] = pd.to_datetime(spy_df['Date'])
        spy_full = spy_df.set_index('Date')['SPY_Adj_Close'].astype('float32').sort_index()
        del spy_df

        price_start_date = full_price_df.index[0]
        price_end_date = full_price_df.index[-1]
        full_spy_s = spy_full[(spy_full.index >= price_start_date) & (spy_full.index <= price_end_date)]
        if len(full_spy_s) < 2:
            full_spy_s = spy_full.tail(260)
        del spy_full

        latest_prices = full_price_df.ffill(limit=5).iloc[-1].astype('float32').rename('LatestPrice')
        adtv_series = (full_price_df.tail(20) * full_volume_df.tail(20)).mean(axis=0).astype('float32').rename('ADTV')

        # Pre-compute vectorized technical indicators immediately so 2D pivot matrices can be freed.
        # Preserve NaN (replace only +/-inf with NaN) so missing metrics never masquerade as neutral/bullish.
        rel_strength, price_vs_sma, rsi_14, beta_s, _ = compute_vectorized_tech_series(
            full_price_df, full_spy_s, log_diag=True
        )
        rs_arr = rel_strength.to_numpy(dtype=np.float64)
        sma_arr = price_vs_sma.to_numpy(dtype=np.float64)
        rsi_arr = rsi_14.to_numpy(dtype=np.float64)
        beta_arr = beta_s.to_numpy(dtype=np.float64)
        rs_arr = np.where(np.isfinite(rs_arr), rs_arr, np.nan)
        sma_arr = np.where(np.isfinite(sma_arr), sma_arr, np.nan)
        rsi_arr = np.where(np.isfinite(rsi_arr), rsi_arr, np.nan)
        beta_arr = np.where(np.isfinite(beta_arr), beta_arr, np.nan)

        full_map = {}
        for idx, ticker in enumerate(rel_strength.index):
            full_map[str(ticker).strip().upper()] = {
                'RelativeStrength': float(rs_arr[idx]),
                'PriceVs200SMA': float(sma_arr[idx]),
                'RSI': float(rsi_arr[idx]),
                'Beta': float(beta_arr[idx]),
            }

        del full_price_df, full_volume_df
        _TECH_DATA_CACHE['price_df'] = None
        _TECH_DATA_CACHE['volume_df'] = None
        _TECH_DATA_CACHE['spy_s'] = full_spy_s
        _TECH_DATA_CACHE['latest_prices'] = latest_prices
        _TECH_DATA_CACHE['adtv_series'] = adtv_series
        _TECH_DATA_CACHE['tech_map'] = full_map
        _TECH_DATA_CACHE['max_date'] = price_end_date
        _TECH_DATA_CACHE['timestamp'] = now
        _release_arrow_memory(run_gc=True)

        t1_io = time.perf_counter()
        print(f"[PROFILER] Technical Indicator Parquet/CSV I/O + Precompute (Cache Miss): {t1_io - t0_io:.3f}s")
        print(f"[Technical Indicators] Cache hydrated: Parquet {price_start_date.date()} -> {price_end_date.date()}, "
              f"SPY aligned {full_spy_s.index[0].date()} -> {full_spy_s.index[-1].date()} ({len(full_spy_s)} rows, {len(full_map)} tickers)")

        return None, None, full_spy_s
    except Exception as e:
        print(f"ERROR hydrating technical data cache: {e}")
        _release_arrow_memory()
        return None, None, None


def compute_vectorized_tech_series(price_df, spy_s, log_diag=False):
    """
    Pure vectorized technical indicator computation on a point-in-time price matrix `price_df`
    and aligned benchmark `spy_s` (strictly <= anchor date t_k).
    - RelativeStrength: active-span return from each ticker's first valid price vs SPY over the exact same span.
    - PriceVs200SMA: last valid price / 200-day SMA (requires >= 20 valid observations).
    - RSI: Wilder's 14-day EWM RSI (alpha=1/14, handles single-day gaps, preserves NaN if < 14 valid deltas).
    - Beta: OLS Beta over each ticker's jointly valid daily return overlap with SPY (requires >= 20 observations).
    Returns (rel_strength, price_vs_sma, rsi_14, beta_s, latest_px) as 1D Series indexed by Ticker with NaNs preserved.
    """
    cols = price_df.columns
    px_arr = price_df.to_numpy(dtype=np.float32, copy=False)
    n_rows, n_cols = px_arr.shape
    if n_rows == 0 or n_cols == 0:
        empty = pd.Series(np.full(n_cols, np.nan, dtype=np.float32), index=cols, dtype='float32')
        return empty, empty.copy(), empty.copy(), empty.copy(), empty.copy()

    import warnings
    valid_px = np.isfinite(px_arr) & (px_arr > 0.0)

    # Forward-fill up to 5 rows at the tail for latest_px and track exact last valid row index
    tail_k = min(6, n_rows)
    last_vals = np.full(n_cols, np.nan, dtype=np.float32)
    last_idx = np.full(n_cols, -1, dtype=np.int32)
    for step in range(1, tail_k + 1):
        row_pos = n_rows - step
        need_m = (last_idx < 0) & valid_px[row_pos]
        if need_m.any():
            last_vals[need_m] = px_arr[row_pos, need_m]
            last_idx[need_m] = row_pos
        if (last_idx >= 0).all():
            break
    last_px = pd.Series(last_vals, index=cols, dtype='float32')

    # 1. Active-span Relative Strength vs SPY (first valid price -> last valid price, min 20 trading days)
    MIN_RS_SPAN = 20
    has_any = valid_px.any(axis=0)
    first_idx = np.argmax(valid_px, axis=0)
    col_arange = np.arange(n_cols)
    first_vals = np.where(has_any, px_arr[first_idx, col_arange], np.nan).astype(np.float64)

    spy_aligned = spy_s.reindex(price_df.index).ffill().to_numpy(dtype=np.float64)
    spy_start = np.where(has_any, spy_aligned[first_idx], np.nan)
    spy_end = np.where(last_idx >= 0, spy_aligned[np.maximum(last_idx, 0)], np.nan)
    span_ok = (
        has_any
        & (last_idx >= 0)
        & ((last_idx - first_idx) >= MIN_RS_SPAN)
        & np.isfinite(first_vals) & (first_vals > 0.0)
        & np.isfinite(last_vals) & (last_vals > 0.0)
        & np.isfinite(spy_start) & (spy_start > 0.0)
        & np.isfinite(spy_end) & (spy_end > 0.0)
    )
    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stk_ret_span = (last_vals.astype(np.float64) - first_vals) / first_vals
        spy_ret_span = (spy_end - spy_start) / spy_start
        rs_vals = np.where(span_ok, stk_ret_span - spy_ret_span, np.nan).astype(np.float32)
    rel_strength = pd.Series(rs_vals, index=cols, dtype='float32')

    # 2. Vectorized Price vs 200-day Simple Moving Average (requires >= 20 valid prices)
    tail_200 = px_arr[-200:]
    tail_200_valid = np.isfinite(tail_200) & (tail_200 > 0.0)
    cnt_200 = tail_200_valid.sum(axis=0)
    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sma_200 = np.nanmean(np.where(tail_200_valid, tail_200, np.nan), axis=0)
        sma_ok = (cnt_200 >= 20) & np.isfinite(sma_200) & (sma_200 > 0.0) & np.isfinite(last_vals)
        p_sma_vals = np.where(sma_ok, last_vals / sma_200, np.nan).astype(np.float32)
    price_vs_sma = pd.Series(p_sma_vals, index=cols, dtype='float32')

    if log_diag:
        valid_sma = price_vs_sma.dropna()
        above_1_c = int((valid_sma > 1.0).sum())
        below_or_nan_c = len(price_vs_sma) - above_1_c
        sample_sma = [round(float(v), 4) for v in valid_sma.iloc[:5]] if not valid_sma.empty else []
        print(f"[DIAG] PriceVs200SMA statistics: Total tickers={len(price_vs_sma)}, > 1.0 count={above_1_c}, <= 1.0 / NaN count={below_or_nan_c}, Sample={sample_sma}")

    # 3. Unified Wilder's 14-day EWM RSI (alpha = 1/14; carries prev_valid_px across single-day quote gaps)
    RSI_PERIOD = 14
    alpha = 1.0 / RSI_PERIOD
    one_minus_alpha = 1.0 - alpha
    prev_valid_px = np.full(n_cols, np.nan, dtype=np.float64)
    avg_gain = np.full(n_cols, np.nan, dtype=np.float64)
    avg_loss = np.full(n_cols, np.nan, dtype=np.float64)
    valid_deltas = np.zeros(n_cols, dtype=np.int32)

    for t in range(n_rows):
        cur = px_arr[t].astype(np.float64, copy=False)
        cur_ok = valid_px[t]
        has_delta = cur_ok & np.isfinite(prev_valid_px)
        if has_delta.any():
            delta = np.where(has_delta, cur - prev_valid_px, 0.0)
            g = np.where(delta > 0.0, delta, 0.0)
            l = np.where(delta < 0.0, -delta, 0.0)
            first_d = has_delta & (valid_deltas == 0)
            next_d = has_delta & (valid_deltas > 0)
            if first_d.any():
                avg_gain[first_d] = g[first_d]
                avg_loss[first_d] = l[first_d]
            if next_d.any():
                avg_gain[next_d] = one_minus_alpha * avg_gain[next_d] + alpha * g[next_d]
                avg_loss[next_d] = one_minus_alpha * avg_loss[next_d] + alpha * l[next_d]
            valid_deltas[has_delta] += 1
        if cur_ok.any():
            prev_valid_px[cur_ok] = cur[cur_ok]

    rsi_ok = (valid_deltas >= RSI_PERIOD) & np.isfinite(last_vals) & np.isfinite(avg_gain) & np.isfinite(avg_loss)
    rsi_vals = np.full(n_cols, np.nan, dtype=np.float64)
    pos_loss = rsi_ok & (avg_loss > 0.0)
    zero_loss_gain = rsi_ok & (avg_loss == 0.0) & (avg_gain > 0.0)
    zero_loss_flat = rsi_ok & (avg_loss == 0.0) & (avg_gain == 0.0)
    if pos_loss.any():
        rsi_vals[pos_loss] = 100.0 - (100.0 / (1.0 + avg_gain[pos_loss] / avg_loss[pos_loss]))
    if zero_loss_gain.any():
        rsi_vals[zero_loss_gain] = 100.0
    if zero_loss_flat.any():
        rsi_vals[zero_loss_flat] = 50.0
    rsi_14 = pd.Series(rsi_vals.astype(np.float32), index=cols, dtype='float32')

    # 4. Vectorized OLS Beta over each ticker's jointly valid daily return overlap with SPY
    MIN_BETA_OBS = 20
    if n_rows >= 2:
        spy_ret = spy_s.pct_change(fill_method=None).reindex(price_df.index).to_numpy(dtype=np.float64)[1:]
        with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
            warnings.simplefilter("ignore", category=RuntimeWarning)
            prev_px = np.where(px_arr[:-1] > 0.0, px_arr[:-1], np.nan)
            cur_px = np.where(px_arr[1:] > 0.0, px_arr[1:], np.nan)
            stk_ret = ((cur_px - prev_px) / prev_px).astype(np.float64)

        valid_mask = np.isfinite(stk_ret) & np.isfinite(spy_ret)[:, None]
        n_valid = valid_mask.sum(axis=0)
        safe_n = np.maximum(n_valid, 1)
        stk_safe = np.where(valid_mask, stk_ret, 0.0)
        spy_safe = np.where(valid_mask, spy_ret[:, None], 0.0)
        mean_stk = stk_safe.sum(axis=0) / safe_n
        mean_spy = spy_safe.sum(axis=0) / safe_n

        dx = np.where(valid_mask, stk_ret - mean_stk[None, :], 0.0)
        dy = np.where(valid_mask, spy_ret[:, None] - mean_spy[None, :], 0.0)
        s_xy = np.sum(dx * dy, axis=0)
        s_yy = np.sum(dy * dy, axis=0)
        beta_ok = (n_valid >= MIN_BETA_OBS) & (s_yy > 1e-12)
        safe_syy = np.where(beta_ok, s_yy, 1.0)
        beta_vals = np.where(beta_ok, s_xy / safe_syy, np.nan).astype(np.float32)
        del stk_ret, valid_mask, stk_safe, spy_safe, dx, dy
    else:
        beta_vals = np.full(n_cols, np.nan, dtype=np.float32)
    beta_s = pd.Series(beta_vals, index=cols, dtype='float32')

    return rel_strength, price_vs_sma, rsi_14, beta_s, last_px


def compute_live_technical_indicators(unique_tickers):
    """
    Dynamically calculates momentum & technical indicators (RelativeStrength, PriceVs200SMA, RSI, Beta)
    from offline us-shareprices-daily.parquet and spy_historical.csv for the active stock universe.
    Uses in-memory cached indicator map after initial hydration for O(1) sub-millisecond retrieval.
    """
    if not unique_tickers:
        return {}

    tech_map = {}
    try:
        ensure_tech_cache()
        cached_map = _TECH_DATA_CACHE.get('tech_map')
        if cached_map is not None:
            for t in unique_tickers:
                key = str(t).strip().upper()
                if key in cached_map:
                    tech_map[t] = cached_map[key]
            return tech_map
    except Exception as e:
        import traceback
        print(f"⚠️ [Technical Indicators Error] Failed to compute dynamic indicators: {e}")
        traceback.print_exc()

    return tech_map


def get_cached_fundamental_snapshot(csv_path, ttl_seconds=CACHE_TTL_SECONDS, copy=True):
    """
    Returns live fundamental dataset from In-Memory TTL Cache (1800s / 30 mins).
    Sub-second response time (< 1ms) for baseline dataset.
    Defaults to copy=True so mutating callers remain isolated; read-only callers may pass copy=False.
    """
    global _LIVE_DATA_CACHE
    now = time.time()

    # 1. Cache Hit: Return cached data instantly if fresh (< TTL)
    if _LIVE_DATA_CACHE['data'] is not None and (now - _LIVE_DATA_CACHE['timestamp']) < ttl_seconds:
        return (_LIVE_DATA_CACHE['data'].copy() if copy else _LIVE_DATA_CACHE['data']), None

    # Explicitly release old cache memory before reloading
    if _LIVE_DATA_CACHE['data'] is not None:
        _LIVE_DATA_CACHE['data'] = None
        gc.collect()

    # 2. Load baseline records from local disk CSV
    disk_records, err = load_latest_fundamental_snapshot(csv_path)
    if disk_records is None or disk_records.empty:
        return None, err or "Failed to load base dataset."

    # Update in-memory cache & timestamp
    _LIVE_DATA_CACHE['data'] = disk_records
    _LIVE_DATA_CACHE['timestamp'] = now
    print(f"[In-Memory Cache] Updated baseline cache with {len(disk_records)} raw records (TTL {int(ttl_seconds)}s).")

    return (_LIVE_DATA_CACHE['data'].copy() if copy else _LIVE_DATA_CACHE['data']), None


# ─── Data Ingestion Helper ───────────────────────────────────────────────────

_COMPANY_NAMES_CACHE = None

def _get_company_names_map() -> dict:
    global _COMPANY_NAMES_CACHE
    if _COMPANY_NAMES_CACHE is not None:
        return _COMPANY_NAMES_CACHE
    names = {}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mkt_path = os.path.join(base_dir, "..", "data", "market_data.csv")
    if os.path.exists(mkt_path):
        try:
            m_df = pd.read_csv(mkt_path, usecols=["Ticker", "LongName"])
            for t, n in zip(m_df["Ticker"], m_df["LongName"]):
                if pd.notna(n) and str(n).strip():
                    names[str(t).strip().upper()] = str(n).strip()
        except Exception:
            pass
    comp_path = os.path.join(base_dir, "..", "data", "raw_simfin", "us-companies.csv")
    if os.path.exists(comp_path):
        try:
            c_df = pd.read_csv(comp_path, sep=";", usecols=["Ticker", "Company Name"])
            c_df = c_df.dropna(subset=["Ticker"])
            for t, n in zip(c_df["Ticker"], c_df["Company Name"]):
                t_str = str(t).strip().upper()
                if t_str not in names and pd.notna(n) and str(n).strip():
                    names[t_str] = str(n).strip()
        except Exception:
            pass
    _COMPANY_NAMES_CACHE = names
    return _COMPANY_NAMES_CACHE

def _discover_dataset_reference_date(df: pd.DataFrame | None = None) -> pd.Timestamp | None:
    """
    Determine the offline dataset reference date without ever consulting wall-clock datetime.now().
    Prefers the Parquet price lake max date (footer read in O(1) RAM), falling back to max
    Quarter_End_Date / Publish_Date in `df`.
    """
    cached_max = _TECH_DATA_CACHE.get('max_date')
    if cached_max is not None:
        return _to_naive_ts(cached_max)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(base_dir, '..', 'data', 'us-shareprices-daily.parquet'),
        os.path.join(base_dir, '..', 'data', 'raw_simfin', 'us-shareprices-daily.parquet'),
    ):
        if os.path.exists(cand):
            try:
                pf = pq.ParquetFile(cand)
                md = pf.metadata
                max_dt = None
                for r in range(md.num_row_groups):
                    rg = md.row_group(r)
                    for c in range(rg.num_columns):
                        cm = rg.column(c)
                        if cm.path_in_schema == "Date" and cm.statistics and cm.statistics.has_min_max:
                            val = pd.Timestamp(cm.statistics.max)
                            if max_dt is None or val > max_dt:
                                max_dt = val
                if max_dt is not None:
                    return _to_naive_ts(max_dt)
            except Exception:
                pass

    if df is not None and not df.empty:
        for col in ('Quarter_End_Date', 'Publish_Date'):
            if col in df.columns:
                dt_s = pd.to_datetime(df[col], errors='coerce')
                if dt_s.notna().any():
                    return _to_naive_ts(dt_s.max())
    return None


def filter_stale_filings(
    df: pd.DataFrame,
    reference_date,
    max_age_days: int = STALENESS_MAX_DAYS,
    date_col: str | None = None,
) -> pd.DataFrame:
    """
    Reusable staleness filter: drops fundamental filings older than `max_age_days`
    relative to `reference_date` (dataset/rebalance anchor — never datetime.now()).
    """
    if df is None or df.empty or reference_date is None:
        return df

    ref_ts = _to_naive_ts(reference_date)
    cutoff = ref_ts - pd.Timedelta(days=int(max_age_days))

    if date_col and date_col in df.columns:
        eff_dt = pd.to_datetime(df[date_col], errors='coerce')
    elif 'Effective_Date' in df.columns:
        eff_dt = pd.to_datetime(df['Effective_Date'], errors='coerce')
    elif 'Publish_Date' in df.columns:
        eff_dt = pd.to_datetime(df['Publish_Date'], errors='coerce')
        if 'Quarter_End_Date' in df.columns:
            q_dt = pd.to_datetime(df['Quarter_End_Date'], errors='coerce')
            eff_dt = eff_dt.fillna(q_dt + pd.Timedelta(days=45))
            # Clamp Effective_Publish_Date >= Quarter_End_Date
            both_ok = eff_dt.notna() & q_dt.notna()
            eff_dt = eff_dt.where(~(both_ok & (eff_dt < q_dt)), q_dt)
    elif 'Quarter_End_Date' in df.columns:
        eff_dt = pd.to_datetime(df['Quarter_End_Date'], errors='coerce')
    else:
        return df

    if getattr(eff_dt.dt, 'tz', None) is not None:
        eff_dt = eff_dt.dt.tz_localize(None)
    return df.loc[eff_dt >= cutoff].copy()


def apply_mark_to_market_vectorized(df: pd.DataFrame, price_series) -> pd.DataFrame:
    """
    Vectorized Mark-to-Market rescaling of price-dependent valuation columns using
    current/anchor share prices vs. Filing_Price:
      - MarketCap        *= LatestPrice / Filing_Price
      - TrailingPE (>0)  *= LatestPrice / Filing_Price
      - EV_EBITDA         = (MarketCap_mtm + NetDebt) / EBITDA  (when EBITDA > 0 & NetDebt finite)
      - FCFYield         *= Filing_Price / LatestPrice
      - ShareholderYield *= Filing_Price / LatestPrice
    """
    if df is None or df.empty or price_series is None or 'Filing_Price' not in df.columns:
        return df

    if isinstance(price_series, dict):
        p_map = {str(k).strip().upper(): v for k, v in price_series.items()}
        lp_s = df['Ticker'].astype(str).str.strip().str.upper().map(p_map)
    elif isinstance(price_series, pd.Series):
        if len(price_series) == len(df) and price_series.index.equals(df.index):
            lp_s = price_series
        else:
            p_ser = price_series.copy()
            p_ser.index = p_ser.index.astype(str).str.strip().str.upper()
            p_ser = p_ser[~p_ser.index.duplicated(keep='last')]
            lp_s = df['Ticker'].astype(str).str.strip().str.upper().map(p_ser)
    else:
        return df

    lp = pd.to_numeric(lp_s, errors='coerce').to_numpy(dtype=np.float64)
    fp = pd.to_numeric(df['Filing_Price'], errors='coerce').to_numpy(dtype=np.float64)
    valid_mtm = np.isfinite(lp) & (lp > 0.0) & np.isfinite(fp) & (fp > 0.0)
    if not valid_mtm.any():
        return df

    out = df.copy()
    ratio = np.where(valid_mtm, lp / fp, 1.0)

    mc_mtm = None
    if 'MarketCap' in out.columns:
        mc = pd.to_numeric(out['MarketCap'], errors='coerce').to_numpy(dtype=np.float64)
        mc_ok = valid_mtm & np.isfinite(mc) & (mc > 0.0)
        mc_mtm = np.where(mc_ok, mc * ratio, mc)
        out['MarketCap'] = mc_mtm.astype(np.float32)

    if 'TrailingPE' in out.columns:
        pe = pd.to_numeric(out['TrailingPE'], errors='coerce').to_numpy(dtype=np.float64)
        pe_ok = valid_mtm & np.isfinite(pe) & (pe > 0.0)
        out['TrailingPE'] = np.where(pe_ok, pe * ratio, pe).astype(np.float32)

    if 'EV_EBITDA' in out.columns and mc_mtm is not None and 'NetDebt' in out.columns and 'EBITDA' in out.columns:
        ev_eb = pd.to_numeric(out['EV_EBITDA'], errors='coerce').to_numpy(dtype=np.float64)
        nd = pd.to_numeric(out['NetDebt'], errors='coerce').to_numpy(dtype=np.float64)
        eb = pd.to_numeric(out['EBITDA'], errors='coerce').to_numpy(dtype=np.float64)
        ev_ok = valid_mtm & np.isfinite(mc_mtm) & np.isfinite(nd) & np.isfinite(eb) & (eb > 0.0)
        safe_eb = np.where(ev_ok, eb, 1.0)
        out['EV_EBITDA'] = np.where(ev_ok, (mc_mtm + nd) / safe_eb, ev_eb).astype(np.float32)

    if 'FCFYield' in out.columns:
        fy = pd.to_numeric(out['FCFYield'], errors='coerce').to_numpy(dtype=np.float64)
        fy_ok = valid_mtm & np.isfinite(fy)
        out['FCFYield'] = np.where(fy_ok, fy / ratio, fy).astype(np.float32)

    if 'ShareholderYield' in out.columns:
        sy = pd.to_numeric(out['ShareholderYield'], errors='coerce').to_numpy(dtype=np.float64)
        sy_ok = valid_mtm & np.isfinite(sy)
        out['ShareholderYield'] = np.where(sy_ok, sy / ratio, sy).astype(np.float32)

    return out


def load_latest_fundamental_snapshot(csv_path, apply_mtm=True):
    """
    Ingests historical_fundamental_data.csv (or market_data.csv as fallback),
    extracts the latest cross-sectional snapshot per Ticker, enforces a 270-day
    staleness cutoff relative to the offline dataset reference date (never datetime.now()),
    applies vectorized Mark-to-Market rescaling when Filing_Price and latest prices are
    available, enriches with LongName, and returns a pandas DataFrame.
    """
    if not os.path.exists(csv_path):
        return None, f"Dataset not found at {csv_path}"
    
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return pd.DataFrame(), None

        df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
            
        if "Quarter_End_Date" in df.columns:
            df["Quarter_End_Date"] = pd.to_datetime(df["Quarter_End_Date"])
            # Filter for the latest available quarter per ticker
            df = df.sort_values("Quarter_End_Date").groupby("Ticker", as_index=False).last()
            # Drop stale filings older than 270 days relative to the dataset reference date
            ref_date = _discover_dataset_reference_date(df)
            if ref_date is not None:
                df = filter_stale_filings(df, ref_date, max_age_days=STALENESS_MAX_DAYS)
            df["Quarter_End_Date"] = df["Quarter_End_Date"].dt.strftime("%Y-%m-%d")

        # Mark-to-Market rescaling of MarketCap & valuation multiples against latest Parquet prices
        if apply_mtm and not df.empty and "Filing_Price" in df.columns:
            latest_prices = _TECH_DATA_CACHE.get('latest_prices')
            if latest_prices is None:
                ensure_tech_cache()
                latest_prices = _TECH_DATA_CACHE.get('latest_prices')
            if latest_prices is not None and not latest_prices.empty:
                df = apply_mark_to_market_vectorized(df, latest_prices)
        
        # Ensure 'Sector' key exists (mapped from GICS_Sector if needed)
        if "GICS_Sector" in df.columns and "Sector" not in df.columns:
            df["Sector"] = df["GICS_Sector"]

        # Ensure 'LongName' key exists and is enriched from company reference data
        names_map = _get_company_names_map()
        t_clean = df["Ticker"].astype(str).str.strip().str.upper()
        if "LongName" not in df.columns:
            df["LongName"] = t_clean.map(names_map).fillna(df["Ticker"])
        else:
            # Overwrite placeholder LongNames (where LongName == Ticker) with real names
            mask_placeholder = df["LongName"].isna() | (df["LongName"] == df["Ticker"])
            if mask_placeholder.any():
                df.loc[mask_placeholder, "LongName"] = t_clean[mask_placeholder].map(names_map).fillna(df.loc[mask_placeholder, "Ticker"])
            
        float_cols = df.select_dtypes(include=['float64']).columns
        if not float_cols.empty:
            df[float_cols] = df[float_cols].astype('float32')

        return df, None
    except Exception as e:
        return None, f"Failed to parse fundamental snapshot dataset: {str(e)}"


# ─── 1. Data Structure Definition ─────────────────────────────────────────────

class Stock(ctypes.Structure):
    """
    Must be byte-for-byte identical to the C struct in stock.h:
        char   ticker[8];              //  8 bytes
        float  indicators[16];         // 64 bytes
        double final_score;            //  8 bytes
    Total: 80 bytes, no padding.
    """
    _fields_ = [
        ("ticker",      ctypes.c_char * 8),
        ("indicators",  ctypes.c_float * NUM_INDICATORS),
        ("final_score", ctypes.c_double),
    ]

# Assert exact alignment and 80-byte size matching C struct (stock.h)
assert ctypes.sizeof(Stock) == 80, f"Stock struct size mismatch: expected 80 bytes, got {ctypes.sizeof(Stock)}"

# Vectorized NumPy structured dtype matching the exact aligned 80-byte C Stock memory layout
STOCK_STRUCT_DTYPE = np.dtype([
    ('ticker', 'S8'),
    ('indicators', np.float32, (NUM_INDICATORS,)),
    ('final_score', np.float64),
], align=True)
assert STOCK_STRUCT_DTYPE.itemsize == ctypes.sizeof(Stock) == 80, (
    f"STOCK_STRUCT_DTYPE size mismatch: expected 80 bytes, got dtype={STOCK_STRUCT_DTYPE.itemsize}, struct={ctypes.sizeof(Stock)}"
)
assert STOCK_STRUCT_DTYPE.isalignedstruct, "STOCK_STRUCT_DTYPE must be aligned (align=True)"
assert STOCK_STRUCT_DTYPE.fields['ticker'][1] == Stock.ticker.offset == 0, "Stock.ticker offset mismatch"
assert STOCK_STRUCT_DTYPE.fields['indicators'][1] == Stock.indicators.offset == 8, "Stock.indicators offset mismatch"
assert STOCK_STRUCT_DTYPE.fields['final_score'][1] == Stock.final_score.offset == 72, "Stock.final_score offset mismatch"


# ─── 2. Library Loading & Function Signatures ──────────────────────────────────

_c_kernel_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'c_kernel')
_lib_candidates = (
    [os.path.join(_c_kernel_dir, 'libsortbuslines.dll'), os.path.join(_c_kernel_dir, 'libsortbuslines.so')]
    if os.name == 'nt'
    else [os.path.join(_c_kernel_dir, 'libsortbuslines.so'), os.path.join(_c_kernel_dir, 'libsortbuslines.dll')]
)
lib_path = next((p for p in _lib_candidates if os.path.exists(p)), _lib_candidates[0])
lib = None
for _cand_path in _lib_candidates:
    if not os.path.exists(_cand_path):
        continue
    try:
        lib = ctypes.CDLL(_cand_path)
        lib_path = _cand_path
        # void compute_scores(Stock* stocks, int num_stocks, const double* weights);
        lib.compute_scores.argtypes = [ctypes.POINTER(Stock), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.compute_scores.restype  = None

        # void sort_stocks_by_score(Stock* stocks, int num_stocks);
        lib.sort_stocks_by_score.argtypes = [ctypes.POINTER(Stock), ctypes.c_int]
        lib.sort_stocks_by_score.restype  = None
        break
    except OSError:
        lib = None


def apply_early_pruning_vectorized(df, strategy, allowed_sectors=None, min_market_cap=None, max_market_cap=None, specific_tickers=None, use_live_tech_cache=True, skip_gatekeepers=False):
    """
    Vectorized early pruning of the DataFrame universe.
    Applies Intrinsic strategy knockouts, sector/demographic bounds, and the Gatekeeper matrix.
    Set skip_gatekeepers=True to bypass Screener entry gates (e.g., Portfolio Quant DNA scoring).
    """
    t0_dyn = time.perf_counter()
    if df.empty:
        return df

    before = len(df)

    if specific_tickers:
        ticker_set = {t.upper().strip() for t in specific_tickers}
        df = df[df['Ticker'].astype(str).str.upper().str.strip().isin(ticker_set)]

    if allowed_sectors is not None:
        if isinstance(allowed_sectors, str):
            sector_set = {allowed_sectors.strip().lower()}
        else:
            sector_set = {str(s).strip().lower() for s in allowed_sectors if s}
        df = df[df['Sector'].astype(str).str.strip().str.lower().isin(sector_set)]

    # Gatekeeper Cut-Off Constants
    GATEKEEPER_MIN_MARKET_CAP = 1_000_000_000.0  # $1B
    GATEKEEPER_MIN_PRICE = 5.00                  # $5.00
    GATEKEEPER_MIN_ADTV = 5_000_000.0            # $5M 20-day ADTV

    if not skip_gatekeepers:
        # Market Cap Filter: respect explicit user bounds if either is provided; default to $1B floor when both are None.
        # When max_market_cap is set without min_market_cap, require MarketCap > 0.0 so zero-cap ETF rows never leak in.
        mc_col = pd.to_numeric(df['MarketCap'], errors='coerce')
        if min_market_cap is not None:
            mc_mask = mc_col >= float(min_market_cap)
        elif max_market_cap is not None:
            mc_mask = mc_col > 0.0
        else:
            mc_mask = mc_col >= GATEKEEPER_MIN_MARKET_CAP
        if max_market_cap is not None:
            mc_mask = mc_mask & (mc_col <= float(max_market_cap))
        df = df[mc_mask]

        # Point-in-Time vs Live Price and ADTV Gatekeeper
        if 'LatestPrice' in df.columns:
            lp_col = pd.to_numeric(df['LatestPrice'], errors='coerce')
            p_mask = lp_col >= GATEKEEPER_MIN_PRICE
            if 'ADTV' in df.columns:
                adtv_col = pd.to_numeric(df['ADTV'], errors='coerce')
                p_mask = p_mask & (adtv_col >= GATEKEEPER_MIN_ADTV)
            df = df[p_mask]
            df = df.drop(columns=[c for c in ('LatestPrice', 'ADTV') if c in df.columns])
        elif use_live_tech_cache:
            if _TECH_DATA_CACHE.get('latest_prices') is None or _TECH_DATA_CACHE.get('adtv_series') is None:
                ensure_tech_cache()
            latest_prices = _TECH_DATA_CACHE.get('latest_prices')
            adtv_series = _TECH_DATA_CACHE.get('adtv_series')

            if latest_prices is not None and adtv_series is not None:
                t_up = df['Ticker'].astype(str).str.strip().str.upper()
                lp_s = latest_prices.copy()
                lp_s.index = lp_s.index.astype(str).str.strip().str.upper()
                adtv_s = adtv_series.copy()
                adtv_s.index = adtv_s.index.astype(str).str.strip().str.upper()
                lp_mapped = pd.to_numeric(t_up.map(lp_s[~lp_s.index.duplicated(keep='last')]), errors='coerce')
                adtv_mapped = pd.to_numeric(t_up.map(adtv_s[~adtv_s.index.duplicated(keep='last')]), errors='coerce')
                df = df[(lp_mapped >= GATEKEEPER_MIN_PRICE) & (adtv_mapped >= GATEKEEPER_MIN_ADTV)]
            elif 'Filing_Price' in df.columns:
                print("[Gatekeeper WARNING] Technical cache unavailable; falling back to Filing_Price >= $5.00 (ADTV gate skipped).")
                fp_col = pd.to_numeric(df['Filing_Price'], errors='coerce')
                df = df[fp_col >= GATEKEEPER_MIN_PRICE]
            else:
                print("[Gatekeeper WARNING] Technical cache and Filing_Price unavailable; price/ADTV gate cannot be enforced.")

        # Insolvency rule: eliminate ONLY NetDebt_EBITDA > 15.0 (preserves NaN missing-BS leaders like AAPL/AMZN/TSLA;
        # indebted cash-burners are encoded as 99.0 in Wave 1 ETL and remain reliably eliminated).
        if 'NetDebt_EBITDA' in df.columns:
            nd_eb = pd.to_numeric(df['NetDebt_EBITDA'], errors='coerce')
            df = df[~(nd_eb > 15.0)]
    elif (min_market_cap is not None) or (max_market_cap is not None):
        mc_col = pd.to_numeric(df['MarketCap'], errors='coerce')
        mc_mask = pd.Series(True, index=df.index)
        if min_market_cap is not None:
            mc_mask = mc_mask & (mc_col >= float(min_market_cap))
        if max_market_cap is not None:
            mc_mask = mc_mask & (mc_col <= float(max_market_cap))
        df = df[mc_mask]

    # Intrinsic Knockouts (preserve NaN so missing data cleanly fails strict comparison gates)
    rules = INTRINSIC_KNOCKOUTS.get(strategy)
    if rules:
        for col, op, threshold in rules:
            if col not in df.columns:
                continue
            val_col = pd.to_numeric(df[col], errors='coerce')
            if op == '>':   df = df[val_col > threshold]
            elif op == '<':  df = df[val_col < threshold]
            elif op == '>=': df = df[val_col >= threshold]
            elif op == '<=': df = df[val_col <= threshold]

    t1_dyn = time.perf_counter()
    print(f"[PROFILER] Vectorized Early Pruning ({strategy}): {t1_dyn - t0_dyn:.3f}s")
    print(f"[EarlyPruning] {before} -> {len(df)} stocks ({before - len(df)} eliminated).")
    return df


def apply_derived_knockouts_vectorized(df, strategy):
    """
    Vectorized pruning based on technical/derived metrics (e.g. PriceVs200SMA)
    that are populated AFTER tech hydration. Preserves NaN so missing metrics fail gates.
    """
    if df.empty:
        return df

    before = len(df)
    rules = DERIVED_KNOCKOUTS.get(strategy)
    if rules:
        for col, op, threshold in rules:
            if col not in df.columns:
                continue
            val_col = pd.to_numeric(df[col], errors='coerce')
            if op == '>':   df = df[val_col > threshold]
            elif op == '<':  df = df[val_col < threshold]
            elif op == '>=': df = df[val_col >= threshold]
            elif op == '<=': df = df[val_col <= threshold]

    after = len(df)
    if rules:
        print(f"[DerivedKnockouts] '{strategy}': {before} -> {after} stocks ({before - after} eliminated)")
    return df





# ─── 4. Min-Max Normalization Layer ───────────────────────────────────────────

def _safe_float(val, default=0.0):
    """Coerce a scalar/cell value to float, treating 'nan'/empty/None/inf as default."""
    if val is None:
        return default
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    if hasattr(val, "squeeze"):
        val = val.squeeze()
    if hasattr(val, "item"):
        try:
            val = val.item()
        except (ValueError, AttributeError):
            if hasattr(val, "iloc"):
                val = val.iloc[0]
    elif hasattr(val, "iloc"):
        val = val.iloc[0]
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip().lower()
    if s in ('nan', '', 'inf', '-inf', 'none'):
        return default
    try:
        result = float(s)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (ValueError, TypeError):
        return default

# Alias for cross-module consistency with portfolio engines
_scalar_float = _safe_float


def sanitize_for_json(obj):
    """
    Recursively sanitize any Python structure (DataFrame, Series, ndarray, np.generic, dict, list)
    into pure Python types guaranteed free of NaN, Infinity, or non-serializable objects.
    """
    if obj is None:
        return None
    if isinstance(obj, pd.DataFrame):
        df_clean = obj.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        # Format DatetimeIndex if present
        if isinstance(df_clean.index, pd.DatetimeIndex):
            dates = df_clean.index.strftime('%Y-%m-%d').tolist()
            records = df_clean.to_dict(orient='records')
            for i in range(len(records)):
                records[i]['date'] = dates[i]
            return records
        return df_clean.to_dict(orient='records')
    if isinstance(obj, pd.Series):
        s_clean = obj.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        if isinstance(s_clean.index, pd.DatetimeIndex):
            s_dict = {k.strftime('%Y-%m-%d'): v for k, v in s_clean.to_dict().items()}
        else:
            s_dict = s_clean.to_dict()
        return sanitize_for_json(s_dict)
    if isinstance(obj, (np.ndarray, list, tuple, set)):
        return [sanitize_for_json(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return 0.0 if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(obj)[:10]
    return str(obj)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Zero NaN/inf in every numeric column of a DataFrame."""
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    if len(num):
        out[num] = out[num].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return out


def _to_naive_ts(val) -> pd.Timestamp:
    """Normalize any date/timestamp representation to a timezone-naive midnight Timestamp."""
    ts = pd.Timestamp(val)
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()

# Alias for cross-module compatibility
_to_naive_timestamp = _to_naive_ts


def _calculate_piecewise_gaussian(val, params):
    """Scalar piecewise Gaussian normalizer (returns neutral 50.0 on missing/non-finite inputs)."""
    if val is None:
        return 50.0
    try:
        val = float(val)
    except (ValueError, TypeError):
        return 50.0

    if math.isnan(val) or math.isinf(val):
        return 50.0

    L = params.get('L')
    U = params.get('U')
    sigma_L = params.get('sigma_L')
    sigma_R = params.get('sigma_R')

    if L is None or U is None or sigma_L is None or sigma_R is None:
        return 0.0

    if val < L:
        if sigma_L == 0.0:
            return 0.0
        exponent = -((val - L) ** 2) / (2 * (sigma_L ** 2))
        try:
            return 100.0 * math.exp(exponent)
        except OverflowError:
            return 0.0
    elif val > U:
        if sigma_R == 0.0:
            return 0.0
        exponent = -((val - U) ** 2) / (2 * (sigma_R ** 2))
        try:
            return 100.0 * math.exp(exponent)
        except OverflowError:
            return 0.0
    else:
        return 100.0


def _vectorized_goldilocks(arr, params):
    """
    Vectorized piecewise Gaussian normalizer for Goldilocks indicators using NumPy array operations.
    Preserves non-finite inputs and maps structural NaN/Inf to neutral 50.0.
    Returns a float32 ndarray of scores in [0.0, 100.0].
    """
    arr_f = np.asarray(arr, dtype=np.float64)
    finite_m = np.isfinite(arr_f)
    L = float(params['L'])
    U = float(params['U'])
    sigma_L = float(params['sigma_L'])
    sigma_R = float(params['sigma_R'])

    safe_arr = np.where(finite_m, arr_f, L)
    scores = np.full(arr_f.shape, 100.0, dtype=np.float64)

    mask_left = safe_arr < L
    if sigma_L > 0.0:
        exponent_l = -((safe_arr - L) ** 2) / (2.0 * (sigma_L ** 2))
        scores = np.where(mask_left, 100.0 * np.exp(np.clip(exponent_l, -87.0, 87.0)), scores)
    else:
        scores = np.where(mask_left, 0.0, scores)

    mask_right = safe_arr > U
    if sigma_R > 0.0:
        exponent_r = -((safe_arr - U) ** 2) / (2.0 * (sigma_R ** 2))
        scores = np.where(mask_right, 100.0 * np.exp(np.clip(exponent_r, -87.0, 87.0)), scores)
    else:
        scores = np.where(mask_right, 0.0, scores)

    scores = np.where(finite_m, scores, 50.0)
    return scores.astype(np.float32)


def _calculate_sigmoid_zscore(val, median_val, mad_val, invert=False):
    """Scalar Sigmoid Z-score normalizer (retained for backward compatibility)."""
    if val is None or median_val is None or mad_val is None:
        return 50.0
    try:
        val = float(val)
        median_val = float(median_val)
        mad_val = float(mad_val)
    except (ValueError, TypeError):
        return 50.0

    if math.isnan(val) or math.isinf(val) or math.isnan(median_val) or math.isinf(median_val):
        return 50.0

    if math.isnan(mad_val) or math.isinf(mad_val):
        mad_val = 0.0

    denominator = max(mad_val, 1e-4)
    z = (val - median_val) / denominator
    if invert:
        z = -z

    try:
        exponent = -1.5 * z
        if exponent > 700.0:
            return 0.0
        if exponent < -700.0:
            return 100.0
        return 100.0 / (1.0 + math.exp(exponent))
    except (OverflowError, ZeroDivisionError):
        return 0.0 if z < 0.0 else 100.0


def _vectorized_sigmoid(arr, median_val, mad_val, invert=False):
    """
    Vectorized Monotonic Normalizer utilizing a Sigmoid over Robust Z-Scores.
    Preserves non-finite inputs and maps structural NaN/Inf to neutral 50.0.
    Returns a float32 ndarray of scores in [0.0, 100.0].
    """
    arr_f = np.asarray(arr, dtype=np.float64)
    if median_val is None or mad_val is None or math.isnan(median_val) or math.isinf(median_val):
        return np.full(arr_f.shape, 50.0, dtype=np.float32)

    if math.isnan(mad_val) or math.isinf(mad_val):
        mad_val = 0.0

    finite_m = np.isfinite(arr_f)
    safe_arr = np.where(finite_m, arr_f, float(median_val))
    denominator = max(float(mad_val), 1e-4)
    z = (safe_arr - float(median_val)) / denominator
    if invert:
        z = -z

    exponent = np.clip(-1.5 * z, -87.0, 87.0)
    scores = 100.0 / (1.0 + np.exp(exponent))
    scores = np.where(finite_m, scores, 50.0)
    return scores.astype(np.float32)


OVERRIDE_COLUMNS = frozenset({'PayoutRatio', 'TrailingPE', 'EV_EBITDA'})


def _extract_numeric_array_preserve_nan(df: pd.DataFrame, col: str) -> np.ndarray:
    """Extract a 1D float64 NumPy array for `col` preserving NaN (converting only +/-inf -> NaN)."""
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        arr = pd.to_numeric(s, errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
    return np.where(np.isfinite(arr), arr, np.nan)


def normalize_stocks(
    stocks_list,
    strategy=None,
    allowed_sectors=None,
    min_market_cap=None,
    max_market_cap=None,
    global_stocks_list=None,
    use_live_tech_cache=True,
    return_df=False,
    skip_gatekeepers=False,
):
    """
    Apply dynamic filters, strategy knock-out filters, then normalize the surviving universe
    using vectorized Goldilocks Gaussian curves (strictly PayoutRatio and RSI) or monotonic
    robust Sigmoid Z-score curves (all other indicators).

    Args:
        stocks_list:         list of raw dicts (or a pandas DataFrame).
        strategy:            one of VALID_STRATEGIES, or None for no strategy knockouts.
        allowed_sectors:     list of allowed sector names, or None.
        min_market_cap:      minimum market cap, or None.
        max_market_cap:      maximum market cap, or None.
        global_stocks_list:  full reference universe for consistent Sigmoid median/MAD baselines.
        use_live_tech_cache: whether to apply live _TECH_DATA_CACHE Gatekeeper when LatestPrice is absent.
        return_df:           if True, returns the normalized pandas DataFrame directly instead of list[dict].
        skip_gatekeepers:    if True, bypasses Screener entry gatekeepers (for Portfolio Quant DNA scoring).
    """
    if isinstance(stocks_list, pd.DataFrame):
        if stocks_list.empty:
            return pd.DataFrame() if return_df else []
        df_initial = stocks_list
    else:
        if not stocks_list:
            return pd.DataFrame() if return_df else []
        df_initial = pd.DataFrame(stocks_list)

    # Sector-Neutral Baseline Stabilization: use the entire global population prior to filtering
    if global_stocks_list is None or (global_stocks_list is stocks_list):
        df_base = df_initial
    elif isinstance(global_stocks_list, pd.DataFrame):
        df_base = global_stocks_list
    else:
        df_base = pd.DataFrame(global_stocks_list)

    df_stocks = df_initial
    has_filters = bool(strategy or allowed_sectors or (min_market_cap is not None) or (max_market_cap is not None))
    should_prune = has_filters or (not skip_gatekeepers and (('LatestPrice' in df_stocks.columns) or use_live_tech_cache))
    if should_prune:
        if 'Sector' not in df_stocks.columns:
            df_stocks = df_stocks.copy()
            df_stocks['Sector'] = df_stocks['GICS_Sector'] if 'GICS_Sector' in df_stocks.columns else ''
        df_stocks = apply_early_pruning_vectorized(
            df_stocks,
            strategy,
            allowed_sectors,
            min_market_cap,
            max_market_cap,
            use_live_tech_cache=use_live_tech_cache,
            skip_gatekeepers=skip_gatekeepers,
        )
        df_stocks = apply_derived_knockouts_vectorized(df_stocks, strategy)
        if df_stocks.empty:
            return pd.DataFrame() if return_df else []

    n = len(df_stocks)
    t0_norm = time.perf_counter()

    # Step 3: Vectorized extraction of raw indicator matrix (N x 16) WITHOUT mutating caller df or coercing NaN -> 0.0
    raw_matrix = np.column_stack([
        _extract_numeric_array_preserve_nan(df_stocks, col) for col in INDICATOR_COLUMNS
    ])
    norm_matrix = np.zeros((n, len(INDICATOR_COLUMNS)), dtype=np.float32)

    base_sec_col = 'Sector' if 'Sector' in df_base.columns else ('GICS_Sector' if 'GICS_Sector' in df_base.columns else None)
    stk_sec_col = 'Sector' if 'Sector' in df_stocks.columns else ('GICS_Sector' if 'GICS_Sector' in df_stocks.columns else None)
    base_sects = (
        df_base[base_sec_col].fillna('').astype(str).str.strip().str.lower().to_numpy()
        if base_sec_col else np.full(len(df_base), '', dtype=object)
    )
    stock_sects = (
        df_stocks[stk_sec_col].fillna('').astype(str).str.strip().str.lower().to_numpy()
        if stk_sec_col else np.full(n, '', dtype=object)
    )
    unique_base_sects = np.unique(base_sects)

    has_ebitda_col = 'EBITDA' in df_stocks.columns
    ebitda_arr = _extract_numeric_array_preserve_nan(df_stocks, 'EBITDA') if has_ebitda_col else np.full(n, np.nan, dtype=np.float64)
    has_base_ebitda = 'EBITDA' in df_base.columns
    base_ebitda_arr = _extract_numeric_array_preserve_nan(df_base, 'EBITDA') if has_base_ebitda else None

    # Step 4: Normalize each column dynamically using vectorized NumPy math
    for j, col in enumerate(INDICATOR_COLUMNS):
        col_arr = raw_matrix[:, j]

        if col == 'PayoutRatio':
            scores = _vectorized_goldilocks(col_arr, GOLDILOCKS_PARAMS[col])
            # Deficit payers (-1.0) and non-payers (0.0) score 0.0; genuine NaN stays neutral 50.0
            scores = np.where(np.isfinite(col_arr) & (col_arr <= 0.0), 0.0, scores)
            norm_matrix[:, j] = scores.astype(np.float32)

        elif col == 'RSI':
            # Goldilocks curve; genuine NaN stays neutral 50.0 (never 100.0)
            norm_matrix[:, j] = _vectorized_goldilocks(col_arr, GOLDILOCKS_PARAMS[col])

        elif col in ('RevenueGrowth', 'EPSGrowth'):
            base_col_vals = _extract_numeric_array_preserve_nan(df_base, col) if col in df_base.columns else col_arr
            global_valid = base_col_vals[np.isfinite(base_col_vals)]
            if len(global_valid) > 0:
                g_med = float(np.median(global_valid))
                g_mad = float(np.median(np.abs(global_valid - g_med)))
            else:
                g_med, g_mad = None, None

            meds = np.full(n, np.nan if g_med is None else g_med, dtype=np.float64)
            mads = np.full(n, 0.0 if g_mad is None else g_mad, dtype=np.float64)
            for sect in unique_base_sects:
                b_mask = (base_sects == sect)
                s_vals = base_col_vals[b_mask]
                s_valid = s_vals[np.isfinite(s_vals)]
                if len(s_valid) > 0:
                    med = float(np.median(s_valid))
                    mad = float(np.median(np.abs(s_valid - med)))
                    s_mask = (stock_sects == sect)
                    meds[s_mask] = med
                    mads[s_mask] = mad

            finite_m = np.isfinite(col_arr) & np.isfinite(meds)
            safe_col = np.where(finite_m, col_arr, 0.0)
            safe_med = np.where(finite_m, meds, 0.0)
            denominators = np.maximum(mads, 1e-4)
            z = (safe_col - safe_med) / denominators
            exponent = np.clip(-1.5 * z, -87.0, 87.0)
            scores = 100.0 / (1.0 + np.exp(exponent))
            norm_matrix[:, j] = np.where(finite_m, scores, 50.0).astype(np.float32)

        else:
            # Monotonic Sigmoid with baseline median/MAD computed consistently from full df_base
            invert = LOWER_IS_BETTER.get(col, False)
            base_vals = _extract_numeric_array_preserve_nan(df_base, col) if col in df_base.columns else col_arr

            valid_mask = np.isfinite(base_vals)
            if col == 'TrailingPE':
                valid_mask = valid_mask & (base_vals > 0.0)
            elif col == 'EV_EBITDA' and base_ebitda_arr is not None:
                valid_mask = valid_mask & (~np.isfinite(base_ebitda_arr) | (base_ebitda_arr > 0.0))
            elif col == 'NetDebt_EBITDA':
                valid_mask = valid_mask & (base_vals < 99.0)

            valid_base = base_vals[valid_mask]
            if len(valid_base) > 0:
                median_val = float(np.median(valid_base))
                mad_val = float(np.median(np.abs(valid_base - median_val)))
            else:
                median_val, mad_val = None, None

            scores = _vectorized_sigmoid(col_arr, median_val, mad_val, invert)

            if col == 'TrailingPE':
                # Unprofitable (<= 0) or missing PE -> 0.0
                scores = np.where((~np.isfinite(col_arr)) | (col_arr <= 0.0), 0.0, scores)
            elif col == 'EV_EBITDA':
                # Override to 0.0 STRICTLY when EBITDA <= 0 (never when EBITDA > 0 and EV_EBITDA is NaN,
                # so missing-BS leaders like AAPL/AMZN/TSLA receive neutral 50.0; valid negative EV with EBITDA > 0 scores high).
                if has_ebitda_col:
                    scores = np.where(np.isfinite(ebitda_arr) & (ebitda_arr <= 0.0), 0.0, scores)
            elif col == 'NetDebt_EBITDA':
                # Net-cash (< 0) leaders score high; missing BS (NaN) stays 50.0; >= 99.0 distress sentinel -> 0.0
                scores = np.where(np.isfinite(col_arr) & (col_arr >= 99.0), 0.0, scores)

            norm_matrix[:, j] = scores.astype(np.float32)

    # Step 5: Rebuild stock dicts (or return DataFrame directly) with normalized values
    norm_df = pd.DataFrame(norm_matrix, columns=INDICATOR_COLUMNS, copy=False)
    norm_df.insert(0, 'Ticker', df_stocks['Ticker'].astype(str).str.strip().values)

    t1_norm = time.perf_counter()
    print(f"[PROFILER] Normalization Math (Vectorized NumPy): {t1_norm - t0_norm:.3f}s")

    if return_df:
        return norm_df
    return norm_df.to_dict(orient='records')


# ─── 4. Main FFI Entry Point ───────────────────────────────────────────────────

_BASE62_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _encode_base62_key(counter: int) -> str:
    """Encode non-negative integer into a strictly 7-byte ASCII proxy key '~XXXXXX'."""
    chars = ['0'] * 6
    val = counter
    for pos in range(5, -1, -1):
        val, rem = divmod(val, 62)
        chars[pos] = _BASE62_ALPHABET[rem]
    return '~' + ''.join(chars)


def run_financial_engine(normalized_stocks, weights_list):
    """
    Accepts pre-normalized stocks (either a pandas DataFrame or list[dict]) directly to bypass duplicate normalization.
    Packs contiguous aligned 80-byte STOCK_STRUCT_DTYPE buffer -> C dot-product -> deterministic qsort (or parity NumPy fallback).
    Enforces non-negative finite weights, max-weight overflow scaling, <= 1e-12 total-weight guard,
    collision-free 7-byte ASCII proxy keys (guaranteeing '\\0' at byte 7), and deterministic (score desc, ticker asc) ordering.
    """
    t0_ffi = time.perf_counter()
    if isinstance(normalized_stocks, pd.DataFrame):
        if normalized_stocks.empty:
            return []
        num_stocks = len(normalized_stocks)
        ticker_seq = normalized_stocks['Ticker'].astype(str).str.strip().tolist()
        ind_mat = normalized_stocks[INDICATOR_COLUMNS].to_numpy(dtype=np.float32, copy=False)
        ind_mat = np.nan_to_num(ind_mat, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        num_stocks = len(normalized_stocks)
        if num_stocks == 0:
            return []
        ticker_seq = [str(s.get('Ticker', '')).strip() for s in normalized_stocks]
        ind_mat = np.array(
            [[_safe_float(s.get(col, 0.0), 0.0) for col in INDICATOR_COLUMNS] for s in normalized_stocks],
            dtype=np.float32,
        )
        ind_mat = np.nan_to_num(ind_mat, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Weight sanitization & overflow-safe scaling (exact parity with C kernel) ──
    raw_w = [_safe_float(w, 0.0) for w in weights_list][:NUM_INDICATORS]
    if len(raw_w) < NUM_INDICATORS:
        raw_w.extend([0.0] * (NUM_INDICATORS - len(raw_w)))
    w_arr = np.array([w if (math.isfinite(w) and w >= 0.0) else 0.0 for w in raw_w], dtype=np.float64)
    max_w = float(np.max(w_arr)) if len(w_arr) else 0.0

    if lib is None:
        # Vectorized NumPy fallback on aligned 80-byte structured buffer when host OS lacks C shared library
        c_buf = np.ascontiguousarray(np.zeros(num_stocks, dtype=STOCK_STRUCT_DTYPE), dtype=STOCK_STRUCT_DTYPE)
        c_buf['indicators'] = ind_mat

        if max_w <= 0.0:
            scores_f64 = np.zeros(num_stocks, dtype=np.float64)
        else:
            scaled_w = w_arr / max_w
            scaled_total = float(np.sum(scaled_w))
            if (not math.isfinite(scaled_total)) or scaled_total <= 0.0 or (max_w < 1.0 and (scaled_total * max_w) <= 1e-12):
                scores_f64 = np.zeros(num_stocks, dtype=np.float64)
            else:
                scores_f64 = np.dot(c_buf['indicators'].astype(np.float64), scaled_w) / scaled_total

        c_buf['final_score'] = scores_f64
        is_nan = np.isnan(scores_f64)
        neg_scores = np.where(is_nan, 0.0, -scores_f64)
        ticker_arr = np.asarray(ticker_seq)
        # Strict total order matching C qsort: score desc (NaN last), real ticker asc
        order = np.lexsort((ticker_arr, neg_scores, is_nan))

        res = [
            {
                'Ticker': ticker_seq[int(i)],
                'FinalScore': _safe_float(float(scores_f64[int(i)]), 0.0),
            }
            for i in order
        ]
        t1_ffi = time.perf_counter()
        print(f"[PROFILER] C-FFI Scoring Execution (Vectorized Fallback): {t1_ffi - t0_ffi:.3f}s")
        return res

    # ── Step 1: Pack contiguous 80-byte Stock buffer with collision-free 7-byte ASCII keys ──
    c_buf = np.ascontiguousarray(np.zeros(num_stocks, dtype=STOCK_STRUCT_DTYPE), dtype=STOCK_STRUCT_DTYPE)

    reserved_keys = set()
    for t_str in ticker_seq:
        try:
            t_bytes = t_str.encode('ascii')
            if len(t_bytes) <= 7:
                reserved_keys.add(t_str)
        except UnicodeEncodeError:
            pass

    trunc_bytes_list = []
    full_to_key = {}
    full_ticker_lookup = {}
    proxy_counter = 0
    has_proxy_keys = False

    for full_t in ticker_seq:
        if full_t in full_to_key:
            t_key = full_to_key[full_t]
            b7 = t_key.encode('ascii')
        else:
            use_direct = False
            try:
                raw_b = full_t.encode('ascii')
                if len(raw_b) <= 7 and full_t not in full_ticker_lookup:
                    t_key = full_t
                    b7 = raw_b
                    use_direct = True
            except UnicodeEncodeError:
                pass

            if not use_direct:
                while True:
                    cand = _encode_base62_key(proxy_counter)
                    proxy_counter += 1
                    if cand not in reserved_keys and cand not in full_ticker_lookup:
                        t_key = cand
                        b7 = t_key.encode('ascii')
                        reserved_keys.add(cand)
                        has_proxy_keys = True
                        break

            full_to_key[full_t] = t_key
            full_ticker_lookup[t_key] = full_t
        trunc_bytes_list.append(b7)

    c_buf['ticker'] = trunc_bytes_list
    c_buf['indicators'] = ind_mat

    # ── Step 2: Build weights array & pass contiguous 80-byte buffer to C kernel ──
    WeightsArray = ctypes.c_double * NUM_INDICATORS
    c_weights    = WeightsArray(*w_arr.tolist())

    start_ptr   = ctypes.cast(c_buf.ctypes.data, ctypes.POINTER(Stock))
    weights_ptr = ctypes.cast(c_weights, ctypes.POINTER(ctypes.c_double))
    n_c         = ctypes.c_int(num_stocks)

    # Hold explicit references to c_buf and c_weights for the entire duration of the C FFI calls
    lib.compute_scores(start_ptr, n_c, weights_ptr)
    lib.sort_stocks_by_score(start_ptr, n_c)

    rows = []
    for i in range(num_stocks):
        t_key = bytes(c_buf['ticker'][i]).split(b'\x00', 1)[0].decode('ascii', errors='ignore')
        rows.append((full_ticker_lookup.get(t_key, t_key), float(c_buf['final_score'][i])))

    # If any synthetic proxy keys were used, stabilize tied-score runs by real ticker string ascending
    if has_proxy_keys:
        rows.sort(key=lambda item: (math.isnan(item[1]), 0.0 if math.isnan(item[1]) else -item[1], item[0]))

    res = [
        {
            'Ticker': full_t,
            'FinalScore': _safe_float(score, 0.0),
        }
        for full_t, score in rows
    ]
    t1_ffi = time.perf_counter()
    print(f"[PROFILER] C-FFI Scoring Execution: {t1_ffi - t0_ffi:.3f}s")
    return res
