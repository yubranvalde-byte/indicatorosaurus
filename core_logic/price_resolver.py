"""
price_resolver.py
=================
Portfolio Intelligence — Phase 1:
Tiered Hybrid Historical Price & Macro-Index (USD/ILS FX & Israeli CPI) Resolution Engine
with local Snappy-compressed Parquet caching and an in-memory TTL cache.

Architecture:
1. Tier 1 (Primary Local Lake): `us-shareprices-daily.parquet` (SimFin) via PyArrow predicate pushdown
   (`Ticker` whitelist + `Date` bounds), matching `backtest_engine.py`.
2. Tier 2 (Local Portfolio Cache): `data/portfolio_price_cache.parquet` for ETFs (QQQ, SMH, SPY),
   TASE securities (`.TA`), promoted Tier 1 slices, and date ranges missing from Tier 1.
3. Tier 3 (External Fallback & Cache Hydration): Tiingo REST API (if `TIINGO_API_KEY` is set) -> `yfinance`.
   TASE Agorot quotes (`ILA`) are normalized to ILS (Price_ILS = Price_Agorot / 100.0) before caching.
4. Macro Engine (`data/fx_cpi_cache.parquet`):
   - `USD_ILS`: Bank of Israel official representative rate (SDMX series `RER_USD_ILS`).
   - `IL_CPI`: CBS general CPI (index id 120010), chain-linked to the latest CBS base and keyed to its
     publication activation date (16th of month M+1, "the known index" / המדד הידוע, since CBS publishes
     at 18:30 Israel time on the 15th after TASE close) before chronological `.ffill()`.
   - Continuous daily calendar grid from 2010-01-01 to today. Zero look-ahead bias.

Data integrity: no synthetic or hardcoded price/FX/CPI data. If data cannot be resolved from the
local caches or the authoritative sources, a RuntimeError is raised.
"""

from collections import OrderedDict
import gc
import io
import os
import re
import threading
import time
import uuid
import requests
import numpy as np
import pandas as pd
from financial_module import (
    _to_naive_ts as _to_naive_timestamp,
    _clean_frame,
    _release_arrow_memory,
    discover_parquet_max_date,
)

yf = None
_YF_IMPORT_ATTEMPTED = False

# ─── Constants & Paths ────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

TIER1_PARQUET_CANDIDATES = [
    os.path.join(DATA_DIR, "us-shareprices-daily.parquet"),
    os.path.join(DATA_DIR, "raw_simfin", "us-shareprices-daily.parquet"),
]
PORTFOLIO_CACHE_PATH = os.path.join(DATA_DIR, "portfolio_price_cache.parquet")
FX_CPI_CACHE_PATH = os.path.join(DATA_DIR, "fx_cpi_cache.parquet")
SPLITS_CACHE_PATH = os.path.join(DATA_DIR, "splits_cache.parquet")
SPLITS_COLUMNS = ["Ticker", "SplitDate", "SplitRatio"]

MACRO_ORIGIN_DATE = pd.Timestamp("2010-01-01")
CACHE_TTL_SECONDS = 1800.0      # 30-minute TTL aligned with core_logic/financial_module.py
MAX_MACRO_STALE_DAYS = 10       # Max days a stale macro cache may be forward-extended without warning/refresh
COVERAGE_TOLERANCE_DAYS = 7     # Weekend/holiday tolerance when checking cached window coverage
MAX_INTERIOR_GAP_DAYS = 14      # Max allowed interior calendar-day gap before marking ticker uncovered
SEAM_DISCREPANCY_THRESHOLD = 0.005  # 0.5% overlap discrepancy triggers full-history Tier-3 refresh
OTC_SPLICE_MAX_GAP_DAYS = 30    # Max calendar gap between base ticker last row and OTC 'Q' first row
OTC_SPLICE_MIN_RATIO = 0.2      # Min base_last / otc_first continuity ratio for OTC splicing
OTC_SPLICE_MAX_RATIO = 5.0      # Max base_last / otc_first continuity ratio for OTC splicing
HTTP_TIMEOUT = 8
HTTP_RETRIES = 2
TIER3_REQUEST_BUDGET_SECONDS = 20.0
TIER3_NEGATIVE_CACHE_TTL = 600.0
TIER3_NEGATIVE_CACHE_MAX_SIZE = 256
PRICE_RESOLVER_CACHE_MAX_SIZE = 16
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (AlphaQuant price_resolver)", "Accept": "application/json,text/csv,*/*"}

BOI_USD_ILS_URL = (
    "https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/data/dataflow/BOI.STATISTICS/EXR/1.0/RER_USD_ILS"
    "?startperiod={start}&endperiod={end}&format=csv"
)
CBS_CPI_URL = (
    "https://api.cbs.gov.il/index/data/price?id=120010&format=json&download=false"
    "&startPeriod={start}&endPeriod={end}&PageSize=1000&lang=en"
)

LONG_COLUMNS = ["Date", "Ticker", "Close", "Currency"]

# ─── Thread-Safety Primitives & In-Memory TTL Caches ──────────────────────────

_CACHE_LOCK = threading.RLock()
_DISK_WRITE_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()

_PRICE_RESOLVER_CACHE = {
    "entries": OrderedDict(),  # key: (tickers, start, end, dtype, local_only, allow_partial, day_bucket) -> (df, currency_map, ts)
}

_MACRO_RESOLVER_CACHE = {
    "full_df": None,
    "timestamp": 0.0,
    "is_stale": False,
    "local_only": False,
}

_MACRO_FRESHNESS_STATUS = {
    "is_stale": False,
    "stale_days": 0,
    "max_stale_days": MAX_MACRO_STALE_DAYS,
    "cache_max_date": None,
    "requested_end_date": None,
    "source": "unknown",
    "warning": None,
    "last_checked": 0.0,
}

_TIER1_MAX_DATE_CACHE = None
_TIER3_NEGATIVE_CACHE = OrderedDict()  # ticker -> timestamp of last failed external lookup
_SPLITS_CACHE = {"df": None, "loaded_path": None}


def _get_yfinance():
    """Lazily import yfinance on first Tier-3 need; honors module-level `yf` monkeypatches."""
    global yf, _YF_IMPORT_ATTEMPTED
    if yf is not None:
        return yf
    with _CACHE_LOCK:
        if yf is not None:
            return yf
        if _YF_IMPORT_ATTEMPTED:
            return None
        _YF_IMPORT_ATTEMPTED = True
        try:
            import yfinance as _yf
            yf = _yf
        except ImportError:
            yf = None
        return yf


def _atomic_write_parquet(df: pd.DataFrame, target_path: str) -> None:
    """Atomically write a DataFrame to Snappy Parquet using a unique per-call temp filename."""
    parent_dir = os.path.dirname(os.path.abspath(target_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = f"{target_path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        df.to_parquet(tmp_path, engine="pyarrow", compression="snappy", index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _effective_http_timeout(default_timeout: float = HTTP_TIMEOUT) -> float:
    """Clamp per-request timeout against the current thread-local wall-clock deadline, if set."""
    deadline = getattr(_THREAD_LOCAL, "deadline", None)
    if deadline is None:
        return float(default_timeout)
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("Network deadline budget exhausted")
    return max(0.5, min(float(default_timeout), remaining))


def _prune_negative_cache_locked(now_ts: float) -> None:
    """Evict expired entries and enforce bounded LRU cap on `_TIER3_NEGATIVE_CACHE` (caller holds _CACHE_LOCK)."""
    expired = [k for k, ts in _TIER3_NEGATIVE_CACHE.items() if (now_ts - ts) >= TIER3_NEGATIVE_CACHE_TTL]
    for k in expired:
        _TIER3_NEGATIVE_CACHE.pop(k, None)
    while len(_TIER3_NEGATIVE_CACHE) > TIER3_NEGATIVE_CACHE_MAX_SIZE:
        _TIER3_NEGATIVE_CACHE.popitem(last=False)


def _is_negative_cached(ticker: str, now_ts: float) -> bool:
    with _CACHE_LOCK:
        _prune_negative_cache_locked(now_ts)
        if ticker in _TIER3_NEGATIVE_CACHE:
            _TIER3_NEGATIVE_CACHE.move_to_end(ticker)
            return True
        return False


def _record_negative_cache(ticker: str, now_ts: float) -> None:
    with _CACHE_LOCK:
        _prune_negative_cache_locked(now_ts)
        _TIER3_NEGATIVE_CACHE[ticker] = now_ts
        _TIER3_NEGATIVE_CACHE.move_to_end(ticker)
        while len(_TIER3_NEGATIVE_CACHE) > TIER3_NEGATIVE_CACHE_MAX_SIZE:
            _TIER3_NEGATIVE_CACHE.popitem(last=False)


def _set_macro_freshness_status(
    *,
    is_stale: bool,
    stale_days: int,
    cache_max_date: str | None,
    requested_end_date: str | None,
    source: str,
    warning: str | None,
    last_checked: float,
) -> None:
    with _CACHE_LOCK:
        _MACRO_FRESHNESS_STATUS.update({
            "is_stale": bool(is_stale),
            "stale_days": int(stale_days),
            "max_stale_days": MAX_MACRO_STALE_DAYS,
            "cache_max_date": cache_max_date,
            "requested_end_date": requested_end_date,
            "source": source,
            "warning": warning,
            "last_checked": float(last_checked),
        })


def get_macro_freshness_status() -> dict:
    """Return a snapshot of the most recent macro cache freshness evaluation."""
    with _CACHE_LOCK:
        return dict(_MACRO_FRESHNESS_STATUS)


def _get_tier1_max_date() -> pd.Timestamp:
    """Return the cached maximum date of the local SimFin Parquet lake in O(1) RAM."""
    global _TIER1_MAX_DATE_CACHE
    with _CACHE_LOCK:
        if _TIER1_MAX_DATE_CACHE is not None:
            return _TIER1_MAX_DATE_CACHE
    p = _get_tier1_parquet_path()
    if p:
        try:
            max_dt = discover_parquet_max_date(p)
            with _CACHE_LOCK:
                _TIER1_MAX_DATE_CACHE = max_dt
            return max_dt
        except Exception:
            pass
    return _today()


# ─── Helper Utilities ─────────────────────────────────────────────────────────

def _today() -> pd.Timestamp:
    return pd.Timestamp.now().normalize()


def _get_tier1_parquet_path():
    """Return the first existing Tier 1 SimFin Parquet file path."""
    return next((p for p in TIER1_PARQUET_CANDIDATES if os.path.exists(p)), None)


def _infer_native_currency(ticker: str) -> str:
    """Return native currency ('ILS' for .TA tickers, 'USD' otherwise)."""
    return "ILS" if str(ticker).upper().strip().endswith(".TA") else "USD"


def _http_get(url: str) -> requests.Response:
    """GET with bounded retries and deadline-clamped timeout. Raises RuntimeError after final failure."""
    last_err = None
    for attempt in range(1, HTTP_RETRIES + 1):
        resp = None
        try:
            timeout = _effective_http_timeout(HTTP_TIMEOUT)
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp
            last_err = f"HTTP {resp.status_code}"
        except TimeoutError as e:
            raise RuntimeError(f"GET aborted by deadline ({e}): {url}") from e
        except Exception as e:
            last_err = str(e)
        if resp is not None:
            resp.close()
        if attempt < HTTP_RETRIES:
            deadline = getattr(_THREAD_LOCAL, "deadline", None)
            if deadline is not None and (deadline - time.monotonic()) <= 0.3 * attempt:
                break
            time.sleep(0.3 * attempt)
    raise RuntimeError(f"GET failed after {HTTP_RETRIES} attempts ({last_err}): {url}")


def _heal_tase_100x_discontinuities(
    series: pd.Series,
    reference_price: float | None = None,
) -> tuple[pd.Series, int]:
    """
    Detect and heal 100x Agorot/ILS regime jumps inside a TASE (.TA) series using
    vectorized consecutive ratios. When `reference_price` is provided, anchors the
    target regime exponent (and checks for uniform 100x shifts) against `reference_price`
    rather than relying solely on the dominant regime inside the slice.
    """
    s = pd.to_numeric(series, errors="coerce").astype("float64").copy()
    if s.empty:
        return s, 0

    arr = s.to_numpy(dtype="float64", copy=True)
    valid_idx = np.flatnonzero(np.isfinite(arr) & (arr > 0.0))
    if valid_idx.size == 0:
        return s, 0

    vals = arr[valid_idx]
    ref_ok = (
        reference_price is not None
        and np.isfinite(reference_price)
        and float(reference_price) > 0.0
    )

    if vals.size >= 2:
        ratios = vals[1:] / vals[:-1]
        delta = np.where(
            (ratios >= 35.0) & (ratios <= 300.0),
            1,
            np.where((ratios >= 1.0 / 300.0) & (ratios <= 1.0 / 35.0), -1, 0),
        )
        exps = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(delta, dtype=np.int64)))
    else:
        exps = np.array([0], dtype=np.int64)

    uniq_exps, counts = np.unique(exps, return_counts=True)
    if ref_ok:
        ref_val = float(reference_price)
        best_key = None
        base_exp = int(uniq_exps[0])
        for exp_val, cnt in zip(uniq_exps, counts):
            reg_med = float(np.median(vals[exps == exp_val]))
            dist = abs(float(np.log10(reg_med / ref_val)))
            cand_key = (dist, -int(cnt))
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                base_exp = int(exp_val)
    else:
        best_pos = int(np.argmax(counts))
        base_exp = int(uniq_exps[best_pos])

    corr = base_exp - exps
    changed_mask = corr != 0
    healed_vals = np.where(changed_mask, vals * np.power(100.0, corr.astype("float64")), vals)
    n_healed = int(np.count_nonzero(changed_mask))

    if ref_ok:
        ref_val = float(reference_price)
        med_after = float(np.median(healed_vals))
        ref_ratio = med_after / ref_val
        if 35.0 <= ref_ratio <= 300.0:
            healed_vals = healed_vals / 100.0
            n_healed = int(healed_vals.size)
        elif (1.0 / 300.0) <= ref_ratio <= (1.0 / 35.0):
            healed_vals = healed_vals * 100.0
            n_healed = int(healed_vals.size)

    arr[valid_idx] = healed_vals
    return pd.Series(arr, index=s.index, dtype="float64"), n_healed


def _normalize_tase_agorot_series(
    series: pd.Series,
    ticker: str,
    reported_currency=None,
    reference_price: float | None = None,
) -> pd.Series:
    """
    Normalize Tel Aviv Stock Exchange (.TA) quotes from Agorot (ILA) to ILS (1 ILS = 100 Agorot)
    and heal mixed-unit 100x discontinuities inside the series.
    - reported 'ILA', 'AGOROT', 'AG' -> divide by 100.0, then heal internal 100x jumps
    - reported 'ILS'                 -> keep unit as-is, heal internal 100x jumps
    - missing/unknown currency       -> heal internal 100x jumps (anchored to reference_price if given);
                                        if unanchored and median > 2500.0, divide by 100.0
    """
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    if s.empty or not str(ticker).upper().strip().endswith(".TA"):
        return s

    curr_flag = str(reported_currency or "").strip().upper()
    if curr_flag in ("ILA", "AGOROT", "AG"):
        healed, _ = _heal_tase_100x_discontinuities(s / 100.0, reference_price=reference_price)
        return healed
    if curr_flag == "ILS":
        healed, _ = _heal_tase_100x_discontinuities(s, reference_price=reference_price)
        return healed

    healed, _ = _heal_tase_100x_discontinuities(s, reference_price=reference_price)
    ref_ok = (
        reference_price is not None
        and np.isfinite(reference_price)
        and float(reference_price) > 0.0
    )
    if not ref_ok:
        valid_vals = healed.dropna()
        if not valid_vals.empty and float(valid_vals.median()) > 2500.0:
            healed = healed / 100.0
    return healed


def _tickers_with_interior_gap(long_df: pd.DataFrame, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> set:
    """Return tickers having an interior calendar-day gap exceeding MAX_INTERIOR_GAP_DAYS inside the window."""
    if long_df is None or long_df.empty:
        return set()
    eff_end = min(end_ts, _today())
    tol_start = pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)
    in_win = long_df[(long_df["Date"] >= start_ts - tol_start) & (long_df["Date"] <= eff_end)]
    if in_win.empty:
        return set()
    sorted_df = in_win.sort_values(["Ticker", "Date"])
    same_t = sorted_df["Ticker"].eq(sorted_df["Ticker"].shift(1))
    day_gaps = sorted_df["Date"].diff().dt.days.where(same_t, 0.0).fillna(0.0)
    max_gaps = day_gaps.groupby(sorted_df["Ticker"]).max()
    return set(max_gaps.index[max_gaps > MAX_INTERIOR_GAP_DAYS])


def _covered_tickers(long_df: pd.DataFrame, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> set:
    """
    Tickers whose cached rows span the requested window without multi-week interior gaps
    (first obs <= start + tolerance, last obs >= min(end, today) - tolerance,
     and max consecutive interior gap <= MAX_INTERIOR_GAP_DAYS).
    """
    if long_df is None or long_df.empty:
        return set()
    eff_end = min(end_ts, _today())
    tol_start = pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)
    tol_end = pd.Timedelta(days=5)
    in_win = long_df[(long_df["Date"] >= start_ts - tol_start) & (long_df["Date"] <= eff_end)]
    if in_win.empty:
        return set()
    bounds = in_win.groupby("Ticker")["Date"].agg(["min", "max"])
    ep_ok = (bounds["min"] <= start_ts + tol_start) & (bounds["max"] >= eff_end - tol_end)
    sorted_df = in_win.sort_values(["Ticker", "Date"])
    same_t = sorted_df["Ticker"].eq(sorted_df["Ticker"].shift(1))
    day_gaps = sorted_df["Date"].diff().dt.days.where(same_t, 0.0).fillna(0.0)
    max_gaps = day_gaps.groupby(sorted_df["Ticker"]).max()
    ok = ep_ok & (max_gaps.reindex(bounds.index).fillna(0.0) <= MAX_INTERIOR_GAP_DAYS)
    return set(bounds.index[ok])


def clear_resolver_caches():
    """Clear in-memory TTL caches for both equity and macro resolvers."""
    global _TIER1_MAX_DATE_CACHE
    with _CACHE_LOCK:
        _PRICE_RESOLVER_CACHE["entries"].clear()
        _MACRO_RESOLVER_CACHE["full_df"] = None
        _MACRO_RESOLVER_CACHE["timestamp"] = 0.0
        _MACRO_RESOLVER_CACHE["is_stale"] = False
        _MACRO_RESOLVER_CACHE["local_only"] = False
        _MACRO_FRESHNESS_STATUS.update({
            "is_stale": False,
            "stale_days": 0,
            "max_stale_days": MAX_MACRO_STALE_DAYS,
            "cache_max_date": None,
            "requested_end_date": None,
            "source": "unknown",
            "warning": None,
            "last_checked": 0.0,
        })
        _TIER3_NEGATIVE_CACHE.clear()
        _TIER1_MAX_DATE_CACHE = None
        _SPLITS_CACHE["df"] = None
        _SPLITS_CACHE["loaded_path"] = None
    gc.collect()


# ─── Tier 1: Primary Local Lake (us-shareprices-daily.parquet) ────────────────

def _query_tier1_lake(us_tickers: list, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    """
    Query `us-shareprices-daily.parquet` using PyArrow predicate pushdown filters (matching `backtest_engine.py`),
    and resolve `SPY` directly from `data/spy_historical.csv` when requested so the 6.2M-row corporate equity
    lake is never scanned for the SPY benchmark ETF.
    Returns long-format DataFrame ['Date', 'Ticker', 'Close', 'Currency'].
    """
    if not us_tickers:
        return pd.DataFrame(columns=LONG_COLUMNS)

    tol = pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)
    min_query_dt = start_ts - tol
    frames = []

    clean_us = [str(t).upper().strip() for t in us_tickers if str(t).strip()]
    if "SPY" in clean_us:
        spy_csv_path = os.path.join(DATA_DIR, "spy_historical.csv")
        if os.path.exists(spy_csv_path):
            try:
                spy_df = pd.read_csv(spy_csv_path, usecols=["Date", "SPY_Adj_Close"])
                spy_df["Date"] = pd.to_datetime(spy_df["Date"]).dt.tz_localize(None).dt.normalize()
                spy_df = spy_df[(spy_df["Date"] >= min_query_dt) & (spy_df["Date"] <= end_ts)].copy()
                if not spy_df.empty:
                    spy_df["Ticker"] = "SPY"
                    spy_df["Close"] = pd.to_numeric(spy_df["SPY_Adj_Close"], errors="coerce").astype("float64")
                    spy_df["Currency"] = "USD"
                    frames.append(spy_df[LONG_COLUMNS].dropna(subset=["Date", "Ticker", "Close"]))
            except Exception as e:
                print(f"[PriceResolver Tier 1 WARNING] Failed reading spy_historical.csv: {e}")
        clean_us = [t for t in clean_us if t != "SPY"]

    parquet_path = _get_tier1_parquet_path()
    if parquet_path and clean_us:
        try:
            max_ds_date = discover_parquet_max_date(parquet_path)
            if min_query_dt <= max_ds_date:
                raw_df = pd.read_parquet(
                    parquet_path,
                    engine="pyarrow",
                    columns=["Date", "Ticker", "Adj. Close", "Close"],
                    filters=[
                        ("Ticker", "in", list(clean_us)),
                        ("Date", ">=", min_query_dt),
                        ("Date", "<=", end_ts),
                    ],
                )
                if not raw_df.empty:
                    raw_df["Date"] = pd.to_datetime(raw_df["Date"]).dt.tz_localize(None).dt.normalize()
                    raw_df["Ticker"] = raw_df["Ticker"].astype(str).str.upper().str.strip()
                    raw_df["Close"] = raw_df["Adj. Close"].fillna(raw_df["Close"]).astype("float64")
                    raw_df["Currency"] = "USD"
                    frames.append(raw_df[LONG_COLUMNS].dropna(subset=["Date", "Ticker", "Close"]))
                del raw_df
            _release_arrow_memory()
        except Exception as e:
            _release_arrow_memory()
            print(f"[PriceResolver Tier 1 WARNING] Failed reading primary lake: {e}")

    if not frames:
        return pd.DataFrame(columns=LONG_COLUMNS)
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


# ─── Tier 2: Local Portfolio Cache (portfolio_price_cache.parquet) ────────────

def _query_tier2_cache(tickers: list, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    """Query `data/portfolio_price_cache.parquet` via PyArrow pushdown filters."""
    if not os.path.exists(PORTFOLIO_CACHE_PATH) or not tickers:
        return pd.DataFrame(columns=LONG_COLUMNS)

    clean_tickers = list(dict.fromkeys(tickers))
    try:
        cached_df = pd.read_parquet(
            PORTFOLIO_CACHE_PATH,
            engine="pyarrow",
            columns=LONG_COLUMNS,
            filters=[
                ("Ticker", "in", clean_tickers),
                ("Date", ">=", start_ts - pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)),
                ("Date", "<=", end_ts),
            ],
        )
    except Exception as e:
        print(f"[PriceResolver Tier 2 WARNING] Failed reading portfolio price cache: {e}")
        return pd.DataFrame(columns=LONG_COLUMNS)

    if not cached_df.empty:
        cached_df["Date"] = pd.to_datetime(cached_df["Date"]).dt.tz_localize(None).dt.normalize()
        cached_df["Ticker"] = cached_df["Ticker"].astype(str).str.upper().str.strip()
        cached_df["Close"] = pd.to_numeric(cached_df["Close"], errors="coerce").astype("float64")
        cached_df = cached_df.dropna(subset=["Date", "Ticker", "Close"])

    # Fetch the latest observation <= start_ts for both absent tickers and partial-window
    # tickers whose first in-window row falls strictly after start_ts (avoids leading NaN -> 0.0).
    if cached_df.empty:
        need_prior = list(clean_tickers)
    else:
        first_dates = cached_df.groupby("Ticker")["Date"].min()
        need_prior = [t for t in clean_tickers if t not in first_dates.index or first_dates.loc[t] > start_ts]

    if need_prior:
        try:
            prior_df = pd.read_parquet(
                PORTFOLIO_CACHE_PATH,
                engine="pyarrow",
                columns=LONG_COLUMNS,
                filters=[
                    ("Ticker", "in", need_prior),
                    ("Date", "<=", start_ts),
                ],
            )
            if not prior_df.empty:
                prior_df["Date"] = pd.to_datetime(prior_df["Date"]).dt.tz_localize(None).dt.normalize()
                prior_df["Ticker"] = prior_df["Ticker"].astype(str).str.upper().str.strip()
                prior_df["Close"] = pd.to_numeric(prior_df["Close"], errors="coerce").astype("float64")
                prior_df = prior_df.dropna(subset=["Date", "Ticker", "Close"])
                if not prior_df.empty:
                    latest_prior = prior_df.sort_values("Date").groupby("Ticker", as_index=False).last()
                    cached_df = pd.concat([cached_df, latest_prior], ignore_index=True) if not cached_df.empty else latest_prior
        except Exception as e:
            print(f"[PriceResolver Tier 2 WARNING] Fallback prior read failed: {e}")

    if cached_df.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)

    cached_df = cached_df.sort_values(["Ticker", "Date"], kind="mergesort")
    cached_df = cached_df.drop_duplicates(subset=["Ticker", "Date"], keep="last").reset_index(drop=True)
    return cached_df


def _append_to_tier2_cache(new_rows_df: pd.DataFrame, overwrite: bool = True) -> None:
    """
    Atomically merge price rows into `data/portfolio_price_cache.parquet` (Snappy),
    deduplicated on (Ticker, Date). When `overwrite=False`, existing cache rows win
    (used for pre-OTC base-ticker splicing so authentic OTC quotes are never clobbered).
    """
    if new_rows_df is None or new_rows_df.empty:
        return

    clean_new = new_rows_df[LONG_COLUMNS].copy()
    clean_new["Date"] = pd.to_datetime(clean_new["Date"]).dt.tz_localize(None).dt.normalize()
    clean_new["Ticker"] = clean_new["Ticker"].astype(str).str.upper().str.strip()
    clean_new["Close"] = pd.to_numeric(clean_new["Close"], errors="coerce").astype("float64")
    clean_new["Currency"] = clean_new["Currency"].astype(str).str.upper().str.strip()
    clean_new = clean_new.dropna(subset=["Date", "Ticker", "Close"])
    if clean_new.empty:
        return

    with _DISK_WRITE_LOCK:
        os.makedirs(DATA_DIR, exist_ok=True)
        combined = clean_new
        if os.path.exists(PORTFOLIO_CACHE_PATH):
            try:
                existing_df = pd.read_parquet(PORTFOLIO_CACHE_PATH, engine="pyarrow")
                existing_df["Date"] = pd.to_datetime(existing_df["Date"]).dt.tz_localize(None).dt.normalize()
                combined = pd.concat([existing_df[LONG_COLUMNS], clean_new], ignore_index=True)
                del existing_df
            except Exception as e:
                print(f"[PriceResolver Tier 2 WARNING] Existing cache unreadable, rewriting: {e}")

        combined.sort_values(["Ticker", "Date"], inplace=True, kind="mergesort")
        keep_mode = "last" if overwrite else "first"
        combined.drop_duplicates(subset=["Ticker", "Date"], keep=keep_mode, inplace=True)
        combined.reset_index(drop=True, inplace=True)

        _atomic_write_parquet(combined, PORTFOLIO_CACHE_PATH)
        del combined
    gc.collect()


# ─── Tier 3: External Fallback (Tiingo API -> yfinance) ───────────────────────

def _fetch_tiingo_daily_history(ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp, api_key: str) -> pd.Series:
    """Fetch historical daily adjusted close prices from Tiingo REST API for US tickers."""
    if not api_key or ticker.endswith(".TA"):
        return pd.Series(dtype="float64")

    s_str = (start_ts - pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)).strftime("%Y-%m-%d")
    e_str = end_ts.strftime("%Y-%m-%d")
    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices?startDate={s_str}&endDate={e_str}"
    headers = {"Content-Type": "application/json", "Authorization": f"Token {api_key}"}

    resp = None
    try:
        timeout = _effective_http_timeout(HTTP_TIMEOUT)
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            payload = resp.json()
            if isinstance(payload, list) and payload:
                df = pd.DataFrame(payload)
                price_col = "adjClose" if "adjClose" in df.columns else "close"
                if "date" in df.columns and price_col in df.columns:
                    df["Date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
                    s = df.set_index("Date")[price_col].astype("float64").sort_index()
                    return s[~s.index.duplicated(keep="last")].dropna()
        else:
            print(f"[PriceResolver Tiingo WARNING] {ticker}: HTTP {resp.status_code}")
    except TimeoutError:
        raise
    except Exception as e:
        print(f"[PriceResolver Tiingo WARNING] Could not fetch {ticker}: {e}")
    finally:
        if resp is not None:
            resp.close()
    return pd.Series(dtype="float64")


def _empty_splits_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Ticker": pd.Series(dtype="object"),
        "SplitDate": pd.Series(dtype="datetime64[ns]"),
        "SplitRatio": pd.Series(dtype="float64"),
    })


def _read_splits_cache() -> pd.DataFrame:
    """Read local `splits_cache.parquet` (cached in memory per path)."""
    target_path = SPLITS_CACHE_PATH
    with _CACHE_LOCK:
        if _SPLITS_CACHE["df"] is not None and _SPLITS_CACHE["loaded_path"] == target_path:
            return _SPLITS_CACHE["df"].copy()

    if not os.path.exists(target_path):
        df = _empty_splits_frame()
    else:
        try:
            raw = pd.read_parquet(target_path, engine="pyarrow")
            if raw is None or raw.empty or not set(SPLITS_COLUMNS).issubset(raw.columns):
                df = _empty_splits_frame()
            else:
                df = raw[SPLITS_COLUMNS].copy()
                df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
                df["SplitDate"] = pd.to_datetime(df["SplitDate"], errors="coerce").dt.tz_localize(None).dt.normalize()
                df["SplitRatio"] = pd.to_numeric(df["SplitRatio"], errors="coerce").astype("float64")
                df = df.dropna(subset=["Ticker", "SplitDate", "SplitRatio"])
                df = df[(df["Ticker"] != "") & np.isfinite(df["SplitRatio"]) & (df["SplitRatio"] >= 0.0)].reset_index(drop=True)
        except Exception as e:
            print(f"[PriceResolver Splits WARNING] Failed reading splits cache: {e}")
            df = _empty_splits_frame()

    with _CACHE_LOCK:
        _SPLITS_CACHE["df"] = df
        _SPLITS_CACHE["loaded_path"] = target_path
        return df.copy()


def _append_to_splits_cache(new_rows_df: pd.DataFrame) -> None:
    """
    Atomically merge split events and checked-ticker sentinel rows (SplitRatio == 0.0)
    into `splits_cache.parquet`. Real splits dedupe on (Ticker, SplitDate); checked sentinels
    dedupe on Ticker keeping the latest check date.
    """
    if new_rows_df is None or new_rows_df.empty:
        return

    clean_new = new_rows_df[SPLITS_COLUMNS].copy()
    clean_new["Ticker"] = clean_new["Ticker"].astype(str).str.upper().str.strip()
    clean_new["SplitDate"] = pd.to_datetime(clean_new["SplitDate"], errors="coerce").dt.tz_localize(None).dt.normalize()
    clean_new["SplitRatio"] = pd.to_numeric(clean_new["SplitRatio"], errors="coerce").astype("float64")
    clean_new = clean_new.dropna(subset=["Ticker", "SplitDate", "SplitRatio"])
    clean_new = clean_new[(clean_new["Ticker"] != "") & np.isfinite(clean_new["SplitRatio"]) & (clean_new["SplitRatio"] >= 0.0)]
    if clean_new.empty:
        return

    target_path = SPLITS_CACHE_PATH
    with _DISK_WRITE_LOCK:
        parent_dir = os.path.dirname(os.path.abspath(target_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        combined = clean_new
        if os.path.exists(target_path):
            try:
                existing = pd.read_parquet(target_path, engine="pyarrow")
                if existing is not None and not existing.empty and set(SPLITS_COLUMNS).issubset(existing.columns):
                    ex = existing[SPLITS_COLUMNS].copy()
                    ex["Ticker"] = ex["Ticker"].astype(str).str.upper().str.strip()
                    ex["SplitDate"] = pd.to_datetime(ex["SplitDate"], errors="coerce").dt.tz_localize(None).dt.normalize()
                    ex["SplitRatio"] = pd.to_numeric(ex["SplitRatio"], errors="coerce").astype("float64")
                    combined = pd.concat([ex, clean_new], ignore_index=True)
            except Exception as e:
                print(f"[PriceResolver Splits WARNING] Existing splits cache unreadable, rewriting: {e}")

        real_rows = combined[(combined["SplitRatio"] > 0.0) & (combined["SplitRatio"] != 1.0)].copy()
        if not real_rows.empty:
            real_rows = real_rows.sort_values(["Ticker", "SplitDate"], kind="mergesort")
            real_rows = real_rows.drop_duplicates(subset=["Ticker", "SplitDate"], keep="last")

        sentinels = combined[combined["SplitRatio"] == 0.0].copy()
        if not sentinels.empty:
            sentinels = sentinels.sort_values(["Ticker", "SplitDate"], kind="mergesort")
            sentinels = sentinels.drop_duplicates(subset=["Ticker"], keep="last")

        parts = [p for p in (real_rows, sentinels) if not p.empty]
        final_df = pd.concat(parts, ignore_index=True) if parts else _empty_splits_frame()
        final_df = final_df.sort_values(["Ticker", "SplitDate", "SplitRatio"], kind="mergesort").reset_index(drop=True)
        _atomic_write_parquet(final_df, target_path)

    with _CACHE_LOCK:
        _SPLITS_CACHE["df"] = final_df
        _SPLITS_CACHE["loaded_path"] = target_path


def record_splits(splits_map: dict, mark_checked: bool = True) -> None:
    """Persist `{ticker: [(date_str, ratio), ...]}` into the local splits cache."""
    if not splits_map:
        return
    today_dt = _today()
    rows = []
    for ticker, events in splits_map.items():
        t_up = str(ticker or "").upper().strip()
        if not t_up:
            continue
        for dt_val, ratio in (events or ()):
            try:
                r_val = float(ratio)
                ts = _to_naive_timestamp(dt_val)
            except Exception:
                continue
            if np.isfinite(r_val) and r_val > 0.0 and r_val != 1.0:
                rows.append({"Ticker": t_up, "SplitDate": ts, "SplitRatio": r_val})
        if mark_checked:
            rows.append({"Ticker": t_up, "SplitDate": today_dt, "SplitRatio": 0.0})
    if rows:
        _append_to_splits_cache(pd.DataFrame(rows, columns=SPLITS_COLUMNS))


def _fetch_yfinance_splits(ticker: str) -> tuple[pd.Series, bool]:
    """Fetch full split history for a single ticker via lazy yfinance `tk.splits`."""
    yf_mod = _get_yfinance()
    if yf_mod is None:
        return pd.Series(dtype="float64"), False
    try:
        _effective_http_timeout(HTTP_TIMEOUT)
        tk = yf_mod.Ticker(ticker)
        raw_splits = tk.splits
        if raw_splits is None or len(raw_splits) == 0:
            return pd.Series(dtype="float64"), True
        idx = pd.to_datetime(raw_splits.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s = pd.Series(pd.to_numeric(raw_splits, errors="coerce").to_numpy(dtype="float64"), index=idx.normalize())
        s = s[np.isfinite(s) & (s > 0.0) & (s != 1.0)].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s, True
    except TimeoutError:
        raise
    except Exception as e:
        print(f"[PriceResolver yfinance WARNING] Could not fetch splits for {ticker}: {e}")
        return pd.Series(dtype="float64"), False


def _splits_df_to_map(df: pd.DataFrame, tickers: list | None = None) -> dict[str, list[tuple[str, float]]]:
    if df is None or df.empty:
        return {}
    real = df[(df["SplitRatio"] > 0.0) & (df["SplitRatio"] != 1.0)]
    if real.empty:
        return {}
    if tickers is not None:
        want = {str(t).upper().strip() for t in tickers if str(t).strip()}
        real = real[real["Ticker"].isin(want)]
        if real.empty:
            return {}
    out: dict[str, list[tuple[str, float]]] = {}
    for row in real.sort_values(["Ticker", "SplitDate"], kind="mergesort").itertuples(index=False):
        out.setdefault(str(row.Ticker), []).append((pd.Timestamp(row.SplitDate).strftime("%Y-%m-%d"), float(row.SplitRatio)))
    return out


def get_cached_splits(tickers: list | None = None) -> dict[str, list[tuple[str, float]]]:
    """Strictly offline lookup of cached split events `{ticker: [(YYYY-MM-DD, ratio), ...]}`."""
    df = _read_splits_cache()
    return _splits_df_to_map(df, tickers=tickers)


def resolve_splits(
    tickers: list,
    local_only: bool = True,
    deadline: float | None = None,
) -> dict[str, list[tuple[str, float]]]:
    """
    Return authoritative split events `{ticker: [(YYYY-MM-DD, ratio), ...]}`.
    Offline by default (`local_only=True`). When `local_only=False`, hydrates unchecked tickers
    once via yfinance `tk.splits` (bounded by `deadline`) and records a `SplitRatio=0.0` sentinel
    so zero-split tickers are never re-queried on subsequent requests.
    """
    if not tickers:
        return {}
    clean_tickers = list(dict.fromkeys(str(t).upper().strip() for t in tickers if str(t).strip()))
    df = _read_splits_cache()

    if not local_only:
        checked = set(df.loc[df["SplitRatio"] == 0.0, "Ticker"].tolist()) if not df.empty else set()
        now_ts = time.time()
        to_fetch = [
            t for t in clean_tickers
            if t not in checked and not _is_negative_cached(f"SPLITS:{t}", now_ts)
        ]
        if to_fetch:
            eff_deadline = deadline if deadline is not None else (time.monotonic() + TIER3_REQUEST_BUDGET_SECONDS)
            prev_deadline = getattr(_THREAD_LOCAL, "deadline", None)
            _THREAD_LOCAL.deadline = eff_deadline
            batch_rows = []
            try:
                today_dt = _today()
                for t_up in to_fetch:
                    if time.monotonic() >= eff_deadline:
                        break
                    try:
                        s, ok = _fetch_yfinance_splits(t_up)
                    except TimeoutError:
                        break
                    if ok:
                        for dt_idx, ratio in s.items():
                            batch_rows.append({"Ticker": t_up, "SplitDate": dt_idx, "SplitRatio": float(ratio)})
                        batch_rows.append({"Ticker": t_up, "SplitDate": today_dt, "SplitRatio": 0.0})
                    else:
                        _record_negative_cache(f"SPLITS:{t_up}", time.time())
            finally:
                _THREAD_LOCAL.deadline = prev_deadline
            if batch_rows:
                _append_to_splits_cache(pd.DataFrame(batch_rows, columns=SPLITS_COLUMNS))
                df = _read_splits_cache()

    return _splits_df_to_map(df, tickers=clean_tickers)


def _fetch_yfinance_daily_history(ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp):
    """Fetch historical daily close prices via lazy yfinance plus the reported quote currency."""
    yf_mod = _get_yfinance()
    if yf_mod is None:
        print("[PriceResolver yfinance WARNING] yfinance is not installed.")
        return pd.Series(dtype="float64"), None

    s_str = (start_ts - pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS + 3)).strftime("%Y-%m-%d")
    e_str = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance `end` is exclusive

    try:
        req_timeout = _effective_http_timeout(HTTP_TIMEOUT)
        tk = yf_mod.Ticker(ticker)
        try:
            hist = tk.history(start=s_str, end=e_str, auto_adjust=True, timeout=req_timeout)
        except TypeError:
            hist = tk.history(start=s_str, end=e_str, auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return pd.Series(dtype="float64"), None

        reported_curr = None
        try:
            reported_curr = (getattr(tk, "history_metadata", None) or {}).get("currency")
        except Exception:
            reported_curr = None
        if not reported_curr:
            try:
                reported_curr = tk.fast_info["currency"]
            except Exception:
                reported_curr = None

        idx = pd.to_datetime(hist.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        norm_idx = idx.normalize()
        # Lazily capture any split events present in the returned history without adding extra requests.
        # Do not write a checked sentinel here since partial/incremental windows may omit older splits.
        if "Stock Splits" in hist.columns:
            try:
                sp_vals = pd.to_numeric(hist["Stock Splits"], errors="coerce").to_numpy(dtype="float64")
                sp_mask = np.isfinite(sp_vals) & (sp_vals > 0.0) & (sp_vals != 1.0)
                if np.any(sp_mask):
                    t_up = str(ticker).upper().strip()
                    sp_df = pd.DataFrame({
                        "Ticker": t_up,
                        "SplitDate": norm_idx[sp_mask],
                        "SplitRatio": sp_vals[sp_mask],
                    })
                    _append_to_splits_cache(sp_df)
            except Exception:
                pass
        s = pd.Series(hist["Close"].to_numpy(dtype="float64"), index=norm_idx).sort_index()
        s = s[~s.index.duplicated(keep="last")].dropna()
        return s, reported_curr
    except TimeoutError:
        raise
    except Exception as e:
        print(f"[PriceResolver yfinance WARNING] Could not fetch {ticker}: {e}")
        return pd.Series(dtype="float64"), None


def _hydrate_missing_tickers_tier3(
    missing_tickers: list,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    start_ts_map: dict | None = None,
    existing_df: pd.DataFrame | None = None,
    deadline: float | None = None,
) -> tuple[pd.DataFrame, set]:
    """
    Fetch missing tickers via Tier 3 (Tiingo -> yfinance) under a shared wall-clock deadline budget.
    Normalizes TASE Agorot to ILS (anchored to existing Tier-2 prices on incremental tails), detects
    overlap seams (> SEAM_DISCREPANCY_THRESHOLD) to trigger full-history refreshes on splits/rebases,
    and persists updates atomically into `data/portfolio_price_cache.parquet`.
    Returns `(new_rows_df, refreshed_full_tickers)`.
    """
    if not missing_tickers:
        return pd.DataFrame(columns=LONG_COLUMNS), set()

    tiingo_key = os.environ.get("TIINGO_API_KEY", "").strip()
    fetched_frames = []
    refreshed_full_tickers = set()
    now_ts = time.time()

    existing_by_ticker = {}
    if existing_df is not None and not existing_df.empty:
        tmp_ex = existing_df[["Date", "Ticker", "Close"]].copy()
        tmp_ex["Date"] = pd.to_datetime(tmp_ex["Date"]).dt.tz_localize(None).dt.normalize()
        tmp_ex["Ticker"] = tmp_ex["Ticker"].astype(str).str.upper().str.strip()
        tmp_ex["Close"] = pd.to_numeric(tmp_ex["Close"], errors="coerce").astype("float64")
        tmp_ex = tmp_ex.dropna(subset=["Date", "Ticker", "Close"]).sort_values(["Ticker", "Date"])
        tmp_ex = tmp_ex.drop_duplicates(subset=["Ticker", "Date"], keep="last")
        for sym, grp in tmp_ex.groupby("Ticker"):
            existing_by_ticker[sym] = pd.Series(grp["Close"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(grp["Date"]))

    eff_deadline = deadline if deadline is not None else (time.monotonic() + TIER3_REQUEST_BUDGET_SECONDS)
    prev_deadline = getattr(_THREAD_LOCAL, "deadline", None)
    _THREAD_LOCAL.deadline = eff_deadline

    try:
        for t_up in missing_tickers:
            if time.monotonic() >= eff_deadline:
                print(f"[PriceResolver Tier 3 WARNING] Network deadline budget ({TIER3_REQUEST_BUDGET_SECONDS:.0f}s) "
                      f"exhausted before fetching {t_up}.")
                break

            if _is_negative_cached(t_up, now_ts):
                continue

            req_start = start_ts_map.get(t_up, start_ts) if start_ts_map else start_ts
            is_incremental = req_start > start_ts
            existing_s = existing_by_ticker.get(t_up)
            ref_px = (
                float(existing_s.iloc[-1])
                if (existing_s is not None and not existing_s.empty and float(existing_s.iloc[-1]) > 0.0)
                else None
            )

            try:
                s = _fetch_tiingo_daily_history(t_up, req_start, end_ts, tiingo_key)
                reported_curr = "USD" if not s.empty else None
                if s.empty:
                    s, reported_curr = _fetch_yfinance_daily_history(t_up, req_start, end_ts)
            except TimeoutError:
                print(f"[PriceResolver Tier 3 WARNING] Network deadline budget reached while fetching {t_up}.")
                break

            if s.empty:
                _record_negative_cache(t_up, time.time())
                print(f"[PriceResolver Tier 3 WARNING] No external data returned for {t_up}.")
                continue

            if t_up.endswith(".TA"):
                s = _normalize_tase_agorot_series(
                    s, t_up, reported_currency=reported_curr, reference_price=ref_px if is_incremental else None
                )

            if is_incremental and existing_s is not None and not existing_s.empty:
                common = s.index.intersection(existing_s.index)
                if len(common) > 0:
                    old_v = existing_s.reindex(common).to_numpy(dtype="float64")
                    new_v = s.reindex(common).to_numpy(dtype="float64")
                    pos = (old_v > 0.0) & (new_v > 0.0) & np.isfinite(old_v) & np.isfinite(new_v)
                    if np.any(pos):
                        rel_diff = np.abs(new_v[pos] - old_v[pos]) / old_v[pos]
                        max_disc = float(np.max(rel_diff))
                        if max_disc > SEAM_DISCREPANCY_THRESHOLD:
                            print(f"[PriceResolver Seam WARNING] {t_up}: {max_disc * 100.0:.2f}% overlap discrepancy "
                                  f"detected; triggering full-history refresh.")
                            if time.monotonic() < eff_deadline:
                                full_start = min(start_ts, existing_s.index.min())
                                try:
                                    full_s = _fetch_tiingo_daily_history(t_up, full_start, end_ts, tiingo_key)
                                    full_curr = "USD" if not full_s.empty else None
                                    if full_s.empty:
                                        full_s, full_curr = _fetch_yfinance_daily_history(t_up, full_start, end_ts)
                                    if not full_s.empty:
                                        if t_up.endswith(".TA"):
                                            full_s = _normalize_tase_agorot_series(
                                                full_s, t_up, reported_currency=full_curr
                                            )
                                        s = full_s
                                        refreshed_full_tickers.add(t_up)
                                except TimeoutError:
                                    print(f"[PriceResolver Seam WARNING] Deadline reached during full refresh of {t_up}.")
                                    break

            fetched_frames.append(pd.DataFrame({
                "Date": s.index,
                "Ticker": t_up,
                "Close": s.to_numpy(dtype="float64"),
                "Currency": _infer_native_currency(t_up),
            }))
    finally:
        _THREAD_LOCAL.deadline = prev_deadline

    if not fetched_frames:
        return pd.DataFrame(columns=LONG_COLUMNS), refreshed_full_tickers

    all_new_df = pd.concat(fetched_frames, ignore_index=True)
    _append_to_tier2_cache(all_new_df, overwrite=True)
    return all_new_df, refreshed_full_tickers


# ─── Unified Equity Price Resolution Interface ────────────────────────────────

def _is_otc_q_ticker(ticker: str) -> bool:
    """Return True if ticker is a 5-letter US OTC bankruptcy symbol ending in 'Q' (e.g. LAZRQ)."""
    t = str(ticker).upper().strip()
    return len(t) == 5 and t.isalpha() and t.endswith("Q") and not t.endswith(".TA")


def _filter_safe_otc_base_rows(
    q_rows: pd.DataFrame,
    base_rows: pd.DataFrame,
    q_ticker: str,
) -> pd.DataFrame:
    """
    Validate base-ticker history before splicing onto an OTC bankruptcy ('Q') symbol.
    Rejects unanchored clones (when no authentic OTC quotes exist), strips any base rows on/after
    q_ticker's earliest authentic date, and enforces seam gap & price-ratio continuity.
    """
    if base_rows is None or base_rows.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    if q_rows is None or q_rows.empty:
        print(f"[PriceResolver OTC WARNING] Skipping unanchored base splice for {q_ticker}: "
              f"no authentic OTC observations to validate continuity.")
        return pd.DataFrame(columns=LONG_COLUMNS)

    q_clean = q_rows.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    if q_clean.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)

    q_min_dt = q_clean["Date"].min()
    q_first_px = float(q_clean.loc[q_clean["Date"] == q_min_dt, "Close"].iloc[-1])
    if q_first_px <= 0.0:
        return pd.DataFrame(columns=LONG_COLUMNS)

    b_clean = base_rows.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    pre = b_clean[b_clean["Date"] < q_min_dt].copy()
    if pre.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)

    base_last_dt = pre["Date"].iloc[-1]
    base_last_px = float(pre["Close"].iloc[-1])
    gap_days = int((q_min_dt - base_last_dt).days)
    ratio = (base_last_px / q_first_px) if (base_last_px > 0.0 and q_first_px > 0.0) else 0.0
    if gap_days > OTC_SPLICE_MAX_GAP_DAYS or not (OTC_SPLICE_MIN_RATIO <= ratio <= OTC_SPLICE_MAX_RATIO):
        print(f"[PriceResolver OTC WARNING] Rejected base splice for {q_ticker}: "
              f"seam gap={gap_days}d, price ratio={ratio:.2f}x (base={base_last_px:.4f} vs otc={q_first_px:.4f}).")
        return pd.DataFrame(columns=LONG_COLUMNS)

    pre["Ticker"] = q_ticker
    pre["Currency"] = _infer_native_currency(q_ticker)
    return pre[LONG_COLUMNS]


def resolve_prices(tickers: list, start_date, end_date, dtype: str = "float64",
                   ttl_seconds: float = CACHE_TTL_SECONDS, allow_partial: bool = False,
                   local_only: bool = False):
    """
    Unified 3-Tier Hybrid Price Resolution Interface.

    Returns:
      (prices_df, currency_map)
        - prices_df: daily calendar grid [start_date, end_date] x tickers, strictly forward-filled
          (no backfill => zero look-ahead). Values are native-currency closes (USD or ILS).
        - currency_map: ticker -> 'USD' | 'ILS'

    Raises:
      RuntimeError if any ticker cannot be resolved from Tier 1, Tier 2, or Tier 3 (unless allow_partial=True).
    """
    if not tickers:
        return pd.DataFrame(), {}

    clean_tickers = list(dict.fromkeys(str(t).upper().strip() for t in tickers if str(t).strip()))

    start_ts = _to_naive_timestamp(start_date)
    end_ts = _to_naive_timestamp(end_date)
    if end_ts < start_ts:
        start_ts, end_ts = end_ts, start_ts

    out_dtype = "float32" if str(dtype).lower() == "float32" else "float64"
    today_ts = _today()
    day_bucket = today_ts.strftime("%Y-%m-%d") if end_ts >= (today_ts - pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)) else "hist"
    cache_key = (
        tuple(sorted(clean_tickers)),
        start_ts.strftime("%Y-%m-%d"),
        end_ts.strftime("%Y-%m-%d"),
        out_dtype,
        bool(local_only),
        bool(allow_partial),
        day_bucket,
    )

    now = time.time()
    with _CACHE_LOCK:
        cached_entry = _PRICE_RESOLVER_CACHE["entries"].get(cache_key)
        if cached_entry is not None and (now - cached_entry[2]) < ttl_seconds:
            _PRICE_RESOLVER_CACHE["entries"].move_to_end(cache_key)
            return cached_entry[0][clean_tickers].copy(), dict(cached_entry[1])

    req_deadline = time.monotonic() + TIER3_REQUEST_BUDGET_SECONDS
    currency_map = {t: _infer_native_currency(t) for t in clean_tickers}
    us_candidates = [t for t in clean_tickers if not t.endswith(".TA")]

    # Tier 2 first: compact cache (fast). Tier 1 (6.2M-row lake) only for US tickers not warm in Tier 2.
    t2_df = _query_tier2_cache(clean_tickers, start_ts, end_ts)
    covered_t2 = _covered_tickers(t2_df, start_ts, end_ts)

    t1_df = _query_tier1_lake([t for t in us_candidates if t not in covered_t2], start_ts, end_ts)
    covered_t1 = _covered_tickers(t1_df, start_ts, end_ts)
    if not t1_df.empty:
        # Promote Tier 1 slices into Tier 2 so warm reads avoid scanning the full SimFin lake
        _append_to_tier2_cache(t1_df, overwrite=True)

    tier3_candidates = [t for t in clean_tickers if t not in covered_t2 and t not in covered_t1]
    t3_start_map = {}
    cached_frames = [f for f in (t2_df, t1_df) if not f.empty]
    existing_combined = pd.concat(cached_frames, ignore_index=True) if cached_frames else pd.DataFrame(columns=LONG_COLUMNS)
    if tier3_candidates:
        if not existing_combined.empty:
            comb_bounds = existing_combined.groupby("Ticker")["Date"].agg(["min", "max"])
            gap_tickers = _tickers_with_interior_gap(existing_combined, start_ts, end_ts)
            tol_start = pd.Timedelta(days=COVERAGE_TOLERANCE_DAYS)
            for t in tier3_candidates:
                if t in comb_bounds.index and comb_bounds.loc[t, "min"] <= start_ts + tol_start and t not in gap_tickers:
                    # Head covered with no interior gap; fetch incremental tail with 7d overlap for seam detection
                    t3_start_map[t] = comb_bounds.loc[t, "max"] - pd.Timedelta(days=7)
                else:
                    t3_start_map[t] = start_ts
        else:
            t3_start_map = {t: start_ts for t in tier3_candidates}

    if not local_only and tier3_candidates:
        t3_df, refreshed_full = _hydrate_missing_tickers_tier3(
            tier3_candidates,
            start_ts,
            end_ts,
            start_ts_map=t3_start_map,
            existing_df=existing_combined,
            deadline=req_deadline,
        )
    else:
        t3_df, refreshed_full = pd.DataFrame(columns=LONG_COLUMNS), set()

    # If seam detection triggered a full-history Tier-3 refresh, drop stale pre-seam local rows
    if refreshed_full:
        if not t2_df.empty:
            t2_df = t2_df[~t2_df["Ticker"].isin(refreshed_full)]
        if not t1_df.empty:
            t1_df = t1_df[~t1_df["Ticker"].isin(refreshed_full)]

    # Precedence on overlapping (Date, Ticker): Tier 3 (freshest) > Tier 1 > Tier 2
    frames = [f[["Date", "Ticker", "Close"]] for f in (t2_df, t1_df, t3_df) if not f.empty]

    # Delisted / OTC Bankruptcy Ticker Fallback:
    # Only splice strictly pre-OTC base-ticker history when authentic q_t quotes exist and
    # continuity/price-ratio sanity holds; never overwrite q_t's authentic rows.
    q_candidates = [t for t in clean_tickers if _is_otc_q_ticker(t)]
    if q_candidates:
        combined_check = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Date", "Ticker", "Close"])
        covered_so_far = _covered_tickers(combined_check, start_ts, end_ts)
        uncovered_q = [t for t in q_candidates if t not in covered_so_far]
        if uncovered_q:
            q_to_base = {q_t: q_t[:-1] for q_t in uncovered_q}
            base_list = list(dict.fromkeys(q_to_base.values()))
            b_t2 = _query_tier2_cache(base_list, start_ts, end_ts)
            b_cov_t2 = _covered_tickers(b_t2, start_ts, end_ts)
            b_t1 = _query_tier1_lake([b for b in base_list if b not in b_cov_t2], start_ts, end_ts)
            b_cov_t1 = _covered_tickers(b_t1, start_ts, end_ts)
            if not b_t1.empty:
                _append_to_tier2_cache(b_t1[b_t1["Ticker"].isin(b_cov_t1)], overwrite=True)
            b_t3_cands = [b for b in base_list if b not in b_cov_t2 and b not in b_cov_t1]
            if not local_only and b_t3_cands:
                b_t3, _ = _hydrate_missing_tickers_tier3(b_t3_cands, start_ts, end_ts, deadline=req_deadline)
            else:
                b_t3 = pd.DataFrame(columns=LONG_COLUMNS)
            b_frames = [f[["Date", "Ticker", "Close"]] for f in (b_t2, b_t1, b_t3) if not f.empty]
            if b_frames:
                b_merged = pd.concat(b_frames, ignore_index=True).drop_duplicates(subset=["Date", "Ticker"], keep="last")
                spliced_q_frames = []
                for q_t, base_t in q_to_base.items():
                    q_rows = combined_check[combined_check["Ticker"] == q_t]
                    base_rows = b_merged[b_merged["Ticker"] == base_t]
                    safe_pre = _filter_safe_otc_base_rows(q_rows, base_rows, q_t)
                    if not safe_pre.empty:
                        spliced_q_frames.append(safe_pre)
                if spliced_q_frames:
                    spliced_all = pd.concat(spliced_q_frames, ignore_index=True)
                    _append_to_tier2_cache(spliced_all, overwrite=False)
                    # Prepend base ticker history before q_ticker's own frames so q_ticker always wins
                    frames = [spliced_all[["Date", "Ticker", "Close"]]] + frames

    daily_grid = pd.date_range(start_ts, end_ts, freq="D")

    if not frames:
        if allow_partial:
            empty_aligned = pd.DataFrame(0.0, index=daily_grid, columns=clean_tickers, dtype=out_dtype)
            empty_aligned.index.name = "Date"
            return empty_aligned, currency_map
        raise RuntimeError(f"[PriceResolver] Unable to resolve prices for any of {clean_tickers} "
                           f"in [{start_ts.date()}, {end_ts.date()}].")

    merged_long = pd.concat(frames, ignore_index=True)
    merged_long.drop_duplicates(subset=["Date", "Ticker"], keep="last", inplace=True)
    pivoted = merged_long.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    del merged_long

    missing = [t for t in clean_tickers if t not in pivoted.columns or pivoted[t].dropna().empty]
    if missing:
        if not allow_partial:
            raise RuntimeError(f"[PriceResolver] Unable to resolve prices for {missing} in "
                               f"[{start_ts.date()}, {end_ts.date()}] from local caches or external sources.")
        for m_t in missing:
            if m_t not in pivoted.columns:
                pivoted[m_t] = np.nan

    union_index = pivoted.index.union(daily_grid).sort_values()
    aligned = pivoted.reindex(union_index).ffill().reindex(daily_grid)[clean_tickers]

    leading_gaps = aligned.isna().sum()
    for t, n_gap in leading_gaps[leading_gaps > 0].items():
        print(f"[PriceResolver WARNING] {t}: {int(n_gap)} leading day(s) with no prior observation "
              f"(listing after window start); coerced to 0.0.")

    aligned = aligned.fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(out_dtype)
    aligned.index.name = "Date"

    if not missing:
        with _CACHE_LOCK:
            while len(_PRICE_RESOLVER_CACHE["entries"]) >= PRICE_RESOLVER_CACHE_MAX_SIZE:
                _PRICE_RESOLVER_CACHE["entries"].popitem(last=False)
            _PRICE_RESOLVER_CACHE["entries"][cache_key] = (aligned.copy(), dict(currency_map), now)
            _PRICE_RESOLVER_CACHE["entries"].move_to_end(cache_key)
    return aligned, currency_map


# ─── Macro FX (USD/ILS) & Israeli CPI Engine ──────────────────────────────────

def _fetch_boi_usd_ils(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.Series:
    """Bank of Israel official representative USD/ILS rate (daily, business days)."""
    url = BOI_USD_ILS_URL.format(start=start_ts.strftime("%Y-%m-%d"), end=end_ts.strftime("%Y-%m-%d"))
    resp = _http_get(url)
    try:
        df = pd.read_csv(io.StringIO(resp.text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    finally:
        resp.close()
    df["Date"] = pd.to_datetime(df["TIME_PERIOD"]).dt.normalize()
    s = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    s.index = df["Date"]
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        raise RuntimeError("[MacroResolver] Bank of Israel returned an empty USD/ILS series.")
    return s.astype("float64")


def _chain_link_cpi(raw: pd.DataFrame) -> pd.Series:
    """
    Chain-link CBS CPI readings published on rotating bases ("Average YYYY" = 100) into the latest base.
    CBS definition: the new base equals the annual average of base-year YYYY expressed in the previous base,
    so link_factor = mean(previous-base values for year YYYY) / 100.
    `raw` columns: ['RefMonth', 'BaseYear', 'Value'].
    """
    raw = raw.sort_values("RefMonth").reset_index(drop=True)
    base_years = sorted(raw["BaseYear"].unique())
    factors = {base_years[-1]: 1.0}

    for newer, older in zip(reversed(base_years[1:]), reversed(base_years[:-1])):
        older_seg = raw[(raw["BaseYear"] == older) & (raw["RefMonth"].dt.year == newer)]
        if len(older_seg) != 12:
            raise RuntimeError(f"[MacroResolver] Cannot chain-link CPI base {older} -> {newer}: "
                               f"expected 12 monthly readings for {newer} in base {older}, got {len(older_seg)}.")
        link = float(older_seg["Value"].mean()) / 100.0
        factors[older] = factors[newer] / link

    linked = raw["Value"].to_numpy(dtype="float64") * raw["BaseYear"].map(factors).to_numpy(dtype="float64")
    return pd.Series(linked, index=pd.DatetimeIndex(raw["RefMonth"]), dtype="float64")


def _fetch_cbs_cpi(end_ts: pd.Timestamp) -> pd.Series:
    """
    CBS general CPI (id 120010) chain-linked to the latest base, keyed by activation date
    (16th of month M+1 — 'the known index', since CBS publishes at 18:30 Israel time on the 15th).
    Fetch starts 01-2009 so the index known on 2010-01-01 (Nov-2009, active 2009-12-16) is available.
    """
    url = CBS_CPI_URL.format(start="01-2009", end=end_ts.strftime("%m-%Y"))
    resp = _http_get(url)
    try:
        payload = resp.json()
    finally:
        resp.close()

    try:
        rows = payload["month"][0]["date"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"[MacroResolver] Unexpected CBS CPI payload structure: {e}")

    records = []
    for r in rows:
        base_desc = str((r.get("currBase") or {}).get("baseDesc", ""))
        value = (r.get("currBase") or {}).get("value")
        m = re.search(r"(\d{4})", base_desc)
        if value is None or not m:
            continue
        records.append({
            "RefMonth": pd.Timestamp(year=int(r["year"]), month=int(r["month"]), day=1),
            "BaseYear": int(m.group(1)),
            "Value": float(value),
        })
    if not records:
        raise RuntimeError("[MacroResolver] CBS returned no CPI readings.")

    linked = _chain_link_cpi(pd.DataFrame(records))
    pub_index = linked.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=15)  # 16th of month M+1 (CBS publishes 18:30 on 15th, after TASE close)
    known_cpi = pd.Series(linked.to_numpy(), index=pub_index, dtype="float64").sort_index()
    return known_cpi[known_cpi.index <= _today()]


def _build_macro_calendar_dataset(grid_end: pd.Timestamp) -> pd.DataFrame:
    """
    Continuous daily calendar grid [2010-01-01, grid_end] for USD_ILS and IL_CPI
    with strict chronological forward-fill (no backfill).
    """
    calendar_grid = pd.date_range(MACRO_ORIGIN_DATE, grid_end, freq="D")

    fx = _fetch_boi_usd_ils(MACRO_ORIGIN_DATE - pd.Timedelta(days=31), grid_end)
    cpi = _fetch_cbs_cpi(grid_end)

    usd_ils = fx.reindex(fx.index.union(calendar_grid)).ffill().reindex(calendar_grid)
    il_cpi = cpi.reindex(cpi.index.union(calendar_grid)).ffill().reindex(calendar_grid)

    macro_df = pd.DataFrame({"USD_ILS": usd_ils.to_numpy(), "IL_CPI": il_cpi.to_numpy()},
                            index=calendar_grid, dtype="float64")
    macro_df.index.name = "Date"

    n_missing = int(macro_df.isna().sum().sum())
    if n_missing:
        raise RuntimeError(f"[MacroResolver] {n_missing} unresolved macro cells after forward-fill "
                           f"(source series do not reach back to {MACRO_ORIGIN_DATE.date()}).")
    return macro_df


def _read_macro_disk_cache():
    if not os.path.exists(FX_CPI_CACHE_PATH):
        return None
    try:
        disk_df = pd.read_parquet(FX_CPI_CACHE_PATH, engine="pyarrow")
        disk_df["Date"] = pd.to_datetime(disk_df["Date"]).dt.tz_localize(None).dt.normalize()
        disk_df = disk_df.set_index("Date").sort_index()[["USD_ILS", "IL_CPI"]].astype("float64")
        if disk_df.index.min() > MACRO_ORIGIN_DATE or disk_df.isna().any().any():
            print("[MacroResolver WARNING] fx_cpi_cache.parquet is incomplete; ignoring it.")
            return None
        return disk_df
    except Exception as e:
        print(f"[MacroResolver WARNING] fx_cpi_cache.parquet unreadable; ignoring it: {e}")
        return None


def ensure_macro_cache(
    end_date=None,
    ttl_seconds: float = CACHE_TTL_SECONDS,
    local_only: bool = False,
) -> pd.DataFrame:
    """
    Ensure `_MACRO_RESOLVER_CACHE` and `data/fx_cpi_cache.parquet` cover [2010-01-01, end_date].
    Order: in-memory TTL -> disk Parquet -> rebuild from Bank of Israel + CBS.
    Staleness gating:
      - stale_days == 0: return disk cache without online refresh.
      - 0 < stale_days <= MAX_MACRO_STALE_DAYS: forward-fill unless REFRESH_MACRO_ONLINE is truthy.
      - stale_days > MAX_MACRO_STALE_DAYS: attempt bounded-timeout online refresh unless `local_only=True`
        or REFRESH_MACRO_ONLINE is explicitly disabled; on fallback, return forward-filled values cleanly
        and record staleness metadata readable via `get_macro_freshness_status()`.
    """
    now = time.time()
    req_end = _to_naive_timestamp(end_date) if end_date is not None else _today()
    if req_end > _today():
        raise ValueError(f"[MacroResolver] Requested end date {req_end.date()} is in the future.")

    with _CACHE_LOCK:
        mem_df = _MACRO_RESOLVER_CACHE["full_df"]
        mem_ts = _MACRO_RESOLVER_CACHE["timestamp"]
        mem_stale = _MACRO_RESOLVER_CACHE["is_stale"]
        mem_local = _MACRO_RESOLVER_CACHE["local_only"]
        if (
            mem_df is not None
            and (now - mem_ts) < ttl_seconds
            and mem_df.index.max() >= req_end
            and not (mem_stale and mem_local and not local_only)
        ):
            return mem_df

    disk_df = _read_macro_disk_cache()
    env_flag = os.getenv("REFRESH_MACRO_ONLINE", "").strip().lower()
    force_online = env_flag in ("1", "true", "yes")
    disable_online = env_flag in ("0", "false", "no")

    stale_days = 0
    disk_max = None
    if disk_df is not None:
        disk_max = disk_df.index.max()
        stale_days = max(0, int((req_end - disk_max).days))

        # Historical query already covered by disk cache: never trigger online refresh
        if stale_days == 0:
            with _CACHE_LOCK:
                _MACRO_RESOLVER_CACHE["full_df"] = disk_df
                _MACRO_RESOLVER_CACHE["timestamp"] = now
                _MACRO_RESOLVER_CACHE["is_stale"] = False
                _MACRO_RESOLVER_CACHE["local_only"] = False
            _set_macro_freshness_status(
                is_stale=False,
                stale_days=0,
                cache_max_date=disk_max.strftime("%Y-%m-%d"),
                requested_end_date=req_end.strftime("%Y-%m-%d"),
                source="disk",
                warning=None,
                last_checked=now,
            )
            return disk_df

        # Within tolerance window: forward-fill unless online refresh is explicitly forced
        if stale_days <= MAX_MACRO_STALE_DAYS and (local_only or not force_online):
            ext_grid = pd.date_range(disk_df.index.min(), req_end, freq="D")
            macro_df = disk_df.reindex(ext_grid).ffill()
            macro_df.index.name = "Date"
            with _CACHE_LOCK:
                _MACRO_RESOLVER_CACHE["full_df"] = macro_df
                _MACRO_RESOLVER_CACHE["timestamp"] = now
                _MACRO_RESOLVER_CACHE["is_stale"] = False
                _MACRO_RESOLVER_CACHE["local_only"] = bool(local_only)
            _set_macro_freshness_status(
                is_stale=False,
                stale_days=stale_days,
                cache_max_date=disk_max.strftime("%Y-%m-%d"),
                requested_end_date=req_end.strftime("%Y-%m-%d"),
                source="disk_ffill",
                warning=None,
                last_checked=now,
            )
            return macro_df

        # Beyond MAX_MACRO_STALE_DAYS when online refresh is disallowed
        if stale_days > MAX_MACRO_STALE_DAYS and (local_only or disable_online):
            warn_msg = (
                f"fx_cpi_cache.parquet is stale by {stale_days} days "
                f"(max={disk_max.date()}, requested={req_end.date()}, limit={MAX_MACRO_STALE_DAYS}d); "
                f"using forward-filled values."
            )
            print(f"[MacroResolver WARNING] {warn_msg}")
            ext_grid = pd.date_range(disk_df.index.min(), req_end, freq="D")
            macro_df = disk_df.reindex(ext_grid).ffill()
            macro_df.index.name = "Date"
            with _CACHE_LOCK:
                _MACRO_RESOLVER_CACHE["full_df"] = macro_df
                _MACRO_RESOLVER_CACHE["timestamp"] = now
                _MACRO_RESOLVER_CACHE["is_stale"] = True
                _MACRO_RESOLVER_CACHE["local_only"] = bool(local_only)
            _set_macro_freshness_status(
                is_stale=True,
                stale_days=stale_days,
                cache_max_date=disk_max.strftime("%Y-%m-%d"),
                requested_end_date=req_end.strftime("%Y-%m-%d"),
                source="stale_ffill",
                warning=warn_msg,
                last_checked=now,
            )
            return macro_df

    prev_deadline = getattr(_THREAD_LOCAL, "deadline", None)
    _THREAD_LOCAL.deadline = time.monotonic() + TIER3_REQUEST_BUDGET_SECONDS
    try:
        macro_df = _build_macro_calendar_dataset(_today())
    except Exception as e:
        if disk_df is not None and disk_max is not None:
            is_stale_flag = stale_days > MAX_MACRO_STALE_DAYS
            warn_msg = (
                f"Sources unreachable ({e}); fx_cpi_cache.parquet is stale by {stale_days} days "
                f"(max={disk_max.date()}, requested={req_end.date()}, limit={MAX_MACRO_STALE_DAYS}d). "
                f"Using forward-filled values."
            )
            print(f"[MacroResolver WARNING] {warn_msg}")
            ext_grid = pd.date_range(disk_df.index.min(), req_end, freq="D")
            macro_df = disk_df.reindex(ext_grid).ffill()
            macro_df.index.name = "Date"
            with _CACHE_LOCK:
                _MACRO_RESOLVER_CACHE["full_df"] = macro_df
                _MACRO_RESOLVER_CACHE["timestamp"] = now
                _MACRO_RESOLVER_CACHE["is_stale"] = is_stale_flag
                _MACRO_RESOLVER_CACHE["local_only"] = bool(local_only)
            _set_macro_freshness_status(
                is_stale=is_stale_flag,
                stale_days=stale_days,
                cache_max_date=disk_max.strftime("%Y-%m-%d"),
                requested_end_date=req_end.strftime("%Y-%m-%d"),
                source="stale_ffill" if is_stale_flag else "disk_ffill",
                warning=warn_msg,
                last_checked=now,
            )
            return macro_df
        raise RuntimeError(f"[MacroResolver] Cannot resolve USD/ILS & CPI through {req_end.date()}: {e}")
    finally:
        _THREAD_LOCAL.deadline = prev_deadline

    with _DISK_WRITE_LOCK:
        os.makedirs(DATA_DIR, exist_ok=True)
        _atomic_write_parquet(macro_df.reset_index(), FX_CPI_CACHE_PATH)

    with _CACHE_LOCK:
        _MACRO_RESOLVER_CACHE["full_df"] = macro_df
        _MACRO_RESOLVER_CACHE["timestamp"] = now
        _MACRO_RESOLVER_CACHE["is_stale"] = False
        _MACRO_RESOLVER_CACHE["local_only"] = False
    _set_macro_freshness_status(
        is_stale=False,
        stale_days=0,
        cache_max_date=macro_df.index.max().strftime("%Y-%m-%d"),
        requested_end_date=req_end.strftime("%Y-%m-%d"),
        source="online",
        warning=None,
        last_checked=now,
    )
    return macro_df


def resolve_macro_series(start_date, end_date, dtype: str = "float64",
                         ttl_seconds: float = CACHE_TTL_SECONDS,
                         local_only: bool = False) -> pd.DataFrame:
    """
    Resolve daily `USD_ILS` (BoI representative rate) and `IL_CPI` (CBS known index, chain-linked)
    over [start_date, end_date] on a continuous daily calendar grid.
    """
    start_ts = _to_naive_timestamp(start_date)
    end_ts = _to_naive_timestamp(end_date)
    if end_ts < start_ts:
        start_ts, end_ts = end_ts, start_ts
    if start_ts < MACRO_ORIGIN_DATE:
        raise ValueError(f"[MacroResolver] Macro series start at {MACRO_ORIGIN_DATE.date()}; got {start_ts.date()}.")

    out_dtype = "float32" if str(dtype).lower() == "float32" else "float64"
    full_macro = ensure_macro_cache(end_date=end_ts, ttl_seconds=ttl_seconds, local_only=local_only)

    sliced = full_macro.loc[start_ts:end_ts]
    sliced = sliced.fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(out_dtype)
    sliced.index.name = "Date"
    return sliced.copy()
