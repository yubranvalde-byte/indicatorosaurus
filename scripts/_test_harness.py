#!/usr/bin/env python3
"""
_test_harness.py
================
Shared hermetic, offline, deterministic test harness for `scripts/verify_*.py`.

Provides:
- Canonical `sys.path` setup (adds repo root and `core_logic/`, removes `api/`).
- Multi-alias module lookup & cache reset across both `mod` and `core_logic.mod`.
- `HermeticTestHarness`: context manager that redirects ledger/price/macro Parquet paths
  into a `TemporaryDirectory`, stubs Tier-3 (Tiingo/yfinance) and BoI/CBS macro fetchers
  with deterministic offline fixtures, blocks all outbound network calls (including
  `yfinance`/`curl_cffi` native sockets), and records per-tier call counters.
"""

import functools
import gc
import hashlib
import os
import shutil
import socket
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd
import requests

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)
CORE_LOGIC_DIR = os.path.join(PROJECT_ROOT, "core_logic")
API_DIR = os.path.join(PROJECT_ROOT, "api")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

LIVE_PRICE_CACHE_PATH = os.path.join(DATA_DIR, "portfolio_price_cache.parquet")
LIVE_MACRO_CACHE_PATH = os.path.join(DATA_DIR, "fx_cpi_cache.parquet")
LIVE_LEDGER_PATH = os.path.join(DATA_DIR, "portfolio_transactions.parquet")
LIVE_SPLITS_CACHE_PATH = os.path.join(DATA_DIR, "splits_cache.parquet")
LIVE_SIMFIN_PARQUET_PATH = os.path.join(DATA_DIR, "raw_simfin", "us-shareprices-daily.parquet")
LIVE_PARQUET_PATHS = (
    LIVE_LEDGER_PATH,
    LIVE_PRICE_CACHE_PATH,
    LIVE_MACRO_CACHE_PATH,
    LIVE_SPLITS_CACHE_PATH,
    LIVE_SIMFIN_PARQUET_PATH,
)


def snapshot_parquet_hashes(paths=LIVE_PARQUET_PATHS) -> dict:
    """Return {path: sha256_hex_or_None} for each Parquet path."""
    hashes = {}
    for path in paths:
        if not os.path.exists(path):
            hashes[path] = None
            continue
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        hashes[path] = h.hexdigest()
    return hashes


def assert_parquet_hashes_unchanged(before: dict, paths=LIVE_PARQUET_PATHS) -> dict:
    """Assert that every live Parquet file hash matches `before` byte-for-byte."""
    after = snapshot_parquet_hashes(paths)
    diffs = []
    for path in paths:
        if before.get(path) != after.get(path):
            diffs.append(f"{os.path.relpath(path, PROJECT_ROOT)}: before={before.get(path)} after={after.get(path)}")
    assert not diffs, "[LIVE DATA MUTATION] Live Parquet SHA-256 mismatch:\n  " + "\n  ".join(diffs)
    return after

_COUNT_KEYS = (
    "tier1_calls",
    "tier2_reads",
    "tier2_writes",
    "macro_disk_reads",
    "resolve_prices_calls",
    "resolve_macro_calls",
    "tier3_tiingo_calls",
    "tier3_yfinance_calls",
    "boi_calls",
    "cbs_calls",
)


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def ensure_canonical_sys_path() -> None:
    """Ensure repo root and `core_logic/` are on `sys.path`, and `api/` is not."""
    api_norm = _norm_path(API_DIR)
    sys.path[:] = [p for p in sys.path if not p or _norm_path(p) != api_norm]

    for path in (CORE_LOGIC_DIR, PROJECT_ROOT):
        norm = _norm_path(path)
        if not any(_norm_path(p) == norm for p in sys.path if p):
            sys.path.insert(0, path)


def _loaded_module_aliases(short_name: str) -> list:
    """Return deduplicated loaded module objects for all aliases of `short_name`."""
    candidates = []
    if short_name == "api.main":
        mod = sys.modules.get("api.main")
        if mod is not None:
            candidates.append(mod)
        top_main = sys.modules.get("main")
        if top_main is not None:
            mod_file = getattr(top_main, "__file__", "") or ""
            norm_file = mod_file.replace("/", os.sep).replace("\\", os.sep)
            if norm_file.endswith(os.path.join("api", "main.py")):
                candidates.append(top_main)
    else:
        for name in (short_name, f"core_logic.{short_name}"):
            mod = sys.modules.get(name)
            if mod is not None:
                candidates.append(mod)

    seen_ids = set()
    unique = []
    for mod in candidates:
        if id(mod) not in seen_ids:
            seen_ids.add(id(mod))
            unique.append(mod)
    return unique


def reset_all_caches(include_screener: bool = True) -> None:
    """Reset module-level caches across every loaded alias in `sys.modules`."""
    for mod in _loaded_module_aliases("price_resolver"):
        if hasattr(mod, "clear_resolver_caches"):
            mod.clear_resolver_caches()
        if hasattr(mod, "_TIER1_MAX_DATE_CACHE"):
            mod._TIER1_MAX_DATE_CACHE = None

    for mod in _loaded_module_aliases("portfolio_analytics"):
        dna_cache = getattr(mod, "_UNIVERSE_DNA_CACHE", None)
        if isinstance(dna_cache, dict):
            dna_cache["timestamp"] = 0.0
            for key in (
                "norm_by_ticker",
                "raw_by_ticker",
                "meta_by_ticker",
                "baseline_indicators",
                "baseline_pillars",
                "scores_by_weights",
            ):
                val = dna_cache.get(key)
                if isinstance(val, dict):
                    val.clear()

    if include_screener:
        for mod in _loaded_module_aliases("financial_module"):
            live_cache = getattr(mod, "_LIVE_DATA_CACHE", None)
            if isinstance(live_cache, dict):
                live_cache["data"] = None
                live_cache["timestamp"] = 0.0
            tech_cache = getattr(mod, "_TECH_DATA_CACHE", None)
            if isinstance(tech_cache, dict):
                for key in (
                    "price_df",
                    "volume_df",
                    "spy_s",
                    "latest_prices",
                    "adtv_series",
                    "tech_map",
                ):
                    if key in tech_cache:
                        tech_cache[key] = None
                tech_cache["timestamp"] = 0.0
            if hasattr(mod, "_COMPANY_NAMES_CACHE"):
                mod._COMPANY_NAMES_CACHE = None

        for mod in _loaded_module_aliases("backtest_engine"):
            bt_cache = getattr(mod, "_BACKTEST_DATA_CACHE", None)
            if isinstance(bt_cache, dict):
                for key in ("fund_df", "price_df", "spy_s"):
                    if key in bt_cache:
                        bt_cache[key] = None
                for key in ("fund_mtime", "price_mtime"):
                    if key in bt_cache:
                        bt_cache[key] = 0.0
            bt_res_cache = getattr(mod, "_BACKTEST_RESULT_CACHE", None)
            if isinstance(bt_res_cache, dict):
                bt_res_cache.clear()

    for mod in _loaded_module_aliases("api.main"):
        if hasattr(mod, "reset_portfolio_runtime"):
            mod.reset_portfolio_runtime()
        calc_cache = getattr(mod, "_calculate_result_cache", None)
        if isinstance(calc_cache, dict):
            calc_cache.clear()

    gc.collect()


# ─── Deterministic Offline Fixture Generators ────────────────────────────────

def _deterministic_lumi_agorot_series(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.Series:
    """Business-day synthetic LUMI.TA series in Agorot (ILA) so real /100.0 normalization runs."""
    s_dt = pd.Timestamp(start_ts).normalize() - pd.Timedelta(days=10)
    e_dt = pd.Timestamp(end_ts).normalize()
    grid = pd.date_range(s_dt, e_dt, freq="B")
    if grid.empty:
        return pd.Series(dtype="float64")
    offsets = (grid - pd.Timestamp("2024-01-01")).days.to_numpy(dtype="float64")
    vals = 3500.0 + 0.65 * offsets + 180.0 * np.sin(offsets / 21.0)
    return pd.Series(vals, index=grid, dtype="float64")


def _deterministic_post_cache_tail(
    cache_path: str, ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp
) -> pd.Series:
    """
    Generate a deterministic business-day tail strictly AFTER a ticker's cached `max_dt`
    when `end_ts > max_dt` and `start_ts >= max_dt - 15 days`. Never backfills before `min_dt`.
    """
    if not os.path.exists(cache_path):
        return pd.Series(dtype="float64")
    s_dt = pd.Timestamp(start_ts).normalize()
    e_dt = pd.Timestamp(end_ts).normalize()
    try:
        df = pd.read_parquet(
            cache_path,
            engine="pyarrow",
            columns=["Date", "Close"],
            filters=[("Ticker", "==", ticker)],
        )
    except Exception:
        return pd.Series(dtype="float64")
    if df is None or df.empty:
        return pd.Series(dtype="float64")

    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date")
    if df.empty:
        return pd.Series(dtype="float64")

    max_dt = df["Date"].iloc[-1]
    last_close = float(df["Close"].iloc[-1])
    if not (max_dt < e_dt and s_dt >= max_dt - pd.Timedelta(days=15) and last_close > 0.0):
        return pd.Series(dtype="float64")

    tail_grid = pd.date_range(max_dt + pd.Timedelta(days=1), e_dt, freq="B")
    if tail_grid.empty:
        return pd.Series(dtype="float64")

    steps = np.arange(1, len(tail_grid) + 1, dtype="float64")
    vals = last_close * (1.0 + 0.0004 * steps + 0.006 * np.sin(steps / 7.0))
    return pd.Series(vals, index=tail_grid, dtype="float64")


def _deterministic_boi_usd_ils(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.Series:
    """Business-day (Mon-Fri) USD/ILS FX series so weekends remain strictly forward-filled."""
    grid = pd.date_range(pd.Timestamp(start_ts).normalize(), pd.Timestamp(end_ts).normalize(), freq="B")
    if grid.empty:
        return pd.Series(dtype="float64")
    offsets = (grid - pd.Timestamp("2024-01-01")).days.to_numpy(dtype="float64")
    vals = 3.65 + 0.14 * np.sin(offsets / 45.0) + 0.03 * np.cos(offsets / 19.0)
    return pd.Series(vals, index=grid, dtype="float64")


def _deterministic_cbs_cpi(end_ts: pd.Timestamp) -> pd.Series:
    """Monthly IL_CPI known-index publications strictly on the 16th of each month."""
    eff_end = min(pd.Timestamp(end_ts).normalize(), pd.Timestamp.now().normalize())
    month_starts = pd.date_range("2009-12-01", eff_end, freq="MS")
    pub_dates = month_starts + pd.Timedelta(days=15)
    pub_dates = pub_dates[pub_dates <= eff_end]
    if pub_dates.empty:
        return pd.Series(dtype="float64")
    month_idx = np.arange(len(pub_dates), dtype="float64")
    vals = 92.0 + 0.10 * month_idx
    return pd.Series(vals, index=pub_dates, dtype="float64")


class _BlockedYFinance:
    """Sentinel replacing `price_resolver.yf` to block native curl_cffi sockets."""

    def __init__(self, tripwire):
        self._tripwire = tripwire

    def Ticker(self, *args, **kwargs):
        return self._tripwire("yfinance.Ticker", *args, **kwargs)

    def download(self, *args, **kwargs):
        return self._tripwire("yfinance.download", *args, **kwargs)


class HermeticTestHarness:
    """
    Context manager isolating verification scripts from live `data/*.parquet` files
    and enforcing strictly offline, deterministic execution.
    """

    def __init__(
        self,
        copy_price_cache: bool = True,
        copy_macro_cache: bool = True,
        copy_splits_cache: bool = False,
        reset_caches_on_enter: bool = True,
    ):
        self.copy_price_cache = copy_price_cache
        self.copy_macro_cache = copy_macro_cache
        self.copy_splits_cache = copy_splits_cache
        self.reset_caches_on_enter = reset_caches_on_enter

        self._tmp = None
        self.tmp_dir = ""
        self.ledger_path = ""
        self.price_cache_path = ""
        self.macro_cache_path = ""
        self.splits_cache_path = ""

        self._patches = []
        self._saved_env = {}
        self.network_attempts = 0
        self.network_log = []
        self.counts = {k: 0 for k in _COUNT_KEYS}

    def reset_counts(self) -> None:
        for k in self.counts:
            self.counts[k] = 0

    def assert_no_network(self) -> None:
        assert self.network_attempts == 0, (
            f"[OFFLINE VIOLATION] {self.network_attempts} outbound network attempt(s) "
            f"detected: {self.network_log[:5]}"
        )

    def patch_attr(self, obj, name: str, value) -> None:
        old_val = getattr(obj, name)
        self._patches.append((obj, name, old_val))
        setattr(obj, name, value)

    def _make_tripwire(self, label: str):
        def _blocked(*args, **kwargs):
            self.network_attempts += 1
            self.network_log.append(label)
            raise RuntimeError(f"[OFFLINE HARNESS] Blocked outbound network call: {label}")

        return _blocked

    def _make_spy(self, orig_fn, count_key: str, predicate=None):
        @functools.wraps(orig_fn)
        def _wrapped(*args, **kwargs):
            if predicate is None or predicate(*args, **kwargs):
                self.counts[count_key] += 1
            return orig_fn(*args, **kwargs)

        return _wrapped

    def _make_yfinance_stub(self):
        cache_path = self.price_cache_path

        def _stub(ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp):
            self.counts["tier3_yfinance_calls"] += 1
            t_up = str(ticker).upper().strip()
            if t_up == "LUMI.TA":
                return _deterministic_lumi_agorot_series(start_ts, end_ts), "ILA"
            tail_s = _deterministic_post_cache_tail(cache_path, t_up, start_ts, end_ts)
            if not tail_s.empty:
                return tail_s, "USD"
            return pd.Series(dtype="float64"), None

        return _stub

    def _make_tiingo_stub(self):
        def _stub(ticker: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp, api_key: str) -> pd.Series:
            self.counts["tier3_tiingo_calls"] += 1
            return pd.Series(dtype="float64")

        return _stub

    def _make_boi_stub(self):
        def _stub(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.Series:
            self.counts["boi_calls"] += 1
            return _deterministic_boi_usd_ils(start_ts, end_ts)

        return _stub

    def _make_cbs_stub(self):
        def _stub(end_ts: pd.Timestamp) -> pd.Series:
            self.counts["cbs_calls"] += 1
            return _deterministic_cbs_cpi(end_ts)

        return _stub

    def __enter__(self):
        ensure_canonical_sys_path()
        import price_resolver  # noqa: F401 - ensure at least one alias is loaded before patching

        self._tmp = tempfile.TemporaryDirectory(prefix="alphaquant_verify_")
        self.tmp_dir = self._tmp.name
        self.ledger_path = os.path.join(self.tmp_dir, "portfolio_transactions.parquet")
        self.price_cache_path = os.path.join(self.tmp_dir, "portfolio_price_cache.parquet")
        self.macro_cache_path = os.path.join(self.tmp_dir, "fx_cpi_cache.parquet")
        self.splits_cache_path = os.path.join(self.tmp_dir, "splits_cache.parquet")

        if self.copy_price_cache and os.path.exists(LIVE_PRICE_CACHE_PATH):
            shutil.copy2(LIVE_PRICE_CACHE_PATH, self.price_cache_path)
        if self.copy_macro_cache and os.path.exists(LIVE_MACRO_CACHE_PATH):
            shutil.copy2(LIVE_MACRO_CACHE_PATH, self.macro_cache_path)
        if self.copy_splits_cache and os.path.exists(LIVE_SPLITS_CACHE_PATH):
            shutil.copy2(LIVE_SPLITS_CACHE_PATH, self.splits_cache_path)

        for env_key in ("TIINGO_API_KEY", "REFRESH_MACRO_ONLINE"):
            self._saved_env[env_key] = os.environ.pop(env_key, None)

        yf_stub = self._make_yfinance_stub()
        tiingo_stub = self._make_tiingo_stub()
        boi_stub = self._make_boi_stub()
        cbs_stub = self._make_cbs_stub()
        blocked_yf = _BlockedYFinance(self._make_tripwire("price_resolver.yf"))

        # Patch EVERY loaded alias of price_resolver so duplicate module instances stay isolated.
        for mod in _loaded_module_aliases("price_resolver"):
            self.patch_attr(mod, "PORTFOLIO_CACHE_PATH", self.price_cache_path)
            self.patch_attr(mod, "FX_CPI_CACHE_PATH", self.macro_cache_path)
            if hasattr(mod, "SPLITS_CACHE_PATH"):
                self.patch_attr(mod, "SPLITS_CACHE_PATH", self.splits_cache_path)
            if hasattr(mod, "_fetch_yfinance_splits"):
                self.patch_attr(mod, "_fetch_yfinance_splits", lambda ticker: (pd.Series(dtype="float64"), True))
            self.patch_attr(
                mod,
                "_query_tier1_lake",
                self._make_spy(
                    mod._query_tier1_lake,
                    "tier1_calls",
                    predicate=lambda us_tickers, *a, **kw: bool(us_tickers),
                ),
            )
            self.patch_attr(
                mod, "_query_tier2_cache", self._make_spy(mod._query_tier2_cache, "tier2_reads")
            )
            self.patch_attr(
                mod, "_append_to_tier2_cache", self._make_spy(mod._append_to_tier2_cache, "tier2_writes")
            )
            self.patch_attr(
                mod,
                "_read_macro_disk_cache",
                self._make_spy(mod._read_macro_disk_cache, "macro_disk_reads"),
            )
            self.patch_attr(
                mod, "resolve_prices", self._make_spy(mod.resolve_prices, "resolve_prices_calls")
            )
            self.patch_attr(
                mod,
                "resolve_macro_series",
                self._make_spy(mod.resolve_macro_series, "resolve_macro_calls"),
            )
            self.patch_attr(mod, "_fetch_tiingo_daily_history", tiingo_stub)
            self.patch_attr(mod, "_fetch_yfinance_daily_history", yf_stub)
            self.patch_attr(mod, "_fetch_boi_usd_ils", boi_stub)
            self.patch_attr(mod, "_fetch_cbs_cpi", cbs_stub)
            self.patch_attr(mod, "_http_get", self._make_tripwire("price_resolver._http_get"))
            self.patch_attr(mod, "yf", blocked_yf)

        # Patch DEFAULT_LEDGER_PATH across every loaded alias of portfolio_ledger and api.main.
        for mod in _loaded_module_aliases("portfolio_ledger"):
            if hasattr(mod, "DEFAULT_LEDGER_PATH"):
                self.patch_attr(mod, "DEFAULT_LEDGER_PATH", self.ledger_path)
        for mod in _loaded_module_aliases("api.main"):
            if hasattr(mod, "DEFAULT_LEDGER_PATH"):
                self.patch_attr(mod, "DEFAULT_LEDGER_PATH", self.ledger_path)

        # Install global outbound network tripwires.
        self.patch_attr(requests.Session, "request", self._make_tripwire("requests.Session.request"))
        self.patch_attr(requests.api, "request", self._make_tripwire("requests.api.request"))
        self.patch_attr(urllib.request, "urlopen", self._make_tripwire("urllib.request.urlopen"))
        self.patch_attr(socket.socket, "connect", self._make_tripwire("socket.socket.connect"))
        self.patch_attr(socket.socket, "connect_ex", self._make_tripwire("socket.socket.connect_ex"))

        yf_mod = sys.modules.get("yfinance")
        if yf_mod is not None:
            if hasattr(yf_mod, "Ticker"):
                self.patch_attr(yf_mod, "Ticker", self._make_tripwire("yfinance.Ticker"))
            if hasattr(yf_mod, "download"):
                self.patch_attr(yf_mod, "download", self._make_tripwire("yfinance.download"))

        if self.reset_caches_on_enter:
            reset_all_caches()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            for obj, name, old_val in reversed(self._patches):
                setattr(obj, name, old_val)
            self._patches.clear()

            for env_key, old_val in self._saved_env.items():
                if old_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = old_val
            self._saved_env.clear()

            reset_all_caches()
        finally:
            gc.collect()
            if self._tmp is not None:
                self._tmp.cleanup()
                self._tmp = None
        return False
