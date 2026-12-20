"""
portfolio_ledger.py
===================
Portfolio Intelligence — Phase 2:
Persistent dual-currency (USD / ILS) transaction ledger, FIFO tax-lot engine, and Israeli
capital-gains tax calculator (25% on real gains).

Key rules (per lot, all amounts in ILS):
  OriginalCost      = Q * P_buy  * FX_buy  + Fee_buy  * FX_buy        (FX = 1.0 for ILS assets)
  Proceeds          = Q * P_sell * FX_sell - Fee_sell * FX_sell
  RawRatio          = FX_sell / FX_buy    for USD assets
                      CPI_sell / CPI_buy  for ILS assets
  Gains (Proceeds >= OriginalCost):
    InflationaryRatio = max(1, RawRatio)
    AdjustedCost      = OriginalCost * InflationaryRatio
    Proceeds >= AdjustedCost  -> real gain = Proceeds - AdjustedCost, exempt = AdjustedCost - OriginalCost
    Proceeds <  AdjustedCost  -> real gain = 0,                       exempt = Proceeds - OriginalCost
  Losses (Proceeds < OriginalCost) — Israeli Supreme Court *Mozes* (ע"א 3555/15) / Sec. 92(a):
    InflationaryRatio = min(1, RawRatio)
    AdjustedCost      = OriginalCost * InflationaryRatio
    real loss         = min(0, Proceeds - AdjustedCost)   (negative inflationary amount non-deductible)

Annual tax: 25% * max(0, real gains - (current-year real losses + carried-forward losses)).
Dividends: flat 25% withholding on the gross ILS amount.

FX (`USD_ILS`) and CPI (`IL_CPI`, the known index on that date) come from
`price_resolver.resolve_macro_series`. A custom `macro_provider` can be injected (used by the test suite).
The FIFO replay is an inherently sequential state machine, so it is a plain Python loop over
transactions; the NumPy-vectorization mandate covers factor normalization, not lot accounting.
"""

import io
import math
import os
import re
import threading
import time
import uuid
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from financial_module import _scalar_float, sanitize_for_json, _clean_frame, _to_naive_ts, _release_arrow_memory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DEFAULT_LEDGER_PATH = os.path.join(PROJECT_ROOT, "data", "portfolio_transactions.parquet")

TX_TYPES = ("BUY", "SELL", "DIVIDEND", "CASH_DEPOSIT", "CASH_WITHDRAWAL")
CASH_TX_TYPES = ("CASH_DEPOSIT", "CASH_WITHDRAWAL")
CURRENCIES = ("USD", "ILS")
CAPITAL_GAINS_TAX_RATE = 0.25
DIVIDEND_WITHHOLDING_RATE = 0.25
CASH_TICKER = "CASH"
QTY_EPSILON = 1e-9
ROUNDING_TOLERANCE = 1e-6
SELL_DUST_REL_TOLERANCE = 1e-3   # 0.1% of open share balance
SELL_DUST_ABS_TOLERANCE = 0.01   # 0.01 shares max absolute clamp
SPLIT_ALIGNMENT_LOG_TOL = math.log(1.35)
TICKER_REGEX = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")
SNAPSHOT_CACHE_TTL_SECONDS = 300.0
SNAPSHOT_CACHE_MAX_SIZE = 16
CANONICAL_SPLIT_FACTORS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 50)
SPLIT_RATIO_TOLERANCE = 0.22
TASE_AGOROT_RATIO_MIN = 35.0
TASE_AGOROT_RATIO_MAX = 300.0
TASE_AGOROT_UNANCHORED_MEDIAN_THRESHOLD = 2500.0
TASE_AGOROT_COHORT_MIN_PRICE = 100.0
TX_TYPE_PRIORITY = {
    "CASH_DEPOSIT": 0,
    "BUY": 1,
    "DIVIDEND": 2,
    "SELL": 3,
    "CASH_WITHDRAWAL": 4,
}

LEDGER_COLUMNS = ["tx_id", "date", "ticker", "tx_type", "quantity", "price", "fee", "currency", "notes"]

_CSV_COLUMN_PRIORITIES = {
    "date": ["trade date", "execution date", "transaction date", "date"],
    "ticker": ["ticker", "symbol", "security", "instrument"],
    "tx_type": ["tx_type", "transaction type", "type", "action", "side"],
    "quantity": ["quantity", "qty", "shares", "units"],
    "price": ["purchase price", "trade price", "execution price", "avg price", "price"],
    "fee": ["fee", "commission", "commissions", "expenses"],
    "currency": ["currency", "ccy"],
    "notes": ["notes", "comment", "comments", "description"],
    "tx_id": ["tx_id", "transaction id"],
}

_TX_TYPE_ALIASES = {
    "BUY": "BUY",
    "B": "BUY",
    "BOT": "BUY",
    "PURCHASE": "BUY",
    "BUY_TO_OPEN": "BUY",
    "LONG": "BUY",
    "SELL": "SELL",
    "S": "SELL",
    "SLD": "SELL",
    "SALE": "SELL",
    "SELL_TO_CLOSE": "SELL",
    "SHORT": "SELL",
    "DIVIDEND": "DIVIDEND",
    "DIV": "DIVIDEND",
    "DIVIDENDS": "DIVIDEND",
    "CASH_DIVIDEND": "DIVIDEND",
    "CASH_DEPOSIT": "CASH_DEPOSIT",
    "DEPOSIT": "CASH_DEPOSIT",
    "CASH_IN": "CASH_DEPOSIT",
    "DEP": "CASH_DEPOSIT",
    "CASH_WITHDRAWAL": "CASH_WITHDRAWAL",
    "WITHDRAWAL": "CASH_WITHDRAWAL",
    "WITHDRAW": "CASH_WITHDRAWAL",
    "CASH_OUT": "CASH_WITHDRAWAL",
    "WDR": "CASH_WITHDRAWAL",
}


def _is_blank_csv_val(val) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    s = str(val).strip().lower()
    return s in ("", "nan", "none", "null", "n/a", "na", "-")


def _parse_flexible_date(val) -> str:
    """
    Parse brokerage date strings/numbers into canonical 'YYYY-MM-DD'.
    Supports YYYYMMDD ints/floats (e.g. 20231205 or 20231205.0), YYYY-MM-DD, YYYY/MM/DD, DD/MM/YYYY.
    Returns '' if missing or unparseable.
    """
    if _is_blank_csv_val(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    try:
        if len(s) == 8 and s.isdigit():
            ts = pd.to_datetime(s, format="%Y%m%d", errors="raise")
            return ts.strftime("%Y-%m-%d")
        if "/" in s:
            parts = s.split("/")
            if len(parts[0]) == 4:
                ts = pd.to_datetime(s, format="%Y/%m/%d", errors="raise")
            else:
                ts = pd.to_datetime(s, dayfirst=True, errors="raise")
            return ts.strftime("%Y-%m-%d")
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return ""
        return ts.strftime("%Y-%m-%d")
    except Exception:
        return ""


def _normalize_tx_type(val) -> str:
    if _is_blank_csv_val(val):
        return ""
    norm = str(val).strip().upper().replace("-", "_").replace(" ", "_")
    return _TX_TYPE_ALIASES.get(norm, "")


def _resolve_csv_columns(raw_columns) -> tuple:
    """
    Case-insensitively resolve CSV header columns using priority rules.
    Returns (col_map, label_map) where col_map maps canonical name -> actual CSV header name.
    """
    lower_to_actual = {str(c).strip().lower(): c for c in raw_columns}
    col_map = {}
    for canonical, candidates in _CSV_COLUMN_PRIORITIES.items():
        for cand in candidates:
            if cand in lower_to_actual:
                col_map[canonical] = lower_to_actual[cand]
                break

    required_canonical = ("date", "ticker", "tx_type", "quantity", "price")
    missing_structural = [k for k in required_canonical if k not in col_map]
    if missing_structural:
        raise ValueError(
            f"CSV header is missing required column(s) for {missing_structural}. "
            f"Detected columns: {list(raw_columns)}"
        )

    date_col_lower = str(col_map["date"]).strip().lower()
    price_col_lower = str(col_map["price"]).strip().lower()
    label_map = {
        "date": "Trade Date" if "trade" in date_col_lower else str(col_map["date"]).strip().title(),
        "ticker": "Symbol" if "symbol" in str(col_map["ticker"]).strip().lower() else "Ticker",
        "tx_type": "Transaction Type",
        "quantity": "Quantity",
        "price": "Purchase Price" if "purchase" in price_col_lower else str(col_map["price"]).strip().title(),
    }
    return col_map, label_map


def is_valid_ticker(ticker: str) -> bool:
    """Validate security ticker against a strict allowlist (prevents HTML/JS/path injection)."""
    return bool(TICKER_REGEX.match(str(ticker or "").upper().strip()))


def sort_transactions_chronologically(df: pd.DataFrame, tie_breaker: str = "tx_id") -> pd.DataFrame:
    """
    Canonical chronological ordering shared across ledger normalization, replay, and analytics:
      Within the same calendar day:
        0. CASH_DEPOSIT
        1. DIVIDEND
        2. SELL (cross-ticker rotation out — no same-day BUY on same ticker)
        3. BUY  (same-day same-ticker intraday round-trip buy leg)
        4. SELL (same-day same-ticker intraday round-trip sell leg)
        5. BUY  (cross-ticker rotation in — no same-day SELL on same ticker)
        6. CASH_WITHDRAWAL
      Tie-broken deterministically by `tie_breaker` (default: 'tx_id').
    """
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else df

    work = df.copy()
    d_col = work["date"].astype(str)
    t_col = work["ticker"].astype(str).str.upper().str.strip()
    tt_col = work["tx_type"].astype(str).str.upper().str.strip()

    buy_mask = tt_col == "BUY"
    sell_mask = tt_col == "SELL"
    buy_pairs = set(zip(d_col[buy_mask], t_col[buy_mask]))
    sell_pairs = set(zip(d_col[sell_mask], t_col[sell_mask]))

    prios = []
    for d_val, t_val, tt_val in zip(d_col, t_col, tt_col):
        if tt_val == "CASH_DEPOSIT":
            prios.append(0)
        elif tt_val == "DIVIDEND":
            prios.append(1)
        elif tt_val == "SELL":
            prios.append(4 if (d_val, t_val) in buy_pairs else 2)
        elif tt_val == "BUY":
            prios.append(3 if (d_val, t_val) in sell_pairs else 5)
        elif tt_val == "CASH_WITHDRAWAL":
            prios.append(6)
        else:
            prios.append(9)

    work["_canon_date"] = d_col
    work["_canon_prio"] = prios
    sort_cols = ["_canon_date", "_canon_prio"]
    if tie_breaker and tie_breaker in work.columns:
        sort_cols.append(tie_breaker)
    work = work.sort_values(sort_cols, kind="mergesort").drop(columns=["_canon_date", "_canon_prio"]).reset_index(drop=True)
    return work


def _canonical_sort_events(events: list) -> list:
    """Apply canonical same-day ordering to import_csv combined event dicts."""
    if not events:
        return events
    buy_pairs = set()
    sell_pairs = set()
    for ev in events:
        it = ev["item"]
        tt = str(it.get("tx_type", "")).upper().strip()
        key = (str(it.get("date", "")), str(it.get("ticker", "")).upper().strip())
        if tt == "BUY":
            buy_pairs.add(key)
        elif tt == "SELL":
            sell_pairs.add(key)

    def _ev_key(ev):
        it = ev["item"]
        d_val = str(it.get("date", ""))
        t_val = str(it.get("ticker", "")).upper().strip()
        tt = str(it.get("tx_type", "")).upper().strip()
        if tt == "CASH_DEPOSIT":
            prio = 0
        elif tt == "DIVIDEND":
            prio = 1
        elif tt == "SELL":
            prio = 4 if (d_val, t_val) in buy_pairs else 2
        elif tt == "BUY":
            prio = 3 if (d_val, t_val) in sell_pairs else 5
        elif tt == "CASH_WITHDRAWAL":
            prio = 6
        else:
            prio = 9
        if ev.get("is_existing"):
            return (d_val, prio, 0, int(it.get("tx_id", 0)))
        return (d_val, prio, 1, int(it.get("line", 0)))

    return sorted(events, key=_ev_key)


def fallback_execution_price(tx_df: pd.DataFrame, ticker: str, as_of_str: str, open_lots=None) -> float:
    """
    Standardized unpriced-ticker fallback price rule shared across Ledger snapshot and Analytics:
    returns the latest executed BUY or SELL price on or before `as_of_str`, falling back to the
    most recent open lot's cost price if no matching tx_df row exists.
    """
    if tx_df is not None and not tx_df.empty:
        t_up = str(ticker).upper().strip()
        mask = (
            (tx_df["ticker"].astype(str).str.upper().str.strip() == t_up)
            & (tx_df["tx_type"].isin(["BUY", "SELL"]))
            & (tx_df["date"].astype(str) <= str(as_of_str))
            & (tx_df["price"].astype("float64") > 0.0)
        )
        sub = tx_df.loc[mask]
        if not sub.empty:
            sub = sort_transactions_chronologically(sub, tie_breaker="tx_id")
            return _scalar_float(sub["price"].iloc[-1], 0.0)
    if open_lots:
        return _scalar_float(open_lots[-1].price, 0.0)
    return 0.0


def is_sell_rounding_dust(sell_qty: float, held_qty: float) -> bool:
    """
    Return True when a SELL quantity exceeds the open FIFO balance by a negligible broker/split
    rounding artifact: either <= ROUNDING_TOLERANCE (1e-6) absolute, or BOTH <= 0.01 shares
    absolute AND <= 0.1% relative to the open balance.
    """
    if not (held_qty > QTY_EPSILON and sell_qty > held_qty):
        return False
    overshoot = float(sell_qty) - float(held_qty)
    if overshoot <= ROUNDING_TOLERANCE:
        return True
    return (overshoot <= SELL_DUST_ABS_TOLERANCE) and ((overshoot / float(held_qty)) <= SELL_DUST_REL_TOLERANCE)


def align_pre_split_transactions(
    tx_items: list,
    px_df: pd.DataFrame = None,
    allow_reverse: bool = True,
    split_events: dict | None = None,
) -> list:
    """
    Authoritative corporate-action split basis alignment.
    - Returns `tx_items` unchanged when no verified `split_events` ({ticker: [(date_str, ratio), ...]})
      are supplied (blind market-price ratio guessing remains disabled).
    - When `px_df` is None: scales all BUY/SELL rows strictly prior to each split date directly
      (backward-compatible explicit-override mode).
    - When `px_df` is supplied: partitions each ticker's chronological BUY/SELL history into FIFO
      lot cycles and compares trade prices against split-adjusted `px_df` (strictly `<= trade_date`,
      never `.bfill()`) vs `px_mkt * S` via symmetric log-distance. Only cycles unambiguously matching
      as-traded prices (`raw_votes > 0` and `adj_votes == 0`) are scaled (`Q *= S`, `P /= S`, fee
      untouched); already split-adjusted cycles (e.g., `SCHG`) are never double-adjusted.
    """
    if not tx_items or not split_events:
        return tx_items

    norm_events = {}
    for k, evs in split_events.items():
        t_up = str(k).upper().strip()
        clean = []
        for split_dt, ratio in (evs or ()):
            r_val = _scalar_float(ratio, 0.0)
            if r_val <= 0.0 or r_val == 1.0:
                continue
            if not allow_reverse and r_val < 1.0:
                continue
            clean.append((str(split_dt)[:10], float(r_val)))
        if clean:
            norm_events[t_up] = sorted(clean, key=lambda x: x[0])

    if not norm_events:
        return tx_items

    if px_df is None:
        for it in tx_items:
            if it.get("tx_type") not in ("BUY", "SELL"):
                continue
            t = str(it.get("ticker", "")).upper().strip()
            events = norm_events.get(t)
            if not events:
                continue
            it_date = str(it.get("date", ""))[:10]
            cum_ratio = 1.0
            for split_dt, r_val in events:
                if it_date < split_dt:
                    cum_ratio *= r_val
            if abs(cum_ratio - 1.0) > 1e-9:
                it["quantity"] = float(it["quantity"]) * cum_ratio
                it["price"] = float(it["price"]) / cum_ratio
        return tx_items

    if px_df.empty:
        return tx_items

    # Group chronological BUY/SELL items per ticker with verified split events
    by_ticker = {}
    for idx, it in enumerate(tx_items):
        if it.get("tx_type") not in ("BUY", "SELL"):
            continue
        t = str(it.get("ticker", "")).upper().strip()
        if t in norm_events and t in px_df.columns:
            by_ticker.setdefault(t, []).append((idx, it))

    for t, indexed_items in by_ticker.items():
        s = pd.to_numeric(px_df[t], errors="coerce").astype("float64")
        s = s[np.isfinite(s) & (s > 0.0)].sort_index()
        if s.empty:
            continue
        events = norm_events[t]

        # Canonical chronological order inside this ticker
        def _sort_key(pair):
            orig_i, item = pair
            d_val = str(item.get("date", ""))[:10]
            tt = str(item.get("tx_type", "")).upper().strip()
            prio = 0 if tt == "BUY" else 1
            tie = int(item.get("tx_id", item.get("line", orig_i))) if item.get("tx_id") not in (None, "") else orig_i
            return (d_val, prio, tie, orig_i)

        ordered = sorted(indexed_items, key=_sort_key)

        # Partition into FIFO lot cycles (closes whenever open balance returns to ~0)
        cycles = []
        cur_cycle = []
        held = 0.0
        for _, item in ordered:
            tt = str(item.get("tx_type", "")).upper().strip()
            q = _scalar_float(item.get("quantity"), 0.0)
            cur_cycle.append(item)
            if tt == "BUY":
                held += q
            elif tt == "SELL":
                actual_sell = held if is_sell_rounding_dust(q, held) else q
                held = max(0.0, held - actual_sell)
            if held <= QTY_EPSILON and cur_cycle:
                cycles.append(cur_cycle)
                cur_cycle = []
                held = 0.0
        if cur_cycle:
            cycles.append(cur_cycle)

        for cycle in cycles:
            raw_votes = 0
            adj_votes = 0
            factors = []
            for item in cycle:
                it_date = str(item.get("date", ""))[:10]
                cum_s = 1.0
                for split_dt, r_val in events:
                    if it_date < split_dt:
                        cum_s *= r_val
                factors.append(cum_s)
                if abs(cum_s - 1.0) <= 1e-9:
                    continue
                p_tx = _scalar_float(item.get("price"), 0.0)
                if not p_tx > 0.0:
                    continue
                ts = pd.Timestamp(it_date).normalize()
                prior = s.loc[:ts]
                if prior.empty:
                    continue
                p_mkt = float(prior.iloc[-1])
                if not p_mkt > 0.0:
                    continue
                d_adj = abs(math.log(p_tx / p_mkt))
                d_raw = abs(math.log(p_tx / (p_mkt * cum_s)))
                if d_raw <= SPLIT_ALIGNMENT_LOG_TOL and d_adj > SPLIT_ALIGNMENT_LOG_TOL and d_raw < d_adj:
                    raw_votes += 1
                elif d_adj <= SPLIT_ALIGNMENT_LOG_TOL and d_adj < d_raw:
                    adj_votes += 1

            if raw_votes > 0 and adj_votes == 0:
                for item, cum_s in zip(cycle, factors):
                    if abs(cum_s - 1.0) > 1e-9:
                        item["quantity"] = float(item["quantity"]) * cum_s
                        item["price"] = float(item["price"]) / cum_s

    return tx_items


def align_pre_split_dataframe(
    tx_df: pd.DataFrame,
    px_df: pd.DataFrame = None,
    allow_reverse: bool = True,
    split_events: dict | None = None,
) -> pd.DataFrame:
    """Safe DataFrame wrapper for `align_pre_split_transactions` (pass-through when no `split_events`)."""
    if tx_df is None or tx_df.empty or not split_events:
        return tx_df.copy() if isinstance(tx_df, pd.DataFrame) else tx_df
    df_out = tx_df.copy()
    records = df_out.to_dict(orient="records")
    align_pre_split_transactions(records, px_df=px_df, allow_reverse=allow_reverse, split_events=split_events)
    df_out["quantity"] = [float(r["quantity"]) for r in records]
    df_out["price"] = [float(r["price"]) for r in records]
    return df_out


# ─── Numerical Safety ─────────────────────────────────────────────────────────

def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Zero NaN/inf in every numeric column."""
    if df.empty:
        return df
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols):
        df[num_cols] = df[num_cols].fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return df


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Transaction:
    tx_id: int
    date: str
    ticker: str
    tx_type: str
    quantity: float
    price: float
    fee: float
    currency: str
    notes: str = ""

    @classmethod
    def build(cls, tx_id, date, ticker, tx_type, quantity, price=1.0, fee=0.0, currency="USD", notes=""):
        """Validate and normalize raw input. Raises ValueError on invalid fields."""
        tx_type = str(tx_type).upper().strip()
        if tx_type not in TX_TYPES:
            raise ValueError(f"Invalid tx_type '{tx_type}'. Expected one of {TX_TYPES}.")

        ticker = str(ticker or "").upper().strip()
        if tx_type in CASH_TX_TYPES:
            ticker = CASH_TICKER
            price = 1.0
        elif not ticker or ticker == CASH_TICKER:
            raise ValueError(f"{tx_type} requires a security ticker.")
        elif not is_valid_ticker(ticker):
            raise ValueError(f"Invalid ticker '{ticker}'. Must match {TICKER_REGEX.pattern}.")

        raw_ccy = str(currency or "").upper().strip()
        if raw_ccy in ("ILA", "AGOROT", "AG"):
            currency = "ILS"
            price = _scalar_float(price, float("nan")) / 100.0
        else:
            currency = raw_ccy
            if ticker.endswith(".TA") and currency in ("", "USD"):
                currency = "ILS"

        if currency not in CURRENCIES:
            raise ValueError(f"Invalid currency '{currency}'. Expected one of {CURRENCIES}.")

        try:
            ts = pd.Timestamp(str(date).strip())
        except Exception:
            raise ValueError(f"Invalid date '{date}'. Expected YYYY-MM-DD.")
        if ts.normalize() > pd.Timestamp.now().normalize():
            raise ValueError(f"Transaction date {ts.date()} is in the future.")

        if ticker.endswith(".TA") and currency != "ILS":
            raise ValueError(f"TASE security {ticker} must be recorded in ILS (got {currency}).")

        quantity, price, fee = (_scalar_float(quantity, float("nan")), _scalar_float(price, float("nan")),
                                _scalar_float(fee, float("nan")))
        if not quantity > 0.0:
            raise ValueError(f"quantity must be > 0 (got {quantity}).")
        if not price > 0.0:
            raise ValueError(f"price must be > 0 (got {price}).")
        if not fee >= 0.0:
            raise ValueError(f"fee must be >= 0 (got {fee}).")

        notes = "" if notes is None or (isinstance(notes, float) and math.isnan(notes)) else str(notes)
        return cls(int(tx_id), ts.strftime("%Y-%m-%d"), ticker, tx_type, quantity, price, fee, currency, notes)


@dataclass
class TaxLot:
    lot_id: int              # tx_id of the originating BUY
    ticker: str
    currency: str
    buy_date: str
    qty_original: float
    qty_open: float
    price: float             # native currency per share
    fee_total: float         # native currency, whole original lot
    fx_buy: float
    cpi_buy: float

    @property
    def fee_per_share(self) -> float:
        return self.fee_total / self.qty_original if self.qty_original > 0 else 0.0


@dataclass
class LedgerState:
    open_lots: dict = field(default_factory=dict)        # ticker -> deque[TaxLot]
    realized: list = field(default_factory=list)         # per consumed lot slice
    dividends: list = field(default_factory=list)
    cash: dict = field(default_factory=lambda: {c: 0.0 for c in CURRENCIES})
    available_cash: dict = field(default_factory=lambda: {c: 0.0 for c in CURRENCIES})
    total_invested_capital: dict = field(default_factory=lambda: {c: 0.0 for c in CURRENCIES})
    withdrawn_capital: dict = field(default_factory=lambda: {c: 0.0 for c in CURRENCIES})
    total_invested_capital_usd: float = 0.0
    total_invested_capital_ils: float = 0.0
    withdrawn_capital_usd: float = 0.0
    withdrawn_capital_ils: float = 0.0
    cumulative_dividend_withholding_ils: float = 0.0
    warnings: list = field(default_factory=list)


def sweep_available_cash(avail_cash: dict, cur: str, amount: float, fx: float) -> float:
    """
    Deduct `amount` (in currency `cur`) from `avail_cash[cur]` first, then sweep any
    remaining requirement from `avail_cash[other_cur]` converted at `fx` (USD_ILS).
    Returns the uncovered external capital shortfall in `cur` (>= 0.0).
    """
    if amount <= 0.0:
        return 0.0
    used_same = min(avail_cash.get(cur, 0.0), amount)
    avail_cash[cur] = max(0.0, avail_cash.get(cur, 0.0) - used_same)
    rem = max(0.0, amount - used_same)
    if rem > 1e-9 and fx > 0.0:
        other_cur = "ILS" if cur == "USD" else "USD"
        avail_other = avail_cash.get(other_cur, 0.0)
        if avail_other > 1e-9:
            if cur == "USD":
                needed_other = rem * fx
                used_other = min(avail_other, needed_other)
                avail_cash[other_cur] = max(0.0, avail_other - used_other)
                rem = max(0.0, rem - (used_other / fx))
            else:
                needed_other = rem / fx
                used_other = min(avail_other, needed_other)
                avail_cash[other_cur] = max(0.0, avail_other - used_other)
                rem = max(0.0, rem - (used_other * fx))
    return rem if rem > 1e-9 else 0.0


# ─── Israeli Lot Tax Math ─────────────────────────────────────────────────────

def compute_israeli_lot_tax(quantity, buy_price, buy_fee, sell_price, sell_fee, currency,
                            fx_buy, fx_sell, cpi_buy, cpi_sell) -> dict:
    """
    Israeli real capital-gain decomposition for one lot slice. Fees are the native-currency
    amounts already allocated to this slice. Returns ILS amounts.
    """
    q = _scalar_float(quantity)
    fx_b, fx_s = _scalar_float(fx_buy), _scalar_float(fx_sell)
    cpi_b, cpi_s = _scalar_float(cpi_buy), _scalar_float(cpi_sell)
    is_usd = str(currency).upper() == "USD"

    conv_buy = fx_b if is_usd else 1.0
    conv_sell = fx_s if is_usd else 1.0
    if is_usd and (fx_b <= 0.0 or fx_s <= 0.0):
        raise ValueError(f"Non-positive USD/ILS rate (buy={fx_b}, sell={fx_s}).")
    if not is_usd and (cpi_b <= 0.0 or cpi_s <= 0.0):
        raise ValueError(f"Non-positive CPI (buy={cpi_b}, sell={cpi_s}).")

    original_cost = (q * _scalar_float(buy_price) + _scalar_float(buy_fee)) * conv_buy
    proceeds = (q * _scalar_float(sell_price) - _scalar_float(sell_fee)) * conv_sell
    raw_ratio = (fx_s / fx_b) if is_usd else (cpi_s / cpi_b)

    if proceeds >= original_cost:
        # Section 88: negative inflationary amount never increases taxable gain above nominal ILS gain
        ratio = max(1.0, raw_ratio)
        adjusted_cost = original_cost * ratio
        if proceeds >= adjusted_cost:
            real_gain, inflationary_gain, real_loss = proceeds - adjusted_cost, adjusted_cost - original_cost, 0.0
        else:
            real_gain, inflationary_gain, real_loss = 0.0, proceeds - original_cost, 0.0
    else:
        # Mozes (ע"א 3555/15) / Section 92(a): FX depreciation / CPI deflation is non-deductible on losses
        ratio = min(1.0, raw_ratio)
        adjusted_cost = original_cost * ratio
        real_gain, inflationary_gain = 0.0, 0.0
        real_loss = min(0.0, proceeds - adjusted_cost)

    return {
        "original_cost_ils": _scalar_float(original_cost),
        "proceeds_ils": _scalar_float(proceeds),
        "nominal_gain_ils": _scalar_float(proceeds - original_cost),
        "inflationary_ratio": _scalar_float(ratio, 1.0),
        "adjusted_cost_ils": _scalar_float(adjusted_cost),
        "real_gain_ils": _scalar_float(real_gain),
        "inflationary_gain_ils": _scalar_float(inflationary_gain),
        "real_loss_ils": _scalar_float(real_loss),
        "tax_ils": _scalar_float(CAPITAL_GAINS_TAX_RATE * real_gain),
    }


# ─── Ledger ───────────────────────────────────────────────────────────────────

def _default_macro_provider(start_date, end_date) -> pd.DataFrame:
    from price_resolver import resolve_macro_series
    return resolve_macro_series(start_date, end_date)


class PortfolioLedger:
    """
    Persistent transaction ledger with FIFO tax lots and Israeli capital-gains tax reporting.

    Parameters:
      path: Parquet file for transaction persistence (atomic tmp + os.replace writes).
      macro_provider: callable(start, end) -> DataFrame[USD_ILS, IL_CPI] on a daily DatetimeIndex.
      carry_forward_losses: carry unused real capital losses into later tax years (Israeli law: yes).
      offset_dividends: offset leftover current-year capital losses against dividend income.
    """

    def __init__(self, path: str = DEFAULT_LEDGER_PATH, macro_provider=None,
                 carry_forward_losses: bool = True, offset_dividends: bool = False,
                 price_provider=None):
        self.path = path
        self.macro_provider = macro_provider or _default_macro_provider
        self.price_provider = price_provider
        self.carry_forward_losses = bool(carry_forward_losses)
        self.offset_dividends = bool(offset_dividends)
        self._lock = threading.RLock()
        self._mutation_version = 0
        self._tx = self._load()
        self._state = None
        self._macro = None
        self._snapshot_cache = OrderedDict()

    # ── Persistence ──────────────────────────────────────────────────────────

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame({
            "tx_id": pd.Series(dtype="int64"), "date": pd.Series(dtype="object"),
            "ticker": pd.Series(dtype="object"), "tx_type": pd.Series(dtype="object"),
            "quantity": pd.Series(dtype="float64"), "price": pd.Series(dtype="float64"),
            "fee": pd.Series(dtype="float64"), "currency": pd.Series(dtype="object"),
            "notes": pd.Series(dtype="object"),
        })

    @staticmethod
    def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
        df = df[LEDGER_COLUMNS].copy()
        df["tx_id"] = df["tx_id"].astype("int64")
        for c in ("quantity", "price", "fee"):
            df[c] = df[c].astype("float64")
        for c in ("date", "ticker", "tx_type", "currency", "notes"):
            df[c] = df[c].fillna("").astype(str)
        # Ensure TASE (.TA) currency tag is ILS without altering persisted price magnitudes
        mask_ta = df["ticker"].str.upper().str.strip().str.endswith(".TA")
        if mask_ta.any():
            df.loc[mask_ta, "currency"] = "ILS"
        return sort_transactions_chronologically(df, tie_breaker="tx_id")

    def _load(self) -> pd.DataFrame:
        if not os.path.exists(self.path):
            return self._empty_frame()
        df = pd.read_parquet(self.path, engine="pyarrow")
        missing = set(LEDGER_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Ledger file {self.path} is missing columns {sorted(missing)}.")
        return self._normalize_frame(df)

    def _persist(self) -> None:
        parent_dir = os.path.dirname(os.path.abspath(self.path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = f"{self.path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            self._tx.to_parquet(tmp_path, engine="pyarrow", compression="snappy", index=False)
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise

    def _commit(self, candidate: pd.DataFrame) -> None:
        """Validate a candidate ledger by full FIFO replay; persist only if replay succeeds."""
        with self._lock:
            candidate = self._normalize_frame(candidate)
            previous = (self._tx, self._state, self._macro)
            self._tx, self._state, self._macro = candidate, None, None
            self._snapshot_cache.clear()
            try:
                self.rebuild()
            except Exception:
                self._tx, self._state, self._macro = previous
                raise
            self._mutation_version += 1
            self._persist()

    # ── Mutations ────────────────────────────────────────────────────────────

    def _next_tx_id(self) -> int:
        return int(self._tx["tx_id"].max()) + 1 if not self._tx.empty else 1

    def add_transaction(self, date, ticker, tx_type, quantity, price=1.0, fee=0.0, currency="USD", notes="") -> int:
        """Validate, FIFO-check (e.g. no overselling), persist. Returns the new tx_id."""
        with self._lock:
            tx = Transaction.build(self._next_tx_id(), date, ticker, tx_type, quantity, price, fee, currency, notes)
            self._commit(pd.concat([self._tx, pd.DataFrame([asdict(tx)])], ignore_index=True))
            return tx.tx_id

    def remove_transaction(self, tx_id: int) -> None:
        with self._lock:
            if int(tx_id) not in set(self._tx["tx_id"]):
                raise KeyError(f"tx_id {tx_id} not found.")
            self._commit(self._tx[self._tx["tx_id"] != int(tx_id)])

    def delete_transaction(self, tx_id: int) -> bool:
        """Safe transaction deletion returning True on success, False if tx_id not found."""
        with self._lock:
            if int(tx_id) not in set(self._tx["tx_id"]):
                return False
            self.remove_transaction(tx_id)
            return True

    def clear(self) -> None:
        """Clear all transactions from the ledger and persist empty state."""
        with self._lock:
            self._commit(self._empty_frame())

    def import_csv(
        self,
        csv_source,
        replace: bool = False,
        merge: bool = False,
        return_report: bool = False,
        allow_file_path: bool = False,
    ):
        """
        Fault-tolerant, schema-adaptive CSV transaction importer supporting both internal AlphaQuant CSVs
        and third-party brokerage exports (e.g., Yahoo Finance `portfolio.csv`).

        Security: raw string inputs are ALWAYS parsed via `io.StringIO` unless `allow_file_path=True`
        or an explicit `os.PathLike` object is supplied.
        """
        with self._lock:
            return self._import_csv_locked(
                csv_source,
                replace=replace,
                merge=merge,
                return_report=return_report,
                allow_file_path=allow_file_path,
            )

    def _normalize_implicit_tase_agorot_candidates(self, candidates: list, base: pd.DataFrame) -> list:
        """
        Detect and normalize Agorot-denominated BUY/SELL prices (1 ILS = 100 Agorot) for `.TA`
        CSV candidates that omit an explicit Currency column (or leave it blank).
        Strictly offline: uses only `self.price_provider` (if injected), local Tier-2/Tier-1 cache
        via `resolve_prices(..., allow_partial=True, local_only=True)`, existing ledger prices,
        or deterministic offline magnitude/cohort heuristics. Never scales commissions (`fee`).
        """
        eligible = [
            c for c in candidates
            if str(c.get("ticker", "")).endswith(".TA")
            and c.get("tx_type") in ("BUY", "SELL")
            and not c.get("has_explicit_currency", False)
            and not c.get("is_zero_price_buy", False)
            and _scalar_float(c.get("price"), 0.0) > 0.0
        ]
        if not eligible:
            return []

        ta_tickers = sorted({str(c["ticker"]) for c in eligible})
        min_dt = pd.Timestamp(min(str(c["date"]) for c in eligible)).normalize()
        max_dt = max(
            pd.Timestamp(max(str(c["date"]) for c in eligible)).normalize(),
            pd.Timestamp.now().normalize(),
        )

        px_df = None
        try:
            if self.price_provider is not None:
                px_df, _ = self.price_provider(ta_tickers, min_dt, max_dt)
            else:
                from price_resolver import resolve_prices
                px_df, _ = resolve_prices(ta_tickers, min_dt, max_dt, allow_partial=True, local_only=True)
        except Exception:
            px_df = None

        # Precompute positive finite series per ticker from local price data
        pos_px_series = {}
        if px_df is not None and not px_df.empty:
            for t in ta_tickers:
                if t in px_df.columns:
                    s = pd.to_numeric(px_df[t], errors="coerce").astype("float64")
                    s = s[np.isfinite(s) & (s > 0.0)]
                    if not s.empty:
                        pos_px_series[t] = s.sort_index()

        # Secondary local anchor: median positive BUY/SELL price already stored in the ledger
        ledger_medians = {}
        if base is not None and not base.empty:
            b_ta = base[
                base["ticker"].astype(str).str.upper().str.strip().str.endswith(".TA")
                & base["tx_type"].isin(["BUY", "SELL"])
            ]
            if not b_ta.empty:
                for t_val, grp in b_ta.groupby(b_ta["ticker"].astype(str).str.upper().str.strip()):
                    vals = pd.to_numeric(grp["price"], errors="coerce").astype("float64")
                    vals = vals[np.isfinite(vals) & (vals > 0.0)]
                    if not vals.empty:
                        ledger_medians[t_val] = float(vals.median())

        def _get_local_ref(ticker: str, date_str: str):
            s = pos_px_series.get(ticker)
            if s is not None and not s.empty:
                ts = pd.Timestamp(date_str).normalize()
                prior = s.loc[:ts]
                if not prior.empty:
                    return float(prior.iloc[-1]), "local_cache"
                return float(s.median()), "local_cache"
            if ticker in ledger_medians:
                return ledger_medians[ticker], "ledger_anchor"
            return None, None

        def _apply_scale(cand: dict, method: str) -> dict:
            orig_px = float(cand["price"])
            norm_px = orig_px / 100.0
            cand["price"] = norm_px
            return {
                "line": int(cand.get("line", 0)),
                "symbol": str(cand["ticker"]),
                "date": str(cand["date"]),
                "original_price": orig_px,
                "normalized_price": norm_px,
                "method": method,
            }

        groups = {}
        for c in eligible:
            groups.setdefault(str(c["ticker"]), []).append(c)

        normalizations = []
        csv_cohort_is_agorot = False
        unanchored_groups = {}

        # Pass 1: Anchored ratio checks & high-magnitude unanchored threshold
        for ticker, grp in groups.items():
            has_anchor = any(_get_local_ref(ticker, str(c["date"]))[0] is not None for c in grp)
            if has_anchor:
                for c in grp:
                    ref_px, ref_src = _get_local_ref(ticker, str(c["date"]))
                    if ref_px is not None and ref_px > 0.0:
                        ratio = float(c["price"]) / ref_px
                        if TASE_AGOROT_RATIO_MIN <= ratio <= TASE_AGOROT_RATIO_MAX:
                            normalizations.append(_apply_scale(c, ref_src))
                            csv_cohort_is_agorot = True
            else:
                med_px = float(np.median([float(c["price"]) for c in grp]))
                if med_px > TASE_AGOROT_UNANCHORED_MEDIAN_THRESHOLD:
                    for c in grp:
                        normalizations.append(_apply_scale(c, "threshold"))
                    csv_cohort_is_agorot = True
                else:
                    unanchored_groups[ticker] = (grp, med_px)

        # Pass 2: CSV cohort propagation to unanchored .TA tickers in the same Agorot batch
        if csv_cohort_is_agorot:
            for ticker, (grp, med_px) in unanchored_groups.items():
                if med_px >= TASE_AGOROT_COHORT_MIN_PRICE:
                    for c in grp:
                        normalizations.append(_apply_scale(c, "csv_cohort"))

        normalizations.sort(key=lambda x: x["line"])
        return normalizations

    def _import_csv_locked(
        self,
        csv_source,
        replace: bool = False,
        merge: bool = False,
        return_report: bool = False,
        allow_file_path: bool = False,
    ):
        if isinstance(csv_source, os.PathLike):
            src = csv_source
        elif isinstance(csv_source, str):
            if allow_file_path and ("\n" not in csv_source and "\r" not in csv_source):
                src = csv_source
            else:
                src = io.StringIO(csv_source)
        else:
            src = csv_source

        raw = pd.read_csv(src, dtype=str, keep_default_na=False)
        col_map, label_map = _resolve_csv_columns(raw.columns)

        should_replace = replace and not merge
        keep_ids = should_replace and ("tx_id" in col_map)

        total_rows = 0
        candidates = []
        skipped_rows = []
        today_norm = pd.Timestamp.now().normalize()

        for idx, r in enumerate(raw.to_dict(orient="records")):
            line_num = idx + 2  # 1-based line number (header is line 1)
            if all(_is_blank_csv_val(v) for v in r.values()):
                continue
            total_rows += 1

            raw_date = r.get(col_map["date"], "")
            raw_ticker = r.get(col_map["ticker"], "")
            raw_tx_type = r.get(col_map["tx_type"], "")
            raw_qty = r.get(col_map["quantity"], "")
            raw_price = r.get(col_map["price"], "")
            raw_fee = r.get(col_map["fee"], "") if "fee" in col_map else ""
            raw_ccy = r.get(col_map["currency"], "") if "currency" in col_map else ""
            raw_notes = r.get(col_map["notes"], "") if "notes" in col_map else ""
            raw_tx_id = r.get(col_map["tx_id"], "") if "tx_id" in col_map else ""

            tx_type_norm = _normalize_tx_type(raw_tx_type)
            symbol_str = "" if _is_blank_csv_val(raw_ticker) else str(raw_ticker).strip().upper()
            if tx_type_norm in CASH_TX_TYPES and not symbol_str:
                symbol_str = CASH_TICKER

            missing_fields = []

            # 1. Validate Date
            date_str = _parse_flexible_date(raw_date)
            if not date_str:
                missing_fields.append(label_map["date"])
            elif pd.Timestamp(date_str).normalize() > today_norm:
                missing_fields.append(f"{label_map['date']} (future: {date_str})")

            # 2. Validate Transaction Type
            if not tx_type_norm:
                if _is_blank_csv_val(raw_tx_type):
                    missing_fields.append(label_map["tx_type"])
                else:
                    missing_fields.append(f"{label_map['tx_type']} ('{str(raw_tx_type).strip()}')")

            # 3. Validate Ticker / Symbol
            if tx_type_norm not in CASH_TX_TYPES:
                if not symbol_str or symbol_str == CASH_TICKER:
                    missing_fields.append(label_map["ticker"])
                elif not is_valid_ticker(symbol_str):
                    missing_fields.append(f"{label_map['ticker']} ('{symbol_str}')")

            # 4. Validate Quantity
            qty_val = float("nan")
            if _is_blank_csv_val(raw_qty):
                missing_fields.append(label_map["quantity"])
            else:
                qty_val = _scalar_float(raw_qty, float("nan"))
                if math.isnan(qty_val) or qty_val <= 0.0:
                    missing_fields.append(f"{label_map['quantity']} ({str(raw_qty).strip()})")

            # 5. Validate Price (allow zero/blank price on valid BUY candidate for Pass A split-row check)
            price_val = 1.0
            is_zero_price_buy = False
            zero_price_missing_fields = []
            zero_price_reason = ""
            if tx_type_norm not in CASH_TX_TYPES:
                if _is_blank_csv_val(raw_price):
                    if tx_type_norm == "BUY" and not missing_fields:
                        is_zero_price_buy = True
                        price_val = 0.0
                        zero_price_missing_fields = [label_map["price"]]
                        zero_price_reason = f"Missing {label_map['price']}"
                    else:
                        missing_fields.append(label_map["price"])
                else:
                    price_val = _scalar_float(raw_price, float("nan"))
                    if math.isnan(price_val) or price_val <= 0.0:
                        if tx_type_norm == "BUY" and not missing_fields and not math.isnan(price_val) and price_val == 0.0:
                            is_zero_price_buy = True
                            price_val = 0.0
                            mf_str = f"{label_map['price']} ({str(raw_price).strip()})"
                            zero_price_missing_fields = [mf_str]
                            zero_price_reason = f"Missing/Invalid {mf_str}"
                        else:
                            missing_fields.append(f"{label_map['price']} ({str(raw_price).strip()})")

            # 6. Validate Fee (reject negative fees instead of clamping)
            fee_val = 0.0
            if not _is_blank_csv_val(raw_fee):
                parsed_fee = _scalar_float(raw_fee, float("nan"))
                if math.isnan(parsed_fee) or parsed_fee < 0.0:
                    missing_fields.append(f"Fee ({str(raw_fee).strip()})")
                else:
                    fee_val = float(parsed_fee)

            if missing_fields:
                is_watchlist_row = (
                    _is_blank_csv_val(raw_date)
                    and _is_blank_csv_val(raw_qty)
                    and _is_blank_csv_val(raw_price)
                )
                if is_watchlist_row:
                    reason = f"Ignored Watchlist Row (Missing {', '.join(missing_fields)})"
                else:
                    has_invalid_val = any("(" in mf for mf in missing_fields)
                    prefix = "Missing/Invalid" if (len(missing_fields) == 1 and has_invalid_val) else "Missing"
                    reason = f"{prefix} {', '.join(missing_fields)}"
                skipped_rows.append({
                    "line": int(line_num),
                    "symbol": symbol_str or "UNKNOWN",
                    "missing_fields": list(missing_fields),
                    "reason": reason,
                })
                continue

            has_explicit_currency = not _is_blank_csv_val(raw_ccy)
            raw_ccy_upper = str(raw_ccy).strip().upper() if has_explicit_currency else ""
            if raw_ccy_upper in ("ILA", "AGOROT", "AG"):
                ccy_val = "ILS"
                price_val = float(price_val) / 100.0
            elif not has_explicit_currency:
                ccy_val = "ILS" if symbol_str.endswith(".TA") else "USD"
            else:
                ccy_val = raw_ccy_upper
                if ccy_val not in CURRENCIES:
                    ccy_val = "ILS" if symbol_str.endswith(".TA") else "USD"
            if symbol_str.endswith(".TA"):
                ccy_val = "ILS"

            notes_val = "" if _is_blank_csv_val(raw_notes) else str(raw_notes).strip()

            candidates.append({
                "line": int(line_num),
                "date": date_str,
                "ticker": CASH_TICKER if tx_type_norm in CASH_TX_TYPES else symbol_str,
                "tx_type": tx_type_norm,
                "quantity": float(qty_val),
                "price": float(price_val),
                "fee": float(fee_val),
                "currency": ccy_val,
                "has_explicit_currency": has_explicit_currency,
                "notes": notes_val,
                "raw_tx_id": raw_tx_id,
                "is_zero_price_buy": is_zero_price_buy,
                "is_split_sublot": False,
                "zero_price_missing_fields": zero_price_missing_fields,
                "zero_price_reason": zero_price_reason,
            })

        base = self._empty_frame() if should_replace else self._tx.copy()
        raw_agorot_normalizations = self._normalize_implicit_tase_agorot_candidates(candidates, base)

        # Combine existing base rows + candidate rows under canonical chronological ordering
        combined_events = []
        if not base.empty:
            for b_row in base.to_dict(orient="records"):
                combined_events.append({
                    "is_existing": True,
                    "item": b_row,
                })
        for cand in candidates:
            combined_events.append({
                "is_existing": False,
                "item": cand,
            })
        combined_events = _canonical_sort_events(combined_events)

        # Pass A: Zero-Price Split Row Folding (e.g. Yahoo Finance `XLK` BUY 12 @ 0.0 on split date).
        # Partially consumed lots are split into (consumed sub-lot at original price/prorated fee)
        # followed immediately by (open sub-lot scaled by split_ratio with strictly higher tx_id),
        # so pre-split realized sales and fees are never retroactively mutated.
        open_lots_pass_a = {}  # ticker -> list of {"event": dict, "item": dict, "qty_open": float}
        post_fold_events = []
        folded_split_count = 0

        for ev in combined_events:
            it = ev["item"]
            t = str(it["ticker"])
            tt = str(it["tx_type"])
            q = float(it["quantity"])

            if not ev["is_existing"] and it.get("is_zero_price_buy", False):
                lots_for_t = open_lots_pass_a.get(t, [])
                held = sum(l["qty_open"] for l in lots_for_t)
                if held > QTY_EPSILON and q > 0.0:
                    split_ratio = (held + q) / held
                    for l_entry in lots_for_t:
                        lot_item = l_entry["item"]
                        orig_lot_q = float(lot_item["quantity"])
                        open_lot_q = float(l_entry["qty_open"])
                        orig_price = float(lot_item["price"])
                        orig_fee = float(lot_item["fee"])
                        if abs(open_lot_q - orig_lot_q) <= QTY_EPSILON:
                            lot_item["quantity"] = orig_lot_q * split_ratio
                            lot_item["price"] = orig_price / split_ratio
                            l_entry["qty_open"] = open_lot_q * split_ratio
                        else:
                            sold_q = max(0.0, orig_lot_q - open_lot_q)
                            consumed_fee = orig_fee * (sold_q / orig_lot_q) if orig_lot_q > 0.0 else 0.0
                            open_fee = orig_fee - consumed_fee

                            # Preserve consumed sub-lot basis/fee untouched in place
                            lot_item["quantity"] = sold_q
                            lot_item["price"] = orig_price
                            lot_item["fee"] = consumed_fee

                            # Create post-split open sub-lot inserted immediately after consumed sub-lot
                            open_sub_item = dict(lot_item)
                            open_sub_item["quantity"] = open_lot_q * split_ratio
                            open_sub_item["price"] = orig_price / split_ratio
                            open_sub_item["fee"] = open_fee
                            open_sub_item["raw_tx_id"] = ""
                            open_sub_item["is_zero_price_buy"] = False
                            open_sub_item["is_split_sublot"] = True
                            open_sub_item["line"] = int(it.get("line", lot_item.get("line", 0)))
                            open_sub_ev = {"is_existing": False, "item": open_sub_item}

                            insert_idx = None
                            for pos_idx, p_ev in enumerate(post_fold_events):
                                if p_ev is l_entry["event"]:
                                    insert_idx = pos_idx + 1
                                    break
                            if insert_idx is not None:
                                post_fold_events.insert(insert_idx, open_sub_ev)
                            else:
                                post_fold_events.append(open_sub_ev)

                            l_entry["event"] = open_sub_ev
                            l_entry["item"] = open_sub_item
                            l_entry["qty_open"] = open_lot_q * split_ratio
                    folded_split_count += 1
                    continue
                else:
                    skipped_rows.append({
                        "line": int(it["line"]),
                        "symbol": t,
                        "missing_fields": list(it.get("zero_price_missing_fields") or [f"{label_map['price']} (0.0)"]),
                        "reason": str(it.get("zero_price_reason") or f"Missing/Invalid {label_map['price']} (0.0)"),
                    })
                    continue

            if tt == "BUY":
                open_lots_pass_a.setdefault(t, []).append({"event": ev, "item": it, "qty_open": q})
            elif tt == "SELL":
                lots_for_t = open_lots_pass_a.get(t, [])
                rem = q
                while rem > QTY_EPSILON and lots_for_t:
                    head = lots_for_t[0]
                    take = min(head["qty_open"], rem)
                    head["qty_open"] -= take
                    rem -= take
                    if head["qty_open"] <= QTY_EPSILON:
                        lots_for_t.pop(0)
            post_fold_events.append(ev)

        # Authoritative offline split alignment AFTER Pass A zero-price split folding so
        # already-folded lots (e.g. `XLK`) match split-adjusted market prices and are never double-scaled.
        try:
            from price_resolver import get_cached_splits, resolve_prices as _resolve_px_local
            post_sec_items = [
                ev["item"] for ev in post_fold_events
                if not ev["is_existing"] and ev["item"].get("tx_type") in ("BUY", "SELL")
            ]
            post_sec_tickers = sorted({str(it["ticker"]).upper().strip() for it in post_sec_items})
            if post_sec_tickers:
                cached_splits = get_cached_splits(post_sec_tickers)
                if cached_splits:
                    sp_tickers = sorted(cached_splits.keys())
                    sp_items = [it for it in post_sec_items if str(it["ticker"]).upper().strip() in cached_splits]
                    sp_min = pd.Timestamp(min(str(it["date"]) for it in sp_items)).normalize()
                    sp_max = max(
                        pd.Timestamp(max(str(it["date"]) for it in sp_items)).normalize(),
                        pd.Timestamp.now().normalize(),
                    )
                    if self.price_provider is not None:
                        sp_px_df, _ = self.price_provider(sp_tickers, sp_min, sp_max)
                    else:
                        sp_px_df, _ = _resolve_px_local(sp_tickers, sp_min, sp_max, allow_partial=True, local_only=True)
                    if sp_px_df is not None and not sp_px_df.empty:
                        align_pre_split_transactions(sp_items, px_df=sp_px_df, split_events=cached_splits)
        except Exception:
            pass

        # Pass C: Pre-validate FIFO open lot quantities across base + candidates (relative + absolute dust clamp).
        open_shares = {}
        accepted_candidates = []
        updated_existing = []
        dust_warnings = []
        for ev in post_fold_events:
            it = ev["item"]
            t = str(it["ticker"])
            tt = str(it["tx_type"])
            q = float(it["quantity"])
            if tt == "BUY":
                open_shares[t] = open_shares.get(t, 0.0) + q
                if ev["is_existing"]:
                    updated_existing.append(it)
                else:
                    accepted_candidates.append(it)
            elif tt == "SELL":
                held = open_shares.get(t, 0.0)
                if is_sell_rounding_dust(q, held):
                    overshoot = q - held
                    it["quantity"] = held
                    open_shares[t] = 0.0
                    if overshoot > ROUNDING_TOLERANCE:
                        line_label = f"Line {int(it.get('line', 0))} " if not ev["is_existing"] else ""
                        dust_warnings.append(
                            f"{line_label}({t}): Clamped SELL quantity {q:.6g} -> {held:.6g} "
                            f"(rounding dust {overshoot:.6g} sh, {overshoot / held * 100.0:.4f}%)"
                        )
                    if ev["is_existing"]:
                        updated_existing.append(it)
                    else:
                        accepted_candidates.append(it)
                elif q <= held + QTY_EPSILON:
                    open_shares[t] = max(0.0, held - q)
                    if ev["is_existing"]:
                        updated_existing.append(it)
                    else:
                        accepted_candidates.append(it)
                else:
                    if not ev["is_existing"]:
                        skipped_rows.append({
                            "line": int(it.get("line", 0)),
                            "symbol": t,
                            "missing_fields": ["Insufficient Open Shares"],
                            "reason": f"Oversell: attempted to sell {q:g} shares on {it['date']} but only {held:g} available",
                        })
                    else:
                        warn_msg = (
                            f"Existing tx_id {it.get('tx_id')} ({t} SELL {q:g} on {it['date']}) "
                            f"exceeds available {held:g} shares; skipped to prevent batch rollback."
                        )
                        warnings.warn(warn_msg)
                        skipped_rows.append({
                            "line": 0,
                            "symbol": t,
                            "missing_fields": ["Insufficient Open Shares"],
                            "reason": warn_msg,
                        })
            else:
                if ev["is_existing"]:
                    updated_existing.append(it)
                else:
                    accepted_candidates.append(it)

        base = pd.DataFrame(updated_existing, columns=LEDGER_COLUMNS) if updated_existing else self._empty_frame()

        # Assign strictly unique tx_ids so split sub-lots always preserve consumed.tx_id < open.tx_id
        used_ids = set(int(r["tx_id"]) for r in updated_existing)
        if keep_ids:
            for c in accepted_candidates:
                if not _is_blank_csv_val(c.get("raw_tx_id", "")):
                    rid = int(float(c["raw_tx_id"]))
                    if rid in used_ids:
                        raise ValueError("CSV contains duplicate tx_id values.")
                    used_ids.add(rid)

        next_fresh_id = (max(used_ids) + 1) if used_ids else 1
        rows = []
        imported_user_rows = 0
        for c in accepted_candidates:
            if keep_ids and not _is_blank_csv_val(c.get("raw_tx_id", "")):
                tx_id = int(float(c["raw_tx_id"]))
            else:
                tx_id = next_fresh_id
                used_ids.add(tx_id)
                next_fresh_id += 1
            rows.append(asdict(Transaction.build(
                tx_id, c["date"], c["ticker"], c["tx_type"], c["quantity"],
                c["price"], c["fee"], c["currency"], c["notes"]
            )))
            if not c.get("is_split_sublot", False):
                imported_user_rows += 1

        new_df = pd.DataFrame(rows, columns=LEDGER_COLUMNS) if rows else self._empty_frame()
        if should_replace or not new_df.empty or folded_split_count > 0:
            self._commit(pd.concat([base, new_df], ignore_index=True))

        skipped_rows.sort(key=lambda x: x["line"])
        accepted_lines = {int(c.get("line", 0)) for c in accepted_candidates}
        normalized_agorot_rows = [n for n in raw_agorot_normalizations if n["line"] in accepted_lines]
        import_warnings = [
            (
                f"Line {n['line']} ({n['symbol']}): Auto-normalized implicit Agorot price "
                f"{n['original_price']:g} -> {n['normalized_price']:g} ILS ({n['method']})"
            )
            for n in normalized_agorot_rows
        ] + dust_warnings
        for w_msg in import_warnings:
            warnings.warn(w_msg)
        if return_report:
            return {
                "status": "success" if len(skipped_rows) == 0 else "partial",
                "imported_count": imported_user_rows,
                "total_rows": total_rows,
                "skipped_count": len(skipped_rows),
                "skipped_rows": skipped_rows,
                "warnings": import_warnings,
                "normalized_agorot_rows": normalized_agorot_rows,
            }
        return imported_user_rows

    def export_csv(self, csv_path: str = None) -> str:
        """
        Deterministic CSV export: fixed column order, sorted canonically, '\\n' line endings.
        If csv_path is provided, writes to disk; otherwise returns CSV string.
        """
        with self._lock:
            if csv_path:
                self._tx.to_csv(csv_path, index=False, columns=LEDGER_COLUMNS, lineterminator="\n", float_format="%.10g")
                return ""
            return self._tx.to_csv(index=False, columns=LEDGER_COLUMNS, lineterminator="\n", float_format="%.10g")

    def transactions(self) -> pd.DataFrame:
        with self._lock:
            return self._tx.copy()

    # ── Macro Lookup ─────────────────────────────────────────────────────────

    def _ensure_macro(self, extra_date=None) -> None:
        with self._lock:
            dates = list(self._tx["date"]) + ([extra_date] if extra_date is not None else [])
            if not dates:
                return
            start = pd.Timestamp(min(dates)).normalize()
            end = pd.Timestamp(max(dates)).normalize()
            if self._macro is not None and self._macro.index.min() <= start and self._macro.index.max() >= end:
                return
            macro = self.macro_provider(start, end)
            if macro is None or macro.empty or not {"USD_ILS", "IL_CPI"}.issubset(macro.columns):
                raise RuntimeError("macro_provider returned no USD_ILS / IL_CPI data.")
            self._macro = macro[["USD_ILS", "IL_CPI"]].astype("float64").sort_index()

    def _macro_on(self, date) -> tuple:
        ts = pd.Timestamp(date).normalize()
        row = self._macro.loc[:ts].tail(1)
        if row.empty:
            raise RuntimeError(f"No USD_ILS / IL_CPI value known on or before {ts.date()}.")
        fx, cpi = _scalar_float(row["USD_ILS"]), _scalar_float(row["IL_CPI"])
        if fx <= 0.0 or cpi <= 0.0:
            raise RuntimeError(f"Invalid macro values on {ts.date()}: USD_ILS={fx}, IL_CPI={cpi}.")
        return fx, cpi

    # ── FIFO Replay ──────────────────────────────────────────────────────────

    def rebuild(self) -> LedgerState:
        """Replay all transactions canonically and rebuild FIFO lots, realized PnL, cash, and historical-FX buckets."""
        with self._lock:
            self._state = self._replay(self._tx)
            return self._state

    def _state_as_of(self, as_of_ts: pd.Timestamp) -> LedgerState:
        """Ledger state including only transactions dated <= as_of (full cached state if nothing is excluded)."""
        with self._lock:
            as_of_str = pd.Timestamp(as_of_ts).strftime("%Y-%m-%d")
            if self._tx.empty or self._tx["date"].max() <= as_of_str:
                return self._get_state()
            return self._replay(self._tx[self._tx["date"] <= as_of_str])

    def _replay(self, tx_frame: pd.DataFrame) -> LedgerState:
        """FIFO replay of `tx_frame` sorted canonically. Does not mutate cached state."""
        state = LedgerState()
        self._ensure_macro()
        if tx_frame is None or tx_frame.empty:
            return state

        ordered_tx = sort_transactions_chronologically(tx_frame, tie_breaker="tx_id")

        def _record_invested(cur: str, amt: float, fx_val: float) -> None:
            if amt <= 0.0:
                return
            state.total_invested_capital[cur] += amt
            if cur == "USD":
                state.total_invested_capital_usd += amt
                state.total_invested_capital_ils += amt * fx_val
            else:
                state.total_invested_capital_ils += amt
                state.total_invested_capital_usd += amt / fx_val

        def _record_withdrawn(cur: str, amt: float, fx_val: float) -> None:
            if amt <= 0.0:
                return
            state.withdrawn_capital[cur] += amt
            if cur == "USD":
                state.withdrawn_capital_usd += amt
                state.withdrawn_capital_ils += amt * fx_val
            else:
                state.withdrawn_capital_ils += amt
                state.withdrawn_capital_usd += amt / fx_val

        for r in ordered_tx.itertuples(index=False):
            fx, cpi = self._macro_on(r.date)
            q, p, fee, cur = float(r.quantity), float(r.price), float(r.fee), r.currency

            if r.tx_type == "CASH_DEPOSIT":
                net_dep = max(0.0, q - fee)
                state.available_cash[cur] += net_dep
                _record_invested(cur, q, fx)
            elif r.tx_type == "CASH_WITHDRAWAL":
                debit = q + fee
                shortfall = sweep_available_cash(state.available_cash, cur, debit, fx)
                swept = max(0.0, debit - shortfall)
                actual_wdr = max(0.0, swept - fee)
                if shortfall > 1e-6:
                    state.warnings.append(
                        f"{r.date} tx {r.tx_id}: CASH_WITHDRAWAL {q:g} {cur} (fee {fee:g}) exceeded available cash "
                        f"by {shortfall:.2f} {cur}; capped withdrawn_capital to {actual_wdr:.2f} {cur}."
                    )
                _record_withdrawn(cur, actual_wdr, fx)
            elif r.tx_type == "BUY":
                state.open_lots.setdefault(r.ticker, deque()).append(
                    TaxLot(int(r.tx_id), r.ticker, cur, r.date, q, q, p, fee, fx, cpi))
                cost = q * p + fee
                shortfall = sweep_available_cash(state.available_cash, cur, cost, fx)
                _record_invested(cur, shortfall, fx)
            elif r.tx_type == "SELL":
                actual_sell_qty = self._consume_fifo(state, r, fx, cpi)
                net_proceeds = max(0.0, actual_sell_qty * p - fee)
                state.available_cash[cur] += net_proceeds
            elif r.tx_type == "DIVIDEND":
                gross_native = q * p
                gross_ils = gross_native * (fx if cur == "USD" else 1.0)
                withholding_native = DIVIDEND_WITHHOLDING_RATE * gross_native
                withholding_ils = DIVIDEND_WITHHOLDING_RATE * gross_ils
                net_native = gross_native - withholding_native - fee
                state.cumulative_dividend_withholding_ils += withholding_ils
                state.dividends.append({
                    "tx_id": int(r.tx_id), "date": r.date, "tax_year": int(r.date[:4]), "ticker": r.ticker,
                    "currency": cur, "fx": fx, "gross_native": gross_native, "gross_ils": gross_ils,
                    "withholding_native": withholding_native, "withholding_ils": withholding_ils,
                    "fee_native": fee, "net_native": net_native,
                })
                state.available_cash[cur] += max(0.0, net_native)

            # Ensure cash balance reflects non-negative available cash across both currency buckets
            state.cash["USD"] = max(0.0, state.available_cash["USD"])
            state.cash["ILS"] = max(0.0, state.available_cash["ILS"])

        for w in state.warnings:
            warnings.warn(w)
        return state

    @staticmethod
    def _consume_fifo(state: LedgerState, r, fx_sell: float, cpi_sell: float) -> float:
        lots = state.open_lots.get(r.ticker)
        held = sum(l.qty_open for l in lots) if lots else 0.0
        sell_qty = float(r.quantity)
        if is_sell_rounding_dust(sell_qty, held):
            overshoot = sell_qty - held
            if overshoot > ROUNDING_TOLERANCE:
                state.warnings.append(
                    f"{r.date} tx {r.tx_id}: Clamped {r.ticker} SELL {sell_qty:.6g} -> {held:.6g} "
                    f"(rounding dust {overshoot:.6g} sh, {overshoot / held * 100.0:.4f}%)."
                )
            sell_qty = held
        if sell_qty > held + QTY_EPSILON:
            raise ValueError(f"{r.date} tx {r.tx_id}: SELL {sell_qty} {r.ticker} exceeds open position {held}.")

        remaining = sell_qty
        sell_fee_per_share = float(r.fee) / sell_qty
        while remaining > QTY_EPSILON:
            lot = lots[0]
            if lot.currency != r.currency:
                raise ValueError(f"tx {r.tx_id}: SELL currency {r.currency} != lot {lot.lot_id} currency {lot.currency}.")
            take = min(lot.qty_open, remaining)
            metrics = compute_israeli_lot_tax(
                take, lot.price, lot.fee_per_share * take, float(r.price), sell_fee_per_share * take,
                lot.currency, lot.fx_buy, fx_sell, lot.cpi_buy, cpi_sell)
            state.realized.append({
                "sell_tx_id": int(r.tx_id), "buy_tx_id": lot.lot_id, "ticker": r.ticker, "currency": lot.currency,
                "buy_date": lot.buy_date, "sell_date": r.date, "tax_year": int(r.date[:4]), "quantity": take,
                "buy_price": lot.price, "sell_price": float(r.price), "fx_buy": lot.fx_buy, "fx_sell": fx_sell,
                "cpi_buy": lot.cpi_buy, "cpi_sell": cpi_sell, **metrics,
            })
            lot.qty_open -= take
            remaining -= take
            if lot.qty_open <= QTY_EPSILON:
                lots.popleft()
        if not lots:
            state.open_lots.pop(r.ticker, None)
        return sell_qty

    def _get_state(self) -> LedgerState:
        with self._lock:
            return self._state if self._state is not None else self.rebuild()

    # ── Reports ──────────────────────────────────────────────────────────────

    def realized_lots(self) -> pd.DataFrame:
        with self._lock:
            return _clean_frame(pd.DataFrame(self._get_state().realized))

    def dividends(self) -> pd.DataFrame:
        with self._lock:
            return _clean_frame(pd.DataFrame(self._get_state().dividends))

    def cash_balances(self, state: LedgerState = None) -> dict:
        with self._lock:
            state = state if state is not None else self._get_state()
            return {c: max(0.0, _scalar_float(v)) for c, v in state.available_cash.items()}

    def capital_buckets(self, state: LedgerState = None) -> dict:
        with self._lock:
            state = state if state is not None else self._get_state()
            return {
                "available_cash": {c: max(0.0, _scalar_float(v)) for c, v in state.available_cash.items()},
                "total_invested_capital": {c: max(0.0, _scalar_float(v)) for c, v in state.total_invested_capital.items()},
                "withdrawn_capital": {c: max(0.0, _scalar_float(v)) for c, v in state.withdrawn_capital.items()},
            }

    def tax_summary(self, year: int = None, state: LedgerState = None) -> pd.DataFrame:
        """
        Per-tax-year Israeli capital gains summary (ILS). Current-year losses offset gains first,
        then carried-forward losses (if enabled). Optionally leftover current-year losses offset dividends.
        Quiet years with zero events still emit a row when an active `loss_carry_in_ils > 0` carries through.
        """
        with self._lock:
            state = state if state is not None else self._get_state()
            realized = pd.DataFrame(state.realized)
            divs = pd.DataFrame(state.dividends)
            event_years = set(realized["tax_year"]) if not realized.empty else set()
            event_years |= set(divs["tax_year"]) if not divs.empty else set()
            req_year = int(year) if year is not None else None
            sim_years = sorted(event_years | ({req_year} if req_year is not None else set()))

            rows, carry = [], 0.0
            for y in sim_years:
                ry = realized[realized["tax_year"] == y] if not realized.empty else realized
                dy = divs[divs["tax_year"] == y] if not divs.empty else divs
                gains = _scalar_float(ry["real_gain_ils"].sum()) if not ry.empty else 0.0
                losses = -_scalar_float(ry["real_loss_ils"].sum()) if not ry.empty else 0.0
                exempt = _scalar_float(ry["inflationary_gain_ils"].sum()) if not ry.empty else 0.0
                div_gross = _scalar_float(dy["gross_ils"].sum()) if not dy.empty else 0.0
                div_withheld = _scalar_float(dy["withholding_ils"].sum()) if not dy.empty else 0.0

                carry_in = carry if self.carry_forward_losses else 0.0
                shield_current = min(gains, losses)
                shield_carry = min(gains - shield_current, carry_in)
                taxable = gains - shield_current - shield_carry
                leftover_current = losses - shield_current

                div_offset = min(leftover_current, div_gross) if self.offset_dividends else 0.0
                leftover_current -= div_offset
                carry = (carry_in - shield_carry + leftover_current) if self.carry_forward_losses else 0.0

                if y not in event_years and carry_in <= QTY_EPSILON:
                    continue

                rows.append({
                    "tax_year": int(y),
                    "real_gains_ils": gains,
                    "real_losses_ils": losses,
                    "inflationary_exempt_ils": exempt,
                    "loss_carry_in_ils": carry_in,
                    "shield_used_current_year_ils": shield_current,
                    "shield_used_carry_forward_ils": shield_carry,
                    "taxable_real_gain_ils": taxable,
                    "capital_gains_tax_ils": CAPITAL_GAINS_TAX_RATE * taxable,
                    "dividend_gross_ils": div_gross,
                    "dividend_withholding_ils": div_withheld,
                    "dividend_loss_offset_ils": div_offset,
                    "dividend_tax_refund_ils": DIVIDEND_WITHHOLDING_RATE * div_offset,
                    "unused_current_year_loss_ils": leftover_current,
                    "loss_carry_out_ils": carry,
                })

            out = _clean_frame(pd.DataFrame(rows))
            if req_year is not None and not out.empty:
                out = out[out["tax_year"] == req_year].reset_index(drop=True)
            return out

    def snapshot(self, as_of=None, market_prices: dict = None, price_provider=None) -> dict:
        """
        Portfolio valuation as of `as_of` (default: today), using only transactions dated <= as_of.

        market_prices: optional {ticker: native price} override; otherwise prices come from
        `price_provider(tickers, start, end)` (default: price_resolver.resolve_prices, last row).
        Returns dict with 'positions' (DataFrame), 'lots' (DataFrame), 'tlh_candidates' (DataFrame), 'totals' (dict).
        """
        with self._lock:
            today_ts = pd.Timestamp.now().normalize()
            as_of_ts = pd.Timestamp(as_of).normalize() if as_of is not None else today_ts
            can_cache = (market_prices is None and price_provider is None and self.price_provider is None)
            day_bucket = today_ts.strftime("%Y-%m-%d") if as_of_ts >= (today_ts - pd.Timedelta(days=7)) else "hist"
            cache_key = (
                self._mutation_version,
                len(self._tx),
                as_of_ts.strftime("%Y-%m-%d"),
                day_bucket,
                id(self.macro_provider),
            )
            now = time.time()
            if can_cache:
                cached = self._snapshot_cache.get(cache_key)
                if cached is not None and (now - cached[1]) < SNAPSHOT_CACHE_TTL_SECONDS:
                    self._snapshot_cache.move_to_end(cache_key)
                    return cached[0]

            state = self._state_as_of(as_of_ts)
            as_of_str = as_of_ts.strftime("%Y-%m-%d")
            self._ensure_macro(extra_date=as_of_str)
            fx_now, cpi_now = self._macro_on(as_of_ts)

            tickers = sorted(state.open_lots.keys())
            eff_provider = price_provider if price_provider is not None else self.price_provider

            # Lightweight pre-split alignment: only fetch historical trade-date prices when an
            # OPEN lot predates an authoritative cached split event.
            if tickers:
                try:
                    from price_resolver import get_cached_splits, resolve_prices as _resolve_px_local
                    cached_splits = get_cached_splits(tickers)
                    open_pre_split = {}
                    earliest_open_dt = None
                    for t in tickers:
                        sp_evs = cached_splits.get(t)
                        if not sp_evs:
                            continue
                        lots_t = state.open_lots.get(t)
                        if not lots_t:
                            continue
                        min_buy = min(l.buy_date for l in lots_t)
                        if any(str(sdt)[:10] > min_buy for sdt, r_val in sp_evs if r_val > 0.0 and r_val != 1.0):
                            open_pre_split[t] = sp_evs
                            b_ts = pd.Timestamp(min_buy).normalize()
                            earliest_open_dt = b_ts if earliest_open_dt is None else min(earliest_open_dt, b_ts)
                    if open_pre_split and earliest_open_dt is not None:
                        sp_t_list = sorted(open_pre_split.keys())
                        if eff_provider is None:
                            hist_px, _ = _resolve_px_local(
                                sp_t_list, earliest_open_dt, as_of_ts, allow_partial=True, local_only=True
                            )
                        else:
                            hist_px, _ = eff_provider(sp_t_list, earliest_open_dt, as_of_ts)
                        if hist_px is not None and not hist_px.empty:
                            tx_as_of = self._tx[self._tx["date"] <= as_of_str]
                            aligned_tx = align_pre_split_dataframe(
                                tx_as_of, px_df=hist_px, split_events=open_pre_split
                            )
                            if (
                                not np.allclose(aligned_tx["quantity"].to_numpy(dtype="float64"), tx_as_of["quantity"].to_numpy(dtype="float64"))
                                or not np.allclose(aligned_tx["price"].to_numpy(dtype="float64"), tx_as_of["price"].to_numpy(dtype="float64"))
                            ):
                                state = self._replay(aligned_tx)
                                tickers = sorted(state.open_lots.keys())
                except Exception:
                    pass

            prices = {t: _scalar_float((market_prices or {}).get(t), float("nan")) for t in tickers}
            need = [t for t in tickers if not prices[t] > 0.0]
            if need:
                if eff_provider is None:
                    from price_resolver import resolve_prices
                    px_df, _ = resolve_prices(need, as_of_ts - pd.Timedelta(days=10), as_of_ts, allow_partial=True)
                else:
                    px_df, _ = eff_provider(need, as_of_ts - pd.Timedelta(days=10), as_of_ts)
                for t in need:
                    prices[t] = _scalar_float(px_df[t].iloc[-1]) if (px_df is not None and t in px_df.columns and not px_df.empty) else 0.0
                    if not prices[t] > 0.0:
                        prices[t] = fallback_execution_price(
                            self._tx, t, as_of_str, open_lots=state.open_lots.get(t)
                        )
                bad = [t for t in need if not prices[t] > 0.0]
                if bad:
                    raise RuntimeError(f"No market price available for {bad} as of {as_of_ts.date()}.")

            lot_rows = []
            for t in tickers:
                for lot in state.open_lots[t]:
                    m = compute_israeli_lot_tax(lot.qty_open, lot.price, lot.fee_per_share * lot.qty_open, prices[t], 0.0,
                                                lot.currency, lot.fx_buy, fx_now, lot.cpi_buy, cpi_now)
                    cost_native = lot.qty_open * lot.price + lot.fee_per_share * lot.qty_open
                    cost_usd = cost_native if lot.currency == "USD" else cost_native / lot.fx_buy
                    lot_rows.append({
                        "ticker": t, "lot_id": lot.lot_id, "currency": lot.currency, "buy_date": lot.buy_date,
                        "quantity": lot.qty_open, "buy_price": lot.price, "market_price": prices[t],
                        "fx_buy": lot.fx_buy, "fx_now": fx_now, "cpi_buy": lot.cpi_buy, "cpi_now": cpi_now,
                        "cost_native": cost_native, "cost_usd": cost_usd,
                        "market_value_native": lot.qty_open * prices[t], **m,
                    })
            lots_df = _clean_frame(pd.DataFrame(lot_rows))

            ytd = self.tax_summary(as_of_ts.year, state=state)
            ytd_taxable = _scalar_float(ytd["taxable_real_gain_ils"].iloc[0]) if not ytd.empty else 0.0
            if not ytd.empty:
                if self.carry_forward_losses:
                    unused_shield = _scalar_float(ytd["loss_carry_out_ils"].iloc[0])
                else:
                    unused_shield = _scalar_float(ytd["unused_current_year_loss_ils"].iloc[0])
            elif self.carry_forward_losses:
                prior = self.tax_summary(state=state)
                prior = prior[prior["tax_year"] < as_of_ts.year] if not prior.empty else prior
                unused_shield = _scalar_float(prior["loss_carry_out_ils"].iloc[-1]) if not prior.empty else 0.0
            else:
                unused_shield = 0.0

            # Available cash at spot FX; invested/withdrawn capital at historical trade-date FX
            avail_usd = state.available_cash["USD"] + (state.available_cash["ILS"] / fx_now)
            avail_ils = (state.available_cash["USD"] * fx_now) + state.available_cash["ILS"]
            inv_usd = state.total_invested_capital_usd
            inv_ils = state.total_invested_capital_ils
            wdr_usd = state.withdrawn_capital_usd
            wdr_ils = state.withdrawn_capital_ils
            cum_div_wh_ils = _scalar_float(state.cumulative_dividend_withholding_ils)

            if lots_df.empty:
                empty_snap = {
                    "as_of": as_of_str,
                    "positions": pd.DataFrame(),
                    "lots": lots_df,
                    "tlh_candidates": pd.DataFrame(),
                    "totals": {
                        "fx_usd_ils": fx_now,
                        "cpi": cpi_now,
                        "cash": self.cash_balances(state),
                        "unused_loss_shield_ils": unused_shield,
                        "est_liquidation_tax_ils": 0.0,
                        "cumulative_dividend_withholding_ils": cum_div_wh_ils,
                        "available_cash_usd": _scalar_float(avail_usd),
                        "available_cash_ils": _scalar_float(avail_ils),
                        "invested_capital_usd": _scalar_float(inv_usd),
                        "invested_capital_ils": _scalar_float(inv_ils),
                        "withdrawn_capital_usd": _scalar_float(wdr_usd),
                        "withdrawn_capital_ils": _scalar_float(wdr_ils),
                        "market_value_ils": 0.0,
                        "market_value_usd": 0.0,
                        "cost_ils": 0.0,
                        "cost_usd": 0.0,
                    },
                }
                if can_cache:
                    while len(self._snapshot_cache) >= SNAPSHOT_CACHE_MAX_SIZE:
                        self._snapshot_cache.popitem(last=False)
                    self._snapshot_cache[cache_key] = (empty_snap, now)
                return empty_snap

            lots_df["market_value_ils"] = lots_df["proceeds_ils"]
            lots_df["market_value_usd"] = lots_df["market_value_ils"] / fx_now

            pos = lots_df.groupby(["ticker", "currency"], as_index=False).agg(
                quantity=("quantity", "sum"), cost_native=("cost_native", "sum"), cost_usd=("cost_usd", "sum"),
                cost_ils=("original_cost_ils", "sum"), market_price=("market_price", "last"),
                market_value_native=("market_value_native", "sum"), market_value_ils=("market_value_ils", "sum"),
                market_value_usd=("market_value_usd", "sum"), unrealized_nominal_ils=("nominal_gain_ils", "sum"),
                unrealized_real_gain_ils=("real_gain_ils", "sum"), unrealized_real_loss_ils=("real_loss_ils", "sum"),
                unrealized_inflationary_ils=("inflationary_gain_ils", "sum"))
            pos["est_tax_ils"] = CAPITAL_GAINS_TAX_RATE * np.maximum(
                0.0, pos["unrealized_real_gain_ils"] + pos["unrealized_real_loss_ils"]
            )
            pos["avg_cost_native"] = pos["cost_native"] / pos["quantity"]
            pos["avg_cost_usd"] = pos["cost_usd"] / pos["quantity"]
            pos["avg_cost_ils"] = pos["cost_ils"] / pos["quantity"]
            pos["unrealized_net_after_tax_ils"] = pos["unrealized_nominal_ils"] - pos["est_tax_ils"]
            pos = _clean_frame(pos)

            u_gains = _scalar_float(lots_df["real_gain_ils"].sum())
            u_losses = -_scalar_float(lots_df["real_loss_ils"].sum())
            liq_taxable = max(0.0, u_gains - u_losses - unused_shield)
            liq_tax = CAPITAL_GAINS_TAX_RATE * liq_taxable
            nominal = _scalar_float(lots_df["nominal_gain_ils"].sum())

            # FIFO-aware TLH candidates with cumulative running-minimum netting:
            # an underwater lot is actionable iff cumulative FIFO real PnL drops below `min_cum_loss`.
            tlh_rows = []
            for t in tickers:
                t_lots = lots_df[lots_df["ticker"] == t]
                cum_real_pnl = 0.0
                min_cum_loss = 0.0
                for lr in t_lots.itertuples(index=False):
                    lot_gain = _scalar_float(lr.real_gain_ils)
                    lot_loss = _scalar_float(lr.real_loss_ils)
                    cum_real_pnl += lot_gain + lot_loss
                    if lot_loss < -QTY_EPSILON and cum_real_pnl < (min_cum_loss - QTY_EPSILON):
                        harvestable_net_loss = cum_real_pnl - min_cum_loss
                        fifo_prior_gain = max(0.0, (-lot_loss) - (-harvestable_net_loss))
                        min_cum_loss = cum_real_pnl
                        tlh_rows.append({
                            "ticker": lr.ticker,
                            "lot_id": int(lr.lot_id),
                            "buy_date": lr.buy_date,
                            "quantity": _scalar_float(lr.quantity),
                            "original_cost_ils": _scalar_float(lr.original_cost_ils),
                            "proceeds_ils": _scalar_float(lr.proceeds_ils),
                            "real_loss_ils": lot_loss,
                            "harvestable_net_loss_ils": _scalar_float(harvestable_net_loss),
                            "fifo_prior_gain_ils": _scalar_float(fifo_prior_gain),
                        })

            if tlh_rows:
                tlh_rows.sort(key=lambda r: (r["harvestable_net_loss_ils"], r["ticker"], r["lot_id"]))
                rem_ytd_taxable = max(0.0, ytd_taxable)
                for row_item in tlh_rows:
                    net_loss_abs = -row_item["harvestable_net_loss_ils"]
                    ytd_used = min(net_loss_abs, rem_ytd_taxable)
                    rem_ytd_taxable = max(0.0, rem_ytd_taxable - ytd_used)
                    immediate_shield = CAPITAL_GAINS_TAX_RATE * net_loss_abs
                    ytd_offset = CAPITAL_GAINS_TAX_RATE * ytd_used
                    row_item["potential_tax_saving_ils"] = _scalar_float(ytd_offset)
                    row_item["immediate_tax_shield_ils"] = _scalar_float(immediate_shield)
                    row_item["ytd_tax_offset_ils"] = _scalar_float(ytd_offset)
                    row_item["carry_forward_shield_ils"] = _scalar_float(max(0.0, immediate_shield - ytd_offset))
                tlh = _clean_frame(pd.DataFrame(tlh_rows))
            else:
                tlh = pd.DataFrame()

            totals = {
                "fx_usd_ils": fx_now, "cpi": cpi_now,
                "market_value_ils": _scalar_float(lots_df["market_value_ils"].sum()),
                "market_value_usd": _scalar_float(lots_df["market_value_usd"].sum()),
                "cost_ils": _scalar_float(lots_df["original_cost_ils"].sum()),
                "cost_usd": _scalar_float(lots_df["cost_usd"].sum()),
                "unrealized_nominal_ils": nominal,
                "unrealized_real_gains_ils": u_gains, "unrealized_real_losses_ils": u_losses,
                "unused_loss_shield_ils": unused_shield,
                "est_liquidation_tax_ils": liq_tax,
                "unrealized_net_after_tax_ils": nominal - liq_tax,
                "ytd_taxable_real_gain_ils": ytd_taxable,
                "cumulative_dividend_withholding_ils": cum_div_wh_ils,
                "cash": self.cash_balances(state),
                "available_cash_usd": _scalar_float(avail_usd),
                "available_cash_ils": _scalar_float(avail_ils),
                "invested_capital_usd": _scalar_float(inv_usd),
                "invested_capital_ils": _scalar_float(inv_ils),
                "withdrawn_capital_usd": _scalar_float(wdr_usd),
                "withdrawn_capital_ils": _scalar_float(wdr_ils),
            }
            res_snap = {"as_of": as_of_str, "positions": pos, "lots": lots_df,
                        "tlh_candidates": tlh, "totals": totals}
            if can_cache:
                while len(self._snapshot_cache) >= SNAPSHOT_CACHE_MAX_SIZE:
                    self._snapshot_cache.popitem(last=False)
                self._snapshot_cache[cache_key] = (res_snap, now)
            return res_snap
