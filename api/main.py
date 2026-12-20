from flask import Flask, request, jsonify, render_template, Response
from collections import OrderedDict
import datetime
import gc
import hmac
import io
import json
import math
import os
import sys
import threading
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core_logic')))

import pandas as pd
import numpy as np
from werkzeug.exceptions import HTTPException

import financial_module
from financial_module import (
    run_financial_engine, normalize_stocks, apply_early_pruning_vectorized, apply_derived_knockouts_vectorized,
    compute_live_technical_indicators, ensure_tech_cache, INDICATOR_COLUMNS, VALID_STRATEGIES, _safe_float,
    _scalar_float, _release_arrow_memory, load_latest_fundamental_snapshot, get_cached_fundamental_snapshot,
    sanitize_for_json
)
from backtest_engine import run_backtest
from portfolio_ledger import (
    PortfolioLedger, DEFAULT_LEDGER_PATH, CASH_TX_TYPES, CASH_TICKER, is_valid_ticker
)
from portfolio_analytics import PortfolioAnalytics, WINDOW_PRESETS
from price_resolver import get_macro_freshness_status

app = Flask(__name__, template_folder='../frontend/templates', static_folder='../frontend/static')
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB request body cap

MAX_CSV_IMPORT_ROWS = 10_000
_CALCULATE_CACHE_MAX = 16
VALID_BACKTEST_WINDOWS = frozenset({"1y", "3y", "5y", "10y"})
VALID_ANALYTICS_WINDOWS = frozenset(WINDOW_PRESETS) | {"CUSTOM"}
VALID_CASH_MODES = frozenset({"auto", "explicit", "implicit"})

_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)

_runtime_lock = threading.RLock()
_calculate_result_cache = OrderedDict()

PRIMARY_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "historical_fundamental_data.csv"))
FALLBACK_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "market_data.csv"))
CSV_PATH = PRIMARY_CSV if os.path.exists(PRIMARY_CSV) else FALLBACK_CSV

# Optional Startup Cache Warmup gated strictly behind WARM_CACHE_ON_STARTUP env var
if os.getenv('WARM_CACHE_ON_STARTUP', '').strip().lower() in ('1', 'true', 'yes'):
    print("[Startup Warmup] WARM_CACHE_ON_STARTUP set. Hydrating technical data cache on boot...")
    try:
        ensure_tech_cache()
    except Exception as _e:
        print(f"[Startup Warmup] Warning: Boot cache hydration failed: {_e}")


# ─── Security Headers, JSON Error Handlers, Auth & Validation Helpers ────────

def _get_admin_token() -> str:
    return os.environ.get("ALPHAQUANT_ADMIN_TOKEN", "").strip()


def _extract_request_admin_token() -> str:
    hdr_token = request.headers.get("X-Admin-Token", "").strip()
    if hdr_token:
        return hdr_token
    auth_hdr = request.headers.get("Authorization", "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return ""


def _require_admin_auth():
    expected = _get_admin_token()
    if not expected:
        return None
    provided = _extract_request_admin_token()
    if not provided or not hmac.compare_digest(provided, expected):
        return jsonify({"error": "Admin authentication required", "auth_required": True}), 401
    return None


def _wants_json_error() -> bool:
    return request.path.startswith("/api/") or request.path == "/healthz"


@app.after_request
def _apply_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
    return response


def _json_http_error_response(err, override_code=None, override_message=None):
    code = override_code if override_code is not None else getattr(err, "code", 500)
    message = override_message if override_message is not None else getattr(err, "description", "Internal server error")
    if _wants_json_error():
        return jsonify({"error": str(message)}), int(code)
    if isinstance(err, HTTPException):
        return err
    return str(message), int(code)


@app.errorhandler(400)
def _handle_400(err):
    return _json_http_error_response(err, override_code=400, override_message=getattr(err, "description", "Bad request"))


@app.errorhandler(401)
def _handle_401(err):
    return _json_http_error_response(err, override_code=401, override_message="Unauthorized")


@app.errorhandler(404)
def _handle_404(err):
    return _json_http_error_response(err, override_code=404, override_message="Resource not found")


@app.errorhandler(405)
def _handle_405(err):
    return _json_http_error_response(err, override_code=405, override_message="Method not allowed")


@app.errorhandler(409)
def _handle_409(err):
    return _json_http_error_response(err, override_code=409, override_message=getattr(err, "description", "Conflict"))


@app.errorhandler(413)
def _handle_413(err):
    return _json_http_error_response(
        err,
        override_code=413,
        override_message="Request payload exceeds maximum allowed size (5 MB)",
    )


@app.errorhandler(500)
def _handle_500(err):
    return _json_http_error_response(err, override_code=500, override_message="Internal server error")


@app.errorhandler(HTTPException)
def _handle_http_exception(err):
    return _json_http_error_response(err)


def _parse_json_body(*, allow_empty: bool = False):
    raw_body = request.get_data(cache=True)
    if not raw_body or not raw_body.strip():
        if allow_empty:
            return {}, None
        return None, "No JSON payload provided"
    parsed = request.get_json(silent=True)
    if not isinstance(parsed, dict):
        return None, "Invalid or missing JSON payload"
    if not parsed and not allow_empty:
        return None, "No JSON payload provided"
    return parsed, None


def _coerce_finite_float(val, field_name: str, *, allow_negative: bool = False):
    if isinstance(val, bool):
        return None, f"{field_name} must be a numeric value"
    try:
        num = float(val)
    except (ValueError, TypeError):
        return None, f"{field_name} must be a numeric value"
    if not math.isfinite(num):
        return None, f"{field_name} must be a finite number"
    if not allow_negative and num < 0.0:
        return None, f"{field_name} must be non-negative"
    return num, None


def _validate_weights_16(raw_weights, *, required: bool = True):
    if raw_weights is None:
        if required:
            return None, "weights must be a 16-element array, got 0"
        return None, None
    if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != 16:
        got = len(raw_weights) if isinstance(raw_weights, (list, tuple)) else type(raw_weights).__name__
        return None, f"weights must be a 16-element array, got {got}"
    out = []
    for idx, w in enumerate(raw_weights):
        val, err = _coerce_finite_float(w, f"weights[{idx}]", allow_negative=False)
        if err:
            return None, err
        out.append(val)
    return out, None


def _parse_weights_query_param(raw_param):
    if raw_param is None or not str(raw_param).strip():
        return None, None
    raw_parts = [x.strip() for x in str(raw_param).split(",") if x.strip()]
    if len(raw_parts) != 16:
        return None, f"weights must contain 16 comma-separated floats, got {len(raw_parts)}"
    return _validate_weights_16(raw_parts, required=True)


def _validate_market_cap_bounds(min_mc, max_mc):
    min_out = None
    max_out = None
    if min_mc is not None:
        min_out, err = _coerce_finite_float(min_mc, "min_market_cap", allow_negative=False)
        if err:
            return None, None, err
    if max_mc is not None:
        max_out, err = _coerce_finite_float(max_mc, "max_market_cap", allow_negative=False)
        if err:
            return None, None, err
    if min_out is not None and max_out is not None and min_out > max_out:
        return None, None, "min_market_cap cannot be greater than max_market_cap"
    return min_out, max_out, None


def _validate_strategy(strategy, *, allow_custom_alias: bool = False):
    if strategy is None:
        return None, None
    if not isinstance(strategy, str):
        return None, "strategy must be a string"
    s_strip = strategy.strip()
    if not s_strip:
        return None, None
    if allow_custom_alias:
        s_norm = s_strip.lower().replace("_", "-")
        if s_norm == "custom":
            return None, None
        if s_norm in VALID_STRATEGIES:
            return s_norm, None
    elif s_strip in VALID_STRATEGIES:
        return s_strip, None
    return None, f"Unknown strategy: '{strategy}'. Valid values: {sorted(VALID_STRATEGIES)}"


def _parse_iso_date(raw_val, field_name: str):
    if raw_val is None:
        return None, None
    if not isinstance(raw_val, str):
        return None, f"{field_name} must be an ISO date string (YYYY-MM-DD)"
    s = raw_val.strip()
    if not s:
        return None, None
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        return None, f"Invalid {field_name}: '{raw_val}'. Expected YYYY-MM-DD"
    try:
        parsed = datetime.date.fromisoformat(s)
    except ValueError:
        return None, f"Invalid {field_name}: '{raw_val}'. Expected YYYY-MM-DD"
    return parsed.isoformat(), None


def _get_process_rss_mb():
    try:
        if os.path.exists("/proc/self/statm"):
            with open("/proc/self/statm", "r", encoding="utf-8") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                rss_bytes = int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
                return round(rss_bytes / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def _load_csv(copy: bool = False):
    """Read fundamental dataset from In-Memory TTL Cache; harden FALLBACK_CSV without mutating cache."""
    df, err = get_cached_fundamental_snapshot(CSV_PATH, copy=copy)
    if err or df is None or df.empty:
        return df, err

    is_fallback_schema = (
        os.path.abspath(CSV_PATH) == os.path.abspath(FALLBACK_CSV)
        or ("TrailingPE" not in df.columns and "ForwardPE" in df.columns)
    )
    if is_fallback_schema:
        # Work on a copy so _LIVE_DATA_CACHE['data'] is never mutated in place
        df = df.copy()
        if "MarketCap" in df.columns:
            mc_s = pd.to_numeric(df["MarketCap"], errors="coerce")
            df = df.loc[mc_s > 0.0].copy()
        if "TrailingPE" not in df.columns and "ForwardPE" in df.columns:
            df["TrailingPE"] = pd.to_numeric(df["ForwardPE"], errors="coerce")
        if "NetDebt_EBITDA" not in df.columns:
            df["NetDebt_EBITDA"] = np.nan
    return df, None


@app.route('/healthz', methods=['GET'])
def healthz():
    """Zero-I/O readiness/memory health endpoint for Render."""
    return jsonify({
        "status": "ok",
        "c_kernel_loaded": bool(financial_module.lib is not None),
        "rss_mb": _get_process_rss_mb(),
        "auth_enabled": bool(_get_admin_token()),
    })


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/calculate', methods=['POST'])
def calculate():
    """Endpoint A: Handles immediate C Engine stock scoring and returns ranked stock list."""
    payload, err = _parse_json_body(allow_empty=False)
    if err:
        return jsonify({"error": err}), 400

    # ── Extract and validate the 16-element finite non-negative weights array ─
    weights_list, err = _validate_weights_16(payload.get('weights', None), required=True)
    if err:
        return jsonify({"error": err}), 400

    # ── Extract and validate strategy string ──────────────────────────────────
    strategy, err = _validate_strategy(payload.get('strategy', None), allow_custom_alias=False)
    if err:
        return jsonify({"error": err}), 400

    # ── Extract and validate dynamic filtering parameters ─────────────────────
    specific_tickers = payload.get('specific_tickers', None)
    allowed_sectors = payload.get('allowed_sectors', None)

    if specific_tickers is not None:
        if not isinstance(specific_tickers, list) or not all(isinstance(t, str) for t in specific_tickers):
            return jsonify({"error": "specific_tickers must be a list of strings"}), 400

    if allowed_sectors is not None:
        if not isinstance(allowed_sectors, list) or not all(isinstance(s, str) for s in allowed_sectors):
            return jsonify({"error": "allowed_sectors must be a list of strings"}), 400

    min_market_cap, max_market_cap, err = _validate_market_cap_bounds(
        payload.get('min_market_cap', None),
        payload.get('max_market_cap', None),
    )
    if err:
        return jsonify({"error": err}), 400

    # ── Load CSV baseline dataset (read-only view; never mutated in place) ────
    raw_stocks_df, err = _load_csv(copy=False)
    if err:
        return jsonify({"error": err}), (404 if "not found" in err else 500)

    total_csv_count = len(raw_stocks_df)

    # ── Explicit Pre-Flight Cache Management ──────────────────────────────────
    ensure_tech_cache()

    # ── Thread-Safe Bounded LRU Result Cache Lookup ───────────────────────────
    cache_key = (
        os.path.abspath(CSV_PATH),
        float(financial_module._LIVE_DATA_CACHE.get("timestamp", 0.0)),
        float(financial_module._TECH_DATA_CACHE.get("timestamp", 0.0)),
        total_csv_count,
        strategy,
        tuple(round(w, 8) for w in weights_list),
        tuple(specific_tickers) if specific_tickers is not None else None,
        tuple(allowed_sectors) if allowed_sectors is not None else None,
        min_market_cap,
        max_market_cap,
    )
    with _runtime_lock:
        cached_json = _calculate_result_cache.get(cache_key)
        if cached_json is not None:
            _calculate_result_cache.move_to_end(cache_key)
            return Response(cached_json, mimetype="application/json")

    def _store_and_return(body_dict):
        json_str = json.dumps(body_dict, allow_nan=False)
        with _runtime_lock:
            _calculate_result_cache[cache_key] = json_str
            _calculate_result_cache.move_to_end(cache_key)
            while len(_calculate_result_cache) > _CALCULATE_CACHE_MAX:
                _calculate_result_cache.popitem(last=False)
        return Response(json_str, mimetype="application/json")

    filters_applied = {
        "specific_tickers": specific_tickers,
        "allowed_sectors": allowed_sectors,
        "min_market_cap": min_market_cap,
        "max_market_cap": max_market_cap,
    }

    # ── Step 1: Pre-Filtering (never mutates raw_stocks_df) ───────────────────
    stocks_df = apply_early_pruning_vectorized(
        raw_stocks_df, strategy, allowed_sectors, min_market_cap, max_market_cap, specific_tickers
    )
    if stocks_df.empty:
        return _store_and_return({
            "strategy": strategy,
            "stocks_before": total_csv_count,
            "stocks_after": 0,
            "filters_applied": filters_applied,
            "results": [],
        })

    # Defensive copy isolates all downstream mutations from _LIVE_DATA_CACHE['data']
    stocks_df = stocks_df.copy()

    try:
        # ── Step 2: Strategy-Conditional Technical Indicator Hydration ────────
        surviving_tickers = stocks_df['Ticker'].tolist()
        tech_map = compute_live_technical_indicators(surviving_tickers)

        if tech_map:
            tech_df = pd.DataFrame.from_dict(tech_map, orient='index')
            tech_df.index = tech_df.index.astype(str).str.strip().str.upper()
            tech_df = tech_df[~tech_df.index.duplicated(keep='last')]

            stocks_df['_t_key'] = stocks_df['Ticker'].astype(str).str.strip().str.upper()
            stocks_df.set_index('_t_key', inplace=True)
            common_idx = stocks_df.index.intersection(tech_df.index)
            if len(common_idx) > 0:
                for col in ('RelativeStrength', 'PriceVs200SMA', 'RSI', 'Beta'):
                    if col in tech_df.columns:
                        stocks_df.loc[common_idx, col] = tech_df.loc[common_idx, col]
            stocks_df.reset_index(drop=True, inplace=True)

            del tech_map, tech_df

        # ── Step 3: Derived Knockouts ─────────────────────────────────────────
        stocks_df = apply_derived_knockouts_vectorized(stocks_df, strategy)
        if stocks_df.empty:
            return _store_and_return({
                "strategy": strategy,
                "stocks_before": total_csv_count,
                "stocks_after": 0,
                "filters_applied": filters_applied,
                "results": [],
            })

        # ── Replace only ±inf with NaN (preserve genuine NaNs for neutral 50.0 scoring)
        num_cols = stocks_df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            stocks_df.loc[:, num_cols] = stocks_df[num_cols].replace([np.inf, -np.inf], np.nan)

        # ── Step 4: Normalization (Vectorized NumPy, DataFrame output) ────────
        normalized_df = normalize_stocks(
            stocks_df,
            strategy=None,               # Already applied conditionally above
            allowed_sectors=None,        # Already filtered in Step 1
            min_market_cap=None,         # Already filtered in Step 1
            max_market_cap=None,         # Already filtered in Step 1
            global_stocks_list=raw_stocks_df,
            use_live_tech_cache=False,
            return_df=True,
        )

        if normalized_df is None or normalized_df.empty:
            return _store_and_return({
                "strategy": strategy,
                "stocks_before": total_csv_count,
                "stocks_after": 0,
                "filters_applied": filters_applied,
                "results": [],
            })

        # ── Step 5: Run C Scoring Engine ──────────────────────────────────────
        sorted_stocks = run_financial_engine(normalized_df, weights_list)

        # ── Step 6: Strict Hard Truncation to Top 100 Stocks ──────────────────
        total_survivors_count = len(sorted_stocks)
        sorted_stocks = sorted_stocks[:100]
        top_tickers = {str(s["Ticker"]).strip() for s in sorted_stocks}

        # Build O(1) lookup tables strictly for Top 100 tickers (preserving first row on dupes)
        raw_top = stocks_df.copy()
        raw_top['Ticker'] = raw_top['Ticker'].astype(str).str.strip()
        raw_top = raw_top[raw_top['Ticker'].isin(top_tickers)].drop_duplicates(subset=['Ticker'], keep='first')
        raw_by_ticker = raw_top.set_index('Ticker').to_dict(orient='index')

        norm_top = normalized_df[normalized_df['Ticker'].isin(top_tickers)].drop_duplicates(subset=['Ticker'], keep='first')
        norm_by_ticker = norm_top.set_index('Ticker').to_dict(orient='index')

        # ── Step 7: Build enriched JSON response for Top 100 ──────────────────
        frontend_response = []
        for s in sorted_stocks:
            ticker = str(s["Ticker"]).strip()
            raw_stock = raw_by_ticker.get(ticker, {})
            norm_stock = norm_by_ticker.get(ticker, {})

            indicators = {}
            for col in INDICATOR_COLUMNS:
                raw_val = _safe_float(raw_stock.get(col, 0.0), 0.0)
                norm_score = _safe_float(norm_stock.get(col, 0.0), 0.0)
                indicators[col] = {
                    "raw": round(raw_val, 6),
                    "score": round(norm_score, 1),
                }

            frontend_response.append({
                "ticker": ticker,
                "longName": "" if pd.isna(raw_stock.get("LongName", "")) else str(raw_stock.get("LongName", "")),
                "sector": "" if pd.isna(raw_stock.get("Sector", "")) else str(raw_stock.get("Sector", "")),
                "marketCap": _safe_float(raw_stock.get("MarketCap", 0.0), 0.0),
                "score": f"{_safe_float(s['FinalScore'], 0.0):.2f}",
                "indicators": indicators,
            })

        body = {
            "strategy": strategy,
            "stocks_before": total_csv_count,
            "stocks_after": total_survivors_count,
            "filters_applied": filters_applied,
            "results": frontend_response,
        }
        del stocks_df, normalized_df, sorted_stocks, raw_top, norm_top, raw_by_ticker, norm_by_ticker, frontend_response
        _release_arrow_memory()
        return _store_and_return(body)

    except Exception as e:
        return jsonify({"error": f"Engine execution failed: {str(e)}"}), 500


@app.route('/api/backtest', methods=['POST'])
def backtest():
    """Endpoint B: Triggers point-in-time drifting Buy-and-Hold backtest simulation."""
    payload, err = _parse_json_body(allow_empty=False)
    if err:
        return jsonify({"error": err}), 400

    tickers = payload.get('tickers', None)
    if tickers is not None:
        if not isinstance(tickers, list) or not all(isinstance(t, str) for t in tickers):
            return jsonify({"error": "tickers parameter must be a list of strings"}), 400

    time_window = str(payload.get('time_window', '3y')).strip().lower()
    if time_window not in VALID_BACKTEST_WINDOWS:
        return jsonify({"error": f"time_window parameter must be one of {sorted(VALID_BACKTEST_WINDOWS)}"}), 400

    weights_list, err = _validate_weights_16(payload.get('weights', None), required=False)
    if err:
        return jsonify({"error": err}), 400

    strategy, err = _validate_strategy(payload.get('strategy', None), allow_custom_alias=True)
    if err:
        return jsonify({"error": err}), 400

    allowed_sectors = payload.get('allowed_sectors', None)
    if allowed_sectors is not None:
        if not isinstance(allowed_sectors, list) or not all(isinstance(s, str) for s in allowed_sectors):
            return jsonify({"error": "allowed_sectors must be a list of strings"}), 400

    min_market_cap, max_market_cap, err = _validate_market_cap_bounds(
        payload.get('min_market_cap', None),
        payload.get('max_market_cap', None),
    )
    if err:
        return jsonify({"error": err}), 400

    raw_cost_bps = payload.get('cost_bps', 10.0)
    if raw_cost_bps is None:
        cost_bps_val = 10.0
    else:
        cost_bps_val, err = _coerce_finite_float(raw_cost_bps, "cost_bps", allow_negative=False)
        if err:
            return jsonify({"error": err}), 400
        if cost_bps_val > 500.0:
            return jsonify({"error": "cost_bps must be between 0 and 500"}), 400

    try:
        results = run_backtest(
            tickers=tickers or [],
            time_window=time_window,
            weights=weights_list,
            strategy=strategy,
            allowed_sectors=allowed_sectors,
            min_market_cap=min_market_cap,
            max_market_cap=max_market_cap,
            cost_bps=cost_bps_val,
        )
        return jsonify(sanitize_for_json(results))
    except ValueError as e:
        return jsonify({"error": f"Invalid backtest parameters: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Backtest failed: {str(e)}"}), 500


# ─── Portfolio Intelligence Engine Runtime & REST Endpoints ──────────────────

_portfolio_instances = {}


def get_portfolio_runtime():
    """Retrieve or initialize singleton PortfolioLedger & PortfolioAnalytics per ledger path."""
    ledger_path = app.config.get("PORTFOLIO_LEDGER_PATH", DEFAULT_LEDGER_PATH)
    with _runtime_lock:
        if ledger_path not in _portfolio_instances:
            ledger = PortfolioLedger(path=ledger_path)
            analytics = PortfolioAnalytics(ledger=ledger)
            _portfolio_instances[ledger_path] = (ledger, analytics)
        return _portfolio_instances[ledger_path]


def reset_portfolio_runtime():
    """Clear memoized portfolio and screener instances (used across test suites or runtime resets)."""
    with _runtime_lock:
        _portfolio_instances.clear()
        _calculate_result_cache.clear()
    _release_arrow_memory()


@app.route('/api/portfolio/summary', methods=['GET'])
def portfolio_summary():
    """
    Endpoint C: Returns current open positions, FIFO tax-lot breakdown, cash balances,
    realized PnL, YTD Israeli tax summary, Tax-Loss Harvesting (TLH) candidates,
    and Phase 6 Quant Factor DNA / GICS Sector Attribution.
    """
    ledger, analytics = get_portfolio_runtime()
    as_of, err = _parse_iso_date(request.args.get('as_of', None), "as_of")
    if err:
        return jsonify({"error": err}), 400
    view_currency = request.args.get('view_currency', 'USD').upper().strip()
    if view_currency not in ('USD', 'ILS'):
        return jsonify({"error": "view_currency must be either 'USD' or 'ILS'"}), 400
    weights_16, err = _parse_weights_query_param(request.args.get('weights', None))
    if err:
        return jsonify({"error": err}), 400

    auth_enabled = bool(_get_admin_token())
    tx_df = ledger.transactions()
    has_explicit_cash_flows = bool(
        not tx_df.empty and tx_df["tx_type"].isin(["CASH_DEPOSIT", "CASH_WITHDRAWAL"]).any()
    )
    resolved_cash_mode = "explicit" if has_explicit_cash_flows else "implicit"
    if tx_df.empty:
        empty_dna = analytics.compute_quant_dna(as_of=as_of, weights_16=weights_16, view_currency=view_currency)
        empty_payload = {
            "as_of": as_of or pd.Timestamp.now().strftime('%Y-%m-%d'),
            "view_currency": view_currency,
            "resolved_cash_mode": resolved_cash_mode,
            "has_explicit_cash_flows": False,
            "positions": [],
            "lots": [],
            "cash": {
                "USD": 0.0,
                "ILS": 0.0,
                "total_view": 0.0,
                "available_cash_view": 0.0,
                "invested_capital_view": 0.0,
                "withdrawn_capital_view": 0.0,
            },
            "totals": {
                "nav": 0.0,
                "net_liquidation_nav": 0.0,
                "market_value": 0.0,
                "cost_basis": 0.0,
                "available_cash": 0.0,
                "total_invested_capital": 0.0,
                "withdrawn_capital": 0.0,
                "total_wealth_created": 0.0,
                "roi_invested_capital_pct": 0.0,
                "unrealized_pnl": 0.0,
                "unrealized_net_pnl": 0.0,
                "unrealized_pnl_pct": 0.0,
                "realized_pnl_ytd": 0.0,
                "est_liquidation_tax_ils": 0.0,
                "est_liquidation_tax_view": 0.0,
                "unused_loss_shield_ils": 0.0,
                "usd_ils": 1.0,
            },
            "tax_summary": {},
            "tlh_candidates": [],
            "quant_dna": empty_dna,
            "macro_freshness": get_macro_freshness_status(),
            "auth_enabled": auth_enabled,
        }
        return jsonify(sanitize_for_json(empty_payload))

    try:
        snap = ledger.snapshot(as_of=as_of)
        quant_dna = analytics.compute_quant_dna(
            as_of=as_of,
            weights_16=weights_16,
            view_currency=view_currency,
            precomputed_snapshot=snap,
        )
    except ValueError as e:
        return jsonify({"error": f"Invalid portfolio summary request: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Failed to compute portfolio snapshot: {str(e)}"}), 500

    dna_by_ticker = {
        str(h["ticker"]).upper(): h
        for h in quant_dna.get("holdings_dna", [])
    }

    snap_as_of = snap["as_of"]
    as_of_dt = pd.Timestamp(snap_as_of)
    totals_raw = snap["totals"]
    fx_rate = _scalar_float(totals_raw.get("fx_usd_ils", 1.0), default=1.0)
    if fx_rate <= 0.0:
        fx_rate = 1.0

    # Cash & 3-Bucket Capital balances
    cash_raw = totals_raw.get("cash", {})
    cash_usd = max(0.0, _scalar_float(cash_raw.get("USD", 0.0)))
    cash_ils = max(0.0, _scalar_float(cash_raw.get("ILS", 0.0)))

    avail_cash_usd = max(0.0, _scalar_float(totals_raw.get("available_cash_usd", cash_usd + (cash_ils / fx_rate))))
    avail_cash_ils = max(0.0, _scalar_float(totals_raw.get("available_cash_ils", (cash_usd * fx_rate) + cash_ils)))
    total_cash_view = avail_cash_ils if view_currency == "ILS" else avail_cash_usd

    inv_cap_usd = max(0.0, _scalar_float(totals_raw.get("total_invested_capital_usd", totals_raw.get("invested_capital_usd", 0.0))))
    inv_cap_ils = max(0.0, _scalar_float(totals_raw.get("total_invested_capital_ils", totals_raw.get("invested_capital_ils", 0.0))))
    inv_cap_view = inv_cap_ils if view_currency == "ILS" else inv_cap_usd

    wdr_cap_usd = max(0.0, _scalar_float(totals_raw.get("withdrawn_capital_usd", 0.0)))
    wdr_cap_ils = max(0.0, _scalar_float(totals_raw.get("withdrawn_capital_ils", 0.0)))
    wdr_cap_view = wdr_cap_ils if view_currency == "ILS" else wdr_cap_usd

    cash_dict = {
        "USD": cash_usd,
        "ILS": cash_ils,
        "total_view": total_cash_view,
        "available_cash_view": total_cash_view,
        "invested_capital_view": inv_cap_view,
        "withdrawn_capital_view": wdr_cap_view,
    }

    # Positions breakdown
    pos_df = snap["positions"]
    positions_list = []

    if not pos_df.empty:
        mv_view_col = "market_value_ils" if view_currency == "ILS" else "market_value_usd"
        cost_view_col = "cost_ils" if view_currency == "ILS" else "cost_usd"
        total_mv_view = _scalar_float(pos_df[mv_view_col].sum())
        total_nav_view = total_mv_view + total_cash_view

        for _, row in pos_df.iterrows():
            ticker = str(row["ticker"])
            currency = str(row["currency"])
            qty = _scalar_float(row["quantity"])
            cost_native = _scalar_float(row["cost_native"])
            avg_cost_native = _scalar_float(row.get("avg_cost_native", cost_native / qty if qty > 0 else 0.0))
            cur_price_native = _scalar_float(row["market_price"])
            mv_native = _scalar_float(row["market_value_native"])
            mv_view = _scalar_float(row[mv_view_col])
            cost_view = _scalar_float(row[cost_view_col])
            unrealized_pnl_native = mv_native - cost_native
            unrealized_pnl_view = mv_view - cost_view
            unrealized_pnl_pct = (unrealized_pnl_view / cost_view * 100.0) if cost_view > 1e-9 else 0.0
            weight_pct = (mv_view / total_nav_view * 100.0) if total_nav_view > 1e-9 else 0.0

            est_tax_ils = _scalar_float(row.get("est_tax_ils", 0.0))
            est_tax_view = est_tax_ils if view_currency == "ILS" else (est_tax_ils / fx_rate)
            unrealized_net_pnl_view = unrealized_pnl_view - est_tax_view
            inflationary_gain_ils = _scalar_float(row.get("unrealized_inflationary_ils", 0.0))
            real_gain_ils = _scalar_float(row.get("unrealized_real_gain_ils", 0.0))
            real_loss_ils = _scalar_float(row.get("unrealized_real_loss_ils", 0.0))

            lots_for_ticker = snap["lots"][snap["lots"]["ticker"] == ticker] if not snap["lots"].empty else pd.DataFrame()
            lots_count = len(lots_for_ticker)
            dna_info = dna_by_ticker.get(ticker.upper(), {})

            positions_list.append({
                "ticker": ticker,
                "currency": currency,
                "sector": dna_info.get("sector", "Unclassified / ETF / TASE"),
                "asset_class": dna_info.get("asset_class", "UNCOVERED_EQUITY"),
                "is_covered": bool(dna_info.get("is_covered", False)),
                "quant_score": dna_info.get("quant_score", None),
                "quant_status": dna_info.get("quant_status", "ETF_TASE"),
                "pillars": dna_info.get("pillars", {}),
                "quantity": qty,
                "avg_cost_native": avg_cost_native,
                "current_price_native": cur_price_native,
                "market_value_native": mv_native,
                "market_value_view": mv_view,
                "cost_basis_view": cost_view,
                "unrealized_pnl_native": unrealized_pnl_native,
                "unrealized_pnl_view": unrealized_pnl_view,
                "unrealized_pnl_pct": unrealized_pnl_pct,
                "est_tax_ils": est_tax_ils,
                "est_tax_view": est_tax_view,
                "unrealized_net_pnl_view": unrealized_net_pnl_view,
                "inflationary_gain_ils": inflationary_gain_ils,
                "real_gain_ils": real_gain_ils,
                "real_loss_ils": real_loss_ils,
                "weight_pct": weight_pct,
                "weight_nav_pct": _scalar_float(dna_info.get("weight_nav_pct", weight_pct)),
                "weight_equity_pct": _scalar_float(dna_info.get("weight_equity_pct", 0.0)),
                "lots_count": lots_count,
            })
    else:
        total_mv_view = 0.0
        total_nav_view = total_cash_view

    # Aggregated totals (use exact historical USD cost basis in USD view, never cost_ils / fx_now)
    if view_currency == "ILS":
        cost_basis_view = _scalar_float(totals_raw.get("cost_ils", 0.0))
        mv_view = _scalar_float(totals_raw.get("market_value_ils", 0.0))
    else:
        cost_basis_view = _scalar_float(totals_raw.get("cost_usd", 0.0))
        mv_view = _scalar_float(totals_raw.get("market_value_usd", 0.0))

    unrealized_pnl_view = mv_view - cost_basis_view
    unrealized_pnl_pct = (unrealized_pnl_view / cost_basis_view * 100.0) if cost_basis_view > 1e-9 else 0.0

    # Israeli tax summary YTD strictly scoped to as_of (zero look-ahead leakage; preserves quiet-year carry-in)
    as_of_state = ledger._state_as_of(as_of_dt)
    tax_df = ledger.tax_summary(as_of_dt.year, state=as_of_state)
    tax_summary_dict = {}
    realized_pnl_ytd = 0.0
    if not tax_df.empty:
        tax_row = tax_df.iloc[0].to_dict()
        tax_summary_dict = {
            "tax_year": int(tax_row.get("tax_year", as_of_dt.year)),
            "real_gains_ils": _scalar_float(tax_row.get("real_gains_ils", 0.0)),
            "real_losses_ils": _scalar_float(tax_row.get("real_losses_ils", 0.0)),
            "inflationary_exempt_ils": _scalar_float(tax_row.get("inflationary_exempt_ils", 0.0)),
            "taxable_real_gain_ils": _scalar_float(tax_row.get("taxable_real_gain_ils", 0.0)),
            "capital_gains_tax_ils": _scalar_float(tax_row.get("capital_gains_tax_ils", 0.0)),
            "loss_carry_in_ils": _scalar_float(tax_row.get("loss_carry_in_ils", 0.0)),
            "loss_carry_out_ils": _scalar_float(tax_row.get("loss_carry_out_ils", 0.0)),
            "shield_used_current_year_ils": _scalar_float(tax_row.get("shield_used_current_year_ils", 0.0)),
            "shield_used_carry_forward_ils": _scalar_float(tax_row.get("shield_used_carry_forward_ils", 0.0)),
            "dividend_gross_ils": _scalar_float(tax_row.get("dividend_gross_ils", 0.0)),
            "dividend_withholding_ils": _scalar_float(tax_row.get("dividend_withholding_ils", 0.0)),
        }
        net_realized_ils = tax_summary_dict["real_gains_ils"] - tax_summary_dict["real_losses_ils"]
        realized_pnl_ytd = net_realized_ils if view_currency == "ILS" else (net_realized_ils / fx_rate)

    est_liq_tax_ils = _scalar_float(totals_raw.get("est_liq_tax_ils", totals_raw.get("est_liquidation_tax_ils", 0.0)))
    est_liq_tax_view = est_liq_tax_ils if view_currency == "ILS" else (est_liq_tax_ils / fx_rate)

    wealth_created_view = (total_nav_view + wdr_cap_view) - inv_cap_view
    roi_invested_pct = (wealth_created_view / inv_cap_view * 100.0) if inv_cap_view > 1e-9 else 0.0

    totals_dict = {
        "nav": total_nav_view,
        "net_liquidation_nav": total_nav_view - est_liq_tax_view,
        "market_value": mv_view,
        "cost_basis": cost_basis_view,
        "available_cash": max(0.0, total_cash_view),
        "total_invested_capital": inv_cap_view,
        "withdrawn_capital": wdr_cap_view,
        "total_wealth_created": wealth_created_view,
        "roi_invested_capital_pct": roi_invested_pct,
        "unrealized_pnl": unrealized_pnl_view,
        "unrealized_net_pnl": unrealized_pnl_view - est_liq_tax_view,
        "unrealized_pnl_pct": unrealized_pnl_pct,
        "realized_pnl_ytd": realized_pnl_ytd,
        "est_liquidation_tax_ils": est_liq_tax_ils,
        "est_liquidation_tax_view": est_liq_tax_view,
        "unused_loss_shield_ils": _scalar_float(totals_raw.get("unused_loss_shield_ils", 0.0)),
        "usd_ils": fx_rate,
    }

    # Preserve Wave 4B FIFO-aware sequential TLH shield/offset allocations from snapshot
    raw_tlh = sanitize_for_json(snap["tlh_candidates"])
    lot_lookup = {
        int(l["lot_id"]): l
        for l in sanitize_for_json(snap["lots"])
    } if not snap["lots"].empty else {}

    enriched_tlh = []
    for item in raw_tlh:
        real_loss_abs = abs(_scalar_float(item.get("real_loss_ils", 0.0)))
        immediate_shield = _scalar_float(item.get("immediate_tax_shield_ils", round(0.25 * real_loss_abs, 2)))
        ytd_offset = _scalar_float(item.get("ytd_tax_offset_ils", 0.0))
        carry_forward_shield = _scalar_float(item.get("carry_forward_shield_ils", max(0.0, immediate_shield - ytd_offset)))
        lot_meta = lot_lookup.get(int(item.get("lot_id", -1)), {})
        enriched_tlh.append({
            **item,
            "currency": lot_meta.get("currency", "USD"),
            "buy_price": _scalar_float(lot_meta.get("buy_price", 0.0)),
            "current_price": _scalar_float(lot_meta.get("current_price", 0.0)),
            "immediate_tax_shield_ils": round(immediate_shield, 2),
            "potential_tax_shield_ils": round(immediate_shield, 2),
            "ytd_tax_offset_ils": round(ytd_offset, 2),
            "carry_forward_shield_ils": round(carry_forward_shield, 2),
        })

    response_payload = {
        "as_of": snap_as_of,
        "view_currency": view_currency,
        "resolved_cash_mode": resolved_cash_mode,
        "has_explicit_cash_flows": has_explicit_cash_flows,
        "positions": positions_list,
        "lots": sanitize_for_json(snap["lots"]),
        "cash": cash_dict,
        "totals": totals_dict,
        "tax_summary": tax_summary_dict,
        "tlh_candidates": enriched_tlh,
        "quant_dna": quant_dna,
        "macro_freshness": get_macro_freshness_status(),
        "auth_enabled": auth_enabled,
    }
    return jsonify(sanitize_for_json(response_payload))


@app.route('/api/portfolio/quant-dna', methods=['GET'])
def portfolio_quant_dna():
    """
    Endpoint F (Phase 6): Computes C-FFI 16-indicator Portfolio Factor DNA,
    5-Pillar Radar scores vs. Market Baseline, Per-Holding Quant Health Scores,
    and GICS Sector Allocation & Attribution.
    """
    _, analytics = get_portfolio_runtime()
    as_of, err = _parse_iso_date(request.args.get('as_of', None), "as_of")
    if err:
        return jsonify({"error": err}), 400
    view_currency = request.args.get('view_currency', 'ILS').upper().strip()
    if view_currency not in ('USD', 'ILS'):
        return jsonify({"error": "view_currency must be either 'USD' or 'ILS'"}), 400

    weights_16, err = _parse_weights_query_param(request.args.get('weights', None))
    if err:
        return jsonify({"error": err}), 400

    try:
        dna_payload = analytics.compute_quant_dna(
            as_of=as_of,
            weights_16=weights_16,
            view_currency=view_currency,
        )
        return jsonify(sanitize_for_json(dna_payload))
    except ValueError as e:
        return jsonify({"error": f"Invalid Quant DNA request: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Quant DNA calculation failed: {str(e)}"}), 500


@app.route('/api/portfolio/transactions', methods=['GET', 'POST'])
def portfolio_transactions():
    """
    Endpoint D: Transaction Ledger CRUD & Bulk CSV Ingestion.
    Supports GET (list transactions) and POST (add, delete, clear, import_csv).
    """
    ledger, analytics = get_portfolio_runtime()

    if request.method == 'GET':
        tx_df = ledger.transactions()
        return jsonify(sanitize_for_json(tx_df))

    auth_err = _require_admin_auth()
    if auth_err is not None:
        return auth_err

    payload, err = _parse_json_body(allow_empty=False)
    if err:
        return jsonify({"error": err}), 400

    action = str(payload.get("action", "add")).lower().strip()

    if action == "add":
        tx = payload.get("transaction", payload)
        if not isinstance(tx, dict):
            return jsonify({"error": "transaction must be a JSON object"}), 400
        date = tx.get("date")
        tx_type = tx.get("tx_type")
        currency = tx.get("currency", "USD")
        notes = tx.get("notes", "")

        if not date or not tx_type:
            return jsonify({"error": "Missing required fields: date, tx_type"}), 400

        tx_type_upper = str(tx_type).upper().strip()
        if tx_type_upper in CASH_TX_TYPES:
            ticker = tx.get("ticker") or CASH_TICKER
            raw_price = tx.get("price")
            price_in = 1.0 if raw_price in (None, "") else raw_price
        else:
            ticker = tx.get("ticker")
            price_in = tx.get("price")
            if not ticker or price_in is None:
                return jsonify({"error": "Missing required fields: date, ticker, tx_type, price"}), 400

        quantity, err = _coerce_finite_float(tx.get("quantity"), "quantity", allow_negative=False)
        if err:
            return jsonify({"error": err}), 400
        price, err = _coerce_finite_float(price_in, "price", allow_negative=False)
        if err:
            return jsonify({"error": err}), 400
        raw_fee = tx.get("fee", 0.0)
        fee, err = _coerce_finite_float(0.0 if raw_fee in (None, "") else raw_fee, "fee", allow_negative=False)
        if err:
            return jsonify({"error": err}), 400

        try:
            tx_id = ledger.add_transaction(
                date=str(date),
                ticker=str(ticker),
                tx_type=tx_type_upper,
                quantity=quantity,
                price=price,
                fee=fee,
                currency=str(currency),
                notes=str(notes or ""),
            )
            analytics.invalidate_cache()
            return jsonify({
                "status": "success",
                "tx_id": int(tx_id),
                "message": f"Transaction {tx_id} added successfully",
            }), 201
        except ValueError as e:
            return jsonify({"error": f"Failed to add transaction: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": f"Failed to add transaction: {str(e)}"}), 500

    elif action == "delete":
        tx_id = payload.get("tx_id")
        if tx_id is None or isinstance(tx_id, (bool, float)):
            return jsonify({"error": "tx_id must be a valid integer for delete action"}), 400
        try:
            tx_id_int = int(tx_id)
        except (ValueError, TypeError):
            return jsonify({"error": "tx_id must be a valid integer for delete action"}), 400
        try:
            deleted = ledger.delete_transaction(tx_id_int)
            if not deleted:
                return jsonify({"error": f"Transaction {tx_id_int} not found"}), 404
            analytics.invalidate_cache()
            return jsonify({
                "status": "success",
                "deleted": tx_id_int,
                "message": f"Transaction {tx_id_int} deleted successfully",
            })
        except ValueError as e:
            return jsonify({"error": f"Cannot delete transaction {tx_id_int}: {str(e)}"}), 409
        except Exception as e:
            return jsonify({"error": f"Failed to delete transaction: {str(e)}"}), 500

    elif action == "clear":
        try:
            ledger.clear()
            analytics.invalidate_cache()
            _release_arrow_memory()
            return jsonify({"status": "success", "message": "Portfolio ledger cleared successfully"})
        except Exception as e:
            return jsonify({"error": f"Failed to clear ledger: {str(e)}"}), 500

    elif action == "import_csv":
        csv_content = payload.get("csv_content")
        if not isinstance(csv_content, str) or not csv_content.strip():
            return jsonify({"error": "csv_content is required for import_csv"}), 400
        non_empty_lines = sum(1 for ln in csv_content.splitlines() if ln.strip())
        if non_empty_lines > MAX_CSV_IMPORT_ROWS:
            return jsonify({
                "error": f"CSV import exceeds maximum allowed {MAX_CSV_IMPORT_ROWS} non-empty lines (got {non_empty_lines})"
            }), 413
        merge = bool(payload.get("merge", False))
        replace = not merge
        try:
            report = ledger.import_csv(
                io.StringIO(csv_content),
                replace=replace,
                merge=merge,
                return_report=True,
                allow_file_path=False,
            )
            analytics.invalidate_cache()
            _release_arrow_memory()
            return jsonify(sanitize_for_json({
                "status": report["status"],
                "imported_count": int(report["imported_count"]),
                "total_rows": int(report["total_rows"]),
                "skipped_count": int(report["skipped_count"]),
                "skipped_rows": report["skipped_rows"],
                "warnings": report.get("warnings", []),
                "normalized_agorot_rows": report.get("normalized_agorot_rows", []),
                "message": (
                    f"All {report['imported_count']} transactions imported successfully!"
                    if report["skipped_count"] == 0
                    else f"Imported {report['imported_count']} of {report['total_rows']} rows ({report['skipped_count']} skipped)"
                ),
            }))
        except ValueError as e:
            return jsonify({"error": f"CSV import failed: {str(e)}"}), 400
        except Exception as e:
            return jsonify({"error": f"CSV import failed: {str(e)}"}), 400

    else:
        return jsonify({"error": f"Unknown action: '{action}'. Supported: 'add', 'delete', 'clear', 'import_csv'"}), 400


@app.route('/api/portfolio/transactions/export', methods=['GET'])
def export_transactions():
    """Endpoint D (Export): Exports entire portfolio transaction ledger as standard CSV."""
    ledger, _ = get_portfolio_runtime()
    try:
        csv_str = ledger.export_csv()
        return Response(
            csv_str,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment;filename=portfolio_transactions.csv"},
        )
    except Exception as e:
        return jsonify({"error": f"Export failed: {str(e)}"}), 500


@app.route('/api/portfolio/analytics', methods=['POST'])
def portfolio_analytics():
    """
    Endpoint E: Reconstructs daily dual-currency holdings matrix, TWR/MWR curves,
    ILS FX & tax attribution, and What-If benchmark simulations across time-slices.
    """
    ledger, analytics = get_portfolio_runtime()
    payload, err = _parse_json_body(allow_empty=True)
    if err:
        return jsonify({"error": err}), 400

    window = str(payload.get("window", "ALL")).strip().upper()
    if window not in VALID_ANALYTICS_WINDOWS:
        return jsonify({"error": f"window must be one of {sorted(VALID_ANALYTICS_WINDOWS)}"}), 400

    start_date, err = _parse_iso_date(payload.get("start_date", None), "start_date")
    if err:
        return jsonify({"error": err}), 400
    end_date, err = _parse_iso_date(payload.get("end_date", None), "end_date")
    if err:
        return jsonify({"error": err}), 400
    if start_date is not None and end_date is not None and start_date > end_date:
        return jsonify({"error": "start_date cannot be after end_date"}), 400

    view_currency = str(payload.get("view_currency", "ILS")).upper().strip()
    if view_currency not in ("USD", "ILS"):
        return jsonify({"error": "view_currency must be either 'USD' or 'ILS'"}), 400

    cash_mode = str(payload.get("cash_mode", "auto")).lower().strip()
    if cash_mode not in VALID_CASH_MODES:
        return jsonify({"error": f"cash_mode must be one of {sorted(VALID_CASH_MODES)}"}), 400

    raw_benchmarks = payload.get("benchmarks", ["SPY"])
    if not isinstance(raw_benchmarks, list) or not all(isinstance(b, str) for b in raw_benchmarks):
        return jsonify({"error": "benchmarks must be a list of ticker strings"}), 400
    benchmarks = []
    for b in raw_benchmarks:
        b_clean = b.strip().upper()
        if not b_clean or not is_valid_ticker(b_clean):
            return jsonify({"error": f"Invalid benchmark ticker: '{b}'"}), 400
        benchmarks.append(b_clean)

    tx_df = ledger.transactions()
    has_explicit_cash_flows = bool(
        not tx_df.empty and tx_df["tx_type"].isin(["CASH_DEPOSIT", "CASH_WITHDRAWAL"]).any()
    )
    if tx_df.empty:
        empty_mode = cash_mode if cash_mode in ("explicit", "implicit") else "implicit"
        empty_res = {
            "window": window,
            "start_date": None,
            "end_date": None,
            "view_currency": view_currency,
            "cash_mode": empty_mode,
            "resolved_cash_mode": empty_mode,
            "has_explicit_cash_flows": False,
            "curves": [],
            "attribution": {},
            "kpis": {},
            "what_if": {},
            "macro_freshness": get_macro_freshness_status(),
        }
        return jsonify(sanitize_for_json(empty_res))

    try:
        res = analytics.slice_and_rebase(
            window=window,
            start_date=start_date,
            end_date=end_date,
            view_currency=view_currency,
            benchmarks=benchmarks,
            cash_mode=cash_mode,
        )

        if "_cached_json_bytes" not in res:
            series_clean = res.get("series_clean")
            if series_clean is None:
                series_clean = sanitize_for_json(res["series"])
            out_payload = {
                "window": res["window"],
                "start_date": res["start_date"],
                "end_date": res["end_date"],
                "view_currency": res["view_currency"],
                "cash_mode": res.get("cash_mode", cash_mode),
                "resolved_cash_mode": res.get("resolved_cash_mode", res.get("cash_mode", cash_mode)),
                "has_explicit_cash_flows": bool(res.get("has_explicit_cash_flows", has_explicit_cash_flows)),
                "curves": series_clean,
                "kpis": sanitize_for_json(res["kpis"]),
                "attribution": sanitize_for_json(res["attribution"]),
                "what_if": sanitize_for_json(res["what_if"]),
                "macro_freshness": get_macro_freshness_status(),
            }
            res["_cached_json_bytes"] = json.dumps(out_payload, allow_nan=False)
        return Response(res["_cached_json_bytes"], mimetype="application/json")
    except ValueError as e:
        return jsonify({"error": f"Invalid analytics parameters: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Analytics calculation failed: {str(e)}"}), 500


if __name__ == '__main__':
    debug_mode = os.getenv("FLASK_DEBUG", "").strip().lower() in ("1", "true", "yes")
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=debug_mode)
