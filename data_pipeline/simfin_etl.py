#!/usr/bin/env python3
"""
simfin_etl.py — SimFin Bulk CSV ETL Pipeline (AlphaQuant V3.3)

Transforms raw SimFin bulk CSV datasets (Income TTM, Cash Flow TTM, Balance Sheet Quarterly,
Daily Share Prices, Companies, Industries) into historical_fundamental_data.csv.

Maintains strict compliance with:
1. Pure Offline Mandate (No yfinance / network calls).
2. Zero Look-Ahead Bias (Matches fundamentals via Publish Date to price technicals).
3. No Data Spoofing (Preserves genuine NaN rather than coercing missing values to 0.0).
4. Substituted ForwardPE with TrailingPE (Price / EPS_TTM).
"""

import os
import sys
import numpy as np
import pandas as pd

# Directory paths
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw_simfin")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "historical_fundamental_data.csv")

# Expected schema (+ Ticker header match)
FINAL_COLUMNS = [
    "Ticker", "GICS_Sector", "Quarter_End_Date", "Publish_Date",
    "TrailingPE", "EV_EBITDA", "FCFYield", "RevenueGrowth", "EPSGrowth",
    "GrossMargin", "OperatingMargin", "ROIC", "NetDebt_EBITDA", "ShareholderYield",
    "FiveYDivGrowth", "PayoutRatio", "Beta", "RSI", "PriceVs200SMA",
    "RelativeStrength", "CurrentRatio", "MarketCap", "EBITDA",
    "Total_Equity", "FCF", "EBIT", "Interest_Expense",
    "Filing_Price", "Shares", "NetDebt"
]

def safe_div(num, denom, default=np.nan):
    """Safely divide num by denom, handling zero, NaN, and Inf."""
    try:
        if denom is None or num is None or pd.isna(denom) or pd.isna(num):
            return default
        num_f = float(num)
        denom_f = float(denom)
        if denom_f == 0.0 or np.isinf(denom_f) or np.isnan(denom_f) or np.isnan(num_f):
            return default
        res = num_f / denom_f
        if np.isnan(res) or np.isinf(res):
            return default
        return res
    except Exception:
        return default

def _round_or_nan(val, digits: int):
    if val is None or pd.isna(val):
        return np.nan
    f = float(val)
    if not np.isfinite(f):
        return np.nan
    return round(f, digits)

def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's 14-day RSI using EWM."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    valid = avg_gain.notna() & avg_loss.notna()
    rsi = pd.Series(np.nan, index=prices.index, dtype=float)
    pos_loss = valid & (avg_loss > 0.0)
    zero_loss_gain = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    zero_loss_flat = valid & (avg_loss == 0.0) & (avg_gain == 0.0)
    rsi.loc[pos_loss] = 100.0 - (100.0 / (1.0 + avg_gain.loc[pos_loss] / avg_loss.loc[pos_loss]))
    rsi.loc[zero_loss_gain] = 100.0
    rsi.loc[zero_loss_flat] = 50.0
    return rsi

def load_raw_datasets():
    """Load raw SimFin bulk CSVs using ';' delimiter."""
    print("[ETL] Loading raw SimFin bulk CSV datasets...")
    
    comp_path = os.path.join(RAW_DIR, "us-companies.csv")
    ind_path = os.path.join(RAW_DIR, "industries.csv")
    inc_path = os.path.join(RAW_DIR, "us-income-ttm.csv")
    cf_path = os.path.join(RAW_DIR, "us-cashflow-ttm.csv")
    bs_path = os.path.join(RAW_DIR, "us-balance-quarterly.csv")
    prices_path = os.path.join(RAW_DIR, "us-shareprices-daily.csv")

    for path in [comp_path, ind_path, inc_path, cf_path, bs_path, prices_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required raw dataset missing: {path}")

    companies = pd.read_csv(comp_path, sep=";")
    industries = pd.read_csv(ind_path, sep=";")
    income = pd.read_csv(inc_path, sep=";")
    cashflow = pd.read_csv(cf_path, sep=";")
    balance = pd.read_csv(bs_path, sep=";")
    
    print("[ETL] Loading daily share prices (this may take a few seconds)...")
    prices = pd.read_csv(
        prices_path,
        sep=";",
        usecols=["Ticker", "Date", "Close", "Adj. Close", "Shares Outstanding"],
    )

    return companies, industries, income, cashflow, balance, prices

def build_sector_map(companies: pd.DataFrame, industries: pd.DataFrame) -> dict:
    """Map Ticker -> Standard GICS Sector (11 sectors) via IndustryId."""
    valid_comp = companies.dropna(subset=["Ticker"]).copy()
    comp_ind = valid_comp.merge(industries, on="IndustryId", how="left")
    
    def _map_gics(row):
        ind = str(row.get("Industry", "")).strip()
        sec = str(row.get("Sector", "Other")).strip()
        if ind in (
            "Online Media", "Entertainment", "Publishing", "Broadcasting",
            "Telecommunication Services", "Communication Services", "Advertising & Marketing Services"
        ):
            return "Communication Services"
        if sec == "Business Services":
            return "Industrials"
        if sec in ("Other", "nan", ""):
            return "Industrials"
        return sec

    comp_ind["GICS_Sector"] = comp_ind.apply(_map_gics, axis=1)
    return dict(zip(comp_ind["Ticker"].astype(str).str.strip().str.upper(), comp_ind["GICS_Sector"]))

def process_daily_prices(prices: pd.DataFrame, target_tickers=None):
    """
    Process daily share prices to compute technical indicators (RSI, 200SMA, Beta, RelativeStrength)
    indexed by Ticker and Date.
    """
    print("[ETL] Processing daily prices & technical indicators...")
    prices = prices.dropna(subset=["Ticker", "Date"]).copy()
    prices["Date"] = pd.to_datetime(prices["Date"])

    # Deduplicate ticker and date
    prices = prices.drop_duplicates(subset=["Ticker", "Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # Use Adj. Close if available, else Close; mask non-positive prices to NaN before pct_change
    prices["Price"] = prices["Adj. Close"].fillna(prices["Close"])
    prices.loc[prices["Price"] <= 0.0, "Price"] = np.nan
    prices = prices.dropna(subset=["Price"]).reset_index(drop=True)

    # Create price pivot table: Index = Date, Columns = Ticker
    price_pivot = prices.pivot(index="Date", columns="Ticker", values="Price")
    daily_ret = price_pivot.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    # Equal-weighted benchmark return (guard against extreme microcap tick outliers)
    clean_daily_ret = daily_ret.where((daily_ret > -0.99) & (daily_ret < 10.0))
    mkt_ret = clean_daily_ret.mean(axis=1)
    log_mkt = np.log1p(mkt_ret.where(mkt_ret > -0.99))
    mkt_cum_1y = np.expm1(log_mkt.rolling(252, min_periods=60).sum())
    mkt_var = mkt_ret.rolling(252, min_periods=60).var()

    del price_pivot, daily_ret, clean_daily_ret

    if target_tickers is not None:
        prices = prices[prices["Ticker"].isin(target_tickers)]

    processed_list = []

    for ticker, group in prices.groupby("Ticker"):
        group = group.sort_values("Date").copy().reset_index(drop=True)
        p = group["Price"]
        stk_ret = p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

        # 200-day SMA
        sma200 = p.rolling(200, min_periods=20).mean()
        group["PriceVs200SMA"] = p / sma200.where(sma200 > 0.0)

        # 14-day Wilder's RSI
        group["RSI"] = compute_rsi(p, period=14)

        # 1-year return
        stk_1y = p.pct_change(252, fill_method=None).replace([np.inf, -np.inf], np.nan)

        # Reindex market series to this ticker's dates
        m_cum_aligned = mkt_cum_1y.reindex(group["Date"]).values
        m_ret_aligned = mkt_ret.reindex(group["Date"]).values
        m_var_aligned = mkt_var.reindex(group["Date"]).values

        # Relative Strength (preserve NaN when history is insufficient)
        group["RelativeStrength"] = stk_1y.values - m_cum_aligned

        # Rolling 1Y covariance for Beta (preserve NaN when insufficient)
        s_ret_series = pd.Series(stk_ret.values, index=group["Date"])
        m_ret_series = pd.Series(m_ret_aligned, index=group["Date"])
        cov_series = s_ret_series.rolling(252, min_periods=60).cov(m_ret_series)
        var_series = pd.Series(m_var_aligned, index=group["Date"])

        valid_var = (var_series.values > 0.0) & np.isfinite(var_series.values)
        raw_beta = cov_series.values / np.where(valid_var, var_series.values, np.nan)
        group["Beta"] = raw_beta

        processed_list.append(group)

    df_prices = pd.concat(processed_list, ignore_index=True)
    return df_prices

def build_fundamental_panel(income: pd.DataFrame, cashflow: pd.DataFrame, balance: pd.DataFrame, sector_map: dict):
    """Merge financial statement tables on Ticker & Report Date."""
    print("[ETL] Merging income, cashflow, and balance sheet statements...")

    # Filter out empty Tickers
    income = income.dropna(subset=["Ticker"]).copy()
    cashflow = cashflow.dropna(subset=["Ticker"]).copy()
    balance = balance.dropna(subset=["Ticker"]).copy()

    # Format dates
    for df in [income, cashflow, balance]:
        df["Report Date"] = pd.to_datetime(df["Report Date"])
        df["Publish Date"] = pd.to_datetime(df["Publish Date"])

    # Deduplicate statement entries by Ticker and Report Date
    income = income.drop_duplicates(subset=["Ticker", "Report Date"], keep="last")
    cashflow = cashflow.drop_duplicates(subset=["Ticker", "Report Date"], keep="last")
    balance = balance.drop_duplicates(subset=["Ticker", "Report Date"], keep="last")

    # Merge statements (left-join balance sheet so tickers like AAPL/AMZN/TSLA are preserved)
    merged = income.merge(
        cashflow, on=["Ticker", "Report Date"], how="inner", suffixes=("_inc", "_cf")
    ).merge(
        balance, on=["Ticker", "Report Date"], how="left", suffixes=("", "_bs")
    )

    merged["has_bs"] = merged["Total Assets"].notna() | merged["Total Equity"].notna()
    merged["GICS_Sector"] = merged["Ticker"].astype(str).str.strip().str.upper().map(sector_map).fillna("Other")

    # Resolve Publish Date and clamp Effective_Publish_Date >= Report Date BEFORE merge_asof
    pub_inc = merged["Publish Date_inc"] if "Publish Date_inc" in merged.columns else pd.Series(pd.NaT, index=merged.index)
    pub_cf = merged["Publish Date_cf"] if "Publish Date_cf" in merged.columns else pd.Series(pd.NaT, index=merged.index)
    pub_fallback = pub_inc.fillna(pub_cf).fillna(merged["Report Date"] + pd.Timedelta(days=45))
    valid_inc = pub_inc.notna() & (pub_inc >= merged["Report Date"])
    valid_cf = pub_cf.notna() & (pub_cf >= merged["Report Date"])
    eff_pub = pub_fallback.where(~valid_cf, pub_cf).where(~valid_inc, pub_inc)
    merged["Effective_Publish_Date"] = pd.concat([merged["Report Date"], eff_pub], axis=1).max(axis=1)

    merged = merged.sort_values(["Ticker", "Report Date"]).reset_index(drop=True)
    return merged

def calculate_all_indicators(merged: pd.DataFrame, df_prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate 16 quantitative indicators and output base metrics."""
    print("[ETL] Calculating quantitative indicators and point-in-time metrics...")

    # Sort prices for merge_asof
    df_prices = df_prices.sort_values("Date")
    merged = merged.sort_values("Effective_Publish_Date")

    # Point-in-Time merge with prices as of Effective_Publish_Date
    pit_data = pd.merge_asof(
        merged,
        df_prices[["Ticker", "Date", "Price", "Close", "Shares Outstanding", "PriceVs200SMA", "RSI", "RelativeStrength", "Beta"]],
        left_on="Effective_Publish_Date",
        right_on="Date",
        by="Ticker",
        direction="backward"
    )

    rows = []

    # Group by Ticker for YoY growth rates and ticker-level peak eligibility gate
    for ticker, group in pit_data.groupby("Ticker"):
        group = group.sort_values("Report Date").copy().reset_index(drop=True)
        n = len(group)

        # Share count priority: Price table -> BS Diluted -> BS Basic -> Inc Diluted -> Inc Basic
        sh_price = group["Shares Outstanding"].values
        sh_bs_dil = group["Shares (Diluted)_bs"].values if "Shares (Diluted)_bs" in group.columns else (
            group["Shares (Diluted)"].values if "Shares (Diluted)" in group.columns else np.full(n, np.nan)
        )
        sh_bs_bas = group["Shares (Basic)_bs"].values if "Shares (Basic)_bs" in group.columns else (
            group["Shares (Basic)"].values if "Shares (Basic)" in group.columns else np.full(n, np.nan)
        )
        sh_inc_dil = group["Shares (Diluted)_inc"].values if "Shares (Diluted)_inc" in group.columns else np.full(n, np.nan)
        sh_inc_bas = group["Shares (Basic)_inc"].values if "Shares (Basic)_inc" in group.columns else np.full(n, np.nan)

        price = group["Price"].values
        filing_price = np.full(n, np.nan, dtype=float)
        shares = np.full(n, np.nan, dtype=float)
        mkt_cap_arr = np.full(n, np.nan, dtype=float)

        for i in range(n):
            p_val = price[i]
            if pd.notna(p_val) and float(p_val) > 0.0 and np.isfinite(float(p_val)):
                filing_price[i] = float(p_val)
            for cand in (sh_price[i], sh_bs_dil[i], sh_bs_bas[i], sh_inc_dil[i], sh_inc_bas[i]):
                if pd.notna(cand):
                    c_f = float(cand)
                    if c_f > 0.0 and np.isfinite(c_f):
                        shares[i] = c_f
                        break
            if np.isfinite(filing_price[i]) and np.isfinite(shares[i]):
                mkt_cap_arr[i] = filing_price[i] * shares[i]

        # Ticker-Level Peak Eligibility Gate ($100M peak MarketCap AND $1.00 peak Price):
        # Retains ALL valid quarters for qualifying tickers to eliminate zombie filings.
        peak_mc = float(np.nanmax(mkt_cap_arr)) if np.isfinite(mkt_cap_arr).any() else 0.0
        peak_px = float(np.nanmax(filing_price)) if np.isfinite(filing_price).any() else 0.0
        if peak_mc < 100_000_000.0 or peak_px < 1.00:
            continue

        has_bs = group["has_bs"].fillna(False).to_numpy(dtype=bool)
        rev = group["Revenue"].values
        op_inc = group["Operating Income (Loss)"].values
        net_inc = group["Net Income_inc"].values if "Net Income_inc" in group.columns else group["Net Income"].values
        gross_prof = group["Gross Profit"].values
        da_cf = group["Depreciation & Amortization_cf"].values if "Depreciation & Amortization_cf" in group.columns else np.full(n, np.nan)
        da_inc = group["Depreciation & Amortization_inc"].values if "Depreciation & Amortization_inc" in group.columns else np.full(n, np.nan)

        op_cf = group["Net Cash from Operating Activities"].values
        capex_raw = group["Change in Fixed Assets & Intangibles"].values  # Typically negative in SimFin
        div_paid_raw = group["Dividends Paid"].values  # Negative outflow in SimFin
        repurchase_raw = group["Cash from (Repurchase of) Equity"].values  # Negative outflow
        debt_repay_raw = group["Cash from (Repayment of) Debt"].values  # Negative outflow

        curr_assets = group["Total Current Assets"].values
        curr_liab = group["Total Current Liabilities"].values
        short_debt_raw = group["Short Term Debt"].values
        long_debt_raw = group["Long Term Debt"].values
        total_equity = group["Total Equity"].values
        total_assets = group["Total Assets"].values
        cash_eq_raw = group["Cash, Cash Equivalents & Short Term Investments"].values
        int_exp_raw = group["Interest Expense, Net"].values if "Interest Expense, Net" in group.columns else np.full(n, np.nan)

        report_dts = pd.to_datetime(group["Report Date"]).values
        dates = pd.to_datetime(group["Report Date"]).dt.strftime("%Y-%m-%d").values
        pub_dates = pd.to_datetime(group["Effective_Publish_Date"]).dt.strftime("%Y-%m-%d").values
        sectors = group["GICS_Sector"].values

        rsi_vals = group["RSI"].values
        beta_vals = group["Beta"].values
        p_sma_vals = group["PriceVs200SMA"].values
        rel_str_vals = group["RelativeStrength"].values

        div_outflow = np.array([
            -float(v) if (pd.notna(v) and float(v) < 0.0) else 0.0
            for v in div_paid_raw
        ], dtype=float)

        for i in range(n):
            fp = filing_price[i]
            sh = shares[i]
            mkt_cap = mkt_cap_arr[i]

            # Skip only unpriced rows (e.g. pre-IPO filings); indices stay intact for growth lookups
            if not (np.isfinite(mkt_cap) and mkt_cap > 0.0 and np.isfinite(fp) and fp > 0.0):
                continue

            # 1. TrailingPE (Filing_Price / EPS_TTM) — NaN when EPS_TTM <= 0
            eps_ttm = safe_div(net_inc[i], sh, default=np.nan)
            trailing_pe = safe_div(fp, eps_ttm, default=np.nan) if (pd.notna(eps_ttm) and eps_ttm > 0.0) else np.nan

            # 2. D&A & EBITDA (SimFin DA_cf is positive add-back; DA_inc is negative expense)
            da_val = np.nan
            if pd.notna(da_cf[i]) and np.isfinite(float(da_cf[i])) and float(da_cf[i]) >= 0.0:
                da_val = float(da_cf[i])
            elif pd.notna(da_inc[i]) and np.isfinite(float(da_inc[i])) and (-float(da_inc[i])) >= 0.0:
                da_val = -float(da_inc[i])

            if pd.isna(op_inc[i]):
                ebitda = np.nan
            elif pd.notna(da_val):
                ebitda = float(op_inc[i]) + da_val
            else:
                ebitda = float(op_inc[i])

            # Balance-sheet debt / cash (preserve NaN when balance sheet row is absent)
            if has_bs[i]:
                sd = float(short_debt_raw[i]) if pd.notna(short_debt_raw[i]) else 0.0
                ld = float(long_debt_raw[i]) if pd.notna(long_debt_raw[i]) else 0.0
                cash = float(cash_eq_raw[i]) if pd.notna(cash_eq_raw[i]) else 0.0
                tot_debt = sd + ld
                net_debt = tot_debt - cash
            else:
                tot_debt = np.nan
                cash = np.nan
                net_debt = np.nan

            # EV/EBITDA (preserve valid negative EV_EBITDA when EBITDA > 0 and EV < 0)
            if has_bs[i] and pd.notna(ebitda) and ebitda > 0.0:
                ev = mkt_cap + net_debt
                ev_ebitda = safe_div(ev, ebitda, default=np.nan)
            else:
                ev_ebitda = np.nan

            # 3. FCF & FCF Yield
            if pd.notna(op_cf[i]):
                capex_v = float(capex_raw[i]) if pd.notna(capex_raw[i]) else 0.0
                fcf = float(op_cf[i]) + capex_v
                fcf_yield = safe_div(fcf, mkt_cap, default=np.nan)
            else:
                fcf = np.nan
                fcf_yield = np.nan

            # 4 & 5. YoY Revenue Growth & EPS Growth via calendar-date match (365 +/- 45 days)
            prev_idx = -1
            best_dist = 1e9
            for j in range(i - 1, -1, -1):
                days_diff = (report_dts[i] - report_dts[j]) / np.timedelta64(1, "D")
                if days_diff > 410.0:
                    break
                if days_diff >= 320.0:
                    dist = abs(days_diff - 365.0)
                    if dist < best_dist:
                        best_dist = dist
                        prev_idx = j

            if prev_idx >= 0:
                if pd.notna(rev[i]) and pd.notna(rev[prev_idx]) and float(rev[prev_idx]) > 0.0:
                    rev_growth = safe_div(float(rev[i]) - float(rev[prev_idx]), float(rev[prev_idx]), default=np.nan)
                else:
                    rev_growth = np.nan

                # Use prior-year share count shares[prev_idx] so buybacks/dilution are captured
                eps_prev = safe_div(net_inc[prev_idx], shares[prev_idx], default=np.nan)
                if pd.notna(eps_ttm) and pd.notna(eps_prev) and abs(eps_prev) >= 1e-4:
                    eps_growth = safe_div(eps_ttm - eps_prev, abs(eps_prev), default=np.nan)
                else:
                    eps_growth = np.nan
            else:
                rev_growth = np.nan
                eps_growth = np.nan

            # 6. Gross Margin (preserve NaN when Gross Profit or Revenue missing/non-positive)
            if pd.notna(gross_prof[i]) and pd.notna(rev[i]) and float(rev[i]) > 0.0:
                gross_margin = safe_div(gross_prof[i], rev[i], default=np.nan)
            else:
                gross_margin = np.nan

            # 7. Operating Margin (preserve NaN when EBIT or Revenue missing/non-positive)
            if pd.notna(op_inc[i]) and pd.notna(rev[i]) and float(rev[i]) > 0.0:
                op_margin = safe_div(op_inc[i], rev[i], default=np.nan)
            else:
                op_margin = np.nan

            # 8. ROIC (NOPAT / strictly positive Invested Capital fallback chain)
            if has_bs[i] and pd.notna(op_inc[i]):
                nopat = float(op_inc[i]) * 0.79
                eq_val = float(total_equity[i]) if pd.notna(total_equity[i]) else np.nan
                ta_val = float(total_assets[i]) if pd.notna(total_assets[i]) else np.nan
                ic_net = (tot_debt + eq_val - cash) if pd.notna(eq_val) else np.nan
                ic_gross = (tot_debt + eq_val) if pd.notna(eq_val) else np.nan

                if pd.notna(ic_net) and ic_net > 0.0 and (pd.isna(ta_val) or ta_val <= 0.0 or ic_net >= 0.05 * ta_val):
                    inv_cap = ic_net
                elif pd.notna(ic_gross) and ic_gross > 0.0:
                    inv_cap = ic_gross
                elif pd.notna(ta_val) and ta_val > 0.0:
                    inv_cap = ta_val
                else:
                    inv_cap = np.nan

                roic = safe_div(nopat, inv_cap, default=np.nan)
            else:
                roic = np.nan

            # 9. Net Debt / EBITDA (eliminate sign inversion when EBITDA <= 0)
            if has_bs[i] and pd.notna(ebitda):
                if ebitda > 0.0:
                    net_debt_ebitda = safe_div(net_debt, ebitda, default=np.nan)
                elif net_debt > 0.0:
                    net_debt_ebitda = 99.0  # Unambiguous high-distress sentinel (> 15.0)
                else:
                    net_debt_ebitda = np.nan
            else:
                net_debt_ebitda = np.nan

            # 10. Shareholder Yield (-(Dividends + Repurchases + Debt Repayments) / MarketCap)
            d_v = float(div_paid_raw[i]) if pd.notna(div_paid_raw[i]) else 0.0
            r_v = float(repurchase_raw[i]) if pd.notna(repurchase_raw[i]) else 0.0
            dr_v = float(debt_repay_raw[i]) if pd.notna(debt_repay_raw[i]) else 0.0
            cash_returned = -(d_v + r_v + dr_v)
            sh_yield = safe_div(cash_returned, mkt_cap, default=np.nan)

            # 11. 3Y-5Y Annualized DPS CAGR via calendar-date lookup
            dps_curr = safe_div(div_outflow[i], sh, default=np.nan) if div_outflow[i] > 0.0 else np.nan
            five_y_div_growth = np.nan
            if pd.notna(dps_curr) and dps_curr > 0.0:
                best_j = -1
                best_days = 0.0
                for j in range(i):
                    days_diff = (report_dts[i] - report_dts[j]) / np.timedelta64(1, "D")
                    if 1050.0 <= days_diff <= 1871.0 and div_outflow[j] > 0.0 and np.isfinite(shares[j]) and shares[j] > 0.0:
                        best_j = j
                        best_days = days_diff
                        break
                if best_j >= 0:
                    yrs = best_days / 365.25
                    dps_old = div_outflow[best_j] / shares[best_j]
                    if dps_old > 0.0:
                        five_y_div_growth = (dps_curr / dps_old) ** (1.0 / yrs) - 1.0

            # 12. Payout Ratio (0.0 non-payer; -1.0 deficit dividend payer; ratio if NI > 0)
            if div_outflow[i] <= 0.0:
                payout_ratio = 0.0
            elif pd.isna(net_inc[i]):
                payout_ratio = np.nan
            elif float(net_inc[i]) > 0.0:
                payout_ratio = safe_div(div_outflow[i], float(net_inc[i]), default=np.nan)
            else:
                payout_ratio = -1.0

            # Base Filter: CurrentRatio (preserve NaN when BS missing or CurrLiab <= 0)
            if has_bs[i] and pd.notna(curr_assets[i]) and pd.notna(curr_liab[i]) and float(curr_liab[i]) > 0.0:
                current_ratio = float(curr_assets[i]) / float(curr_liab[i])
            else:
                current_ratio = np.nan

            eq_out = float(total_equity[i]) if (has_bs[i] and pd.notna(total_equity[i])) else np.nan
            int_exp_out = abs(float(int_exp_raw[i])) if pd.notna(int_exp_raw[i]) else np.nan

            row = {
                "Ticker": ticker,
                "GICS_Sector": sectors[i],
                "Quarter_End_Date": dates[i],
                "Publish_Date": pub_dates[i],
                "TrailingPE": _round_or_nan(trailing_pe, 4),
                "EV_EBITDA": _round_or_nan(ev_ebitda, 4),
                "FCFYield": _round_or_nan(fcf_yield, 6),
                "RevenueGrowth": _round_or_nan(rev_growth, 6),
                "EPSGrowth": _round_or_nan(eps_growth, 6),
                "GrossMargin": _round_or_nan(gross_margin, 6),
                "OperatingMargin": _round_or_nan(op_margin, 6),
                "ROIC": _round_or_nan(roic, 6),
                "NetDebt_EBITDA": _round_or_nan(net_debt_ebitda, 4),
                "ShareholderYield": _round_or_nan(sh_yield, 6),
                "FiveYDivGrowth": _round_or_nan(five_y_div_growth, 4),
                "PayoutRatio": _round_or_nan(payout_ratio, 6),
                "Beta": _round_or_nan(beta_vals[i], 4),
                "RSI": _round_or_nan(rsi_vals[i], 4),
                "PriceVs200SMA": _round_or_nan(p_sma_vals[i], 6),
                "RelativeStrength": _round_or_nan(rel_str_vals[i], 6),
                "CurrentRatio": _round_or_nan(current_ratio, 4),
                "MarketCap": _round_or_nan(mkt_cap, 2),
                "EBITDA": _round_or_nan(ebitda, 2),
                "Total_Equity": _round_or_nan(eq_out, 2),
                "FCF": _round_or_nan(fcf, 2),
                "EBIT": _round_or_nan(op_inc[i], 2),
                "Interest_Expense": _round_or_nan(int_exp_out, 2),
                "Filing_Price": _round_or_nan(fp, 4),
                "Shares": _round_or_nan(sh, 2),
                "NetDebt": _round_or_nan(net_debt, 2),
            }
            rows.append(row)

    df_out = pd.DataFrame(rows)
    return df_out

def main():
    print("=== AlphaQuant V3.3 — SimFin ETL Pipeline ===")
    try:
        companies, industries, income, cashflow, balance, prices = load_raw_datasets()
        sector_map = build_sector_map(companies, industries)
        merged_statements = build_fundamental_panel(income, cashflow, balance, sector_map)
        target_tickers = set(merged_statements["Ticker"].unique())
        df_prices = process_daily_prices(prices, target_tickers=target_tickers)
        df_final = calculate_all_indicators(merged_statements, df_prices)

        # Replace Inf/-Inf with NaN while preserving genuine missingness
        df_final = df_final.replace([np.inf, -np.inf], np.nan)

        # Ensure exact schema column order
        df_final = df_final[FINAL_COLUMNS]

        # Save to output file
        df_final.to_csv(OUTPUT_FILE, index=False)
        print(f" SUCCESS: Generated {len(df_final)} fundamental snapshot rows across {df_final['Ticker'].nunique()} tickers.")
        print(f" File saved to: {OUTPUT_FILE}")

    except Exception as e:
        print(f" ERROR: ETL Execution failed — {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
