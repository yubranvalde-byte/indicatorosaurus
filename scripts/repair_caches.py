#!/usr/bin/env python3
"""
repair_caches.py
================
Standalone opt-in maintenance utility for repairing local Parquet caches:
  1. Detects and surgically heals 100x Agorot/ILS jumps in TASE (`.TA`) tickers
     (e.g., `PEAX.TA` 13-day `0.08 ILS` drop from `2026-04-29` to `2026-05-15`).
  2. Detects and purges recycled/discontinuous post-bankruptcy OTC `'Q'` rows
     (e.g., `LAZRQ` 94 rows cloned byte-for-byte from `LAZR` at `$25.87–$50.60`).
  3. Reports `fx_cpi_cache.parquet` staleness and CBS CPI activation day transitions;
     refreshes macro data from BoI/CBS ONLY when invoked with both `--apply` and `--refresh-macro`.

Default mode is strictly read-only (`--dry-run`, zero file writes, zero network calls).
"""

import argparse
from datetime import datetime
import os
import shutil
import sys
import numpy as np
import pandas as pd

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)
CORE_LOGIC_DIR = os.path.join(PROJECT_ROOT, "core_logic")

for _p in (CORE_LOGIC_DIR, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import price_resolver  # noqa: E402

DEFAULT_LEDGER_PATH = os.path.join(PROJECT_ROOT, "data", "portfolio_transactions.parquet")
OTC_DISCONTINUITY_GAP_DAYS = 14
OTC_JUMP_HIGH = 5.0
OTC_JUMP_LOW = 0.2


def _make_backup(path: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{path}.bak.{ts}"
    shutil.copy2(path, backup_path)
    return backup_path


def _find_contiguous_ranges(dates: pd.Series) -> list[str]:
    if dates.empty:
        return []
    sorted_dts = sorted(pd.to_datetime(dates).dt.normalize().unique())
    ranges = []
    start_dt = prev_dt = sorted_dts[0]
    for dt in sorted_dts[1:]:
        if (dt - prev_dt).days <= 5:
            prev_dt = dt
        else:
            ranges.append(f"{start_dt.date()}..{prev_dt.date()}" if start_dt != prev_dt else f"{start_dt.date()}")
            start_dt = prev_dt = dt
    ranges.append(f"{start_dt.date()}..{prev_dt.date()}" if start_dt != prev_dt else f"{start_dt.date()}")
    return ranges


def repair_price_cache(price_df: pd.DataFrame, ledger_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Analyze and repair `.TA` 100x scaling glitches and recycled OTC `'Q'` rows.
    Returns `(repaired_df, report_dict)` without mutating the input DataFrame.
    """
    df = price_df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce").astype("float64")
    df = df.sort_values(["Ticker", "Date"], kind="mergesort").reset_index(drop=True)

    tase_repairs = []
    otc_purges = []
    drop_indices = set()

    # 1. Heal 100x Agorot/ILS discontinuities in .TA tickers
    ta_tickers = sorted(t for t in df["Ticker"].unique() if t.endswith(".TA"))
    for t in ta_tickers:
        mask = df["Ticker"] == t
        g = df.loc[mask]
        orig_close = g["Close"].copy()
        healed_close, n_healed = price_resolver._heal_tase_100x_discontinuities(orig_close)
        if n_healed > 0:
            changed_mask = ~np.isclose(
                orig_close.to_numpy(dtype="float64"),
                healed_close.to_numpy(dtype="float64"),
                rtol=1e-9,
                atol=1e-12,
                equal_nan=True,
            )
            changed_idx = g.index[changed_mask]
            df.loc[changed_idx, "Close"] = healed_close.loc[changed_idx].to_numpy(dtype="float64")
            tase_repairs.append({
                "ticker": t,
                "bars_healed": int(len(changed_idx)),
                "date_ranges": _find_contiguous_ranges(g.loc[changed_idx, "Date"]),
                "before_min": float(orig_close.loc[changed_idx].min()),
                "before_max": float(orig_close.loc[changed_idx].max()),
                "after_min": float(df.loc[changed_idx, "Close"].min()),
                "after_max": float(df.loc[changed_idx, "Close"].max()),
            })

    # 2. Purge recycled / discontinuous OTC 'Q' rows
    tx_by_ticker = {}
    if ledger_df is not None and not ledger_df.empty and {"date", "ticker", "price"}.issubset(ledger_df.columns):
        l_df = ledger_df.copy()
        l_df["date"] = pd.to_datetime(l_df["date"]).dt.tz_localize(None).dt.normalize()
        l_df["ticker"] = l_df["ticker"].astype(str).str.upper().str.strip()
        l_df["price"] = pd.to_numeric(l_df["price"], errors="coerce").astype("float64")
        for sym, grp in l_df.groupby("ticker"):
            tx_by_ticker[sym] = grp.dropna(subset=["date", "price"]).sort_values("date")

    q_tickers = sorted(t for t in df["Ticker"].unique() if price_resolver._is_otc_q_ticker(t))
    for q_t in q_tickers:
        g = df.loc[df["Ticker"] == q_t].sort_values("Date")
        if g.empty:
            continue

        base_t = q_t[:-1]
        base_g = df.loc[df["Ticker"] == base_t].sort_values("Date")
        base_map = (
            dict(zip(base_g["Date"], base_g["Close"]))
            if not base_g.empty
            else {}
        )

        is_clone = g.apply(
            lambda r: (r["Date"] in base_map) and bool(np.isclose(r["Close"], base_map[r["Date"]], rtol=1e-5, atol=1e-8)),
            axis=1,
        )
        authentic_g = g.loc[~is_clone]
        purged_idx = set()
        reasons = []

        if authentic_g.empty:
            # Rule B: zero authentic rows and cloned rows match base_t -> unanchored recycle
            if bool(is_clone.any()):
                clone_idx = g.index[is_clone].tolist()
                purged_idx.update(clone_idx)
                reasons.append(f"unanchored clone of {base_t} ({len(clone_idx)} exact matching row(s))")
        else:
            # Rule A: authentic rows exist -> purge clones on/after earliest authentic date
            # and any post-gap discontinuous segment after authentic rows
            earliest_auth_dt = authentic_g["Date"].min()
            post_auth_clones = g.index[is_clone & (g["Date"] >= earliest_auth_dt)].tolist()
            if post_auth_clones:
                purged_idx.update(post_auth_clones)
                reasons.append(f"post-OTC clone of {base_t} ({len(post_auth_clones)} row(s) >= {earliest_auth_dt.date()})")

            surv = g.loc[~g.index.isin(purged_idx)].sort_values("Date")
            if len(surv) >= 2:
                gaps = (surv["Date"] - surv["Date"].shift(1)).dt.days.fillna(0.0)
                ratios = surv["Close"] / surv["Close"].shift(1)
                jump_pos = np.flatnonzero(
                    (gaps.to_numpy() > OTC_DISCONTINUITY_GAP_DAYS)
                    & ((ratios.to_numpy() > OTC_JUMP_HIGH) | (ratios.to_numpy() < OTC_JUMP_LOW))
                )
                for pos in jump_pos:
                    jump_dt = surv.iloc[pos]["Date"]
                    if jump_dt > earliest_auth_dt:
                        seg_idx = surv.iloc[pos:].index.tolist()
                        purged_idx.update(seg_idx)
                        reasons.append(
                            f"post-gap discontinuity ({int(gaps.iloc[pos])}d gap, {ratios.iloc[pos]:.2f}x) from {jump_dt.date()}"
                        )
                        break

        # Rule C: ledger distressed-price cross-check (e.g., LAZRQ sold at $0.15 -> $50.60 6m later)
        if q_t in tx_by_ticker:
            tx_g = tx_by_ticker[q_t]
            distressed = tx_g[(tx_g["price"] > 0.0) & (tx_g["price"] <= 1.0)]
            if not distressed.empty:
                last_dist = distressed.iloc[-1]
                dist_dt = last_dist["date"]
                dist_px = float(last_dist["price"])
                rem = g.loc[~g.index.isin(purged_idx)]
                recycled_mask = ((rem["Date"] - dist_dt).dt.days > 30) & (rem["Close"] > (dist_px * OTC_JUMP_HIGH))
                rec_idx = rem.index[recycled_mask].tolist()
                if rec_idx:
                    purged_idx.update(rec_idx)
                    reasons.append(
                        f"ledger distressed-price mismatch (>5x ${dist_px:.2f} from {dist_dt.date()}, {len(rec_idx)} row(s))"
                    )

        if purged_idx:
            drop_indices.update(purged_idx)
            p_sub = g.loc[sorted(purged_idx)]
            otc_purges.append({
                "ticker": q_t,
                "base_ticker": base_t,
                "rows_purged": int(len(p_sub)),
                "date_range": f"{p_sub['Date'].min().date()}..{p_sub['Date'].max().date()}",
                "price_min": float(p_sub["Close"].min()),
                "price_max": float(p_sub["Close"].max()),
                "reasons": reasons,
            })

    if drop_indices:
        df = df.drop(index=sorted(drop_indices)).reset_index(drop=True)

    report = {
        "rows_before": int(len(price_df)),
        "rows_after": int(len(df)),
        "tase_repairs": tase_repairs,
        "otc_purges": otc_purges,
        "changed": bool(tase_repairs or otc_purges),
    }
    return df, report


def inspect_or_refresh_macro(macro_path: str, apply: bool, backup: bool, refresh_macro: bool) -> dict:
    """Inspect macro Parquet cache staleness and optionally refresh it when `--apply --refresh-macro` are set."""
    today = price_resolver._today()
    info = {
        "path": macro_path,
        "exists": os.path.exists(macro_path),
        "rows": 0,
        "min_date": None,
        "max_date": None,
        "stale_days": None,
        "cpi_change_days": {},
        "refreshed": False,
        "backup_path": None,
    }

    if info["exists"]:
        m_df = pd.read_parquet(macro_path, engine="pyarrow")
        m_df["Date"] = pd.to_datetime(m_df["Date"]).dt.tz_localize(None).dt.normalize()
        m_df = m_df.sort_values("Date").reset_index(drop=True)
        info["rows"] = int(len(m_df))
        if not m_df.empty:
            max_dt = m_df["Date"].max()
            info["min_date"] = str(m_df["Date"].min().date())
            info["max_date"] = str(max_dt.date())
            info["stale_days"] = max(0, int((today - max_dt).days))
            cpi_changes = m_df.loc[m_df["IL_CPI"].diff().fillna(0.0) != 0.0, "Date"]
            vc = cpi_changes.dt.day.value_counts().sort_index()
            info["cpi_change_days"] = {int(k): int(v) for k, v in vc.items()}

    if apply and refresh_macro:
        if backup and info["exists"]:
            info["backup_path"] = _make_backup(macro_path)
        fresh_df = price_resolver._build_macro_calendar_dataset(today)
        price_resolver._atomic_write_parquet(fresh_df.reset_index(), macro_path)
        info["refreshed"] = True
        info["rows"] = int(len(fresh_df))
        info["min_date"] = str(fresh_df.index.min().date())
        info["max_date"] = str(fresh_df.index.max().date())
        info["stale_days"] = 0
        cpi_changes = fresh_df.index[fresh_df["IL_CPI"].diff().fillna(0.0) != 0.0]
        vc = pd.Series(cpi_changes.day).value_counts().sort_index()
        info["cpi_change_days"] = {int(k): int(v) for k, v in vc.items()}

    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and repair AlphaQuant local Parquet caches (read-only --dry-run by default)."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Report anomalies without modifying files (default).")
    mode_group.add_argument("--apply", action="store_true", help="Apply detected repairs to the target cache file(s).")
    parser.add_argument("--backup", action="store_true", help="Create a timestamped backup before modifying files.")
    parser.add_argument("--price-cache", default=price_resolver.PORTFOLIO_CACHE_PATH, help="Path to price cache Parquet.")
    parser.add_argument("--macro-cache", default=price_resolver.FX_CPI_CACHE_PATH, help="Path to macro cache Parquet.")
    parser.add_argument(
        "--ledger",
        default=DEFAULT_LEDGER_PATH,
        help="Optional read-only ledger Parquet path for OTC cross-check (empty string disables).",
    )
    parser.add_argument(
        "--refresh-macro",
        action="store_true",
        help="Refresh macro cache from BoI/CBS (executes network fetch ONLY with --apply).",
    )
    args = parser.parse_args(argv)

    do_apply = bool(args.apply)
    mode_label = "APPLY" if do_apply else "DRY-RUN"
    print(f"=== AlphaQuant Cache Repair Utility [{mode_label}] ===")

    # ── Price Cache ───────────────────────────────────────────────────────────
    print(f"\n[Price Cache] {args.price_cache}")
    if not os.path.exists(args.price_cache):
        print("  File not found; skipping price cache.")
    else:
        price_df = pd.read_parquet(args.price_cache, engine="pyarrow")
        ledger_df = None
        if args.ledger and os.path.exists(args.ledger):
            try:
                ledger_df = pd.read_parquet(args.ledger, engine="pyarrow")
            except Exception as e:
                print(f"  [WARNING] Could not read ledger cross-check ({args.ledger}): {e}")

        repaired_df, report = repair_price_cache(price_df, ledger_df=ledger_df)
        print(f"  Rows: {report['rows_before']} -> {report['rows_after']}")

        if report["tase_repairs"]:
            print(f"  TASE 100x scaling anomalies found ({len(report['tase_repairs'])} ticker(s)):")
            for item in report["tase_repairs"]:
                print(
                    f"    - {item['ticker']}: {item['bars_healed']} bar(s) in {item['date_ranges']} | "
                    f"before=[{item['before_min']:.4f}, {item['before_max']:.4f}] -> "
                    f"after=[{item['after_min']:.4f}, {item['after_max']:.4f}]"
                )
        else:
            print("  TASE 100x scaling anomalies: 0")

        if report["otc_purges"]:
            print(f"  Recycled/discontinuous OTC 'Q' rows found ({len(report['otc_purges'])} ticker(s)):")
            for item in report["otc_purges"]:
                print(
                    f"    - {item['ticker']} (base {item['base_ticker']}): purge {item['rows_purged']} row(s) "
                    f"[{item['date_range']}] price=[{item['price_min']:.4f}, {item['price_max']:.4f}] | "
                    f"reasons={'; '.join(item['reasons'])}"
                )
        else:
            print("  Recycled/discontinuous OTC 'Q' rows: 0")

        if do_apply and report["changed"]:
            if args.backup:
                bak_path = _make_backup(args.price_cache)
                print(f"  Backup created: {bak_path}")
            price_resolver._atomic_write_parquet(repaired_df, args.price_cache)
            print("  [APPLIED] Repaired price cache written atomically.")
        elif do_apply:
            print("  [NO-OP] Price cache already clean; file untouched.")
        else:
            print("  [DRY-RUN] No price cache changes written.")

    # ── Macro Cache ───────────────────────────────────────────────────────────
    print(f"\n[Macro Cache] {args.macro_cache}")
    macro_info = inspect_or_refresh_macro(
        args.macro_cache,
        apply=do_apply,
        backup=bool(args.backup),
        refresh_macro=bool(args.refresh_macro),
    )
    if not macro_info["exists"]:
        print("  File not found.")
    else:
        stale_flag = (
            macro_info["stale_days"] is not None
            and macro_info["stale_days"] > price_resolver.MAX_MACRO_STALE_DAYS
        )
        print(
            f"  Rows: {macro_info['rows']} | Range: {macro_info['min_date']}..{macro_info['max_date']} | "
            f"Stale: {macro_info['stale_days']} day(s) (limit={price_resolver.MAX_MACRO_STALE_DAYS}d, "
            f"exceeded={stale_flag})"
        )
        print(f"  IL_CPI transition day-of-month counts: {macro_info['cpi_change_days']}")
        if 15 in macro_info["cpi_change_days"]:
            print("  [NOTE] Legacy day-15 CPI transitions detected; run with --apply --refresh-macro to rebuild on day 16.")
    if macro_info["backup_path"]:
        print(f"  Backup created: {macro_info['backup_path']}")
    if macro_info["refreshed"]:
        print("  [APPLIED] Macro cache refreshed from BoI/CBS and written atomically.")
    elif args.refresh_macro and not do_apply:
        print("  [DRY-RUN] --refresh-macro ignored in dry-run mode (zero network calls made).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
