# AlphaQuant V3.3 — Quantitative Equity Research, Backtesting & Portfolio Intelligence

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![C11 GCC](https://img.shields.io/badge/C11-GCC%20%7C%20Shared%20Lib-orange.svg)](https://gcc.gnu.org/)
[![Flask 3.x](https://img.shields.io/badge/Flask-3.x-green.svg)](https://flask.palletsprojects.com/)
[![PyArrow Parquet](https://img.shields.io/badge/Storage-Apache%20Parquet%20(Snappy)-4B8BBE.svg)](https://parquet.apache.org/)

AlphaQuant is a hybrid Python/Flask and C11 quantitative equity engine combining cross-sectional multi-factor screening, point-in-time (PIT) rolling backtesting, and a dual-currency (`USD` / `ILS`) portfolio accounting and Israeli capital gains tax engine. It is engineered to run within a **512 MB RAM** single-worker cloud container (`render.yaml`).

---

## 1. Executive Summary & Platform Capabilities

The platform operates across three primary capabilities served from a single zero-build bilingual (`EN` / `HE`) web interface and JSON REST API:

1. **Quantitative Equity Screener (`POST /api/calculate`)**
   - Ranks the offline US equity universe (`48,140` fundamental snapshot rows / `3,291` tickers) across **16 normalized financial indicators** mapped onto `[0, 100]`.
   - Applies vectorized global liquidity/solvency gatekeepers, strategy-specific knock-out gates, 270-day filing staleness filtering, and mark-to-market (MTM) multiple rescaling before scoring through an **80-byte C11 FFI kernel** (`libsortbuslines.so`, with a parity-matched vectorized NumPy fallback).
   - Pure offline runtime execution: no external network calls are made during `/api/calculate`.

2. **Historical Rolling Backtest Lab (`POST /api/backtest`)**
   - Executes chronological PIT drifting Buy-and-Hold simulations over `1y`, `3y`, `5y`, or `10y` windows using quarterly (`3m`) or semi-annual (`6m`) rebalance schedules.
   - Enforces strict filing visibility (`Effective_Date < t_k`), exact anchor-day tradability (`lag = 0`), PIT 20-day ADTV and technical indicator recomputation strictly from prices `<= t_k`, intra-quarter cash-freeze handling for delistings/halts, and one-way transaction cost modeling (`cost_bps`).
   - Benchmarks against `SPY` and reports CAPM Jensen's Alpha, excess return, arithmetic Sharpe, Beta, volatility, max drawdown, turnover, cost drag, and structured warning flags.

3. **Portfolio Intelligence & Israeli Tax Engine (`/api/portfolio/*`)**
   - Manages a persistent dual-currency (`USD` / `ILS`, including Tel Aviv Stock Exchange `.TA`) transaction ledger backed by atomic Snappy Parquet commits.
   - Computes FIFO tax lots, 3-bucket capital accounting with cross-currency cash sweeping, statutory Israeli capital gains tax (25% real tax with Section 88 inflationary exemption for gains and Supreme Court *Mozes* `ע"א 3555/15` / Section 92(a) rules for losses), loss carry-forward, dividend withholding (25%), and sequential FIFO-aware Tax-Loss Harvesting (TLH) candidates.
   - Reconstructs daily dual-currency trajectories for cash-flow-invariant TWR, MWR (XIRR via Newton-Raphson + bisection, and Modified Dietz), reconciled pre-friction ILS return attribution, multi-benchmark rebasing (up to 3 tickers), an after-tax What-If opportunity simulator, and **Portfolio Quant DNA** / GICS sector attribution bridged directly to the 16-factor C-FFI kernel.

---

## 2. System Architecture & Repository Map

### High-Level Architecture

```text
+-----------------------------------------------------------------------+
|  Browser SPA (frontend/templates/index.html — Zero-Build EN/HE RTL)   |
|  Tailwind CDN | Chart.js | Material Symbols | 6 AbortController Ch.   |
+-----------------------------------+-----------------------------------+
                                    | JSON / REST (<= 5 MB)
                                    v
+-----------------------------------------------------------------------+
|  Flask WSGI App (main.py -> api/main.py)                              |
|  CSP & Security Headers | ALPHAQUANT_ADMIN_TOKEN | JSON Error Layer   |
|  Thread-Safe Bounded LRU Result Cache (_calculate_result_cache: 16)   |
+-------------------+-----------------------------------+---------------+
                    |                                   |
        +-----------+-----------+           +-----------+-----------+
        v                       v           v                       v
+---------------+   +-------------------+   +------------------+   +------------------+
| Screener &    |   | Backtest Engine   |   | Portfolio Ledger |   | Portfolio        |
| Normalization |   | backtest_engine   |   | & Israeli Tax    |   | Analytics & DNA  |
| financial_    |   | .py               |   | portfolio_       |   | portfolio_       |
| module.py     |   |                   |   | ledger.py        |   | analytics.py     |
+-------+-------+   +---------+---------+   +--------+---------+   +--------+---------+
        |                     |                      |                      |
        | ctypes (80B ABI)    |                      +----------+-----------+
        v                     |                                 v
+---------------+             |                      +------------------+
| C11 Kernel    |             |                      | Price & Macro    |
| c_kernel/     |             |                      | Resolver         |
| libsortbus    |             |                      | price_resolver   |
| lines.so      |             |                      | .py (3-Tier)     |
| (or NumPy)    |             |                      +--------+---------+
+---------------+             |                               |
                              v                               v
        +---------------------------------------------------------------+
        |  Offline Data Lake & Snappy Parquet Caches (data/)            |
        |  raw_simfin/us-shareprices-daily.parquet (6.23M rows, 32 RG)  |
        |  historical_fundamental_data.csv | spy_historical.csv         |
        |  portfolio_price_cache.parquet   | fx_cpi_cache.parquet       |
        |  portfolio_transactions.parquet  | market_data.csv (fallback) |
        +---------------------------------------------------------------+
```

### Repository Map

```text
.
├── main.py                         # Root WSGI entry proxy (exposes api.main:app)
├── Makefile                        # Delegates build/clean to c_kernel/Makefile
├── build.sh                        # Render build script: pip install, C compile, Parquet check
├── render.yaml                     # Render blueprint (1 worker/thread, /healthz, env vars)
├── requirements.txt                # Pinned Python 3.9+ dependency ranges
├── ALPHAQUANT_AI_RULES.md          # Engineering & ABI constraints specification
├── api/
│   └── main.py                     # Flask app, routes, validation, auth, CSP, JSON errors
├── c_kernel/
│   ├── Makefile                    # GCC -O3 -std=c11 -fPIC -Wall -Wextra -> libsortbuslines.so
│   ├── stock.h                     # 80-byte Stock ABI struct + C11 _Static_assert checks
│   ├── financial_engine.h          # Public C API declarations
│   ├── financial_engine.c          # Overflow-safe dot product + qsort total-order comparator
│   └── libsortbuslines.so          # Prebuilt Linux ELF shared library (gitignored locally)
├── core_logic/
│   ├── financial_module.py         # Data caches, Parquet streamer, tech indicators, normalization, C-FFI
│   ├── backtest_engine.py          # PIT rolling drifting B&H backtester + KPIs + LRU cache
│   ├── price_resolver.py           # 3-tier price resolver, TASE/OTC guards, BoI FX & CBS CPI macro engine
│   ├── portfolio_ledger.py         # Atomic Parquet ledger, CSV importer, FIFO lots, Israeli tax & TLH
│   └── portfolio_analytics.py      # Daily matrix, TWR/XIRR/Dietz, attribution, What-If, Quant DNA
├── data_pipeline/
│   ├── simfin_etl.py               # Offline SimFin bulk CSV -> historical_fundamental_data.csv
│   ├── compress_prices_to_parquet.py # Converts/re-layouts daily prices into 200k-row Date-sorted Parquet
│   ├── fetch_spy_offline.py        # One-shot SPY benchmark downloader (yfinance -> spy_historical.csv)
│   └── fetch_static_data.py        # Legacy S&P 500 / Nasdaq-100 yfinance scraper (fallback market_data.csv)
├── data/
│   ├── historical_fundamental_data.csv      # Tracked offline PIT fundamental panel
│   ├── spy_historical.csv                   # Tracked SPY adjusted close history
│   ├── market_data.csv                      # Local fallback / metadata enrichment CSV (gitignored)
│   ├── portfolio_price_cache.parquet        # Tier-2 Snappy price cache (gitignored)
│   ├── fx_cpi_cache.parquet                 # Daily USD/ILS & IL_CPI macro cache (gitignored)
│   ├── portfolio_transactions.parquet       # Persistent FIFO ledger (gitignored)
│   └── raw_simfin/
│       ├── us-shareprices-daily.parquet     # Tracked Tier-1 32-row-group Parquet price lake
│       └── *.csv                            # Raw SimFin bulk exports (gitignored)
├── frontend/
│   └── templates/
│       └── index.html              # Single-file zero-build bilingual SPA (~271 KB, 5,126 lines)
└── scripts/
    ├── verify_all.py               # Runs all 6 hermetic suites + SHA-256 live Parquet guard
    ├── _test_harness.py            # Temp-dir isolation, network tripwires, deterministic offline stubs
    ├── compile_c_engine.py         # Compiles C kernel (GCC / WSL), checks 80B ABI & C-vs-NumPy parity
    ├── run_rolling_backtest.py     # CLI backtest runner across presets/windows/filters
    ├── repair_caches.py            # Opt-in cache healer (--dry-run default, TASE/OTC/macro checks)
    ├── verify_price_resolver.py    # Price & macro resolver regression suite
    ├── verify_portfolio_ledger.py  # FIFO, CSV split folding, Israeli tax & TLH regression suite
    ├── verify_portfolio_analytics.py # TWR, XIRR, cash sweep, attribution, What-If & OTC suite
    ├── verify_portfolio_api.py     # Portfolio REST endpoints, SLA & RFC-8259 suite
    ├── verify_screener_backtest_etl.py # ETL invariants, /api/calculate, C-FFI parity & /api/backtest
    └── verify_security_ui_memory.py # Auth/CSP, XSS/i18n/JS gate, RSS/payload budget, Render config
```

> **Note:** `archive/`, `.audits/`, and `saurus_data/` are non-runtime historical/audit directories outside the serving path.

### 512 MB RAM Design Choices (Render)

- **Single-Worker WSGI:** `render.yaml` configures `--workers 1 --threads 1 --timeout 120` with `WEB_CONCURRENCY=1` to eliminate multi-process duplication of Pandas/Arrow heaps.
- **Arrow Memory Pool & Heap Reclamation:** `core_logic/financial_module.py` sets `pa.set_memory_pool(pa.system_memory_pool())`, `pa.set_cpu_count(1)`, and `pa.set_io_thread_count(1)` on import. `_release_arrow_memory()` calls `pa.default_memory_pool().release_unused()` and Linux `libc.malloc_trim(0)` after heavy operations.
- **Zero-RAM Footer Date Discovery:** `discover_parquet_max_date()` reads row-group footer statistics via `pq.ParquetFile.metadata` without decompressing data pages.
- **Zero-Pivot Row-Group Streaming:** `load_parquet_price_matrix()` reads `us-shareprices-daily.parquet` one 200k-row group at a time, maps tickers to column indices in C++ via `pyarrow.compute.index_in`, skips earlier row groups via min/max `Date` stats, and writes directly into `float32` NumPy arrays without calling `DataFrame.pivot()`.
- **1D Technical Cache:** `ensure_tech_cache()` precomputes 1D `latest_prices`, `adtv_series`, and `tech_map`, then immediately drops the 2D `price_df` and `volume_df` matrices (`None`).
- **Lazy Empty-Portfolio Bypass:** When the ledger is empty, `compute_portfolio_quant_dna()` returns neutral baseline output immediately without hydrating the fundamental universe or tech cache.
- **Bounded In-Memory Caches:**

| Cache | Location | Cap / TTL |
| :--- | :--- | :--- |
| `_LIVE_DATA_CACHE` | `financial_module.py` | 1 snapshot / 30m TTL |
| `_TECH_DATA_CACHE` | `financial_module.py` | 1D maps only / 30m TTL |
| `_calculate_result_cache` | `api/main.py` | LRU max `16` JSON responses |
| `_BACKTEST_DATA_CACHE` | `backtest_engine.py` | mtime-invalidated |
| `_BACKTEST_RESULT_CACHE` | `backtest_engine.py` | LRU max `16` results |
| `_PRICE_RESOLVER_CACHE` | `price_resolver.py` | LRU max `16` / 30m TTL |
| `_TIER3_NEGATIVE_CACHE` | `price_resolver.py` | LRU max `256` / 10m TTL |
| `_MACRO_RESOLVER_CACHE` | `price_resolver.py` | 1 continuous grid / 30m TTL |
| `_snapshot_cache` | `portfolio_ledger.py` | LRU max `16` / 5m TTL |
| `_cached_daily_series` | `portfolio_analytics.py` | LRU max `4` / 5m TTL |
| `_cached_slices` | `portfolio_analytics.py` | LRU max `8` / 5m TTL |
| `_cached_quant_dna` | `portfolio_analytics.py` | LRU max `4` / 5m TTL |
| `_UNIVERSE_DNA_CACHE['scores_by_weights']` | `portfolio_analytics.py` | LRU max `16` weight vectors / 30m TTL |

The regression suite (`scripts/verify_security_ui_memory.py`) enforces `RSS_CEILING_MB = 380.0` and `MAX_ANALYTICS_PAYLOAD_BYTES = 1_500_000`.

### Thread Safety & Atomic Persistence

- Shared locks guard runtime caches and disk writes: `_runtime_lock` (`api/main.py`), `_CACHE_LOCK` and `_DISK_WRITE_LOCK` (`price_resolver.py`), per-ledger `self._lock` (`portfolio_ledger.py`), per-analytics `self._lock` and `_DNA_CACHE_LOCK` (`portfolio_analytics.py`).
- All Parquet writes (`_atomic_write_parquet`, `PortfolioLedger._persist`) write Snappy Parquet to a unique temp file (`{target}.{pid}.{tid}.{uuid8}.tmp`) and commit via `os.replace()`.
- `PortfolioLedger._commit()` executes a full canonical FIFO replay **before** persisting; any validation failure (e.g., oversell) rolls back in-memory state cleanly.
- Cached DataFrames are treated as immutable (`copy=True` by default for mutating callers; `_clone_backtest_result()` isolates backtest cache hits).

---

## 3. Data Provenance, ETL & Price/Macro Resolution

### Verified Offline Dataset Inventory

| Artifact | Rows | Tickers | Date Coverage | Schema / Layout Notes |
| :--- | ---: | ---: | :--- | :--- |
| `data/raw_simfin/us-shareprices-daily.parquet` | `6,225,077` | Full SimFin US | `2020-09-10` → `2025-08-14` | `70.1 MB`, **32** chronological row groups (`row_group_size=200_000`), sorted `(Date, Ticker)`, Snappy, `Ticker:large_string`, `Date:timestamp[us]`, `Close`/`Adj. Close`/`Volume:float32` |
| `data/historical_fundamental_data.csv` | `48,140` | `3,291` | `Quarter_End_Date`: `2020-09-30` → `2025-07-31`; `Publish_Date`: `2020-09-30` → `2026-06-22` | 30 columns across **11 GICS sectors**, persists `Publish_Date`, `Filing_Price`, `Shares`, `NetDebt`, `EBITDA` |
| `data/spy_historical.csv` | `3,670` | `1` (`SPY`) | `2012-01-03` → `2026-08-07` | `Date`, `SPY_Adj_Close` |
| `data/fx_cpi_cache.parquet` | `6,198` | Macro (`2` cols) | `2010-01-01` → `2026-12-20` | Continuous daily grid: `USD_ILS`, `IL_CPI` |
| `data/portfolio_price_cache.parquet` | `27,664` | `33` | `2023-05-15` → `2026-12-18` | Long format: `Date`, `Ticker`, `Close`, `Currency` |

### Offline ETL Pipeline (`data_pipeline/`)

- **`simfin_etl.py`**: Pure-offline transform of semicolon-delimited SimFin bulk CSVs (`us-companies.csv`, `industries.csv`, `us-income-ttm.csv`, `us-cashflow-ttm.csv`, `us-balance-quarterly.csv`, `us-shareprices-daily.csv`) into `data/historical_fundamental_data.csv`.
  - **PIT Integrity:** Resolves `Effective_Publish_Date` from Income/Cashflow `Publish Date` (fallback `Report Date + 45d`, clamped `>= Report Date`), then joins price/technical snapshots backward via `pd.merge_asof(..., direction="backward")`.
  - **Balance Sheet Preservation:** Left-joins quarterly balance sheet (`how="left"`) so equities lacking balance-sheet rows are retained with genuine `NaN` values rather than dropped or coerced to `0.0`.
  - **Upstream Peak Eligibility Gate:** Drops only tickers whose historical peak `MarketCap < $100M` or peak `Price < $1.00`. (Stricter `$1B` / `$5.00` / `$5M` ADTV gates run dynamically at screening/backtest time.)
  - **Key Factor Formulas:**
    - `TrailingPE = Filing_Price / EPS_TTM` (`NaN` when `EPS_TTM <= 0`).
    - `EV_EBITDA = (MarketCap + NetDebt) / EBITDA` (requires balance sheet and `EBITDA > 0`; negative EV preserved).
    - `ROIC = (EBIT × 0.79) / InvestedCapital`, using fallback chain: `TotalDebt + Equity - Cash` (if `> 0` and `>= 5%` of `TotalAssets`) → `TotalDebt + Equity` → `TotalAssets`.
    - `NetDebt_EBITDA`: `NetDebt / EBITDA` when `EBITDA > 0`; encodes **`99.0` distress sentinel** when `EBITDA <= 0` and `NetDebt > 0`; `NaN` otherwise.
    - `ShareholderYield = -(Dividends + Repurchases + DebtRepayments) / MarketCap` (SimFin outflows are negative).
    - `FiveYDivGrowth`: 3Y–5Y annualized DPS CAGR (`1050 <= days_diff <= 1871`).
    - `PayoutRatio`: `0.0` (non-payer), `-1.0` (deficit payer: `Dividends > 0` and `NetIncome <= 0`), `Dividends / NetIncome` if `NetIncome > 0`.
    - `RevenueGrowth` / `EPSGrowth`: YoY calendar-date match (`365 ± 45` days; EPS uses prior-year share count).
- **`compress_prices_to_parquet.py`**: Converts raw `us-shareprices-daily.csv` (or re-layouts an existing Parquet file) sorted by `(Date, Ticker)`, `float32`, Snappy, `row_group_size=200_000`.
- **`fetch_spy_offline.py`**: Downloads `SPY` daily adjusted closes from `2012-01-01` via `yfinance` into `data/spy_historical.csv`.
- **`fetch_static_data.py`**: Legacy Wikipedia + `yfinance` scraper producing fallback `data/market_data.csv` (also used as optional metadata enrichment for company `LongName` / `Sector` in Quant DNA).

### Multi-Tier Price Resolution (`core_logic/price_resolver.py`)

`resolve_prices(tickers, start_date, end_date, allow_partial=False, local_only=False)` returns a continuous daily calendar DataFrame strictly forward-filled (`.ffill()`, never `.bfill()`):

1. **Tier 2 First (`data/portfolio_price_cache.parquet`)**: Fast compact Snappy Parquet query with PyArrow predicate pushdown plus latest observation `<= start_date` for partial windows.
2. **Tier 1 (`us-shareprices-daily.parquet` & `data/spy_historical.csv`)**: Only queried for US tickers not already covered by Tier 2. `SPY` is routed directly to `spy_historical.csv` to avoid scanning the 6.23M-row lake. Promoted slices are merged into Tier 2.
3. **Tier 3 External Fallback (Tiingo → lazy `yfinance`)**: Runs only when `local_only=False` for uncovered tickers or tail updates under a shared `20.0s` wall-clock deadline (`TIER3_REQUEST_BUDGET_SECONDS`) and a bounded negative cache (`600s` TTL, max `256` tickers).
   - **Coverage & Seam Guards:** Windows require `first <= start + 7d`, `last >= min(end, today) - 5d`, and no interior calendar gap `> 14` days (`MAX_INTERIOR_GAP_DAYS`). Incremental tail fetches overlap `7d`; discrepancies `> 0.5%` (`SEAM_DISCREPANCY_THRESHOLD`) trigger a full-history refresh.
   - **Precedence on Overlap:** Tier 3 (freshest) > Tier 1 > Tier 2.
   - **Unresolvable Tickers:** Raises `RuntimeError` unless `allow_partial=True` (used by ledger snapshots and analytics, where `fallback_execution_price()` supplies the latest trade price `<= as_of`).

#### TASE & OTC Edge-Case Protections
- **TASE (`.TA`) Agorot Normalization & 100× Regime Healing:** Quotes tagged `ILA` / `AGOROT` / `AG` are divided by `100.0`. `_heal_tase_100x_discontinuities()` detects consecutive 100× regime jumps (`35×–300×` ratios) and normalizes them to the dominant regime (or anchors to `reference_price` on incremental tails). Missing/unknown currency metadata falls back to dividing by `100.0` only when unanchored and `median > 2500.0`.
- **OTC Bankruptcy (`'Q'`) Ticker Splicing:** For 5-letter US tickers ending in `'Q'` (e.g., `LAZRQ`), `_filter_safe_otc_base_rows()` permits splicing pre-OTC history from the 4-letter base symbol (`LAZR`) **only** when authentic `'Q'` quotes exist, the seam gap is `<= 30` days, and the `base_last / otc_first` ratio is within `[0.2, 5.0]`. Written with `overwrite=False` so authentic `'Q'` quotes are never clobbered.

### Macro Engine (`USD_ILS` & `IL_CPI`)

- **`USD_ILS`**: Bank of Israel SDMX official representative rate (`RER_USD_ILS`).
- **`IL_CPI`**: Israel CBS general CPI (series `120010`), chain-linked across rotating base years (`link = mean(older_values_in_new_base_year) / 100.0`) and keyed strictly to its **activation date: the 16th of month `M + 1`** (*the known index* / `המדד הידוע`, since CBS publishes at 18:30 Israel time on the 15th, after TASE close).
- Reindexed onto a continuous daily calendar grid from `2010-01-01` via strict `.ffill()` in `data/fx_cpi_cache.parquet`.
- **Staleness Gating:** `MAX_MACRO_STALE_DAYS = 10`. Historical queries (`stale_days == 0`) never hit the network; gaps `<= 10d` forward-fill unless `REFRESH_MACRO_ONLINE=1`; gaps `> 10d` attempt a bounded online refresh unless `local_only=True` or `REFRESH_MACRO_ONLINE=0`, recording status exposed via `get_macro_freshness_status()`.

### Cache Maintenance (`scripts/repair_caches.py`)

Standalone opt-in CLI utility defaulting strictly to read-only `--dry-run` (zero writes, zero network calls):
- Detects/heals 100× Agorot/ILS regime discontinuities in `.TA` series.
- Detects/purges unanchored base-ticker clones, post-OTC clones, post-gap `> 14d` (`> 5×` / `< 0.2×`) jumps, and distressed-price ledger mismatches (`<= $1.00` tx followed by `> 5×` price `> 30d` later) for OTC `'Q'` symbols.
- Reports `fx_cpi_cache.parquet` staleness and legacy day-15 CPI transitions; refreshes from BoI/CBS **only** with both `--apply` and `--refresh-macro`.

---

## 4. Quantitative Screener, C-FFI Kernel & Backtesting Engine

### The 16 Quantitative Indicators (`INDICATOR_COLUMNS`)

| Index | Key | Pillar | Normalization Curve | Direction / Special Rules |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `TrailingPE` | Valuation | Global Sigmoid Z | Inverted (`lower is better`); missing or `<= 0` → `0.0` |
| `1` | `EV_EBITDA` | Valuation | Global Sigmoid Z | Inverted; `EBITDA <= 0` → `0.0`; missing BS (`NaN`) → `50.0` |
| `2` | `FCFYield` | Valuation | Global Sigmoid Z | Higher is better |
| `3` | `RevenueGrowth` | Growth | **Sector-Neutral** Sigmoid Z | Higher is better (fallback to global median/MAD) |
| `4` | `EPSGrowth` | Growth | **Sector-Neutral** Sigmoid Z | Higher is better (fallback to global median/MAD) |
| `5` | `GrossMargin` | Quality | Global Sigmoid Z | Higher is better |
| `6` | `OperatingMargin` | Quality | Global Sigmoid Z | Higher is better |
| `7` | `ROIC` | Quality | Global Sigmoid Z | Higher is better |
| `8` | `NetDebt_EBITDA` | Safety & Income | Global Sigmoid Z | Inverted; `>= 99.0` distress sentinel → `0.0`; `NaN` → `50.0` |
| `9` | `ShareholderYield` | Safety & Income | Global Sigmoid Z | Higher is better |
| `10` | `FiveYDivGrowth` | Safety & Income | Global Sigmoid Z | Higher is better |
| `11` | `PayoutRatio` | Safety & Income | **Goldilocks** Gaussian | `[0.35, 0.70]`, `σ_L=0.25, σ_R=0.20`; `<= 0` → `0.0`; `NaN` → `50.0` |
| `12` | `Beta` | Safety & Income | Global Sigmoid Z | Inverted (defensive low-volatility) |
| `13` | `RSI` | Momentum | **Goldilocks** Gaussian | `[45.0, 60.0]`, `σ_L=15.0, σ_R=10.0`; `NaN` → `50.0` |
| `14` | `PriceVs200SMA` | Momentum | Global Sigmoid Z | Higher is better |
| `15` | `RelativeStrength` | Momentum | Global Sigmoid Z | Higher is better (active-span excess return vs `SPY`) |

### Vectorized Normalization Equations (`core_logic/financial_module.py`)

Both normalizers run over NumPy arrays (`float64` intermediates → `float32` output), preserve genuine `NaN` as neutral `50.0`, and clip exponents to `[-87.0, 87.0]`.

**1. Piecewise Gaussian (`_vectorized_goldilocks` — `PayoutRatio` and `RSI` only):**

$$\text{Score}(x) = \begin{cases} 100 \cdot \exp\!\left(-\dfrac{(x - L)^2}{2\sigma_L^2}\right) & \text{if } x < L \\ 100.0 & \text{if } L \le x \le U \\ 100 \cdot \exp\!\left(-\dfrac{(x - U)^2}{2\sigma_R^2}\right) & \text{if } x > U \end{cases}$$

**2. Monotonic Robust Sigmoid Z-Score (`_vectorized_sigmoid` — remaining 14 indicators):**

$$Z_i = s \cdot \frac{x_i - \operatorname{Median}_{\text{ref}}}{\max\!\left(\operatorname{MAD}_{\text{ref}},\, 10^{-4}\right)}, \qquad \text{Score}(x_i) = \frac{100}{1 + e^{-1.5\, Z_i}}$$

where $\operatorname{MAD} = \operatorname{Median}(|x - \operatorname{Median}(x)|)$ (no `1.4826` rescaling factor), $s = -1$ for `LOWER_IS_BETTER` (`TrailingPE`, `EV_EBITDA`, `NetDebt_EBITDA`, `Beta`) and $+1$ otherwise. Baselines for `TrailingPE` exclude `<= 0`, `EV_EBITDA` excludes `EBITDA <= 0`, and `NetDebt_EBITDA` excludes `>= 99.0`.

### Mark-to-Market, Staleness, Gatekeepers & Strategy Profiles

- **Staleness Cutoff:** `STALENESS_MAX_DAYS = 270` relative to the offline Parquet max date (never wall-clock `datetime.now()`).
- **Vectorized MTM (`apply_mark_to_market_vectorized`):** Scales `MarketCap` and positive `TrailingPE` by `r = LatestPrice / Filing_Price`, recomputes `EV_EBITDA = (MarketCap_mtm + NetDebt) / EBITDA` when `EBITDA > 0`, and divides `FCFYield` and `ShareholderYield` by `r`.
- **Global Gatekeepers (`apply_early_pruning_vectorized`):**
  - `MarketCap >= $1B` (when both bounds omitted; `> 0.0` if only `max_market_cap` is set), `Price >= $5.00`, `20-day ADTV >= $5M`, and insolvency filter `!(NetDebt_EBITDA > 15.0)` (preserves `NaN`).
  - Bypassed when `skip_gatekeepers=True` (Portfolio Quant DNA scoring).
- **Strategy Knock-Out Gates & Rebalance Frequencies:**

| Strategy | Rebalance | `INTRINSIC_KNOCKOUTS` (pre-tech) | `DERIVED_KNOCKOUTS` (post-tech) | Preset Weights (`[0..15]`) |
| :--- | :---: | :--- | :--- | :--- |
| `deep-value` | `3m` | `FCFYield > 0`, `OperatingMargin > 0` | — | `[25,20,25, 0,5, 0,0,0, 15,10,0,0,0, 0,0,0]` |
| `hyper-growth` | `6m` | `RevenueGrowth > 0`, `GrossMargin > 0.20` | — | `[0,0,20, 25,25, 15,0,15, 0,0,0,0,0, 0,0,0]` |
| `momentum` | `3m` | — | `PriceVs200SMA > 1.0` | `[0,0,0, 10,10, 0,0,0, 0,0,0,0,0, 30,20,30]` |
| `income` | `3m` | `0 < PayoutRatio < 0.85`, `ShareholderYield > 0.015` | — | `[5,0,35, 0,0, 0,0,0, 10,20,15,10,0, 0,0,5]` |
| `quality` | `6m` | `ROIC > 0.08`, `CurrentRatio > 1.0` | — | `[15,10,20, 10,15, 10,10,10, 0,0,0,0,0, 0,0,0]` |
| `custom` (alias) | `3m` | None | None | User-supplied 16-element vector |

*(Note: `CurrentRatio` is a filter-only column and is never packed into the C struct.)*

### Technical Indicator Engine (`compute_vectorized_tech_series`)

Computed purely from prices `<= anchor_date` (last 260 trading sessions):
- **`RelativeStrength`**: Active-span excess return `(stk_ret_span - spy_ret_span)` from each ticker's first valid price to last valid price (min `20` trading days).
- **`PriceVs200SMA`**: Last valid price divided by 200-day SMA (min `20` valid observations).
- **`RSI`**: Wilder's 14-day EWM RSI (`α = 1/14`), carrying `prev_valid_px` across single-day gaps (min `14` valid deltas).
- **`Beta`**: OLS Beta over each ticker's jointly valid daily return overlap with `SPY` (min `20` observations, `s_yy > 1e-12`).

### C-FFI Kernel & NumPy Fallback Parity (`c_kernel/`)

**80-Byte ABI Contract (`c_kernel/stock.h` & `financial_module.py`):**

```c
#define MAX_TICKER_LEN  8
#define NUM_INDICATORS 16

typedef struct {
    char   ticker[MAX_TICKER_LEN];     // offset  0,  8 bytes (null-terminated ASCII)
    float  indicators[NUM_INDICATORS]; // offset  8, 64 bytes (pre-normalized 0-100)
    double final_score;                // offset 72,  8 bytes (weighted average 0-100)
} Stock;                               // sizeof(Stock) == 80 (_Static_assert enforced)
```

Python mirrors this with `ctypes.Structure` and aligned NumPy `STOCK_STRUCT_DTYPE` (`[('ticker', 'S8'), ('indicators', np.float32, (16,)), ('final_score', np.float64)]`, `align=True`), asserting `itemsize == 80` and offsets `(0, 8, 72)` on import.

- **Overflow-Safe Weighted Scoring (`compute_scores`):** Non-finite/negative weights are clamped to `0.0`. Positive weights are scaled by `max_w` before accumulation (`scaled_w[j] = clean_w[j] / max_w`) so extreme values (e.g., `1e308`) cannot overflow. If `max_w <= 0` or effective total weight `<= 1e-12`, all scores are set to `0.0`. Non-finite indicator values sanitize to `0.0`. Final score is `weighted_sum / scaled_total`.
- **Deterministic Sorting (`sort_stocks_by_score`):** Uses standard C `qsort` with a strict total-order comparator: `final_score` descending (`NaN` strictly last), tie-breaking by `strncmp(ticker, ..., MAX_TICKER_LEN)` ascending.
- **Collision-Free Key Packing (`run_financial_engine`):** Tickers that are non-ASCII or longer than 7 bytes receive unique 7-byte Base62 ASCII proxy keys (`~XXXXXX`), reserving all direct `<= 7`-byte ASCII tickers so byte index 7 is always `\0`. Full ticker names are restored after sorting, and ties are re-stabilized by the full ticker string ascending whenever proxy keys were used.
- **Cross-Platform Loading & Fallback:** Loads `libsortbuslines.dll` (Windows) or `libsortbuslines.so` (Linux). If no native library loads, runs an exact-parity vectorized NumPy fallback on the same 80-byte structured buffer using `np.lexsort((ticker_arr, neg_scores, is_nan))`.

### Rolling Backtest Methodology (`core_logic/backtest_engine.py`)

- **Windows:** `1y`, `3y`, `5y`, `10y` anchored to `min(max_price_date, max_spy_date)` (zero `datetime.now()` dependence). Window start clamps to the first trading day strictly after `>= 100` unique tickers have published filings, emitting `WINDOW_TRUNCATED` if shifted `> 7` days.
- **Legacy `tickers` Parameter Ignored:** Prevents live-snapshot tickers passed to `/api/backtest` from leaking into historical simulations.
- **Per-Anchor Rebalance (`t_k`):** Selects `Effective_Date < t_k` → latest filing per ticker → 270-day staleness filter → exact anchor-day close (`lag = 0`, no tail `ffill`) → trailing 20d PIT ADTV → rebalance-date MTM → PIT technicals → `normalize_stocks` → `run_financial_engine` → Top `10` tradable equities. Empty anchors hold 100% cash (`0.0%` return) and emit `EMPTY_QUARTER_CASH`.
- **Drifting Buy-and-Hold & Costs:** Equal-weights `1 / n_k` at `t_k` and drifts through `t_{k+1}`. Intra-quarter `.ffill()` (unbounded) freezes mid-quarter delistings at last traded cash value while preserving halt-reopen jumps. Turnover and one-way cost drag (`cost_bps` default `10.0`, API max `500.0`) compute from exact weight drift:
  $$\text{traded\_fraction} = \sum_i |w^{\text{target}}_i - w^{\text{drifted}}_i|, \qquad \text{one\_way\_TO} = \tfrac{1}{2}\!\left(\text{traded\_fraction} + |w^{\text{target}}_{\text{cash}} - w^{\text{drifted}}_{\text{cash}}|\right)$$
- **Backtest KPIs (`RISK_FREE_ANNUAL = 0.04`, `252` trading days / `365.25` calendar days):**
  - **CAGR:** $R_{\text{ann}} = \max(0.0001,\, E_{\text{last}})^{1 / Y_{\text{cal}}} - 1$
  - **Volatility:** $\sigma_{\text{ann}} = \operatorname{std}(r_p, \text{ddof}=1) \cdot \sqrt{252}$
  - **Arithmetic Sharpe:** $\text{Sharpe} = (\overline{r_p} \cdot 252 - 0.04) / \sigma_{\text{ann}}$
  - **Beta:** $\operatorname{Cov}(r_p, r_{\text{SPY}}) / \operatorname{Var}(r_{\text{SPY}})$
  - **CAPM Jensen's Alpha:** $\alpha = R_{\text{ann}} - \left(0.04 + \beta\,(R_{\text{SPY,ann}} - 0.04)\right)$ *(also returns simple `excess_return` = $R_{\text{ann}} - R_{\text{SPY,ann}}$)*
  - **Max Drawdown:** $\min_t \frac{E_t - \text{Peak}_t}{\text{Peak}_t}$; **Cost Drag (pp):** $(E_{\text{gross}} - E_{\text{net}}) \times 100$

---

## 5. Portfolio Accounting, Israeli Tax Engine & Analytics

### Transaction Ledger & CSV Importer (`core_logic/portfolio_ledger.py`)

- **Schema:** `tx_id`, `date` (`YYYY-MM-DD`, no future dates), `ticker` (allowlist `^[A-Z0-9][A-Z0-9.\-]{0,14}$`, or `CASH`), `tx_type` (`BUY`, `SELL`, `DIVIDEND`, `CASH_DEPOSIT`, `CASH_WITHDRAWAL`), `quantity > 0`, `price > 0`, `fee >= 0`, `currency` (`USD` | `ILS`; `.TA` enforced as `ILS`; `ILA`/`AGOROT`/`AG` divided by `100.0`), `notes`.
- **Canonical 7-Level Same-Day Ordering (`sort_transactions_chronologically`):**
  `0` `CASH_DEPOSIT` → `1` `DIVIDEND` → `2` cross-ticker `SELL` → `3` intraday round-trip `BUY` → `4` intraday round-trip `SELL` → `5` cross-ticker `BUY` → `6` `CASH_WITHDRAWAL`, tie-broken by `tx_id`.
- **Fractional Rounding Tolerance:** `ROUNDING_TOLERANCE = 1e-6` shares (`QTY_EPSILON = 1e-9`). Genuine oversells abort `_commit()`.
- **Schema-Adaptive CSV Importer (`import_csv`):**
  - Parses raw string inputs exclusively via `io.StringIO` unless `allow_file_path=True` or an `os.PathLike` is supplied.
  - Fuzzy case-insensitive header mapping (prefers `Trade Date` / `Execution Date` over `Date`, `Purchase Price` / `Trade Price` over `Price`, supports `tx_type` aliases like `BOT`, `SLD`, `DIV`, `DEP`, `WDR`, and date formats `YYYYMMDD`, `YYYY-MM-DD`, `YYYY/MM/DD`, `DD/MM/YYYY`).
  - **Pass A (Zero-Price Split Folding):** Detects brokerage split rows (`BUY` with `price == 0.0` or blank) chronologically. Full open lots scale in place (`Q * S`, `P / S`); **partially consumed lots** preserve the consumed slice untouched at original price/prorated fee and insert a post-split open sub-lot immediately after it.
  - **Pass B (Explicit Splits Only):** Heuristic `±22%` market-price split guessing is **disabled**. `align_pre_split_transactions()` is a pass-through unless explicit `split_events` are provided.
  - **Pass C (FIFO Validation & Diagnostics):** Validates open share quantities and returns `status` (`success` | `partial`), `imported_count`, `total_rows`, `skipped_count`, and per-line `skipped_rows`.

### 3-Bucket Capital Accounting & Cross-Currency Cash Sweep

Both `PortfolioLedger._replay()` and `PortfolioAnalytics.build_daily_series()` share `sweep_available_cash(avail_cash, cur, amount, fx)`:
- Outflows (`BUY` cost `Q*P + fee`, `CASH_WITHDRAWAL` debit `Q + fee`) consume **same-currency** available cash first, then sweep the **other currency** at spot `USD_ILS`, recording only the uncovered shortfall as new external `total_invested_capital` (or capping `withdrawn_capital` on insufficient withdrawal cash with a warning).
- Net `SELL` proceeds, net `DIVIDEND` payouts (`75%` after withholding minus fee), and `CASH_DEPOSIT` replenish `available_cash` (`>= 0.0`).
- **Consolidated Wealth & ROI:**
  $$\text{NAV}_t = \text{Holdings Market Value}_t + \text{Available Cash}_t$$
  $$\text{Total Wealth Created} = (\text{NAV}_t + \text{Withdrawn Capital}) - \text{Total Invested Capital}$$
  $$\text{ROI \%} = \frac{\text{Total Wealth Created}}{\text{Total Invested Capital}} \times 100$$

### Israeli Capital Gains Tax Engine (`compute_israeli_lot_tax`)

For each consumed FIFO lot slice (all amounts in `ILS`, `conv = FX` for `USD` assets and `1.0` for `ILS` assets):

$$\text{OriginalCost} = (Q \cdot P_{\text{buy}} + F_{\text{buy}}) \cdot \text{conv}_{\text{buy}}, \qquad \text{Proceeds} = (Q \cdot P_{\text{sell}} - F_{\text{sell}}) \cdot \text{conv}_{\text{sell}}$$

$$\text{RawRatio} = \begin{cases} \text{FX}_{\text{sell}} / \text{FX}_{\text{buy}} & \text{if USD asset} \\ \text{CPI}_{\text{sell}} / \text{CPI}_{\text{buy}} & \text{if ILS (.TA) asset} \end{cases}$$

- **Gains (`Proceeds >= OriginalCost`, Section 88):** Negative inflationary change never inflates taxable gain above nominal ILS gain:
  $$\text{InflationaryRatio} = \max(1.0,\, \text{RawRatio}), \quad \text{AdjustedCost} = \text{OriginalCost} \cdot \text{InflationaryRatio}$$
  - If $\text{Proceeds} \ge \text{AdjustedCost}$: $\text{RealGain} = \text{Proceeds} - \text{AdjustedCost}$, $\text{Exempt} = \text{AdjustedCost} - \text{OriginalCost}$.
  - Else: $\text{RealGain} = 0$, $\text{Exempt} = \text{Proceeds} - \text{OriginalCost}$.
- **Losses (`Proceeds < OriginalCost`, *Mozes* `ע"א 3555/15` / Section 92(a)):** FX depreciation / CPI deflation is non-deductible on capital losses:
  $$\text{InflationaryRatio} = \min(1.0,\, \text{RawRatio}), \quad \text{AdjustedCost} = \text{OriginalCost} \cdot \text{InflationaryRatio}, \quad \text{RealLoss} = \min(0,\, \text{Proceeds} - \text{AdjustedCost})$$
- **Annual Settlement (`tax_summary`):** Current-year real losses offset current-year real gains first, then carried-forward losses (`carry_forward_losses=True` default). Quiet years still emit rows when `loss_carry_in_ils > 0`. Tax is `25% × max(0, taxable_real_gain_ils)`. Dividends withhold a flat `25%` (`offset_dividends=False` default).
- **FIFO-Aware TLH Candidates (`snapshot`):** Walks open lots per ticker maintaining cumulative real PnL and running minimum (`min_cum_loss`). An underwater lot is actionable only when cumulative FIFO real PnL drops below `min_cum_loss`, allocating `harvestable_net_loss_ils`, `fifo_prior_gain_ils`, `immediate_tax_shield_ils` (`25%`), `ytd_tax_offset_ils`, and `carry_forward_shield_ils` sequentially against remaining YTD taxable gain.

### Time-Series Performance, Attribution & What-If (`core_logic/portfolio_analytics.py`)

- **Cash Modes (`cash_mode`):** `auto` selects `explicit` if any `CASH_DEPOSIT` / `CASH_WITHDRAWAL` exists, else `implicit` (values invested equity only; un-reinvested sales and dividends act as withdrawals).
- **Time-Weighted Return (TWR) & Slice-Invariant Local-FX TWR:**
  $$r_t = \frac{V_t - V_{t-1} - CF_t}{V_{t-1} + \text{inflow}_t}, \qquad R_{\text{TWR},t} = \prod_{k=0}^{t}(1 + r_k) - 1$$
  $$V^{\text{reval}}_{t-1} = V_{t-1} + U_{t-1}\cdot(\text{FX}_t - \text{FX}_{t-1}), \qquad r_t^{\text{local}} = \frac{V_t - V^{\text{reval}}_{t-1} - CF_t}{V^{\text{reval}}_{t-1} + \text{inflow}_t}$$
- **MWR (XIRR & Modified Dietz):** XIRR solves $\sum_k CF_k / (1+r)^{(d_k-d_0)/365} = 0$ via Newton-Raphson (`80` iters) with bracketed bisection fallback over `[-0.999, 100.0]`. Modified Dietz anchors to the first positive cash flow when `V_start <= 1e-9`.
- **Reconciled ILS Attribution Waterfall:** Uses pre-friction TWR (`twr_cum_ils_gross`, `twr_cum_const_fx_gross`) to prevent double-counting fees and dividend withholding:
  $$\text{Gross ILS TWR} = \text{Pure Asset Return} + \text{FX Impact}$$
  $$\text{Net After-Tax TWR} = \text{Gross ILS TWR} + \text{Fee/Withholding Drag} - \frac{\Delta \text{Realized CGT} + \Delta \text{Unrealized CGT}}{\text{Capital Base}_{\text{Dietz}}}$$
- **Window Presets & Multi-Benchmark What-If Simulator:** `1M`, `3M`, `6M`, `YTD`, `1Y`, `3Y`, `5Y`, `ALL`, or `CUSTOM` (`[start_date, end_date]`). Rebases portfolio and up to `3` benchmarks to `0.0%` (index `100.0`). What-If tracks fractional benchmark shares driven strictly by mode-consistent external inflows/withdrawals (internal stock rotations do not liquidate benchmark units), maintains **synthetic FIFO Section 88 tax lots** on each benchmark, and reports `benchmark_xirr_pct`, `after_tax_terminal_benchmark_nav`, `after_tax_terminal_portfolio_nav`, and `after_tax_excess_value`.
- **Currency-Aware Risk KPIs:** `RISK_FREE_RATES = {"USD": 0.04, "ILS": 0.0425}`. Annualization is gated on `n_cal_days >= 30` (otherwise `None`). Uses trading-day masks (`252` for US Mon–Fri or TASE Sun–Thu; `252 × 6/5` for mixed Sun–Fri). Cross-calendar Beta (US vs TASE) compounds returns to `W-THU` weekly periods (fallback to jointly active-day segments). Closed-trade win rate and payoff ratio group realized lots by `sell_tx_id` in the active `view_currency`.

### Portfolio Quant DNA & GICS Sector Attribution

`compute_portfolio_quant_dna()` bridges holdings into the 80-byte C-FFI kernel with `skip_gatekeepers=True`:
- Classifies each holding as `COVERED_EQUITY`, `ETF` (`KNOWN_ETF_TICKERS`), `TASE_EQUITY` (`.TA`), or `UNCOVERED_EQUITY`.
- Computes `factor_coverage_equity_pct` and `factor_coverage_nav_pct`, re-normalizing factor weights strictly across covered equities so ETFs/TASE holdings never dilute scores toward zero.
- Scores 5 composite pillars (`Valuation`, `Growth`, `Quality`, `Safety & Income`, `Momentum`) against a **Market-Cap-Weighted** universe baseline and assigns health badges (`STRONG >= 70`, `NEUTRAL >= 45`, `WARNING < 45`).
- Aggregates GICS sector attribution with a dedicated `Cash` row and adjusts rounding remainder on the top row so NAV weights and equity weights each sum to `100.0%`.

---

## 6. API Reference, Security & Frontend SPA

### REST API Endpoints (`api/main.py`)

| Method & Path | Auth | Parameters / Body | Key Response Fields / Status Codes |
| :--- | :---: | :--- | :--- |
| `GET /` | Public | — | Renders `frontend/templates/index.html` (`200`) |
| `GET /healthz` | Public | — | Zero-I/O readiness check: `status`, `c_kernel_loaded`, `rss_mb`, `auth_enabled` (`200`) |
| `POST /api/calculate` | Public | `weights[16]` (req, finite `>= 0`), `strategy` (opt), `specific_tickers`, `allowed_sectors`, `min_market_cap`, `max_market_cap` | `strategy`, `stocks_before`, `stocks_after`, `filters_applied`, Top `100` `results` with raw & normalized indicators (`200`/`400`/`404`/`500`) |
| `POST /api/backtest` | Public | `time_window` (`1y\|3y\|5y\|10y`, def `3y`), `weights[16]` (opt), `strategy` (opt, accepts `custom`), `allowed_sectors`, `min_market_cap`, `max_market_cap`, `cost_bps` (`0–500`, def `10.0`), legacy `tickers` (ignored) | `performance_series`, `warnings`, `metrics` (`200`/`400`/`500`) |
| `GET /api/portfolio/summary` | Public | Query: `as_of` (`YYYY-MM-DD`), `view_currency` (`USD\|ILS`, def `USD`), `weights` (16 comma floats) | `positions`, `lots`, `cash`, `totals`, `tax_summary`, `tlh_candidates`, `quant_dna`, `macro_freshness`, `auth_enabled` (`200`/`400`/`500`) |
| `GET /api/portfolio/quant-dna` | Public | Query: `as_of`, `view_currency` (def `ILS`), `weights` (16 comma floats) | `portfolio_quant_score`, `benchmark_quant_score`, `factor_coverage_*`, `pillars`, `benchmark_pillars`, `pillar_tilts`, `indicators`, `holdings_dna`, `sector_attribution` (`200`/`400`/`500`) |
| `GET /api/portfolio/transactions` | Public | — | Chronological JSON array of ledger transactions (`200`) |
| `POST /api/portfolio/transactions` | **Admin** | `action`: `add` \| `delete` \| `clear` \| `import_csv` (`csv_content`, `merge`) | `add` (`201`), `delete` (`200`/`404`/`409` on FIFO violation), `clear` (`200`), `import_csv` (`200` with diagnostic report / `413` if `> 10,000` non-empty lines) |
| `GET /api/portfolio/transactions/export` | Public | — | `text/csv` attachment (`portfolio_transactions.csv`) (`200`/`500`) |
| `POST /api/portfolio/analytics` | Public | `window` (`1M\|3M\|6M\|YTD\|1Y\|3Y\|5Y\|ALL\|CUSTOM`, def `ALL`), `start_date`, `end_date`, `view_currency` (def `ILS`), `benchmarks` (max 3), `cash_mode` (`auto\|explicit\|implicit`) | `curves`, `kpis`, `attribution`, `what_if`, `cash_mode`, `macro_freshness` (`200`/`400`/`500`) |

### Validation, Error Contracts & Security Hardening

- **JSON Errors & RFC-8259 Safety:** Custom handlers for `400`, `401`, `404`, `405`, `409`, `413`, `500`, and `HTTPException` return `{"error": "..."}` for `/api/*` and `/healthz`. All outputs pass through `sanitize_for_json()` and `json.dumps(..., allow_nan=False)` so `NaN`/`Infinity` never appear.
- **Payload Caps:** `MAX_CONTENT_LENGTH = 5 MB` (Flask `413`); `MAX_CSV_IMPORT_ROWS = 10_000` non-empty lines (`413`).
- **Write Authentication (`ALPHAQUANT_ADMIN_TOKEN`):** When set, `POST /api/portfolio/transactions` requires `X-Admin-Token: <token>` or `Authorization: Bearer <token>`, compared in constant time via `hmac.compare_digest()`; failures return `401` with `{"error": "...", "auth_required": true}`. When unset, local write endpoints remain open (`auth_enabled: false`).
- **HTTP Security Headers (`after_request`):**
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: same-origin`
  - `Content-Security-Policy`: `default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com data:; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'`
- **Input & Rendering Defenses:** Strict ticker allowlist regex (`^[A-Z0-9][A-Z0-9.\-]{0,14}$`), `allow_file_path=False` on API CSV imports, and `escapeHTML()` applied across `126` dynamic DOM interpolation points in `index.html`.

### Frontend SPA Architecture (`frontend/templates/index.html`)

Single-file zero-build client (~271 KB, `5,126` lines) loading Tailwind CSS, Chart.js, and Google Fonts/Material Symbols from CSP-allowlisted CDNs:
- **Workspaces & Progressive Disclosure:** Zero-reload switcher between `workspace-screener` (16 weight sliders, GICS/market-cap filters, leaderboard, `backtestchart`) and `workspace-portfolio`, which separates `pf-view-standard` (KPI ribbon, 3-bucket capital card, `portfolio-main-chart`, full-width holdings + expandable FIFO lots) from `pf-view-advanced` (`portfolio-adv-chart` TWR/What-If/Drawdown, risk strip, Section 88 tax & attribution waterfall, `portfolio-dna-radar-chart`, `portfolio-sector-chart`, TLH simulator, transaction ledger).
- **Modals & UX:** Centered `pf-tx-modal` (manual entry + CSV import with diagnostic report, `4.5 MB` client upload guard), `admin-token-modal` (auto-prompts on `401 auth_required`, stores token in `localStorage['alphaquant_admin_token']` and sends `X-Admin-Token`), `global-confirm-modal`, non-blocking toast stack, and table shimmer skeletons.
- **Networking & Concurrency:** 6 dedicated `AbortController` channels (`calculate`, `backtest`, `summary`, `analytics`, `transactions`, `quant-dna`) prevent stale-response races; `refreshPortfolioWorkspace()` runs `transactions → summary → analytics` sequentially to avoid parallel cold-cache spikes on single-worker hosting.
- **Dual Theme & Bilingual EN/HE RTL:** Dark/Light theme (`localStorage['aq_theme']`, re-colors active Chart.js instances). Language toggle (`localStorage['aq_lang']`) swaps `190` `data-i18n` bindings and `TOOLTIPS` popovers, toggles `dir="rtl"` / `dir="ltr"` using logical CSS properties, and isolates financial figures with `.num-ltr` (`unicode-bidi: isolate`).

---

## 7. Local Setup, Verification, Deployment & Extensibility

### Prerequisites
- Python `>= 3.9`
- GCC with C11 support and `make` (Linux/WSL for native `.so` compilation; optional on Windows where NumPy fallback activates)

### Local Setup & Run

```bash
git clone https://github.com/yubranvalde-byte/indicatorosaurus.git
cd indicatorosaurus

python3 -m venv venv
source venv/bin/activate        # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Compile C11 kernel (or run `make`) and verify 80-byte ABI + C-vs-NumPy parity
python scripts/compile_c_engine.py

# Start local development server (matches render.yaml entry point)
python main.py
```

Open `http://127.0.0.1:5000` (health check at `http://127.0.0.1:5000/healthz`). Set `FLASK_DEBUG=1` only when invoking `python api/main.py` directly; `main.py` serves on `PORT` (default `5000`).

> **Windows Note:** `c_kernel/libsortbuslines.so` is a Linux ELF binary targeting Render. On Windows without a `.dll` build, `financial_module.lib` is `None` and the engine transparently uses the parity-matched vectorized NumPy fallback.

### Hermetic Offline Verification Suite

```bash
python scripts/verify_all.py
```

Runs all 6 verification suites in isolated subprocesses using `scripts/_test_harness.py` (temp-directory Parquet copies, outbound network/socket tripwires including `yfinance`/`curl_cffi`, deterministic offline stubs) and asserts byte-for-byte **SHA-256 immutability** of all 4 live Parquet files before and after:

| Suite | Coverage |
| :--- | :--- |
| `verify_price_resolver.py` | 3-tier resolution, TASE Agorot/100× healing, BoI/CBS macro grid, latency |
| `verify_portfolio_ledger.py` | FIFO lots, Israeli Sec. 88 / *Mozes* tax cases, carry-forward, CSV Pass A split folding, TLH |
| `verify_portfolio_analytics.py` | TWR cash-flow invariance, XIRR accuracy, cash sweeps, `cash_mode`, const-FX slicing, What-If, OTC anchoring |
| `verify_portfolio_api.py` | Empty/populated REST contracts, mutations, Quant DNA, latency SLA, RFC-8259 safety |
| `verify_screener_backtest_etl.py` | ETL CSV invariants, `/api/calculate` monotonicity & proxy keys, 80B ABI & C-vs-NumPy parity, `/api/backtest` |
| `verify_security_ui_memory.py` | `ALPHAQUANT_ADMIN_TOKEN`, CSP/headers, negative contracts, XSS/i18n/JS gate, `380 MB` RSS & `1.5 MB` payload budgets, `render.yaml`/`build.sh` checks |

### Operational CLI Tools

```bash
# Rolling PIT backtest (preset: deep-value|hyper-growth|momentum|income|quality; window: 1y|3y|5y)
python scripts/run_rolling_backtest.py --strategy momentum --window 3y --min-cap 1000000000 --cost-bps 10
python scripts/run_rolling_backtest.py --strategy quality --window 5y --weights uniform --sectors "Technology,Healthcare"

# Cache audit (strictly read-only --dry-run by default; zero network calls)
python scripts/repair_caches.py
# Apply TASE/OTC repairs with timestamped backups (add --refresh-macro to pull BoI/CBS)
python scripts/repair_caches.py --apply --backup
python scripts/repair_caches.py --apply --backup --refresh-macro
```

### Render Production Deployment (`render.yaml` & `build.sh`)

- **Build Command:** `./build.sh` (`pip install -r requirements.txt` → `make -C c_kernel clean && make -C c_kernel` → asserts `financial_module.lib is not None` → checks `data/raw_simfin/us-shareprices-daily.parquet`).
- **Start Command:** `gunicorn main:app --workers 1 --threads 1 --timeout 120 --bind 0.0.0.0:$PORT`
- **Health Check:** `/healthz`

| Environment Variable | Default / `render.yaml` | Purpose |
| :--- | :--- | :--- |
| `WEB_CONCURRENCY` | `"1"` | Keeps Gunicorn to one worker inside 512 MB RAM |
| `FLASK_DEBUG` | `"0"` | Disables Flask debug mode (read by `api/main.py` `__main__`) |
| `ALPHAQUANT_ADMIN_TOKEN` | `sync: false` | Enables fail-closed Bearer / `X-Admin-Token` auth on `POST /api/portfolio/transactions` |
| `TIINGO_API_KEY` | `sync: false` | Optional Tier-3 US price history source ahead of `yfinance` |
| `WARM_CACHE_ON_STARTUP` | unset (`0`) | Set `1`/`true`/`yes` to hydrate `_TECH_DATA_CACHE` at import time |
| `REFRESH_MACRO_ONLINE` | unset (auto) | `1` forces BoI/CBS refresh even within `10d` tolerance; `0` disables online macro refresh |
| `PORT` | `5000` | HTTP bind port |

### Extensibility Guide

- **Adding or Modifying a Factor (e.g., 17th indicator):**
  1. Update `NUM_INDICATORS`, `Stock.indicators[]`, and `_Static_assert` byte size/offset checks in `c_kernel/stock.h`.
  2. Mirror `NUM_INDICATORS`, `INDICATOR_COLUMNS`, `Stock`, `STOCK_STRUCT_DTYPE` size/offset assertions, and normalization routing (`GOLDILOCKS_PARAMS`, `LOWER_IS_BETTER`, or sector-neutral branch) in `core_logic/financial_module.py`.
  3. Update `FINAL_COLUMNS` and calculation logic in `data_pipeline/simfin_etl.py` and `FACTOR_PILLARS` in `core_logic/portfolio_analytics.py`.
  4. Update the `16`-length validators in `api/main.py` (`_validate_weights_16`), preset vectors in `scripts/run_rolling_backtest.py`, and sliders/`PROFILES` in `frontend/templates/index.html`.
  5. Recompile (`python scripts/compile_c_engine.py`) and run `python scripts/verify_all.py`.
- **Refreshing Offline Datasets:**
  1. Drop updated semicolon-delimited SimFin bulk CSVs into `data/raw_simfin/`.
  2. Run `python data_pipeline/simfin_etl.py` (regenerates `data/historical_fundamental_data.csv`).
  3. Run `python data_pipeline/compress_prices_to_parquet.py` (rebuilds 32-row-group `us-shareprices-daily.parquet`).
  4. Run `python data_pipeline/fetch_spy_offline.py` (refreshes `data/spy_historical.csv`).
  5. Run `python scripts/repair_caches.py --apply --backup --refresh-macro` to update `fx_cpi_cache.parquet` and validate Tier-2 price caches, then run `python scripts/verify_all.py`.
