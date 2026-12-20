#!/usr/bin/env python3
"""
verify_security_ui_memory.py
============================
Audit Wave 8 permanent hermetic regression suite covering:
  4. Security, Auth (`ALPHAQUANT_ADMIN_TOKEN`), CSP headers, and negative API contracts.
  5. Frontend contract & static XSS/i18n/JS syntax gate (`frontend/templates/index.html`).
  6. Render 512MB RSS, creep, payload-size, and bounded-cache budget gate
     (tracemalloc intentionally OFF for accurate RSS; `/proc/self/statm` fallback included).
  7. Deployment configuration sanity (`render.yaml` and `build.sh`).

Strictly offline & hermetic via `HermeticTestHarness`, with live Parquet SHA-256
immutability checks before and after execution.
"""

import ctypes
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from _test_harness import (  # noqa: E402
    HermeticTestHarness,
    PROJECT_ROOT,
    assert_parquet_hashes_unchanged,
    ensure_canonical_sys_path,
    reset_all_caches,
    snapshot_parquet_hashes,
)

ensure_canonical_sys_path()

import api.main as api_main  # noqa: E402
import backtest_engine  # noqa: E402
import portfolio_analytics  # noqa: E402
import price_resolver  # noqa: E402

INDEX_HTML_PATH = os.path.join(PROJECT_ROOT, "frontend", "templates", "index.html")
RENDER_YAML_PATH = os.path.join(PROJECT_ROOT, "render.yaml")
BUILD_SH_PATH = os.path.join(PROJECT_ROOT, "build.sh")

RSS_CEILING_MB = 380.0
MAX_ANALYTICS_PAYLOAD_BYTES = 1_500_000  # well below Pass 4's 2,352,618 bytes

SAMPLE_IMPORT_CSV = "\n".join([
    "Date,Ticker,Type,Quantity,Price,Fee,Currency,Notes",
    "2024-01-10,AAPL,BUY,10,185.00,1.00,USD,Wave8 seed",
    "2024-02-15,MSFT,BUY,5,410.00,1.00,USD,Wave8 seed",
    "2024-03-20,SPY,BUY,8,510.00,1.00,USD,Wave8 seed",
    "2024-04-12,QQQ,BUY,6,440.00,1.00,USD,Wave8 seed",
    "2024-05-08,AAPL,DIV,10,0.25,0.00,USD,Quarterly div",
    "2024-06-18,MSFT,BUY,2,445.00,1.00,USD,Add MSFT",
    "2024-07-22,AAPL,SELL,2,225.00,1.00,USD,Partial trim",
    "2024-08-14,SPY,BUY,2,540.00,1.00,USD,Add SPY",
])


def _get_rss_mb():
    """Return current process RSS in MB without tracemalloc overhead."""
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    # Linux / CI fallback
    try:
        if os.path.exists("/proc/self/statm"):
            with open("/proc/self/statm", "r", encoding="utf-8") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                rss_bytes = int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
                return round(rss_bytes / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    # Windows ctypes fallback
    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return None


def _assert_security_headers(resp, label: str) -> None:
    csp = resp.headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp, f"{label} missing expected CSP default-src: {csp!r}"
    assert resp.headers.get("X-Content-Type-Options") == "nosniff", f"{label} missing X-Content-Type-Options: nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY", f"{label} missing X-Frame-Options: DENY"
    assert resp.headers.get("Referrer-Policy") == "same-origin", f"{label} missing Referrer-Policy: same-origin"


def test_security_auth_and_negative_contracts(client) -> None:
    print("\n[Suite 4] Security, Auth & Negative API Contracts...")

    # Healthz & security headers
    hz = client.get("/healthz")
    assert hz.status_code == 200 and hz.is_json
    hz_body = hz.get_json()
    assert hz_body.get("status") == "ok"
    for key in ("c_kernel_loaded", "rss_mb", "auth_enabled"):
        assert key in hz_body, f"/healthz missing '{key}'"
    _assert_security_headers(hz, "/healthz")

    idx_resp = client.get("/")
    assert idx_resp.status_code == 200
    _assert_security_headers(idx_resp, "/")

    # ALPHAQUANT_ADMIN_TOKEN guard (restored in finally so auth never leaks)
    prev_token = os.environ.get("ALPHAQUANT_ADMIN_TOKEN")
    test_token = "wave8-secret-token"
    os.environ["ALPHAQUANT_ADMIN_TOKEN"] = test_token
    try:
        # Reads remain open
        assert client.get("/api/portfolio/transactions").status_code == 200
        assert client.get("/api/portfolio/summary").status_code == 200
        assert client.post("/api/portfolio/analytics", json={}).status_code == 200
        assert client.get("/healthz").get_json()["auth_enabled"] is True

        # Mutating actions rejected without token or with wrong token
        bad_payloads = [
            {"action": "add", "transaction": {"date": "2024-01-10", "ticker": "AAPL", "tx_type": "BUY", "quantity": 1, "price": 180}},
            {"action": "delete", "tx_id": 1},
            {"action": "clear"},
            {"action": "import_csv", "csv_content": SAMPLE_IMPORT_CSV},
        ]
        for body in bad_payloads:
            r_none = client.post("/api/portfolio/transactions", json=body)
            assert r_none.status_code == 401 and r_none.is_json and r_none.get_json().get("auth_required") is True, (
                f"Expected 401 JSON without token for {body['action']}, got {r_none.status_code}"
            )
            r_wrong = client.post("/api/portfolio/transactions", json=body, headers={"X-Admin-Token": "wrong-token"})
            assert r_wrong.status_code == 401 and r_wrong.is_json, (
                f"Expected 401 JSON with wrong token for {body['action']}, got {r_wrong.status_code}"
            )

        # Authorized writes succeed
        hdr = {"X-Admin-Token": test_token}
        r_add = client.post(
            "/api/portfolio/transactions",
            json={"action": "add", "transaction": {"date": "2024-01-10", "ticker": "AAPL", "tx_type": "BUY", "quantity": 10, "price": 185.0}},
            headers=hdr,
        )
        assert r_add.status_code == 201 and r_add.is_json
        r_clr = client.post("/api/portfolio/transactions", json={"action": "clear"}, headers=hdr)
        assert r_clr.status_code == 200 and r_clr.is_json
    finally:
        if prev_token is None:
            os.environ.pop("ALPHAQUANT_ADMIN_TOKEN", None)
        else:
            os.environ["ALPHAQUANT_ADMIN_TOKEN"] = prev_token

    # XSS ticker rejected
    r_xss = client.post(
        "/api/portfolio/transactions",
        json={"action": "add", "transaction": {"date": "2024-01-10", "ticker": "<B>X", "tx_type": "BUY", "quantity": 1, "price": 10.0}},
    )
    assert r_xss.status_code == 400 and r_xss.is_json, f"XSS ticker must return 400 JSON, got {r_xss.status_code}"

    # import_csv local file path read blocked
    r_path = client.post(
        "/api/portfolio/transactions",
        json={"action": "import_csv", "csv_content": "data/spy_historical.csv"},
    )
    assert r_path.status_code == 400 and r_path.is_json, f"import_csv path read must return 400 JSON, got {r_path.status_code}"

    # > 5 MB body -> 413 JSON
    oversized = b" " * (5 * 1024 * 1024 + 1024)
    r_413 = client.post("/api/portfolio/transactions", data=oversized, content_type="application/json")
    assert r_413.status_code == 413 and r_413.is_json, f">5MB body must return 413 JSON, got {r_413.status_code} json={r_413.is_json}"

    # Negative validation contracts -> 400 JSON
    r_bad_asof = client.get("/api/portfolio/summary?as_of=not-a-date")
    assert r_bad_asof.status_code == 400 and r_bad_asof.is_json, f"Invalid as_of -> {r_bad_asof.status_code}"

    r_bad_win = client.post("/api/portfolio/analytics", json={"window": "BOGUS"})
    assert r_bad_win.status_code == 400 and r_bad_win.is_json, f"Invalid window -> {r_bad_win.status_code}"

    r_bad_cash = client.post("/api/portfolio/analytics", json={"cash_mode": "bogus"})
    assert r_bad_cash.status_code == 400 and r_bad_cash.is_json, f"Invalid cash_mode -> {r_bad_cash.status_code}"

    r_bad_dates = client.post("/api/portfolio/analytics", json={"window": "CUSTOM", "start_date": "2025-05-01", "end_date": "2025-01-01"})
    assert r_bad_dates.status_code == 400 and r_bad_dates.is_json, f"start > end -> {r_bad_dates.status_code}"

    r_neg_calc = client.post("/api/calculate", json={"strategy": "quality", "weights": [-5.0] + [1.0] * 15})
    assert r_neg_calc.status_code == 400 and r_neg_calc.is_json, f"Negative calculate weight -> {r_neg_calc.status_code}"

    r_neg_bt = client.post("/api/backtest", json={"time_window": "3y", "strategy": "quality", "weights": [-5.0] + [1.0] * 15})
    assert r_neg_bt.status_code == 400 and r_neg_bt.is_json, f"Negative backtest weight -> {r_neg_bt.status_code}"

    # FIFO-blocked delete -> 409 JSON
    b_resp = client.post(
        "/api/portfolio/transactions",
        json={"action": "add", "transaction": {"date": "2024-01-10", "ticker": "AAPL", "tx_type": "BUY", "quantity": 10, "price": 185.0}},
    )
    assert b_resp.status_code == 201
    buy_tx_id = b_resp.get_json()["tx_id"]
    s_resp = client.post(
        "/api/portfolio/transactions",
        json={"action": "add", "transaction": {"date": "2024-02-10", "ticker": "AAPL", "tx_type": "SELL", "quantity": 5, "price": 190.0}},
    )
    assert s_resp.status_code == 201
    d_resp = client.post("/api/portfolio/transactions", json={"action": "delete", "tx_id": buy_tx_id})
    assert d_resp.status_code == 409 and d_resp.is_json, f"FIFO-blocked delete must return 409 JSON, got {d_resp.status_code}"

    # benchmarks=[] returns 200 and omits duplicate "series" while keeping "curves" & "cash_mode"
    ana_resp = client.post("/api/portfolio/analytics", json={"window": "ALL", "view_currency": "ILS", "benchmarks": []})
    assert ana_resp.status_code == 200 and ana_resp.is_json, f"benchmarks=[] failed: {ana_resp.status_code} {ana_resp.get_data(as_text=True)[:200]}"
    ana_body = ana_resp.get_json()
    assert "curves" in ana_body and "cash_mode" in ana_body, "Analytics missing 'curves' or 'cash_mode'"
    assert "series" not in ana_body, "Analytics payload still contains duplicate 'series' key"

    # Clean up ledger for subsequent suites
    assert client.post("/api/portfolio/transactions", json={"action": "clear"}).status_code == 200
    print("  [PASS] Auth (401/201/200), XSS 400, path-read 400, 413 JSON, 409 FIFO, headers, analytics schema")


def _extract_inline_scripts(html: str) -> str:
    pattern = re.compile(r"<script(?![^>]*\bsrc\s*=)[^>]*>(.*?)</script>", re.IGNORECASE | re.DOTALL)
    return "\n;\n".join(m.group(1) for m in pattern.finditer(html))


def test_frontend_contract_and_xss_gate() -> None:
    print("\n[Suite 5] Frontend Contract & Static XSS Gate...")
    assert os.path.exists(INDEX_HTML_PATH), f"Missing template: {INDEX_HTML_PATH}"
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as fh:
        html = fh.read()

    # Zero data-interpolated inline onclick/onchange handlers
    bad_handlers = re.findall(r"""on(?:click|change)\s*=\s*["'][^"']*\$\{[^"']*["']""", html, flags=re.IGNORECASE)
    assert not bad_handlers, f"Found data-interpolated inline handler(s): {bad_handlers[:5]}"

    # Key architectural helpers present
    for token in (
        "function escapeHTML",
        "AbortController",
        "X-Admin-Token",
        "function fetchJSON",
        "pf-cash-mode-implicit",
        "pf-cash-mode-explicit",
        "pf-trade-only-chip",
        "function setPortfolioCashMode",
        "'Cash Valuation Mode'",
        "'Trade-Only Ledger'",
    ):
        assert token in html, f"Frontend missing required contract token: {token}"

    # escapeHTML applied on known portfolio/TLH/CSV/leaderboard sinks
    expected_sinks = (
        "escapeHTML(item.ticker)",
        "escapeHTML(c.ticker)",
        "escapeHTML(String(tx.ticker",
        "escapeHTML(String(sr.symbol",
        "escapeHTML(sym)",
    )
    for sink in expected_sinks:
        assert sink in html, f"Missing expected escapeHTML sink: {sink}"

    inline_js = _extract_inline_scripts(html)
    assert len(inline_js) > 1000, "Failed to extract inline JS from index.html"

    node_bin = shutil.which("node")
    if node_bin is None:
        print("  [WARN] node not found on PATH — skipping node --check and JS runtime checks")
        return

    with tempfile.TemporaryDirectory(prefix="alphaquant_ui_check_") as tmp_dir:
        js_path = os.path.join(tmp_dir, "inline_bundle.js")
        with open(js_path, "w", encoding="utf-8") as fh:
            fh.write(inline_js)

        syntax_res = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True, check=False)
        assert syntax_res.returncode == 0, f"node --check failed:\n{syntax_res.stderr[:1200]}"

        # Extract I18N, TOOLTIPS, and run parseMarketCapInput unit tests using node vm
        data_i18n_keys = sorted(set(re.findall(r'data-i18n="([^"]+)"', html)))
        harness_js = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const dataI18nKeys = JSON.parse(process.argv[3]);

function extractObject(name) {
  const re = new RegExp('const\\s+' + name + '\\s*=\\s*\\{');
  const m = re.exec(src);
  if (!m) throw new Error('Could not find const ' + name);
  let start = m.index + m[0].length - 1;
  let depth = 0, inStr = null, esc = false;
  for (let i = start; i < src.length; i++) {
    const ch = src[i];
    if (inStr) {
      if (esc) { esc = false; continue; }
      if (ch === '\\') { esc = true; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === '`') { inStr = ch; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  throw new Error('Unclosed object ' + name);
}

function extractFunction(name) {
  const re = new RegExp('function\\s+' + name + '\\s*\\([^)]*\\)\\s*\\{');
  const m = re.exec(src);
  if (!m) throw new Error('Could not find function ' + name);
  let start = src.indexOf('{', m.index);
  let depth = 0, inStr = null, esc = false;
  for (let i = start; i < src.length; i++) {
    const ch = src[i];
    if (inStr) {
      if (esc) { esc = false; continue; }
      if (ch === '\\') { esc = true; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === "'" || ch === '"' || ch === '`') { inStr = ch; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return src.slice(m.index, i + 1);
    }
  }
  throw new Error('Unclosed function ' + name);
}

const i18nObj = vm.runInNewContext('(' + extractObject('I18N') + ')');
const tooltipsObj = vm.runInNewContext('(' + extractObject('TOOLTIPS') + ')');
const enKeys = Object.keys(i18nObj.en || {}).sort();
const heKeys = Object.keys(i18nObj.he || {}).sort();
const missingInHe = enKeys.filter(k => !heKeys.includes(k));
const missingInEn = heKeys.filter(k => !enKeys.includes(k));
const missingDataI18n = dataI18nKeys.filter(k => !(k in i18nObj.en));

let currentVal = '';
const ctx = {
  document: { getElementById: () => ({ value: currentVal }) },
  Number, String,
};
vm.runInNewContext(extractFunction('parseMarketCapInput'), ctx);
const cases = [
  ['', null],
  ['800M', 800e6],
  ['1.5B', 1.5e9],
  ['2T', 2e12],
  ['500K', 500e3],
  ['2,5B', 2.5e9],
  ['1,000.5M', 1000.5e6],
  ['$10B', 10e9],
  ['abc', 'NaN'],
];
const failures = [];
for (const [inp, exp] of cases) {
  currentVal = inp;
  const got = ctx.parseMarketCapInput('x');
  if (exp === 'NaN') {
    if (!Number.isNaN(got)) failures.push({ inp, exp, got });
  } else if (got !== exp) {
    failures.push({ inp, exp, got });
  }
}

console.log(JSON.stringify({
  enCount: enKeys.length,
  heCount: heKeys.length,
  tooltipCount: Object.keys(tooltipsObj).length,
  missingInHe,
  missingInEn,
  missingDataI18n,
  parseFailures: failures,
}));
"""
        runner_path = os.path.join(tmp_dir, "contract_check.js")
        with open(runner_path, "w", encoding="utf-8") as fh:
            fh.write(harness_js)

        check_res = subprocess.run(
            [node_bin, runner_path, js_path, json.dumps(data_i18n_keys)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check_res.returncode == 0, f"JS contract check failed:\n{check_res.stderr[:1200]}"
        report = json.loads(check_res.stdout)

        assert report["enCount"] > 0 and report["enCount"] == report["heCount"], (
            f"I18N key mismatch: en={report['enCount']} he={report['heCount']}"
        )
        assert not report["missingInHe"] and not report["missingInEn"], (
            f"I18N asymmetry: missingInHe={report['missingInHe']} missingInEn={report['missingInEn']}"
        )
        assert not report["missingDataI18n"], f"Unresolved data-i18n keys: {report['missingDataI18n']}"
        assert report["tooltipCount"] > 0, "TOOLTIPS object must not be empty"
        assert not report["parseFailures"], f"parseMarketCapInput failures: {report['parseFailures']}"

    print(
        f"  [PASS] node --check ok, zero interpolated inline handlers, escapeHTML sinks ok, "
        f"I18N={report['enCount']}/{report['heCount']}, TOOLTIPS={report['tooltipCount']}, parseMarketCapInput=9/9"
    )


def test_memory_creep_and_payload_budget(client) -> None:
    print("\n[Suite 6] Render 512MB Memory, Creep & Payload Budget Gate (tracemalloc OFF)...")
    reset_all_caches()
    rows = []

    def _rec(step: str, extra: str = ""):
        rss = _get_rss_mb()
        rows.append((step, rss, extra))
        return rss

    _rec("boot / clean caches")

    # Empty portfolio
    assert client.get("/api/portfolio/transactions").status_code == 200
    assert client.get("/api/portfolio/summary").status_code == 200
    assert client.post("/api/portfolio/analytics", json={}).status_code == 200
    _rec("empty portfolio (3 calls)")

    # CSV import (8 rows)
    imp = client.post("/api/portfolio/transactions", json={"action": "import_csv", "csv_content": SAMPLE_IMPORT_CSV, "merge": False})
    assert imp.status_code == 200 and imp.get_json()["imported_count"] == 8
    _rec("csv import (8 rows)")

    # Summary ILS
    sum_resp = client.get("/api/portfolio/summary?view_currency=ILS")
    assert sum_resp.status_code == 200
    _rec("summary ILS", f"{len(sum_resp.get_data()) / 1024:.1f} KB")

    # Analytics ALL/ILS — check payload reduction (no duplicate "series")
    ana_resp = client.post("/api/portfolio/analytics", json={"window": "ALL", "view_currency": "ILS", "benchmarks": ["SPY"]})
    assert ana_resp.status_code == 200
    ana_bytes = len(ana_resp.get_data())
    ana_json = ana_resp.get_json()
    assert "curves" in ana_json and "cash_mode" in ana_json and "series" not in ana_json
    assert ana_bytes < MAX_ANALYTICS_PAYLOAD_BYTES, (
        f"Analytics payload regression: {ana_bytes:,} bytes >= {MAX_ANALYTICS_PAYLOAD_BYTES:,} bytes"
    )
    _rec("analytics ALL/ILS", f"{ana_bytes:,} B ({ana_bytes / 1024:.1f} KB)")

    # Quant DNA
    dna_resp = client.get("/api/portfolio/quant-dna")
    assert dna_resp.status_code == 200
    _rec("quant-dna", f"{len(dna_resp.get_data()) / 1024:.1f} KB")

    # Screener calculate
    calc_resp = client.post("/api/calculate", json={"strategy": "quality", "weights": [10.0] * 16})
    assert calc_resp.status_code == 200
    _rec("calculate", f"{len(calc_resp.get_data()) / 1024:.1f} KB")

    # Backtest 3Y & 5Y
    bt3 = client.post("/api/backtest", json={"time_window": "3y", "strategy": "quality", "weights": [10.0] * 16})
    assert bt3.status_code == 200
    _rec("backtest 3Y", f"{len(bt3.get_data()) / 1024:.1f} KB")

    bt5 = client.post("/api/backtest", json={"time_window": "5y", "strategy": "quality", "weights": [10.0] * 16})
    assert bt5.status_code == 200
    _rec("backtest 5Y", f"{len(bt5.get_data()) / 1024:.1f} KB")

    # 30-iteration varied-parameter creep loop
    windows = ("1M", "3M", "YTD", "1Y", "ALL", "1M", "3M", "YTD", "1Y", "ALL")
    for i in range(30):
        w_vec = [float(((i + j) % 7) + 1) for j in range(16)]
        if i % 4 == 0:
            r = client.post("/api/calculate", json={
                "strategy": "quality",
                "weights": w_vec,
                "min_market_cap": float((i % 5) * 100e9),
            })
            assert r.status_code == 200
        elif i % 4 == 1:
            r = client.post("/api/portfolio/analytics", json={
                "window": windows[i % len(windows)],
                "view_currency": "ILS" if (i % 2 == 0) else "USD",
                "benchmarks": ["SPY"] if (i % 3 == 0) else ["SPY", "QQQ"],
            })
            assert r.status_code == 200
        elif i % 4 == 2:
            w_csv = ",".join(str(x) for x in w_vec)
            r = client.get(f"/api/portfolio/quant-dna?weights={w_csv}")
            assert r.status_code == 200
        else:
            r = client.post("/api/backtest", json={
                "time_window": "3y" if (i % 2 == 0) else "5y",
                "strategy": "quality",
                "weights": w_vec,
                "cost_bps": float(i % 25),
            })
            assert r.status_code == 200

        if (i + 1) in (10, 20, 30):
            _rec(f"creep iter {i + 1}")

    gc.collect()
    _rec("post gc.collect()")

    # Print formatted memory & payload table
    print(f"  {'Step':<28} {'RSS (MB)':>10}  Notes")
    print(f"  {'-' * 28} {'-' * 10}  {'-' * 24}")
    measured_rss = []
    for step, rss, extra in rows:
        rss_str = f"{rss:.2f}" if rss is not None else "n/a"
        print(f"  {step:<28} {rss_str:>10}  {extra}")
        if rss is not None:
            measured_rss.append(rss)

    if measured_rss:
        peak_rss = max(measured_rss)
        final_rss = measured_rss[-1]
        assert peak_rss < RSS_CEILING_MB, f"Peak RSS exceeded ceiling: {peak_rss:.2f} MB >= {RSS_CEILING_MB:.2f} MB"
        assert final_rss < RSS_CEILING_MB, f"Final RSS exceeded ceiling: {final_rss:.2f} MB >= {RSS_CEILING_MB:.2f} MB"
        print(f"  Peak RSS: {peak_rss:.2f} MB | Final RSS: {final_rss:.2f} MB | Ceiling: {RSS_CEILING_MB:.2f} MB")

    # Bounded cache cap checks
    _, analytics = api_main.get_portfolio_runtime()
    cache_checks = [
        ("_PRICE_RESOLVER_CACHE", len(price_resolver._PRICE_RESOLVER_CACHE["entries"]), price_resolver.PRICE_RESOLVER_CACHE_MAX_SIZE),
        ("_TIER3_NEGATIVE_CACHE", len(price_resolver._TIER3_NEGATIVE_CACHE), price_resolver.TIER3_NEGATIVE_CACHE_MAX_SIZE),
        ("_UNIVERSE_DNA_CACHE.scores_by_weights", len(portfolio_analytics._UNIVERSE_DNA_CACHE["scores_by_weights"]), portfolio_analytics._DNA_SCORES_MAX_WEIGHTS),
        ("_cached_slices", len(analytics._cached_slices), 8),
        ("_BACKTEST_RESULT_CACHE", len(backtest_engine._BACKTEST_RESULT_CACHE), backtest_engine._BACKTEST_RESULT_CACHE_MAX),
        ("_calculate_result_cache", len(api_main._calculate_result_cache), api_main._CALCULATE_CACHE_MAX),
    ]
    for name, cur, cap in cache_checks:
        assert cur <= cap, f"Cache '{name}' exceeded cap: {cur} > {cap}"
    print("  Cache occupancy: " + ", ".join(f"{n}={c}/{m}" for n, c, m in cache_checks))
    print(f"  [PASS] Memory/creep/payload budget & all 6 bounded caches OK (analytics={ana_bytes:,} B)")


def test_deployment_config_sanity() -> None:
    print("\n[Suite 7] Deployment Config Sanity...")
    assert os.path.exists(RENDER_YAML_PATH), f"Missing {RENDER_YAML_PATH}"
    assert os.path.exists(BUILD_SH_PATH), f"Missing {BUILD_SH_PATH}"

    with open(RENDER_YAML_PATH, "r", encoding="utf-8") as fh:
        render_txt = fh.read()
    with open(BUILD_SH_PATH, "r", encoding="utf-8") as fh:
        build_txt = fh.read()

    assert "--workers 1 --threads 1 --timeout 120" in render_txt, (
        "render.yaml missing '--workers 1 --threads 1 --timeout 120'"
    )
    assert "/healthz" in render_txt, "render.yaml missing '/healthz' healthCheckPath"
    assert "make -C c_kernel" in build_txt, "build.sh missing 'make -C c_kernel'"
    print("  [PASS] render.yaml (--workers 1 --threads 1 --timeout 120, /healthz) & build.sh (make -C c_kernel)")


def main() -> None:
    print("=" * 72)
    print("AlphaQuant Wave 8 — Security, UI, Memory & Deployment Suite")
    print("=" * 72)

    hashes_before = snapshot_parquet_hashes()
    with HermeticTestHarness(copy_price_cache=True, copy_macro_cache=True, reset_caches_on_enter=True) as harness:
        orig_ledger_cfg = api_main.app.config.get("PORTFOLIO_LEDGER_PATH")
        orig_testing = api_main.app.config.get("TESTING")
        api_main.app.config["PORTFOLIO_LEDGER_PATH"] = harness.ledger_path
        api_main.app.config["TESTING"] = True
        try:
            reset_all_caches()
            client = api_main.app.test_client()

            test_security_auth_and_negative_contracts(client)
            test_frontend_contract_and_xss_gate()
            test_memory_creep_and_payload_budget(client)
            test_deployment_config_sanity()

            harness.assert_no_network()
        finally:
            api_main.app.config["TESTING"] = orig_testing
            if orig_ledger_cfg is None:
                api_main.app.config.pop("PORTFOLIO_LEDGER_PATH", None)
            else:
                api_main.app.config["PORTFOLIO_LEDGER_PATH"] = orig_ledger_cfg

    assert_parquet_hashes_unchanged(hashes_before)
    print("\n[OK] All Suites 4-7 passed (0 network calls, all 4 live Parquet SHA-256 unchanged).")


if __name__ == "__main__":
    main()
