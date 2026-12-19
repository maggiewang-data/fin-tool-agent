"""Build the agent's database from SEC XBRL "company facts".

Every number the agent can see comes from a company's own filings, with the
XBRL concept and accession number kept next to it, so any answer can be
traced back to the filing it came from.

Years are SEC calendar-year "frames" (CY2023, etc.): the SEC assigns each
annual value to the calendar year it mostly covers. For Apple, whose fiscal
year ends in late September, CY2023 is fiscal 2023.

Run once (needs internet, e.g. in Codespaces):
    PYTHONPATH=src python -m fintool.build_db   # writes data/financials.db
The SEC asks automated clients to identify themselves; set SEC_USER_AGENT to
"Your Name your@email".
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.request
from pathlib import Path

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "WMT", "KO", "JNJ", "PFE", "XOM", "JPM", "BAC", "UEIC"]
YEARS = range(2019, 2025)
# SEC ticker file can point a ticker at a new shell entity (in 2026 XOM maps to
# "ExxonMobil Holdings Corporation", which has no history), so pin known filers.
CIK_OVERRIDES = {"XOM": 34088}  # Exxon Mobil Corp

# metric -> (XBRL concepts to try in order, unit, instant?)
# Companies switch concepts over time (Apple moved from SalesRevenueNet to
# RevenueFromContractWithCustomerExcludingAssessedTax in 2018), so the
# fallback is chosen per year, not per company.
METRICS = {
    # Banks report total net revenue as RevenuesNetOfInterestExpense and tag
    # only fee income as RevenueFromContract..., so bank totals are tried first;
    # "Revenues" (a total when present) comes before the contract-revenue tag.
    "revenue": (["RevenuesNetOfInterestExpense", "Revenues",
                 "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"], "USD", False),
    "net_income": (["NetIncomeLoss"], "USD", False),
    "operating_income": (["OperatingIncomeLoss"], "USD", False),
    "rd_expense": (["ResearchAndDevelopmentExpense"], "USD", False),
    "total_assets": (["Assets"], "USD", True),
    "total_liabilities": (["Liabilities"], "USD", True),
    "cash": (["CashAndCashEquivalentsAtCarryingValue"], "USD", True),
    "eps_diluted": (["EarningsPerShareDiluted"], "USD/shares", False),
}

SCHEMA = """
CREATE TABLE companies (ticker TEXT PRIMARY KEY, name TEXT NOT NULL, cik INTEGER NOT NULL);
CREATE TABLE facts (
    ticker TEXT NOT NULL REFERENCES companies(ticker),
    metric TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    concept TEXT NOT NULL,
    accession TEXT NOT NULL,
    form TEXT,
    PRIMARY KEY (ticker, metric, fiscal_year)
);
"""


def _get(url: str) -> dict:
    ua = os.environ.get("SEC_USER_AGENT", "fin-tool-agent research contact@example.com")
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def extract_facts(companyfacts: dict, years=YEARS) -> list[dict]:
    """Pure function (tested offline): pull one value per (metric, year)."""
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    rows = []
    for metric, (concepts, unit, instant) in METRICS.items():
        for year in years:
            frame = f"CY{year}Q4I" if instant else f"CY{year}"
            for concept in concepts:
                entries = gaap.get(concept, {}).get("units", {}).get(unit, [])
                hits = [e for e in entries if e.get("frame") == frame]
                if not hits:
                    continue
                # Prefer the value as reported in an annual report.
                hits.sort(key=lambda e: (not str(e.get("form", "")).startswith("10-K"), e.get("filed", "")))
                e = hits[0]
                rows.append({"metric": metric, "fiscal_year": year, "value": float(e["val"]), "unit": unit,
                             "concept": concept, "accession": e.get("accn", ""), "form": e.get("form")})
                break
    return rows


def build(db_path: str | Path = "data/financials.db", tickers=TICKERS) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    lookup = {v["ticker"]: v for v in _get("https://www.sec.gov/files/company_tickers.json").values()}
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    for t in tickers:
        info = lookup[t]
        cik = CIK_OVERRIDES.get(t, int(info["cik_str"]))
        facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        name = facts.get("entityName") or info["title"]
        con.execute("INSERT INTO companies VALUES (?,?,?)", (t, name, cik))
        rows = extract_facts(facts)
        con.executemany("INSERT INTO facts VALUES (:ticker,:metric,:fiscal_year,:value,:unit,:concept,:accession,:form)",
                        [{**r, "ticker": t} for r in rows])
        print(f"{t:6} {name[:40]:40} {len(rows):3} facts")
        time.sleep(0.2)  # SEC fair-access limit is 10 requests/second
    con.commit()
    con.close()
    return db_path


if __name__ == "__main__":
    build()
