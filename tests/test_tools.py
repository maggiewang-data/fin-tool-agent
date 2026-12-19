import sqlite3

import pytest

from fintool.build_db import extract_facts
from fintool.tools import ToolBox, ToolError, check_sql, safe_eval


def test_extract_facts_uses_frames_and_per_year_fallback():
    cf = {"facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": [{"frame": "CY2019", "val": 260, "accn": "a1", "form": "10-K"}]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            {"frame": "CY2020", "val": 275, "accn": "a2", "form": "10-K"},
            {"val": 999, "accn": "q", "form": "10-Q"}]}},   # no frame: ignored
        "Assets": {"units": {"USD": [{"frame": "CY2020Q4I", "val": 320, "accn": "a3", "form": "10-K"}]}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": [{"frame": "CY2020", "val": 3.28, "accn": "a2", "form": "10-K"}]}},
    }}}
    rows = {(r["metric"], r["fiscal_year"]): r for r in extract_facts(cf, years=[2019, 2020])}
    assert rows[("revenue", 2019)]["concept"] == "SalesRevenueNet"
    assert rows[("revenue", 2020)]["value"] == 275
    assert rows[("total_assets", 2020)]["value"] == 320
    assert rows[("eps_diluted", 2020)]["unit"] == "USD/shares"
    assert ("revenue", 2021) not in rows


def test_get_metric_returns_value_units_and_source(db):
    tb = ToolBox(db)
    out, err = tb.call("get_metric", {"ticker": "aaa", "metric": "Revenue", "fiscal_year": "2023"})
    assert not err
    assert out["value_usd_millions"] == 110000.0 and out["source"]["accession"]


@pytest.mark.parametrize("args,fragment", [
    ({"ticker": "AAB", "metric": "revenue", "fiscal_year": 2023}, "did you mean AAA"),
    ({"ticker": "AAA", "metric": "sales", "fiscal_year": 2023}, "Valid metrics"),
    ({"ticker": "AAA", "metric": "revenue", "fiscal_year": 2015}, "covers 2022-2024"),
    ({"ticker": "AAA", "metric": "operating_income", "fiscal_year": 2023}, "not available"),
    ({"ticker": "AAA", "metric": "revenue", "fiscal_year": "last year"}, "integer"),
    ({"ticker": "AAA", "metric": "revenue"}, "bad arguments"),
])
def test_validation_errors_are_informative(db, args, fragment):
    out, err = ToolBox(db).call("get_metric", args)
    assert err and fragment in out["error"]


def test_bare_errors_hide_the_message(db):
    out, err = ToolBox(db, informative_errors=False).call("get_metric", {"ticker": "ZZZ", "metric": "revenue", "fiscal_year": 2023})
    assert err and out == {"error": "Error."}


def test_fault_injection_is_logged_and_seeded(db):
    tb = ToolBox(db, fail_rate=1.0)
    out, err = tb.call("list_companies", {})
    assert err and "retry" in out["error"] and tb.audit[-1]["injected_fault"]
    a = [ToolBox(db, fail_rate=0.5, seed=3).call("list_companies", {})[1] for _ in range(1)]
    b = [ToolBox(db, fail_rate=0.5, seed=3).call("list_companies", {})[1] for _ in range(1)]
    assert a == b


def test_every_call_is_audited(db):
    tb = ToolBox(db)
    tb.call("calculate", {"expression": "1+1"})
    tb.call("nope", {})
    assert [e["tool"] for e in tb.audit] == ["calculate", "nope"] and tb.audit[1]["is_error"]


@pytest.mark.parametrize("expr,val", [("(121-110)/110*100", 10.0), ("-2.5*4", -10.0), ("1,000 / 4", 250.0), ("2**3", 8.0)])
def test_safe_eval_math(expr, val):
    assert safe_eval(expr) == pytest.approx(val)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "a+1", "9**999999", "1/0", "True+1"])
def test_safe_eval_rejects_code(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


@pytest.mark.parametrize("q", ["DELETE FROM facts", "SELECT 1; DROP TABLE facts", "PRAGMA table_info(facts)",
                               "ATTACH 'x' AS y", "UPDATE facts SET value=0"])
def test_sql_guard_blocks_writes(q):
    with pytest.raises(ToolError):
        check_sql(q)


def test_sql_reads_work_and_connection_is_read_only(db):
    tb = ToolBox(db)
    out, err = tb.call("run_sql", {"query": "SELECT ticker, value FROM facts WHERE metric='revenue' AND fiscal_year=2024 ORDER BY value DESC"})
    assert not err and out["rows"][0] == ["AAA", 121e9]
    with pytest.raises(sqlite3.OperationalError):
        tb.con.execute("DELETE FROM facts")   # even bypassing check_sql, the connection refuses
