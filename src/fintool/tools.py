"""The agent's tools, with a validation layer in front of the database.

Design rule: the model never touches the database directly. Every call goes
through checks that either fix nothing silently or explain exactly what was
wrong ("unknown ticker 'APPL'; did you mean AAPL?"), so the model can correct
itself on its next step. Every call, valid or not, goes to an audit log.

Two switches exist only for experiments:
- informative_errors=False replaces every error message with "Error.", to
  measure how much clear error messages help the agent recover.
- fail_rate > 0 makes calls fail at random with a transient error, to measure
  whether the agent retries instead of guessing.
"""
from __future__ import annotations

import ast
import difflib
import operator
import random
import re
import sqlite3
import time
from pathlib import Path

MAX_SQL_ROWS = 50


class ToolError(Exception):
    """An error the model should see and can fix (bad argument, no data)."""


TOOL_SPECS = [
    {
        "name": "list_companies",
        "description": "List every company in the database with its ticker, plus the metrics and years available.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_metric",
        "description": ("Get one reported financial figure for one company and one fiscal year, "
                        "taken from its SEC filings. Returns the value, its unit, a USD-millions "
                        "version for dollar amounts, and the source filing."),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Ticker, e.g. AAPL"},
                "metric": {"type": "string", "description": "One of the metric names from list_companies"},
                "fiscal_year": {"type": "integer"},
            },
            "required": ["ticker", "metric", "fiscal_year"],
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression with + - * / ** and parentheses, e.g. (394.3-383.3)/383.3*100.",
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
    {
        "name": "run_sql",
        "description": ("Run one read-only SELECT on tables companies(ticker, name, cik) and "
                        "facts(ticker, metric, fiscal_year, value, unit, concept, accession, form). "
                        f"At most {MAX_SQL_ROWS} rows are returned."),
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """Arithmetic only. Python's eval() would let a model run arbitrary code;
    this walks the syntax tree and allows nothing but numbers and operators."""
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 10:
                raise ToolError("exponent too large")
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ToolError(f"only numbers and + - * / ** ( ) are allowed, got {type(node).__name__}")

    expr = expr.replace(",", "").replace("$", "").strip()
    if len(expr) > 300:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"could not parse expression: {e.msg}") from None
    try:
        return float(walk(tree))
    except ZeroDivisionError:
        raise ToolError("division by zero") from None


_FORBIDDEN_SQL = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b", re.I)


def check_sql(query: str) -> str:
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        raise ToolError("only one statement is allowed")
    if not re.match(r"^(select|with)\b", q, re.I):
        raise ToolError("only SELECT queries are allowed")
    if _FORBIDDEN_SQL.search(q):
        raise ToolError("query contains a write or admin keyword; only reads are allowed")
    return q


class ToolBox:
    def __init__(self, db_path: str | Path, informative_errors: bool = True, fail_rate: float = 0.0, seed: int = 0):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"{db_path} not found; run `python -m fintool.build_db` first")
        # mode=ro: the connection itself cannot write, a second guard behind check_sql.
        self.con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self.informative_errors = informative_errors
        self.fail_rate, self.rng = fail_rate, random.Random(seed)
        self.audit: list[dict] = []
        self.tickers = {t: n for t, n in self.con.execute("SELECT ticker, name FROM companies")}
        self.metrics = sorted(m for (m,) in self.con.execute("SELECT DISTINCT metric FROM facts"))
        self.years = sorted(y for (y,) in self.con.execute("SELECT DISTINCT fiscal_year FROM facts"))

    # ----- dispatch -----
    def call(self, name: str, args: dict) -> tuple[dict, bool]:
        """Returns (result, is_error). Never raises: errors go back to the model."""
        t0 = time.perf_counter()
        entry = {"tool": name, "args": args}
        try:
            if self.fail_rate and self.rng.random() < self.fail_rate:
                entry["injected_fault"] = True
                raise ToolError("service temporarily unavailable; retry the same call")
            fn = {"list_companies": self.list_companies, "get_metric": self.get_metric,
                  "calculate": self.calculate, "run_sql": self.run_sql}.get(name)
            if fn is None:
                raise ToolError(f"unknown tool '{name}'")
            result, is_error = fn(**args), False
        except ToolError as e:
            result, is_error = {"error": str(e) if self.informative_errors else "Error."}, True
        except TypeError as e:  # wrong or missing argument names
            result, is_error = {"error": f"bad arguments: {e}" if self.informative_errors else "Error."}, True
        entry.update(result=result, is_error=is_error, ms=round((time.perf_counter() - t0) * 1000, 1))
        self.audit.append(entry)
        return result, is_error

    # ----- tools -----
    def list_companies(self) -> dict:
        return {"companies": [{"ticker": t, "name": n} for t, n in sorted(self.tickers.items())],
                "metrics": self.metrics, "fiscal_years": self.years,
                "units": "dollar metrics in USD; eps_diluted in USD per share"}

    def _check_ticker(self, ticker) -> str:
        t = str(ticker).strip().upper()
        if t not in self.tickers:
            close = difflib.get_close_matches(t, self.tickers, n=1)
            hint = f"; did you mean {close[0]}?" if close else ""
            raise ToolError(f"unknown ticker '{ticker}'{hint} Valid tickers: {', '.join(sorted(self.tickers))}")
        return t

    def get_metric(self, ticker, metric, fiscal_year) -> dict:
        t = self._check_ticker(ticker)
        m = str(metric).strip().lower()
        if m not in self.metrics:
            raise ToolError(f"unknown metric '{metric}'. Valid metrics: {', '.join(self.metrics)}")
        try:
            y = int(fiscal_year)
        except (TypeError, ValueError):
            raise ToolError(f"fiscal_year must be an integer, got {fiscal_year!r}") from None
        if y not in self.years:
            raise ToolError(f"no data for fiscal year {y}; the database covers {self.years[0]}-{self.years[-1]}")
        row = self.con.execute(
            "SELECT value, unit, concept, accession, form FROM facts WHERE ticker=? AND metric=? AND fiscal_year=?",
            (t, m, y)).fetchone()
        if row is None:
            raise ToolError(f"{t} did not report {m} for fiscal year {y} in its XBRL filings (data not available)")
        value, unit, concept, accession, form = row
        out = {"ticker": t, "metric": m, "fiscal_year": y, "value": value, "unit": unit,
               "source": {"xbrl_concept": concept, "accession": accession, "form": form}}
        if unit == "USD":
            out["value_usd_millions"] = round(value / 1e6, 3)
        return out

    def calculate(self, expression) -> dict:
        return {"expression": expression, "result": round(safe_eval(str(expression)), 6)}

    def run_sql(self, query) -> dict:
        q = check_sql(str(query))
        try:
            cur = self.con.execute(q)
        except sqlite3.Error as e:
            raise ToolError(f"SQL error: {e}") from None
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(MAX_SQL_ROWS + 1)
        return {"columns": cols, "rows": [list(r) for r in rows[:MAX_SQL_ROWS]], "truncated": len(rows) > MAX_SQL_ROWS}
