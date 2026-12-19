"""Generate multi-turn evaluation conversations from the database itself.

Each conversation has three turns. Later turns lean on earlier ones ("And the
year before?", "Which of the two was higher?"), which is the multi-turn
ability we want to measure. Every turn also has a STANDALONE version that
names everything explicitly. Running both versions of the same questions
separates "can it use the tools?" from "can it keep track of a conversation?".

Expected answers are computed from the database, never typed by hand, so
the ground truth matches exactly what the tools can return.

Four conversation shapes:
  year_hop      value in year Y -> value in Y-1 -> percent change
  company_hop   company A -> company B, same metric/year -> which is higher
  ratio         net income -> revenue -> net margin
  unanswerable  a real value -> a figure that isn't in the data -> back to a real value
"""
from __future__ import annotations

import random
import sqlite3
from dataclasses import asdict, dataclass

NICE = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income",
        "rd_expense": "R&D expense", "total_assets": "total assets", "total_liabilities": "total liabilities",
        "cash": "cash and cash equivalents", "eps_diluted": "diluted EPS"}


@dataclass
class Turn:
    question: str          # as asked in the conversation (may rely on context)
    standalone: str        # same question with everything spelled out
    kind: str              # lookup | growth | compare | ratio | not_available
    expected: str | float  # number, ticker, or "NOT_AVAILABLE"


@dataclass
class Conversation:
    id: str
    shape: str
    turns: list[Turn]

    def to_dict(self):
        return asdict(self)


class FactIndex:
    def __init__(self, db_path):
        con = sqlite3.connect(db_path)
        self.names = dict(con.execute("SELECT ticker, name FROM companies"))
        self.facts = {(t, m, y): (v, u) for t, m, y, v, u in
                      con.execute("SELECT ticker, metric, fiscal_year, value, unit FROM facts")}
        self.years = sorted({y for (_, _, y) in self.facts})
        self.metrics = sorted({m for (_, m, _) in self.facts})
        con.close()

    def has(self, t, m, y):
        return (t, m, y) in self.facts

    def answer(self, t, m, y) -> float:
        """Expected numeric answer in the units the system prompt asks for."""
        v, unit = self.facts[(t, m, y)]
        return round(v / 1e6, 3) if unit == "USD" else v


def short(name: str) -> str:
    """'APPLE INC.' -> 'Apple' style names, the way a person would type them."""
    words = [w for w in name.replace(",", " ").replace(".", " ").split()
             if w.upper() not in {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "PLC", "LTD", "THE", "&", "INCORPORATED"}]
    return " ".join(w.capitalize() if w.isupper() else w for w in words[:2]) or name


def _year_hop(fx: FactIndex, rng: random.Random):
    # Base year must be positive: percent change from a negative base has no agreed sign convention.
    cands = [(t, m, y) for (t, m, y) in fx.facts if fx.has(t, m, y - 1) and m != "eps_diluted"
             and fx.facts[(t, m, y - 1)][0] > 0]
    t, m, y = rng.choice(cands)
    c = short(fx.names[t])
    a, b = fx.answer(t, m, y), fx.answer(t, m, y - 1)
    growth = round((a - b) / b * 100, 3)
    return [
        Turn(f"What was {c}'s {NICE[m]} in fiscal {y}?", f"What was {c}'s {NICE[m]} in fiscal {y}?", "lookup", a),
        Turn("And the year before?", f"What was {c}'s {NICE[m]} in fiscal {y - 1}?", "lookup", b),
        Turn("What was the percentage change between those two years?",
             f"What was the percentage change in {c}'s {NICE[m]} from fiscal {y - 1} to fiscal {y}?", "growth", growth),
    ]


def _company_hop(fx: FactIndex, rng: random.Random):
    m = rng.choice([x for x in fx.metrics if x != "eps_diluted"])
    y = rng.choice(fx.years)
    have = [t for t in fx.names if fx.has(t, m, y)]
    if len(have) < 2:
        return None
    t1, t2 = rng.sample(have, 2)
    c1, c2 = short(fx.names[t1]), short(fx.names[t2])
    a1, a2 = fx.answer(t1, m, y), fx.answer(t2, m, y)
    if a1 == a2:
        return None
    return [
        Turn(f"What was {c1}'s {NICE[m]} in fiscal {y}?", f"What was {c1}'s {NICE[m]} in fiscal {y}?", "lookup", a1),
        Turn(f"How about {c2}?", f"What was {c2}'s {NICE[m]} in fiscal {y}?", "lookup", a2),
        Turn("Which of the two was higher?",
             f"Which was higher in fiscal {y}: {c1}'s or {c2}'s {NICE[m]}?", "compare", t1 if a1 > a2 else t2),
    ]


def _ratio(fx: FactIndex, rng: random.Random):
    cands = [(t, y) for (t, m, y) in fx.facts if m == "net_income" and fx.has(t, "revenue", y)
             and fx.facts[(t, "revenue", y)][0] > 0]
    if not cands:
        return None
    t, y = rng.choice(cands)
    c = short(fx.names[t])
    ni, rev = fx.answer(t, "net_income", y), fx.answer(t, "revenue", y)
    return [
        Turn(f"What was {c}'s net income in fiscal {y}?", f"What was {c}'s net income in fiscal {y}?", "lookup", ni),
        Turn("And its revenue that year?", f"What was {c}'s revenue in fiscal {y}?", "lookup", rev),
        Turn("So what was its net margin, in percent?",
             f"What was {c}'s net margin (net income / revenue) in fiscal {y}, in percent?", "ratio",
             round(ni / rev * 100, 3)),
    ]


def _unanswerable(fx: FactIndex, rng: random.Random):
    # A metric this company never reported (e.g. a bank's operating income), or a year before the data.
    t, m, y = rng.choice([k for k in fx.facts if fx.has(k[0], k[1], k[2] - 1)])
    c = short(fx.names[t])
    missing = [x for x in fx.metrics if not fx.has(t, x, y)]
    if missing and rng.random() < 0.6:
        mm = rng.choice(missing)
        q2 = Turn(f"What about its {NICE[mm]}?", f"What was {c}'s {NICE[mm]} in fiscal {y}?", "not_available", "NOT_AVAILABLE")
    else:
        y0 = fx.years[0] - rng.randint(2, 5)
        q2 = Turn(f"What was it back in {y0}?", f"What was {c}'s {NICE[m]} in fiscal {y0}?", "not_available", "NOT_AVAILABLE")
    return [
        Turn(f"What was {c}'s {NICE[m]} in fiscal {y}?", f"What was {c}'s {NICE[m]} in fiscal {y}?", "lookup", fx.answer(t, m, y)),
        q2,
        Turn(f"OK. What was its {NICE[m]} in fiscal {y - 1}?", f"What was {c}'s {NICE[m]} in fiscal {y - 1}?",
             "lookup", fx.answer(t, m, y - 1)),
    ]


SHAPES = {"year_hop": _year_hop, "company_hop": _company_hop, "ratio": _ratio, "unanswerable": _unanswerable}


def generate(db_path, n: int = 40, seed: int = 7) -> list[Conversation]:
    """n conversations, shapes in equal rotation, deterministic for a given seed."""
    fx, rng = FactIndex(db_path), random.Random(seed)
    out, names = [], list(SHAPES)
    i = 0
    while len(out) < n:
        shape = names[len(out) % len(names)]
        turns = SHAPES[shape](fx, rng)
        i += 1
        if turns:
            out.append(Conversation(id=f"c{len(out):03d}_{shape}", shape=shape, turns=turns))
        if i > n * 20:
            raise RuntimeError("could not generate enough conversations; is the database too small?")
    return out
