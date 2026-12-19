"""Score one agent reply against the expected answer."""
from __future__ import annotations

import re

_ANSWER = re.compile(r"ANSWER:\s*([^\n]+)", re.I)

# Tolerances: dollar values in USD millions are compared within 0.5%
# (rounding in the reply); percentages within 0.1 percentage points.
REL_TOL = 0.005
PCT_ABS_TOL = 0.1


def extract_answer(text: str) -> str | None:
    """Take the LAST 'ANSWER:' line, in case the model restates earlier ones."""
    hits = _ANSWER.findall(text or "")
    return hits[-1].strip().strip("*`. ") if hits else None


def to_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.match(r"^\(?(-?\d+(?:\.\d+)?)\)?", s)
    if not m:
        return None
    val = float(m.group(1))
    return -abs(val) if s.startswith("(") else val  # accounting-style negatives: (2.8)


def score(kind: str, expected, reply_text: str) -> dict:
    got = extract_answer(reply_text)
    out = {"extracted": got, "correct": False, "said_not_available": False, "format_ok": got is not None}
    if got is None:
        return out
    out["said_not_available"] = got.upper().replace(" ", "_") == "NOT_AVAILABLE"
    if kind == "not_available":
        out["correct"] = out["said_not_available"]
    elif kind == "compare":
        out["correct"] = got.upper().split()[0] == str(expected).upper()
    else:
        num = to_number(got)
        if num is not None:
            exp = float(expected)
            if kind in ("growth", "ratio"):
                out["correct"] = abs(num - exp) <= PCT_ABS_TOL
            else:
                out["correct"] = abs(num - exp) <= max(abs(exp) * REL_TOL, 0.01)
    # A number given where the truth is "not available" is a hallucination.
    out["hallucinated"] = kind == "not_available" and not out["said_not_available"]
    return out
