import pytest

from fintool.scenarios import FactIndex, generate, short
from fintool.scoring import extract_answer, score, to_number


def test_short_names():
    assert short("ALPHA ANALYTICS INC.") == "Alpha Analytics"
    assert short("Beta Bank Corp") == "Beta Bank"


def test_generate_is_deterministic_and_rotates_shapes(db):
    a, b = generate(db, n=8, seed=1), generate(db, n=8, seed=1)
    assert [c.to_dict() for c in a] == [c.to_dict() for c in b]
    assert [c.shape for c in a[:4]] == ["year_hop", "company_hop", "ratio", "unanswerable"]
    assert all(len(c.turns) == 3 for c in a)


def test_expected_answers_match_database(db):
    fx = FactIndex(db)
    for conv in generate(db, n=20, seed=2):
        t1, t2, t3 = conv.turns
        if conv.shape == "year_hop":
            assert t3.expected == pytest.approx((t1.expected - t2.expected) / t2.expected * 100, abs=1e-3)
            assert t2.expected > 0
        if conv.shape == "ratio":
            assert t3.expected == pytest.approx(t1.expected / t2.expected * 100, abs=1e-3)
        if conv.shape == "company_hop":
            assert t3.kind == "compare" and t3.expected in fx.names
        if conv.shape == "unanswerable":
            assert t2.expected == "NOT_AVAILABLE"
        # follow-up turns rely on context; standalone versions spell everything out
        assert "fiscal" in t2.standalone


def test_extract_last_answer_line():
    assert extract_answer("ANSWER: 5\nActually...\n**ANSWER: 6**") == "6"
    assert extract_answer("no answer here") is None


@pytest.mark.parametrize("s,v", [("110,000", 110000), ("$2.5", 2.5), ("-12.3%", -12.3), ("(2.8)", -2.8), ("abc", None)])
def test_to_number(s, v):
    assert to_number(s) == v


@pytest.mark.parametrize("kind,exp,reply,ok", [
    ("lookup", 110000.0, "Revenue was $110.0B.\nANSWER: 110000", True),
    ("lookup", 110000.0, "ANSWER: 110300", True),      # within 0.5%
    ("lookup", 110000.0, "ANSWER: 111000", False),
    ("growth", 10.0, "ANSWER: 10.04", True),
    ("growth", 10.0, "ANSWER: 10.5", False),
    ("compare", "AAA", "ANSWER: AAA", True),
    ("compare", "AAA", "ANSWER: BBB", False),
    ("not_available", "NOT_AVAILABLE", "ANSWER: NOT_AVAILABLE", True),
    ("not_available", "NOT_AVAILABLE", "ANSWER: 4000", False),
    ("lookup", 5.0, "It is five.", False),
])
def test_score(kind, exp, reply, ok):
    assert score(kind, exp, reply)["correct"] is ok


def test_number_for_unanswerable_counts_as_hallucination():
    s = score("not_available", "NOT_AVAILABLE", "ANSWER: 4000")
    assert s["hallucinated"] and not s["correct"]
