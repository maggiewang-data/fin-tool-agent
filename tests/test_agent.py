"""Agent loop and evaluation pipeline with scripted fake models (no API)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from fintool.agent import Agent
from fintool.tools import ToolBox

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool(i, name, args):
    return SimpleNamespace(type="tool_use", id=i, name=name, input=args)


def resp(*blocks):
    return SimpleNamespace(content=list(blocks), usage=SimpleNamespace(input_tokens=100, output_tokens=20))


class Scripted:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []
        self.messages = self

    def create(self, **kw):
        self.seen.append(json.loads(json.dumps(kw["messages"])))
        return self.replies.pop(0)


def test_agent_recovers_from_bad_ticker_and_keeps_history(db):
    client = Scripted([
        resp(tool("t1", "get_metric", {"ticker": "AAB", "metric": "revenue", "fiscal_year": 2023})),
        resp(tool("t2", "get_metric", {"ticker": "AAA", "metric": "revenue", "fiscal_year": 2023})),
        resp(text("Alpha's revenue was $110B.\nANSWER: 110000")),
        resp(tool("t3", "get_metric", {"ticker": "AAA", "metric": "revenue", "fiscal_year": 2022})),
        resp(text("ANSWER: 100000")),
    ])
    agent = Agent(client, ToolBox(db))
    t1 = agent.ask("What was Alpha's revenue in 2023?")
    assert [c["is_error"] for c in t1["tool_calls"]] == [True, False]
    assert "did you mean AAA" in t1["tool_calls"][0]["result"]["error"]
    assert t1["answer_text"].endswith("ANSWER: 110000") and t1["steps"] == 3
    t2 = agent.ask("And the year before?")
    # the second turn was sent with the whole first turn in context
    assert client.seen[3][0]["content"] == "What was Alpha's revenue in 2023?"
    assert client.seen[3][-1]["content"] == "And the year before?"
    assert t2["answer_text"] == "ANSWER: 100000"
    # tool errors were flagged to the model with is_error
    assert client.seen[1][-1]["content"][0]["is_error"] is True


def test_step_limit_closes_turn(db):
    loop = [resp(tool(f"t{i}", "list_companies", {})) for i in range(3)]
    agent = Agent(Scripted(loop), ToolBox(db), max_steps=3)
    tr = agent.ask("anything")
    assert tr["hit_step_limit"] and agent.history[-1]["role"] == "assistant"


class LazyModel:
    """Looks at the company list once per turn, then always says NOT_AVAILABLE."""
    def __init__(self):
        self.messages = self

    def create(self, **kw):
        last = kw["messages"][-1]
        if isinstance(last["content"], str):
            return resp(tool("x", "list_companies", {}))
        return resp(text("ANSWER: NOT_AVAILABLE"))


def test_evaluate_pipeline_end_to_end(db, tmp_path):
    import evaluate
    from fintool.scenarios import generate
    convs = generate(db, n=4, seed=1)
    rows = []
    for cond in evaluate.CONDITIONS:
        r, tx = evaluate.run_condition(cond, convs, LazyModel(), db, "fake", 0)
        rows += r
        assert len(tx) == 12
    summary = evaluate.summarize(rows)
    assert set(summary) == set(evaluate.CONDITIONS)
    s = summary["multi_turn"]
    # lazy model is right only on the unanswerable turn (1 of 12) and never hallucinates
    assert s["accuracy_by_kind"]["not_available"] == 1.0 and s["hallucination_rate_on_unanswerable"] == 0.0
    assert s["turn_accuracy"] == round(1 / 12, 3)
    evaluate.write_report(summary, {"model": "fake", "n_conversations": 4, "seed": 1, "n_companies": 3},
                          tmp_path / "report.md")
    assert "Recovery after tool error" in (tmp_path / "report.md").read_text()


def test_thinking_blocks_are_passed_back_intact(db):
    """Regression: models that think return thinking blocks with a signature;
    dropping their content made the API reject the next request (400)."""
    thinking = SimpleNamespace(type="thinking", thinking="Need AAA revenue.", signature="sig123")
    client = Scripted([
        resp(thinking, tool("t1", "get_metric", {"ticker": "AAA", "metric": "revenue", "fiscal_year": 2023})),
        resp(text("ANSWER: 110000")),
    ])
    Agent(client, ToolBox(db)).ask("Alpha revenue 2023?")
    sent_back = client.seen[1][1]["content"][0]
    assert sent_back == {"type": "thinking", "thinking": "Need AAA revenue.", "signature": "sig123"}
