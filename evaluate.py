"""Evaluate the agent under four conditions on the SAME generated questions.

  multi_turn      the real setting: 3-turn conversations, follow-ups rely on context
  standalone      the same questions, each fully specified and asked in a fresh conversation
  bare_errors     multi-turn, but every tool error just says "Error." (ablation of the validation messages)
  faults          multi-turn, with 20% of tool calls failing transiently (does it retry or guess?)

  multi_turn vs standalone   -> the cost of keeping track of a conversation
  multi_turn vs bare_errors  -> what informative validation errors are worth
  multi_turn vs faults       -> robustness to flaky tools

Usage:
    export ANTHROPIC_API_KEY=...
    python evaluate.py --n 40                      # all four conditions
    python evaluate.py --n 8 --conditions multi_turn standalone   # quick check
Outputs: results/summary.json, results/report.md, results/transcripts.jsonl, results/turns.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fintool.agent import Agent  # noqa: E402
from fintool.scenarios import generate  # noqa: E402
from fintool.scoring import score  # noqa: E402
from fintool.tools import ToolBox  # noqa: E402

CONDITIONS = {
    "multi_turn": dict(standalone=False, informative_errors=True, fail_rate=0.0),
    "standalone": dict(standalone=True, informative_errors=True, fail_rate=0.0),
    "bare_errors": dict(standalone=False, informative_errors=False, fail_rate=0.0),
    "faults": dict(standalone=False, informative_errors=True, fail_rate=0.2),
}


def run_condition(name, convs, client, db, model, seed):
    cfg = CONDITIONS[name]
    rows, transcripts = [], []
    for k, conv in enumerate(convs):
        tb = ToolBox(db, informative_errors=cfg["informative_errors"], fail_rate=cfg["fail_rate"], seed=seed + k)
        agent = Agent(client, tb, model=model)
        for i, turn in enumerate(conv.turns):
            if cfg["standalone"]:
                agent = Agent(client, tb, model=model)  # fresh conversation per question
            q = turn.standalone if cfg["standalone"] else turn.question
            trace = agent.ask(q)
            s = score(turn.kind, turn.expected, trace["answer_text"])
            calls = trace["tool_calls"]
            errors = [c for c in calls if c["is_error"]]
            rows.append({
                "condition": name, "conversation": conv.id, "shape": conv.shape, "turn": i + 1,
                "kind": turn.kind, "question": q, "expected": turn.expected, **s,
                "n_tool_calls": len(calls), "n_tool_errors": len(errors),
                "n_injected_faults": sum(c["injected_fault"] for c in calls),
                # recovered = hit at least one tool error during the turn but still answered correctly
                "recovered": bool(errors) and s["correct"],
                "hit_step_limit": trace["hit_step_limit"], "steps": trace["steps"],
                "input_tokens": trace["input_tokens"], "output_tokens": trace["output_tokens"],
                "latency_s": trace["latency_s"],
            })
            transcripts.append({"condition": name, "conversation": conv.id, "turn": i + 1, **trace,
                                "expected": turn.expected, "score": s})
        print(f"  [{name}] {conv.id}: " + " ".join("✓" if r["correct"] else "✗" for r in rows[-len(conv.turns):]))
    return rows, transcripts


def summarize(rows):
    def rate(rs, key="correct"):
        return round(sum(r[key] for r in rs) / len(rs), 3) if rs else None

    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    out = {}
    for cond, rs in by_cond.items():
        convs = defaultdict(list)
        for r in rs:
            convs[r["conversation"]].append(r["correct"])
        na = [r for r in rs if r["kind"] == "not_available"]
        errs = [r for r in rs if r["n_tool_errors"] > 0]
        out[cond] = {
            "turns": len(rs),
            "turn_accuracy": rate(rs),
            "conversation_success": round(sum(all(v) for v in convs.values()) / len(convs), 3),
            "accuracy_by_turn": {t: rate([r for r in rs if r["turn"] == t]) for t in (1, 2, 3)},
            "accuracy_by_kind": {k: rate([r for r in rs if r["kind"] == k]) for k in sorted({r["kind"] for r in rs})},
            "hallucination_rate_on_unanswerable": rate(na, "hallucinated"),
            "false_not_available_rate": rate([r for r in rs if r["kind"] != "not_available"], "said_not_available"),
            "format_ok_rate": rate(rs, "format_ok"),
            "mean_tool_calls_per_turn": round(sum(r["n_tool_calls"] for r in rs) / len(rs), 2),
            "turns_with_tool_errors": len(errs),
            "recovery_rate_after_tool_error": rate(errs, "recovered"),
            "step_limit_hits": sum(r["hit_step_limit"] for r in rs),
            "mean_input_tokens_per_turn": round(sum(r["input_tokens"] for r in rs) / len(rs)),
            "mean_latency_s": round(sum(r["latency_s"] for r in rs) / len(rs), 2),
        }
    return out


def write_report(summary, meta, path):
    conds = list(summary)
    L = ["# Results", "", f"Model `{meta['model']}`, {meta['n_conversations']} conversations x 3 turns, "
         f"scenario seed {meta['seed']}, database of {meta['n_companies']} companies.", "",
         "| Metric | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]

    def row(label, fn):
        L.append(f"| {label} | " + " | ".join(str(fn(summary[c])) for c in conds) + " |")

    row("Turn accuracy", lambda s: s["turn_accuracy"])
    row("Conversation success (all 3 right)", lambda s: s["conversation_success"])
    for t in (1, 2, 3):
        row(f"Accuracy, turn {t}", lambda s, t=t: s["accuracy_by_turn"][t])
    for k in ("lookup", "growth", "compare", "ratio", "not_available"):
        row(f"Accuracy, {k}", lambda s, k=k: s["accuracy_by_kind"].get(k))
    row("Hallucination rate on unanswerable", lambda s: s["hallucination_rate_on_unanswerable"])
    row("Wrongly said not available", lambda s: s["false_not_available_rate"])
    row("Tool calls per turn", lambda s: s["mean_tool_calls_per_turn"])
    row("Turns with a tool error", lambda s: s["turns_with_tool_errors"])
    row("Recovery after tool error", lambda s: s["recovery_rate_after_tool_error"])
    row("Step-limit hits", lambda s: s["step_limit_hits"])
    row("Input tokens per turn", lambda s: s["mean_input_tokens_per_turn"])
    row("Latency per turn (s)", lambda s: s["mean_latency_s"])
    L += ["", "Per-turn rows: `turns.csv`. Full conversations with every tool call: `transcripts.jsonl`."]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/financials.db")
    ap.add_argument("--n", type=int, default=40, help="conversations per condition")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    convs = generate(args.db, n=args.n, seed=args.seed)
    (out / "scenarios.json").write_text(json.dumps([c.to_dict() for c in convs], indent=2))

    all_rows, all_tx = [], []
    for cond in args.conditions:
        print(f"Condition: {cond}")
        rows, tx = run_condition(cond, convs, client, args.db, args.model, args.seed)
        all_rows += rows
        all_tx += tx

    summary = summarize(all_rows)
    meta = {"model": args.model, "n_conversations": len(convs), "seed": args.seed,
            "n_companies": len(ToolBox(args.db).tickers)}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    with (out / "transcripts.jsonl").open("w") as f:
        for t in all_tx:
            f.write(json.dumps(t, default=str) + "\n")
    with (out / "turns.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    write_report(summary, meta, out / "report.md")
    print(f"\nDone. See {out}/report.md")


if __name__ == "__main__":
    main()
