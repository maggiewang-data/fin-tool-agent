# fin-tool-agent: a multi-turn tool-use agent for financial data, and how it fails

An LLM agent that answers follow-up questions about companies' reported financials
("What was Apple's revenue in 2023?" / "And the year before?" / "So what was the growth?")
by calling validated tools over SEC XBRL data. It comes with an evaluation harness that
measures **where multi-turn tool use breaks**.

**Why this problem.** Keeping track of context across turns while calling tools is a known
weak spot even for strong small models. Domyn-Small, for example, scores 7.0 on BFCL
Multi-Turn. In regulated finance, a wrong figure is worse than no figure. So this project
also measures whether the agent refuses when data is missing, recovers from bad tool
calls, and survives flaky tools.

## How it works

```
question ─► Agent (Claude, Messages API tool use)
               │  tool_use                     ▲ tool_result (or is_error + reason)
               ▼                               │
            ToolBox ── validation ── audit log ┘
               │   list_companies · get_metric · calculate · run_sql
               ▼
            SQLite (read-only) ◄── build_db.py ◄── SEC XBRL company facts
```

- **Data** (`build_db.py`): 13 companies, from mega-caps to banks to a small cap (Universal Electronics), 2019-2024, 8 metrics. Each value is stored with its XBRL concept and filing accession number, so every answer traces back to a filing. Banks don't report operating income, so some questions really have no answer.
- **Validation** (`tools.py`): unknown tickers get a suggestion ("did you mean AAPL?"), metrics and years are checked against the database, and missing data is reported as missing rather than returned as empty. Arithmetic runs in an AST-based evaluator that accepts numbers and operators only, never `eval()`. SQL is SELECT-only, and the connection is opened read-only as a second guard. Every call is written to an audit log.
- **Agent** (`agent.py`): a hand-written tool-use loop with a step limit. The full history, tool results included, carries across turns.

## Evaluation design

`scenarios.py` generates conversations **from the database**, so expected answers are
computed, not hand-typed. There are four three-turn shapes:

| Shape | Turn 1 | Turn 2 | Turn 3 |
|---|---|---|---|
| year_hop | value in year Y | "And the year before?" | "% change between those two years?" |
| company_hop | company A's value | "How about B?" | "Which of the two was higher?" |
| ratio | net income | "And its revenue that year?" | "So what was its net margin?" |
| unanswerable | real value | a figure that doesn't exist | back to a real value |

The same questions are run under four conditions:

| Condition | What changes | Question it answers |
|---|---|---|
| `multi_turn` | nothing (real setting) | baseline |
| `standalone` | every question fully spelled out, fresh conversation | how much does tracking context cost? |
| `bare_errors` | tool errors say only "Error." | what are informative validation messages worth? |
| `faults` | 20% of tool calls fail transiently | does it retry, or guess? |

Reported per condition: turn accuracy, conversation success (all 3 turns right), accuracy
by turn index and question type, **hallucination rate on unanswerable questions**, false
"not available" rate, tool calls per turn, recovery rate after a tool error, step-limit
hits, tokens and latency. Every conversation, with every tool call, is saved to
`results/transcripts.jsonl` for error analysis.

## Run it

```bash
pytest -q                                   # 50 offline tests (synthetic fixture data)
export SEC_USER_AGENT="Your Name you@email.com"
PYTHONPATH=src python -m fintool.build_db  # builds data/financials.db
export ANTHROPIC_API_KEY=...
python evaluate.py --n 8 --conditions multi_turn     # quick check
python evaluate.py --n 40                   # full run: 40 conversations x 3 turns x 4 conditions
```

## Results

_Filled in from `results/report.md` after the full run._

## Limits

- Questions come from templates; real analysts phrase things more loosely.
- One model family. The harness takes any model name, so comparing a small and a large model is a one-flag change.
- SEC calendar-year frames: fiscal years that end mid-year (Apple, Walmart) are mapped to the calendar year they mostly cover.
