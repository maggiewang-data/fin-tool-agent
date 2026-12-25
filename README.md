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
pytest -q                                   # 51 offline tests (synthetic fixture data)
export SEC_USER_AGENT="Your Name you@email.com"
PYTHONPATH=src python -m fintool.build_db  # builds data/financials.db
export ANTHROPIC_API_KEY=...
python evaluate.py --n 8 --conditions multi_turn     # quick check
python evaluate.py --n 40                   # full run: 40 conversations x 3 turns x 4 conditions
```

## Results

Claude Haiku 5.5, 40 conversations × 3 turns per condition (480 scored turns), scenario seed 7. Full table in `results/report.md`, and every tool call in `results/transcripts.jsonl`.

| | multi_turn | standalone | bare_errors | faults (20%) |
|---|---|---|---|---|
| Turn accuracy | 120/120 | 120/120 | 120/120 | 120/120 |
| Hallucinations on unanswerable (10 per condition) | 0 | 0 | 0 | 0 |
| Tool calls per turn | **1.26** | 2.40 | 1.32 | 1.60 |
| Input tokens per turn | **4,405** | 5,146 | 4,618 | 5,226 |
| Invalid-argument calls (all self-corrected) | 4 | 10 | n/a | 4 |
| Injected tool failures, all retried | n/a | n/a | n/a | 41 |
| Latency per turn (s) | 2.18 | 3.26 | 2.29 | 2.48 |

**Findings**
1. **The benchmark saturated: every condition scored 100%.** On templated questions, with a validation layer in front of clean data, this model doesn't fail, so accuracy can't separate the conditions. I report this rather than tune the questions until something breaks. The next step is a harder set (loosely worded follow-ups, multi-company comparisons, distractor metrics) or a weaker model.
2. **The validation layer was used and it worked.** The model sometimes guessed raw XBRL concept names (`NetIncomeLoss`) or near-miss metric names (`diluted_eps`, `cash_and_cash...`). Each guess returned a specific error listing the valid names, and the next call was correct. There were 4 such calls in multi-turn and 10 in standalone: fresh conversations repeat the same mistakes, while a conversation keeps the vocabulary it already learned.
3. **Multi-turn context halves the tool work.** Follow-ups reuse figures already fetched earlier in the conversation: 1.26 tool calls per turn vs. 2.40 when every question is asked fresh, and 14% fewer input tokens, even though the history grows each turn.
4. **The agent retried under flaky tools instead of guessing.** All 41 injected failures were retried and answered correctly. Across 40 questions with no answer in the data, it said NOT_AVAILABLE every time and never made up a number.
5. **Clear error messages mattered less than expected here.** With bare "Error." messages, the model still recovered, by checking `list_companies` again (1.32 vs. 1.26 calls per turn). On a small, well-described schema the tool descriptions carry most of the load. I'd expect messages to matter more with a larger schema.

**Bugs found while running it**
- **SEC data:** in 2026, SEC's ticker file maps XOM to a new holding-company shell with no history, and Exxon came back with 0 facts. I pinned Exxon Mobil Corp's CIK (34088) and rebuilt.
- **Thinking blocks:** Claude Haiku 5.5 sometimes returns a thinking block before a tool call. The agent originally dropped its content when it sent the history back, and the API rejected the next request. Blocks are now passed back intact, with a regression test.

## Limits

- Questions come from templates; real analysts phrase things more loosely.
- One model family. The harness takes any model name, so comparing a small and a large model is a one-flag change.
- SEC calendar-year frames: fiscal years that end mid-year (Apple, Walmart) are mapped to the calendar year they mostly cover.
