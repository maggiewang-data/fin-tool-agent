# Results

Model `claude-haiku-5-5`, 40 conversations x 3 turns, scenario seed 7, database of 13 companies.

| Metric | multi_turn | standalone | bare_errors | faults |
|---|---|---|---|---|
| Turn accuracy | 1.0 | 1.0 | 1.0 | 1.0 |
| Conversation success (all 3 right) | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, turn 1 | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, turn 2 | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, turn 3 | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, lookup | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, growth | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, compare | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, ratio | 1.0 | 1.0 | 1.0 | 1.0 |
| Accuracy, not_available | 1.0 | 1.0 | 1.0 | 1.0 |
| Hallucination rate on unanswerable | 0.0 | 0.0 | 0.0 | 0.0 |
| Wrongly said not available | 0.0 | 0.0 | 0.0 | 0.0 |
| Tool calls per turn | 1.26 | 2.4 | 1.32 | 1.6 |
| Turns with a tool error | 14 | 17 | 13 | 42 |
| Recovery after tool error | 1.0 | 1.0 | 1.0 | 1.0 |
| Step-limit hits | 0 | 0 | 0 | 0 |
| Input tokens per turn | 4405 | 5146 | 4618 | 5226 |
| Latency per turn (s) | 2.18 | 3.26 | 2.29 | 2.48 |

Per-turn rows: `turns.csv`. Full conversations with every tool call: `transcripts.jsonl`.
