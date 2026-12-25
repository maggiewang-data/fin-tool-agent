"""A multi-turn tool-use agent on the Anthropic Messages API.

One Agent holds one conversation. Each user turn runs a loop:

    send history -> model replies with text and/or tool_use blocks
    -> run each tool through the ToolBox -> send tool_result blocks back
    -> repeat until the model stops asking for tools (or a step limit)

The full history, tool calls and tool results included, carries into the
next turn. That is what makes follow-ups like "and the year before?" work,
and it is the ability this project evaluates.
"""
from __future__ import annotations

import json
import time

from .tools import TOOL_SPECS, ToolBox

SYSTEM = """You are a financial data assistant. You answer questions about companies' reported figures \
using ONLY the tools provided. The data comes from SEC XBRL filings.

Rules:
- Get every figure from a tool. Never answer from memory, even for famous companies.
- Follow-up questions refer to the companies, metrics and years from earlier turns.
- If a tool returns an error, read it and fix your call. If the data does not exist, say so.
- Do arithmetic with the calculate tool.
- Units: dollar amounts in USD millions; EPS in USD per share; growth rates and margins in percent.

End every reply with exactly one final line in one of these forms:
ANSWER: <number>            (no $, commas or units, e.g. ANSWER: 383285 or ANSWER: -2.8)
ANSWER: <TICKER>            (when the question asks which company)
ANSWER: NOT_AVAILABLE       (when the data is not in the database)"""


class Agent:
    def __init__(self, client, toolbox: ToolBox, model: str = "claude-haiku-5-5",
                 max_steps: int = 8, max_tokens: int = 1024):
        self.client, self.tools, self.model = client, toolbox, model
        self.max_steps, self.max_tokens = max_steps, max_tokens
        self.history: list[dict] = []

    def ask(self, user_text: str) -> dict:
        """Run one user turn. Returns the final text and a trace of the turn."""
        self.history.append({"role": "user", "content": user_text})
        trace = {"question": user_text, "tool_calls": [], "steps": 0, "input_tokens": 0,
                 "output_tokens": 0, "hit_step_limit": False}
        t0 = time.perf_counter()
        final_text = ""
        for step in range(self.max_steps):
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                                               tools=TOOL_SPECS, messages=self.history)
            trace["steps"] = step + 1
            trace["input_tokens"] += resp.usage.input_tokens
            trace["output_tokens"] += resp.usage.output_tokens
            content = [_block_to_dict(b) for b in resp.content]
            self.history.append({"role": "assistant", "content": content})
            tool_uses = [b for b in content if b["type"] == "tool_use"]
            final_text = "".join(b["text"] for b in content if b["type"] == "text")
            if not tool_uses:
                break
            results = []
            for tu in tool_uses:
                out, is_error = self.tools.call(tu["name"], tu["input"])
                trace["tool_calls"].append({"tool": tu["name"], "args": tu["input"], "is_error": is_error,
                                            "result": out, "injected_fault": self.tools.audit[-1].get("injected_fault", False)})
                results.append({"type": "tool_result", "tool_use_id": tu["id"],
                                "content": json.dumps(out), "is_error": is_error})
            self.history.append({"role": "user", "content": results})
        else:
            trace["hit_step_limit"] = True
            # Close the turn cleanly so the next user message is valid.
            self.history.append({"role": "assistant", "content": [{"type": "text", "text": "ANSWER: NOT_AVAILABLE"}]})
            final_text = final_text or "ANSWER: NOT_AVAILABLE"
        trace["answer_text"] = final_text
        trace["latency_s"] = round(time.perf_counter() - t0, 2)
        return trace


def _block_to_dict(b) -> dict:
    """Convert SDK content blocks to plain dicts so history is JSON-serializable."""
    if b.type == "text":
        return {"type": "text", "text": b.text}
    if b.type == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)}
    # Thinking blocks (and anything newer) must go back to the API exactly as
    # received, signature included, or the next request is rejected.
    if hasattr(b, "model_dump"):
        return b.model_dump(exclude_none=True)
    return dict(vars(b))
