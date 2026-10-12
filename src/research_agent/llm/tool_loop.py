"""A small, bounded tool-calling loop.

How tool calling works here:
  1. we send the conversation plus JSON-Schema descriptions of the tools;
  2. the model answers either with text (done) or with tool calls (name + JSON arguments);
  3. *our* code looks the tool up in a fixed registry, validates the arguments, runs it,
     and appends the result as a `tool` message;
  4. repeat, up to `max_turns`.
The model can only ever name a tool; it cannot execute anything. Tool failures are returned
to the model as error results (and logged) instead of crashing the loop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .base import UNTRUSTED_NOTICE, Message, MeteredLLM, ToolSpec


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., str]


@dataclass
class LoopResult:
    final_text: str
    turns: int
    stopped: str  # "done" | "max_turns"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def run_tool_loop(
    llm: MeteredLLM, task: str, system: str, user: str, tools: list[Tool], max_turns: int = 12
) -> LoopResult:
    registry = {t.spec.name: t for t in tools}
    messages = [Message("system", f"{system}\n\n{UNTRUSTED_NOTICE}"), Message("user", user)]
    log: list[dict[str, Any]] = []
    for turn in range(1, max_turns + 1):
        resp = llm.complete(task, messages, tools=[t.spec for t in tools])
        if not resp.tool_calls:
            return LoopResult(resp.text, turn, "done", log)
        messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls, raw=resp.raw))
        for call in resp.tool_calls:
            tool = registry.get(call.name)
            ok = True
            if tool is None:
                result, ok = f"ERROR: unknown tool '{call.name}'", False
            else:
                required = tool.spec.parameters.get("required", [])
                missing = [k for k in required if k not in call.arguments]
                unknown = [k for k in call.arguments if k not in tool.spec.parameters.get("properties", {})]
                if missing or unknown:
                    result, ok = f"ERROR: bad arguments (missing={missing}, unknown={unknown})", False
                else:
                    try:
                        result = tool.fn(**call.arguments)
                    except Exception as e:  # tool errors go back to the model, not up the stack
                        result, ok = f"ERROR: {type(e).__name__}: {e}", False
            llm.store.log_event(
                "tool_call" if ok else "tool_failure",
                tool=call.name,
                task=task,
                ok=ok,
                error="" if ok else result[:300],
            )
            log.append({"tool": call.name, "arguments": call.arguments, "ok": ok, "result": result[:500]})
            messages.append(Message("tool", result[:20000], tool_call_id=call.id))
    return LoopResult("", max_turns, "max_turns", log)
