"""LLM layer: providers (fake SDK clients), budget metering, structured output, tool loop. No network."""

import json
from types import SimpleNamespace as NS

import pytest

from research_agent.budget import Budget, BudgetExceeded
from research_agent.config import BudgetConfig, LLMConfig
from research_agent.llm.base import (
    LLMResponse,
    Message,
    MeteredLLM,
    ScriptedLLM,
    StructuredOutputError,
    ToolCall,
    ToolSpec,
    extract_json,
    untrusted,
)
from research_agent.llm.providers import AnthropicProvider, OpenAIProvider, build_provider
from research_agent.llm.tool_loop import Tool, run_tool_loop
from research_agent.models import Queries
from research_agent.storage import Store


def metered(tmp_path, responses, **budget):
    store = Store(tmp_path / "db.sqlite")
    cfg = LLMConfig(provider="openai", model="m", price_per_mtok_input=1.0, price_per_mtok_output=2.0)
    return MeteredLLM(ScriptedLLM(responses), store, Budget(store, BudgetConfig(**budget)), cfg), store


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_usage_and_cost_are_recorded_from_provider_counts(tmp_path):
    llm, store = metered(tmp_path, [LLMResponse(text="hi", input_tokens=1000, output_tokens=500)])
    llm.complete("task_a", [Message("user", "x")])
    row = store.query("SELECT * FROM llm_usage")[0]
    assert (row["task"], row["input_tokens"], row["output_tokens"]) == ("task_a", 1000, 500)
    assert row["cost_usd"] == pytest.approx((1000 * 1.0 + 500 * 2.0) / 1e6)


def test_budget_is_enforced_before_the_call(tmp_path):
    llm, _ = metered(
        tmp_path, [LLMResponse(text="a", input_tokens=60, output_tokens=60), "never sent"], max_llm_tokens=100
    )
    llm.complete("t", [Message("user", "x")])
    with pytest.raises(BudgetExceeded, match="token budget"):
        llm.complete("t", [Message("user", "x")])
    assert len(llm.provider.calls) == 1  # the second request never reached the provider


def test_cost_budget(tmp_path):
    llm, _ = metered(
        tmp_path,
        [LLMResponse(text="a", input_tokens=2_000_000, output_tokens=0), "x"],
        max_llm_cost_usd=1.5,
        max_llm_tokens=10_000_000,
    )
    llm.complete("t", [Message("user", "x")])
    with pytest.raises(BudgetExceeded, match="cost budget"):
        llm.complete("t", [Message("user", "x")])


def test_structured_output_gives_up_after_retries(tmp_path):
    llm, store = metered(tmp_path, ["bad", "worse", "{}"])
    assert llm.structured("q", "sys", "user", Queries, retries=2).queries == []
    llm2, _ = metered(tmp_path / "b", ['{"queries": 5}'] * 3)
    with pytest.raises(StructuredOutputError):
        llm2.structured("q", "sys", "user", Queries, retries=2)


def test_untrusted_wrapper_truncates_and_labels():
    w = untrusted("paper", "x" * 50, max_chars=10)
    assert w.startswith('<untrusted_data source="paper">') and "truncated 40 chars" in w


def _tools(log):
    def add(a, b):
        log.append((a, b))
        return str(a + b)

    def boom():
        raise RuntimeError("disk on fire")

    num = {"type": "integer"}
    return [Tool(ToolSpec("add", "add", {"type": "object", "properties": {"a": num, "b": num}, "required": ["a", "b"]}), add),
            Tool(ToolSpec("boom", "fails", {"type": "object", "properties": {}, "required": []}), boom)]  # fmt: skip


def call(name, **args):
    return LLMResponse(tool_calls=[ToolCall(f"id-{name}", name, args)])


def test_tool_loop_executes_validates_and_survives_tool_errors(tmp_path):
    log = []
    llm, store = metered(
        tmp_path, [call("add", a=2, b=3), call("add", a=1), call("rm_rf", path="/"), call("boom"), "The answer is 5."]
    )
    res = run_tool_loop(llm, "t", "sys", "add 2 and 3", _tools(log))
    assert res.final_text == "The answer is 5." and res.stopped == "done" and log == [(2, 3)]
    assert [c["ok"] for c in res.tool_calls] == [True, False, False, False]
    assert (
        "bad arguments" in res.tool_calls[1]["result"]
        and "unknown tool" in res.tool_calls[2]["result"]
        and "disk on fire" in res.tool_calls[3]["result"]
    )
    sent = llm.provider.calls[-1]
    assert [m.role for m in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert sent[3].content == "5" and sent[3].tool_call_id == "id-add"
    assert len(store.events("tool_failure")) == 3


def test_tool_loop_is_bounded(tmp_path):
    llm, _ = metered(tmp_path, [call("add", a=1, b=1)] * 10)
    res = run_tool_loop(llm, "t", "s", "u", _tools([]), max_turns=4)
    assert res.stopped == "max_turns" and res.turns == 4 and len(llm.provider.calls) == 4


# ---- provider adapters against fake SDK clients -------------------------------------------------

CONVERSATION = [
    Message("system", "be careful"), Message("user", "hi"),
    Message("assistant", "", tool_calls=[ToolCall("c1", "add", {"a": 1, "b": 2}), ToolCall("c2", "add", {"a": 3, "b": 4})]),
    Message("tool", "3", tool_call_id="c1"), Message("tool", "7", tool_call_id="c2"),
]  # fmt: skip
SPEC = [ToolSpec("add", "adds", {"type": "object", "properties": {}})]


def test_openai_provider_request_and_response_mapping():
    captured = {}

    def create(**kw):
        captured.update(kw)
        msg = NS(content=None, tool_calls=[NS(id="x1", function=NS(name="add", arguments='{"a": 5, "b": 6}'))])
        return NS(
            choices=[NS(message=msg, finish_reason="tool_calls")], usage=NS(prompt_tokens=11, completion_tokens=7)
        )

    p = OpenAIProvider("some-model", client=NS(chat=NS(completions=NS(create=create))))
    r = p.complete(CONVERSATION, tools=SPEC, json_mode=True, max_tokens=99)
    assert captured["model"] == "some-model" and captured["max_completion_tokens"] == 99
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["tools"][0] == {
        "type": "function",
        "function": {"name": "add", "description": "adds", "parameters": SPEC[0].parameters},
    }
    m = captured["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "tool"]
    assert (
        json.loads(m[2]["tool_calls"][0]["function"]["arguments"]) == {"a": 1, "b": 2} and m[3]["tool_call_id"] == "c1"
    )
    assert r.tool_calls[0].arguments == {"a": 5, "b": 6} and (r.input_tokens, r.output_tokens) == (11, 7)


def test_anthropic_provider_request_and_response_mapping():
    captured = {}

    def create(**kw):
        captured.update(kw)
        content = [
            NS(type="thinking", thinking=""),
            NS(type="text", text="ok "),
            NS(type="tool_use", id="t1", name="add", input={"a": 1, "b": 1}),
        ]
        return NS(content=content, stop_reason="tool_use", usage=NS(input_tokens=20, output_tokens=9))

    client = NS(
        beta=NS(messages=NS(create=create)), messages=NS(create=lambda **kw: pytest.fail("fallback path expected"))
    )
    p = AnthropicProvider(client=client)
    r = p.complete(CONVERSATION, tools=SPEC)
    assert captured["model"] == "claude-opus-5-5" and captured["system"] == "be careful"
    assert captured["fallbacks"] == "default" and captured["betas"] == ["server-side-fallback-2026-07-01"]
    assert "thinking" not in captured and "temperature" not in captured and "tool_choice" not in captured
    assert captured["tools"] == [{"name": "add", "description": "adds", "input_schema": SPEC[0].parameters}]
    m = captured["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "user"]  # both tool results travel in ONE user message
    assert [b["tool_use_id"] for b in m[2]["content"]] == ["c1", "c2"]
    assert r.text == "ok " and r.tool_calls[0].name == "add" and (r.input_tokens, r.output_tokens) == (20, 9)
    # provider content (including thinking blocks) is replayed verbatim on the next turn
    _, replay = AnthropicProvider._convert([Message("user", "x"), Message("assistant", "ok", raw=r.raw)])
    assert replay[1]["content"] is r.raw


def test_anthropic_refusal_is_an_error_not_an_empty_answer():
    client = NS(
        messages=NS(
            create=lambda **kw: NS(content=[], stop_reason="refusal", usage=NS(input_tokens=1, output_tokens=0))
        )
    )
    with pytest.raises(Exception, match="declined"):
        AnthropicProvider(client=client, refusal_fallback=False).complete([Message("user", "x")])


def test_build_provider_none_means_no_llm():
    assert build_provider(LLMConfig(provider="none")) is None
