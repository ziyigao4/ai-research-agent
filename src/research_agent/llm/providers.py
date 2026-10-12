"""Real LLM providers. SDKs are imported lazily so the platform runs without them.

API keys are read from the environment by the SDKs (OPENAI_API_KEY / ANTHROPIC_API_KEY);
they are never accepted as arguments, stored, or logged.

Status: request construction and response parsing are unit-tested against fake SDK
clients; live calls are NOT exercised in CI. See docs/GETTING_STARTED.md "API smoke test".
"""

from __future__ import annotations

import json
from typing import Any

from ..config import LLMConfig
from .base import LLMError, LLMProvider, LLMResponse, Message, ToolCall


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, client: Any = None):
        if client is None:
            try:
                import openai
            except ImportError as e:
                raise LLMError("openai SDK not installed: pip install 'research-agent[openai]'") from e
            client = openai.OpenAI()
        self.client, self.model = client, model

    @staticmethod
    def _convert(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            elif m.role == "assistant" and m.tool_calls:
                calls = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in m.tool_calls
                ]
                out.append({"role": "assistant", "content": m.content or None, "tool_calls": calls})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def complete(self, messages, tools=None, json_mode=False, max_tokens=4096) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._convert(messages),
            "max_completion_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        calls = []
        for c in choice.message.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_invalid_json": c.function.arguments}
            calls.append(ToolCall(c.id, c.function.name, args))
        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=calls,
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            stop_reason=choice.finish_reason or "stop",
            raw=resp,
        )


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str = "claude-opus-5-5", client: Any = None, refusal_fallback: bool = True):
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("anthropic SDK not installed: pip install 'research-agent[anthropic]'") from e
            client = anthropic.Anthropic()
        self.client, self.model, self.refusal_fallback = client, model, refusal_fallback

    @staticmethod
    def _convert(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # All results for one assistant turn must travel in a single user message.
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.role == "assistant":
                if m.raw is not None:  # replay provider content (incl. thinking blocks) unchanged
                    out.append({"role": "assistant", "content": m.raw})
                else:
                    blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
                    blocks += [
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls
                    ]
                    out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": "user", "content": m.content})
        return system, out

    def complete(self, messages, tools=None, json_mode=False, max_tokens=4096) -> LLMResponse:
        system, msgs = self._convert(messages)
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max(max_tokens, 16000), "messages": msgs}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
            ]
        if self.refusal_fallback:
            # A safety-classifier decline is re-run server-side on Anthropic's recommended fallback model.
            resp = self.client.beta.messages.create(betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise LLMError("model declined the request (stop_reason=refusal)")
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason or "stop",
            raw=resp.content,
        )


def build_provider(cfg: LLMConfig) -> LLMProvider | None:
    """None means heuristic mode: no LLM is configured and none will be called."""
    if cfg.provider == "none":
        return None
    if cfg.provider == "openai":
        if not cfg.model:
            raise LLMError("llm.model must be set in project.yaml for the openai provider")
        return OpenAIProvider(cfg.model)
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg.model or "claude-opus-5-5")
    raise LLMError(f"unknown provider {cfg.provider}")
