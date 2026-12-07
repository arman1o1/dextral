"""Provider-agnostic LLM adapters for dextral (zero external dependencies).

Includes:
- OpenAICompatibleProvider: stdlib urllib client for OpenAI, Ollama, vLLM,
  OpenRouter, DeepSeek, Groq, and any /chat/completions endpoint.
- ScriptedProvider: deterministic provider for unit tests and zero-key demos.
- ReplayProvider: offline deterministic replay from a saved JSONL EventStream.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from dextral.events import EventStream, EventType


@dataclass(frozen=True)
class ToolCall:
    """A single structured tool invocation emitted by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenUsage:
    """Prompt, cached-prompt, and completion token counters."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized LLM completion response."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMProvider(Protocol):
    """Protocol implemented by all dextral LLM providers."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        allowed_prefixes: tuple[str, ...] | None = None,
    ) -> ProviderResponse: ...


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": text}
    return {}


class OpenAICompatibleProvider:
    """Zero-dependency HTTP client for OpenAI-compatible /chat/completions APIs."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        allowed_prefixes: tuple[str, ...] | None = None,
    ) -> ProviderResponse:
        del allowed_prefixes  # Enforced in ToolStateMachine without mutating tools payload.
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "dextral/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return self._parse_response(data)
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"LLM API error {exc.code}: {detail}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"LLM request failed: {exc}") from exc

        raise RuntimeError(f"LLM request failed after retries: {last_err}")

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResponse:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response contained no choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")
        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=_parse_tool_args(fn.get("arguments")),
                )
            )
        usage_raw = data.get("usage") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        )
        return ProviderResponse(
            content=content,
            tool_calls=tuple(parsed_calls),
            usage=usage,
        )


class ScriptedProvider:
    """Deterministic scripted provider for tests and offline demos."""

    def __init__(self, responses: Sequence[ProviderResponse]) -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.recorded_requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        allowed_prefixes: tuple[str, ...] | None = None,
    ) -> ProviderResponse:
        del allowed_prefixes
        self.recorded_requests.append((list(messages), list(tools)))
        if self._cursor >= len(self._responses):
            return ProviderResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"auto_done_{self._cursor}",
                        name="task_complete",
                        arguments={"summary": "Scripted sequence exhausted."},
                    ),
                ),
            )
        resp = self._responses[self._cursor]
        self._cursor += 1
        return resp


class ReplayProvider:
    """Replays assistant turns from a recorded JSONL EventStream deterministically."""

    def __init__(self, stream: EventStream) -> None:
        responses: list[ProviderResponse] = []
        for event in stream.events:
            if event.event_type == EventType.TOOL_CALL:
                responses.append(
                    ProviderResponse(
                        content=event.content,
                        tool_calls=(
                            ToolCall(
                                id=event.tool_call_id or f"replay_{event.seq}",
                                name=event.tool_name or "",
                                arguments=dict(event.tool_args or {}),
                            ),
                        ),
                    )
                )
            elif event.event_type == EventType.ASSISTANT:
                responses.append(ProviderResponse(content=event.content))
        self._delegate = ScriptedProvider(responses)

    @property
    def recorded_requests(self) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
        return self._delegate.recorded_requests

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        allowed_prefixes: tuple[str, ...] | None = None,
    ) -> ProviderResponse:
        return self._delegate.complete(messages, tools, allowed_prefixes=allowed_prefixes)
