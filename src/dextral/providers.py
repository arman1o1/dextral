"""Provider-agnostic LLM adapters for dextral (zero external dependencies).

Includes:
- OpenAICompatibleProvider: stdlib urllib client for OpenAI (GPT 6.2 series), Ollama,
  vLLM, OpenRouter, DeepSeek, Groq, and any /chat/completions endpoint.
- GeminiProvider: stdlib urllib client for Google Gemini (Gemini 4 series) via
  the native /v1beta/models/<model>:generateContent endpoint.
- AnthropicProvider: stdlib urllib client for Anthropic Claude (Claude 5.5 series)
  via the native /v1/messages endpoint with prompt caching support.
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


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata and defaults for a built-in LLM provider."""

    name: str
    default_model: str
    models: tuple[str, ...]
    default_base_url: str
    api_key_env: str
    fallback_api_key_envs: tuple[str, ...] = ()


SUPPORTED_PROVIDERS: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        name="openai",
        default_model="gpt-6.2-sol",
        models=("gpt-6.2-sol", "gpt-6.2-astra"),
        default_base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        default_model="gemini-4-neon",
        models=(
            "gemini-4-neon",
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-argon",
        ),
        default_base_url="https://generativelanguage.googleapis.com",
        api_key_env="GEMINI_API_KEY",
        fallback_api_key_envs=("GOOGLE_API_KEY",),
    ),
    "claude": ProviderSpec(
        name="claude",
        default_model="claude-sonnet-5-5",
        models=("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"),
        default_base_url="https://api.anthropic.com",
        api_key_env="ANTHROPIC_API_KEY",
    ),
}


def normalize_provider_name(name: str) -> str:
    """Normalize a provider alias (e.g. 'anthropic' -> 'claude') and validate it."""
    normalized = name.strip().lower()
    if normalized == "anthropic":
        normalized = "claude"
    if normalized not in SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"Unsupported provider '{name}'. Choose from: {supported}")
    return normalized


def infer_provider_from_model(model: str) -> str | None:
    """Infer a built-in provider name from a model identifier prefix, or None."""
    lowered = model.strip().lower()
    if not lowered:
        return None
    if lowered.startswith("gemini"):
        return "gemini"
    if lowered.startswith("claude"):
        return "claude"
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return None


def _post_json(
    endpoint: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    """POST canonical JSON to an HTTP endpoint with exponential backoff retries."""
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
            if not isinstance(parsed, dict):
                raise RuntimeError("LLM API response was not a JSON object.")
            return parsed
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API error {exc.code}: {detail}") from exc
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise RuntimeError(f"LLM request failed: {exc}") from exc

    raise RuntimeError(f"LLM request failed after retries: {last_err}")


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

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "dextral/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = _post_json(
            endpoint,
            payload,
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return self._parse_response(data)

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


class GeminiProvider:
    """Zero-dependency HTTP client for Google Gemini (Gemini 4 series) generateContent API."""

    def __init__(
        self,
        model: str = "gemini-4-neon",
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com",
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
        )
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
        endpoint = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        payload = self._build_payload(messages, tools, temperature=self.temperature)
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "dextral/0.1.0",
        }
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        data = _post_json(
            endpoint,
            payload,
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return self._parse_response(data)

    @classmethod
    def _sanitize_gemini_schema(cls, schema: Any) -> Any:
        if isinstance(schema, dict):
            return {
                key: cls._sanitize_gemini_schema(value)
                for key, value in schema.items()
                if key != "default"
            }
        if isinstance(schema, list):
            return [cls._sanitize_gemini_schema(item) for item in schema]
        return schema

    @classmethod
    def _build_payload(
        cls,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        def _append_content(role: str, parts: list[dict[str, Any]]) -> None:
            if not parts:
                return
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": list(parts)})

        for msg in messages:
            role = str(msg.get("role") or "")
            if role == "system":
                text = str(msg.get("content") or "").strip()
                if text:
                    system_texts.append(text)
            elif role == "user":
                _append_content("user", [{"text": str(msg.get("content") or "")}])
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                text = str(msg.get("content") or "")
                if text:
                    parts.append({"text": text})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    parts.append(
                        {
                            "functionCall": {
                                "name": str(fn.get("name") or ""),
                                "args": _parse_tool_args(fn.get("arguments")),
                            }
                        }
                    )
                _append_content("model", parts)
            elif role == "tool":
                _append_content(
                    "user",
                    [
                        {
                            "functionResponse": {
                                "name": str(msg.get("name") or "tool"),
                                "response": {"output": str(msg.get("content") or "")},
                            }
                        }
                    ],
                )

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        if tools:
            declarations: list[dict[str, Any]] = []
            for tool in tools:
                fn = tool.get("function") or {}
                declarations.append(
                    {
                        "name": str(fn.get("name") or ""),
                        "description": str(fn.get("description") or ""),
                        "parameters": cls._sanitize_gemini_schema(fn.get("parameters") or {}),
                    }
                )
            payload["tools"] = [{"functionDeclarations": declarations}]
        return payload

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResponse:
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini response contained no candidates.")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text_chunks: list[str] = []
        parsed_calls: list[ToolCall] = []

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                text_val = str(part.get("text") or "")
                if text_val:
                    text_chunks.append(text_val)
            if "functionCall" in part:
                fc = part.get("functionCall") or {}
                parsed_calls.append(
                    ToolCall(
                        id=str(fc.get("id") or f"gemini_call_{idx}"),
                        name=str(fc.get("name") or ""),
                        arguments=_parse_tool_args(fc.get("args")),
                    )
                )

        usage_raw = data.get("usageMetadata") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("promptTokenCount") or 0),
            cached_tokens=int(usage_raw.get("cachedContentTokenCount") or 0),
            completion_tokens=int(usage_raw.get("candidatesTokenCount") or 0),
        )
        return ProviderResponse(
            content="".join(text_chunks),
            tool_calls=tuple(parsed_calls),
            usage=usage,
        )


class AnthropicProvider:
    """Zero-dependency HTTP client for Anthropic Claude (Claude 5.5 series) Messages API."""

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        anthropic_version: str = "2023-06-01",
        enable_prompt_caching: bool = True,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.anthropic_version = anthropic_version
        self.enable_prompt_caching = enable_prompt_caching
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
        endpoint = f"{self.base_url}/v1/messages"
        payload = self._build_payload(
            messages,
            tools,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_prompt_caching=self.enable_prompt_caching,
        )
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "dextral/0.1.0",
            "anthropic-version": self.anthropic_version,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        data = _post_json(
            endpoint,
            payload,
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return self._parse_response(data)

    @staticmethod
    def _build_payload(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int = 8192,
        temperature: float = 0.0,
        enable_prompt_caching: bool = True,
    ) -> dict[str, Any]:
        system_texts: list[str] = []
        converted_messages: list[dict[str, Any]] = []

        def _append_message(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            if converted_messages and converted_messages[-1]["role"] == role:
                converted_messages[-1]["content"].extend(blocks)
            else:
                converted_messages.append({"role": role, "content": list(blocks)})

        for msg in messages:
            role = str(msg.get("role") or "")
            if role == "system":
                text = str(msg.get("content") or "").strip()
                if text:
                    system_texts.append(text)
            elif role == "user":
                _append_message("user", [{"type": "text", "text": str(msg.get("content") or "")}])
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                text = str(msg.get("content") or "")
                if text:
                    blocks.append({"type": "text", "text": text})
                for idx, tc in enumerate(msg.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{idx}"),
                            "name": str(fn.get("name") or ""),
                            "input": _parse_tool_args(fn.get("arguments")),
                        }
                    )
                _append_message("assistant", blocks)
            elif role == "tool":
                _append_message(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": str(msg.get("tool_call_id") or ""),
                            "content": str(msg.get("content") or ""),
                        }
                    ],
                )

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": converted_messages,
        }
        if system_texts:
            joined_system = "\n\n".join(system_texts)
            if enable_prompt_caching:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": joined_system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                payload["system"] = joined_system

        if tools:
            anthropic_tools: list[dict[str, Any]] = []
            for tool in tools:
                fn = tool.get("function") or {}
                anthropic_tools.append(
                    {
                        "name": str(fn.get("name") or ""),
                        "description": str(fn.get("description") or ""),
                        "input_schema": fn.get("parameters")
                        or {"type": "object", "properties": {}},
                    }
                )
            if enable_prompt_caching and anthropic_tools:
                anthropic_tools[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = anthropic_tools

        return payload

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ProviderResponse:
        blocks = data.get("content") or []
        text_chunks: list[str] = []
        parsed_calls: list[ToolCall] = []

        for idx, block in enumerate(blocks):
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_val = str(block.get("text") or "")
                if text_val:
                    text_chunks.append(text_val)
            elif block_type == "tool_use":
                parsed_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"claude_call_{idx}"),
                        name=str(block.get("name") or ""),
                        arguments=_parse_tool_args(block.get("input")),
                    )
                )

        usage_raw = data.get("usage") or {}
        input_tokens = int(usage_raw.get("input_tokens") or 0)
        cache_creation = int(usage_raw.get("cache_creation_input_tokens") or 0)
        cache_read = int(usage_raw.get("cache_read_input_tokens") or 0)
        output_tokens = int(usage_raw.get("output_tokens") or 0)

        usage = TokenUsage(
            prompt_tokens=input_tokens + cache_creation + cache_read,
            cached_tokens=cache_read,
            completion_tokens=output_tokens,
        )
        return ProviderResponse(
            content="".join(text_chunks),
            tool_calls=tuple(parsed_calls),
            usage=usage,
        )


def create_provider(
    provider: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
    timeout: float = 60.0,
    max_retries: int = 2,
) -> LLMProvider:
    """Instantiate a built-in LLMProvider ('openai', 'gemini', or 'claude')."""
    canonical = normalize_provider_name(provider)
    spec = SUPPORTED_PROVIDERS[canonical]
    resolved_model = model or spec.default_model
    resolved_base_url = base_url or spec.default_base_url

    if canonical == "gemini":
        return GeminiProvider(
            model=resolved_model,
            api_key=api_key,
            base_url=resolved_base_url,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
    if canonical == "claude":
        return AnthropicProvider(
            model=resolved_model,
            api_key=api_key,
            base_url=resolved_base_url,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
        )
    return OpenAICompatibleProvider(
        model=resolved_model,
        api_key=api_key,
        base_url=resolved_base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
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
