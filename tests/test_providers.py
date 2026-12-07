"""Tests for LLM providers (OpenAI, Gemini, Claude, Scripted, Replay)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import pytest

from dextral.events import EventStream, EventType
from dextral.providers import (
    SUPPORTED_PROVIDERS,
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    ReplayProvider,
    ScriptedProvider,
    create_provider,
    infer_provider_from_model,
    normalize_provider_name,
)


def test_openai_provider_parses_tool_calls_and_cached_tokens() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": "Checking workspace.",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "file_list",
                                "arguments": '{"path": "."}',
                            },
                        },
                        {
                            "id": "call_bad_json",
                            "type": "function",
                            "function": {
                                "name": "file_read",
                                "arguments": "{not-json",
                            },
                        },
                    ],
                }
            }
        ],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 45,
            "prompt_tokens_details": {"cached_tokens": 960},
        },
    }
    parsed = OpenAICompatibleProvider._parse_response(payload)
    assert parsed.content == "Checking workspace."
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0].name == "file_list"
    assert parsed.tool_calls[0].arguments == {"path": "."}
    assert parsed.tool_calls[1].arguments == {"_raw": "{not-json"}
    assert parsed.usage.prompt_tokens == 1200
    assert parsed.usage.cached_tokens == 960
    assert parsed.usage.completion_tokens == 45


def test_scripted_and_replay_providers_are_deterministic() -> None:
    stream = EventStream()
    stream.append(EventType.USER, "Hello", step=0)
    stream.append(
        EventType.TOOL_CALL,
        "",
        step=1,
        tool_name="file_list",
        tool_call_id="c1",
        tool_args={"path": "."},
    )
    stream.append(EventType.ASSISTANT, "All done", step=2)

    replay = ReplayProvider(stream)
    r1 = replay.complete([], [])
    assert r1.tool_calls[0].name == "file_list"
    r2 = replay.complete([], [])
    assert r2.content == "All done"

    empty = ScriptedProvider([])
    fallback = empty.complete([], [])
    assert fallback.tool_calls[0].name == "task_complete"


def test_supported_providers_catalog_and_helpers() -> None:
    assert set(SUPPORTED_PROVIDERS) == {"openai", "gemini", "claude"}
    assert SUPPORTED_PROVIDERS["openai"].models == ("gpt-6.2-sol", "gpt-6.2-astra")
    assert SUPPORTED_PROVIDERS["gemini"].models == (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-4-carbon",
        "gemini-4-argon",
    )
    assert SUPPORTED_PROVIDERS["claude"].models == (
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-haiku-5-5",
    )

    assert normalize_provider_name("Anthropic") == "claude"
    assert normalize_provider_name(" GEMINI ") == "gemini"
    with pytest.raises(ValueError, match="Unsupported provider"):
        normalize_provider_name("unknown-vendor")

    assert infer_provider_from_model("gemini-4-neon") == "gemini"
    assert infer_provider_from_model("claude-opus-5-5") == "claude"
    assert infer_provider_from_model("gpt-6.2-astra") == "openai"
    assert infer_provider_from_model("qwen2.5-coder:14b") is None


def test_gemini_payload_and_response_parsing() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are dextral."},
        {"role": "user", "content": "List files"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "file_list", "arguments": '{"path":"."}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "file_list", "content": "a.py"},
        {"role": "user", "content": "[PLAN RECITATION]\n- [ ] step 1"},
    ]
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "file_list",
                "description": "List files",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "default": "."}},
                },
            },
        }
    ]
    payload = GeminiProvider._build_payload(messages, tools, temperature=0.0)
    assert payload["systemInstruction"] == {"parts": [{"text": "You are dextral."}]}
    # Tool response + following user recitation should be merged under one user turn.
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert len(payload["contents"][2]["parts"]) == 2
    assert "functionResponse" in payload["contents"][2]["parts"][0]
    assert payload["contents"][2]["parts"][1] == {"text": "[PLAN RECITATION]\n- [ ] step 1"}
    # Schema "default" keys are stripped for Gemini compatibility.
    prop_schema = payload["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["path"]
    assert prop_schema == {"type": "string"}

    raw_response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal reasoning", "thought": True},
                        {"text": "Checking files."},
                        {"functionCall": {"name": "file_read", "args": {"path": "a.py"}}},
                    ]
                }
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 500,
            "cachedContentTokenCount": 320,
            "candidatesTokenCount": 25,
        },
    }
    parsed = GeminiProvider._parse_response(raw_response)
    assert parsed.content == "Checking files."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].id == "gemini_call_2"
    assert parsed.tool_calls[0].name == "file_read"
    assert parsed.tool_calls[0].arguments == {"path": "a.py"}
    assert parsed.usage.prompt_tokens == 500
    assert parsed.usage.cached_tokens == 320
    assert parsed.usage.completion_tokens == 25


def test_anthropic_payload_and_response_parsing() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Inspect workspace"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "file_list", "arguments": '{"path":"."}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "name": "file_list", "content": "main.py"},
        {"role": "user", "content": "[SYSTEM NOTE]\nContinue"},
    ]
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "file_list",
                "description": "List files",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    payload = AnthropicProvider._build_payload(
        messages,
        tools,
        model="claude-sonnet-5-5",
        enable_prompt_caching=True,
    )
    assert payload["model"] == "claude-sonnet-5-5"
    assert payload["system"] == [
        {"type": "text", "text": "System prompt", "cache_control": {"type": "ephemeral"}}
    ]
    assert payload["tools"][0]["cache_control"] == {"type": "ephemeral"}
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    # Empty assistant text should be omitted, leaving only tool_use.
    assert payload["messages"][1]["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "file_list", "input": {"path": "."}}
    ]
    # Tool result and following user message are merged into one user content list.
    assert len(payload["messages"][2]["content"]) == 2
    assert payload["messages"][2]["content"][0]["type"] == "tool_result"
    assert payload["messages"][2]["content"][1] == {
        "type": "text",
        "text": "[SYSTEM NOTE]\nContinue",
    }

    raw_response = {
        "content": [
            {"type": "text", "text": "Reading main.py."},
            {
                "type": "tool_use",
                "id": "toolu_2",
                "name": "file_read",
                "input": {"path": "main.py"},
            },
        ],
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 400,
            "output_tokens": 30,
        },
    }
    parsed = AnthropicProvider._parse_response(raw_response)
    assert parsed.content == "Reading main.py."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].id == "toolu_2"
    assert parsed.tool_calls[0].name == "file_read"
    assert parsed.tool_calls[0].arguments == {"path": "main.py"}
    assert parsed.usage.prompt_tokens == 550
    assert parsed.usage.cached_tokens == 400
    assert parsed.usage.completion_tokens == 30


def test_create_provider_and_http_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._body = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        del timeout
        headers = {k.lower(): v for k, v in req.header_items()}
        payload = json.loads((req.data or b"{}").decode("utf-8"))
        captured.append((req.full_url, headers, payload))
        if ":generateContent" in req.full_url:
            return _FakeResp({"candidates": [{"content": {"parts": [{"text": "gemini ok"}]}}]})
        return _FakeResp({"content": [{"type": "text", "text": "claude ok"}], "usage": {}})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    gemini = create_provider("gemini", model="gemini-4-carbon", api_key="gem-secret")
    assert isinstance(gemini, GeminiProvider)
    g_resp = gemini.complete([{"role": "user", "content": "hi"}], [])
    assert g_resp.content == "gemini ok"
    assert captured[0][0] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-carbon:generateContent"
    )
    assert captured[0][1]["x-goog-api-key"] == "gem-secret"

    claude = create_provider("anthropic", model="claude-opus-5-5", api_key="ant-secret")
    assert isinstance(claude, AnthropicProvider)
    c_resp = claude.complete([{"role": "user", "content": "hi"}], [])
    assert c_resp.content == "claude ok"
    assert captured[1][0] == "https://api.anthropic.com/v1/messages"
    assert captured[1][1]["x-api-key"] == "ant-secret"
    assert captured[1][1]["anthropic-version"] == "2023-06-01"

    openai_p = create_provider("openai", api_key="oai-secret")
    assert isinstance(openai_p, OpenAICompatibleProvider)
    assert openai_p.model == "gpt-6.2-sol"
