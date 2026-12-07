"""Tests for LLM providers (OpenAICompatibleProvider parsing, ScriptedProvider, ReplayProvider)."""

from __future__ import annotations

from dextral.events import EventStream, EventType
from dextral.providers import OpenAICompatibleProvider, ReplayProvider, ScriptedProvider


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
