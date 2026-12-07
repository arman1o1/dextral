"""Regression tests added during two-pass adversarial code review."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dextral.agent import Agent, AgentConfig
from dextral.compactor import ContextCompactor
from dextral.events import EventType
from dextral.masking import AgentPhase
from dextral.providers import ProviderResponse, ScriptedProvider, ToolCall
from dextral.sandbox import Tool, ToolRegistry, ToolResult, WorkspaceSandbox, _SafeRedirectHandler


def test_compactor_caps_huge_single_line_payload(tmp_path: Path) -> None:
    compactor = ContextCompactor(
        tmp_path,
        max_inline_chars=200,
        preview_lines=3,
        max_preview_line_chars=80,
    )
    giant_single_line = "{" + '"k":"v",' * 500 + '"end":1}'
    res = compactor.compact(giant_single_line, tool_name="web_fetch", step=1)
    assert res.offloaded
    assert res.record is not None
    assert len(res.content) < 500
    assert compactor.restore(res.record.relative_path) == giant_single_line


def test_safe_redirect_handler_blocks_loopback_redirect() -> None:
    handler = _SafeRedirectHandler(allow_private_urls=False)
    req = urllib.request.Request("https://example.com/start")
    with pytest.raises(urllib.error.URLError, match="blocked private or loopback"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/admin")


def test_sandbox_validates_line_ranges_and_timeout(tmp_path: Path) -> None:
    sb = WorkspaceSandbox(tmp_path)
    sb.file_write("sample.txt", "one\ntwo\n")
    assert not sb.file_read("sample.txt", start_line=0).ok
    assert not sb.file_read("sample.txt", start_line=3, end_line=1).ok
    assert not sb.shell_exec("echo hi", timeout=0).ok


def test_agent_handles_tool_exception_and_loop_detection(tmp_path: Path) -> None:
    def _boom(_args: dict[str, object]) -> ToolResult:
        raise RuntimeError("boom")

    def _ok(_args: dict[str, object]) -> ToolResult:
        return ToolResult(output="same output", ok=True)

    registry = ToolRegistry(
        [
            Tool(name="file_boom", description="Fails", parameters={}, handler=_boom),
            Tool(name="file_ping", description="Pings", parameters={}, handler=_ok),
            Tool(
                name="task_complete",
                description="Done",
                parameters={},
                handler=lambda a: ToolResult(
                    output=str(a.get("summary", "")),
                    ok=True,
                    metadata={"terminal": True, "summary": str(a.get("summary", ""))},
                ),
            ),
        ]
    )
    provider = ScriptedProvider(
        [
            ProviderResponse(tool_calls=(ToolCall(id="e1", name="file_boom", arguments={}),)),
            ProviderResponse(tool_calls=(ToolCall(id="p1", name="file_ping", arguments={}),)),
            ProviderResponse(tool_calls=(ToolCall(id="p2", name="file_ping", arguments={}),)),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="d1",
                        name="task_complete",
                        arguments={"summary": "Recovered from crash and loop."},
                    ),
                )
            ),
        ]
    )
    agent = Agent(
        provider=provider,
        workspace=tmp_path,
        config=AgentConfig(max_repeated_actions=2),
        registry=registry,
    )
    result = agent.run("Test resilience")
    assert result.completed
    assert result.cache_report.is_clean
    assert any(
        ev.event_type == EventType.ERROR and "RuntimeError: boom" in ev.content
        for ev in agent.stream.events
    )
    assert any(
        ev.event_type == EventType.SYSTEM_NOTE and ev.metadata.get("loop_warning")
        for ev in agent.stream.events
    )


def test_agent_resume_restores_phase_and_multi_call_content_not_duplicated(tmp_path: Path) -> None:
    p1 = ScriptedProvider(
        [
            ProviderResponse(
                content="Switching to finish phase",
                tool_calls=(
                    ToolCall(id="a1", name="plan_update", arguments={"phase": "finish"}),
                    ToolCall(id="a2", name="plan_update", arguments={"goal": "Done"}),
                ),
            )
        ]
    )
    agent1 = Agent(provider=p1, workspace=tmp_path, config=AgentConfig(max_steps=1))
    r1 = agent1.run("Check resume phase")
    assert not r1.completed

    tool_call_events = [ev for ev in agent1.stream.events if ev.event_type == EventType.TOOL_CALL]
    assert tool_call_events[0].content == "Switching to finish phase"
    assert tool_call_events[1].content == ""

    # Resumed agent starts in FINISH phase, so file_write is masked.
    p2 = ScriptedProvider(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="b1",
                        name="file_write",
                        arguments={"path": "nope.txt", "content": "x"},
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="b2",
                        name="task_complete",
                        arguments={"summary": "Resumed in finish phase."},
                    ),
                )
            ),
        ]
    )
    agent2 = Agent(provider=p2, workspace=tmp_path)
    r2 = agent2.resume(r1.ledger_path)
    assert r2.completed
    assert agent2.state_machine.phase == AgentPhase.FINISH
    assert any(
        ev.event_type == EventType.ERROR and "masked in phase 'finish'" in ev.content
        for ev in agent2.stream.events
    )
