"""Integration tests for Agent loop, KV-cache stability, offloading, replay, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dextral.agent import Agent, AgentConfig
from dextral.cli import main as cli_main
from dextral.events import EventStream, EventType
from dextral.masking import AgentPhase
from dextral.providers import ProviderResponse, ReplayProvider, ScriptedProvider, ToolCall


def test_agent_end_to_end_preserves_kv_cache_and_offloads_large_output(tmp_path: Path) -> None:
    big_text = "\n".join(f"row-{i:04d}: metric={i * 3}" for i in range(120))
    provider = ScriptedProvider(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="plan_update",
                        arguments={
                            "goal": "Generate and verify data",
                            "phase": "execute",
                            "items": [
                                {"title": "Write data file", "status": "in_progress"},
                                {"title": "Read back data", "status": "pending"},
                            ],
                        },
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="file_write",
                        arguments={"path": "big.txt", "content": big_text},
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="c3",
                        name="file_read",
                        arguments={"path": "big.txt"},
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="c4",
                        name="task_complete",
                        arguments={"summary": "Generated big.txt and verified offloaded read."},
                    ),
                )
            ),
        ]
    )

    agent = Agent(
        provider=provider,
        workspace=tmp_path,
        config=AgentConfig(max_inline_chars=300, recite_every_n_steps=2),
    )
    result = agent.run("Generate and verify data")

    assert result.completed
    assert result.status == "completed"
    assert result.steps == 4
    assert result.cache_report.is_clean
    assert result.cache_report.mean_hit_ratio > 0.5
    assert result.offloaded_count == 1
    assert result.ledger_path.exists()
    assert (tmp_path / "todo.md").exists()

    # Deterministic offline replay on a fresh workspace reproduces the outcome.
    replay_ws = tmp_path / "replay_ws"
    replay_stream = EventStream.load_jsonl(result.ledger_path)
    replay_agent = Agent(provider=ReplayProvider(replay_stream), workspace=replay_ws)
    replay_result = replay_agent.run("Generate and verify data")
    assert replay_result.completed
    assert replay_result.cache_report.is_clean
    assert (replay_ws / "big.txt").read_text(encoding="utf-8") == big_text


def test_agent_keeps_errors_and_masks_disallowed_phase_tools(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            # Attempt shell_exec while in PLAN phase -> masked without removing schema.
            ProviderResponse(
                tool_calls=(ToolCall(id="m1", name="shell_exec", arguments={"command": "echo hi"}),)
            ),
            # Switch to EXECUTE phase via plan_update.
            ProviderResponse(
                tool_calls=(ToolCall(id="m2", name="plan_update", arguments={"phase": "execute"}),)
            ),
            # Finish cleanly.
            ProviderResponse(
                tool_calls=(
                    ToolCall(id="m3", name="task_complete", arguments={"summary": "Recovered."}),
                )
            ),
        ]
    )

    agent = Agent(
        provider=provider,
        workspace=tmp_path,
        config=AgentConfig(initial_phase=AgentPhase.PLAN),
    )
    result = agent.run("Test masking")
    assert result.completed
    assert result.cache_report.is_clean

    # The masked attempt stays in the event stream ("Keep the Wrong Stuff In").
    error_events = [ev for ev in agent.stream.events if ev.event_type == EventType.ERROR]
    assert len(error_events) == 1
    assert "masked in phase 'plan'" in error_events[0].content


def test_agent_resume_from_checkpoint(tmp_path: Path) -> None:
    first_provider = ScriptedProvider(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="s1",
                        name="file_write",
                        arguments={"path": "part1.txt", "content": "hello"},
                    ),
                )
            ),
        ]
    )
    agent1 = Agent(provider=first_provider, workspace=tmp_path, config=AgentConfig(max_steps=1))
    r1 = agent1.run("Two-part job")
    assert not r1.completed
    assert r1.status == "max_steps"

    resume_provider = ScriptedProvider(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="s2",
                        name="task_complete",
                        arguments={"summary": "Finished after resume."},
                    ),
                )
            )
        ]
    )
    agent2 = Agent(provider=resume_provider, workspace=tmp_path)
    r2 = agent2.resume(r1.ledger_path)
    assert r2.completed
    assert r2.summary == "Finished after resume."


def test_cli_demo_replay_and_inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = tmp_path / "demo_ws"
    rc_run = cli_main(["run", "Verify CLI demo", "--workspace", str(ws), "--demo"])
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert "KV-Cache: clean=True" in out_run
    ledger = ws / ".dextral" / "ledger.jsonl"
    assert ledger.exists()

    rc_inspect = cli_main(["inspect", str(ledger), "--json"])
    assert rc_inspect == 0
    inspect_data = json.loads(capsys.readouterr().out)
    assert inspect_data["kv_cache_clean"] is True
    assert inspect_data["llm_steps"] == 5

    replay_ws = tmp_path / "replay_ws"
    rc_replay = cli_main(["replay", str(ledger), "--workspace", str(replay_ws)])
    assert rc_replay == 0
    assert (replay_ws / "summary.md").exists()
