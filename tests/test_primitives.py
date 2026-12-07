"""Unit tests for dextral core context-engineering primitives."""

from __future__ import annotations

from pathlib import Path

import pytest

from dextral.cache import PrefixCacheMonitor
from dextral.compactor import ContextCompactor
from dextral.events import EventStream, EventType
from dextral.masking import AgentPhase, ToolStateMachine
from dextral.planner import TaskStatus, TodoItem, TodoPlanner


def test_event_stream_append_only_jsonl_and_fork(tmp_path: Path) -> None:
    stream = EventStream()
    stream.append(EventType.USER, "Build a report", step=0)
    stream.append(
        EventType.TOOL_CALL,
        "",
        step=1,
        tool_name="file_write",
        tool_call_id="c1",
        tool_args={"b": 2, "a": 1},
    )
    stream.append(
        EventType.TOOL_RESULT,
        "Wrote report.md",
        step=1,
        tool_name="file_write",
        tool_call_id="c1",
    )

    # Canonical serialization sorts JSON args keys and omits volatile created_at.
    msgs = stream.to_messages("STATIC SYSTEM")
    assert msgs[0] == {"role": "system", "content": "STATIC SYSTEM"}
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"a":1,"b":2}'
    assert "created_at" not in str(msgs)

    # JSONL round-trip preserves exact sequence and prefix hash.
    ledger = tmp_path / "ledger.jsonl"
    stream.save_jsonl(ledger)
    loaded = EventStream.load_jsonl(ledger)
    assert len(loaded) == 3
    assert loaded.prefix_hash("STATIC SYSTEM") == stream.prefix_hash("STATIC SYSTEM")

    # Forking creates an independent checkpoint without mutating original.
    forked = loaded.fork_at(2)
    assert len(forked) == 2
    assert len(loaded) == 3
    with pytest.raises(IndexError):
        loaded.fork_at(99)


def test_prefix_cache_monitor_clean_vs_broken() -> None:
    monitor = PrefixCacheMonitor()
    tools = [{"type": "function", "function": {"name": "file_read"}}]
    m0 = [{"role": "system", "content": "You are dextral."}, {"role": "user", "content": "Hi"}]
    m1 = [*m0, {"role": "assistant", "content": "Working..."}]
    m2 = [*m1, {"role": "user", "content": "Next step"}]

    r0 = monitor.record_request(0, m0, tools)
    r1 = monitor.record_request(1, m1, tools)
    r2 = monitor.record_request(2, m2, tools)

    assert not r0.cache_broken
    assert not r1.cache_broken and r1.hit_ratio > 0.7
    assert not r2.cache_broken and r2.hit_ratio > 0.7
    assert monitor.report().is_clean

    # Mutating system prompt triggers a cache break alert.
    m3_bad = [{"role": "system", "content": "You are dextral. Time=12:00"}, *m2[1:]]
    r3 = monitor.record_request(3, m3_bad, tools)
    assert r3.cache_broken
    assert r3.break_reason == "system_prompt_mutated"
    assert not monitor.report().is_clean

    # Reordering or mutating tools triggers tool_definitions_mutated.
    tools_mutated = [{"type": "function", "function": {"name": "shell_exec"}}]
    r4 = monitor.record_request(4, m3_bad, tools_mutated)
    assert r4.cache_broken
    assert r4.break_reason == "tool_definitions_mutated"


def test_context_compactor_inline_and_restorable_offload(tmp_path: Path) -> None:
    compactor = ContextCompactor(tmp_path, max_inline_chars=200, preview_lines=2)

    short = compactor.compact("ok", tool_name="shell_exec", step=1)
    assert not short.offloaded
    assert short.content == "ok"

    big_payload = "\n".join(f"line-{i:03d}: payload data" for i in range(40))
    res = compactor.compact(big_payload, tool_name="shell_exec", step=2)
    assert res.offloaded
    assert res.record is not None
    assert "OFFLOADED OBSERVATION" in res.content
    assert "line-000" in res.content
    assert "line-039" in res.content
    assert compactor.restore(res.record.relative_path) == big_payload

    with pytest.raises(ValueError):
        compactor.restore("../../etc/passwd")


def test_todo_planner_round_trip_and_recitation(tmp_path: Path) -> None:
    planner = TodoPlanner(tmp_path)
    planner.set_plan(
        "Ship v0.1",
        [
            TodoItem("Write code", TaskStatus.DONE),
            TodoItem("Run tests", TaskStatus.IN_PROGRESS),
            TodoItem("Tag release", TaskStatus.PENDING),
        ],
    )
    assert (tmp_path / "todo.md").exists()

    recitation = planner.render_recitation()
    assert "Progress: 1/3 complete" in recitation
    assert "0. [x] Write code" in recitation
    assert "1. [/] Run tests" in recitation

    planner.update_item(1, TaskStatus.DONE)
    reloaded = TodoPlanner(tmp_path)
    items = reloaded.load()
    assert reloaded.goal == "Ship v0.1"
    assert [it.status for it in items] == [TaskStatus.DONE, TaskStatus.DONE, TaskStatus.PENDING]


def test_tool_state_machine_masks_without_removing() -> None:
    sm = ToolStateMachine(initial_phase=AgentPhase.PLAN)
    assert sm.check_tool("plan_update").allowed
    assert sm.check_tool("file_read").allowed

    blocked = sm.check_tool("shell_exec")
    assert not blocked.allowed
    assert "masked in phase 'plan'" in blocked.reason

    sm.transition(AgentPhase.EXECUTE)
    assert sm.check_tool("shell_exec").allowed
    sm.transition(AgentPhase.FINISH)
    assert sm.check_tool("task_complete").allowed
    assert not sm.check_tool("file_write").allowed
