"""Command-line interface for dextral."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dextral.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig
from dextral.cache import PrefixCacheMonitor
from dextral.events import EventStream, EventType
from dextral.masking import AgentPhase, ToolStateMachine
from dextral.planner import TodoPlanner
from dextral.providers import (
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderResponse,
    ReplayProvider,
    ScriptedProvider,
    ToolCall,
)
from dextral.sandbox import WorkspaceSandbox, build_default_registry


def _build_demo_provider(goal: str) -> ScriptedProvider:
    """Zero-API-key scripted walkthrough demonstrating all 6 Manus principles."""
    return ScriptedProvider(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="demo_1",
                        name="plan_update",
                        arguments={
                            "goal": goal,
                            "phase": "execute",
                            "items": [
                                {
                                    "title": "Create summary note in workspace",
                                    "status": "in_progress",
                                },
                                {"title": "Verify generated artifact", "status": "pending"},
                            ],
                        },
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="demo_2",
                        name="file_write",
                        arguments={
                            "path": "summary.md",
                            "content": f"# Dextral Demo Output\n\nGoal: {goal}\nStatus: Verified\n",
                        },
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="demo_3",
                        name="file_read",
                        arguments={"path": "summary.md", "start_line": 1, "end_line": 10},
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="demo_4",
                        name="plan_update",
                        arguments={
                            "goal": goal,
                            "phase": "finish",
                            "items": [
                                {"title": "Create summary note in workspace", "status": "done"},
                                {"title": "Verify generated artifact", "status": "done"},
                            ],
                        },
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        id="demo_5",
                        name="task_complete",
                        arguments={
                            "summary": (
                                "Created and verified summary.md inside the sandbox workspace."
                            )
                        },
                    ),
                )
            ),
        ]
    )


def _interactive_approval(command: str) -> bool:
    reply = input(f"[dextral] Allow shell command? `{command}` [y/N]: ").strip().lower()
    return reply in {"y", "yes"}


def _audit_ledger(ledger_path: Path) -> dict[str, object]:
    stream = EventStream.load_jsonl(ledger_path)
    monitor = PrefixCacheMonitor()
    audit_root = ledger_path.parent
    static_tools = build_default_registry(
        WorkspaceSandbox(audit_root, approval_mode="dry-run"),
        TodoPlanner(audit_root),
        ToolStateMachine(),
    ).schemas()
    step_events: list[int] = []
    offloaded = 0
    errors = 0

    running = EventStream()
    for ev in stream.events:
        if ev.event_type in (EventType.TOOL_CALL, EventType.ASSISTANT):
            monitor.record_request(
                step=ev.step,
                messages=running.to_messages(DEFAULT_SYSTEM_PROMPT),
                tools=static_tools,
            )
            step_events.append(ev.step)
        if ev.metadata.get("offloaded"):
            offloaded += 1
        if ev.event_type == EventType.ERROR:
            errors += 1
        running.append(
            ev.event_type,
            ev.content,
            step=ev.step,
            tool_name=ev.tool_name,
            tool_call_id=ev.tool_call_id,
            tool_args=ev.tool_args,
            metadata=ev.metadata,
        )

    report = monitor.report()
    return {
        "ledger": str(ledger_path),
        "events": len(stream),
        "llm_steps": len(step_events),
        "errors": errors,
        "offloaded_observations": offloaded,
        "kv_cache_clean": report.is_clean,
        "kv_cache_mean_hit_ratio": report.mean_hit_ratio,
        "kv_cache_alerts": len(report.alerts),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dextral",
        description="A KV-cache-first, context-engineered autonomous agent runtime and CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run an autonomous agent task inside a workspace.")
    run_p.add_argument("goal", help="Natural-language goal for the agent.")
    run_p.add_argument("--workspace", default="./dextral_workspace", help="Workspace directory.")
    run_p.add_argument(
        "--model", default="gpt-6.2-sol", help="Model name for OpenAI-compatible API."
    )
    run_p.add_argument(
        "--base-url",
        default=os.environ.get("DEXTRAL_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible API base URL.",
    )
    run_p.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable holding the API key.",
    )
    run_p.add_argument("--max-steps", type=int, default=30, help="Maximum agent steps.")
    run_p.add_argument(
        "--approval-mode",
        choices=["auto", "ask", "dry-run"],
        default="auto",
        help="Shell execution approval policy.",
    )
    run_p.add_argument(
        "--demo",
        action="store_true",
        help="Run an offline zero-API-key demonstration using ScriptedProvider.",
    )

    resume_p = sub.add_parser("resume", help="Resume an interrupted run from a JSONL ledger.")
    resume_p.add_argument("ledger", help="Path to .dextral/ledger.jsonl")
    resume_p.add_argument("--workspace", default="./dextral_workspace", help="Workspace directory.")
    resume_p.add_argument("--model", default="gpt-6.2-sol", help="Model name.")
    resume_p.add_argument(
        "--base-url",
        default=os.environ.get("DEXTRAL_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible API base URL.",
    )
    resume_p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    resume_p.add_argument("--max-steps", type=int, default=30)
    resume_p.add_argument(
        "--approval-mode",
        choices=["auto", "ask", "dry-run"],
        default="auto",
        help="Shell execution approval policy.",
    )

    replay_p = sub.add_parser("replay", help="Deterministically replay a ledger offline.")
    replay_p.add_argument("ledger", help="Path to a recorded JSONL ledger.")
    replay_p.add_argument("--workspace", default="./dextral_replay", help="Replay workspace dir.")

    inspect_p = sub.add_parser("inspect", help="Audit KV-cache stability and stats of a ledger.")
    inspect_p.add_argument("ledger", help="Path to a recorded JSONL ledger.")
    inspect_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        provider: LLMProvider
        if args.demo:
            provider = _build_demo_provider(args.goal)
        else:
            api_key = os.environ.get(args.api_key_env, "")
            provider = OpenAICompatibleProvider(
                model=args.model,
                api_key=api_key,
                base_url=args.base_url,
            )
        sandbox = WorkspaceSandbox(
            args.workspace,
            approval_mode=args.approval_mode,
            approval_callback=_interactive_approval if args.approval_mode == "ask" else None,
        )
        agent = Agent(
            provider=provider,
            workspace=args.workspace,
            config=AgentConfig(max_steps=args.max_steps, initial_phase=AgentPhase.EXECUTE),
            sandbox=sandbox,
        )
        result = agent.run(args.goal)
        print(f"Status: {result.status} ({result.steps} steps)")
        print(f"Summary: {result.summary}")
        print(
            f"KV-Cache: clean={result.cache_report.is_clean} "
            f"mean_hit_ratio={result.cache_report.mean_hit_ratio:.2%} "
            f"offloaded={result.offloaded_count}"
        )
        print(f"Ledger: {result.ledger_path}")
        return 0 if result.completed else 1

    if args.command == "resume":
        api_key = os.environ.get(args.api_key_env, "")
        provider = OpenAICompatibleProvider(
            model=args.model,
            api_key=api_key,
            base_url=args.base_url,
        )
        sandbox = WorkspaceSandbox(
            args.workspace,
            approval_mode=args.approval_mode,
            approval_callback=_interactive_approval if args.approval_mode == "ask" else None,
        )
        agent = Agent(
            provider=provider,
            workspace=args.workspace,
            config=AgentConfig(max_steps=args.max_steps),
            sandbox=sandbox,
        )
        result = agent.resume(args.ledger)
        print(f"Status: {result.status} ({result.steps} steps)")
        print(f"Summary: {result.summary}")
        return 0 if result.completed else 1

    if args.command == "replay":
        source_stream = EventStream.load_jsonl(args.ledger)
        first_user = next(
            (ev.content for ev in source_stream.events if ev.event_type == EventType.USER),
            "Replay task",
        )
        replay_provider = ReplayProvider(source_stream)
        agent = Agent(provider=replay_provider, workspace=args.workspace)
        result = agent.run(first_user)
        print(f"Replay status: {result.status} ({result.steps} steps)")
        print(f"Summary: {result.summary}")
        print(
            f"KV-Cache: clean={result.cache_report.is_clean} "
            f"mean_hit_ratio={result.cache_report.mean_hit_ratio:.2%}"
        )
        return 0 if result.completed else 1

    if args.command == "inspect":
        summary = _audit_ledger(Path(args.ledger))
        if args.as_json:
            print(json.dumps(summary, indent=2))
        else:
            for key, value in summary.items():
                print(f"{key}: {value}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
