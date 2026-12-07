"""Command-line interface for dextral."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from dextral.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig
from dextral.cache import PrefixCacheMonitor
from dextral.config import (
    DextralConfig,
    ProviderConfig,
    get_config_path,
    load_config,
    mask_secret,
    resolve_provider_settings,
    save_config,
)
from dextral.events import EventStream, EventType
from dextral.masking import AgentPhase, ToolStateMachine
from dextral.planner import TodoPlanner
from dextral.providers import (
    SUPPORTED_PROVIDERS,
    LLMProvider,
    ProviderResponse,
    ReplayProvider,
    ScriptedProvider,
    ToolCall,
    create_provider,
    normalize_provider_name,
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
        "--provider",
        choices=["openai", "gemini", "claude", "anthropic"],
        default=None,
        help="LLM provider ('openai', 'gemini', or 'claude').",
    )
    run_p.add_argument(
        "--model",
        default=None,
        help="Model name (defaults to configured or provider default model).",
    )
    run_p.add_argument(
        "--base-url",
        default=None,
        help="Provider API base URL override.",
    )
    run_p.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable holding the API key.",
    )
    run_p.add_argument(
        "--config",
        default=None,
        help="Path to dextral JSON config file (defaults to ~/.dextral/config.json).",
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
    resume_p.add_argument(
        "--provider",
        choices=["openai", "gemini", "claude", "anthropic"],
        default=None,
        help="LLM provider ('openai', 'gemini', or 'claude').",
    )
    resume_p.add_argument("--model", default=None, help="Model name override.")
    resume_p.add_argument(
        "--base-url",
        default=None,
        help="Provider API base URL override.",
    )
    resume_p.add_argument("--api-key-env", default=None)
    resume_p.add_argument(
        "--config",
        default=None,
        help="Path to dextral JSON config file (defaults to ~/.dextral/config.json).",
    )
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

    config_p = sub.add_parser("config", help="Configure LLM providers and API settings.")
    config_sub = config_p.add_subparsers(dest="config_command", required=True)

    cfg_show = config_sub.add_parser("show", help="Show saved and resolved provider settings.")
    cfg_show.add_argument("--config", default=None, help="Path to dextral JSON config file.")
    cfg_show.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    cfg_set = config_sub.add_parser("set", help="Set provider model, base URL, or API key.")
    cfg_set.add_argument(
        "--provider",
        required=True,
        choices=["openai", "gemini", "claude", "anthropic"],
        help="Provider to configure.",
    )
    cfg_set.add_argument("--model", default=None, help="Default model for this provider.")
    cfg_set.add_argument("--base-url", default=None, help="Custom base URL for this provider.")
    cfg_set.add_argument(
        "--api-key-env",
        default=None,
        help="Environment variable name holding this provider's API key.",
    )
    cfg_set.add_argument(
        "--api-key",
        default=None,
        help="Store an explicit API key in the config file.",
    )
    cfg_set.add_argument(
        "--default",
        action="store_true",
        dest="make_default",
        help="Set this provider as the default_provider.",
    )
    cfg_set.add_argument("--config", default=None, help="Path to dextral JSON config file.")

    cfg_providers = config_sub.add_parser(
        "providers", help="List supported providers and model series."
    )
    cfg_providers.add_argument(
        "--json", action="store_true", dest="as_json", help="Emit JSON output."
    )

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
            cfg = load_config(args.config)
            resolved = resolve_provider_settings(
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                config=cfg,
            )
            provider = create_provider(
                resolved.provider,
                model=resolved.model,
                api_key=resolved.api_key,
                base_url=resolved.base_url,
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
        cfg = load_config(args.config)
        resolved = resolve_provider_settings(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            config=cfg,
        )
        provider = create_provider(
            resolved.provider,
            model=resolved.model,
            api_key=resolved.api_key,
            base_url=resolved.base_url,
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

    if args.command == "config":
        if args.config_command == "providers":
            providers_payload = {
                name: {
                    "default_model": spec.default_model,
                    "models": list(spec.models),
                    "default_base_url": spec.default_base_url,
                    "api_key_env": spec.api_key_env,
                    "fallback_api_key_envs": list(spec.fallback_api_key_envs),
                }
                for name, spec in SUPPORTED_PROVIDERS.items()
            }
            if args.as_json:
                print(json.dumps(providers_payload, indent=2))
            else:
                for name, info in providers_payload.items():
                    models_list = ", ".join(str(m) for m in info["models"])
                    print(
                        f"{name}: default={info['default_model']} "
                        f"models=[{models_list}] "
                        f"env={info['api_key_env']} "
                        f"base_url={info['default_base_url']}"
                    )
            return 0

        if args.config_command == "show":
            cfg_path = get_config_path(args.config)
            cfg = load_config(cfg_path)
            resolved = resolve_provider_settings(config=cfg)
            masked_providers: dict[str, dict[str, str]] = {}
            for name, pcfg in sorted(cfg.providers.items()):
                entry: dict[str, str] = {}
                if pcfg.model is not None:
                    entry["model"] = pcfg.model
                if pcfg.base_url is not None:
                    entry["base_url"] = pcfg.base_url
                if pcfg.api_key_env is not None:
                    entry["api_key_env"] = pcfg.api_key_env
                if pcfg.api_key is not None:
                    entry["api_key"] = mask_secret(pcfg.api_key)
                masked_providers[name] = entry

            show_payload = {
                "config_path": str(cfg_path),
                "exists": cfg_path.exists(),
                "default_provider": cfg.default_provider,
                "providers": masked_providers,
                "active": {
                    "provider": resolved.provider,
                    "model": resolved.model,
                    "base_url": resolved.base_url,
                    "api_key_env": resolved.api_key_env,
                    "api_key": mask_secret(resolved.api_key),
                    "api_key_source": resolved.api_key_source,
                },
            }
            if args.as_json:
                print(json.dumps(show_payload, indent=2))
            else:
                print(f"config_path: {cfg_path} (exists={cfg_path.exists()})")
                print(f"default_provider: {cfg.default_provider}")
                print(
                    f"active: provider={resolved.provider} model={resolved.model} "
                    f"base_url={resolved.base_url} api_key_source={resolved.api_key_source}"
                )
                for name, entry in masked_providers.items():
                    print(f"provider[{name}]: {json.dumps(entry, sort_keys=True)}")
            return 0

        if args.config_command == "set":
            cfg_path = get_config_path(args.config)
            cfg = load_config(cfg_path)
            canonical = normalize_provider_name(args.provider)
            existing = cfg.providers.get(canonical, ProviderConfig())
            updated_provider = ProviderConfig(
                model=args.model if args.model is not None else existing.model,
                base_url=args.base_url if args.base_url is not None else existing.base_url,
                api_key_env=(
                    args.api_key_env if args.api_key_env is not None else existing.api_key_env
                ),
                api_key=args.api_key if args.api_key is not None else existing.api_key,
            )
            new_providers = dict(cfg.providers)
            new_providers[canonical] = updated_provider
            new_default = canonical if args.make_default else cfg.default_provider
            saved_path = save_config(
                DextralConfig(default_provider=new_default, providers=new_providers),
                cfg_path,
            )
            print(f"Updated provider '{canonical}' in {saved_path} (default={new_default}).")
            return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
