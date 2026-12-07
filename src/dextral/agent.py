"""Core KV-cache-first Manus-style autonomous agent loop.

Integrates all six Manus context-engineering principles:
1. Immutable prefix & append-only EventStream audited by PrefixCacheMonitor.
2. Static sorted tool schemas with phase-based ToolStateMachine masking.
3. Restorable filesystem-as-context offloading via ContextCompactor.
4. Live todo.md tail recitation via TodoPlanner.
5. Error-preserving failure memory (failed actions stay in the stream).
6. Observation phrasing diversity + stuck-loop detection to prevent few-shot ruts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dextral.cache import CacheReport, PrefixCacheMonitor
from dextral.compactor import ContextCompactor
from dextral.events import EventStream, EventType, canonical_json
from dextral.masking import AgentPhase, ToolStateMachine
from dextral.planner import TodoPlanner
from dextral.providers import LLMProvider, TokenUsage
from dextral.sandbox import ToolRegistry, WorkspaceSandbox, build_default_registry

DEFAULT_SYSTEM_PROMPT = (
    "You are dextral, an autonomous general-purpose agent operating inside a sandboxed "
    "workspace. Keep work structured via plan_update (todo.md), use file_* and shell_exec "
    "tools to inspect, create, and verify outputs, read offloaded artifacts via file_read "
    "when needed, learn from any tool errors in the event stream without repeating failed "
    "actions, and call task_complete with a concise final summary when done."
)

_OBSERVATION_FRAMES: tuple[str, ...] = (
    "Observation ({tool}):\n{body}",
    "Result from {tool}:\n{body}",
    "Tool output [{tool}]:\n{body}",
    "Returned by {tool}:\n{body}",
)


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for an Agent run."""

    max_steps: int = 30
    max_inline_chars: int = 2000
    recite_every_n_steps: int = 4
    max_consecutive_errors: int = 5
    max_repeated_actions: int = 3
    initial_phase: AgentPhase = AgentPhase.EXECUTE
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    ledger_relpath: str = ".dextral/ledger.jsonl"
    enable_diversity_jitter: bool = True


@dataclass(frozen=True)
class AgentResult:
    """Structured outcome of an autonomous agent run."""

    completed: bool
    summary: str
    steps: int
    status: str
    ledger_path: Path
    cache_report: CacheReport
    offloaded_count: int
    total_usage: TokenUsage


class Agent:
    """KV-cache-first autonomous agent runtime."""

    def __init__(
        self,
        provider: LLMProvider,
        workspace: str | Path,
        *,
        config: AgentConfig | None = None,
        sandbox: WorkspaceSandbox | None = None,
        registry: ToolRegistry | None = None,
        planner: TodoPlanner | None = None,
        state_machine: ToolStateMachine | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or AgentConfig()
        self.sandbox = sandbox or WorkspaceSandbox(workspace)
        self.planner = planner or TodoPlanner(self.sandbox.root)
        self.state_machine = state_machine or ToolStateMachine(
            initial_phase=self.config.initial_phase
        )
        self.registry = registry or build_default_registry(
            self.sandbox, self.planner, self.state_machine
        )
        self.compactor = ContextCompactor(
            self.sandbox.root,
            max_inline_chars=self.config.max_inline_chars,
        )
        self.cache_monitor = PrefixCacheMonitor()
        self.stream = EventStream()
        self._ledger_path = self.sandbox.resolve_path(self.config.ledger_relpath)

    def run(self, goal: str) -> AgentResult:
        """Start a fresh autonomous run for `goal`."""
        self.stream = EventStream()
        self.cache_monitor = PrefixCacheMonitor()
        self.stream.append(EventType.USER, goal.strip(), step=0)
        self.stream.save_jsonl(self._ledger_path)
        return self._execute_loop(start_step=1)

    def resume(self, ledger_path: str | Path) -> AgentResult:
        """Resume an interrupted run from a saved JSONL EventStream ledger."""
        source = Path(ledger_path)
        self.stream = EventStream.load_jsonl(source)
        self.planner.load()
        for ev in reversed(self.stream.events):
            phase_val = ev.metadata.get("phase")
            if isinstance(phase_val, str):
                try:
                    self.state_machine.transition(AgentPhase(phase_val))
                    break
                except ValueError:
                    pass
        self.cache_monitor = PrefixCacheMonitor()
        self._ledger_path = source
        last_step = max((ev.step for ev in self.stream.events), default=0)
        return self._execute_loop(start_step=last_step + 1)

    def _format_observation(self, tool_name: str, body: str, step: int) -> str:
        if not self.config.enable_diversity_jitter:
            return body
        template = _OBSERVATION_FRAMES[step % len(_OBSERVATION_FRAMES)]
        return template.format(tool=tool_name, body=body)

    def _execute_loop(self, *, start_step: int) -> AgentResult:
        # Tool schemas are computed ONCE and kept byte-identical for the entire run.
        static_schemas = self.registry.schemas()
        total_usage = TokenUsage()
        consecutive_errors = 0
        last_action_sig: str | None = None
        repeated_action_count = 0
        steps_taken = 0

        for step in range(start_step, start_step + self.config.max_steps):
            steps_taken += 1

            # Periodic tail recitation of todo.md (preserves immutable prefix).
            if (
                self.planner.items
                and self.config.recite_every_n_steps > 0
                and step > start_step
                and (step - start_step) % self.config.recite_every_n_steps == 0
            ):
                self.stream.append(
                    EventType.PLAN_UPDATE,
                    self.planner.render_recitation(),
                    step=step,
                )

            messages = self.stream.to_messages(self.config.system_prompt)
            self.cache_monitor.record_request(step=step, messages=messages, tools=static_schemas)

            response = self.provider.complete(
                messages,
                static_schemas,
                allowed_prefixes=self.state_machine.allowed_prefixes,
            )
            total_usage = total_usage + response.usage

            if not response.tool_calls:
                self.stream.append(EventType.ASSISTANT, response.content, step=step)
                self.stream.save_jsonl(self._ledger_path)
                return AgentResult(
                    completed=True,
                    summary=response.content.strip(),
                    steps=steps_taken,
                    status="completed",
                    ledger_path=self._ledger_path,
                    cache_report=self.cache_monitor.report(),
                    offloaded_count=len(self.compactor.records),
                    total_usage=total_usage,
                )

            for idx, call in enumerate(response.tool_calls):
                self.stream.append(
                    EventType.TOOL_CALL,
                    response.content if idx == 0 else "",
                    step=step,
                    tool_name=call.name,
                    tool_call_id=call.id,
                    tool_args=call.arguments,
                )

                # Phase-based tool masking ("Mask, Don't Remove").
                decision = self.state_machine.check_tool(call.name)
                if not decision.allowed:
                    consecutive_errors += 1
                    self.stream.append(
                        EventType.ERROR,
                        decision.reason,
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                        metadata={"masked": True, "phase": decision.phase.value},
                    )
                    continue

                tool = self.registry.get(call.name)
                if tool is None:
                    consecutive_errors += 1
                    self.stream.append(
                        EventType.ERROR,
                        f"Unknown tool '{call.name}'. Available: "
                        + ", ".join(self.registry.names()),
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                    )
                    continue

                try:
                    result = tool.handler(call.arguments)
                except Exception as exc:
                    consecutive_errors += 1
                    self.stream.append(
                        EventType.ERROR,
                        f"Tool '{call.name}' raised {type(exc).__name__}: {exc}",
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                    )
                    continue
                if result.metadata.get("terminal"):
                    self.stream.append(
                        EventType.TOOL_RESULT,
                        result.output,
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                        metadata=dict(result.metadata),
                    )
                    self.stream.save_jsonl(self._ledger_path)
                    return AgentResult(
                        completed=True,
                        summary=str(result.metadata.get("summary", result.output)),
                        steps=steps_taken,
                        status="completed",
                        ledger_path=self._ledger_path,
                        cache_report=self.cache_monitor.report(),
                        offloaded_count=len(self.compactor.records),
                        total_usage=total_usage,
                    )

                compacted = self.compactor.compact(result.output, tool_name=call.name, step=step)
                obs_text = self._format_observation(call.name, compacted.content, step)
                if result.ok:
                    consecutive_errors = 0
                    result_meta: dict[str, object] = {"offloaded": compacted.offloaded}
                    if "phase" in result.metadata:
                        result_meta["phase"] = result.metadata["phase"]
                    self.stream.append(
                        EventType.TOOL_RESULT,
                        obs_text,
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                        metadata=result_meta,
                    )
                    action_sig = canonical_json({"name": call.name, "args": call.arguments})
                    if action_sig == last_action_sig:
                        repeated_action_count += 1
                    else:
                        last_action_sig = action_sig
                        repeated_action_count = 1
                    if (
                        self.config.max_repeated_actions > 0
                        and repeated_action_count >= self.config.max_repeated_actions
                    ):
                        self.stream.append(
                            EventType.SYSTEM_NOTE,
                            (
                                f"Loop warning: '{call.name}' was called "
                                f"{repeated_action_count} times consecutively with identical "
                                "arguments. Change strategy or call task_complete."
                            ),
                            step=step,
                            metadata={"loop_warning": True},
                        )
                else:
                    # Keep the wrong stuff in the event stream so the agent adapts.
                    consecutive_errors += 1
                    self.stream.append(
                        EventType.ERROR,
                        obs_text,
                        step=step,
                        tool_name=call.name,
                        tool_call_id=call.id,
                        metadata={"offloaded": compacted.offloaded, "ok": False},
                    )

            self.stream.save_jsonl(self._ledger_path)

            if consecutive_errors >= self.config.max_consecutive_errors:
                return AgentResult(
                    completed=False,
                    summary=f"Stopped after {consecutive_errors} consecutive tool errors.",
                    steps=steps_taken,
                    status="error_limit",
                    ledger_path=self._ledger_path,
                    cache_report=self.cache_monitor.report(),
                    offloaded_count=len(self.compactor.records),
                    total_usage=total_usage,
                )

        return AgentResult(
            completed=False,
            summary=f"Reached max_steps={self.config.max_steps} without task_complete.",
            steps=steps_taken,
            status="max_steps",
            ledger_path=self._ledger_path,
            cache_report=self.cache_monitor.report(),
            offloaded_count=len(self.compactor.records),
            total_usage=total_usage,
        )
