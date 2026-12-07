"""Phase-based tool state-machine masking ("Mask, Don't Remove").

Design principle (Manus: "Mask, Don't Remove"):
Dynamically adding or removing tool schemas mid-loop invalidates the LLM's
KV-cache prefix. Instead, keep the full sorted tool list static across the
entire run and enforce phase-scoped action prefixes via a lightweight state
machine (plus optional provider-level allowed-prefix hints).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AgentPhase(str, Enum):
    """Execution phases controlling which tool prefixes are currently unmasked."""

    PLAN = "plan"
    EXECUTE = "execute"
    VERIFY = "verify"
    FINISH = "finish"


DEFAULT_PHASE_PREFIXES: dict[AgentPhase, tuple[str, ...]] = {
    AgentPhase.PLAN: ("plan_", "file_list", "file_read"),
    AgentPhase.EXECUTE: ("plan_", "file_", "shell_", "web_", "task_"),
    AgentPhase.VERIFY: ("plan_", "file_read", "file_list", "shell_", "task_"),
    AgentPhase.FINISH: ("task_", "plan_"),
}


@dataclass(frozen=True)
class MaskDecision:
    """Outcome of checking whether a tool call is permitted in the active phase."""

    allowed: bool
    phase: AgentPhase
    tool_name: str
    allowed_prefixes: tuple[str, ...]
    reason: str = ""


class ToolStateMachine:
    """Controls which tools are callable per phase without mutating tool schemas."""

    def __init__(
        self,
        initial_phase: AgentPhase = AgentPhase.EXECUTE,
        phase_prefixes: dict[AgentPhase, tuple[str, ...]] | None = None,
    ) -> None:
        self._phase = initial_phase
        self._phase_prefixes: dict[AgentPhase, tuple[str, ...]] = (
            dict(phase_prefixes) if phase_prefixes is not None else dict(DEFAULT_PHASE_PREFIXES)
        )

    @property
    def phase(self) -> AgentPhase:
        return self._phase

    @property
    def allowed_prefixes(self) -> tuple[str, ...]:
        return self._phase_prefixes.get(self._phase, ())

    def transition(self, next_phase: AgentPhase) -> AgentPhase:
        """Transition to a new execution phase."""
        self._phase = next_phase
        return self._phase

    def check_tool(self, tool_name: str) -> MaskDecision:
        """Validate whether `tool_name` is unmasked in the current phase."""
        prefixes = self.allowed_prefixes
        if any(tool_name.startswith(prefix) for prefix in prefixes):
            return MaskDecision(
                allowed=True,
                phase=self._phase,
                tool_name=tool_name,
                allowed_prefixes=prefixes,
            )
        allowed_str = ", ".join(prefixes) if prefixes else "<none>"
        return MaskDecision(
            allowed=False,
            phase=self._phase,
            tool_name=tool_name,
            allowed_prefixes=prefixes,
            reason=(
                f"Tool '{tool_name}' is masked in phase '{self._phase.value}'. "
                f"Allowed prefixes: [{allowed_str}]. Update phase via plan_update or "
                f"choose an unmasked tool."
            ),
        )
