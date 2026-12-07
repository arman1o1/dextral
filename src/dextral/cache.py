"""KV-cache prefix-stability monitor for Manus-style agent loops.

Tracks exact prompt-prefix reuse across consecutive LLM calls and immediately
detects cache-busting mutations such as:
- System prompt drift (e.g. injecting live timestamps into the system prefix)
- Tool schema additions, removals, or reordering mid-run
- In-place edits or destructive truncation of earlier history messages
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dextral.events import canonical_json


@dataclass(frozen=True)
class CacheBreakAlert:
    """Describes an unexpected prefix mutation that invalidates KV-cache reuse."""

    step: int
    reason: str
    divergence_char: int
    previous_prefix_chars: int
    reused_prefix_chars: int


@dataclass(frozen=True)
class StepCacheMetrics:
    """Prefix-reuse statistics for a single LLM invocation."""

    step: int
    total_prompt_chars: int
    reused_prefix_chars: int
    hit_ratio: float
    cache_broken: bool
    break_reason: str | None = None


@dataclass(frozen=True)
class CacheReport:
    """Aggregate KV-cache stability report across an entire agent run."""

    steps: int
    mean_hit_ratio: float
    total_prompt_chars: int
    total_reused_chars: int
    overall_hit_ratio: float
    alerts: tuple[CacheBreakAlert, ...] = field(default_factory=tuple)

    @property
    def is_clean(self) -> bool:
        """True when zero cache-busting prefix mutations occurred."""
        return len(self.alerts) == 0


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _render_request_prefix(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> tuple[str, str, str]:
    """Serialize (tools_block, system_block, full_prompt) deterministically."""
    tools_str = canonical_json(tools or [])
    system_str = canonical_json(messages[0]) if messages else ""
    msgs_str = canonical_json(messages)
    full = f"TOOLS:{tools_str}\nMESSAGES:{msgs_str}"
    return tools_str, system_str, full


class PrefixCacheMonitor:
    """Audits KV-cache prefix reuse across consecutive agent steps."""

    def __init__(self) -> None:
        self._prev_tools: str | None = None
        self._prev_system: str | None = None
        self._prev_messages: list[dict[str, Any]] | None = None
        self._prev_full: str | None = None
        self._metrics: list[StepCacheMetrics] = []
        self._alerts: list[CacheBreakAlert] = []

    @property
    def step_metrics(self) -> tuple[StepCacheMetrics, ...]:
        return tuple(self._metrics)

    @property
    def alerts(self) -> tuple[CacheBreakAlert, ...]:
        return tuple(self._alerts)

    def record_request(
        self,
        step: int,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> StepCacheMetrics:
        """Record a prompt+tools payload and compute prefix reuse against the prior step."""
        tools_str, system_str, full = _render_request_prefix(messages, tools)
        total_chars = len(full)

        if self._prev_full is None:
            metric = StepCacheMetrics(
                step=step,
                total_prompt_chars=total_chars,
                reused_prefix_chars=0,
                hit_ratio=0.0,
                cache_broken=False,
            )
            self._prev_tools = tools_str
            self._prev_system = system_str
            self._prev_messages = list(messages)
            self._prev_full = full
            self._metrics.append(metric)
            return metric

        lcp = _longest_common_prefix_len(self._prev_full, full)
        # Note: canonical JSON list closes with ']', so appending a message keeps
        # everything up to len(prev_full) - 1 intact.
        expected_min_reuse = max(0, len(self._prev_full) - 1)

        break_reason: str | None = None
        if tools_str != self._prev_tools:
            break_reason = "tool_definitions_mutated"
        elif system_str != self._prev_system:
            break_reason = "system_prompt_mutated"
        elif self._prev_messages is not None and (
            len(messages) < len(self._prev_messages)
            or any(
                canonical_json(messages[i]) != canonical_json(self._prev_messages[i])
                for i in range(len(self._prev_messages))
            )
        ):
            break_reason = "history_prefix_mutated"
        elif lcp < expected_min_reuse:
            break_reason = "prefix_divergence"

        hit_ratio = (lcp / total_chars) if total_chars > 0 else 0.0
        cache_broken = break_reason is not None

        if cache_broken and break_reason is not None:
            self._alerts.append(
                CacheBreakAlert(
                    step=step,
                    reason=break_reason,
                    divergence_char=lcp,
                    previous_prefix_chars=len(self._prev_full),
                    reused_prefix_chars=lcp,
                )
            )

        metric = StepCacheMetrics(
            step=step,
            total_prompt_chars=total_chars,
            reused_prefix_chars=lcp,
            hit_ratio=round(hit_ratio, 4),
            cache_broken=cache_broken,
            break_reason=break_reason,
        )
        self._prev_tools = tools_str
        self._prev_system = system_str
        self._prev_messages = list(messages)
        self._prev_full = full
        self._metrics.append(metric)
        return metric

    def report(self) -> CacheReport:
        """Summarize cache-stability metrics across all recorded steps."""
        if not self._metrics:
            return CacheReport(
                steps=0,
                mean_hit_ratio=0.0,
                total_prompt_chars=0,
                total_reused_chars=0,
                overall_hit_ratio=0.0,
                alerts=(),
            )
        # Exclude step 0 (cold start) from mean_hit_ratio when multiple steps exist.
        warm_metrics = self._metrics[1:] if len(self._metrics) > 1 else self._metrics
        mean_ratio = sum(m.hit_ratio for m in warm_metrics) / len(warm_metrics)
        total_chars = sum(m.total_prompt_chars for m in warm_metrics)
        total_reused = sum(m.reused_prefix_chars for m in warm_metrics)
        overall_ratio = (total_reused / total_chars) if total_chars > 0 else 0.0
        return CacheReport(
            steps=len(self._metrics),
            mean_hit_ratio=round(mean_ratio, 4),
            total_prompt_chars=total_chars,
            total_reused_chars=total_reused,
            overall_hit_ratio=round(overall_ratio, 4),
            alerts=tuple(self._alerts),
        )
