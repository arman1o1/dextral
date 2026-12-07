"""dextral: A KV-cache-first, context-engineered autonomous agent runtime and CLI."""

from dextral.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig, AgentResult
from dextral.cache import CacheBreakAlert, CacheReport, PrefixCacheMonitor, StepCacheMetrics
from dextral.compactor import CompactionResult, ContextCompactor, OffloadRecord
from dextral.events import Event, EventStream, EventType, canonical_json
from dextral.masking import AgentPhase, MaskDecision, ToolStateMachine
from dextral.planner import TaskStatus, TodoItem, TodoPlanner
from dextral.providers import (
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderResponse,
    ReplayProvider,
    ScriptedProvider,
    TokenUsage,
    ToolCall,
)
from dextral.sandbox import Tool, ToolRegistry, ToolResult, WorkspaceSandbox, build_default_registry

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "Agent",
    "AgentConfig",
    "AgentPhase",
    "AgentResult",
    "CacheBreakAlert",
    "CacheReport",
    "CompactionResult",
    "ContextCompactor",
    "Event",
    "EventStream",
    "EventType",
    "LLMProvider",
    "MaskDecision",
    "OffloadRecord",
    "OpenAICompatibleProvider",
    "PrefixCacheMonitor",
    "ProviderResponse",
    "ReplayProvider",
    "ScriptedProvider",
    "StepCacheMetrics",
    "TaskStatus",
    "TodoItem",
    "TodoPlanner",
    "TokenUsage",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolStateMachine",
    "WorkspaceSandbox",
    "build_default_registry",
    "canonical_json",
]
__version__ = "0.1.0"
