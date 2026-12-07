"""dextral: A KV-cache-first, context-engineered autonomous agent runtime and CLI."""

from dextral.agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig, AgentResult
from dextral.cache import CacheBreakAlert, CacheReport, PrefixCacheMonitor, StepCacheMetrics
from dextral.compactor import CompactionResult, ContextCompactor, OffloadRecord
from dextral.config import (
    DEFAULT_CONFIG_PATH,
    DextralConfig,
    ProviderConfig,
    ResolvedProviderSettings,
    load_config,
    resolve_provider_settings,
    save_config,
)
from dextral.events import Event, EventStream, EventType, canonical_json
from dextral.masking import AgentPhase, MaskDecision, ToolStateMachine
from dextral.planner import TaskStatus, TodoItem, TodoPlanner
from dextral.providers import (
    SUPPORTED_PROVIDERS,
    AnthropicProvider,
    GeminiProvider,
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderResponse,
    ProviderSpec,
    ReplayProvider,
    ScriptedProvider,
    TokenUsage,
    ToolCall,
    create_provider,
    infer_provider_from_model,
    normalize_provider_name,
)
from dextral.sandbox import Tool, ToolRegistry, ToolResult, WorkspaceSandbox, build_default_registry

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_SYSTEM_PROMPT",
    "SUPPORTED_PROVIDERS",
    "Agent",
    "AgentConfig",
    "AgentPhase",
    "AgentResult",
    "AnthropicProvider",
    "CacheBreakAlert",
    "CacheReport",
    "CompactionResult",
    "ContextCompactor",
    "DextralConfig",
    "Event",
    "EventStream",
    "EventType",
    "GeminiProvider",
    "LLMProvider",
    "MaskDecision",
    "OffloadRecord",
    "OpenAICompatibleProvider",
    "PrefixCacheMonitor",
    "ProviderConfig",
    "ProviderResponse",
    "ProviderSpec",
    "ReplayProvider",
    "ResolvedProviderSettings",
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
    "create_provider",
    "infer_provider_from_model",
    "load_config",
    "normalize_provider_name",
    "resolve_provider_settings",
    "save_config",
]
__version__ = "0.1.0"
