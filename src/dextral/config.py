"""User configuration and provider credential resolution for dextral."""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dextral.providers import (
    SUPPORTED_PROVIDERS,
    infer_provider_from_model,
    normalize_provider_name,
)

DEFAULT_CONFIG_PATH = Path.home() / ".dextral" / "config.json"


@dataclass(frozen=True)
class ProviderConfig:
    """User-configured defaults and credentials for a single provider."""

    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.model is not None:
            data["model"] = self.model
        if self.base_url is not None:
            data["base_url"] = self.base_url
        if self.api_key_env is not None:
            data["api_key_env"] = self.api_key_env
        if self.api_key is not None:
            data["api_key"] = self.api_key
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProviderConfig:
        return cls(
            model=str(data["model"]) if data.get("model") is not None else None,
            base_url=str(data["base_url"]) if data.get("base_url") is not None else None,
            api_key_env=str(data["api_key_env"]) if data.get("api_key_env") is not None else None,
            api_key=str(data["api_key"]) if data.get("api_key") is not None else None,
        )


@dataclass(frozen=True)
class DextralConfig:
    """Top-level user configuration persisted to JSON."""

    default_provider: str = "openai"
    providers: dict[str, ProviderConfig] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_provider": self.default_provider,
            "providers": {
                name: cfg.to_dict() for name, cfg in sorted(self.providers.items()) if cfg.to_dict()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DextralConfig:
        raw_default = str(data.get("default_provider") or "openai")
        default_provider = normalize_provider_name(raw_default)
        raw_providers = data.get("providers") or {}
        providers: dict[str, ProviderConfig] = {}
        if isinstance(raw_providers, dict):
            for key, value in raw_providers.items():
                if isinstance(value, dict):
                    canonical = normalize_provider_name(str(key))
                    providers[canonical] = ProviderConfig.from_dict(value)
        return cls(default_provider=default_provider, providers=providers)


@dataclass(frozen=True)
class ResolvedProviderSettings:
    """Effective provider configuration after applying CLI, env, config, and defaults."""

    provider: str
    model: str
    base_url: str
    api_key_env: str
    api_key: str
    api_key_source: str


def get_config_path(config_path: str | Path | None = None) -> Path:
    """Return the active config file path (explicit > DEXTRAL_CONFIG > ~/.dextral/config.json)."""
    if config_path is not None:
        return Path(config_path).expanduser()
    env_path = os.environ.get("DEXTRAL_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_CONFIG_PATH


def load_config(config_path: str | Path | None = None) -> DextralConfig:
    """Load DextralConfig from JSON, returning defaults if the file does not exist."""
    target = get_config_path(config_path)
    if not target.exists():
        return DextralConfig()
    raw = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file '{target}' must contain a JSON object.")
    return DextralConfig.from_dict(raw)


def save_config(config: DextralConfig, config_path: str | Path | None = None) -> Path:
    """Atomically write DextralConfig to JSON."""
    target = get_config_path(config_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    payload = json.dumps(config.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(target)
    if os.name == "posix" and any(cfg.api_key for cfg in config.providers.values()):
        with contextlib.suppress(OSError):
            target.chmod(0o600)
    return target


def mask_secret(secret: str) -> str:
    """Redact an API key for safe terminal/JSON display."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


def resolve_provider_settings(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    api_key: str | None = None,
    config: DextralConfig | None = None,
) -> ResolvedProviderSettings:
    """Resolve effective provider settings using precedence: CLI > env > config > defaults."""
    cfg = config or DextralConfig()
    env_provider = os.environ.get("DEXTRAL_PROVIDER", "").strip() or None
    env_model = os.environ.get("DEXTRAL_MODEL", "").strip() or None
    env_base_url = os.environ.get("DEXTRAL_BASE_URL", "").strip() or None

    explicit_or_env_model = model or env_model
    inferred_provider = (
        infer_provider_from_model(explicit_or_env_model) if explicit_or_env_model else None
    )

    chosen_provider = normalize_provider_name(
        provider or env_provider or inferred_provider or cfg.default_provider or "openai"
    )
    spec = SUPPORTED_PROVIDERS[chosen_provider]
    provider_cfg = cfg.providers.get(chosen_provider, ProviderConfig())

    resolved_model = model or env_model or provider_cfg.model or spec.default_model
    resolved_base_url = (
        base_url or env_base_url or provider_cfg.base_url or spec.default_base_url
    ).rstrip("/")
    resolved_api_key_env = api_key_env or provider_cfg.api_key_env or spec.api_key_env

    resolved_api_key = ""
    api_key_source = "none"
    if api_key:
        resolved_api_key = api_key
        api_key_source = "explicit"
    elif resolved_api_key_env and os.environ.get(resolved_api_key_env):
        resolved_api_key = os.environ[resolved_api_key_env]
        api_key_source = f"env:{resolved_api_key_env}"
    elif api_key_env is None and provider_cfg.api_key_env is None:
        for fallback_env in spec.fallback_api_key_envs:
            if os.environ.get(fallback_env):
                resolved_api_key = os.environ[fallback_env]
                api_key_source = f"env:{fallback_env}"
                break

    if not resolved_api_key and provider_cfg.api_key:
        resolved_api_key = provider_cfg.api_key
        api_key_source = "config"

    return ResolvedProviderSettings(
        provider=chosen_provider,
        model=resolved_model,
        base_url=resolved_base_url,
        api_key_env=resolved_api_key_env,
        api_key=resolved_api_key,
        api_key_source=api_key_source,
    )
