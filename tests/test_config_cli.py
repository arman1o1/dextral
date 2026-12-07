"""Tests for user provider configuration and multi-provider CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dextral.cli import main as cli_main
from dextral.config import (
    DextralConfig,
    ProviderConfig,
    load_config,
    mask_secret,
    resolve_provider_settings,
    save_config,
)
from dextral.providers import ProviderResponse, ScriptedProvider


def test_config_round_trip_and_secret_masking(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = DextralConfig(
        default_provider="gemini",
        providers={
            "gemini": ProviderConfig(
                model="gemini-4-neon",
                api_key_env="GEMINI_API_KEY",
                api_key="AIzaSySecretKey1234",
            ),
            "claude": ProviderConfig(model="claude-sonnet-5-5"),
        },
    )
    saved = save_config(cfg, cfg_path)
    assert saved == cfg_path
    loaded = load_config(cfg_path)
    assert loaded.default_provider == "gemini"
    assert loaded.providers["gemini"].model == "gemini-4-neon"
    assert loaded.providers["gemini"].api_key == "AIzaSySecretKey1234"
    assert loaded.providers["claude"].model == "claude-sonnet-5-5"

    assert mask_secret("") == ""
    assert mask_secret("short") == "***"
    assert mask_secret("AIzaSySecretKey1234") == "AIza...1234"


def test_resolve_provider_settings_precedence_and_gemini_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "DEXTRAL_PROVIDER",
        "DEXTRAL_MODEL",
        "DEXTRAL_BASE_URL",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = DextralConfig(
        default_provider="claude",
        providers={
            "claude": ProviderConfig(
                model="claude-opus-5-5",
                api_key="cfg-claude-key",
            ),
            "gemini": ProviderConfig(
                model="gemini-4-carbon",
                base_url="https://custom-gemini.example/api",
            ),
        },
    )

    # Uses config default_provider + config model + config api_key.
    res_default = resolve_provider_settings(config=cfg)
    assert res_default.provider == "claude"
    assert res_default.model == "claude-opus-5-5"
    assert res_default.api_key == "cfg-claude-key"
    assert res_default.api_key_source == "config"

    # Explicit model infers provider when --provider is omitted; GOOGLE_API_KEY acts as fallback.
    monkeypatch.setenv("GOOGLE_API_KEY", "google-fallback-key")
    res_inferred = resolve_provider_settings(model="gemini-4-hydrogen", config=cfg)
    assert res_inferred.provider == "gemini"
    assert res_inferred.model == "gemini-4-hydrogen"
    assert res_inferred.base_url == "https://custom-gemini.example/api"
    assert res_inferred.api_key == "google-fallback-key"
    assert res_inferred.api_key_source == "env:GOOGLE_API_KEY"

    # Primary GEMINI_API_KEY takes priority over GOOGLE_API_KEY.
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-primary-key")
    res_primary = resolve_provider_settings(provider="gemini", config=cfg)
    assert res_primary.api_key == "gemini-primary-key"
    assert res_primary.api_key_source == "env:GEMINI_API_KEY"


def test_cli_config_set_show_and_providers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "dextral_cfg.json"

    rc_providers = cli_main(["config", "providers", "--json"])
    assert rc_providers == 0
    providers_json = json.loads(capsys.readouterr().out)
    assert set(providers_json) == {"openai", "gemini", "claude"}
    assert "gemini-4-neon" in providers_json["gemini"]["models"]
    assert "gpt-6.2-astra" in providers_json["openai"]["models"]
    assert "claude-sonnet-5-5" in providers_json["claude"]["models"]

    rc_set = cli_main(
        [
            "config",
            "set",
            "--provider",
            "claude",
            "--model",
            "claude-opus-5-5",
            "--api-key",
            "sk-ant-secret-9999",
            "--default",
            "--config",
            str(cfg_path),
        ]
    )
    assert rc_set == 0
    _ = capsys.readouterr()

    rc_show = cli_main(["config", "show", "--config", str(cfg_path), "--json"])
    assert rc_show == 0
    show_data = json.loads(capsys.readouterr().out)
    assert show_data["default_provider"] == "claude"
    assert show_data["providers"]["claude"]["model"] == "claude-opus-5-5"
    assert show_data["providers"]["claude"]["api_key"] == "sk-a...9999"
    assert "sk-ant-secret-9999" not in json.dumps(show_data)


def test_cli_run_dispatches_configured_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_create_provider(
        provider: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> ScriptedProvider:
        del kwargs
        calls.append(
            {
                "provider": provider,
                "model": model,
                "api_key": api_key,
                "base_url": base_url,
            }
        )
        return ScriptedProvider([ProviderResponse(content="Done via provider")])

    monkeypatch.setattr("dextral.cli.create_provider", _fake_create_provider)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")

    ws = tmp_path / "ws"
    rc = cli_main(
        [
            "run",
            "Say hello",
            "--workspace",
            str(ws),
            "--provider",
            "gemini",
            "--model",
            "gemini-4-neon",
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0] == {
        "provider": "gemini",
        "model": "gemini-4-neon",
        "api_key": "test-gem-key",
        "base_url": "https://generativelanguage.googleapis.com",
    }
