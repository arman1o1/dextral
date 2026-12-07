# dextral

**A zero-dependency, KV-cache-first, context-engineered autonomous agent runtime and CLI inspired by Manus.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Why dextral?

Most open-source autonomous agent frameworks mutate system prompts or tool lists mid-loop (destroying LLM KV-cache prefix reuse and inflating input token costs up to 10x), destructively truncate long tool outputs, or bundle heavyweight web/database stacks just to run a local agent.

`dextral` turns all six architectural lessons from [Manus's Context Engineering post](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) into a clean, CPU-testable, zero-dependency Python runtime and CLI:

1. **Design Around the KV-Cache (`EventStream` + `PrefixCacheMonitor`)** — Append-only event ledger with canonical sorted-key JSON serialization, zero volatile timestamps in the prompt prefix, and live prefix-reuse monitoring that flags cache-busting mutations.
2. **Mask, Don't Remove (`ToolStateMachine`)** — Keeps the full sorted tool schema list byte-identical across every step while enforcing phase-scoped action prefixes (`plan`, `execute`, `verify`, `finish`) at runtime.
3. **Use the File System as Context (`ContextCompactor`)** — Automatically offloads oversized tool outputs to `.dextral/offload/` inside the workspace and leaves compact, losslessly restorable pointer stubs (`path`, `sha256`, head/tail preview).
4. **Manipulate Attention Through Recitation (`TodoPlanner`)** — Maintains a live workspace `todo.md` checklist and injects compact progress recitations only at the tail of context.
5. **Keep the Wrong Stuff In** — Failed tool calls, masked actions, and errors remain in the event stream so the model adapts instead of repeating mistakes.
6. **Don't Get Few-Shotted** — Rotates subtle observation framing headers across steps to reduce brittle action-repetition loops, paired with deterministic JSONL checkpointing, `resume`, and offline `replay`.

## Quickstart

### Install

```bash
pip install -e ".[dev]"
```

`dextral` has **zero third-party runtime dependencies** — it runs on the Python 3.10+ standard library (`urllib`, `subprocess`, `json`, `pathlib`).

### Zero-API-Key Offline Demo

Run a complete 5-step autonomous walkthrough, inspect its KV-cache stability report, and deterministically replay it offline:

```bash
dextral run "Create and verify a summary note" --workspace ./demo_ws --demo
dextral inspect ./demo_ws/.dextral/ledger.jsonl
dextral replay ./demo_ws/.dextral/ledger.jsonl --workspace ./replay_ws
```

### Configure & Run with Gemini, OpenAI, or Claude

`dextral` includes zero-dependency native adapters for **Gemini (4 series)**, **OpenAI (GPT 6.2 series)**, and **Claude (5.5 series)**, plus any OpenAI-compatible endpoint (Ollama, vLLM, OpenRouter, DeepSeek, Groq):

```bash
# Inspect built-in providers and supported model series
dextral config providers

# Save provider defaults in ~/.dextral/config.json (or pass --api-key-env / --api-key)
dextral config set --provider gemini --model gemini-4-neon --default
dextral config show

# Run with Gemini 4 series (uses GEMINI_API_KEY or GOOGLE_API_KEY)
export GEMINI_API_KEY="AIza..."
dextral run "Inspect this repo and write unit tests" --workspace ./repo_ws --provider gemini --model gemini-4-neon

# Run with OpenAI GPT 6.2 series (uses OPENAI_API_KEY)
export OPENAI_API_KEY="sk-..."
dextral run "Write a Python script that benchmarks quicksort vs mergesort" --workspace ./bench_ws --provider openai --model gpt-6.2-sol

# Run with Claude 5.5 series (uses ANTHROPIC_API_KEY, prompt caching enabled)
export ANTHROPIC_API_KEY="sk-ant-..."
dextral run "Refactor module and verify tests" --workspace ./claude_ws --provider claude --model claude-sonnet-5-5

# Local Ollama (OpenAI-compatible)
dextral run "Inspect this repo and write unit tests" \
  --workspace ./repo_ws \
  --provider openai \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:14b \
  --approval-mode ask
```

### Resume an Interrupted Run

Every step is atomically checkpointed to `.dextral/ledger.jsonl` (also supports `--provider` and `--config`):

```bash
dextral resume ./bench_ws/.dextral/ledger.jsonl --workspace ./bench_ws --provider openai --model gpt-6.2-sol
```

## Providers & Configuration

`dextral` supports three built-in providers out of the box using only Python's standard library:

| Provider | CLI `--provider` | Supported Models | Default API Key Env | Default Endpoint |
| :--- | :--- | :--- | :--- | :--- |
| **Gemini (4 series)** | `gemini` | `gemini-4-neon` (default), `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-4-argon` | `GEMINI_API_KEY` (fallback: `GOOGLE_API_KEY`) | `https://generativelanguage.googleapis.com` (`/v1beta/models/<model>:generateContent`) |
| **OpenAI (GPT 6.2 series)** | `openai` | `gpt-6.2-sol` (default), `gpt-6.2-astra` | `OPENAI_API_KEY` | `https://api.openai.com/v1` (`/chat/completions`) |
| **Claude (5.5 series)** | `claude` (or `anthropic`) | `claude-sonnet-5-5` (default), `claude-opus-5-5`, `claude-haiku-5-5` | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` (`/v1/messages`) |

### Configuration File (`~/.dextral/config.json`)

Manage per-provider defaults and API settings via the `dextral config` CLI or by editing `~/.dextral/config.json` (override path with `--config` or `DEXTRAL_CONFIG`):

```bash
# List built-in providers and model series
dextral config providers

# Configure a provider and set it as default
dextral config set --provider gemini --model gemini-4-neon --api-key-env GEMINI_API_KEY --default

# Inspect active settings (stored API keys are masked)
dextral config show
```

Example `~/.dextral/config.json`:

```json
{
  "default_provider": "gemini",
  "providers": {
    "gemini": {
      "model": "gemini-4-neon",
      "api_key_env": "GEMINI_API_KEY"
    },
    "openai": {
      "model": "gpt-6.2-sol",
      "base_url": "https://api.openai.com/v1"
    },
    "claude": {
      "model": "claude-sonnet-5-5",
      "api_key_env": "ANTHROPIC_API_KEY"
    }
  }
}
```

**Resolution precedence:** CLI flags (`--provider`, `--model`, `--base-url`, `--api-key-env`) > environment variables (`DEXTRAL_PROVIDER`, `DEXTRAL_MODEL`, `DEXTRAL_BASE_URL`, provider key env) > config file > built-in provider defaults. When `--provider` is omitted, `dextral` also infers the provider from model prefixes (`gemini*`, `gpt-*`, `claude*`).

## Python API

```python
from dextral import (
    Agent,
    AgentConfig,
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    WorkspaceSandbox,
    create_provider,
)

# Instantiate directly or via create_provider("gemini" | "openai" | "claude")
provider = create_provider("gemini", model="gemini-4-neon")
# Or: OpenAICompatibleProvider(model="gpt-6.2-astra")
# Or: AnthropicProvider(model="claude-sonnet-5-5")
sandbox = WorkspaceSandbox("./my_workspace", approval_mode="ask")

agent = Agent(
    provider=provider,
    workspace="./my_workspace",
    config=AgentConfig(
        max_steps=25,
        max_inline_chars=2000,
        recite_every_n_steps=4,
    ),
    sandbox=sandbox,
)

result = agent.run("Analyze sales.csv and write a markdown report.")
print(result.status, result.summary)
print("KV-cache clean:", result.cache_report.is_clean)
print("Mean prefix reuse:", f"{result.cache_report.mean_hit_ratio:.1%}")
```

## Architecture

```text
src/dextral/
├── config.py      # User API config (~/.dextral/config.json) & provider resolution
├── events.py      # Immutable append-only EventStream, canonical JSON, JSONL checkpointing & forking
├── cache.py       # PrefixCacheMonitor tracking exact LCP hit ratio & cache-break alerts
├── compactor.py   # Restorable filesystem-as-context offloading to .dextral/offload/
├── planner.py     # todo.md parser, renderer, and tail attention-recitation engine
├── masking.py     # Phase-based ToolStateMachine ("Mask, Don't Remove")
├── sandbox.py     # Path-jailed WorkspaceSandbox (file_*, shell_exec, web_fetch, plan_update)
├── providers.py   # OpenAICompatibleProvider, GeminiProvider, AnthropicProvider, Scripted/Replay
├── agent.py       # Core Agent loop tying all 6 context-engineering pillars together
└── cli.py         # CLI entrypoints: run, resume, replay, inspect, config
```

### Workspace Security

- **Strict Path Jailing:** `WorkspaceSandbox.resolve_path()` canonicalizes every path with `Path.resolve()` and rejects `..` traversal, out-of-root absolute paths, and symlinks pointing outside the workspace root.
- **Shell Approval Modes:** Choose `auto`, `ask` (interactive confirmation callback), or `dry-run`.
- **SSRF Guard:** `web_fetch` restricts schemes to `http`/`https` and blocks loopback/private/link-local IP targets by default.

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest -v
```

## Contributing

Issues and pull requests are welcome. Please keep the core runtime dependency-free, add unit tests for new behavior, and verify `ruff`, `mypy`, and `pytest` pass before opening a PR.

## License

MIT — see [LICENSE](LICENSE).
