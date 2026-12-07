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

### Run Against Any OpenAI-Compatible Endpoint

Works with OpenAI, Ollama, vLLM, OpenRouter, DeepSeek, or Groq:

```bash
# OpenAI (e.g. gpt-6.2-sol, gpt-6.2-astra, gpt-6-sol, gpt-6-luna)
export OPENAI_API_KEY="sk-..."
dextral run "Write a Python script that benchmarks quicksort vs mergesort" --workspace ./bench_ws --model gpt-6.2-sol

# Local Ollama
dextral run "Inspect this repo and write unit tests" \
  --workspace ./repo_ws \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:14b \
  --approval-mode ask
```

### Resume an Interrupted Run

Every step is atomically checkpointed to `.dextral/ledger.jsonl`:

```bash
dextral resume ./bench_ws/.dextral/ledger.jsonl --workspace ./bench_ws --model gpt-6.2-sol
```

## Python API

```python
from dextral import (
    Agent,
    AgentConfig,
    OpenAICompatibleProvider,
    WorkspaceSandbox,
)

provider = OpenAICompatibleProvider(
    model="gpt-6.2-astra",
    base_url="https://api.openai.com/v1",
)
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
├── events.py      # Immutable append-only EventStream, canonical JSON, JSONL checkpointing & forking
├── cache.py       # PrefixCacheMonitor tracking exact LCP hit ratio & cache-break alerts
├── compactor.py   # Restorable filesystem-as-context offloading to .dextral/offload/
├── planner.py     # todo.md parser, renderer, and tail attention-recitation engine
├── masking.py     # Phase-based ToolStateMachine ("Mask, Don't Remove")
├── sandbox.py     # Path-jailed WorkspaceSandbox (file_*, shell_exec, web_fetch, plan_update)
├── providers.py   # OpenAICompatibleProvider (stdlib), ScriptedProvider, ReplayProvider
├── agent.py       # Core Agent loop tying all 6 context-engineering pillars together
└── cli.py         # CLI entrypoints: run, resume, replay, inspect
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
