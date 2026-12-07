"""Path-jailed workspace sandbox and Manus-style tool registry.

Security & reliability guarantees:
- All filesystem operations canonicalize paths via Path.resolve() and reject
  any traversal (`..`), absolute escape, or symlink pointing outside root.
- Shell execution supports `auto`, `ask`, and `dry-run` approval modes with
  hard timeouts and combined stdout/stderr capture.
- Web fetch blocks private/loopback IPs by default (SSRF protection) and strips
  HTML scripts/styles into clean text.
- Tool schemas are returned in strictly deterministic sorted order so the LLM's
  KV-cache prefix is never invalidated by schema reordering.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from dextral.masking import AgentPhase, ToolStateMachine
from dextral.planner import TaskStatus, TodoItem, TodoPlanner

ApprovalCallback = Callable[[str], bool]


@dataclass(frozen=True)
class ToolResult:
    """Structured output returned by a tool invocation."""

    output: str
    ok: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Tool:
    """A single callable tool with a fixed JSON Schema declaration."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], ToolResult]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry exposing tools in deterministic sorted order for KV-cache stability."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def schemas(self) -> list[dict[str, Any]]:
        """Return deterministically sorted OpenAI-compatible tool definitions."""
        return [self._tools[name].to_openai_schema() for name in sorted(self._tools)]


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _is_private_host(hostname: str) -> bool:
    """Return True if hostname resolves to a loopback, private, or link-local IP."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_unspecified
            or ip.is_multicast
        ):
            return True
    return False


def _validate_url(url: str, *, allow_private_urls: bool) -> str | None:
    """Return an error string if URL scheme/host is disallowed, else None."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return f"Error: invalid URL '{url}' (only http/https supported)."
    if not allow_private_urls and _is_private_host(parsed.hostname):
        return f"Error: blocked private or loopback host '{parsed.hostname}'."
    return None


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP redirect target against SSRF rules."""

    def __init__(self, *, allow_private_urls: bool) -> None:
        super().__init__()
        self._allow_private_urls = allow_private_urls

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        err = _validate_url(newurl, allow_private_urls=self._allow_private_urls)
        if err is not None:
            raise urllib.error.URLError(err)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class WorkspaceSandbox:
    """Confined execution workspace providing file, shell, and HTTP primitives."""

    def __init__(
        self,
        root: str | Path,
        *,
        approval_mode: str = "auto",
        approval_callback: ApprovalCallback | None = None,
        shell_timeout: float = 30.0,
        allow_private_urls: bool = False,
    ) -> None:
        if approval_mode not in {"auto", "ask", "dry-run"}:
            raise ValueError(f"Unsupported approval_mode: {approval_mode!r}")
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._approval_mode = approval_mode
        self._approval_callback = approval_callback
        self._shell_timeout = shell_timeout
        self._allow_private_urls = allow_private_urls

    @property
    def root(self) -> Path:
        return self._root

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a relative workspace path and reject any escape outside root."""
        if not raw_path or "\x00" in raw_path:
            raise ValueError("Path must be a non-empty string without null bytes.")
        candidate_input = Path(raw_path)
        if candidate_input.drive and not candidate_input.is_absolute():
            raise ValueError(
                f"Access denied: drive-relative path '{raw_path}' escapes workspace root."
            )
        try:
            if candidate_input.is_absolute():
                resolved = candidate_input.resolve()
            else:
                resolved = (self._root / candidate_input).resolve()
        except OSError as exc:
            raise ValueError(f"Invalid path '{raw_path}': {exc}") from exc
        if not resolved.is_relative_to(self._root):
            raise ValueError(f"Access denied: path '{raw_path}' escapes workspace root.")
        return resolved

    def file_read(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> ToolResult:
        try:
            target = self.resolve_path(path)
            if not target.exists():
                return ToolResult(output=f"Error: file not found: {path}", ok=False)
            if target.is_dir():
                return ToolResult(output=f"Error: path is a directory: {path}", ok=False)
            if start_line < 1:
                return ToolResult(output="Error: start_line must be >= 1.", ok=False)
            if end_line is not None and end_line < start_line:
                return ToolResult(output="Error: end_line must be >= start_line.", ok=False)
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start_idx = start_line - 1
            end_idx = len(lines) if end_line is None else min(len(lines), end_line)
            selected = lines[start_idx:end_idx]
            numbered = [
                f"{line_no}: {text}" for line_no, text in enumerate(selected, start=start_idx + 1)
            ]
            body = "\n".join(numbered)
            return ToolResult(
                output=body or "(empty file)",
                ok=True,
                metadata={"total_lines": len(lines), "shown_lines": len(selected)},
            )
        except Exception as exc:
            return ToolResult(output=f"Error reading '{path}': {exc}", ok=False)

    def file_write(self, path: str, content: str) -> ToolResult:
        try:
            target = self.resolve_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.dextral.tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)
            rel = target.relative_to(self._root).as_posix()
            return ToolResult(
                output=f"Wrote {len(content)} chars to {rel}",
                ok=True,
                metadata={"path": rel, "chars": len(content)},
            )
        except Exception as exc:
            return ToolResult(output=f"Error writing '{path}': {exc}", ok=False)

    def file_patch(self, path: str, old_text: str, new_text: str) -> ToolResult:
        try:
            target = self.resolve_path(path)
            if not target.exists():
                return ToolResult(output=f"Error: file not found: {path}", ok=False)
            original = target.read_text(encoding="utf-8")
            count = original.count(old_text)
            if count == 0:
                return ToolResult(
                    output=f"Error: target snippet not found in {path}",
                    ok=False,
                )
            if count > 1:
                return ToolResult(
                    output=(
                        f"Error: target snippet matched {count} times in {path}; "
                        "provide more surrounding context for an unambiguous patch."
                    ),
                    ok=False,
                )
            updated = original.replace(old_text, new_text, 1)
            tmp = target.with_name(f".{target.name}.dextral.tmp")
            tmp.write_text(updated, encoding="utf-8")
            tmp.replace(target)
            rel = target.relative_to(self._root).as_posix()
            return ToolResult(output=f"Patched {rel} successfully.", ok=True)
        except Exception as exc:
            return ToolResult(output=f"Error patching '{path}': {exc}", ok=False)

    def file_list(self, path: str = ".", *, max_entries: int = 200) -> ToolResult:
        try:
            target = self.resolve_path(path)
            if not target.exists():
                return ToolResult(output=f"Error: directory not found: {path}", ok=False)
            if not target.is_dir():
                return ToolResult(output=f"Error: not a directory: {path}", ok=False)
            entries: list[str] = []
            for item in sorted(target.rglob("*")):
                rel = item.relative_to(self._root).as_posix()
                if rel.startswith(".dextral/"):
                    continue
                suffix = "/" if item.is_dir() else ""
                entries.append(f"{rel}{suffix}")
                if len(entries) >= max_entries:
                    entries.append(f"... (truncated at {max_entries} entries)")
                    break
            return ToolResult(output="\n".join(entries) or "(empty workspace)", ok=True)
        except Exception as exc:
            return ToolResult(output=f"Error listing '{path}': {exc}", ok=False)

    def shell_exec(self, command: str, *, timeout: float | None = None) -> ToolResult:
        if not command.strip():
            return ToolResult(output="Error: empty shell command.", ok=False)

        if self._approval_mode == "dry-run":
            return ToolResult(
                output=f"[dry-run] Skipped shell command: {command}",
                ok=True,
                metadata={"dry_run": True},
            )

        if self._approval_mode == "ask":
            if self._approval_callback is None:
                return ToolResult(
                    output=f"Command requires approval (no callback configured): {command}",
                    ok=False,
                )
            if not self._approval_callback(command):
                return ToolResult(
                    output=f"Command denied by user approval policy: {command}",
                    ok=False,
                )

        effective_timeout = timeout if timeout is not None else self._shell_timeout
        if effective_timeout <= 0:
            return ToolResult(output="Error: timeout must be > 0 seconds.", ok=False)
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self._root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
            )
            parts: list[str] = [f"exit_code: {proc.returncode}"]
            if proc.stdout:
                parts.append(f"stdout:\n{proc.stdout.rstrip()}")
            if proc.stderr:
                parts.append(f"stderr:\n{proc.stderr.rstrip()}")
            return ToolResult(
                output="\n".join(parts),
                ok=proc.returncode == 0,
                metadata={"returncode": proc.returncode},
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                output=f"Error: command timed out after {effective_timeout}s: {command}",
                ok=False,
                metadata={"timed_out": True},
            )
        except Exception as exc:
            return ToolResult(output=f"Error executing command: {exc}", ok=False)

    def web_fetch(self, url: str, *, max_chars: int = 20000) -> ToolResult:
        err = _validate_url(url, allow_private_urls=self._allow_private_urls)
        if err is not None:
            return ToolResult(output=err, ok=False)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "dextral/0.1.0 (+https://github.com/arman1o1/dextral)"},
        )
        opener = urllib.request.build_opener(
            _SafeRedirectHandler(allow_private_urls=self._allow_private_urls)
        )
        try:
            with opener.open(req, timeout=15) as resp:
                raw_bytes = resp.read(max_chars * 4)
                content_type = resp.headers.get("Content-Type", "")
                text = raw_bytes.decode("utf-8", errors="replace")
                if "html" in content_type.lower():
                    parser = _HTMLTextExtractor()
                    parser.feed(text)
                    text = parser.get_text()
                if len(text) > max_chars:
                    text = text[:max_chars] + "\n... [truncated]"
                return ToolResult(
                    output=f"url: {url}\nstatus: {resp.status}\n\n{text}",
                    ok=True,
                    metadata={"status": resp.status, "url": url},
                )
        except urllib.error.HTTPError as exc:
            return ToolResult(output=f"HTTP error {exc.code} fetching {url}", ok=False)
        except Exception as exc:
            return ToolResult(output=f"Error fetching {url}: {exc}", ok=False)


def build_default_registry(
    sandbox: WorkspaceSandbox,
    planner: TodoPlanner,
    state_machine: ToolStateMachine,
) -> ToolRegistry:
    """Build the default Manus-style toolset with consistent action prefixes."""

    def _plan_update(args: dict[str, Any]) -> ToolResult:
        goal = str(args.get("goal", planner.goal))
        raw_items = args.get("items")
        if isinstance(raw_items, list):
            items: list[TodoItem] = []
            for entry in raw_items:
                if isinstance(entry, dict):
                    title = str(entry.get("title", "")).strip()
                    status_str = str(entry.get("status", "pending")).strip().lower()
                    status = TaskStatus(status_str)
                    if title:
                        items.append(TodoItem(title=title, status=status))
            planner.set_plan(goal, items)
        elif "index" in args and "status" in args:
            planner.update_item(int(args["index"]), TaskStatus(str(args["status"]).lower()))

        if args.get("phase"):
            next_phase = AgentPhase(str(args["phase"]).lower())
            state_machine.transition(next_phase)

        return ToolResult(
            output=(
                f"Updated todo.md (phase={state_machine.phase.value}).\n"
                f"{planner.render_recitation()}"
            ),
            ok=True,
            metadata={"phase": state_machine.phase.value},
        )

    def _task_complete(args: dict[str, Any]) -> ToolResult:
        summary = str(args.get("summary", "Task completed.")).strip()
        return ToolResult(
            output=summary,
            ok=True,
            metadata={"terminal": True, "summary": summary},
        )

    tools = [
        Tool(
            name="file_list",
            description="List files and directories inside the workspace sandbox.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                },
            },
            handler=lambda a: sandbox.file_list(str(a.get("path", "."))),
        ),
        Tool(
            name="file_patch",
            description="Replace a unique exact text snippet inside an existing workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=lambda a: sandbox.file_patch(
                str(a["path"]), str(a["old_text"]), str(a["new_text"])
            ),
        ),
        Tool(
            name="file_read",
            description="Read a workspace file (optionally a 1-indexed line range).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
            handler=lambda a: sandbox.file_read(
                str(a["path"]),
                start_line=int(a.get("start_line", 1)),
                end_line=int(a["end_line"]) if a.get("end_line") is not None else None,
            ),
        ),
        Tool(
            name="file_write",
            description="Create or overwrite a UTF-8 file inside the workspace sandbox.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=lambda a: sandbox.file_write(str(a["path"]), str(a["content"])),
        ),
        Tool(
            name="plan_update",
            description="Update workspace todo.md checklist items and optionally switch phase.",
            parameters={
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "blocked"],
                                },
                            },
                            "required": ["title"],
                        },
                    },
                    "index": {"type": "integer"},
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "done", "blocked"],
                    },
                    "phase": {
                        "type": "string",
                        "enum": ["plan", "execute", "verify", "finish"],
                    },
                },
            },
            handler=_plan_update,
        ),
        Tool(
            name="shell_exec",
            description="Execute a shell command inside the workspace root directory.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["command"],
            },
            handler=lambda a: sandbox.shell_exec(
                str(a["command"]),
                timeout=float(a["timeout"]) if a.get("timeout") is not None else None,
            ),
        ),
        Tool(
            name="task_complete",
            description="Signal that the goal is complete and provide the final summary.",
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
            handler=_task_complete,
        ),
        Tool(
            name="web_fetch",
            description="Fetch a public HTTP/HTTPS URL and extract readable text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                },
                "required": ["url"],
            },
            handler=lambda a: sandbox.web_fetch(str(a["url"])),
        ),
    ]
    return ToolRegistry(tools)
