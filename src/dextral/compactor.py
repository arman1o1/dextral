"""Restorable filesystem-as-context compactor.

Design principle (Manus: "Use the File System as Context"):
Never destructively truncate oversized tool observations. Instead, persist the
full payload on disk inside the workspace offload directory and place a compact,
losslessly restorable pointer stub in the event stream.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


@dataclass(frozen=True)
class OffloadRecord:
    """Metadata for an observation offloaded to workspace disk."""

    relative_path: str
    sha256: str
    total_chars: int
    total_lines: int
    tool_name: str
    step: int


@dataclass(frozen=True)
class CompactionResult:
    """Result of compacting a tool observation."""

    content: str
    offloaded: bool
    record: OffloadRecord | None = None


def _clip_line(line: str, max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    return line[:max_chars] + f"... [+{len(line) - max_chars} chars]"


class ContextCompactor:
    """Offloads oversized observations to disk and emits restorable pointer stubs."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_inline_chars: int = 2000,
        preview_lines: int = 8,
        max_preview_line_chars: int = 200,
        offload_subdir: str = ".dextral/offload",
    ) -> None:
        if max_inline_chars < 100:
            raise ValueError("max_inline_chars must be at least 100")
        if preview_lines < 1:
            raise ValueError("preview_lines must be at least 1")
        if max_preview_line_chars < 20:
            raise ValueError("max_preview_line_chars must be at least 20")
        self._root = Path(workspace_root).resolve()
        self._max_inline_chars = max_inline_chars
        self._preview_lines = preview_lines
        self._max_preview_line_chars = max_preview_line_chars
        self._offload_dir = (self._root / offload_subdir).resolve()
        if not self._offload_dir.is_relative_to(self._root):
            raise ValueError("offload_subdir must remain inside workspace_root")
        self._records: list[OffloadRecord] = []

    @property
    def records(self) -> tuple[OffloadRecord, ...]:
        return tuple(self._records)

    def compact(self, text: str, *, tool_name: str, step: int) -> CompactionResult:
        """Keep short text inline; offload large payloads to disk with a pointer stub."""
        if len(text) <= self._max_inline_chars:
            return CompactionResult(content=text, offloaded=False, record=None)

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        safe_tool = _SAFE_NAME_RE.sub("_", tool_name).strip("_") or "tool"
        filename = f"step{step:04d}_{safe_tool}_{digest[:10]}.txt"
        self._offload_dir.mkdir(parents=True, exist_ok=True)
        target = self._offload_dir / filename
        if not target.exists():
            target.write_text(text, encoding="utf-8")

        rel_path = target.relative_to(self._root).as_posix()
        lines = text.splitlines()
        total_lines = len(lines)

        head = "\n".join(
            _clip_line(line, self._max_preview_line_chars) for line in lines[: self._preview_lines]
        )
        tail = (
            "\n".join(
                _clip_line(line, self._max_preview_line_chars)
                for line in lines[-self._preview_lines :]
            )
            if total_lines > self._preview_lines * 2
            else ""
        )

        stub_parts = [
            f"[OFFLOADED OBSERVATION: {len(text)} chars, {total_lines} lines]",
            f"path: {rel_path}",
            f"sha256: {digest[:16]}",
            "hint: Use file_read(path, start_line, end_line) to inspect any section losslessly.",
            "--- head ---",
            head,
        ]
        if tail:
            stub_parts.extend(["--- tail ---", tail])

        record = OffloadRecord(
            relative_path=rel_path,
            sha256=digest,
            total_chars=len(text),
            total_lines=total_lines,
            tool_name=tool_name,
            step=step,
        )
        self._records.append(record)
        return CompactionResult(
            content="\n".join(stub_parts),
            offloaded=True,
            record=record,
        )

    def restore(self, relative_path: str) -> str:
        """Read back the full original payload for an offloaded observation."""
        candidate = (self._root / relative_path).resolve()
        if not candidate.is_relative_to(self._root):
            raise ValueError(f"Path escapes workspace root: {relative_path}")
        return candidate.read_text(encoding="utf-8")
