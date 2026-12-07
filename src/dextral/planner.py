"""todo.md attention-recitation planner.

Design principle (Manus: "Manipulate Attention Through Recitation"):
Long-horizon agents suffer from goal drift when early instructions fall deep
into the middle of context. Maintaining a workspace todo.md file and reciting
its compact checklist at the tail of the event stream keeps the active plan
in the model's immediate attention span without mutating the cached prefix.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class TaskStatus(str, Enum):
    """Status of a single checklist item in todo.md."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    BLOCKED = "blocked"


_STATUS_TO_MARKER: dict[TaskStatus, str] = {
    TaskStatus.PENDING: " ",
    TaskStatus.IN_PROGRESS: "/",
    TaskStatus.DONE: "x",
    TaskStatus.BLOCKED: "!",
}

_MARKER_TO_STATUS: dict[str, TaskStatus] = {v: k for k, v in _STATUS_TO_MARKER.items()}

_ITEM_RE = re.compile(r"^\s*-\s*\[( |/|x|X|!)\]\s+(.+?)\s*$")


@dataclass(frozen=True)
class TodoItem:
    """Single task entry in todo.md."""

    title: str
    status: TaskStatus = TaskStatus.PENDING


class TodoPlanner:
    """Reads, updates, and renders a workspace todo.md file for tail recitation."""

    def __init__(self, workspace_root: str | Path, filename: str = "todo.md") -> None:
        self._root = Path(workspace_root).resolve()
        self._path = (self._root / filename).resolve()
        if not self._path.is_relative_to(self._root):
            raise ValueError("todo.md path must stay inside workspace_root")
        self._goal: str = ""
        self._items: list[TodoItem] = []

    @property
    def path(self) -> Path:
        return self._path

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def items(self) -> tuple[TodoItem, ...]:
        return tuple(self._items)

    def set_plan(self, goal: str, items: list[TodoItem]) -> Path:
        """Replace the current plan and persist todo.md to disk."""
        self._goal = goal.strip()
        self._items = list(items)
        return self.save()

    def update_item(self, index: int, status: TaskStatus) -> Path:
        """Update the status of a 0-indexed task and persist todo.md."""
        if index < 0 or index >= len(self._items):
            raise IndexError(f"Task index {index} out of range (len={len(self._items)})")
        current = self._items[index]
        self._items[index] = TodoItem(title=current.title, status=status)
        return self.save()

    def add_item(self, title: str, status: TaskStatus = TaskStatus.PENDING) -> Path:
        """Append a new task item and persist todo.md."""
        self._items.append(TodoItem(title=title.strip(), status=status))
        return self.save()

    def render_markdown(self) -> str:
        """Render the canonical todo.md representation."""
        lines = ["# Task Plan", ""]
        if self._goal:
            lines.extend([f"Goal: {self._goal}", ""])
        for item in self._items:
            marker = _STATUS_TO_MARKER[item.status]
            lines.append(f"- [{marker}] {item.title}")
        return "\n".join(lines) + "\n"

    def render_recitation(self) -> str:
        """Render a compact recitation snippet for tail injection."""
        done = sum(1 for item in self._items if item.status == TaskStatus.DONE)
        total = len(self._items)
        header = f"Progress: {done}/{total} complete"
        if self._goal:
            header = f"Goal: {self._goal} | {header}"
        lines = [header]
        for idx, item in enumerate(self._items):
            marker = _STATUS_TO_MARKER[item.status]
            lines.append(f"{idx}. [{marker}] {item.title}")
        return "\n".join(lines)

    def save(self) -> Path:
        """Write todo.md to the workspace."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(self.render_markdown(), encoding="utf-8")
        return self._path

    def load(self) -> list[TodoItem]:
        """Parse an existing todo.md from disk into planner state."""
        if not self._path.exists():
            self._items = []
            return []
        text = self._path.read_text(encoding="utf-8-sig")
        goal = ""
        parsed: list[TodoItem] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("Goal:"):
                goal = stripped[len("Goal:") :].strip()
                continue
            match = _ITEM_RE.match(line)
            if match:
                marker = match.group(1).lower()
                status = _MARKER_TO_STATUS.get(marker, TaskStatus.PENDING)
                parsed.append(TodoItem(title=match.group(2).strip(), status=status))
        self._goal = goal
        self._items = parsed
        return list(self._items)
