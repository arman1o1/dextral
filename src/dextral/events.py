"""Immutable append-only event stream and JSONL ledger for dextral.

Design principle (KV-cache stability):
- Events are strictly append-only; past events are never mutated in place.
- Volatile metadata such as wall-clock timestamps are stored out-of-band in
  the ledger record and are NEVER injected into serialized LLM prompt messages.
- Message serialization uses canonical sorted-key JSON so identical prefixes
  produce byte-identical prompt blocks across consecutive steps.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class EventType(str, Enum):
    """Canonical event kinds recorded in the agent ledger."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    PLAN_UPDATE = "plan_update"
    ERROR = "error"
    SYSTEM_NOTE = "system_note"


@dataclass(frozen=True)
class Event:
    """A single immutable record in the append-only event stream."""

    seq: int
    event_type: EventType
    content: str
    step: int = 0
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_args: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_message(self) -> dict[str, Any]:
        """Serialize into an OpenAI-compatible message without volatile metadata."""
        if self.event_type == EventType.USER:
            return {"role": "user", "content": self.content}

        if self.event_type == EventType.ASSISTANT:
            return {"role": "assistant", "content": self.content}

        if self.event_type == EventType.TOOL_CALL:
            call_id = self.tool_call_id or f"call_{self.seq}"
            args_json = json.dumps(
                self.tool_args or {},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            return {
                "role": "assistant",
                "content": self.content or None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": self.tool_name or "",
                            "arguments": args_json,
                        },
                    }
                ],
            }

        if self.event_type in (EventType.TOOL_RESULT, EventType.ERROR):
            call_id = self.tool_call_id or f"call_{self.seq}"
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "name": self.tool_name or "tool",
                "content": self.content,
            }

        if self.event_type == EventType.PLAN_UPDATE:
            return {
                "role": "user",
                "content": f"[PLAN RECITATION]\n{self.content}",
            }

        return {"role": "user", "content": f"[SYSTEM NOTE]\n{self.content}"}

    def to_dict(self) -> dict[str, Any]:
        """Serialize full event (including out-of-band metadata) for JSONL persistence."""
        return {
            "seq": self.seq,
            "event_type": self.event_type.value,
            "content": self.content,
            "step": self.step,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "tool_args": self.tool_args,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Event:
        """Deserialize an event from a JSONL dictionary."""
        return cls(
            seq=int(data["seq"]),
            event_type=EventType(data["event_type"]),
            content=str(data.get("content", "")),
            step=int(data.get("step", 0)),
            tool_name=data.get("tool_name"),
            tool_call_id=data.get("tool_call_id"),
            tool_args=data.get("tool_args"),
            metadata=dict(data.get("metadata") or {}),
            created_at=str(data.get("created_at", "")),
        )


def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding with sorted keys for stable KV-cache prefixes."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


class EventStream:
    """Append-only event ledger with JSONL persistence and checkpoint forking."""

    def __init__(self, events: list[Event] | None = None) -> None:
        self._events: list[Event] = list(events) if events else []

    @property
    def events(self) -> tuple[Event, ...]:
        """Return an immutable snapshot of all recorded events."""
        return tuple(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def append(
        self,
        event_type: EventType,
        content: str,
        *,
        step: int = 0,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        tool_args: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Event:
        """Append a new immutable event to the tail of the stream."""
        event = Event(
            seq=len(self._events),
            event_type=event_type,
            content=content,
            step=step,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            tool_args=dict(tool_args) if tool_args is not None else None,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._events.append(event)
        return event

    def to_messages(self, system_prompt: str) -> list[dict[str, Any]]:
        """Render the full prompt message list with an immutable system prefix."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for event in self._events:
            messages.append(event.to_message())
        return messages

    def prefix_hash(self, system_prompt: str, up_to: int | None = None) -> str:
        """Compute a SHA-256 digest of the canonical serialized message prefix."""
        msgs = self.to_messages(system_prompt)
        if up_to is not None:
            msgs = msgs[:up_to]
        return hashlib.sha256(canonical_json(msgs).encode("utf-8")).hexdigest()

    def fork_at(self, seq_exclusive: int) -> EventStream:
        """Return a new EventStream forked at the given event index (exclusive)."""
        if seq_exclusive < 0 or seq_exclusive > len(self._events):
            raise IndexError(
                f"Cannot fork at seq={seq_exclusive}; stream length is {len(self._events)}"
            )
        return EventStream(self._events[:seq_exclusive])

    def save_jsonl(self, path: str | Path) -> Path:
        """Atomically persist the event stream as JSON Lines."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        lines = [canonical_json(ev.to_dict()) for ev in self._events]
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load_jsonl(cls, path: str | Path) -> EventStream:
        """Load an EventStream from a JSONL ledger file."""
        target = Path(path)
        events: list[Event] = []
        raw = target.read_text(encoding="utf-8-sig")
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            events.append(Event.from_dict(json.loads(stripped)))
        return cls(events)
