"""The seven tools of the Sentry app, as plain functions over rag/ and memory/.

The MCP server (mcp_server.py) and the in-process fallback (toolbox.py) both call these, so a tool behaves the same over either
transport. Every tool takes a ToolContext first, validates its arguments and raises ToolError with a message that is safe to show
the model. Nothing here sends anything outside the machine: notify_owner appends a record to a local outbox file.

Who may call what:
    AGENT_TOOLS    search_events, get_event, list_corrections, propose_correction   (MCP role "agent")
    ALERT role     the agent tools plus notify_owner                               (MCP role "alert")
    HUMAN_TOOLS    confirm_correction, delete_correction                           never over MCP: only code acting for the owner
Every call builds a fresh LongTermMemory from its file, so a change made through another transport or process is seen at once.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from ..memory import LongTermMemory
from ..rag import EventIndex, get_embedder
from ..schemas import Event

AGENT_TOOLS = ("search_events", "get_event", "list_corrections", "propose_correction")
ALERT_ROLE_TOOLS = (*AGENT_TOOLS, "notify_owner")
HUMAN_TOOLS = ("confirm_correction", "delete_correction")
ALL_TOOLS = (*ALERT_ROLE_TOOLS, *HUMAN_TOOLS)
ROLE_TOOLS = {"agent": AGENT_TOOLS, "alert": ALERT_ROLE_TOOLS}
# What the graph lets the PLANNER MODEL request per flow, on top of the MCP role (enforced in code, not in the prompt). In the alert
# flow the planner can only look things up: notify_owner is called by a code node after the composed answer passed verify, so text
# injected into an event description can never trigger a notification directly.
ROUTE_ALLOWLIST = {
    "chat": AGENT_TOOLS,
    "alert": ("search_events", "get_event"),
}

PIN_LABELS = ("alert-worthy", "notable")  # the kept rag-pin setting
PIN_CAP = 20
MAX_K = 40
MAX_WINDOW = timedelta(days=400)
MAX_MESSAGE = 400
_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

TOOL_DOCS = {
    "search_events": 'search_events(query, start, end, k=40): events of this space between two local ISO times, e.g. start "2026-10-17T00:00", end "2026-10-17T23:59". '
                     "Returns id, time, label, confidence, description. If the window holds more than k events the most important and the most relevant to `query` are kept.",
    "get_event": "get_event(event_id): one event of this space by id.",
    "list_corrections": "list_corrections(): the owner's corrections for this space with their status (pending, active, expired).",
    "propose_correction": 'propose_correction(pattern, role, when): record a PENDING correction, for example pattern "cleaning supplies", role "cleaner", when "Saturday 06:00 to 07:00". '
                          "It has no effect until the owner confirms it; a correction without weekday and times is refused.",
    "notify_owner": "notify_owner(message, event_id): alert the owner about one event (alert mode only, once per event). The message is at most two calm sentences.",
}


class ToolError(Exception):
    """A refused or invalid tool call. The message is safe to show the model."""


@dataclass
class ToolConfig:
    events_path: Path
    memory_path: Path
    space_id: str
    now: datetime | None = None  # the app clock; None = the wall clock
    live_path: Path | None = None  # JSONL of events added by the UI ("simulate a new event")
    outbox_path: Path | None = None  # where notify_owner writes; None = notify_owner refuses
    embedder: str = "auto"

    def clock(self) -> datetime:
        return self.now or datetime.now().replace(microsecond=0)


def event_dict(event: Event) -> dict[str, Any]:
    return {"id": event.id, "time": event.timestamp.isoformat(timespec="seconds"), "label": event.label.value,
            "confidence": event.confidence, "description": event.description}


def event_from_dict(data: dict[str, Any], space_id: str) -> Event:
    return Event(id=data["id"], timestamp=datetime.fromisoformat(data["time"]), description=data["description"], label=data["label"],
                 confidence=data["confidence"], space_id=space_id)


class EventStore:
    """The base event log behind an EventIndex, plus live events (a small JSONL the UI appends to) that are not embedded."""

    def __init__(self, events: list[Event], space_id: str, embedder: str = "auto", live_path: Path | None = None) -> None:
        self.space_id = space_id
        self.live_path = live_path
        self.index = EventIndex(events, get_embedder(embedder))
        self._by_id = {e.id: e for e in events if e.space_id == space_id}
        self.embedder_name = self.index.embedder_name

    def live(self) -> list[Event]:
        if not self.live_path or not Path(self.live_path).exists():
            return []
        lines = Path(self.live_path).read_text(encoding="utf-8").splitlines()
        events = [Event.model_validate_json(line) for line in lines if line.strip()]
        return [e for e in events if e.space_id == self.space_id]

    def get(self, event_id: str) -> Event | None:
        return self._by_id.get(event_id) or next((e for e in self.live() if e.id == event_id), None)

    def search(self, query: str, start: datetime, end: datetime, k: int) -> tuple[list[Event], int]:
        """(events, how many the window holds). Live events in the window are always kept (they are the newest)."""
        live = [e for e in self.live() if start <= e.timestamp <= end]
        base_k = max(1, k - len(live))
        base = self.index.retrieve(query, (start, end), base_k, space_id=self.space_id, pin_labels=PIN_LABELS, pin_cap=PIN_CAP)
        total = len(self.index.retrieve("", (start, end), 10**6, space_id=self.space_id)) + len(live)
        return sorted([*base, *live], key=lambda e: (e.timestamp, e.id)), total


class ToolContext:
    """Config plus the event store. The store (embedder load and index build, about 10 s) is built on first use, so the
    memory-only tools (confirm and delete) never pay for it."""

    def __init__(self, config: ToolConfig, store: EventStore | None = None) -> None:
        self.config = config
        self._store = store
        self._store_lock = threading.Lock()
        self._outbox_lock = threading.Lock()

    @property
    def store(self) -> EventStore:
        with self._store_lock:
            if self._store is None:
                from ..data.store import load_events

                self._store = EventStore(load_events(self.config.events_path), self.config.space_id, self.config.embedder, self.config.live_path)
            return self._store

    def memory(self) -> LongTermMemory:
        return LongTermMemory(self.config.memory_path, self.config.space_id)


# ---------------------------------------------------------------------------------------------------- validation
def _text(value: Any, name: str, *, max_len: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ToolError(f"{name} must be text")
    value = " ".join(value.split())
    if not value and not allow_empty:
        raise ToolError(f"{name} must not be empty")
    if len(value) > max_len:
        raise ToolError(f"{name} is too long (at most {max_len} characters)")
    return value


def _when(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ToolError(f"{name} must be an ISO time such as 2026-10-17T06:00")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ToolError(f"{name} must be an ISO time such as 2026-10-17T06:00") from exc
    if parsed.tzinfo is not None:
        raise ToolError(f"{name} must be a local time without a time zone")
    return parsed


def _id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise ToolError(f"{name} must be an id such as E0123")
    return value


# ---------------------------------------------------------------------------------------------------- the tools
def search_events(ctx: ToolContext, query: str, start: str, end: str, k: int = MAX_K) -> dict[str, Any]:
    query = _text(query, "query", max_len=500, allow_empty=True)
    start_t, end_t = _when(start, "start"), _when(end, "end")
    if end_t < start_t:
        raise ToolError("end must not be before start")
    if end_t - start_t > MAX_WINDOW:
        raise ToolError("the window is longer than 400 days")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ToolError(f"k must be a whole number from 1 to {MAX_K}")
    events, total = ctx.store.search(query, start_t, end_t, k)
    return {"events": [event_dict(e) for e in events], "count": len(events), "window_total": total,
            "window": [start_t.isoformat(timespec="seconds"), end_t.isoformat(timespec="seconds")], "truncated": total > len(events)}


def get_event(ctx: ToolContext, event_id: str) -> dict[str, Any]:
    event = ctx.store.get(_id(event_id, "event_id"))
    if event is None:
        raise ToolError(f"no event {event_id!r} in this space")
    return {"event": event_dict(event)}


def _correction_dict(c, now: datetime) -> dict[str, Any]:
    return {"id": c.id, "pattern": c.pattern, "role": c.role, "schedule": c.schedule_text(), "status": c.status(now),
            "expires": c.expires_at.isoformat(timespec="minutes")}


def list_corrections(ctx: ToolContext) -> dict[str, Any]:
    now = ctx.config.clock()
    items = [_correction_dict(c, now) for c in ctx.memory().list_corrections()]
    return {"corrections": items, "count": len(items)}


def propose_correction(ctx: ToolContext, pattern: str, role: str, when: str) -> dict[str, Any]:
    pattern = _text(pattern, "pattern", max_len=80)
    role = _text(role, "role", max_len=30)
    when = _text(when, "when", max_len=80)
    now = ctx.config.clock()
    try:
        correction = ctx.memory().propose_correction(pattern, role, now, when=when)
    except ValueError as exc:  # CorrectionScopeError, a role that is not a role, a bad schedule
        raise ToolError(str(exc)) from exc
    return {"correction": _correction_dict(correction, now), "note": "pending: it has no effect until the owner confirms it"}


def confirm_correction(ctx: ToolContext, correction_id: str) -> dict[str, Any]:
    """HUMAN tool: activate a pending correction. Never exposed over MCP."""
    now = ctx.config.clock()
    try:
        correction = ctx.memory().confirm_correction(_id(correction_id, "correction_id"), now)
    except (KeyError, ValueError) as exc:
        raise ToolError(str(exc).strip("'\"")) from exc
    return {"correction": _correction_dict(correction, now)}


def delete_correction(ctx: ToolContext, correction_id: str) -> dict[str, Any]:
    """HUMAN tool: remove a correction (pending ones too). Never exposed over MCP."""
    return {"deleted": ctx.memory().delete_correction(_id(correction_id, "correction_id")), "correction_id": correction_id}


def notify_owner(ctx: ToolContext, message: str, event_id: str) -> dict[str, Any]:
    """Queue an alert in the local outbox. Once per event. Nothing is sent anywhere else."""
    message = _text(message, "message", max_len=MAX_MESSAGE)
    event_id = _id(event_id, "event_id")
    if ctx.config.outbox_path is None:
        raise ToolError("no outbox is configured, so nothing can be queued")
    if ctx.store.get(event_id) is None:
        raise ToolError(f"no event {event_id!r} in this space")
    path = Path(ctx.config.outbox_path)
    with ctx._outbox_lock:
        existing = outbox_records(path)
        if any(r.get("event_id") == event_id for r in existing):
            raise ToolError(f"the owner was already notified about {event_id}")
        record = {"outbox_id": f"n{len(existing) + 1}", "time": ctx.config.clock().isoformat(timespec="seconds"), "space_id": ctx.config.space_id,
                  "event_id": event_id, "message": message, "delivery": "local outbox only"}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return {"queued": True, "outbox_id": record["outbox_id"], "event_id": event_id}


def outbox_records(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_events": search_events,
    "get_event": get_event,
    "list_corrections": list_corrections,
    "propose_correction": propose_correction,
    "confirm_correction": confirm_correction,
    "delete_correction": delete_correction,
    "notify_owner": notify_owner,
}


def call_tool(ctx: ToolContext, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call a tool by name with keyword arguments. Unknown names and unexpected or missing arguments are ToolErrors."""
    if name not in TOOLS:
        raise ToolError(f"unknown tool {name!r}")
    args = dict(args or {})
    params = inspect.signature(TOOLS[name]).parameters
    accepted = [p for p in params if p != "ctx"]
    unexpected = sorted(set(args) - set(accepted))
    if unexpected:
        raise ToolError(f"{name} does not take {', '.join(unexpected)} (it takes: {', '.join(accepted) or 'nothing'})")
    missing = [p for p in accepted if params[p].default is inspect.Parameter.empty and p not in args]
    if missing:
        raise ToolError(f"{name} needs {', '.join(missing)}")
    return TOOLS[name](ctx, **args)
