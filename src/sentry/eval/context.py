"""Build the context a real system would retrieve, and format it as the user message."""
from __future__ import annotations

import random
from datetime import datetime, timedelta

from ..schemas import Event


def case_window(case: dict, now: datetime, default_hours: int = 24) -> tuple[datetime, datetime]:
    window = case.get("window")
    if window:
        return datetime.fromisoformat(window[0]), datetime.fromisoformat(window[1])
    return now - timedelta(hours=default_hours), now


def build_context(
    events: list[Event],
    case: dict,
    now: datetime,
    *,
    pad_hours: int = 6,
    order: str = "original",
    seed: int = 0,
) -> list[Event]:
    """Events inside the case window plus `pad_hours` of distractors on each side.

    Stands in for retrieval until the RAG step exists. A larger pad means more
    distractor events, which is how the harness tests sensitivity to context size.
    A case with "empty_context": true gets no events at all (retrieval found nothing).
    """
    if case.get("empty_context"):
        return []
    start, end = case_window(case, now)
    pad = timedelta(hours=pad_hours)
    chosen = [e for e in events if start - pad <= e.timestamp <= min(end + pad, now)]
    chosen.sort(key=lambda e: e.timestamp)
    if order == "shuffled":
        random.Random(seed).shuffle(chosen)
    return chosen


def build_trigger_context(
    events: list[Event],
    trigger: Event,
    *,
    pad_hours: int = 6,
    order: str = "original",
    seed: int = 0,
    space_id: str | None = None,
) -> list[Event]:
    """Recent events for a trigger: the `pad_hours` before it, strictly earlier, trigger excluded.

    A live system cannot see events after the trigger, so none are included. `pad_hours` plays
    the role of the lookback, so the harness's --pad-hours sweep works in trigger mode too.
    With `space_id`, only events of that space are returned (callers pass the trigger's own space).
    """
    start = trigger.timestamp - timedelta(hours=pad_hours)
    chosen = [e for e in _in_space(events, space_id) if start <= e.timestamp < trigger.timestamp and e.id != trigger.id]
    chosen.sort(key=lambda e: e.timestamp)
    if order == "shuffled":
        random.Random(seed).shuffle(chosen)
    return chosen


def _in_space(events: list[Event], space_id: str | None) -> list[Event]:
    return events if space_id is None else [e for e in events if e.space_id == space_id]


def build_last_n_context(
    events: list[Event],
    now: datetime,
    *,
    n: int = 40,
    space_id: str | None = None,
    order: str = "original",
    seed: int = 0,
) -> list[Event]:
    """The n most recent events up to `now`, in time order. Ignores the question and its window (the baseline)."""
    pool = sorted((e for e in _in_space(events, space_id) if e.timestamp <= now), key=lambda e: (e.timestamp, e.id))
    chosen = pool[-n:]
    if order == "shuffled":
        random.Random(seed).shuffle(chosen)
    return chosen


def build_window_recent_context(
    events: list[Event],
    window: tuple[datetime, datetime],
    *,
    n: int = 40,
    space_id: str | None = None,
    order: str = "original",
    seed: int = 0,
) -> list[Event]:
    """Time filter only: the n most recent events inside the window, in time order (no semantic ranking)."""
    start, end = window
    pool = sorted((e for e in _in_space(events, space_id) if start <= e.timestamp <= end), key=lambda e: (e.timestamp, e.id))
    chosen = pool[-n:]
    if order == "shuffled":
        random.Random(seed).shuffle(chosen)
    return chosen


def _common_blocks(
    context: list[Event],
    owner_rules: list[str],
    routine_memory: list[str],
    now: datetime,
    session: str | None = None,
    event_tags: dict[str, str] | None = None,
) -> str:
    tags = event_tags or {}  # {event id: text appended to that event's line}; empty: the line is exactly as before
    lines = [
        f"[{e.id}] {e.timestamp:%Y-%m-%dT%H:%M} | {e.label.value} ({e.confidence:.2f}) | {e.description}{tags.get(e.id, '')}"
        for e in context
    ]
    events_block = "\n".join(lines) if lines else "(no events)"
    rules = "\n".join(f"- {r}" for r in owner_rules) or "(none)"
    memory = "\n".join(f"- {m}" for m in routine_memory) or "(none)"
    session_block = f"<session>\n{session}\n</session>\n" if session else ""  # absent: the message is byte-identical to before
    return (
        f"<events>\n{events_block}\n</events>\n"
        f"<owner_rules>\n{rules}\n</owner_rules>\n"
        f"<routine_memory>\n{memory}\n</routine_memory>\n"
        f"{session_block}"
        f"<now>{now:%Y-%m-%dT%H:%M} ({now:%A})</now>\n"
    )


def format_user_message(
    question: str,
    context: list[Event],
    owner_rules: list[str],
    routine_memory: list[str],
    now: datetime,
    session: str | None = None,
    event_tags: dict[str, str] | None = None,
) -> str:
    return _common_blocks(context, owner_rules, routine_memory, now, session, event_tags) + f"<question>{question}</question>"


def format_trigger_message(
    trigger_event: Event,
    recent_events: list[Event],
    owner_rules: list[str],
    routine_memory: list[str],
    now: datetime,
) -> str:
    """Event-triggered input: the usual blocks, with <trigger_event> in place of <question>."""
    t = trigger_event
    return _common_blocks(recent_events, owner_rules, routine_memory, now) + (
        "<trigger_event>\n"
        f"id: {t.id}\n"
        f"time: {t.timestamp:%Y-%m-%dT%H:%M}\n"
        f"label: {t.label.value}\n"
        f"confidence: {t.confidence:.2f}\n"
        f"description: {t.description}\n"
        "</trigger_event>"
    )
