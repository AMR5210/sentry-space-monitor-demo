"""Experiment arms for the retrieval and memory runs: how the context and the memory text are assembled.

--context  window           every event in the case window, plus padding (the original behaviour)
           last40           the 40 most recent events up to now, ignoring the question (the baseline)
           window-recent40  the 40 most recent events inside the case window (time filter only)
           rag              retrieve(question, window, 40): window filter, then semantic ranking
           rag-pin          rag with up to 20 slots reserved for alert-worthy, then notable events (a hard importance
                            weighting), the rest of the 40 by similarity
--memory   none             the static owner rules and routine memory of the cases file, no session
           session          plus a <session> block from the earlier turns of this run
           long             owner rules and routine memory rendered by LongTermMemory from the case's profile, and
                            every event an active correction explains is tagged in <events>
           both             long and session

The window of a case is the ground-truth window the case supplies (as for every other case); resolving "last
Thursday" into a window is not part of this experiment.
"""
from __future__ import annotations

import random
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..memory import DEFAULT_TTL_DAYS, LongTermMemory, SessionMemory
from ..rag import EventIndex
from ..schemas import DEFAULT_SPACE, Event
from .context import build_context, build_last_n_context, build_window_recent_context, case_window

CONTEXT_MODES = ("window", "last40", "rag", "window-recent40", "rag-pin")
MEMORY_MODES = ("none", "session", "long", "both")
LAST_N = 40
RAG_PIN_LABELS = ("alert-worthy", "notable")
RAG_PIN_CAP = 20


@dataclass(frozen=True)
class Arm:
    context: str = "window"
    memory: str = "none"

    def __post_init__(self) -> None:
        if self.context not in CONTEXT_MODES:
            raise ValueError(f"Unknown context mode '{self.context}'. Choose from: {', '.join(CONTEXT_MODES)}")
        if self.memory not in MEMORY_MODES:
            raise ValueError(f"Unknown memory mode '{self.memory}'. Choose from: {', '.join(MEMORY_MODES)}")

    @property
    def label(self) -> str:
        return f"{self.context}/{self.memory}"

    @property
    def is_default(self) -> bool:
        return (self.context, self.memory) == ("window", "none")


class Retriever:
    """An EventIndex that several harness workers may call at once."""

    def __init__(self, index: EventIndex) -> None:
        self.index = index
        self._lock = threading.Lock()

    @property
    def embedder_name(self) -> str:
        return self.index.embedder_name

    def retrieve(self, query: str, window: tuple[datetime, datetime], space_id: str, **pin) -> list[Event]:
        with self._lock:
            return self.index.retrieve(query, window, LAST_N, space_id=space_id, **pin)


def space_of(case: dict, spec: dict) -> str | None:
    """The space a case belongs to (case first, then the cases file), or None for the original single-space cases."""
    return case.get("space_id") or spec.get("space_id")


def select_context(
    arm: Arm,
    events: list[Event],
    case: dict,
    now: datetime,
    *,
    space_id: str | None,
    pad_hours: int,
    order: str,
    seed: int,
    retriever: Retriever | None,
) -> list[Event]:
    window = case_window(case, now)
    if arm.context == "window":
        pool = events if space_id is None else [e for e in events if e.space_id == space_id]
        return build_context(pool, case, now, pad_hours=pad_hours, order=order, seed=seed)
    if arm.context == "last40":
        return build_last_n_context(events, now, n=LAST_N, space_id=space_id, order=order, seed=seed)
    if arm.context == "window-recent40":
        return build_window_recent_context(events, window, n=LAST_N, space_id=space_id, order=order, seed=seed)
    if retriever is None:
        raise ValueError("The rag context needs a retriever")
    pin = {"pin_labels": RAG_PIN_LABELS, "pin_cap": RAG_PIN_CAP} if arm.context == "rag-pin" else {}
    chosen = retriever.retrieve(case["question"], window, space_id or DEFAULT_SPACE, **pin)
    if order == "shuffled":
        random.Random(seed).shuffle(chosen)
    return chosen


def _static_profile(spec: dict) -> dict:
    """The static owner rules and routine memory of a cases file, as a memory profile without corrections."""
    routine = list(spec["routine_memory"])
    return {"business_hours": routine[0] if routine else "", "routines": routine[1:], "alert_rules": list(spec["owner_rules"])}


def build_profile_memory(profile: dict, space_id: str, path: Path) -> LongTermMemory:
    """Write a case's memory profile to `path` through the real LongTermMemory class and return it."""
    memory = LongTermMemory(path, space_id)
    if profile.get("business_hours"):
        memory.set_business_hours(profile["business_hours"])
    for routine in profile.get("routines", []):
        memory.add_routine(routine)
    for rule in profile.get("alert_rules", []):
        memory.add_alert_rule(rule)
    for c in profile.get("corrections", []):
        create = memory.propose_correction if c.get("state") == "pending" else memory.add_correction
        create(c["pattern"], c["role"], datetime.fromisoformat(c["created_at"]), when=c.get("when"), weekdays=c.get("weekdays"),
               start=c.get("start"), end=c.get("end"), ttl_days=c.get("ttl_days", DEFAULT_TTL_DAYS))
    return memory


@dataclass
class MemoryContext:
    """What the memory modes put in front of the model, and the long-term memory behind it (None unless --memory long/both)."""

    rules: list[str]
    routine: list[str]
    session_text: str | None
    memory: LongTermMemory | None

    def event_tags(self, events: list[Event], now: datetime) -> dict[str, str]:
        """{event id: " [explained by owner correction: role]"} for every shown event an active correction explains.
        Decided by LongTermMemory.applies(event, now, "anomaly_review"), so never for alert-worthy, expired, pending,
        other-space or out-of-scope events, and none at all without long-term memory."""
        return self.memory.event_tags(events, now, "anomaly_review") if self.memory else {}


def memory_context(
    arm: Arm,
    spec: dict,
    case: dict,
    now: datetime,
    *,
    session: SessionMemory | None,
    space_id: str | None,
    workdir: Path,
) -> MemoryContext:
    rules, routine, session_text, memory = list(spec["owner_rules"]), list(spec["routine_memory"]), None, None
    if arm.memory in ("long", "both"):
        profiles = spec.get("profiles", {})
        profile = profiles[case["profile"]] if case.get("profile") else profiles.get("base") or _static_profile(spec)
        memory = build_profile_memory(profile, space_id or DEFAULT_SPACE, workdir / f"{uuid.uuid4().hex}.json")
        rules, routine = memory.owner_rules_lines(), memory.routine_memory_lines(now)
    if arm.memory in ("session", "both") and session is not None:
        session_text = session.render()
    return MemoryContext(rules, routine, session_text, memory)


def memory_inputs(arm: Arm, spec: dict, case: dict, now: datetime, **kwargs) -> tuple[list[str], list[str], str | None]:
    """(owner rules, routine memory, session text) the model is shown for this arm."""
    m = memory_context(arm, spec, case, now, **kwargs)
    return m.rules, m.routine, m.session_text
