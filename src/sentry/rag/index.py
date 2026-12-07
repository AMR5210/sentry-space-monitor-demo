"""Event index and retrieval: space filter, time-window filter, then semantic ranking.

retrieve() returns at most k events in time order, as the same Event objects (id, label, confidence intact).
Events of one space are never returned for another space: the index keeps a separate set per space_id and
retrieve() requires the space explicitly.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Iterable

from ..schemas import Event, Label
from .embedders import Embedder, cosine, get_embedder

DEFAULT_K = 40
DEFAULT_PIN = (Label.alert_worthy,)


def event_text(event: Event) -> str:
    """What gets embedded: the label and the description (the label lets "unusual" lean towards notable events)."""
    return f"{event.label.value}: {event.description}"


class _SpaceIndex:
    def __init__(self, events: list[Event], embedder: Embedder) -> None:
        self.events = sorted(events, key=lambda e: (e.timestamp, e.id))
        self.embedder = embedder.fresh()  # a stateful embedder (TF-IDF) is fitted on this space's events only
        self.vectors = self.embedder.embed_documents([event_text(e) for e in self.events])


class EventIndex:
    """Embeds every event once, per space."""

    def __init__(self, events: Iterable[Event], embedder: Embedder | None = None) -> None:
        self.embedder = embedder or get_embedder("auto")
        by_space: dict[str, list[Event]] = defaultdict(list)
        for event in events:
            by_space[event.space_id].append(event)
        self._spaces = {space: _SpaceIndex(evs, self.embedder) for space, evs in by_space.items()}

    @property
    def embedder_name(self) -> str:
        return self.embedder.name

    def spaces(self) -> list[str]:
        return sorted(self._spaces)

    def retrieve(
        self,
        query: str,
        window: tuple[datetime, datetime],
        k: int = DEFAULT_K,
        *,
        space_id: str,
        pin_labels: tuple[Label | str, ...] = DEFAULT_PIN,
        pin_cap: int | None = None,
    ) -> list[Event]:
        """Up to k events of `space_id` inside `window` (inclusive), in time order.

        If the window holds k events or fewer, all of them come back. Otherwise events whose label is in `pin_labels`
        (default: alert-worthy) are kept first, so that ranking can never hide one, and the rest are ranked by cosine
        similarity to the query (ties: most recent first). Pass pin_labels=() for pure ranking.

        `pin_labels` is in order of importance and accepts Label values or their strings, e.g. ("alert-worthy", "notable"):
        a hard importance weighting (reserved slots, not a score). At most `pin_cap` events are pinned (default: k); when
        there are more candidates, the more important label wins, then the more recent event.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if pin_cap is not None and pin_cap < 0:
            raise ValueError("pin_cap must not be negative")
        space = self._spaces.get(space_id)
        if space is None:
            return []
        start, end = window
        inside = [i for i, e in enumerate(space.events) if start <= e.timestamp <= end]
        if len(inside) <= k:
            return [space.events[i] for i in inside]
        importance = {label: n for n, label in enumerate(Label(x) for x in pin_labels)}
        pinned = [i for i in inside if space.events[i].label in importance]
        pinned.sort(key=lambda i: (importance[space.events[i].label], -space.events[i].timestamp.timestamp(), space.events[i].id))
        pinned = pinned[: k if pin_cap is None else min(pin_cap, k)]  # more candidates than slots: importance first, then recency
        pinned_set = set(pinned)
        rest = [i for i in inside if i not in pinned_set]
        query_vector = space.embedder.embed_query(query)
        ranked = sorted(
            rest,
            key=lambda i: (-round(cosine(query_vector, space.vectors[i]), 4), -space.events[i].timestamp.timestamp(), space.events[i].id),
        )
        chosen = sorted(pinned + ranked[: k - len(pinned)])  # indexes follow time order
        return [space.events[i] for i in chosen]


def retrieve(
    index: EventIndex,
    query: str,
    window: tuple[datetime, datetime],
    k: int = DEFAULT_K,
    *,
    space_id: str,
    pin_labels: tuple[Label | str, ...] = DEFAULT_PIN,
    pin_cap: int | None = None,
) -> list[Event]:
    """Module-level form of EventIndex.retrieve."""
    return index.retrieve(query, window, k, space_id=space_id, pin_labels=pin_labels, pin_cap=pin_cap)
