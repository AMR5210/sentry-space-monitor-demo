"""Long-term memory: what the owner has told Sentry about one space, kept in a JSON file.

One file can hold several spaces, but a LongTermMemory object only reads and writes its own space and never returns
another space's data. Every record carries its space_id.

Owner corrections ("the Saturday cleaner is routine") follow rules that live in code, not only in the prompt:
- a correction is scoped: it names the weekday(s) and a start and end time. A phrase on its own ("ignore the back door")
  is rejected, because it would explain away every matching event at any time, including a real intrusion;
- the role is one of a closed list, never a name;
- a correction expires 30 days after it was confirmed or last renewed, and an expired one is not applied or shown;
- it only ever explains events that are not alert-worthy, so it can never hide a real alert;
- it only affects unusual-event reviews (anomaly_review) and alert decisions (proactive_alert), never a factual
  question (ask_activity) or a closer look (deep_look);
- a correction can be proposed (for example from a model's save_correction): it stays pending, and is never rendered,
  tagged or applied, until the owner confirms it;
- the owner can list (with the status pending, active or expired), delete, renew and confirm corrections.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ..schemas import Event, Label

ROLES = ("cleaner", "employee", "courier", "customer", "contractor", "family_member", "owner")  # a role, never a name
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DEFAULT_TTL_DAYS = 30
CORRECTION_ROUTES = frozenset({"anomaly_review", "proactive_alert"})
TAG_TEXT = " [explained by owner correction: {role}]"

_ALIASES = {name: name for name in WEEKDAYS}
_ALIASES.update({name[:3]: name for name in WEEKDAYS})
_ALIASES.update({"tues": "tuesday", "thur": "thursday", "thurs": "thursday"})
_WHEN = re.compile(r"^\s*(?P<days>.+?)\s+(?P<start>\d{1,2}:\d{2})\s*(?:to|until|-|–)\s*(?P<end>\d{1,2}:\d{2})\s*$", re.I)
SCOPE_EXAMPLE = 'when="Saturday 06:00 to 07:00"'


class CorrectionScopeError(ValueError):
    """A correction without a usable schedule (weekday(s) and start/end time)."""


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _unscoped(pattern: str) -> CorrectionScopeError:
    return CorrectionScopeError(
        f"A correction must say when it applies: the weekday(s) and a start and end time, for example {SCOPE_EXAMPLE}. "
        f"The phrase {pattern!r} on its own would explain away every matching event at any time of the week, "
        "including a real intrusion that happens to look similar."
    )


def _weekday(word: str) -> str:
    key = word.strip().lower()
    key = key[:-1] if key.endswith("s") and key not in _ALIASES and key[:-1] in _ALIASES else key
    if key not in _ALIASES:
        raise CorrectionScopeError(f"Unknown weekday {word!r}. Use names such as {', '.join(WEEKDAYS[:3])} (plural or three letters also work).")
    return _ALIASES[key]


def _time(value: str | time) -> time:
    if isinstance(value, time):
        return value
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(value))
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        raise CorrectionScopeError(f"Bad time {value!r}. Use HH:MM, for example 06:00.")
    return time(int(match[1]), int(match[2]))


def parse_when(text: str) -> tuple[list[str], time, time]:
    """Parse "Saturday 06:00 to 07:00" or "Saturdays and Sundays 08:00 to 09:30" into (weekdays, start, end)."""
    match = _WHEN.match(text or "")
    if not match:
        raise CorrectionScopeError(f"Cannot read the schedule {text!r}. Write weekday(s) and a start and end time, for example {SCOPE_EXAMPLE}.")
    days = [d for d in re.split(r",|&|/|\band\b", match["days"], flags=re.I) if d.strip()]
    return [_weekday(d) for d in days], _time(match["start"]), _time(match["end"])


def _resolve_scope(pattern: str, when, weekdays, start, end) -> tuple[list[str], time, time]:
    explicit = (weekdays, start, end)
    if when is not None:
        if any(x is not None for x in explicit):
            raise CorrectionScopeError("Give the schedule either as when=... or as weekdays, start and end, not both.")
        return parse_when(when)
    if weekdays is None or start is None or end is None or not weekdays:
        raise _unscoped(pattern)
    days = [weekdays] if isinstance(weekdays, str) else list(weekdays)
    return [_weekday(d) for d in days], _time(start), _time(end)


class Correction(BaseModel):
    id: str
    space_id: str
    pattern: str  # a phrase that appears in the descriptions of the events being explained
    role: str
    weekdays: list[str]  # lowercase names; the correction only explains events on these days ...
    start_time: time  # ... between these times of day (inclusive)
    end_time: time
    state: Literal["pending", "confirmed"] = "confirmed"
    ttl_days: int = DEFAULT_TTL_DAYS
    created_at: datetime  # when it was confirmed (or proposed, while pending)
    expires_at: datetime

    @field_validator("role")
    @classmethod
    def _role_is_a_role(cls, value: str) -> str:
        if value not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)} (a role, never a name); got {value!r}")
        return value

    @field_validator("pattern")
    @classmethod
    def _pattern_is_a_phrase(cls, value: str) -> str:
        value = " ".join(value.split())
        if not 3 <= len(value) <= 80:
            raise ValueError("pattern must be a phrase of 3 to 80 characters")
        return value

    @field_validator("weekdays")
    @classmethod
    def _weekdays_are_names(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("a correction needs at least one weekday")
        bad = [d for d in value if d not in WEEKDAYS]
        if bad:
            raise ValueError(f"unknown weekday(s): {bad}")
        return sorted(set(value), key=WEEKDAYS.index)

    @model_validator(mode="after")
    def _schedule_and_expiry_make_sense(self) -> "Correction":
        if self.end_time <= self.start_time:
            raise ValueError("end must be after start (a schedule that runs past midnight is not supported)")
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be after created_at")
        return self

    def status(self, now: datetime) -> Literal["pending", "active", "expired"]:
        if self.state == "pending":
            return "pending"
        return "active" if self.created_at <= now < self.expires_at else "expired"

    def in_scope(self, when: datetime) -> bool:
        return WEEKDAYS[when.weekday()] in self.weekdays and self.start_time <= when.time() <= self.end_time

    def matches(self, event: Event) -> bool:
        """The phrase appears in the description and the event falls on one of the weekdays inside the time window."""
        return _norm(self.pattern) in _norm(event.description) and self.in_scope(event.timestamp)

    def schedule_text(self) -> str:
        days = [d.capitalize() + "s" for d in self.weekdays]
        joined = days[0] if len(days) == 1 else ", ".join(days[:-1]) + " and " + days[-1]
        return f"{joined} {self.start_time:%H:%M} to {self.end_time:%H:%M}"


class SpaceRecord(BaseModel):
    space_id: str
    business_hours: str = ""
    routines: list[str] = Field(default_factory=list)
    alert_rules: list[str] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    next_correction_number: int = 1  # ids are never reused, even after a delete


class LongTermMemory:
    def __init__(self, path: Path | str, space_id: str) -> None:
        self.path = Path(path)
        self.space_id = space_id
        self._record = SpaceRecord(space_id=space_id)
        for record in self._read_file():
            if record.space_id == self.space_id:
                self._record = record

    # --- persistence ------------------------------------------------------------------------------
    def _read_file(self) -> list[SpaceRecord]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [SpaceRecord.model_validate(raw) for raw in data.get("spaces", [])]

    def _save(self) -> None:
        # Other spaces' records are re-read right before writing and kept as they are (never exposed), so two memory
        # objects open at once cannot overwrite each other's space with a stale copy.
        others = [r for r in self._read_file() if r.space_id != self.space_id]
        payload = {"spaces": [r.model_dump(mode="json") for r in [*others, self._record]]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # --- business facts -----------------------------------------------------------------------------
    @property
    def business_hours(self) -> str:
        return self._record.business_hours

    @property
    def routines(self) -> list[str]:
        return list(self._record.routines)

    @property
    def alert_rules(self) -> list[str]:
        return list(self._record.alert_rules)

    def set_business_hours(self, text: str) -> None:
        self._record.business_hours = text
        self._save()

    def add_routine(self, text: str) -> None:
        self._record.routines.append(text)
        self._save()

    def add_alert_rule(self, text: str) -> None:
        self._record.alert_rules.append(text)
        self._save()

    # --- corrections ----------------------------------------------------------------------------------
    def _create(self, state: str, pattern: str, role: str, now: datetime, when, weekdays, start, end, ttl_days: int) -> Correction:
        days, start_time, end_time = _resolve_scope(pattern, when, weekdays, start, end)
        correction = Correction(
            id=f"c{self._record.next_correction_number}",
            space_id=self.space_id,
            pattern=pattern,
            role=role,
            weekdays=days,
            start_time=start_time,
            end_time=end_time,
            state=state,
            ttl_days=ttl_days,
            created_at=now,
            expires_at=now + timedelta(days=ttl_days),
        )
        self._record.next_correction_number += 1
        self._record.corrections.append(correction)
        self._save()
        return correction

    def add_correction(self, pattern: str, role: str, now: datetime, *, when: str | None = None, weekdays=None, start=None, end=None,
                       ttl_days: int = DEFAULT_TTL_DAYS) -> Correction:
        """Record, as the owner, that events matching `pattern` on the given weekday(s) and times are the routine activity of
        `role`. Active at once; expires `ttl_days` (30) after `now`. Without a schedule it raises CorrectionScopeError."""
        return self._create("confirmed", pattern, role, now, when, weekdays, start, end, ttl_days)

    def propose_correction(self, pattern: str, role: str, now: datetime, *, when: str | None = None, weekdays=None, start=None, end=None,
                           ttl_days: int = DEFAULT_TTL_DAYS) -> Correction:
        """Record a correction as pending (for example from a model's save_correction). A pending correction is never rendered,
        tagged or applied until confirm_correction() activates it."""
        return self._create("pending", pattern, role, now, when, weekdays, start, end, ttl_days)

    def _find(self, correction_id: str) -> Correction:
        for c in self._record.corrections:
            if c.id == correction_id:
                return c
        raise KeyError(f"No correction {correction_id!r} in space {self.space_id!r}")

    def confirm_correction(self, correction_id: str, now: datetime) -> Correction:
        """Activate a pending correction: it lasts `ttl_days` (30 by default) from `now`."""
        correction = self._find(correction_id)
        if correction.state != "pending":
            raise ValueError(f"Correction {correction_id!r} is not pending (status: {correction.status(now)}).")
        correction.state = "confirmed"
        correction.created_at = now
        correction.expires_at = now + timedelta(days=correction.ttl_days)
        self._save()
        return correction

    def renew_correction(self, correction_id: str, now: datetime, ttl_days: int = DEFAULT_TTL_DAYS) -> Correction:
        """The only way to extend a confirmed correction (also an expired one): it then lasts `ttl_days` from `now`."""
        correction = self._find(correction_id)
        if correction.state == "pending":
            raise ValueError(f"Correction {correction_id!r} is pending: confirm it instead of renewing it.")
        correction.expires_at = now + timedelta(days=ttl_days)
        if correction.created_at > now:
            correction.created_at = now
        self._save()
        return correction

    def delete_correction(self, correction_id: str) -> bool:
        """Remove a correction (pending ones too) for good. False if this space has no such correction."""
        before = len(self._record.corrections)
        self._record.corrections = [c for c in self._record.corrections if c.id != correction_id]
        if len(self._record.corrections) == before:
            return False
        self._save()
        return True

    def list_corrections(self, now: datetime | None = None, include_expired: bool = True) -> list[Correction]:
        """The owner's corrections for this space, oldest first, pending ones included. Correction.status(now) says whether
        each is pending, active or expired."""
        corrections = sorted(self._record.corrections, key=lambda c: (c.created_at, c.id))
        if include_expired or now is None:
            return [c.model_copy() for c in corrections]
        return [c.model_copy() for c in corrections if c.status(now) != "expired"]

    def active_corrections(self, now: datetime) -> list[Correction]:
        """Confirmed corrections that have not expired. Pending ones are not active."""
        return [c for c in self.list_corrections() if c.status(now) == "active"]

    def explanation(self, event: Event, now: datetime, route: str) -> Correction | None:
        """The active correction that explains this event away for this kind of request, if any.

        Never for an alert-worthy event, never for another space's event, never from a pending or expired correction, never
        outside the correction's weekdays and times, and only for unusual-event reviews and alert decisions: a factual
        question or a closer look still reports the event.
        """
        if route not in CORRECTION_ROUTES or event.space_id != self.space_id or event.label is Label.alert_worthy:
            return None
        return next((c for c in self.active_corrections(now) if c.matches(event)), None)

    def applies(self, event: Event, now: datetime, route: str) -> bool:
        return self.explanation(event, now, route) is not None

    def corrected_ids(self, events: Iterable[Event], now: datetime, route: str) -> set[str]:
        return {e.id for e in events if self.applies(e, now, route)}

    def event_tags(self, events: Iterable[Event], now: datetime, route: str = "anomaly_review") -> dict[str, str]:
        """Text to append to the line of every event an active correction explains: {event id: " [explained by owner correction: role]"}."""
        tags = {}
        for event in events:
            correction = self.explanation(event, now, route)
            if correction is not None:
                tags[event.id] = TAG_TEXT.format(role=correction.role)
        return tags

    # --- what the model is shown --------------------------------------------------------------------------
    def owner_rules_lines(self) -> list[str]:
        return list(self._record.alert_rules)

    def routine_memory_lines(self, now: datetime) -> list[str]:
        """Business hours, routines, then one line per ACTIVE correction. Pending and expired corrections are not shown."""
        lines = []
        if self._record.business_hours:
            lines.append(self._record.business_hours)
        lines.extend(self._record.routines)
        for c in self.active_corrections(now):
            lines.append(
                f'Owner correction ({c.role}, {c.schedule_text()}, until {c.expires_at:%Y-%m-%d}): events matching "{c.pattern}" are routine. '
                "Never applies to alert-worthy events."
            )
        return lines
