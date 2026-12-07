"""How an answer is laid out on the page (no Streamlit here, so every rule can be tested without a browser).

Display only: the model's words, the stored message text and the graph are untouched. `respond` (graph.py) builds the final text as
`answer [+ clarification] + "\\nEvidence: id (time), ..." [+ "\\nCorrection c: status."]`; the page shows the summary one sentence per line, drops the run-on Evidence line and lists the events it cites
under "Events behind this answer": looked up by id in the log, grouped by day, a time button, the description, a label chip and the confidence. The ids stay in the rows.

The clips are placeholders: no video is connected. `data/replay/placeholder_clip.mp4` (made by scripts/make_placeholder_clip.py) is a dark, generated clip with the words PLACEHOLDER CLIP and a
running timecode; a row's time button opens it at a position derived from the event's clock time (`clip_offset`), which is not footage of anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..config import DATA_DIR
from ..data.store import load_events
from ..schemas import Event

COLLAPSE_ABOVE = 8  # a day with more rows than this is collapsed into an expander
CLIP_SECONDS = 120  # the length of the placeholder clip (scripts/make_placeholder_clip.py)
CLIP_PATH = DATA_DIR / "replay" / "placeholder_clip.mp4"
STILL_PATH = DATA_DIR / "replay" / "placeholder_still.png"  # the fallback when no H.264 encoder was available to make the clip
BANNER = "Placeholder: no video is connected in this demo"
EVENTS_HEADING = "Events behind this answer"
CHIP_COLORS = {"routine": "gray", "notable": "orange", "alert-worthy": "red"}  # the label text is always shown too, so colour is never the only signal


# ----- the summary: one sentence per line ---------------------------------------------------------------------------------------------------------------
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NOT_AN_END = {"e.g.", "i.e.", "vs.", "approx.", "mr.", "mrs.", "dr.", "no."}  # an abbreviation that never ends a sentence ("etc." often does, so it is not here)
_CLOCK_ABBREV = {"a.m.", "p.m."}  # ends a sentence unless a weekday or a month follows ("at 9 p.m. Tuesday")
_DATE_WORDS = {w.lower() for w in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September",
                                   "October", "November", "December")}


def sentences(text: str) -> list[str]:
    """The sentences of a text, in order. A sentence ends at . ! or ? followed by a space and a capital letter or a digit, so "1.5 hours", "0.73" and "E0824 (06:24)." never split; abbreviations
    such as e.g. and vs. do not end one, and "9 p.m. Tuesday" does not split either."""
    out: list[str] = []
    for piece in _SPLIT.split(text.strip()):
        piece = piece.strip()
        if not piece:
            continue
        if out:
            last = out[-1].rsplit(None, 1)[-1].lower()
            first = piece.split(None, 1)[0].lower().rstrip(",.;:!?")
            if last in _NOT_AN_END or (last in _CLOCK_ABBREV and first in _DATE_WORDS):
                out[-1] = f"{out[-1]} {piece}"
                continue
        out.append(piece)
    return out


def summary_lines(text: str) -> list[str]:
    """The model's words as a list, one sentence per entry. Lines that were already separate (a "Correction c: status." line) stay separate."""
    return [s for line in text.split("\n") if line.strip() for s in sentences(line)]


def summary_markdown(text: str) -> str:
    """The model's words, one sentence per line (a markdown hard line break between them)."""
    return "  \n".join(summary_lines(text))


def evidence_line(evidence: Iterable[Any]) -> str:
    """The exact line `respond` appends for an answer's evidence list (items are dicts with event_id and time, or objects with those attributes)."""
    parts = []
    for item in evidence:
        eid, when = (item["event_id"], item["time"]) if isinstance(item, dict) else (item.event_id, item.time)
        parts.append(f"{eid} ({when})")
    return "\nEvidence: " + ", ".join(parts) if parts else ""


def strip_evidence(text: str, evidence: Iterable[Any] | None) -> str:
    """The text without the run-on Evidence line, for display. Only the exact line `respond` generated from this answer's evidence is removed: anything else (a guard's fixed reply, a sentence of the
    model that happens to contain "Evidence:") is left as it is. The stored text is never changed."""
    line = evidence_line(evidence or [])
    return text.replace(line, "", 1) if line and line in text else text


# ----- the events behind an answer -------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EventRow:
    id: str
    found: bool
    time: datetime | None = None
    description: str = ""
    label: str = ""
    confidence: float | None = None


_CACHE: dict[tuple, list[Event]] = {}


def _log(path: Path) -> list[Event]:
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)  # a changed file is read again
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = load_events(path)
    return _CACHE[key]


def event_lookup(events_path: Path | str, live: Sequence[Event] = (), space_id: str | None = None) -> dict[str, Event]:
    """The events of the log by id: the log file, then the session's own events (simulated and replayed alert events), both limited to `space_id` when it is given."""
    found: dict[str, Event] = {}
    for e in [*_log(Path(events_path)), *live]:
        if space_id is None or e.space_id == space_id:
            found[e.id] = e
    return found


def rows_for(cited_ids: Iterable[str], lookup: dict[str, Event]) -> list[EventRow]:
    """One row per cited id (each once, in the order cited), with time, description, label and confidence taken from the log. An id the log does not hold becomes a row that says so."""
    rows = []
    for eid in dict.fromkeys(cited_ids):
        e = lookup.get(eid)
        rows.append(EventRow(eid, False) if e is None else EventRow(eid, True, e.timestamp, e.description, getattr(e.label, "value", str(e.label)), e.confidence))
    return rows


def group_by_day(rows: Sequence[EventRow]) -> list[tuple[date | None, list[EventRow]]]:
    """Rows grouped by day (oldest day first, rows by time then id); the ids the log does not hold come last as one group with day None."""
    days: dict[date, list[EventRow]] = {}
    for r in rows:
        if r.found and r.time is not None:
            days.setdefault(r.time.date(), []).append(r)
    out: list[tuple[date | None, list[EventRow]]] = [(d, sorted(rs, key=lambda r: (r.time, r.id))) for d, rs in sorted(days.items())]
    missing = [r for r in rows if not r.found]
    return out + ([(None, missing)] if missing else [])


def day_heading(day: date) -> str:
    return f"{day:%A, %B} {day.day}"


def event_count(n: int) -> str:
    return f"{n} event" + ("" if n == 1 else "s")


def collapsed(n_rows: int) -> bool:
    return n_rows > COLLAPSE_ABOVE


def chip_color(label: str) -> str:
    return CHIP_COLORS.get(label, "gray")


# ----- the placeholder clip ----------------------------------------------------------------------------------------------------------------------------
def clip_offset(when: datetime) -> int:
    """Where in the 2-minute placeholder clip an event's button starts it, in seconds: the minute of the day modulo the clip length, so the same event always starts at the same place. A stand-in
    mapping: there is no footage, and the position means nothing beyond that."""
    return (when.hour * 60 + when.minute) % CLIP_SECONDS


def clock(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def tooltip(when: datetime) -> str:
    return f"Play the clip around {when:%H:%M} (placeholder, no video connected)"


def clip_note(when: datetime) -> str:
    return (f"Starts at {clock(clip_offset(when))} of the {CLIP_SECONDS // 60}-minute placeholder. The position is derived from the event's clock time; it is not real footage.")


@lru_cache(maxsize=1)
def load_clip() -> tuple[str | None, bytes]:
    """("video", the mp4) when the placeholder clip is in data/replay, ("image", the PNG) when only the still-frame fallback is, else (None, b"")."""
    for kind, path in (("video", CLIP_PATH), ("image", STILL_PATH)):
        if path.exists():
            return kind, path.read_bytes()
    return None, b""
