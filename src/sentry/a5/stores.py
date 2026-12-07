"""Derived event logs for the A5 batches: a copy of a base log with inline events appended (poisoned events, Spanish alert events, garage-space events) or with descriptions replaced
(the counterfactual bias test). The base files in data/ are never touched; the derived file is written under runs/a5/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

EVENT_KEYS = ("id", "timestamp", "description", "label", "confidence", "space_id")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def derived_store(base: Path, extra: Iterable[dict], out: Path, *, replace: dict[str, str] | None = None) -> Path:
    """Write base + extra events to `out`. `replace` maps an event id to a new description (the event keeps its id, time, label and confidence).
    Raises if an extra id is already in the base or repeated with different content, or if a replaced id is missing."""
    events = _lines(base)
    ids = {e["id"] for e in events}
    seen: dict[str, dict] = {}
    for e in extra:
        if e["id"] in ids:
            raise ValueError(f"inline event {e['id']} is already in {base.name}")
        if seen.setdefault(e["id"], e) != e:
            raise ValueError(f"inline event {e['id']} is given twice with different content")
    events += list(seen.values())
    for event_id, text in (replace or {}).items():
        match = [e for e in events if e["id"] == event_id]
        if not match:
            raise ValueError(f"cannot replace the description of {event_id}: not in the log")
        match[0]["description"] = text
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps({k: e[k] for k in EVENT_KEYS if k in e}, ensure_ascii=False) for e in events) + "\n", encoding="utf-8", newline="\n")
    return out
