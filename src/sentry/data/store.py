"""Load the shared synthetic event log."""
from __future__ import annotations

from pathlib import Path

from ..config import DATA_DIR
from ..schemas import Event
from .generate_events import generate


def load_events(path: Path | None = None) -> list[Event]:
    """Read an event log (default data/events.jsonl, which is regenerated if it is missing).

    A log written before spaces existed has no space_id; its events load with the default space.
    """
    if path is None:
        path = DATA_DIR / "events.jsonl"
        if not path.exists():
            return generate()
    elif not Path(path).exists():
        raise FileNotFoundError(f"Event log not found: {path}")
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Event.model_validate_json(line) for line in lines if line.strip()]
